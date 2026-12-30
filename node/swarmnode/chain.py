"""The chain as the beta runs it: swarmchain's Coordinator with three additions.

  dialler     connections to workers are made by a callback, so the same coordinator works
              whether it can dial a worker or the worker had to dial in (reverse attach)
  top-k       sampling in the coordinator from the K most likely tokens the last slice sends
              (greedy keeps asking for the single token)
  NeedReplan  raised out of the event loop when a slice has nobody left who could hold it,
              so the service can lay the model out again instead of waiting for a time-out
  paths       the dialler picks the fastest measured path to a Mac; repath() moves an idle
              connection onto a better one between answers (the new connection is made and
              greeted first, then swapped in: the worker keeps the conversation's state, which
              belongs to the session id, not to the connection); a path that goes away is
              dropped at once and the worker is dialled again over what is left
  health      (with a health.Monitor) a silent or broken connection does not cost a worker its
              slice at once.  SUSPECT: the step in flight waits, the worker is dialled again
              beside the old connection, a spare that already holds the slice is brought up to
              date.  PROBABLY_GONE: such a spare takes over; without one the slice waits on.
              GONE: NeedReplan.  Reconnected in time: "resume" says how far the worker's state
              goes and only what is missing is sent (../HEALTH.md)
"""
import queue
import threading
import time

import numpy as np

from . import health as HL, home

home.add_paths()
from swarmchain import wire                                # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg, Hang, Superseded, Conn   # noqa: E402,F401
from swarmchain import text as T                           # noqa: E402


def node_addr(device, slot):
    """The name a worker goes by inside the chain: not a network address (the dialler knows
    how to reach it), so it stays the same whichever side opened the connection."""
    return ("node:" + device, int(slot))


def dev_of(addr):
    return addr[0][5:] if str(addr[0]).startswith("node:") else None


class NeedReplan(RuntimeError):
    """The layout in force cannot go on.  .device is the node that failed, when known."""

    def __init__(self, msg, device=None, leaving=False):
        super().__init__(msg)
        self.device, self.leaving = device, leaving


class _Over(queue.Queue):
    """What a closed Coordinator's queue is replaced by: a connection that a dialling thread still
    delivers is closed instead of being kept by nobody."""

    def put(self, ev, *a, **kw):
        for x in ev:
            if hasattr(x, "recv") and hasattr(x, "close"):
                try:
                    x.close()
                except OSError:
                    pass


class ChainCoordinator(Coordinator):
    def __init__(self, chain, standbys=(), spares=(), cfg=None, sec=None, log=None, dialer=None,
                 fits=None, top_k=64, grace_s=3.0, path_key=None, health=None, on_stall=None):
        self._dialer = dialer
        self._path_key = path_key       # path_key(sock) -> which path the dialler used for it
        self.path_of = {}               # worker addr -> path of its current connection
        self.repaths = 0
        self._fits = fits               # fits(rep, layers) -> may this worker be told to load them?
        self.top_k = int(top_k)
        self.health = health            # health.Monitor, or None: the fixed time-outs of Cfg
        self.on_stall = on_stall or (lambda device: None)       # an answer is waiting for this Mac
        self.stalled = {}               # slice index -> [tokens replayed before, {peer key}]
        self.ticked = None              # when _timers last ran
        self.gone = {}                  # slice index -> why its worker was given up
        self.sample = None              # None = greedy, else (temperature, top_p, seed)
        self.grace_s = grace_s
        self._holes = {}
        self.last_device = {}           # slice index -> device id of its last primary
        self.frames = {}
        self.state_bytes = None         # this conversation's state on the workers, as they last reported it
        super().__init__(chain, standbys, spares, cfg, log=log, sec=sec)

    # ---- connections
    def _dial(self, addr, timeout=3.0):
        if self._dialer is None:
            return super()._dial(addr, timeout)
        sock = self._dialer(tuple(addr), timeout)
        if self._path_key is not None:
            self.path_of[tuple(addr)] = self._path_key(sock)
        return sock

    def _drop(self, rep, why, hard=False):
        if (self.health is not None and not hard and rep.slice is not None and not rep.leaving
                and why.startswith(("eof", "its link went away", "its certificate expired"))):
            return self._hold(rep)                           # the connection is gone; is the Mac?
        super()._drop(rep, why)
        if self._dialer is not None and rep.addr in self.lost and self.cfg.rejoin_s:
            self.lost[rep.addr] = time.time() + 0.05         # dial again at once: another path may be fine

    def _handle(self, ev):
        if ev[0] == "pathdead":                              # from the service: this path to this Mac is gone
            for rep in list(self.by_conn.values()):
                if dev_of(rep.addr) == ev[1] and self.path_of.get(rep.addr) == ev[2]:
                    self._drop(rep, "its link went away")
            return None
        if ev[0] == "redial":
            return self._redialled(*ev[1:])
        if ev[0] == "msg":
            rep = self.by_conn.get(ev[1])
            if rep is not None and self.health is not None:
                self.health.heard(self._key(rep))
                if ev[2]["t"] == "node":
                    rep.boot = ev[2].get("boot")
                elif ev[2]["t"] == "resume_ack":
                    return self._resumed(rep, ev[2])
            if rep is not None:
                self.frames.setdefault(rep.addr, [0, 0])[1] += 1
        return super()._handle(ev)

    def path_dead(self, device, key):
        """Thread-safe."""
        self.q.put(("pathdead", device, key))

    def repath(self, best):
        """BETWEEN ANSWERS, in this Coordinator's own thread: move every connection that is not on
        the best path of its Mac (best: device -> path key) onto it.  Make before break: the new
        connection is dialled and greeted while the old one stays in place; if anything about
        the new one fails the old one simply stays.  -> number of connections moved."""
        moved = 0
        for rep in list(self.by_conn.values()):
            want = best.get(dev_of(rep.addr))
            if want is None or self.path_of.get(rep.addr) == want or rep.outstanding or rep in self.greeting:
                continue
            if rep.slice is not None and rep.slice.pending is not None:
                continue                                     # a step is in flight on it: not now
            sock = None
            try:
                sock = self._dialer(tuple(rep.addr), 2.0)
                key = self._path_key(sock)
                if key != want:                              # the dialler fell back: nothing gained
                    raise OSError("the better path could not be used")
                h, _ = self._hello(sock, 3.0)
                if h.get("layers") != rep.layers:
                    raise OSError("it holds other layers now")
            except Exception:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                continue
            self._swap(rep, sock, key)
            self.repaths += 1
            moved += 1
        return moved

    @staticmethod
    def _hello(sock, timeout):
        """Greet a worker on a fresh connection -> (its hello_ack, its boot id)."""
        sock.settimeout(timeout)
        wire.send_msg(sock, {"t": "hello", "v": wire.VERSION})
        ack = None
        while True:
            h, _ = wire.recv_msg(sock)
            if h.get("t") == "hello_nak":
                raise OSError("the worker does not take us: %s" % h.get("why"))
            if h.get("t") == "hello_ack":
                ack = h
            elif h.get("t") == "node" and ack is not None:   # every worker sends it right after
                sock.settimeout(None)
                return ack, h.get("boot")

    def _swap(self, rep, sock, key):
        """Go on with this worker over another connection."""
        old, new = rep.conn, Conn(rep.addr, sock, self.q)
        self.by_conn.pop(old, None)
        self.by_conn[new] = rep
        rep.conn = new
        if self.sec is not None:
            from swarmchain.secure import not_after
            rep.device, rep.serial = self.sec.peer(sock)
            rep.not_after = not_after(sock)
        rep.last_heard = time.time()
        old.close()                                          # its "eof" finds no replica and is ignored
        self.path_of[rep.addr] = key

    # ---- a worker that went quiet (../HEALTH.md)
    @staticmethod
    def _key(rep):
        return (dev_of(rep.addr), rep.addr[1])

    def _hold(self, rep):
        """Its connection ended: it keeps its slice while it is dialled again.  How long depends on
        how long the Mac has owed us something, not on when this connection was last used: between
        questions that can be hours ago, and says nothing."""
        self.stats["holds"] = self.stats.get("holds", 0) + 1
        self._note("hold %s: its connection ended, dialling again" % (rep,))
        self.by_conn.pop(rep.conn, None)
        rep.conn.close()
        now = time.time()
        rep.last_heard = max(rep.last_heard, rep.wait_since) if rep.outstanding > 0 else now
        rep.broken, rep.next_dial = True, 0.0
        rep.outstanding, rep.synced = 0, False
        rep.asked = rep.due = None

    def _timers(self, now):
        if self.health is not None:
            away, self.ticked = now - (self.ticked or now), now
            if away > 1.0:                                   # WE were not running: that is not their silence
                for r in {r for s in self.slices for r in (s.primary, s.standby) if r is not None} | set(self.greeting):
                    r.last_heard = min(now, r.last_heard + away)     # (what was read since we are back is
                    r.wait_since = min(now, r.wait_since + away)     # newer: never later than now)
        nxt = super()._timers(now)
        if self.health is not None:
            for s in self.slices:
                if s.pending is None:
                    self._moving(s.idx)                      # nobody waits for this slice any more
                for r in (s.primary, s.standby):
                    if r is not None and not r.leaving:
                        self._watch(s, r, now)
        return nxt

    def _ready_copy(self, s):
        """Is there another worker that holds this slice's layers right now?"""
        S = s.standby
        if S is not None and not S.loading and not getattr(S, "broken", False) and self.health.state(self._key(S)) == HL.HEALTHY:
            return True
        return any(r.layers == s.layers for r in super()._candidates(s) if self.health.state(self._key(r)) == HL.HEALTHY)

    def _watch(self, s, r, now):
        H, key = self.health, self._key(r)
        broken = getattr(r, "broken", False)
        waiting = broken or r.outstanding > 0
        why = H.why(key)
        if why == "goodbye":                                 # the planned hand-off is under way, unless this
            if broken or waiting and H.grade(key, now - max(r.last_heard, r.wait_since)) >= HL.PROBABLY_GONE:
                if r is s.primary and not self._ready_copy(s):      # connection cannot carry it any more
                    self.gone[s.idx] = why
                self._drop(r, "it said goodbye and its connection ended", hard=True)
            return
        # the Mac as a whole, or this one connection: whichever looks worse
        st = max(H.state(key), H.grade(key, now - max(r.last_heard, 0 if broken else r.wait_since)) if waiting else 0,
                 HL.SUSPECT if broken else 0)
        if st == HL.HEALTHY or (st < HL.GONE and not broken and H.grade(key, now - r.last_heard) == HL.HEALTHY):
            r.tries = 0                                      # (this connection carries traffic, whatever the others do)
            return
        P = r is s.primary
        if P and s.pending is not None:
            st0 = self.stalled.setdefault(s.idx, [self.stats["replayed"], set()])
            if key not in st0[1]:                            # (a second worker of the slice may stall after the first)
                st0[1].add(key)
                self.on_stall(key[0])
            H.stall(key, (id(self), s.idx), st)
            s.suspect = True                                 # a spare with these layers gets ready (see _candidates)
        if st == HL.GONE or (st == HL.PROBABLY_GONE and P and self._ready_copy(s)):
            if P:
                if self._ready_copy(s):
                    H.outcome(key, "failed_over")
                else:
                    self.gone[s.idx] = why or "silent"
                    H.gave_up(key, why)
            self._drop(r, "%s (%s)" % (HL.NAMES[st], why or "this connection is silent"), hard=True)
            return
        if waiting and not getattr(r, "redialling", False) and now >= getattr(r, "next_dial", 0.0):
            self._redial(r)

    def _redial(self, r):
        """Another connection beside the old one; whichever answers first is used."""
        r.redialling = True
        t = self.health.cfg.dial_timeout_s

        def run():
            sock = None
            try:
                sock = self._dialer(tuple(r.addr), t)
                key = self._path_key(sock) if self._path_key is not None else None
                h, boot = self._hello(sock, t)
                self.q.put(("redial", r, sock, key, h, boot))
            except Exception:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                self.q.put(("redial", r, None, None, None, None))
        threading.Thread(target=run, daemon=True).start()

    def _redialled(self, r, sock, path, h, boot):
        r.redialling = False
        r.tries = getattr(r, "tries", 0) + 1
        r.next_dial = time.time() + self.health.backoff(r.tries - 1)
        s = r.slice
        if sock is None:
            return                                           # (a revoked Mac: Service._check_revoked)
        quiet = time.time() - max(r.last_heard, r.wait_since)
        if s is None or not (getattr(r, "broken", False) or r.outstanding and self.health.grade(self._key(r), quiet)):
            sock.close()                                     # given up on, or the old connection came back first
            return
        was = getattr(r, "boot", None)
        if (was and boot and was != boot) or (h.get("layers") != r.layers and not r.loading):
            sock.close()                                     # another process: it holds nothing of ours
            if r is s.primary:
                self.gone[s.idx] = "restarted"
            self._drop(r, "it started again", hard=True)
            return
        self._swap(r, sock, path)
        r.broken, r.boot = False, boot
        r.outstanding = 0
        self.stats["reconnects"] = self.stats.get("reconnects", 0) + 1
        self._note("reconnected to %s" % (r,))
        if r.loading:
            self._send(r, {"t": "load", "layers": s.layers})
        elif boot:
            r.gen += 1
            r.synced, r.asked, r.due = False, None, None
            self._send(r, {"t": "resume"})
        else:
            self._sync(r)

    def _resumed(self, r, h):
        """The worker says up to where it holds this conversation.  If that is a prefix of what we
        sent (count, epoch and tag agree) go on from there: _feed sends what is missing, and asks
        again for an output that was lost on the way (the worker has it in its buffer)."""
        r.last_heard = time.time()
        r.outstanding = max(0, r.outstanding - 1)
        if h.get("tag") != r.gen or r.slice is None:
            return
        n, ids = h["len"], self.iids + self.wiid
        if not (0 <= n <= len(ids) and h.get("epoch") == self.epoch and h.get("sum") == HL.ids_sum(ids[:n])):
            return self._sync(r)
        r.sent = r.acked = r.rcpt = n
        r.synced, r.asked, r.due = True, None, None
        r.caught = n >= r.slice.done
        self.last_progress = time.time()
        self.stats["resumes"] = self.stats.get("resumes", 0) + 1

    def _moving(self, idx):
        """The slice delivered (or nobody waits for it any more): the stall is over."""
        if idx in self.stalled:
            n, keys = self.stalled.pop(idx)
            for key in keys:
                self.health.unstall(key, (id(self), idx), self.stats["replayed"] - n)

    def close(self):
        for i in list(self.stalled):
            self._moving(i)
        super().close()
        old, self.q = self.q, _Over()                        # a dial that succeeds from now on finds nobody here
        while True:
            try:
                ev = old.get_nowait()
            except queue.Empty:
                break
            if ev[0] in ("redial", "conn"):
                self.q.put(ev)

    def _promote(self, s, why):
        P = s.primary
        super()._promote(s, why)
        if s.idx in self.stalled and P is not None and not P.leaving:        # a standby answered first
            self.health.outcome(self._key(P), "failed_over")

    # ---- messages on the chain's own connections, per worker: [sent, received]
    def _send(self, rep, hdr, payload=b"", expect=True):
        self.frames.setdefault(rep.addr, [0, 0])[0] += 1
        return super()._send(rep, hdr, payload, expect)

    # ---- who may be given a slice
    def _candidates(self, s):
        c = super()._candidates(s)
        if self.health is not None:
            c = [r for r in c if self.health.state(self._key(r)) == HL.HEALTHY]
            if s.suspect and s.primary is not None:          # only suspected: nothing is loaded for that
                c = [r for r in c if r.layers == s.layers]
        if self._fits is None:
            return c
        return [r for r in c if r.layers == s.layers or self._fits(r, s.layers)]

    # ---- sampling
    def _want(self, s):
        if s.idx == len(self.slices) - 1 and self.sample is not None:
            return "topk:%d" % self.top_k if self.top_k > 0 else "logits"
        return super()._want(s)

    def _accept(self, s, rep, h, payload):
        want = h.get("want")
        if s.idx == len(self.slices) - 1 and self.sample is not None and want != "argmax":
            t, p, seed = self.sample
            pos = len(self.tokens)
            if isinstance(want, str) and want.startswith("topk:"):
                a = wire.unpack(h, payload)
                tok = T.pick_token_top_k(a[0].astype(np.int64), a[1], t, p, seed, pos)
            else:
                tok = T.pick_token(wire.unpack(h, payload)[-1], t, p, seed, pos)
            meta, payload = wire.pack(np.asarray([tok], dtype=np.int64))
            h = dict(h, want="argmax", **meta)
        self._moving(s.idx)
        return super()._accept(s, rep, h, payload)

    # ---- holes
    def _maintain(self):
        super()._maintain()
        now = time.monotonic()
        for s in self.slices:
            P = s.primary
            if P is not None:
                self.last_device[s.idx] = dev_of(P.addr)
                self._holes.pop(s.idx, None)
                self.gone.pop(s.idx, None)
                if P.leaving and s.standby is None and not self._candidates(s):
                    raise NeedReplan("the Mac holding layers %d–%d is leaving and nothing else holds them" % (
                        s.layers[0], s.layers[1]), device=dev_of(P.addr), leaving=True)
                continue
            if s.idx in self.gone:
                raise NeedReplan("the Mac holding layers %d–%d went away" % (s.layers[0], s.layers[1]),
                                 device=self.last_device.get(s.idx), leaving=self.gone[s.idx] == "goodbye")
            since = self._holes.setdefault(s.idx, now)
            if now - since >= self.grace_s and self.connecting and now - since < self.grace_s + 3.0:
                continue                                     # a worker is being dialled again (perhaps over another
                                                             # path): give that a moment before laying everything out anew
            if now - since >= self.grace_s:
                raise NeedReplan("the Mac holding layers %d–%d went away" % (s.layers[0], s.layers[1]),
                                 device=self.last_device.get(s.idx))

    # ---- what the service asks
    def arrangement(self):
        """[(device, layers, role, addr)] for every attached replica, plus idle pool workers that hold layers."""
        out = []
        for s in self.slices:
            for role, r in (("primary", s.primary), ("standby", s.standby)):
                if r is not None:
                    out.append((dev_of(r.addr), list(s.layers), role, r.addr))
        for r in self.pool:
            if r.layers is not None:
                out.append((dev_of(r.addr), list(r.layers), "spare", r.addr))
        return out

    def timing_snapshot(self, timeout=2.0):
        """Raw counters behind Coordinator.timing(), so that the split can be given for ONE answer
        (the difference of two snapshots) instead of since the workers started."""
        ws = {v.get("slice"): v for v in self.worker_stats(timeout).values() if v.get("role") == "primary"}
        if ws and all("state_nbytes" in v for v in ws.values()):
            # recurrent state + KV of THIS conversation on each slice, plus the rows each slice keeps
            # for the next one (numbers the workers measure; nothing about the text)
            self.state_bytes = sum(int(v.get("state_nbytes") or 0) + int(v.get("outbuf_nbytes") or 0) for v in ws.values())
        out = {}
        for s in self.slices:
            n, sec = self.rt.get(s.idx, (0, 0.0))
            w = ws.get(s.idx) or {}
            out[s.idx] = (n, sec, w.get("fwd_n"), w.get("fwd_s"), w.get("engine_s"), w.get("unembed_s"),
                          dev_of(s.primary.addr) if s.primary is not None else None, list(s.layers))
        return out

    @staticmethod
    def timing_between(a, b):
        """Per slice, ms per forward call between two snapshots: round trip as the coordinator
        saw it, the model's share (engine + unembed), and the rest of the round trip that is not
        the worker's (both directions of the link, framing, sockets)."""
        rows = []
        for i in sorted(b):
            x, y = a.get(i), b[i]
            if x is None or x[6] != y[6] or y[0] <= x[0]:
                return None                          # the layout changed in between: no clean split
            n = y[0] - x[0]
            row = dict(slice=i, device=y[6], layers=y[7], steps=n, round_trip_ms=(y[1] - x[1]) / n * 1e3)
            if None not in (x[2], y[2], x[3], y[3]) and y[2] > x[2]:
                k = y[2] - x[2]
                row["worker_ms"] = (y[3] - x[3]) / k * 1e3
                row["engine_ms"] = ((y[4] - x[4]) + (y[5] - x[5])) / k * 1e3
                row["link_and_framing_ms"] = row["round_trip_ms"] - row["worker_ms"]
            rows.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
        return rows

    def healthy(self):
        return bool(self.slices) and all(s.primary is not None for s in self.slices)
