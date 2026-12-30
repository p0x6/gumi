"""Worker process: holds one slice of layers, serves forward / rollback / replay over TCP.

Message types handled (header field "t"); every session message carries
  sid    session id
  epoch  chain-layout version (fence): a session rejects anything older than the newest it has seen
  tag    opaque, echoed (the coordinator uses it as a per-replica sync generation)
and forward-type messages carry  pos, T, iids  (one input id per position).

  hello                         -> hello_ack {layers, n_layers, hidden, vocab, pid}
  load   {layers}               -> load_ack                (floating spare: build the slice now)
  sync   {iids}                 -> sync_ack {len}          keep the prefix of state whose input ids match, roll back the rest
  fwd    {pos,T,iids,want,conf} -> out|ack|nack|stale      apply T new positions (idempotent on duplicates)
                                   want: hidden | argmax | logits | topk:K (ids + logits of the K most likely) | push
  get    {pos,T,iids,want}      -> out|nack                return the output of positions already applied (hedge)
  rollback {pos}                -> rb_ack {len}
  pull   {a,b,iids,src}         -> ack|nack                fetch inputs [a,b) from the upstream neighbour's output buffer and apply
  getout {a,b,iids}             -> outs|nack               (worker-to-worker) serve my output buffer
  role, drop, stats, bye_ack, ping, net (set artificial hop delay / jitter / stalls)
Unsolicited: busy (liveness beacon while computing), goodbye (after SIGTERM),
             rcpt (receipt of a fwd that carried rcpt=true, sent before it is computed).

Direct data path (coordinator Cfg.direct).  A message that asks for output with want="push"
carries a source route: one hop per downstream slice,
    {"p": [host, port, tag, device], "s": [host, port, tag, device], "want": "push"|"argmax", "rcpt": bool}
The worker sends its output rows straight to hop.p (with the rest of the route, so that worker
pushes onward in turn) and to hop.s (the standby: same input, no route), as fwd messages marked
direct=true, and tells the coordinator "out" without a payload.  A worker that receives a direct
fwd answers (ack / out / nack / rcpt) to the coordinator on the session's control connection,
never to the upstream worker.  Direct messages with an old epoch are dropped silently.
pull doubles as "make sure you hold [a,b) and deliver": it skips what is already held.

Owner-guard hooks (see ../guard/INTEGRATION.md and supervised.py).  Callable in-process, or by a
supervisor process through JSON lines on stdin (--ctl-stdin); answers go to stdout as "CTL {json}".
  pause_intake / resume_intake   refuse NEW sessions and spare loads; sessions already held go on
  goodbye(stay=True)             ask every coordinator to move the primary role away; the process stays
  unload                         drop the engine (weights) and every session, keep process, port, enrolment
  load(budget)                   load the home slice again if it fits the budget
  report(stage, budget, risk, safe_now) / leaving_soon(lead_s, confidence, cause)   forwarded to coordinators
Checkpoint holder (coordinator Cfg.checkpoint; any worker process can hold, no weights needed):
  ck_open {sid,slice,peers}     (coordinator) create / update the holder's record for one slice of one conversation
  ck_put  {sid,slice,what:"snap",pos,since,full,iids} + state bytes      (from the slice's primary)
  ck_put  {sid,slice,what:"log",pos,T,iids,kind,dtype,shape} + input rows (from the slice's primary)
  ck_get  {sid,slice}           -> ck {snap_pos, iids, parts, log} + bytes   (to a replica that is restoring)
A primary pushes when the coordinator's fwd carries ck={dst:[host,port,device], n, slice}: every
input it applies, and every n positions its state (fixed-size part whole, KV rows since the last
snapshot).  A sync that carries ck={src,...} and finds the session empty restores from the holder:
import the snapshot, replay the logged calls after it, keep what matches the coordinator's input ids.

Unsolicited to coordinators: guard {stage,budget,risk,safe_now,intake,layers}, leaving {lead_s,confidence,cause},
goodbye {stay:true}.  To the supervisor: slice_bytes (before a load allocates, 0 after an unload), handoff_done.
"""
import json
import os
import queue
import random
import signal
import socket
import sys
import threading
import time
import numpy as np

from . import wire
from .engine import BUGS
from .text import top_k_of


class _Sess:
    def __init__(self, engine):
        self.state = engine.new_session()
        self.iids = []        # input id used at each position
        self.outs = []        # output row per position: the downstream slice's input log
        self.epoch = -1
        self.used = time.time()
        self.ctrl = None      # the coordinator connection that last controlled this session
        self.owner = None     # secure mode: device ids allowed to control the session
        self.peers = None     # secure mode: device ids allowed to push to / pull from it
        self.base = 0         # positions below this came from a snapshot: no output rows held for them
        self.ck_full = True   # the next snapshot for the holder must be a complete one
        self.ck_pos = 0       # position of the last snapshot sent
        self.ck_dst = None
        # drafts for the coordinator's speculation (fwd with "dn"; see _hint)
        self.top = None       # (position, most likely next token) of the last output that was unembedded
        self.tk = {}          # position -> token id at that position, as the coordinator stated it ("tok")
        self.dn_tok = []      # multi-token head: the token fed with the hidden state of each position


class _Ck:
    """What a holder keeps for one slice of one conversation: consecutive state parts up to
    snap_pos, and the input calls applied after it."""

    def __init__(self):
        self.fixed = b""      # the newest fixed-size state (overwritten by every snapshot)
        self.parts = []       # append-only state bytes; parts[0] has since=0
        self.snap_pos = 0
        self.iids = []        # input ids of positions [0, end)
        self.log = []         # (pos, T, kind, dtype, shape, bytes) with pos >= snap_pos, contiguous
        self.end = 0
        self.epoch = -1
        self.peers = None     # secure mode: devices that may put / get
        self.coords = set()   # secure mode: coordinators that may open / drop it
        self.used = time.time()

    def nbytes(self):
        return len(self.fixed) + sum(len(p) for p in self.parts) + sum(len(e[5]) for e in self.log)


class _DelayQ:
    """FIFO of outgoing frames, each not before its own time: an artificial link delay that does
    not block the thread that computes.  Order is kept even when the delays are random."""

    def __init__(self, sendfn, maxlen=512):
        self.sendfn, self.maxlen = sendfn, maxlen
        self.q = queue.SimpleQueue()
        self.lock = threading.Lock()
        self.last_at = 0.0
        self.n = 0
        self.dropped = 0
        threading.Thread(target=self._run, daemon=True).start()

    def put(self, delay, hdr, payload=b""):
        with self.lock:
            if self.n >= self.maxlen:        # the far end is not reading (frozen): do not pile up
                self.dropped += 1
                return
            self.n += 1
            at = self.last_at = max(self.last_at, time.time() + delay)
            self.q.put((at, hdr, payload))

    def _run(self):
        while True:
            at, hdr, payload = self.q.get()
            d = at - time.time()
            if d > 0:
                time.sleep(d)
            try:
                self.sendfn(hdr, payload)
            except (OSError, EOFError):
                pass
            except Exception:
                import traceback
                traceback.print_exc()
            with self.lock:
                self.n -= 1


class _Conn:
    def __init__(self, sock, peer=None, serial=None):
        self.sock = sock
        self.wlock = threading.Lock()
        self.busy_since = None
        self.is_coord = False
        self.released = False
        self.closed = False
        self.peer = peer            # secure mode: device id from the peer's verified certificate
        self.serial = serial
        self.not_after = None       # secure mode: when the peer's certificate expires
        self.dq = None

    def _raw(self, hdr, payload=b""):
        with self.wlock:
            wire.send_msg(self.sock, hdr, payload)

    def send(self, hdr, payload=b""):
        if self.dq is not None:         # keep the order once anything has gone through the queue
            self.dq.put(0.0, hdr, payload)
        else:
            self._raw(hdr, payload)

    def send_later(self, delay, hdr, payload=b""):
        if self.dq is None:
            with self.wlock:
                if self.dq is None:
                    self.dq = _DelayQ(self._raw)
        self.dq.put(delay, hdr, payload)


class _Null:
    """Stand-in for "no control connection known": replies go nowhere."""
    busy_since = None
    closed = True
    peer = None

    def send(self, hdr, payload=b""):
        pass

    def send_later(self, delay, hdr, payload=b""):
        pass


_NULL = _Null()


class _Link:
    """Outgoing connection to another worker (direct data path).  Connects on first use, drops
    the frame if the peer cannot be reached; the coordinator notices missing data by itself."""

    def __init__(self, worker, addr, device=None):
        self.worker, self.addr, self.device = worker, tuple(addr), device
        self.sock = None
        self.failed = False         # a frame was lost since this was last cleared
        self.dq = _DelayQ(self._send)

    def _send(self, hdr, payload):
        try:
            if self.sock is None:
                self.sock = self.worker._connect(self.addr, self.device, timeout=2.0)
            wire.send_msg(self.sock, hdr, payload)
        except Exception:
            self.worker.stats["push_fail"] += 1
            self.failed = True
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:
                    pass
            self.sock = None

    def put(self, delay, hdr, payload):
        if self.dq.dropped:
            self.failed = True
            self.dq.dropped = 0
        self.dq.put(delay + self.worker._bw_delay(len(payload)), hdr, payload)


class Worker:
    def __init__(self, port, engine_cls, model_path=None, layers=None, host="0.0.0.0",
                 load_delay_ms=0, grace_ms=3000, beacon_ms=50, standby=False,
                 hop_delay_ms=0.0, hop_jitter_ms=0.0, stall_prob=0.0, stall_ms=0.0, net_seed=0,
                 in_delay_ms=0.0, sec=None, coordinators=None, start_unloaded=False, slice_bytes=None):
        self.engine_cls, self.model_path = engine_cls, model_path
        self.engine = None
        self.layers = None
        self.load_delay = load_delay_ms / 1e3
        self.grace = grace_ms / 1e3
        self.beacon = beacon_ms / 1e3
        self.standby_flag = standby
        self.hop_delay, self.hop_jitter = hop_delay_ms / 1e3, hop_jitter_ms / 1e3
        self.stall_prob, self.stall = stall_prob, stall_ms / 1e3
        self.in_delay = in_delay_ms / 1e3      # artificial delay on the coordinator -> worker hop
        self.rng = random.Random(net_seed)
        self.nack_prob = 0.0
        self.sec = sec                         # swarmchain.secure.Sec, or None for plain TCP
        self.coordinators = set(coordinators) if coordinators else None
        self.sessions = {}
        self.held = {}                         # checkpoint holder: (sid, slice) -> _Ck
        self.bw = 0.0                          # artificial link speed, bytes per second (0 = unlimited)
        self.lock = threading.RLock()
        self.conns = set()
        self.links = {}
        self.stats = dict(steps=0, dups=0, stale=0, resets=0, rollbacks=0, nacks=0, pulls=0, served=0,
                          pushes=0, push_fail=0, direct_in=0, unauth=0, rejected=0, revoked_closed=0, errors=0,
                          unloads=0, intake_refused=0, expired_closed=0, lists_in=0,
                          ck_snaps=0, ck_logs=0, ck_bytes_out=0, ck_bytes_full=0, ck_in=0, ck_rejected=0, ck_served=0,
                          restores=0, restored_pos=0, restored_tail=0, restore_ms=0.0, restore_bytes=0)
        # where a step's time goes on this worker (seconds; see Coordinator.timing)
        self.stats.update(fwd_n=0, fwd_s=0.0, engine_s=0.0, unembed_s=0.0)
        self.leaving = threading.Event()
        self._roles_seen = 0
        # owner guard
        self.home_layers = list(layers) if layers is not None else None    # what this worker was started with
        self.floating = layers is None          # a spare: loads whatever slice a coordinator names
        self.intake = True                      # False: no new sessions, no spare loads
        self.guard = dict(stage=0, budget=None, risk=None, safe_now=None, gpu_op_max_ms=None)
        self.slice_bytes_hint = slice_bytes     # footprint to report (default: measured from the engine)
        self.weight_bytes = 0
        self.ctl_out = None                     # callable(dict): line to the supervisor
        if layers is not None and not start_unloaded:
            self._load(layers, delay=False)
        self.lsock = socket.socket()
        self.lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.lsock.bind((host, port))
        self.lsock.listen(64)
        self.port = self.lsock.getsockname()[1]

    def _load(self, layers, delay=True):
        if delay and self.load_delay:
            time.sleep(self.load_delay)               # artificial "weight load"
        self.engine = self.engine_cls(self.model_path, layers[0], layers[1])
        end = layers[1] if layers[1] is not None else self.engine.n_layers
        self.layers = [layers[0], end]
        self.first = layers[0] == 0
        self.last = end == self.engine.n_layers
        fn = getattr(self.engine, "weight_nbytes", None)
        self.weight_bytes = int(fn()) if fn else 0

    # ---- owner-guard hooks ---------------------------------------------------------------
    def slice_bytes(self):
        """This worker's own footprint, for the guard (GuardRunner.set_slice_bytes)."""
        if self.engine is None:
            return 0
        return int(self.slice_bytes_hint if self.slice_bytes_hint is not None else self.weight_bytes)

    def _ctl(self, **kw):
        if self.ctl_out is not None:
            try:
                self.ctl_out(kw)
            except Exception:
                pass

    def _coords(self):
        return [c for c in list(self.conns) if c.is_coord and not c.closed]

    def _guard_msg(self):
        return dict(self.guard, t="guard", intake=self.intake, layers=self.layers, floating=self.floating,
                    slice_bytes=self.slice_bytes())

    def report(self, **kw):
        """Remember the guard's view (stage, budget, risk, safe_now, gpu_op_max_ms) and tell every
        coordinator."""
        for k, v in kw.items():
            if k in self.guard:
                self.guard[k] = v
        m = self._guard_msg()
        for c in self._coords():
            try:
                c.send(dict(m))
            except OSError:
                pass

    def pause_intake(self):
        self.intake = False
        self.report()

    def resume_intake(self):
        self.intake = True
        self.report()

    def leaving_soon(self, lead_s, confidence, cause):
        for c in self._coords():
            try:
                c.send({"t": "leaving", "lead_s": lead_s, "confidence": confidence, "cause": cause})
            except OSError:
                pass

    def goodbye(self, stay=True, timeout=2.0):
        """Ask every coordinator to move the primary role off this worker.  With stay the process,
        its weights and its sessions remain (it becomes a standby).  Returns True when every
        coordinator has confirmed within the timeout."""
        coords = self._coords()
        for c in coords:
            c.released = False
            try:
                c.send({"t": "goodbye", "stay": bool(stay)})
            except OSError:
                pass
        end = time.time() + timeout
        while time.time() < end and any(not (c.released or c.closed) for c in coords):
            time.sleep(0.002)
        ok = all(c.released or c.closed for c in coords)
        self._ctl(ev="handoff_done", ok=ok, coords=len(coords))
        return ok

    def unload(self):
        """Drop the weights and all per-conversation state; keep the process, the port and the
        enrolment.  Coordinators are told first, so they move the slice instead of waiting."""
        with self.lock:
            if self.engine is None:
                self._ctl(ev="slice_bytes", bytes=0)
                return
            self.engine = None
            self.layers = None
            self.sessions.clear()
            self.stats["unloads"] += 1
            self.report()
        import gc
        gc.collect()
        self._ctl(ev="slice_bytes", bytes=0)

    def load(self, budget=None):
        """Load the home slice again (after unload).  The footprint is reported BEFORE allocating,
        and a slice larger than the budget is not loaded.  Returns True if weights are loaded."""
        if self.engine is not None:
            return True
        if self.home_layers is None:
            return False                         # a floating spare loads when a coordinator asks
        need = int(self.slice_bytes_hint if self.slice_bytes_hint is not None else self.weight_bytes)
        if budget is not None and need > budget:
            self._ctl(ev="load_refused", need=need, budget=budget)
            return False
        self._ctl(ev="slice_bytes", bytes=need)
        with self.lock:
            if self.engine is None:
                self._load(self.home_layers)
        self._ctl(ev="slice_bytes", bytes=self.slice_bytes())
        self.report()
        return True

    def wake(self):
        """The machine slept: connections are dead on the far side whatever TCP says here."""
        for c in self._coords():
            try:
                c.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def ctl(self, m):
        """One supervisor command (dict with "op")."""
        op = m.get("op")
        if op == "pause_intake":
            self.pause_intake()
        elif op == "resume_intake":
            self.resume_intake()
        elif op == "goodbye":
            threading.Thread(target=self.goodbye, args=(m.get("stay", True), m.get("timeout", 2.0)),
                             daemon=True).start()
        elif op == "unload":
            self.unload()
        elif op == "load":
            self.load(m.get("budget"))
        elif op == "report":
            self.report(**{k: v for k, v in m.items() if k != "op"})
        elif op == "leaving_soon":
            self.leaving_soon(m.get("lead_s"), m.get("confidence"), m.get("cause"))
        elif op == "wake":
            self.wake()
        elif op == "peers":                     # which addresses this worker talks to (for the route check)
            ips = set()
            for c in list(self.conns):
                try:
                    ips.add(c.sock.getpeername()[0])
                except OSError:
                    pass
            ips |= {k[0] for k in list(self.links)}
            self._ctl(ev="peers", ips=sorted(ips))
        elif op == "exit":
            self.leaving.set()
        self._ctl(ev="done", op=op, seq=m.get("seq"), loaded=self.engine is not None, intake=self.intake)

    def ctl_stdin(self):
        """Read supervisor commands from stdin; answer on stdout.  If the supervisor goes away
        (EOF) the worker exits: no serving without a guard."""
        olock = threading.Lock()

        def out(d):
            with olock:
                print("CTL " + json.dumps(d, separators=(",", ":")), flush=True)
        self.ctl_out = out

        def loop():
            for line in sys.stdin:
                line = line.strip()
                if line:
                    try:
                        self.ctl(json.loads(line))
                    except Exception:
                        self._oops()
            os._exit(0)
        threading.Thread(target=loop, daemon=True).start()

    def _connect(self, addr, device=None, timeout=3.0):
        """Outgoing connection to another worker: plain TCP, or mutual TLS to exactly `device`."""
        if self.sec is None:
            return wire.connect(addr, timeout=timeout)
        return self.sec.connect(addr, expect=device, timeout=timeout)

    # ---- serving -----------------------------------------------------------------------
    def serve(self):
        signal.signal(signal.SIGTERM, lambda *_: self.leaving.set())
        threading.Thread(target=self._beacons, daemon=True).start()
        threading.Thread(target=self._goodbye, daemon=True).start()
        print("READY %d" % self.port, flush=True)
        while True:
            try:
                sock, _ = self.lsock.accept()
            except InterruptedError:
                continue
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self.sec is None:
                c = _Conn(sock)
                self.conns.add(c)
                threading.Thread(target=self._handle_conn, args=(c,), daemon=True).start()
            else:                           # the TLS handshake must not hold up the accept loop
                threading.Thread(target=self._accept_secure, args=(sock,), daemon=True).start()

    def _accept_secure(self, sock):
        try:
            tls_sock, peer, serial = self.sec.accept(sock)
        except Exception:
            self.stats["rejected"] += 1      # no certificate, wrong CA, expired or revoked
            return
        c = _Conn(tls_sock, peer, serial)
        from .secure import not_after
        c.not_after = not_after(tls_sock)
        self.conns.add(c)
        self._handle_conn(c)

    def _handle_conn(self, c):
        """Normally: read a message, act on it, read the next.  The first message that asks for a
        receipt ("rcpt") switches the connection to two threads, so that receipt can be
        acknowledged at once even while earlier messages are still being computed."""
        work = None
        try:
            rd = wire.Reader(c.sock)
            while True:
                h, payload = rd.recv_msg()
                if self.in_delay and c.is_coord and h.get("t") in ("fwd", "get", "pull"):
                    time.sleep(self.in_delay)       # artificial coordinator -> worker hop
                if self.bw and payload and c.is_coord:
                    time.sleep(len(payload) / self.bw)      # artificial link speed, coordinator -> worker
                if h.get("rcpt"):
                    if work is None:
                        work = queue.SimpleQueue()
                        threading.Thread(target=self._compute_loop, args=(c, work), daemon=True).start()
                    self._receipt(c, h)
                if work is None:
                    if h.get("t") == "fwd":
                        t0 = time.perf_counter()
                        self._dispatch(c, h, payload)
                        self.stats["fwd_n"] += 1
                        self.stats["fwd_s"] += time.perf_counter() - t0    # all of it, reply sent
                    else:
                        self._dispatch(c, h, payload)
                else:
                    work.put((h, payload))
        except (EOFError, OSError):
            pass
        except Exception:
            self._oops()                    # a malformed message, or a bug: say so, drop the connection
        finally:
            if work is not None:
                work.put(None)
                return                      # the compute thread closes the connection when it has drained
            self._close(c)

    def _close(self, c):
        c.closed = True
        self.conns.discard(c)
        with c.wlock:                   # never close a (TLS) socket while another thread is sending on it
            try:
                c.sock.close()
            except OSError:
                pass

    def _compute_loop(self, c, work):
        try:
            while True:
                item = work.get()
                if item is None:
                    break
                self._dispatch(c, item[0], item[1])
        except (EOFError, OSError):
            pass
        except Exception:
            self._oops()
        finally:
            self._close(c)

    def _oops(self):
        import traceback
        self.stats["errors"] += 1
        print("worker %s: connection dropped after an unexpected error:\n%s" % (
            self.layers, traceback.format_exc()), file=sys.stderr, flush=True)

    def _bw_delay(self, nbytes):
        return nbytes / self.bw if self.bw and nbytes else 0.0

    def _delay(self):
        d = self.hop_delay
        if self.hop_jitter:
            d += self.rng.random() * self.hop_jitter
        if self.stall_prob and self.rng.random() < self.stall_prob:
            d += self.stall
        return d

    def _receipt(self, c, h):
        """Acknowledge RECEIPT of an input (not its computation).  Travels the same artificial
        network as any other reply, but without holding up the reader.  For an input that came
        straight from another worker the receipt goes to the coordinator."""
        r = {"t": "rcpt", "sid": h.get("sid"), "pos": h["pos"], "T": h["T"], "tag": h.get("tag"),
             "epoch": h.get("epoch")}
        if h.get("direct"):
            s = self.sessions.get(h.get("sid"))
            if s is None or s.ctrl is None or not self._may_push(c, s) or h.get("epoch", 0) < s.epoch:
                return
            s.ctrl.send_later(self._delay(), r)
            return

        def send():
            try:
                c.send(r)
            except OSError:
                pass
        d = self._delay()
        if d > 0:
            threading.Timer(d, send).start()
        else:
            send()

    def _beacons(self):
        tick = 0
        while True:
            time.sleep(self.beacon)
            now = time.time()
            for c in list(self.conns):
                b = c.busy_since
                if b is not None and now - b > self.beacon and not c.closed:
                    try:
                        c.send({"t": "busy"})
                    except OSError:
                        pass
            tick += 1
            if self.sec is not None and tick % max(1, int(0.5 / self.beacon)) == 0:
                self._drop_revoked()

    def _drop_revoked(self):
        """Revocation and expiry are checked by TLS only in the handshake, so do it here for
        connections that are already open: close every connection whose certificate has expired
        and, when the revocation list on disk changes, every one whose certificate is on it.
        A changed list (revocations or roles) is also passed on to the connected coordinators:
        whoever fetched it first spreads it, and it is verified by its signature on arrival."""
        now = time.time()
        for c in list(self.conns):
            if c.not_after is not None and now > c.not_after and not c.closed:
                self.stats["expired_closed"] += 1
                c.not_after = None
                try:
                    c.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        try:
            bad = self.sec.revoked_if_changed()
            self.sec.roles._refresh()
        except Exception:
            return
        if bad is not None or self.sec.roles.version != self._roles_seen:
            self._roles_seen = self.sec.roles.version
            try:
                crl, roles = self.sec.lists()
                for c in self._coords():
                    c.send({"t": "lists", "crl": crl, "roles": roles})
            except Exception:
                pass
        if not bad:
            return
        for c in list(self.conns):
            if c.serial in bad and not c.closed:
                self.stats["revoked_closed"] += 1
                try:
                    c.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        for k, link in list(self.links.items()):
            self.links.pop(k, None)             # links re-handshake (and re-check) on next use
            if link.sock is not None:
                try:
                    link.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _goodbye(self):
        self.leaving.wait()
        coords = [c for c in list(self.conns) if c.is_coord and not c.closed]
        for c in coords:
            try:
                c.send({"t": "goodbye"})
            except OSError:
                pass
        end = time.time() + self.grace
        while time.time() < end and any(not (c.released or c.closed) for c in coords):
            time.sleep(0.002)
        os._exit(0)

    # ---- helpers -----------------------------------------------------------------------
    def _sess(self, sid):
        s = self.sessions.get(sid)
        if s is None:
            now = time.time()
            for k in [k for k, v in self.sessions.items() if now - v.used > 120]:
                del self.sessions[k]              # forget sessions nobody has touched for a while
            s = self.sessions[sid] = _Sess(self.engine)
        s.used = time.time()
        return s

    # Secure mode only.  The TLS layer says "this is a member"; these say what a member may do.
    def _coord_ok(self, c):
        """May this peer act as a coordinator here at all?  It must hold the coordinator or
        backup role in the founder's signed role list (so a worker-only device cannot), and be
        on --coordinator-id if that was given."""
        if self.sec is None:
            return True
        if self.coordinators is not None and c.peer not in self.coordinators:
            return False
        return self.sec.has_role(c.peer, "coordinator", "backup")

    def _may_control(self, c, s, h=None):
        """Only a device with the coordinator role that created the session (and the backup
        coordinators it named, which need the backup role) may control it."""
        if self.sec is None:
            return True
        if not self._coord_ok(c):
            self.stats["unauth"] += 1
            return False
        if s.owner is None:
            s.owner = {c.peer}
        if c.peer not in s.owner:
            self.stats["unauth"] += 1
            return False
        if h is not None:
            if h.get("coords"):
                s.owner |= {d for d in h["coords"] if self.sec.has_role(d, "backup", "coordinator")}
            if h.get("peers") is not None:
                s.peers = set(h["peers"])
        return True

    def _may_push(self, c, s):
        """Data straight from another worker is accepted only from the devices the session's
        coordinator listed as workers of this conversation."""
        if self.sec is None:
            return True
        return s.peers is not None and c.peer in s.peers

    def _truncate(self, s, m):
        """Roll the session back so it holds positions [0, m)."""
        if m >= len(s.iids):
            return
        self.stats["rollbacks"] += 1
        try:
            self.engine.rollback(s.state, m)
        except Exception:
            # undo information gone (confirmed away): start empty, the coordinator replays
            self.stats["resets"] += 1
            s.state = self.engine.new_session()
            m = 0
        del s.iids[m:]
        del s.outs[m:]
        self._draft_trim(s, m)
        s.base = min(s.base, m)
        s.ck_full = True                    # the holder's copy no longer continues this state

    def _apply(self, c, s, pos, iids, x, tokens, conf):
        c.busy_since = time.time()
        t0 = time.perf_counter()
        try:
            both = getattr(self.engine, "forward_tokens", None) if tokens else None
            if both is not None:                # OPTIONAL engine method: embed + forward as one call
                out = np.asarray(both(s.state, [int(v) for v in x], pos))
            else:
                hidden = self.engine.embed([int(v) for v in x]) if tokens else x
                out = np.asarray(self.engine.forward(s.state, hidden, pos))
            if "corrupt_out" in BUGS:           # injected fault, tests only: a worker that returns wrong numbers
                out = out.copy()
                out[:, 0] += 1e-3
        finally:
            c.busy_since = None
            self.stats["engine_s"] += time.perf_counter() - t0
        s.iids.extend(iids)
        s.outs.extend(out)                 # rows
        self.stats["steps"] += len(iids)
        if conf is not None and hasattr(self.engine, "confirm"):
            self.engine.confirm(s.state, conf)
        return out

    def _reply(self, h, t, **kw):
        r = {"t": t, "sid": h.get("sid"), "epoch": h.get("epoch"), "tag": h.get("tag")}
        for k in ("pos", "T"):
            if k in h:
                r[k] = h[k]
        if h.get("iids"):
            r["i0"], r["i1"] = h["iids"][0], h["iids"][-1]
        if "chk" in h:
            r["chk"] = h["chk"]     # spot check: the coordinator matches the answer by this
        if h.get("direct"):
            r["u"] = 1          # unsolicited: the coordinator did not send the message this answers
        r.update(kw)
        return r

    def _tx(self, c, h, r, payload=b"", out=False):
        """Send a reply.  Direct-mode traffic goes through the connection's delay queue (the
        artificial link delay must not block the compute thread, which also has to push);
        relayed traffic keeps the original behaviour: only "out" is delayed, and it blocks."""
        if h.get("dm") or h.get("direct"):
            c.send_later(self._delay(), r, payload)
        else:
            if out:
                self._net_delay()
            c.send(r, payload)

    def _out(self, c, h, s, pos, T, delay=True):
        """Reply with the output of positions [pos, pos+T) in the form the caller wants."""
        want = h.get("want")
        if not want:
            self._tx(c, h, self._reply(h, "ack", len=len(s.iids)))
            return
        ids = dict(pos=pos, T=T, i0=s.iids[pos], i1=s.iids[pos + T - 1])
        if want == "push":                      # direct path: the output goes to the next slice
            self._push(h, s, pos, T)
            self._tx(c, h, self._reply(h, "out", len=len(s.iids), want=want, **ids))
            return
        rows = np.stack(s.outs[pos:pos + T])
        t0 = time.perf_counter()
        if want == "argmax":                    # last slice: token id of the last position only
            rows = np.argmax(np.asarray(self.engine.unembed(rows[-1:])), axis=-1).astype(np.int64)
            self.stats["unembed_s"] += time.perf_counter() - t0
            s.top = (pos + T - 1, int(rows[-1]))
        elif want == "logits":
            rows = np.asarray(self.engine.unembed(rows))
            self.stats["unembed_s"] += time.perf_counter() - t0
            s.top = (pos + T - 1, int(np.argmax(rows[-1])))
        elif isinstance(want, str) and want.startswith("topk:"):
            # sampling without shipping the vocabulary (wire version 2): the K most likely token
            # ids of the last position and their logits, float32 [2, K]: a few hundred bytes.
            # The coordinator draws the token from these (text.pick_token_top_k).
            tid, lg = top_k_of(np.asarray(self.engine.unembed(rows[-1:]))[-1], int(want.split(":", 1)[1]))
            rows = np.stack([tid.astype(np.float32), lg])
            self.stats["unembed_s"] += time.perf_counter() - t0
            s.top = (pos + T - 1, int(tid[0]))
        meta, payload = wire.pack(rows)
        r = self._reply(h, "out", len=len(s.iids), want=want, **dict(ids, **meta))
        self._tx(c, h, r, payload, out=delay)

    # ---- drafts for speculation (additive; nothing here can change a token) ---------------
    def _draft_trim(self, s, m):
        """The session now holds positions [0, m): forget what was noted about later ones.  The
        head's step for position m-1 was fed the token at position m, which may now change."""
        for k in [k for k in s.tk if k >= m]:
            del s.tk[k]
        if s.top is not None and s.top[0] >= m:
            s.top = None
        keep = max(0, m - 1)
        if len(s.dn_tok) > keep:
            del s.dn_tok[keep:]
            trim = getattr(self.engine, "draft_trim", None)
            if trim is not None:
                try:
                    trim(s.state, keep)
                except Exception:
                    s.dn_tok = []
                    self.stats["draft_errors"] = self.stats.get("draft_errors", 0) + 1

    def _hint(self, c, h, s, pos, T):
        """After the reply for [pos, pos+T) has been sent: propose a token for the coordinator's
        pipelined speculation and send it as an unsolicited "hint".  It is computed after the
        reply so that the token itself is never held back by it; a failure here is counted and
        otherwise ignored (a missing hint only means the chain does not speculate).

          dnk="lens"  any slice: the engine's draft_exit() on this slice's own output of the last
                      position: a guess for the token at index pos+T (hint.at).
          dnk="mtp"   last slice: the engine's multi-token head.  It is fed, for every position
                      j, the hidden state of j and the token at j+1, and proposes the token at
                      j+2.  The tokens of earlier positions come in "tok"; the newest is the most
                      likely token of the output just sent (s.top).  If the coordinator then
                      samples another one, the next "tok" says so and that step is redone."""
        eng = self.engine
        last = pos + T - 1
        for i, t in enumerate(h.get("tok") or ()):
            s.tk[pos + i] = int(t)
        k = int(h.get("dn") or 0)
        t0 = time.perf_counter()
        try:
            r = None
            if h.get("dnk") == "lens" and k:
                ids, lg = eng.draft_exit(np.asarray(s.outs[last])[None], k)
                r = dict(kind="lens", at=last + 1)
            elif h.get("dnk") == "mtp" or (h.get("tok") and s.dn_tok):
                for j, t in enumerate(s.dn_tok):            # a step fed with a token that was not chosen
                    if s.tk.get(j + 1, t) != t:
                        del s.dn_tok[j:]
                        eng.draft_trim(s.state, j)
                        break
                if not k or s.top is None or s.top[0] != last:
                    return
                j = len(s.dn_tok)
                if j < last:                                # catch up (the prompt, a replay)
                    if j < s.base or any((i + 1) not in s.tk for i in range(j, last)):
                        return
                    toks = [s.tk[i + 1] for i in range(j, last)]
                    eng.draft_feed(s.state, j, np.stack(s.outs[j:last]), toks)
                    s.dn_tok.extend(toks)
                elif j > last:
                    del s.dn_tok[last:]
                    eng.draft_trim(s.state, last)
                cand = s.top[1]
                ids, lg = eng.draft_next(s.state, last, np.asarray(s.outs[last]), cand, k)
                s.dn_tok.append(cand)
                r = dict(kind="mtp", at=last + 2, cand=cand)
            if r is None:
                return
            r.update(t="hint", sid=h.get("sid"), epoch=h.get("epoch"), tag=h.get("tag"), u=1, i1=s.iids[last],
                     ids=[int(v) for v in np.asarray(ids).reshape(-1)],
                     lg=[float(v) for v in np.asarray(lg).reshape(-1)] if lg is not None else None)
        except Exception:
            self.stats["draft_errors"] = self.stats.get("draft_errors", 0) + 1
            if self.stats["draft_errors"] <= 3:
                import traceback
                print("worker %s: draft failed (no hint sent):\n%s" % (self.layers, traceback.format_exc()),
                      file=sys.stderr, flush=True)
            return
        finally:
            self.stats["draft_s"] = self.stats.get("draft_s", 0.0) + time.perf_counter() - t0
            self.stats["draft_n"] = self.stats.get("draft_n", 0) + 1
        d = self._delay()
        if d > 0:
            c.send_later(d, r)          # the artificial link, without blocking the next step
        else:
            c.send(r)

    def _link(self, dest):
        key = (dest[0], dest[1], dest[3] if len(dest) > 3 else None)
        link = self.links.get(key)
        if link is None:
            link = self.links[key] = _Link(self, (dest[0], dest[1]), key[2])
        return link

    def _push(self, h, s, pos, T):
        """Send the output of [pos, pos+T) to the next slice's primary (which pushes onward along
        the rest of the route) and to its standby (same input, no route)."""
        route = h.get("route") or []
        if not route:
            return
        hop, rest = route[0], route[1:]
        meta, payload = wire.pack(np.stack(s.outs[pos:pos + T]))
        base = dict({"t": "fwd", "sid": h["sid"], "epoch": h["epoch"], "pos": pos, "T": T,
                     "iids": s.iids[pos:pos + T], "kind": "hidden", "conf": h.get("conf"),
                     "direct": True}, **meta)
        d = self._delay()
        if hop.get("p"):
            self.stats["pushes"] += 1
            self._link(hop["p"]).put(d, dict(base, tag=hop["p"][2], want=hop["want"], route=rest), payload)
        if hop.get("s"):
            self.stats["pushes"] += 1
            self._link(hop["s"]).put(d, dict(base, tag=hop["s"][2], rcpt=bool(hop.get("rcpt"))), payload)

    def _net_delay(self):
        """Artificial slow network on the reply hop (blocking: the worker waits it out)."""
        d = self._delay()
        if d > 0:
            time.sleep(d)

    # ---- dispatch ----------------------------------------------------------------------
    def _dispatch(self, c, h, payload):
        t = h["t"]
        if t == "hello":
            if not self._coord_ok(c):
                self.stats["unauth"] += 1
                raise EOFError("not an allowed coordinator")
            bad = wire.check_version(h.get("v"), "the coordinator", older_ok=True)
            if bad:                         # say why, then hang up: never guess at another format
                print("worker %s: %s" % (self.layers, bad), file=sys.stderr, flush=True)
                c.send({"t": "hello_nak", "why": bad, "v": wire.VERSION})
                raise EOFError(bad)
            c.is_coord = True
            eng = self.engine
            c.send({"t": "hello_ack", "layers": self.layers, "pid": os.getpid(), "v": wire.VERSION,
                    "n_layers": eng.n_layers if eng else None,
                    "hidden": eng.hidden_size if eng else None,
                    "vocab": eng.vocab_size if eng else None,
                    "device": self.sec.device_id if self.sec is not None else None,
                    "standby": self.standby_flag, "leaving": self.leaving.is_set(),
                    "replay_exact": bool(getattr(eng, "replay_exact", False)) if eng else None,
                    "floating": self.floating, "intake": self.intake, "guard": dict(self.guard),
                    "draft": eng.draft_caps() if eng is not None and hasattr(eng, "draft_caps") else None,
                    "slice_bytes": self.slice_bytes()})
            return
        if t == "ping":
            c.send({"t": "pong"})
            return
        if t == "lists":                 # signed revocation / role lists passed on by a peer
            if self.sec is not None and self.sec.install_lists(h.get("crl"), h.get("roles")):
                self.stats["lists_in"] += 1
            return
        if t in ("bye_ack", "net", "load", "stats") and not self._coord_ok(c):
            self.stats["unauth"] += 1    # control and harness messages: coordinators only
            raise EOFError("not an allowed coordinator")
        if t == "bye_ack":
            c.released = True
            return
        if t == "net":                   # harness: change the artificial network of this worker
            self.hop_delay, self.hop_jitter = h.get("delay_ms", 0) / 1e3, h.get("jitter_ms", 0) / 1e3
            self.stall_prob, self.stall = h.get("stall_prob", 0), h.get("stall_ms", 0) / 1e3
            self.nack_prob = h.get("nack_prob", 0)       # refuse a forward now and then (forces a resync)
            self.in_delay = h.get("in_delay_ms", 0) / 1e3
            self.bw = h.get("bw_mbps", 0) * 1e6 / 8.0
            self.rb_link = bool(h.get("rb_link"))       # a rollback and its ack travel the artificial link too
            self.rng = random.Random(h.get("seed", 0))
            c.send({"t": "net_ack"})
            return
        if t == "load":
            with self.lock:
                want = list(h["layers"])
                # a floating spare (re)loads whatever it is told, dropping what it held for another
                # slice; a worker with a home slice only ever holds that one.  Not while the owner
                # guard has paused intake.
                if self.layers != want and self.floating and self.intake:
                    c.busy_since = time.time()
                    try:
                        if self.engine is not None:
                            self.engine = None
                            self.sessions.clear()
                        self._ctl(ev="slice_bytes", bytes=int(self.slice_bytes_hint or 0))
                        self._load(want)
                        self._ctl(ev="slice_bytes", bytes=self.slice_bytes())
                    finally:
                        c.busy_since = None
                ok = self.layers == want
                eng = self.engine
                c.send({"t": "load_ack", "ok": ok, "layers": self.layers, "tag": h.get("tag"),
                        "n_layers": eng.n_layers if eng else None, "hidden": eng.hidden_size if eng else None,
                        "vocab": eng.vocab_size if eng else None,
                        "replay_exact": bool(getattr(eng, "replay_exact", False)) if eng else None,
                        "why": None if ok else (
                            "intake paused" if not self.intake else "holds another slice")})
            return
        if t == "stats":
            with self.lock:
                st = dict(self.stats)
                s = self.sessions.get(h.get("sid"))
                st["len"] = len(s.iids) if s else 0
                st["state_nbytes"] = int(self.engine.state_nbytes(s.state)) if s and self.engine else 0
                st["outbuf_nbytes"] = int(sum(o.nbytes for o in s.outs if o is not None)) if s else 0
                st["sessions"] = len(self.sessions)
                st["held"] = len(self.held)
                st["held_nbytes"] = int(sum(k.nbytes() for k in self.held.values()))
            c.send({"t": "stats_ack", "stats": st, "tag": h.get("tag"), "guard": self._guard_msg()})
            return
        if t in ("ck_open", "ck_put", "ck_get", "ck_drop"):
            return self._holder(c, t, h, payload)
        direct = bool(h.get("direct"))
        if self.engine is None:
            if not direct:
                c.send(self._reply(h, "nack", why="no engine", len=0))
            return
        if t == "pull":
            return self._pull(c, h)
        with self.lock:
            if self.engine is None and t not in ("drop", "getout"):     # unloaded a moment ago
                if not direct:
                    c.send(self._reply(h, "nack", why="no engine", len=0))
                return
            if t == "drop":
                s = self.sessions.get(h["sid"])
                if s is not None and self._may_control(c, s):
                    self.sessions.pop(h["sid"], None)
                return
            if t == "getout":
                return self._getout(c, h)
            if direct:
                # Data from another worker.  Answers go to the coordinator, never back upstream.
                s = self.sessions.get(h["sid"]) if self.sec is not None else self._sess(h["sid"])
                if s is None or not self._may_push(c, s) or t != "fwd":
                    self.stats["unauth"] += 1
                    return
                if h["epoch"] < s.epoch and "no_epoch_fence" not in BUGS:
                    self.stats["stale"] += 1             # an old layout's push: dropped, not answered
                    return
                s.epoch = max(s.epoch, h["epoch"])
                s.used = time.time()
                self.stats["direct_in"] += 1
                rc = s.ctrl if s.ctrl is not None and not s.ctrl.closed else _NULL
                self._fwd(rc, h, payload, s)
                return
            if not self.intake and h["sid"] not in self.sessions:
                self.stats["intake_refused"] += 1
                c.send(self._reply(h, "nack", why="intake paused", len=0))
                return
            s = self._sess(h["sid"])
            if not self._may_control(c, s, h):
                if not s.iids and s.owner is None:
                    self.sessions.pop(h["sid"], None)        # leave no empty session behind for a stranger
                c.send(self._reply(h, "nack", why="not this session's coordinator", len=0))
                return
            if h["epoch"] < s.epoch and "no_epoch_fence" not in BUGS:
                self.stats["stale"] += 1
                c.send(self._reply(h, "stale", len=len(s.iids), cur=s.epoch))
                return
            s.epoch = max(s.epoch, h["epoch"])
            if c.is_coord:
                s.ctrl = c
            if t == "sync":
                iids = h["iids"]
                extra = {}
                if not s.iids and iids and (h.get("ck") or {}).get("src"):
                    extra = self._restore(c, s, h)        # nothing held: try the checkpoint holder first
                m = 0
                n = min(len(iids), len(s.iids))
                while m < n and iids[m] == s.iids[m]:
                    m += 1
                was = len(s.iids)
                self._truncate(s, m)
                c.send(self._reply(h, "sync_ack", len=len(s.iids), was=was, keep=m, **extra))
            elif t == "peers":
                pass                                  # the lists were taken by _may_control above
            elif t == "role":
                c.send(self._reply(h, "ack", len=len(s.iids)))
            elif t == "rollback":
                was = len(s.iids)
                rb_link = getattr(self, "rb_link", False)
                if rb_link and self.in_delay:
                    time.sleep(self.in_delay)
                self._truncate(s, h["pos"])
                if rb_link:
                    self._net_delay()
                c.send(self._reply(h, "rb_ack", len=len(s.iids), was=was, keep=h["pos"]))
            elif t == "fwd":
                self._fwd(c, h, payload, s)
            elif t == "get":
                pos, T, iids = h["pos"], h["T"], h["iids"]
                if pos + T <= len(s.iids) and s.iids[pos:pos + T] == iids and pos >= s.base:
                    self._out(c, h, s, pos, T)
                else:
                    self.stats["nacks"] += 1
                    self._tx(c, h, self._reply(h, "nack", why="get: not held", len=len(s.iids)))
            else:
                c.send(self._reply(h, "nack", why="unknown message " + t, len=len(s.iids)))

    def _fwd(self, c, h, payload, s):
        pos, T, iids = h["pos"], h["T"], h["iids"]
        L = len(s.iids)
        if self.nack_prob and self.rng.random() < self.nack_prob:
            self.stats["nacks"] += 1               # fault injection: behave as if the message was unusable
            self._tx(c, h, self._reply(h, "nack", why="injected", len=L))
            return
        if pos + T <= L:
            if pos < s.base and s.iids[pos:pos + T] == iids:
                # held, but restored from a snapshot: the output rows of these positions are not here
                self.stats["nacks"] += 1
                self._tx(c, h, self._reply(h, "ack" if not h.get("want") else "nack", why="no output kept", len=L))
            elif s.iids[pos:pos + T] == iids or "pos_only_dedupe" in BUGS:
                self.stats["dups"] += 1            # duplicate delivery: answer from the buffer, do not recompute
                self._out(c, h, s, pos, T)
            else:
                self.stats["nacks"] += 1
                self._tx(c, h, self._reply(h, "nack", why="conflict", len=L))
        elif pos == L:
            x = wire.unpack(h, payload)
            self._apply(c, s, pos, iids, x, h.get("kind") == "tokens", h.get("conf"))
            self._out(c, h, s, pos, T)
            if h.get("ck"):
                self._ck_push(s, h, pos, iids, x)
            if h.get("dn") or h.get("tok"):
                self._hint(c, h, s, pos, T)
        elif pos < L and s.iids[pos:L] == iids[:L - pos]:
            # holds the first part already (same input ids): apply only the rest
            x = wire.unpack(h, payload)
            self._apply(c, s, L, iids[L - pos:], x[L - pos:], h.get("kind") == "tokens", h.get("conf"))
            self._out(c, h, s, pos, T)
            if h.get("ck"):
                self._ck_push(s, h, L, iids[L - pos:], x[L - pos:])
        else:
            self.stats["nacks"] += 1
            self._tx(c, h, self._reply(h, "nack", why="gap" if pos > L else "overlap", len=L))

    # ---- checkpoints: the primary's side ---------------------------------------------------
    def _ck_push(self, s, h, pos, iids, x):
        """Send the holder the input just applied and, every n positions, the state.  Runs after
        the output has been sent; the holder never delays a token (the coordinator holds the same
        inputs, so nothing depends on the holder having them: it only makes recovery shorter)."""
        ck = h["ck"]
        dst = ck.get("dst")
        if not dst:
            return
        key = (dst[0], dst[1], dst[2] if len(dst) > 2 else None)
        link = self._link([dst[0], dst[1], 0, key[2]])
        if s.ck_dst != key or link.failed:
            s.ck_dst, s.ck_full, link.failed = key, True, False     # a new holder, or one that missed something
        base = {"t": "ck_put", "sid": h["sid"], "slice": ck["slice"], "epoch": h["epoch"]}
        L = len(s.iids)
        can_snap = hasattr(self.engine, "export_state")
        if s.ck_full:
            if not ck.get("live"):
                return                  # still catching up: the first complete snapshot goes out when level
            if can_snap:
                fx, ap = self.engine.export_state(s.state, 0)
                link.put(self._delay(), dict(base, what="snap", pos=L, since=0, full=True, iids=s.iids[:L],
                                             fixed=len(fx)), fx + ap)
                self.stats["ck_snaps"] += 1
                self.stats["ck_bytes_full"] += len(fx) + len(ap)
                s.ck_full, s.ck_pos = False, L
                return
            if pos != 0:
                return                  # no snapshots and the log would not start at 0: nothing useful to send
            link.put(self._delay(), dict(base, what="snap", pos=0, since=0, full=True, iids=[], fixed=0), b"")
            s.ck_full, s.ck_pos = False, 0
        meta, payload = wire.pack(np.asarray(x))
        link.put(self._delay(), dict(base, what="log", pos=pos, T=len(iids), iids=list(iids),
                                     kind=h.get("kind"), **meta), payload)
        self.stats["ck_logs"] += 1
        self.stats["ck_bytes_out"] += len(payload)
        if can_snap and L - s.ck_pos >= max(1, int(ck.get("n") or 1)):
            fx, ap = self.engine.export_state(s.state, s.ck_pos)
            link.put(self._delay(), dict(base, what="snap", pos=L, since=s.ck_pos, full=False,
                                         iids=s.iids[s.ck_pos:L], fixed=len(fx)), fx + ap)
            self.stats["ck_snaps"] += 1
            self.stats["ck_bytes_out"] += len(fx) + len(ap)
            s.ck_pos = L

    def _restore(self, c, s, h):
        """Session is empty and the coordinator named a checkpoint holder: fetch the snapshot and
        the logged calls after it, and rebuild.  Only what agrees with the coordinator's input
        ids is used; anything else (holder gone, empty, stale after an edit) leaves the session
        empty and the coordinator replays from its own log.  Returns fields for the sync_ack."""
        ck, want = h["ck"], h["iids"]
        src = ck["src"]
        t0 = time.time()
        c.busy_since = t0
        try:
            sock = self._connect((src[0], src[1]), src[2] if len(src) > 2 else None, timeout=2.0)
            try:
                sock.settimeout(ck.get("timeout", 5.0))
                wire.send_msg(sock, {"t": "ck_get", "sid": h["sid"], "slice": ck["slice"]})
                rh, payload = wire.recv_msg(sock)
            finally:
                sock.close()
            if rh.get("t") != "ck":
                return {"restored": -1}
            payload = bytes(payload)
            p, hi = rh["snap_pos"], rh["iids"]
            if p > len(want) or hi[:p] != want[:p]:
                return {"restored": -1}                 # the snapshot is of a history that was edited away
            at = rh["fixed"]
            fixed = payload[:at]
            parts = []
            for n in rh["parts"]:
                parts.append(payload[at:at + n])
                at += n
            if p > 0:
                s.state = self.engine.import_state(fixed, parts)
                s.iids = list(hi[:p])
                s.outs = [None] * p
                s.base = p
            calls = []
            for pos, T, kind, dtype, shape, n in rh["log"]:
                x = np.frombuffer(payload[at:at + n], dtype=np.dtype(dtype)).reshape(shape)
                at += n
                calls.append((pos, T, kind, x))
            tail = 0
            group = []

            def flush():
                if group:
                    pos0, kind = group[0][0], group[0][2]
                    xs = np.concatenate([g[3] for g in group])
                    self._apply(c, s, pos0, want[pos0:pos0 + len(xs)], xs, kind == "tokens", None)
                    del group[:]
            for pos, T, kind, x in calls:
                nxt = len(s.iids) + sum(g[1] for g in group)
                if pos != nxt or pos + T > len(want) or hi[pos:pos + T] != want[pos:pos + T]:
                    break
                if ck.get("tail") == "batch" and (not group or group[0][2] == kind):
                    group.append((pos, T, kind, x))     # one big call: fast, not exact on every engine
                else:
                    flush()
                    group.append((pos, T, kind, x))
                    if ck.get("tail") != "batch":
                        flush()                         # the same calls the primary made: exact
                tail += T
            flush()
            ms = (time.time() - t0) * 1e3
            self.stats["restores"] += 1
            self.stats["restored_pos"], self.stats["restored_tail"] = p, tail
            self.stats["restore_ms"], self.stats["restore_bytes"] = ms, len(payload)
            return {"restored": p, "tail": tail, "restore_ms": ms, "restore_bytes": len(payload)}
        except Exception:
            s.state = self.engine.new_session()
            s.iids, s.outs, s.base = [], [], 0
            return {"restored": -1}
        finally:
            c.busy_since = None

    # ---- checkpoints: the holder's side ---------------------------------------------------
    def _holder(self, c, t, h, payload):
        key = (h.get("sid"), h.get("slice"))
        with self.lock:
            k = self.held.get(key)
            if t == "ck_open":                      # from the coordinator
                if not self._coord_ok(c):
                    self.stats["unauth"] += 1
                    return
                if k is None:
                    now = time.time()
                    for old in [a for a, v in self.held.items() if now - v.used > 600]:
                        del self.held[old]
                    k = self.held[key] = _Ck()
                    k.coords = {c.peer}
                elif self.sec is not None and c.peer not in k.coords:
                    self.stats["unauth"] += 1       # another coordinator's conversation
                    return
                k.peers = set(h.get("peers") or [])
                k.coords |= {d for d in (h.get("coords") or []) if self.sec is None
                             or self.sec.has_role(d, "backup", "coordinator")}
                k.used = time.time()
                return
            if t == "ck_drop":
                if k is not None and (self.sec is None or c.peer in k.coords):
                    del self.held[key]
                return
            if k is None or (self.sec is not None and c.peer not in (k.peers or ()) and c.peer not in k.coords):
                self.stats["unauth"] += 1 if self.sec is not None else 0
                if t == "ck_get":
                    c.send({"t": "nack", "why": "nothing held"})
                return
            k.used = time.time()
            if t == "ck_get":
                self.stats["ck_served"] += 1
                hdr = {"t": "ck", "snap_pos": k.snap_pos, "iids": k.iids[:k.end], "fixed": len(k.fixed),
                       "parts": [len(p) for p in k.parts],
                       "log": [[e[0], e[1], e[2], e[3], e[4], len(e[5])] for e in k.log]}
                body = k.fixed + b"".join(k.parts) + b"".join(e[5] for e in k.log)
            else:
                hdr = None
                if h.get("epoch", 0) < k.epoch:
                    self.stats["ck_rejected"] += 1          # an older primary still talking
                    return
                self.stats["ck_in"] += 1
                payload = bytes(payload)
                if h["what"] == "snap":
                    p, q = h["pos"], h["since"]
                    fn = h.get("fixed", 0)
                    if h.get("full"):
                        k.fixed, k.parts = payload[:fn], ([payload[fn:]] if p else [])
                        k.snap_pos, k.iids, k.log, k.end = p, list(h["iids"]), [], p
                        k.epoch = h.get("epoch", 0)
                    elif q == k.snap_pos and p <= k.end and k.iids[q:p] == h["iids"] and (k.parts or q == 0):
                        k.fixed = payload[:fn]
                        k.parts.append(payload[fn:])
                        k.snap_pos = p
                        k.log = [e for e in k.log if e[0] >= p]
                    else:
                        self.stats["ck_rejected"] += 1
                else:
                    pos, T = h["pos"], h["T"]
                    if pos == k.end:
                        k.log.append((pos, T, h.get("kind"), h["dtype"], h["shape"], payload))
                        k.iids.extend(h["iids"])
                        k.end = pos + T
                    else:
                        self.stats["ck_rejected"] += 1      # a gap or a repeat: useless until the next full snapshot
                return
        d = self._delay() + self._bw_delay(len(body))        # the artificial link, without holding the lock
        if d > 0:
            time.sleep(d)
        c.send(hdr, body)

    def _getout(self, c, h):
        s = self.sessions.get(h["sid"])
        a, b = h["a"], h["b"]
        if s is not None and self.sec is not None and not (
                c.peer in (s.owner or ()) or c.peer in (s.peers or ())):
            self.stats["unauth"] += 1
            s = None
        if s is None or b > len(s.iids) or s.iids[a:b] != h["iids"] or a < s.base:
            c.send({"t": "nack", "why": "getout: not held"})
            return
        self.stats["served"] += b - a
        meta, payload = wire.pack(np.stack(s.outs[a:b]))
        c.send(dict({"t": "outs"}, **meta), payload)

    def _pull(self, c, h):
        """Make sure this session holds positions [a,b) with the given input ids, fetching what is
        missing straight from the upstream neighbour's output buffer; then, if asked ("want"),
        deliver the output of [a,b).  Positions already held (same ids) are skipped, so the
        message is safe to repeat and safe to race with a direct push of the same positions."""
        a, b, iids = h["a"], h["b"], h["iids"]
        with self.lock:
            if self.engine is None:
                c.send(self._reply(h, "nack", why="no engine", len=0))
                return
            if not self.intake and h["sid"] not in self.sessions:
                self.stats["intake_refused"] += 1
                c.send(self._reply(h, "nack", why="intake paused", len=0))
                return
            s = self._sess(h["sid"])
            if not self._may_control(c, s, h):
                c.send(self._reply(h, "nack", why="not this session's coordinator", len=0))
                return
            if h["epoch"] < s.epoch and "no_epoch_fence" not in BUGS:
                c.send(self._reply(h, "stale", len=len(s.iids), cur=s.epoch))
                return
            s.epoch = max(s.epoch, h["epoch"])
            if c.is_coord:
                s.ctrl = c
            L = len(s.iids)
            k = min(L, b) - a                      # positions of [a,b) already held
            if k < 0 or s.iids[a:a + k] != iids[:k]:
                self.stats["nacks"] += 1
                self._tx(c, h, self._reply(h, "nack", why="pull: position", len=L))
                return
        lo = a + k
        x = None
        if lo < b:
            c.busy_since = time.time()
            try:
                src = h["src"]
                sock = self._connect((src[0], src[1]), src[2] if len(src) > 2 else None, timeout=2.0)
                try:
                    sock.settimeout(h.get("timeout", 5.0))
                    wire.send_msg(sock, {"t": "getout", "sid": h["sid"], "a": lo, "b": b, "iids": iids[k:]})
                    rh, payload = wire.recv_msg(sock)
                    if rh["t"] == "outs":
                        x = wire.unpack(rh, payload)
                finally:
                    sock.close()
            except Exception:
                x = None
            if x is None:
                c.busy_since = None
                with self.lock:
                    self.stats["nacks"] += 1
                    cur = self.sessions.get(h["sid"])
                    self._tx(c, h, self._reply(h, "nack", why="pull: source failed",
                                               len=len(cur.iids) if cur else 0))
                return
        with self.lock:
            if self.engine is None:
                c.busy_since = None
                c.send(self._reply(h, "nack", why="no engine", len=0))
                return
            s = self._sess(h["sid"])
            L = len(s.iids)
            if lo < b:
                # the session may have moved while the lock was released (a push arrived, or a rollback)
                if L < lo or s.iids[lo:min(L, b)] != iids[k:k + min(L, b) - lo]:
                    c.busy_since = None
                    self.stats["nacks"] += 1
                    self._tx(c, h, self._reply(h, "nack", why="pull: position moved", len=L))
                    return
                if L < b:
                    self.stats["pulls"] += b - L
                    self._apply(c, s, L, iids[L - a:], x[L - lo:], False, None)
            elif L < b or s.iids[a:b] != iids:
                self.stats["nacks"] += 1
                self._tx(c, h, self._reply(h, "nack", why="pull: position moved", len=L))
                return
            c.busy_since = None
            if h.get("want"):
                self._out(c, h, s, a, b - a)
            else:
                self._tx(c, h, self._reply(h, "ack", len=len(s.iids)))


def main(args):
    from .engine import load_engine_class
    layers = None
    if args.layers:
        a, _, b = args.layers.partition(":")
        layers = [int(a), int(b) if b else None]
    sec = None
    if getattr(args, "secure", False) or getattr(args, "net_home", None):
        from .secure import Sec
        sec = Sec(args.net_home, args.network)
        if getattr(args, "crl_sync_s", 0):
            sec.start_maintain(args.crl_sync_s)   # revocation + role lists, certificate renewal
    coords = [x for x in (getattr(args, "coordinator_id", None) or "").split(",") if x]
    w = Worker(args.port, load_engine_class(args.engine, args.engine_module), args.model, layers,
               host=args.host, load_delay_ms=args.load_delay_ms, grace_ms=args.grace_ms,
               standby=args.standby, hop_delay_ms=args.hop_delay_ms, hop_jitter_ms=args.hop_jitter_ms,
               stall_prob=args.stall_prob, stall_ms=args.stall_ms, net_seed=args.net_seed,
               in_delay_ms=getattr(args, "in_delay_ms", 0), sec=sec, coordinators=coords or None,
               start_unloaded=getattr(args, "start_unloaded", False),
               slice_bytes=getattr(args, "slice_bytes", None))
    if getattr(args, "ctl_stdin", False):
        w.ctl_stdin()
    try:
        w.serve()
    except KeyboardInterrupt:
        sys.exit(0)
