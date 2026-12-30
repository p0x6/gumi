"""The chain as the beta runs it: swarmchain's Coordinator with three additions.

  dialler     connections to workers are made by a callback, so the same coordinator works
              whether it can dial a worker or the worker had to dial in (reverse attach)
  top-k       sampling in the coordinator from the K most likely tokens the last slice sends
              (greedy keeps asking for the single token)
  NeedReplan  raised out of the event loop when a slice has nobody left who could hold it,
              so the service can lay the model out again instead of waiting for a time-out
"""
import time

import numpy as np

from . import home

home.add_paths()
from swarmchain import wire                                # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg, Hang, Superseded   # noqa: E402,F401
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


class ChainCoordinator(Coordinator):
    def __init__(self, chain, standbys=(), spares=(), cfg=None, sec=None, log=None, dialer=None,
                 fits=None, top_k=64, grace_s=3.0):
        self._dialer = dialer
        self._fits = fits               # fits(rep, layers) -> may this worker be told to load them?
        self.top_k = int(top_k)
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
        return self._dialer(tuple(addr), timeout)

    # ---- messages on the chain's own connections, per worker: [sent, received]
    def _send(self, rep, hdr, payload=b"", expect=True):
        self.frames.setdefault(rep.addr, [0, 0])[0] += 1
        return super()._send(rep, hdr, payload, expect)

    def _handle(self, ev):
        if ev[0] == "msg":
            rep = self.by_conn.get(ev[1])
            if rep is not None:
                self.frames.setdefault(rep.addr, [0, 0])[1] += 1
        return super()._handle(ev)

    # ---- who may be given a slice
    def _candidates(self, s):
        c = super()._candidates(s)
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
                if P.leaving and s.standby is None and not self._candidates(s):
                    raise NeedReplan("the Mac holding layers %d–%d is leaving and nothing else holds them" % (
                        s.layers[0], s.layers[1]), device=dev_of(P.addr), leaving=True)
                continue
            since = self._holes.setdefault(s.idx, now)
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
