#!/usr/bin/env python3
"""Moving layers between slices (gumichain/reslice.py) on the stand-in engine and on the MLX
engine over the numpy fake of MLX.  Everything is compared bit for bit with a run that never moved.
Says nothing about real MLX: for that, `./gumi reslice-test` on a Mac.

    python3 tests/test_reslice.py [--seeds 12]
"""
import argparse
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.dirname(HERE)
sys.path[:0] = [PROTO, os.path.join(PROTO, "engines")]
import numpy as np  # noqa: E402
from gumichain import reslice as R  # noqa: E402

GONE = (KeyError, RuntimeError)      # what the two engines raise for a position they cannot restore


class Boom(Exception):
    pass


def tag(conv, pos, epoch=3):
    """A state_tag for `pos` made-up tokens."""
    return R.state_tag(conv, epoch, [7] * pos)


def eq(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


class Suite:
    def __init__(self, kind, tmp, seeds):
        self.kind, self.seeds, self.passed, self.failed = kind, seeds, 0, 0
        if kind == "standin":
            from gumichain.engine import StandInEngine
            self.cls, self.path, self.n = StandInEngine, "standin:layers=8,d=32,heads=4,vocab=97,mlp=48", 8
        else:
            sys.path.insert(0, os.path.join(PROTO, "engines", "fake_mlx"))
            from fake_model import make_fake_model
            from mlx_engine import Engine
            self.cls, self.n = Engine, 8
            self.path = make_fake_model(os.path.join(tmp, kind), kind, layers=8, hidden=16, mtp=kind == "hybrid")
        self.mlx = kind != "standin"
        self.rec = kind != "plain"

    def check(self, name, ok, extra=""):
        self.passed += bool(ok)
        self.failed += not ok
        print("  %s %s %s" % ("PASS" if ok else "FAIL", name, extra), flush=True)

    def raises(self, exc, fn, *a, **k):
        try:
            fn(*a, **k)
        except exc as e:
            return e
        except Exception as e:
            print("    unexpected %s: %s" % (type(e).__name__, e))
        return None

    def eng(self, a, b, **kw):
        return self.cls(self.path, a, b, **(kw if self.mlx else {}))

    # ---------------------------------------------------------------- a chain that can move
    def chain(self, cuts, **kw):
        return Chain(self, cuts, **kw)

    # ---------------------------------------------------------------- tests
    def t_chain_fuzz(self):
        """Neighbours hand 1-3 layers back and forth while several conversations step and roll back."""
        bad = moves = rolls = replays = 0
        for seed in range(self.seeds):
            rng = random.Random(seed)
            kw = dict(max_snapshots=3, anchor_interval=8, max_anchors=2)
            c, ref = self.chain([0, 3, 5, 8], **kw), self.chain([0, 3, 5, 8], **kw)
            for sid in range(3):
                c.open(sid), ref.open(sid)
            toks = {sid: [] for sid in range(3)}
            for _ in range(60):
                x, sid = rng.random(), rng.randrange(3)
                if x < 0.2:
                    i, k = rng.randrange(2), rng.choice([1, 1, 2, 3]) * rng.choice([1, -1])
                    if c.cuts[i] < c.cuts[i + 1] + k < c.cuts[i + 2]:
                        c.move(i, k, rng.choice(["load_first", "free_first"]))
                        moves += 1
                elif x < 0.35 and toks[sid]:
                    p = max(0, len(toks[sid]) - rng.choice([1, 1, 2, 3, 6, 15]))
                    rolls += 1
                    del toks[sid][p:]
                    ref.rollback(sid, p)
                    try:
                        c.rollback(sid, p)
                    except GONE:              # what a worker does: start over from the input log
                        replays += 1
                        c.open(sid)
                        if p:
                            c.step(sid, toks[sid], 0)
                else:
                    new = [rng.randrange(97) for _ in range(rng.choice([1, 1, 1, 4]))]
                    a = c.step(sid, new, len(toks[sid]))
                    b = ref.step(sid, new, len(toks[sid]))
                    toks[sid] += new
                    bad += not all(eq(p, q) for p, q in zip(a, b))
        self.check("chain fuzz: outputs and logits equal an unmoved run, bit for bit", bad == 0 and moves > self.seeds,
                   "(%d moves, %d rollbacks of which %d had to replay from the start, %d wrong)"
                   % (moves, rolls, replays, bad))

    def t_window_fuzz(self):
        """One engine jumps to ANY other range, both ends at once, gaining and losing the ends of
        the model; state comes from single-layer engines."""
        bad = jumps = ends = 0
        for seed in range(self.seeds):
            rng = random.Random(1000 + seed)
            single = self.chain(list(range(self.n + 1)))
            single.open(0)
            a, b = 2, 5
            e = self.eng(a, b)
            s = e.new_session()
            s.conversation = 0
            pos = 0
            for _ in range(25):
                if rng.random() < 0.4:
                    na = rng.randrange(self.n)
                    nb = rng.randrange(na + 1, self.n + 1)
                    add = [i for i in range(na, nb) if not a <= i < b]
                    blobs = [single.eng[i].export_layers(single.ses[0][i], i, i + 1, pos, tag(0, pos)) for i in add] if pos else []
                    rng.shuffle(blobs)
                    rep = e.reslice(na, nb, [(s, blobs, tag(0, pos))],
                                    order=rng.choice(["auto", "free_first"]))
                    ends += any(p in R.PARTS for p in rep["added"])
                    a, b = na, nb
                    jumps += 1
                elif pos > 1 and rng.random() < 0.3:
                    p = pos - 1
                    try:
                        e.rollback(s, p)
                    except GONE:              # only where a jump merged a snapshot away
                        continue
                    single.rollback(0, p)
                    pos = p
                else:
                    new = [rng.randrange(97)]
                    outs = single.step(0, new, pos, every=True)
                    got = e.forward(s, outs[a], pos)
                    bad += not eq(got, outs[b])
                    if a == 0:
                        bad += not eq(e.embed(new), outs[0])
                    if b == self.n:
                        bad += not eq(e.unembed(got), outs[-1])
                        if self.kind == "standin" or rng.random() < 0.2:
                            bad += int(e.draft_exit(got, 1)[0][0]) != int(np.argmax(outs[-1][-1]))
                    pos += 1
        self.check("window fuzz: any range to any range, both ends", bad == 0 and ends > 3,
                   "(%d jumps, %d gained an end of the model, %d wrong)" % (jumps, ends, bad))

    def t_rollback(self):
        c, ref = self.chain([0, 4, 8]), self.chain([0, 4, 8])
        for x in (c, ref):
            x.open(0)
            x.step(0, list(range(10)), 0)
            for p in range(10, 20):
                x.step(0, [p], p)
        c.move(0, -2)
        c.step(0, [50], 20), ref.step(0, [50], 20)
        c.move(0, 1)
        ok = True
        for p in (20, 19, 18):               # before both moves, just undone work
            c.rollback(0, p), ref.rollback(0, p)
        a, b = c.step(0, [7, 8, 9], 18), ref.step(0, [7, 8, 9], 18)
        ok &= all(eq(x, y) for x, y in zip(a, b))
        self.check("rollback across two moves is exact, without a replay from the start", ok)
        # long after a move every position since the move is still reachable
        c.move(0, -1)
        at = 21
        for p in range(at, at + 40):
            c.step(0, [p], p), ref.step(0, [p], p)
        ok = True
        for p in (at + 33, at + 17, at + 5, at + 1, at):
            c.rollback(0, p), ref.rollback(0, p)
            a, b = c.step(0, [3], p), ref.step(0, [3], p)
            ok &= all(eq(x, y) for x, y in zip(a, b))
            c.rollback(0, p), ref.rollback(0, p)
        self.check("every position since the move stays reachable", ok)
        if self.kind == "hybrid":
            c2 = self.chain([0, 4, 8], max_snapshots=1, anchor_interval=0)
            c2.open(0)
            for p in range(6):
                c2.step(0, [p], p)
            c2.move(0, -1)
            e, s = c2.eng[1], c2.ses[0][1]
            before = s.pos
            ok = self.raises(GONE, e.rollback, s, 3) is not None and s.pos == before
            self.check("a position before the move without a snapshot is refused, session unharmed", ok)
        few = c.eng[0].export_layers(c.ses[0][0], 0, 1, at, tag(0, at), rollback_to=at)
        full = c.eng[0].export_layers(c.ses[0][0], 0, 1, at, tag(0, at))
        self.check("rollback_to trims the snapshots sent", len(few) < len(full) if self.rec else len(few) == len(full),
                   "(%d of %d bytes)" % (len(few), len(full)))

    def _steps_of(self, order):
        """Names of every step at which something can fail, for a middle slice that gains and drops."""
        names = []
        w = self._world()
        w.mid.reslice_hook = names.append
        self._shift(w, order)
        return names

    def _world(self):
        class W:
            pass
        w = W()
        w.single = self.chain(list(range(self.n + 1)))
        w.single.open(0)
        w.mid = self.eng(2, 5)
        w.s, w.s2 = w.mid.new_session(), w.mid.new_session()
        w.s.conversation, w.s2.conversation = "a", "b"
        w.pos = 0
        for t in range(6):
            self._go(w, t)
        w.range = (2, 5)
        return w

    def _go(self, w, t):
        outs = w.single.step(0, [t], w.pos, every=True)
        a, b = w.mid.layer_start, w.mid.layer_end
        ok = eq(w.mid.forward(w.s, outs[a], w.pos), outs[b]) and eq(w.mid.forward(w.s2, outs[a], w.pos), outs[b])
        if b == self.n:
            ok &= eq(w.mid.unembed(outs[b]), outs[-1])
        w.pos += 1
        return ok

    def _shift(self, w, order):
        return w.mid.reslice(4, 8, [(s, [self._piece(w, i, c) for i in (5, 6, 7)], tag(c, w.pos))
                                    for s, c in ((w.s, "a"), (w.s2, "b"))], order=order)

    def _piece(self, w, i, conv, **kw):
        """Layer i of the one conversation all of _world's sessions really hold, labelled for `conv`."""
        w.single.ses[0][i].conversation = conv
        return w.single.eng[i].export_layers(w.single.ses[0][i], i, i + 1, w.pos, tag(conv, w.pos), **kw)

    def t_faults(self):
        for order in ("load_first", "free_first"):
            names = self._steps_of(order)
            bad = []
            for k, name in enumerate(names):
                if name == "tidy":           # after the switch: reported, not raised (below)
                    continue
                w = self._world()
                count = [0]

                def hook(n, k=k):
                    count[0] += 1
                    if count[0] == k + 1:
                        raise Boom(n)
                w.mid.reslice_hook = hook
                e = self.raises(R.ResliceFailed if not name.startswith("stage") else Boom, self._shift, w, order)
                ok = e is not None and (w.mid.layer_start, w.mid.layer_end) == (2, 5) and w.mid._rs_plan is None
                ok = ok and self._go(w, 11) and self._go(w, 12)
                w.mid.rollback(w.s, w.pos - 1), w.mid.rollback(w.s2, w.pos - 1), w.single.rollback(0, w.pos - 1)
                w.pos -= 1
                ok = ok and self._go(w, 13)
                w.mid.reslice_hook = None
                rep = self._shift(w, order)
                ok = ok and rep["order"] == order and self._go(w, 14) and self._go(w, 15)
                if not ok:
                    bad.append(name)
            self.check("%s: failure at each of %d steps leaves the old slice exact, and a retry works"
                       % (order, len(names) - 1), not bad and len(names) > 8, "bad: %s" % bad if bad else "")
        w = self._world()

        def hook(n):
            if n == "tidy":
                raise Boom(n)
        w.mid.reslice_hook = hook
        rep = self._shift(w, "load_first")
        self.check("failure while returning memory after the switch is reported, not raised",
                   "tidy_error" in rep and self._go(w, 1))

        w = self._world()

        def hook(n):
            if n == "load:6" or n == "restore":
                raise Boom(n)
        w.mid.reslice_hook = hook
        e = self.raises(R.SliceLost, self._shift, w, "free_first")
        down = self.raises(R.SliceDown, w.mid.forward, w.s, np.zeros((1, w.mid.hidden_size), np.float32), w.pos)
        w.mid.reslice_hook = None
        w.mid.abort_reslice(w.mid._rs_plan)
        self.check("free_first whose reload also fails says so, refuses work, and abort retries the reload",
                   e is not None and down is not None and self._go(w, 1))

    def t_two_phase(self):
        """prepare / stage / commit used separately, as the protocol does."""
        w = self._world()
        plan = w.mid.prepare_reslice(2, 6)
        ok = self._go(w, 1)                                   # old slice serves while prepared
        blob = self._piece(w, 5, "a")
        ok &= len(blob) <= plan.state_limit(w.pos)
        w.mid.stage_session(plan, w.s, blob, tag("a", w.pos))
        w.mid.stage_session(plan, w.s2, self._piece(w, 5, "b"), tag("b", w.pos))
        self.check("old slice serves between prepare and commit", ok)
        ok = self._go(w, 2)
        self.check("a step after staging voids it", self.raises(R.ResliceFailed, w.mid.commit_reslice, plan, 3) and ok
                   and self._go(w, 3))
        w.mid.rollback(w.s, w.pos - 1), w.mid.rollback(w.s2, w.pos - 1), w.single.rollback(0, w.pos - 1)
        w.pos -= 1
        w.mid.stage_session(plan, w.s, self._piece(w, 5, "a"), tag("a", w.pos))
        w.mid.unstage_session(plan, w.s2)
        w.mid.commit_reslice(plan, 3)
        outs = w.single.step(0, [5], w.pos, every=True)
        ok = eq(w.mid.forward(w.s, outs[2], w.pos), outs[6])
        self.check("restaged session continues; the one left out is refused as stale", ok
                   and self.raises(R.StaleSession, w.mid.forward, w.s2, outs[2], w.pos)
                   and self.raises(R.StaleSession, w.mid.rollback, w.s2, 1)
                   and self.raises(R.StaleSession, w.mid.export_layers, w.s2, 3, 4, w.pos, tag("b", w.pos)))
        self.check("a used plan cannot be used again", self.raises(R.ResliceFailed, w.mid.commit_reslice, plan, 3)
                   and self.raises(R.ResliceFailed, w.mid.stage_session, plan, w.s, [], tag("a", w.pos)))
        p1 = w.mid.prepare_reslice(3, 6)
        self.check("one plan at a time", self.raises(R.ResliceFailed, w.mid.prepare_reslice, 3, 5))
        w.mid.abort_reslice(p1)
        w.mid.abort_reslice(p1)
        # room
        need = 0
        p = w.mid.prepare_reslice(3, 7)
        need, frees = p.report["bytes_loaded"], p.report["bytes_freed"]
        w.mid.abort_reslice(p)
        auto = w.mid.prepare_reslice(3, 7, room_bytes=need)
        first = auto.order
        w.mid.abort_reslice(auto)
        auto = w.mid.prepare_reslice(3, 7, room_bytes=need - frees, covered=True)
        second, down = auto.order, self.raises(R.SliceDown, w.mid.new_session)
        w.mid.abort_reslice(auto)
        names = []
        w.mid.reslice_hook = names.append
        third = self.raises(R.NoRoom, w.mid.prepare_reslice, 3, 7, room_bytes=need - frees - 1, covered=True)
        third = third and self.raises(R.NoRoom, w.mid.prepare_reslice, 3, 7, room_bytes=need - 1)   # no spare: never down
        third = third and self.raises(R.NoRoom, w.mid.prepare_reslice, 3, 7, room_bytes=need + 99, state_bytes=100)
        w.mid.reslice_hook = None
        ok = first == "load_first" and second == "free_first" and down and third and "free" not in names
        outs = w.single.step(0, [5], w.pos + 1, every=True)
        ok = ok and eq(w.mid.forward(w.s, outs[2], w.pos + 1), outs[6])
        self.check("auto: load_first if it fits, else free_first, else refused untouched", ok,
                   "(needs %d, frees %d)" % (need, frees))
        self.check("bad ranges are refused", all(self.raises(ValueError, w.mid.prepare_reslice, x, y)
                                                 for x, y in ((3, 3), (-1, 4), (5, 99))))

    def t_hostile(self):
        w = self._world()
        i, pos = 5, w.pos
        src, ses = w.single.eng[i], w.single.ses[0][i]
        ses.conversation = w.s.conversation = "t"
        plan = w.mid.prepare_reslice(2, 6)
        good = src.export_layers(ses, i, i + 1, pos, tag("t", pos))
        bad = []

        def refuse(name, blob, tg=tag("t", pos), target=plan, session=w.s, **kw):
            try:
                w.mid.stage_session(target, session, blob, tg, **kw)
                bad.append(name)
            except R.StateRefused:
                pass
            except Exception as e:
                bad.append("%s -> %s %s" % (name, type(e).__name__, e))
        rng = random.Random(5)
        hlen = struct.unpack_from("<4sHI", good)[2]
        spots = list(range(10 + hlen)) + [rng.randrange(len(good)) for _ in range(300)] + list(range(len(good) - 32, len(good)))
        for k in spots:
            b = bytearray(good)
            b[k] ^= 1 << rng.randrange(8)
            refuse("flip %d" % k, bytes(b))
        for k in list(range(0, 60)) + [rng.randrange(len(good)) for _ in range(100)] + [len(good) - 1]:
            refuse("cut %d" % k, good[:k])
        refuse("extra byte", good + b"\0")
        refuse("not bytes", ["text"])
        refuse("huge", bytes(plan.state_limit(pos) + 1))
        n1 = len(spots) + 163
        self.check("damaged bytes refused (%d variants)" % n1, not bad, str(bad[:3]) if bad else "")

        # an attacker can fix the checksum: every field must be checked on its own
        def forge(change=None, raw=None, body=None):
            h = json.loads(good[10:10 + hlen])
            if change:
                change(h)
            head = raw if raw is not None else R._canon(h)
            m = R._PRE.pack(b"SWLS", 1, len(head)) + head + (good[10 + hlen:-32] if body is None else body)
            return m + hashlib.sha256(m).digest()
        bad.clear()
        assert forge() == good
        lay = lambda h: h["layers"][0]                       # noqa: E731
        arrs = "rec" if lay(json.loads(good[10:10 + hlen]))["rec"] else "kv"
        forged = {
            "engine": lambda h: h.update(engine="other"), "model": lambda h: h.update(model="0" * 64),
            "n_layers": lambda h: h.update(n_layers=9), "pos+1": lambda h: h.update(pos=pos + 1),
            "pos float": lambda h: h.update(pos=float(pos)), "pos neg": lambda h: h.update(pos=-1),
            "tag": lambda h: h.update(tag=tag("u", pos)), "layer": lambda h: h.update(lo=4, hi=5),
            "layers huge": lambda h: h.update(lo=0, hi=10 ** 30), "lo bool": lambda h: h.update(lo=True),
            "at": lambda h: h.update(at=[1, 1]), "at high": lambda h: h.update(at=[pos]),
            "at zero": lambda h: h.update(at=[0]), "at many": lambda h: h.update(at=list(range(1, 40))),
            "at type": lambda h: h.update(at="12"), "at bool": lambda h: h.update(at=[True]),
            "at more": lambda h: h.update(at=[1]) if h["at"] != [1] else h.update(at=[2]),
            "fp": lambda h: lay(h).update(fp="0" * 32), "extra key": lambda h: h.update(x=1),
            "dtype": lambda h: lay(h)[arrs][0].__setitem__(0, "f2" if lay(h)[arrs][0][0] != "f2" else "f4"),
            "shape": lambda h: lay(h)[arrs][0].__setitem__(1, [10 ** 9, 10 ** 9]),
            "no layers": lambda h: h.update(layers=[]), "missing": lambda h: h.pop("tag"),
        }
        for name, ch in forged.items():
            refuse(name, forge(ch))
        raws = {"nested": b"[" * 200000, "not json": b"\xff\xfe", "list": b"[]", "null": b"null", "bigint": b'{"lo":' + b"9" * 9000 + b"}",
                "spaces": good[10:10 + hlen].replace(b",", b", ", 1), "nan": b'{"lo":NaN,"hi":1,"at":[]}'}
        for name, raw in raws.items():
            refuse(name, forge(raw=raw))
        refuse("short body", forge(body=good[10 + hlen:-33]))
        refuse("long body", forge(body=good[10 + hlen:-32] + b"\0" * 8))
        refuse("version", (lambda m: m + hashlib.sha256(m).digest())(R._PRE.pack(b"SWLS", 2, hlen) + good[10:-32]))
        refuse("header length", (lambda m: m + hashlib.sha256(m).digest())(R._PRE.pack(b"SWLS", 1, 2 ** 32 - 1) + good[10:-32]))
        self.check("forged fields with a correct checksum refused (%d variants)" % (len(forged) + len(raws) + 4),
                   not bad, str(bad[:4]) if bad else "")
        bad.clear()
        refuse("tag differs", good, tag("other", pos))
        refuse("no tag", good, "")
        refuse("nothing given", [])
        refuse("twice", [good, good])
        fresh = w.mid.new_session()
        fresh.conversation = "t"
        refuse("pos 0 session with state and its own tag", good, tag("t", 0), session=fresh)
        refuse("pos 0 session with state", good, session=fresh)
        w.single.ses[0][4].conversation = "t"
        other = w.single.eng[4].export_layers(w.single.ses[0][4], 4, 5, pos, tag("t", pos))
        refuse("another layer", other)
        w.single.step(0, [9], pos)
        refuse("one step later", src.export_layers(w.single.ses[0][i], i, i + 1, pos + 1, tag("t", pos + 1)))
        w.single.rollback(0, pos)
        self.check("valid state for something else refused", not bad, str(bad) if bad else "")
        self.check("export at another position than the session's is refused",
                   self.raises(ValueError, src.export_layers, ses, i, i + 1, pos - 1, tag("t", pos - 1))
                   and self.raises(ValueError, src.export_layers, ses, i, i + 2, pos, tag("t", pos)))
        w.mid.stage_session(plan, w.s, good, tag("t", pos))
        w.s2.conversation = "t2"
        w.mid.stage_session(plan, w.s2, bytearray(self._piece(w, 5, "t2")), tag("t2", pos))
        w.mid.commit_reslice(plan, 3)
        self.check("after all refusals the true state is accepted and exact", self._go(w, 3) and self._go(w, 4))

    def t_tags(self):
        """State of one conversation can never be committed into another."""
        # the review's case: two conversations at the same position, no tag, or a made-up one
        w = self._world()
        plan = w.mid.prepare_reslice(2, 6)
        src, ses, pos = w.single.eng[5], w.single.ses[0][5], w.pos
        good = self._piece(w, 5, "a")
        junk = ["", None, "t", "a/3", b"x", 7, "/3/%d/%s" % (pos, "0" * 32), " /3/%d/%s" % (pos, "0" * 32),
                "a/3/%d/%s" % (pos, "0" * 31), "a/3/%d/%s" % (pos, "G" * 32), "a/3/%d/%s\n" % (pos, "0" * 32),
                "a/-1/%d/%s" % (pos, "0" * 32), "a/03/%d/%s" % (pos, "0" * 32), "a/3/\u0666/%s" % ("0" * 32),
                "a/3/%d/%s" % (pos + 1, "0" * 32), "a" * 300 + "/3/%d/%s" % (pos, "0" * 32), tag("a", pos - 1)]
        bad = [t for t in junk if not self.raises(ValueError, src.export_layers, ses, 5, 6, pos, t)
               or not self.raises(R.StateRefused, w.mid.stage_session, plan, w.s, good, t)]
        for m in ("export_layers", "stage_session"):       # and it cannot be left out
            args = (ses, 5, 6, pos) if m == "export_layers" else (plan, w.s, good)
            if not self.raises(TypeError, getattr(src if m == "export_layers" else w.mid, m), *args):
                bad.append(m)
        for c in ("", None, "  ", "x" * 300):
            if not self.raises(ValueError, R.state_tag, c, 1, [1]):
                bad.append(("state_tag", c))
        self.check("empty, malformed and wrong-position tags refused by giver and receiver", not bad, str(bad[:4]) if bad else "")

        w.mid.stage_session(plan, w.s, good, tag("a", pos))
        x1 = self.raises(R.StateRefused, w.mid.stage_session, plan, w.s2, good, tag("a", pos))
        w.s2.conversation = "a"                            # even then only one session per conversation
        x1 = x1 and self.raises(R.StateRefused, w.mid.stage_session, plan, w.s2, good, tag("a", pos))
        w.mid.unstage_session(plan, w.s)
        w.s2.conversation = None                           # nobody said whose session it is
        x2 = self.raises(R.StateRefused, w.mid.stage_session, plan, w.s2, good, tag("a", pos))
        w.s2.conversation = "b"
        x2 = x2 and self.raises(R.StateRefused, w.mid.stage_session, plan, w.s2, good, tag("a", pos))
        w.mid.stage_session(plan, w.s2, self._piece(w, 5, "b"), tag("b", pos))
        ses.conversation = "a"
        late = src.export_layers(ses, 5, 6, pos, tag("a", pos, 4))
        x2 = x2 and self.raises(R.StateRefused, w.mid.stage_session, plan, w.s, late, tag("a", pos, 4))     # another epoch
        x3 = self.raises(R.StateRefused, w.mid.stage_session, plan, w.s, self._piece(w, 5, "a"), tag("a", pos))     # fine
        x4 = self.raises(R.ResliceFailed, w.mid.commit_reslice, plan)
        x5 = self.raises(R.ResliceFailed, w.mid.commit_reslice, plan, 4)
        w.s2.conversation = "c"                            # changed hands between stage and commit
        x6 = self.raises(R.ResliceFailed, w.mid.commit_reslice, plan, 3)
        w.s2.conversation = "b"
        ok = x1 and x2 and x3 is None and x4 and x5 and x6 and (w.mid.layer_start, w.mid.layer_end) == (2, 5)
        w.mid.commit_reslice(plan, 3)
        self.check("checked again at commit: session's conversation, epoch, one session each", bool(ok)
                   and self._go(w, 1)
                   and self.raises(ValueError, w.mid.export_layers, w.s, 2, 3, w.pos, tag("b", w.pos)))

        # fuzz: any mix of conversations, epochs, positions and tokens; only the exact match may pass
        wrong = right = refused = 0
        for seed in range(self.seeds):
            rng = random.Random(500 + seed)
            E = self.eng(0, 8)
            g, r = self.eng(0, 5), self.eng(5, 8)
            names = ["a", "b", "a/1", "3"]
            toks, gs, rs = {}, {}, {}
            for c in names:
                gs[c], rs[c], toks[c] = g.new_session(), r.new_session(), []
                gs[c].conversation = rs[c].conversation = c
                for _ in range(rng.choice([3, 3, 3, 4])):
                    t = rng.randrange(97)
                    r.forward(rs[c], g.forward(gs[c], E.embed([t]), len(toks[c])), len(toks[c]))
                    toks[c].append(t)
            plan = r.prepare_reslice(3, 8)
            epoch = rng.randrange(1, 4)
            truth, lead = {}, None                         # conversation -> what really is in its staged state
            for _ in range(40):
                c, d = rng.choice(names), rng.choice(names)        # d's state offered for c
                if rng.random() < 0.4:
                    d = c
                es, el = (epoch if rng.random() < 0.8 else rng.randrange(1, 4) for _ in range(2))
                said = list(toks[d]) if rng.random() < 0.9 else [rng.randrange(97) for _ in toks[d]]
                blob = g.export_layers(gs[d], 3, 5, len(toks[d]), R.state_tag(d, es, said))
                try:
                    r.stage_session(plan, rs[c], blob, R.state_tag(c, el, toks[c]))
                except R.StateRefused:
                    refused += 1
                    exact = c == d and es == el and said == toks[c] and (not plan.staged or el == lead)
                    wrong += exact
                    continue
                lead = el
                wrong += not (c == d and es == el and said == toks[c])
                truth[c] = d
                right += 1
                if rng.random() < 0.2:                     # it moves on: this staging must be void
                    t = rng.randrange(97)
                    r.forward(rs[c], g.forward(gs[c], E.embed([t]), len(toks[c])), len(toks[c]))
                    toks[c].append(t)
                    wrong += self.raises(R.ResliceFailed, r.commit_reslice, plan, el) is None
                    r.unstage_session(plan, rs[c])
                    truth.pop(c)
            if not truth:
                r.abort_reslice(plan)
                continue
            wrong += self.raises(R.ResliceFailed, r.commit_reslice, plan, lead + 1) is None
            r.commit_reslice(plan, lead)
            for c in names:                                # every carried conversation goes on exactly
                if c not in truth:
                    wrong += self.raises(R.StaleSession, r.forward, rs[c], np.zeros((1, r.hidden_size), np.float32), len(toks[c])) is None
                    continue
                ref = self.eng(0, 8)
                s = ref.new_session()
                for i, t in enumerate(toks[c]):
                    ref.forward(s, ref.embed([t]), i)
                g3 = self.eng(0, 3)
                s3 = g3.new_session()
                for i, t in enumerate(toks[c] + [5]):
                    h = g3.forward(s3, g3.embed([t]), i)
                wrong += not eq(r.forward(rs[c], h, len(toks[c])), ref.forward(s, ref.embed([5]), len(toks[c])))
        self.check("tag fuzz: only the exact conversation, epoch and tokens are ever committed",
                   wrong == 0 and right > self.seeds and refused > self.seeds, "(%d staged, %d refused, %d wrong)" % (right, refused, wrong))

    def t_memory(self):
        """What a hostile giver can make the receiver hold, and what room_bytes counts."""
        import tracemalloc
        w = self._world()
        i, pos = 5, w.pos
        src, ses = w.single.eng[i], w.single.ses[0][i]
        ses.conversation = "a"
        plan = w.mid.prepare_reslice(2, 6)
        t = tag("a", pos)
        full, asked = src.export_layers(ses, i, i + 1, pos, t), src.export_layers(ses, i, i + 1, pos, t, rollback_to=pos)
        ok = len(asked) <= plan.state_limit(pos, pos) <= plan.state_limit(pos)
        if self.rec:                                       # more snapshots than asked for
            ok &= plan.state_limit(pos, pos) < plan.state_limit(pos)
            one = src.export_layers(ses, i, i + 1, pos, t, rollback_to=pos - 1)
            for blob, back in ((full, pos), (one, pos), (full, pos - 1)):
                ok &= self.raises(R.StateRefused, w.mid.stage_session, plan, w.s, blob, t, rollback_to=back) is not None
        w.mid.stage_session(plan, w.s, asked, t, rollback_to=pos)
        w.mid.stage_session(plan, w.s, src.export_layers(ses, i, i + 1, pos, t, rollback_to=pos - 1), t, rollback_to=pos - 1)
        self.check("only as many snapshots as rollback_to allows", ok)
        kept = plan.staged_bytes
        need = plan.report["bytes_loaded"]
        w.mid.abort_reslice(plan)

        # refused before anything is allocated: too big, too many pieces, no room
        plan = w.mid.prepare_reslice(2, 6)
        big = bytearray(64 << 20)
        tracemalloc.start()
        for blob in (big, memoryview(big), [big, big], bytes(16)):
            ok &= self.raises(R.StateRefused, w.mid.stage_session, plan, w.s, blob, t) is not None
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        w.mid.abort_reslice(plan)
        plan = w.mid.prepare_reslice(2, 7)                 # two pieces, each of a size possible for both layers
        x = self.raises(R.StateRefused, w.mid.stage_session, plan, w.s, [bytes(plan.state_limit(pos))] * 2, t)
        ok &= x is not None and "at most" in str(x)
        self.check("an oversized blob is refused without copying it", ok and peak < 1 << 20, "(%d kB allocated for 64 MB)" % (peak >> 10))
        w.mid.abort_reslice(plan)

        # staged conversations use up what the weights left of room_bytes
        blobs = {c: self._piece(w, 5, c, rollback_to=pos) for c in "ab"}
        probe = w.mid.prepare_reslice(2, 6)
        w.mid.stage_session(probe, w.s, blobs["a"], tag("a", pos))
        one = probe.staged_bytes
        w.mid.abort_reslice(probe)
        ok = 0 < one <= kept
        tight = w.mid.prepare_reslice(2, 6, room_bytes=need)
        ok &= tight.room_left == 0 and tight.state_limit(pos) == 0
        x = self.raises(R.StateNoRoom, w.mid.stage_session, tight, w.s, blobs["a"], tag("a", pos))
        ok &= x is not None and not tight.staged and isinstance(x, R.StateRefused) and isinstance(x, R.NoRoom)
        w.mid.abort_reslice(tight)
        lo, hi = 0, 8 * one + 4 * len(blobs["a"])          # smallest room that takes one conversation
        while hi - lo > 1:
            m = (lo + hi) // 2
            p = w.mid.prepare_reslice(2, 6, room_bytes=need + m)
            fits = self.raises(R.StateNoRoom, w.mid.stage_session, p, w.s, blobs["a"], tag("a", pos)) is None
            w.mid.abort_reslice(p)
            lo, hi = (lo, m) if fits else (m, hi)
        ok &= hi >= one + len(blobs["a"])
        p = w.mid.prepare_reslice(2, 6, room_bytes=need + hi)
        w.mid.stage_session(p, w.s, blobs["a"], tag("a", pos))
        w.mid.stage_session(p, w.s, blobs["a"], tag("a", pos))        # again: replaces, does not add up
        ok &= p.staged_bytes == one and p.room_left == hi - one
        ok &= self.raises(R.StateNoRoom, w.mid.stage_session, p, w.s2, blobs["b"], tag("b", pos)) is not None
        w.mid.unstage_session(p, w.s)
        w.mid.stage_session(p, w.s2, blobs["b"], tag("b", pos))
        w.mid.commit_reslice(p, 3)
        self.check("staged state counts against room_bytes, both conversations together", ok,
                   "(%d bytes kept each, %d needed at the peak)" % (one, hi))
        # the figure is honest: at least what the new arrays really take
        if self.kind == "standin":
            real = sum(a.nbytes for a in (w.s2.K, w.s2.V, w.s2.R)) + sum(a.nbytes for a in w.s2.snaps.values())
            self.check("the counted bytes cover the arrays really built", real <= one, "(%d of %d)" % (real, one))

    def t_broken_rollback(self):
        """MLX: a rollback that fails half-way leaves a session nobody can go on with by mistake."""
        if not self.mlx:
            return
        w = self._world()
        h = np.zeros((1, w.mid.hidden_size), np.float32)
        orig = w.mid._KVCache.trim
        w.mid._KVCache.trim = lambda c, n: 0
        try:
            x = self.raises(RuntimeError, w.mid.rollback, w.s, w.pos - 1)
        finally:
            w.mid._KVCache.trim = orig
        ok = x is not None and self.raises(R.StaleSession, w.mid.forward, w.s, h, w.s.pos) is not None
        w.s = w.mid.new_session()
        w.mid.rollback(w.s2, w.pos - 1)
        self.check("a rollback that failed half-way: the session is refused from then on", ok
                   and w.mid.forward(w.s2, h, w.pos - 1) is not None)

    def t_other_model(self):
        """Same shapes, other weights: only the identity can tell."""
        if self.mlx:
            from fake_model import make_fake_model
            other = make_fake_model(self.path + "-other", self.kind, layers=8, hidden=16, seed=2, mtp=self.kind == "hybrid")
            cfg = os.path.join(other, "config.json")
        else:
            other = self.path + ",seed=5"
        w = self._world()
        e = self.cls(other, 5, 6)
        s = e.new_session()
        s.conversation = "a"
        e.forward(s, np.zeros((w.pos, e.hidden_size), np.float32), 0)
        plan = w.mid.prepare_reslice(2, 6)
        blob = e.export_layers(s, 5, 6, w.pos, tag("a", w.pos))
        x = self.raises(R.StateRefused, w.mid.stage_session, plan, w.s, blob, tag("a", w.pos))
        ok = x is not None and "model" in str(x)
        if self.mlx:                         # a fine-tune whose config file is the same
            real, e._model_id = e._model_id, w.mid._rs_ident()["model"]
            x = self.raises(R.StateRefused, w.mid.stage_session, plan, w.s,
                            e.export_layers(s, 5, 6, w.pos, tag("a", w.pos)), tag("a", w.pos))
            ok &= x is not None and "layers" in str(x) and "model" not in str(x) and os.path.isfile(cfg) and bool(real)
        w.mid.abort_reslice(plan)
        self.check("state from another model is refused, also when only the weights differ", ok and self._go(w, 1))

    def t_missing_file(self):
        if not self.mlx:
            return
        w = self._world()
        f = os.path.join(self.path, "fake_missing.json")
        json.dump([6], open(f, "w"))
        try:
            a = self.raises(R.ResliceFailed, self._shift, w, "load_first")
            b = self.raises(R.ResliceFailed, self._shift, w, "free_first")
        finally:
            os.remove(f)
        self.check("weights not on disk: refused before anything is freed", a and b and "lack" in str(b)
                   and self._go(w, 1) and self._shift(w, "free_first") and self._go(w, 2))
        from fake_model import write_safetensors
        f = os.path.join(self.path, "model-00001.safetensors")
        write_safetensors(f, {"x": np.zeros(100, np.float32)})
        whole = open(f, "rb").read()
        res = []
        try:
            for cut in (len(whole) - 1, 30, 3):
                open(f, "wb").write(whole[:cut])
                res.append(self.raises(R.ResliceFailed, w.mid.prepare_reslice, 3, 8))
            open(f, "wb").write(whole)
            w.mid.abort_reslice(w.mid.prepare_reslice(3, 8))
        finally:
            os.remove(f)
        self.check("a weight file cut short is found before reading it", all(res) and self._go(w, 3))

    def t_weights(self):
        if not self.mlx:
            return
        from mlx.utils import tree_flatten

        def names(e):
            return sorted(k for k, _ in tree_flatten(e._model.parameters()))
        e = self.eng(2, 5)
        ok = True
        for a, b in ((0, 4), (3, 8), (0, 8), (7, 8), (0, 1), (2, 5)):
            e.reslice(a, b)
            f = self.eng(a, b)
            d, g = e.describe(), f.describe()
            for x in (d, g):
                x.pop("load_seconds")
            ok &= names(e) == names(f) and d == g and all(
                eq(x, y) for (_, x), (_, y) in zip(sorted(tree_flatten(e._model.parameters()), key=lambda t: t[0]),
                                                   sorted(tree_flatten(f._model.parameters()), key=lambda t: t[0])))
        self.check("after a reslice the engine holds exactly what a fresh one holds", ok)

    def t_threads(self):
        """Loading on another thread while conversations run."""
        c, ref = self.chain([0, 4, 8]), self.chain([0, 4, 8])
        c.open(0), ref.open(0)
        ok, pos, during = True, 0, 0
        for turn in range(6):
            i = turn % 2
            box = []
            k = -2 if turn % 2 == 0 else 2
            cut = c.cuts[1] + k
            rcv = 1 if k < 0 else 0
            new = (cut, 8) if rcv else (0, cut)
            t = threading.Thread(target=lambda: box.append(c.eng[rcv].prepare_reslice(*new)))
            t.start()
            while t.is_alive() or during <= i:
                ok &= eq(c.step(0, [pos % 90], pos)[-1], ref.step(0, [pos % 90], pos)[-1])
                pos += 1
                during += 1
            t.join()
            c.finish(0, cut, box[0])
            ok &= eq(c.step(0, [1], pos)[-1], ref.step(0, [1], pos)[-1])
            pos += 1
        self.check("steps during the loading are exact", ok, "(%d steps while loading)" % during)

    def run(self):
        for t in (self.t_chain_fuzz, self.t_window_fuzz, self.t_rollback, self.t_faults, self.t_two_phase,
                  self.t_hostile, self.t_tags, self.t_memory, self.t_broken_rollback, self.t_other_model, self.t_missing_file, self.t_weights, self.t_threads):
            try:
                t()
            except Exception:
                import traceback
                traceback.print_exc()
                self.check(t.__name__, False, "crashed")


class Chain:
    def __init__(self, suite, cuts, **kw):
        self.cuts = list(cuts)
        self.eng = [suite.eng(a, b, **kw) for a, b in zip(cuts, cuts[1:])]
        self.ses = {}

    def open(self, sid):
        self.ses[sid] = [e.new_session() for e in self.eng]
        for s in self.ses[sid]:
            s.conversation = sid

    def step(self, sid, toks, pos, every=False):
        h = self.eng[0].embed(toks)
        outs = [h]
        for e, s in zip(self.eng, self.ses[sid]):
            h = e.forward(s, h, pos)
            outs.append(h)
        outs.append(self.eng[-1].unembed(h))
        return outs if every else outs[-2:]

    def rollback(self, sid, pos):
        for e, s in zip(self.eng, self.ses[sid]):
            e.rollback(s, pos)

    def move(self, i, k, order="auto"):
        """The cut between slices i and i+1 moves by k layers."""
        cut = self.cuts[i + 1] + k
        rcv, new = (i, (self.cuts[i], cut)) if k > 0 else (i + 1, (cut, self.cuts[i + 2]))
        self.finish(i, cut, self.eng[rcv].prepare_reslice(*new, order=order))

    def finish(self, i, cut, plan):
        old = self.cuts[i + 1]
        lo, hi = min(cut, old), max(cut, old)
        r, g = (i, i + 1) if cut > old else (i + 1, i)
        rng = (self.cuts[i], cut) if g == i else (cut, self.cuts[i + 2])
        gplan = self.eng[g].prepare_reslice(*rng)
        for sid, ss in self.ses.items():
            pos = self.eng[g]._rs_pos(ss[g])
            tg = tag(sid, pos)
            blob = [self.eng[g].export_layers(ss[g], lo, hi, pos, tg)] if pos else []
            self.eng[r].stage_session(plan, ss[r], blob, tg)
            self.eng[g].stage_session(gplan, ss[g], (), tg)
        self.eng[r].commit_reslice(plan, 3)
        self.eng[g].commit_reslice(gplan, 3)
        self.cuts[i + 1] = cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--one")
    a = ap.parse_args()
    if a.one:
        with tempfile.TemporaryDirectory(prefix="reslice-") as tmp:
            s = Suite(a.one, tmp, a.seeds)
            s.run()
        print("COUNT %d %d" % (s.passed, s.failed))
        return 1 if s.failed else 0
    ok = bad = 0
    for kind, layout in (("standin", ""), ("hybrid", ""), ("hybrid", "main"), ("plain", ""), ("plain", "main")):
        print("== %s%s" % ({"standin": "stand-in engine"}.get(kind, "MLX engine on numpy fake, %s family" % kind),
                           ", mlx-lm main layout" if layout else ""), flush=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", FAKE_MLX_LAYOUT=layout)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", kind, "--seeds", str(a.seeds)],
                           env=env, stdout=subprocess.PIPE, text=True)
        lines = p.stdout.splitlines()
        print("\n".join(x for x in lines if not x.startswith("COUNT")), flush=True)
        n = [x.split()[1:] for x in lines if x.startswith("COUNT")]
        ok += int(n[0][0]) if n else 0
        bad += int(n[0][1]) if n else 1
    same = open(os.path.join(PROTO, "engines", "mlx_engine.py"), "rb").read() == \
        open(os.path.join(os.path.dirname(PROTO), "kit", "mlx_engine.py"), "rb").read()
    print("  %s kit/mlx_engine.py and prototype/engines/mlx_engine.py are identical" % ("PASS" if same else "FAIL"))
    ok, bad = ok + same, bad + (not same)
    print("%d passed, %d failed (stand-ins only: says nothing about real MLX)" % (ok, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
