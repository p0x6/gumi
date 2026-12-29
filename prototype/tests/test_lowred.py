#!/usr/bin/env python3
"""Low-redundancy mode: no dedicated standbys.  One shared floating spare, and checkpoint
holders that keep, per slice, a recent state snapshot plus the inputs since (no compute).

    python3 tests/test_lowred.py            # all, about 1.5 min
    python3 tests/test_lowred.py holder     # tests whose name contains "holder"
    python3 tests/test_lowred.py -v

The invariant is the usual one: the tokens equal the single-process reference, whatever is
killed or frozen.  Half the runs use the stand-in's `inexact` engine, where a batched forward
gives slightly different numbers from token-by-token calls (as measured on the real model): the
default recovery path must stay exact there too.
"""
import os
import random
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from swarmchain.harness import Fleet, set_net          # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg    # noqa: E402
from swarmchain.engine import reference_generate       # noqa: E402

L = [(0, 4), (4, 8), (8, 12)]
VERBOSE = "-v" in sys.argv
INEXACT = "standin:inexact=1"


class Rig:
    def __init__(self, model=None, holders=1, spares=1, standbys=False, load_ms=30, **cfg):
        self.model = model
        args = ["--grace-ms", "250", "--load-delay-ms", str(load_ms)] + (["--model", model] if model else [])
        self.fleet = Fleet(worker_args=args)
        ws = self.fleet.spawn_many(L + (L if standbys else []) + [None] * (spares + holders))
        self.prim = ws[:3]
        self.stand = ws[3:6] if standbys else []
        rest = ws[6:] if standbys else ws[3:]
        self.spares, self.holders = rest[:spares], rest[spares:]
        self.logs = []
        say = lambda s: (self.logs.append((time.time(), s)), VERBOSE and print("     ", s))   # noqa: E731
        base = dict(hang_s=15, rejoin_s=0.2, detect_ms=250, hello_s=1.0)
        base.update(cfg)
        self.co = Coordinator([w.addr for w in self.prim], [w.addr for w in self.stand],
                              [w.addr for w in self.spares], Cfg(**base), log=say,
                              holders=[w.addr for w in self.holders])
        self.prompt, self.out = [], []

    def start(self, prompt):
        self.prompt = list(prompt)
        self.co.start(prompt)

    def gen(self, n, on_token=None):
        got = self.co.generate(n, on_token)
        self.out += got
        return got

    def primary(self, i):
        for idx, role, addr in self.co.layout():
            if idx == i and role == "primary":
                return self.fleet.by_addr(addr)

    def new_spare(self, after=0.0):
        def run():
            time.sleep(after)
            w = self.fleet.spawn(None)
            self.co.add_worker(w.addr)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t

    def correct(self):
        return self.out == reference_generate(self.prompt, len(self.out), self.model)

    def expected(self, tokens, n):
        return reference_generate(tokens, n, self.model)

    def wstats(self, w):
        from swarmchain import wire
        s = wire.connect(w.addr)
        try:
            s.settimeout(5)
            wire.send_msg(s, {"t": "stats", "sid": self.co.sid})
            return wire.recv_msg(s)[0]["stats"]
        finally:
            s.close()

    def close(self):
        try:
            self.co.close()
        except Exception:
            pass
        self.fleet.close()


def test_every_slice_kill_and_freeze():
    """kill -9 and SIGSTOP of the primary of slice 0, 1 and 2 in turn, exact and inexact engine.
    The spare loads the slice, restores snapshot + log tail from the holder, takes over."""
    notes, bad = [], []
    for model in (None, INEXACT):
        for kind in ("kill", "stop"):
            rig = Rig(model, holders=2, checkpoint=8, suspect_ms=40)
            try:
                rig.start([7, 7, 3, 1])
                rig.gen(30)
                for i in range(3):
                    w = rig.primary(i)
                    if kind == "kill":
                        rig.fleet.kill(w)
                    else:
                        rig.fleet.signal(w, signal.SIGSTOP)
                    t = rig.new_spare(0.3)              # the fleet gets a new spare a little later
                    rig.gen(25)
                    t.join()
                    if rig.primary(i) is w:
                        bad.append("%s slice %d: the victim is still primary" % (kind, i))
                st = rig.co.stats
                if not rig.correct():
                    bad.append("%s %s: MISMATCH" % (model or "exact", kind))
                if st["restores"] < 3:
                    bad.append("%s %s: only %d restores from a holder (%d fell back)" % (
                        model or "exact", kind, st["restores"], st["restore_fallbacks"]))
                notes.append("%s/%s: %d restores, tails %s" % ("inexact" if model else "exact", kind, st["restores"],
                                                              [r["tail"] for r in rig.co.restores]))
            finally:
                rig.close()
    return not bad, "; ".join(bad) or "; ".join(notes)


def test_random_faults_with_edits():
    """Random kills, freezes and SIGTERMs of primaries, the spare and the holders, with edits
    (rewinds) in between; a new spare joins after each fault.  12 runs."""
    bad, agg = [], {}
    for seed in range(12):
        rng = random.Random(seed * 7 + 1)
        model = INEXACT if seed % 2 else None
        rig = Rig(model, holders=rng.choice([1, 2]), checkpoint=rng.choice([3, 8, 32]),
                  suspect_ms=rng.choice([0, 30, 80]), preload=rng.random() < 0.5, detect_ms=rng.choice([150, 250]),
                  ck_tail="step", window=rng.choice([3, 16]), replay_exact_max=10 ** 6)
        timers = []
        try:
            for w in rig.prim:
                if rng.random() < 0.5:
                    set_net(w.addr, delay_ms=1, jitter_ms=2, stall_prob=0.05, stall_ms=40, seed=seed)
            tokens = [rng.randrange(512) for _ in range(rng.randint(1, 10))]
            rig.start(tokens)
            ok = True
            for seg in range(rng.randint(3, 5)):
                n = rng.randint(4, 14)
                at = rng.randrange(n)
                kind = rng.choice(["kill", "kill", "stop", "term", "holder", "spare", "none"])

                def fault(tok, i, now, at=at, kind=kind):
                    if i != at:
                        return
                    if kind in ("kill", "stop", "term"):
                        w = rig.primary(rng.randrange(3))
                        if w is None or not w.alive():
                            return
                        if kind == "kill":
                            rig.fleet.kill(w)
                        elif kind == "term":
                            rig.fleet.signal(w, signal.SIGTERM)
                        else:
                            rig.fleet.signal(w, signal.SIGSTOP)
                            t = threading.Timer(rng.choice([0.05, 0.2, 0.6]), rig.fleet.signal, (w, signal.SIGCONT))
                            t.start()
                            timers.append(t)
                        timers.append(rig.new_spare(rng.choice([0.0, 0.2])))
                    elif kind == "holder" and rig.holders:
                        rig.fleet.kill(rig.holders.pop())
                    elif kind == "spare":
                        for r in list(rig.co.pool):
                            w = rig.fleet.by_addr(r.addr)
                            if w is not None and w.layers is None:
                                rig.fleet.kill(w)
                        timers.append(rig.new_spare(0.1))
                want = rig.expected(tokens, n)
                got = rig.co.generate(n, fault)
                if got != want:
                    bad.append("seed %d segment %d (%s): MISMATCH" % (seed, seg, kind))
                    ok = False
                    break
                tokens += got
                if rng.random() < 0.5 and len(tokens) > 2:
                    k = rng.randint(1, min(10, len(tokens) - 1))
                    forced = rng.randrange(512)
                    rig.co.rewind(k, forced)
                    tokens = tokens[:len(tokens) - k] + [forced]
            for k in ("restores", "restore_fallbacks", "suspicions", "false_suspicions", "drops", "preloads"):
                agg[k] = agg.get(k, 0) + rig.co.stats[k]
        except Exception as e:      # noqa
            bad.append("seed %d: %s" % (seed, str(e)[:200]))
        finally:
            for t in timers:
                t.join(5) if isinstance(t, threading.Thread) and not isinstance(t, threading.Timer) else t.cancel()
            rig.close()
    return not bad, "; ".join(bad) or "12 runs; totals %s" % agg


def test_holder_lost_falls_back_to_full_replay():
    """(a) the only holder is killed, then a primary: the spare replays everything from the
    coordinator's log.  (b) the holder is frozen: the restore times out and falls back the same way."""
    notes, bad = [], []
    for how in ("killed", "frozen"):
        rig = Rig(INEXACT, holders=1, checkpoint=8, ck_timeout_s=0.5, replay_exact_max=10 ** 6)
        try:
            rig.start([4, 4])
            rig.gen(40)
            h = rig.holders[0]
            rig.fleet.kill(h) if how == "killed" else rig.fleet.signal(h, signal.SIGSTOP)
            rig.gen(5)
            rig.fleet.kill(rig.primary(1))
            rig.gen(30)
            st = rig.co.stats
            if not rig.correct():
                bad.append("holder %s: MISMATCH" % how)
            if st["restores"] or st["replayed"] < 40:
                bad.append("holder %s: expected a full replay, got %s" % (how, {k: st[k] for k in (
                    "restores", "restore_fallbacks", "replayed")}))
            notes.append("holder %s: %d positions replayed from the coordinator, %d restore attempts fell back" % (
                how, st["replayed"], st["restore_fallbacks"]))
        finally:
            rig.close()
    return not bad, "; ".join(bad) or "; ".join(notes)


def test_second_failure_while_the_spare_is_busy():
    """Two primaries die almost together and there is one spare.  The second slice waits until
    another device turns up; nothing wrong is ever released."""
    rig = Rig(None, holders=2, checkpoint=8, load_ms=200, hang_s=20)
    try:
        rig.start([9, 1, 1])
        rig.gen(40)
        a, b = rig.primary(0), rig.primary(2)
        rig.fleet.kill(a)
        rig.fleet.kill(b)
        t0 = time.time()
        t = rig.new_spare(1.5)
        rig.gen(20)
        waited = time.time() - t0
        t.join()
        bad = []
        if not rig.correct():
            bad.append("MISMATCH")
        if waited < 1.4:
            bad.append("continued after %.1f s although one slice had no worker" % waited)
        if rig.co.stats["restores"] != 2:
            bad.append("restores: %d" % rig.co.stats["restores"])
        return not bad, "; ".join(bad) or "waited %.1f s for the second device, then both slices restored from holders" % waited
    finally:
        rig.close()


def test_kill_during_snapshot_transfer():
    """A slow link to the holder (1 Mbit/s: a snapshot takes most of a second) and the primary
    is killed while a snapshot is on the wire.  The holder keeps only whole messages, so the
    replacement restores from the previous snapshot and the inputs logged after it."""
    rig = Rig(INEXACT, holders=1, checkpoint=10, replay_exact_max=10 ** 6)
    try:
        for w in rig.prim:
            set_net(w.addr, bw_mbps=1.0)
        rig.start([2, 2, 2, 2])
        rig.gen(40)
        time.sleep(1.5)                                   # let the earlier snapshots land
        w = rig.primary(1)
        snaps = rig.wstats(w)["ck_snaps"]
        n = 0
        while rig.wstats(w)["ck_snaps"] == snaps and n < 15:     # generate up to the next snapshot ...
            rig.gen(1)
            n += 1
        rig.fleet.kill(w)                                 # ... and kill while it is being sent
        rig.gen(25)
        r = rig.co.restores[-1] if rig.co.restores else {}
        bad = []
        if not rig.correct():
            bad.append("MISMATCH")
        if not rig.co.restores or r["pos"] < 0:
            bad.append("no restore: %s" % rig.co.restores)
        elif r["pos"] + r["tail"] >= len(rig.prompt) + 40 + n:
            bad.append("the holder had the snapshot that was in flight? %s" % r)
        return not bad, "; ".join(bad) or ("restored the previous snapshot (position %d) + %d logged inputs; "
                                           "%d more replayed from the coordinator" % (
                                               r["pos"], r["tail"], rig.co.stats["replayed"]))
    finally:
        rig.close()


def test_false_suspicion_stands_down():
    """A primary that is only slow (frozen 150 ms; suspicion after 40 ms; failure detector 1 s):
    the spare starts loading and restoring, the primary answers, the spare goes back to the pool.
    Then the primary really dies and the spare takes over."""
    rig = Rig(None, holders=1, checkpoint=8, suspect_ms=40, detect_ms=1000, load_ms=20)
    try:
        rig.start([5, 5, 5])
        rig.gen(30)
        w = rig.primary(1)
        rig.fleet.signal(w, signal.SIGSTOP)
        threading.Timer(0.15, rig.fleet.signal, (w, signal.SIGCONT)).start()
        rig.gen(10)
        rig.co.idle(0.2)
        st = dict(rig.co.stats)
        bad = []
        if st["suspicions"] < 1 or st["false_suspicions"] < 1:
            bad.append("no false suspicion happened: %s" % {k: st[k] for k in ("suspicions", "false_suspicions")})
        if st["promotions"] or st["drops"] or rig.primary(1) is not w:
            bad.append("the slow primary was replaced: %s" % {k: st[k] for k in ("promotions", "drops")})
        if not any(r.addr == rig.spares[0].addr for r in rig.co.pool):
            bad.append("the spare did not go back to the pool")
        rig.fleet.signal(w, signal.SIGSTOP)               # now for real
        t0 = time.time()
        rig.gen(10)
        pause = time.time() - t0
        if rig.primary(1) is w or not rig.correct():
            bad.append("real failure after a false suspicion not handled")
        return not bad, "; ".join(bad) or ("stood down after a 150 ms freeze; then took over a real freeze, "
                                           "10 tokens in %.2f s with a 1 s failure detector" % pause)
    finally:
        rig.close()


def test_inexact_batched_replay_what_stays_correct():
    """The stand-in's inexact engine: a forward over several positions gives slightly different
    numbers from the same positions one call each (the real model does this).
      1. Replay as the original calls (the default for a snapshot's tail and for short gaps):
         a replica rebuilt that way is bit-identical; exact spot checks run and pass.
      2. Replay in batches: the replica works and the chain carries on, but it is NOT
         bit-identical: an exact comparison would be a false alarm, so exact spot checks are
         skipped for it, and with a tolerance they run and show a small difference."""
    notes, bad = [], []
    for name, kw, want_exact in (("original calls", dict(replay_exact_max=10 ** 6), True),
                                 ("batched", dict(replay_exact_max=0, replay_chunk=512), False),
                                 ("batched, tolerance 1e-3", dict(replay_exact_max=0, spot_tol=1e-3), False)):
        rig = Rig(INEXACT, holders=0, spares=0, standbys=True, spot_check=2, **kw)
        try:
            rig.start([6, 6, 6, 1])
            rig.gen(40)                                   # no standby attached yet (shadow is off)
            rig.co.cfg.shadow = True                      # now attach them: they catch up by replay
            rig.co.settle(10)
            rig.gen(30)
            rig.co.idle(0.3)
            st = rig.co.stats
            diffs = [m["max_diff"] for m in rig.co.mismatches]
            hidden_checked = st["spot_checks"] - st["spot_checks_token"]
            if not rig.correct():
                bad.append("%s: MISMATCH against the reference" % name)
            if want_exact and (st["spot_mismatch"] or st["spot_skipped"] or hidden_checked < 10):
                bad.append("%s: expected exact checks to run and pass: %s" % (name, {k: st[k] for k in st if "spot" in k}))
            if name == "batched" and (hidden_checked or st["spot_skipped"] < 10):
                bad.append("%s: exact comparison of a batch-replayed replica should be skipped: %s" % (
                    name, {k: st[k] for k in st if "spot" in k}))
            if "tolerance" in name and (st["spot_mismatch"] or hidden_checked < 10 or not st["spot_max_diff"] > 0):
                bad.append("%s: %s" % (name, {k: st[k] for k in st if "spot" in k}))
            notes.append("%s: %d hidden-state checks, %d skipped, %d mismatches, largest difference %.1e" % (
                name, hidden_checked, st["spot_skipped"], st["spot_mismatch"], st["spot_max_diff"]))
        finally:
            rig.close()
    # and the recovery path: restoring from a holder with the tail replayed as one batch
    for tail in ("step", "batch"):
        rig = Rig(INEXACT, holders=1, checkpoint=16, ck_tail=tail, replay_exact_max=10 ** 6)
        try:
            rig.start([3, 1])
            rig.gen(29)                                   # snapshots at 2 and 18; 13 logged calls after
            rig.fleet.kill(rig.primary(1))
            rig.gen(40)
            same = rig.correct()
            if tail == "step" and not same:
                bad.append("tail replayed as the original calls: MISMATCH")
            notes.append("holder tail as %s: tail %d, tokens %s the reference" % (
                "original calls" if tail == "step" else "one batch", rig.co.restores[-1]["tail"],
                "equal" if same else "DIFFER from"))
        finally:
            rig.close()
    return not bad, "; ".join(bad) or "; ".join(notes)


def test_over_mutual_tls_holder_serves_only_the_conversation():
    """Secure mode (needs the openssl command): the spare restores from the holder over mutual
    TLS, and an enrolled device that is not part of the conversation gets nothing from the holder."""
    from swarmchain.secure import TestNet, Sec
    from swarmchain import wire
    tn = TestNet()
    fl = Fleet(worker_args=["--load-delay-ms", "30"], testnet=tn)
    try:
        sec = tn.identity("coord")
        ws = fl.spawn_many(L + [None, None, None])
        spare, holder, outsider = ws[3], ws[4], ws[5]
        co = Coordinator([w.pin for w in ws[:3]], [], [spare.pin],
                         Cfg(checkpoint=8, hang_s=10, rejoin_s=0.3, detect_ms=300), sec=sec, holders=[holder.pin])
        co.start([1, 2, 3])
        out = co.generate(40)
        m = Sec(outsider.home, tn.name)
        got = []
        for msg in ({"t": "ck_get", "sid": co.sid, "slice": 1},
                    {"t": "ck_put", "sid": co.sid, "slice": 1, "what": "snap", "pos": 0, "since": 0, "full": True,
                     "iids": [], "fixed": 0, "epoch": 10 ** 9}):
            s = m.connect(holder.addr)
            s.settimeout(2)
            wire.send_msg(s, msg)
            try:
                got.append(wire.recv_msg(s)[0]["t"])
            except Exception:
                got.append("nothing")
            s.close()
        fl.kill(ws[1])
        out += co.generate(30)
        bad = []
        if out != reference_generate([1, 2, 3], 70):
            bad.append("MISMATCH")
        if co.stats["restores"] != 1:
            bad.append("the forged full snapshot wiped the holder, or no restore: %s" % co.restores)
        if got != ["nack", "nothing"]:
            bad.append("the holder answered an outsider: %s" % got)
        co.close()
        return not bad, "; ".join(bad) or "restored over TLS; an outside member's read and forged write were refused"
    finally:
        fl.close()
        tn.close()


TESTS = [test_over_mutual_tls_holder_serves_only_the_conversation, test_every_slice_kill_and_freeze, test_random_faults_with_edits, test_holder_lost_falls_back_to_full_replay,
         test_second_failure_while_the_spare_is_busy, test_kill_during_snapshot_transfer,
         test_false_suspicion_stands_down, test_inexact_batched_replay_what_stays_correct]


def main():
    pick = [a for a in sys.argv[1:] if not a.startswith("-")]
    tests = [t for t in TESTS if not pick or any(p in t.__name__ for p in pick)]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            ok, note = t()
        except Exception:
            import traceback
            ok, note = False, traceback.format_exc()
        failed += not ok
        print("%s  %s  (%.1fs) %s" % ("PASS" if ok else "FAIL", t.__name__, time.time() - t0, note), flush=True)
    print("%d passed, %d failed" % (len(tests) - failed, failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
