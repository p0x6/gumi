#!/usr/bin/env python3
"""Owner-guard hooks, end to end on Linux: a worker under the guard supervisor
(swarmchain/supervised.py), the guard driven by its own synthetic traces (../guard/traces.py),
a real chain of worker processes generating tokens, output compared with the single-process
reference.

    python3 tests/test_guard.py            # all, about 1.5 min
    python3 tests/test_guard.py docked     # tests whose name contains "docked"
    python3 tests/test_guard.py -v

The macOS layer of the guard (guard/macos.py) is NOT exercised: nothing here runs on a Mac.
"""
import json
import os
import shutil
import statistics
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from swarmchain.harness import Fleet, set_net          # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg    # noqa: E402
from swarmchain.engine import reference_generate       # noqa: E402
from swarmchain import wire                            # noqa: E402

LAYERS = [(0, 4), (4, 8), (8, 12)]
GiB = 1024 ** 3
VERBOSE = "-v" in sys.argv
# The guard's waits, shortened so a trace takes seconds; everything else is the guard's default.
FAST = {"dwell_s": {"1": 2.0, "2": 3.0, "3": 4.0, "4": 2.0}, "budget_grow_hold_s": 5.0,
        "settle_after_wake_s": 6.0}


class Rig:
    """Three slices; the primary of slice `victim` runs under the guard supervisor."""

    def __init__(self, trace, sup_args, victim=1, standbys=True, spare=False, guard_cfg=None, **cfg):
        self.tmp = tempfile.mkdtemp(prefix="swarm-guard-test-")
        self.pause_file = os.path.join(self.tmp, "pause")
        self.evlog = os.path.join(self.tmp, "events.jsonl")
        gc = dict(guard_cfg if guard_cfg is not None else FAST, pause_file=self.pause_file,
                  quit_file=os.path.join(self.tmp, "quit"))
        with open(os.path.join(self.tmp, "guard.json"), "w") as f:
            json.dump(gc, f)
        self.fleet = Fleet(worker_args=["--grace-ms", "250", "--load-delay-ms", "20"])
        self.victim = victim
        box = {}

        def sup():
            box["w"] = self.fleet.spawn_supervised(
                LAYERS[victim], ["--trace", trace, "--guard-config", os.path.join(self.tmp, "guard.json"),
                                 "--event-log", self.evlog] + list(sup_args),
                extra=["--slice-bytes", str(16 * GiB)])
        th = threading.Thread(target=sup)
        th.start()
        others = self.fleet.spawn_many([l for i, l in enumerate(LAYERS) if i != victim]
                                       + (LAYERS if standbys else []) + ([None] if spare else []))
        th.join()
        self.g = box["w"]                       # the guarded worker (the process is its supervisor)
        prim = others[:2]
        prim.insert(victim, self.g)
        self.stand = others[2:5] if standbys else []
        self.spare = others[-1] if spare else None
        for w in prim:
            set_net(w.addr, delay_ms=4)         # about 12 ms a token: a few hundred tokens per test
        self.logs = []
        say = lambda s: (self.logs.append((time.time(), s)), VERBOSE and print("     ", s))   # noqa: E731
        self.co = Coordinator([w.addr for w in prim], [w.addr for w in self.stand],
                              [self.spare.addr] if spare else [],
                              Cfg(hang_s=20, rejoin_s=0.3, detect_ms=400, **cfg), log=say)
        self.prompt = [3, 1, 4, 1, 5]
        self.out, self.stamps, self.order_ok = [], [], True
        self.co.start(self.prompt)

    def on_token(self, tok, i, now):
        self.stamps.append(now)

    def generate(self, n=10):
        got = self.co.generate(n, self.on_token)
        self.out += got

    def events(self, kind=None, ev=None):
        out = []
        try:
            with open(self.evlog) as f:
                for line in f:
                    d = json.loads(line)
                    if (kind is None or d["kind"] == kind) and (ev is None or d.get("ev") == ev):
                        out.append(d)
        except OSError:
            pass
        return out

    def run_until(self, cond, limit_s=60.0, more_s=0.0):
        """Generate tokens until cond() holds (and for more_s after that)."""
        end = time.time() + limit_s
        hit = None
        while True:
            self.generate(10)
            if hit is None and cond():
                hit = time.time()
            if hit is not None and time.time() >= hit + more_s:
                return True
            if time.time() > end:
                return False

    def correct(self):
        return self.out == reference_generate(self.prompt, len(self.out))

    def role_of_guarded(self):
        for i, role, addr in self.co.layout():
            if addr == self.g.addr:
                return role
        return None

    def gaps(self, t0, t1):
        """(median gap before t0, longest gap between tokens overlapping [t0, t1]) in ms."""
        st = self.stamps
        base = [b - a for a, b in zip(st, st[1:]) if b < t0]
        win = [b - a for a, b in zip(st, st[1:]) if b >= t0 and a <= t1]
        return (statistics.median(base) * 1e3 if base else 0.0, max(win) * 1e3 if win else 0.0)

    def close(self):
        try:
            self.co.close()
        except Exception:
            pass
        self.fleet.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


def _docked(mode):
    """Docked on mains for hours, then the cable is pulled: display off 5 s before sleep (the
    measured warning).  The guarded worker is primary of slice 1 and mid-answer."""
    kw = dict(standbys=True, shadow=True, hedge=True)
    if mode == "direct":
        kw["direct"] = True
    if mode == "shared-spare":
        kw = dict(standbys=False, spare=True)
    rig = Rig("docked", ["--trace-start", "391", "--sleep-real-s", "4"], guard_cfg={}, **kw)
    try:
        frozen = lambda: rig.events("child", "frozen")       # noqa: E731
        if not rig.run_until(frozen, 40, more_s=2.0):
            return False, "the trace never reached the sleep"
        co = rig.co
        t_warn = rig.events("guard", "leaving_soon")[0]["wall"]
        t_stage2 = [e for e in rig.events("guard", "stage") if e["n"] == 2 and e.get("why")][0]["wall"]
        t_sleep = frozen()[0]["wall"]
        done = rig.events("worker", "handoff_done")
        prom = [t for t, s in rig.logs if "goodbye handoff" in s]
        lost = [s for t, s in rig.logs if s.startswith("drop") and "primary" in s and t <= t_sleep]
        errs = []
        if not rig.correct():
            errs.append("output differs from the reference")
        if not prom or prom[0] > t_sleep:
            errs.append("no planned hand-off before the sleep")
        if lost:
            errs.append("a primary was dropped (not handed off): %s" % lost)
        if not done or not done[0].get("ok") or done[0].get("coords", 0) < 1:
            errs.append("the worker did not get its hand-off confirmed: %s" % done)
        if co.stats["planned_handoffs"] < 1 or co.stats["warnings"] < 1:
            errs.append("coordinator stats: %s" % {k: co.stats[k] for k in ("planned_handoffs", "warnings")})
        if rig.role_of_guarded() == "primary":
            errs.append("the guarded worker is still primary")
        base, pause = rig.gaps(t_warn, t_sleep + 2.0)
        note = ("%d tokens, warning %.1f s before sleep, hand-off confirmed %.0f ms after the guard's stage 2, "
                "longest gap between tokens %.0f ms (median before %.0f ms)" % (
                    len(rig.out), t_sleep - t_warn, (done[0]["wall"] - t_stage2) * 1e3 if done else -1,
                    pause, base))
        RESULTS.append(("docked " + mode, len(rig.out), t_sleep - t_warn,
                        (done[0]["wall"] - t_stage2) * 1e3 if done else None, base, pause))
        return not errs, "; ".join(errs) or note
    finally:
        rig.close()


def test_docked_unplug_dedicated_standby():
    return _docked("relayed")


def test_docked_unplug_direct_path():
    return _docked("direct")


def test_docked_unplug_one_shared_spare():
    """No dedicated standbys: one floating spare.  The warning makes the coordinator load the
    spare for the slice, replay the context into it and hand over, all inside the warning."""
    return _docked("shared-spare")


def test_memory_squeeze_stages():
    """The owner opens a 24 GiB app: the guard walks 1 -> 2 -> 3 (no new sessions, hand off,
    unload) and, when the memory is back, 2 -> 1 -> 0 (reload, then serve)."""
    rig = Rig("squeeze", ["--trace-start", "299", "--speed", "2", "--fast", "318:701"],
              standbys=True, shadow=True, hedge=True)
    try:
        def back():
            st = [e["n"] for e in rig.events("guard", "stage")]
            return st[-6:] == [1, 2, 3, 2, 1, 0]
        if not rig.run_until(back, 60, more_s=1.0):
            return False, "stages seen: %s" % [e["n"] for e in rig.events("guard", "stage")]
        ok = rig.co.settle(10)
        rig.generate(20)
        seen = [s.split("stage ")[1] for t, s in rig.logs if s.startswith("guard:") and "%d" % rig.g.port in s]
        sb = [e["bytes"] for e in rig.events("worker", "slice_bytes")]
        errs = []
        if not rig.correct():
            errs.append("output differs from the reference")
        if seen[-6:] != ["0 -> 1", "1 -> 2", "2 -> 3", "3 -> 2", "2 -> 1", "1 -> 0"]:
            errs.append("coordinator saw stages %s" % seen)
        if rig.co.stats["planned_handoffs"] < 1 or rig.co.stats["unloads"] < 1:
            errs.append("stats %s" % {k: rig.co.stats[k] for k in ("planned_handoffs", "unloads")})
        if sb[-3:] != [0, 16 * GiB, 16 * GiB]:
            errs.append("slice_bytes feedback to the guard: %s" % sb)
        if not ok or rig.role_of_guarded() != "standby":
            errs.append("after the squeeze the worker is %r, expected standby again" % rig.role_of_guarded())
        return not errs, "; ".join(errs) or "%d tokens; stages %s; slice_bytes reported %s" % (
            len(rig.out), ", ".join(seen[-6:]), [b // GiB for b in sb])
    finally:
        rig.close()


def test_brief_wakes_never_serve():
    """Lid shut, then three wakes of 2, 5 and 10 s with the lid still shut.  The worker must hold
    no weights and be attached to nothing during any of them, and come back after the real wake."""
    rig = Rig("brief-wakes", ["--trace-start", "291", "--speed", "4", "--sleep-real-s", "0.5",
                              "--fast", "4006:4060"], standbys=True, shadow=True, hedge=True)
    try:
        def back():
            st = rig.events("guard", "stage")
            return len(rig.events("guard", "wake")) >= 4 and st and st[-1]["n"] == 0
        if not rig.run_until(back, 70, more_s=0.5):
            return False, "stages seen: %s, wakes %d" % ([e["n"] for e in rig.events("guard", "stage")],
                                                         len(rig.events("guard", "wake")))
        rig.co.add_worker(rig.g.addr)        # the restarted process is offered again (discovery's job)
        rig.run_until(lambda: rig.role_of_guarded() == "standby", 10)
        ev = rig.events()
        t_sleep = [e["wall"] for e in ev if e["kind"] == "child" and e["ev"] == "frozen"][0]
        t_real = [e["wall"] for e in ev if e["kind"] == "guard" and e["ev"] == "wake"][3]   # lid opened
        t_back = [e["wall"] for e in ev if e["kind"] == "guard" and e["ev"] == "stage" and e["n"] == 0][-1]
        errs = []
        if not rig.correct():
            errs.append("output differs from the reference")
        attached = [s for t, s in rig.logs if t_sleep <= t <= t_back and s.startswith("attach")
                    and str(rig.g.addr) in s]
        if attached:
            errs.append("attached while it should not serve: %s" % attached)
        # during the three brief wakes: stage >= 3 the whole time, and no weights
        low = [e for e in ev if e["kind"] == "guard" and e["ev"] == "stage" and t_sleep <= e["wall"] < t_real
               and e["n"] < 3]
        if low:
            errs.append("stage below 3 during the brief wakes: %s" % low)
        loads = [e for e in ev if e["kind"] == "worker" and e["ev"] == "slice_bytes" and e["bytes"]
                 and t_sleep <= e["wall"] < t_real]
        if loads:
            errs.append("weights loaded during the brief wakes")
        if rig.role_of_guarded() != "standby":
            errs.append("not back as a standby after the real wake (role %r)" % rig.role_of_guarded())
        return not errs, "; ".join(errs) or "%d tokens; stages %s" % (
            len(rig.out), [e["n"] for e in rig.events("guard", "stage")])
    finally:
        rig.close()


def test_pause_file():
    """The owner's switch: touch the pause file -> the worker unloads at once; remove it -> it
    comes back."""
    rig = Rig("steady", ["--trace-start", "30", "--speed", "2"], standbys=True, shadow=True, hedge=True)
    try:
        rig.generate(40)
        stage = lambda: ([e["n"] for e in rig.events("guard", "stage")] or [None])[-1]     # noqa: E731
        if stage() != 0 or rig.role_of_guarded() != "primary":
            return False, "not serving before the pause (stage %r)" % stage()
        open(rig.pause_file, "w").close()
        t0 = time.time()
        if not rig.run_until(lambda: stage() == 3 and rig.role_of_guarded() is None, 15, more_s=1.0):
            return False, "pause file ignored (stage %r, role %r)" % (stage(), rig.role_of_guarded())
        t_off = [e["wall"] for e in rig.events("worker", "slice_bytes") if e["bytes"] == 0][-1]
        reasons = [e for e in rig.events("guard", "ineligible") if "paused" in e.get("reasons", [])]
        os.unlink(rig.pause_file)
        if not rig.run_until(lambda: stage() == 0 and rig.role_of_guarded() == "standby", 30, more_s=0.5):
            return False, "did not come back after the pause was lifted (stage %r)" % stage()
        errs = []
        if not rig.correct():
            errs.append("output differs from the reference")
        if not reasons:
            errs.append("guard did not report 'paused'")
        awdl = [e["ev"] for e in rig.events("awdl")]       # simulated helper: what the guard asked for
        if awdl != ["down", "up", "down"]:
            errs.append("AWDL requests %s, expected down (serving), up (paused), down (serving again)" % awdl)
        return not errs, "; ".join(errs) or "%d tokens; weights dropped %.1f s after the file appeared" % (
            len(rig.out), t_off - t0)
    finally:
        rig.close()


def _raw(addr, sid):
    import numpy as np
    sock = wire.connect(addr)
    sock.settimeout(10)

    def call(h, x=None):
        h = dict(h, sid=sid, tag=0, epoch=1)
        payload = b""
        if x is not None:
            meta, payload = wire.pack(np.asarray(x, dtype=np.int64))
            h.update(meta, kind="tokens")
        wire.send_msg(sock, h, payload)
        while True:
            rh, _ = wire.recv_msg(sock)
            if rh["t"] not in ("busy", "guard"):
                return rh
    return sock, call


def test_hooks_by_hand():
    """The hooks themselves, on one worker without a guard: pause intake (old session goes on, a
    new one is refused), unload (process and port stay, weights and sessions go), load with a
    budget, and what the worker reports about its footprint."""
    fleet = Fleet()
    try:
        w = fleet.spawn((0, 4), ctl=True)
        s1, a = _raw(w.addr, "old")
        s2, b = _raw(w.addr, "new")
        f = {"t": "fwd", "pos": 0, "T": 1, "iids": [1], "want": "hidden"}
        errs = []
        a({"t": "hello"})
        b({"t": "hello"})
        if a(f, [7])["t"] != "out":
            errs.append("plain forward failed")
        w.ctl("pause_intake")
        time.sleep(0.2)
        r = a({"t": "fwd", "pos": 1, "T": 1, "iids": [2], "want": "hidden"}, [8])
        if r["t"] != "out":
            errs.append("open session refused while intake is paused: %s" % r)
        r = b(f, [7])
        if r["t"] != "nack" or r.get("why") != "intake paused":
            errs.append("new session not refused while intake is paused: %s" % r)
        w.ctl("resume_intake")
        time.sleep(0.2)
        if b(f, [7])["t"] != "out":
            errs.append("new session refused after intake resumed")
        h = a({"t": "hello"})
        if not h.get("slice_bytes") or h["layers"] != [0, 4] or h["guard"]["stage"] != 0:
            errs.append("hello before unload: %s" % h)
        w.ctl("unload")
        time.sleep(0.3)
        h = a({"t": "hello"})
        if h["layers"] is not None or h["slice_bytes"] != 0:
            errs.append("still loaded after unload: %s" % h)
        if a({"t": "fwd", "pos": 2, "T": 1, "iids": [3], "want": "hidden"}, [9]).get("why") != "no engine":
            errs.append("unloaded worker did not answer 'no engine'")
        w.ctl("load", budget=10)                # far too small: must stay unloaded
        time.sleep(0.3)
        if a({"t": "hello"})["layers"] is not None:
            errs.append("loaded a slice larger than the budget")
        w.ctl("load", budget=1 << 40)
        w.ctl("report", stage=2, risk=0.4, safe_now=False, budget=123)
        time.sleep(0.4)
        h = a({"t": "hello"})
        if h["layers"] != [0, 4] or h["guard"]["risk"] != 0.4 or h["guard"]["stage"] != 2:
            errs.append("after reload: %s" % h)
        r = a({"t": "sync", "iids": []})
        if r["t"] != "sync_ack" or r.get("was") != 0:
            errs.append("sessions survived the unload: %s" % r)
        st = a({"t": "stats"})
        if st["guard"]["slice_bytes"] != h["slice_bytes"] or st["stats"]["unloads"] != 1:
            errs.append("stats: %s" % st)
        s1.close()
        s2.close()
        return not errs, "; ".join(errs)
    finally:
        fleet.close()


def test_risk_places_the_shared_spare():
    """No dedicated standbys, one floating spare.  The spare shadows the slice whose primary
    reports the highest risk, moves when another becomes riskier, and a confident leaving_soon
    turns into a hand-off before anything fails."""
    fleet = Fleet(worker_args=["--load-delay-ms", "20"])
    try:
        ws = fleet.spawn_many(LAYERS, ctl=True)
        spare = fleet.spawn(None)
        logs = []
        co = Coordinator([w.addr for w in ws], [], [spare.addr], Cfg(hang_s=15, rejoin_s=0.3),
                         log=lambda s: (logs.append(s), VERBOSE and print("     ", s)))
        prompt = [9, 8, 7]
        co.start(prompt)
        out = co.generate(20)
        errs = []

        def where():
            return [(i, role) for i, role, addr in co.layout() if addr == spare.addr]

        def wait(cond, what):
            end = time.time() + 8
            while time.time() < end:
                out.extend(co.generate(3))
                if cond():
                    return True
            errs.append("%s: spare is at %s" % (what, where()))
            return False
        if where():
            errs.append("spare attached with no risk reported: %s" % where())
        ws[1].ctl("report", stage=0, risk=0.6, safe_now=False)
        wait(lambda: where() == [(1, "standby")], "risk 0.6 on slice 1")
        ws[2].ctl("report", stage=0, risk=0.65, safe_now=False)
        out.extend(co.generate(10))
        if where() != [(1, "standby")]:
            errs.append("spare moved for a slice only slightly riskier: %s" % where())
        ws[2].ctl("report", stage=0, risk=0.9, safe_now=False)
        wait(lambda: where() == [(2, "standby")], "risk 0.9 on slice 2")
        ws[0].ctl("leaving_soon", lead_s=60, confidence=0.4, cause="locked")
        wait(lambda: where() == [(0, "standby")], "weak warning on slice 0")
        if co.stats["planned_handoffs"]:
            errs.append("a weak warning caused a hand-off")
        ws[0].ctl("leaving_soon", lead_s=5, confidence=0.9, cause="unplugged")
        wait(lambda: where() == [(0, "primary")], "confident warning on slice 0")
        out.extend(co.generate(10))
        if out != reference_generate(prompt, len(out)):
            errs.append("output differs from the reference")
        if co.stats["drops"] or co.stats["planned_handoffs"] != 1 or co.stats["risk_moves"] < 2:
            errs.append("stats: %s" % {k: co.stats[k] for k in ("drops", "planned_handoffs", "risk_moves")})
        co.close()
        return not errs, "; ".join(errs) or "%d tokens, spare moved %d times, 1 planned hand-off, 0 drops" % (
            len(out), co.stats["risk_moves"])
    finally:
        fleet.close()


RESULTS = []
TESTS = [test_hooks_by_hand, test_risk_places_the_shared_spare, test_docked_unplug_dedicated_standby,
         test_docked_unplug_direct_path, test_docked_unplug_one_shared_spare, test_memory_squeeze_stages,
         test_brief_wakes_never_serve, test_pause_file]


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
    if RESULTS:
        print("\nplanned hand-off on a 5 s warning (localhost, stand-in model):")
        print("| case | tokens | warning before sleep | hand-off confirmed after stage 2 | median gap | longest gap |")
        print("|---|---|---|---|---|---|")
        for name, n, lead, ho, base, pause in RESULTS:
            print("| %s | %d | %.1f s | %s | %.0f ms | %.0f ms |" % (
                name, n, lead, "%.0f ms" % ho if ho is not None else "-", base, pause))
    print("%d passed, %d failed" % (len(tests) - failed, failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
