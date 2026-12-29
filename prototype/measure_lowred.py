#!/usr/bin/env python3
"""Low-redundancy mode measurements: pause after an unwarned failure of a primary, and what the
checkpoint holders cost while nothing fails.  Stand-in model, localhost; see RESULTS.md for how
to read the numbers.

    python3 measure_lowred.py pause --ctx 200 --link local --trials 2
    python3 measure_lowred.py pause --ctx 1000 --link wired --modes plain,ck64,ck64+preload,dedicated
    python3 measure_lowred.py freeze --ctx 1000
    python3 measure_lowred.py overhead

Output: markdown rows on stdout and appended to out/lowred.md.
"""
import argparse
import os
import random
import signal
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from swarmchain.harness import Fleet, set_net          # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg    # noqa: E402
from swarmchain.engine import reference_generate       # noqa: E402

L = [(0, 4), (4, 8), (8, 12)]
RPAD = 21500000          # fixed-size state per slice in the "real-sized" rows: 64.4 MB / 3 slices
LINKS = {  # name: (hop delay ms, link Mbit/s, model spec)
    "local": (0, 0, None),
    "wired": (1, 1000, "standin:rpad=%d" % RPAD),
    "wifi": (10, 100, "standin:rpad=%d" % RPAD),
}
LOAD_MS = 1100           # measured: a 14-layer slice (6.9 GB) from a warm disk cache


def build(mode, link, load_ms=LOAD_MS, **cfg):
    delay, bw, model = LINKS[link]
    args = ["--grace-ms", "250", "--load-delay-ms", str(load_ms)] + (["--model", model] if model else [])
    fleet = Fleet(worker_args=args)
    # ck_timeout_s: the artificial link delivers a payload all at once after bytes/speed, so the
    # restoring replica must be willing to wait that long (a real slow link trickles and would
    # not trip an inactivity timeout)
    kw = dict(hang_s=60, rejoin_s=0.3, detect_ms=1000, hello_s=3.0, ck_timeout_s=1.0 if link == "local" else 15.0)
    standbys = spares = holders = 0
    if mode == "none":
        pass
    elif mode == "dedicated":
        standbys = 3
        kw.update(shadow=True, hedge=True)
    elif mode == "plain":
        spares = 1
    else:                                   # ckN[+preload]
        spares, holders = 1, 1
        kw.update(checkpoint=int(mode.split("+")[0][2:]), preload="preload" in mode)
    kw.update(cfg)
    ws = fleet.spawn_many(L + (L if standbys else []) + [None] * (spares + holders))
    for w in ws:
        set_net(w.addr, delay_ms=delay, bw_mbps=bw)
    prim = ws[:3]
    rest = ws[3:]
    stand = rest[:standbys]
    sp = rest[standbys:standbys + spares]
    ho = rest[standbys + spares:]
    logs = []
    co = Coordinator([w.addr for w in prim], [w.addr for w in stand], [w.addr for w in sp], Cfg(**kw),
                     holders=[w.addr for w in ho], log=lambda s: logs.append((time.time(), s)))
    return fleet, co, prim, logs, model


def one_pause(mode, link, ctx, ref, fault="kill", gen=150, **cfg):
    fleet, co, prim, logs, model = build(mode, link, **cfg)
    try:
        prompt = ref["prompt"]
        if "preload" in mode:
            co.slices[1].primary.risk = 0.2       # as if its owner guard had reported it the riskiest (below the
                                                  # level at which the spare would shadow it): the spare preloads
                                                  # THIS slice's weights, the best case for preload
        co.start(prompt)
        stamps, info = [], {}

        def on_token(tok, i, now):
            stamps.append(now)
            if i == gen - 1:
                if "preload" in mode:
                    co.idle(0.0)
                w = fleet.by_addr([a for k, r, a in co.layout() if k == 1 and r == "primary"][0])
                info["t"] = time.time()
                fleet.kill(w) if fault == "kill" else fleet.signal(w, signal.SIGSTOP)
        if "preload" in mode:
            co.generate(2, on_token=None)
            co.idle(2 * LOAD_MS / 1e3 + 0.3)      # time for the idle spare to load the riskiest slice (twice: it guessed first)
            out = co.tokens[len(prompt):]
            out += co.generate(gen + 10 - len(out), lambda t, i, now: on_token(t, i + 2, now))
        else:
            out = co.generate(gen + 10, on_token)
        ok = out == ref["out"][:len(out)]
        after = [info["t"]] + [x for x in stamps if x > info["t"]]
        pause = max(b - a for a, b in zip(after, after[1:])) * 1e3
        before = [b - a for a, b in zip(stamps, stamps[1:]) if b < info["t"]]
        r = co.restores[-1] if co.restores else {}
        return dict(ok=ok, pause=pause, gap=statistics.median(before) * 1e3, restore=r,
                    replayed=co.stats["replayed"], stats=dict(co.stats))
    finally:
        try:
            co.close()
        except Exception:
            pass
        fleet.close()


def reference(ctx, model, n=170):
    rng = random.Random(ctx)
    prompt = [rng.randrange(512) for _ in range(ctx)]
    return {"prompt": prompt, "out": reference_generate(prompt, n, model)}


def emit(line, f):
    print(line, flush=True)
    f.write(line + "\n")
    f.flush()


def cmd_pause(a, f):
    ref = reference(a.ctx, LINKS[a.link][2])
    emit("\n**pause after kill -9 of the primary of slice 1**, context %d, link %s, spare load %d ms, %d trial(s)\n" % (
        a.ctx, a.link, LOAD_MS, a.trials), f)
    emit("| mode | pause ms (each trial) | of which: restore from holder ms | snapshot at / tail replayed | "
         "replayed from coordinator | bytes fetched from holder | median gap before ms | output correct |", f)
    emit("|---|---|---|---|---|---|---|---|", f)
    for mode in a.modes.split(","):
        rs = [one_pause(mode, a.link, a.ctx, ref) for _ in range(a.trials)]
        r = rs[-1]["restore"]
        emit("| %s | %s | %s | %s | %d | %s | %.1f | %s |" % (
            mode, ", ".join("%.0f" % x["pause"] for x in rs),
            ", ".join("%.0f" % x["restore"]["ms"] for x in rs if x["restore"].get("ms")) or "-",
            "%d / %d" % (r["pos"], r["tail"]) if r else "-", rs[-1]["replayed"],
            "%.1f MB" % (r["nbytes"] / 1e6) if r.get("nbytes") else "-",
            statistics.median(x["gap"] for x in rs), "yes" if all(x["ok"] for x in rs) else "NO"), f)


def cmd_freeze(a, f):
    ref = reference(a.ctx, None)
    emit("\n**pause after SIGSTOP (no connection close) of the primary of slice 1**, context %d, localhost, "
         "failure detector 1000 ms, spare load %d ms, %d trial(s)\n" % (a.ctx, LOAD_MS, a.trials), f)
    emit("| mode | pause ms (each trial) | suspicions | output correct |", f)
    emit("|---|---|---|---|", f)
    for name, mode, cfg in (("checkpoint N=64, wait for the detector", "ck64", {}),
                            ("checkpoint N=64, start on suspicion at 100 ms", "ck64", dict(suspect_ms=100)),
                            ("checkpoint N=64, suspicion 100 ms + preloaded weights", "ck64+preload", dict(suspect_ms=100)),
                            ("plain replay, wait for the detector", "plain", {}),
                            ("plain replay, start on suspicion at 100 ms", "plain", dict(suspect_ms=100)),
                            ("dedicated warm standby, hedge at 30 ms", "dedicated", {})):
        rs = [one_pause(mode, "local", a.ctx, ref, fault="stop", **cfg) for _ in range(a.trials)]
        emit("| %s | %s | %s | %s |" % (name, ", ".join("%.0f" % x["pause"] for x in rs),
                                       ", ".join(str(x["stats"]["suspicions"]) for x in rs),
                                       "yes" if all(x["ok"] for x in rs) else "NO"), f)


def cmd_overhead(a, f):
    emit("\n**steady state, nothing failing**: context 200, 300 tokens, localhost\n", f)
    emit("| mode | tokens/s | bytes per token sent to holders (3 slices) | of which snapshots | held by the holder at the end |", f)
    emit("|---|---|---|---|---|", f)
    n = 300
    for name, mode, link in (("3 primaries only", "none", "local"), ("dedicated warm standbys", "dedicated", "local"),
                             ("checkpoint N=16", "ck16", "local"), ("checkpoint N=64", "ck64", "local"),
                             ("checkpoint N=256", "ck256", "local"),
                             ("checkpoint N=64, real-sized fixed state (21.5 MB per slice)", "ck64", "wired0"),
                             ("checkpoint N=256, real-sized fixed state", "ck256", "wired0")):
        LINKS["wired0"] = (0, 0, LINKS["wired"][2])
        fleet, co, prim, logs, model = build(mode, link)
        try:
            rng = random.Random(1)
            co.start([rng.randrange(512) for _ in range(200)])
            co.generate(5)
            t = time.time()
            co.generate(n)
            dt = time.time() - t
            co.idle(0.5)
            ws = co.worker_stats()
            logs_b = sum(v.get("ck_bytes_out", 0) for v in ws.values())
            snaps = sum(v.get("ck_snaps", 0) for v in ws.values())
            held = 0
            if co.holders:
                from swarmchain import wire
                s = wire.connect(co.holders[0].addr)
                wire.send_msg(s, {"t": "stats"})
                held = wire.recv_msg(s)[0]["stats"]["held_nbytes"]
                s.close()
            emit("| %s | %.0f | %s | %s | %s |" % (
                name, n / dt, "%.0f" % (logs_b / (n + 5)) if co.holders else "-",
                "%d snapshots" % snaps if co.holders else "-", "%.1f MB" % (held / 1e6) if co.holders else "-"), f)
        finally:
            co.close()
            fleet.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pause", "freeze", "overhead"])
    ap.add_argument("--ctx", type=int, default=200)
    ap.add_argument("--link", default="local", choices=["local", "wired", "wifi"])
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--modes", default="dedicated,plain,ck16,ck64,ck256,ck64+preload")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", "lowred.md"), "a") as f:
        {"pause": cmd_pause, "freeze": cmd_freeze, "overhead": cmd_overhead}[a.what](a, f)


if __name__ == "__main__":
    main()
