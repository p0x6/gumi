#!/usr/bin/env python3
"""Wall-clock measurements on localhost: tokens per second and the pause after a failure.

    python3 measure.py                      # contexts 200,1000,5000; about 15 minutes on 2 cores
    python3 measure.py --ctx 200 --runs 3   # quick

For each (mechanism, context) one conversation is built with a random prompt of `ctx` tokens.
Then, `runs` times: generate tokens, and at a random moment inside a token interval kill the
primary of one slice (slices in rotation).  The lost process is replaced by a fresh one before
the next trial.  Two numbers per trial:

  pause       the longest wait for a token after the signal: the largest of (signal -> next token)
              and every later gap between consecutive tokens in the trial.  This is the number in
              the tables.  The normal gap is NOT subtracted; it is listed separately.
  next_ms     literally "signal -> next token delivered".  It under-reports whenever the killed
              slice had already passed the current token on (the token in flight still arrives
              and the stall hits the one after), so it is only kept in the .jsonl.

  fault "kill"   = kill -9.  The kernel closes the socket, so the coordinator sees EOF at once.
  fault "silent" = SIGSTOP and never resumed: alive but unreachable, no EOF (like a pulled cable
                   or a sleeping laptop).  Only a timeout (--detect-ms) or a hedge can notice.
  fault "term"   = SIGTERM: the worker says goodbye and keeps serving until released.

Every trial's tokens are also compared with the single-process reference.
"""
import argparse
import json
import os
import random
import signal
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from swarmchain.harness import Fleet                         # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg          # noqa: E402
from swarmchain.engine import reference_generate             # noqa: E402

LAYERS = [(0, 4), (4, 8), (8, 12)]
MECHS = {   # name: (cfg kwargs, preloaded standbys?, floating spare?)
    "cold recovery (replay all)": (dict(shadow=False, hedge=False), True, False),
    "floating spare": (dict(shadow=False, hedge=False), False, True),
    "hedge only (cold standby)": (dict(shadow=False, hedge=True), True, False),
    "shadow only": (dict(shadow=True, hedge=False), True, False),
    "hedge + shadow": (dict(shadow=True, hedge=True), True, False),
}
TOK_PER_TRIAL = 24
KILL_AT = 10


def cell(mech, ctx, fault, runs, a, ref, rng, log):
    kw, standbys, spare = MECHS[mech]
    fleet = Fleet(worker_args=["--load-delay-ms", str(a.load_delay_ms), "--grace-ms", "60000"])
    SIG = {"kill": signal.SIGKILL, "silent": signal.SIGSTOP, "term": signal.SIGTERM}[fault]
    rows = []
    try:
        ws = fleet.spawn_many(LAYERS + (LAYERS if standbys else []) + ([None] if spare else []))
        cfg = Cfg(hedge_ms=a.hedge_ms, detect_ms=a.detect_ms, log=a.log, hang_s=120, rejoin_s=0, **kw)
        co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:6]] if standbys else [],
                         [ws[-1].addr] if spare else [], cfg)
        prompt = ref["prompt"]
        co.start(prompt)
        t0 = time.time()
        got = co.generate(8)
        build_s = time.time() - t0
        produced = list(got)
        co.settle(300)
        st = co.worker_stats()
        state_b = max(v.get("state_nbytes", 0) for v in st.values())
        for run in range(runs):
            victim_slice = run % 3
            info = {}

            def on_token(tok, i, now):
                if i == KILL_AT:
                    addr = [x for x in co.layout() if x[0] == victim_slice and x[1] == "primary"][0][2]
                    w = fleet.by_addr(addr)
                    info["w"] = w

                    def hit():
                        info["t_kill"] = time.time()
                        fleet.signal(w, SIG)
                    t = threading.Timer(rng.random() * info.get("gap", 0.005), hit)
                    info["timer"] = t
                    t.start()
                elif i == KILL_AT - 1:
                    g = [y - x for x, y in zip(co.stamps[-KILL_AT:], co.stamps[-KILL_AT + 1:])]
                    info["gap"] = statistics.median(g)
            n0 = len(co.stamps)
            got = co.generate(TOK_PER_TRIAL, on_token)
            produced += got
            info["timer"].join()
            stamps = co.stamps[n0:]
            gaps = [y - x for x, y in zip(stamps, stamps[1:])]
            normal = statistics.median(gaps[:KILL_AT - 1])
            after = [t for t in stamps if t > info["t_kill"]]
            nxt = after[0] - info["t_kill"]
            pause = max([nxt] + [y - x for x, y in zip(after, after[1:])])
            rows.append(dict(mech=mech, ctx=ctx, fault=fault, run=run, slice=victim_slice,
                             pause_ms=pause * 1e3, next_ms=nxt * 1e3, normal_gap_ms=normal * 1e3,
                             p90_gap_ms=sorted(gaps[:KILL_AT - 1])[-2] * 1e3, load1=os.getloadavg()[0],
                             tok_s=1.0 / normal, build_s=build_s, state_bytes=state_b,
                             context_at_kill=len(co.tokens) - TOK_PER_TRIAL + KILL_AT))
            log("  %-28s ctx=%-5d %-6s run %d slice %d: pause %8.1f ms  next %8.1f ms  (normal gap %.2f ms, %.0f tok/s, load %.1f)" % (
                mech, ctx, fault, run, victim_slice, pause * 1e3, nxt * 1e3, normal * 1e3, 1.0 / normal,
                os.getloadavg()[0]))
            # replace the lost process, let everything catch up before the next trial
            fleet.kill(info["w"])
            neww = fleet.spawn(None if spare else LAYERS[victim_slice])
            co.add_worker(neww.addr)
            end = time.time() + 30
            while not any(r.addr == neww.addr and r.ready for r in co.by_conn.values()) and time.time() < end:
                co.idle(0.02)
            co.settle(300)
        want = ref["tokens"][:len(produced)]
        okay = produced == want
        for r in rows:
            r["tokens_ok"] = okay
            r["stats"] = dict(co.stats)
        if not okay:
            log("  !!! TOKEN MISMATCH in %s ctx=%d %s" % (mech, ctx, fault))
        co.close()
    finally:
        fleet.close()
    return rows


def med(xs):
    return statistics.median(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="200,1000,5000")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--runs-big", type=int, default=3, help="runs per cell at context >= 5000")
    ap.add_argument("--faults", default="kill,silent,term")
    ap.add_argument("--mechs", default=None, help="comma-separated substrings to select mechanisms")
    ap.add_argument("--hedge-ms", type=float, default=30)
    ap.add_argument("--detect-ms", type=float, default=1000)
    ap.add_argument("--load-delay-ms", type=float, default=200)
    ap.add_argument("--log", default="coord", choices=["coord", "neighbour"])
    ap.add_argument("--out", default=os.path.join(HERE, "out", "measure"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
    ctxs = [int(c) for c in a.ctx.split(",")]
    mechs = [m for m in MECHS if not a.mechs or any(x in m for x in a.mechs.split(","))]
    rng = random.Random(1)
    rows = []
    t_all = time.time()
    for ctx in ctxs:
        runs = a.runs_big if ctx >= 5000 else a.runs
        prompt = [random.Random(ctx).randrange(512) for _ in range(ctx)]
        t = time.time()
        ref = dict(prompt=prompt, tokens=reference_generate(prompt, 8 + runs * TOK_PER_TRIAL))
        log("reference for ctx=%d: %.1f s" % (ctx, time.time() - t))
        for fault in a.faults.split(","):
            for mech in mechs:
                rows += cell(mech, ctx, fault, runs, a, ref, rng, log)
    with open(a.out + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    md = []
    md.append("Settings: hedge threshold %g ms, detector timeout %g ms, spare weight-load delay %g ms, log=%s, "
              "3 slices of 4 layers, %d CPU cores.  Total %.0f s." % (
                  a.hedge_ms, a.detect_ms, a.load_delay_ms, a.log, os.cpu_count(), time.time() - t_all))
    for fault in a.faults.split(","):
        md.append("")
        md.append("**Pause after %s** (ms; longest wait for a token after the signal; median / worst over runs)" % (
            {"kill": "kill -9 (EOF visible)", "silent": "silent stop (SIGSTOP, no EOF)",
             "term": "SIGTERM (goodbye)"}[fault]))
        md.append("")
        md.append("| mechanism | " + " | ".join("ctx %d median | ctx %d worst | runs" % (c, c) for c in ctxs) + " |")
        md.append("|---|" + "---|" * (3 * len(ctxs)))
        for mech in mechs:
            cells = []
            for c in ctxs:
                p = [r["pause_ms"] for r in rows if r["mech"] == mech and r["ctx"] == c and r["fault"] == fault]
                cells.append("%.0f | %.0f | %d" % (med(p), max(p), len(p)) if p else "- | - | 0")
            md.append("| %s | %s |" % (mech, " | ".join(cells)))
    md.append("")
    md.append("**Steady-state speed before the fault** (tokens per second = 1 / median gap, and that median gap in ms; median over all trials)")
    md.append("")
    md.append("| mechanism | " + " | ".join("ctx %d tok/s | ctx %d gap ms" % (c, c) for c in ctxs) + " |")
    md.append("|---|" + "---|" * (2 * len(ctxs)))
    for mech in mechs:
        cells = []
        for c in ctxs:
            p = [r["tok_s"] for r in rows if r["mech"] == mech and r["ctx"] == c]
            g = [r["normal_gap_ms"] for r in rows if r["mech"] == mech and r["ctx"] == c]
            cells.append("%.0f | %.1f" % (med(p), med(g)) if p else "- | -")
        md.append("| %s | %s |" % (mech, " | ".join(cells)))
    ld = [r["load1"] for r in rows]
    md.append("")
    md.append("1-minute load average during the trials: min %.1f, median %.1f, max %.1f (%d cores)." % (
        min(ld), med(ld), max(ld), os.cpu_count()))
    md.append("")
    md.append("Per-conversation state held by one slice (4 layers, largest replica): " + ", ".join(
        "ctx %d: %.1f MB" % (c, max(r["state_bytes"] for r in rows if r["ctx"] == c) / 1e6) for c in ctxs))
    bad = [r for r in rows if not r["tokens_ok"]]
    md.append("")
    md.append("Tokens equal to the single-process reference in %d of %d trials." % (len(rows) - len(bad), len(rows)))
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    open(a.out + ".log", "w").write("\n".join(lines) + "\n")
    print("\n".join(md))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
