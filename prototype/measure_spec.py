#!/usr/bin/env python3
"""Pipelined speculation on an emulated two-Mac and three-Mac chain: ms per token against the
draft's accuracy and the speculation depth, next to the chain without speculation and to
the timing model (swarmchain/draft.py: spec_model, expected_ms, break_even).

    python3 measure_spec.py                    # both layouts, about 7 min
    python3 measure_spec.py --quick            # fewer tokens and cells, about 1.5 min
    python3 measure_spec.py --layout 2 --rb-us 600     # each undone position costs a 0.6 ms replay

What is emulated, and with what:
  model time   engines/sleep_engine.py: every forward call sleeps --compute-ms (default 8).  No
               model runs; the tokens are the null engine's and are checked against its
               single-process reference in every cell.
  the link     --link-ms (default 4.65) each way on every worker except slice 0, which sits
               with the coordinator.  A rollback and its acknowledgement travel the link too.
  rollback     --rb-us per undone position inside the engine (default 0: an undo snapshot,
               which is what the MLX engine keeps for the last positions; 600: a replay).
  the draft    an oracle that is wrong with probability 1 - accuracy, answering at once.

Nothing here ran on a Mac, on MLX or on a real network.
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from swarmchain import wire                                   # noqa: E402
from swarmchain.harness import Fleet                          # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg           # noqa: E402
from swarmchain.draft import OracleDraft, spec_model, expected_ms, break_even, spec_period   # noqa: E402
from engines.null_engine import Engine as NullEngine          # noqa: E402

LAYOUTS = {2: [(0, 20), (20, 40)], 3: [(0, 14), (14, 27), (27, 40)]}


def reference(slices, prompt, n):
    """The same slices in one process, no chain and no sleeping: what the tokens must be.  (The
    null model is float32, so the numbers depend on where the model is cut.)"""
    import numpy as np
    es = [NullEngine("null:layers=40,d=2048,vocab=512", x, y) for x, y in slices]
    ss = [e.new_session() for e in es]
    toks, pos = list(prompt), 0
    while len(toks) < len(prompt) + n:
        h = es[0].embed(toks[pos:])
        for e, s in zip(es, ss):
            h = e.forward(s, h, pos)
        pos = len(toks)
        toks.append(int(np.argmax(es[-1].unembed(h[-1:])[0])))
    return toks


def net(addr, link_ms):
    sock = wire.connect(addr)
    try:
        sock.settimeout(5)
        wire.send_msg(sock, {"t": "net", "delay_ms": link_ms, "in_delay_ms": link_ms, "rb_link": True})
        wire.recv_msg(sock)
    finally:
        sock.close()


def run(ws, ref, n_prompt, tokens, depth, acc, seed=1, adapt=False, warm=10):
    cfg = Cfg(spec=depth, spec_adapt=adapt, detect_ms=5000, hang_s=60, rejoin_s=0)
    co = Coordinator([w.addr for w in ws], [], [], cfg)
    try:
        if depth:
            co.draft = OracleDraft(ref, acc, seed=seed, vocab=512)
        co.start(ref[:n_prompt])
        got = co.generate(warm)
        base = dict(co.stats)
        rb0 = dict(co.sp)
        k = len(co.stamps)
        got += co.generate(tokens)
        st = co.stamps[k - 1:]
        gaps = [(b - a) * 1e3 for a, b in zip(st, st[1:])]
        d = {key: co.stats[key] - base[key] for key in co.stats if key.startswith("spec")}
        rb_n = co.sp["rb_n"] - rb0["rb_n"]
        dn = {key: co.sp[key] - rb0[key] for key in co.sp}
        res = dict(miss_ms=dn["miss_s"] / dn["miss_n"] * 1e3 if dn["miss_n"] else None,
                   hit_ms=dn["hit_s"] / dn["hit_n"] * 1e3 if dn["hit_n"] else None,
                   ok=got == ref[n_prompt:n_prompt + warm + tokens], mean=sum(gaps) / len(gaps),
                   median=statistics.median(gaps), p90=sorted(gaps)[int(len(gaps) * 0.9)],
                   hits=d["spec_hits"], misses=d["spec_misses"], wasted=d["spec_wasted"], fed=d["spec_fed"],
                   off=d["spec_off"], rb_ms=(co.sp["rb_s"] - rb0["rb_s"]) / rb_n * 1e3 if rb_n else 0.0,
                   timing=co.timing(), nums=co.spec_numbers())
        return res
    finally:
        co.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=250)
    ap.add_argument("--layout", default="both", choices=["2", "3", "both"])
    ap.add_argument("--compute-ms", type=float, default=8.0)
    ap.add_argument("--link-ms", type=float, default=4.65)
    ap.add_argument("--rb-us", type=int, default=0)
    ap.add_argument("--acc", default="0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--depth", default="1,2,3")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    accs = [float(x) for x in a.acc.split(",")]
    depths = [int(x) for x in a.depth.split(",")]
    if a.quick:
        a.tokens, accs = 120, [0.5, 0.7, 0.9]
    out = a.out or os.path.join(HERE, "out", "measure_spec%s.md" % ("_rb%d" % a.rb_us if a.rb_us else ""))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model = "null:layers=40,d=2048,vocab=512,sleep_us=%d,rb_us=%d" % (int(a.compute_ms * 1000), a.rb_us)
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    lines = ["# Pipelined speculation on the emulated chain", "",
             "`python3 measure_spec.py %s` on %s.  Model time: a %.1f ms sleep per slice and position. "
             "Link: %.2f ms each way to every slice but the first. Rollback inside the engine: %d us per undone "
             "position. %d tokens per cell after 10 warm-up tokens; the draft is an oracle of the stated accuracy. "
             "No model, no Mac, no real network." % (" ".join(sys.argv[1:]), time.strftime("%Y-%m-%d"), a.compute_ms,
                                                    a.link_ms, a.rb_us, a.tokens), ""]
    bad = 0
    fleet = Fleet(worker_args=["--grace-ms", "250", "--engine", "sleep", "--engine-module", "engines.sleep_engine",
                               "--model", model])
    try:
        for n in ([2, 3] if a.layout == "both" else [int(a.layout)]):
            ws = fleet.spawn_many(LAYOUTS[n])
            ref = reference(LAYOUTS[n], prompt, a.tokens + 40)
            for w in ws[1:]:
                net(w.addr, a.link_ms)
            b = run(ws, ref, len(prompt), a.tokens, 0, 0.0)
            bad += not b["ok"]
            rts = [r["round_trip_ms"] for r in b["timing"]]
            T0 = sum(rts)
            lines += ["## %d slices on %d machines" % (n, n), "",
                      "Without speculation: **%.2f ms per token** (median %.2f, p90 %.2f). Round trip per slice "
                      "(coordinator's counters): %s ms; their sum %.2f ms." % (
                          b["mean"], b["median"], b["p90"], ", ".join("%.2f" % x for x in rts), T0), "",
                      "| depth | accuracy asked | accuracy realised | ms per token (mean) | median | p90 | against no "
                      "speculation | event model | closed form | next token after a right guess (ms) | after a wrong "
                      "guess (ms) | wasted slice steps per token |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            print(lines[-5], "\n", lines[-3], flush=True)
            # the event model adds the wait for a discarded step in flight by itself: give it only
            # the rollback proper (local: 0.3 ms as measured; remote: a round trip on the link)
            rb_list = [0.3] + [2 * a.link_ms + 0.3] * (n - 1)
            for depth in depths:
                for acc in accs:
                    r = run(ws, ref, len(prompt), a.tokens, depth, acc)
                    bad += not r["ok"]
                    g = r["hits"] + r["misses"]
                    p = r["hits"] / float(g) if g else 0.0
                    sim = spec_model(rts, depth, p, rb_list, tokens=4000)
                    R = max(0.0, (r["miss_ms"] or T0) - T0)
                    closed = expected_ms(rts, depth, p, R)
                    row = "| %d | %.1f | %.2f | **%.2f** | %.2f | %.2f | %.2fx | %.2f | %.2f | %s | %s | %.2f |%s" % (
                        depth, acc, p, r["mean"], r["median"], r["p90"], b["mean"] / r["mean"], sim, closed,
                        "%.2f" % r["hit_ms"] if r["hit_ms"] else "-", "%.2f" % r["miss_ms"] if r["miss_ms"] else "-",
                        r["wasted"] / float(a.tokens), "" if r["ok"] else " TOKENS WRONG")
                    lines.append(row)
                    print(row, flush=True)
            lines.append("")
            # where it breaks even, and what the switch does below it
            lines += ["Columns: *event model* = draft.spec_model with the round trips above, the realised accuracy "
                      "and a rollback of 0.3 ms on the first slice, a link round trip + 0.3 ms on the others; "
                      "*closed form* = p x H + (1 - p) x (T0 + R) with H from the model at this depth and R = the "
                      "measured time after a wrong guess minus T0.", "",
                      "Break-even accuracy R / (T0 - H + R) for three values of R (what a wrong guess costs beyond a "
                      "plain step):", ""]
            for depth in depths:
                lines.append("- depth %d: every guess right costs %.2f ms per token; break-even %s" % (
                    depth, spec_period(rts, depth),
                    ", ".join("%.0f%% at R = %.1f" % (100 * break_even(rts, depth, R), R) for R in (0.3, 2.0, 8.0))))
            lines.append("")
            lines += ["Adaptive switch (Cfg.spec_adapt, floor 30%), asked depth 3:", "",
                      "| draft | adaptive switch | ms per token | against no speculation | guesses checked | wasted "
                      "slice steps per token | switched off |", "|---|---|---|---|---|---|---|"]
            for acc, adapt in ((0.0, False), (0.0, True), (0.2, False), (0.2, True), (0.6, False), (0.6, True),
                               (0.9, False), (0.9, True)):
                r = run(ws, ref, len(prompt), a.tokens, 3, acc, adapt=adapt)
                bad += not r["ok"]
                row = "| always wrong | %s | %.2f | %.2fx | %d | %.2f | %s |" % (
                    "on" if adapt else "off", r["mean"], b["mean"] / r["mean"], r["hits"] + r["misses"],
                    r["wasted"] / float(a.tokens), "yes" if r["off"] else "no")
                if acc:
                    row = row.replace("always wrong", "right %.0f%% of the time" % (acc * 100))
                lines.append(row)
                print(row, flush=True)
            lines.append("")
            for w in ws:
                fleet.kill(w)
    finally:
        fleet.close()
    lines.append("Every cell's tokens equal the single-process reference: %s." % ("yes" if not bad else "NO (%d cells)" % bad))
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
