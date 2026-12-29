#!/usr/bin/env python3
"""Cost of the output rule and of the lag bound, on localhost and with an artificial hop delay.

    python3 measure_rule.py            # about 2 minutes

Layout: 3 slices, a fed standby per slice, hedging on.  For each network setting the variants are
run in alternation (A B C A B C ...) on the same workers so that background load hits them equally.
tok/s = tokens / wall time of a block of generated tokens.
"""
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from swarmchain.harness import Fleet, set_net               # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg         # noqa: E402
from swarmchain.engine import reference_generate            # noqa: E402

L = [(0, 4), (4, 8), (8, 12)]
VARIANTS = [("rule off", dict()), ("output rule on", dict(output_rule=True)),
            ("lag bound 4", dict(max_lag=4)), ("lag bound 1", dict(max_lag=1)),
            ("rule + lag bound 1", dict(output_rule=True, max_lag=1))]
NETS = [("localhost, no added delay", dict(), 120),
        ("5 ms per hop + 0-3 ms jitter", dict(delay_ms=5, jitter_ms=3), 60),
        ("20 ms per hop + 0-10 ms jitter", dict(delay_ms=20, jitter_ms=10), 30),
        ("5 ms per hop, 5% of hops stall 100 ms", dict(delay_ms=5, stall_prob=0.05, stall_ms=100), 60)]
ROUNDS = 4


def main():
    out = []
    fleet = Fleet()
    ws = fleet.spawn_many(L + L)
    bad = 0
    try:
        for net_name, net, n in NETS:
            for i, w in enumerate(ws):
                set_net(w.addr, seed=i + 1, **net)
            res = {v: [] for v, _ in VARIANTS}
            agg = {v: dict(rule_waits=0, rule_wait_ms=0.0, lag_waits=0, lag_wait_ms=0.0, hedges=0, tokens=0)
                   for v, _ in VARIANTS}
            for rnd in range(ROUNDS):
                for v, kw in VARIANTS:
                    co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:]], [],
                                     Cfg(shadow=True, hedge=True, hang_s=30, rejoin_s=0, **kw))
                    prompt = [3 + rnd, 1, 4, 1, 5]
                    co.start(prompt)
                    co.generate(5)
                    co.settle(10)
                    t = time.time()
                    got = co.generate(n)
                    dt = time.time() - t
                    res[v].append(n / dt)
                    for k in agg[v]:
                        agg[v][k] += co.stats.get(k, 0)
                    agg[v]["tokens"] += n
                    if got != reference_generate(prompt, n + 5)[5:]:
                        bad += 1
                    co.close()
            base = statistics.median(res["rule off"])
            out.append("")
            out.append("**%s** (%d blocks of %d tokens per variant, load average %.1f)" % (
                net_name, ROUNDS, n, os.getloadavg()[0]))
            out.append("")
            out.append("| variant | tok/s median | min | max | vs rule off | rule waits per 1000 tokens | mean rule wait ms | lag waits per 1000 tokens | mean lag wait ms | hedges per 1000 tokens |")
            out.append("|---|---|---|---|---|---|---|---|---|---|")
            for v, _ in VARIANTS:
                r, a = res[v], agg[v]
                k = 1000.0 / a["tokens"]
                out.append("| %s | %.1f | %.1f | %.1f | %+.0f%% | %.0f | %.1f | %.0f | %.1f | %.0f |" % (
                    v, statistics.median(r), min(r), max(r), 100 * (statistics.median(r) / base - 1),
                    a["rule_waits"] * k, a["rule_wait_ms"] / max(1, a["rule_waits"]),
                    a["lag_waits"] * k, a["lag_wait_ms"] / max(1, a["lag_waits"]), a["hedges"] * k))
            print("\n".join(out[-(len(VARIANTS) + 5):]), flush=True)
    finally:
        fleet.close()
    out.append("")
    out.append("Token mismatches against the reference: %d" % bad)
    print(out[-1])
    open(os.path.join(HERE, "out", "rule.md"), "w").write("\n".join(out) + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
