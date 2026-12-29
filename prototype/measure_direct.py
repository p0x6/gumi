#!/usr/bin/env python3
"""Per-token latency: relayed (coordinator relays every hop) against direct (worker to worker).

    python3 measure_direct.py                 # about 1 minute
    python3 measure_direct.py --secure        # the same over mutual TLS, plus TLS overhead per hop

3 slices of 4 layers on localhost, stand-in model, one conversation, `--tokens` tokens per cell
after a warm-up.  The artificial link delay is applied by the workers:

  "reply hop only"   what the harness did before: a worker delays what it SENDS (its reply to the
                     coordinator; in direct mode also its push to the next slice).  The
                     coordinator -> worker hop costs nothing, so relayed pays n delays per token
                     and direct pays n as well: this model cannot show the difference.
  "both directions"  additionally every worker delays what the COORDINATOR sends it (in_delay).
                     Relayed then pays 2n delays per token, direct pays n + 1.

Numbers are the median and the 90th percentile gap between consecutive tokens, in ms.
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from swarmchain.harness import Fleet, set_net                # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg          # noqa: E402
from swarmchain.engine import reference_generate             # noqa: E402

LAYERS = [(0, 4), (4, 8), (8, 12)]


def gaps(co, n):
    k = len(co.stamps)
    out = co.generate(n)
    st = co.stamps[k:]
    return out, [(b - a) * 1e3 for a, b in zip(st, st[1:])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=60)
    ap.add_argument("--delays", default="0,5,20")
    ap.add_argument("--secure", action="store_true", help="run over mutual TLS (swarmnet) and report its overhead")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "measure_direct"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    delays = [float(x) for x in a.delays.split(",")]
    prompt = [7, 8, 9, 10]
    lines, bad = [], 0
    variants = [("plain TCP", None)]
    testnet = None
    if a.secure:
        from swarmchain.secure import TestNet
        testnet = TestNet()
        variants.append(("mutual TLS", testnet))
    res = {}
    try:
        for vname, tn in variants:
            fleet = Fleet(worker_args=["--grace-ms", "250"], testnet=tn)
            sec = tn.identity("coordinator") if tn else None
            try:
                ws = fleet.spawn_many(LAYERS + LAYERS)
                for standby, label in ((False, "3 primaries, no standby"), (True, "warm standbys + output rule")):
                    for model in ("reply hop only", "both directions"):
                        for d in delays:
                            if d == 0 and model == "both directions":
                                continue
                            row = {}
                            for direct in (False, True):
                                for w in ws:
                                    set_net(w.addr, delay_ms=d, in_delay_ms=d if model == "both directions" else 0,
                                            sec=sec)
                                cfg = Cfg(direct=direct, shadow=standby, output_rule=standby, hedge=False,
                                          detect_ms=5000, ensure_ms=2000, hang_s=60)
                                co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:]] if standby else [],
                                                 [], cfg, sec=sec)
                                co.start(prompt)
                                want = reference_generate(prompt, 8 + a.tokens)
                                got, _ = gaps(co, 8)
                                co.settle(10)
                                more, g = gaps(co, a.tokens)
                                bad += (got + more) != want
                                row[direct] = (statistics.median(g), sorted(g)[int(len(g) * 0.9)], dict(co.stats))
                                co.close()
                                time.sleep(0.1)
                            res[(vname, label, model, d)] = row
                            print("%-10s %-28s %-15s delay %4.0f ms: relayed %7.2f  direct %7.2f  (p90 %7.2f / %7.2f)" % (
                                vname, label, model, d, row[False][0], row[True][0], row[False][1], row[True][1]), flush=True)
            finally:
                fleet.close()
    finally:
        if testnet:
            testnet.close()
    for vname, _ in variants:
        lines.append("")
        lines.append("**%s**: gap between tokens in ms, median (p90), %d tokens per cell" % (vname, a.tokens))
        lines.append("")
        lines.append("| setup | delay model | delay per hop | relayed | direct | direct / relayed |")
        lines.append("|---|---|---|---|---|---|")
        for (v, label, model, d), row in res.items():
            if v != vname:
                continue
            lines.append("| %s | %s | %g ms | %.2f (%.2f) | %.2f (%.2f) | %.2f |" % (
                label, model, d, row[False][0], row[False][1], row[True][0], row[True][1], row[True][0] / row[False][0]))
    if a.secure:
        lines.append("")
        lines.append("**TLS overhead** (mutual TLS minus plain TCP, median gap, no artificial delay)")
        lines.append("")
        lines.append("| setup | mode | plain ms/token | TLS ms/token | extra per token | messages per token | extra per message |")
        lines.append("|---|---|---|---|---|---|---|")
        for (v, label, model, d), row in res.items():
            if v != "plain TCP" or d != 0:
                continue
            tls = res[("mutual TLS", label, model, d)]
            for direct in (False, True):
                st = label.startswith("warm")
                # data-bearing frames per token: relayed 2 per slice (+1 per standby); direct n+1 (+1 per standby)
                msgs = (4 if direct else 6) + (3 if st else 0)
                p, t = row[direct][0], tls[direct][0]
                lines.append("| %s | %s | %.2f | %.2f | %.2f ms | %d | %.0f us |" % (
                    label, "direct" if direct else "relayed", p, t, t - p, msgs, (t - p) / msgs * 1e3))
    lines.append("")
    lines.append("Tokens equal to the single-process reference in every cell: %s." % ("yes" if not bad else "NO (%d cells differ)" % bad))
    open(a.out + ("_secure" if a.secure else "") + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
