#!/usr/bin/env python3
"""Throughput against the number of simultaneous conversations, on virtual Macs with the
timings of the real ones injected into the stand-in:

    compute   8 ms per slice per token, one step at a time per Mac (the GPU)
    link      4.65 ms each way between the coordinator's Mac and every other Mac

    python3 node/tests/bench_concurrency.py                 # 2 and 3 Macs; 1, 2, 3, 4, 8 conversations
    python3 node/tests/bench_concurrency.py --macs 2 --n 1,4 --tokens 80 --json out.json

What is real: the processes, mutual TLS, the coordinator, the workers' engine lock, the
scheduling.  What is not: the model (its time is a sleep) and the network (its delay is a timer).
"""
import argparse
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vmac import World, Failed                              # noqa: E402

COMPUTE_MS, HOP_MS = 8.0, 4.65


def ideal(n_macs, n_conv, compute=COMPUTE_MS, hop=HOP_MS):
    """Tokens/s if software cost nothing: a token's own cycle is every slice's compute plus a
    round trip per remote Mac; N conversations overlap until one Mac's GPU is busy all the time."""
    cycle = n_macs * compute + (n_macs - 1) * 2 * hop
    return min(n_conv * 1e3 / cycle, 1e3 / compute)


def measure(n_macs, counts, tokens, compute=COMPUTE_MS, hop=HOP_MS, say=print):
    w = World()
    rows = []
    try:
        budget = {2: 7000, 3: 5000}.get(n_macs, 12600 // n_macs + 800)
        a = w.found("mac-a", budget, SWARM_TEST_COMPUTE_MS=compute)
        a.up_args = ["--max-conversations", str(max(counts)), "--redundancy", "none"]
        a.extra_env["SWARM_MAX_KEPT_CONVERSATIONS"] = str(max(counts) + 1)
        a.up()
        for i in range(1, n_macs):
            m = w.join(a, "mac-%s" % "abcdefgh"[i], budget, SWARM_TEST_COMPUTE_MS=compute, SWARM_TEST_HOP_MS=hop,
                       SWARM_TEST_IN_MS=hop)
            m.up()
        end = time.time() + 30
        st = None
        while time.time() < end:
            st = a.status()
            if st.get("serving") and sum(1 for n in st["nodes"] for h in n["held"] if h["role"] == "primary") == n_macs:
                break
            time.sleep(0.3)
        else:
            raise Failed("not serving on %d Macs: %s" % (n_macs, st and st.get("plan")))

        def ask(i, out, n=tokens):
            body = dict(messages=[{"role": "user", "content": "Question number %d, please." % i}], temperature=0,
                        max_tokens=n, user="bench-%d" % i)
            code, r = a.http("POST", "/v1/chat/completions", body, timeout=600)
            out[i] = r["swarm"] if code == 200 else None
            if code == 200:
                out[i]["n"] = r["usage"]["completion_tokens"]
        for i in range(max(counts)):                        # connections made, prompts computed
            ask(i, {}, 3)
        for n in counts:
            out = {}
            ths = [threading.Thread(target=ask, args=(i, out)) for i in range(n)]
            t0 = time.time()
            for t in ths:
                t.start()
            for t in ths:
                t.join(900)
            wall = time.time() - t0
            if any(out.get(i) is None for i in range(n)):
                raise Failed("a request failed at %d conversations" % n)
            per = [out[i]["tokens_per_second"] for i in range(n)]
            split = out[0].get("timing") or []
            row = dict(macs=n_macs, conversations=n, per_conversation_tok_s=round(sum(per) / n, 2),
                       slowest_tok_s=round(min(per), 2), fastest_tok_s=round(max(per), 2),
                       aggregate_tok_s=round(sum(per), 2), wall_tok_s=round(sum(out[i]["n"] for i in range(n)) / wall, 2),
                       ideal_tok_s=round(ideal(n_macs, n, compute, hop), 2),
                       round_trip_ms=[r.get("round_trip_ms") for r in split], tokens=tokens)
            rows.append(row)
            say("%d Macs, %d conversation%s: aggregate %6.1f tok/s (ideal %6.1f), each %5.1f (slowest %5.1f, fastest %5.1f)" % (
                n_macs, n, " " if n == 1 else "s", row["aggregate_tok_s"], row["ideal_tok_s"], row["per_conversation_tok_s"],
                row["slowest_tok_s"], row["fastest_tok_s"]))
    finally:
        w.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--macs", default="2,3")
    ap.add_argument("--n", default="1,2,3,4,8")
    ap.add_argument("--tokens", type=int, default=150)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = []
    for k in [int(x) for x in a.macs.split(",")]:
        rows += measure(k, [int(x) for x in a.n.split(",")], a.tokens)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(kind="swarm-concurrency-emulation", compute_ms=COMPUTE_MS, hop_ms_each_way=HOP_MS, rows=rows), f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
