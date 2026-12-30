#!/usr/bin/env python3
"""Does a slice run slower when it works in bursts, and does keeping the GPU busy fix it?

In a chain each Mac computes for a few milliseconds per token and then waits for
the other Macs and the network. Measured on two real Macs, the model time per
token in the chain was about twice the back-to-back time. This script reproduces
that on ONE Mac: it runs half of the model one token at a time and puts a gap
after every step, three ways:

  idle       sleep through the gap (what a worker does today)
  keep-warm  fill the gap with tiny GPU operations, so the GPU never goes idle
  (gap 0)    back to back, the baseline

and prints the model time per step for each. If keep-warm brings the step time
back near the baseline, a worker should keep the GPU warm while an answer is
in flight.

    python3 burst_bench.py --model /path/to/model [--gaps 0,10,25] [--tokens 60]

Stop any running swarm node on this Mac first: this loads half the model itself.
Only timings are saved (no text, no token ids).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WARMUP, PROMPT_LEN = 8, 21


def one(model_path, gap_ms, mode, n_tokens, warm_size):
    os.environ["SWARM_MLX_THREAD"] = "0"            # everything on this thread, so keep-warm can share it
    import numpy as np
    import mlx.core as mx
    sys.path.insert(0, HERE)
    from mlx_engine import Engine
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    text = cfg.get("text_config", cfg)
    n_layers = int(text.get("num_hidden_layers", cfg.get("num_hidden_layers")))
    vocab = int(text.get("vocab_size", cfg.get("vocab_size", 32000)))
    half = n_layers // 2
    eng = Engine(model_path, 0, half)
    sess = eng.new_session()
    ids = [(1000 + i * 37) % vocab for i in range(PROMPT_LEN)]
    pos = 0
    h = eng.forward(sess, eng.embed(ids), pos)
    pos += len(ids)
    a = mx.array(np.random.rand(warm_size, warm_size).astype(np.float32))
    mx.eval(a)
    warm_ops = 0

    def gap():
        nonlocal warm_ops
        if gap_ms <= 0:
            return
        end = time.perf_counter() + gap_ms / 1e3
        if mode == "keep-warm":
            while time.perf_counter() < end:
                mx.eval(a @ a)
                warm_ops += 1
        else:
            time.sleep(gap_ms / 1e3)

    times = []
    for i in range(WARMUP + n_tokens):
        tok = (2000 + i * 53) % vocab                # fixed tokens: content does not matter for timing
        t0 = time.perf_counter()
        h = eng.forward(sess, eng.embed([tok]), pos)
        dt = time.perf_counter() - t0
        pos += 1
        if i >= WARMUP:
            times.append(dt)
        gap()
    ts = sorted(times)
    out = {"gap_ms": gap_ms, "mode": mode, "layers": [0, half],
           "step_ms_median": 1e3 * ts[len(ts) // 2], "step_ms_mean": 1e3 * sum(ts) / len(ts),
           "step_ms_p90": 1e3 * ts[int(len(ts) * 0.9)], "step_ms_worst": 1e3 * ts[-1],
           "warm_ops_per_gap": (warm_ops / float(WARMUP + n_tokens)) if gap_ms > 0 else 0,
           "warm_size": warm_size}
    print("RESULT " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gaps", default="0,10,25", help="gap after each step, ms (comma separated)")
    ap.add_argument("--tokens", type=int, default=60)
    ap.add_argument("--warm-size", type=int, default=256, help="keep-warm: side of the small matrix multiplied in the gap")
    ap.add_argument("--one", default="", help=argparse.SUPPRESS)
    ap.add_argument("--out", default=os.path.expanduser("~/swarm-results"))
    a = ap.parse_args()
    if a.one:
        gap, mode = a.one.split(":")
        return one(a.model, float(gap), mode, a.tokens, a.warm_size)
    cases = []
    for g in [float(x) for x in a.gaps.split(",") if x.strip()]:
        cases.append((g, "idle"))
        if g > 0:
            cases.append((g, "keep-warm"))
    print("Half of the model, one token per step, %d steps timed per case. Each case is its own process.\n" % a.tokens)
    print("%8s  %-10s  %10s  %8s  %8s  %8s" % ("gap ms", "in the gap", "step median", "mean", "p90", "worst"))
    results, base = [], None
    for g, mode in cases:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--model", a.model, "--tokens", str(a.tokens),
                            "--warm-size", str(a.warm_size), "--one", "%g:%s" % (g, mode)],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if p.returncode != 0 or not line:
            print("%8g  %-10s  FAILED (exit %s)\n%s" % (g, mode, p.returncode, (p.stderr or p.stdout)[-1200:]))
            results.append({"gap_ms": g, "mode": mode, "failed": True})
            continue
        r = json.loads(line[0][7:])
        results.append(r)
        if g == 0:
            base = r["step_ms_median"]
        label = "nothing" if g == 0 else ("sleep" if mode == "idle" else "keep warm")
        print("%8g  %-10s  %8.2f ms  %8.2f  %8.2f  %8.2f%s" % (
            g, label, r["step_ms_median"], r["step_ms_mean"], r["step_ms_p90"], r["step_ms_worst"],
            ("   x%.2f of back-to-back" % (r["step_ms_median"] / base)) if base and g > 0 else ""))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "burst-bench-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    with open(path, "w") as f:
        json.dump({"tokens": a.tokens, "results": results}, f, indent=1)
    print("\nSaved " + path)


if __name__ == "__main__":
    main()
