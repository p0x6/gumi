#!/usr/bin/env python3
"""Check whether two Macs compute exactly the same thing. Apple Silicon only (MLX).

A standby can only take over mid-answer without changing the output if it
produces the same numbers as the machine it replaces. Run this on each Mac
with the same model, then compare the two result files.

    determinism_hash.py --model <model>                    # on each Mac
    determinism_hash.py --compare a.json b.json            # on either

NOT YET RUN ON A MAC: written against the mlx-lm API.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

PROMPT = (
    "def merge_intervals(intervals):\n"
    "    \"\"\"Merge overlapping intervals and return them sorted by start.\"\"\"\n"
    "    if not intervals:\n"
    "        return []\n"
    "    intervals = sorted(intervals, key=lambda pair: pair[0])\n"
    "    merged = [list(intervals[0])]\n"
    "    for start, end in intervals[1:]:\n"
)


def chip():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def compare(path_a, path_b):
    a, b = json.load(open(path_a)), json.load(open(path_b))
    print(f"A: {a['chip']}  macOS {a['macos']}  mlx {a.get('mlx')}  ({path_a})")
    print(f"B: {b['chip']}  macOS {b['macos']}  mlx {b.get('mlx')}  ({path_b})")
    if a["model"] != b["model"]:
        print(f"WARNING: different models: {a['model']} vs {b['model']}")
    n = min(len(a["tokens"]), len(b["tokens"]))
    first_token = next((i for i in range(n) if a["tokens"][i] != b["tokens"][i]), None)
    first_hash = next((i for i in range(n) if a["step_hashes"][i] != b["step_hashes"][i]), None)
    worst = 0.0
    for i in range(n if first_token is None else first_token):
        for x, y in zip(a["top_logits"][i], b["top_logits"][i]):
            worst = max(worst, abs(x - y))
    smallest_margin = min(a["margins"][:n]) if a["margins"] else None

    print(f"\nSteps compared: {n}")
    if first_hash is None:
        print("Bit-identical: every step's numbers match exactly.")
    else:
        print(f"Numbers first differ at step {first_hash}.")
        print(f"Largest difference in the top logits before any token changed: {worst:.6g}")
    if first_token is None:
        print("Tokens: identical for the whole run.")
    else:
        print(f"Tokens first differ at step {first_token}.")
    if smallest_margin is not None:
        print(f"Smallest gap between the top two choices on A: {smallest_margin:.6g} "
              "(a numeric difference larger than this can flip a token)")


def replay_check(model, mx, np, make_prompt_cache, ids, tokens, hashes, tops, cut):
    """Rebuild the state at step `cut` in one batched pass, the way a standby
    catching up would, and see whether it matches computing it token by token.
    A published experiment (Plait, arXiv 2612.43396) saw a batched replay
    change the output, so this is measured, not assumed."""
    cache = make_prompt_cache(model)
    seq = ids + tokens[:cut]
    logits = None
    for start in range(0, len(seq), 512):
        logits = model(mx.array([seq[start:start + 512]]), cache=cache)
        mx.eval(logits)
    last = np.array(logits[0, -1, :].astype(mx.float32))
    same_numbers = hashlib.sha256(last.tobytes()).hexdigest()[:16] == hashes[cut]
    top = sorted((float(v) for v in last), reverse=True)[:5]
    largest_diff = max(abs(a - b) for a, b in zip(top, tops[cut]))
    first_token_diff = None
    for j in range(cut, len(tokens)):
        tok = int(np.argmax(last))
        if tok != tokens[j]:
            first_token_diff = j
            break
        logits = model(mx.array([[tok]]), cache=cache)
        last = np.array(logits[0, -1, :].astype(mx.float32))
    return {"cut": cut, "numbers_identical_at_cut": same_numbers,
            "largest_top_logit_difference_at_cut": largest_diff,
            "first_token_difference_after_cut": first_token_diff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--no-replay-check", action="store_true",
                    help="skip the batched-replay versus step-by-step comparison")
    ap.add_argument("--out", default="~/gumi-results")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not args.model:
        sys.exit("give --model, or --compare A.json B.json")

    import numpy as np
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = load(args.model)
    cache = make_prompt_cache(model)
    ids = tokenizer.encode(PROMPT)
    logits = model(mx.array([ids]), cache=cache)

    tokens, hashes, tops, margins = [], [], [], []
    running = hashlib.sha256()
    for _ in range(args.steps):
        last = np.array(logits[0, -1, :].astype(mx.float32))
        raw = last.tobytes()
        hashes.append(hashlib.sha256(raw).hexdigest()[:16])
        running.update(raw)
        order = np.argsort(-last)[:5]
        tops.append([float(last[i]) for i in order])
        margins.append(float(last[order[0]] - last[order[1]]))
        tok = int(order[0])
        tokens.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)

    out = {
        "model": args.model, "chip": chip(), "macos": platform.mac_ver()[0],
        "mlx": getattr(mx, "__version__", None), "host": platform.node(),
        "prompt_tokens": len(ids), "tokens": tokens, "step_hashes": hashes,
        "top_logits": tops, "margins": margins, "run_hash": running.hexdigest(),
        "tokens_hash": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not args.no_replay_check and len(tokens) >= 8:
        rc = replay_check(model, mx, np, make_prompt_cache, ids, tokens, hashes, tops, len(tokens) // 2)
        out["replay_check"] = rc
        print("\nBatched replay versus token by token, on this Mac:")
        print("  numbers identical: " + ("yes" if rc["numbers_identical_at_cut"] else
              f"no (largest difference {rc['largest_top_logit_difference_at_cut']:.6g})"))
        print("  tokens afterwards: " + ("identical" if rc["first_token_difference_after_cut"] is None
              else f"first differ at step {rc['first_token_difference_after_cut']}"))

    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"hash-{platform.node().split('.')[0]}-" +
                        time.strftime("%Y%m%d-%H%M%S") + ".json")
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"Chip: {out['chip']}")
    print(f"Tokens hash:  {out['tokens_hash'][:16]}")
    print(f"Numbers hash: {out['run_hash'][:16]}")
    print(f"Saved {path}")
    print("Copy this file to the other Mac (or the other Mac's file here) and run:")
    print("  scripts/dev hash-compare <file from Mac A> <file from Mac B>")


if __name__ == "__main__":
    main()
