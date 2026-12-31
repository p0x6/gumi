#!/usr/bin/env python3
"""Measure what recovery would cost on this Mac. Apple Silicon only (MLX).

When a laptop holding part of a model disappears, its replacement has to
(1) load the weights and (2) re-process the conversation so far ("replay").
This script times both against a normal generation step, and reports how
much state there is per token.

    replay_cost.py --model <mlx model repo or local folder>

It measures the WHOLE model. A slice holding a fraction of the layers costs
that fraction of every time and size printed; the ratios stay the same.

NOT YET RUN ON A MAC: written against the mlx-lm API. Try it first with a
small model (scripts/dev smoke).
"""
import argparse
import json
import os
import pathlib
import platform
import statistics
import sys
import time


def sample_tokens(tokenizer, n):
    """Real-looking text: this kit's own source files, repeated to length."""
    here = pathlib.Path(__file__).resolve().parent
    text = "\n".join(p.read_text(errors="ignore") for p in sorted(here.glob("*.py")))
    ids = tokenizer.encode(text)
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]


def cache_bytes(cache):
    total = 0
    for c in cache:
        try:
            total += c.nbytes
        except Exception:
            try:
                state = c.state
                total += sum(a.nbytes for a in state if a is not None)
            except Exception:
                return None
    return total


def peak_memory(mx):
    for getter in (getattr(mx, "get_peak_memory", None),
                   getattr(getattr(mx, "metal", None), "get_peak_memory", None)):
        if getter:
            try:
                return getter()
            except Exception:
                pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--contexts", type=int, nargs="*", default=[200, 1000, 5000])
    ap.add_argument("--steps", type=int, default=40, help="generation steps to time")
    ap.add_argument("--chunk", type=int, default=512, help="tokens per replay batch")
    ap.add_argument("--out", default="~/gumi-results")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    t = time.perf_counter()
    model, tokenizer = load(args.model)
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t
    print(f"Weights loaded in {load_s:.1f} s "
          "(run twice: the second run shows the time when the file is already in memory)")

    ids = sample_tokens(tokenizer, max(args.contexts) + 8)
    rows = []
    for ctx in args.contexts:
        cache = make_prompt_cache(model)

        # Replay: push the whole context through in batches, as a replacement would.
        t = time.perf_counter()
        logits = None
        for start in range(0, ctx, args.chunk):
            logits = model(mx.array([ids[start:min(ctx, start + args.chunk)]]), cache=cache)
            mx.eval(logits)
        replay_s = time.perf_counter() - t

        # Normal generation: one token at a time on top of that context.
        token = mx.argmax(logits[:, -1, :], axis=-1)
        step_ms = []
        for _ in range(args.steps):
            t = time.perf_counter()
            logits = model(token[:, None], cache=cache)
            token = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(token)
            step_ms.append((time.perf_counter() - t) * 1000)
        step = statistics.median(step_ms[2:] or step_ms)

        kv = cache_bytes(cache)
        replay_ms_per_token = replay_s * 1000 / ctx
        rows.append({
            "context_tokens": ctx,
            "replay_total_ms": round(replay_s * 1000, 1),
            "replay_ms_per_token": round(replay_ms_per_token, 4),
            "step_ms": round(step, 3),
            "replay_cost_as_fraction_of_step": round(replay_ms_per_token / step, 4),
            "state_bytes_per_token": int(kv / (ctx + args.steps)) if kv else None,
        })
        del cache

    hidden = None
    for holder in (getattr(model, "args", None), getattr(getattr(model, "model", None), "args", None)):
        hidden = hidden or getattr(holder, "hidden_size", None)

    print(f"\n{'context':>8} {'replay total':>13} {'replay/token':>13} {'normal step':>12} "
          f"{'replay as share of a step':>26} {'state per token':>16}")
    for r in rows:
        state = f"{r['state_bytes_per_token'] / 1024:.0f} KB" if r["state_bytes_per_token"] else "n/a"
        print(f"{r['context_tokens']:>8} {r['replay_total_ms']:>10.0f} ms {r['replay_ms_per_token']:>10.3f} ms "
              f"{r['step_ms']:>9.2f} ms {r['replay_cost_as_fraction_of_step']:>26.3f} {state:>16}")
    if hidden:
        print(f"\nHidden size {hidden}: one token passed between slices is about "
              f"{hidden * 2 / 1024:.1f} KB at 16-bit, {hidden * 4 / 1024:.1f} KB at 32-bit.")
    peak = peak_memory(mx)
    if peak:
        print(f"Peak memory used: {peak / 2**30:.1f} GB")
    print("\nThe emulator assumed replay costs 0.1 of a normal step per token. "
          "Compare with the 'share of a step' column.")

    out = {
        "model": args.model, "host": platform.node(), "machine": platform.machine(),
        "macos": platform.mac_ver()[0], "weights_load_s": round(load_s, 2),
        "hidden_size": hidden, "peak_memory_bytes": peak, "rows": rows,
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "replay-" + time.strftime("%Y%m%d-%H%M%S") + ".json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
