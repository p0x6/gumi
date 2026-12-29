#!/usr/bin/env python3
"""Measure how often a small draft model predicts the same next token as a
large target model, on your own code. Apple Silicon only (uses MLX).

The result is the "accuracy" input to chain_sim.py.

    pip install mlx-lm
    python3 draft_accuracy.py \
        --target <mlx repo or local path of the big model> \
        --draft  <mlx repo or local path of the small model> \
        --code   ~/path/to/a/repo

The two models must share a tokenizer (the script checks and stops if not).
They are loaded one after the other, never together, to keep memory low.
Peak memory is roughly the size of the target model.

NOT YET RUN ON A MAC. Written against the mlx-lm API; treat the first run as
a test of the script as well as of the models.
"""
import argparse
import gc
import pathlib
import sys

CODE_SUFFIXES = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java", ".kt", ".swift",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php", ".scala", ".sql",
    ".sh", ".tf", ".yaml", ".yml",
}
SKIP_DIRS = {".git", "node_modules", "dist", "build", "venv", ".venv", "target", "__pycache__"}


def collect_text(root, max_file_bytes=200_000):
    root = pathlib.Path(root).expanduser()
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file() or path.suffix not in CODE_SUFFIXES:
            continue
        if path.stat().st_size > max_file_bytes:
            continue
        try:
            yield path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue


def make_windows(tokenizer, root, window, max_tokens):
    windows, total = [], 0
    for text in collect_text(root):
        ids = tokenizer.encode(text)
        for start in range(0, len(ids) - window + 1, window):
            windows.append(ids[start:start + window])
            total += window
            if total >= max_tokens:
                return windows
    return windows


def predictions(model, windows, top_k):
    """For every position, the model's top-k guesses for the next token."""
    import mlx.core as mx

    out = []
    for i, ids in enumerate(windows):
        logits = model(mx.array([ids]))[0]                       # [positions, vocab]
        top = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
        best = mx.argmax(logits, axis=-1)
        mx.eval(top, best)
        out.append((best.tolist(), top.tolist()))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(windows)} windows", file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--code", required=True, help="folder of source code to test on")
    ap.add_argument("--window", type=int, default=512, help="tokens per window")
    ap.add_argument("--max-tokens", type=int, default=30_000)
    ap.add_argument("--skip", type=int, default=32,
                    help="ignore the first N positions of each window (too little context)")
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load

    print("Loading target model...", file=sys.stderr)
    target, target_tok = load(args.target)
    windows = make_windows(target_tok, args.code, args.window, args.max_tokens)
    if not windows:
        sys.exit("No code found: check --code, or lower --window.")
    print(f"{len(windows)} windows of {args.window} tokens", file=sys.stderr)
    target_vocab = target_tok.get_vocab()
    target_preds = predictions(target, windows, 1)
    del target
    gc.collect()
    mx.clear_cache()

    print("Loading draft model...", file=sys.stderr)
    draft, draft_tok = load(args.draft)
    if draft_tok.get_vocab() != target_vocab:
        sys.exit("The two models use different tokenizers, so their tokens can't be "
                 "compared one to one. Pick a draft from the same model family.")
    draft_preds = predictions(draft, windows, args.top_k)

    positions = same_top1 = in_top_k = 0
    for (t_best, _), (d_best, d_top) in zip(target_preds, draft_preds):
        for j in range(args.skip, len(t_best)):
            positions += 1
            same_top1 += d_best[j] == t_best[j]
            in_top_k += t_best[j] in d_top[j]

    p1 = same_top1 / positions
    pk = in_top_k / positions
    print(f"\nPositions compared: {positions:,}")
    print(f"Draft's first guess matches target:      {p1:.3f}")
    print(f"Target's token is in draft's top {args.top_k}:      {pk:.3f}")
    print("\nPredicted speedup over a plain chain  (n / (1 + (1 - p)(n - 1))):")
    print(f"{'stages':>6} {'one chain':>10} {f'{args.top_k} replica chains':>18} {'cap':>6}")
    for n in (3, 5, 10):
        one = n / (1 + (1 - p1) * (n - 1))
        many = n / (1 + (1 - pk) * (n - 1))
        print(f"{n:>6} {one:>9.1f}x {many:>17.1f}x {n:>5}x")


if __name__ == "__main__":
    main()
