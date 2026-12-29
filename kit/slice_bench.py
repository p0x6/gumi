#!/usr/bin/env python3
"""Where does the time go when the model is run as slices?

Runs the same greedy decode several ways and prints milliseconds per token for
each, so the cost of slicing can be located instead of guessed:

  stock            the unsliced model, called directly (the baseline)
  stock+wired      the same with MLX's wired-memory limit raised, as mlx-lm's
                   own generate does
  one-slice        the whole model through the slice engine as ONE slice
  one-slice-bare   the same without the engine thread, snapshots or input log
  three            three slices in one process, hidden states handed over as
                   numpy arrays exactly as they would cross a process boundary
  three+wired      the same with the wired limit raised
  three-deep       three slices with every layer forced to finish before the
                   next starts, to split time between layer kinds

Every case runs in its own process so memory starts clean each time.

    python3 slice_bench.py --model /path/to/model [--tokens 40] [--only three,stock]

Nothing but timings and sizes is saved (no text, no token ids).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = ["stock", "stock+wired", "one-slice", "one-slice-bare", "three", "three+wired", "three-deep"]
PROMPT_LEN, WARMUP = 21, 8


def raise_wired_limit(mx):
    """What mlx-lm's generate does: let Metal keep the model's memory wired."""
    info_fn = getattr(mx, "device_info", None) or getattr(getattr(mx, "metal", None), "device_info", None)
    set_fn = getattr(mx, "set_wired_limit", None) or getattr(getattr(mx, "metal", None), "set_wired_limit", None)
    if info_fn is None or set_fn is None:
        return "not available in this mlx"
    limit = int(info_fn()["max_recommended_working_set_size"])
    set_fn(limit)
    return limit


def mem(mx):
    out = {}
    for name in ("get_active_memory", "get_peak_memory", "get_cache_memory"):
        fn = getattr(mx, name, None) or getattr(getattr(mx, "metal", None), name, None)
        if fn is not None:
            try:
                out[name[4:]] = int(fn())
            except Exception:
                pass
    return out


def split3(n):
    a, b = round(n / 3), round(2 * n / 3)
    return [(0, a), (a, b), (b, n)]


def run_stock(mx, np, model_path, n_tokens, vocab):
    from pathlib import Path
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model
    t0 = time.perf_counter()
    model, _ = load_model(Path(model_path))
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t0
    cache = make_prompt_cache(model)
    ids = [(1000 + i * 37) % vocab for i in range(PROMPT_LEN)]
    logits = model(mx.array(ids)[None], cache=cache)
    tok = int(mx.argmax(logits[0, -1]).item())
    times = []
    for _ in range(WARMUP + n_tokens):
        t0 = time.perf_counter()
        logits = model(mx.array([tok])[None], cache=cache)
        tok = int(mx.argmax(logits[0, -1]).item())
        times.append(time.perf_counter() - t0)
    return {"load_s": load_s, "times": times[WARMUP:]}


def run_engine(mx, np, model_path, n_tokens, vocab, bounds, deep=False, **kw):
    sys.path.insert(0, HERE)
    from mlx_engine import Engine
    t0 = time.perf_counter()
    engines = [Engine(model_path, a, b, **kw) for a, b in bounds]
    load_s = time.perf_counter() - t0
    sessions = [e.new_session() for e in engines]
    ids = [(1000 + i * 37) % vocab for i in range(PROMPT_LEN)]
    pos = 0

    def step(tokens, timing=None):
        nonlocal pos
        t0 = time.perf_counter()
        h = engines[0].embed(tokens)
        t1 = time.perf_counter()
        per = []
        for e, s in zip(engines, sessions):
            ts = time.perf_counter()
            h = e.forward(s, h, pos)
            per.append(time.perf_counter() - ts)
        t2 = time.perf_counter()
        logits = engines[-1].unembed(h)
        tok = int(np.argmax(logits[-1]))
        t3 = time.perf_counter()
        pos += len(tokens)
        if timing is not None:
            timing.append({"embed": t1 - t0, "slices": per, "unembed": t3 - t2, "total": t3 - t0,
                           "hidden_bytes": int(h.nbytes), "hidden_dtype": str(h.dtype)})
        return tok

    tok = step(ids)
    for _ in range(WARMUP):
        tok = step([tok])
    for e in engines:
        e.start_profile(deep=deep)
    timing = []
    for _ in range(n_tokens):
        tok = step([tok], timing)
    profiles = [e.take_profile() for e in engines]
    return {"load_s": load_s, "times": [t["total"] for t in timing],
            "embed_ms": 1e3 * sum(t["embed"] for t in timing) / n_tokens,
            "unembed_ms": 1e3 * sum(t["unembed"] for t in timing) / n_tokens,
            "slice_ms": [1e3 * sum(t["slices"][i] for t in timing) / n_tokens for i in range(len(bounds))],
            "bounds": [list(b) for b in bounds],
            "hidden_bytes": timing[-1]["hidden_bytes"], "hidden_dtype": timing[-1]["hidden_dtype"],
            "phase_ms": [{k: round(1e3 * v / n_tokens, 3) for k, v in p.items() if k != "calls"} for p in profiles],
            "describe": [{k: v for k, v in e.describe().items()
                          if k in ("hidden_dtype", "mlx_thread", "weights_nbytes", "load_seconds")} for e in engines]}


def one(case, model_path, n_tokens):
    import numpy as np
    import mlx.core as mx
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    text = cfg.get("text_config", cfg)
    n_layers = int(text.get("num_hidden_layers", cfg.get("num_hidden_layers")))
    vocab = int(text.get("vocab_size", cfg.get("vocab_size", 32000)))
    out = {"case": case, "n_layers": n_layers}
    if case.endswith("+wired"):
        out["wired_limit"] = raise_wired_limit(mx)
    base = case.split("+")[0]
    if base == "stock":
        r = run_stock(mx, np, model_path, n_tokens, vocab)
    elif base == "one-slice":
        r = run_engine(mx, np, model_path, n_tokens, vocab, [(0, n_layers)])
    elif base == "one-slice-bare":
        r = run_engine(mx, np, model_path, n_tokens, vocab, [(0, n_layers)], max_snapshots=0, keep_input_log=False)
    elif base == "three":
        r = run_engine(mx, np, model_path, n_tokens, vocab, split3(n_layers))
    elif base == "three-deep":
        r = run_engine(mx, np, model_path, n_tokens, vocab, split3(n_layers), deep=True)
    else:
        raise SystemExit("unknown case " + case)
    ts = sorted(r.pop("times"))
    out.update(r)
    out["ms_per_token_median"] = 1e3 * ts[len(ts) // 2]
    out["ms_per_token_mean"] = 1e3 * sum(ts) / len(ts)
    out["ms_per_token_worst"] = 1e3 * ts[-1]
    out["memory"] = mem(mx)
    print("RESULT " + json.dumps(out))


def system_memory_note():
    """Free memory before each case: a slow case on a full machine means paging, not slicing."""
    if sys.platform != "darwin":
        return None
    try:
        txt = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = 16384
        vals = {}
        for line in txt.splitlines():
            if "page size of" in line:
                page = int(line.split("page size of")[1].split()[0])
            elif ":" in line:
                k, v = line.split(":", 1)
                v = v.strip().rstrip(".")
                if v.isdigit():
                    vals[k.strip()] = int(v)
        free = (vals.get("Pages free", 0) + vals.get("Pages inactive", 0) + vals.get("Pages purgeable", 0)) * page
        return round(free / 2**30, 1)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local model folder")
    ap.add_argument("--tokens", type=int, default=40, help="tokens timed per case (after warm-up)")
    ap.add_argument("--only", default="", help="comma-separated cases: " + ", ".join(CASES))
    ap.add_argument("--one", default="", help=argparse.SUPPRESS)
    ap.add_argument("--out", default=os.path.expanduser("~/swarm-results"))
    args = ap.parse_args()
    if args.one:
        return one(args.one, args.model, args.tokens)

    cases = [c for c in (args.only.split(",") if args.only else CASES) if c]
    results = []
    print("Each case runs in its own process. %d tokens timed after %d warm-up tokens.\n" % (args.tokens, WARMUP))
    for case in cases:
        free = system_memory_note()
        for thread in (["1", "0"] if case == "one-slice-bare" else ["1"]):
            env = dict(os.environ, SWARM_MLX_THREAD=thread, PYTHONDONTWRITEBYTECODE="1")
            label = case + ("" if thread == "1" else " (no engine thread)")
            if case == "one-slice-bare" and thread == "1":
                label = case + " (engine thread)"
            t0 = time.perf_counter()
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--model", args.model,
                                "--tokens", str(args.tokens), "--one", case], capture_output=True, text=True, env=env)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if p.returncode != 0 or not line:
                print("%-34s FAILED (exit %s)\n%s" % (label, p.returncode, (p.stderr or p.stdout)[-1500:]))
                results.append({"case": label, "failed": True, "stderr": (p.stderr or "")[-1500:]})
                continue
            r = json.loads(line[0][7:])
            r["case"], r["free_gb_before"], r["wall_s"] = label, free, round(time.perf_counter() - t0, 1)
            results.append(r)
            print("%-34s %7.1f ms/token median (mean %.1f, worst %.1f)   load %.1f s   free before: %s GB"
                  % (label, r["ms_per_token_median"], r["ms_per_token_mean"], r["ms_per_token_worst"],
                     r["load_s"], free))
            if "slice_ms" in r:
                print("    embed %.2f | slices %s | unembed %.2f   hand-off %d bytes (%s)"
                      % (r["embed_ms"], " ".join("%.2f" % x for x in r["slice_ms"]), r["unembed_ms"],
                         r["hidden_bytes"], r["hidden_dtype"]))
                for b, ph in zip(r["bounds"], r["phase_ms"]):
                    print("    layers %2d:%-2d  %s" % (b[0], b[1], "  ".join("%s %.2f" % kv for kv in sorted(ph.items()))))
    ok = [r for r in results if not r.get("failed")]
    base = next((r for r in ok if r["case"] == "stock"), None)
    if base:
        print("\nCompared with the unsliced model (%.1f ms/token):" % base["ms_per_token_median"])
        for r in ok:
            if r is not base:
                print("  %-34s x%.2f" % (r["case"], r["ms_per_token_median"] / base["ms_per_token_median"]))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "slice-bench-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    with open(path, "w") as f:
        json.dump({"tokens": args.tokens, "warmup": WARMUP, "results": results}, f, indent=1)
    print("\nSaved " + path)


if __name__ == "__main__":
    main()
