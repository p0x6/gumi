#!/usr/bin/env python3
"""Self-test for mlx_engine.Engine.  RUN ON A MAC (Apple Silicon, MLX installed).

    python3 slice_selftest.py --model /path/to/Qwen3.6-35B-A3B-OptiQ-4bit

What it does, in this order (so that at most one full copy of the model is in
memory at any time):
  0. internals check: the mlx / mlx-lm attributes the adapter relies on
  1. ONE slice alone (the middle third, no embedding / head): load, run a few
     positions, report active and peak MLX memory
  2. reference: stock mlx_lm full model, greedy generation of N tokens
  3. 2-slice chain: same greedy generation, tokens must be identical
  4. 3-slice chain: same; then rollback tests (generate N, roll back K,
     regenerate, compare), via the snapshot path and via the replay path
  5. report: per-slice ms/token, state bytes per token (attention KV vs
     recurrent), hidden-state bytes per token

Every check prints a line starting with PASS or FAIL.  Exit code is 0 only if
there is no FAIL.  This script was written without access to MLX and has never
been run; a failure may be a bug in the script or adapter, not in your setup.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

RESULTS = []  # (ok, name, detail)


def report(ok: bool, name: str, detail: str = "") -> bool:
    RESULTS.append((ok, name, detail))
    print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" -- {detail}" if detail else ""), flush=True)
    return ok


def info(msg: str) -> None:
    print(f"      {msg}", flush=True)


def mb(n: float) -> str:
    return f"{n / 1e6:,.1f} MB"


# ----------------------------------------------------------------- memory


def mem_fn(mx, name):
    fn = getattr(mx, name, None)
    if fn is None:
        fn = getattr(getattr(mx, "metal", None), name, None)
    return fn


def free_everything(mx):
    gc.collect()
    clear = mem_fn(mx, "clear_cache")
    if clear:
        clear()
    reset = mem_fn(mx, "reset_peak_memory")
    if reset:
        reset()


def active_mem(mx) -> int:
    fn = mem_fn(mx, "get_active_memory")
    return int(fn()) if fn else -1


def peak_mem(mx) -> int:
    fn = mem_fn(mx, "get_peak_memory")
    return int(fn()) if fn else -1


# ------------------------------------------------------- internals check


def check_internals() -> bool:
    """Name every missing attribute instead of dying with a bare AttributeError."""
    ok = True
    try:
        import mlx.core as mx
        import mlx.nn as nn  # noqa: F401
        import mlx_lm
    except Exception as e:
        return report(False, "import mlx / mlx_lm", repr(e))
    info(f"mlx {getattr(mx, '__version__', '?')}, mlx_lm {getattr(mlx_lm, '__version__', '?')}")

    def has(mod_name, attrs):
        nonlocal ok
        try:
            mod = __import__(mod_name, fromlist=["x"])
        except Exception as e:
            ok = report(False, f"import {mod_name}", repr(e)) and ok
            return None
        for a in attrs:
            if not hasattr(mod, a):
                ok = report(False, f"{mod_name}.{a} exists", f"missing attribute '{a}' on module {mod_name}") and ok
        return mod

    has("mlx_lm.utils", ["load_model", "_get_classes", "load"])
    cache_mod = has("mlx_lm.models.cache", ["KVCache", "ArraysCache", "make_prompt_cache", "can_trim_prompt_cache"])
    # Either the current or the older location of the mask helpers must exist.
    try:
        from mlx_lm.layers.attention import create_attention_mask  # noqa: F401
        from mlx_lm.layers.recurrent import create_ssm_mask  # noqa: F401
    except Exception:
        try:
            from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # noqa: F401
        except Exception as e:
            ok = report(False, "create_attention_mask / create_ssm_mask importable",
                        f"not in mlx_lm.layers.attention/recurrent nor mlx_lm.models.base: {e!r}") and ok
    if cache_mod is not None and hasattr(cache_mod, "KVCache") and hasattr(cache_mod, "ArraysCache"):
        kv, ac = cache_mod.KVCache(), cache_mod.ArraysCache(size=2)
        for obj, attrs in ((kv, ["keys", "values", "offset", "trim", "update_and_fetch", "make_mask", "nbytes"]),
                           (ac, ["cache", "lengths", "left_padding", "advance", "make_mask", "nbytes"])):
            for a in attrs:
                try:
                    getattr(obj, a)
                except Exception:
                    ok = report(False, f"{type(obj).__name__}.{a} exists",
                                f"missing attribute '{a}' on {type(obj).__name__}") and ok
        try:
            trimmable = (kv.is_trimmable(), ac.is_trimmable())
            info(f"is_trimmable: KVCache={trimmable[0]} ArraysCache={trimmable[1]} "
                 "(expected True / False: recurrent state cannot be trimmed by mlx-lm)")
            if trimmable[1]:
                info("NOTE: ArraysCache reports trimmable in this mlx-lm; the adapter still "
                     "uses its own snapshots.")
        except Exception as e:
            ok = report(False, "is_trimmable() on cache classes", repr(e)) and ok
    for name in ("get_active_memory", "get_peak_memory", "reset_peak_memory", "clear_cache"):
        if mem_fn(mx, name) is None:
            info(f"NOTE: mx.{name} not found; memory numbers will show -1")
    return report(ok, "mlx / mlx-lm internals the adapter relies on are present")


# ------------------------------------------------------------- the chain


class Chain:
    """All slices in one process, hidden states handed over as numpy arrays
    exactly as they would cross a process boundary."""

    def __init__(self, Engine, model_path, bounds, **kw):
        self.bounds = bounds
        self.engines = [Engine(model_path, a, b, **kw) for a, b in bounds]
        self.sessions = [e.new_session() for e in self.engines]
        self.pos = 0
        self.slice_seconds = [0.0] * len(bounds)   # decode steps only (T == 1)
        self.decode_steps = 0
        self.hidden_bytes_per_token = 0
        self.hidden_dtype = None

    def step(self, token_ids):
        t = len(token_ids)
        h = self.engines[0].embed(token_ids)
        for i, (e, s) in enumerate(zip(self.engines, self.sessions)):
            t0 = time.perf_counter()
            h = e.forward(s, h, self.pos)
            if t == 1:
                self.slice_seconds[i] += time.perf_counter() - t0
            self.hidden_bytes_per_token = h.nbytes // max(t, 1)
            self.hidden_dtype = h.dtype
        if t == 1:
            self.decode_steps += 1
        self.pos += t
        return self.engines[-1].unembed(h)

    def rollback(self, pos):
        for e, s in zip(self.engines, self.sessions):
            e.rollback(s, pos)
        self.pos = pos

    def reset(self):
        self.sessions = [e.new_session() for e in self.engines]
        self.pos = 0
        self.slice_seconds = [0.0] * len(self.bounds)
        self.decode_steps = 0

    def greedy(self, prompt_ids, n_new):
        """Returns (tokens, logits of the first generated position)."""
        logits = self.step(prompt_ids)
        first = logits[-1].copy()
        toks = [int(np.argmax(logits[-1]))]
        while len(toks) < n_new:
            logits = self.step([toks[-1]])
            toks.append(int(np.argmax(logits[-1])))
        return toks, first

    def continue_greedy(self, last_token, n_new):
        toks = []
        tok = last_token
        for _ in range(n_new):
            logits = self.step([tok])
            tok = int(np.argmax(logits[-1]))
            toks.append(tok)
        return toks


def to_np32(mx, x):
    return np.array(x.astype(mx.float32))


def reference_greedy(mx, model_path, prompt_ids, n_new):
    """Stock mlx_lm, full model, same call pattern as the chain: the whole
    prompt in one call, then one token per call."""
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    model, _ = load_model(Path(model_path))
    info(f"reference model loaded: active {mb(active_mem(mx))}")
    cache = make_prompt_cache(model)
    kinds = [type(c).__name__ for c in cache]
    logits = model(mx.array(prompt_ids)[None], cache=cache)
    first = to_np32(mx, logits[0, -1])
    toks = [int(np.argmax(first))]
    t0 = time.perf_counter()
    while len(toks) < n_new:
        logits = model(mx.array([toks[-1]])[None], cache=cache)
        toks.append(int(np.argmax(to_np32(mx, logits[0, -1]))))
    dt = (time.perf_counter() - t0) / max(n_new - 1, 1)
    del model, cache, logits
    return toks, first, kinds, dt


def split_bounds(n_layers, k):
    """k contiguous slices.  Cuts are deliberately NOT on multiples of 4 where
    possible, so slices start/end inside a recurrent-recurrent-recurrent-
    attention group and some slice begins with an attention layer's neighbours."""
    cuts = [round(n_layers * i / k) for i in range(1, k)]
    cuts = [c + 1 if (c % 4 == 0 and c + 1 < n_layers) else c for c in cuts]
    edges = [0] + cuts + [n_layers]
    return [(edges[i], edges[i + 1]) for i in range(k)]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# ------------------------------------------------------------------ main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="LOCAL directory of an MLX conversion (config.json + model*.safetensors)")
    ap.add_argument("--prompt", default="Write a short paragraph explaining why the sky is blue.")
    ap.add_argument("--n-new", type=int, default=32, help="tokens to generate (N)")
    ap.add_argument("--rollback-k", type=int, default=3, help="tokens to roll back via the snapshot path (K)")
    ap.add_argument("--max-snapshots", type=int, default=4)
    ap.add_argument("--no-chat-template", action="store_true")
    ap.add_argument("--skip-reference", action="store_true",
                    help="do not load the full model; compare 2-slice against 3-slice only (weaker)")
    args = ap.parse_args()

    model_path = Path(args.model).expanduser()
    if not (model_path / "config.json").exists():
        report(False, "model directory", f"{model_path} has no config.json (pass a local directory)")
        return 1

    if not check_internals():
        return 1
    import mlx.core as mx

    try:
        from mlx_engine import Engine, MlxInternalsError
    except Exception as e:
        report(False, "import mlx_engine", repr(e))
        return 1

    cfg = json.load(open(model_path / "config.json"))
    text_cfg = cfg.get("text_config", cfg)
    n_layers = int(text_cfg["num_hidden_layers"])
    interval = int(text_cfg.get("full_attention_interval", 4))
    disk = sum(p.stat().st_size for p in model_path.glob("model*.safetensors"))
    info(f"model_type={cfg.get('model_type')} layers={n_layers} hidden={text_cfg.get('hidden_size')} "
         f"vocab={text_cfg.get('vocab_size')} full_attention_interval={interval} weights on disk={mb(disk)}")
    extra = [p.name for p in model_path.glob("*.safetensors") if not p.name.startswith("model")]
    if extra:
        info(f"safetensors NOT loaded by mlx-lm's 'model*.safetensors' glob (e.g. MTP sidecar): {extra}")

    def guarded(name, fn):
        try:
            return fn()
        except MlxInternalsError as e:
            report(False, name, f"assumption about mlx-lm internals is wrong: {e}")
        except Exception as e:
            traceback.print_exc()
            report(False, name, f"{type(e).__name__}: {e}")
        return None

    # ---- tokenizer / prompt
    def make_prompt():
        from mlx_lm.utils import load_tokenizer
        tok = load_tokenizer(model_path)
        if not args.no_chat_template and getattr(tok, "chat_template", None):
            ids = tok.apply_chat_template([{"role": "user", "content": args.prompt}],
                                          add_generation_prompt=True, tokenize=True)
        else:
            ids = tok.encode(args.prompt)
        if hasattr(ids, "keys") and "input_ids" in ids:  # BatchEncoding / dict
            ids = ids["input_ids"]
        return tok, [int(i) for i in ids]

    made = guarded("tokenize prompt", make_prompt)
    if made is None:
        return 1
    tokenizer, prompt_ids = made
    P, N = len(prompt_ids), args.n_new
    info(f"prompt tokens: {P}; generating N={N}")

    # ---- 1. one slice alone
    def one_slice():
        free_everything(mx)
        base = active_mem(mx)
        a, b = split_bounds(n_layers, 3)[1]
        t0 = time.perf_counter()
        eng = Engine(model_path, a, b, max_snapshots=args.max_snapshots)
        load_s = time.perf_counter() - t0
        loaded = active_mem(mx) - base
        d = eng.describe()
        info(f"single slice {d}")
        exp_rec = [i for i in range(a, b) if (i + 1) % interval != 0]
        report(d["recurrent_layers"] == exp_rec, "layer kinds match (i+1) % full_attention_interval rule",
               f"recurrent layers in [{a},{b}): {d['recurrent_layers']}")
        report(not d["has_embedding"] and not d["has_head"], "middle slice holds no embedding and no LM head")
        s = eng.new_session()
        rng = np.random.default_rng(0)
        h = (rng.standard_normal((8, eng.hidden_size)) * 0.02).astype(np.float32)
        out = eng.forward(s, h, 0)
        out1 = eng.forward(s, out[-1:].astype(np.float32), 8)
        report(out.shape == (8, eng.hidden_size) and out1.shape == (1, eng.hidden_size)
               and bool(np.isfinite(out.astype(np.float32)).all()),
               "single slice forward returns finite [T, hidden]", f"dtype {out.dtype}")
        frac = (b - a) / n_layers
        info(f"MEMORY one slice [{a},{b}) = {b - a}/{n_layers} layers: load {load_s:.1f}s, "
             f"active after load {mb(loaded)}, peak {mb(peak_mem(mx))}, "
             f"whole model on disk {mb(disk)} (layer fraction {frac:.2f})")
        # Loose bound: this slice has no embedding/head, so it should be well
        # under the whole model.  2x the layer fraction + 10% slack.
        if loaded > 0 and disk > 0:
            report(loaded < disk * min(1.0, 2 * frac + 0.1),
                   "slice-only load holds far less than the whole model",
                   f"{mb(loaded)} active vs {mb(disk)} on disk")
        del eng, s
        free_everything(mx)
        return True

    guarded("single-slice load", one_slice)

    # ---- 2. reference
    ref = None
    if not args.skip_reference:
        free_everything(mx)
        ref = guarded("reference generation (stock mlx_lm)", lambda: reference_greedy(mx, model_path, prompt_ids, N))
        free_everything(mx)
        if ref is not None:
            ref_toks, ref_first, kinds, ref_dt = ref
            n_rec = sum(k == "ArraysCache" for k in kinds)
            n_att = sum(k == "KVCache" for k in kinds)
            info(f"stock make_prompt_cache: {n_rec} ArraysCache (recurrent) + {n_att} KVCache (attention) "
                 f"+ {len(kinds) - n_rec - n_att} other; reference decode {ref_dt * 1e3:.1f} ms/token")
            report(n_rec + n_att == len(kinds) == n_layers, "stock cache is one KVCache or ArraysCache per layer",
                   f"kinds: {sorted(set(kinds))}")
            try:
                info(f"reference text: {tokenizer.decode(ref_toks)!r}")
            except Exception:
                pass

    # ---- 3/4. chains
    chain_tokens = {}
    for k in (2, 3):
        bounds = split_bounds(n_layers, k)
        name = f"{k}-slice chain {bounds}"

        def run_chain(k=k, bounds=bounds, name=name):
            free_everything(mx)
            chain = Chain(Engine, model_path, bounds, max_snapshots=args.max_snapshots)
            toks, first = chain.greedy(prompt_ids, N)
            chain_tokens[k] = toks
            if ref is not None:
                d = first_diff(toks, ref_toks)
                report(d is None, f"{name}: tokens identical to stock mlx_lm",
                       "" if d is None else f"first difference at generated token {d}: "
                       f"chain {toks[d:d + 4]} vs reference {ref_toks[d:d + 4]}")
                info(f"max |logit difference| at first generated position: "
                     f"{float(np.max(np.abs(first - ref_first))):.3e} (0 expected)")
            # timing / sizes
            steps = max(chain.decode_steps, 1)
            for (a, b), sec in zip(bounds, chain.slice_seconds):
                info(f"TIME slice [{a},{b}): {sec / steps * 1e3:.2f} ms/token (decode, incl. numpy hand-off)")
            info(f"HIDDEN hand-off: {chain.hidden_bytes_per_token} bytes/token ({chain.hidden_dtype})")
            tot = {"kv_used": 0, "kv_allocated": 0, "recurrent_live": 0, "recurrent_snapshots_extra": 0, "input_log": 0}
            n_rec_layers = 0
            for e, s in zip(chain.engines, chain.sessions):
                bd = e.state_breakdown(s)
                for key in tot:
                    tot[key] += bd[key]
                n_rec_layers += len(e.recurrent_layers)
                report(e.state_nbytes(s) == bd["total"] and bd["total"] > 0, f"state_nbytes slice [{e.layer_start},{e.layer_end})",
                       f"{mb(bd['total'])}")
            pos = chain.pos
            info(f"STATE at {pos} positions, whole chain:")
            info(f"  attention KV : {tot['kv_used'] / pos:,.0f} bytes/token "
                 f"(used {mb(tot['kv_used'])}, allocated {mb(tot['kv_allocated'])}); grows with context")
            info(f"  recurrent    : {mb(tot['recurrent_live'])} total, fixed size, "
                 f"{mb(tot['recurrent_live'] / max(n_rec_layers, 1))} per GDN layer; "
                 f"rewritten every token, so one per-position snapshot costs this much")
            info(f"  snapshots    : {mb(tot['recurrent_snapshots_extra'])} extra for {args.max_snapshots} kept")
            info(f"  input log    : {tot['input_log'] / pos:,.0f} bytes/token ({mb(tot['input_log'])})")
            info(f"  ratio recurrent-state-per-position : hidden-hand-off-per-token = "
                 f"{tot['recurrent_live'] / max(chain.hidden_bytes_per_token, 1):,.0f}x")

            if k != 3:
                del chain
                return True

            # ---- rollback tests (3-slice chain).  After greedy(): the chain has
            # consumed prompt + toks[0..N-2]; chain.pos == P + N - 1.
            def rollback_case(label, K):
                K = max(1, min(K, N - 1))
                keep = N - K  # toks[0:keep] stay; toks[keep:] are regenerated
                target = P + keep - 1  # positions [0, target) = prompt + toks[0..keep-2]
                chain.rollback(target)
                paths = [dict(s.last_rollback) for s in chain.sessions]
                regen = chain.continue_greedy(toks[keep - 1], K)
                d = first_diff(regen, toks[keep:])
                report(d is None, f"rollback {label}: generate {N}, roll back {K}, regenerate -> same tokens",
                       f"per-slice (restored_from, replayed): {[(p['restored_from'], p['replayed']) for p in paths]}"
                       + ("" if d is None else f"; first difference at regenerated token {d}"))
                return paths

            paths = rollback_case("via snapshot", min(args.rollback_k, args.max_snapshots - 1))
            report(all(p["replayed"] == 0 for p in paths), "small rollback was served from a snapshot without replay")
            deep = min(N - 1, max(args.max_snapshots + 4, 8))
            paths = rollback_case("via replay of logged inputs", deep)
            report(any(p["replayed"] > 0 for p in paths), "deep rollback exercised the replay path")
            # Roll back to the end of the prompt exactly, then all the way to 0.
            chain.rollback(P)
            regen = [toks[0]] + chain.continue_greedy(toks[0], N - 1)
            d = first_diff(regen, toks)
            report(d is None, "rollback to end of prompt, regenerate everything -> same tokens",
                   "" if d is None else f"first difference at token {d}")
            chain.rollback(0)
            toks2, _ = chain.greedy(prompt_ids, N)
            d = first_diff(toks2, toks)
            report(d is None, "rollback to position 0, rerun prompt -> same tokens",
                   "" if d is None else f"first difference at token {d}")
            # forward() must refuse a wrong start_pos
            try:
                chain.engines[0].forward(chain.sessions[0], np.zeros((1, chain.engines[0].hidden_size), np.float32), chain.pos + 5)
                report(False, "forward() rejects a start_pos that is not the session position")
            except ValueError:
                report(True, "forward() rejects a start_pos that is not the session position")
            del chain
            return True

        guarded(name, run_chain)
        free_everything(mx)

    if 2 in chain_tokens and 3 in chain_tokens:
        d = first_diff(chain_tokens[2], chain_tokens[3])
        report(d is None, "2-slice and 3-slice chains agree with each other",
               "" if d is None else f"first difference at token {d}")
    if ref is None and not args.skip_reference:
        report(False, "comparison against stock mlx_lm", "reference generation did not run")

    fails = [r for r in RESULTS if not r[0]]
    print()
    print(f"SUMMARY: {len(RESULTS) - len(fails)} passed, {len(fails)} failed")
    for _, name, detail in fails:
        print(f"  FAIL: {name}" + (f" -- {detail}" if detail else ""))
    print("OVERALL: " + ("PASS" if not fails else "FAIL"))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
