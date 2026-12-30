#!/usr/bin/env python3
"""How often would a draft guess the next token right on THIS model?  One Mac, one process.

    python3 draft_measure.py --model <model folder>                 # or TARGET_MODEL in the environment
    python3 draft_measure.py --model <folder> --cut 20 --tokens 200 --temperature 0.7
    python3 draft_measure.py --fake-mlx --model <fake model folder> # plumbing check without MLX

The model is loaded as two slices in this process ([0, cut) and [cut, end), the two-Mac
layout) and generates answers to a few built-in chat prompts and coding prompts, greedy by
default.  At every token three drafts are asked and scored against what the model then
really produces:

  lens    the first slice's early exit (final norm + output head on its own output): a guess
          for the NEXT token.  Needs no extra weights.  Accuracy unknown until this runs.
  mtp     the family's multi-token head on the last slice, if its tensors are on disk
          (draft_diagnose.py): a guess for the token AFTER the next one.
  ngram   the repeat table over the conversation so far (free).

For each: how often the first guess is right ("acceptance": what pipelined speculation gets),
how often the right token is among the top k, the cost of one guess in ms, and the memory the
draft's extra weights take.  Chat and code are reported separately.  With --temperature the
answer is sampled the way the chain samples and a guess counts when it is the SAMPLED token.

Writes ~/swarm-results/draft-measure-<time>.json after every step: numbers only, no text
and no token ids.  UNTESTED ON MLX: the first run on a Mac also tests this script and the
engine's draft methods; if a step fails the file says which and why, and the rest still runs.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAKE_MLX = os.path.join(HERE, "engines", "fake_mlx")

CHAT = ["Explain in a few sentences why the sky is blue.",
        "I have chicken, rice and a lemon. What can I cook tonight? Give short steps.",
        "Write a polite email asking a colleague to move our meeting from Tuesday to Thursday.",
        "What are the main differences between a virus and a bacterium?"]
CODE = ["Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and two tests.",
        "Write a JavaScript function that debounces another function. Show how to use it.",
        "Write a SQL query that returns the three customers with the highest total order value, given tables "
        "customers(id, name) and orders(id, customer_id, total).",
        "Write a Python class for a fixed-size LRU cache with get and put, using only the standard library."]


def results_dir():
    d = os.environ.get("SWARM_RESULTS_DIR") or os.path.expanduser("~/swarm-results")
    os.makedirs(d, exist_ok=True)
    return d


class Report:
    def __init__(self, path):
        self.path = path
        self.rep = {"kind": "draft-measure", "time": time.strftime("%Y%m%d-%H%M%S"), "platform": platform.platform(),
                    "machine": platform.machine(), "steps": []}
        self.write()

    def write(self):
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.rep, f, indent=1, default=str)
        os.replace(self.path + ".tmp", self.path)

    def step(self, name, fn):
        print("[..] %s" % name, flush=True)
        t = time.time()
        rec = {"step": name}
        self.rep["steps"].append(rec)
        self.write()
        try:
            detail = fn()
            rec.update(ok=True, seconds=round(time.time() - t, 3), detail=detail)
            print("[ok] %s  (%.1f s)  %s" % (name, time.time() - t, json.dumps(detail, default=str)[:400]), flush=True)
        except KeyboardInterrupt:
            raise
        except Exception as ex:
            detail = None
            rec.update(ok=False, seconds=round(time.time() - t, 3), error=repr(ex), traceback=traceback.format_exc())
            print("[FAIL] %s\n%s" % (name, traceback.format_exc()), flush=True)
        self.write()
        return detail


def score(rows, key):
    """rows: per-token dicts.  -> acceptance of the first guess, top-k hit rate, coverage."""
    got = [r[key] for r in rows if r.get(key) is not None]
    if not got:
        return None
    return {"asked": len(rows), "answered": len(got), "top1": round(sum(g[0] for g in got) / len(got), 4),
            "topk": round(sum(g[1] for g in got) / len(got), 4),
            "top1_of_all_tokens": round(sum(g[0] for g in got) / len(rows), 4)}


def ms(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return {"median": round(statistics.median(xs) * 1e3, 3), "p90": round(xs[int(len(xs) * 0.9)] * 1e3, 3),
            "mean": round(sum(xs) / len(xs) * 1e3, 3), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.environ.get("TARGET_MODEL"))
    ap.add_argument("--cut", type=int, default=None, help="layer where the model is cut (default: the middle)")
    ap.add_argument("--tokens", type=int, default=120, help="tokens generated per prompt (default 120)")
    ap.add_argument("--prompts", type=int, default=3, help="prompts per kind, of 4 (default 3)")
    ap.add_argument("--k", type=int, default=4, help="candidates per guess (default 4)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lens", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--think", action="store_true", help="leave the model's thinking on")
    ap.add_argument("--fake-mlx", action="store_true", help="TEST ONLY: numpy stand-in for mlx")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not a.model:
        ap.error("no model: pass --model <folder>, or set TARGET_MODEL (./swarm does)")
    if a.fake_mlx:
        sys.path.insert(0, FAKE_MLX)
    from swarmchain import text as T
    from swarmchain.draft import NGramDraft, expected_ms, spec_period

    path = a.out or os.path.join(results_dir(), "draft-measure-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    R = Report(path)
    print("writing %s (current after every step; send this one file back)" % path)
    S = {}
    R.rep["settings"] = dict(tokens=a.tokens, prompts=a.prompts, k=a.k, temperature=a.temperature, top_p=a.top_p,
                             fake_mlx=bool(a.fake_mlx), think=bool(a.think))

    def folder():
        S["dir"] = a.model if os.path.isdir(a.model) else T.resolve_model_dir(a.model)
        sys.path.insert(0, os.path.join(HERE, "engines"))
        import mlx_engine
        S["me"] = mlx_engine
        fam, mt, text = T.detect_family(S["dir"])
        S["n_layers"] = int(text.get("num_hidden_layers"))
        S["cut"] = a.cut or S["n_layers"] // 2
        pr = mlx_engine.mtp_probe(S["dir"])
        S["probe"] = pr
        return dict(model_type=mt, family=fam, layers=S["n_layers"], cut=S["cut"], hidden=text.get("hidden_size"),
                    vocab=text.get("vocab_size"), mtp_on_disk=pr["found"], mtp_files=pr["files"],
                    mtp_tensors=pr["tensors"], mtp_bytes=pr["nbytes"], mtp_quantized=pr["quantized"],
                    config_mtp_layers=text.get("mtp_num_hidden_layers"))
    if R.step("model folder and what is on disk for drafts", folder) is None:
        return 1

    def load():
        E = S["me"].Engine
        S["a"] = E(S["dir"], 0, S["cut"])
        S["b"] = E(S["dir"], S["cut"], None)
        S["tok"] = T.load_tokenizer(S["dir"], S["a"].vocab_size)
        return dict(slices=[[0, S["cut"]], [S["cut"], S["a"].n_layers]], load_s=[S["a"].load_seconds, S["b"].load_seconds],
                    weights_bytes=[S["a"].weights_nbytes, S["b"].weights_nbytes], memory=S["b"].memory(),
                    caps=[S["a"].draft_caps(), S["b"].draft_caps()], tokenizer=S["tok"].name)
    if R.step("load the model as two slices", load) is None:
        return 1
    A, B, tok = S["a"], S["b"], S["tok"]
    use = {"lens": not a.no_lens, "mtp": not a.no_mtp and B.draft_caps().get("mtp")}

    def warm_lens():
        m0 = A.memory()
        s = A.new_session()
        h = A.forward(s, A.embed([1, 2, 3]), 0)
        t = time.perf_counter()
        ids, lg = A.draft_exit(h, a.k)
        first = time.perf_counter() - t
        return dict(first_call_s=round(first, 3), memory_before=m0, memory_after=A.memory(),
                    extra_active_bytes=A.memory()["active"] - m0["active"], info=A.draft_info()["aux_loaded"])
    if use["lens"] and R.step("early exit: load the final norm and the output head next to the first slice", warm_lens) is None:
        use["lens"] = False

    def warm_mtp():
        m0 = B.memory()
        sa, sb = A.new_session(), B.new_session()
        h = B.forward(sb, A.forward(sa, A.embed([1, 2, 3]), 0), 0)
        t = time.perf_counter()
        B.draft_feed(sb, 0, h[:2], [2, 3])
        ids, lg = B.draft_next(sb, 2, h[2], 1, a.k)
        first = time.perf_counter() - t
        info = B.draft_info()
        return dict(first_call_s=round(first, 3), memory_before=m0, memory_after=B.memory(),
                    extra_active_bytes=B.memory()["active"] - m0["active"], head=info["mtp"], aux=info["aux_loaded"])
    if use["mtp"] and R.step("multi-token head: load it (and the embedding table) next to the last slice", warm_mtp) is None:
        use["mtp"] = False
    if not use["mtp"] and not a.no_mtp:
        R.rep["mtp_note"] = "not measured: %s" % ("its tensors are not in the model folder" if not S["probe"]["found"]
                                                  else "loading it failed, see the step above")
        R.write()

    stop = set(tok.eos_ids)
    sample = (a.temperature, a.top_p, a.seed)
    all_rows = {}
    times = dict(first_slice=[], last_slice=[], unembed=[], lens=[], mtp=[])

    def run_prompt(prompt):
        ids = tok.chat_ids(prompt, None, a.think)
        sa, sb = A.new_session(), B.new_session()
        ng = NGramDraft()
        mid = A.forward(sa, A.embed(ids), 0)
        hs = list(B.forward(sb, mid, 0))
        toks = list(ids)
        fed = 0                                 # head steps fed so far
        rows = []
        lens_g = mtp_g = None                   # guesses waiting for their token: (index, ids)
        mtp_wait = {}
        for _ in range(a.tokens):
            pos = len(toks) - 1                 # the position just computed; its output predicts index pos + 1
            row = {}
            if use["lens"]:
                t = time.perf_counter()
                li, ll = A.draft_exit(mid[-1:], a.k)
                times["lens"].append(time.perf_counter() - t)
                if a.temperature > 0:           # what the coordinator feeds: the sampler's pick among the candidates
                    first = T.pick_token_top_k(li, ll, *sample, position=pos + 1)
                else:
                    first = int(li[0])
                lens_g = (first, [int(x) for x in li])
            g = ng(pos + 1, toks)
            t = time.perf_counter()
            logits = B.unembed(hs[pos][None])[0]
            times["unembed"].append(time.perf_counter() - t)
            nxt = T.pick_token(logits, *sample, position=pos + 1)
            if lens_g is not None:
                row["lens"] = (int(lens_g[0] == nxt), int(nxt in lens_g[1]))
            row["ngram"] = None if g is None else (int(g == nxt), int(g == nxt))
            if (pos + 1) in mtp_wait:
                w = mtp_wait.pop(pos + 1)
                row["mtp"] = (int(w[0] == nxt), int(nxt in w[1]))
            if use["mtp"]:
                t = time.perf_counter()
                if fed < pos:                   # the prompt: one batched call
                    B.draft_feed(sb, fed, np.stack(hs[fed:pos]), toks[fed + 1:pos + 1])
                    fed = pos
                mi, ml = B.draft_next(sb, pos, hs[pos], nxt, a.k)      # given the token really chosen at pos+1
                fed = pos + 1
                if len(rows):
                    times["mtp"].append(time.perf_counter() - t)
                first = T.pick_token_top_k(mi, ml, *sample, position=pos + 2) if a.temperature > 0 else int(mi[0])
                mtp_wait[pos + 2] = (first, [int(x) for x in mi])
            rows.append(row)
            if nxt in stop:
                break
            toks.append(nxt)
            t = time.perf_counter()
            mid = A.forward(sa, A.embed([nxt]), pos + 1)
            t1 = time.perf_counter()
            hs += list(B.forward(sb, mid, pos + 1))
            times["first_slice"].append(t1 - t)
            times["last_slice"].append(time.perf_counter() - t1)
        return rows, len(ids)

    for kind, prompts in (("chat", CHAT), ("code", CODE)):
        def run_kind(kind=kind, prompts=prompts):
            rows, n_prompt = [], []
            for p in prompts[:a.prompts]:
                r, n = run_prompt(p)
                rows += r
                n_prompt.append(n)
            all_rows[kind] = rows
            return dict(prompts=len(n_prompt), prompt_tokens=n_prompt, generated=len(rows),
                        lens=score(rows, "lens"), mtp=score(rows, "mtp"), ngram=score(rows, "ngram"))
        R.step("%s: %d prompts, up to %d tokens each" % (kind, a.prompts, a.tokens), run_kind)

    def costs():
        return dict(first_slice_ms=ms(times["first_slice"]), last_slice_ms=ms(times["last_slice"]),
                    unembed_ms=ms(times["unembed"]), lens_ms=ms(times["lens"]), mtp_ms=ms(times["mtp"]),
                    memory_first=A.memory(), memory_last=B.memory(), draft_info_last=B.draft_info(),
                    note="each number is one call in this process, model state warm; the chain adds its links")
    R.step("cost of one guess, and of the model itself here", costs)

    def what_it_means():
        """The break-even formula with the two-Mac figures measured earlier (32.5 ms per token,
        of which about 8 ms is the first slice) and the acceptance measured here.  An estimate."""
        T0, c0 = 32.5, 8.0
        out = {"assumed_ms_per_token_without": T0, "assumed_first_slice_ms": c0}
        for kind, rows in all_rows.items():
            for d in ("lens", "mtp", "ngram"):
                sc = score(rows, d)
                if sc:
                    p = sc["top1_of_all_tokens"]
                    out["%s_%s" % (kind, d)] = dict(acceptance=p, estimated_ms_per_token=round(
                        expected_ms([c0, T0 - c0], 1, p, 0.5), 2), wasted_first_slice_steps_per_token=round(1 - p, 3))
        return out
    R.step("estimate for the two-Mac chain (formula, not a measurement)", what_it_means)

    failed = [s["step"] for s in R.rep["steps"] if not s.get("ok")]
    R.rep["summary"] = {"failed": failed}
    R.write()
    print("\nSUMMARY (acceptance = the first guess was the token the model then produced)")
    for s in R.rep["steps"]:
        d = s.get("detail") or {}
        if s["step"].startswith(("chat:", "code:")) and s.get("ok"):
            for name in ("lens", "mtp", "ngram"):
                sc = d.get(name)
                if sc:
                    print("  %-5s %-6s acceptance %5.1f%%  (in top %d: %5.1f%%; answered %d of %d tokens)" % (
                        s["step"][:4], name, 100 * sc["top1"], a.k, 100 * sc["topk"], sc["answered"], sc["asked"]))
    print("failed steps: %s" % (failed or "none"))
    print("file: %s  (numbers only)" % path)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
