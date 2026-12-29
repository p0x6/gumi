#!/usr/bin/env python3
"""Runs engines/mlx_engine.py against the numpy stand-in for mlx / mlx_lm (engines/fake_mlx).

WHAT THIS PROVES: the adapter's own logic - finding the text model and lm_head in both
mlx-lm layouts (0.32.2 and main), pruning to a slice, embed / forward / unembed plumbing,
float16 hidden states, KV-trim rollback (plain family), snapshot + replay rollback (hybrid
family), layer_end=None, the single engine thread, the stats file.
WHAT IT DOES NOT PROVE: anything about real MLX (lazy loading, Metal, numerics, memory).

    python3 engines/fake_engine_test.py            # all layouts, in subprocesses
"""
import json
import os
import random
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))


def run_one(family, tmp):
    sys.path[:0] = [os.path.join(HERE, "fake_mlx"), HERE, os.path.dirname(HERE)]
    import numpy as np
    import mlx.core as mx
    from mlx.utils import tree_flatten
    import mlx_lm
    from mlx_lm.models.cache import make_prompt_cache
    from fake_model import make_fake_model
    import mlx_engine
    from mlx_engine import Engine

    assert getattr(mx, "FAKE", False)
    layout = os.environ.get("FAKE_MLX_LAYOUT", "0.32.2")
    tag = "%s/%s" % (family, layout)
    ok = [True]

    def check(name, cond, extra=""):
        ok[0] &= bool(cond)
        print("  %s %-62s %s" % ("PASS" if cond else "FAIL", name, extra))

    path = make_fake_model(os.path.join(tmp, family), family, tokenizer_from=None)
    os.environ["SWARM_ENGINE_STATS_DIR"] = tmp
    model, _ = mlx_lm.load(path)
    n = len(model.layers)
    prompt = [5, 17, 200, 3, 99, 250, 7]
    N = 40

    # reference: the stock model object, whole prompt in one call, then token by token
    cache = make_prompt_cache(model)
    lg = model(mx.array(prompt)[None], cache=cache)
    ref_logits = [np.array(lg[0, -1])]
    ref = [int(np.argmax(ref_logits[-1]))]
    for _ in range(N - 1):
        lg = model(mx.array([ref[-1]])[None], cache=cache)
        ref_logits.append(np.array(lg[0, -1]))
        ref.append(int(np.argmax(ref_logits[-1])))
    check("%s reference has variety" % tag, len(set(ref)) > 5, "distinct=%d of %d" % (len(set(ref)), N))

    def chain_generate(cuts, steps=N):
        engs = [Engine(path, a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        ss = [e.new_session() for e in engs]
        toks, pos, out, logits = list(prompt), 0, [], []
        while len(out) < steps:
            h = engs[0].embed(toks[pos:])
            for e, s in zip(engs, ss):
                h = e.forward(s, h, pos)
            pos = len(toks)
            l = engs[-1].unembed(h[-1:])[0]
            logits.append(l)
            out.append(int(np.argmax(l)))
            toks.append(out[-1])
        return engs, ss, out, logits

    for cuts in ([0, n], [0, n // 2, n], [0, 1, n - 2, n], [0, n // 2, None]):
        engs, ss, out, logits = chain_generate(cuts)
        same_bits = all(np.array_equal(a, b.astype(a.dtype)) for a, b in zip(logits, ref_logits))
        check("%s slices %s == full model (tokens, logits bitwise)" % (tag, cuts), out == ref and same_bits)
        for e, (a, b) in zip(engs, zip(cuts[:-1], cuts[1:])):
            b = n if b is None else b
            names = [k for k, _ in tree_flatten(e._model.parameters())]
            lay = sorted({int(k.split("layers.")[1].split(".")[0]) for k in names if "layers." in k})
            has_embed = any("embed_tokens" in k for k in names)
            has_head = any("lm_head" in k for k in names)
            has_norm = any(k.endswith(".norm.weight") and "layers." not in k for k in names)
            tied = e.tied_embeddings
            want_embed = a == 0 or (b == n and tied)
            want_head = b == n and not tied
            check("%s slice [%d,%d) holds exactly its own weights" % (tag, a, b),
                  lay == list(range(a, b)) and has_embed == want_embed and has_head == want_head
                  and has_norm == (b == n) and e.n_layers == n and e.layer_end == b,
                  "embed=%s head=%s norm=%s tied=%s" % (has_embed, has_head, has_norm, tied))
    d = engs[0].describe()
    check("%s describe(): family, dtype, head owner" % tag,
          d["family"] == family and d["hidden_dtype"] == ("float16" if family == "plain" else "float32"),
          "lm_head_on=%s text_model=%s" % (engs[-1].describe()["lm_head_on"], d["text_model"]))
    h0 = engs[0].embed([1, 2, 3])
    ea, eb = Engine(path, 0, 2), Engine(path, 0, 2)
    sa, sb = ea.new_session(), eb.new_session()
    o1 = [ea.forward(sa, ea.embed(prompt), 0), ea.forward(sa, ea.embed([9]), len(prompt))]
    o2 = [eb.forward_tokens(sb, prompt, 0), eb.forward_tokens(sb, [9], len(prompt))]
    check("%s forward_tokens == forward(embed), bitwise" % tag,
          all(x.dtype == y.dtype and x.tobytes() == y.tobytes() for x, y in zip(o1, o2)))
    check("%s hidden dtype on the wire" % tag, h0.dtype == (np.float16 if family == "plain" else np.float32)
          and h0.shape == (3, 32), str(h0.dtype))
    for e in engs[:1]:
        try:
            e.unembed(h0)
            check("%s unembed refused on a non-last slice" % tag, False)
        except RuntimeError:
            check("%s unembed refused on a non-last slice" % tag, True)
    try:
        engs[-1].embed([1])
        check("%s embed refused on a non-first slice" % tag, False)
    except RuntimeError:
        check("%s embed refused on a non-first slice" % tag, True)

    # rollback fuzz: random chunks and rollbacks against a from-scratch recompute
    rng = random.Random(7)
    eng = Engine(path, 0, n, max_snapshots=3, anchor_interval=16, max_anchors=2)
    V = eng.vocab_size
    bad = replayed = rollbacks = 0
    for trial in range(25):
        s = eng.new_session()
        toks = []
        for step in range(14):
            if toks and rng.random() < 0.35:
                p = rng.randrange(0, len(toks) + 1)
                eng.rollback(s, p)
                rollbacks += 1
                replayed += s.last_rollback["replayed"]
                del toks[p:]
                if s.pos != p:
                    bad += 1
            new = [rng.randrange(V) for _ in range(rng.choice([1, 1, 1, 2, 5]))]
            out = eng.forward(s, eng.embed(new), len(toks))
            toks += new
            s2 = eng.new_session()
            full = eng.forward(s2, eng.embed(toks), 0)
            if not np.array_equal(out, full[-len(new):]):
                bad += 1
    check("%s rollback fuzz: 25 trials, %d rollbacks, state always == recompute" % (tag, rollbacks), bad == 0,
          "bad=%d replayed=%d%s" % (bad, replayed, " (plain: must be 0)" if family == "plain" else ""))
    if family == "plain":
        check("%s plain rollback never replays, keeps no snapshots or log" % tag,
              replayed == 0 and not s.snapshots and not s.log)
    s = eng.new_session()
    eng.forward(s, eng.embed(list(range(300))), 0)          # crosses the 256-step KV buffer
    eng.rollback(s, 250)
    o1 = eng.forward(s, eng.embed([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]), 250)
    s2 = eng.new_session()
    o2 = eng.forward(s2, eng.embed(list(range(250)) + [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]), 0)
    check("%s rollback across the 256-position KV buffer boundary" % tag, np.array_equal(o1, o2[250:]))
    nb = eng.state_nbytes(s)
    check("%s state_nbytes" % tag, nb > 0, "%d bytes at %d positions" % (nb, s.pos))
    try:
        eng.forward(s, eng.embed([1]), 5)
        check("%s forward at the wrong position raises" % tag, False)
    except ValueError:
        check("%s forward at the wrong position raises" % tag, True)

    # threads: every MLX call must land on the engine's own thread
    seen = set()
    orig = mlx_engine.Engine._run

    def spy(self, session, h):
        seen.add(threading.current_thread().name)
        return orig(self, session, h)
    mlx_engine.Engine._run = spy
    errs = []

    def work(i):
        try:
            ss = eng.new_session()
            for p in range(20):
                eng.forward(ss, eng.embed([i + p]), p)
            eng.rollback(ss, 10)
        except Exception as ex:          # noqa
            errs.append(repr(ex))
    ts = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    mlx_engine.Engine._run = orig
    check("%s 6 caller threads -> one engine thread" % tag, not errs and len(seen) == 1
          and next(iter(seen)).startswith("mlx-engine"), "%s %s" % (sorted(seen), errs[:1]))
    os.environ["SWARM_MLX_THREAD"] = "0"
    e0 = Engine(path, 0, None)
    s0 = e0.new_session()
    o0 = e0.forward(s0, e0.embed(prompt), 0)
    sx = eng.new_session()
    check("%s SWARM_MLX_THREAD=0 gives the same result" % tag, e0._exec is None
          and np.array_equal(o0, eng.forward(sx, eng.embed(prompt), 0)))
    del os.environ["SWARM_MLX_THREAD"]
    stats = json.load(open(os.path.join(tmp, "engine-%d.json" % os.getpid())))
    check("%s stats file: numbers only" % tag, stats["family"] == family and stats["load_seconds"] >= 0
          and stats["weights_nbytes"] > 0 and set(stats) <= {
              "pid", "layers", "n_layers", "family", "model_type", "load_seconds", "weights_nbytes",
              "hidden_dtype", "tied", "mlx_thread", "memory", "time"}, "weights=%d B" % stats["weights_nbytes"])
    try:
        make_fake_model(os.path.join(tmp, "bad"), family)
        cfg = json.load(open(os.path.join(tmp, "bad", "config.json")))
        cfg["model_type"] = "llama"
        json.dump(cfg, open(os.path.join(tmp, "bad", "config.json"), "w"))
        Engine(os.path.join(tmp, "bad"), 0, 2)
        check("%s unknown model_type refused" % tag, False)
    except NotImplementedError:
        check("%s unknown model_type refused" % tag, True)
    return ok[0]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        with tempfile.TemporaryDirectory(prefix="fake-engine-") as tmp:
            sys.exit(0 if run_one(sys.argv[2], tmp) else 1)
    failed = 0
    for family, layout in (("plain", "0.32.2"), ("hybrid", "0.32.2"), ("hybrid", "main"), ("plain", "main")):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("FAKE_MLX_LAYOUT", None)
        if layout == "main":
            env["FAKE_MLX_LAYOUT"] = "main"
        print("== %s family, mlx-lm %s layout (numpy stand-in, NOT MLX)" % (family, layout))
        failed += subprocess.call([sys.executable, os.path.abspath(__file__), "--one", family], env=env) != 0
    print("ALL PASS (numpy stand-in for mlx; says nothing about real MLX)" if not failed else "%d FAILED" % failed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
