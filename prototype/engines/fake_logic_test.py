#!/usr/bin/env python3
"""Linux-runnable test of mlx_engine's SESSION / ROLLBACK BOOKKEEPING ONLY.

It replaces MLX with numpy stand-ins and the model with toy layers (one toy
"attention" layer with a trimmable KV cache and a position term, one toy
"recurrent" layer with an overwritten state).  It proves nothing about MLX,
mlx-lm, weight loading, masks or numerics: only that snapshots, the input log,
KV trimming and replay in Engine.forward / Engine.rollback are consistent.
"""
import random
import types

import numpy as np

import mlx_engine
from mlx_engine import Engine, RollbackUnavailable

H = 6
fake_mx = types.SimpleNamespace(
    array=lambda a: np.array(a), eval=lambda *a: None,
    float16=np.dtype("float16"), float32=np.dtype("float32"), bfloat16=object(),
)


class KV:
    def __init__(self):
        self.keys = None; self.values = None; self.offset = 0
    def update(self, x):  # x [1,T,H]
        buf = x if self.keys is None else np.concatenate([self.keys[:, : self.offset], x], 1)
        self.keys = self.values = buf; self.offset = buf.shape[1]
    def trim(self, n):
        n = min(self.offset, n); self.offset -= n; return n


class AC:
    def __init__(self, size):
        self.cache = [None] * size


class Attn:
    is_linear = False
    def __call__(self, h, mask=None, cache=None):
        start = cache.offset
        cache.update(h)
        out = []
        for t in range(h.shape[1]):
            ctx = cache.keys[:, : start + t + 1].mean(1)
            out.append(h[:, t] + ctx + 0.01 * (start + t))
        return np.stack(out, 1)


class Rec:
    is_linear = True
    def __call__(self, h, mask=None, cache=None):
        conv = cache.cache[0] if cache.cache[0] is not None else np.zeros((1, 2, H), np.float32)
        st = cache.cache[1] if cache.cache[1] is not None else np.zeros((1, H), np.float32)
        out = []
        for t in range(h.shape[1]):
            st = 0.9 * st + h[:, t]           # new array every step (never in place)
            out.append(h[:, t] + st + 0.1 * conv.sum(1))
            conv = np.concatenate([conv[:, 1:], h[:, t : t + 1]], 1)
        cache.cache[0], cache.cache[1] = conv, st
        return np.stack(out, 1).astype(np.float32)


def make(layers, **kw):
    e = Engine.__new__(Engine)
    e._mx = fake_mx; e._KVCache = KV; e._ArraysCache = AC
    e._create_attention_mask = e._create_ssm_mask = lambda h, c: None
    e._layers = layers; e._is_linear = [l.is_linear for l in layers]
    e.hidden_size = H; e._dtype = fake_mx.float32
    e.layer_start, e.layer_end, e.n_layers = 0, len(layers), len(layers)
    e.max_snapshots = kw.get("max_snapshots", 3); e.anchor_interval = kw.get("anchor_interval", 7)
    e.max_anchors = kw.get("max_anchors", 2); e.keep_input_log = kw.get("keep_input_log", True)
    e.copy_snapshots = kw.get("copy_snapshots", False)
    return e


def scratch(layers, inputs):
    e = make(layers); s = e.new_session()
    return e.forward(s, np.stack(inputs), 0) if inputs else None


def fuzz(seed, **kw):
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    layers = [Rec(), Rec(), Attn(), Rec()]
    e = make(layers, **kw); s = e.new_session()
    fed = []
    first = [nrng.standard_normal(H).astype(np.float32) for _ in range(rng.randint(1, 9))]
    e.forward(s, np.stack(first), 0); fed += first
    for _ in range(60):
        if rng.random() < 0.3 and s.pos > 0:
            pos = rng.randint(0, s.pos)
            e.rollback(s, pos); fed = fed[:pos]
            assert s.pos == pos and sum(c.shape[1] for _, c in s.log) == pos
            assert all(q <= pos for q in s.snapshots)
        else:
            n = 1 if rng.random() < 0.8 else rng.randint(2, 4)
            xs = [nrng.standard_normal(H).astype(np.float32) for _ in range(n)]
            out = e.forward(s, np.stack(xs), s.pos); fed += xs
            ref = scratch(layers, fed)[-n:]
            assert np.allclose(out, ref, atol=1e-4), (seed, s.pos, np.abs(out - ref).max())
        assert e.state_nbytes(s) == e.state_breakdown(s)["total"]
        assert len([q for q in s.snapshots if q not in s.anchors]) <= e.max_snapshots
    return True


for seed in range(300):
    fuzz(seed)
    fuzz(seed, copy_snapshots=True, anchor_interval=0)
# without the input log only exact snapshot positions can be restored
e = make([Rec(), Attn()], keep_input_log=False, anchor_interval=0); s = e.new_session()
for i in range(10):
    e.forward(s, np.ones((1, H), np.float32), i)
e.rollback(s, 8)
try:
    e.rollback(s, 2); raise SystemExit("FAIL: expected RollbackUnavailable")
except RollbackUnavailable:
    pass
try:
    e.forward(s, np.ones((1, H), np.float32), 3); raise SystemExit("FAIL: expected ValueError")
except ValueError:
    pass
print("PASS: bookkeeping fuzz (600 runs) — numpy stand-ins only, says nothing about MLX")
