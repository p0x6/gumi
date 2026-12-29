"""Tiny numpy layers with the same call and cache contract as the real ones (TEST ONLY).
Every position is computed by a per-position loop, so results do not depend on batching."""
import numpy as np
import mlx.nn as nn


class ToyAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj, self.k_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.v_proj, self.o_proj = nn.Linear(d, d), nn.Linear(d, d)
        self._freq = (1.0 / (50.0 ** (np.arange(d) / d))).astype(np.float32)

    def __call__(self, x, mask=None, cache=None):
        B, L, D = x.shape
        if L > 1 and mask is None:
            raise ValueError("fake attention: a multi-token call needs mask='causal'")
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        start = cache.offset if cache is not None else 0
        pe = np.sin(np.arange(start, start + L, dtype=np.float32)[None, :, None] * self._freq)   # "rope": needs the offset
        q, k = q + pe, k + pe
        if cache is not None:
            keys, values = cache.update_and_fetch(k[:, None], v[:, None])
        else:
            keys, values = k[:, None], v[:, None]
        out = np.empty((B, L, D), np.float32)
        for t in range(L):
            K, V = keys[:, 0, :start + t + 1], values[:, 0, :start + t + 1]
            sc = np.einsum("bnd,bd->bn", K, q[:, t]) / np.float32(np.sqrt(D))
            sc = sc - sc.max(-1, keepdims=True)
            a = np.exp(sc)
            a = a / a.sum(-1, keepdims=True)
            out[:, t] = np.einsum("bn,bnd->bd", a, V)
        return self.o_proj(out)


class ToyGatedDelta(nn.Module):
    """Recurrent layer: cache[0] = last 2 inputs (conv history), cache[1] = state.  Both are
    REPLACED by new arrays on every call, like GatedDeltaNet."""

    def __init__(self, d):
        super().__init__()
        self.in_proj_qkv, self.in_proj_a, self.out_proj = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)

    def __call__(self, x, mask=None, cache=None):
        B, L, D = x.shape
        x = x.astype(np.float32)
        conv = cache[0] if cache is not None and cache[0] is not None else np.zeros((B, 2, D), np.float32)
        st = cache[1] if cache else None
        if st is None:
            st = np.zeros((B, D), np.float32)
        g = 1.0 / (1.0 + np.exp(-self.in_proj_a(x)))
        c = np.tanh(self.in_proj_qkv(x))
        out = np.empty((B, L, D), np.float32)
        for t in range(L):
            st = g[:, t] * st + (1.0 - g[:, t]) * c[:, t]
            out[:, t] = st + np.float32(0.1) * conv.sum(1)
            conv = np.concatenate([conv[:, 1:], x[:, t:t + 1]], 1)
        if cache is not None:
            cache[0], cache[1] = conv, st
            cache.advance(L)
        return self.out_proj(out)


class ToyMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gate_proj, self.down_proj = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def __call__(self, x):
        return self.down_proj(np.tanh(self.gate_proj(x)))


class Block(nn.Module):
    def __init__(self, d, linear=None):
        super().__init__()
        if linear is None:                       # plain transformer block: no is_linear attribute
            self.self_attn = ToyAttention(d)
        else:
            self.is_linear = bool(linear)
            if linear:
                self.linear_attn = ToyGatedDelta(d)
            else:
                self.self_attn = ToyAttention(d)
        self.input_layernorm = nn.RMSNorm(d)
        self.post_attention_layernorm = nn.RMSNorm(d)
        self.mlp = ToyMLP(d)

    def __call__(self, x, mask=None, cache=None):
        attn = self.linear_attn if getattr(self, "is_linear", False) else self.self_attn
        r = attn(self.input_layernorm(x), mask, cache)
        h = x.astype(np.float32) + r
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out.astype(self.input_layernorm.weight.dtype)
