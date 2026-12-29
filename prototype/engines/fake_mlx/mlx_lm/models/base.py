"""Mask helpers where mlx-lm 0.32.2 keeps them.  With FAKE_MLX_LAYOUT=main they are
only importable from mlx_lm.layers.* (as on mlx-lm main)."""
import os

if os.environ.get("FAKE_MLX_LAYOUT") != "main":
    def create_attention_mask(h, cache=None, window_size=None, return_array=False):
        N = h.shape[1]
        if cache and hasattr(cache, "make_mask"):
            return cache.make_mask(N, return_array=return_array, window_size=window_size)
        return None if N == 1 else "causal"

    def create_ssm_mask(h, cache=None):
        if cache and hasattr(cache, "make_mask"):
            return cache.make_mask(h.shape[1])
        return None
