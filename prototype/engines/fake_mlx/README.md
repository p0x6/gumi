# fake_mlx: a numpy stand-in for `mlx` and `mlx_lm` (TEST ONLY)

This is NOT MLX. It exists so that the code paths that talk to mlx / mlx-lm
(`engines/mlx_engine.py`, `chat.py`, `chat.py --diagnose`) can be executed on a
machine without Apple Silicon. It mirrors, from the mlx-lm 0.32.2 wheel and
mlx `python/mlx/nn/layers/base.py`:

- `nn.Module` attribute semantics (dict-backed; assigning `None` removes a
  parameter; `"name" in module`),
- `mlx_lm.utils.load_model(path, lazy, strict, get_model_classes=...)` and
  `_get_classes`, `mlx_lm.load`, `mlx_lm.stream_generate` (including the stock
  prefill: prompt[:-1] as one batch, then the last prompt token on its own),
- `KVCache` (256-step buffer written in place, `offset`, `trim`) and
  `ArraysCache` (entries replaced on every call),
- the module layout of `qwen2` (`Model.model.{embed_tokens,layers,norm}`, tied
  embeddings) and of `qwen3_5` in BOTH layouts: 0.32.2
  (`Model.language_model.model`, `lm_head` on `Model.language_model`) and main
  (`Model.model.language_model`, `lm_head` on `Model`). `FAKE_MLX_LAYOUT=main`
  selects the second, and also moves the mask helpers to `mlx_lm.layers.*`.

The "models" are tiny random numpy networks built from `config.json` (seeded by
parameter name), with float16 hidden states for qwen2 and float32 for qwen3_5.
Passing with this shim proves the plumbing and the bookkeeping, nothing about
real MLX numerics, Metal, lazy loading or memory.

A file `fake_missing.json` in the model folder (a list of layer numbers) makes those layers'
weights "not on disk", as after a partial download.

Used by `tests/test_reslice.py`, `engines/fake_engine_test.py` and by `chat.py --fake-mlx`.
