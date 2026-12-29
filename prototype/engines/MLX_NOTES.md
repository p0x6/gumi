# Running Qwen3.5/3.6-35B-A3B as layer slices on MLX: source findings

**Nothing here was run against MLX.** Revision 2 is the next section; sections 1-5 describe mlx-lm main, not the 0.32.2 release on the Mac. All of it was read from source on Linux x86
(no MLX, no Hugging Face access, so no real `config.json` or checkpoint was seen).
`mlx_engine.py` and `slice_selftest.py` compile (`python3 -m py_compile`) and the
rollback bookkeeping passes a numpy stand-in fuzz test (`fake_logic_test.py`), which
says nothing about MLX. Whether the adapter works is unknown until the self-test runs on a Mac.

Sources read (shallow clones under `src/`, read only, nothing executed):

| repo | commit | date |
|---|---|---|
| ml-explore/mlx-lm | `bd0c171d51c5791b9640688ae23b915cf3fdf4b5` | 2026-12-16 |
| ml-explore/mlx | `dc57a4699930bb992b7add01b652207a27971dea` | 2026-12-29 |
| exo-explore/exo | `a60b95698ca81737d367443674dd5563cbc9559b` | 2026-11-06 |
| Blaizzy/mlx-vlm | `d2fb697a2ff008f7db83daf6f8dacbba8babcf42` | 2026-12-28 (only grepped for MTP) |

Paths below are relative to `src/<repo>/`.

## Revision 2 (29 Dec 2026): text path, plain transformers, mlx-lm 0.32.2

**Still nothing here has run on real MLX.** What changed is that the source of the release
the Mac actually has, the `mlx_lm-0.32.2` wheel (pure Python, downloadable on Linux), was
read as well. Its layout differs from main `bd0c171d`, which sections 1-5 below describe.
Where they disagree, 0.32.2 is what runs on the Mac.

### 0.32.2 versus main, as far as the engine is concerned

| | mlx-lm 0.32.2 (installed) | mlx-lm main bd0c171d |
|---|---|---|
| model code | flat files `models/qwen2.py`, `qwen3.py`, `qwen3_5.py`, `qwen3_5_moe.py`, `qwen3_next.py` | packages `models/qwen2/model.py`, ... |
| `qwen3_5_moe` | its own module, subclass of `qwen3_5.Model` | remapped to `qwen3_5` |
| text model (embed_tokens, layers, norm) of qwen3_5 | `Model.language_model.model`; `Model.model` is a property returning the same object | `Model.model.language_model` |
| `lm_head` of qwen3_5 | on `Model.language_model` (`TextModel`) | on `Model` |
| mask helpers | `mlx_lm.models.base.create_attention_mask` / `create_ssm_mask` | `mlx_lm.layers.attention` / `mlx_lm.layers.recurrent` |
| `utils.load_model(model_path, lazy, strict, model_config, get_model_classes, trust_remote_code)` | same | same |
| `KVCache` (`keys`, `values`, `offset`, `trim`, 256-step buffer written in place), `ArraysCache(size=2)` | same | same |
| qwen2 / qwen3 | `Model.model` owns embed_tokens, layers, norm; `lm_head` on `Model` unless tied; `layer(h, mask, cache)`; no `make_cache` | same |

### Bugs fixed in `mlx_engine.py` (each would have shown on the first run)

1. **`lm_head` looked for on `Model` only.** With 0.32.2 and an untied qwen3_5 model the last
   slice raised "config says tie_word_embeddings is false but the Model has no 'lm_head'",
   `unembed()` used `self._model.lm_head`, and every non-last slice kept the head's weights in
   memory. Now `_find_head_owner` looks on `Model` and `Model.language_model`.
2. **Tied embeddings read from config.json with default False.** qwen2's `ModelArgs` defaults
   `tie_word_embeddings` to True when the key is absent, qwen3_5's to False. The engine now
   decides from the module tree (no `lm_head` anywhere means tied) and only reports a
   disagreeing config (`describe()["tie_note"]`).
3. **`layer_end=None` crashed** (`int(None)`). The swarmchain convention ("to the last
   layer") is used by `--layers 8:` and by `swarmchain run --check`. Resolved after the layer
   count is known.
4. **Only the hybrid family loaded.** `model_type` `qwen2` (the smoke model) and `qwen3` are
   now accepted as the "plain" family: every layer attention, one `KVCache` per layer, rollback
   is `KVCache.trim` alone (no snapshots, no input log, no replay). Other types are refused
   unless `SWARM_MLX_ALLOW_UNKNOWN=1`, and then only if the layers have no `is_linear` and the
   model defines no `make_cache`.
5. **Threads.** mlx gives every Python thread its own default GPU stream
   (`mlx/stream.cpp`, `default_stream_storage` is `thread_local`), and mlx-lm's server creates,
   uses and frees the model and caches on one thread. The swarmchain worker loads the engine on
   its main thread and calls it from per-connection threads. Whether that is safe could not be
   checked, so the engine now runs every MLX call on one thread of its own
   (`_on_engine_thread`). `SWARM_MLX_THREAD=0` turns that off; `chat.py --diagnose` ends with a
   probe (in a separate process) that reports whether MLX works without it.
6. **A model name that is not a folder** (`mlx-community/...`) is now resolved through
   `swarmchain.text.resolve_model_dir`: `<bundle>/models/<name>` and the Hugging Face cache
   (`$HF_HOME/hub`, `<bundle>/models/hf/hub`), no network.

Added, not fixes: `Engine.memory()`, a stats file per worker when `SWARM_ENGINE_STATS_DIR` is
set (load seconds, weight bytes, MLX active and peak memory; numbers only), more fields in
`describe()`, and an optional `Tokenizer` class for `swarmchain run --prompt`.

Reviewed and left alone because the 0.32.2 source agrees: `_Recording` subclass passed as
`get_model_classes` (called as `get_model_classes(config=config)`); pruning by assigning `None`
(`nn.Module.__setattr__` removes the key; `parameters()` yields `{}` for `None` list entries);
`KVCache.trim` followed by in-place overwrite; per-layer masks (`None` for one token, `"causal"`
otherwise; `ArraysCache.make_mask` returns `None` without padding); `GatedDeltaNet` replacing
`cache[0]` and `cache[1]`; float16 hidden states carried as numpy float16; bfloat16 widened to
float32 on the wire.

### Sampling: where it has to happen

Greedy is the default and the only mode in which the invariant "same tokens whichever replica
answers" holds for free. With temperature or top-p the random choice must be made once, in a
place every replica's inputs derive from, with randomness that depends only on (seed,
position). That place is the coordinator, the single writer of the token list. The last
slice cannot do it through the present Engine interface: `unembed(hidden)` is not told the
position, and a standby, a hedged replica and a replayed step must all draw the same number.

Implemented in `swarmchain/text.py`: `pick_token(logits, temperature, top_p, seed, position)`
(softmax in float64, nucleus by stable sort, inverse CDF at a blake2b-derived uniform of
`(seed, position)`), and `make_sampling_coordinator`, a `Coordinator` subclass that asks the
last slice for `want="logits"` (the worker already answers that) and swaps in the sampled
token before the stock `_accept` runs. It overrides two private methods, `_want` and
`_accept`, and raises `NotImplementedError` if they disappear. Limits: the worker returns
logits for every row of the step, so the prompt step ships `T x vocab` float32; and two
replicas whose logits differ in the last bit could in principle land on different sides of a
CDF boundary. The clean hook is in the report that accompanies this revision.

### Reference runs and prompt chunking

`mlx_lm.stream_generate` feeds `prompt[:-1]` as one batch and the last prompt token on its own
(`generate.py`, `generate_step`). The chain feeds the whole prompt as one batch. On a GPU the
two can differ in the last float bits, so `chat.py` runs two single-process references: a
"manual" loop over the public `model(ids, cache=cache)` call with the chain's chunking, which
must match exactly, and the stock `stream_generate`, which is expected to match and is
reported separately with the index of the first difference if it does not.

### What was tested on Linux, and with what

- `fake_engine_test.py`: the engine against `fake_mlx/`, a numpy stand-in that copies the
  `nn.Module` semantics, `load_model`, `KVCache`, `ArraysCache` and the module layouts of qwen2
  and of qwen3_5 in both the 0.32.2 and the main layout. About 100 checks: slices equal the full
  model bit for bit, each slice holds only its own weights, rollback fuzz, the 256-position KV
  boundary, threads, stats.
- `fake_logic_test.py`: the earlier bookkeeping fuzz, still passing.
- `chat.py --selftest`: real worker processes over TCP with the stand-in engine and a real Qwen
  tokenizer, a kill mid-answer, sampling; then the same through `mlx_engine.py` on `fake_mlx`,
  including the reference subprocess and `--diagnose`.
- Tokenizer layer: compared with `transformers.AutoTokenizer.apply_chat_template` on real
  Qwen2.5 and Qwen3 tokenizer files (third-party npm mirrors, Hugging Face was not reachable)
  and on a Qwen3.5-style template from exo's test fixtures. The files of the two models in
  `models.env` were not seen.

None of this says anything about real MLX: lazy loading, memory, Metal, numerics.

### First run on the Mac

```
./swarm chat-selftest            # no MLX needed
./swarm chat-diagnose            # smoke model; writes ~/swarm-results/chat-diagnose-<time>.json
./swarm chat "Why is the sky blue?" --kill-after 10
./swarm chat-diagnose --target   # then the 23 GB model
./swarm chat --target "Why is the sky blue?"
```

## 1. Where the model lives and how it is built

- **File / model_type.** `mlx-lm/mlx_lm/models/qwen3_5/` (`model.py`, `layers.py`, `config.py`,
  `checkpoint.py`). `model_type` `qwen3_5`; `qwen3_5_moe` is remapped to it
  (`mlx_lm/models/__init__.py:33`). There is no separate Qwen3.6 code and no string "3.6" in the
  repo: Qwen3.6 can only load through this same package (its real `model_type` was not seen).
  `qwen3_next` (`models/qwen3_next/`) is the older sibling with the same layer and cache contract.
  The text model is in mlx-lm, so mlx-vlm is not needed for text.
- **Structure** (`qwen3_5/model.py`): `Model` (125) → `.model` = `Qwen3_5Model` (101) →
  `.language_model` = `Qwen3_5TextModel` (26), which owns `embed_tokens` (29), `layers` (30-32),
  `norm` = final RMSNorm (33). `lm_head` is on `Model` (133-136) unless `tie_word_embeddings`,
  in which case logits use `embed_tokens.as_linear` (147-148).
- **Layer kinds** (`qwen3_5/layers.py:146`): `is_linear = (layer_idx + 1) % full_attention_interval != 0`.
  With the default interval 4 (`config.py:33`), in a 40-layer model **layers 3, 7, 11, …, 39 are
  softmax attention (10 layers) and the other 30 are gated-delta-net (GDN) layers**. This matches the
  3:1 pattern reported from the model cards. Each layer: `x + attn(norm(x))`, then `h + mlp(norm(h))`
  (`layers.py:162-174`); the MLP is `SparseMoeBlock` when `num_experts > 0` (157-160), which is
  stateless (`qwen3_next/layers.py:286-314`).
- **Recurrent state: confirmed.** `GatedDeltaNet.__call__` (`qwen3_5/layers.py:68-140`) keeps two
  arrays in its cache: `cache[0]` = convolution history, the last `kernel-1` rows of the conv input
  (84-102), and `cache[1]` = the recurrent matrix (114, 130-131), shape `[B, Hv, Dv, Dk]` float32
  (`layers/recurrent.py:177-180`). **Both are replaced with new arrays on every call**; nothing per
  position is kept, so the earlier state is gone unless someone holds a reference.
  Size per GDN layer = `Hv*Dv*Dk*4` bytes; with the dimensions reported from the model card
  (32 x 128 x 128, **not verified here**) that is 2.1 MB per layer, about 63 MB for all 30 layers,
  versus `hidden_size * 2` bytes (4 KB at 2048, fp16) of hidden state per token.
- **Caches** (`qwen3_5/model.py:307-308`): `make_cache` returns `ArraysCache(size=2)` for GDN layers,
  `KVCache()` for attention layers. `make_prompt_cache` just calls `model.make_cache()`
  (`models/cache.py:31-32`).
- **Positions.** Only attention layers use positions: RoPE with `offset=cache.offset`
  (`qwen3_next/layers.py:251-254`), read from that layer's own `KVCache`. No model-level position state.
- **Masks** (`qwen3_5/model.py:54-59`): one attention mask from `cache[fa_idx]`
  (`fa_idx = interval-1`, line 35) and one SSM mask from `cache[ssm_idx]` (`ssm_idx = 0`, line 34),
  computed once per call and shared by all layers of that kind (66). For batch 1:
  `KVCache.make_mask` → `None` if T==1 else `"causal"` (`cache.py:141-151, 406-407`);
  `ArraysCache.make_mask` → `None` without padding (`cache.py:687-695`).
- **MTP head.** mlx-lm does not run it: `sanitize` drops every `mtp.` tensor and the vision tower
  (`qwen3_5/checkpoint.py:56-59`), and a sidecar `mtp.safetensors` is not even read because the
  loader globs `model*.safetensors` (`utils.py:420`). So at this commit a checkpoint containing MTP
  tensors is loaded correctly without them; the "mlx-lm produces garbage on MTP checkpoints" claim
  is **not true of this commit** (it may be of older releases). There is no `qwen3_5_mtp` model
  type in mlx-lm, so a config with that type fails to load. mlx-vlm has MTP as a speculative
  drafter (`mlx_vlm/split_mtp.py`, `models/qwen3_5/language.py:1506`). MTP is irrelevant to slicing
  unless we want it as a drafter later; it would live with the last slice (it needs the final
  hidden state and the embedding).
- **Qwen4** (`models/qwen4_exp/`, present at this commit, so not only on an unreleased branch; the
  official checkpoint's `model_type` was not seen). Out of scope for the adapter, which refuses it.
  What differs (`qwen4_exp/model.py`): the stream between layers is `hc_count` x hidden wide
  (53); every layer is called with the token `ids` (55) because PLE/n-gram layers need them, so
  ids must travel with the hidden state; attention layers hold `CacheList(KVCache, KVCache)` (102)
  and GDN layers `ArraysCache(2 or 4)` (106); no final norm, a `hyper_connection_mixer` instead (31, 56).

## 2. Running layers [a, b) only

Call the layers directly, bypassing `Qwen3_5TextModel.__call__`:
`for layer, c in zip(layers[a:b], caches): h = layer(h, mask=mask, cache=c)`, return `h`
(the final norm at `model.py:86` is applied only by the last slice in `unembed`).
`input_embeddings` exists on the stock call (41-46) but it still runs every layer and the norm.

What could break slicing, and what the source says:

| concern | finding |
|---|---|
| state shared across layers | none: each layer touches only its own cache entry |
| model-level mask computed once | yes (54-59), but value depends only on T and the (identical) cache offset; the adapter recomputes it per layer with the same helper functions |
| slice with no attention (or no GDN) layer | the stock indices `fa_idx`/`ssm_idx` would point at the wrong cache type (exo patches around this, `exo …/sharding/pipeline.py:261-313`); not an issue when masks are built per layer |
| positions | per attention layer, from its own KVCache.offset; consistent as long as every slice sees every position once |
| tied embeddings | handled: last slice keeps `embed_tokens` when `tie_word_embeddings` |
| MTP head | not run by mlx-lm; ignored |
| built-in pipelining | `PipelineMixin` (`layers/distributed.py:20-54`) already slices by `start_idx/end_idx` but moves hidden states with `mx.distributed.send/recv` (MPI-style ranks, fixed world, reverse rank order), which does not fit a chain with rollback and node replacement |
| GDN Metal kernel | used on GPU when not training and `Dk % 32 == 0` (`recurrent.py:182-190`); takes state in, returns a new state out |

## 3. Loading only a slice's weights

Certain from source:
- `mx.load` on safetensors parses the header and returns arrays with a `Load` primitive; bytes are
  read from the file when the array is evaluated (`mlx/mlx/io/safetensors.cpp:205-212`,
  `mlx/mlx/backend/common/load.cpp:30-55`). **Lazy, not memory-mapped**: evaluated weights are normal
  allocations.
- `load_model(lazy=True)` never evaluates parameters (`mlx-lm utils.py:572-573`). It reads all
  `model*.safetensors` headers (420-427), builds the full module tree (462), sanitizes (464-465),
  applies quantization structure (467-545), then `load_weights(strict=…)` (570).
- mlx-lm's own `sharded_load` does exactly this for pipeline stages: lazy non-strict load, replace
  layers outside the stage with `None`, `mx.eval(model.parameters())` (`utils.py:727, 795-802`;
  `layers/distributed.py:52-54`). It also downloads only the weight files a stage needs, using
  `model.safetensors.index.json` (757-784). It keeps embeddings, norm and head on every stage (767).
- `Module.parameters()` skips `None` entries (`mlx/python/mlx/nn/layers/base.py:236-237, 702-711`),
  and assigning `None` to a module attribute removes it from the parameter tree (105-115).
- Quantized and mixed-precision builds: per-module settings come from `config["quantization"][path]`
  when present, otherwise they are inferred from the stored tensor shapes (`utils.py:353-377, 468-479`).
  This runs on the full lazy tree before pruning, so pruning does not disturb it. 8-bit router gates
  are just another per-path entry.
- `strict=False` silently leaves random init for anything the checkpoint lacks. exo guards this by
  recording the names passed to `load_weights` (`exo …/engines/mlx/utils_mlx.py:167-211`).

Recipe used in `mlx_engine.py` (`Engine._load_pruned`): `load_model(path, lazy=True, strict=False,
get_model_classes=<recording subclass>)` → set `layers[i] = None` outside `[a, b)` → drop
`embed_tokens` unless first slice (or last slice with tied embeddings) → drop `norm` and `lm_head`
unless last slice → check every remaining parameter name was supplied by the checkpoint →
`mx.eval(model.parameters())`. For the 35B-A3B the embedding and head are each about
248,320 x 2048 values, so dropping them from middle slices matters.

Must be verified on a Mac: peak memory and time of building the full lazy tree (40 layers of lazy
random init plus `nn.quantize` graph nodes; expected cheap because mlx-lm relies on it); actual
active/peak memory after eval (the self-test prints it); that a directory holding only some weight
shards loads.

## 4. Rollback

- `trim_prompt_cache` is all-or-nothing: it returns 0 unless every entry is trimmable
  (`cache.py:115-138`). `ArraysCache` does not override `is_trimmable` (base returns False,
  `cache.py:164-165, 596-724`), so **for this family `trim_prompt_cache` trims nothing**.
- `KVCache.trim(n)` works per cache: it only moves `offset` back (`cache.py:391-394`); the next
  `update_and_fetch` overwrites from there (347-369). `CacheList.trim` forwards to its members (813-816).
- Recurrent state: an `ArraysCache` is a Python list of arrays (`cache.py:598, 614-618`). The layer
  assigns new arrays, so **a snapshot is just keeping references to the two arrays**: no copy at
  snapshot time, but each retained snapshot keeps one full state alive (2.1 MB per GDN layer with the
  reported dimensions). Evaluated arrays are detached from their graph (`mlx/mlx/transforms.cpp:244-247,
  371-373`), so a reference pins only the buffer. exo copies through numpy instead
  (`exo …/engines/mlx/cache_copy.py:8-12`, `cache.py:81-91`) and snapshots only at prefill-chunk
  boundaries (`generator/generate.py:311-318`).
- Adapter design: snapshot (by reference) after every `forward` call, keep the last `max_snapshots`
  plus sparse long-lived anchors, and log the slice's hidden-state inputs (4 KB per token). `rollback(pos)`
  = restore newest snapshot at `p <= pos`, `KVCache.trim` to `p`, replay logged inputs `[p, pos)`.
  Keeping one snapshot per unconfirmed position is affordable for a handful of positions
  (about 63 MB per position across the whole model, split across slices), not for hundreds.

## 5. exo

**Sharding.** A shard is `PipelineShardMetadata` with half-open `[start_layer, end_layer)`,
`device_rank`, `world_size` (`src/exo/shared/types/worker/shards.py:15-63`). Each node lazy-loads the
model, keeps `layers[start:end]`, evaluates them one by one (`worker/engines/mlx/auto_parallel.py:53-58`),
and wraps the first and last kept layer: `PipelineFirstLayer` replaces its input with
`mx.distributed.recv_like` from rank r-1, `PipelineLastLayer` sends its output to rank r+1 and, during
decode, `all_gather`s so every rank returns logits (`sharding/pipeline.py:44-173`). Every rank runs the
whole generation loop on the same tokens; hidden states go over MLX's distributed backend (ring/TCP
or jaccl/RDMA, `utils_mlx.py:133, 156`). Caches stay local to each node for its own layers. For the
Qwen hybrids it re-points `fa_idx/ssm_idx` and patches `make_mask` (`models/qwen3/sharding.py:207-230`
region, `sharding/pipeline.py:261-313`). Note exo pins an older mlx-lm (`pyproject.toml:86`, rev
`6b572ab1`) whose import paths differ from the commit read here.
Reused here: half-open layer ranges, lazy load + per-slice eval, checking loaded names, snapshots for
non-trimmable caches. Not reused: `mx.distributed` transport and "every rank runs the loop".

**Node death, in-flight request** (all under `src/exo/`):
- Detection: link lease 10 s, probe 2 s → Suspect; Gone after a further 30 s grace; wedged after 30 s
  without reports (`rust/networking/src/membership.rs:71, 77, 128-129, 145`; "Gone 40-42 s after it
  was lost", comment near 120-128).
- The API node ends the stream with an error as soon as a node of the instance is unreachable
  (`api/serving_client.py:356-364`, message `DEVICE_UNREACHABLE`), or after 30 s of silence from the
  output node (`:346-354`, `DEVICE_NOT_RESPONDING`).
- Surviving runners: the supervisor checks every 5 s; a ring transport error stops the runner
  (`worker/runner/supervisor.py:81, 725-742`), 90 s without progress stops it as stalled (`:84, 743-750,
  763-771`); requests are failed with `DEVICE_DISCONNECTED` / `MODEL_STALLED`
  (`worker/runner/failures.py:83-93`).
- The master removes the node (`NodeTimedOut`) and deletes every instance that had a runner on it
  (`master/main.py:501-559`, reason `NodeLost`); workers end that instance's requests
  (`worker/main.py:232-242`); the deployment is placed again from scratch on reachable nodes
  (`master/main.py:477-490`). Runner start is retried up to 5 times (`shared/constants.py:116`).
- **No recovery of the request itself.** The client gets an error and is told to resend
  (`shared/request_errors.py:40-64`). The API only re-sends a request that was *refused before it
  ran* (`api/main.py:1060-1087`). KV and recurrent state live in the runner processes, which are
  recreated, so the conversation state is lost (inferred from the structure above).
- **No hedging or standby**: no such mechanism found (grep for hedg/standby/failover/replica/backup
  over `src/exo`); `PREFILL_TIMEOUT_SECONDS` / `DECODE_TIMEOUT_SECONDS` are defined but unused
  (`worker/runner/supervisor.py:78-79`).

## Disagreements with the parallel research track

- "mlx-lm produces garbage on checkpoints with MTP tensors": not at this commit (see section 1).
- "Qwen4 needs an unreleased mlx-lm branch": `models/qwen4_exp` is on main at this commit; whether
  it matches the official Qwen4-35B-A3B checkpoint was not checked.
- "Snapshot per unconfirmed position is cheap": cheap to take (references), but each one holds
  2.1 MB x (GDN layers in the slice); see section 4.
- Hidden size 2048, 256 experts, vocab 248,320, GDN 32 x 128 x 128: not checkable here (mlx-lm's
  config defaults are for a different size); the self-test prints the real values.

## Unverified assumptions, most likely to be wrong first

1. **The installed mlx-lm matches the commit read here.** Module paths (`mlx_lm.layers.attention`,
   `mlx_lm.layers.recurrent`), `utils._get_classes`, `load_model(get_model_classes=…)` and the
   `model.model.language_model` nesting are from main at `bd0c171d`; a PyPI release may differ. The
   adapter raises `MlxInternalsError` naming the missing attribute.
2. **The target checkpoint** (`mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit`) has a `model_type` the
   adapter accepts (`qwen3_5` / `qwen3_5_moe`), key names that `sanitize` maps, and loads with stock
   mlx-lm. A build that only loads with mlx-vlm would need `_load_pruned` to call mlx-vlm's loader
   and `_find_text_model` to resolve its nesting; `checkpoint.py:22-33` suggests mlx-lm already
   accepts mlx-vlm key layouts, unverified.
3. **Lazy full-tree construction is cheap** in memory and time for a 35B MoE with quantization, and
   peak memory during load stays near the slice size.
4. **Bit-identical tokens.** The chain evaluates per slice and passes hidden states through numpy;
   the stock model evaluates one graph. Same ops in the same order should give the same floats, but
   this is the thing the self-test exists to check.
5. **Hidden dtype.** The adapter assumes the stream dtype equals the RMSNorm weight dtype; used only to
   turn float32 back into bfloat16 (numpy has no bfloat16). Wrong guess = silent precision change on
   bf16 builds.
6. **Replay determinism.** Rollback by replay assumes MLX GPU kernels are run-to-run deterministic.
   Rolling back into the middle of a multi-token chunk replays a shorter chunk than the original and
   may differ in the last bits.
7. **Snapshot aliasing.** Cache arrays are assumed never mutated in place (`copy_snapshots=True` avoids
   relying on it).
8. **Per-layer masks equal the stock shared masks** (true by reading, for batch 1 without padding).
9. `KVCache.trim` followed by `update_and_fetch` across a 256-step growth boundary behaves as read.
10. Memory API names (`mx.get_active_memory` etc.) and tokenizer calls in the self-test.
11. `Engine.n_layers` is the whole model's layer count (the prototype did not say); the slice's own
    range is `layer_start` / `layer_end`.

## Running the self-test on a Mac

```bash
python3 -m venv ~/slice-venv && source ~/slice-venv/bin/activate
pip install -U mlx
pip install "git+https://github.com/ml-explore/mlx-lm@bd0c171d51c5791b9640688ae23b915cf3fdf4b5"
pip install "huggingface_hub[cli]"
huggingface-cli download mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit --local-dir ~/models/Qwen3.6-35B-A3B-OptiQ-4bit

# copy mlx_engine.py, slice_selftest.py (and optionally fake_logic_test.py) into one directory, then:
python3 slice_selftest.py --model ~/models/Qwen3.6-35B-A3B-OptiQ-4bit
# smaller / faster variants:
python3 slice_selftest.py --model ~/models/Qwen3.6-35B-A3B-OptiQ-4bit --n-new 16
python3 slice_selftest.py --model ~/models/Qwen3.6-35B-A3B-OptiQ-4bit --skip-reference   # Mac cannot hold the full model
```

The Mac needs enough memory for the whole model once (the reference run, and the chains, which load
all slices in one process). Any smaller checkpoint of the same family (`model_type` `qwen3_5`) is
a valid first target for debugging the adapter. Exit code 0 and `OVERALL: PASS` mean every check passed;
each failed check prints a `FAIL:` line with the reason, and a wrong assumption about mlx-lm
internals names the missing attribute. If the PyPI mlx-lm is used instead of the pinned commit,
expect assumption 1 to bite first.

`fake_logic_test.py` runs anywhere (`python3 fake_logic_test.py`): numpy stand-ins, tests only the
snapshot / log / trim / replay bookkeeping.
