"""MLX slice engine for two model families:

  * "hybrid": Qwen3.5 / Qwen3.6 / Qwen3-Next (gated-delta-net + attention layers)
  * "plain":  ordinary decoder-only transformers whose mlx-lm model keeps
              embed_tokens / layers / norm on `Model.model` and gives every layer a
              KVCache: Qwen2 / Qwen2.5 (model_type "qwen2") and Qwen3 ("qwen3").
              The family is detected from config.json's model_type.

Runs layers [layer_start, layer_end) of one model as an independent "slice":
hidden state in (numpy), hidden state out (numpy), with the slice's own
per-conversation state (attention KV caches + gated-delta-net recurrent state).

Revision 2 (29 Dec 2026), after reading the mlx-lm 0.32.2 wheel (the version on
the user's Mac; its layout differs from main bd0c171d) - see MLX_NOTES.md
"Bugs fixed in revision 2".  Still never executed against real MLX.

STATUS: WRITTEN FROM SOURCE, NEVER EXECUTED.  This file was written on Linux
x86 by reading mlx-lm (commit bd0c171d) and mlx (commit dc57a469).  MLX could
not be installed there, so nothing below has been run against MLX.  Run
slice_selftest.py on a Mac before trusting it.  Every place that depends on
something that could not be checked without a Mac is marked "ASSUMPTION".

What the mlx-lm source says about this family (see MLX_NOTES.md for line refs):
  * model_type "qwen3_5" (and "qwen3_5_moe", remapped to it) lives in
    mlx_lm/models/qwen3_5/.  Layer i is a gated-delta-net ("linear attention")
    layer unless (i + 1) % full_attention_interval == 0, in which case it is a
    softmax-attention layer.  With interval 4: layers 3, 7, 11, ... are
    attention; all others are recurrent.
  * attention layers use KVCache (append-only, trimmable);
    recurrent layers use ArraysCache(size=2): [0] = conv history (last
    kernel-1 inputs), [1] = recurrent matrix [B, Hv, Dv, Dk] float32.  Both
    are REPLACED on every call and ArraysCache is NOT trimmable.
  * positions: only the attention layers use positions (RoPE), and they read
    them from their own KVCache.offset.  There is no model-level position
    state.  Masks are derived per call from one cache entry of each kind, and
    with batch size 1 they are just None / "causal", so each layer can build
    its own mask from its own cache entry with identical results.

Rollback design (the part mlx-lm does not give us):
  * KV caches:   KVCache.trim(n) (drops the last n positions by moving offset).
  * recurrent:   cannot be trimmed.  We keep (a) references to the recurrent
    state arrays after each forward() call for the last `max_snapshots` calls
    ("snapshots"; no copy is made at snapshot time, but each snapshot keeps one
    full recurrent state alive), and (b) a log of the hidden-state inputs this
    slice received (small: T x hidden).  rollback(pos) restores the newest
    snapshot at or before pos and replays the logged inputs up to pos.  With
    the log, any position can be reached (worst case: replay from 0).
"""

from __future__ import annotations

import functools
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

__all__ = ["Engine", "Session", "Tokenizer", "MlxInternalsError", "RollbackUnavailable"]

# model_type values (after mlx-lm's lower-casing / remapping) this adapter was
# written against.  qwen3_next has the same layer/cache contract.
SUPPORTED_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen3_next")
# Subclasses qwen3_5.Model with packed linears; same layer contract, untested.
UNTESTED_MODEL_TYPES = ("prism_hadamard_qwen35",)
# Plain transformers read from source (mlx-lm 0.32.2 models/qwen2.py, qwen3.py and
# main models/qwen2/model.py): Model.model owns embed_tokens / layers / norm,
# lm_head is on Model unless tied, each layer is layer(h, mask, cache) with a
# KVCache, and there is no Model.make_cache (so the default all-KVCache applies).
PLAIN_MODEL_TYPES = ("qwen2", "qwen3")


def _on_engine_thread(fn):
    """Run the method on the engine's own thread.

    WHY: in current mlx every Python thread gets its OWN default GPU stream
    (mlx/stream.cpp: default_stream_storage is thread_local), and mlx-lm's own
    server takes care to create, use and destroy the model and caches on one
    thread (server.py `_generate`).  The swarmchain worker loads the engine on its
    main thread and then calls it from per-connection threads.  Whether that mix
    is safe could not be checked without a Mac, so the engine does not depend on
    it: every MLX call is marshalled to one dedicated thread.  Cost: one queue
    hand-off per call.  Set SWARM_MLX_THREAD=0 to call MLX directly instead."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        ex = getattr(self, "_exec", None)
        if ex is None or threading.current_thread() is getattr(self, "_exec_thread", None):
            return fn(self, *args, **kwargs)
        return ex.submit(fn, self, *args, **kwargs).result()
    return wrapper


class MlxInternalsError(RuntimeError):
    """An assumption this adapter makes about mlx / mlx-lm internals is false.

    The message always names the object and the attribute that was expected.
    """


class RollbackUnavailable(RuntimeError):
    """rollback() was asked for a position this session can no longer rebuild."""


def _need(obj: Any, attr: str, what: str) -> Any:
    """getattr that fails with a message naming exactly what was missing."""
    try:
        value = getattr(obj, attr)
    except AttributeError:
        raise MlxInternalsError(
            f"mlx-lm internals changed: expected attribute '{attr}' on {what} "
            f"(type {type(obj).__name__}), but it is missing."
        ) from None
    return value


class Session:
    """Per-conversation state of ONE slice.  Create with Engine.new_session()."""

    def __init__(self, caches: List[Any]):
        # One cache object per local layer, in layer order.
        self.caches: List[Any] = caches
        # Number of positions this slice has processed (next start_pos).
        self.pos: int = 0
        # pos -> per-local-layer snapshot (None for attention layers, tuple of
        # mx arrays for recurrent layers).  "State just before position pos".
        self.snapshots: "OrderedDict[int, List[Optional[tuple]]]" = OrderedDict()
        # Hidden-state inputs received, as (start_pos, mx.array [1, T, H]),
        # in order, contiguous from log_start.
        self.log: List[Tuple[int, Any]] = []
        self.log_start: int = 0
        # Snapshot positions that are kept beyond the rolling window.
        self.anchors: List[int] = []
        # Filled by Engine.rollback for diagnostics / the self-test.
        self.last_rollback: Dict[str, int] = {}


class Engine:
    """Engine(model_path, layer_start, layer_end): layers [layer_start, layer_end).

    Extra keyword arguments (not part of the required boundary, all optional):
      max_snapshots:   how many recurrent-state snapshots to keep (one is taken
                       after every forward() call).  Each costs one full copy of
                       this slice's recurrent state.  Default 4.
      anchor_interval: additionally keep a long-lived snapshot ("anchor") after
                       the first forward() call (normally the end of the prompt)
                       and whenever the position crosses a multiple of this, so
                       a deep rollback replays at most about this many
                       positions.  0 disables.  Default 256.
      max_anchors:     how many anchors to keep (oldest dropped).  Default 4.
      keep_input_log:  keep the hidden-state inputs so rollback can replay from
                       an older snapshot (or from 0).  Default True.
      copy_snapshots:  make detached copies (through numpy) instead of keeping
                       references.  Slower; only needed if the "state arrays are
                       replaced, never mutated in place" assumption is false.
    """

    def __init__(
        self,
        model_path,
        layer_start: int,
        layer_end: int,
        *,
        max_snapshots: int = 4,
        anchor_interval: int = 256,
        max_anchors: int = 4,
        keep_input_log: bool = True,
        copy_snapshots: bool = False,
    ):
        self._exec = None
        self._exec_thread = None
        # Timing breakdown, off by default.  Set to {} (or "deep" via
        # start_profile) to accumulate seconds per phase; see slice_bench.py.
        self._prof = None
        self._prof_deep = False
        if os.environ.get("SWARM_MLX_THREAD", "1") != "0":
            from concurrent.futures import ThreadPoolExecutor
            self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-engine")
            self._exec_thread = self._exec.submit(threading.current_thread).result()
        self._setup(model_path, layer_start, layer_end, max_snapshots, anchor_interval,
                    max_anchors, keep_input_log, copy_snapshots)

    @_on_engine_thread
    def _setup(self, model_path, layer_start, layer_end, max_snapshots, anchor_interval,
               max_anchors, keep_input_log, copy_snapshots):
        t_load = time.time()
        # Imported here so that importing this module (and py_compile) works on
        # machines without MLX.
        import mlx.core as mx

        self._mx = mx
        self.model_path = Path(_resolve_model_path(model_path))
        self.layer_start = int(layer_start)
        # layer_end=None means "to the last layer" (swarmchain convention, used by
        # `--layers 8:` and by reference_generate); resolved in _load_pruned.
        self.layer_end = None if layer_end is None else int(layer_end)
        self.max_snapshots = int(max_snapshots)
        self.anchor_interval = int(anchor_interval)
        self.max_anchors = int(max_anchors)
        self.keep_input_log = bool(keep_input_log)
        self.copy_snapshots = bool(copy_snapshots)

        if not (self.model_path / "config.json").exists():
            raise FileNotFoundError(
                f"{self.model_path} is not a local model directory (no config.json). "
                "Pass a local path; download with `mlx_lm.manage` or huggingface-cli first."
            )

        self._import_mlx_lm_helpers()
        model, config, lm = self._load_pruned(self.model_path)
        self._model = model
        self._lm = lm
        self._config = config

        text_cfg = config.get("text_config", config)
        self.n_layers: int = len(_need(lm, "layers", "the text model"))  # whole model
        self.hidden_size: int = int(text_cfg["hidden_size"])
        self.vocab_size: int = int(text_cfg["vocab_size"])
        self.is_first: bool = self.layer_start == 0
        self.is_last: bool = self.layer_end == self.n_layers
        # Tied <=> the model was built without an lm_head (set in _load_pruned from
        # the module tree, NOT from config.json: qwen2's ModelArgs defaults
        # tie_word_embeddings to True when the key is absent, qwen3_5's to False).
        self.tied_embeddings: bool = self._tied

        self._layers = lm.layers[self.layer_start : self.layer_end]
        if self.family == "hybrid":
            self._is_linear = [bool(_need(l, "is_linear", "a decoder layer")) for l in self._layers]
        else:
            self._is_linear = [False] * len(self._layers)
        self._any_linear = any(self._is_linear)
        # Global indices, for reporting.
        self.recurrent_layers = [
            self.layer_start + i for i, lin in enumerate(self._is_linear) if lin
        ]
        self.attention_layers = [
            self.layer_start + i for i, lin in enumerate(self._is_linear) if not lin
        ]

        # ASSUMPTION (dtype): the hidden state flowing between layers has the
        # dtype of the layers' RMSNorm weights (float16 for mlx-community 4-bit
        # conversions, bfloat16 for bf16 conversions).  It is only used to turn
        # a float32 numpy array back into bfloat16, which numpy cannot carry.
        norm = _need(self._layers[0], "input_layernorm", "a decoder layer")
        self._dtype = _need(norm, "weight", "input_layernorm").dtype

        self.load_seconds = time.time() - t_load
        try:
            from mlx.utils import tree_flatten
            self.weights_nbytes = int(sum(v.nbytes for _, v in tree_flatten(model.parameters())))
        except Exception:
            self.weights_nbytes = -1
        self._stats_last = 0.0
        self._write_stats(force=True)

    # ----------------------------------------------------------------- stats

    def memory(self) -> Dict[str, int]:
        """MLX's own counters for THIS process (bytes); -1 where unavailable."""
        mx = self._mx
        out = {}
        for key, name in (("active", "get_active_memory"), ("peak", "get_peak_memory"),
                          ("cache", "get_cache_memory")):
            fn = getattr(mx, name, None) or getattr(getattr(mx, "metal", None), name, None)
            try:
                out[key] = int(fn()) if fn else -1
            except Exception:
                out[key] = -1
        return out

    def _write_stats(self, force: bool = False) -> None:
        """If SWARM_ENGINE_STATS_DIR is set, keep <dir>/engine-<pid>.json current
        (load time, weights bytes, MLX active/peak memory).  Numbers only: never
        token ids, hidden states or text.  At most twice a second."""
        d = os.environ.get("SWARM_ENGINE_STATS_DIR")
        now = time.time()
        if not d or (not force and now - self._stats_last < 0.5):
            return
        self._stats_last = now
        try:
            rec = dict(pid=os.getpid(), layers=[self.layer_start, self.layer_end],
                       n_layers=self.n_layers, family=self.family, model_type=self.model_type,
                       load_seconds=round(self.load_seconds, 3), weights_nbytes=self.weights_nbytes,
                       hidden_dtype=str(self._dtype), tied=self.tied_embeddings,
                       mlx_thread=self._exec is not None, memory=self.memory(), time=now)
            tmp = os.path.join(d, "engine-%d.json.tmp" % os.getpid())
            with open(tmp, "w") as f:
                json.dump(rec, f)
            os.replace(tmp, os.path.join(d, "engine-%d.json" % os.getpid()))
        except Exception:
            pass

    # ------------------------------------------------------------------ load

    def _import_mlx_lm_helpers(self) -> None:
        try:
            from mlx_lm.models.cache import ArraysCache, KVCache
        except ImportError as e:  # pragma: no cover - needs a Mac
            raise MlxInternalsError(
                f"cannot import KVCache / ArraysCache from mlx_lm.models.cache: {e}"
            ) from e
        # Mask helpers moved between mlx-lm versions; try the current location
        # (mlx_lm/layers/*) first, then the older one (mlx_lm/models/base.py and
        # mlx_lm/models/ssm.py or gated_delta.py are NOT tried: unknown layouts
        # should fail loudly rather than guess).
        try:
            from mlx_lm.layers.attention import create_attention_mask
            from mlx_lm.layers.recurrent import create_ssm_mask
        except ImportError:
            try:
                from mlx_lm.models.base import create_attention_mask, create_ssm_mask
            except ImportError as e:  # pragma: no cover
                raise MlxInternalsError(
                    "cannot import create_attention_mask / create_ssm_mask from "
                    "mlx_lm.layers.{attention,recurrent} or mlx_lm.models.base: "
                    f"{e}"
                ) from e
        self._KVCache = KVCache
        self._ArraysCache = ArraysCache
        self._create_attention_mask = create_attention_mask
        self._create_ssm_mask = create_ssm_mask
        for cls, attr in (
            (KVCache, "trim"),
            (KVCache, "update_and_fetch"),
            (KVCache, "make_mask"),
            (ArraysCache, "make_mask"),
            (ArraysCache, "advance"),
            (ArraysCache, "__getitem__"),
            (ArraysCache, "__setitem__"),
        ):
            if not hasattr(cls, attr):
                raise MlxInternalsError(
                    f"mlx-lm internals changed: {cls.__name__} has no attribute '{attr}'."
                )

    def _load_pruned(self, model_path: Path):
        """Build the model lazily, drop everything outside the slice, then
        materialise only what is left.

        CERTAIN FROM SOURCE:
          * mx.load() of a .safetensors file only parses the header; every
            tensor is an unevaluated array with a `Load` primitive that reads
            its bytes when evaluated (mlx/io/safetensors.cpp:205-212,
            mlx/backend/common/load.cpp:30-55).  It is lazy, NOT memory-mapped:
            evaluated weights are ordinary allocations.
          * mlx_lm.utils.load_model(lazy=True) never calls mx.eval on the
            parameters (utils.py:572-573), and mlx-lm itself loads pipeline
            stages this way (utils.py:727, 795-802).
          * strict=False lets load_weights accept missing files/tensors, but
            then silently leaves random initialisation in place, so we record
            which names the checkpoint supplied and check our slice against
            them (same idea as exo's load_model_checked).
        MUST BE VERIFIED ON A MAC:
          * that constructing the full 40-layer module tree with lazy random
            init + nn.quantize() stays cheap in time and memory (expected: it
            only builds graph nodes; mlx-lm's sharded_load relies on it);
          * the actual resident/Metal memory after eval (slice_selftest.py
            reports it).
        """
        mx = self._mx
        try:
            from mlx.utils import tree_flatten
            from mlx_lm import utils as lm_utils
        except ImportError as e:  # pragma: no cover
            raise MlxInternalsError(f"cannot import mlx_lm.utils / mlx.utils: {e}") from e

        load_model = _need(lm_utils, "load_model", "mlx_lm.utils")
        get_classes = _need(lm_utils, "_get_classes", "mlx_lm.utils")

        with open(model_path / "config.json") as f:
            raw_type = str(json.load(f).get("model_type", "")).lower().replace("-", "_")
        if raw_type == "qwen4_exp":
            raise NotImplementedError(
                "model_type qwen4_exp is not supported by this adapter: its layers take "
                "the token ids (PLE / n-gram layers), the stream between layers is "
                "hc_count x hidden wide, attention layers hold a CacheList of two KV "
                "caches, and there is no final norm (a hyper-connection mixer instead). "
                "See MLX_NOTES.md."
            )
        self.model_type = raw_type
        if raw_type in SUPPORTED_MODEL_TYPES + UNTESTED_MODEL_TYPES:
            self.family = "hybrid"
        elif raw_type in PLAIN_MODEL_TYPES:
            self.family = "plain"
        elif os.environ.get("SWARM_MLX_ALLOW_UNKNOWN") == "1":
            self.family = "plain"  # checked structurally below
            print(f"[mlx_engine] WARNING: model_type '{raw_type}' is not one this adapter was "
                  "written against; treating it as a plain transformer.", file=sys.stderr)
        else:
            raise NotImplementedError(
                f"model_type '{raw_type}' is neither a hybrid type {SUPPORTED_MODEL_TYPES} nor a "
                f"plain transformer type {PLAIN_MODEL_TYPES} this adapter was written against. "
                "Set SWARM_MLX_ALLOW_UNKNOWN=1 to try it as a plain transformer (works only if "
                "Model.model has embed_tokens/layers/norm and every layer takes (h, mask, cache) "
                "with a KVCache)."
            )

        provided: set = set()

        def recording_classes(config):
            base, args_cls = get_classes(config)

            class _Recording(base):  # type: ignore[misc, valid-type]
                def load_weights(self, file_or_weights, strict=True):
                    if isinstance(file_or_weights, list):
                        provided.update(k for k, _ in file_or_weights)
                    return super().load_weights(file_or_weights, strict=strict)

            _Recording.__name__ = base.__name__
            return _Recording, args_cls

        model, config = load_model(
            model_path, lazy=True, strict=False, get_model_classes=recording_classes
        )
        if not provided:
            raise MlxInternalsError(
                "mlx_lm.utils.load_model did not call Model.load_weights with a list of "
                "(name, array) pairs; cannot verify that the slice's weights were loaded."
            )

        lm = self._find_text_model(model)
        layers = lm.layers
        if not isinstance(layers, list):
            raise MlxInternalsError(
                f"expected the text model's 'layers' to be a list, got {type(layers).__name__}"
            )
        n = len(layers)
        if self.layer_end is None:
            self.layer_end = n
        a, b = self.layer_start, self.layer_end
        if not (0 <= a < b <= n):
            raise ValueError(f"layer range [{a}, {b}) is invalid for a {n}-layer model")
        if self.family == "plain":
            # A plain model must not bring its own cache layout or layer kinds.
            if any(hasattr(l, "is_linear") for l in layers):
                raise MlxInternalsError(
                    f"model_type '{raw_type}' was taken for a plain transformer but its layers "
                    "have 'is_linear' (hybrid layer contract)."
                )
            if hasattr(type(model), "make_cache"):
                raise NotImplementedError(
                    f"model_type '{raw_type}' defines Model.make_cache (non-default caches); "
                    "this adapter only gives plain transformers one KVCache per layer."
                )

        # lm_head lives on Model (mlx-lm main, and all plain models) or on
        # Model.language_model (qwen3_5 / qwen3_5_moe in mlx-lm 0.32.2).  No
        # lm_head anywhere means the model was built with tied embeddings.
        head_owner = self._find_head_owner(model)
        self._head_owner = head_owner
        tied = head_owner is None
        self._tied = tied
        text_cfg = config.get("text_config", config)
        cfg_tied = text_cfg.get("tie_word_embeddings")
        # The module tree is the truth; a disagreeing config is only reported
        # (describe()["tie_note"]) because which config level mlx-lm read differs
        # between model classes.
        self._tie_note = None
        if cfg_tied is not None and bool(cfg_tied) != tied:
            self._tie_note = (
                f"config.json says tie_word_embeddings={cfg_tied} but the model object "
                f"{'has no' if tied else 'has an'} 'lm_head'; following the model object."
            )
            print("[mlx_engine] WARNING: " + self._tie_note, file=sys.stderr)
        is_first, is_last = a == 0, b == n

        # Drop everything this slice does not own.  The unevaluated arrays of
        # the dropped modules are released without ever being read from disk.
        # Layers are replaced by None in place (keeps numbering; this is what
        # mlx-lm's PipelineMixin.pipeline does, layers/distributed.py:52-54).
        for i in range(n):
            if not (a <= i < b):
                layers[i] = None
        if not (is_first or (is_last and tied)):
            # nn.Module.__setattr__ with a non-array/non-module value removes
            # the key from the parameter tree (mlx nn/layers/base.py:105-115).
            lm.embed_tokens = None
        if not is_last:
            lm.norm = None
            if head_owner is not None:
                head_owner.lm_head = None

        required = {k for k, _ in tree_flatten(model.parameters())}
        missing = sorted(required - provided)
        if missing:
            raise FileNotFoundError(
                f"The checkpoint files in {model_path} do not provide {len(missing)} "
                f"parameters needed by layers [{a}, {b}) (e.g. {', '.join(missing[:6])}). "
                "Either weight shards are missing from disk or this mlx-lm version does "
                "not match the checkpoint."
            )
        for k in required:
            if ".layers." in k:
                idx = int(k.split(".layers.")[1].split(".")[0])
                if not (a <= idx < b):
                    raise MlxInternalsError(
                        f"parameter '{k}' of a layer outside [{a}, {b}) survived pruning."
                    )

        model.eval()
        mx.eval(model.parameters())  # reads ONLY this slice's tensors from disk
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return model, config, lm

    @staticmethod
    def _find_head_owner(model):
        """The module that owns `lm_head`, or None (tied embeddings).
        mlx-lm 0.32.2 qwen3_5:  model.language_model.lm_head  (qwen3_5.py TextModel)
        mlx-lm main qwen3_5, and qwen2/qwen3 in both:  model.lm_head"""
        for owner in (model, getattr(model, "language_model", None)):
            if owner is not None and hasattr(owner, "keys") and "lm_head" in owner:
                return owner
        return None

    @staticmethod
    def _find_text_model(model):
        """The module that owns embed_tokens / layers / norm.

        qwen3_5 (main):     model.model.language_model   (qwen3_5/model.py:101-106)
        qwen3_5 (0.32.2):   model.language_model.model   (models/qwen3_5.py; there
                            `model.model` is a property returning the same object)
        qwen3_next, qwen2, qwen3:  model.model
        """
        candidates = []
        inner = getattr(model, "model", None)
        if inner is not None:
            candidates.append(("model.model.language_model", getattr(inner, "language_model", None)))
        lm_old = getattr(model, "language_model", None)
        if lm_old is not None:
            candidates.append(("model.language_model.model", getattr(lm_old, "model", None)))
        candidates.append(("model.model", inner))
        for _name, cand in candidates:
            if cand is None:
                continue
            # `in` checks the Module's own dict, so a `layers` property that
            # forwards to a child (Qwen3_5Model.layers) does not match.
            if all(k in cand for k in ("embed_tokens", "layers", "norm")):
                return cand
        raise MlxInternalsError(
            "could not find the text model: none of model.model.language_model, "
            "model.language_model.model, model.model has all of the attributes "
            "'embed_tokens', 'layers', 'norm'."
        )

    # --------------------------------------------------------------- helpers

    def _to_np(self, x) -> np.ndarray:
        """mx [T, ...] -> numpy.  float16/float32 are kept bit-exact; bfloat16
        (which numpy cannot represent) is widened to float32, which is lossless."""
        mx = self._mx
        if x.dtype not in (mx.float16, mx.float32):
            x = x.astype(mx.float32)
        return np.array(x)

    def _from_np(self, hidden) -> Any:
        """numpy [T, H] -> mx [1, T, H] in the dtype the layers expect."""
        mx = self._mx
        arr = np.ascontiguousarray(hidden)
        if arr.ndim != 2 or arr.shape[1] != self.hidden_size:
            raise ValueError(
                f"hidden must have shape [T, {self.hidden_size}], got {tuple(arr.shape)}"
            )
        if arr.dtype not in (np.float16, np.float32):
            arr = arr.astype(np.float32)
        h = mx.array(arr)
        # Undo the bfloat16 -> float32 widening done by the previous slice.
        # float16 and genuine float32 streams pass through untouched.
        if self._dtype == mx.bfloat16 and h.dtype == mx.float32:
            h = h.astype(mx.bfloat16)
        return h[None]

    def _cache_arrays(self, session: Session) -> List[Any]:
        out = []
        for c, lin in zip(session.caches, self._is_linear):
            if lin:
                out.extend(a for a in c.cache if a is not None)
            else:
                if c.keys is not None:
                    out.extend((c.keys, c.values))
        return out

    def _detached(self, a):
        mx = self._mx
        if a.dtype == mx.bfloat16:
            return mx.array(np.array(a.astype(mx.float32))).astype(mx.bfloat16)
        return mx.array(np.array(a))

    def _take_snapshot(self, session: Session, prev_pos: int = -1) -> None:
        """Remember the recurrent state as of session.pos.

        ASSUMPTION (aliasing): the arrays held in ArraysCache.cache are replaced
        by new arrays on every layer call and never mutated in place
        (qwen3_5/layers.py:100-102 and :131 assign new arrays; the Metal kernel
        writes a separate state_out).  Under that assumption keeping references
        is a correct snapshot and costs nothing at snapshot time.  The arrays
        were evaluated in _run, and mlx detaches evaluated arrays from their
        graph (mlx/transforms.cpp:244-247, 371-373), so a reference pins only
        the buffer.  Set copy_snapshots=True to not rely on this.
        """
        if self.max_snapshots <= 0 or not getattr(self, "_any_linear", True):
            return  # attention-only slice: KVCache.trim alone restores any position
        snap: List[Optional[tuple]] = []
        for c, lin in zip(session.caches, self._is_linear):
            if not lin:
                snap.append(None)
                continue
            entries = tuple(c.cache)
            if self.copy_snapshots:
                entries = tuple(None if a is None else self._detached(a) for a in entries)
            snap.append(entries)
        pos = session.pos
        session.snapshots.pop(pos, None)
        session.snapshots[pos] = snap
        # Anchor: after the first call, and when crossing an interval boundary.
        if self.anchor_interval > 0 and self.max_anchors > 0 and pos not in session.anchors:
            if prev_pos == 0 or (
                prev_pos > 0 and pos // self.anchor_interval > prev_pos // self.anchor_interval
            ):
                session.anchors.append(pos)
                while len(session.anchors) > self.max_anchors:
                    session.anchors.pop(0)
        # Evict the oldest non-anchor snapshots beyond the rolling window, and
        # snapshots whose anchor status was dropped.
        rolling = [q for q in session.snapshots if q not in session.anchors]
        for q in rolling[: max(0, len(rolling) - self.max_snapshots)]:
            del session.snapshots[q]

    def _new_caches(self) -> List[Any]:
        # Same construction as qwen3_5 Model.make_cache (qwen3_5/model.py:307-308).
        return [
            self._ArraysCache(size=2) if lin else self._KVCache()
            for lin in self._is_linear
        ]

    def _run(self, session: Session, h):
        """Run this slice's layers on h [1, T, H]; updates the caches."""
        mx = self._mx
        prof = self._prof
        if prof is not None and self._prof_deep:
            # Deep profile: force each layer to finish before the next starts,
            # so time can be attributed to recurrent and attention layers.
            for layer, c, lin in zip(self._layers, session.caches, self._is_linear):
                t0 = time.perf_counter()
                mask = self._create_ssm_mask(h, c) if lin else self._create_attention_mask(h, c)
                h = layer(h, mask=mask, cache=c)
                mx.eval(h)
                key = "layer_recurrent" if lin else "layer_attention"
                prof[key] = prof.get(key, 0.0) + time.perf_counter() - t0
            t0 = time.perf_counter()
            mx.eval(h, *self._cache_arrays(session))
            prof["eval_state"] = prof.get("eval_state", 0.0) + time.perf_counter() - t0
            return h
        t_build = time.perf_counter()
        for layer, c, lin in zip(self._layers, session.caches, self._is_linear):
            # The stock model builds ONE attention mask from the first attention
            # layer's cache and ONE ssm mask from the first recurrent layer's
            # cache (qwen3_5/model.py:54-59) and shares them.  Building them per
            # layer from that layer's own cache gives the same value: every
            # KVCache has the same offset when its layer runs, and for B=1
            # without padding the results are None / "causal" / None.
            if lin:
                mask = self._create_ssm_mask(h, c)
            else:
                mask = self._create_attention_mask(h, c)
            h = layer(h, mask=mask, cache=c)
        # Materialise the output and the new state now, so the state arrays are
        # concrete (detached) before we snapshot them and before the caller
        # ships the hidden state to another process.
        if prof is not None:
            t_eval = time.perf_counter()
            prof["build_graph"] = prof.get("build_graph", 0.0) + t_eval - t_build
        mx.eval(h, *self._cache_arrays(session))
        if prof is not None:
            prof["eval"] = prof.get("eval", 0.0) + time.perf_counter() - t_eval
        return h

    def start_profile(self, deep: bool = False) -> None:
        self._prof, self._prof_deep = {}, bool(deep)

    def take_profile(self) -> dict:
        """Seconds per phase since start_profile(), and the number of forward calls."""
        out, self._prof = dict(self._prof or {}), ({} if self._prof is not None else None)
        return out

    # ------------------------------------------------------- Engine boundary

    @_on_engine_thread
    def new_session(self) -> Session:
        session = Session(self._new_caches())
        return session

    @_on_engine_thread
    def embed(self, token_ids) -> np.ndarray:
        """list[int] -> float array [T, hidden].  First slice only."""
        if not self.is_first:
            raise RuntimeError(
                f"embed() is only available on the slice that starts at layer 0 "
                f"(this one is [{self.layer_start}, {self.layer_end}))."
            )
        mx = self._mx
        ids = mx.array([int(t) for t in token_ids])[None]
        h = self._lm.embed_tokens(ids)
        mx.eval(h)
        return self._to_np(h[0])

    @_on_engine_thread
    def forward(self, session: Session, hidden, start_pos: int) -> np.ndarray:
        """Run this slice on T new positions starting at start_pos.

        `hidden` is the [T, hidden] output of the previous slice (or of embed()).
        Returns the [T, hidden] state BEFORE layer `layer_end` (no final norm).
        NOTE: if this raises part-way, the session is left inconsistent; roll it
        back (or discard it) before using it again.
        """
        if int(start_pos) != session.pos:
            raise ValueError(
                f"forward() called with start_pos={start_pos} but this session is at "
                f"position {session.pos}; call rollback(session, {start_pos}) first if "
                "you mean to rewind."
            )
        prof = self._prof
        t0 = time.perf_counter()
        h_in = self._from_np(hidden)
        t = h_in.shape[1]
        if t == 0:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        if prof is not None:
            self._mx.eval(h_in)
        t1 = time.perf_counter()
        out = self._run(session, h_in)
        t2 = time.perf_counter()
        if self.keep_input_log and getattr(self, "_any_linear", True):
            session.log.append((session.pos, h_in))
        else:
            session.log_start = session.pos + t
        prev = session.pos
        session.pos += t
        self._take_snapshot(session, prev)
        if hasattr(self, "_stats_last"):
            self._write_stats()
        t3 = time.perf_counter()
        res = self._to_np(out[0])
        if prof is not None:
            t4 = time.perf_counter()
            for key, dt in (("from_numpy", t1 - t0), ("run", t2 - t1), ("log_snapshot", t3 - t2),
                            ("to_numpy", t4 - t3)):
                prof[key] = prof.get(key, 0.0) + dt
            prof["calls"] = prof.get("calls", 0) + 1
        return res

    @_on_engine_thread
    def forward_tokens(self, session: Session, token_ids, start_pos: int) -> np.ndarray:
        """OPTIONAL boundary method (swarmchain's worker uses it when present): exactly
        forward(session, embed(token_ids), start_pos), as ONE trip to the engine thread
        instead of two.  Same calls, same conversions, so the same bits.
        UNTESTED ON REAL MLX (only against engines/fake_mlx)."""
        return self.forward(session, self.embed(token_ids), start_pos)

    @_on_engine_thread
    def unembed(self, hidden) -> np.ndarray:
        """[T, hidden] -> logits [T, vocab] (float32).  Last slice only.
        Applies the final RMSNorm, then lm_head (or the tied embedding)."""
        if not self.is_last:
            raise RuntimeError(
                f"unembed() is only available on the slice that ends at layer "
                f"{self.n_layers} (this one is [{self.layer_start}, {self.layer_end}))."
            )
        mx = self._mx
        h = self._from_np(hidden)
        h = self._lm.norm(h)
        if self.tied_embeddings:
            logits = self._lm.embed_tokens.as_linear(h)
        else:
            logits = self._head_owner.lm_head(h)
        mx.eval(logits)
        return self._to_np(logits[0]).astype(np.float32, copy=False)

    @_on_engine_thread
    def rollback(self, session: Session, pos: int) -> None:
        """Restore the session to the state just before position `pos`
        (i.e. as if only positions [0, pos) had been processed).

        Path: newest recurrent snapshot at p <= pos (position 0 always exists:
        empty state) -> KV caches trimmed to p -> logged inputs [p, pos)
        replayed in their original chunks.  If p == pos nothing is replayed.

        Replay re-runs the same ops on the same inputs in the same chunking, so
        it is expected to reproduce the state bit-for-bit (ASSUMPTION: MLX GPU
        kernels are run-to-run deterministic; slice_selftest.py checks that the
        regenerated tokens match).  Rolling back INTO a multi-token chunk (e.g.
        the middle of the prompt) replays a shorter chunk than the original
        call, which is a valid state but may differ in the last float bits.
        """
        pos = int(pos)
        if pos < 0 or pos > session.pos:
            raise ValueError(f"cannot roll back to {pos}: session is at {session.pos}")
        if pos == session.pos:
            session.last_rollback = {"restored_from": pos, "replayed": 0}
            return

        if not getattr(self, "_any_linear", True):
            # Attention-only slice (every plain-transformer slice): the state at
            # `pos` is the KV cache cut to `pos`.  No snapshot, no replay, exact.
            for c in session.caches:
                n = c.offset - pos
                trimmed = c.trim(n) if n > 0 else 0
                if n < 0 or trimmed != n or c.offset != pos:
                    raise MlxInternalsError(
                        f"KVCache.trim({n}) trimmed {trimmed} and left offset {c.offset}; "
                        f"expected offset {pos}."
                    )
            session.log = []
            session.log_start = pos
            session.pos = pos
            session.last_rollback = {"restored_from": pos, "replayed": 0}
            return

        candidates = [q for q in session.snapshots if q <= pos]
        p = max(candidates) if candidates else 0
        if p < pos and session.log_start > p:
            raise RollbackUnavailable(
                f"cannot rebuild position {pos}: the newest usable recurrent snapshot is "
                f"at {p} (have {sorted(session.snapshots)}) but the input log only starts "
                f"at {session.log_start}. Increase max_snapshots or use keep_input_log=True."
            )

        # 1. Restore caches to position p.
        if p == 0:
            session.caches = self._new_caches()
        else:
            snap = session.snapshots[p]
            for c, lin, s in zip(session.caches, self._is_linear, snap):
                if lin:
                    # Shallow list copy: entries are immutable-by-convention.
                    c.cache = list(s)
                else:
                    n = c.offset - p
                    if n < 0:
                        raise MlxInternalsError(
                            f"KVCache.offset ({c.offset}) is behind snapshot position {p}"
                        )
                    trimmed = c.trim(n)
                    if trimmed != n or c.offset != p:
                        raise MlxInternalsError(
                            f"KVCache.trim({n}) trimmed {trimmed} and left offset "
                            f"{c.offset}; expected offset {p}."
                        )

        # 2. Cut the bookkeeping back to pos, keeping the inputs for the replay.
        replay: List[Any] = []
        kept_log: List[Tuple[int, Any]] = []
        for start, chunk in session.log:
            if start >= pos:
                continue
            end = min(start + chunk.shape[1], pos)
            chunk = chunk[:, : end - start]
            kept_log.append((start, chunk))
            lo = max(start, p)
            if lo < end:  # part of this chunk lies in [p, pos)
                replay.append(chunk[:, lo - start :])
        session.log = kept_log
        for q in [q for q in session.snapshots if q > pos]:
            del session.snapshots[q]
        session.anchors = [q for q in session.anchors if q <= pos]
        session.pos = p

        # 3. Replay [p, pos).
        replayed = 0
        for chunk in replay:
            self._run(session, chunk)
            prev = session.pos
            session.pos += chunk.shape[1]
            replayed += chunk.shape[1]
            self._take_snapshot(session, prev)
        if session.pos != pos:
            raise RollbackUnavailable(
                f"replay ended at position {session.pos}, wanted {pos} "
                "(input log does not cover the gap)."
            )
        session.last_rollback = {"restored_from": p, "replayed": replayed}

    @_on_engine_thread
    def state_nbytes(self, session: Session) -> int:
        """Bytes of per-conversation state held for this session: live KV
        buffers (as allocated, including KVCache's 256-step padding), live
        recurrent state, extra snapshots, and the input log."""
        return int(self.state_breakdown(session)["total"])

    # ---------------------------------------------------------- diagnostics

    @_on_engine_thread
    def state_breakdown(self, session: Session) -> Dict[str, int]:
        """Not part of the required boundary.  Bytes by kind; arrays shared
        between the live state and a snapshot are counted once (as live)."""
        seen: set = set()

        def nb(a) -> int:
            if a is None or id(a) in seen:
                return 0
            seen.add(id(a))
            return int(a.nbytes)

        kv_alloc = kv_used = recurrent = 0
        for c, lin in zip(session.caches, self._is_linear):
            if lin:
                recurrent += sum(nb(a) for a in c.cache)
            elif c.keys is not None:
                b = nb(c.keys) + nb(c.values)
                kv_alloc += b
                cap = c.keys.shape[2]
                kv_used += b * c.offset // cap if cap else 0
        snaps = 0
        for snap in session.snapshots.values():
            for entries in snap:
                if entries is not None:
                    snaps += sum(nb(a) for a in entries)
        log = sum(nb(chunk) for _, chunk in session.log)
        return {
            "kv_allocated": kv_alloc,
            "kv_used": kv_used,
            "recurrent_live": recurrent,
            "recurrent_snapshots_extra": snaps,
            "input_log": log,
            "total": kv_alloc + recurrent + snaps + log,
        }

    @_on_engine_thread
    def describe(self) -> Dict[str, Any]:
        return {
            "layers": [self.layer_start, self.layer_end],
            "n_layers_model": self.n_layers,
            "attention_layers": self.attention_layers,
            "recurrent_layers": self.recurrent_layers,
            "has_embedding": self._lm.embed_tokens is not None,
            "has_head": self.is_last,
            "hidden_dtype": str(self._dtype),
            "family": getattr(self, "family", "?"),
            "model_type": getattr(self, "model_type", "?"),
            "tied_embeddings": getattr(self, "tied_embeddings", None),
            "tie_note": getattr(self, "_tie_note", None),
            "lm_head_on": None if getattr(self, "_head_owner", None) is None
            else type(self._head_owner).__name__,
            "text_model": type(self._lm).__name__,
            "load_seconds": getattr(self, "load_seconds", None),
            "weights_nbytes": getattr(self, "weights_nbytes", None),
            "mlx_thread": getattr(self, "_exec", None) is not None,
        }


def _resolve_model_path(model_path) -> str:
    """A local folder as is; otherwise let swarmchain.text look in <bundle>/models and
    the Hugging Face cache (no network).  Falls back to the path unchanged."""
    p = str(model_path)
    if os.path.isfile(os.path.join(p, "config.json")):
        return p
    try:
        from swarmchain.text import resolve_model_dir
    except ImportError:
        return p
    try:
        return resolve_model_dir(p)
    except FileNotFoundError:
        return p


class Tokenizer:
    """Optional plug-point class used by `python -m swarmchain run --prompt ...`:
    encode(str) -> ids of the model's chat-templated prompt, decode(ids) -> str.
    Needs swarmchain.text (so it is only usable from the prototype, not the kit)."""

    def __init__(self, model_path):
        from swarmchain.text import ChatTokenizer
        self._t = ChatTokenizer(_resolve_model_path(model_path))

    def encode(self, text):
        return self._t.chat_ids(text)

    def decode(self, ids):
        return self._t.decode(ids, skip_special=False)
