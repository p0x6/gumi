"""numpy stand-in for mlx_lm.utils (TEST ONLY): same signatures as 0.32.2 for what is used."""
import importlib
import json
import zlib
from pathlib import Path

import numpy as np
from mlx.utils import tree_flatten


def _get_classes(config: dict):
    model_type = config["model_type"]
    try:
        arch = importlib.import_module(f"mlx_lm.models.{model_type}")
    except ImportError as e:
        raise ValueError(f"Model type {model_type} not supported.") from e
    return arch.Model, arch.ModelArgs


def load_config(model_path):
    with open(Path(model_path) / "config.json") as f:
        return json.load(f)


def _checkpoint(model, config):
    """Stands in for mx.load(model*.safetensors): one array per parameter name, a pure
    function of (fake_seed, name).  Also an 'mtp.' tensor and, for tied models, an
    lm_head.weight, which sanitize() must drop."""
    seed = int(config.get("fake_seed", 0))
    dt = np.dtype(config.get("fake_dtype", "float32"))
    text = config.get("text_config", config)
    d = text["hidden_size"]
    out = {}
    for name, cur in tree_flatten(model.parameters()):
        r = np.random.default_rng([seed, zlib.crc32(name.encode())])
        if name.endswith("layernorm.weight") or name.endswith("norm.weight"):
            w = 1.0 + 0.1 * r.standard_normal(cur.shape)
        elif "embed_tokens" in name or "lm_head" in name:
            w = r.standard_normal(cur.shape)
        else:
            w = r.standard_normal(cur.shape) * (1.2 / np.sqrt(d))
        out[name] = w.astype(dt)
    if "text_config" in config:
        out["mtp.fake.weight"] = np.zeros((1,), dt)
    out.setdefault("lm_head.weight", np.zeros((1,), dt))
    return out


def load_model(model_path, lazy=False, strict=True, model_config=None, get_model_classes=_get_classes,
               trust_remote_code=False):
    config = load_config(model_path)
    if model_config is not None:
        config.update(model_config)
    model_class, model_args_class = get_model_classes(config=config)
    model = model_class(model_args_class.from_dict(config))
    weights = _checkpoint(model, config)
    absent = Path(model_path) / "fake_missing.json"      # layers whose weight files are "not on disk"
    if absent.is_file():
        gone = tuple(".layers.%d." % i for i in json.loads(absent.read_text()))
        weights = {k: v for k, v in weights.items() if not any(g in k for g in gone)}
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    if not any(k == "lm_head.weight" and v.size > 1 for k, v in weights.items()):
        weights.pop("lm_head.weight", None)
    model.eval()
    model.load_weights(list(weights.items()), strict=strict)
    return model, config


class _FakeTokenizerWrapper:
    def __init__(self, config):
        e = config.get("eos_token_id")
        self.eos_token_ids = set(e if isinstance(e, list) else [e]) - {None}


def load(path_or_hf_repo, tokenizer_config=None, model_config=None, adapter_path=None, lazy=False,
         return_config=False, revision=None, trust_remote_code=False):
    model, config = load_model(Path(path_or_hf_repo), lazy, model_config=model_config)
    tok = _FakeTokenizerWrapper(config)
    return (model, tok, config) if return_config else (model, tok)


class _HFWrapper:
    """Like mlx_lm's TokenizerWrapper for what chat.py --diagnose touches: the real
    transformers tokenizer underneath, plus eos_token_ids."""

    def __init__(self, hf):
        self._tokenizer = hf
        self.eos_token_ids = {hf.eos_token_id} - {None}

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


def load_tokenizer(model_path, tokenizer_config_extra=None, eos_token_ids=None):
    from transformers import AutoTokenizer
    return _HFWrapper(AutoTokenizer.from_pretrained(str(model_path)))
