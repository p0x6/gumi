"""Fake with the module layout of qwen3_5: 0.32.2 by default, main with FAKE_MLX_LAYOUT=main.

0.32.2 (models/qwen3_5.py):   Model.language_model = TextModel (owns lm_head)
                              TextModel.model = Qwen3_5TextModel (embed_tokens, layers, norm)
                              Model.model is a PROPERTY -> language_model.model
main (models/qwen3_5/model.py): Model.model = Qwen3_5Model, .language_model = Qwen3_5TextModel
                              lm_head on Model
"""
import os
from dataclasses import dataclass

import mlx.nn as nn
from ._toy import Block
from .cache import ArraysCache, KVCache

MAIN = os.environ.get("FAKE_MLX_LAYOUT") == "main"
if MAIN:
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
else:
    from .base import create_attention_mask, create_ssm_mask


@dataclass
class ModelArgs:
    model_type: str
    text_config: dict

    @classmethod
    def from_dict(cls, params):
        if "text_config" not in params:
            return cls(model_type=params["model_type"], text_config=params)
        return cls(model_type=params["model_type"], text_config=params["text_config"])


class Qwen3_5TextModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, n = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.interval = cfg.get("full_attention_interval", 4)
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], d)
        self.layers = [Block(d, linear=(i + 1) % self.interval != 0) for i in range(n)]
        self.norm = nn.RMSNorm(d)
        self.ssm_idx, self.fa_idx = 0, self.interval - 1

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        fa_mask = create_attention_mask(h, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=c)
        return self.norm(h)


def _make_cache(layers):
    return [ArraysCache(size=2) if l.is_linear else KVCache() for l in layers]


if not MAIN:
    class TextModel(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.model = Qwen3_5TextModel(cfg)
            if not cfg.get("tie_word_embeddings", False):
                self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

        def __call__(self, inputs, cache=None, input_embeddings=None):
            out = self.model(inputs, cache, input_embeddings=input_embeddings)
            if self.cfg.get("tie_word_embeddings", False):
                return self.model.embed_tokens.as_linear(out)
            return self.lm_head(out)

    class Model(nn.Module):
        def __init__(self, args):
            super().__init__()
            self.args = args
            self.model_type = args.model_type
            self.language_model = TextModel(args.text_config)

        def __call__(self, inputs, cache=None, input_embeddings=None):
            return self.language_model(inputs, cache=cache, input_embeddings=input_embeddings)

        @property
        def model(self):
            return self.language_model.model

        def sanitize(self, weights):
            return {k: v for k, v in weights.items() if "mtp." not in k}

        @property
        def layers(self):
            return self.language_model.model.layers

        def make_cache(self):
            return _make_cache(self.layers)
else:
    class Qwen3_5Model(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.language_model = Qwen3_5TextModel(cfg)

        def __call__(self, inputs, cache=None, input_embeddings=None):
            return self.language_model(inputs, cache, input_embeddings=input_embeddings)

        @property
        def layers(self):
            return self.language_model.layers

    class Model(nn.Module):
        def __init__(self, args):
            super().__init__()
            self.args = args
            self.model_type = args.model_type
            cfg = args.text_config
            self.model = Qwen3_5Model(cfg)
            self._tied = cfg.get("tie_word_embeddings", False)
            if not self._tied:
                self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

        def __call__(self, inputs, cache=None, input_embeddings=None):
            out = self.model(inputs, cache, input_embeddings=input_embeddings)
            if self._tied:
                return self.model.language_model.embed_tokens.as_linear(out)
            return self.lm_head(out)

        def sanitize(self, weights):
            return {k: v for k, v in weights.items() if "mtp." not in k}

        @property
        def layers(self):
            return self.model.layers

        def make_cache(self):
            return _make_cache(self.layers)
