"""Shared by the tests that switch pipelined speculation on: how a run is configured from a
seed, the samplers, and the single-process references the chain's tokens are compared with."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from swarmchain import wire                                             # noqa: E402
from swarmchain.coordinator import Coordinator                          # noqa: E402
from swarmchain.draft import OracleDraft, NGramDraft, FirstOf           # noqa: E402
from swarmchain.engine import StandInEngine, reference_generate         # noqa: E402
from swarmchain.text import (pick_token, pick_token_top_k, top_k_of,    # noqa: E402
                             make_sampling_coordinator)

TOPK = 8


def topk_coordinator(temperature, top_p, seed, k=TOPK):
    """Samples from the last slice's k most likely tokens.  Written the way node/swarmnode/chain.py
    does it, including taking the position from len(self.tokens): that stays right with
    speculation because the last slice only ever runs released positions."""
    class TopK(Coordinator):
        def _want(self, s):
            return "topk:%d" % k if s.idx == len(self.slices) - 1 else super()._want(s)

        def _accept(self, s, rep, h, payload):
            want = h.get("want")
            if s.idx == len(self.slices) - 1 and isinstance(want, str) and want.startswith("topk:"):
                a = wire.unpack(h, payload)
                tok = pick_token_top_k(a[0].astype(np.int64), a[1], temperature, top_p, seed, len(self.tokens))
                meta, payload = wire.pack(np.asarray([tok], dtype=np.int64))
                h = dict(h, want="argmax", **meta)
            return super()._accept(s, rep, h, payload)

        def _draft_pick(self, position, ids, logits):
            return pick_token_top_k(ids, logits, temperature, top_p, seed, position)
    return TopK


def reference_sample(prompt, n, mode, temperature, top_p, seed, k=TOPK, model_path=None):
    """Ground truth with sampling: one process, every layer, the chain's own sampler."""
    eng = StandInEngine(model_path, 0, None)
    s = eng.new_session()
    toks = list(prompt)
    h = eng.forward(s, eng.embed(toks), 0)
    out = []
    for _ in range(n):
        row = np.asarray(eng.unembed(h[-1:]))[0]
        if mode == "topk":
            ids, lg = top_k_of(row, k)
            t = pick_token_top_k(ids, lg, temperature, top_p, seed, len(toks))
        else:
            t = pick_token(row, temperature, top_p, seed, len(toks))
        out.append(t)
        toks.append(t)
        h = eng.forward(s, eng.embed([t]), len(toks) - 1)
    return out


class Plan:
    """One speculative configuration drawn from an rng: depth, where the guesses come from and
    how good they are, greedy or sampled.  Sets the Cfg fields; attach() does the rest."""
    SOURCES = ("oracle", "oracle", "oracle", "oracle", "lens", "mtp", "ngram")

    def __init__(self, rng, cfg, depth=None, acc=None, sample=None, source=None, adapt=None):
        self.depth = depth if depth is not None else rng.choice([1, 2, 3])
        self.acc = acc if acc is not None else rng.choice([0.0, 0.5, 0.9, 1.0])
        self.sample = sample if sample is not None else rng.choice(["greedy", "greedy", "logits", "topk"])
        self.source = source if source is not None else rng.choice(self.SOURCES)
        self.adapt = adapt if adapt is not None else rng.random() < 0.3
        self.seed = rng.randrange(1 << 30)
        self.temp, self.top_p = rng.choice([0.7, 1.0]), rng.choice([1.0, 0.9])
        cfg.spec = self.depth
        cfg.spec_adapt = self.adapt
        cfg.spec_hint = self.source if self.source in ("lens", "mtp") else None
        cfg.spec_k = TOPK
        if self.sample == "logits":
            self.cls = make_sampling_coordinator(self.temp, self.top_p, self.seed)
        elif self.sample == "topk":
            self.cls = topk_coordinator(self.temp, self.top_p, self.seed)
        else:
            self.cls = Coordinator
        self.oracle = OracleDraft([], self.acc, self.seed)
        self.what = "depth=%d source=%s acc=%.1f %s adapt=%d" % (
            self.depth, self.source, self.acc, self.sample, self.adapt)

    def attach(self, co):
        if self.source == "oracle":
            co.draft = self.oracle
        elif self.source == "ngram":
            co.draft = FirstOf(NGramDraft(2, 1), self.oracle)
        else:
            co.draft = None                 # the workers propose

    def future(self, tokens):
        self.oracle.ref = list(tokens)

    def reference(self, prompt, n):
        if self.sample == "greedy":
            return reference_generate(prompt, n)
        return reference_sample(prompt, n, self.sample, self.temp, self.top_p, self.seed)
