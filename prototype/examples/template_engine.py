"""Template for a real engine (MLX or anything else).  Used as:

    python3 -m swarmchain worker --port 7001 --layers 0:8 \
        --engine mlx --engine-module examples.template_engine --model /path/to/model

The module must expose a class `Engine` (or name another with --engine-module pkg.mod:ClassName)
with exactly the constructor and methods below.  Optionally it may expose `Tokenizer(model_path)`
with encode(str) -> list[int] and decode(list[int]) -> str, which `swarmchain run` uses for --prompt.

This file is NOT an MLX implementation.  To keep the plug point testable without MLX it simply
delegates to the numpy stand-in, converting at the boundary the way a real engine would.
"""
import numpy as np
from swarmchain.engine import StandInEngine


class Engine:
    def __init__(self, model_path, layer_start, layer_end):
        # real engine: load only layers [layer_start, layer_end) of the model at model_path,
        # plus the embedding table if layer_start == 0 and the final norm + unembedding if
        # layer_end is the last layer.
        self._e = StandInEngine(model_path, layer_start, layer_end)
        self.n_layers = self._e.n_layers          # layers in the WHOLE model
        self.hidden_size = self._e.hidden_size
        self.vocab_size = self._e.vocab_size

    def new_session(self):
        # real engine: empty KV caches / recurrent states for this slice's layers
        return self._e.new_session()

    def embed(self, token_ids):
        return self._e.embed(token_ids)

    def forward(self, session, hidden, start_pos):
        # hidden arrives as a numpy array with the dtype the previous slice produced.
        # real engine: mx.array(hidden) -> layers -> np.asarray(out); it must also keep what
        # rollback() needs for every position not yet confirmed.
        return np.asarray(self._e.forward(session, hidden, start_pos))

    def unembed(self, hidden):
        return self._e.unembed(hidden)

    def rollback(self, session, pos):
        # must RAISE if the state just before `pos` can no longer be restored
        return self._e.rollback(session, pos)

    def state_nbytes(self, session):
        return self._e.state_nbytes(session)

    # optional: called with the position below which no rollback will ever be requested
    def confirm(self, session, pos):
        return self._e.confirm(session, pos)


class Tokenizer:
    """Optional.  Stand-in: one token per byte."""

    def __init__(self, model_path):
        pass

    def encode(self, text):
        return list(text.encode())

    def decode(self, ids):
        return "<%s>" % ",".join(str(i) for i in ids)
