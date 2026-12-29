"""A model that costs (almost) nothing, for measuring the chain's own overhead.

    python3 -m swarmchain worker --engine null --engine-module engines.null_engine \
        --model null:layers=40,d=2048,vocab=512 --layers 0:20 --port 7000

Same interface as swarmchain.engine.StandInEngine.  A slice halves the hidden state, adds a
fixed vector and, on the 64 dimensions unembed reads, a sine of the position (float32, so one
row of d=2048 is the 8,192 bytes a real slice hands over).  The token stream is deterministic and
depends on every layer and every position, so a chain that drops, repeats or reorders a
step produces different tokens than reference_generate().  `compute_us` (spec key) adds a
busy-wait per forward call to stand in for model time when that is wanted.
"""
import time
import numpy as np


def _spec(model_path):
    s = dict(layers=40, d=2048, vocab=512, seed=0, compute_us=0)
    if model_path and ":" in str(model_path):
        for kv in str(model_path).split(":", 1)[1].split(","):
            if kv:
                k, v = kv.split("=")
                s[k] = int(v)
    return s


class _Session:
    __slots__ = ("length", "acc")


class Engine:
    replay_exact = True

    def __init__(self, model_path=None, layer_start=0, layer_end=None):
        s = _spec(model_path)
        self.n_layers, self.hidden_size, self.vocab_size = s["layers"], s["d"], s["vocab"]
        self.layer_start = layer_start
        self.layer_end = self.n_layers if layer_end is None else layer_end
        assert 0 <= self.layer_start < self.layer_end <= self.n_layers
        d = self.hidden_size
        r = np.random.default_rng([s["seed"], 1])
        per_layer = r.normal(0, 1.0, (self.n_layers, d)).astype(np.float32)
        self.bias = per_layer[self.layer_start:self.layer_end].sum(axis=0).astype(np.float32)
        self.amp = np.float32(3.0 * (self.layer_end - self.layer_start))
        self.freq = r.uniform(0.2, 2.5, 64).astype(np.float32)
        self.E = r.normal(0, 1.0, (self.vocab_size, d)).astype(np.float32) if self.layer_start == 0 else None
        self.U = r.normal(0, 1.0, (64, self.vocab_size)).astype(np.float32) \
            if self.layer_end == self.n_layers else None
        self.compute = s["compute_us"] / 1e6

    def new_session(self):
        s = _Session()
        s.length = 0
        s.acc = np.zeros(8, dtype=np.float32)
        return s

    def embed(self, token_ids):
        return self.E[np.asarray(token_ids, dtype=np.int64)]

    def forward(self, session, hidden, start_pos):
        hidden = np.asarray(hidden, dtype=np.float32)
        if start_pos != session.length:
            raise ValueError("forward at %d but session holds %d positions" % (start_pos, session.length))
        T = hidden.shape[0]
        pos = np.arange(start_pos, start_pos + T, dtype=np.float32)[:, None]
        out = hidden * np.float32(0.5) + self.bias
        out[:, :64] += self.amp * np.sin(pos * self.freq + np.float32(self.layer_start))
        session.length += T
        if self.compute:
            end = time.perf_counter() + self.compute
            while time.perf_counter() < end:
                pass
        return out

    def unembed(self, hidden):
        return np.asarray(hidden, dtype=np.float32)[:, :64] @ self.U

    def rollback(self, session, pos):
        if pos < session.length:
            session.length = pos            # no recurrent state: truncating is exact

    def confirm(self, session, pos):
        pass

    def weight_nbytes(self):
        return int(self.bias.nbytes)

    def state_nbytes(self, session):
        return 8
