"""The engine boundary, and a numpy stand-in that implements it.

The worker and coordinator only ever touch a model through this interface, so a real
model (MLX, llama.cpp, ...) plugs in by providing a class with the same methods:

    class Engine:
        # Engine(model_path, layer_start, layer_end); holds only layers [layer_start, layer_end)
        n_layers: int      # layers in the WHOLE model (the coordinator checks the chain covers 0..n_layers)
        hidden_size: int
        vocab_size: int
        def new_session(self)                         # per-conversation state for this slice
        def embed(self, token_ids)                    # list[int] -> float array [T, hidden]   (first slice only)
        def forward(self, session, hidden, start_pos) # run this slice's layers on T new positions; returns [T, hidden]
        def unembed(self, hidden)                     # [T, hidden] -> logits [T, vocab]        (last slice only)
        def rollback(self, session, pos)              # restore session to the state just before position pos
        def state_nbytes(self, session)               # bytes of per-conversation state held

Conventions the rest of the code relies on (not visible in the signatures):

  * layer_end=None means "to the last layer".
  * forward() is called with start_pos equal to the number of positions the session has
    already processed.  It must leave the session able to rollback() to any position that
    has not been confirmed.
  * rollback() to a position whose undo information is gone must RAISE (any exception).
    The worker then throws the session away and the coordinator replays from the input log.
  * OPTIONAL extra method  confirm(session, pos): positions below pos will never be rolled
    back to, undo snapshots older than that may be freed.  If an engine does not have it
    the worker simply never calls it and the engine must bound its own undo memory.
  * Arrays are numpy arrays (or anything numpy.asarray accepts) at the boundary.
  * OPTIONAL, for checkpoint holders (coordinator Cfg.checkpoint):
        export_state(session, since) -> (fixed, appended)   two byte strings: the state that is
            overwritten every token (fixed size, whole), and the append-only state (KV cache)
            of positions >= since only
        import_state(fixed, appended_parts) -> session      fixed = the newest one; appended_parts
            = consecutive ones, the first with since=0, each next starting where the previous
            ended; the result must behave exactly like the session `fixed` was exported from.
            A holder keeps one `fixed` (the latest) and all the appended parts.
        replay_exact (attribute, bool)           True if forward() on a batch of positions leaves
            bit-for-bit the state and outputs that the same positions one call each would
    Without export/import a holder can only keep the input log, and recovery replays all of it.
  * OPTIONAL, drafts for pipelined speculation (coordinator Cfg.spec_hint; ../SPECULATION.md).
    None of them may change what forward() / unembed() return.
        draft_caps() -> {"lens": bool, "mtp": bool}       what this slice can propose
        draft_exit(hidden, k) -> (ids [k], logits [k])   "lens": the k most likely NEXT tokens read
            off this slice's own output row(s) (the last row is used), most likely first
        draft_feed(session, start, hidden, tokens)       "mtp", last slice: append head steps
            start, start+1, ...; step j pairs the final hidden state of position j with the
            token at position j+1
        draft_next(session, pos, hidden_row, token, k) -> (ids [k], logits [k])   append step pos
            (hidden state of pos, `token` at pos+1) and return the k most likely tokens for
            position pos+2: the token AFTER the one being produced
        draft_trim(session, n)                           keep head steps [0, n)
  * OPTIONAL, moving layers between neighbours without a full reload (reslice.py,
    ../../optimizer/RESLICE.md): prepare_reslice, export_layers, stage_session, commit_reslice,
    abort_reslice, reslice.  Sessions not carried through a commit raise StaleSession.

StandInEngine: a small decoder-only transformer with fixed random weights.  Every layer has
  - an append-only KV cache (attention), and
  - a RECURRENT state vector that is read and OVERWRITTEN on every token,
so truncating the KV cache does not undo a step: rollback needs the per-position snapshot of
the recurrent state.  All positions are computed by the same single-position kernel, so the
result is bit-identical however the positions are batched.

  'standin:...,inexact=1' imitates what was measured on a real engine (batched replay does not
  reproduce token-by-token numbers exactly): a forward() call with more than one position
  scales its input by (1 + 1e-9 * T), so state and outputs differ in the low bits according to
  how the positions were grouped into calls.  replay_exact is then False.
"""
import os
import numpy as np

from .reslice import ResliceMixin, _spec as _array_spec

BUGS = set(filter(None, os.environ.get("GUMICHAIN_BUG", "").split(",")))


class Engine:
    """Documentation-only base class; see module docstring."""
    n_layers = 0
    hidden_size = 0
    vocab_size = 0

    def __init__(self, model_path, layer_start, layer_end):
        raise NotImplementedError


def _ln(x):
    x = x - x.mean()
    return x / (np.sqrt((x * x).mean()) + 1e-6)


def _parse_spec(model_path):
    """'standin' or 'standin:layers=12,d=64,heads=4,vocab=512,mlp=128,seed=0'."""
    spec = dict(layers=12, d=64, heads=4, vocab=512, mlp=128, seed=0, inexact=0, rpad=0)
    if model_path and ":" in str(model_path):
        for kv in str(model_path).split(":", 1)[1].split(","):
            if kv:
                k, v = kv.split("=")
                spec[k] = int(v)
    return spec


class _Session:
    __slots__ = ("K", "V", "R", "length", "cap", "snaps", "mtp",
                 "conversation",    # whose it is, set by the caller; reslice.py refuses state of another
                 "bounds",      # (first, end) of the layers the arrays belong to
                 "version")     # +1 per step or rollback: a staged hand-over is void after either


class StandInEngine(ResliceMixin, Engine):
    replay_exact = True     # a batch of positions gives bit-for-bit what one position at a time gives
    def __init__(self, model_path=None, layer_start=0, layer_end=None):
        s = _parse_spec(model_path)
        self._spec_src = model_path
        self.n_layers, self.hidden_size, self.vocab_size = s["layers"], s["d"], s["vocab"]
        self.heads = s["heads"]
        self.dh = s["d"] // s["heads"]
        self.layer_start = layer_start
        self.layer_end = self.n_layers if layer_end is None else layer_end
        assert 0 <= self.layer_start < self.layer_end <= self.n_layers
        d, mlp, seed = s["d"], s["mlp"], s["seed"]
        self._dims = (d, mlp, seed)
        self.layers = [self._make_layer(li) for li in range(self.layer_start, self.layer_end)]  # only this slice's
        self.E = self._make_part("embed") if self.layer_start == 0 else None
        self.U = self._make_part("head") if self.layer_end == self.n_layers else None
        self._freq = 1.0 / (10000 ** (np.arange(0, d, 2) / d))
        self.truncate_only = "truncate_only" in BUGS        # injected bug, tests only
        self.inexact = bool(s["inexact"])
        self.rpad = s["rpad"]       # extra bytes in every fixed-state export: stands in for a real model's
                                    # large recurrent state (measured: 64.4 MB for the whole chain)
        self.replay_exact = not self.inexact

    def _make_layer(self, li):
        d, mlp, seed = self._dims
        g = 1.0 / np.sqrt(d)
        r = np.random.default_rng([seed, li])
        return dict(
            Wq=r.normal(0, 2.0 * g, (d, d)), Wk=r.normal(0, 2.0 * g, (d, d)),
            Wv=r.normal(0, g, (d, d)), Wo=r.normal(0, 1.5 * g, (d, d)),
            W1=r.normal(0, 1.5 * g, (d, mlp)), b1=r.normal(0, 0.5, mlp),
            W2=r.normal(0, 1.5 / np.sqrt(mlp), (mlp, d)),
            Wg=r.normal(0, 1.5 * g, (d, d)), Wr=r.normal(0, 1.5 * g, (d, d)),
            Wro=r.normal(0, 1.5 * g, (d, d)))

    def _make_part(self, name):
        d, _, seed = self._dims
        if name == "embed":
            return np.random.default_rng([seed, 10 ** 6]).normal(0, 1.0, (self.vocab_size, d))
        return np.random.default_rng([seed, 10 ** 6 + 1]).normal(0, 1.0, (d, self.vocab_size))

    # ---- interface -------------------------------------------------------------------
    def new_session(self):
        self._rs_ready()
        s = _Session()
        s.conversation = None
        s.bounds, s.version = (self.layer_start, self.layer_end), 0
        nl = len(self.layers)
        s.cap = 64
        s.K = np.zeros((nl, self.heads, s.cap, self.dh))
        s.V = np.zeros((nl, self.heads, s.cap, self.dh))
        s.R = np.zeros((nl, self.hidden_size))
        s.length = 0
        s.snaps = {}            # pos -> recurrent state AFTER position pos
        s.mtp = []              # stand-in for the multi-token head's own cache: one vector per step
        return s

    def embed(self, token_ids):
        self._rs_ready()
        return self.E[np.asarray(token_ids, dtype=np.int64)]

    def forward(self, session, hidden, start_pos):
        self._rs_ready(session)
        hidden = np.asarray(hidden, dtype=np.float64)
        if start_pos != session.length:
            raise ValueError("forward at %d but session holds %d positions" % (start_pos, session.length))
        session.version += 1
        if self.inexact and hidden.shape[0] > 1:
            hidden = hidden * (1.0 + 1e-9 * hidden.shape[0])     # the numbers depend on the call's shape
        out = np.empty_like(hidden)
        for t in range(hidden.shape[0]):
            out[t] = self._step(session, hidden[t])
        return out

    def unembed(self, hidden):
        self._rs_ready()
        hidden = np.asarray(hidden, dtype=np.float64)
        return np.stack([_ln(h) @ self.U for h in hidden])

    def rollback(self, session, pos):
        self._rs_ready(session)
        if pos >= session.length:
            return
        session.version += 1
        if not self.truncate_only:
            if pos == 0:
                session.R = np.zeros_like(session.R)
            else:
                session.R = session.snaps[pos - 1].copy()     # KeyError if already confirmed away
        for p in [p for p in session.snaps if p >= pos]:
            del session.snaps[p]
        session.length = pos

    def export_state(self, session, since=0):
        """(fixed, appended): the recurrent state (fixed size, whole) and the KV rows of positions
        [since, length) (append-only, so earlier rows never change)."""
        import io
        L = session.length
        fx, ap = io.BytesIO(), io.BytesIO()
        np.savez(fx, length=np.int64(L), R=session.R)
        np.savez(ap, since=np.int64(since), length=np.int64(L), K=session.K[:, :, since:L], V=session.V[:, :, since:L])
        return fx.getvalue() + bytes(self.rpad), ap.getvalue()

    def import_state(self, fixed, parts):
        import io
        s = self.new_session()
        at = 0
        for raw in parts:
            z = np.load(io.BytesIO(bytes(raw)))
            since, L = int(z["since"]), int(z["length"])
            if since != at or z["K"].shape[0] != len(self.layers):
                raise ValueError("state parts do not fit together (or are for another slice)")
            if L > s.cap:
                cap = max(L, s.cap) * 2
                for name in ("K", "V"):
                    old = getattr(s, name)
                    new = np.zeros(old.shape[:2] + (cap, old.shape[3]))
                    new[:, :, :at] = old[:, :, :at]
                    setattr(s, name, new)
                s.cap = cap
            s.K[:, :, since:L] = z["K"]
            s.V[:, :, since:L] = z["V"]
            at = L
        fixed = bytes(fixed)
        z = np.load(io.BytesIO(fixed[:len(fixed) - self.rpad] if self.rpad else fixed))
        if int(z["length"]) != at or z["R"].shape != s.R.shape:
            raise ValueError("fixed state does not belong to these parts")
        s.R = z["R"].copy()
        s.length = at
        if at:
            s.snaps[at - 1] = s.R.copy()       # can be rolled back to exactly here, not further
        return s

    def weight_nbytes(self):
        """OPTIONAL: bytes of weights this slice holds (the owner guard's set_slice_bytes)."""
        n = sum(a.nbytes for w in self.layers for a in w.values())
        return int(n + (self.E.nbytes if self.E is not None else 0) + (self.U.nbytes if self.U is not None else 0))

    def state_nbytes(self, session):
        nl = len(self.layers)
        kv = 2 * nl * self.heads * session.length * self.dh * 8
        return kv + session.R.nbytes + len(session.snaps) * session.R.nbytes

    # ---- moving layers (reslice.py has the transaction; these are the engine's pieces) ----
    def _rs_ident(self):
        spec = _parse_spec(self._spec_src)
        return dict(engine="standin-1", n_layers=self.n_layers,
                    model=",".join("%s=%d" % kv for kv in sorted(spec.items())))

    def _rs_parts(self, a, b):
        return (["embed"] if a == 0 else []) + (["head"] if b == self.n_layers else [])

    def _rs_get(self, p):
        return {"embed": self.E, "head": self.U}[p] if isinstance(p, str) else self.layers[p - self.layer_start]

    @staticmethod
    def _rs_size(obj):
        return sum(a.nbytes for a in obj.values()) if isinstance(obj, dict) else obj.nbytes

    def _rs_nbytes(self, pieces):
        return sum(self._rs_size(self._rs_get(p)) for p in pieces)

    def _rs_open(self, pieces):
        d, mlp, _ = self._dims
        layer = 8 * (7 * d * d + 2 * d * mlp + mlp)
        return {}, {p: 8 * d * self.vocab_size if isinstance(p, str) else layer for p in pieces}

    def _rs_jobs(self, loader, p):
        def load():
            loader[p] = self._make_part(p) if isinstance(p, str) else self._make_layer(p)
        return [load]

    def _rs_take(self, loader, p):
        return loader.pop(p)

    def _rs_probe(self, layer, i):
        return dict(kv=[["f8", [self.heads, -1, self.dh]]] * 2, rec=[["f8", [self.hidden_size]]])

    def _rs_print(self, layer):
        import hashlib
        return hashlib.sha256(layer["Wq"].tobytes() + layer["b1"].tobytes()).hexdigest()[:32]

    def _rs_release(self, pieces):
        gone = {p for p in pieces}
        self.layers = [None if self.layer_start + i in gone else w for i, w in enumerate(self.layers)]
        if "embed" in gone:
            self.E = None
        if "head" in gone:
            self.U = None
        self._dU = self._dE = None

    def _rs_install(self, a, b, loaded, undo):
        from .reslice import _assign
        parts = self._rs_parts(a, b)
        if not hasattr(self, "_dU"):
            self._dU = self._dE = None
        _assign(self, dict(
            layers=[loaded[i] if i in loaded else self._rs_get(i) for i in range(a, b)],
            E=loaded.get("embed", self.E) if "embed" in parts else None,
            U=loaded.get("head", self.U) if "head" in parts else None,
            _dU=None, _dE=None, layer_start=a, layer_end=b), undo)

    def _rs_tidy(self):
        pass

    def _rs_pos(self, s):
        return s.length

    def _rs_at(self, s):
        return [p + 1 for p in s.snaps]                  # snaps[p] = state AFTER position p

    def _rs_export(self, s, i, at):
        j, L = i - s.bounds[0], s.length
        kv = [s.K[j, :, :L], s.V[j, :, :L]]
        rec = {q: [s.snaps[q - 1][j]] for q in at}
        rec[L] = [s.R[j]]
        return (dict(kv=[_array_spec(x, "f8", grow=1) for x in kv], rec=[_array_spec(s.R[j], "f8")]),
                dict(kv=kv, rec=rec))

    def _rs_state_cost(self, s, plan, added, at):
        n, size = plan.new[1] - plan.new[0], 8                 # here every layer's arrays are built anew
        snaps = min(len(s.snaps), len(at)) if any(added.values()) else len(s.snaps)
        keep = size * n * (2 * self.heads * s.cap * self.dh + (snaps + 2) * self.hidden_size)
        return keep, keep

    def _rs_session(self, s, plan, added):
        (a, b), (na, nb), L = plan.old, plan.new, s.length
        new = {}
        for name, k in (("K", 0), ("V", 1)):
            arr = np.zeros((nb - na, self.heads, s.cap, self.dh))
            for i in range(na, nb):
                if L:
                    arr[i - na, :, :L] = added[i]["kv"][k] if i in added else getattr(s, name)[i - a, :, :L]
            new[name] = arr

        def rows(old, q):
            return np.stack([old[i - a] if i not in added else added[i]["rec"][q][0] if added[i] else
                             np.zeros(self.hidden_size) for i in range(na, nb)])
        # a position can be rolled back to only if every layer has its state there
        at = {p + 1 for p in s.snaps}
        for st in added.values():
            at &= set(st["rec"]) if st else set()
        new["R"] = rows(s.R, L)
        new["snaps"] = {q - 1: rows(s.snaps[q - 1], q) for q in sorted(at)}
        if L:
            new["snaps"][L - 1] = new["R"].copy()
        if (b == self.n_layers) != (nb == self.n_layers):
            new["mtp"] = []              # the draft head's own steps do not travel: feed it again
        return new

    # ---- optional: drafts for speculation (stand-ins with the real methods' bookkeeping) ----
    def draft_caps(self):
        return {"lens": True, "mtp": self.layer_end == self.n_layers}

    def _draft_tables(self):
        if getattr(self, "_dU", None) is None:
            seed = _parse_spec(self._spec_src)["seed"] if hasattr(self, "_spec_src") else 0
            self._dU = self.U if self.U is not None else \
                np.random.default_rng([seed, 10 ** 6 + 1]).normal(0, 1.0, (self.hidden_size, self.vocab_size))
            self._dE = self.E if self.E is not None else \
                np.random.default_rng([seed, 10 ** 6]).normal(0, 1.0, (self.vocab_size, self.hidden_size))
        return self._dE, self._dU

    def _topk(self, logits, k):
        from .text import top_k_of
        return top_k_of(logits, k)

    def draft_exit(self, hidden, k=4):
        """Early exit: the output head applied to this slice's own output (for the last slice
        this is the real next token; for an earlier one a guess whose quality nobody promises)."""
        _, U = self._draft_tables()
        return self._topk(_ln(np.asarray(hidden, dtype=np.float64)[-1]) @ U, k)

    def draft_feed(self, session, start, hidden, tokens):
        if start != len(session.mtp):
            raise ValueError("head step %d but %d steps held" % (start, len(session.mtp)))
        E, _ = self._draft_tables()
        for h, t in zip(np.asarray(hidden, dtype=np.float64), tokens):
            session.mtp.append(np.tanh(_ln(h) + _ln(E[int(t)])))

    def draft_next(self, session, pos, hidden_row, token, k=4):
        self.draft_feed(session, pos, np.asarray(hidden_row)[None], [token])
        _, U = self._draft_tables()
        m = np.mean(session.mtp[-4:], axis=0)           # "attends" to its own earlier steps
        return self._topk(_ln(m) @ U, k)

    def draft_trim(self, session, n):
        del session.mtp[n:]

    # ---- optional extension ----------------------------------------------------------
    def confirm(self, session, pos):
        """Positions below pos will never be rolled back to: free older snapshots."""
        if len(session.snaps) > 1:
            for p in [p for p in session.snaps if p < pos - 1]:
                del session.snaps[p]

    # ---- kernel ----------------------------------------------------------------------
    def _step(self, s, h):
        L = s.length
        if L >= s.cap:
            cap = s.cap * 2
            for name in ("K", "V"):
                old = getattr(s, name)
                new = np.zeros(old.shape[:2] + (cap, old.shape[3]))
                new[:, :, :L] = old[:, :, :L]
                setattr(s, name, new)
            s.cap = cap
        H, dh, d = self.heads, self.dh, self.hidden_size
        scale = 1.0 / np.sqrt(dh)
        if self.layer_start == 0:                       # positional signal enters at layer 0
            pe = np.empty(d)
            pe[0::2] = np.sin(L * self._freq)
            pe[1::2] = np.cos(L * self._freq)
            h = h + 2.0 * pe
        for i, w in enumerate(self.layers):
            x = _ln(h)
            Ki, Vi = s.K[i], s.V[i]
            Ki[:, L, :] = (x @ w["Wk"]).reshape(H, dh)
            Vi[:, L, :] = (x @ w["Wv"]).reshape(H, dh)
            q = (x @ w["Wq"]).reshape(H, dh, 1)
            sc = np.matmul(Ki[:, :L + 1, :], q)[:, :, 0] * scale
            sc -= sc.max(axis=1, keepdims=True)
            a = np.exp(sc)
            a /= a.sum(axis=1, keepdims=True)
            att = np.matmul(a[:, None, :], Vi[:, :L + 1, :]).reshape(d)
            h = h + att @ w["Wo"]
            gate = 1.0 / (1.0 + np.exp(-(x @ w["Wg"])))     # recurrent state: read, then overwritten
            r = gate * s.R[i] + (1.0 - gate) * np.tanh(x @ w["Wr"])
            s.R[i] = r
            h = h + r @ w["Wro"]
            h = h + np.tanh(_ln(h) @ w["W1"] + w["b1"]) @ w["W2"]
        s.snaps[L] = s.R.copy()
        s.length = L + 1
        return h


def load_engine_class(engine="standin", engine_module=None):
    """Plug point.  'standin' -> StandInEngine.  Anything else -> import engine_module and use
    its `Engine` class (or the class named by 'module:ClassName')."""
    if engine == "standin" and not engine_module:
        return StandInEngine
    if not engine_module:
        raise SystemExit("--engine %s needs --engine-module some.module[:ClassName]" % engine)
    import importlib
    mod, _, cls = engine_module.partition(":")
    return getattr(importlib.import_module(mod), cls or "Engine")


def reference_generate(prompt, n_tokens, model_path=None, engine_cls=StandInEngine):
    """Ground truth: every layer in one process, one session, greedy decoding.
    Returns the n_tokens generated after the prompt."""
    eng = engine_cls(model_path, 0, None)
    s = eng.new_session()
    toks = list(prompt)
    h = eng.forward(s, eng.embed(toks), 0)
    out = []
    for _ in range(n_tokens):
        t = int(np.argmax(np.asarray(eng.unembed(h[-1:]))[0]))
        out.append(t)
        toks.append(t)
        h = eng.forward(s, eng.embed([t]), len(toks) - 1)
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    o = reference_generate([1, 2, 3], 300)
    dt = time.time() - t
    print("first 30:", o[:30])
    print("distinct in 300:", len(set(o)), " %.2f ms/token" % (dt / 300 * 1e3))
    # split check: three slices in one process equal the reference
    es = [StandInEngine(None, a, b) for a, b in ((0, 4), (4, 8), (8, 12))]
    ss = [e.new_session() for e in es]
    toks = [1, 2, 3]
    pos = 0
    while len(toks) < 303:
        h = es[0].embed(toks[pos:])
        for e, s in zip(es, ss):
            h = e.forward(s, h, pos)
        pos = len(toks)
        toks.append(int(np.argmax(es[2].unembed(h[-1:])[0])))
    print("3-slice == reference:", toks[3:] == o)
    # rollback check
    e = StandInEngine(None, 0, None); s = e.new_session()
    h1 = e.forward(s, e.embed(list(range(20))), 0)
    e.rollback(s, 12)
    h2 = e.forward(s, e.embed(list(range(12, 20))), 12)
    print("rollback exact:", np.array_equal(h1[12:], h2), " state bytes:", e.state_nbytes(s))
