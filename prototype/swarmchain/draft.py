"""Draft sources for pipelined speculation, and the timing model it is judged by.

A draft is anything callable as

    draft(position, context) -> token id | (ids, logits) | None

`position` is the index (prompt included) of the token to guess, `context` the list of the
position's predecessors as the coordinator's working log holds them (released tokens,
then the confirmed-but-unreleased one, then earlier guesses).  None means "no guess": the
chain then simply does not speculate on that position.  A (ids, logits) pair is a ranked
candidate list; the coordinator picks from it (the most likely, or with sampling what the
sampler would draw for that position).  Set it with `coordinator.draft = ...` and
`Cfg(spec=depth)`.  A wrong guess costs time and compute, never correctness: see
coordinator.py and ../SPECULATION.md.

    OracleDraft      knows the reference continuation; wrong with probability 1 - p (tests, measurements)
    NGramDraft       repeat table over the conversation so far (free, weak)
    FirstOf          the first draft in a list that has a guess
    LocalModelDraft  INTERFACE ONLY: a small model on the coordinator's machine
    (worker hints)   Cfg(spec_hint="lens" | "mtp"): a slice proposes; no object needed here

    spec_model(...)   event simulation of the coordinator's scheduling: ms per token
    spec_period(...)  the same with every guess right
    break_even(...)   acceptance rate above which speculation saves time
"""
import hashlib
import random

__all__ = ["OracleDraft", "NGramDraft", "FirstOf", "LocalModelDraft", "spec_model", "spec_period",
           "break_even", "expected_ms"]


def _u(seed, position):
    h = hashlib.blake2b(b"swarm-draft:%d:%d" % (int(seed), int(position)), digest_size=8).digest()
    return (int.from_bytes(h, "big") >> 11) / float(1 << 53)


class OracleDraft:
    """Guesses reference[position] and is deliberately wrong with probability 1 - p.  Whether
    it is wrong at a position is a pure function of (seed, position), so a run can be repeated.
    `reference` is the whole token list (prompt included) or a callable position -> token.
    A wrong guess is reference + 1 (mod vocab): never the right token."""

    def __init__(self, reference, p=1.0, seed=0, vocab=512):
        self.ref, self.p, self.seed, self.vocab = reference, float(p), int(seed), int(vocab)
        self.asked = 0

    def __call__(self, position, context):
        try:
            t = self.ref(position) if callable(self.ref) else self.ref[position]
        except (IndexError, KeyError):
            return None
        if t is None:
            return None
        self.asked += 1
        if _u(self.seed, position) >= self.p:
            return (int(t) + 1) % self.vocab
        return int(t)


class NGramDraft:
    """What followed the same last `n` tokens the previous time they occurred (falling back to
    shorter suffixes down to `min_n`).  Costs a dictionary lookup.  Right when the text repeats
    itself (code, lists, quoted material) and silent otherwise."""

    def __init__(self, n=3, min_n=2):
        self.n, self.min_n = int(n), int(min_n)
        self.seen = []
        self.table = {}

    def _learn(self, ctx):
        k = len(self.seen)
        if k > len(ctx) or self.seen != ctx[:k]:
            self.seen, self.table, k = [], {}, 0        # an edit or a rollback: start over
        for i in range(k, len(ctx)):
            for m in range(self.min_n, self.n + 1):
                if i - m >= 0:
                    self.table[tuple(ctx[i - m:i])] = ctx[i]
        self.seen = list(ctx)

    def __call__(self, position, context):
        ctx = [int(t) for t in context[:position]]
        self._learn(ctx)
        for m in range(self.n, self.min_n - 1, -1):
            if len(ctx) >= m:
                t = self.table.get(tuple(ctx[-m:]))
                if t is not None:
                    return t
        return None


class FirstOf:
    def __init__(self, *drafts):
        self.drafts = [d for d in drafts if d is not None]

    def __call__(self, position, context):
        for d in self.drafts:
            g = d(position, context)
            if g is not None:
                return g
        return None


class LocalModelDraft:
    """INTERFACE ONLY, nothing behind it.  A small model on the coordinator's machine would be
    wrapped like this: keep its own cache in step with `context` (roll back when the context
    it last saw is not a prefix of the new one), run it one step, return its top tokens.
    It must share the big model's vocabulary; the tiny model on the Macs today does not."""

    def __init__(self, step=None):
        self.step = step        # step(context) -> token | (ids, logits) | None

    def __call__(self, position, context):
        if self.step is None:
            raise NotImplementedError("no local draft model is wired in; see SPECULATION.md")
        return self.step(list(context[:position]))


# --------------------------------------------------------------------------- timing model
def spec_model(rt, depth, p=1.0, rollback_ms=0.0, tokens=400, seed=0, hint=None, lag=0.0):
    """ms per token of the coordinator's scheduling, simulated event by event.

    rt[k]   round trip of slice k for one position: from the coordinator sending the step to
            having the output (compute + both directions of the link + software)
    depth   Cfg.spec (0 = no speculation)
    p       probability that a guess is right
    rollback_ms   extra wait, after a wrong guess, before a slice that consumed it may restart
            (one number, or one per slice: a remote slice's rollback is a round trip on its link)
    hint    None: the guess for any index is there at once (an oracle, a table)
            "lens": the guess for index i exists `lag` ms after slice 0's output for position i-1
            "mtp":  ... `lag` ms after the last slice's output for position i-2

    The rules are the coordinator's (_spec_plan): one step in flight per slice; a slice takes its
    next position when it is free and its input exists; the last slice only takes confirmed
    positions; a wrong guess discards every position from the wrong one on, and a slice that
    is in the middle of a discarded step finishes it first (a GPU call is not interrupted)."""
    import heapq
    k_n = len(rt)
    last = k_n - 1
    rbs = list(rollback_ms) if isinstance(rollback_ms, (list, tuple)) else [rollback_ms] * k_n
    rng = random.Random(seed)
    n = 1                           # confirmed tokens (index 0 is "the prompt")
    guesses = []                    # right? for indices n, n+1, ...
    done = [0] * k_n                # positions each slice has finished
    busy = [None] * k_n             # position in flight
    gen = [0] * k_n
    blocked = [0.0] * k_n
    out_t = [dict() for _ in range(k_n)]
    ev = []
    t = 0.0
    seq = 0
    target = tokens + 1
    t_first = None

    def hint_time(i):
        if hint is None:
            return 0.0
        src = out_t[0].get(i - 1) if hint == "lens" else out_t[last].get(i - 2)
        return None if src is None else src + lag

    while n < target:
        # ---- plan
        W = n + len(guesses)
        if depth and k_n > 1 and busy[0] is None and done[0] >= W and len(guesses) < depth:
            ht = hint_time(W)
            if ht is not None and ht <= t:
                guesses.append(rng.random() < p)
                W += 1
            elif ht is not None:
                seq += 1
                heapq.heappush(ev, (ht, seq, -1, 0, 0))
        for k in range(k_n):
            if busy[k] is not None or blocked[k] > t:
                continue
            avail = W if k == 0 else done[k - 1]
            if k == last:
                avail = min(avail, n)
            if done[k] < avail:
                busy[k] = done[k]
                seq += 1
                heapq.heappush(ev, (t + rt[k], seq, k, gen[k], done[k]))
        # ---- next event
        t, _, k, g, pos = heapq.heappop(ev)
        if k < 0:
            continue
        if g != gen[k]:
            continue                # a step that was discarded while in flight
        busy[k] = None
        done[k] = pos + 1
        out_t[k][pos] = t
        if k != last or pos + 1 != n:
            continue
        if t_first is None:
            t_first = t
        if guesses and not guesses[0]:
            for j in range(last):
                hit = done[j] > n or (busy[j] is not None and busy[j] >= n)
                if busy[j] is not None and busy[j] >= n:
                    # in the middle of a discarded step: it finishes first, then rolls back
                    gen[j] += 1
                    left = [e for e in ev if e[2] == j and e[3] == gen[j] - 1]
                    end = left[0][0] if left else t
                    blocked[j] = end + rbs[j]
                    busy[j] = None
                    seq += 1
                    heapq.heappush(ev, (blocked[j], seq, -1, 0, 0))
                elif hit:
                    blocked[j] = t + rbs[j]
                    if rbs[j]:
                        seq += 1
                        heapq.heappush(ev, (blocked[j], seq, -1, 0, 0))
                done[j] = min(done[j], n)
                for m in [m for m in out_t[j] if m >= n]:
                    del out_t[j][m]
            guesses = []
        elif guesses:
            guesses.pop(0)
        n += 1
    return (t - t_first) / (tokens - 1) if tokens > 1 else t


def spec_period(rt, depth, tokens=200, hint=None, lag=0.0):
    """ms per token when every guess is right (H in the break-even formula)."""
    if not depth or len(rt) < 2:
        return float(sum(rt))
    return spec_model(rt, depth, 1.0, tokens=tokens, hint=hint, lag=lag)


def expected_ms(rt, depth, p, rollback_ms=0.0):
    """The closed form: p * H + (1 - p) * (T0 + R)."""
    T0 = float(sum(rt))
    return p * spec_period(rt, depth) + (1.0 - p) * (T0 + rollback_ms)


def break_even(rt, depth, rollback_ms=0.0):
    """Acceptance rate above which speculation is faster than not speculating."""
    T0 = float(sum(rt))
    H = spec_period(rt, depth)
    d = T0 - H + rollback_ms
    return 1.0 if d <= 0 else rollback_ms / d
