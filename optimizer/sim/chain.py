"""The relayed chain, one step (one token of one conversation) at a time.

C conversations, each with at most one step in flight.  A step visits the slices in order.  A
slice is a FIFO server; the link to it is pure delay (half the round trip each way).

A GPU that has been idle for g seconds needs longer for its next step: wake(g) extra seconds.  The
recording demands this (see recording.py): without it one conversation alone would take 24 ms a
step, the recording has 33 to 36 ms.

Two implementations of the same model:
  Chain      the fast one used everywhere: takes conversations in the order in which they reach the
             first slice, so one step costs a few additions and no event queue.  Exact while steps
             do not overtake each other on a link.
  des_run    a plain event queue, slower, with nothing assumed.  tests/test_sim.py compares the two.
"""
import heapq
import random
from math import exp


class Wake:
    """Extra service time after an idle gap: most * (1 - exp(-gap / tau)), seconds."""

    def __init__(self, most=0.0, tau=1.0):
        self.most, self.tau = most, tau

    def __call__(self, gap):
        return self.most * (1.0 - exp(-gap / self.tau)) if gap > 0 and self.most else 0.0


NO_WAKE = Wake()


class Noise:
    """Pre-drawn multipliers with mean 1, cycled: cheap and seeded."""

    def __init__(self, seed, cv, n=8191):
        r = random.Random("noise-%s" % (seed,))
        self.v = [max(0.3, r.gauss(1.0, cv)) for _ in range(n)] if cv > 0 else [1.0] * n
        self.i = 0

    def next(self):
        self.i = i = (self.i + 1) % len(self.v)
        return self.v[i]


def bound_rate(services, z, c):
    """Tokens/s of a closed chain with fixed service times (seconds): the lower of the slowest
    slice and "everybody in flight, nobody waiting".  Fixed service times reach it."""
    if c <= 0:
        return 0.0
    return min(1.0 / max(services), c / (sum(services) + z))


def mva_rate(services, z, c):
    """Exact mean value analysis: right for exponential service times, pessimistic for the nearly
    constant ones that a GPU has."""
    q = [0.0] * len(services)
    x = 0.0
    for k in range(1, int(c) + 1):
        w = [s * (1 + qi) for s, qi in zip(services, q)]
        x = k / (z + sum(w))
        q = [x * wi for wi in w]
    return x


def batch(services, delays, lengths, prefill=None, noise=None, jitter=None, wakes=None):
    """One bench run: len(lengths) conversations start together, conversation i passes the chain
    lengths[i] times, the first pass being its prompt (service prefill[s] instead of services[s]).
    Seconds.  -> (wall, [time of first token], [time of last token])."""
    free = [0.0] * len(services)
    heap = [(0.0, i, 0) for i in range(len(lengths))]
    first, last = [0.0] * len(lengths), [0.0] * len(lengths)
    while heap:
        t, i, k = heapq.heappop(heap)
        for s in range(len(services)):
            d = delays[s] * (jitter.next() if jitter else 1.0) / 2
            gap = t + d - free[s]
            t = max(t + d, free[s])
            t += (prefill[s] if (k == 0 and prefill) else services[s]) * (noise.next() if noise else 1.0)
            if wakes and gap > 0:
                t += wakes[s](gap)
            free[s] = t
            t += d
        if k == 0:
            first[i] = t
        last[i] = t
        if k + 1 < lengths[i]:
            heapq.heappush(heap, (t, i, k + 1))
    return max(last), first, last


def des_run(services, delays, lengths, prefill=None, noise=None, jitter=None, wakes=None):
    """The same run with an event queue.  Same result type as batch()."""
    n = len(services)
    seq = 0
    ev = []
    queue = [[] for _ in range(n)]
    busy = [False] * n
    idle_at = [0.0] * n
    d0 = [0.0] * len(lengths)
    first, last = [0.0] * len(lengths), [0.0] * len(lengths)

    def push(t, kind, i, k, s):
        nonlocal seq
        seq += 1
        heapq.heappush(ev, (t, seq, kind, i, k, s))

    def leave_for(t, i, k, s):
        d0[i] = delays[s] * (jitter.next() if jitter else 1.0) / 2
        push(t + d0[i], "arrive", i, k, s)

    def serve(t, s):
        i, k = queue[s].pop(0)
        busy[s] = True
        w = wakes[s](t - idle_at[s]) if wakes else 0.0
        push(t + (prefill[s] if (k == 0 and prefill) else services[s]) * (noise.next() if noise else 1.0) + w, "done", i, k, s)

    for i in range(len(lengths)):
        leave_for(0.0, i, 0, 0)
    while ev:
        t, _, kind, i, k, s = heapq.heappop(ev)
        if kind == "arrive":
            queue[s].append((i, k))
            if not busy[s]:
                serve(t, s)
        elif kind == "done":
            busy[s] = False
            idle_at[s] = t
            if queue[s]:
                serve(t, s)
            push(t + d0[i], "back", i, k, s)
        elif s + 1 < n:
            leave_for(t, i, k, s + 1)
        else:
            if k == 0:
                first[i] = t
            last[i] = t
            if k + 1 < lengths[i]:
                leave_for(t, i, k + 1, 0)
    return max(last), first, last
