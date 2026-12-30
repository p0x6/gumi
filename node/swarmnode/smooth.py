"""Steady output: text is shown at an even pace instead of exactly when each token arrives.

Tokens cross a network on their way, and Wi-Fi now and then holds one for a few hundred
milliseconds; the eye sees that as a stutter.  The smoother keeps a small reserve of text that
has arrived but is not shown yet (about 120 ms worth), built up by showing text a little
slower than it arrives, and spends it while nothing arrives.

Rules:
  - the first piece is shown at once (the time to the first token is not changed);
  - text is shown slightly slower than it arrives while the reserve is below its target and
    faster when it is above, so the delay never grows beyond about 1.5 x the target;
  - when the answer ends, what is left is shown within `max_end_delay` (150 ms), however much;
  - off: Smoother(enabled=False) passes everything through at once (`./swarm chat --no-smooth`).

The same rule is written again in dashboard.html (function Smoother) for the chat pane.
`simulate` runs it on a virtual clock: that is how the numbers in BETA.md were measured.
"""
import collections


class Smoother:
    def __init__(self, target_s=0.12, max_end_delay=0.15, enabled=True):
        self.target, self.max_end, self.enabled = target_s, max_end_delay, enabled
        self.q = collections.deque()
        self.est = None                 # recent time between arrivals, seconds
        self.last_in = None
        self.last_out = None
        self.done_at = None
        self.flush_gap = None

    def push(self, piece, now):
        if self.last_in is not None:
            dt = now - self.last_in
            if self.est is None:
                self.est = dt
            else:
                dt = min(dt, 3.0 * self.est)            # a stall is not the new pace
                self.est = 0.85 * self.est + 0.15 * dt
        self.last_in = now
        self.q.append(piece)

    def finish(self, now):
        """The answer is complete: what is left goes out within max_end_delay."""
        self.done_at = now
        n = len(self.q)
        if n:
            gap = self.est if self.est is not None else 0.0
            self.flush_gap = min(gap, self.max_end / n)

    def _gap(self):
        if not self.enabled or self.est is None:
            return 0.0
        if self.done_at is not None:
            return self.flush_gap or 0.0
        tgt = min(self.target, 4.0 * self.est)
        b = len(self.q) * self.est / tgt if tgt > 0 else 2.0
        if b < 0.5:
            return 1.35 * self.est
        if b < 1.0:
            return 1.15 * self.est
        if b < 1.5:
            return self.est
        return 0.7 * self.est

    def due(self, now):
        """Pieces to show now, in order."""
        out = []
        while self.q:
            if self.last_out is not None and now < self.last_out + self._gap() - 1e-9:
                break
            out.append(self.q.popleft())
            if self.last_out is None or not self.enabled or self.est is None:
                self.last_out = now
            else:
                self.last_out = max(self.last_out + self._gap(), now - self.est)    # no burst after a stall
        return out

    def next_time(self, now):
        """When due() will next have something (None: nothing is waiting)."""
        if not self.q:
            return None
        return now if self.last_out is None else max(now, self.last_out + self._gap())

    def empty(self):
        return not self.q


def simulate(arrivals, enabled=True, tick=0.001, **kw):
    """arrivals: times (s) at which pieces arrive; the answer ends with the last one.
    -> dict(worst_gap_ms, p99_gap_ms, end_delay_ms, mean_delay_ms): what a reader sees."""
    s = Smoother(enabled=enabled, **kw)
    shown, delays = [], []
    i, t, n = 0, arrivals[0], len(arrivals)
    pending = collections.deque()
    while len(shown) < n:
        while i < n and arrivals[i] <= t + 1e-12:
            s.push(i, arrivals[i])
            pending.append(arrivals[i])
            i += 1
            if i == n:
                s.finish(arrivals[-1])
        for k in s.due(t):
            shown.append(t)
            delays.append(t - arrivals[k])
        t += tick
    gaps = sorted((b - a) * 1e3 for a, b in zip(shown, shown[1:]))
    return dict(worst_gap_ms=round(gaps[-1], 1), p99_gap_ms=round(gaps[int(0.99 * (len(gaps) - 1))], 1),
                p95_gap_ms=round(gaps[int(0.95 * (len(gaps) - 1))], 1),
                end_delay_ms=round((shown[-1] - arrivals[-1]) * 1e3, 1),
                mean_delay_ms=round(sum(delays) / len(delays) * 1e3, 1), max_delay_ms=round(max(delays) * 1e3, 1))


def stall_pattern(n=2000, base_ms=32.5, seed=7):
    """Arrival times with the gaps of the real two-Mac hop test while AWDL was up: most tokens at
    the usual pace, p95 61 ms, p99 224 ms, one 453 ms stall (the measured maximum)."""
    import random
    r = random.Random(seed)
    t, out = 0.0, []
    worst_at = n // 2
    for k in range(n):
        u = r.random()
        if k == worst_at:
            g = 453.0
        elif u < 0.938:
            g = base_ms * r.uniform(0.9, 1.1)
        elif u < 0.986:
            g = r.uniform(60.0, 120.0)
        else:
            g = r.uniform(222.0, 250.0)
        t += g / 1e3
        out.append(t)
    return out
