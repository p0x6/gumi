"""What an arrangement delivers, risks and needs.  Pure arithmetic on a Snapshot.

A chain is a closed queueing network: C conversations with one step in flight each, every Mac a
single server, every link a pure delay (data is relayed through the coordinator: one round trip
per slice on another Mac).  GPU steps take nearly the same time every time, so the interval between
two tokens is the larger of the slowest Mac's step and one full round divided by C, with a rounded
corner where the two meet (`knee`).  Exact mean value analysis (`mva`) assumes exponential times; it
is kept as the pessimistic reference: at full load it is about 15% below the recording, and it hides
most of what a better cut would gain.

What a Mac costs is judged by the coordinator's own clock, on steps that found it busy (learn.py): such a
step contains no slower start after idling, so nothing has to be taken out of it by a fitted formula.
It does contain the wait of a paced Mac, which delivers one step per step / share.  What a Mac says about
itself (Measure.source "self") can only make it look slower.

A GPU that idled between steps is slower on the next one, so a chain of many Macs that all wait for each
other is slower than their work.  How much is learned for every Mac (slow_start_ms) and used only to
predict arrangements, never to reinterpret a measurement.
"""
import math
from collections import namedtuple
from statistics import median

from .types import COORDINATOR, GONE, PROBABLY_GONE

Perf = namedtuple("Perf", "rate per_conversation busy")     # tokens/s, tokens/s, {node: 0..1}


def mva(services_ms, delay_ms, n):
    """Steps per second with n (whole) conversations and exponential service times."""
    q, x = [0.0] * len(services_ms), 0.0
    for c in range(1, n + 1):
        r = [s * (1.0 + y) for s, y in zip(services_ms, q)]
        x = c / (delay_ms + sum(r))
        q = [x * y for y in r]
    return x * 1000.0


def interval(services_ms, delay_ms, c, knee, slow_start_ms=(), half_ms=1.0):
    """ms between two tokens with c >= 1 conversations: the slowest Mac's step or the round / c, with a
    rounded corner where the two meet.

    slow_start_ms: per Mac, how much slower a step gets at most after idling; half of it after idling for
    half_ms.  Conversations travel in convoys: the first finds every GPU idle and is slowed, the others
    catch up behind it.  So each GPU starts slowly once per round, after a pause of c intervals less its
    own work, and the whole round waits for it."""
    late = [0.0] * len(services_ms)

    def corner():
        a = max(x + w / c for x, w in zip(services_ms, late))
        b = (sum(services_ms) + sum(late) + delay_ms) / c
        hi, lo = (a, b) if a > b else (b, a)
        return hi * (1.0 + (lo / hi) ** knee) ** (1.0 / knee) if hi > 0 else 0.0

    t = corner()
    if any(slow_start_ms):
        for _ in range(12):
            gaps = [max(0.0, c * (t - x)) for x in services_ms]
            late = [m * g / (g + half_ms) for m, g in zip(slow_start_ms, gaps)]
            t = 0.5 * t + 0.5 * corner()
    return t


def throughput(services_ms, delay_ms, active, knee=12.0, slow_start_ms=(), half_ms=1.0):
    """(tokens/s delivered, tokens/s of one conversation).  Below one conversation: that fraction of
    the time there is one.  With nobody there, the second value is what a first one would get."""
    if not services_ms:
        return 0.0, 0.0
    x = 1000.0 / interval(services_ms, delay_ms, max(1.0, active), knee, slow_start_ms, half_ms)
    return (x, x / active) if active >= 1.0 else (x * max(0.0, active), x)


class Predictor:
    """One Snapshot with every unknown replaced by its documented default."""

    def __init__(self, cfg, snap, active=None):
        self.cfg, self.snap = cfg, snap
        self.active = snap.demand.active if active is None else active
        self.nodes = {n.id: n for n in snap.nodes}
        self._rates = {}
        held = {}
        for s in snap.slices:
            if s.role == "primary":
                held[s.node] = held.get(s.node, 0) + s.b - s.a
        self.base, self.cost = {}, {}           # node -> ms per layer: Mac to ourselves; delivered now, waits included
        self.share = {}                         # node -> part of the time our steps may run there
        self.rtt, self.leave, self.owner = {}, {}, {}
        for n in snap.nodes:
            self.base[n.id] = (cfg.default_ms_per_layer if (n.ms_per_layer.value or 0) <= 0 else
                               self._trusted(n.ms_per_layer, cfg.default_ms_per_layer, samples=False))
            self.share[n.id] = min(1.0, max(cfg.least_share, self.known(n.pace_share, 1.0)))
            self.cost[n.id] = self._cost(n, held.get(n.id, 0))
            self.rtt[n.id] = 0.0 if n.local else self._trusted(n.rtt_ms, cfg.default_rtt_ms)
            self.leave[n.id] = self._trusted(
                n.leave_rate_per_h, cfg.default_leave_local_per_h if n.local else cfg.default_leave_per_h)
            slow = n.slowdown.value if self._fresh(n.slowdown) else 1.0
            self.owner[n.id] = self.known(n.owner_gpu, max(0.0, 1.0 - 1.0 / max(1.0, slow)))
            if n.guard_stage > 0:
                self.owner[n.id] = max(self.owner[n.id], cfg.stage_owner_share)
        known = [n.slow_start_ms.value for n in snap.nodes if self._measured(n.slow_start_ms)]
        usual = median(known) if known else cfg.default_slow_start_ms       # of a Mac not seen yet
        # an owner's job keeps the GPU awake, to its extent
        self.start = {n.id: self.known(n.slow_start_ms, usual) * (1.0 - min(1.0, max(0.0, self.owner[n.id])))
                      for n in snap.nodes}
        m = snap.model
        self.n_layers = m.n_layers
        convs = max(cfg.memory_conversations, math.ceil(self.active))
        self.w, self.state, self.handoff = [0], [0.0], [0.0]        # prefix sums over the layers
        for b, rec in zip(m.layer_bytes, m.recurrent):
            one = m.recurrent_state_bytes if rec else m.kv_bytes_per_token * snap.demand.context_tokens
            self.w.append(self.w[-1] + b)
            self.state.append(self.state[-1] + one * convs)
            self.handoff.append(self.handoff[-1] + one * self.active)
        self.first, self.last = m.embed_bytes, m.norm_bytes + m.head_bytes

    # -- measurements ---------------------------------------------------------------------------
    def _measured(self, m):
        return m.value is not None and not 0 < m.n < self.cfg.min_samples

    def _fresh(self, m):
        return self._measured(m) and m.age_s <= self.cfg.slowdown_stale_s

    def known(self, m, default):
        return m.value if self._measured(m) else default

    def _trusted(self, m, default, samples=True):
        """What the coordinator measured; a Mac's own word only where it is worse than knowing nothing."""
        if m.value is None or samples and not self._measured(m):
            return default
        return m.value if m.source == COORDINATOR else max(m.value, default)

    def _cost(self, n, layers):
        """ms per layer this Mac delivers now.  The coordinator's clock contains the pacing wait; the Mac's
        own does not, so its times are divided by the share."""
        c, base, share = self.cfg, self.base[n.id], self.share[n.id]
        hint = n.step_hot_ms.value / layers / share if layers and self._fresh(n.step_hot_ms) else 0.0
        slow = n.slowdown.value if self._fresh(n.slowdown) and n.slowdown.value > 0 else None
        if slow is not None and n.slowdown.source == COORDINATOR:
            # within the band that made up the baseline: that is known from hours, this from seconds
            seen = base * (1.0 if abs(slow - 1.0) <= c.fast_band else slow)
            return hint if hint > seen * (1.0 + c.hint_slack) else seen
        if slow is None and self._fresh(n.owner_gpu):       # owner first: we get what the others leave
            left = max(c.least_share, 1.0 - max(0.0, n.owner_gpu.value))
            return max(base / min(left, share), hint)       # the pacing answers that same demand: not twice
        return max(base * max(slow or 0.0, c.default_slowdown) / share, hint)

    # -- memory ---------------------------------------------------------------------------------
    def weight(self, a, b):
        """Weights of layers [a, b), with the embedding before the first and norm and head after the last."""
        return self.w[b] - self.w[a] + (self.first if a == 0 < b else 0) + (self.last if a < b == self.n_layers else 0)

    def need(self, a, b):
        """Bytes for layers [a, b): plan.need_bytes (weights x margin), or more when the state of
        the conversations does not fit in that margin."""
        w = self.weight(a, b)
        return int(math.ceil(max(w * self.cfg.memory_margin,
                                 w * (1.0 + self.cfg.scratch_frac) + self.state[b] - self.state[a])))

    def in_use(self, slices):
        """Bytes per Mac that are there right now: no margin, and only the running conversations."""
        out = {}
        for s in slices:
            out[s.node] = out.get(s.node, 0) + self.weight(s.a, s.b) + (
                self.handoff[s.b] - self.handoff[s.a] if s.role == "primary" else 0)
        return out

    def held(self, slices):
        out = {}
        for s in slices:
            out[s.node] = out.get(s.node, 0) + self.need(s.a, s.b)
        return out

    # -- speed ----------------------------------------------------------------------------------
    def perf(self, slices, active=None):
        work, delay = {}, self.cfg.step_delay_ms
        for s in slices:
            if s.role == "primary":
                work[s.node] = work.get(s.node, 0.0) + self.cost[s.node] * (s.b - s.a)
                delay += self.rtt[s.node]
        key = (tuple(work.values()), delay, self.active if active is None else active, tuple(self.start[n] for n in work))
        if key not in self._rates:              # the same chain is asked about several times
            self._rates[key] = throughput(*key[:3], self.cfg.knee, key[3], self.cfg.slow_start_half_ms)
        x, one = self._rates[key]
        for s in slices:
            if s.role == "standby":             # computes every step too, though nobody waits for it
                work[s.node] = work.get(s.node, 0.0) + self.cost[s.node] * (s.b - s.a)
        # busy: of its GPU.  A paced Mac takes long for a step but computes only its share of that time
        return Perf(x, one, {n: min(1.0, x * w * self.share[n] / 1000.0) for n, w in work.items()})

    # -- risk -----------------------------------------------------------------------------------
    def pause_share(self, slices):
        """Expected fraction of time lost to unwarned departures, 0..1."""
        spares = [s for s in slices if s.role != "primary" and holds(s) and self.alive(s.node)]
        bare = {}
        for s in slices:
            if s.role == "primary":
                covered = any(covers(e, s) for e in spares)
                bare[s.node] = bare.get(s.node, False) or not covered
        c = self.cfg
        return min(1.0, sum(self.leave[n] / 3600.0 * (c.pause_no_spare_s if b else c.pause_with_spare_s)
                            for n, b in bare.items()))

    def alive(self, node):
        n = self.nodes.get(node)
        return (n is not None and n.connected and n.health not in (GONE, PROBABLY_GONE)
                and n.guard_stage < self.cfg.unloaded_stage)

    # -- the goal -------------------------------------------------------------------------------
    def goal(self, slices, perf=None):
        """J in tokens/s (DESIGN section 4)."""
        p = perf or self.perf(slices)
        gb = sum(self.weight(s.a, s.b) for s in slices if s.role != "primary") / 1e9
        return (p.rate * (1.0 - self.pause_share(slices) - gb * self.cfg.spare_hold_per_gb)
                - self.cfg.owner_weight * sum(u * self.owner[n] for n, u in p.busy.items()))

    # -- prices, in seconds of the present rate ---------------------------------------------------
    def load_s(self, a, b):
        return self.weight(a, b) / self.cfg.load_bytes_per_s

    def handoff_s(self, a, b):
        return self.cfg.switch_s + (self.handoff[b] - self.handoff[a]) / self.cfg.state_bytes_per_s

    def replay_s(self):
        return self.cfg.switch_s + self.active * self.snap.demand.context_tokens / self.cfg.replay_tokens_per_s


def covers(spare, primary):
    """A spare can take over a slice only if it is that slice."""
    return spare.node != primary.node and (spare.a, spare.b) == (primary.a, primary.b)


def holds(s):
    """Its layers are in memory: not still loading, not on the way out."""
    return s.state not in ("loading", "draining")
