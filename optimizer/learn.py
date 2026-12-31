"""From raw engine timings to `ms_per_layer` (the Mac to ourselves) and `slowdown` (now / that).

The predictor multiplies the two, so their product must always be right; which part is called
"slow chip" and which "busy" is decided like this:

  * Samples are divided by the layers held.  30 s blocks are reduced to their medians.
  * The baseline is the fastest level that two consecutive blocks have reached (then the median
    of all blocks within `fast_band` of it, so luck does not set it).  A slowdown, however long,
    produces no fast blocks and leaves it alone; only a week without any lets it rise.
  * A chip that is simply slow has a slow fastest level, hence slowdown 1.
  * A Mac first seen while busy is taken for a slow chip until it is seen running faster.
    Nothing in the timings can tell the two apart earlier.
  * When the number of layers changes, part of a step may be fixed cost, so ms per layer moves a
    little.  A step change that fixed cost can explain becomes a factor of that layer count;
    a larger one is a real change of conditions.
"""
from collections import deque
from dataclasses import replace
from statistics import median

from .types import COORDINATOR, Measure

RAW_MAX = 512           # samples kept for the present speed and for one block


class NodeSpeed:
    def __init__(self, cfg):
        self.cfg = cfg
        self.recent = deque(maxlen=RAW_MAX)     # (t, ms per layer, own load removed)
        self.block, self.block_t = deque(maxlen=RAW_MAX), None
        self.last_block = None
        self.floor = None                       # fastest sustained block level
        self.fast = deque(maxlen=cfg.fast_keep)
        self.fast_t = None                      # when the last fast block ended
        self.layers = None
        self.factor, self.low = {}, {}          # layer count -> factor, and the least it may become
        self.pending = None                     # (slowdown, layers) before the layer count changed
        self.n = 0

    def add(self, t, engine_ms, layers, active=1.0):
        if engine_ms is None or not engine_ms > 0 or layers <= 0 or active <= 0:
            return
        if self.layers is not None and layers != self.layers:
            self._relayer(layers)
        self.layers = layers
        self.factor.setdefault(layers, 1.0)
        self.low.setdefault(layers, 1.0)
        v = engine_ms / layers / (1.0 + self.cfg.own_load_slope * max(0.0, active - 1.0))
        self.recent.append((t, v))
        self.n += 1
        if self.pending is not None:
            if len(self.recent) < self.cfg.block_min:
                return
            self._settle()
        if self.block_t is None:
            self.block_t = t
        if t - self.block_t >= self.cfg.block_s:
            if len(self.block) >= self.cfg.block_min:
                self._close(t)
            self.block.clear()
            self.block_t = t
        self.block.append(v)

    # -- the baseline ---------------------------------------------------------------------------
    def _close(self, t):
        level = median(self.block) / self.factor[self.layers]
        before, self.last_block = self.last_block, level
        if before is None:
            return
        level = max(level, before)              # what both blocks reached
        band = 1.0 + self.cfg.fast_band
        if self.floor is not None and t - self.fast_t > self.cfg.forget_s:
            self.floor = None
            self.fast.clear()
        if self.floor is None:
            self.floor = level
        elif level < self.floor:
            f, low = self.factor[self.layers], self.low[self.layers]
            if f > low:                         # the factor of this layer count was too high
                cut = max(level / self.floor, low / f)
                self.factor[self.layers] = f * cut
                level /= cut
                self.last_block /= cut
            self.floor = min(self.floor, level)
            self.fast = deque((x for x in self.fast if x <= self.floor * band), maxlen=self.cfg.fast_keep)
        if level <= self.floor * band:          # both blocks: one lucky block is no evidence
            self.fast.append(max(self.last_block, self.floor))
            self.fast_t = t
        elif not self.fast:
            self.fast.append(self.floor)
            self.fast_t = t

    def _base(self):
        """Baseline with the factor of the present layer count taken out."""
        if self.fast:
            return median(self.fast)
        if self.pending is not None or len(self.recent) < self.cfg.recent_min:
            return None
        return median([v for _, v in self.recent]) / self.factor[self.layers]

    # -- a changed number of layers ---------------------------------------------------------------
    def _relayer(self, layers):
        if self.pending is None:                # else: changed again before it settled
            slow = self._slow()
            self.pending = (slow, self.layers, self._base()) if slow is not None else None
        self.recent.clear()
        self.block.clear()
        self.block_t = self.last_block = None

    def _settle(self):
        slow, was, base = self.pending
        self.pending = None
        new = self.layers
        if not self.fast:                       # no block yet: the earlier samples were all we had
            self.fast.append(base)
            self.floor, self.fast_t = base, self.recent[-1][0]
        if new == was or self.low[new] != 1.0 or self.factor[new] != 1.0:
            return
        fixed = self.cfg.fixed_share_max
        full = self.factor[was] * (fixed * was / new + 1.0 - fixed)     # all the fixed cost allowed
        tol = self.cfg.layer_mix_tol
        low, high = min(self.factor[was], full) * (1.0 - tol), max(self.factor[was], full) * (1.0 + tol)
        ratio = median([v for _, v in self.recent]) / (base * slow)
        self.low[new] = low
        self.factor[new] = ratio if low <= ratio <= high else self.factor[was]

    # -- results --------------------------------------------------------------------------------
    def _window(self, t=None):
        if not self.recent:
            return []
        end = self.recent[-1][0] if t is None else t
        vals = [v for x, v in self.recent if x > end - self.cfg.recent_s]
        if len(vals) < self.cfg.recent_min:
            vals = [v for _, v in list(self.recent)[-self.cfg.recent_min:]]
        return vals

    def _slow(self):
        base, vals = self._base(), self._window()
        if base is None or len(vals) < self.cfg.recent_min:
            return None
        return median(vals) / (base * self.factor[self.layers])

    def ms_per_layer(self, t):
        if self.pending is not None:
            base, f = self.pending[2], self.factor[self.pending[1]]
        else:
            base, f = self._base(), self.factor.get(self.layers, 1.0)
        if base is None:
            return Measure(None)
        return Measure(base * f, max(0.0, t - (self.fast_t if self.fast_t is not None else t)), self.n)

    def slowdown(self, t):
        if self.pending is not None:            # too few samples since the layers changed
            return Measure(self.pending[0], max(0.0, t - self.recent[-1][0]), self.cfg.recent_min)
        s = self._slow()
        if s is None:
            return Measure(None)
        return Measure(s, max(0.0, t - self.recent[-1][0]), len(self._window()))


class Learner:
    """NodeSpeed per Mac, by the coordinator's clock.  The caller supplies the time of every sample and of
    every question.

    What the coordinator sees of a step on a slice, without asking the Mac:
      hot   the step before it had not come back when this one arrived: the time between the two answers.
            The GPU did not idle in between, so nothing but the step (and a pacing wait) is in it.
      cold  the Mac had nothing to do when it arrived: round trip minus link time.  It contains the slower
            start after idling, of a size nobody knows for this Mac.
    Speed is learned from hot steps only.  The slowest Mac of a chain always has them once two
    conversations run.  Cold steps only bound it: no Mac is slower than they are, and one is slow for sure
    if idling cannot explain them.  Otherwise the speed is reported as unknown."""

    def __init__(self, cfg):
        self.cfg, self.nodes = cfg, {}
        self.cold = {}                          # node -> (t, ms per layer) of the last cold sample
        self.starts = {}                        # node -> deque of how much slower the slow starts are at most, ms
        self.loose = {}                         # node -> deque of what cold steps prove at least

    def add(self, node, t, engine_ms, layers, active=1.0):
        self.nodes.setdefault(node, NodeSpeed(self.cfg)).add(t, engine_ms, layers, active)

    def benchmark(self, node, ms_per_layer, t=0.0):
        """A trial run timed by the coordinator (when the Mac was admitted)."""
        s = self.nodes.setdefault(node, NodeSpeed(self.cfg))
        if s.floor is None:
            s.floor, s.fast_t = ms_per_layer, t
            s.fast.append(ms_per_layer)
            s.n += 1

    def seen(self, node, t, layers, cold_ms=0.0, cold=0, hot_ms=0.0, hot=0, active=1.0, gap_ms=0.0):
        """Sums over a couple of seconds: `cold` steps that took cold_ms in all, `hot` ones hot_ms.
        gap_ms: how long the Mac had been idle before a cold step, on average."""
        if layers <= 0 or cold + hot <= 0:
            return
        c = self.cfg
        if hot >= c.hot_min:
            v = hot_ms / hot
            s = self.nodes.get(node)
            free = s is not None and (s._slow() or 9.0) <= 1.0 + c.fast_band      # an owner's job keeps the GPU awake
            if free and cold >= c.hot_min and gap_ms > c.slow_start_half_ms / 10:
                late = min(c.slow_start_most_ms, max(0.0, cold_ms / cold - v))
                self.starts.setdefault(node, deque(maxlen=c.fast_keep)).append(late * (1 + c.slow_start_half_ms / gap_ms))
            if cold and cold_ms / cold - v > c.slow_start_most_ms:
                # Answers held back and then sent together look like fast steps.  Together they still took
                # as long as they took.
                v = (hot_ms + cold_ms) / (hot + cold)
            self.add(node, t, v, layers, active)
        elif cold:
            v = cold_ms / cold
            self.cold[node] = (t, v / layers)
            self.loose.setdefault(node, deque(maxlen=c.block_min)).append((t, max(0.0, v - c.slow_start_most_ms) / layers))

    def slow_start(self, node):
        """ms; for NodeState.slow_start_ms.  Learned while a Mac has both kinds of steps."""
        x = self.starts.get(node, ())
        return Measure(median(x), 0.0, len(x), COORDINATOR) if x else Measure(None)

    def measures(self, node, t):
        """(ms_per_layer, slowdown) as Measures for a NodeState."""
        s = self.nodes.get(node)
        base, slow = (s.ms_per_layer(t), s.slowdown(t)) if s else (Measure(None), Measure(None))
        at, most = self.cold.get(node, (None, None))
        if at is not None and base.value and (slow.value is None or at > t - slow.age_s):
            if slow.value is not None:
                slow = replace(slow, value=min(slow.value, most / base.value))
            low = [v for x, v in self.loose[node] if x > t - self.cfg.recent_s]
            if len(low) >= self.cfg.recent_min and median(low) > base.value * (slow.value or 1.0):
                slow = Measure(median(low) / base.value, t - at, len(low))
        return replace(base, source=COORDINATOR), replace(slow, source=COORDINATOR)
