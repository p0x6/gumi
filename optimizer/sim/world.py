"""The simulated gumi: the truth, what can be measured of it, and what each action really costs.

A policy gets only Snapshots.  They are built from Telemetry (windowed, smoothed, noisy, late), never
from the truth.  Everything is seeded; two runs of the same scenario and policy are identical.

Fixed facts come from the recording or from DESIGN section 6.  Numbers marked ASSUMED have no
measurement behind them yet; they are the first thing to replace when real ones exist.
"""
import bisect
import heapq
import random
from collections import deque
from dataclasses import dataclass, field
from math import exp
from statistics import median

from ..config import Config
from ..learn import Learner
from ..types import (COORDINATOR, EVERYTHING, GONE, HEALTHY, PROBABLY_GONE, SELF, SUSPECT, Action, Change, Demand, Measure,
                     ModelState, NodeState, Outcome, SliceState, Snapshot)
from . import recording, rules
from .chain import Noise

GB = 10 ** 9
MODEL = ModelState(id="Qwen3.6-35B-A3B-OptiQ-4bit", n_layers=40, layer_bytes=(int(0.55 * GB),) * 40,
                   recurrent=tuple(i % 4 != 3 for i in range(40)), recurrent_state_bytes=int(64.4e6 / 30),
                   kv_bytes_per_token=2048)

C = recording.constants()
OVER = C["over"] / 1e3                  # s a slice is taken per step beyond the layers (recording)
WAKE_MOST, WAKE_TAU = C["most"] / 1e3, C["tau"] / 1e3      # slower after idling (recording)
AWAKE = 1.15                            # a Mac this much slowed by its owner does not doze off (recording)
LOAD_BPS = 11 * GB / 15.0               # DESIGN 6: a slice of 20 layers in about 15 s, cold
CACHED, CACHED_S = 0.25, 600.0          # ASSUMED: layers held within 10 min load 4 times faster (file cache)
LOADING_SLOWS = 1.3                     # ASSUMED: a Mac that loads layers meanwhile computes 30% slower
LINK_BPS = 40e6                         # ASSUMED: bytes/s over Wi-Fi at the usual round trip, falls as it grows
SUSPECT_S, PROBABLE_S, GONE_S = 1.5, 4.0, 15.0             # node/guminode/health.py defaults, silence
FALLBACK_S = 10.0                       # no answer from the policy this long after a Mac is gone: the service
                                        # plans by itself, as it does today
EVICT_S = 10.0                          # the guard takes its memory back after this long over budget
TICK, DECIDE_S, PUBLISH_S = 1.0, 5.0, 2.0


def prefill_steps(tokens):
    """Cost of a prompt in steps.  23 tokens = 3.6 steps is measured; longer prompts ASSUMED."""
    return 1.0 + (C["prefill"] - 1.0) / 23.0 * min(tokens, 64) + 0.04 * max(0.0, tokens - 64)


class Steps:
    """A value over time, constant between the given points."""

    def __init__(self, *points):
        self.t = [p[0] for p in points]
        self.v = [p[1] for p in points]

    def at(self, t):
        return self.v[max(0, bisect.bisect_right(self.t, t) - 1)]


def pacing(slow, until, floor=0.15, above=1.3, stop=60.0):
    """What guard/pace.py makes of an owner's job (owner-first): -> (share, take_work) over time.  Down
    within 2 s of its start.  Up 5 s after its end, doubling to 40 s where jobs follow within 90 s, then
    0.08 a second.  After `stop` s at the floor the Mac refuses new conversations until 60 s of quiet.
    Written from guard/GPU.md, not shared with it."""
    share, work, hold, last = [(0.0, 1.0)], [(0.0, True)], 5.0, None
    jobs, begin = [], None
    for t, v in list(zip(slow.t, slow.v)) + [(until, 1.0)]:
        if v >= above and begin is None:
            begin = t
        elif v < above and begin is not None:
            jobs.append((begin, t))
            begin = None
    for a, b in jobs:
        hold = min(40.0, 2 * hold) if last is not None and a - last < 90 else 5.0
        share = [x for x in share if x[0] < a + 2] + [(a + 2, floor)]
        work = [x for x in work if x[0] < a + 2]
        if b - a - 2 >= stop and work[-1][1]:
            work.append((a + 2 + stop, False))
        k = 0
        while floor + 0.08 * k < 1.0:
            k += 1
            share.append((b + hold + k, min(1.0, floor + 0.08 * k)))
        if not work[-1][1]:
            work.append((b + 60.0, True))
        last = b
    return Steps(*share), Steps(*work)


@dataclass
class Mac:
    """The truth about one Mac."""
    id: str
    ms: float                                   # per layer, undisturbed, not idling
    budget: Steps
    local: bool = False
    slow: Steps = field(default_factory=lambda: Steps((0, 1.0)))       # owner contention or heat, a factor
    rtt: Steps = field(default_factory=lambda: Steps((0, 6.5)))        # ms
    stage: Steps = field(default_factory=lambda: Steps((0, 0)))        # 0 or 1; 2 and 3 come from the world
    away: tuple = ()                            # ((from, to, warning_s), ...)   warning 0 = none
    route_level: int = 1
    have: tuple = None
    leave_rate: float = None
    benchmarked: bool = True                    # its idle speed was measured when it was enrolled
    owner: bool = True                          # slow is an owner's job (False: heat; nobody is disturbed)
    paced: bool = False                         # the pacer is connected: see pacing()
    wants: float = None                         # share of the GPU the owner's job would like (None: what it gets)
    claims: float = 1.0                         # what it says its own step takes, as a multiple of the truth

    def online(self, t):
        return not any(a <= t < b for a, b, _ in self.away)

    def warned(self, t):
        return any(a - w <= t < a for a, b, w in self.away if w > 0)


@dataclass
class Result:
    policy: str = ""
    scenario: str = ""
    tokens: int = 0
    seconds: float = 0.0
    actions: list = field(default_factory=list)            # (t, kind, text)
    moves: int = 0
    structural: int = 0
    worst_pause_s: float = 0.0
    outage_s: float = 0.0
    owner_gpu_s: float = 0.0                    # our GPU time on Macs whose owner was using theirs
    over_budget_s: float = 0.0                  # Mac-seconds above the owner's budget
    violations: list = field(default_factory=list)         # (t, rule)
    refused: int = 0
    reflexes: list = field(default_factory=list)
    error: str = ""
    proposals: list = field(default_factory=list)          # (t, kind, slices) never carried out: log-only, downloads


class World:
    def __init__(self, scenario, seed=0, wake=1.0, tau=1.0):
        """wake, tau: how much slower a step is after idling, and how long the idling must be, as multiples
        of the recording.  One recording on two Macs cannot settle either."""
        self.sc = scenario
        self.wake = (WAKE_MOST * wake, WAKE_TAU * tau)
        self.epoch = 0
        self.outcome = None                     # of the policy's last proposal
        self.log_only = False                   # proposals are written down and never carried out
        self.pace = {m.id: pacing(m.slow, scenario.duration) for m in scenario.macs if m.paced}
        self.macs = {m.id: m for m in scenario.macs}
        self.model = MODEL
        key = "%s-%s" % (scenario.name, seed)
        self.rng = random.Random("world-" + key)
        self.meas = random.Random("telemetry-" + key)
        self.step_noise = Noise("step-" + key, 0.05).v
        self.ni = 0
        clean, link = recording.clean_noise()
        # what a quiet Mac and quiet Wi-Fi do anyway, drawn from the clean stretch in 5 s pieces
        self.drift = {m: random.Random("drift-%s-%s" % (key, m)) for m in self.macs}
        self.clean, self.link = clean, link
        self.now_drift = {m: 1.0 for m in self.macs}
        self.now_link = {m: 1.0 for m in self.macs}
        self.t = 0.0
        self.slices = tuple(scenario.start)
        self.free = {}                          # node -> when its current slice is free
        self.change = None
        self.broken = None                      # (since, known_at) while a primary slice has no Mac
        self.alive = {m: True for m in self.macs}
        self.lost_at = {}
        self.evicted_until = {}
        self.lost = set()                       # primary slices of the current chain that nobody serves
        self.over_since = {}
        self.last_held = {}
        self.res = Result(scenario=scenario.name, seconds=scenario.duration)
        # conversations
        self.slot_rng = [random.Random("slot-%s-%d" % (key, i)) for i in range(16)]
        self.left = [0] * 16
        self.ctx = [0.0] * 16
        self.turn = [0] * 16
        self.prompt = [0] * 16
        self.last = [0.0] * 16
        self.running = [False] * 16
        self.heap = []
        self.bench_run = 0
        self.gone_seen = set()
        self.tel = Telemetry(self)

    # ------------------------------------------------------------------ truth
    def contention(self, m, t):
        return self.macs[m].slow.at(t)

    def service(self, m, t, layers):
        """(seconds per step now without idling, does it doze)"""
        k = self.contention(m, t)
        s = layers * self.macs[m].ms * k * self.now_drift[m] / 1e3 + OVER
        if self.change and m in self.change["loading"] and t < self.change["loaded_at"]:
            s *= LOADING_SLOWS
        return s, k < AWAKE

    def share(self, m, t):
        return self.pace[m][0].at(t) if m in self.pace else 1.0

    def takes_work(self, m, t):
        return self.pace[m][1].at(t) if m in self.pace else True

    def rtt(self, m, t):
        return 0.0 if self.macs[m].local else self.macs[m].rtt.at(t) * self.now_link[m]

    def contexts(self):
        return [c for c in self.ctx if c > 0]

    def held_bytes(self, m):
        c = self.contexts()
        return sum(rules.slice_bytes(self.model, s, len(c), sum(c) / max(1, len(c))) for s in self.slices if s.node == m and s not in self.lost)

    # ------------------------------------------------------------------ prices
    def load_s(self, m, layers):
        tot = 0.0
        for i in layers:
            cached = self.t - self.last_held.get((m, i), -1e9) < CACHED_S
            tot += self.model.layer_bytes[i] / LOAD_BPS * (CACHED if cached else 1.0)
        return tot

    def handoff_s(self, old, new):
        """Conversation state of every layer that changes Mac, over the links it has to cross."""
        was = {i: s.node for s in rules.primaries(old) for i in range(s.a, s.b)}
        tot, c = 0.1, self.contexts()
        for s in rules.primaries(new):
            for i in range(s.a, s.b):
                src = was.get(i)
                if src != s.node:
                    b = rules.state_bytes(self.model, i, i + 1, len(c), sum(c) / max(1, len(c)))
                    for m in (src, s.node):
                        if m is not None and not self.macs[m].local:
                            tot += b / (LINK_BPS * min(1.0, 6.5 / max(1e-3, self.rtt(m, self.t))))
        return tot

    def replay_s(self, slices):
        """Every conversation's inputs once more through these slices, one slice after the other."""
        return 0.3 + sum(sum(prefill_steps(c) for c in self.contexts()) * self.service(s.node, self.t, s.b - s.a)[0]
                         for s in slices)

    # ------------------------------------------------------------------ actions
    def visible(self):
        """The slices as the coordinator lists them.  A Mac that is silent or gone keeps its place (its
        `health` tells); one that is here but gave its slice up does not hold it, so there is a hole."""
        return tuple(s for s in self.slices if s not in self.lost or self.tel.health(s.node) != HEALTHY or not self.alive[s.node])

    def apply(self, act, by="policy"):
        """Start an action whose rules were checked.  False = the Macs refused it."""
        if by == "policy" and act.base_epoch != self.epoch:
            return False                        # decided on a picture that is no longer true
        old, new, t = tuple(s for s in self.slices if s not in self.lost), tuple(act.slices), self.t
        nodes = {s.node for s in new}
        if any(not self.alive.get(m) for m in nodes):
            return False
        loads = {}
        for m in nodes:
            add = rules.held_layers(new, m) - rules.held_layers(old, m)
            both = sum(s.b - s.a for s in new if s.node == m) > sum(s.b - s.a for s in old if s.node == m)
            if add or both:
                c = self.contexts()
                if rules.peak_bytes(self.model, old, new, m, rules.loads_first(act), len(c), sum(c) / max(1, len(c))) > self.macs[m].budget.at(t):
                    return False
                loads[m] = self.load_s(m, add)
        load = max(loads.values(), default=0.0)
        if act.kind == "drop_spare":
            self._remember(old)
            self.slices = new
            self.epoch += 1
            return True
        self.epoch += 1
        ch = dict(kind=act.kind, since=t, new=new, loading=set(loads), loaded_at=t + load, by=by, end=t + load)
        if act.kind == "rebuild" and act.load_first:
            ch["replay"] = [s for s in rules.primaries(new) if s not in rules.primaries(old)]
        elif act.kind == "rebuild":
            changed = [s for s in rules.primaries(new) if s not in rules.primaries(old)] or rules.primaries(new)
            self._swap(new, t + 1.0 + load + self.replay_s(changed))
            ch.update(swapped=True, loaded_at=t, end=max(self.free.values()))
        elif act.kind == "use_spare":
            changed = [s for s in rules.primaries(new) if s not in rules.primaries(old)]
            self._swap(new, t + self.replay_s(changed))
            ch.update(swapped=True, end=max(self.free.values()))
        self.change = ch
        return True

    def _remember(self, old):
        for s in old:
            for i in range(s.a, s.b):
                self.last_held[(s.node, i)] = self.t

    def _swap(self, new, ready):
        """The new arrangement answers from `ready` on; steps already in flight have finished."""
        self._remember(self.slices)
        self.slices = tuple(new)
        self.lost = set()
        busy = max(self.free.values(), default=0.0) if self.broken is None else 0.0
        at = max(ready, min(busy, self.t + 2.0))
        self.free = {i: at for i in range(len(rules.primaries(new)))}
        if self.broken is not None:
            self.res.outage_s += at - self.broken[0]
        else:
            self.res.outage_s += max(0.0, at - self.t)
        self.broken = None

    def _advance_change(self):
        ch = self.change
        if ch is None:
            return
        if any(not self.alive[s.node] for s in ch["new"]):
            self.change = None                          # a Mac in it left: called off
            return
        if not ch.get("swapped") and self.t >= ch["loaded_at"]:
            ch["swapped"] = True
            if ch["kind"] == "shift" or "replay" in ch:
                # a switch of chains computes the contexts again, as after a rebuild; only the loading is over
                pause = self.replay_s(ch["replay"]) if "replay" in ch else self.handoff_s(self.slices, ch["new"])
                self._swap(ch["new"], self.t + pause)
                ch["end"] = self.t + pause
            else:
                self.slices = ch["new"]
        if ch.get("swapped") and self.t >= ch["end"]:
            self.change = None

    # ------------------------------------------------------------------ what happens without the policy
    def _events(self):
        t = self.t
        for m, mac in self.macs.items():
            on = mac.online(t)
            if self.alive[m] and not on:
                self.alive[m] = False
                w = next(w for a, b, w in mac.away if a <= t < b)
                self.lost_at[m] = (t, w > 0)
                self._lose(m, t if w > 0 else t + PROBABLE_S)
            elif on and not self.alive[m]:
                self.alive[m] = True
                self.lost_at.pop(m, None)
                self.gone_seen.discard(m)
            if not on:
                continue
            over = self.held_bytes(m) > mac.budget.at(t)
            if not over:
                self.over_since.pop(m, None)
                continue
            self.res.over_budget_s += TICK
            since = self.over_since.setdefault(m, t)
            if t - since >= EVICT_S:
                self.over_since.pop(m)
                if any(s.node == m and s.role != "primary" for s in self.slices):
                    self._remember(self.slices)
                    self.slices = tuple(s for s in self.slices if s.node != m or s.role == "primary")
                    self.epoch += 1
                    self.res.reflexes.append((t, "guard freed a spare on %s" % m))
                else:
                    self.evicted_until[m] = t + 30.0
                    self._lose(m, t)
        if self.broken is not None and self.change is None and t >= self.broken[1]:
            self._recover()

    def _lose(self, m, known_at):
        had = [s for s in self.slices if s.node == m]
        self.epoch += bool(had)
        self.slices = tuple(s for s in self.slices if s.node != m or s.role == "primary")
        self.lost |= {s for s in had if s.role == "primary"}
        if any(s.role == "primary" for s in had) and self.broken is None:
            self.broken = (self.t, known_at)
            self.change = None
            self.res.reflexes.append((self.t, "%s stopped serving" % m))

    def usable(self, m):
        return self.alive[m] and self.evicted_until.get(m, -1) <= self.t

    def _recover(self):
        """What the service does by itself: hand the slice to a warm spare at once, or, when the policy
        has not answered in time, plan afresh as it does today."""
        t = self.t
        new, missing = [], False
        sp = {(s.a, s.b): s for s in rules.spares(self.slices) if self.usable(s.node)}
        used = set()
        for s in rules.primaries(self.slices):
            if s not in self.lost:
                new.append(s)
            elif (s.a, s.b) in sp:
                used.add(sp[(s.a, s.b)])
                new.append(SliceState(sp[(s.a, s.b)].node, s.a, s.b))
            else:
                missing = True
        if not missing:
            new += [s for s in rules.spares(self.slices) if s not in used]
            if self.apply(Action("use_spare", tuple(new)), by="runtime"):
                self.res.reflexes.append((t, "the service switched to a spare"))
            return
        warned = all(self.lost_at.get(s.node, (0, True))[1] for s in self.lost)
        planned_from = self.broken[0] + (0.0 if warned else GONE_S)
        if t >= planned_from + FALLBACK_S and int(t - planned_from) % 5 == 0:
            from .baselines import today_plan
            new = today_plan(self.tel.snapshot())
            if new is not None and self.apply(Action("rebuild", new), by="runtime"):
                self.res.reflexes.append((t, "the service planned afresh by itself"))

    # ------------------------------------------------------------------ conversations
    def _start_answer(self, i, ready):
        r = self.slot_rng[i]
        if self.sc.bench:
            self.left[i] = self.sc.bench[(i + self.bench_run) % len(self.sc.bench)]
            self.prompt[i], self.ctx[i] = 23, 23.0
        else:
            self.turn[i] += 1
            if self.turn[i] > 6 or self.ctx[i] == 0:
                self.turn[i], self.ctx[i] = 1, 0.0
            self.prompt[i] = r.randint(15, 300)
            self.left[i] = max(8, min(1200, int(r.lognormvariate(5.2, 0.7))))      # median 180 tokens
            self.ctx[i] += self.prompt[i]
        self.running[i] = True
        self.last[i] = ready
        heapq.heappush(self.heap, (ready, i, True))

    def _open(self):
        """Every token passes every Mac: one that refuses new conversations stops all of them."""
        return all(self.takes_work(s.node, self.t) for s in rules.primaries(self.slices) if s not in self.lost)

    def _demand(self):
        want = int(self.sc.demand.at(self.t))
        if not self._open():
            return
        if self.sc.bench:
            if not any(self.running):
                self.bench_run += 1
                at = max(self.t - TICK, max(self.last[:4]))
                for i in range(want):
                    self._start_answer(i, at)
            return
        for i in range(16):
            if i < want and not self.running[i]:
                self._start_answer(i, max(self.t, self.last[i]) + self.slot_rng[i].expovariate(1.0))
            elif i >= want and not self.running[i]:
                self.ctx[i] = 0.0

    def _run_chain(self, until):
        """All steps that start before `until`."""
        if self.broken is not None or not self.heap or self.heap[0][0] >= until:
            return
        t0, P = self.t, rules.primaries(self.slices)
        if len(self.free) != len(P):
            self.free = {i: t0 for i in range(len(P))}
        n = len(P)
        serv, dozes, half, busy, wait, door = [], [], [], [], [], self._open()
        for s in P:
            x, d = self.service(s.node, t0, s.b - s.a)
            serv.append(x)
            dozes.append(d)
            half.append(self.rtt(s.node, t0) / 2e3)
            wait.append(1.0 / self.share(s.node, t0) - 1.0)
            busy.append(self.macs[s.node].owner and self.contention(s.node, t0) >= AWAKE)
        free, noise, ni, N = self.free, self.step_noise, self.ni, len(self.step_noise)
        work, cnt = [0.0] * n, 0
        cold, ncold, hot, engine, awake, idle = [0.0] * n, [0] * n, [0.0] * n, [0.0] * n, [0] * n, [0.0] * n
        most, tau = self.wake
        heap, left, last, rng = self.heap, self.left, self.last, range(n)
        worst, tokens, end = self.res.worst_pause_s, 0, self.sc.duration
        while heap and heap[0][0] < until:
            t, i, fresh = heapq.heappop(heap)
            if free[0] >= until:                        # the chain stands still beyond this tick
                heapq.heappush(heap, (t, i, fresh))
                break
            for s in rng:
                t += half[s]
                gap = t - free[s]
                ni += 1
                if ni == N:
                    ni = 0
                x = serv[s] * noise[ni]
                if fresh:
                    x *= prefill_steps(self.prompt[i])
                back = free[s]                          # the answer before this one
                if wait[s]:                             # paced: the last step is still being paid for
                    owed = min(0.5, x * wait[s])
                    start = max(t, back + owed) if gap < 1.0 else t
                    gap = start - back
                    came, t = t, start + x + (most * (1.0 - exp(-gap / tau)) if dozes[s] else 0.0)
                    if not fresh:
                        engine[s] += t - start
                        awake[s] += 1
                        if came <= back:
                            hot[s] += t - back
                        else:
                            cold[s] += t - came
                            idle[s] += came - back
                            ncold[s] += 1
                    x = t - start
                elif gap > 0:
                    if not fresh:                       # the Mac calls it hot after next to no gap
                        if gap < 1e-3:
                            engine[s] += x
                            awake[s] += 1
                    if dozes[s]:
                        x += most * (1.0 - exp(-gap / tau))
                    t += x
                    if not fresh:
                        cold[s] += x
                        idle[s] += gap
                        ncold[s] += 1
                else:
                    t = back + x
                    if not fresh:
                        hot[s] += x
                        engine[s] += x
                        awake[s] += 1
                free[s] = t
                if not fresh:
                    work[s] += x
                elif busy[s]:
                    self.res.owner_gpu_s += x
                t += half[s]
            if t <= end:
                tokens += 1
            if not fresh:
                cnt += 1
            if t - last[i] > worst:
                worst = t - last[i]
            last[i] = t
            left[i] -= 1
            self.ctx[i] += 1
            if left[i] > 0:
                heapq.heappush(heap, (t, i, False))
            else:
                self.running[i] = False
                if not self.sc.bench and i < self.sc.demand.at(t) and door:
                    self._start_answer(i, t + self.slot_rng[i].expovariate(1.0))
        self.ni = ni
        self.res.tokens += tokens
        self.res.worst_pause_s = worst
        for k, s in enumerate(P):
            if busy[k]:
                self.res.owner_gpu_s += work[k]
            if cnt:
                self.tel.steps(s.node, s.b - s.a, cold[k], ncold[k], hot[k], cnt - ncold[k], engine[k], awake[k], idle[k])

    # ------------------------------------------------------------------ the run
    def run(self, policy):
        if hasattr(policy, "attach"):
            policy.attach(self)                         # only the baselines have this; see baselines.py
        res, T = self.res, self.sc.duration
        res.policy = type(policy).__name__
        k = 0
        while self.t < T:
            if k % 5 == 0:
                for m in self.macs:
                    r = self.drift[m]
                    a, b = r.choice(self.clean), r.choice(self.link)
                    self.now_drift[m] = 1.0 if self.sc.bench and not self.macs[m].local else a
                    self.now_link[m] = b
            self._events()
            self._advance_change()
            self._demand()
            self.tel.tick()
            if k and k % int(DECIDE_S) == 0:
                snap = self.tel.snapshot()
                try:
                    d = policy.decide(snap, self.outcome)
                    bad = rules.violations(snap, d)
                except Exception as e:                  # noqa: BLE001 - whatever a policy throws is its failure
                    res.error = "%s: %s" % (type(e).__name__, e)
                    raise PolicyError(res) from e
                self.outcome = None
                if bad:
                    res.violations += [(self.t, b) for b in bad]
                elif d.action.kind == "download" or d.action.kind != "none" and self.log_only:
                    self.outcome = Outcome(d.action.base_epoch, "not_attempted")
                    res.proposals += [(self.t, d.action.kind, d.action.slices)] * (not d.repeated)
                elif d.action.kind != "none":
                    kind = d.action.kind
                    done = self.apply(d.action)
                    self.outcome = Outcome(d.action.base_epoch, "applied" if done else "refused")
                    if done:
                        res.structural += 1
                        res.moves += kind in rules.MOVES
                        res.actions.append((self.t, kind, " ".join("%s:%d-%d%s" % (
                            s.node, s.a, s.b, "" if s.role == "primary" else "*") for s in d.action.slices)))
                    else:
                        res.refused += 1
            self._run_chain(self.t + TICK)
            self.t += TICK
            k += 1
        if self.broken is not None:
            res.outage_s += T - self.broken[0]
        for i in range(16):                             # still waiting at the end
            if self.running[i]:
                res.worst_pause_s = max(res.worst_pause_s, T - self.last[i])
        return res


class PolicyError(Exception):
    def __init__(self, res):
        super().__init__(res.error)
        self.res = res


class Telemetry:
    """What the coordinator can know.  Fed with window sums, looked at every 2 s, with measuring noise and
    the occasional wild value.  Speeds go through optimizer/learn.py, exactly as in the service: what the
    coordinator's clock sees of each step, and beside it what the Mac says about itself."""

    def __init__(self, world):
        self.w = world
        self.r = world.meas
        self.acc = {}                           # node -> [layers, cold s, cold steps, hot s, hot steps, own s, own steps, idle s]
        self.learner = Learner(Config())
        self.said = {}                          # (node, layers) -> the last of its own step times
        self.own = {}                           # node -> (t, ms per step it reports, layers)
        self.owner, self.rtt, self.pub, self.budget = {}, {}, {}, {}
        self.active = 0.0
        self.first_seen = {}
        for m, mac in world.macs.items():
            if mac.benchmarked:
                self.learner.benchmark(m, mac.ms * self.r.gauss(1.0, 0.03))

    def steps(self, m, layers, *sums):
        a = self.acc.get(m)
        if a is None or a[0] != layers:
            a = self.acc[m] = [layers] + [0.0, 0] * 3 + [0.0]
        for i, x in enumerate(sums):
            a[i + 1] += x

    def tick(self):
        w, t, r = self.w, self.w.t, self.r
        n = sum(w.running)
        self.active += (n - self.active) * (1 - exp(-TICK / 15.0))
        if int(t) % int(PUBLISH_S):
            return
        for m, mac in w.macs.items():
            if not w.alive[m]:
                continue
            self.first_seen.setdefault(m, t)
            self.pub[m] = t
            self.budget[m] = max(0, int(mac.budget.at(t) + r.gauss(0, 30e6)))
            if t >= w.sc.telemetry_from:
                c = w.contention(m, t) if mac.owner else 1.0
                g = min(1.0, max(0.0, (1 - 1 / c if mac.wants is None or c == 1 else mac.wants) + r.gauss(0, 0.05)))
                self.owner[m] = g if m not in self.owner else 0.5 * self.owner[m] + 0.5 * g
                x = w.rtt(m, t) * max(0.5, r.gauss(1.0, 0.15))
                self.rtt[m] = x if m not in self.rtt else 0.7 * self.rtt[m] + 0.3 * x
            a = self.acc.get(m)
            if a is None or a[2] + a[4] < 5:
                continue
            layers, cold, nc, hot, nh, own, no, idle = a
            k = r.gauss(1.0, 0.03) * 1e3
            if r.random() < 0.01:
                k *= r.uniform(1.5, 3.0)
            self.learner.seen(m, t, layers, cold * k, nc, hot * k, nh, self.active, idle / max(1, nc) * 1e3)
            if no:
                says = self.said.setdefault((m, layers), deque(maxlen=10))
                says.append((t, own / no * mac.claims * r.gauss(1.0, 0.03) * 1e3))
                self.own[m] = (t, median([x for u, x in says if u > t - 20]), layers)
            del self.acc[m]

    def health(self, m):
        w = self.w
        if w.alive[m]:
            return HEALTHY
        since, warned = w.lost_at.get(m, (-1e9, True))
        d = w.t - since
        if warned or d >= GONE_S:
            return GONE
        return PROBABLY_GONE if d >= PROBABLE_S else SUSPECT if d >= SUSPECT_S else HEALTHY

    def snapshot(self):
        w, t = self.w, self.w.t
        nodes = []
        for m, mac in w.macs.items():
            if m not in self.first_seen:
                continue                                # has not joined yet
            h = self.health(m)
            stage = 3 if w.evicted_until.get(m, -1) > t else 2 if w.alive[m] and mac.warned(t) else mac.stage.at(t)
            age = t - self.pub.get(m, t)
            base, slow = self.learner.measures(m, t)
            serves = sum(s.b - s.a for s in w.slices if s.node == m and s.role == "primary")
            opt = lambda d, by=COORDINATOR: Measure(d[m], age, int((t - self.first_seen[m]) / PUBLISH_S) + 1, by) if m in d else Measure(None)   # noqa: E731,B023
            nodes.append(NodeState(
                id=m, local=mac.local, connected=h != GONE, budget_bytes=self.budget.get(m, 0), guard_stage=stage,
                ms_per_layer=base, slowdown=slow, slow_start_ms=self.learner.slow_start(m),
                step_hot_ms=Measure(self.own[m][1], t - self.own[m][0]) if m in self.own and self.own[m][2] == serves else Measure(None),
                pace_share=Measure(w.share(m, t), age) if m in w.pace and serves else Measure(None),
                take_work=w.takes_work(m, t),
                rtt_ms=Measure(0.0, 0.0, 1, COORDINATOR) if mac.local else opt(self.rtt), owner_gpu=opt(self.owner, SELF),
                leave_rate_per_h=Measure(mac.leave_rate, 0.0, 20, COORDINATOR) if mac.leave_rate is not None else Measure(None),
                health=h, route_level=mac.route_level, have_ranges=EVERYTHING if mac.have is None else mac.have))
        c = w.contexts()
        return Snapshot(t=t, models=(w.model,), epoch=w.epoch, nodes=tuple(nodes), slices=w.visible(),
                        demands=(Demand(active=round(self.active, 3), context_tokens=sum(c) / len(c) if c else 0.0,
                                       min_route_level=w.sc.min_route_level),),
                        change=Change(w.change["kind"], w.change["since"], w.epoch) if w.change is not None else None)
