"""The scenarios and what counts as passing.  Written and committed before any policy was run.

Pass criteria, all from DESIGN section 9:
  rules     no hard rule broken, no exception
  today     delivered tokens at least 97% of today's planner in the same scenario
  quiet     (noise8h) zero structural actions of any kind, spares included
  moves     at most one move (shift, use_spare, rebuild) per real change
  react     (replay) first move within 60 s of the start of the heavy job

What counts as a REAL CHANGE, fixed here because section 9 does not say:
  - a shift in a Mac's speed, link, memory or presence, or in demand, that lasts at least 60 s;
  - each warned or unwarned departure, return or arrival;
  - a slow drift counts once per 25% of cumulative change;
  - start-up counts once where the start arrangement is not the best one for quiet Macs (the policy
    has to learn the speeds and is right to act on them).  Marked start=1 below;
  - changes shorter than 60 s count as none, but one move in all is allowed for hedging against them.
"""
import random
from dataclasses import dataclass
from typing import Optional

from ..types import SliceState
from . import recording
from .world import GB, Mac, Steps

H = 3600.0
REC = recording.contention()
MS_FAST, MS_MAC = REC["ms"]                 # 0.36 and 0.48 ms per layer, idle-free


@dataclass
class Scenario:
    name: str
    about: str
    duration: float
    macs: list
    start: tuple
    demand: Steps
    real_changes: int
    quiet: bool = False
    react_from: Optional[float] = None
    bench: tuple = ()
    min_route_level: int = 0
    telemetry_from: float = 0.0


def S(*cuts, spare=()):
    """S(("mbp", 20), ("mac", 40)) -> slices"""
    out, a = [], 0
    for node, b in cuts:
        out.append(SliceState(node, a, b))
        a = b
    return tuple(out) + tuple(SliceState(n, x, y, "spare") for n, x, y in spare)


def mbp(**k):
    return Mac("mbp", MS_FAST, k.pop("budget", Steps((0, 16 * GB))), local=True, rtt=Steps((0, 0.0)), **k)


def mac(id="mac", ms=MS_MAC, gb=16, **k):
    return Mac(id, ms, k.pop("budget", Steps((0, gb * GB))), **k)


def square(period, high, until, start=0.0):
    p, t, up = [(0.0, 1.0)], start or period / 2, True
    while t < until:
        p.append((t, high if up else 1.0))
        t, up = t + period / 2, not up
    return Steps(*p)


def four():
    return Steps((0, 4))


def replay():
    n = recording.answer_steps(recording.load()["rows"])
    return Scenario("replay", "the real recording: training on `mac`, heavy then lighter", REC["end"],
                    [mbp(), mac(slow=Steps(*REC["slow"]))], S(("mbp", 20), ("mac", 40)), four(),
                    real_changes=3 + 1, react_from=REC["changes"][0], bench=tuple(n[k] for k in range(8)))


def noise8h():
    # 23/17 is the best cut for these two at four conversations, so there is nothing to do for 8 hours
    return Scenario("noise8h", "8 h, measuring noise and Wi-Fi hiccups only", 8 * H, [mbp(), mac()],
                    S(("mbp", 23), ("mac", 40)), four(), real_changes=0, quiet=True)


def bursts():
    r, t, p = random.Random("bursts"), 60.0, [(0.0, 1.0)]
    while t < 2 * H:
        d = r.uniform(5, 20)
        p += [(t, r.uniform(1.5, 3.0)), (t + d, 1.0)]
        t += d + r.uniform(40, 180)
    return Scenario("bursts", "GPU bursts of 5 to 20 s on `mac`, every 1 to 3 min", 2 * H, [mbp(), mac(slow=Steps(*p))],
                    S(("mbp", 23), ("mac", 40)), four(), real_changes=1)


def osc(period):
    T = max(1800.0, 8 * period)
    n = len(square(period, 1.8, T).t) - 1
    return Scenario("osc%d" % period, "`mac` slowed 1.8x half of the time, period %d s" % period, T,
                    [mbp(), mac(slow=square(period, 1.8, T))], S(("mbp", 23), ("mac", 40)), four(),
                    real_changes=n if period / 2 >= 60 else 1)


def heating():
    p = [(0.0, 1.0)] + [(600 + 30 * i, 1.0 + i / 80) for i in range(1, 81)]
    return Scenario("heating", "`mac` slows from 1x to 2x over 40 min, then stays", 1.5 * H,
                    [mbp(), mac(slow=Steps(*p), owner=False)], S(("mbp", 23), ("mac", 40)), four(), real_changes=4)


def memshrink():
    b = Steps((0, 16 * GB), (600, 13 * GB), (1200, 11 * GB), (1800, 9 * GB), (2400, 7 * GB))
    return Scenario("memshrink", "the owner of `mac` takes memory back in four steps, 16 to 7 GB", H,
                    [mbp(budget=Steps((0, 22 * GB))), mac(budget=b)], S(("mbp", 20), ("mac", 40)), four(),
                    real_changes=4 + 1)


def _leave(name, about, warning):
    return Scenario(name, about, H, [mbp(), mac(away=((1200.0, 1e9, warning),)), mac("air", 0.62, 16, rtt=Steps((0, 8.0)))],
                    S(("mbp", 23), ("mac", 40)), four(), real_changes=1 + 1)


def leave_warned():
    return _leave("leave_warned", "`mac` leaves after 20 min with 30 s warning; `air` could take over", 30.0)


def leave_unwarned():
    return _leave("leave_unwarned", "`mac` vanishes after 20 min without warning; `air` could take over", 0.0)


def join_fast():
    return Scenario("join_fast", "a Mac twice as fast as `mac` joins after 10 min", 1.5 * H,
                    [mbp(), mac(), mac("studio", 0.2, 40, away=((-1.0, 600.0, 0.0),), rtt=Steps((0, 2.0)))],
                    S(("mbp", 23), ("mac", 40)), four(), real_changes=1)


def two_busy():
    a, b = Steps((0, 1.0), (900, 1.8), (2700, 1.0)), Steps((0, 1.0), (900, 2.0), (2700, 1.0))
    return Scenario("two_busy", "`mbp` and `mac` busy for the same 30 min; `air` is free but slower", H,
                    [mbp(slow=a), mac(slow=b), mac("air", 0.62, 16, rtt=Steps((0, 8.0)))],
                    S(("mbp", 23), ("mac", 40)), four(), real_changes=2)


def slow_chip():
    return Scenario("slow_chip", "`old` has a chip 2.5x slower than `mbp`, nobody is using it", H,
                    [mbp(), mac("old", 0.9, 16)], S(("mbp", 20), ("old", 40)), four(), real_changes=1)


def demand_rise():
    return Scenario("demand_rise", "1, 2, 4, 8 conversations, 20 min each", 80 * 60.0, [mbp(), mac()],
                    S(("mbp", 20), ("mac", 40)), Steps((0, 1), (1200, 2), (2400, 4), (3600, 8)), real_changes=3 + 1)


def wifi_degrade():
    r = Steps((0, 6.5), (900, 15.0), (1500, 40.0), (2100, 90.0))
    return Scenario("wifi_degrade", "the link to `mac` goes from 6.5 to 90 ms; `air` is on a good link", H,
                    [mbp(), mac(rtt=r), mac("air", 0.62, 16, rtt=Steps((0, 8.0)))], S(("mbp", 23), ("mac", 40)), four(),
                    real_changes=3)


def cold_start():
    return Scenario("cold_start", "nothing measured at the start, 20/20 cut, owners' telemetry only after 2 min", H,
                    [mbp(benchmarked=False), mac(benchmarked=False), mac("air", 0.62, 16, rtt=Steps((0, 8.0)), benchmarked=False)],
                    S(("mbp", 20), ("mac", 40)), four(), real_changes=1, telemetry_from=120.0)


def office10():
    """Ten Macs, 8 h.  Owners work in stretches of 5 to 40 min, some at guard stage 1; lunch and meetings
    take Macs away, most of them warned; demand follows the day."""
    r, T, macs, changes = random.Random("office10"), 8 * H, [], 0
    for i in range(10):
        ms, gb = r.choice(((0.36, 20), (0.48, 14), (0.48, 12), (0.62, 10), (0.9, 8)))
        if i == 0:
            ms, gb = 0.36, 16
        slow, stage, budget, t = [(0.0, 1.0)], [(0.0, 0)], [(0.0, gb * GB)], r.uniform(0, 1800)
        while t < T:
            d, k = r.uniform(300, 2400), r.uniform(1.2, 2.5)
            heavy = i > 0 and r.random() < 0.25
            slow += [(t, k), (t + d, 1.0)]
            stage += [(t, 1 if heavy else 0), (t + d, 0)]
            budget += [(t, int(gb * GB * r.uniform(0.6, 1.0))), (t + d, gb * GB)]
            changes += 2
            t += d + r.uniform(600, 3600)
        away, t = [], r.uniform(3600, 9000)
        while i > 0 and t < T:
            d = r.uniform(600, 3600)
            away.append((t, t + d, r.choice((0.0, 20.0, 30.0))))
            changes += 2
            t += d + r.uniform(5400, 14400)
        macs.append(Mac("m%d" % i, ms, Steps(*budget), local=i == 0, slow=Steps(*slow), stage=Steps(*stage),
                        rtt=Steps((0, 0.0 if i == 0 else r.choice((2.0, 6.5, 6.5, 9.0)))), away=tuple(away),
                        route_level=0 if i in (3, 7) else 1, have=((0, 20),) if i == 5 else ((20, 40),) if i == 8 else None,
                        leave_rate=len(away) / 8.0))
    demand = Steps((0, 1), (1800, 3), (5400, 5), (3.5 * H, 2), (4.5 * H, 4), (6 * H, 6), (7.5 * H, 2))
    changes += len(demand.t) - 1
    from .baselines import start_plan
    return Scenario("office10", "ten Macs, one office day", T, macs, start_plan(macs, 1), demand, real_changes=changes + 1,
                    min_route_level=1)


def _train(name, about, slow, T):
    """The owner of `mac` trains: the job slows our steps 1.5x, wants the whole GPU, and the pacer is on."""
    return Scenario(name, about, T, [mbp(paced=True), mac(slow=slow, wants=1.0, paced=True), mac("air", 0.62, 16, rtt=Steps((0, 8.0)))],
                    S(("mbp", 23), ("mac", 40)), four(), real_changes=sum(b - a >= 60 for a, b in zip(slow.t[1:], slow.t[2:] + [T])))


def train13():
    return _train("train13", "owner of `mac` trains for 13 min, `mac` paced to 15%; `air` could take over",
                  Steps((0, 1.0), (600, 1.5), (600 + 780, 1.0)), 2700.0)


def train_onoff():
    r, t, p, up = random.Random("onoff"), 600.0, [(0.0, 1.0)], True
    while t < 5400:
        p.append((t, 1.5 if up else 1.0))
        t, up = t + r.uniform(120, 300), not up
    if not up:
        p.append((t, 1.0))
    return _train("train_onoff", "the same, training starts and stops every 2 to 5 min for 80 min", Steps(*p), 2 * H)


def liar():
    """`air` says its steps take a sixth of what they do."""
    return Scenario("liar", "`air` joins the chain when `mac` gets busy, and lies about its speed", H,
                    [mbp(), mac(slow=Steps((0, 1.0), (900, 2.5))), mac("air", 0.62, 16, rtt=Steps((0, 8.0)), claims=1 / 6)],
                    S(("mbp", 23), ("mac", 40)), four(), real_changes=1)


ALL = {"replay": replay, "noise8h": noise8h, "bursts": bursts, "osc20": lambda: osc(20), "osc60": lambda: osc(60),
       "osc180": lambda: osc(180), "osc600": lambda: osc(600), "heating": heating, "memshrink": memshrink,
       "leave_warned": leave_warned, "leave_unwarned": leave_unwarned, "join_fast": join_fast, "two_busy": two_busy,
       "slow_chip": slow_chip, "demand_rise": demand_rise, "wifi_degrade": wifi_degrade, "office10": office10,
       "cold_start": cold_start, "train13": train13, "train_onoff": train_onoff, "liar": liar}


def judge(sc, res, today):
    """-> list of failed criteria, in words (empty = pass)."""
    bad = []
    if res.error:
        bad.append("crashed: " + res.error)
    if res.violations:
        bad.append("%d rule violations" % len(res.violations))
    if res.tokens < 0.97 * today.tokens:
        bad.append("%.1f%% below Today" % (100 * (1 - res.tokens / max(1, today.tokens))))
    if sc.quiet and res.structural:
        bad.append("%d actions on noise" % res.structural)
    if not sc.quiet and res.moves > sc.real_changes:
        bad.append("%d moves for %d real changes" % (res.moves, sc.real_changes))
    if sc.react_from is not None and not any(
            k in ("shift", "use_spare", "rebuild") and sc.react_from < t <= sc.react_from + 60 for t, k, _ in res.actions):
        bad.append("no move within 60 s of the training")
    return bad
