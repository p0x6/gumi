"""Synthetic traces and a small closed-loop simulator for the guard.

The traces reproduce the departure patterns measured on one MacBook Pro
(docked then unplugged, lid shut on battery, brief wakes, idle sleep) plus two
memory stories (the owner opens a big app; a flapping pressure level).

The simulator is closed-loop: a pretend worker loads and unloads a slice as the
guard tells it to, and that changes the memory the guard sees next. The memory
model is deliberately crude (see NOTES.md); it is a stand-in, not macOS.

Also here: samples_from_kit_log(), which turns a log recorded by
kit/signals_live.py on a real Mac into guard samples.
"""
from .config import GuardConfig, GiB
from .core import Guard

BASE = dict(ac=True, batt_pct=80, lid_closed=False, display_asleep=False, ext_displays=0, locked=False,
            idle_s=5.0, net_up=True, net_gen=0, wifi_rssi=-55, low_power=False, thermal=0,
            sleep_timer_s=None, display_sleep_timer_s=None, sleep_prevented=None,
            paused=False, quit=False, local_min=600)


class Scenario:
    """A script. timeline: [(t, {signal: value})]; sleeps: [(t0, t1)] with no samples inside;
    owner_mem(t) -> bytes the owner's apps hold; pressure(t) -> level override or None;
    idle(t) -> idle seconds or None to use the scripted value."""

    def __init__(self, name, duration, base=None, timeline=(), sleeps=(), owner_mem=None, pressure=None,
                 idle=None, depart_t=None, since_wake_s=None, total=48 * GiB, want=16 * GiB,
                 cfg=None, note=""):
        self.name, self.duration = name, duration
        self.base = dict(BASE, **(base or {}))
        self.timeline = sorted(timeline, key=lambda x: x[0])
        self.sleeps = list(sleeps)
        self.owner_mem = owner_mem or (lambda t: 10 * GiB)
        self.pressure = pressure
        self.idle = idle
        self.depart_t = depart_t
        self.since_wake_s = since_wake_s
        self.total, self.want = total, want
        self.cfg = cfg or GuardConfig()
        self.note = note

    def asleep(self, t):
        return any(a <= t < b for a, b in self.sleeps)

    def signals(self, t):
        s = dict(self.base)
        for at, change in self.timeline:
            if at <= t:
                s.update(change)
        if self.idle is not None:
            v = self.idle(t)
            if v is not None:
                s["idle_s"] = v
        return s


class SimResult:
    def __init__(self, scenario, events, ticks, guard):
        self.scenario, self.events, self.ticks, self.guard = scenario, events, ticks, guard

    def of(self, kind):
        return [e for e in self.events if e.kind == kind]

    def stage_at(self, t):
        last = None
        for k in self.ticks:
            if k["t"] <= t:
                last = k
        return None if last is None else last["stage"]

    def serving_times(self):
        return [k["t"] for k in self.ticks if k["serving"]]

    def entries_to(self, stage, after=0.0):
        return sum(1 for e in self.of("stage") if e.data["n"] == stage and e.t >= after)

    def lead(self, min_conf=0.5, within=900.0):
        """Seconds between the first confident leaving_soon belonging to the departure and the departure."""
        d = self.scenario.depart_t
        ts = [e.t for e in self.of("leaving_soon") if e.data["confidence"] >= min_conf and d - within <= e.t <= d]
        return None if not ts else d - min(ts)

    def handoff_lead(self):
        """How long before the departure the guard was at stage 2 or above without a break."""
        d = self.scenario.depart_t
        before = [k for k in self.ticks if k["t"] <= d]
        if not before or before[-1]["stage"] < 2:
            return None
        t0 = before[-1]["t"]
        for k in reversed(before):
            if k["stage"] < 2:
                break
            t0 = k["t"]
        return d - t0

    def was_serving_before_departure(self, window=900.0):
        """Was it serving at any time in the 15 minutes before the departure?"""
        d = self.scenario.depart_t
        return any(k["serving"] for k in self.ticks if d - window <= k["t"] < d)


class MemModel:
    """Crude stand-in for macOS memory accounting. All bytes."""
    WIRED_OTHER = 4 * GiB
    CACHE_MAX = 12 * GiB
    LAG_S = 3                     # the pressure level reports the state of 3 s ago ("lagging signal")

    def __init__(self, total):
        self.total = total
        self.swapout = 0
        self.last_deficit = 0
        self.avail_hist = []

    def step(self, owner, loaded):
        need = self.WIRED_OTHER + owner + loaded
        spare = self.total - need
        if spare >= 0:
            cache = min(self.CACHE_MAX, max(0, spare - 0.3 * GiB))
            free = spare - cache
            deficit = 0
        else:
            cache, free, deficit = 0, 0.1 * GiB, -spare
        if deficit > self.last_deficit:
            self.swapout += 0.5 * (deficit - self.last_deficit)
        self.last_deficit = deficit
        self.avail_hist.append(free + cache)
        lagged = self.avail_hist[max(0, len(self.avail_hist) - 1 - self.LAG_S)]
        level = 4 if lagged < 0.015 * self.total else (2 if lagged < 0.04 * self.total else 1)
        return dict(mem_total=self.total, mem_free=free, mem_reclaimable=cache,
                    mem_wired=self.WIRED_OTHER + loaded, mem_compressed=0.5 * deficit,
                    swapout_bytes=self.swapout, swap_used=0.5 * deficit, mem=level)


def simulate(sc, dt=1.0, load_s=3.0):
    """Run a scenario against a fresh guard with a pretend worker in the loop."""
    g = Guard(sc.cfg)
    mm = MemModel(sc.total)
    events, ticks = [], []
    target = 0.0            # what the worker is loading towards (reported to the guard at once)
    loaded = 0.0            # what is actually resident
    first = True
    was_asleep = False
    t = 0.0
    while t <= sc.duration + 1e-9:
        if sc.asleep(t):
            was_asleep = True
            t += dt
            continue
        s = sc.signals(t)
        s["t"] = t
        if first and sc.since_wake_s is not None:
            s["since_wake_s"] = sc.since_wake_s
        s.update(mm.step(sc.owner_mem(t), loaded))
        if sc.pressure is not None:
            lvl = sc.pressure(t)
            if lvl is not None:
                s["mem"] = lvl
        s["slice_bytes"] = target
        ev = g.step(s)
        events.extend(ev)
        # --- the pretend worker obeys the guard
        if g.stage >= 3:
            target = loaded = 0.0
        else:
            if target == 0 and g.budget >= sc.cfg.min_slice_bytes:
                target = float(min(sc.want, g.budget))
            if loaded < target:
                loaded = min(target, loaded + target * dt / load_s)
        ticks.append(dict(t=t, stage=g.stage, serving=(g.stage == 0 and target > 0 and loaded >= target),
                          loaded=loaded, budget=g.budget, mem=s["mem"], avail=g.avail, risk=g.risk,
                          after_sleep=was_asleep, lid_closed=s["lid_closed"]))
        first = False
        was_asleep = False
        t += dt
    return SimResult(sc, events, ticks, g)


# ------------------------------------------------------------------ the scenarios

def docked_unplug(display_lead=5.0, cfg=None):
    """Clamshell on a monitor and mains for hours; the cable is pulled. The display goes
    off 5 s before sleep (measured); the monitor and mains readings drop 2 s later."""
    T = 400.0
    return Scenario("docked_unplug", T + 20, base=dict(lid_closed=True, ext_displays=1, idle_s=40.0),
                    timeline=[(T - display_lead + 0.5, dict(display_asleep=True)),
                              (T - display_lead + 2.5, dict(ext_displays=0, ac=False))],
                    sleeps=[(T, T + 100)], depart_t=T, since_wake_s=2.8 * 3600, cfg=cfg,
                    note="docked, lid closed, mains; unplugged after 2.8 h")


def lid_shut_on_battery(cfg=None, serve_on_battery=False):
    """Used on battery, then the lid is shut. Display off 5 s before sleep; the lid-closed
    reading itself arrives too late to be sampled."""
    T = 400.0
    cfg = cfg or (GuardConfig(require_mains=False) if serve_on_battery else GuardConfig())
    return Scenario("lid_shut_on_battery" + ("_serving" if serve_on_battery else ""), T + 20,
                    base=dict(ac=False, batt_pct=70, idle_s=3.0),
                    timeline=[(T - 4.5, dict(display_asleep=True)), (T - 0.4, dict(lid_closed=True))],
                    sleeps=[(T, T + 100)], depart_t=T, since_wake_s=1200.0, cfg=cfg,
                    note="on battery, lid shut after use")


def brief_wakes(cfg=None):
    """Serving on mains, lid shut, then three wakes of 2, 5 and 10 s with the lid still shut,
    then the owner opens the lid for real."""
    shut = 300.0
    closed = dict(lid_closed=True, display_asleep=True)
    return Scenario("brief_wakes", 4200.0, base=dict(idle_s=3.0),
                    timeline=[(shut - 4.5, dict(display_asleep=True)), (shut, closed),
                              (4000.0, dict(lid_closed=False, display_asleep=False))],
                    sleeps=[(shut, 1000.0), (1002.0, 2000.0), (2005.0, 3000.0), (3010.0, 4000.0)],
                    depart_t=shut, since_wake_s=3600.0, cfg=cfg, note="three wakes of 2-10 s with the lid shut")


def idle_sleep(timers="known", cfg=None):
    """Owner walks away at t=0. Display sleeps after 10 idle minutes, the Mac 10 minutes later.
    timers: "known" (pmset gives 20 min / 10 min), "unknown" (pmset unreadable),
    "misleading" (pmset says sleep 1 min, as Apple Silicon laptops commonly do, yet the Mac
    stays up 10 more minutes, as measured)."""
    T = 1200.0
    base = dict(idle_s=0.0)
    if timers == "known":
        base.update(sleep_timer_s=1200.0, display_sleep_timer_s=600.0, sleep_prevented=False)
    elif timers == "misleading":
        base.update(sleep_timer_s=60.0, display_sleep_timer_s=600.0, sleep_prevented=False)
    return Scenario("idle_sleep_" + timers, T + 20, base=base, idle=lambda t: t if t < T else None,
                    timeline=[(600.0, dict(display_asleep=True))], sleeps=[(T, T + 100)], depart_t=T,
                    since_wake_s=3600.0, cfg=cfg, note="idle sleep; display off 10 min before; timers " + timers)


def memory_squeeze(cfg=None):
    """Serving a 16 GiB slice on a 48 GiB Mac; at t=300 the owner opens something that takes
    24 GiB at 1.5 GiB/s; at t=700 they close it again."""
    def owner(t):
        if t < 300:
            return 10 * GiB
        if t < 700:
            return 10 * GiB + min(24 * GiB, (t - 300) * 1.5 * GiB)
        return 10 * GiB
    return Scenario("memory_squeeze", 1100.0, base=dict(lid_closed=True, ext_displays=1, idle_s=1.0),
                    owner_mem=owner, since_wake_s=7200.0, cfg=cfg, note="owner opens a 24 GiB app")


def flapping_pressure(on_s=8.0, period_s=33.0, cfg=None, start=300.0, stop=1500.0):
    """Memory counters look comfortable but the pressure level keeps toggling."""
    def pressure(t):
        if start <= t < stop:
            return 2 if (t - start) % period_s < on_s else 1
        return None
    return Scenario("flapping_pressure_%ds_of_%ds" % (on_s, period_s), stop + 400.0,
                    base=dict(lid_closed=True, ext_displays=1, idle_s=1.0), pressure=pressure,
                    since_wake_s=7200.0, cfg=cfg, note="pressure level toggling")


def screen_lock_then_walk_away(cfg=None):
    """Locks the screen (display goes off with it), unplugs 40 s later, lid shut 20 s after that."""
    T = 460.0
    return Scenario("lock_unplug_lid", T + 20, base=dict(idle_s=2.0),
                    timeline=[(400.5, dict(locked=True, display_asleep=True)), (440.5, dict(ac=False)),
                              (T - 0.4, dict(lid_closed=True))],
                    sleeps=[(T, T + 100)], depart_t=T, since_wake_s=5400.0, cfg=cfg,
                    note="lock, unplug, lid shut")


def low_battery(cfg=None):
    """Allowed to serve on battery; the battery runs down 1% every 30 s from 62%."""
    cfg = cfg or GuardConfig(require_mains=False)
    tl = [(30.0 * i, dict(batt_pct=62 - i)) for i in range(1, 62)]
    T = 30.0 * 61
    return Scenario("low_battery", T + 20, base=dict(ac=False, batt_pct=62, idle_s=2.0), timeline=tl,
                    sleeps=[(T, T + 100)], depart_t=T, since_wake_s=5400.0, cfg=cfg, note="battery runs out")


DEPARTURE_SCENARIOS = (
    ("docked, then unplugged (display off 5 s before)", docked_unplug),
    ("lid shut on battery (default: not serving there)", lid_shut_on_battery),
    ("lid shut on battery (battery serving switched on)", lambda: lid_shut_on_battery(serve_on_battery=True)),
    ("brief wakes, lid shut (first departure)", brief_wakes),
    ("idle sleep, sleep timers readable", lambda: idle_sleep("known")),
    ("idle sleep, sleep timers unreadable", lambda: idle_sleep("unknown")),
    ("idle sleep, pmset says 1 min but Mac stays up", lambda: idle_sleep("misleading")),
    ("lock, unplug 40 s later, lid shut", screen_lock_then_walk_away),
    ("battery runs out (battery serving switched on)", low_battery),
)

DEMOS = {"docked": docked_unplug, "lid": lambda: lid_shut_on_battery(serve_on_battery=True),
         "brief-wakes": brief_wakes, "idle": lambda: idle_sleep("known"), "squeeze": memory_squeeze,
         "flap": flapping_pressure, "lock": screen_lock_then_walk_away, "battery": low_battery}


def lead_table():
    """[(label, warning_lead_s, handoff_lead_s, serving_before, first cause)] for every departure trace."""
    rows = []
    for label, make in DEPARTURE_SCENARIOS:
        r = simulate(make())
        d = r.scenario.depart_t
        first = [e for e in r.of("leaving_soon") if e.data["confidence"] >= 0.5 and d - 900 <= e.t <= d]
        rows.append((label, r.lead(), r.handoff_lead(), r.was_serving_before_departure(),
                     first[0].data["cause"] if first else None))
    return rows


# ------------------------------------------------------------------ recorded logs

def samples_from_kit_log(lines, total_bytes=None, hole_s=35.0, dt=1.0):
    """kit/signals_live.py log (parsed JSON lines) -> 1 Hz guard samples.

    That log has a line per change and a heartbeat every 10 s, so the state is held
    between lines and idle time is counted up. "gap" lines of kind sleep, and any hole
    longer than hole_s, produce no samples (the guard then sees a wake). The log has
    the pressure level but no memory counters; total_bytes lets the fallback budget work.
    Only numeric and boolean readings are copied; the interface name is dropped.
    """
    keep = ("ac", "batt_pct", "lid_closed", "display_asleep", "ext_displays", "locked", "idle_s",
            "net_up", "net_gen", "wifi_rssi", "mem")
    pts = []
    for ln in lines:
        if ln.get("type") in ("change", "hb") and isinstance(ln.get("s"), dict):
            pts.append((float(ln["t"]), {k: ln["s"].get(k) for k in keep}, False))
        elif ln.get("type") == "gap" and ln.get("kind") == "sleep":
            pts.append((float(ln["t"]), None, True))
    out = []
    woke = False
    for i, (t, st, is_gap) in enumerate(pts):
        if is_gap:
            woke = True
            continue
        end = t + dt
        if i + 1 < len(pts):
            nt, _, ngap = pts[i + 1]
            end = nt if (not ngap and nt - t <= hole_s) else t + dt
            if ngap:
                # the gap line is written on waking: the Mac was last seen at its last_t
                end = t + dt
        k = 0
        while t + k * dt < end - 1e-9:
            s = dict(st)
            s["t"] = t + k * dt
            if s.get("idle_s") is not None:
                s["idle_s"] = s["idle_s"] + k * dt
            if total_bytes:
                s["mem_total"] = total_bytes
            if woke:
                s["woke"] = True
                woke = False
            out.append(s)
            k += 1
    return out
