"""The guard's decision core. Pure: no clock, no I/O, no macOS calls.

Feed it one sample (a dict of hardware/power readings, see SAMPLE_KEYS) per
second through Guard.step(sample). It returns a list of Event objects:

    eligible                         this Mac may serve
    ineligible  reasons=[...]        it may not, and why (fixed codes, see REASONS)
    budget      bytes=N              memory the next slice load may use
    stage       n=0..4, why=[...]    0 serve, 1 no new requests, 2 hand off (standby only),
                                     3 unload weights, 4 exit the worker process
    leaving_soon lead_s, confidence, cause    this Mac is probably about to go away
    risk        score=0..1, safe_now, level   chance it is gone within 15 minutes
    wake        gap_s                (informational) samples resumed after a hole

Unknown readings are None and every rule says what it does with None.

Functional form for tests:  state2, events = decide(state, sample, cfg)
Whole traces:               events, guard = replay(samples, cfg)

Privacy: a sample carries only numbers and booleans about hardware and power
state. Nothing here reads or stores application names, window titles, network
names, host names, calendar data, file names or anything typed.
"""
import copy
import math
from collections import deque

from .config import GuardConfig

STAGE_SERVING, STAGE_NO_INTAKE, STAGE_STANDBY, STAGE_UNLOADED, STAGE_EXIT = range(5)
STAGE_NAMES = ("SERVING", "NO_INTAKE", "STANDBY", "UNLOADED", "EXIT")

# Everything a sample may carry. All numeric or boolean; all optional except t.
SAMPLE_KEYS = (
    "t",                # wall-clock seconds (any epoch, must increase)
    "ac", "batt_pct", "lid_closed", "display_asleep", "ext_displays", "locked", "idle_s",
    "net_up", "net_gen", "wifi_rssi",
    "mem",              # macOS pressure level: 1 normal, 2 warning, 4 critical
    "mem_total", "mem_free", "mem_reclaimable", "mem_wired", "mem_compressed",   # bytes
    "mem_level_pct",    # the kernel's own "memory free" percentage (kern.memorystatus_level), 0-100
    "swapout_bytes",    # cumulative bytes swapped out since boot
    "swap_used",        # bytes of swap in use
    "low_power", "thermal",
    "sleep_timer_s", "display_sleep_timer_s",   # system settings; 0 = never
    "sleep_prevented",  # True if `pmset -g` says something is preventing idle sleep
    "since_wake_s",     # seconds since the last full wake or boot, if the system can tell
    "slice_bytes",      # what OUR worker currently holds (reported by the worker)
    "cpu_load",         # load average per core
    "local_min",        # minutes after local midnight (for quiet hours)
    "paused", "quit",   # owner's switches
    "woke",             # True on the first sample after a known wake
    "route_wifi",       # True: the worker's traffic leaves over Wi-Fi; False: wired / Thunderbolt; None: unknown
    "awdl_up",          # True/False: the awdl0 interface is up (looked at every awdl_recheck_s); None: unknown
)

# Ineligibility reasons. HARD ones unload at once; SOFT ones hand off at once
# and unload after cfg.ineligible_unload_s.
HARD_REASONS = ("settling", "lid_closed", "paused", "quiet_hours", "low_power_mode",
                "thermal_critical", "memory", "power_unknown")
SOFT_REASONS = ("on_battery", "battery_low", "net_down", "thermal")
REASONS = HARD_REASONS + SOFT_REASONS + ("quit",)

CAUSES = ("system_sleep", "lid_closed", "display_off", "idle_sleep", "ext_display_removed",
          "unplugged", "locked", "low_battery", "net_down", "net_change", "wifi_weak")

# Why a stage was chosen (fixed codes, for logs and tests).
WHY = ("ineligible", "ineligible_long", "leaving", "mem_floor", "mem_trend", "compressor", "swap",
       "pressure_warning", "pressure_critical", "wired", "cpu_load", "unloaded_long", "quit")

EVENT_KINDS = ("eligible", "ineligible", "budget", "stage", "leaving_soon", "risk", "wake")


class Event:
    __slots__ = ("kind", "t", "data")

    def __init__(self, kind, t, **data):
        self.kind, self.t, self.data = kind, t, data

    def as_dict(self):
        d = {"kind": self.kind, "t": round(self.t, 3)}
        d.update(self.data)
        return d

    def __repr__(self):
        return "Event(%s)" % ", ".join("%s=%r" % kv for kv in self.as_dict().items())


def slope(points):
    """Least-squares slope of [(t, y), ...] in y per second; None if it cannot be computed."""
    n = len(points)
    if n < 2:
        return None
    mt = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    den = sum((p[0] - mt) ** 2 for p in points)
    if den <= 0:
        return None
    return sum((p[0] - mt) * (p[1] - my) for p in points) / den


def in_quiet_hours(local_min, spans):
    if local_min is None:
        return False
    for a, b in spans or ():
        if a == b:
            continue
        if (a < b and a <= local_min < b) or (a > b and (local_min >= a or local_min < b)):
            return True
    return False


def risk_score(since_wake_s, ac, ext_displays, lid_closed, cfg):
    """Chance (0..1) that this Mac is gone within 15 minutes, from how long it has been up
    and how it is powered. A plain exponential fitted by eye to two measured points
    (see NOTES.md); not a statistical model."""
    if lid_closed and not ext_displays:
        return 1.0
    age = 0.0 if since_wake_s is None else max(0.0, since_wake_s)
    base = cfg.risk_floor + (cfg.risk_fresh - cfg.risk_floor) * math.exp(-age / cfg.risk_tau_s)
    if ac is False:
        mult = cfg.risk_mult_battery
    elif ac and ext_displays:
        mult = cfg.risk_mult_docked
    else:
        mult = cfg.risk_mult_mains
    return max(0.0, min(1.0, base * mult))


def assertion_allowed(sample, stage, cfg):
    """Policy for holding a 'do not idle-sleep' power assertion. Never on battery, never with
    the lid closed and no external display (a laptop in a bag), never unless the owner opted in,
    and only while actually serving."""
    if not cfg.hold_idle_assertion or stage > STAGE_NO_INTAKE:
        return False
    if sample.get("ac") is not True:
        return False
    if sample.get("lid_closed") and not sample.get("ext_displays"):
        return False
    if sample.get("low_power") or sample.get("paused"):
        return False
    return True


class Guard:
    def __init__(self, cfg=None):
        self.cfg = cfg or GuardConfig()
        self.s = {}                 # last sample
        self.prev = None            # the one before (None right after a wake: no edges across a hole)
        self.last_t = None
        self.wake_t = None
        self.stage = STAGE_UNLOADED
        self.stage_why = ["ineligible"]
        self.clear_since = None
        self.escalations = deque()  # times the wanted stage rose from below 2 to 2 or more
        self._prev_enter = STAGE_UNLOADED
        self.reasons = None         # published list, None before the first sample
        self.batt_low = False
        self.inelig_soft_since = None
        self.ge3_since = None
        self.warn_since = None
        self.crit_since = None
        self.swap_since = None
        self.wifi_weak = False
        self.hist = deque()         # (t, owner_side_avail, compressed, swapout_bytes)
        self.slice_seen = None
        self.slice_change_t = None
        self.budget = 0
        self.budget_win = deque()   # (t, raw)
        self.budget_win_start = None
        self.avail = None
        self.trend = {}
        self.causes = {}            # name -> dict(t0, lead, conf, eta, expire)
        self.display_off_t = None
        self.risk = None
        self.safe_now = None
        self._risk_pub = None
        self._budget_pub = None
        self._announced = False
        self.subscribers = []

    # ------------------------------------------------------------------ interface

    def subscribe(self, callback):
        """callback(event) is called for every event, in order."""
        self.subscribers.append(callback)

    def step(self, sample):
        ev = []
        self._ingest(dict(sample), ev)
        self._evaluate(self.last_t, ev)
        return self._deliver(ev)

    def notify(self, kind, t=None):
        """Asynchronous system notices: 'will_sleep', 'sleep_cancelled', 'woke'."""
        t = self.last_t if t is None else t
        if t is None:
            return []
        ev = []
        if kind == "will_sleep":
            self._set_cause("system_sleep", t, self.cfg.handoff_window_s, 1.0, 30.0, ev)
        elif kind == "sleep_cancelled":
            self.causes.pop("system_sleep", None)
        elif kind == "woke":
            self._on_wake(t, 0.0, ev)
        self.last_t = max(self.last_t or t, t)
        self._evaluate(t, ev)
        return self._deliver(ev)

    def status(self):
        """Numbers and fixed codes only; safe to log."""
        s = self.s
        return {
            "t": self.last_t, "stage": self.stage, "stage_why": list(self.stage_why),
            "eligible": self.reasons == [], "reasons": list(self.reasons or []),
            "budget": self.budget, "avail": self.avail, "risk": self.risk, "safe_now": self.safe_now,
            "since_wake_s": None if self.wake_t is None or self.last_t is None else round(self.last_t - self.wake_t, 1),
            "causes": {k: {"lead_s": round(max(0.0, c["eta"] - (self.last_t or 0)), 1), "confidence": c["conf"]}
                       for k, c in self.causes.items()},
            "flap_mult": self._flap_mult(self.last_t or 0),
            "trend": dict(self.trend),
            "gpu_op_max_ms": self.cfg.gpu_op_max_ms_display_on if s.get("display_asleep") is False else None,
            "assertion_ok": assertion_allowed(s, self.stage, self.cfg),
        }

    def _deliver(self, ev):
        for e in ev:
            for cb in self.subscribers:
                cb(e)
        return ev

    # ------------------------------------------------------------------ ingest

    def _on_wake(self, t, gap, ev):
        self.wake_t = t
        self.prev = None
        self.causes.clear()
        self.display_off_t = None
        self.hist.clear()
        self.budget_win.clear()
        self.budget_win_start = None
        self.warn_since = self.crit_since = self.swap_since = None
        ev.append(Event("wake", t, gap_s=round(gap, 1)))

    def _ingest(self, s, ev):
        cfg = self.cfg
        t = s["t"]
        first = self.last_t is None
        if first:
            sw = s.get("since_wake_s")
            # Without the system's word on it, starting the guard counts as a wake (conservative).
            self.wake_t = t - sw if sw is not None else t
        else:
            gap = t - self.last_t
            if gap > cfg.wake_gap_s or s.get("woke"):
                self._on_wake(t, gap, ev)
            else:
                self.prev = self.s
        self.s = s
        self.last_t = t
        self._memory(s, t)
        self._causes(s, t, ev)

    # ------------------------------------------------------------------ memory

    def _memory(self, s, t):
        cfg = self.cfg
        total, free, recl = s.get("mem_total"), s.get("mem_free"), s.get("mem_reclaimable")
        held = s.get("slice_bytes") or 0
        level = s.get("mem")
        if self.slice_seen is None or abs(held - self.slice_seen) > 64 * 1024 * 1024:
            self.slice_seen = held
            self.slice_change_t = t
            self.hist.clear()

        self.avail = None
        if total and free is not None:
            self.avail = free + cfg.reclaim_weight * (recl or 0)
        pct = s.get("mem_level_pct")
        if total and pct is not None and cfg.kernel_level_weight > 0 and 0 <= pct <= 100:
            by_kernel = cfg.kernel_level_weight * pct / 100.0 * total
            self.avail = by_kernel if self.avail is None else max(self.avail, by_kernel)

        # --- raw budget for the next load
        if not total:
            raw = 0
        elif level is not None and level >= 2:
            raw = 0
        elif self.avail is None:
            raw = cfg.fallback_budget_frac * total if level == 1 else 0
        else:
            ceiling = cfg.max_slice_frac * total
            wired = s.get("mem_wired")
            if wired is not None:
                ceiling = min(ceiling, cfg.wired_ceiling_frac * total - max(0, wired - held))
            raw = max(0, min(self.avail + held - cfg.headroom(total), ceiling))

        q = cfg.budget_quantum_bytes
        if self.budget_win_start is None:
            self.budget_win_start = t
        self.budget_win.append((t, raw))
        while self.budget_win and t - self.budget_win[0][0] > cfg.budget_grow_hold_s:
            self.budget_win.popleft()
        now_q = int(raw // q) * q
        if now_q < self.budget - cfg.budget_shrink_deadband_bytes or (now_q == 0 and self.budget > 0):
            self.budget = now_q                         # shrink at once
        elif t - self.budget_win_start >= cfg.budget_grow_hold_s:
            cand = int(min(r for _, r in self.budget_win) // q) * q
            if cand >= self.budget + max(cfg.budget_grow_min_bytes, cfg.budget_grow_frac * self.budget):
                self.budget = cand                      # grow only after the room has been there a while

        # --- trends (on what the owner sees, with our own slice taken out)
        self.trend = {}
        quiet = self.slice_change_t is not None and t - self.slice_change_t < cfg.trend_holdoff_s
        if self.avail is not None and not quiet:    # while our own load or unload settles, keep no history
            self.hist.append((t, self.avail + held, s.get("mem_compressed"), s.get("swapout_bytes")))
        while self.hist and t - self.hist[0][0] > cfg.trend_window_s:
            self.hist.popleft()
        if len(self.hist) >= cfg.trend_min_points:
            h = self.hist
            self.trend["avail_slope"] = slope([(p[0], p[1]) for p in h])
            comp = [(p[0], p[2]) for p in h if p[2] is not None]
            if len(comp) >= cfg.trend_min_points:
                self.trend["compressor_slope"] = slope(comp)
            sw = [(p[0], p[3]) for p in h if p[3] is not None]
            if len(sw) >= 2 and sw[-1][0] > sw[0][0]:
                self.trend["swap_rate"] = max(0.0, (sw[-1][1] - sw[0][1]) / (sw[-1][0] - sw[0][0]))

        # --- timers on the pressure level and on swapping
        self.warn_since = (self.warn_since if self.warn_since is not None else t) if (level or 0) >= 2 else None
        self.crit_since = (self.crit_since if self.crit_since is not None else t) if (level or 0) >= 4 else None
        swapping = self.trend.get("swap_rate", 0.0) >= cfg.swap_rate_stage2
        self.swap_since = (self.swap_since if self.swap_since is not None else t) if swapping else None

    def _mem_target(self, s, t, clear):
        """Stage wanted by memory alone. clear=True uses the stickier thresholds for stepping down."""
        cfg = self.cfg
        out, why = 0, []

        def want(n, code):
            nonlocal out
            if n > out:
                out = n
            if n and code not in why:
                why.append(code)

        total = s.get("mem_total")
        level = s.get("mem") or 0
        if level >= 4:
            want(3, "pressure_critical")
            if self.crit_since is not None and t - self.crit_since >= cfg.pressure_crit_exit_s \
                    and self.stage >= STAGE_UNLOADED:
                want(4, "pressure_critical")
        elif level >= 2:
            long = self.warn_since is not None and t - self.warn_since >= cfg.pressure_warn_unload_s
            want(3 if long else 2, "pressure_warning")
        if total and self.avail is not None:
            h = cfg.headroom(total)
            r = self.avail / h
            m = cfg.floor_clear_margin_frac if clear else 0.0
            if r < cfg.floor_stage3_frac + m:
                want(3, "mem_floor")
            elif r < cfg.floor_stage2_frac + m:
                want(2, "mem_floor")
            elif r < cfg.floor_stage1_frac + m:
                want(1, "mem_floor")
            k = 2.0 if clear else 1.0
            sl = self.trend.get("avail_slope")
            if sl is not None and sl < 0:
                tte = (self.avail - cfg.floor_stage3_frac * h) / -sl
                if tte < cfg.tte_stage2_s * k:
                    want(2, "mem_trend")
                elif tte < cfg.tte_stage1_s * k:
                    want(1, "mem_trend")
            cs = self.trend.get("compressor_slope")
            if cs is not None and cs >= cfg.compressor_rate_stage1 / k:
                want(1, "compressor")
        if self.swap_since is not None:
            want(3 if t - self.swap_since >= cfg.swap_unload_after_s else 2, "swap")
        wired = s.get("mem_wired")
        if total and wired is not None:
            wf = wired / total
            m = cfg.wired_clear_margin if clear else 0.0
            if wf >= cfg.wired_frac_stage4 - m:
                want(4, "wired")
            elif wf >= cfg.wired_frac_stage3 - m:
                want(3, "wired")
        load = s.get("cpu_load")
        if cfg.cpu_load_stage1 > 0 and load is not None and load >= cfg.cpu_load_stage1 * (0.8 if clear else 1.0):
            want(1, "cpu_load")
        return out, why

    # ------------------------------------------------------------------ eligibility

    def _reasons(self, s, t):
        cfg = self.cfg
        r = []
        if s.get("quit"):
            r.append("quit")
        if s.get("paused"):
            r.append("paused")
        if in_quiet_hours(s.get("local_min"), cfg.quiet_hours):
            r.append("quiet_hours")
        if t - self.wake_t < cfg.settle_after_wake_s:
            r.append("settling")
        ac, pct = s.get("ac"), s.get("batt_pct")
        if ac is None:
            r.append("power_unknown")
        elif ac is False:
            if cfg.require_mains or pct is None or pct < cfg.battery_serve_min_pct:
                r.append("on_battery")
        if pct is not None:
            if pct < cfg.min_batt_pct:
                self.batt_low = True
            elif pct >= cfg.min_batt_clear_pct:
                self.batt_low = False
            if self.batt_low:
                r.append("battery_low")
        if cfg.block_low_power_mode and s.get("low_power"):
            r.append("low_power_mode")
        th = s.get("thermal")
        if th is not None:
            if th >= cfg.thermal_unload_level:
                r.append("thermal_critical")
            elif th >= cfg.thermal_standby_level:
                r.append("thermal")
        if cfg.require_network and s.get("net_up") is False:
            r.append("net_down")
        if cfg.lid_closed_needs_ext_display and s.get("lid_closed") and not s.get("ext_displays"):
            r.append("lid_closed")
        if not (s.get("slice_bytes") or 0) and self.budget < cfg.min_slice_bytes:
            r.append("memory")      # only judged while we hold nothing; a loaded slice is governed by the stages
        return r

    # ------------------------------------------------------------------ departures

    def _set_cause(self, name, t, lead, conf, expire_s, ev):
        """Add or tighten a cause; emit leaving_soon when it is new or materially worse."""
        eta = t + lead
        old = self.causes.get(name)
        expire = None if expire_s is None else t + expire_s
        if old is not None:
            remaining = max(0.0, old["eta"] - t)
            worse = conf >= old["conf"] + 0.15 or (remaining - lead) > max(5.0, 0.5 * remaining)
            if not worse:
                return
            expire = expire if expire is not None else old["expire"]
        self.causes[name] = {"t0": t, "lead": lead, "conf": conf, "eta": eta, "expire": expire}
        ev.append(Event("leaving_soon", t, lead_s=round(lead, 1), confidence=conf, cause=name))

    def _causes(self, s, t, ev):
        cfg = self.cfg
        p = self.prev
        c = self.causes
        lid = bool(s.get("lid_closed"))
        ext = s.get("ext_displays")
        docked = bool(ext) and s.get("ac") is True

        for name in [k for k, v in c.items() if v["expire"] is not None and t >= v["expire"]]:
            del c[name]

        # lid closed with nothing external attached: sleep is immediate
        if lid and not ext:
            self._set_cause("lid_closed", t, cfg.lid_close[0], cfg.lid_close[1], None, ev)
        else:
            c.pop("lid_closed", None)

        # mains unplugged
        if s.get("ac") is True:
            c.pop("unplugged", None)
        elif p is not None and p.get("ac") is True and s.get("ac") is False:
            lead, conf = cfg.unplug_lid_closed if lid else cfg.unplug_lid_open
            self._set_cause("unplugged", t, lead, conf, cfg.unplug_expire_s, ev)

        # an external display went away
        if p is not None and ext is not None and p.get("ext_displays") is not None:
            if ext < p["ext_displays"]:
                lead, conf = cfg.ext_drop_lid_closed if (lid or p.get("lid_closed")) else cfg.ext_drop_lid_open
                self._set_cause("ext_display_removed", t, lead, conf, cfg.ext_drop_expire_s, ev)
            elif ext > p["ext_displays"]:
                c.pop("ext_display_removed", None)

        # display and idle sleep
        st, dt, idle = s.get("sleep_timer_s"), s.get("display_sleep_timer_s"), s.get("idle_s")
        sleep_possible = not (st == 0 or s.get("sleep_prevented") is True)
        eff = None if st is None else max(st, dt or 0)      # the system cannot idle-sleep before its display
        rem = None if (eff is None or idle is None) else max(0.0, eff - idle)
        asleep = s.get("display_asleep")
        if asleep:
            if p is not None and p.get("display_asleep") is False:
                self.display_off_t = t
                by_idle = bool(dt) and idle is not None and idle >= dt - cfg.idle_display_tolerance_s
                if by_idle and not sleep_possible:
                    pass                                # idle display sleep on a Mac that never sleeps: fine
                elif by_idle and rem is not None and rem > cfg.leave_stage2_lead_s:
                    self._set_cause("idle_sleep", t, rem, cfg.idle_sleep_conf, None, ev)
                else:
                    self._set_cause("display_off", t, cfg.display_off_lead_s, cfg.display_off_conf,
                                    cfg.display_off_expire_s, ev)
            elif "display_off" not in c and "idle_sleep" not in c and sleep_possible:
                # The display is off, the 5 s guess (if any) did not come true, and the Mac is
                # allowed to idle-sleep: it can go at any moment. Stay standby-only.
                self._set_cause("idle_sleep", t, rem if rem is not None else 0.0,
                                cfg.display_off_sleep_possible_conf, None, ev)
        elif asleep is False:
            c.pop("display_off", None)
            self.display_off_t = None
        if sleep_possible and rem is not None and st and rem <= cfg.idle_sleep_warn_s:
            self._set_cause("idle_sleep", t, rem, cfg.idle_sleep_conf, None, ev)
        elif "idle_sleep" in c:
            gone = not sleep_possible or (not asleep and (rem is None or rem > cfg.idle_sleep_warn_s + 10))
            if gone:
                del c["idle_sleep"]

        # screen lock
        if s.get("locked") is False:
            c.pop("locked", None)
        elif p is not None and p.get("locked") is False and s.get("locked"):
            self._set_cause("locked", t, cfg.lock[0], cfg.lock_docked_conf if docked else cfg.lock[1],
                            cfg.lock_expire_s, ev)

        # battery running out
        pct = s.get("batt_pct")
        if s.get("ac") is False and pct is not None and pct <= cfg.low_batt_warn_pct:
            lead, conf = cfg.low_batt_crit if pct <= cfg.low_batt_crit_pct else cfg.low_batt_warn
            self._set_cause("low_battery", t, lead, conf, None, ev)
        else:
            c.pop("low_battery", None)

        # network
        if s.get("net_up") is False:
            self._set_cause("net_down", t, cfg.net_down[0], cfg.net_down[1], None, ev)
        else:
            c.pop("net_down", None)
            if p is not None and s.get("net_gen") is not None and p.get("net_gen") is not None \
                    and s["net_gen"] != p["net_gen"] and p.get("net_up") is not False:
                self._set_cause("net_change", t, cfg.net_change[0], cfg.net_change[1], cfg.net_change_expire_s, ev)
        rssi = s.get("wifi_rssi")
        if rssi is not None:
            if rssi <= cfg.wifi_weak_dbm:
                self.wifi_weak = True
            elif rssi > cfg.wifi_weak_dbm + 5:
                self.wifi_weak = False
        else:
            self.wifi_weak = False
        if self.wifi_weak:
            self._set_cause("wifi_weak", t, cfg.wifi_weak[0], cfg.wifi_weak[1], None, ev)
        else:
            c.pop("wifi_weak", None)

    def _leave_target(self, t):
        cfg = self.cfg
        out = 0
        for v in self.causes.values():
            remaining = max(0.0, v["eta"] - t)
            if v["conf"] >= cfg.leave_stage2_conf and remaining <= cfg.leave_stage2_lead_s:
                out = max(out, 2)
            elif v["conf"] >= cfg.leave_stage1_conf and remaining <= cfg.leave_stage1_lead_s:
                out = max(out, 1)
        return out

    # ------------------------------------------------------------------ stage machine

    def _flap_mult(self, t):
        cfg = self.cfg
        while self.escalations and t - self.escalations[0] > cfg.flap_window_s:
            self.escalations.popleft()
        extra = len(self.escalations) - cfg.flap_free_escalations
        return 1.0 if extra <= 0 else min(cfg.flap_multiplier_cap, 2.0 ** extra)

    def _targets(self, s, t, reasons):
        cfg = self.cfg
        base, why = 0, []
        if reasons:
            hard = any(r in HARD_REASONS for r in reasons)
            soft = any(r in SOFT_REASONS for r in reasons)
            if soft:
                self.inelig_soft_since = self.inelig_soft_since if self.inelig_soft_since is not None else t
            else:
                self.inelig_soft_since = None
            if "quit" in reasons:
                base, why = 4, ["quit"]
            elif hard:
                base, why = 3, ["ineligible"]
            elif t - self.inelig_soft_since >= cfg.ineligible_unload_s:
                base, why = 3, ["ineligible_long"]
            else:
                base, why = 2, ["ineligible"]
        else:
            self.inelig_soft_since = None
        lt = self._leave_target(t)
        if lt > base:
            base, why = lt, ["leaving"]
        elif lt and lt == base:
            why.append("leaving")
        out = {}
        for clear in (False, True):
            m, mwhy = self._mem_target(s, t, clear)
            if m > base:
                out[clear] = (m, mwhy)
            elif m == base and m:
                out[clear] = (base, why + [w for w in mwhy if w not in why])
            else:
                out[clear] = (base, list(why))
        # Loading weights (3 -> 2) is only allowed when nothing at all is asking for a back-off:
        # not on battery "for now", not with a departure warning up, not with memory getting tight.
        if self.stage >= STAGE_UNLOADED and 0 < out[True][0] < STAGE_UNLOADED:
            out[True] = (STAGE_UNLOADED, out[True][1])
        enter = out[False][0]
        self.ge3_since = (self.ge3_since if self.ge3_since is not None else t) if enter >= 3 else None
        if cfg.exit_after_unloaded_s > 0 and self.ge3_since is not None \
                and t - self.ge3_since >= cfg.exit_after_unloaded_s and self.stage >= STAGE_UNLOADED:
            for clear in (False, True):
                if out[clear][0] < 4:
                    out[clear] = (4, ["unloaded_long"])
        return out[False], out[True]

    def _evaluate(self, t, ev):
        cfg = self.cfg
        s = self.s
        reasons = self._reasons(s, t)
        (enter, why_enter), (clear, why_clear) = self._targets(s, t, reasons)

        # eligibility going away is announced before the stage change, coming back after it
        went_bad = reasons and reasons != self.reasons
        if went_bad:
            ev.append(Event("ineligible", t, reasons=list(reasons)))

        if not self._announced:
            self._announced = True                      # the starting stage, so a consumer never has to guess
            ev.append(Event("stage", t, n=self.stage, why=["ineligible"]))
        # Flap evidence is counted on the WANTED stage, so trouble that recurs while we are
        # already backed off still lengthens the wait before coming back.
        if enter >= STAGE_STANDBY and self._prev_enter < STAGE_STANDBY:
            self.escalations.append(t)
        self._prev_enter = enter
        if enter > self.stage:
            for n in range(self.stage + 1, enter + 1):
                ev.append(Event("stage", t, n=n, why=list(why_enter)))
            self.stage, self.stage_why, self.clear_since = enter, why_enter, None
        elif clear < self.stage:
            if self.clear_since is None:
                self.clear_since = t
            if t - self.clear_since >= cfg.dwell(self.stage) * self._flap_mult(t):
                self.stage -= 1                         # one step at a time, each with its own wait
                self.stage_why = why_clear if clear == self.stage else []
                self.clear_since = t
                ev.append(Event("stage", t, n=self.stage, why=list(self.stage_why)))
        else:
            self.clear_since = None
            self.stage_why = why_clear

        if not reasons and self.reasons != []:
            ev.append(Event("eligible", t))
        self.reasons = reasons

        if self.budget != self._budget_pub:
            self._budget_pub = self.budget
            ev.append(Event("budget", t, bytes=int(self.budget),
                            gpu_op_max_ms=cfg.gpu_op_max_ms_display_on if s.get("display_asleep") is False else None))

        since = t - self.wake_t
        risk = risk_score(since, s.get("ac"), s.get("ext_displays"), s.get("lid_closed"), cfg)
        worst = 0.0
        for v in self.causes.values():
            if v["eta"] - t <= 900:
                risk = max(risk, v["conf"])
                worst = max(worst, v["conf"])
        risk = round(risk, 3)
        safe = self.stage == STAGE_SERVING and worst < cfg.leave_stage1_conf and risk <= cfg.risk_safe_max
        if self.risk is None or abs(risk - self._risk_pub) >= cfg.risk_report_delta or safe != self.safe_now:
            self._risk_pub = risk
            ev.append(Event("risk", t, score=risk, safe_now=safe,
                            level=0 if risk < 0.15 else (1 if risk < 0.4 else 2)))
        self.risk, self.safe_now = risk, safe


class AwdlPolicy:
    """Should the AWDL interface (awdl0: AirDrop, AirPlay, Handoff, Universal Control, Sidecar)
    be down right now?  Pure: step() returns what to ask the privileged helper for.

    Measured on two Macs over Wi-Fi (8 KB messages, 30 a second): with awdl0 up, p99 224 ms and
    1.1% of messages later than 200 ms; with it down, p99 32 ms and none.  So, by default, it is
    taken down while this Mac serves, and only then:

      down   only while the worker process is alive, the guard is at stage 0-2, a slice is
             loaded, AND the worker's traffic goes over Wi-Fi (route_wifi is True; wired,
             Thunderbolt or unknown: never taken down);
      up     as soon as any of that stops being true (unloaded, ineligible, paused, exited,
             crashed), but only if WE took it down: an interface we never touched is never touched;
      cfg.awdl == "leave_on": nothing, ever;
      no helper (not installed, not permitted): nothing, and "no_helper" exactly once, for one log line.

    macOS can bring awdl0 back by itself: when awdl_up is reported True while we hold it down,
    "down" is asked again and counted in `reapplied`.  While it is held down every step returns
    "down" again: the repeat is the heartbeat the helper's dead-man timer wants."""

    def __init__(self, cfg=None):
        self.cfg = cfg or GuardConfig()
        self.down = False           # we asked for it to be down and have not asked for it back
        self.applied = 0            # times we took it down
        self.reapplied = 0          # times macOS had brought it back and we took it down again
        self.restored = 0           # times we gave it back
        self.no_helper = False      # the one log line has been issued

    def want_down(self, stage, slice_bytes, route_wifi, worker_alive):
        return bool(self.cfg.awdl == "off_while_serving" and worker_alive and stage is not None
                    and stage <= STAGE_STANDBY and (slice_bytes or 0) > 0 and route_wifi is True)

    def step(self, stage, slice_bytes, route_wifi, worker_alive=True, awdl_up=None, helper_ok=True):
        """-> list of "down" | "up" | "no_helper"."""
        if self.cfg.awdl != "off_while_serving":
            return []
        want = self.want_down(stage, slice_bytes, route_wifi, worker_alive)
        if not helper_ok:
            self.down = False
            if want and not self.no_helper:
                self.no_helper = True
                return ["no_helper"]
            return []
        if want:
            if not self.down:
                self.down = True
                self.applied += 1
            elif awdl_up is True:
                self.reapplied += 1
            return ["down"]
        if self.down:
            self.down = False
            self.restored += 1
            return ["up"]
        return []

    def status(self):
        """Booleans and numbers only; safe to log."""
        return {"awdl_down": self.down, "awdl_applied": self.applied, "awdl_reapplied": self.reapplied,
                "awdl_restored": self.restored, "awdl_no_helper": self.no_helper}


def decide(state, sample, cfg=None):
    """Pure function form. state is None (fresh) or a value returned by an earlier call;
    the state passed in is not modified. Returns (new_state, events)."""
    g = Guard(cfg) if state is None else copy.deepcopy(state)
    if cfg is not None:
        g.cfg = cfg
    g.subscribers = []
    return g, g.step(sample)


def replay(samples, cfg=None, guard=None):
    """Run a whole trace. Returns (events, guard)."""
    g = guard or Guard(cfg)
    out = []
    for s in samples:
        out.extend(g.step(s))
    return out, g
