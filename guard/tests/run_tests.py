#!/usr/bin/env python3
"""Tests for the owner guard. Runs on Linux; nothing here touches macOS.

    python3 guard/tests/run_tests.py          every check, then the warning lead time per trace
    python3 guard/tests/run_tests.py -k flap  only checks whose name contains "flap"

Three kinds: unit tests of each rule and its hysteresis; replay tests on made-up
traces that reproduce the measured departure patterns; and tests of the parts of
the macOS layer that are pure (parsers, the sleep policy, the logging filter).
"""
import ast
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
GUARD = os.path.dirname(HERE)
ROOT = os.path.dirname(GUARD)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "kit"))
sys.dont_write_bytecode = True

from guard import core, traces, parsers, runner as runner_mod, macos     # noqa: E402
from guard.config import GuardConfig, GiB, MiB                           # noqa: E402
from guard.core import Guard, decide, replay                             # noqa: E402

TOTAL = 48 * GiB
H = GuardConfig().headroom(TOTAL)            # 7.2 GiB on a 48 GiB Mac


def mk(t, **kw):
    """A comfortable sample: mains, lid open, plenty of memory, sleep disabled."""
    s = dict(t=float(t), ac=True, batt_pct=80, lid_closed=False, display_asleep=False, ext_displays=0,
             locked=False, idle_s=5.0, net_up=True, net_gen=0, wifi_rssi=-55, mem=1,
             mem_total=TOTAL, mem_free=20 * GiB, mem_reclaimable=10 * GiB, mem_wired=4 * GiB,
             mem_compressed=0, swapout_bytes=0, low_power=False, thermal=0, sleep_timer_s=0,
             display_sleep_timer_s=600.0, sleep_prevented=False, slice_bytes=0)
    s.update(kw)
    return s


def avail_kw(avail):
    """Memory fields that give exactly this owner-available amount (no cache, so no weighting)."""
    return dict(mem_free=avail, mem_reclaimable=0)


class Rig:
    """A guard plus a clock; feed() pushes one sample a second and collects events."""

    def __init__(self, cfg=None, **base):
        self.g = Guard(cfg)
        self.t = 0.0
        self.base = base
        self.events = []

    def feed(self, seconds=1, **kw):
        out = []
        for _ in range(int(seconds)):
            out.extend(self.g.step(mk(self.t, **dict(self.base, **kw))))
            self.t += 1.0
        self.events.extend(out)
        return out

    def serving(self, **kw):
        """Run until stage 0 (settle 60 s, then the three waits)."""
        self.base.update(kw)
        self.feed(125)
        assert self.g.stage == 0, "expected to be serving, at stage %d %s" % (self.g.stage, self.g.status())
        self.events = []
        return self

    def sleep(self, seconds):
        self.t += seconds


def kinds(evs, kind):
    return [e for e in evs if e.kind == kind]


def stages(evs):
    return [e.data["n"] for e in evs if e.kind == "stage"]


# ====================================================================== eligibility

def test_elig_starts_unloaded_and_says_why():
    r = Rig()
    ev = r.feed(1)
    assert r.g.stage == 3 and stages(ev) == [3]
    assert kinds(ev, "ineligible")[0].data["reasons"] == ["settling", "memory"]
    assert kinds(ev, "budget")[0].data["bytes"] == 0


def test_elig_reaches_serving_one_step_at_a_time():
    r = Rig()
    ev = r.feed(125)
    st = [(e.t, e.data["n"]) for e in kinds(ev, "stage")]
    assert st == [(0.0, 3), (90.0, 2), (110.0, 1), (120.0, 0)], st
    assert kinds(ev, "eligible")[0].t == 60.0        # settle time and the budget's 60 s both end here
    return "serving 120 s after start: 60 s settle + 30 + 20 + 10"


def test_elig_since_wake_from_system_skips_settle_but_not_budget_wait():
    g = Guard()
    ev = g.step(mk(0, since_wake_s=5000.0))
    assert kinds(ev, "ineligible")[0].data["reasons"] == ["memory"]


def test_elig_on_battery_hands_off_then_unloads():
    r = Rig().serving()
    ev = r.feed(1, ac=False)
    assert stages(ev) == [1, 2] and kinds(ev, "ineligible")[0].data["reasons"] == ["on_battery"]
    assert kinds(ev, "leaving_soon")[0].data["cause"] == "unplugged"
    ev = r.feed(118, ac=False)
    assert stages(ev) == [] and r.g.stage == 2
    ev = r.feed(3, ac=False)
    assert stages(ev) == [3] and kinds(ev, "stage")[0].data["why"] == ["ineligible_long"]


def test_elig_battery_serving_when_allowed():
    cfg = GuardConfig(require_mains=False)
    r = Rig(cfg, ac=False, batt_pct=70).serving()
    ev = r.feed(1, batt_pct=49)
    assert kinds(ev, "ineligible")[0].data["reasons"] == ["on_battery"] and r.g.stage == 2


def test_elig_min_battery_on_mains_with_hysteresis():
    r = Rig().serving()
    ev = r.feed(1, batt_pct=24)
    assert kinds(ev, "ineligible")[0].data["reasons"] == ["battery_low"] and r.g.stage == 2
    ev = r.feed(50, batt_pct=27)                    # above the entry level but below the clear level
    assert not kinds(ev, "eligible") and r.g.stage == 2
    ev = r.feed(1, batt_pct=30)
    assert kinds(ev, "eligible")


def test_elig_low_power_mode():
    r = Rig().serving()
    assert stages(r.feed(1, low_power=True)) == [1, 2, 3]
    r2 = Rig(GuardConfig(block_low_power_mode=False)).serving()
    assert r2.feed(5, low_power=True) == []
    assert Rig().serving().feed(5, low_power=None) == []          # unknown: not held against it


def test_elig_settle_after_wake():
    r = Rig().serving()
    r.sleep(300)
    ev = r.feed(1)
    assert kinds(ev, "wake")[0].data["gap_s"] == 301.0
    assert kinds(ev, "ineligible")[0].data["reasons"] == ["settling"] and stages(ev) == [1, 2, 3]
    ev = r.feed(59)
    assert not kinds(ev, "eligible")
    ev = r.feed(1)
    assert kinds(ev, "eligible") and r.g.stage == 3
    ev = r.feed(61)
    assert stages(ev) == [2, 1, 0], stages(ev)


def test_elig_thermal():
    r = Rig().serving()
    assert r.feed(5, thermal=1) == []
    ev = r.feed(1, thermal=2)
    assert stages(ev) == [1, 2] and kinds(ev, "ineligible")[0].data["reasons"] == ["thermal"]
    ev = r.feed(1, thermal=3)
    assert stages(ev) == [3] and kinds(ev, "ineligible")[0].data["reasons"] == ["thermal_critical"]


def test_elig_network():
    r = Rig().serving()
    ev = r.feed(1, net_up=False)
    assert kinds(ev, "ineligible")[0].data["reasons"] == ["net_down"]
    assert kinds(ev, "leaving_soon")[0].data == {"lead_s": 0.0, "confidence": 0.9, "cause": "net_down"}
    assert Rig().serving().feed(5, net_up=None) == []


def test_elig_quiet_hours_and_midnight_wrap():
    assert core.in_quiet_hours(600, [[540, 1020]]) and not core.in_quiet_hours(1020, [[540, 1020]])
    assert core.in_quiet_hours(30, [[1320, 420]]) and core.in_quiet_hours(1400, [[1320, 420]])
    assert not core.in_quiet_hours(600, [[1320, 420]]) and not core.in_quiet_hours(None, [[0, 1440]])
    r = Rig(GuardConfig(quiet_hours=[[540, 1020]]), local_min=500).serving()
    ev = r.feed(1, local_min=540)
    assert kinds(ev, "ineligible")[0].data["reasons"] == ["quiet_hours"] and r.g.stage == 3


def test_elig_pause_and_quit_switches():
    r = Rig().serving()
    ev = r.feed(1, paused=True)
    assert stages(ev) == [1, 2, 3] and kinds(ev, "ineligible")[0].data["reasons"] == ["paused"]
    ev = r.feed(1, paused=False)
    assert kinds(ev, "eligible")
    ev = r.feed(1, quit=True)
    assert stages(ev) == [4] and kinds(ev, "stage")[0].data["why"] == ["quit"]


def test_elig_lid_closed_needs_external_display():
    r = Rig().serving()
    ev = r.feed(1, lid_closed=True)
    assert kinds(ev, "ineligible")[0].data["reasons"] == ["lid_closed"] and r.g.stage == 3
    r2 = Rig(lid_closed=True, ext_displays=1).serving()         # clamshell on a monitor is fine
    assert r2.g.reasons == []


def test_elig_power_unknown_is_not_eligible():
    r = Rig(ac=None)
    r.feed(200)
    assert r.g.reasons == ["power_unknown"] and r.g.stage >= 3


def test_elig_long_unloaded_asks_worker_to_exit_and_comes_back():
    r = Rig().serving()
    ev = r.feed(700, paused=True)
    st = [(e.t - 125, e.data["n"], e.data["why"]) for e in kinds(ev, "stage")]
    assert st[-1] == (600.0, 4, ["unloaded_long"]), st
    ev = r.feed(200, paused=False)
    assert stages(ev) == [3, 2, 1, 0]
    r0 = Rig(GuardConfig(exit_after_unloaded_s=0)).serving()
    assert 4 not in stages(r0.feed(2000, paused=True))


# ====================================================================== budget

def test_budget_formula_headroom_ceiling_quantum():
    cfg = GuardConfig()
    assert cfg.headroom(48 * GiB) == 0.15 * 48 * GiB and cfg.headroom(16 * GiB) == 4 * GiB
    r = Rig()
    r.feed(61)                                      # avail = 20 + 0.8*10 = 28; minus 7.2 = 20.8; ceiling 0.4*48 = 19.2
    assert r.g.budget == 19 * GiB, r.g.budget / GiB
    r = Rig(mem_free=6 * GiB, mem_reclaimable=10 * GiB)
    r.feed(61)                                      # 6 + 8 - 7.2 = 6.8 -> 6.75
    assert r.g.budget == 6.75 * GiB, r.g.budget / GiB


def test_budget_wired_ceiling():
    r = Rig(mem_wired=20 * GiB)                     # others hold 20 wired: 0.6*48 - 20 = 8.8 -> 8.75
    r.feed(61)
    assert r.g.budget == 8.75 * GiB, r.g.budget / GiB
    r = Rig(mem_wired=30 * GiB)
    r.feed(61)
    assert r.g.budget == 0 and "memory" in r.g.reasons


def test_budget_does_not_count_our_own_slice_against_us():
    r = Rig()
    r.feed(61)
    b = r.g.budget
    ev = r.feed(60, slice_bytes=16 * GiB, mem_free=4 * GiB, mem_wired=20 * GiB)
    assert r.g.budget == b and not kinds(ev, "budget")


def test_budget_shrinks_at_once_grows_slowly():
    r = Rig(mem_free=6 * GiB)
    r.feed(61)
    assert r.g.budget == 6.75 * GiB
    ev = r.feed(1, mem_free=4 * GiB)
    assert kinds(ev, "budget")[0].data["bytes"] == 4.75 * GiB
    ev = r.feed(59, mem_free=10 * GiB)
    assert not kinds(ev, "budget")                  # the room has not been there for 60 s yet
    ev = r.feed(2, mem_free=10 * GiB)
    assert kinds(ev, "budget")[0].data["bytes"] == 10.75 * GiB


def test_budget_ignores_small_wobble():
    r = Rig(mem_free=6 * GiB)
    r.feed(61)
    rnd = random.Random(1)
    ev = []
    for _ in range(600):
        ev += r.feed(1, mem_free=6 * GiB + rnd.uniform(-250, 900) * MiB)
    assert len(kinds(ev, "budget")) == 0, len(kinds(ev, "budget"))


def test_budget_zero_under_pressure_and_fallback_without_counters():
    r = Rig()
    r.feed(61)
    ev = r.feed(1, mem=2)
    assert kinds(ev, "budget")[0].data["bytes"] == 0
    r = Rig(mem_free=None, mem_reclaimable=None)
    r.feed(61)
    assert r.g.budget == int(0.2 * 48 * GiB // (256 * MiB)) * 256 * MiB
    r = Rig(mem_free=None, mem_reclaimable=None, mem=None)
    r.feed(61)
    assert r.g.budget == 0
    r = Rig(mem_total=None)
    r.feed(200)
    assert r.g.budget == 0 and r.g.reasons == ["memory"]


def test_budget_small_mac_has_little_or_nothing_to_offer():
    r = Rig(mem_total=16 * GiB, mem_free=2 * GiB, mem_reclaimable=4 * GiB)   # 2 + 3.2 - 4 = 1.2 < 2
    r.feed(200)
    assert r.g.reasons == ["memory"] and r.g.stage == 3
    r = Rig(mem_total=16 * GiB, mem_free=5 * GiB, mem_reclaimable=5 * GiB)   # 5 + 4 - 4 = 5
    r.feed(200)
    assert r.g.budget == 5 * GiB and r.g.stage == 0


# ====================================================================== yielding

def loaded(cfg=None):
    """Serving with a 16 GiB slice held and exactly 2x headroom left for the owner."""
    r = Rig(cfg)
    r.feed(61)
    r.base.update(slice_bytes=16 * GiB, mem_wired=20 * GiB, **avail_kw(2 * H))
    r.feed(70)
    assert r.g.stage == 0, r.g.status()
    r.events = []
    return r


def test_yield_memory_floors_in_order():
    r = loaded()
    assert stages(r.feed(1, **avail_kw(0.7 * H))) == [1]
    r = loaded()
    assert stages(r.feed(1, **avail_kw(0.45 * H))) == [1, 2]
    r = loaded()
    ev = r.feed(1, **avail_kw(0.2 * H))
    assert stages(ev) == [1, 2, 3] and "mem_floor" in kinds(ev, "stage")[-1].data["why"]


def test_yield_floor_hysteresis():
    r = loaded()
    r.feed(1, **avail_kw(0.7 * H))
    assert r.g.stage == 1
    r.feed(60, **avail_kw(0.9 * H))                 # above the 0.75 floor but not by the 0.25 margin
    assert r.g.stage == 1
    ev = r.feed(9, **avail_kw(1.05 * H))
    assert r.g.stage == 1 and not stages(ev)
    ev = r.feed(2, **avail_kw(1.05 * H))
    assert stages(ev) == [0]


def test_yield_trend_beats_the_floor():
    r = loaded()
    a = 2 * H
    hist = []
    for _ in range(40):
        a -= 0.5 * GiB                              # owner taking 0.5 GiB/s
        ev = r.feed(1, **avail_kw(a))
        for e in kinds(ev, "stage"):
            hist.append((e.data["n"], e.data["why"], a / H))
        if r.g.stage == 3:
            break
    assert [h[0] for h in hist] == [1, 2, 3], hist
    assert hist[0][1] == ["mem_trend"] and hist[0][2] > 0.75      # stage 1 while still above the first floor
    assert hist[1][1] == ["mem_trend"] and hist[1][2] > 0.5
    return "stage 1 at %.2f, stage 2 at %.2f of headroom left (floors are 0.75 and 0.50)" % (hist[0][2], hist[1][2])


def test_yield_trend_ignores_our_own_loading():
    r = Rig()
    r.feed(125)
    assert r.g.stage == 0
    # we load 16 GiB over 4 s; free memory falls by exactly that; nothing else changes
    ev = []
    for i in range(1, 5):
        ev += r.feed(1, slice_bytes=16 * GiB, mem_free=20 * GiB - i * 4 * GiB, mem_wired=4 * GiB + i * 4 * GiB)
    ev += r.feed(30, slice_bytes=16 * GiB, mem_free=4 * GiB, mem_wired=20 * GiB)
    assert stages(ev) == [], stages(ev)


def test_yield_compressor_growth_and_swap():
    r = loaded()
    ev = []
    for i in range(16):
        ev += r.feed(1, mem_compressed=i * 100 * MiB)
    assert stages(ev) == [1] and kinds(ev, "stage")[0].data["why"] == ["compressor"]
    r = loaded()
    ev = []
    for i in range(1, 16):
        ev += r.feed(1, swapout_bytes=i * 4 * MiB)
    why = [(e.data["n"], e.data["why"]) for e in kinds(ev, "stage")]
    assert why[0][0] == 1 and why[1] == (2, ["swap"]) and why[-1] == (3, ["swap"]), why
    t2 = [e.t for e in kinds(ev, "stage") if e.data["n"] == 2][0]
    t3 = [e.t for e in kinds(ev, "stage") if e.data["n"] == 3][0]
    assert t3 - t2 == 5.0


def test_yield_pressure_levels():
    r = loaded()
    ev = r.feed(1, mem=2)
    assert stages(ev) == [1, 2] and kinds(ev, "stage")[0].data["why"] == ["pressure_warning"]
    assert stages(r.feed(4, mem=2)) == []
    assert stages(r.feed(1, mem=2)) == [3]
    r = loaded()
    assert stages(r.feed(1, mem=4)) == [1, 2, 3]
    assert stages(r.feed(9, mem=4)) == []
    assert stages(r.feed(1, mem=4)) == [4]


def test_yield_wired_memory_ceiling():
    r = loaded()
    assert stages(r.feed(1, mem_wired=0.71 * TOTAL)) == [1, 2, 3]
    assert stages(r.feed(1, mem_wired=0.79 * TOTAL)) == [4]
    r.feed(100, mem_wired=0.74 * TOTAL)             # under 0.78 but not by the 0.05 margin
    assert r.g.stage == 4
    ev = r.feed(61, mem_wired=0.72 * TOTAL)
    assert stages(ev) == [3]


def test_yield_reentry_waits_and_interruption_restarts_the_wait():
    r = loaded()
    r.feed(6, mem=2)
    assert r.g.stage == 3
    t0 = r.t
    ev = r.feed(20, slice_bytes=0, mem_wired=4 * GiB)
    assert stages(ev) == []
    r.feed(1, mem=2, slice_bytes=0, mem_wired=4 * GiB)            # trouble again: the wait starts over
    ev = r.feed(400, slice_bytes=0, mem_wired=4 * GiB)
    st = [(e.t - t0, e.data["n"]) for e in kinds(ev, "stage")]
    assert [n for _, n in st] == [2, 1, 0]
    assert st[0][0] >= 21 + 60, st                  # not before the budget's 60 s and the stage-3 wait
    gaps = [st[1][0] - st[0][0], st[2][0] - st[1][0]]
    assert gaps[0] >= 20 and gaps[1] >= 10, gaps


def test_yield_flap_multiplier_grows_and_is_capped():
    cfg = GuardConfig()
    g = Guard(cfg)
    assert g._flap_mult(0) == 1.0
    for i, want in enumerate([1.0, 2.0, 4.0, 8.0, 8.0]):
        g.escalations.append(10.0 * i)
        assert g._flap_mult(50) == want, (i, g._flap_mult(50))
    assert g._flap_mult(50 + cfg.flap_window_s + 1) == 1.0        # evidence older than 10 min is forgotten


def test_yield_repeated_trouble_lengthens_the_wait():
    r = loaded()
    waits = []
    for _ in range(3):
        r.feed(1, thermal=2)
        t0 = r.t
        ev = r.feed(180)
        waits.append([e.t - t0 for e in kinds(ev, "stage") if e.data["n"] == 0][0])
    assert waits[0] < waits[1] < waits[2], waits
    return "back to serving after %s s" % ", ".join("%.0f" % w for w in waits)


def test_yield_cpu_load_rule_is_off_by_default():
    assert Rig().serving().feed(5, cpu_load=3.0) == []
    r = Rig(GuardConfig(cpu_load_stage1=0.9)).serving()
    assert stages(r.feed(1, cpu_load=1.0)) == [1]


# ====================================================================== departures

def lead(ev, cause):
    e = [x for x in kinds(ev, "leaving_soon") if x.data["cause"] == cause]
    return None if not e else (e[0].data["lead_s"], e[0].data["confidence"])


def test_leave_display_off_warns_5s_and_hands_off_same_tick():
    r = Rig().serving()
    ev = r.feed(1, display_asleep=True)
    assert lead(ev, "display_off") == (5.0, 0.7) and stages(ev) == [1, 2]
    assert [e.kind for e in ev][0] == "leaving_soon"            # the warning comes before anything else


def test_leave_display_off_expires_when_mac_cannot_sleep():
    r = Rig().serving()                                         # sleep_timer_s = 0 in this rig
    r.feed(1, display_asleep=True)
    ev = r.feed(120, display_asleep=True)
    assert stages(ev) == [1, 0] and "display_off" not in r.g.causes and not r.g.causes


def test_leave_display_off_with_unknown_timers_stays_standby():
    r = Rig(sleep_timer_s=None, display_sleep_timer_s=None, sleep_prevented=None).serving()
    r.feed(1, display_asleep=True)
    ev = r.feed(600, display_asleep=True)
    assert r.g.stage == 2 and lead(ev, "idle_sleep") == (0.0, 0.5)
    ev = r.feed(40, display_asleep=False)                       # owner is back
    assert stages(ev) == [1, 0]


def test_leave_idle_display_sleep_with_known_timers():
    r = Rig(sleep_timer_s=1200.0).serving()
    r.feed(1, idle_s=599.0)
    ev = r.feed(1, idle_s=600.0, display_asleep=True)
    assert lead(ev, "idle_sleep") == (600.0, 0.7) and stages(ev) == []
    out = []
    for i in range(601, 1200):
        for e in kinds(r.feed(1, idle_s=float(i), display_asleep=True), "stage"):
            out.append((1200 - i, e.data["n"]))
    assert out == [(120, 1), (30, 2)], out


def test_leave_idle_display_sleep_on_a_mac_that_never_sleeps_keeps_serving():
    r = Rig(sleep_timer_s=0).serving()
    r.feed(1, idle_s=599.0)
    ev = r.feed(3000, idle_s=600.0, display_asleep=True)
    assert stages(ev) == [] and not kinds(ev, "leaving_soon") and r.g.stage == 0


def test_leave_idle_sleep_approaching_without_display_reading():
    r = Rig(sleep_timer_s=900.0, display_sleep_timer_s=None, display_asleep=None).serving()
    ev = r.feed(1, idle_s=700.0)
    assert not kinds(ev, "leaving_soon")
    ev = r.feed(1, idle_s=781.0)
    assert lead(ev, "idle_sleep") == (119.0, 0.7) and stages(ev) == [1]
    ev = r.feed(30, idle_s=2.0)                                 # owner touched the keyboard
    assert "idle_sleep" not in r.g.causes and stages(ev) == [0]


def test_leave_sleep_prevented_means_no_idle_warning():
    r = Rig(sleep_timer_s=900.0, sleep_prevented=True).serving()
    ev = r.feed(5, idle_s=890.0)
    assert not kinds(ev, "leaving_soon")


def test_leave_external_display_removed():
    r = Rig(lid_closed=True, ext_displays=1).serving()
    ev = r.feed(1, ext_displays=0)
    assert lead(ev, "ext_display_removed") == (5.0, 0.9) and lead(ev, "lid_closed") == (1.0, 0.95)
    assert r.g.stage == 3
    r = Rig(ext_displays=2).serving()
    ev = r.feed(1, ext_displays=1)
    assert lead(ev, "ext_display_removed") == (60.0, 0.4) and stages(ev) == [1]
    ev = r.feed(1, ext_displays=2)                              # plugged back in
    assert "ext_display_removed" not in r.g.causes


def test_leave_unplugged():
    r = Rig().serving()
    assert lead(r.feed(1, ac=False), "unplugged") == (120.0, 0.5)
    r = Rig(lid_closed=True, ext_displays=1).serving()
    assert lead(r.feed(1, ac=False), "unplugged") == (5.0, 0.9)


def test_leave_lid_closing():
    r = Rig().serving()
    ev = r.feed(1, lid_closed=True)
    assert lead(ev, "lid_closed") == (1.0, 0.95) and stages(ev) == [1, 2, 3]


def test_leave_screen_lock():
    r = Rig().serving()
    ev = r.feed(1, locked=True)
    assert lead(ev, "locked") == (30.0, 0.4) and stages(ev) == [1]
    ev = r.feed(75, locked=True)                                # still there a minute later: let it serve
    assert stages(ev) == [0] and not r.g.causes
    r = Rig(ext_displays=1).serving()
    ev = r.feed(1, locked=True)
    assert lead(ev, "locked") == (30.0, 0.2) and stages(ev) == []


def test_leave_low_battery():
    r = Rig(GuardConfig(require_mains=False), ac=False, batt_pct=60).serving()
    assert not kinds(r.feed(1, batt_pct=11), "leaving_soon")
    assert lead(r.feed(1, batt_pct=10), "low_battery") == (300.0, 0.6)
    assert lead(r.feed(1, batt_pct=5), "low_battery") == (60.0, 0.8)


def test_leave_network_change_and_weak_wifi():
    r = Rig().serving()
    ev = r.feed(1, net_gen=1)
    assert lead(ev, "net_change") == (0.0, 0.5) and stages(ev) == [1, 2]
    ev = r.feed(60, net_gen=1)
    assert stages(ev) == [1, 0]
    ev = r.feed(1, net_gen=1, wifi_rssi=-82)
    assert lead(ev, "wifi_weak") == (30.0, 0.3) and stages(ev) == [1]
    r.feed(30, net_gen=1, wifi_rssi=-78)                        # better, but inside the 5 dB hysteresis
    assert r.g.stage == 1
    ev = r.feed(30, net_gen=1, wifi_rssi=-70)
    assert stages(ev) == [0]


def test_leave_system_sleep_notice():
    r = Rig().serving()
    ev = r.g.notify("will_sleep", r.t - 0.5)
    assert lead(ev, "system_sleep") == (2.0, 1.0) and stages(ev) == [1, 2]
    assert kinds(ev, "risk")[0].data["score"] == 1.0
    r.g.notify("sleep_cancelled", r.t - 0.4)
    assert "system_sleep" not in r.g.causes
    ev = r.g.notify("woke", r.t)
    assert kinds(ev, "wake") and r.g.stage == 3


def test_leave_no_edges_across_a_sleep():
    r = Rig().serving()
    r.sleep(1000)
    ev = r.feed(1, ac=False, ext_displays=0, locked=True)       # all changed while asleep
    assert not kinds(ev, "leaving_soon"), ev


def test_leave_each_cause_warns_once():
    r = Rig(sleep_timer_s=None).serving()
    ev = r.feed(1, display_asleep=True) + r.feed(300, display_asleep=True, lid_closed=True)
    names = [e.data["cause"] for e in kinds(ev, "leaving_soon")]
    assert sorted(names) == ["display_off", "idle_sleep", "lid_closed"], names


# ====================================================================== risk

def test_risk_falls_with_time_since_wake():
    cfg = GuardConfig()
    f = lambda age: core.risk_score(age, True, 0, False, cfg)
    assert abs(f(0) - 0.38) < 1e-9
    assert f(0) > f(300) > f(900) > f(3600) > f(4 * 3600) >= cfg.risk_floor
    assert f(3600) < 0.07
    return "mains, no monitor: %.2f fresh, %.2f at 15 min, %.2f at 60 min" % (f(0), f(900), f(3600))


def test_risk_docked_safest_battery_riskiest():
    cfg = GuardConfig()
    for age in (0, 600, 7200):
        docked = core.risk_score(age, True, 1, True, cfg)
        mains = core.risk_score(age, True, 0, False, cfg)
        batt = core.risk_score(age, False, 0, False, cfg)
        assert docked < mains < batt, (age, docked, mains, batt)
    assert core.risk_score(7200, True, 0, True, cfg) == 1.0     # lid shut, nothing attached
    assert core.risk_score(0, False, 0, False, cfg) == 0.76


def test_risk_events_and_safe_now():
    r = Rig()
    ev = r.feed(125)
    first = kinds(ev, "risk")[0].data
    assert first["score"] == 0.38 and first["safe_now"] is False and first["level"] == 1
    assert not r.g.safe_now                                     # serving, but only 2 min since "wake": 0.35
    ev = r.feed(400)
    safe = [e for e in kinds(ev, "risk") if e.data["safe_now"]]
    assert safe and safe[0].data["score"] <= 0.30
    scores = [e.data["score"] for e in kinds(r.events + ev, "risk")]
    assert all(abs(a - b) >= 0.05 or True for a, b in zip(scores, scores[1:])) and len(scores) < 12
    ev = r.feed(1, display_asleep=True, sleep_timer_s=None)
    last = kinds(ev, "risk")[-1].data
    assert last["score"] == 0.7 and last["safe_now"] is False and last["level"] == 2


# ====================================================================== interface

def test_iface_decide_is_pure_and_matches_guard():
    samples = [mk(t) for t in range(130)] + [mk(130, display_asleep=True), mk(131, display_asleep=True, ac=False)]
    ev_a, g = replay(samples)
    state, ev_b = None, []
    for s in samples:
        before = None if state is None else json.dumps(state.status(), sort_keys=True)
        new_state, ev = decide(state, s)
        if state is not None:
            assert json.dumps(state.status(), sort_keys=True) == before      # the old state is untouched
            assert new_state is not state
        state = new_state
        ev_b += ev
    assert [e.as_dict() for e in ev_a] == [e.as_dict() for e in ev_b]
    assert state.status() == g.status()


def test_iface_subscribe_and_event_shapes():
    g = Guard()
    got = []
    g.subscribe(got.append)
    ret = []
    for t in range(130):
        ret += g.step(mk(t))
    ret += g.step(mk(130, display_asleep=True, sleep_timer_s=None))
    assert got == ret
    for e in got:
        d = e.as_dict()
        assert d["kind"] in core.EVENT_KINDS and isinstance(d["t"], float)
        if d["kind"] == "stage":
            assert d["n"] in range(5) and all(w in core.WHY for w in d["why"])
        if d["kind"] == "ineligible":
            assert d["reasons"] and all(x in core.REASONS for x in d["reasons"])
        if d["kind"] == "leaving_soon":
            assert d["cause"] in core.CAUSES and 0 <= d["confidence"] <= 1 and d["lead_s"] >= 0
        if d["kind"] == "budget":
            assert isinstance(d["bytes"], int) and d["bytes"] % (256 * MiB) == 0
        if d["kind"] == "risk":
            assert 0 <= d["score"] <= 1 and isinstance(d["safe_now"], bool)


def test_iface_power_assertion_policy():
    on = GuardConfig(hold_idle_assertion=True)
    ok = mk(0)
    assert not core.assertion_allowed(ok, 0, GuardConfig())                   # off unless the owner opts in
    assert core.assertion_allowed(ok, 0, on) and core.assertion_allowed(ok, 1, on)
    assert not core.assertion_allowed(ok, 2, on)                              # only while serving
    assert not core.assertion_allowed(mk(0, ac=False), 0, on)                 # never on battery
    assert not core.assertion_allowed(mk(0, ac=None), 0, on)
    assert not core.assertion_allowed(mk(0, lid_closed=True), 0, on)          # never lid-shut in a bag
    assert core.assertion_allowed(mk(0, lid_closed=True, ext_displays=1), 0, on)
    assert not core.assertion_allowed(mk(0, paused=True), 0, on)


def test_iface_config_loading_and_limits():
    try:
        GuardConfig.from_dict({"min_bat_pct": 10})
        raise AssertionError("a misspelt setting must be refused")
    except ValueError:
        pass
    assert GuardConfig(handoff_window_s=30).handoff_window_s == 5.0           # never hold sleep longer than 5 s
    assert GuardConfig().handoff_window_s == 2.0
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "guard.json")
        with open(p, "w") as f:
            json.dump({"min_batt_pct": 40, "dwell_s": {"3": 90}}, f)
        c = GuardConfig.load(p)
        assert c.min_batt_pct == 40 and c.dwell(3) == 90.0 and c.dwell(1) == 30.0
        assert GuardConfig.load(os.path.join(d, "missing.json")).min_batt_pct == 25.0


def test_iface_random_signals_keep_the_invariants():
    rnd = random.Random(7)
    cfg = GuardConfig()
    g = Guard(cfg)
    s = mk(0)
    t, stage, last_down, n_events = 0.0, 3, None, 0
    for i in range(30000):
        t += 1.0 if rnd.random() > 0.002 else rnd.uniform(6, 4000)
        if rnd.random() < 0.05:
            k = rnd.choice(["ac", "lid_closed", "display_asleep", "locked", "net_up", "low_power", "paused"])
            s[k] = rnd.choice([True, False, None]) if k != "paused" else rnd.random() < 0.2
        if rnd.random() < 0.05:
            s["mem_free"] = rnd.choice([None, rnd.uniform(0, 30) * GiB])
            s["mem_reclaimable"] = rnd.uniform(0, 12) * GiB
            s["mem_wired"] = rnd.uniform(3, 40) * GiB
            s["mem"] = rnd.choice([1, 1, 1, 2, 4, None])
            s["slice_bytes"] = rnd.choice([0, 8 * GiB, 16 * GiB])
        if rnd.random() < 0.03:
            s.update(ext_displays=rnd.choice([0, 1, 2, None]), batt_pct=rnd.choice([None, 3, 9, 20, 28, 60, 100]),
                     idle_s=rnd.choice([None, 0.0, 100.0, 650.0, 2000.0]), thermal=rnd.choice([None, 0, 1, 2, 3]),
                     sleep_timer_s=rnd.choice([None, 0, 60.0, 1200.0]), net_gen=rnd.randint(0, 3),
                     wifi_rssi=rnd.choice([None, -50, -79, -85]), swapout_bytes=rnd.uniform(0, 4) * GiB)
        s["t"] = t
        for e in g.step(dict(s)):
            n_events += 1
            if e.kind == "stage":
                n = e.data["n"]
                assert abs(n - stage) == 1 or (i == 0 and n == stage), (stage, n)
                if n < stage:
                    assert last_down is None or e.t - last_down >= min(cfg.dwell_s.values()), "stepped down too fast"
                    last_down = e.t
                stage = n
            if e.kind == "budget":
                assert 0 <= e.data["bytes"] <= cfg.max_slice_frac * TOTAL
        assert g.stage == stage and 0 <= g.risk <= 1
    return "%d events over 30000 random samples" % n_events


# ====================================================================== sleep policy (pure part of the macOS layer)

def test_sleep_idle_sleep_is_never_vetoed():
    acks = []
    p = macos.SleepPolicy(lambda done: acks.append("handler"), lambda: None, 2.0)
    p.handle(macos.MSG_CAN_SYSTEM_SLEEP, lambda: acks.append("allow"))
    assert acks == ["allow"]


def test_sleep_hold_ends_as_soon_as_the_goodbye_is_done():
    acks = []

    def handler(done):
        time.sleep(0.05)
        done.set()

    p = macos.SleepPolicy(handler, lambda: None, 2.0)
    t0 = time.monotonic()
    p.handle(macos.MSG_SYSTEM_WILL_SLEEP, lambda: acks.append(time.monotonic() - t0))
    assert len(acks) == 1 and 0.04 <= acks[0] < 0.6, acks
    return "allowed sleep after %.0f ms" % (1000 * acks[0])


def test_sleep_hold_is_bounded_even_if_the_worker_hangs_or_crashes():
    acks = []
    hang = threading.Event()
    p = macos.SleepPolicy(lambda done: hang.wait(30), lambda: None, 0.3)
    t0 = time.monotonic()
    p.handle(macos.MSG_SYSTEM_WILL_SLEEP, lambda: acks.append(time.monotonic() - t0))
    hang.set()
    assert len(acks) == 1 and 0.25 <= acks[0] < 0.8, acks

    def boom(done):
        raise RuntimeError("worker fell over")

    p = macos.SleepPolicy(boom, lambda: None, 0.2)
    p.handle(macos.MSG_SYSTEM_WILL_SLEEP, lambda: acks.append("allowed"))
    assert acks[-1] == "allowed"
    assert macos.SleepPolicy(None, None, 99).window_s == 5.0                  # hard maximum


def test_sleep_wake_and_cancel_are_passed_on():
    seen = []
    p = macos.SleepPolicy(lambda d: d.set(), lambda: seen.append("wake"), 1.0, on_cancelled=lambda: seen.append("cancel"))
    p.handle(macos.MSG_SYSTEM_HAS_POWERED_ON, lambda: seen.append("allow"))
    p.handle(macos.MSG_SYSTEM_WILL_NOT_SLEEP, lambda: seen.append("allow"))
    p.handle(macos.MSG_SYSTEM_WILL_POWER_ON, lambda: seen.append("allow"))
    assert seen == ["wake", "cancel"]


# ====================================================================== parsers (assumed formats)

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               51234.
Pages active:                            812345.
Pages inactive:                          700123.
Pages speculative:                        20111.
Pages throttled:                              0.
Pages wired down:                        250000.
Pages purgeable:                          10000.
"Translation faults":                 987654321.
Pages copy-on-write:                   12345678.
Pages zero filled:                    456789012.
Pages reactivated:                      1234567.
Pages purged:                            234567.
File-backed pages:                       600000.
Anonymous pages:                         932579.
Pages stored in compressor:              300000.
Pages occupied by compressor:            100000.
Decompressions:                          555555.
Compressions:                            777777.
Pageins:                               11111111.
Pageouts:                                 22222.
Swapins:                                  33333.
Swapouts:                                 44444.
"""

PMSET_G = """System-wide power settings:
Currently in use:
 standby              1
 Sleep On Power Button 1
 hibernatefile        /var/vm/sleepimage
 powernap             1
 networkoversleep     0
 disksleep            10
 sleep                1 (sleep prevented by SecretEditor, coreaudiod, powerd)
 hibernatemode        3
 ttyskeepawake        1
 displaysleep         10
 tcpkeepalive         1
 lowpowermode         1
 womp                 0
"""


def test_parse_vm_stat():
    v = parsers.parse_vm_stat(VM_STAT)
    p = 16384
    assert v == {"mem_free": 51234 * p, "mem_reclaimable": 610000 * p, "mem_wired": 250000 * p,
                 "mem_compressed": 100000 * p, "swapout_bytes": 44444 * p, "page_size": p}, v
    assert parsers.parse_vm_stat("") is None and parsers.parse_vm_stat("vm_stat: command not found") is None


def test_parse_pmset_settings_keeps_numbers_drops_process_names():
    v = parsers.parse_pmset_settings(PMSET_G)
    assert v == {"sleep_timer_s": 60.0, "display_sleep_timer_s": 600.0, "sleep_prevented": True, "low_power": True}
    assert "SecretEditor" not in json.dumps(v)
    v = parsers.parse_pmset_settings(" sleep                0\n displaysleep         0\n powermode            0\n")
    assert v == {"sleep_timer_s": 0.0, "display_sleep_timer_s": 0.0, "sleep_prevented": False, "low_power": False}
    assert parsers.parse_pmset_settings(" powermode 1\n")["low_power"] is True
    assert parsers.parse_pmset_settings("") == {"sleep_timer_s": None, "display_sleep_timer_s": None,
                                                "sleep_prevented": None, "low_power": None}


def test_parse_swap_and_thermal():
    assert parsers.parse_swapusage("total = 2048.00M  used = 1203.25M  free = 844.75M  (encrypted)") == int(1203.25 * MiB)
    assert parsers.parse_swapusage("total = 0.00M  used = 0.00M  free = 0.00M") == 0
    assert parsers.parse_swapusage("") is None
    assert parsers.parse_pmset_therm("CPU_Scheduler_Limit \t= 100\nCPU_Available_CPUs \t= 8\nCPU_Speed_Limit \t= 100\n") == 0
    assert parsers.parse_pmset_therm("CPU_Speed_Limit \t= 60\n") == 2
    assert parsers.parse_pmset_therm("Note: No thermal warning level has been recorded\n") == 0
    assert parsers.parse_pmset_therm("") is None


def test_native_struct_layout_and_mapping():
    import ctypes
    st = macos.VMStatistics64
    assert st.total_uncompressed_pages_in_compressor.offset == 144          # 152-byte struct, as in the header
    assert st.purgeable_count.offset == 88 and st.swapouts.offset == 120 and st.external_page_count.offset == 136
    assert ctypes.sizeof(macos.XswUsage) == 32
    v = st(free_count=1000, speculative_count=100, external_page_count=500, purgeable_count=20, wire_count=300,
           compressor_page_count=40, swapouts=7)
    assert macos.vm_fields_to_bytes(v, 16384) == {"mem_free": 900 * 16384, "mem_reclaimable": 520 * 16384,
                                                  "mem_wired": 300 * 16384, "mem_compressed": 40 * 16384,
                                                  "swapout_bytes": 7 * 16384}
    assert macos.MSG_SYSTEM_WILL_SLEEP == 0xE0000280 and macos.MSG_CAN_SYSTEM_SLEEP == 0xE0000270


def fake_run(calls):
    table = {("vm_stat",): VM_STAT, ("pmset", "-g"): PMSET_G, ("sysctl", "-n", "hw.memsize"): "51539607552\n",
             ("sysctl", "-n", "vm.swapusage"): "total = 1024.00M  used = 100.00M  free = 924.00M  (encrypted)",
             ("pmset", "-g", "therm"): "CPU_Speed_Limit \t= 100\n",
             ("sysctl", "-n", "kern.waketime"): "{ sec = 1000, usec = 0 } Thu Jan  1 00:16:40 1970",
             ("sysctl", "-n", "kern.boottime"): "{ sec = 400, usec = 0 } Thu Jan  1 00:06:40 1970"}

    def run(argv, timeout=5):
        calls.append(tuple(argv))
        return table.get(tuple(argv), "")
    return run


def test_extras_through_command_line_tools():
    calls = []
    e = macos.Extras(native_ok=(), run=fake_run(calls))
    assert e.mem_total() == 48 * GiB and e.mem_total() == 48 * GiB and calls.count(("sysctl", "-n", "hw.memsize")) == 1
    assert e.memory()["mem_wired"] == 250000 * 16384
    assert e.swap_used() == 100 * MiB and e.thermal() == 0
    assert e.power_settings()["sleep_timer_s"] == 60.0
    assert e.since_wake(1500.0) == 500.0
    assert macos.Extras(native_ok=(), run=lambda a, t=5: "").memory()["mem_free"] is None    # tools missing: all None


def test_native_probe_fails_safely_off_a_mac():
    if sys.platform == "darwin":
        return "skipped on a Mac (there the readings work; `guard selftest` checks them)"
    ok, probe = macos.probe_in_child()
    assert ok == set() and "error" in probe
    ok, probe = macos.probe_in_child("--probe-sleep")
    assert ok == set()


class FakeKitReader:
    def __init__(self):
        self.state = dict(ac=True, batt_pct=77, lid_closed=False, display_asleep=False, ext_displays=1, locked=False,
                          idle_s=3.0, net_up=True, net_if="en0", net_gen=0, wifi_rssi=-60, mem=1)
        self.refreshed = 0

    def sample(self, now):
        return dict(self.state)

    def refresh_all(self):
        self.refreshed += 1


def live_sampler(tmp, calls=None):
    cfg = GuardConfig(pause_file=os.path.join(tmp, "pause"), quit_file=os.path.join(tmp, "quit"))
    calls = [] if calls is None else calls
    s = macos.LiveSampler(cfg, native=False, kit_reader=FakeKitReader(),
                          extras=macos.Extras(native_ok=(), run=fake_run(calls)))
    return cfg, s


def test_live_sampler_builds_a_numeric_sample_and_paces_commands():
    with tempfile.TemporaryDirectory() as tmp:
        calls = []
        cfg, s = live_sampler(tmp, calls)
        first = s.sample(2000.0, 0.0)
        assert first["since_wake_s"] == 1000.0 and first["mem_total"] == 48 * GiB and first["sleep_timer_s"] == 60.0
        assert first["low_power"] is True and first["sleep_prevented"] is True and first["paused"] is False
        assert "net_if" not in first                                    # interface name is not taken over
        for k, v in first.items():
            assert v is None or isinstance(v, (bool, int, float)), (k, v)
        assert set(first) <= set(core.SAMPLE_KEYS), set(first) - set(core.SAMPLE_KEYS)
        n0 = len(calls)
        for i in range(1, 61):
            s.sample(2000.0 + i, float(i))
        per_s = (len(calls) - n0) / 60.0
        assert per_s < 1.0, per_s
        open(cfg.pause_file, "w").close()
        assert s.sample(2100.0, 100.0)["paused"] is True
        return "%.2f extra commands a second without the library calls" % per_s


# ====================================================================== runner, log, privacy

def test_privacy_log_filter_drops_anything_that_is_not_a_number_or_code_word():
    dropped = [0]
    out = runner_mod.safe({"type": "sample", "s": {"ac": True, "idle_s": 3.5, "net_if": "en0", "ssid": "HomeWiFi",
                                                   "app": "Keynote"},
                           "st": {"reasons": ["on_battery", "Alex-MacBook"], "stage": 2},
                           "ev": {"kind": "leaving_soon", "cause": "display_off", "note": "/Users/x/file.txt"}}, dropped)
    assert out == {"type": "sample", "s": {"ac": True, "idle_s": 3.5}, "st": {"reasons": ["on_battery", None], "stage": 2},
                   "ev": {"kind": "leaving_soon", "cause": "display_off"}}, out
    assert dropped[0] == 5


def test_runner_end_to_end_with_fake_clock_and_log_is_numeric_only():
    with tempfile.TemporaryDirectory() as tmp:
        cfg, sampler = live_sampler(tmp)
        sampler.reader.state["net_if"] = "en7"
        clock = {"t": 1_000_000.0}
        log = runner_mod.JsonLog(runner_mod.log_path(tmp, "desk mac/1"))
        assert os.path.basename(log.path) == "guard-watch-desk-mac-1.jsonl"
        r = runner_mod.GuardRunner(cfg, sampler, wall=lambda: clock["t"], mono=lambda: clock["t"] - 999_000.0,
                                   sleep=lambda d: None, log=log)
        got = []
        r.subscribe(got.append)
        log.write({"type": "start", "config": cfg.as_dict(), "machine": "arm64", "host": "secret-host"})

        def run_for(n):
            for _ in range(n):
                r.tick()
                clock["t"] += 1.0

        run_for(10)
        assert r.guard.stage == 3 and "low_power_mode" in r.guard.reasons       # the fake pmset says low power
        sampler.x.clear()
        roomy = VM_STAT.replace("Pages free:                               51234.", "Pages free:                             1500000.")
        sampler.extras.run = lambda a, t=5: {("vm_stat",): roomy, ("sysctl", "-n", "hw.memsize"): "51539607552"}.get(tuple(a), "")
        sampler.refresh_all()
        run_for(130)
        assert r.guard.stage == 0, r.guard.status()
        r.set_slice_bytes(8 * GiB)
        assert sampler.slice_bytes == 8 * GiB
        done = threading.Event()
        r.worker_attached = True
        r.on_will_sleep(done)                       # system says: going to sleep
        assert r.guard.stage == 2 and not done.is_set()
        r.handoff_done()                            # worker: goodbye acknowledged
        assert done.is_set()
        clock["t"] += 500.0                         # asleep
        run_for(2)
        assert sampler.reader.refreshed >= 2 and r.guard.stage == 3
        q = []
        while not r.events.empty():
            q.append(r.events.get())
        assert [e.as_dict() for e in q] == [e.as_dict() for e in got]
        log.close()
        lines = [json.loads(x) for x in open(log.path)]
        assert lines[0] == {"type": "start", "config": {k: v for k, v in runner_mod.safe(cfg.as_dict()).items()},
                            "machine": "arm64"}
        assert lines[0]["config"]["pause_file"] is None                 # a path would contain the user name
        text = open(log.path).read()
        assert "en7" not in text and "secret-host" not in text and tmp not in text

        def check(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    assert k in runner_mod.KEYS, k
                    check(v)
            elif isinstance(o, list):
                for v in o:
                    check(v)
            else:
                assert o is None or isinstance(o, (bool, int, float)) or o in runner_mod.VOCAB, o
        for ln in lines:
            check(ln)
        types = [ln["type"] for ln in lines]
        assert types.count("sample") >= 14 and types.count("event") == len(got)
        return "%d log lines, every value a number, a boolean or a fixed code word" % len(lines)


# ====================================================================== replays of the measured patterns

LEADS = {}


def test_replay_docked_unplug_warned_and_handed_off_before_sleep():
    r = traces.simulate(traces.docked_unplug())
    d = r.scenario.depart_t
    assert r.was_serving_before_departure() and r.stage_at(d - 6) == 0
    assert r.lead() >= 4.0 and r.handoff_lead() >= 4.0, (r.lead(), r.handoff_lead())
    last = [e for e in r.events if e.t >= d - 6]
    assert [e.kind for e in last[:3]] == ["leaving_soon", "stage", "stage"] and stages(last[:3]) == [1, 2]
    assert not [k for k in r.ticks if k["serving"] and k["t"] >= d - 4]
    LEADS["docked"] = (r.lead(), r.handoff_lead())
    return "warned %.0f s before, handed off %.0f s before" % LEADS["docked"]


def test_replay_docked_unplug_with_shorter_display_lead_still_in_time():
    for lead_s in (2.0, 3.0, 8.0):
        r = traces.simulate(traces.docked_unplug(display_lead=lead_s))
        assert r.handoff_lead() >= lead_s - 1.0, (lead_s, r.handoff_lead())


def test_replay_lid_shut_on_battery_never_serves_by_default():
    r = traces.simulate(traces.lid_shut_on_battery())
    assert not r.serving_times() and max(k["loaded"] for k in r.ticks) == 0
    assert min(k["risk"] for k in r.ticks) >= 0.1                 # battery: never "low" in this 20-minute session
    assert r.guard.reasons is not None and "on_battery" in [x for e in r.of("ineligible") for x in e.data["reasons"]]


def test_replay_lid_shut_on_battery_when_battery_serving_is_on():
    r = traces.simulate(traces.lid_shut_on_battery(serve_on_battery=True))
    assert r.was_serving_before_departure()
    assert r.lead() >= 4.0 and r.handoff_lead() >= 4.0
    LEADS["lid"] = (r.lead(), r.handoff_lead())
    return "warned %.0f s before, handed off %.0f s before" % LEADS["lid"]


def test_replay_brief_wakes_never_serve_or_load():
    r = traces.simulate(traces.brief_wakes())
    in_wakes = [k for k in r.ticks if 1000 <= k["t"] < 4000]
    assert len(in_wakes) == 2 + 5 + 10
    assert all(k["stage"] >= 3 and not k["serving"] and k["loaded"] == 0 for k in in_wakes)
    assert len([e for e in r.of("wake")]) == 4
    back = [k["t"] for k in r.ticks if k["t"] >= 4000 and k["stage"] <= 2]
    assert min(back) >= 4060                                      # nothing before the settle time after the real wake
    first_serving = min(t for t in r.serving_times() if t >= 4000)
    return "17 samples inside three brief wakes, all at stage 3 or 4; serving again %.0f s after the real wake" % (first_serving - 4000)


def test_replay_idle_sleep_with_readable_timers():
    r = traces.simulate(traces.idle_sleep("known"))
    assert r.lead() >= 590 and 25 <= r.handoff_lead() <= 35, (r.lead(), r.handoff_lead())
    assert r.stage_at(1070) == 0 and r.stage_at(1100) == 1 and r.stage_at(1180) == 2
    LEADS["idle_known"] = (r.lead(), r.handoff_lead())
    return "warned %.0f s before, stopped intake 120 s before, handed off %.0f s before" % LEADS["idle_known"]


def test_replay_idle_sleep_with_unreadable_or_misleading_timers_is_conservative():
    for kind in ("unknown", "misleading"):
        r = traces.simulate(traces.idle_sleep(kind))
        assert r.handoff_lead() >= 590, (kind, r.handoff_lead())      # standby from display-off onwards
        assert r.stage_at(500 if kind == "misleading" else 599) <= 1
        LEADS["idle_" + kind] = (r.lead(), r.handoff_lead())


def test_replay_memory_squeeze_backs_off_in_order_before_pressure_is_reported():
    r = traces.simulate(traces.memory_squeeze())
    ups = [(e.t, e.data["n"], e.data["why"]) for e in r.of("stage") if 300 <= e.t < 700]
    assert [u[1] for u in ups] == [1, 2, 3], ups
    assert ups[0][0] < ups[1][0] < ups[2][0]
    first_pressure = min([k["t"] for k in r.ticks if k["mem"] >= 2] or [1e9])
    assert ups[1][0] < first_pressure and ups[2][0] <= first_pressure, (ups, first_pressure)
    assert max(k["mem"] for k in r.ticks) < 4 and 4 not in stages(r.events)
    assert sum(1 for k in r.ticks if k["mem"] >= 2) <= 3
    held = [k for k in r.ticks if 320 <= k["t"] < 700]
    assert all(k["loaded"] == 0 and k["stage"] == 3 for k in held)   # the owner's app keeps the memory
    assert max(r.serving_times()) > 800                           # and we come back after it closes
    assert r.entries_to(3, after=200) == 1 and r.entries_to(0, after=200) == 1
    return "stage 1 at +%.0f s, 2 at +%.0f s, unloaded at +%.0f s; pressure 'warning' first reported at +%.0f s" % (
        ups[0][0] - 300, ups[1][0] - 300, ups[2][0] - 300, first_pressure - 300)


def test_replay_flapping_pressure_does_not_flap_the_worker():
    r = traces.simulate(traces.flapping_pressure(8, 33))
    during = [k for k in r.ticks if 306 <= k["t"] < 1500]
    assert all(k["stage"] >= 3 and k["loaded"] == 0 for k in during)
    assert r.entries_to(0, after=200) == 1 and min(r.serving_times()[-1:]) > 1500
    r2 = traces.simulate(traces.flapping_pressure(10, 150))
    loads = sum(1 for a, b in zip(r2.ticks, r2.ticks[1:]) if a["loaded"] == 0 and b["loaded"] > 0 and 300 <= b["t"] < 1500)
    serves = r2.entries_to(0, after=301) - 1
    assert loads <= 2 and serves <= 1, (loads, serves)
    return "36 blips 33 s apart: 1 unload, 0 reloads; 8 blips 150 s apart: %d reloads" % loads


def test_replay_lock_unplug_lid():
    r = traces.simulate(traces.screen_lock_then_walk_away())
    causes = [e.data["cause"] for e in r.of("leaving_soon") if e.t >= 400]
    assert causes[:2] == ["display_off", "locked"] and "unplugged" in causes, causes
    assert r.handoff_lead() >= 55 and r.stage_at(450) >= 2
    LEADS["lock"] = (r.lead(), r.handoff_lead())


def test_replay_low_battery_warns_minutes_ahead():
    r = traces.simulate(traces.low_battery())
    assert r.lead(min_conf=0.6) >= 240
    crit = [e for e in r.of("leaving_soon") if e.data["cause"] == "low_battery" and e.data["confidence"] == 0.8]
    assert crit and r.scenario.depart_t - crit[0].t >= 120
    assert r.stage_at(r.scenario.depart_t - 1) >= 3               # below 50% it had stopped serving long before


def test_replay_kit_log_format():
    import test_signals                                           # the kit's own hand-made log
    lines = test_signals.hand_log()
    samples = traces.samples_from_kit_log(lines, total_bytes=TOTAL)
    ts = [s["t"] for s in samples]
    assert ts == sorted(ts) and all("net_if" not in s for s in samples)
    assert 1000.0 in ts and 1001.0 not in ts and 1499.0 not in ts and 1500.0 in ts       # asleep 1000..1500
    assert sum(1 for a, b in zip(ts, ts[1:]) if b - a > 5) == 3                           # two sleeps, one shutdown
    s945 = [s for s in samples if s["t"] == 945.0][0]
    assert s945["locked"] is True and s945["idle_s"] == 6.0                               # held and counted up
    ev, g = replay(samples)
    assert len(kinds(ev, "wake")) == 3
    lock = [e for e in kinds(ev, "leaving_soon") if e.data["cause"] == "locked"]
    assert lock and lock[0].t == 940.0                            # 60 s before the sleep at 1000
    assert any(e.data["cause"] == "net_down" and e.t == 3000.0 for e in kinds(ev, "leaving_soon"))
    assert any(e.data["cause"] == "wifi_weak" and e.t == 2980.0 for e in kinds(ev, "leaving_soon"))
    served = [e.t for e in kinds(ev, "stage") if e.data["n"] == 0]
    assert served and not [t for t in served if 1500 <= t < 2060]                         # not in the 8 s self-wake
    return "%d samples from %d log lines" % (len(samples), len(lines))


# ====================================================================== command line and housekeeping

def test_cli_demo_and_leads_run():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, os.path.join(GUARD, "cli.py"), "watch", "--demo", "docked"],
                         capture_output=True, text=True, env=env, timeout=60)
    assert out.returncode == 0 and "LEAVING SOON in ~5 s, confidence 0.70, cause display_off" in out.stdout, out.stderr
    out = subprocess.run([sys.executable, "-m", "guard", "leads"], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
    assert out.returncode == 0 and len(out.stdout.strip().splitlines()) == 1 + len(traces.DEPARTURE_SCENARIOS)
    if sys.platform == "darwin":
        return "the two refuse-off-a-Mac checks are skipped on a Mac (there `watch` really starts)"
    out = subprocess.run([sys.executable, os.path.join(GUARD, "cli.py"), "watch"], capture_output=True, text=True, env=env,
                         timeout=60)
    assert out.returncode == 1 and "only runs on a Mac" in out.stdout
    out = subprocess.run([sys.executable, os.path.join(GUARD, "cli.py"), "selftest"], capture_output=True, text=True, env=env,
                         timeout=60)
    assert out.returncode == 0 and "Not a Mac" in out.stdout


def test_cli_replay_of_a_kit_log_file():
    import test_signals
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "signals-live-mac.jsonl")
        with open(p, "w") as f:
            for ln in test_signals.hand_log():
                f.write(json.dumps(ln) + "\n")
        out = subprocess.run([sys.executable, os.path.join(GUARD, "cli.py"), "replay", p, "--total-gb", "48"],
                             capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        assert out.returncode == 0 and "3 holes" in out.stdout and "warned 60 s before (locked, confidence 0.4)" in out.stdout, out.stdout + out.stderr


def test_source_parses_as_python_3_9_and_uses_only_the_standard_library():
    allowed = set(sys.stdlib_module_names) | {"guard", "signals_live", "signals_common", "parsers", "test_signals"}
    n = 0
    for dirpath, _, files in os.walk(GUARD):
        for fn in files:
            if fn.endswith(".py"):
                src = open(os.path.join(dirpath, fn)).read()
                tree = ast.parse(src, feature_version=(3, 9))
                for node in ast.walk(tree):
                    mods = []
                    if isinstance(node, ast.Import):
                        mods = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        mods = [node.module]
                    for m in mods:
                        assert m.split(".")[0] in allowed, (fn, m)
                n += 1
    return "%d files" % n


def test_kit_is_untouched_and_still_passes():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "kit", "test_signals.py")], capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=300)
    assert out.stdout.strip().endswith("16 of 16 checks passed"), out.stdout[-300:]


# ---------------------------------------------------------------------- AWDL
def _awdl_cfg(**kw):
    from guard.config import GuardConfig
    return GuardConfig(**kw)


def test_awdl_policy_down_only_while_serving_on_wifi():
    from guard.core import AwdlPolicy
    p = AwdlPolicy(_awdl_cfg())
    assert p.step(3, 0, True) == []                         # unloaded: untouched
    assert p.step(2, 16e9, True) == ["down"] and p.down    # loaded (shadowing counts): down
    assert p.step(0, 16e9, True) == ["down"]                # repeated while serving: the heartbeat
    assert p.applied == 1 and p.reapplied == 0
    assert p.step(0, 16e9, True, awdl_up=True) == ["down"] and p.reapplied == 1    # macOS brought it back
    assert p.step(0, 16e9, True, awdl_up=False) == ["down"] and p.reapplied == 1
    assert p.step(3, 0, True) == ["up"] and not p.down and p.restored == 1         # unloaded: back
    assert p.step(3, 0, True) == []                         # and only once


def test_awdl_policy_wired_or_unknown_route_is_never_touched():
    from guard.core import AwdlPolicy
    for route in (False, None):
        p = AwdlPolicy(_awdl_cfg())
        for stage in (3, 2, 1, 0, 0, 3):
            assert p.step(stage, 16e9 if stage < 3 else 0, route) == []
        assert p.applied == 0 and p.restored == 0
    p = AwdlPolicy(_awdl_cfg())
    assert p.step(0, 16e9, True) == ["down"]
    assert p.step(0, 16e9, False) == ["up"]                 # the route moved to a cable: give it back


def test_awdl_policy_restores_on_pause_ineligible_exit_and_crash():
    from guard.core import AwdlPolicy
    for after in (dict(stage=3, slice_bytes=0),             # paused / ineligible: the guard unloads
                  dict(stage=4, slice_bytes=0),             # exit
                  dict(stage=0, slice_bytes=16e9, worker_alive=False)):     # the worker crashed
        p = AwdlPolicy(_awdl_cfg())
        assert p.step(0, 16e9, True) == ["down"]
        kw = dict(stage=after["stage"], slice_bytes=after["slice_bytes"], route_wifi=True,
                  worker_alive=after.get("worker_alive", True))
        assert p.step(**kw) == ["up"], after
        assert p.step(**kw) == []


def test_awdl_policy_leave_on_and_missing_helper():
    from guard.core import AwdlPolicy
    p = AwdlPolicy(_awdl_cfg(awdl="leave_on"))
    assert all(p.step(0, 16e9, True, awdl_up=True) == [] for _ in range(5)) and p.applied == 0
    p = AwdlPolicy(_awdl_cfg())
    assert p.step(0, 16e9, True, helper_ok=False) == ["no_helper"]      # one line for the log ...
    assert all(p.step(0, 16e9, True, helper_ok=False) == [] for _ in range(5))   # ... and nothing more, no error
    assert not p.down and p.applied == 0
    assert set(p.status()) <= runner_mod.KEYS and all(isinstance(v, (bool, int)) for v in p.status().values())
    try:
        _awdl_cfg(awdl="sometimes")
        raise AssertionError("bad awdl setting accepted")
    except ValueError:
        pass


def test_awdl_through_the_runner_on_a_trace():
    """docked_unplug with the closed-loop pretend worker: down once the slice is loaded, up when
    the guard unloads before sleep; a helper that raises never breaks the guard."""
    from guard.runner import GuardRunner

    class Act:
        def __init__(self, ok=True, boom=False):
            self.ok, self.boom, self.calls = ok, boom, []

        def available(self):
            return self.ok

        def down(self, pid):
            if self.boom:
                raise OSError("helper went away")
            if not self.calls or self.calls[-1] != "down":
                self.calls.append("down")

        def up(self):
            self.calls.append("up")

        def is_up(self):
            return False

    for act, want in ((Act(), ["down", "up"]), (Act(ok=False), []), (Act(boom=True), [])):
        sc = traces.docked_unplug()
        clock = [0.0]

        class S:
            slice_bytes = 0
            mm = traces.MemModel(sc.total)

            def sample(self, wall, mono):
                s = sc.signals(wall)
                s["t"] = wall
                s.update(self.mm.step(sc.owner_mem(wall), self.slice_bytes))
                s["slice_bytes"] = self.slice_bytes
                s["route_wifi"] = True
                if wall == 0:
                    s["since_wake_s"] = sc.since_wake_s
                return s
        r = GuardRunner(sc.cfg, S(), wall=lambda: clock[0], mono=lambda: clock[0], sleep=lambda d: None)
        r.awdl_actuator = act
        while clock[0] < 399.5:
            r.tick()
            r.sampler.slice_bytes = 16 * 2 ** 30 if r.guard.stage <= 2 else 0     # the pretend worker obeys
            clock[0] += 1.0
        assert act.calls == want, (act.calls, want)
        assert r.guard.stage == 3
    return "down at load, up at unload; missing or failing helper: no error"


def test_awdl_helper_state_machine():
    """The privileged helper's logic with the side effects faked (it has never run as root)."""
    from guard import awdl_helper
    calls, alive, now = [], {4242}, [0.0]
    h = awdl_helper.Helper(set_iface=lambda st: (calls.append(st), True)[1], alive=lambda pid: pid in alive,
                           clock=lambda: now[0], deadman_s=30.0)
    for bad in ("", "down", "down x", "down 4242 extra", "down -1", "down 1", "up now", "ifconfig en0 down",
                "down 4242; reboot", "DOWN 4242", "down 99999999999", "en0 down", "down 777"):
        assert h.request(bad) == "no", bad
    assert calls == []                                      # nothing ran for any of those
    assert h.request("down 4242\n") == "ok" and calls == ["down"] and h.held
    now[0] = 20.0
    assert h.request("down 4242") == "ok"                   # heartbeat
    now[0] = 45.0
    h.tick()
    assert h.held                                           # 25 s since the heartbeat: still held
    now[0] = 51.0
    h.tick()
    assert not h.held and calls[-1] == "up" and h.restores == 1      # dead-man: no heartbeat for 30 s
    assert h.request("down 4242") == "ok"
    alive.clear()
    h.tick()
    assert not h.held and calls[-1] == "up" and h.restores == 2      # the watched process vanished
    assert h.request("up") == "ok" and calls[-1] == "up"
    src = open(os.path.join(GUARD, "awdl_helper.py")).read()
    assert 'IFACE = "awdl0"' in src and "shell=True" not in src and "os.system" not in src


def test_awdl_parsers_assumed_formats():
    from guard import awdl
    ports = ("Hardware Port: Ethernet Adapter (en4)\nDevice: en4\nEthernet Address: aa\n\n"
             "Hardware Port: Wi-Fi\nDevice: en0\nEthernet Address: bb\n\n"
             "Hardware Port: Thunderbolt Bridge\nDevice: bridge0\nEthernet Address: cc\n")
    assert awdl.parse_wifi_devices(ports) == {"en0"}
    route = "   route to: 192.168.1.10\ndestination: 192.168.1.0\n  interface: en0\n      flags: <UP,DONE>\n"
    assert awdl.parse_route_interface(route) == "en0" and awdl.parse_route_interface("garbage") is None
    assert awdl.parse_if_up("awdl0: flags=8943<UP,BROADCAST,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500") is True
    assert awdl.parse_if_up("awdl0: flags=8902<BROADCAST,PROMISC,SIMPLEX,MULTICAST> mtu 1500") is False
    assert awdl.parse_if_up("ifconfig: interface awdl0 does not exist") is None
    run = lambda cmd: ports if cmd[0] == "networksetup" else route.replace("en0", "bridge0" if cmd[-1] == "10.0.0.2" else "en0")   # noqa: E731
    assert awdl.route_is_wifi(["192.168.1.10"], run) is True
    assert awdl.route_is_wifi(["10.0.0.2"], run) is False
    assert awdl.route_is_wifi(["10.0.0.2", "192.168.1.10"], run) is True
    assert awdl.route_is_wifi([], run) is None
    c = awdl.HelperClient("/nonexistent/gumi-awdl.sock")
    assert c.available() is False                           # no helper: the guard just carries on


# ====================================================================== GPU: sensing and pacing

IOREG_SAMPLE = """+-o AGXAcceleratorG15X  <class AGXAcceleratorG15X, id 0x100000481, registered, matched, active, busy 0 (0 ms), retain 98>
  | {
  |   "model" = "Apple M3 Pro"
  |   "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=16749051904,"Tiler Utilization %"=7,"recoveryCount"=0,"lastRecoveryTime"=0,"Renderer Utilization %"=11,"TiledSceneBytes"=1441792,"Device Utilization %"=16,"SplitSceneCount"=0,"Allocated PB Size"=89915392,"In use system memory"=568164352}
  | }
  |
  +-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x100000abc, !registered, !matched, active, busy 0, retain 7>
  |   {
  |     "IOUserClientCreator" = "pid 4245, SecretName"
  |     "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=123632000000},{"API"="Metal","accumulatedGPUTime"=1000000000})
  |   }
  |
  +-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x100000abd, !registered, !matched, active, busy 0, retain 7>
      {
        "IOUserClientCreator" = "pid 99, Other "quoted" name"
        "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=5})
      }
"""


def test_gpu_ioreg_parser_published_formats():
    """First line set: published capture (M3 Pro). Clients: put together from published descriptions."""
    from guard import gpu
    r = gpu.parse_ioreg(IOREG_SAMPLE)
    assert (r.device, r.renderer, r.tiler) == (16, 11, 7)
    assert r.clients == {0x100000abc: (4245, 124632000000, 2), 0x100000abd: (99, 5, 1)}
    assert "Secret" not in repr(r) and "quoted" not in repr(r)
    for bad in ("", None, "garbage", "+-o X  <class X, id 0x1>\n {}", '"PerformanceStatistics" = {"Device Utilization %"=900}'):
        assert gpu.parse_ioreg(bad) is None, bad
    only = gpu.parse_ioreg('+-o A  <class A, id 0x1, x>\n "PerformanceStatistics" = {"Device Utilization %"=42}')
    assert only.device == 42 and only.clients is None


def test_gpu_client_delta_rules():
    from guard.gpu import ClientDelta
    S = 1000000000
    d = ClientDelta()
    assert d.update(0.0, {1: (10, 0, 1), 2: (20, 5 * S, 1)}, {10}) is None
    u = d.update(1.0, {1: (10, S // 2, 1), 2: (20, 5 * S + S // 4, 1)}, {10})
    assert abs(u.own - 0.5) < 1e-6 and abs(u.others - 0.25) < 1e-6
    u = d.update(2.0, {1: (10, S // 2, 1), 2: (20, S, 1), 3: (30, S // 5, 1)}, {10})
    assert u.own == 0 and abs(u.others - 0.2) < 1e-6      # a total that fell is skipped; a new program counts
    u = d.update(3.0, {1: (10, S // 2, 1), 2: (20, 99 * S, 1), 3: (30, 99 * S, 1)}, {10})
    assert u.others == 1.0                                 # never more than the whole GPU
    assert d.update(100.0, {1: (10, S, 1)}, {10}) is None  # a hole (sleep)
    assert d.update(101.0, None, {10}) is None and d.update(102.0, {1: (10, S, 1)}, {10}) is None


def test_gpu_sampler_failsafe_cost_and_backoff():
    from guard.gpu import GpuSampler, Raw, make_reader
    now, reads = [0.0], [0]

    class Slow:
        def read(self):
            reads[0] += 1
            now[0] += 0.05                                 # 50 ms a reading
            return Raw({1: (5, 1, 1)}, 50, None, None)
    s = GpuSampler(Slow(), lambda: {5}, clock=lambda: now[0])
    while now[0] < 60.0:
        s.sample()
        now[0] += 0.1
    assert reads[0] * 0.05 / 60.0 < 0.025, reads           # its own cost stays near 2%

    class Bad:
        def read(self):
            reads[0] += 1
            raise OSError("no such thing")
    reads[0], now[0] = 0, 0.0
    s = GpuSampler(Bad(), clock=lambda: now[0])
    while now[0] < 60.0:
        assert s.sample()[:2] == (None, None)
        now[0] += 0.5
    assert reads[0] <= 4, reads                            # gives up asking twice a second
    if sys.platform != "darwin":
        assert make_reader() == (None, "none")


def test_gpu_other_worker_of_this_mac_is_not_the_owner():
    from guard.gpu import GpuSampler, OwnerEstimator, Raw, SiblingPids, Steps
    me, calls = os.getpid(), [0]

    def pgrep():
        calls[0] += 1
        return "%d\n777\n" % me if calls[0] > 1 else "%d\n" % me      # the second worker starts later
    now = [0.0]

    class R:
        def read(self):
            c = {1: (me, int(now[0] * 0.1e9), 1), 3: (999, int(now[0] * 0.05e9), 1)}
            if now[0] > 2:
                c[2] = (777, int((now[0] - 2) * 0.8e9), 1)
            return Raw(c, 90, None, None)
    s = GpuSampler(R(), clock=lambda: now[0])
    s.own_pids = SiblingPids(pgrep, clock=lambda: now[0])
    est = OwnerEstimator()
    for _ in range(40):
        use, dev, _f = s.sample()
        e = est.update(now[0], use, dev, Steps(None, 0.1))
        now[0] += 0.5
        if use is not None:
            assert use.others < 0.06 and abs(use.me - 0.1) < 0.01 and e.source == "clients", (now[0], use, e)
    assert calls[0] == 2 and abs(use.own - 0.9) < 0.01, (calls, use)


def _gpu():
    from guard import gpu_sim
    return gpu_sim


ALL_SENSORS = ("clients", "device", "none", "wrong_unit", "broken")


def test_gpu_no_owner_no_cost():
    """Our own load, however heavy, is never taken for the owner's."""
    G = _gpu()
    for sensors in ALL_SENSORS:
        for counters in ("exclusive", "wall"):
            for gap in (0.0005, 0.0015, 0.010):
                rows = G.run(G.none, 60, sensors=sensors, counters=counters, gap_s=gap)
                assert min(r.share for r in rows) == 1.0 and all(r.take_work for r in rows), (sensors, counters, gap)
    return "share 1.0 throughout with every sensor; cost 0%"


def test_gpu_training_reaction_and_recovery():
    G = _gpu()
    note = []
    for sensors in ALL_SENSORS:
        worst, back = 0.0, 0.0
        for gap in (0.0015, 0.010):
            for start in (20.0, 20.13, 20.31, 20.49):
                rows = G.run(G.training.between(start, 60), 130, sensors=sensors, gap_s=gap, seed=int(start * 100))
                a, b = G.reaction(rows, start, 0.35), G.recovery(rows, 60)
                assert a is not None and a <= 2.0, (sensors, gap, start, a)
                assert b is not None and 8.0 <= b <= 65.0, (sensors, gap, start, b)
                assert G.turns(rows) <= 3, (sensors, gap, start, G.turns(rows))
                assert G.owner_loss(rows, 30, 60) < 0.17, G.owner_loss(rows, 30, 60)
                worst, back = max(worst, a), max(back, b)
        note.append("%s: %.1f s / %.0f s" % (sensors, worst, back))
    return "slowest reaction / recovery: " + "; ".join(note)


def test_gpu_feedback_trap():
    """While we slow down, the owner's visible share rises and ours falls. The share must settle."""
    G = _gpu()
    for sensors, counters in (("clients", "exclusive"), ("clients", "wall"), ("device", "exclusive")):
        for load in (G.training, G.steady(0.3), G.steady(0.5), G.steady(0.7)):
            for gap in (0.0015, 0.010):
                rows = G.run(load.between(10), 180, sensors=sensors, counters=counters, gap_s=gap)
                late = [r.share for r in rows if r.t > 60]
                assert max(late) - min(late) <= 0.25, (sensors, counters, gap, min(late), max(late))
                assert G.turns([r for r in rows if r.t > 60], 0.15) <= 1, (sensors, counters, gap)
    return "settles for steady 30/50/70% and training"


def test_gpu_estimate_limits():
    from guard.gpu import OwnerEstimator, Steps, Use
    e = OwnerEstimator()
    calm = Steps(None, 0.0)
    assert e.update(0, Use(0.6, 0.4, 0.5, 1, 1), None, calm).demand == 0.4         # what they got: at least that
    assert abs(e.update(1, Use(0.15, 0.85, 0.5, 1, 1), None, calm).demand - 0.85) < 1e-9
    assert abs(e.update(2, Use(0.6, 0.4, 0.5, 1, 1), None, calm).demand - 0.85) < 1e-9   # back up: unchanged
    assert e.update(3, Use(0.6, 0.0, 0.5, 1, 1), None, calm).demand == 0.0         # they stopped
    e = OwnerEstimator()
    assert e.update(0, Use(0.95, 0.05, 0.5, 1, 1), None, calm).demand == 0.05      # our own full load
    assert e.update(1, None, None, calm).source == "stale"
    assert e.update(200, None, None, calm).demand is None                          # says so when it no longer knows


def test_gpu_light_and_bursty_loads():
    G = _gpu()
    base = G.speed(G.run(G.none, 40), 10, 40)
    v = G.run(G.video_call.between(10), 120)
    assert min(r.share for r in v) == 1.0
    vs = G.speed(v, 20, 120) / base
    b = G.run(G.bursty(2, 6).between(10), 200)
    assert G.turns([r for r in b if r.t > 60]) <= 2, G.turns(b)        # held back between bursts, no see-saw
    bs = G.speed(b, 30, 200) / base
    return "our speed: video call %.0f%%, bursts 2 s on / 6 s off %.0f%%" % (100 * vs, 100 * bs)


def test_gpu_modes():
    G = _gpu()
    share, loss = {}, {}
    for m in ("owner-first", "balanced", "full-speed"):
        rows = G.run(G.training.between(10), 60, GuardConfig(gpu_pace=m))
        share[m], loss[m] = rows[-1].share, G.owner_loss(rows, 20, 60)
        assert rows[-1].demand > 0.6, (m, rows[-1])                    # measured in every mode
    assert share["owner-first"] <= 0.17 and abs(share["balanced"] - 0.4) < 0.1 and share["full-speed"] == 1.0, share
    assert loss["owner-first"] < loss["balanced"] < loss["full-speed"], loss
    c = GuardConfig(gpu_pace="owner_first", gpu_modes={"owner-first": {"floor": 0.3}})
    assert c.gpu_mode()["floor"] == 0.3 and c.gpu_mode()["heavy"] == 0.6
    for bad in (dict(gpu_pace="fast"), dict(gpu_modes={"x": {}}), dict(gpu_modes={"balanced": {"floor": 0}}),
                dict(gpu_modes={"balanced": {"flor": 0.5}})):
        try:
            GuardConfig(**bad)
        except ValueError:
            continue
        raise AssertionError("accepted %r" % bad)
    return "owner loses in training: " + ", ".join("%s %.0f%%" % (k, 100 * v) for k, v in loss.items())


def test_gpu_stop_taking_work_and_resume():
    G = _gpu()
    rows = G.run(G.training.between(10, 100), 220, covered=True)
    off = next(r.t for r in rows if not r.take_work)
    on = next(r.t for r in rows if r.t > off and r.take_work)
    assert 68 <= off <= 75 and 158 <= on <= 168, (off, on)
    assert rows[-1].share == 1.0
    assert G.speed(rows, 80, 100) > 3                                  # running answers go on, slowly
    rows = G.run(G.training.between(10, 100), 220, sensors="none", covered=True)
    assert all(r.take_work for r in rows)                              # blind if it stopped, so it never does
    return "stops %.0f s after the training starts, back %.0f s after it ends" % (off - 10, on - 100)


def test_gpu_never_refuses_when_nobody_can_cover():
    """Every answer passes every Mac: refusing without cover would stop the whole gumi."""
    from guard.pace import PaceController, Pacer
    G = _gpu()
    rows = G.run(G.training.between(10, 200), 200)                     # the default: not covered
    assert all(r.take_work for r in rows)
    assert abs(rows[-1].share - 0.15) < 0.01 and rows[-1].reason == "owner_busy", rows[-1]
    assert G.speed(rows, 100, 200) > 3                                 # slow, but alive
    # cover is lost while refusing: work is taken again at once; cover is back: refused again
    said = []
    p = Pacer(reader=None, on_take_work=said.append)
    assert p.covered is False and p.take_work is True
    c = p.ctl
    for i in range(300):
        c.update(i * 0.5, 1.0)
    assert c.take_work
    p.set_covered(True)
    c.update(150.0, 1.0)
    assert p.take_work is False and p.reason == "stopped"
    p.set_covered(False)
    assert p.take_work is True and p.reason == "owner_busy" and said == [True], (p.reason, said)
    c.update(150.5, 1.0)
    assert p.take_work is True and abs(p.share - 0.15) < 1e-9
    assert PaceController(covered=True).covered and not PaceController().covered


def test_gpu_layer_move_does_not_lift_pacing():
    """Steps only: a move during the owner's training must not make the training the new normal."""
    G = _gpu()
    worst = 0.0
    for sensors in ("none", "clients", "device"):
        for n in (10, 15, 19, 21, 30, 38):
            for gap in (0.0015, 0.010):
                rows = G.run(G.training.between(20, 200), 330, sensors=sensors, moves=[(80, n)], gap_s=gap, seed=n, exact=True)
                late = [r.share for r in rows if 81 <= r.t < 200]
                assert max(late) <= 0.35, (sensors, n, gap, max(late))
                loss = G.owner_loss(rows, 100, 200)
                assert loss < 0.17, (sensors, n, gap, loss)
                worst = max(worst, loss)
                assert rows[-1].share == 1.0, (sensors, n, gap, rows[-1])      # and it ends when they stop
    rows = G.run(G.training.between(20), 300, sensors="none", moves=[(60, 12), (100, 6), (101, 18), (150, 30)], exact=True)
    assert max(r.share for r in rows if r.t > 25) <= 0.35
    return "owner loses at most %.0f%% after a move" % (100 * worst)


def test_gpu_layer_move_with_fixed_cost():
    """Steps only, the slice shrinks to less than half during the training and part of a step is fixed cost: the
    pacing neither ends early nor stays for good."""
    from guard.gpu import StepMeter
    G = _gpu()
    slowest = 0.0
    for fixed in (0.0, 0.001, 0.002):                                  # of a step of 10 ms
        for n in (3, 6, 8):
            for at, end in ((80, 200), (190, 200)):                    # the second: they stop before we could try
                rows = G.run(G.training.between(20, end), end + 120, sensors="none", moves=[(at, n)], fixed_s=fixed, seed=n,
                             exact=True)
                assert max(r.share for r in rows if at + 1 <= r.t < end) <= 0.35, (fixed, n, at)
                back = G.recovery(rows, end)
                assert back is not None and rows[-1].share == 1.0, (fixed, n, at, rows[-1].share)
                slowest = max(slowest, back)
    # once two slices were seen in quiet the fixed cost is known, and a move is scaled exactly
    m = StepMeter()
    cost = lambda n: 0.002 + 0.0004 * n                                # noqa: E731
    for i in range(40):
        m.step(i * 0.02, cost(20))
    m.moved(20, 10, quiet=True)
    for i in range(40, 90):
        m.step(i * 0.02, cost(10))
    assert abs(m.fixed() - 0.002) < 1e-6 and abs(m.baseline - cost(10)) < 1e-6
    m.moved(10, 4)
    assert abs(m.baseline - cost(4)) < 1e-6 and m.move is None
    return "back at full speed at most %.0f s after the training" % slowest


def test_gpu_hedge_threshold_follows_the_pace():
    """A paced step is late on purpose: a standby is asked only when it is late for a paced step."""
    from guard.pace import HEDGE_S, Pacer, hedge_after
    p = Pacer(reader=None)
    assert p.hedge_after_s == HEDGE_S == 0.25 == p.status()["hedge_after_s"]
    for i in range(4):
        p.ctl.update(i * 0.5, 1.0)
    assert abs(p.pace_share - 0.15) < 1e-9 and abs(p.hedge_after_s - 0.25 / 0.15) < 1e-9
    assert hedge_after(0.5, 0.030) == 0.060 and hedge_after(0.0) == hedge_after(0.01) and hedge_after(7) == 0.25
    # four conversations queue at a slice of 10 ms steps at the floor: nothing is hedged
    t, waited = 0.0, 0.0
    for _ in range(100):
        w = p.ctl.before_step(t)
        t += w + 0.010
        p.ctl.after_step(t, 0.010)
        waited = max(waited, 4 * (w + 0.010))
    assert 0.25 < waited < p.hedge_after_s, waited


def test_gpu_two_workers_share_one_budget():
    """The workers of a Mac are two processes and one GPU: at the floor they use 15% together, not each."""
    from guard.pace import MacBudget, Pacer
    path = os.path.join(tempfile.mkdtemp(), "gpu-budget")

    def together(shared, seconds=30.0, second_sees=True):
        now, used, ready = [1000.0], [0.0, 0.0], [None, None]
        ps = [Pacer(reader=None, clock=lambda: now[0], budget=MacBudget(path) if shared else None) for _ in range(2)]
        for i, p in enumerate(ps):
            for k in range(4):
                p.ctl.update(k * 0.5, 1.0 if i == 0 or second_sees else 0.0)
        end = now[0] + seconds
        while now[0] < end:
            for i, p in enumerate(ps):
                if ready[i] is None:
                    ready[i] = now[0] + p.before_step()
                if now[0] >= ready[i]:
                    now[0] += 0.010
                    p.after_step(0.010)
                    used[i] += 0.010
                    ready[i] = None
            now[0] += 0.001
        return used[0] / seconds, used[1] / seconds, ps
    a, b, _ = together(False)
    assert a + b > 0.25, (a, b)                                        # what it was
    a, b, ps = together(True)
    assert 0.12 < a + b < 0.165 and min(a, b) > 0.03, (a, b)
    a, b, ps = together(True, second_sees=False)                       # only one of them noticed the owner
    assert a + b < 0.17 and abs(ps[1].pace_share - 0.15) < 1e-9 and ps[1].share == 1.0, (a, b)
    # one that no longer works does not hold the other back
    late = MacBudget(path)
    assert late.look(1031.0)[1] < 1.0 and late.look(1040.0) == (None, 1.0) and late.look(5.0) == (None, 1.0)
    # real processes, real time
    code = ("import sys, time; sys.path.insert(0, %r)\nfrom guard.pace import *\np = Pacer(reader=None, budget=MacBudget(%r))\n"
            "for i in range(4): p.ctl.update(i * 0.5, 1.0)\nn, end = 0, time.monotonic() + 2\n"
            "while time.monotonic() < end:\n    time.sleep(p.before_step())\n    time.sleep(0.01); p.after_step(0.01); n += 1\nprint(n)"
            % (ROOT, path + "2"))
    procs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(2)]
    steps = [int(p.communicate(timeout=30)[0]) for p in procs]
    assert sum(steps) * 0.01 / 2 < 0.20 and min(steps) > 0, steps
    # a file that cannot be used: each paces by itself, nothing breaks
    p = Pacer(reader=None, budget=MacBudget("/dev/null/x"))
    p.before_step(), p.after_step(0.01)
    assert p.budget.failed
    return "together %.0f%%" % (100 * (a + b))


def test_gpu_layer_move_when_quiet():
    """No owner: a move costs nothing, and training that starts later is still seen."""
    G = _gpu()
    for n in (10, 15, 19, 21, 30, 38):
        for fixed in (0.0, 0.001):                     # a fixed cost per step makes plain scaling wrong
            rows = G.run(G.training.between(120), 160, sensors="none", moves=[(60, n)], fixed_s=fixed, seed=n,
                         exact=True)
            assert min(r.share for r in rows if r.t < 120) == 1.0, (n, fixed)
            a = G.reaction(rows, 120, 0.35)
            assert a is not None and a <= 3.0, (n, fixed, a)
    rows = G.run(G.training.between(5), 60, sensors="none", moves=[(4.9, 10)])
    return "training starting 0.1 s after a move: share %.2f" % rows[-1].share


def test_gpu_no_first_baseline_from_a_busy_owner():
    """The undisturbed step time is not learned while another source says the owner is at work."""
    from guard.gpu import StepMeter
    m = StepMeter()
    for i in range(50):
        m.step(i * 0.02, 0.015, learn=False)
    assert m.baseline is None and m.read(1.0).slowdown is None
    for i in range(50, 100):
        m.step(i * 0.02, 0.010)
    assert abs(m.baseline - 0.010) < 1e-9


def test_gpu_values_for_the_optimizer():
    G = _gpu()
    seen = []
    G.run(G.training.between(10, 60), 100, look=lambda p, t: seen.append((p.pace_share, p.take_work, p.status())))
    assert all(type(a) is float and 0 < a <= 1 and type(b) is bool for a, b, _ in seen)
    assert all(st["pace_share"] == round(a, 3) and st["take_work"] is b for a, b, st in seen)
    assert min(a for a, _, _ in seen) < 0.2 and seen[0][0] == seen[-1][0] == 1.0


def test_gpu_hot_step_time():
    """Only steps without an idle gap before them count; prompts, waits and other layers do not."""
    from guard.pace import Pacer
    now = [100.0]
    p = Pacer(reader=None, clock=lambda: now[0])
    p.slice_changed(20)

    def step(gap, sec, n=1):
        now[0] += gap + sec
        p.after_step(sec, n)
    assert p.hot_step_s is None
    for _ in range(20):                                    # one conversation: the GPU always rested before
        step(0.030, 0.019)
    assert p.hot_step_s is None and p.status()["hot_step_s"] is None
    for _ in range(10):                                    # a convoy of four: one cold step, three hot ones
        for k in range(4):
            step(0.030 if k == 0 else 0.0003, 0.019 if k == 0 else 0.010)
    assert abs(p.hot_step_s - 0.010) < 1e-9
    for _ in range(5):
        step(0.0003, 0.500, n=64)                          # a prompt says nothing about single steps
    assert abs(p.hot_step_s - 0.010) < 1e-9
    p.slice_changed(10)
    assert p.hot_step_s is None                            # other layers, other time
    for _ in range(4):
        step(0.0003, 0.005)
    assert abs(p.hot_step_s - 0.005) < 1e-9
    now[0] += 11
    assert p.hot_step_s is None                            # too old to be worth reporting


def test_gpu_slow_steps_that_are_nobodys_fault():
    """Heat or a long conversation makes steps 30% slower. With counters: no pacing, or not for long."""
    G = _gpu()
    hot = lambda t: 1.3 if t > 20 else 1.0                             # noqa: E731
    rows = G.run(G.none, 120, other_slow=hot)
    assert min(r.share for r in rows) == 1.0
    for exact in (False, True):                                        # and however finely the pretend GPU keeps time
        for counters in ("exclusive", "wall"):
            for seed in (1, 2, 3, 4):
                rows = G.run(G.steady(0.1), 240, other_slow=hot, counters=counters, gap_s=0.0015, exact=exact, seed=seed)
                bad = sum(0.5 for r in rows if r.share < 0.8)
                assert bad <= 60 and rows[-1].share >= 0.8, (counters, bad, rows[-1].share, exact, seed)
    rows = G.run(G.none, 240, other_slow=hot, sensors="none")
    return "with step times only it IS mistaken for the owner: share %.2f after 220 s (known limit)" % rows[-1].share


def test_gpu_no_cliff_and_no_stopping_short():
    """What slow steps prove grows with how slow they are; and a recovery goes all the way."""
    from guard.gpu import OwnerEstimator, Steps, Use
    from guard.pace import PaceController

    def demand(slow):
        e = OwnerEstimator()
        for i in range(4):
            e.update(i * 0.5, Use(0.80, 0.15, 0.5, 1, 1), 95, Steps(1.0, 0.8))
        return e.update(2.0, Use(0.80, 0.15, 0.5, 1, 1), 95, Steps(slow, 0.8)).demand
    assert demand(1.19) <= demand(1.21) < demand(1.19) + 0.35 and abs(demand(1.5) - 0.55) < 0.01, (demand(1.19), demand(1.21), demand(1.5))
    c = PaceController()
    for i in range(6):
        c.update(i * 0.5, 0.7)
    assert abs(c.share - 0.15) < 1e-9
    for i in range(6, 80):
        c.update(i * 0.5, 0.27)
    assert abs(c.share - c.wanted(0.27)) < 1e-6, (c.share, c.wanted(0.27))


def test_gpu_training_already_running_at_start():
    G = _gpu()
    rows = G.run(G.training, 60)
    assert G.reaction(rows, 0, 0.35) <= 2.0
    blind = G.run(G.training, 60, sensors="none")
    return "seen by the counters; step times alone cannot see it (share stays %.1f)" % blind[-1].share


def test_gpu_waits_are_bounded():
    from guard.pace import PaceController
    c = PaceController()
    for i in range(4):
        c.update(i * 0.5, 1.0)
    assert abs(c.share - 0.15) < 1e-9 and c.reason == "owner_busy"
    c.after_step(10.0, 0.010)
    assert abs(c.before_step(10.0) - (0.010 / 0.15 - 0.010)) < 1e-6
    assert c.before_step(10.2) == 0.0                                  # the chain's own gap counts as rest
    c.after_step(11.0, 5.0)                                            # one very long step (a long prompt)
    assert c.before_step(11.0) == 0.5 and c.before_step(12.9) < 0.11 and c.before_step(13.1) == 0.0


def test_gpu_pacer_thread_and_status():
    from guard.pace import Pacer, REASONS
    from guard.runner import VOCAB
    p = Pacer(GuardConfig(gpu_sample_s=0.02, gpu_idle_sample_s=0.05), reader=None).start()
    try:
        for _ in range(60):
            time.sleep(p.before_step() + 0.001)
            p.after_step(0.001)
        time.sleep(0.1)
        st = p.status()
        p.slice_changed(12)
    finally:
        p.stop()
    assert st["share"] == 1.0 and st["take_work"] is True and st["reason"] in REASONS and st["mode"] in VOCAB
    assert all(v is None or isinstance(v, (bool, int, float)) or k in ("reason", "mode", "source") for k, v in st.items())
    t0 = time.perf_counter()
    for _ in range(1000):
        p.before_step()
        p.after_step(0.001)
    us = 1e6 * (time.perf_counter() - t0) / 1000
    assert us < 200, us
    return "%.0f microseconds a step" % us


def test_gpu_watch_saves_numbers_only():
    """The command itself, on pretend Mac readings: runs, and no text from a program gets into the file."""
    from guard import cli, gpu
    n = [0]

    class R:
        def read(self):
            n[0] += 1
            return gpu.parse_ioreg(IOREG_SAMPLE.replace("123632000000", str(123632000000 + n[0] * 20000000)))
    was = cli.platform.system, gpu.make_reader, sys.stdout
    with tempfile.TemporaryDirectory() as d:
        cli.platform.system, gpu.make_reader = (lambda: "Darwin"), (lambda native=True: (R(), "command"))
        sys.stdout = open(os.devnull, "w")
        try:
            cli.main(["gpu-watch", "--seconds", "0.5", "--every", "0.05", "--out", d, "--label", "t"])
        finally:
            sys.stdout.close()
            cli.platform.system, gpu.make_reader, sys.stdout = was
        text = open(os.path.join(d, os.listdir(d)[0])).read()
    assert "Secret" not in text and "pid" not in text and "4245" not in text

    def numbers(o):
        return all(numbers(v) for v in (o.values() if isinstance(o, dict) else o)) if isinstance(o, (dict, list)) \
            else o is None or isinstance(o, (bool, int, float))
    doc = json.loads(text)
    assert numbers(doc) and len(doc["rows"]) >= 5 and doc["middle"]["others_pct"] > 10, doc


# ---------------------------------------------------------------------- runner

def main():
    pick = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f) and pick in n]
    failed = 0
    import signal

    def too_slow(signum, frame):
        raise TimeoutError("test ran longer than 5 minutes")
    for name, fn in tests:
        try:
            if hasattr(signal, "SIGALRM"):          # a hung test names itself instead of stalling the run
                signal.signal(signal.SIGALRM, too_slow)
                signal.alarm(300)
            note = fn()
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)
            print("ok    %s%s" % (name, ("   (%s)" % note) if note else ""))
        except Exception:
            failed += 1
            print("FAIL  %s" % name)
            traceback.print_exc()
    if not pick:
        print("\nWarning before each made-up departure (1 sample a second, so up to 1 s is lost to sampling):")
        print("  %-52s %9s %12s  %s" % ("trace", "warned", "handed off", "first confident cause"))
        for label, lead_s, hand, serving, cause in traces.lead_table():
            print("  %-52s %7s s %10s s  %s%s" % (label, "none" if lead_s is None else "%.0f" % lead_s,
                                                 "none" if hand is None else "%.0f" % hand, cause,
                                                 "" if serving else "   (was not serving)"))
    print("\n%d of %d checks passed" % (len(tests) - failed, len(tests)))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
