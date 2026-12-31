"""Every threshold the guard uses, in one place. Each default is justified in NOTES.md.

Standard library only. Load overrides from a JSON file with GuardConfig.load(path).
"""
import json
import os
from dataclasses import dataclass, field, fields, asdict

GiB = 1024 ** 3
MiB = 1024 ** 2

# Owner's GPU demand (0..1) up to `light`: no slow-down. From `heavy` on: the floor. Straight line
# between. At the floor for stop_after_s: take no new work (0 = never stop).
GPU_MODES = {
    "owner-first": {"light": 0.15, "heavy": 0.60, "floor": 0.15, "stop_after_s": 60.0},
    "balanced": {"light": 0.30, "heavy": 0.90, "floor": 0.40, "stop_after_s": 0.0},
    "full-speed": {"light": 1.0, "heavy": 1.0, "floor": 1.0, "stop_after_s": 0.0},
}


@dataclass
class GuardConfig:
    # ------------------------------------------------------------ 1. eligibility
    require_mains: bool = True            # serve only on mains power
    min_batt_pct: float = 25.0            # below this: ineligible even on mains ...
    min_batt_clear_pct: float = 30.0      # ... until it has charged back to this
    battery_serve_min_pct: float = 50.0   # only used when require_mains is False
    block_low_power_mode: bool = True
    settle_after_wake_s: float = 60.0     # no serving this long after a wake, a boot or guard start
    thermal_standby_level: int = 2        # NSProcessInfo thermal state: 0 nominal 1 fair 2 serious 3 critical
    thermal_unload_level: int = 3
    require_network: bool = True
    lid_closed_needs_ext_display: bool = True
    quiet_hours: list = field(default_factory=list)   # [[start_min, end_min], ...] local minutes after midnight
    pause_file: str = "~/.gumi/guard-pause"          # file exists -> paused (owner's switch)
    quit_file: str = "~/.gumi/guard-quit"            # file exists -> stage 4 (exit)
    ineligible_unload_s: float = 120.0    # "soft" ineligible this long -> unload weights
    exit_after_unloaded_s: float = 600.0  # unloaded this long with no prospect -> exit the worker (0 = never)

    # ------------------------------------------------------------ 2. memory budget
    owner_headroom_bytes: int = 4 * GiB   # reserve for the owner: the larger of this ...
    owner_headroom_frac: float = 0.15     # ... and this share of total RAM
    max_slice_frac: float = 0.40          # hard ceiling on the slice as a share of total RAM
    wired_ceiling_frac: float = 0.60      # slice + everyone else's wired memory stays under this share
    reclaim_weight: float = 0.8           # how much of file cache + purgeable counts as available
    # macOS keeps almost no memory "free": it fills RAM with cache and compresses idle apps, and gives
    # that back on demand. The kernel's own figure (kern.memorystatus_level, the "System-wide memory
    # free percentage" that `memory_pressure` prints) counts what it can really hand out. Measured on
    # two Macs in ordinary use (48 GB and 36 GB, each already holding an 11-13 GB slice and feeling
    # normal): free pages 0.1-0.3 GB, kernel level 31-33%. With the free-pages formula alone the
    # guard offered 0-3 GB there. So when the level is readable it sets what counts as available;
    # the pressure level, swap rate and compressor growth remain the brakes.
    kernel_level_weight: float = 1.0      # share of the kernel's free percentage trusted as available (0 = ignore it)
    min_slice_bytes: int = 2 * GiB        # a smaller budget than this is "no room"
    fallback_budget_frac: float = 0.20    # budget when memory counters cannot be read (pressure normal)
    budget_quantum_bytes: int = 256 * MiB
    budget_shrink_deadband_bytes: int = 256 * MiB
    budget_grow_hold_s: float = 60.0      # room must have been there this long before the budget grows
    budget_grow_min_bytes: int = 1 * GiB
    budget_grow_frac: float = 0.10

    # ------------------------------------------------------------ 3. yielding
    floor_stage1_frac: float = 0.75       # owner-available memory below this share of headroom -> stage 1
    floor_stage2_frac: float = 0.50
    floor_stage3_frac: float = 0.25
    floor_clear_margin_frac: float = 0.25 # must recover this much (of headroom) above a floor to clear it
    trend_window_s: float = 15.0
    trend_min_points: int = 5
    trend_holdoff_s: float = 10.0         # ignore trends this long after our own slice size changed
    tte_stage1_s: float = 30.0            # projected seconds until the stage-3 floor
    tte_stage2_s: float = 10.0
    compressor_rate_stage1: float = 64 * MiB   # compressor growth, bytes per second
    swap_rate_stage2: float = 1 * MiB          # swap-out, bytes per second
    swap_unload_after_s: float = 5.0
    pressure_warn_unload_s: float = 5.0   # pressure "warning": stage 2 at once, stage 3 after this
    pressure_crit_exit_s: float = 10.0    # pressure "critical": stage 3 at once, stage 4 after this
    wired_frac_stage3: float = 0.70
    wired_frac_stage4: float = 0.78
    wired_clear_margin: float = 0.05
    cpu_load_stage1: float = 0.0          # load average per core above this -> stage 1 (0 = rule off)
    dwell_s: dict = field(default_factory=lambda: {"1": 10.0, "2": 20.0, "3": 30.0, "4": 60.0})
    flap_window_s: float = 600.0
    flap_free_escalations: int = 1
    flap_multiplier_cap: float = 8.0
    gpu_op_max_ms_display_on: int = 250   # advisory for the worker, not enforced here

    # ------------------------------------------------------------ 4. departures
    wake_gap_s: float = 5.0               # a hole this long between samples = the Mac slept
    display_off_lead_s: float = 5.0
    display_off_conf: float = 0.7
    display_off_expire_s: float = 60.0
    idle_sleep_conf: float = 0.7
    idle_sleep_warn_s: float = 120.0
    idle_display_tolerance_s: float = 15.0
    display_off_sleep_possible_conf: float = 0.5
    display_off_default_lead_s: float = 600.0
    ext_drop_lid_closed: list = field(default_factory=lambda: [5.0, 0.9])     # [lead_s, confidence]
    ext_drop_lid_open: list = field(default_factory=lambda: [60.0, 0.4])
    ext_drop_expire_s: float = 120.0
    unplug_lid_closed: list = field(default_factory=lambda: [5.0, 0.9])
    unplug_lid_open: list = field(default_factory=lambda: [120.0, 0.5])
    unplug_expire_s: float = 300.0
    lid_close: list = field(default_factory=lambda: [1.0, 0.95])
    lock: list = field(default_factory=lambda: [30.0, 0.4])
    lock_docked_conf: float = 0.2
    lock_expire_s: float = 60.0
    low_batt_warn_pct: float = 10.0
    low_batt_warn: list = field(default_factory=lambda: [300.0, 0.6])
    low_batt_crit_pct: float = 5.0
    low_batt_crit: list = field(default_factory=lambda: [60.0, 0.8])
    net_down: list = field(default_factory=lambda: [0.0, 0.9])
    net_change: list = field(default_factory=lambda: [0.0, 0.5])
    net_change_expire_s: float = 10.0
    wifi_weak_dbm: float = -80.0
    wifi_weak: list = field(default_factory=lambda: [30.0, 0.3])
    leave_stage2_conf: float = 0.5        # confidence at least this and lead at most leave_stage2_lead_s -> hand off
    leave_stage2_lead_s: float = 30.0
    leave_stage1_conf: float = 0.3
    leave_stage1_lead_s: float = 120.0

    # ------------------------------------------------------------ risk score
    risk_fresh: float = 0.38              # chance a freshly woken Mac is gone within 15 min (measured: 62% stay)
    risk_floor: float = 0.05              # never claim zero
    risk_tau_s: float = 1200.0
    risk_mult_docked: float = 0.5
    risk_mult_mains: float = 1.0
    risk_mult_battery: float = 2.0
    risk_safe_max: float = 0.30
    risk_report_delta: float = 0.05

    # ------------------------------------------------------------ AWDL (Wi-Fi stalls)
    awdl: str = "off_while_serving"       # or "leave_on": never touch the awdl0 interface
    awdl_recheck_s: float = 10.0          # how often to look whether macOS brought awdl0 back up
    awdl_helper_socket: str = "/var/run/gumi-awdl-helper.sock"   # the privileged helper (see awdl_helper.py)

    # ------------------------------------------------------------ GPU pacing (pace.py; reasons in GPU.md)
    gpu_pace: str = "owner-first"         # or "balanced", or "full-speed" (measure, never slow down)
    gpu_modes: dict = field(default_factory=dict)     # overrides per mode, merged into GPU_MODES below
    gpu_sample_s: float = 0.5             # how often to look while serving (stretched if a reading is costly)
    gpu_idle_sample_s: float = 5.0        # ... and while no step has run for gpu_idle_after_s
    gpu_idle_after_s: float = 10.0
    gpu_hold_s: float = 5.0               # the owner must have eased off this long before we speed up
    gpu_hold_max_s: float = 40.0          # ... doubled up to this when their work comes in bursts
    gpu_flap_window_s: float = 90.0       # back within this long after a slow-down: counts as a burst
    gpu_ramp_per_s: float = 0.08          # then the share grows by this much a second
    gpu_deadband: float = 0.05            # smaller changes of the wanted share are ignored
    gpu_max_wait_s: float = 0.5           # longest single wait before a step (health checks: silence < 0.8 s)
    gpu_max_debt_s: float = 2.0           # waiting still owed after a long step is capped at this
    gpu_resume_after_s: float = 60.0      # after "stop taking work": quiet this long before taking work again
    gpu_probe_every_s: float = 15.0       # only step times to go by: how often to try full pace while slowed ...
    gpu_probe_max_s: float = 60.0         # ... doubled up to this while the owner is still busy
    gpu_probe_s: float = 1.0              # length of such a try

    # ------------------------------------------------------------ 5. sleep
    handoff_window_s: float = 2.0         # how long system sleep may be delayed for the goodbye
    handoff_window_hard_max_s: float = 5.0
    hold_idle_assertion: bool = False     # opt-in: keep an idle Mac awake while it is serving

    def __post_init__(self):
        if self.awdl not in ("off_while_serving", "leave_on"):
            raise ValueError("awdl must be 'off_while_serving' or 'leave_on', not %r" % (self.awdl,))
        self.gpu_pace = str(self.gpu_pace).replace("_", "-")
        if self.gpu_pace not in GPU_MODES:
            raise ValueError("gpu_pace must be one of %s, not %r" % (", ".join(GPU_MODES), self.gpu_pace))
        for mode, d in self.gpu_modes.items():
            if mode not in GPU_MODES or set(d) - set(GPU_MODES[mode]):
                raise ValueError("gpu_modes: unknown mode or setting in %r" % (mode,))
            if not 0.05 <= dict(GPU_MODES[mode], **d)["floor"] <= 1.0:
                raise ValueError("gpu_modes: floor must be between 0.05 and 1")
        self.handoff_window_s = max(0.0, min(float(self.handoff_window_s), float(self.handoff_window_hard_max_s)))
        self.dwell_s = {str(k): float(v) for k, v in self.dwell_s.items()}
        for k in ("1", "2", "3", "4"):
            self.dwell_s.setdefault(k, 30.0)

    def headroom(self, total):
        return max(self.owner_headroom_bytes, self.owner_headroom_frac * total)

    def dwell(self, stage):
        return self.dwell_s[str(stage)]

    def gpu_mode(self):
        """The thresholds of the chosen pacing mode."""
        return dict(GPU_MODES[self.gpu_pace], **self.gpu_modes.get(self.gpu_pace, {}))

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError("unknown guard settings: " + ", ".join(unknown))
        return cls(**d)

    @classmethod
    def load(cls, path=None):
        """Defaults, overridden by a JSON file if it exists (default ~/.gumi/guard.json)."""
        path = os.path.expanduser(path or "~/.gumi/guard.json")
        if not os.path.exists(path):
            return cls()
        with open(path) as f:
            return cls.from_dict(json.load(f))
