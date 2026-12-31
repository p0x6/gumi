"""How hard may Gumi use the GPU right now? A reflex: on this Mac, no coordinator involved.

For a worker, the whole interface is:

    pacer = Pacer(cfg).start()
    wait = pacer.before_step()          # seconds to sleep before the engine step (0 = go)
    ...sleep, run the step...
    pacer.after_step(seconds)           # how long the engine worked (n=positions if not 1)
    pacer.share, pacer.reason           # duty share 0..1 and a fixed code word (REASONS)
    pacer.take_work                     # False: accept no new conversations (running ones go on, slowly)
    pacer.set_covered(True)             # another Mac can take over this slice: only then may take_work
                                        # become False. Default False: never refuse, stay at the floor
    pacer.slice_changed(n_layers)       # before the first step with other layers (and once at the start)

For the service: pacer.hedge_after_s, how late a step of this Mac may be before a standby is asked too.
All workers of a Mac share one budget (MacBudget): together they use the share, not each of them.

For the optimizer: pacer.pace_share (float, 0 < x <= 1), pacer.take_work (bool), pacer.hot_step_s
(float or None: step time when the GPU was not idle just before); all three are in status() too.

PaceController is the pure part: every call takes the time; no clock, no I/O.

Duty share s: a step that kept the engine busy for c seconds is followed by enough idle time
that c is at most s of the whole. Idle time the chain has anyway (other Macs, links) counts.
Down is fast (two readings in a row), up is slow (hold, then a ramp). See GPU.md.
"""
import fcntl
import itertools
import os
import struct
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager

from .config import GuardConfig
from .gpu import GpuSampler, OwnerEstimator, StepMeter, make_reader

REASONS = ("no_reading", "clear", "owner_busy", "holding", "recovering", "probing", "stopped", "full_speed")


class PaceController:
    def __init__(self, cfg=None, covered=False):
        self.cfg = cfg or GuardConfig()
        self.covered = bool(covered)    # somebody else can serve our slice
        self.m = self.cfg.gpu_mode()
        self.full = self.cfg.gpu_pace == "full-speed"
        self.share = 1.0
        self.cap = 1.0                  # what the other workers of this Mac allow (MacBudget)
        self.take_work = True
        self.reason = "full_speed" if self.full else "no_reading"
        self.recent = deque()           # (t, demand) of the last seconds
        self.t = None
        self.calm_since = None          # the wanted share has been above ours since
        self.calm_goal = 1.0            # ... and the lowest it was in that time
        self.hold = self.cfg.gpu_hold_s
        self.last_busy = None           # last time their work kept us at (or below) the present share
        self.rising = False             # we have sped up since then
        self.floor_since = None
        self.quiet_since = None
        self.next_ok = None             # earliest start of the next step
        self.probe_end = None
        self.probe_next = None
        self.probe_gap = self.cfg.gpu_probe_every_s

    def wanted(self, demand):
        m = self.m
        if self.full or demand <= m["light"]:
            return 1.0
        x = min(1.0, (demand - m["light"]) / max(1e-6, m["heavy"] - m["light"]))
        return 1.0 - x * (1.0 - m["floor"])

    @property
    def probing(self):
        return self.probe_end is not None

    def update(self, t, demand, source="clients"):
        """One estimate (gpu.Estimate's demand and source; demand None = unknown). -> share"""
        cfg = self.cfg
        dt = 0.0 if self.t is None else max(0.0, min(5.0, t - self.t))
        self.t = t
        if self.full:
            return self.share
        if demand is None:
            # Never slowed and nothing readable: carry on. Slowed: come back at the usual slow pace.
            if self.share >= 1.0:
                self.take_work, self.reason = True, "no_reading"
                return self.share
            demand = 0.0
        blind = source in ("steps", "stale")
        if self._probe(t, blind, source == "steps", demand):
            return self.share
        if source != "stale":                   # an old reading may not count as a second confirmation
            self.recent.append((t, demand))
        while self.recent and t - self.recent[0][0] > 4.0:
            self.recent.popleft()
        r = [d for _, d in self.recent]
        # Two readings in a row, or a high average over 4 s (work that comes and goes quickly).
        attack = max(min(r[-2:]), sum(r) / len(r)) if len(r) >= 2 and source != "stale" else 0.0
        want_down, want = self.wanted(attack), self.wanted(demand)

        if want_down < 1.0 and want_down <= self.share + cfg.gpu_deadband:
            near = self.last_busy is not None and t - self.last_busy <= cfg.gpu_flap_window_s
            if near and self.rising:            # we had begun to speed up: too early, wait longer next time
                self.hold = min(cfg.gpu_hold_max_s, self.hold * 2)
            elif not near:
                self.hold = cfg.gpu_hold_s
            self.last_busy, self.rising = t, False      # also while slowed: their bursts are not over
        to_floor = want_down <= self.m["floor"] + 1e-6 < self.share
        if want_down < self.share - cfg.gpu_deadband or to_floor:
            self.share, self.reason, self.calm_since = want_down, "owner_busy", None
        elif want > self.share + (cfg.gpu_deadband if self.calm_since is None else 0.0) or (want >= 1.0 and self.share < 1.0):
            # (once we are speeding up, all the way: stopping within the deadband would leave us short for good)
            if self.calm_since is None:
                self.calm_since, self.calm_goal = t, want
            self.calm_goal = min(self.calm_goal, want)
            if t - self.calm_since >= self.hold:
                self.share = min(self.calm_goal, self.share + cfg.gpu_ramp_per_s * dt)
                self.rising = True
                self.reason = "recovering" if self.share < 1.0 else "clear"
                if self.share >= self.calm_goal:
                    self.calm_since = None
            else:
                self.reason = "holding"
        else:
            self.calm_since = None
            self.reason = "clear" if self.share >= 1.0 else "owner_busy"
        self._stop_or_go(t, demand, blind)
        return self.share

    def _stop_or_go(self, t, demand, blind):
        at_floor = self.share <= self.m["floor"] + 0.02 and self.wanted(demand) <= self.m["floor"] + 0.02
        self.floor_since = (self.floor_since if self.floor_since is not None else t) if at_floor else None
        calm = demand <= self.m["light"]
        self.quiet_since = (self.quiet_since if self.quiet_since is not None else t) if calm else None
        # With only step times to go by, stopping would leave us with no reading at all: stay at the floor.
        # The same if nobody can cover our slice: every answer passes this Mac, so none could start anywhere.
        if not self.covered:
            self.take_work = True
        elif self.take_work and not blind and self.m["stop_after_s"] > 0 and self.floor_since is not None \
                and t - self.floor_since >= self.m["stop_after_s"]:
            self.take_work = False
        elif not self.take_work and self.quiet_since is not None \
                and t - self.quiet_since >= self.cfg.gpu_resume_after_s:
            self.take_work = True
        if not self.take_work:
            self.reason = "stopped"

    def set_covered(self, covered):
        self.covered = bool(covered)
        if not self.covered and not self.take_work:     # our cover is gone: take work again now, not in a minute
            self.take_work = True
            self.reason = "owner_busy" if self.share < 1.0 else "clear"

    def quiet(self, t):
        """At full speed, and the owner has not slowed us for a while."""
        return self.share >= 1.0 and (self.last_busy is None or t - self.last_busy > self.cfg.gpu_flap_window_s)

    def _probe(self, t, blind, fresh, demand):
        """Only step times to go by and slowed: paced steps say nothing, so try full pace briefly."""
        cfg = self.cfg
        if not blind or self.share >= 1.0:
            self.probe_end = self.probe_next = None
            self.probe_gap = cfg.gpu_probe_every_s
            return False
        if self.probing:
            if t < self.probe_end:
                return True
            self.probe_end = None
            if fresh and self.wanted(demand) > self.share + cfg.gpu_deadband:
                self.probe_gap = cfg.gpu_probe_every_s      # they are gone (or easing off): recover
            else:
                self.probe_gap = min(cfg.gpu_probe_max_s, self.probe_gap * 2)
            self.probe_next = t + self.probe_gap
            return False
        if self.probe_next is None:
            self.probe_next = t + self.probe_gap
        elif t >= self.probe_next and self.wanted(demand) <= self.share + cfg.gpu_deadband:
            self.probe_end, self.reason = t + cfg.gpu_probe_s, "probing"
            self.next_ok = None
            return True
        return False

    # ---- around each step
    @property
    def used(self):
        """The share in force: ours, or that of another worker of this Mac if it has seen more of the owner."""
        return min(self.share, self.cap)

    def before_step(self, t):
        if self.used >= 1.0 or self.probing or self.next_ok is None:
            return 0.0
        return max(0.0, min(self.cfg.gpu_max_wait_s, self.next_ok - t))

    def after_step(self, t, seconds):
        if self.used >= 1.0 or self.probing:
            self.next_ok = None
            return
        start = t - seconds
        base = start if self.next_ok is None else max(start, self.next_ok)
        self.next_ok = min(base + seconds / self.used, t + self.cfg.gpu_max_debt_s)


HEDGE_S = 0.25              # the service asks a standby too when a step is this late, on a Mac at full speed


def hedge_after(share, base_s=HEDGE_S):
    """Seconds a step may take before a standby is asked as well.  A paced Mac takes 1 / share as long for every
    step, its queue included; that is not a stall, and asking a second Mac each time would double the work."""
    return base_s / max(0.01, min(1.0, share))


class MacBudget:
    """One GPU, one budget: the workers of a Mac are separate processes, and each may only use what the others
    leave of the share.  A small file holds the end of the rest that is owed (for all of them) and what share each
    working one allows; the lowest counts.  Every worker still senses for itself, so none depends on another.

    Times are time.monotonic(), which all processes of a Mac share.  Anything that goes wrong here leaves a
    worker pacing by itself, with one line on stderr: it must never take the worker down."""
    HEAD, SLOT, SLOTS = struct.Struct("=d"), struct.Struct("=Qdd"), 8       # next_ok; (id, share, when) each
    _ids = itertools.count(1)

    def __init__(self, path="~/.gumi/gpu-budget", fresh_s=3.0, max_debt_s=2.0):
        self.path, self.fresh_s, self.max_debt_s = os.path.expanduser(path), fresh_s, max_debt_s
        self.id = os.getpid() << 20 | next(self._ids)
        self.fd, self.failed, self.misses = None, False, 0

    def _open(self):
        if self.fd is None:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
        return self.fd

    @contextmanager
    def _locked(self):
        fd = self._open()
        for k in range(100):                    # held for microseconds; but never wait for a stopped process
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if k == 99:
                    raise
                time.sleep(0.0005)
        try:
            yield fd
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)

    def _fail(self, e):
        self.misses = self.misses + 1 if isinstance(e, BlockingIOError) else 3
        if self.misses >= 3 and not self.failed:
            self.failed = True
            print("gpu pacing: %s cannot be used (%s); this worker paces by itself" % (self.path, type(e).__name__),
                  file=sys.stderr)

    def _read(self, fd, t):
        """-> (next_ok or None, lowest share another working one allows, our slot)"""
        size = self.HEAD.size + self.SLOTS * self.SLOT.size
        raw = os.pread(fd, size, 0).ljust(size, b"\0")
        owed, = self.HEAD.unpack_from(raw)
        cap, mine, oldest = 1.0, None, (float("inf"), 0)
        for i in range(self.SLOTS):
            who, share, at = self.SLOT.unpack_from(raw, self.HEAD.size + i * self.SLOT.size)
            if at > t + 1.0:                        # from before a restart of the Mac
                at = 0.0
            oldest = min(oldest, (at if who else -1.0, i))
            if who == self.id:
                mine = i
            elif who and t - at <= self.fresh_s and 0.0 < share <= 1.0:
                cap = min(cap, share)
        return (owed if t < owed <= t + self.max_debt_s else None), cap, oldest[1] if mine is None else mine

    def look(self, t):
        """-> (earliest start of the next step or None, share the others allow)"""
        if self.failed:
            return None, 1.0
        try:
            with self._locked() as fd:
                self.misses = 0
                return self._read(fd, t)[:2]
        except OSError as e:
            self._fail(e)
            return None, 1.0

    def step(self, t, share, settle):
        """After a step: say what share we allow, and put its rest on the common account.
        settle(next_ok, cap) -> the new next_ok, or None to leave it."""
        if self.failed:
            settle(None, 1.0)
            return
        done = False
        try:
            with self._locked() as fd:
                owed, cap, i = self._read(fd, t)
                new, done = settle(owed, cap), True
                if new is not None:
                    os.pwrite(fd, self.HEAD.pack(new), 0)
                os.pwrite(fd, self.SLOT.pack(self.id, share, t), self.HEAD.size + i * self.SLOT.size)
        except OSError as e:
            self._fail(e)
            if not done:
                settle(None, 1.0)


class Pacer:
    """PaceController + sensing + a small thread. Thread-safe; before/after_step cost microseconds."""

    def __init__(self, cfg=None, own_pids=None, reader="auto", clock=time.monotonic, on_take_work=None,
                 covered=False, budget="auto"):
        """budget: MacBudget, shared by all workers of this Mac; "auto": the usual file, if the readings are real
        ones too (reader="auto"); None: pace alone."""
        self.cfg = cfg or GuardConfig()
        self.clock = clock
        self.budget = budget if budget != "auto" else MacBudget(max_debt_s=self.cfg.gpu_max_debt_s) if reader == "auto" else None
        self.reader_kind = "given"
        if reader == "auto":
            reader, self.reader_kind = make_reader()
        self.sampler = GpuSampler(reader, own_pids, self.cfg.gpu_sample_s, clock=clock)
        self.meter, self.est, self.ctl = StepMeter(), OwnerEstimator(), PaceController(self.cfg, covered)
        self.layers = None                      # how many the step times belong to
        self.on_take_work = on_take_work        # called with True / False when take_work changes
        self.last = None                        # the last gpu.Estimate
        self.last_step = None
        self.waited_s = 0.0
        self._paced = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()

    share = property(lambda self: self.ctl.share)
    reason = property(lambda self: self.ctl.reason)
    take_work = property(lambda self: self.ctl.take_work)
    pace_share = property(lambda self: max(0.01, min(1.0, float(self.ctl.used))))
    hedge_after_s = property(lambda self: hedge_after(self.pace_share))
    covered = property(lambda self: self.ctl.covered)

    @property
    def hot_step_s(self):
        """Seconds of a single-position step when the GPU had not been idle just before (median of the
        last 10 s), owner's disturbance included. None: no such steps, as with one conversation or
        while paced. Only our own engine's idleness is seen, not another worker's of this Mac."""
        with self._lock:
            return self.meter.hot_step(self.clock())

    def before_step(self):
        with self._lock:
            t = self.clock()
            if self.budget is not None:
                self.ctl.next_ok, self.ctl.cap = self.budget.look(t)
            w = self.ctl.before_step(t)
            self._paced = w > 0.002
            self.waited_s += w
            return w

    def after_step(self, seconds, n=1):
        with self._lock:
            t = self.clock()
            if self.last_step is None or t - self.last_step > self.cfg.gpu_sample_s:
                self._wake.set()                            # work is back: look at the usual pace again
            self.last_step = t
            self.meter.step(t, seconds, n, self._paced, learn=self.ctl.quiet(t))
            if self.budget is None:
                self.ctl.after_step(t, seconds)
            else:
                self.budget.step(t, self.ctl.share, lambda owed, cap: self._settle(t, seconds, owed, cap))

    def _settle(self, t, seconds, owed, cap):
        self.ctl.next_ok, self.ctl.cap = owed, cap
        self.ctl.after_step(t, seconds)
        return self.ctl.next_ok

    def slice_changed(self, layers):
        """The slice now has `layers` layers (a number). Call before the first step with them. The
        undisturbed step time is scaled, not forgotten, so a move cannot lift the pacing.  The part of
        a step that does not depend on the layers is learned from the slices this Mac has had."""
        layers = int(layers)
        if layers < 1:
            raise ValueError("a slice has at least one layer")
        with self._lock:
            was, self.layers = self.layers, layers
            if was is not None:
                slow = self.meter.last_slowdown
                quiet = self.ctl.quiet(self.clock()) and (slow is None or slow < 1.1)
                self.meter.moved(was, layers, quiet)

    def set_covered(self, covered):
        """True: another Mac can take over this slice, so refusing new work does not stop the gumi."""
        with self._lock:
            was = self.ctl.take_work
            self.ctl.set_covered(covered)
            now_ok = self.ctl.take_work
        if now_ok != was and self.on_take_work:
            self.on_take_work(now_ok)

    def tick(self):
        """Take a reading if one is due and update the share. Called by the thread (or a test)."""
        use, device, fresh = self.sampler.sample()         # outside the lock: it may take milliseconds
        with self._lock:
            t = self.clock()
            if not fresh and self.sampler.reader is not None and self.sampler.fails == 0:
                return self.ctl.share                       # not due yet
            quiet = use is not None and use.others < 0.05 and self.est.trusted() is not False
            steps = self.meter.read(t, quiet)
            self.last = e = self.est.update(t, use, device, steps)
            was, probing = self.ctl.take_work, self.ctl.probing
            self.ctl.update(t, e.demand, e.source)
            if self.ctl.probing and not probing:
                self.meter.clear_recent()                   # judge the try by its own steps only
            now_ok = self.ctl.take_work
        if now_ok != was and self.on_take_work:
            self.on_take_work(now_ok)
        return self.ctl.share

    def status(self):
        """Numbers and fixed code words only; safe to log. owner_gpu and slowdown feed the
        optimizer's NodeState (None = not measured)."""
        e, hot = self.last, self.hot_step_s
        return {"pace_share": round(self.pace_share, 3), "hedge_after_s": round(self.hedge_after_s, 3), "covered": self.ctl.covered,
                "hot_step_s": None if hot is None else round(hot, 6), "share": round(self.ctl.share, 3), "reason": self.ctl.reason, "take_work": self.ctl.take_work,
                "mode": self.cfg.gpu_pace, "source": e.source if e else "none",
                "owner_gpu": None if e is None or e.demand is None else round(e.demand, 3),
                "slowdown": None if e is None or e.slowdown is None else round(e.slowdown, 3),
                "disagree": bool(e and e.disagree), "waited_s": round(self.waited_s, 3),
                "read_ms": round(1000 * self.sampler.cost_s, 2)}

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="gpu-pace").start()
        return self

    def stop(self):
        self._stop.set()
        self._wake.set()

    def _run(self):
        c = self.cfg
        while True:
            busy = self.last_step is not None and self.clock() - self.last_step < c.gpu_idle_after_s
            self._wake.clear()
            if busy:
                self._stop.wait(c.gpu_sample_s)
            else:
                self._wake.wait(c.gpu_idle_sample_s)
            if self._stop.is_set():
                return
            try:
                self.tick()
            except Exception:
                pass                                        # a reading must never take the worker down
