"""Glue between a sampler, the decision core and whoever consumes the events.

GuardRunner is what a worker (or a tiny supervisor process) embeds:

    r = GuardRunner(cfg, sampler)
    r.subscribe(callback)          # or read r.events (a queue.Queue of core.Event)
    r.start()                      # background thread, one sample a second
    r.set_slice_bytes(n)           # the worker reports what it holds, BEFORE it allocates
    r.handoff_done()               # the worker's goodbye was acknowledged (releases the sleep hold)

It has no macOS code of its own, so it is tested on Linux with a fake sampler and clock.
JsonLog writes numbers, booleans and fixed code words only (see safe()).
"""
import json
import os
import queue
import re
import threading
import time

from . import core
from .core import Guard
from .config import GuardConfig, GPU_MODES

VOCAB = set(core.EVENT_KINDS) | set(core.REASONS) | set(core.CAUSES) | set(core.WHY) | set(core.STAGE_NAMES) | {
    "start", "sample", "event", "stop", "will_sleep", "woke", "sleep_cancelled", "arm64", "x86_64",
    "awdl", "off_while_serving", "leave_on"} | set(GPU_MODES)
KEYS = set(core.SAMPLE_KEYS) | set(core.CAUSES) | {
    "type", "kind", "s", "st", "ev", "n", "why", "reasons", "bytes", "lead_s", "confidence", "cause", "score",
    "safe_now", "level", "gap_s", "stage", "stage_why", "eligible", "budget", "avail", "risk", "causes",
    "flap_mult", "trend", "avail_slope", "compressor_slope", "swap_rate", "gpu_op_max_ms", "assertion_ok",
    "version", "interval", "machine", "macos_major", "native", "sleep_watch", "delay_s", "ticks", "cpu_share",
    "utc_offset_s", "config", "held_s", "msg",
    "awdl_down", "awdl_applied", "awdl_reapplied", "awdl_restored", "awdl_no_helper", "awdl"}


KEYS |= {f for f in GuardConfig().as_dict()}      # threshold names (their numeric values only)


def safe(obj, dropped=None):
    """Copy obj keeping only numbers, booleans, None and words from the fixed vocabulary.
    Anything else (a stray name, a path, an interface) is dropped and counted."""
    dropped = dropped if dropped is not None else [0]
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        if obj in VOCAB:
            return obj
        dropped[0] += 1
        return None
    if isinstance(obj, (list, tuple)):
        return [safe(x, dropped) for x in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, str) and k in KEYS:
                out[k] = safe(v, dropped)
            else:
                dropped[0] += 1
        return out
    dropped[0] += 1
    return None


class JsonLog:
    """One JSON object per line. Every line goes through safe()."""

    def __init__(self, path):
        self.path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.f = open(self.path, "a", buffering=1)
        self.dropped = [0]
        self.lines = 0

    def write(self, obj):
        self.f.write(json.dumps(safe(obj, self.dropped), separators=(",", ":")) + "\n")
        self.lines += 1

    def close(self):
        self.f.close()


def log_path(out, label, prefix="guard-watch"):
    label = re.sub(r"[^A-Za-z0-9]+", "-", label or "mac").strip("-") or "mac"
    return os.path.join(os.path.expanduser(out), "%s-%s.jsonl" % (prefix, label))


class GuardRunner:
    def __init__(self, cfg, sampler, guard=None, wall=time.time, mono=time.monotonic, sleep=time.sleep,
                 log=None, interval=1.0, heartbeat=10.0):
        self.cfg, self.sampler = cfg, sampler
        self.guard = guard or Guard(cfg)
        self.wall, self.mono, self.sleep = wall, mono, sleep
        self.log, self.interval, self.heartbeat = log, interval, heartbeat
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.last_wall = None
        self.last_logged = None
        self.last_sample = None
        self.ticks = 0
        self._stop = threading.Event()
        self._thread = None
        self._handoff = None
        self.worker_attached = False
        # AWDL (see core.AwdlPolicy).  Nothing is touched unless whoever embeds the runner sets an
        # actuator: an object with available() -> bool, down(pid), up(), is_up() -> bool or None.
        self.awdl = core.AwdlPolicy(cfg)
        self.awdl_actuator = None
        self.worker_alive = lambda: True
        self.worker_pid = lambda: None
        self._awdl_looked = None

    def subscribe(self, callback):
        self.guard.subscribe(callback)

    def set_slice_bytes(self, n):
        self.sampler.slice_bytes = int(n)

    # ---- sleep hooks (called from the sleep-watch thread)
    def on_will_sleep(self, done):
        self._handoff = done
        self._publish(self._locked(lambda: self.guard.notify("will_sleep", self.wall())), "will_sleep")
        if not self.worker_attached:
            done.set()                    # nobody to wait for

    def on_sleep_cancelled(self):
        self._publish(self._locked(lambda: self.guard.notify("sleep_cancelled", self.wall())), "sleep_cancelled")

    def on_wake(self):
        self._publish(self._locked(lambda: self.guard.notify("woke", self.wall())), "woke")
        refresh = getattr(self.sampler, "refresh_all", None)
        if refresh:
            refresh()

    def handoff_done(self):
        if self._handoff is not None:
            self._handoff.set()

    # ---- loop
    def _locked(self, fn):
        with self.lock:
            return fn()

    def _publish(self, evs, note=None):
        for e in evs:
            self.events.put(e)
            if self.log:
                self.log.write({"type": "event", "ev": e.as_dict()})
        return evs

    def tick(self):
        wall, mono = self.wall(), self.mono()
        if self.last_wall is not None and wall - self.last_wall > self.cfg.wake_gap_s:
            refresh = getattr(self.sampler, "refresh_all", None)
            if refresh:
                refresh()
        s = self.sampler.sample(wall, mono)
        evs = self._locked(lambda: self.guard.step(s))
        self.last_wall, self.last_sample = wall, s
        self._awdl_tick(s, mono)
        self.ticks += 1
        self._publish(evs)
        if self.log and (evs or self.last_logged is None or mono - self.last_logged >= self.heartbeat - 1e-6):
            self.log.write({"type": "sample", "s": s, "st": self.guard.status()})
            self.last_logged = mono
        return evs

    def _awdl_tick(self, s, mono):
        """Apply core.AwdlPolicy through the actuator.  Never raises: a helper that is missing or
        refuses leaves AWDL as it is ("AWDL left on: no helper", once) and serving goes on."""
        act = self.awdl_actuator
        if act is None or self.cfg.awdl != "off_while_serving":
            return
        try:
            up = s.get("awdl_up")
            if up is None and self.awdl.down and (self._awdl_looked is None
                                                   or mono - self._awdl_looked >= self.cfg.awdl_recheck_s):
                self._awdl_looked = mono
                up = act.is_up()                    # macOS may have brought it back by itself
            before = self.awdl.status()
            for a in self.awdl.step(self.guard.stage, getattr(self.sampler, "slice_bytes", 0), s.get("route_wifi"),
                                    bool(self.worker_alive()), up, bool(act.available())):
                if a == "down":
                    try:
                        ok = act.down(self.worker_pid())
                    except Exception:
                        ok = False
                    if ok is False:                 # refused or gone: we do not hold it down
                        self.awdl.down = False
                elif a == "up":
                    act.up()
                elif a == "no_helper" and self.log:
                    self.log.write({"type": "awdl", "msg": None, "awdl_no_helper": True})   # "AWDL left on: no helper"
            st = self.awdl.status()
            if st != before and self.log:
                self.log.write(dict(st, type="awdl"))
        except Exception:
            pass

    def awdl_release(self):
        """The worker is gone or the guard is stopping: give AWDL back if we took it."""
        act = self.awdl_actuator
        if act is not None and self.awdl.down:
            self.awdl.down = False
            self.awdl.restored += 1
            try:
                act.up()
            except Exception:
                pass

    def run(self, should_stop=None, on_tick=None):
        nxt = self.mono()
        while not self._stop.is_set() and not (should_stop and should_stop()):
            evs = self.tick()
            if on_tick:
                on_tick(self, evs)
            nxt += self.interval
            delay = nxt - self.mono()
            if delay < -self.interval:
                nxt = self.mono() + self.interval
                delay = self.interval
            if delay > 0:
                self.sleep(delay)

    def start(self):
        self._thread = threading.Thread(target=self.run, daemon=True, name="guard")
        self._thread.start()
        return self

    def stop(self):
        self.awdl_release()
        self._stop.set()
        if self._thread:
            self._thread.join(3)
