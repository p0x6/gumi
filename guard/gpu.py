"""How much of this Mac's GPU do OTHER programs want? Sensing only; pace.py decides.

    ###############################################################
    #  UNTESTED ON A MAC BY US. Formats come from published       #
    #  open-source readers and captured output; see SOURCES and   #
    #  GPU.md. Run `./gumi gpu-watch` on a Mac to confirm.       #
    ###############################################################

Sources, best first (none needs root, an entitlement or a prompt, as published):
  clients  IORegistry: each program's Metal connection has a running total of GPU time
           (AppUsage / accumulatedGPUTime, nanoseconds). Ours is told apart by process id.
  device   IORegistry: "Device Utilization %" of the whole GPU. Our own share must be
           subtracted, using the time our engine was busy, so it is less exact.
  steps    our own step time against its undisturbed value. Needs no system support, but
           cannot tell the owner's work from heat or a clock change, and is blind while paced.

Privacy: the registry field that holds a client's process id also holds its program name.
Only the digits are taken out of it, in the reading function; the name is never returned,
kept or logged. Process ids are used in memory to tell ours from others, and never saved.

The pure parts (parsers, ClientDelta, StepMeter, OwnerEstimator) take the time as an
argument and are tested on Linux.
"""
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from collections import deque, namedtuple

# name -> (where, confirmed on a Mac by us?, what stands behind it)
SOURCES = {
    "clients": ("IOAccelerator children: AppUsage[].accumulatedGPUTime", False,
                "read the same way by three independent open-source tools; field is undocumented by Apple"),
    "device": ("IOAccelerator: PerformanceStatistics.'Device Utilization %'", False,
               "output captured on an M3 Pro is published; averaging window unknown"),
    "steps": ("our own engine step time / baseline", False,
              "no system support needed; scale set from one real run (training: steps about 1.5x)"),
}

IOREG_CMD = ["ioreg", "-r", "-d", "2", "-w", "0", "-c", "IOAccelerator"]

# clients: {registry id: (pid, gpu_ns, queues)} or None;  the percentages are 0..100 or None
Raw = namedtuple("Raw", "clients device renderer tiler")
# own / others: share of the GPU's time, 0..1;  dt: seconds covered
# me: this very process alone (own also counts the other workers of this Mac); None = not asked for
Use = namedtuple("Use", "own others dt n_own n_others me", defaults=(None,))
Steps = namedtuple("Steps", "slowdown busy")
Estimate = namedtuple("Estimate", "demand source raw_others own idle slowdown disagree")


# ------------------------------------------------------------------------- parsing

_NODE = re.compile(r"\+-o .*?<class (\w+), id (0x[0-9a-fA-F]+)")
_PID = re.compile(r'"IOUserClientCreator" = "pid (\d+)')
_ACC = re.compile(r'"accumulatedGPUTime"\s*=\s*(\d+)')


def _pct(line, key):
    m = re.search(r'"%s Utilization %%"\s*=\s*(\d+)' % key, line)
    v = int(m.group(1)) if m else None
    return v if v is not None and 0 <= v <= 100 else None


def parse_ioreg(text):
    """Text of IOREG_CMD -> Raw, or None when it holds nothing usable. Only digits are kept."""
    clients, util = {}, [None, None, None]
    node = None                                   # [id, pid, ns, queues]

    def close():
        if node and node[1] and node[3]:
            clients[node[0]] = (node[1], node[2], node[3])
    for line in (text or "").splitlines():
        m = _NODE.search(line)
        if m:
            close()
            node = [int(m.group(2), 16), None, 0, 0]
            continue
        if '"PerformanceStatistics"' in line:
            new = [_pct(line, k) for k in ("Device", "Renderer", "Tiler")]
            if new[0] is not None and (util[0] is None or new[0] > util[0]):
                util = new
        elif node is not None:
            m = _PID.search(line)
            if m:
                node[1] = int(m.group(1))
            elif '"AppUsage"' in line:
                v = [int(x) for x in _ACC.findall(line)]
                node[2], node[3] = sum(v), len(v)
    close()
    if not clients and util[0] is None:
        return None
    return Raw(clients or None, *util)


# ------------------------------------------------------------------------- reading (Mac)

class IOKitReader:
    """The same values by direct library calls (no process started). UNTESTED ON A MAC BY US:
    try it in a child process first (probe_native). Raises if the libraries are missing."""

    def __init__(self):
        C = ctypes
        fw = "/System/Library/Frameworks/%s.framework/%s"
        self.io = io = C.CDLL(fw % ("IOKit", "IOKit"))
        self.cf = cf = C.CDLL(fw % ("CoreFoundation", "CoreFoundation"))
        P, U = C.c_void_p, C.c_uint32
        for lib, name, res, args in (
                (io, "IOServiceMatching", P, [C.c_char_p]),
                (io, "IOServiceGetMatchingServices", C.c_int, [U, P, C.POINTER(U)]),
                (io, "IOIteratorNext", U, [U]),
                (io, "IOObjectRelease", C.c_int, [U]),
                (io, "IORegistryEntryGetChildIterator", C.c_int, [U, C.c_char_p, C.POINTER(U)]),
                (io, "IORegistryEntryGetRegistryEntryID", C.c_int, [U, C.POINTER(C.c_uint64)]),
                (io, "IORegistryEntryCreateCFProperty", P, [U, P, P, U]),
                (cf, "CFStringCreateWithCString", P, [P, C.c_char_p, U]),
                (cf, "CFStringGetCString", C.c_ubyte, [P, C.c_char_p, C.c_long, U]),
                (cf, "CFGetTypeID", C.c_ulong, [P]),
                (cf, "CFStringGetTypeID", C.c_ulong, []), (cf, "CFArrayGetTypeID", C.c_ulong, []),
                (cf, "CFDictionaryGetTypeID", C.c_ulong, []), (cf, "CFNumberGetTypeID", C.c_ulong, []),
                (cf, "CFArrayGetCount", C.c_long, [P]),
                (cf, "CFArrayGetValueAtIndex", P, [P, C.c_long]),
                (cf, "CFDictionaryGetValue", P, [P, P]),
                (cf, "CFNumberGetValue", C.c_ubyte, [P, C.c_long, P]),
                (cf, "CFRelease", None, [P])):
            f = getattr(lib, name)
            f.restype, f.argtypes = res, args
        self.key = {k: cf.CFStringCreateWithCString(None, k.encode(), 0x08000100) for k in (
            "IOUserClientCreator", "AppUsage", "accumulatedGPUTime", "PerformanceStatistics",
            "Device Utilization %", "Renderer Utilization %", "Tiler Utilization %")}
        self.T = {k: getattr(cf, "CF%sGetTypeID" % k)() for k in ("String", "Array", "Dictionary", "Number")}

    def _is(self, ref, kind):
        return bool(ref) and self.cf.CFGetTypeID(ref) == self.T[kind]

    def _int(self, d, key):
        ref = self.cf.CFDictionaryGetValue(d, self.key[key])
        v = ctypes.c_int64(0)
        if self._is(ref, "Number") and self.cf.CFNumberGetValue(ref, 4, ctypes.byref(v)):    # 4 = SInt64
            return v.value
        return None

    def _each(self, it):
        try:
            while True:
                e = self.io.IOIteratorNext(it)
                if not e:
                    return
                try:
                    yield e
                finally:
                    self.io.IOObjectRelease(e)
        finally:
            self.io.IOObjectRelease(it)

    def _client(self, e):
        """-> (registry id, (pid, ns, queues)) or None. The program name dies in this function."""
        rid = ctypes.c_uint64(0)
        if self.io.IORegistryEntryGetRegistryEntryID(e, ctypes.byref(rid)):
            return None
        ref = self.io.IORegistryEntryCreateCFProperty(e, self.key["IOUserClientCreator"], None, 0)
        pid = None
        if ref:
            buf = ctypes.create_string_buffer(512)
            if self._is(ref, "String") and self.cf.CFStringGetCString(ref, buf, 512, 0x08000100):
                m = re.match(rb"pid (\d+)", buf.value)
                pid = int(m.group(1)) if m else None
            self.cf.CFRelease(ref)
        if not pid:
            return None
        ref = self.io.IORegistryEntryCreateCFProperty(e, self.key["AppUsage"], None, 0)
        ns, queues = 0, 0
        if ref:
            if self._is(ref, "Array"):
                for i in range(self.cf.CFArrayGetCount(ref)):
                    d = self.cf.CFArrayGetValueAtIndex(ref, i)
                    v = self._int(d, "accumulatedGPUTime") if self._is(d, "Dictionary") else None
                    if v is not None and v >= 0:
                        ns, queues = ns + v, queues + 1
            self.cf.CFRelease(ref)
        return (rid.value, (pid, ns, queues)) if queues else None

    def read(self):
        it = ctypes.c_uint32(0)
        if self.io.IOServiceGetMatchingServices(0, self.io.IOServiceMatching(b"IOAccelerator"), ctypes.byref(it)):
            return None
        clients, util = {}, [None, None, None]
        for acc in self._each(it.value):
            ref = self.io.IORegistryEntryCreateCFProperty(acc, self.key["PerformanceStatistics"], None, 0)
            if ref:
                if self._is(ref, "Dictionary"):
                    new = [self._int(ref, k + " Utilization %") for k in ("Device", "Renderer", "Tiler")]
                    new = [v if v is not None and 0 <= v <= 100 else None for v in new]
                    if new[0] is not None and (util[0] is None or new[0] > util[0]):
                        util = new
                self.cf.CFRelease(ref)
            kids = ctypes.c_uint32(0)
            if self.io.IORegistryEntryGetChildIterator(acc, b"IOService", ctypes.byref(kids)):
                continue
            for e in self._each(kids.value):
                c = self._client(e)
                if c:
                    clients[c[0]] = c[1]
        if not clients and util[0] is None:
            return None
        return Raw(clients or None, *util)


class CommandReader:
    """The same through the `ioreg` command: slower (starts a process each time)."""

    def __init__(self, run=None):
        self.run = run or (lambda: subprocess.run(IOREG_CMD, capture_output=True, text=True,
                                                  errors="replace", timeout=3).stdout)

    def read(self):
        return parse_ioreg(self.run())


def probe_native(timeout=15):
    """Try the direct calls in a child process, so a wrong type crashes the child. -> bool"""
    if sys.platform != "darwin":
        return False
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--probe"],
                           capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0 and json.loads(r.stdout).get("ok") is True
    except Exception:
        return False


def make_reader(native=True):
    """Best reader for this machine -> (reader or None, "library" / "command" / "none")."""
    if sys.platform != "darwin":
        return None, "none"
    if native and probe_native():
        try:
            return IOKitReader(), "library"
        except Exception:
            pass
    return CommandReader(), "command"


# ------------------------------------------------------------------------- sampling

class ClientDelta:
    """Running totals -> share of the GPU used by us and by others since the last sample. Pure."""

    def __init__(self, max_gap_s=15.0):
        self.max_gap_s = max_gap_s
        self.prev, self.t = None, None

    def update(self, t, clients, own_pids, me=None):
        """-> Use, or None (first sample, no data, or a hole such as a sleep)."""
        prev, t0 = self.prev, self.t
        self.prev, self.t = clients, t
        if not clients or not prev or t0 is None or not 0 < t - t0 <= self.max_gap_s:
            return None
        dt = t - t0
        used, n, mine_only = [0.0, 0.0], [0, 0], 0.0
        for rid, (pid, ns, _q) in clients.items():
            mine = 0 if pid in own_pids else 1
            n[mine] += 1
            was = prev.get(rid)
            # A client that was not there before was opened inside this interval: all of its time
            # is new. A total that went down (a queue closed) says nothing: skip it once.
            d = ns if was is None or was[0] != pid else ns - was[1]
            if d > 0:
                used[mine] += min(d / 1e9, dt)
                mine_only += min(d / 1e9, dt) if pid == me else 0.0
        return Use(min(1.0, used[0] / dt), min(1.0, used[1] / dt), dt, n[0], n[1],
                   None if me is None else min(1.0, mine_only / dt))


class SiblingPids:
    """This process and the other children of its parent: a node runs more than one worker, and
    none of them is the owner. Numbers only. Looked up again every 60 s and whenever a process
    id turns up on the GPU that was not there before."""

    def __init__(self, run=None, clock=time.monotonic):
        self.run = run or (lambda: subprocess.run(["pgrep", "-P", str(os.getppid())], capture_output=True,
                                                  text=True, timeout=3).stdout)
        self.clock, self.t, self.pids, self.known = clock, None, {os.getpid()}, set()

    def note(self, pids):
        if not pids <= self.known:
            self.t = None
        self.known = set(pids)

    def __call__(self):
        now = self.clock()
        if self.t is None or now - self.t > 60.0:
            self.t = now
            try:
                if os.getppid() > 1:                # 1: our parent is gone and launchd has us; no siblings then
                    self.pids = {os.getpid()} | {int(x) for x in self.run().split() if x.isdigit()}
            except Exception:
                pass
        return self.pids


class GpuSampler:
    """Reads at a pace that keeps its own cost under cost_max of one core; never raises."""

    def __init__(self, reader, own_pids=None, period_s=0.5, cost_max=0.02, clock=time.monotonic):
        self.reader, self.clock = reader, clock
        self.me = None if own_pids else os.getpid()
        self.own_pids = own_pids or SiblingPids()
        self.period_s, self.cost_max = period_s, cost_max
        self.delta = ClientDelta()
        self.cost_s = 0.0
        self.fails = 0
        self.next_t = None
        self.raw = None

    def sample(self):
        """-> (Use or None, device percentage or None, fresh?)."""
        now = self.clock()
        if self.reader is None or (self.next_t is not None and now < self.next_t - 1e-6):
            return None, None, False
        try:
            raw = self.reader.read()
        except Exception:
            raw = None
        cost = max(0.0, self.clock() - now)
        self.cost_s = cost if not self.cost_s else 0.7 * self.cost_s + 0.3 * cost
        self.fails = 0 if raw is not None else self.fails + 1
        gap = max(self.period_s, self.cost_s / self.cost_max)
        self.next_t = now + (60.0 if self.fails >= 3 else gap)
        self.raw = raw
        if raw is None:
            self.delta.update(now, None, ())
            return None, None, True
        if raw.clients and hasattr(self.own_pids, "note"):
            self.own_pids.note({c[0] for c in raw.clients.values()})
        return self.delta.update(now, raw.clients, set(self.own_pids()), self.me), raw.device, True


# ------------------------------------------------------------------------- our own steps

def _median(v):
    s = sorted(v)
    return s[len(s) // 2]


class StepMeter:
    """Slowdown of our own single-position steps against their undisturbed time. Pure.

    Only steps that were NOT held back count: a GPU that idles between steps runs at a lower
    clock, so a paced step is slower without anyone else's doing. The baseline falls at once,
    follows small changes, and creeps up very slowly while steps look disturbed, so an hour of
    the owner's training does not become the new normal.

    When layers move the baseline is scaled, never forgotten: the move may be happening BECAUSE
    the owner is training, and what would be learned afresh then is the training."""

    HOT_GAP_S = 0.002       # the GPU was idle no longer than this before a step: a "hot" step
    HOT_KEEP_S = 10.0
    MOVE_ERR = 1.25         # how far the scaled baseline may be corrected after a move in quiet
    FIXED_MOST = 0.20       # the most of a step that may not depend on the number of layers, until it is learned
    EASED = 1.25            # steps this much faster than since the move: the owner's work has ended or eased

    def __init__(self, window_s=1.5, min_steps=4, learn_steps=20, creep_per_s=0.005 / 60):
        self.window_s, self.min_steps, self.learn_steps = window_s, min_steps, learn_steps
        self.creep_per_s = creep_per_s
        self.recent = deque()          # (t_end, seconds) undisturbed-by-us single steps
        self.busy = deque()            # (t_end, seconds) every step
        self.first = []
        self.baseline = None
        self.t = None
        self.skip = 0
        self.last_slowdown = None
        self.check_layers = 0
        self.check = None              # steps since a move in quiet, to correct the scaled baseline
        self.hot = deque(maxlen=200)   # (t_end, seconds) single steps with no idle gap before them
        self.end = None                # when our last step ended
        self.points = {}               # layers -> undisturbed step time, seen while the owner was away
        self.move = None               # after a move: [least, most the new baseline can be, slowest seen since]

    def fixed(self):
        """Seconds of a step that do not depend on the number of layers, from two slices we have had in quiet
        (the two most different in size); None = not known yet."""
        if len(self.points) < 2:
            return None
        a, b = min(self.points), max(self.points)
        if a * 1.2 > b:                         # too close together: noise would decide
            return None
        x, y = self.points[a], self.points[b]
        return max(0.0, min(0.9 * x, (x * b - y * a) / (b - a)))

    def moved(self, was, new, quiet=False):
        """The slice had `was` layers and now has `new`."""
        b = self.baseline
        if b is not None and quiet:
            self.points[was] = b
        known = self.fixed()
        hi = lo = new / was
        if b is not None:
            if known is not None:
                f = min(0.9, known / b)
                hi = lo = f + (1 - f) * new / was
            elif new < was:
                hi = lo + self.FIXED_MOST * (1 - lo)
        slow = self.last_slowdown or 1.0
        self.rescale(lo, quiet)
        # What a step would take at least if the owner's work went on as before the move
        self.move = None if b is None or hi <= lo else [b * lo, b * hi, b * lo * slow * 0.9 * self.EASED]
        if self.check is not None:
            self.check_layers = new

    def rescale(self, ratio, quiet=False):
        """The slice now has `ratio` times as many layers. quiet: the owner has been away for a
        while, so the next steps may correct what scaling gets wrong (fixed cost per step, unequal
        layers), by at most MOVE_ERR."""
        self.first = [s * ratio for s in self.first]
        self.recent = deque((t, s * ratio) for t, s in self.recent)
        self.check = None
        if self.baseline is not None:
            self.baseline *= ratio
            self.check = [] if quiet and ratio != 1.0 else None
        self.skip = max(self.skip, 2)           # the first steps after a load are not typical
        self.hot.clear()
        self.end = None

    def _checked(self, seconds, learn):
        if not learn:                           # the owner came back meanwhile: keep the scaled value
            self.check = None
            return
        self.check.append(seconds)
        if len(self.check) >= self.learn_steps:
            b = self.baseline
            most = max(b * self.MOVE_ERR, self.move[1] if self.move else 0.0)
            self.baseline = max(b / self.MOVE_ERR, min(most, _median(self.check)))
            self.points[self.check_layers] = self.baseline
            self.move = None
            self.check = None
            self.recent.clear()

    def hot_step(self, t):
        """Median time of recent hot single steps, or None (fewer than 3 in the last 10 s)."""
        v = [s for e, s in self.hot if t - e <= self.HOT_KEEP_S]
        return _median(v) if len(v) >= 3 else None

    def step(self, t, seconds, n=1, paced=False, learn=True):
        """learn=False: the owner is or was just busy, so a baseline must not be learned from this."""
        if n == 1 and seconds > 0 and self.end is not None and t - seconds - self.end <= self.HOT_GAP_S:
            self.hot.append((t, seconds))
        self.end = t
        self.busy.append((t, seconds))
        if len(self.busy) > 4000:
            self.busy.popleft()
        if paced:
            self.skip = 2                       # the clock needs a moment to come back up
            return
        if n != 1 or seconds <= 0:
            return
        if self.skip:
            self.skip -= 1
            return
        if self.check is not None:
            self._checked(seconds, learn)
        if self.baseline is None and learn:
            self.first.append(seconds)
            if len(self.first) >= self.learn_steps:
                self.baseline = _median(self.first)
        self.recent.append((t, seconds))

    def clear_recent(self):
        self.recent.clear()

    def read(self, t, owner_quiet=None):
        """-> Steps(slowdown or None, share of the last second our engine was working).
        owner_quiet: True when a system source says nobody else is using the GPU."""
        while self.recent and t - self.recent[0][0] > self.window_s:
            self.recent.popleft()
        while self.busy and t - self.busy[0][0] > 1.0:
            self.busy.popleft()
        busy = sum(min(s, 1.0 - max(0.0, t - e)) for e, s in self.busy)
        busy = max(0.0, min(1.0, busy))
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        if self.baseline is None or self.check is not None or len(self.recent) < self.min_steps:
            return Steps(None, busy)
        m = _median([s for _, s in self.recent])
        if self.move:
            # Moved while the owner was busy, and part of a step may be fixed cost, so the scaled baseline may be
            # too low; then their absence would look like their work for good.  Their leaving shows all the same:
            # steps much faster than since the move, and no slower than fixed cost can explain.
            least, most, worst = self.move
            if least < m <= most * 1.05 and m * self.EASED <= worst:
                self.baseline, self.move = m, None
            else:
                self.move[2] = max(worst, m)
        if m < self.baseline:
            self.baseline += (m - self.baseline) * min(1.0, dt)
        elif owner_quiet or m < 1.1 * self.baseline:
            self.baseline += (m - self.baseline) * min(1.0, dt / 20.0)
        else:
            self.baseline *= 1.0 + self.creep_per_s * dt
        self.last_slowdown = max(1.0, m / self.baseline)
        return Steps(self.last_slowdown, busy)


# ------------------------------------------------------------------------- putting it together

class OwnerEstimator:
    """What share of the GPU would the owner's programs use if we were not here? Pure.

    What we can see is what they GOT. When the GPU has idle time they got what they wanted.
    When it has none, they wanted at least that, and at most everything we did not use:

        got  <=  demand  <=  got / (1 - ours)

    The estimate moves only as far as needed to lie between the two. That is what breaks the
    feedback loop: when we back off, the owner's share rises and our own falls, but the pair of
    limits still contains the old estimate, so it stays put. And because ours is subtracted by
    process id, our own load can never raise it."""

    IDLE_FULL = 0.15        # this much idle GPU time: nobody is waiting, demand = what they got
    STEP_OK, STEP_FULL = 1.10, 1.40      # slowdown read as no contention / full contention
    DEVICE_MARGIN = 0.15    # error allowed when subtracting our own use from the device total

    def __init__(self):
        self.demand = None
        self.t_fresh = None
        self.trust = deque()    # (t, our engine seconds, our GPU seconds by the registry)
        self.lean = None        # (t, what they got) when we assumed the owner was being starved
        self.no_lean_until = -1.0

    def trusted(self):
        """Does the registry's figure for US match the time our engine really worked? None: too
        little work to tell. Catches a wrong unit, a dead counter or a changed format."""
        e, g = sum(x[1] for x in self.trust), sum(x[2] for x in self.trust)
        return None if e < 0.4 else 0.15 <= g / e <= 3.0

    def step_demand(self, slowdown):
        return max(0.0, min(1.0, (slowdown - self.STEP_OK) / (self.STEP_FULL - self.STEP_OK)))

    def _between(self, t, got, own, idle, slowdown, weak=False):
        w = max(0.0, min(1.0, 1.0 - max(0.0, idle) / self.IDLE_FULL))
        # Totals above 1 mean the counters overlap (each includes waiting): got is already demand.
        most = got if got + own > 1.1 else min(1.0, got / max(0.05, 1.0 - own))
        hi = got + w * max(0.0, most - got)
        d = got if self.demand is None else max(got, min(hi, self.demand))
        if self.lean and t - self.lean[0] > 0.7 and idle >= self.IDLE_FULL:
            # We made room on the assumption that the owner was starved. There is idle time now: if
            # they are still there but did not use it, the slow steps had another cause. Stop assuming.
            if 0.5 * self.lean[1] < got < 1.3 * self.lean[1]:
                self.no_lean_until = t + 300.0
            self.lean = None
        if slowdown is not None and slowdown >= 1.2 and w > 0.3 and got > 0.03 and t >= self.no_lean_until:
            if weak:                            # the device total alone reacts late and reads low
                hi = max(hi, self.step_demand(slowdown))
            # As far up as our steps are slow, not all the way at the first sign of it: steps slowed 1.19 or 1.21
            # times by heat would otherwise mean nothing or everything, by noise alone.
            hi = got + self.step_demand(slowdown) * (hi - got)
            if hi > d + 0.1:
                self.lean = (t, got)
            d = max(d, hi)
        return d

    def update(self, t, use, device_pct, steps):
        """use: ClientDelta's Use or None; device_pct 0..100 or None; steps: Steps. -> Estimate."""
        slow, busy = steps.slowdown, steps.busy
        ok = None
        if use is not None:
            self.trust.append((t, busy * use.dt, (use.own if use.me is None else use.me) * use.dt))
            while self.trust and t - self.trust[0][0] > 8.0:
                self.trust.popleft()
            ok = self.trusted()
        out = None
        if use is not None and ok is not False:
            idle = max(0.0, 1.0 - use.own - use.others)
            self.demand = self._between(t, use.others, use.own, idle, slow)
            odd = slow is not None and slow >= 1.3 and use.others < 0.05
            out = Estimate(self.demand, "clients", use.others, use.own, idle, slow, odd)
        elif device_pct is not None:
            total = device_pct / 100.0
            own = min(total, busy / max(1.0, self._slow(slow)))
            got = max(0.0, total - own - (self.DEVICE_MARGIN if busy > 0.02 else 0.0))
            if slow is not None and slow < self.STEP_OK:
                got = min(got, 0.1)             # our steps are undisturbed: nobody is competing hard
                self.demand = min(self.demand or 0.0, got)
            self.demand = self._between(t, got, own, 1.0 - total, slow, weak=True)
            out = Estimate(self.demand, "device", got, own, 1.0 - total, slow, False)
        elif slow is not None:
            self.demand = self.step_demand(slow)
            out = Estimate(self.demand, "steps", None, None, None, slow, False)
        if out is not None:
            self.t_fresh = t
            return out
        if self.t_fresh is not None and t - self.t_fresh > 120.0:
            self.demand = None                  # nothing readable for two minutes: we no longer know
        return Estimate(self.demand, "stale" if self.demand is not None else "none", None, None, None, None, False)

    def _slow(self, slow):
        if slow is not None:
            self._last_slow = slow
        return getattr(self, "_last_slow", 1.0)


if __name__ == "__main__":
    if "--probe" in sys.argv:
        r = IOKitReader()
        r.read()
        print(json.dumps({"ok": r.read() is not None}))
