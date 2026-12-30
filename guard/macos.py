"""macOS layer for the guard.

    ###############################################################
    #  UNTESTED ON A MAC. Written on x86 Linux from Apple's       #
    #  headers and documentation as remembered. Every native call #
    #  and every command format here is an assumption; the full   #
    #  list is in NOTES.md. Run `guard selftest` on a Mac first.  #
    ###############################################################

What is here:
  Extras        memory counters, swap, sleep timers, low-power mode, thermal state,
                time since wake: each by a direct library call (ctypes) with a
                command-line fallback
  SleepPolicy   what to do with each system power message (pure; tested on Linux)
  SleepWatcher  registers for those messages through IOKit (ctypes)
  PowerAssertion  optional "do not idle-sleep" hold, gated by core.assertion_allowed
  LiveSampler   kit/signals_live.py's Reader plus Extras -> one guard sample per call

The direct calls are first tried in a child process (`--probe`), exactly as the
kit does, so a wrong argument type crashes the child and not the guard.
Only numbers and booleans are returned from anything in this file.
"""
import ctypes
import json
import os
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_KIT = os.path.join(os.path.dirname(_HERE), "kit")
if _KIT not in sys.path:
    sys.path.insert(0, _KIT)

import signals_live                      # noqa: E402  (kit; read-only reuse)
from signals_common import sh            # noqa: E402

if __package__:
    from . import parsers
else:                                    # run as a script for --probe
    sys.path.insert(0, _HERE)
    import parsers

FW = "/System/Library/Frameworks/%s.framework/%s"

# IOKit power messages: iokit_common_msg(x) = 0xE0000000 | x   (IOMessage.h)
MSG_CAN_SYSTEM_SLEEP = 0xE0000270
MSG_SYSTEM_WILL_SLEEP = 0xE0000280
MSG_SYSTEM_WILL_NOT_SLEEP = 0xE0000290
MSG_SYSTEM_HAS_POWERED_ON = 0xE0000300
MSG_SYSTEM_WILL_POWER_ON = 0xE0000320


# --------------------------------------------------------------- native readers

class VMStatistics64(ctypes.Structure):
    """struct vm_statistics64 from <mach/vm_statistics.h> (152 bytes, HOST_VM_INFO64_COUNT 38)."""
    _fields_ = [
        ("free_count", ctypes.c_uint32), ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32), ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64), ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64), ("pageouts", ctypes.c_uint64), ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64), ("lookups", ctypes.c_uint64), ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32), ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64), ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64), ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32), ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32), ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
        ("_room_for_newer_fields", ctypes.c_uint32 * 64),
    ]


class XswUsage(ctypes.Structure):
    """struct xsw_usage from <sys/sysctl.h>."""
    _fields_ = [("xsu_total", ctypes.c_uint64), ("xsu_avail", ctypes.c_uint64), ("xsu_used", ctypes.c_uint64),
                ("xsu_pagesize", ctypes.c_uint32), ("xsu_encrypted", ctypes.c_int)]


def vm_fields_to_bytes(st, page):
    """vm_statistics64 -> the guard's memory fields, matching what `vm_stat` prints
    (its "Pages free" is free_count minus speculative_count)."""
    return {"mem_free": (st.free_count - st.speculative_count) * page,
            "mem_reclaimable": (st.external_page_count + st.purgeable_count) * page,
            "mem_wired": st.wire_count * page,
            "mem_compressed": st.compressor_page_count * page,
            "swapout_bytes": st.swapouts * page}


class NativeExtras:
    """Direct library calls. Each method returns None on failure. UNTESTED ON A MAC."""

    def __init__(self):
        C = ctypes
        self.libc = libc = C.CDLL("/usr/lib/libSystem.B.dylib")
        libc.mach_host_self.restype = C.c_uint32
        libc.mach_host_self.argtypes = []
        libc.host_statistics64.restype = C.c_int
        libc.host_statistics64.argtypes = [C.c_uint32, C.c_int, C.c_void_p, C.POINTER(C.c_uint32)]
        libc.sysctlbyname.restype = C.c_int
        libc.sysctlbyname.argtypes = [C.c_char_p, C.c_void_p, C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]
        self.host = libc.mach_host_self()
        self.page = self._sysctl_int(b"hw.pagesize", C.c_uint64) or os.sysconf("SC_PAGE_SIZE")
        self.objc = None

    def _sysctl_int(self, name, ctype):
        v, n = ctype(0), ctypes.c_size_t(ctypes.sizeof(ctype))
        if self.libc.sysctlbyname(name, ctypes.byref(v), ctypes.byref(n), None, 0):
            return None
        return v.value

    def mem_total(self):
        return self._sysctl_int(b"hw.memsize", ctypes.c_uint64)

    def mem_level(self):
        v = self._sysctl_int(b"kern.memorystatus_level", ctypes.c_uint32)
        return v if v is not None and 0 <= v <= 100 else None

    def memory(self):
        st = VMStatistics64()
        count = ctypes.c_uint32(ctypes.sizeof(st) // 4)
        if self.libc.host_statistics64(self.host, 4, ctypes.byref(st), ctypes.byref(count)):   # 4 = HOST_VM_INFO64
            return None
        if count.value < 38:
            return None
        return vm_fields_to_bytes(st, self.page)

    def swap_used(self):
        u, n = XswUsage(), ctypes.c_size_t(ctypes.sizeof(XswUsage))
        if self.libc.sysctlbyname(b"vm.swapusage", ctypes.byref(u), ctypes.byref(n), None, 0):
            return None
        return u.xsu_used

    def _process_info(self):
        C = ctypes
        if self.objc is None:
            self.objc = objc = C.CDLL("/usr/lib/libobjc.A.dylib")
            C.CDLL(FW % ("Foundation", "Foundation"))
            objc.objc_getClass.restype = C.c_void_p
            objc.objc_getClass.argtypes = [C.c_char_p]
            objc.sel_registerName.restype = C.c_void_p
            objc.sel_registerName.argtypes = [C.c_char_p]
            self._send_id = C.CFUNCTYPE(C.c_void_p, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
            self._send_long = C.CFUNCTYPE(C.c_long, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
            self._send_bool = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
            self._cls = objc.objc_getClass(b"NSProcessInfo")
            self._sel = {n: objc.sel_registerName(n.encode()) for n in
                         ("processInfo", "thermalState", "isLowPowerModeEnabled")}
        return self._send_id(self._cls, self._sel["processInfo"]) if self._cls else None

    def thermal(self):
        pi = self._process_info()
        if not pi:
            return None
        v = self._send_long(pi, self._sel["thermalState"])     # 0 nominal, 1 fair, 2 serious, 3 critical
        return int(v) if 0 <= v <= 3 else None

    def low_power(self):
        pi = self._process_info()
        if not pi:
            return None
        return bool(self._send_bool(pi, self._sel["isLowPowerModeEnabled"]))   # macOS 12 and later


NATIVE_NAMES = ("mem_total", "mem_level", "memory", "swap_used", "thermal", "low_power")


def native_probe():
    out = {}
    try:
        n = NativeExtras()
    except Exception as e:
        return {"error": "%s: %s" % (type(e).__name__, e)}
    for name in NATIVE_NAMES:
        try:
            out[name] = {"ok": True, "value": getattr(n, name)()}
        except Exception as e:
            out[name] = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
    return out


def sleep_probe(seconds=0.5):
    """Register for power messages, spin the run loop briefly, deregister."""
    w = SleepWatcher(SleepPolicy(lambda done: done.set(), lambda: None, window_s=0.1))
    w.start()
    time.sleep(seconds)
    ok = w.registered
    w.stop()
    return {"sleep_watch": {"ok": bool(ok), "value": bool(ok), "error": w.error}}


def probe_in_child(what="--probe", timeout=20):
    """-> (set of names safe to call directly, raw probe dict)."""
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), what],
                           capture_output=True, text=True, timeout=timeout)
        probe = json.loads(r.stdout) if r.returncode == 0 else {"error": "probe exited with %s" % r.returncode}
    except Exception as e:
        probe = {"error": "%s: %s" % (type(e).__name__, e)}
    ok = {k for k, v in probe.items() if isinstance(v, dict) and v.get("ok") and v.get("value") is not None}
    return ok, probe


# --------------------------------------------------------------- Extras (native + commands)

class Extras:
    """The readings kit/signals_live.py does not take. `run` is injectable for tests."""

    def __init__(self, native_ok=(), run=sh):
        self.run = run
        self.native_ok = set(native_ok)
        self.native = NativeExtras() if self.native_ok else None
        self.spawns = 0
        self._total = None

    def _cmd(self, argv, timeout=5):
        self.spawns += 1
        return self.run(argv, timeout)

    def _native(self, name):
        if self.native is not None and name in self.native_ok:
            try:
                v = getattr(self.native, name)()
                if v is not None:
                    return v
            except Exception:
                pass
            self.native_ok.discard(name)
        return None

    def mem_total(self):
        if self._total is None:
            v = self._native("mem_total")
            if v is None:
                txt = self._cmd(["sysctl", "-n", "hw.memsize"]).strip()
                v = int(txt) if txt.isdigit() else None
            self._total = v
        return self._total

    def memory(self):
        v = self._native("memory")
        if v is None:
            v = parsers.parse_vm_stat(self._cmd(["vm_stat"])) or {}
        return {k: v.get(k) for k in ("mem_free", "mem_reclaimable", "mem_wired", "mem_compressed", "swapout_bytes")}

    def mem_level(self):
        """The kernel's "memory free" percentage, as `memory_pressure` prints it. UNTESTED ON A MAC."""
        v = self._native("mem_level")
        if v is None:
            txt = self._cmd(["sysctl", "-n", "kern.memorystatus_level"]).strip()
            v = int(txt) if txt.isdigit() and 0 <= int(txt) <= 100 else None
        return v

    def swap_used(self):
        v = self._native("swap_used")
        return v if v is not None else parsers.parse_swapusage(self._cmd(["sysctl", "-n", "vm.swapusage"]))

    def power_settings(self):
        return parsers.parse_pmset_settings(self._cmd(["pmset", "-g"]))

    def thermal(self):
        v = self._native("thermal")
        return v if v is not None else parsers.parse_pmset_therm(self._cmd(["pmset", "-g", "therm"]))

    def low_power(self):
        return self._native("low_power")           # the command fallback comes with power_settings()

    def since_wake(self, now_wall):
        """Seconds since the last wake or boot, from the kernel's own record."""
        ts = [signals_live.parse_timeval(self._cmd(["sysctl", "-n", "kern." + k])) for k in ("waketime", "boottime")]
        ts = [x for x in ts if x and x <= now_wall + 1]
        return None if not ts else max(0.0, now_wall - max(ts))


# --------------------------------------------------------------- sleep handling

class SleepPolicy:
    """What the guard does with each system power message. Pure; tested on Linux.

    Policy (NOTES.md, "Sleep"):
      * "may the system idle-sleep?"  -> always yes, at once. The guard never vetoes sleep.
      * "the system WILL sleep"       -> tell the worker to say goodbye, wait for it to
        finish or for window_s (default 2 s, hard maximum 5 s), then allow. Always allows,
        even if the handler raises or hangs.
      * woke                           -> tell the guard (it then waits out the settle time).
    """
    HARD_MAX_S = 5.0

    def __init__(self, on_will_sleep, on_wake, window_s=2.0, on_cancelled=None, clock=time.monotonic):
        self.on_will_sleep, self.on_wake, self.on_cancelled = on_will_sleep, on_wake, on_cancelled
        self.window_s = max(0.0, min(float(window_s), self.HARD_MAX_S))
        self.clock = clock
        self.last_delay_s = None
        self.log = []                     # (message code, seconds held) for the selftest

    def handle(self, msg, allow):
        """msg: one of the MSG_ codes. allow(): acknowledges the message to the system."""
        if msg == MSG_CAN_SYSTEM_SLEEP:
            allow()
            self.log.append((msg, 0.0))
        elif msg == MSG_SYSTEM_WILL_SLEEP:
            t0 = self.clock()
            done = threading.Event()
            try:
                th = threading.Thread(target=self._call, args=(self.on_will_sleep, done), daemon=True)
                th.start()
                done.wait(self.window_s)
            finally:
                self.last_delay_s = self.clock() - t0
                allow()
                self.log.append((msg, round(self.last_delay_s, 3)))
        elif msg == MSG_SYSTEM_WILL_NOT_SLEEP:
            self._call(self.on_cancelled)
        elif msg == MSG_SYSTEM_HAS_POWERED_ON:
            self._call(self.on_wake)

    @staticmethod
    def _call(fn, *args):
        if fn is None:
            return
        try:
            fn(*args)
        except Exception:
            pass


class SleepWatcher:
    """IORegisterForSystemPower through ctypes, on its own thread. UNTESTED ON A MAC.

    If this cannot be made to work from Python, NOTES.md ("Sleep helper") says exactly
    what a 40-line Swift helper must do instead.
    """

    def __init__(self, policy):
        self.policy = policy
        self.registered = False
        self.error = None
        self._stop = threading.Event()
        self._thread = None
        self._keep = []                   # keep ctypes objects alive

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name="guard-sleep-watch")
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(3)

    def _run(self):
        C = ctypes
        try:
            io = C.CDLL(FW % ("IOKit", "IOKit"))
            cf = C.CDLL(FW % ("CoreFoundation", "CoreFoundation"))
            CALLBACK = C.CFUNCTYPE(None, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p)
            io.IORegisterForSystemPower.restype = C.c_uint32
            io.IORegisterForSystemPower.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), CALLBACK, C.POINTER(C.c_uint32)]
            io.IODeregisterForSystemPower.restype = C.c_int
            io.IODeregisterForSystemPower.argtypes = [C.POINTER(C.c_uint32)]
            io.IOAllowPowerChange.restype = C.c_int
            io.IOAllowPowerChange.argtypes = [C.c_uint32, C.c_long]
            io.IONotificationPortGetRunLoopSource.restype = C.c_void_p
            io.IONotificationPortGetRunLoopSource.argtypes = [C.c_void_p]
            io.IONotificationPortDestroy.restype = None
            io.IONotificationPortDestroy.argtypes = [C.c_void_p]
            io.IOServiceClose.restype = C.c_int
            io.IOServiceClose.argtypes = [C.c_uint32]
            cf.CFRunLoopGetCurrent.restype = C.c_void_p
            cf.CFRunLoopGetCurrent.argtypes = []
            cf.CFRunLoopAddSource.restype = None
            cf.CFRunLoopAddSource.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
            cf.CFRunLoopRunInMode.restype = C.c_int32
            cf.CFRunLoopRunInMode.argtypes = [C.c_void_p, C.c_double, C.c_ubyte]
            common = C.c_void_p.in_dll(cf, "kCFRunLoopCommonModes")
            default = C.c_void_p.in_dll(cf, "kCFRunLoopDefaultMode")

            root = {"port": 0}

            def on_message(_refcon, _service, msg, arg):
                note_id = arg or 0
                self.policy.handle(msg, lambda: io.IOAllowPowerChange(root["port"], note_id))

            cb = CALLBACK(on_message)
            port, notifier = C.c_void_p(), C.c_uint32(0)
            self._keep = [cb, port, notifier]
            root["port"] = io.IORegisterForSystemPower(None, C.byref(port), cb, C.byref(notifier))
            if not root["port"]:
                self.error = "IORegisterForSystemPower returned 0"
                return
            cf.CFRunLoopAddSource(cf.CFRunLoopGetCurrent(), io.IONotificationPortGetRunLoopSource(port), common)
            self.registered = True
            while not self._stop.is_set():
                cf.CFRunLoopRunInMode(default, 0.5, 0)
            io.IODeregisterForSystemPower(C.byref(notifier))
            io.IOServiceClose(root["port"])
            io.IONotificationPortDestroy(port)
        except Exception as e:
            self.error = "%s: %s" % (type(e).__name__, e)


class PowerAssertion:
    """PreventUserIdleSystemSleep, held only while core.assertion_allowed() says so.
    UNTESTED ON A MAC. This kind of assertion does not stop a lid-close sleep, and the
    guard drops it on battery or with the lid shut in any case."""

    def __init__(self):
        C = ctypes
        self.io = io = C.CDLL(FW % ("IOKit", "IOKit"))
        self.cf = cf = C.CDLL(FW % ("CoreFoundation", "CoreFoundation"))
        cf.CFStringCreateWithCString.restype = C.c_void_p
        cf.CFStringCreateWithCString.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32]
        io.IOPMAssertionCreateWithName.restype = C.c_int
        io.IOPMAssertionCreateWithName.argtypes = [C.c_void_p, C.c_uint32, C.c_void_p, C.POINTER(C.c_uint32)]
        io.IOPMAssertionRelease.restype = C.c_int
        io.IOPMAssertionRelease.argtypes = [C.c_uint32]
        self.kind = cf.CFStringCreateWithCString(None, b"PreventUserIdleSystemSleep", 0x08000100)
        self.name = cf.CFStringCreateWithCString(None, b"swarm worker is serving", 0x08000100)
        self.id = None

    def set(self, want):
        if want and self.id is None:
            aid = ctypes.c_uint32(0)
            if self.io.IOPMAssertionCreateWithName(self.kind, 255, self.name, ctypes.byref(aid)) == 0:   # 255 = on
                self.id = aid.value
        elif not want and self.id is not None:
            self.io.IOPMAssertionRelease(self.id)
            self.id = None
        return self.id is not None


# --------------------------------------------------------------- live sampler

class LiveSampler:
    """One guard sample per call: the kit's Reader for power, lid, display, lock, idle and
    network; Extras for memory, swap, timers, thermal. Each source at its own pace."""

    def __init__(self, cfg, native=True, wifi="auto", run=sh, kit_reader=None, extras=None):
        self.cfg = cfg
        kit_ok, self.kit_probe = (signals_live.probe_in_child() if native else (set(), {"skipped": True}))
        ext_ok, self.ext_probe = (probe_in_child() if native else (set(), {"skipped": True}))
        if wifi == "off":
            kit_ok.discard("wifi_rssi")
        self.reader = kit_reader or signals_live.Reader(native_ok=kit_ok, wifi=wifi, run=run)
        self.extras = extras or Extras(native_ok=ext_ok, run=run)
        self.kit_ok, self.ext_ok = kit_ok, ext_ok
        self.every = {"memory": 1.0 if "memory" in ext_ok else 2.0, "swap": 5.0, "settings": 30.0,
                      "level": 1.0 if "mem_level" in ext_ok else 15.0,   # a command when the library call is unavailable
                      "thermal": 10.0, "low_power": 10.0}
        self.last = {}
        self.x = {}
        self.slice_bytes = 0
        self.paused_by_signal = False
        self.pause_file = os.path.expanduser(cfg.pause_file)
        self.quit_file = os.path.expanduser(cfg.quit_file)
        self._first = True
        self._ncpu = os.cpu_count() or 1

    def _due(self, name, now):
        if name not in self.last or now - self.last[name] >= self.every[name] - 1e-6:
            self.last[name] = now
            return True
        return False

    def refresh_all(self):
        self.last = {}
        self.reader.refresh_all()
        self._first = True

    def sample(self, wall, mono):
        st = self.reader.sample(mono)
        s = {k: st.get(k) for k in ("ac", "batt_pct", "lid_closed", "display_asleep", "ext_displays",
                                    "locked", "idle_s", "net_up", "net_gen", "wifi_rssi", "mem")}
        x, e = self.x, self.extras
        if self._due("memory", mono):
            x.update(e.memory())
            x["mem_total"] = e.mem_total()
        if self._due("level", mono):
            x["mem_level_pct"] = e.mem_level()
        if self._due("swap", mono):
            x["swap_used"] = e.swap_used()
        if self._due("settings", mono):
            ps = e.power_settings()
            lp = ps.pop("low_power")
            x.update(ps)
            if "low_power" not in self.ext_ok:
                x["low_power"] = lp
        if "low_power" in self.ext_ok and self._due("low_power", mono):
            x["low_power"] = e.low_power()
        if self._due("thermal", mono):
            x["thermal"] = e.thermal()
        s.update(x)
        s["t"] = wall
        if self._first:
            s["since_wake_s"] = e.since_wake(wall)
            self._first = False
        try:
            s["cpu_load"] = round(os.getloadavg()[0] / self._ncpu, 3)
        except OSError:
            s["cpu_load"] = None
        lt = time.localtime(wall)
        s["local_min"] = lt.tm_hour * 60 + lt.tm_min
        s["paused"] = self.paused_by_signal or os.path.exists(self.pause_file)
        s["quit"] = os.path.exists(self.quit_file)
        s["slice_bytes"] = self.slice_bytes
        return s


if __name__ == "__main__":
    if "--probe" in sys.argv:
        print(json.dumps(native_probe()))
    elif "--probe-sleep" in sys.argv:
        print(json.dumps(sleep_probe()))
