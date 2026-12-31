#!/usr/bin/env python3
"""Log the warning signs a Mac shows before it leaves. Meant to run for days.

Once a second it reads hardware and power state only:

  ac, batt_pct     on mains power or not, battery percent
  lid_closed       laptop lid closed
  display_asleep   built-in display asleep
  locked           screen locked
  idle_s           seconds since the last key press or pointer movement
  net_up, net_if   whether there is a default route, and through which interface
  net_gen          a counter that goes up each time the local address changes
  wifi_rssi        Wi-Fi signal strength in dBm (when it can be read)
  mem              memory pressure level: 1 normal, 2 warning, 4 critical

It writes one JSON line when something changes and a heartbeat line every 10
seconds. While the Mac sleeps or is off nothing is written, so a hole in the
heartbeats marks time away; on waking it also writes an explicit "gap" line.

It never records application names, window titles, calendar contents, network
names or addresses, or anything typed. It does not stop the Mac from sleeping.

    python3 signals_live.py                  start logging (Ctrl-C to stop)
    python3 signals_live.py --once           read everything once and print it
    python3 signals_live.py --no-native      only use command-line tools

How it reads: by default it calls macOS system libraries directly (through
Python's built-in ctypes), which costs almost nothing. Those calls are first
tried in a separate process, so if one of them misbehaves on some macOS version
the logger falls back to command-line tools (ioreg, pmset, sysctl) for that
reading instead of crashing. Uses only the Python standard library.
"""
import argparse
import ctypes
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time

from signals_common import sh

VERSION = 1
IDLE_MARKS = (5, 30, 60, 120, 300, 600, 1800)   # a line is written when idle time crosses one
RSSI_STEP = 5                                   # ... or when Wi-Fi signal moves to another 5 dB band
STATE_KEYS = ("ac", "batt_pct", "lid_closed", "display_asleep", "ext_displays", "locked", "idle_s",
              "net_up", "net_if", "net_gen", "wifi_rssi", "mem")


# ------------------------------------------------- parsers for command output

def parse_batt(text):
    """`pmset -g batt` -> {"ac": bool or None, "batt_pct": int or None}."""
    out = {"ac": None, "batt_pct": None}
    m = re.search(r"drawing from '([^']+)'", text)
    if m:
        out["ac"] = m.group(1).strip().lower().startswith("ac")
    m = re.search(r"InternalBattery[^\n]*?(\d{1,3})%", text)
    if m:
        out["batt_pct"] = int(m.group(1))
    return out


def parse_clamshell(text):
    """`ioreg -r -k AppleClamshellState -d 1` -> True if the lid is closed, None if no lid."""
    m = re.search(r'"AppleClamshellState"\s*=\s*(Yes|No)', text)
    return None if not m else m.group(1) == "Yes"


def parse_idle(text):
    """`ioreg -c IOHIDSystem -r -d 1` -> seconds since last input (HIDIdleTime is in nanoseconds)."""
    vals = [int(v) for v in re.findall(r'"HIDIdleTime"\s*=\s*(\d+)', text)]
    return None if not vals else min(vals) / 1e9


def parse_locked(text):
    """`ioreg -n Root -d1` -> True if the screen is locked, None if it cannot be told.

    The lock flag lives in the IOConsoleUsers list and is simply absent while
    unlocked, so "list present, flag absent" means unlocked.
    """
    m = re.search(r'"CGSSessionScreenIsLocked"\s*=\s*(Yes|No|true|false|1|0)\b', text)
    if m:
        return m.group(1) in ("Yes", "true", "1")
    if '"IOConsoleUsers"' in text:
        return False
    m = re.search(r'"IOConsoleLocked"\s*=\s*(Yes|No)', text)
    return None if not m else m.group(1) == "Yes"


def parse_display_wrangler(text):
    """`ioreg -r -d 1 -c IODisplayWrangler` (Intel Macs only) -> True if the display is asleep."""
    m = re.search(r'"CurrentPowerState"\s*=\s*(\d+)', text)
    return None if not m else int(m.group(1)) < 4


def parse_route(text):
    """`route -n get default` -> interface name such as en0, or None."""
    m = re.search(r"^\s*interface:\s*(\S+)", text, re.M)
    return m.group(1) if m else None


def parse_wifi_profiler(text):
    """`system_profiler SPAirPortDataType` -> (rssi_dbm, noise_dbm) of the current network.

    Only the two numbers are taken. The current network is listed before the
    neighbouring ones, so the first "-NN dBm / -NN dBm" is ours; network names
    in the same output are never read into the log.
    """
    cut = text.find("Other Local Wi-Fi Networks")
    if cut >= 0:
        text = text[:cut]
    if "Current Network Information" not in text and cut >= 0:
        return None, None                   # not connected: only neighbours listed
    m = re.search(r"(-\d{1,3}) dBm / (-\d{1,3}) dBm", text)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def parse_timeval(text):
    """`sysctl -n kern.sleeptime` -> epoch seconds from '{ sec = 1700000000, usec = 0 } ...'."""
    m = re.search(r"sec\s*=\s*(\d+),\s*usec\s*=\s*(\d+)", text)
    return None if not m else int(m.group(1)) + int(m.group(2)) / 1e6


def parse_port_names(text):
    """`networksetup -listallhardwareports` -> {"en0": "Wi-Fi", ...} (hardware port names)."""
    names, port = {}, None
    for line in text.splitlines():
        if line.startswith("Hardware Port:"):
            port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and port:
            names[line.split(":", 1)[1].strip()] = port
    return names


def idle_band(idle_s):
    return None if idle_s is None else sum(1 for m in IDLE_MARKS if idle_s >= m)


def rssi_band(rssi):
    return None if rssi is None else int(rssi // RSSI_STEP)


def change_key(state):
    """What must differ for a new line to be written (idle and signal are banded)."""
    return tuple((k, idle_band(state.get(k)) if k == "idle_s" else
                  rssi_band(state.get(k)) if k == "wifi_rssi" else state.get(k)) for k in STATE_KEYS)


# -------------------------------------------- direct library calls (no spawn)

class Native:
    """Reads through macOS system libraries. Every method returns None on failure."""

    FW = "/System/Library/Frameworks/%s.framework/%s"

    def __init__(self):
        C = ctypes
        self.cf = cf = C.CDLL(self.FW % ("CoreFoundation", "CoreFoundation"))
        self.iokit = io = C.CDLL(self.FW % ("IOKit", "IOKit"))
        self.cg = cg = C.CDLL(self.FW % ("CoreGraphics", "CoreGraphics"))
        self.libc = libc = C.CDLL("/usr/lib/libSystem.B.dylib")

        cf.CFStringCreateWithCString.restype = C.c_void_p
        cf.CFStringCreateWithCString.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32]
        cf.CFDictionaryGetValue.restype = C.c_void_p
        cf.CFDictionaryGetValue.argtypes = [C.c_void_p, C.c_void_p]
        cf.CFGetTypeID.restype = C.c_ulong
        cf.CFGetTypeID.argtypes = [C.c_void_p]
        cf.CFBooleanGetTypeID.restype = C.c_ulong
        cf.CFNumberGetTypeID.restype = C.c_ulong
        cf.CFBooleanGetValue.restype = C.c_ubyte
        cf.CFBooleanGetValue.argtypes = [C.c_void_p]
        cf.CFNumberGetValue.restype = C.c_ubyte
        cf.CFNumberGetValue.argtypes = [C.c_void_p, C.c_long, C.c_void_p]
        cf.CFRelease.restype = None
        cf.CFRelease.argtypes = [C.c_void_p]

        io.IOServiceMatching.restype = C.c_void_p
        io.IOServiceMatching.argtypes = [C.c_char_p]
        io.IOServiceGetMatchingService.restype = C.c_uint32
        io.IOServiceGetMatchingService.argtypes = [C.c_uint32, C.c_void_p]
        io.IORegistryEntryCreateCFProperty.restype = C.c_void_p
        io.IORegistryEntryCreateCFProperty.argtypes = [C.c_uint32, C.c_void_p, C.c_void_p, C.c_uint32]
        io.IOPSGetTimeRemainingEstimate.restype = C.c_double
        io.IOPSGetTimeRemainingEstimate.argtypes = []

        cg.CGEventSourceSecondsSinceLastEventType.restype = C.c_double
        cg.CGEventSourceSecondsSinceLastEventType.argtypes = [C.c_int32, C.c_uint32]
        cg.CGMainDisplayID.restype = C.c_uint32
        cg.CGMainDisplayID.argtypes = []
        cg.CGDisplayIsAsleep.restype = C.c_uint32
        cg.CGDisplayIsAsleep.argtypes = [C.c_uint32]
        cg.CGGetOnlineDisplayList.restype = C.c_int32
        cg.CGGetOnlineDisplayList.argtypes = [C.c_uint32, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
        cg.CGDisplayIsBuiltin.restype = C.c_uint32
        cg.CGDisplayIsBuiltin.argtypes = [C.c_uint32]
        cg.CGSessionCopyCurrentDictionary.restype = C.c_void_p
        cg.CGSessionCopyCurrentDictionary.argtypes = []

        libc.sysctlbyname.restype = C.c_int
        libc.sysctlbyname.argtypes = [C.c_char_p, C.c_void_p, C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]

        utf8 = 0x08000100                   # kCFStringEncodingUTF8
        self.k_clamshell = cf.CFStringCreateWithCString(None, b"AppleClamshellState", utf8)
        self.k_locked = cf.CFStringCreateWithCString(None, b"CGSSessionScreenIsLocked", utf8)
        # 0 is the default main port; the matching dictionary is consumed by the call.
        self.root_domain = io.IOServiceGetMatchingService(0, io.IOServiceMatching(b"IOPMrootDomain"))

    def _truth(self, ref):
        """CFBoolean or CFNumber -> bool."""
        tid = self.cf.CFGetTypeID(ref)
        if tid == self.cf.CFBooleanGetTypeID():
            return bool(self.cf.CFBooleanGetValue(ref))
        if tid == self.cf.CFNumberGetTypeID():
            n = ctypes.c_int64(0)
            self.cf.CFNumberGetValue(ref, 4, ctypes.byref(n))     # 4 = 64-bit integer
            return bool(n.value)
        return None

    def lid_closed(self):
        if not self.root_domain:
            return None
        ref = self.iokit.IORegistryEntryCreateCFProperty(self.root_domain, self.k_clamshell, None, 0)
        if not ref:
            return None                     # desktop Macs have no such property
        try:
            return self._truth(ref)
        finally:
            self.cf.CFRelease(ref)

    def locked(self):
        d = self.cg.CGSessionCopyCurrentDictionary()
        if not d:
            return None                     # no graphical session (for example over ssh)
        try:
            ref = self.cf.CFDictionaryGetValue(d, self.k_locked)
            return False if not ref else self._truth(ref)
        finally:
            self.cf.CFRelease(d)

    def idle_s(self):
        # state 1 = hardware input; 0xFFFFFFFF = any kind of input event
        v = self.cg.CGEventSourceSecondsSinceLastEventType(1, 0xFFFFFFFF)
        return v if 0 <= v < 1e8 else None

    def display_asleep(self):
        return bool(self.cg.CGDisplayIsAsleep(self.cg.CGMainDisplayID()))

    def ext_displays(self):
        """How many external monitors are attached (a count only, no names)."""
        ids, n = (ctypes.c_uint32 * 16)(), ctypes.c_uint32(0)
        if self.cg.CGGetOnlineDisplayList(16, ids, ctypes.byref(n)) != 0:
            return None
        return sum(1 for i in range(n.value) if not self.cg.CGDisplayIsBuiltin(ids[i]))

    def ac(self):
        # -2 means "unlimited" (on mains); -1 or a number of seconds means on battery
        return self.iokit.IOPSGetTimeRemainingEstimate() == -2.0

    def mem(self):
        v, n = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if self.libc.sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(v), ctypes.byref(n), None, 0):
            return None
        return v.value


class NativeWifi:
    """Wi-Fi signal through the CoreWLAN library. Only the signal number is read."""

    def __init__(self):
        C = ctypes
        self.objc = objc = C.CDLL("/usr/lib/libobjc.A.dylib")
        C.CDLL(Native.FW % ("Foundation", "Foundation"))
        C.CDLL(Native.FW % ("CoreWLAN", "CoreWLAN"))
        objc.objc_getClass.restype = C.c_void_p
        objc.objc_getClass.argtypes = [C.c_char_p]
        objc.sel_registerName.restype = C.c_void_p
        objc.sel_registerName.argtypes = [C.c_char_p]
        self.send_id = C.CFUNCTYPE(C.c_void_p, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
        self.send_long = C.CFUNCTYPE(C.c_long, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
        self.send_void = C.CFUNCTYPE(None, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
        self.pool_cls = objc.objc_getClass(b"NSAutoreleasePool")
        self.client_cls = objc.objc_getClass(b"CWWiFiClient")
        if not self.pool_cls or not self.client_cls:
            raise OSError("CoreWLAN classes not found")
        self.sel = {n: objc.sel_registerName(n.encode()) for n in
                    ("alloc", "init", "drain", "sharedWiFiClient", "interface", "rssiValue")}

    def rssi(self):
        s = self.sel
        pool = self.send_id(self.send_id(self.pool_cls, s["alloc"]), s["init"])
        try:
            client = self.send_id(self.client_cls, s["sharedWiFiClient"])
            iface = self.send_id(client, s["interface"]) if client else None
            v = self.send_long(iface, s["rssiValue"]) if iface else 0
        finally:
            self.send_void(pool, s["drain"])
        return int(v) if -120 <= v < 0 else None      # 0 means not connected


def native_probe():
    """Try every direct call once. Run in a child process so a crash is harmless."""
    out = {}
    try:
        n = Native()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    for name in ("lid_closed", "locked", "idle_s", "display_asleep", "ext_displays", "ac", "mem"):
        try:
            out[name] = {"ok": True, "value": getattr(n, name)()}
        except Exception as e:
            out[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        out["wifi_rssi"] = {"ok": True, "value": NativeWifi().rssi()}
    except Exception as e:
        out["wifi_rssi"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return out


def probe_in_child(timeout=20):
    """Returns the set of readings that are safe to take directly, plus the raw probe."""
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--probe"],
                           capture_output=True, text=True, timeout=timeout)
        probe = json.loads(r.stdout) if r.returncode == 0 else {"error": f"probe exited with {r.returncode}"}
    except Exception as e:
        probe = {"error": f"{type(e).__name__}: {e}"}
    ok = {k for k, v in probe.items() if isinstance(v, dict) and v.get("ok")}
    # A reading that came back empty is not trusted to be right later either,
    # except the lid (a desktop has none) and Wi-Fi (may simply be off).
    ok = {k for k in ok if probe[k].get("value") is not None or k in ("lid_closed", "wifi_rssi")}
    return ok, probe


# ------------------------------------------------------------------- readers

def default_route_addr():
    """Local address the Mac would use to reach the internet, or None if no route.

    Connecting a UDP socket sends nothing; it only asks the system which
    address it would use. The address is compared, never stored.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))         # a reserved documentation address
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


class Reader:
    """Collects one state snapshot per call, running each source at its own pace.

    `every` gives the seconds between readings for each source. With direct
    library calls the per-second sources cost microseconds; without them each
    one is a short-lived command, so the slower pace below applies.
    """

    def __init__(self, native_ok=(), wifi="auto", interval=1.0, run=sh):
        self.run = run
        self.native = None
        self.native_wifi = None
        self.native_ok = set(native_ok)
        if self.native_ok - {"wifi_rssi"}:
            self.native = Native()
        if "wifi_rssi" in self.native_ok and wifi in ("auto", "native"):
            try:
                self.native_wifi = NativeWifi()
            except Exception:
                self.native_wifi = None
        self.wifi_mode = "off" if wifi == "off" else ("native" if self.native_wifi else
                                                      ("profiler" if wifi in ("auto", "profiler") else "off"))
        self.state = {k: None for k in STATE_KEYS}
        self.state["net_gen"] = 0
        self.last = {}
        self.addr = "unset"
        self.display_cmd_ok = True
        fast = max(1.0, interval)
        self.every = {
            "ac": fast,
            "lid_closed": fast,
            "locked": fast if "locked" in self.native_ok else max(2.0, fast),
            "idle_s": fast if "idle_s" in self.native_ok else max(2.0, fast),
            "display_asleep": fast if "display_asleep" in self.native_ok else max(2.0, fast),
            "ext_displays": fast,
            "batt_pct": 60.0 if "ac" in self.native_ok else fast,
            "mem": fast if "mem" in self.native_ok else 10.0,
            "net": fast,
            "wifi_rssi": 5.0 if self.wifi_mode == "native" else 120.0,
        }
        self.spawns = 0

    def _cmd(self, argv, timeout=5):
        self.spawns += 1
        return self.run(argv, timeout)

    def _due(self, name, now):
        if name not in self.last or now - self.last[name] >= self.every[name] - 1e-6:
            self.last[name] = now
            return True
        return False

    def refresh_all(self):
        """After a wake, forget the schedule so everything is read again."""
        self.last = {}

    def _native(self, name):
        if self.native is not None and name in self.native_ok:
            try:
                return True, getattr(self.native, name)()
            except Exception:
                self.native_ok.discard(name)
        return False, None

    def _batt(self):
        b = parse_batt(self._cmd(["pmset", "-g", "batt"]))
        self.state["batt_pct"] = b["batt_pct"]
        return b

    def sample(self, now):
        st = self.state
        if self._due("ac", now):
            got, v = self._native("ac")
            if got:
                if v != st["ac"]:
                    self.last.pop("batt_pct", None)       # re-read the percentage on a power change
                st["ac"] = v
            else:
                st["ac"] = self._batt()["ac"]
                self.last["batt_pct"] = now
        if self._due("batt_pct", now):
            b = self._batt()
            if "ac" not in self.native_ok:
                st["ac"] = b["ac"]
        if self._due("lid_closed", now):
            got, v = self._native("lid_closed")
            st["lid_closed"] = v if got else parse_clamshell(
                self._cmd(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "1"]))
        if self._due("locked", now):
            got, v = self._native("locked")
            st["locked"] = v if got else parse_locked(self._cmd(["ioreg", "-n", "Root", "-d1", "-w0"]))
        if self._due("idle_s", now):
            got, v = self._native("idle_s")
            if not got:
                v = parse_idle(self._cmd(["ioreg", "-r", "-d", "1", "-c", "IOHIDSystem", "-w0"]))
            st["idle_s"] = None if v is None else round(v, 1)
        if self._due("display_asleep", now):
            got, v = self._native("display_asleep")
            if got:
                st["display_asleep"] = v
            elif self.display_cmd_ok:
                v = parse_display_wrangler(self._cmd(["ioreg", "-r", "-d", "1", "-c", "IODisplayWrangler", "-w0"]))
                st["display_asleep"] = v
                self.display_cmd_ok = v is not None       # Apple Silicon has no such entry: stop asking
        if self._due("ext_displays", now):
            got, v = self._native("ext_displays")     # no command fallback: stays None without the library
            st["ext_displays"] = v if got else None
        if self._due("mem", now):
            got, v = self._native("mem")
            if not got:
                txt = self._cmd(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip()
                v = int(txt) if txt.isdigit() else None
            st["mem"] = v
        if self._due("net", now):
            addr = default_route_addr()
            if addr != self.addr:
                if self.addr != "unset":
                    st["net_gen"] += 1
                self.addr = addr
                st["net_up"] = addr is not None
                st["net_if"] = parse_route(self._cmd(["route", "-n", "get", "default"])) if addr else None
                self.last.pop("wifi_rssi", None)
        if self.wifi_mode != "off" and self._due("wifi_rssi", now):
            if self.wifi_mode == "native":
                try:
                    st["wifi_rssi"] = self.native_wifi.rssi()
                except Exception:
                    self.wifi_mode, self.every["wifi_rssi"] = "profiler", 120.0
            if self.wifi_mode == "profiler":
                rssi, _ = parse_wifi_profiler(self._cmd(["system_profiler", "SPAirPortDataType"], timeout=30))
                st["wifi_rssi"] = rssi
        return dict(st)


class Clock:
    wall = staticmethod(time.time)
    mono = staticmethod(time.monotonic)     # on macOS this clock stops while the Mac sleeps
    sleep = staticmethod(time.sleep)


def wake_details(run=sh):
    """Exact sleep and wake times from the kernel, when it offers them."""
    out = {}
    for key in ("sleeptime", "waketime"):
        v = parse_timeval(run(["sysctl", "-n", "kern." + key], 5))
        if v:
            out["kern_" + key] = v
    return out


def log_loop(reader, emit, clock, should_stop, interval=1.0, heartbeat=10.0, gap_after=None, on_gap=None):
    """The sampling loop. Separated from I/O so it can be tested with a fake clock.

    Emits dicts: {"type": "change" | "hb" | "gap", "t": ..., ...}.
    """
    gap_after = gap_after if gap_after is not None else max(5.0, 3 * interval)
    last_wall = last_mono = last_hb = None
    last_key = None
    next_tick = clock.mono()
    ticks = 0
    while not should_stop():
        wall, mono = clock.wall(), clock.mono()
        woke = False
        if last_wall is not None and wall - last_wall > gap_after:
            wall_gap, mono_gap = wall - last_wall, mono - last_mono
            # The steady clock stands still during sleep. If it also jumped,
            # the Mac was awake and this program was held up instead.
            kind = "sleep" if mono_gap < gap_after else "stall"
            line = {"type": "gap", "kind": kind, "last_t": round(last_wall, 2), "t": round(wall, 2),
                    "gap_s": round(wall_gap, 2), "steady_s": round(mono_gap, 2)}
            if on_gap:
                line.update(on_gap(kind) or {})
            # Second opinion, in case the steady clock does not stand still on
            # some macOS version: the kernel's own record of the last wake.
            woke_at = line.get("kern_waketime")
            if kind == "stall" and woke_at is not None and last_wall < woke_at <= wall + 1:
                line["kind"] = "sleep"
                line["kind_from"] = "kern.waketime"
            emit(line)
            reader.refresh_all()
            woke = True
        state = reader.sample(mono)
        key = change_key(state)
        if last_key is None or woke or key != last_key:
            why = (["start"] if last_key is None else ["wake"] if woke else
                   [k for (k, a), (_, b) in zip(key, last_key) if a != b])
            emit({"type": "change", "t": round(wall, 2), "why": why, "s": state})
            last_hb = mono
        elif mono - last_hb >= heartbeat - 1e-6:
            emit({"type": "hb", "t": round(wall, 2), "s": state})
            last_hb = mono
        last_key, last_wall, last_mono = key, wall, mono
        ticks += 1
        next_tick += interval
        delay = next_tick - clock.mono()
        if delay < -interval:               # fell behind (after a stall): do not try to catch up
            next_tick = clock.mono() + interval
            delay = interval
        if delay > 0:
            clock.sleep(delay)
    return ticks


# ---------------------------------------------------------------------- main

def boot_time():
    return parse_timeval(sh(["sysctl", "-n", "kern.boottime"]))


def default_path(out, label):
    label = re.sub(r"[^A-Za-z0-9]+", "-", label or "mac").strip("-") or "mac"
    return os.path.join(os.path.expanduser(out), f"signals-live-{label}.jsonl")


def command_snapshot(wifi="profiler"):
    """One reading of everything through command-line tools only (for cross-checking)."""
    r = Reader(native_ok=(), wifi=wifi)
    return r.sample(0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between readings (default 1)")
    ap.add_argument("--heartbeat", type=float, default=10.0, help="seconds between heartbeat lines (default 10)")
    ap.add_argument("--label", default="", help="name for this Mac, e.g. laptop-3 (the host name is not recorded)")
    ap.add_argument("--out", default="~/gumi-results")
    ap.add_argument("--file", default="", help="log file to append to (default: one file per label)")
    ap.add_argument("--wifi", choices=["auto", "native", "profiler", "off"], default="auto",
                    help="how to read Wi-Fi signal: library call, system_profiler every 2 minutes, or not at all")
    ap.add_argument("--no-native", action="store_true", help="use only command-line tools (slower, more CPU)")
    ap.add_argument("--once", action="store_true", help="read everything once, print it and exit")
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.probe:
        print(json.dumps(native_probe()))
        return
    if platform.system() != "Darwin":
        sys.exit("This logger reads macOS hardware state and only runs on a Mac.")

    native_ok, probe = (set(), {"skipped": True}) if args.no_native else probe_in_child()
    if args.wifi == "off":
        native_ok.discard("wifi_rssi")
    reader = Reader(native_ok=native_ok, wifi=args.wifi, interval=args.interval)
    ports = parse_port_names(sh(["networksetup", "-listallhardwareports"]))

    if args.once:
        first = reader.sample(0.0)
        print("Read directly from system libraries:", ", ".join(sorted(native_ok)) or "nothing")
        print("Now:", json.dumps(first, indent=1))
        print("Same readings through command-line tools only (should agree):")
        print(json.dumps(command_snapshot("off" if args.wifi == "off" else "profiler"), indent=1))
        if probe.get("error") or any(isinstance(v, dict) and not v.get("ok") for v in probe.values()):
            print("Library probe details:", json.dumps(probe))
        return

    path = os.path.expanduser(args.file) if args.file else default_path(args.out, args.label)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "a", buffering=1)
    stopping = {"sig": None}

    def stop(signum, _frame):
        stopping["sig"] = signal.Signals(signum).name

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, stop)

    lines = {"n": 0}

    def emit(obj):
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")
        lines["n"] += 1

    t0 = os.times()
    mono0 = time.monotonic()
    emit({"type": "start", "t": round(time.time(), 2), "version": VERSION, "label": args.label,
          "interval": args.interval, "heartbeat": args.heartbeat, "boot_t": boot_time(),
          "macos": platform.mac_ver()[0], "machine": platform.machine(),
          "model": sh(["sysctl", "-n", "hw.model"]).strip(),
          "utc_offset_s": -time.timezone if not time.localtime().tm_isdst else -time.altzone,
          "native": sorted(native_ok), "wifi_mode": reader.wifi_mode, "ports": ports,
          "probe": probe, "command_check": command_snapshot("off" if args.wifi == "off" else "profiler")})
    print(f"Logging to {path}")
    print("Read directly from system libraries: " + (", ".join(sorted(native_ok)) or "nothing (using command-line tools)"))
    print(f"Wi-Fi signal: {reader.wifi_mode}.  Press Ctrl-C to stop. This does not keep the Mac awake.")

    def on_gap(_kind):
        return wake_details()

    ticks = log_loop(reader, emit, Clock, lambda: stopping["sig"] is not None,
                     args.interval, args.heartbeat, on_gap=on_gap)
    t1 = os.times()
    cpu = (t1.user - t0.user) + (t1.system - t0.system) + \
          (t1.children_user - t0.children_user) + (t1.children_system - t0.children_system)
    awake = max(1e-9, time.monotonic() - mono0)
    emit({"type": "stop", "t": round(time.time(), 2), "signal": stopping["sig"], "ticks": ticks,
          "cpu_s": round(cpu, 3), "awake_s": round(awake, 1), "commands_run": reader.spawns})
    f.close()
    print(f"\nStopped. {ticks} readings, {lines['n']} lines written, {reader.spawns} commands run.")
    print(f"Processor time used, including commands: {cpu:.1f} s over {awake:.0f} s awake "
          f"= {100 * cpu / awake:.2f}% of one core.")
    print(f"Next: scripts/dev signals-report {path}")


if __name__ == "__main__":
    main()
