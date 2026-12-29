#!/usr/bin/env python3
"""Checks for signals_history.py, signals_live.py and signals_analyze.py.

    python3 test_signals.py

Runs anywhere (no Mac needed). The sample command output below was put
together from Apple's manual pages and from output people have posted in
public forums (see SIGNALS_NOTES.md); it was not captured by us on a Mac, so
passing here shows the logic is right for these formats, not that real Macs
print exactly these formats.
"""
import json
import sys
import traceback

import signals_analyze as sa
import signals_history as sh_
import signals_live as sl

T = "\t"

# Lines 1-2 and the "DarkWake to FullWake" and "since boot" lines follow real
# posted output; the rest follow the same layout with our own times and causes.
PMSET_LOG = f"""Time stamp                Domain              {T}Message                                                                    {T}Duration  {T}Delay
==========                ======              {T}=======                                                                    {T}========  {T}=====
UUID: 0F2D9B5E-1111-2222-3333-444455556666
2025-11-17 00:26:38 +0100 DarkWake            {T}DarkWake from Deep Idle [CDN] : due to EC.RTC/Maintenance Using AC (Charge:100%) 45 secs
2025-11-17 00:27:23 +0100 Sleep               {T}Entering Sleep state due to 'Maintenance Sleep':TCPKeepAlive=disabled Using AC (Charge:100%) 30639 secs
2025-11-17 08:58:02 +0100 Wake                {T}Wake from Deep Idle [CDNVA] : due to SMC.OutboxNotEmpty smc.70070000 lid/HID Activity Using BATT (Charge:82%) 2536 secs
Sleep/Wakes since boot at 2025-11-10 08:01:13 +0100 :41   Dark Wake Count in this sleep cycle:6
2025-11-17 08:58:05 +0100 Assertions          {T}PID 412(zoom.us) Created PreventUserIdleDisplaySleep "Zoom Video Call" 00:00:00  id:0x0x900008a3f [System: PrevIdle PrevDisp DeclUser kDisp]
2025-11-17 08:58:06 +0100 Kernel Client Acks  {T}Delays to Wake notifications: [RTBuddy(ANS2) driver is slow(msg: SetState to 2)(68 ms)]
2025-11-17 09:40:18 +0100 Sleep               {T}Entering Sleep state due to 'Clamshell Sleep':TCPKeepAlive=active Using Batt (Charge:76%) 1325 secs
2025-11-17 09:40:19 +0100 Wake Requests       {T}[process=mDNSResponder request=Maintenance deltaSecs=6474 wakeAt=2025-11-17 11:28:13 info="DHCP lease renewal"] [*process=dasd request=SleepService deltaSecs=979 wakeAt=2025-11-17 09:56:38 info="com.apple.dasd:501:example"]
[*process=dasd request=SleepService info="com.apple.dasd:0:com.apple.bluetooth.CBMetrics"]
2025-11-17 10:02:23 +0100 DarkWake            {T}DarkWake from Deep Idle [CDNP] : due to smc.70070000 wifibt SMC.OutboxNotEmpty/ Using BATT (Charge:76%) 7 secs
2025-11-17 10:02:30 +0100 Sleep               {T}Entering Sleep state due to 'Maintenance Sleep':TCPKeepAlive=active Using Batt (Charge:76%) 750 secs
2025-11-17 10:15:00 +0100 Wake                {T}Wake from Deep Idle [CDNVA] : due to SMC.OutboxNotEmpty smc.70070000 lid/UserActivity Assertion Using AC (Charge:77%) 3300 secs
2025-11-17 11:00:00 +0100 Notification        {T}Display is turned off                                                      {T}
2025-11-17 11:10:00 +0100 Sleep               {T}Entering Sleep state due to 'Idle Sleep':TCPKeepAlive=active Using AC (Charge:90%) 1200 secs
2025-11-17 11:30:00 +0100 DarkWake            {T}DarkWake from Deep Idle [CDNPB] : due to NUB.SPMISw3IRQ nub-spmi0.0x02 rtc/SleepService Using AC (Charge:100%) 5 secs
2025-11-17 11:30:05 +0100 Wake                {T}DarkWake to FullWake from Deep Idle [CDNVAPB] : due to Notification Using AC (Charge:100%) 1795 secs
2025-11-17 11:30:06 +0100 Notification        {T}Display is turned on                                                       {T}
2025-11-17 12:00:00 +0100 Sleep               {T}Entering Sleep state due to 'Software Sleep pid=123':TCPKeepAlive=active Using AC (Charge:100%) 3600 secs
2025-11-17 13:00:00 +0100 Wake                {T}Wake from Deep Idle [CDNVA] : due to SMC.OutboxNotEmpty smc.70070000 lid/HID Activity Using BATT (Charge:9%) 1800 secs
2025-11-17 13:30:00 +0100 Sleep               {T}Entering Sleep state due to 'Low Power Sleep':TCPKeepAlive=active Using Batt (Charge:2%) 1800 secs
2025-11-17 14:00:00 +0100 Wake                {T}Wake from Deep Idle [CDNVA] : due to SMC.OutboxNotEmpty smc.70070000 lid/HID Activity Using AC (Charge:5%)
2025-11-17 14:30:00 +0100 Assertions          {T}PID 88(powerd) Created InternalPreventSleep "PM configd - Wait for Device enumeration" 00:00:00  id:0x0xd00009032 [System: PrevIdle]
2025-11-17 15:10:00 +0100 Sleep               {T}Entering Sleep state due to 'Clamshell Sleep':TCPKeepAlive=active Using Batt (Charge:60%) 600 secs
2025-11-17 15:20:00 +0100 Wake                {T}Wake from Deep Idle [CDNVA] : due to SMC.OutboxNotEmpty smc.70070000 lid/HID Activity Using AC (Charge:60%) 2400 secs
Sleep/Wakes since boot at 2025-11-17 15:00:00 +0100 :1   Dark Wake Count in this sleep cycle:0
2025-11-17 16:00:00 +0100 Sleep               {T}Entering DarkWake state due to 'Clamshell Sleep':TCPKeepAlive=active Using AC (Charge:100%) 17 secs
2025-11-17 16:00:17 +0100 Sleep               {T}Entering Sleep state due to 'Maintenance Sleep':TCPKeepAlive=active Using AC (Charge:100%) 1783 secs
2025-11-17 16:30:00 +0100 Wake                {T}Wake from Deep Idle [CDNVA] : due to SMC.OutboxNotEmpty smc.70070000 lid/HID Activity Using AC (Charge:100%)
2025-11-17 16:45:00 +0100 Assertions          {T}PID 412(zoom.us) Released PreventUserIdleDisplaySleep "Zoom Video Call" 00:10:00  id:0x0x900008a3f [System: PrevIdle]
2025-11-17 17:00:00 +0100 Wake                {T}Wake from Deep Idle [CDNVA] : due to SMC.OutboxNotEmpty smc.70070000 lid/HID Activity Using AC (Charge:100%)
2025-11-17 17:30:00 +0100 Assertions          {T}Summary- [System: PrevIdle] Using AC(Charge: 100)

Total Sleep/Wakes since boot at 2025-11-17 15:00:00 +0100 :2
"""

BATT_ON_BATTERY = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=23855203)\t87%; discharging; 4:31 remaining present: true\n"
BATT_CHARGED = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=23855203)\t100%; charged; 0:00 remaining present: true\n"
BATT_NOT_CHARGING = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=23855203)\t64%; AC attached; not charging present: true\n"
BATT_OLD_STYLE = "Now drawing from 'AC Power'\n -InternalBattery-0\t92%; charging; 0:12 remaining\n"
BATT_DESKTOP = "Now drawing from 'AC Power'\n"

IOREG_CLAMSHELL = """+-o IOPMrootDomain  <class IOPMrootDomain, id 0x100000115, registered, matched, active, busy 0 (0 ms), retain 104>
    {
      "IOPMSystemSleepType" = 2
      "AppleClamshellState" = %s
      "AppleClamshellCausesSleep" = Yes
      "IOPMUserIsActive" = Yes
    }
"""

IOREG_ROOT = """+-o Root  <class IORegistryEntry, id 0x100000100, retain 31>
    {
      "IOKitBuildVersion" = "Darwin Kernel Version 24.1.0"
      "OS Build Version" = "24B83"
      "IOConsoleLocked" = %s
      "IOConsoleUsers" = ({"kCGSSessionOnConsoleKey"=Yes,"kSCSecuritySessionID"=100024,"kCGSSessionUserNameKey"="someone",%s"kCGSessionLoginDoneKey"=Yes,"kCGSSessionUserIDKey"=501})
      "IOConsoleSecurityInterest" = "IOCommand is not serializable"
    }
"""
ROOT_LOCKED = IOREG_ROOT % ("Yes", '"CGSSessionScreenIsLocked"=Yes,"CGSSessionScreenLockedTime"=1731831234,')
ROOT_UNLOCKED = IOREG_ROOT % ("No", "")

IOREG_HID = """+-o IOHIDSystem  <class IOHIDSystem, id 0x100000a5f, registered, matched, active, busy 0 (0 ms), retain 24>
    {
      "IOClass" = "IOHIDSystem"
      "HIDIdleTime" = 4587383541
      "HIDParameters" = {"HIDIdleTime"=4587383541,"HIDClickTime"=500000000}
    }
"""

IOREG_WRANGLER = """+-o IODisplayWrangler  <class IODisplayWrangler, id 0x100000330, registered, matched, active, busy 0 (0 ms), retain 14>
    {
      "IOPowerManagement" = {"DevicePowerState"=%d,"CapabilityFlags"=32832,"CurrentPowerState"=%d,"MaxPowerState"=4}
    }
"""

ROUTE = """   route to: default
destination: default
       mask: default
    gateway: 192.168.1.1
  interface: en0
      flags: <UP,GATEWAY,DONE,STATIC,PRCLONING,GLOBAL>
"""

WIFI = """Wi-Fi:

      Software Versions:
          CoreWLAN: 16.0 (1657)
      Interfaces:
        en0:
          Card Type: Wi-Fi  (0x14E4, 0x4387)
          Status: Connected
          Current Network Information:
            SecretOfficeName:
              PHY Mode: 802.11ax
              Channel: 36 (5GHz, 80MHz)
              Network Type: Infrastructure
              Signal / Noise: -52 dBm / -93 dBm
              Transmit Rate: 1200
          Other Local Wi-Fi Networks:
            NeighbourName:
              PHY Mode: 802.11n
              Signal / Noise: -80 dBm / -95 dBm
"""
WIFI_OFF = """Wi-Fi:

      Interfaces:
        en0:
          Status: Not Connected
          Other Local Wi-Fi Networks:
            NeighbourName:
              Signal / Noise: -80 dBm / -95 dBm
"""

PORTS = """
Hardware Port: Wi-Fi
Device: en0
Ethernet Address: aa:bb:cc:dd:ee:ff

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: 11:22:33:44:55:66
"""


def near(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol


# ------------------------------------------------------------ history tests

def parsed():
    events, meta = sh_.parse_pmset_log(PMSET_LOG.splitlines())
    intervals, departures, anomalies = sh_.build_intervals(events, meta["last_t"])
    return events, meta, intervals, departures, anomalies


def test_history_line_parsing():
    events, meta, *_ = parsed()
    kinds = [e["kind"] for e in events]
    assert kinds.count("wake") == 8, kinds
    assert kinds.count("darkwake") == 3, kinds
    assert kinds.count("sleep") == 9, kinds
    assert kinds.count("boot") == 1, kinds              # the 08:01 boot a week earlier is before the log starts
    assert kinds.count("display_off") == 1 and kinds.count("display_on") == 1
    first = events[0]
    assert first["kind"] == "darkwake" and first["power"] == "ac" and first["charge"] == 100 and first["secs"] == 45
    # 2025-11-17 00:26:38 +0100 is 2025-11-16 23:26:38 UTC
    assert near(first["t"], 1763335598.0), first["t"]
    assert first["off"] == 3600
    assert meta["by_domain"]["Assertions"] == 4 and meta["by_domain"]["Wake Requests"] == 1
    assert meta["unparsed"] == 4, meta["unparsed"]      # two header lines, the UUID line, one wrapped line


def test_history_never_stores_application_names():
    events, meta, intervals, departures, _ = parsed()
    blob = json.dumps([events, meta, intervals, departures])
    for word in ("zoom", "Zoom", "mDNSResponder", "dasd", "DHCP"):
        assert word not in blob, word
    assert "pid=" not in blob


def test_history_departures_and_causes():
    _, _, _, deps, _ = parsed()
    got = [(sh_.local(d["t"], d["off"]).strftime("%H:%M:%S"), d["cause"], d["power"]) for d in deps]
    assert got == [
        ("09:40:18", "lid closed", "battery"),
        ("11:10:00", "idle", "ac"),
        ("12:00:00", "user-initiated", "ac"),
        ("13:30:00", "low battery", "battery"),
        ("14:30:00", "shutdown or restart", None),      # last line seen before the 15:00 boot
        ("15:10:00", "lid closed", "battery"),
        ("16:00:00", "lid closed", "ac"),               # lid closed on AC: drops to dark wake, still a departure
    ], got
    assert deps[0]["awake_s"] == 2536 and deps[0]["charge"] == 76
    assert deps[0]["away_s"] == 2082                    # back at 10:15:00, the 10:02 dark wake does not count
    assert deps[1]["display_off_lead_s"] == 600
    assert deps[2]["display_off_lead_s"] is None        # display came back on at 11:30:06
    assert deps[4]["approx"] is True
    assert deps[5]["awake_s"] == 600                    # up since the 15:00 boot


def test_history_intervals_and_missing_data():
    _, _, intervals, _, anomalies = parsed()
    spans = [(sh_.local(i["start"], i["off"]).strftime("%H:%M:%S"), int(i["dur_s"]), i["ended"]) for i in intervals]
    assert spans == [
        ("08:58:02", 2536, True), ("10:15:00", 3300, True), ("11:30:05", 1795, True),
        ("13:00:00", 1800, True), ("14:00:00", 1800, True), ("15:00:00", 600, True),
        ("15:20:00", 2400, True),
        ("16:30:00", 900, False),                       # a sleep is missing: cut at the last line seen, not a departure
        ("17:00:00", 1800, False),                      # still awake when the log ends
    ], spans
    assert len(anomalies) == 1


def test_history_summary():
    _, meta, intervals, deps, _ = parsed()
    s = sh_.summarize(intervals, deps, meta, (8, 19), 900)
    assert s["departures"] == 7
    assert s["by_cause"] == {"lid closed": 3, "idle": 1, "user-initiated": 1, "low battery": 1,
                             "shutdown or restart": 1, "other": 0}
    assert s["by_power"] == {"ac": 3, "battery": 3, "unknown": 1}
    assert s["working_days_with_activity"] == 1 and near(s["departures_per_working_day"], 7.0)
    assert s["awake_intervals_complete"] == 7 and near(s["awake_s"]["median"], 1800.0)
    assert s["by_hour"][9] == 1 and s["by_hour"][15] == 1 and sum(s["by_hour"]) == 7
    row0 = s["survival"][0]
    # of 9 intervals, the 600 s one ended early, the other 8 passed 15 minutes
    assert row0["intervals"] == 9 and near(row0["share_lasting_longer"], 8 / 9)


def test_history_tolerates_pasted_and_odd_lines():
    lines = [
        "2025-06-28 21:57:29 Sleep Entering Sleep state due to 'Maintenance Sleep':TCPKeepAlive=active Using Batt (Charge:76%) 3 secs",
        "2025-06-28 22:10:00 -0700 Wake   Wake from Normal Sleep [CDNVA] due to EC.LidOpen/Lid Open: Using AC (Charge:67%) 994 secs",
        "2025-06-28 22:26:34 -0700 Sleep  Entering Sleep state due to 'Clamshell Sleep':TCPKeepAlive=disabled Using Batt (Charge:61%) 483 secs",
        "garbage line with no time stamp",
        "2025-99-99 99:99:99 +0000 Sleep \tEntering Sleep state due to 'Idle Sleep'",
        "",
    ]
    events, meta = sh_.parse_pmset_log(lines, default_offset_s=-7 * 3600)
    assert [e["kind"] for e in events] == ["sleep", "wake", "sleep"]
    assert events[1]["wake"] == "lid opened" and events[1]["power"] == "ac"
    intervals, deps, _ = sh_.build_intervals(events)
    assert len(deps) == 1 and deps[0]["cause"] == "lid closed" and deps[0]["awake_s"] == 994
    assert meta["unparsed"] == 2
    assert sh_.parse_pmset_log([])[0] == []
    assert sh_.parse_stats("Sleep Count:12\nDark Wake Count:30\nUser Wake Count:11\n") == {
        "Sleep Count": 12, "Dark Wake Count": 30, "User Wake Count": 11}


def test_history_overlapping_dumps_are_merged():
    lines = PMSET_LOG.splitlines()
    events_once, _ = sh_.parse_pmset_log(lines)
    events_twice, _ = sh_.parse_pmset_log(lines[10:] + lines)       # second dump overlaps the first, out of order
    assert len(events_once) == len(events_twice)


# --------------------------------------------------------------- live tests

def test_live_parsers():
    assert sl.parse_batt(BATT_ON_BATTERY) == {"ac": False, "batt_pct": 87}
    assert sl.parse_batt(BATT_CHARGED) == {"ac": True, "batt_pct": 100}
    assert sl.parse_batt(BATT_NOT_CHARGING) == {"ac": True, "batt_pct": 64}
    assert sl.parse_batt(BATT_OLD_STYLE) == {"ac": True, "batt_pct": 92}
    assert sl.parse_batt(BATT_DESKTOP) == {"ac": True, "batt_pct": None}
    assert sl.parse_batt("") == {"ac": None, "batt_pct": None}
    assert sl.parse_clamshell(IOREG_CLAMSHELL % "No") is False
    assert sl.parse_clamshell(IOREG_CLAMSHELL % "Yes") is True
    assert sl.parse_clamshell("") is None
    assert sl.parse_locked(ROOT_LOCKED) is True
    assert sl.parse_locked(ROOT_UNLOCKED) is False
    assert sl.parse_locked("") is None
    assert near(sl.parse_idle(IOREG_HID), 4.587383541)
    assert sl.parse_idle("") is None
    assert sl.parse_display_wrangler(IOREG_WRANGLER % (4, 4)) is False
    assert sl.parse_display_wrangler(IOREG_WRANGLER % (1, 1)) is True
    assert sl.parse_display_wrangler("") is None
    assert sl.parse_route(ROUTE) == "en0"
    assert sl.parse_route("route: writing to routing socket: not in table\n") is None
    assert sl.parse_wifi_profiler(WIFI) == (-52, -93)
    assert sl.parse_wifi_profiler(WIFI_OFF) == (None, None)         # a neighbour's signal is not ours
    assert near(sl.parse_timeval("{ sec = 1731830000, usec = 500000 } Sun Nov 17 08:53:20 2024"), 1731830000.5)
    assert sl.parse_port_names(PORTS) == {"en0": "Wi-Fi", "bridge0": "Thunderbolt Bridge"}


def fake_run(calls, overrides=None):
    table = {
        ("pmset", "-g", "batt"): BATT_ON_BATTERY,
        ("ioreg", "-r", "-k", "AppleClamshellState", "-d", "1"): IOREG_CLAMSHELL % "No",
        ("ioreg", "-n", "Root", "-d1", "-w0"): ROOT_LOCKED,
        ("ioreg", "-r", "-d", "1", "-c", "IOHIDSystem", "-w0"): IOREG_HID,
        ("ioreg", "-r", "-d", "1", "-c", "IODisplayWrangler", "-w0"): "",      # as on Apple Silicon
        ("sysctl", "-n", "kern.memorystatus_vm_pressure_level"): "2\n",
        ("route", "-n", "get", "default"): ROUTE,
        ("system_profiler", "SPAirPortDataType"): WIFI,
    }
    table.update(overrides or {})

    def run(argv, timeout=10):
        calls.append(tuple(argv))
        return table.get(tuple(argv), "")
    return run


def test_live_reader_with_command_line_tools_only():
    calls = []
    r = sl.Reader(native_ok=(), wifi="profiler", interval=1.0, run=fake_run(calls))
    s = r.sample(0.0)
    assert s["ac"] is False and s["batt_pct"] == 87
    assert s["lid_closed"] is False and s["locked"] is True
    assert near(s["idle_s"], 4.6) and s["display_asleep"] is None and s["mem"] == 2
    assert s["wifi_rssi"] == -52
    blob = json.dumps(s)
    assert "SecretOfficeName" not in blob and "someone" not in blob and "192.168" not in blob
    assert set(s) == set(sl.STATE_KEYS)                 # nothing beyond the documented fields
    # steady state: count commands over the next 120 one-second readings
    calls.clear()
    for i in range(1, 121):
        r.sample(float(i))
    per_second = len(calls) / 120.0
    assert per_second <= 3.2, per_second
    assert calls.count(("ioreg", "-r", "-d", "1", "-c", "IODisplayWrangler", "-w0")) == 0   # stopped asking
    assert calls.count(("system_profiler", "SPAirPortDataType")) == 1                       # once in two minutes
    return f"{per_second:.2f} commands a second without the library calls"


def test_live_change_banding():
    base = {k: None for k in sl.STATE_KEYS}
    a = dict(base, idle_s=10.0, wifi_rssi=-52)
    assert sl.change_key(a) == sl.change_key(dict(a, idle_s=25.0, wifi_rssi=-54))     # same bands: no new line
    assert sl.change_key(a) != sl.change_key(dict(a, idle_s=61.0))
    assert sl.change_key(a) != sl.change_key(dict(a, wifi_rssi=-58))
    assert sl.change_key(a) != sl.change_key(dict(a, ac=False))


class StepReader:
    def __init__(self, clock, changes):
        self.clock, self.changes, self.refreshed = clock, changes, 0

    def refresh_all(self):
        self.refreshed += 1

    def sample(self, _mono):
        s = {k: None for k in sl.STATE_KEYS}
        s.update(ac=True, idle_s=1.0)
        for t, key, val in self.changes:
            if self.clock.wall() >= t:
                s[key] = val
        return s


def test_live_loop_changes_heartbeats_and_sleep_gap():
    clock = sa.FakeClock(1000.0, [(1030.0, 3600.0)])    # asleep for an hour, 30 s in
    reader = StepReader(clock, [(1012.0, "ac", False)])
    out = []
    sl.log_loop(reader, out.append, clock, lambda: clock.wall() >= 4660.0, 1.0, 10.0,
                on_gap=lambda kind: {"note": kind})
    types = [(o["type"], o["t"]) for o in out]
    assert types[0] == ("change", 1000.0) and out[0]["why"] == ["start"]
    assert ("hb", 1010.0) in types
    assert out[2]["type"] == "change" and out[2]["t"] == 1012.0 and out[2]["why"] == ["ac"]
    assert ("hb", 1022.0) in types                      # heartbeats count from the last line written
    gap = [o for o in out if o["type"] == "gap"]
    assert len(gap) == 1 and gap[0]["kind"] == "sleep" and gap[0]["note"] == "sleep"
    assert gap[0]["last_t"] == 1029.0 and near(gap[0]["gap_s"], 3601.0) and near(gap[0]["steady_s"], 1.0)
    after = out[out.index(gap[0]) + 1]
    assert after["type"] == "change" and after["why"] == ["wake"] and reader.refreshed == 1
    n_lines = len(out)
    assert n_lines < 20, n_lines                        # about 60 s awake: a handful of lines, not one a second


def test_live_loop_tells_a_stall_from_a_sleep():
    class StallClock(sa.FakeClock):
        def sleep(self, dt):
            super().sleep(dt)
            if 1019.5 < self.w < 1020.5:                # the program is held up for 100 s; the Mac stays awake
                self.w += 100.0
                self.m += 100.0
    clock = StallClock(1000.0, [])
    out = []
    sl.log_loop(StepReader(clock, []), out.append, clock, lambda: clock.wall() >= 1200.0, 1.0, 10.0)
    gap = [o for o in out if o["type"] == "gap"]
    assert len(gap) == 1 and gap[0]["kind"] == "stall", gap
    # ... unless the kernel says it woke inside that hole: then it was a sleep after all
    clock, out = StallClock(1000.0, []), []
    sl.log_loop(StepReader(clock, []), out.append, clock, lambda: clock.wall() >= 1200.0, 1.0, 10.0,
                on_gap=lambda kind: {"kern_waketime": 1119.0})
    gap = [o for o in out if o["type"] == "gap"]
    assert gap[0]["kind"] == "sleep" and gap[0]["kind_from"] == "kern.waketime", gap
    clock, out = StallClock(1000.0, []), []
    sl.log_loop(StepReader(clock, []), out.append, clock, lambda: clock.wall() >= 1200.0, 1.0, 10.0,
                on_gap=lambda kind: {"kern_waketime": 500.0})          # an old wake: still a stall
    assert [o for o in out if o["type"] == "gap"][0]["kind"] == "stall"


def test_live_native_probe_fails_safely_off_a_mac():
    if sys.platform == "darwin":
        return "skipped on a Mac"
    probe = sl.native_probe()
    assert "error" in probe                             # no macOS libraries here: reported, not raised
    ok, _ = sl.probe_in_child()
    assert ok == set()                                  # so the logger would fall back to command-line tools


# ------------------------------------------------------------ analyze tests

def state(**kw):
    s = {"ac": True, "batt_pct": 80, "lid_closed": False, "display_asleep": False, "locked": False,
         "idle_s": 1.0, "net_up": True, "net_if": "en0", "net_gen": 0, "wifi_rssi": -55, "mem": 1}
    s.update(kw)
    return s


def beats(t0, t1, **kw):
    return [{"type": "hb", "t": float(t), "s": state(**kw)} for t in range(t0, t1 + 1, 10)]


def hand_log():
    """One sleep with a lock 60 s before it, one self-wake, one false unplug,
    one network loss with weak signal 20 s before, one shutdown."""
    L = [{"type": "start", "t": 0.0, "boot_t": 100.0}]
    L += beats(0, 930)
    L += beats(940, 1000, locked=True)                              # locked at 940
    L += [{"type": "gap", "kind": "sleep", "last_t": 1000.0, "t": 1500.0, "gap_s": 500.0, "steady_s": 1.0}]
    L += beats(1500, 1500, locked=True, display_asleep=True, idle_s=560.0)   # self-wake, 8 s
    L += [{"type": "hb", "t": 1508.0, "s": state(locked=True, display_asleep=True, idle_s=568.0)}]
    L += [{"type": "gap", "kind": "sleep", "last_t": 1508.0, "t": 2000.0, "gap_s": 492.0, "steady_s": 1.0}]
    L += beats(2000, 2090)
    L += beats(2100, 2190, ac=False)                                # unplugged at 2100, nothing follows
    L += beats(2200, 2970)
    L += beats(2980, 2990, wifi_rssi=-80)                           # signal weak at 2980
    L += beats(3000, 3050, wifi_rssi=-80, net_up=False, net_if=None)  # route lost at 3000 for 60 s
    L += beats(3060, 4000, net_gen=1)                               # back, with a new address
    L += beats(4010, 4020, idle_s=65.0, net_gen=1)                             # idle crosses a minute at 4010
    # the logger is killed by the shutdown (no clean stop), and starts again after a new boot
    L += [{"type": "start", "t": 5000.0, "boot_t": 4900.0}]
    L += beats(5000, 5100)
    L += [{"type": "stop", "t": 5100.0, "signal": "SIGINT"}]
    return L


def test_analyze_hand_made_log():
    res = sa.analyze(hand_log())
    deps = [(d["t"], d["kind"]) for d in res["departure_list"]]
    assert deps == [(1000.0, "sleep"), (3000.0, "network"), (4020.0, "shutdown")], deps
    assert res["self_wakes_ignored"] == 1
    assert res["departure_list"][0]["away_s"] == 1000.0            # back at 2000, not at the 1500 self-wake
    assert res["departure_list"][1]["away_s"] == 60.0
    lock = res["signs"]["screen_lock"]
    assert lock["fired"] == 1 and lock["false_alarms"] == 0
    assert lock["recall"] == {"5": 0.0, "30": 0.0, "120": 1 / 3, "600": 1 / 3}, lock["recall"]
    assert near(lock["median_lead_s"], 60.0) and near(lock["recall_with_notice"], 1 / 3)
    ac = res["signs"]["ac_unplug"]
    assert ac["fired"] == 1 and ac["false_alarms"] == 1 and ac["recall"]["600"] == 0.0
    weak = res["signs"]["wifi_weak"]
    assert weak["fired"] == 1 and near(weak["median_lead_s"], 20.0) and weak["recall"]["30"] == 1 / 3
    idle = res["signs"]["idle_1min"]
    assert idle["fired"] == 1 and near(idle["median_lead_s"], 10.0)
    assert res["signs"]["net_change"]["fired"] == 0     # the address change came with the outage itself
    assert res["signs"]["display_sleep"]["fired"] == 0  # the display change happened while asleep: not a firing
    assert near(res["days_covered"], 5100.0 / 86400.0)
    either = res["combinations"]["screen_lock OR wifi_weak"]
    assert near(either["recall_with_notice"], 2 / 3) and either["false_alarms"] == 0
    assert res["best_single"] in ("screen_lock", "wifi_weak", "idle_1min")
    assert res["best_combination"] is not None
    assert res["combinations"][res["best_combination"]]["score"] >= res["signs"][res["best_single"]]["score"]


def test_analyze_stopping_the_logger_is_not_a_departure():
    L = [{"type": "start", "t": 0.0, "boot_t": 1.0}] + beats(0, 100)
    L += [{"type": "stop", "t": 100.0, "signal": "SIGINT"}, {"type": "start", "t": 900.0, "boot_t": 1.0}]
    L += beats(900, 1000)
    L += [{"type": "gap", "kind": "stall", "last_t": 1000.0, "t": 1200.0, "gap_s": 200.0, "steady_s": 200.0}]
    L += beats(1200, 1300)
    res = sa.analyze(L)
    assert res["departures"] == 0 and res["holes_in_log"] == 2
    assert near(res["days_covered"], 300.0 / 86400.0)   # the holes are not counted as covered time
    assert sa.analyze([])["departures"] == 0


def test_analyze_recovers_what_was_put_into_simulated_data():
    lines, truth = sa.synth_lines(days=5, seed=1)
    res = sa.analyze(lines)
    n = truth["departures"]
    assert res["departures"] == n, (res["departures"], truth)
    assert res["departures_by_kind"]["network"] == truth["network"]
    assert res["self_wakes_ignored"] == truth["self_wakes"]
    lock, ac, disp = res["signs"]["screen_lock"], res["signs"]["ac_unplug"], res["signs"]["display_sleep"]
    expect = (truth["lock"] + truth["idle"]) / n        # lock-and-walk and idle-out both lock first
    assert near(lock["recall"]["120"], expect, 0.001), (lock["recall"], expect)
    assert lock["recall"]["5"] == 0.0                   # the lock is never that late
    assert near(disp["recall"]["120"], expect, 0.001)
    assert near(ac["recall"]["30"], truth["lid_unplugged"] / n, 0.001), (ac["recall"], truth)
    assert lock["false_alarms"] > 0 and ac["false_alarms"] > 0 and disp["false_alarms"] == 0
    assert res["signs"]["lid_closed"]["fired"] == 0     # the Mac is asleep before the logger can see the lid
    assert near(res["signs"]["wifi_weak"]["recall"]["30"], truth["network"] / n, 0.001)
    assert res["best_single"] == "display_sleep"
    sa.print_report(res)                                # must not raise
    return f"{n} simulated departures, {len(lines)} log lines for 5 days"


# -------------------------------------------------------------------- runner

def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    quiet = sys.stdout
    for name, fn in tests:
        try:
            sys.stdout = open("/dev/null", "w") if name.endswith("simulated_data") else quiet
            note = fn()
            sys.stdout = quiet
            print(f"ok    {name}" + (f"   ({note})" if note else ""))
        except Exception:
            sys.stdout = quiet
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed} of {len(tests)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
