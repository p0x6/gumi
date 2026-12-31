# Notes for the signals tools: sources and what is unverified

Nothing here has been run on a Mac. The tools were written on Linux against
documentation and against command output that other people posted publicly.
`test_signals.py` (16 checks) passes on Linux; it proves the logic for the
formats below, not that real Macs print exactly those formats.

First thing to do on a real Mac, about two minutes:

    python3 test_signals.py
    python3 signals_live.py --once       # every reading taken two ways; they should agree
    pmset -g log | tail -200             # compare by eye with the sample in test_signals.py
    scripts/dev signals-history

## What counts as a departure

- **History tool:** a full wake (or a boot) followed by any "Entering Sleep
  state" or "Entering DarkWake state" line. Sleeps that follow a dark wake
  (macOS waking itself with the screen off) are not departures; the Mac was
  already away. A changed boot time is counted as one "shutdown or restart".
  A Mac that is awake with its display off or locked is still "up".
- **Live tool:** a hole in the log that the logger marks as sleep, a logger
  session that ends followed by one with a different boot time (shutdown), or
  no network route for 10 s or more while awake. A stretch under 60 s between
  two sleeps with the display never on and no input is treated as the Mac
  waking itself, and stays part of the absence.
- Stopping the logger yourself, or the logger being held up, is a hole in the
  data and not a departure.

## Sources, by command

| Reading | Command or call | Source for the format |
|---|---|---|
| Sleep and wake history | `pmset -g log` | pmset manual page (https://keith.github.io/xcode-man-pages/pmset.1.html): "displays a history of sleeps, wakes, and other power management events". Real lines quoted in Apple Developer Forums threads 807481 (macOS 26.1, MacBook Pro 2019: DarkWake and 'Maintenance Sleep' lines with "Using AC (Charge:100%) 45 secs"), 787549 (Apple Silicon: DarkWake, Assertions, Wake Requests, Kernel Client Acks, WakeDetails lines, "Using BATT" and "Using Batt"), 791144; a gist (https://gist.github.com/shuhblam/b1daefe1a486872c9edb583d522a1a35: 'Clamshell Sleep', "Wake from Normal Sleep [CDNVA] due to EC.LidOpen/Lid Open"); MacRumors thread 2328914 ("Wake from Deep Idle [CDNVA] : due to SMC.OutboxNotEmpty smc.70070000 lid/UserActivity Assertion", "DarkWake to FullWake from Deep Idle", "Sleep/Wakes since boot at ... :80   Dark Wake Count in this sleep cycle:1"); Jamf community thread 57642 ("Entering DarkWake state due to 'Clamshell Sleep'"). |
| Counters since boot | `pmset -g stats` | pmset manual page only. Output layout assumed. |
| Mains or battery, percent | `pmset -g batt` | pmset manual page; sample output at https://osxdaily.com/2015/12/10/get-mac-battery-life-info-command-line-os-x/ |
| Mains or battery, fast path | `IOPSGetTimeRemainingEstimate()` in IOKit | Apple IOKit documentation (IOPowerSources.h), from memory; the page could not be fetched. |
| Lid | `ioreg -r -k AppleClamshellState -d 1`; fast path reads the same property from `IOPMrootDomain` | Long-standing community practice (Apple mailing list threads from 2007-08 mention the property); no Apple documentation. |
| Screen locked | `ioreg -n Root -d1`, key `CGSSessionScreenIsLocked` inside `IOConsoleUsers`; fast path `CGSessionCopyCurrentDictionary()` | https://gist.github.com/brunerd/5ba75737b2093e88eb30aa614584a21b (reads exactly this key this way). Apple DTS, Developer Forums thread 850327: lock state is an implementation detail with no documented API. |
| Seconds since last input | `ioreg -r -d 1 -c IOHIDSystem`, `HIDIdleTime` in nanoseconds; fast path `CGEventSourceSecondsSinceLastEventType()` | Widely used; Jamf community thread 30960 shows the usual command and reports it not resetting on one M2 Mac mini. |
| Display asleep | fast path `CGDisplayIsAsleep(CGMainDisplayID())`; command fallback `ioreg -c IODisplayWrangler` (`CurrentPowerState` below 4) | Apple CoreGraphics documentation ("whether a display is sleeping"). https://macscripter.net/t/how-to-detect-display-sleep-on-apple-silicon/74377 reports the IODisplayWrangler entry does not exist on Apple Silicon. |
| Default interface | UDP socket trick (no packet sent) plus `route -n get default` on change | route manual page; standard behaviour of connected UDP sockets. |
| Wi-Fi signal | fast path CoreWLAN `CWInterface.rssiValue`; fallback `system_profiler SPAirPortDataType` every 2 minutes | `airport` removed and `wdutil info` needing sudo: Developer Forums thread 749405. `system_profiler` giving signal and noise for the current network without sudo: https://dev.to/jaisonerick/reading-wi-fi-data-from-go-on-macos-after-apple-removed-airport-19g and Apple Discussions thread 256010327 (title only; the page could not be opened). |
| Memory pressure | `sysctl kern.memorystatus_vm_pressure_level` | XNU source, `bsd/kern/kern_memorystatus_notify.c`: the read has a privilege check only on non-macOS builds. Values 1, 2, 4 (normal, warning, critical) are from memory of the same source. |
| Exact sleep and wake times | `sysctl -n kern.sleeptime kern.waketime kern.boottime` | From memory; not confirmed for current macOS. |

## Why some things are not used

- **`log show` (unified log) for lid, lock and power events:** not used. It
  takes minutes to scan days of history, its message texts change between
  macOS versions, older entries are thinned out, and as far as I know it
  needs an admin account. None of that was tested. The power log already gives lid and power causes. Lock history is
  therefore only available going forward, from the live logger.
- **`pmset -g uuid`:** only names the current sleep cycle; nothing to learn.
- **`pmset -g pslog`** (a running stream of power changes): attractive, but
  its output is probably buffered when read by another program, which would
  delay the one event we most want promptly.
- **Lid angle:** recent MacBooks have a lid angle sensor, but reading it needs
  a HID device session, not a plain command. Not attempted. As built, the
  logger will rarely see "lid closed" at all, because the Mac is asleep before
  the next reading. Expect that sign to show near zero; that is itself a result.
- **Calendar events:** not read, for privacy.

## Overhead

- Measured on Linux: the loop itself (change check and writing JSON) costs
  about 4 microseconds per reading.
- Estimated, not measured, on a Mac with the direct library calls working: six
  short calls per second, well under 0.1% of one core; plus one `pmset -g batt`
  a minute.
- Estimated with command-line tools only (`--no-native`): about 3 short
  commands a second (counted in the tests), which I would expect to cost 1 to
  3% of one core. `system_profiler` for Wi-Fi is the heaviest single item, so
  it runs only every 2 minutes; `--wifi off` removes it.
- The logger measures this itself: when stopped it prints processor time used,
  including the commands it ran, as a share of one core, and writes it to the
  log. That figure from a real Mac replaces these estimates.
- Log size: about 216 bytes a line, so roughly 2 MB per 24 hours awake.

## Assumptions to check on a real Mac, most doubtful first

1. **The direct library calls in `signals_live.py` have never been executed.**
   Function names, argument types and return types for CoreGraphics, IOKit and
   CoreFoundation were written from memory of Apple's headers. A wrong type
   can crash the process, which is why they are tried in a child process first
   and why `scripts/dev signals-log` restarts with `--no-native` after a crash.
   Check: `python3 signals_live.py --once` lists which calls passed and prints
   both sets of readings.
2. **Wi-Fi signal through CoreWLAN from plain Python.** Calling an Objective-C
   library through ctypes is the most fragile part. It is also unknown whether
   `rssiValue` returns a number without Location Services permission on macOS
   14 and later (network names certainly do not, and we do not want them).
   If it fails the logger uses `system_profiler`, and if that fails Wi-Fi
   signal is simply absent.
3. **Sleep detection relies on Python's steady clock standing still while the
   Mac sleeps.** True of `mach_absolute_time`, which Python uses on macOS as
   far as I know. If wrong, sleeps would be logged as "stall" and not counted;
   the kernel's last wake time is used as a second opinion to catch that.
   Check: after one real sleep, the log has a `"type":"gap","kind":"sleep"` line.
4. **Whether the logger gets to run during macOS's own brief wake-ups**, and
   whether the 60-second, display-off rule separates those from a person
   opening the lid briefly. Check by comparing `signals-report`'s departure
   count for a day with `signals-history` for the same day.
5. **Screen lock key.** `CGSSessionScreenIsLocked` is undocumented. Assumed:
   present and true while locked, absent while unlocked, same on macOS 14, 15
   and 26. Check: lock the screen with `sleep 5; python3 signals_live.py --once`.
6. **Wake lines in `pmset -g log`.** I have real examples of DarkWake and
   'Maintenance Sleep' lines in full, but only fragments of full-wake lines.
   Assumed: a full wake's message starts with "Wake from" or "DarkWake to
   FullWake"; a dark wake's starts with "DarkWake from".
7. **Sleep reason wording.** 'Clamshell Sleep' and 'Maintenance Sleep' are
   confirmed from real output. 'Idle Sleep', 'Software Sleep pid=N', 'Low
   Power Sleep' and 'Sleep Service Back to Sleep' are from memory. Also
   assumed: Apple menu > Sleep is logged as 'Software Sleep', so "user-
   initiated" may include sleeps requested by management software. Anything
   unrecognised lands in "other"; a large "other" share means this needs work.
8. **Shutdowns in the history.** Assumed the power log has no shutdown line,
   so a restart is inferred from a changed "since boot at" time, and its time
   is taken as the last log line before the boot (could be minutes early).
9. **"Display is turned off / on" lines** in the power log: wording from memory.
10. **`system_profiler SPAirPortDataType`:** assumed to print "Signal / Noise:
    -52 dBm / -93 dBm" for the current network before any neighbours, in
    English on every Mac, without sudo, in a few seconds.
11. **Idle time by command on Apple Silicon:** one report of `HIDIdleTime` not
    resetting on an M2. Only matters with `--no-native`.
12. **Display state with `--no-native` on Apple Silicon:** no known command,
    so it is recorded as unknown there.
13. **Memory pressure values** 1, 2, 4 and that `sysctl -n` can read the value
    by name although it is hidden from `sysctl -a`.
14. **`pmset -g batt` layout:** "Now drawing from 'AC Power'" and a percentage
    on the InternalBattery line. Confirmed from a 2015 article; the newer
    "(id=...)" and "present: true" parts are from memory and not relied on.
15. **`ioreg` layouts** for the lid and idle properties (`"Name" = Yes`).
16. **`sysctl kern.sleeptime`, `kern.waketime`, `kern.boottime`** exist and
    print "{ sec = N, usec = N }". Boot time is how a restart is recognised in
    the live log; if absent, restarts show as holes.
17. **Default-route check:** assumed a connected UDP socket fails at once when
    there is no route. With a VPN the interface shown is the VPN's.
18. **Shutdown signal:** assumed macOS gives the logger a moment to write its
    last line at shutdown. If not, the last heartbeat is used, up to 10 s early.
19. **How far back the power log reaches** is unknown (days to weeks); the
    history report states the days it found.
20. **Python version:** written for Python 3.9 (what Apple's developer tools
    ship) and syntax-checked for it, but run only on 3.13.
