# Owner guard: design notes, defaults, and what is not verified

Three things to know first:

1. The decision core is tested on Linux only, against made-up traces built from
   one MacBook Pro's week of history (13 departures). That is a small sample.
2. `macos.py` has never run on a Mac. Every native call and command format in
   it is an assumption (listed at the end).
3. Most thresholds are judgement, not measurement. The table marks which.

## The state machine

One state, the **stage**:

| Stage | Name | Worker does |
|---|---|---|
| 0 | SERVING | accepts requests |
| 1 | NO_INTAKE | no new requests |
| 2 | STANDBY | has handed off; weights still loaded |
| 3 | UNLOADED | weights freed, process alive (the starting stage) |
| 4 | EXIT | worker process exits |

Each second the guard computes the stage that the rules want. Two versions:
one with the entry thresholds, one with stickier "clear" thresholds.

- **Up**: at once, to the wanted stage, announced one step at a time (1, 2, 3).
- **Down**: one step at a time. The clear version must have been below the
  current stage continuously for that stage's wait (3->2: 30 s, 2->1: 20 s,
  1->0: 10 s, 4->3: 60 s). Any relapse restarts the wait.
- **Weights are loaded (3->2) only when nothing at all asks for a back-off.**
- **Flap guard**: each time the wanted stage rises from below 2 to 2 or more
  counts, even while already backed off. With 2, 3, 4+ such rises in 10 min
  the waits are multiplied by 2, 4, 8.

What sets the wanted stage:

| Source | Stage |
|---|---|
| Hard ineligibility: settling after wake, lid shut with no monitor, paused, quiet hours, low-power mode, thermal critical, no room, power state unreadable | 3 |
| Soft ineligibility: on battery, battery low, network down, thermal serious | 2 at once, 3 after 120 s |
| Departure warning, confidence >= 0.5 and <= 30 s left | 2 |
| Departure warning, confidence >= 0.3 and <= 120 s left | 1 |
| Owner-available memory under 75 / 50 / 25 % of the headroom | 1 / 2 / 3 |
| Memory falling so the 25 % floor is < 30 s / < 10 s away | 1 / 2 |
| Compressor growing > 64 MiB/s | 1 |
| Swap-out > 1 MiB/s | 2, then 3 after 5 s |
| Pressure "warning" | 2 at once, 3 after 5 s |
| Pressure "critical" | 3 at once, 4 after 10 s |
| Wired memory >= 70 % / 78 % of RAM | 3 / 4 |
| Unloaded with no prospect for 10 min; quit switch | 4 |

## Memory budget

    available = free + 0.8 x (file cache + purgeable)
    headroom  = max(4 GiB, 15 % of RAM)
    ceiling   = min(40 % of RAM, 60 % of RAM - wired memory that is not ours)
    budget    = clamp(available + our slice - headroom, 0, ceiling), rounded down to 256 MiB
    budget    = 0 while pressure is warning or critical

Shrinks at once (if by more than 256 MiB). Grows only when the minimum over
the last 60 s is at least 1 GiB or 10 % above the published value. The budget
sizes the next load; a slice already loaded is governed by the stages.
48 GiB Mac with 28 GiB available: 19 GiB. 16 GiB Mac: usually under the 2 GiB
minimum, so it does not serve.

## Departure warnings

| Sign | Lead, confidence | Basis |
|---|---|---|
| System "will sleep" notice | 2 s, 1.0 | certain; the 2 s is our own hold |
| Lid shut, no monitor | 1 s, 0.95 | guess; kit notes expect this is rarely sampled in time |
| Display off, not from idleness | 5 s, 0.7 | measured: display off ~5 s before every real departure that had one |
| Monitor removed, lid shut | 5 s, 0.9 | 3 of 13 departures; lead is a guess |
| Mains unplugged, lid shut | 5 s, 0.9 | same |
| Mains unplugged, lid open | 120 s, 0.5 | guess |
| Monitor removed, lid open | 60 s, 0.4 | guess |
| Screen locked | 30 s, 0.4 (0.2 if docked) | guess |
| Idle sleep, timers readable | timer minus idle time, 0.7 | `pmset -g` |
| Display off and Mac allowed to sleep, time unknown or passed | "any moment", 0.5 | conservative: stays standby |
| Battery <= 10 % / <= 5 % | 300 s, 0.6 / 60 s, 0.8 | guess |
| Network down / address changed | 0 s, 0.9 / 0.5 | already happened |
| Wi-Fi <= -80 dBm | 30 s, 0.3 | guess |

A display-off warning expires after 60 s if the Mac is still up. If the Mac
cannot idle-sleep (`sleep 0`, or pmset reports sleep prevented) a dark display
is not a warning and it keeps serving: that is the docked-overnight case.

**Risk score** = chance of being gone within 15 min:
`0.05 + 0.33 x exp(-minutes_awake / 20)`, times 0.5 docked (mains + monitor),
1.0 mains, 2.0 battery; 1.0 with lid shut and no monitor; raised to the
confidence of any active warning. The 0.38 at wake is measured (62 % of fresh
sessions lasted 15 min). The 0.05 floor, the 20 min decay and the three
multipliers are guesses that only match the direction of the history.
`safe_now` = serving, no warning at confidence >= 0.3, risk <= 0.30.

## Sleep policy

- "May the system idle-sleep?": always yes, at once. The guard never vetoes.
- "The system will sleep": tell the worker to say goodbye; allow sleep when it
  reports done or after 2 s, whichever is first. Hard maximum 5 s whatever the
  config says. Sleep is allowed even if the worker hangs or raises (tested).
- No power assertion by default. Opt-in `hold_idle_assertion` allows
  PreventUserIdleSystemSleep only on mains, only at stage 0 or 1, never with
  the lid shut and no monitor, never when paused or in low-power mode.
- On wake: stage 3 and 60 s settle before anything is loaded.

**Sleep helper, if the ctypes registration does not work.** A Swift or ObjC
command-line tool that: calls `IORegisterForSystemPower`, adds the port's
source to its run loop; on `kIOMessageCanSystemSleep` calls
`IOAllowPowerChange` at once; on `kIOMessageSystemWillSleep` prints `S\n` to
stdout (flushed), waits for a line on stdin or 2 s, then calls
`IOAllowPowerChange`; on `kIOMessageSystemHasPoweredOn` prints `W\n`; on
`kIOMessageSystemWillNotSleep` prints `C\n`. The guard would map S/W/C to
`runner.on_will_sleep / on_wake / on_sleep_cancelled`.

## Defaults and why

M = from the measurements or reports in the brief. G = guess.

| Setting | Default | Why | |
|---|---|---|---|
| `require_mains` | on | 7 of 13 departures were battery or brief wakes; also the owner's battery | M |
| `min_batt_pct` / clear | 25 / 30 % | a nearly flat laptop should charge first; 5-point gap against flapping | G |
| `settle_after_wake_s` | 60 s | 3 of 13 wakes lasted 2-10 s | M (margin G) |
| `ineligible_unload_s` | 120 s | idle GPU memory is reported evicted after ~2 min anyway | M |
| `exit_after_unloaded_s` | 600 s | no reason to keep an MLX process around | G |
| thermal standby / unload | serious / critical | "fair" is normal under any load | G |
| headroom | max(4 GiB, 15 %) | room for the owner to open something before we react | G |
| `max_slice_frac` | 40 % | far below the ~83 % wired level reported to panic | G (limit M) |
| `wired_ceiling_frac` | 60 % | same, counting everyone's wired memory | G |
| wired stage 3 / 4 | 70 / 78 % | back off before the reported 83 % | G |
| `reclaim_weight` | 0.8 | file cache is not all free in practice | G |
| `min_slice_bytes` | 2 GiB | smaller is not worth a reload | G |
| budget grow hold / step | 60 s / 1 GiB or 10 % | avoid chasing short-lived free memory | G |
| floors | 75 / 50 / 25 % of headroom, +25 % to clear | three steps inside the headroom | G |
| trend window / horizons | 15 s / 30 s and 10 s | pressure "warning" lags; in the made-up squeeze this acted 7 s before it | G |
| compressor / swap rates | 64 MiB/s / 1 MiB/s | never seen on a real Mac | G |
| pressure warning -> unload | 5 s | warning is already late; reload costs 2-3 s warm | G |
| waits to step down | 10 / 20 / 30 / 60 s | reload is cheap warm, costly cold | G |
| flap window / cap | 10 min / x8 | | G |
| `display_off_lead_s` | 5 s | measured on one Mac | M |
| `handoff_window_s` | 2 s (max 5) | goodbye takes ms to tens of ms; the owner must not notice | M + policy |
| `gpu_op_max_ms_display_on` | 250 ms | reported kill at ~1.2 s; advisory only | G |
| `cpu_load_stage1` | off | load average includes our own work | - |
| risk | see above | | M + G |

## What is tested (Linux, `python3 guard/tests/run_tests.py`, 86 checks)

- Every eligibility rule, budget rule, back-off rule and warning, each with its
  hysteresis; the flap multiplier; the step-by-step ordering.
- 30,000 random samples: stages only ever move one step per event, never step
  down faster than the shortest wait, budget never above the ceiling.
- Replays (closed loop, pretend worker): see the lead-time table the runner prints.
- The sleep policy (never veto, bounded hold, hung or crashing worker).
- Parsers, against formats written from memory.
- The log filter, and that a full run's log holds only numbers, booleans and code words.
- A kit `signals_live.py` log in the kit's own test format replays correctly.

## What the made-up traces cannot tell you

- The memory model is crude: cache shrinks first, pressure lags 3 s. Real
  macOS compresses before it swaps and behaves differently with wired GPU memory.
- 1 sample a second loses up to 1 s: the 5 s display-off lead becomes 4 s.
  Sampling display/lid/mains faster needs a change in the kit's Reader (it
  clamps to 1 s), so it was not done.
- The lid-closed reading is assumed to arrive too late to help.
- With unreadable or misleading sleep timers the guard stands by for the whole
  time the display is off. Safe, but it gives up serving time.
- A shutdown or crash gives no warning (the kit log replay shows one such hole).

## Untested on a Mac: every call and format assumed

Native calls (`macos.py`, tried in a child process first so a wrong type
crashes the child, not the guard):

1. `host_statistics64(mach_host_self(), HOST_VM_INFO64 = 4, ...)` and the
   layout of `struct vm_statistics64` (152 bytes, count 38). Assumed
   `free_count` includes speculative pages and `external_page_count` is the file cache.
2. `sysctlbyname("hw.memsize")`, `("hw.pagesize")`, `("vm.swapusage")` with
   `struct xsw_usage` (three u64, u32 page size, int encrypted).
3. `[[NSProcessInfo processInfo] thermalState]` (0-3) and
   `isLowPowerModeEnabled` through `objc_msgSend` from ctypes.
4. `IORegisterForSystemPower`, `IOAllowPowerChange(port, long)`,
   `IODeregisterForSystemPower`, `IONotificationPortGetRunLoopSource`,
   `CFRunLoopAddSource`, `CFRunLoopRunInMode`, the symbols
   `kCFRunLoopCommonModes` / `kCFRunLoopDefaultMode`, the callback signature
   `(void*, io_service_t, uint32, void*)`, and message codes 0xE0000270 (can
   sleep), 0xE0000280 (will sleep), 0xE0000290 (will not sleep), 0xE0000300
   (has powered on). Also assumed: a Python callback on a Python-created thread
   running a CFRunLoop is delivered at all, and promptly.
5. `IOPMAssertionCreateWithName("PreventUserIdleSystemSleep", 255, ...)` /
   `IOPMAssertionRelease`. Off by default.
6. Everything `kit/signals_live.py` calls (its own list is in `kit/SIGNALS_NOTES.md`);
   the guard depends on `ac`, `lid_closed`, `display_asleep`, `ext_displays`,
   `locked`, `idle_s`, `net_up`, `net_gen`, `wifi_rssi`, `mem`.

Command formats (`parsers.py`):

7. `vm_stat`: header "(page size of N bytes)" and lines "Pages free:",
   "Pages wired down:", "Pages purgeable:", "File-backed pages:",
   "Pages occupied by compressor:", "Swapouts:", each ending in a full stop.
8. `pmset -g`: lines ` sleep N`, ` displaysleep N` in minutes, optional
   "(sleep prevented by ...)", and ` lowpowermode 0|1` or ` powermode 0|1|2`.
9. `pmset -g therm`: "CPU_Speed_Limit = N" or "No thermal warning level has
   been recorded". The mapping to 0-3 is invented.
10. `sysctl -n vm.swapusage`: "total = 2048.00M  used = 1203.25M  free = ...".
11. `sysctl -n kern.waketime` / `kern.boottime`: "{ sec = N, usec = N }".
12. `sysctl -n hw.memsize`: a plain number.

Behavioural assumptions:

13. The pmset sleep timer counts from the last input, and the Mac cannot
    idle-sleep before its display sleeps. The one measured idle sleep (display
    off 10 min earlier) is consistent with this only if the timers were 20/10;
    that was not recorded.
14. "sleep prevented by" in `pmset -g` really means idle sleep will not happen.
15. How long macOS waits for `IOAllowPowerChange` on a lid-close sleep. If it
    is under 2 s the hold is simply cut short by the system.
16. Whether the "will sleep" notice arrives on brief dark wakes, and whether
    the process runs at all during them.
17. Python's `time.monotonic` stops during sleep (the runner uses wall-clock
    holes to detect wakes, so this only affects pacing).
18. `os.getloadavg` and `os.cpu_count` behave as on Linux (only used if the
    CPU rule is switched on).
19. Python 3.9: syntax is checked for it; run only on 3.13.

## AWDL switch (added 2026-12-29, evening)

Why: a two-Mac Wi-Fi hop test showed `awdl0` behind most stalls (p99 224 ms up, 32 ms down;
see README). Default `awdl: "off_while_serving"`; `"leave_on"` never touches it.

Tested on Linux (7 checks): `core.AwdlPolicy` (down only at stage 0-2 with a slice loaded and
`route_wifi` true; wired or unknown route untouched; up on unload / pause / ineligible / exit /
crash; `leave_on` inert; missing helper gives one log line and no error), the policy through
`GuardRunner` on the docked trace, the helper's request handling and dead-man logic with the
`ifconfig` call faked, and the parsers against assumed output.

UNTESTED ON A MAC, every one an assumption:

- `awdl_helper.py` has never run as root; `/sbin/ifconfig awdl0 down|up` was run by hand in the
  hop test, not by this script. The LaunchDaemon plist has never been loaded.
- The socket is `root:staff 0660`: any local user in `staff` can ask. Not checked: that
  `os.umask` + `chown` give that result under launchd.
- `networksetup -listallhardwareports` naming the port "Wi-Fi", `route -n get <ip>` printing
  `interface: enX`, `ifconfig awdl0` printing `flags=...<UP,...>`: assumed formats.
- "Traffic goes over Wi-Fi" is decided from the addresses the worker is connected to at that
  moment (asked every 10 s). Before any coordinator connects the route is unknown and AWDL is
  left alone; it goes down up to 10 s after the first connection.
- Whether macOS re-raises `awdl0` (and how fast) while it is held down is not known; the guard
  re-checks every `awdl_recheck_s` (10 s) and counts re-applications. If macOS re-raises it
  within seconds, the stalls return in between.
- Whether taking `awdl0` down upsets anything else (Continuity features recover by themselves
  after `up` in the manual test; not measured).
- Dead-man: the helper restores after 30 s without a "down" (the guard repeats it every
  second), or at once when the watched pid is gone, on SIGTERM and at its own start. A helper
  killed with SIGKILL while AWDL is down leaves it down until launchd restarts it (KeepAlive).
- Both Macs of a hop need it down for the full effect; each Mac's guard only handles its own.
