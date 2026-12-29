# Owner guard

Decides, once a second, whether this Mac may serve a model slice, how much
memory it may use, when to back off for the owner, and when the Mac is about
to go away. Python 3.9+, standard library only. No model needed.

**Status: the decision logic passes 93 checks on Linux. Nothing here has run
on a Mac.** `macos.py` is marked UNTESTED; see NOTES.md for every assumption.

## One-line commands (from the `swarm` folder)

    python3 guard/tests/run_tests.py          # 93 checks + warning lead time per trace (any OS, ~10 s)
    python3 guard/cli.py selftest             # on a Mac: try every reading two ways, run 20 s, save JSON
    python3 guard/cli.py selftest --sleep-test  # also: you sleep the Mac, it reports how long it held sleep
    python3 guard/cli.py watch                # on a Mac: live state and decisions until Ctrl-C
    python3 guard/cli.py watch --slice-gb 16  # same, pretending the worker holds 16 GiB
    python3 guard/cli.py watch --demo squeeze # made-up trace, any OS: docked lid brief-wakes idle squeeze flap lock battery
    python3 guard/cli.py replay ~/swarm-results/signals-live-mac.jsonl --total-gb 48   # over a kit signals log
    python3 guard/cli.py leads                # lead-time table only
    python3 guard/cli.py thresholds           # every default

Results go to `~/swarm-results/guard-selftest-*.json` and
`~/swarm-results/guard-watch-<label>.jsonl`.

Owner's switches: `touch ~/.swarm/guard-pause` (remove to resume),
`kill -USR1 <pid>` (toggle pause), `touch ~/.swarm/guard-quit` (worker exits).
Threshold overrides: `~/.swarm/guard.json`, e.g. `{"min_batt_pct": 40, "quiet_hours": [[540, 1020]]}`.

## First thing to do on a Mac (5 minutes)

1. `python3 guard/cli.py selftest --sleep-test` and send back the JSON plus the terminal output.
   Section 2 prints each memory reading from the library call and from the command; they should agree.
2. `python3 guard/cli.py watch --slice-gb 16` for a working day; send back the `.jsonl`.
3. If it crashes, rerun with `--no-native` and say so.

## AirDrop and friends while this Mac serves (AWDL)

macOS keeps a second Wi-Fi interface, `awdl0`, for AirDrop, AirPlay, Handoff, Universal
Control and Sidecar. While it is up, the Wi-Fi radio hops channels and ordinary Wi-Fi traffic
stalls. Measured between two Macs (8 KB messages, 30 a second, 3 minutes each):

| `awdl0` | median | p95 | p99 | max | later than 200 ms |
|---|---|---|---|---|---|
| up (AirDrop switched off by MDM made no difference) | 9.3 ms | 61 ms | 224 ms | 453 ms | 1.1% |
| down on both Macs | 9.3 ms | 12 ms | 32 ms | 99 ms | 0% |

So **by default the guard turns `awdl0` off while this Mac is serving over Wi-Fi, and back on
the moment it stops.** Exactly:

- Off only while the worker is running, holds a model slice (serving or standing by) and its
  traffic leaves over Wi-Fi. On a cable (Ethernet, Thunderbolt) it is never touched.
- Back on when the worker unloads, becomes ineligible, is paused by you, exits or crashes, and
  when the guard itself stops or dies (the helper notices within 30 s).
- **What you lose on this Mac while it is off: AirDrop, AirPlay to and from this Mac, Handoff
  and Universal Clipboard, Universal Control, Sidecar.** Ordinary Wi-Fi, Bluetooth and
  everything else are unaffected.
- **To keep it on:** put `{"awdl": "leave_on"}` in `~/.swarm/guard.json`, or start the worker
  with `--awdl leave_on`. Expect the stalls in the first row.
- macOS sometimes brings `awdl0` back by itself. The guard looks every 10 s while serving and
  turns it off again; the log counts how often (`awdl_reapplied`).

Turning an interface off needs administrator rights, so it is done by a tiny helper that runs
as root and does nothing else (`awdl_helper.py`: it accepts two requests, "down" and "up", for
`awdl0` only). **Nothing installs it for you.** Until it is installed the guard prints
`AWDL left on: no helper` once and carries on; it never asks for a password.

    # personal Mac, once (asks for your password here, not later):
    sudo install -o root -g wheel -m 755 guard/awdl_helper.py /usr/local/libexec/swarm-awdl-helper
    sudo install -o root -g wheel -m 644 guard/com.swarm.awdl-helper.plist /Library/LaunchDaemons/
    sudo launchctl bootstrap system /Library/LaunchDaemons/com.swarm.awdl-helper.plist
    # remove:
    sudo launchctl bootout system/com.swarm.awdl-helper
    sudo rm /Library/LaunchDaemons/com.swarm.awdl-helper.plist /usr/local/libexec/swarm-awdl-helper

Company fleets: deploy the same two files and the `launchctl bootstrap` line from the MDM as a
root script or package (in Iru/Kandji, a Custom Script or Custom App library item).

**Untested on a Mac**: the helper, the LaunchDaemon, the route and interface readings. Only
the decision logic and the helper's request handling are tested (on Linux, with fakes). The
plist runs `/usr/bin/python3`, which exists only with Apple's command line tools installed.

## Privacy

Reads and logs hardware and power state only. Never application names, window
titles, network names (SSIDs), host names, calendar, file names or typed
content. Every log line passes a filter that keeps only numbers, booleans and
a fixed list of code words (`runner.safe`); a test feeds it names and paths
and checks they are dropped. `pmset -g` can print the names of processes
preventing sleep: only the fact that the note is present is kept.

## Files

| File | What | Tested here |
|---|---|---|
| `core.py` | the state machine, budget, warnings, risk; pure | yes |
| `config.py` | every threshold | yes |
| `traces.py` | made-up traces, closed-loop simulator, kit-log adapter | yes |
| `runner.py` | sampling loop, event queue, filtered JSON log | yes (fake clock) |
| `parsers.py` | `vm_stat`, `pmset -g`, `pmset -g therm`, `vm.swapusage` | yes, against assumed formats |
| `macos.py` | ctypes calls, sleep notifications, live sampler | policy and plumbing only; **calls untested** |
| `cli.py` | `selftest`, `watch`, `replay`, `leads`, `thresholds` | demo and replay paths only |
| `NOTES.md` | why each default, what is a guess, what is untested | |
| `awdl.py` | route / interface readings and the helper's client | parsers against assumed formats; **calls untested** |
| `awdl_helper.py`, `com.swarm.awdl-helper.plist` | the root helper that switches `awdl0`, and its LaunchDaemon | request handling with fakes; **never run as root, never installed** |
| `INTEGRATION.md` | the hooks the worker and coordinator need, and what is implemented | |
