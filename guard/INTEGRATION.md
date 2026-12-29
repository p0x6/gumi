# Wiring the guard into the worker and coordinator

**Status (2026-12-29, evening): the hooks below exist in `prototype/` and are tested on Linux**
with the guard's synthetic traces driving a real chain of worker processes
(`python3 prototype/tests/test_guard.py`, 8 tests). **The macOS path (LiveSampler,
SleepWatcher, the sleep hold, the AWDL helper and route lookup) has still never run**: `supervised.py` wires it as described
here, untested. Nothing has been tried with a real model: "unload" on the stand-in drops numpy
arrays, not Metal buffers.

    python3 -m swarmchain supervised -- --port 7001 --layers 0:6            # a Mac: live guard (UNTESTED)
    python3 -m swarmchain supervised --trace docked --trace-start 391 -- --port 7001 --layers 0:6   # any OS

## What the guard gives you

```python
from guard import GuardConfig
from guard.runner import GuardRunner
from guard import macos                      # Mac only

cfg = GuardConfig.load()                     # ~/.swarm/guard.json overrides
runner = GuardRunner(cfg, macos.LiveSampler(cfg))
runner.subscribe(on_event)                   # or: runner.events.get()  (queue.Queue)
policy = macos.SleepPolicy(runner.on_will_sleep, runner.on_wake, cfg.handoff_window_s,
                           on_cancelled=runner.on_sleep_cancelled)
macos.SleepWatcher(policy).start()
runner.worker_attached = True                # the sleep hold now waits for handoff_done()
runner.start()                               # background thread, 1 sample a second
```

Events (`e.kind`, `e.t`, `e.data`):

| Event | Data | Worker must |
|---|---|---|
| `stage` n=0 | | accept requests |
| `stage` n=1 | `why` | stop accepting new requests; finish the token in hand |
| `stage` n=2 | `why` | say goodbye now (hand off primary); may stay on as a standby |
| `stage` n=3 | `why` | unload weights (free the Metal buffers), keep the process |
| `stage` n=4 | `why` | exit the worker process |
| `budget` | `bytes`, `gpu_op_max_ms` | size the NEXT load to `bytes`; never grow a loaded slice |
| `leaving_soon` | `lead_s`, `confidence`, `cause` | forward to the coordinator |
| `risk` | `score`, `safe_now`, `level` | forward to the coordinator |
| `eligible` / `ineligible` | `reasons` | informational (the stage already reflects it) |
| `wake` | `gap_s` | drop connections; expect stage 3 for 60 s |

Stages are announced one step at a time and in order, so a jump from 0 to 3
arrives as 1, 2, 3 in the same tick: do them in that order. Coming back is
3 -> 2 (load weights, size from the last `budget`) -> 1 -> 0, each after a wait.
The first event is always `stage n=3`.

Pure form for tests: `state, events = guard.decide(state, sample, cfg)`.

## What is implemented, and where

The guard runs in a small supervisor process, `prototype/swarmchain/supervised.py`
(standard library only). It starts the worker as a child and drives it through JSON lines
on the child's stdin (`worker --ctl-stdin --start-unloaded`); the child answers on stdout.
If the supervisor dies, the worker exits. The same hooks are plain methods on `Worker` for
anyone who embeds the guard in-process.

| Guard event | Worker hook (`worker.py`) | What the coordinator does (`coordinator.py`) |
|---|---|---|
| `stage` 0 | `resume_intake()` | the worker is an attach candidate again |
| `stage` 1 | `pause_intake()`: a NEW session id and a spare `load` are refused (`nack`, "intake paused"); sessions already open go on | a pool worker at stage >= 1 is not attached to anything; a refusal puts the replica back in the pool |
| `stage` 2, going up | `goodbye(stay=True)`: sends `goodbye {stay}` to every coordinator, waits up to `handoff_window_s` for `bye_ack`, then reports `handoff_done` (the supervisor calls `runner.handoff_done()`). The process, weights and sessions stay | brings a standby up to date (attaching one, or the shared spare, if needed), promotes it, keeps the old primary **as the standby**, answers `bye_ack`. No timeout involved |
| `stage` 3 | `unload()`: tells the coordinators first, then drops the engine and every session; process, port and enrolment stay; reports `slice_bytes 0` | takes the replica off its slice at once (no failure detector wait) and keeps the connection; the slice is recovered like any lost replica |
| `stage` 3 -> 2 | `load(budget)`: reports the intended `slice_bytes` BEFORE allocating, refuses if it is larger than the budget, loads the home slice | learns the layers are back; still not a candidate until stage 0 |
| `stage` 4 | the supervisor stops the worker process (SIGTERM: ordinary goodbye, then exit) | releases it |
| `stage` 3 after 4 | the supervisor starts the worker again, unloaded, on the same port | must be told (`add_worker`): a refused address is forgotten, and discovery is not wired in |
| `budget` | remembered by the supervisor, passed to the next `load`, forwarded in the report | stored (`Rep.budget`), not used for decisions |
| `risk` | `report(stage, budget, risk, safe_now)` -> message `guard` on every change | without dedicated standbys (`shadow` off), the free replica (the one shared spare) shadows the slice whose primary has the highest risk, if that is >= `risk_min` (0.30), and moves when another slice is riskier by `risk_margin` (0.10). Candidates are ordered: holds the slice already, then `safe_now`, then lowest risk |
| `leaving_soon` | `leaving_soon(lead_s, confidence, cause)` -> message `leaving` | counts as risk + 1 for `warn_hold_s` (60 s): a standby is attached and fed at once. With confidence >= 0.5 and lead <= 30 s the hand-off starts immediately, without waiting for the worker's own goodbye |
| `wake` | `wake()`: closes the coordinator connections | sees the connections close, retries, gets a `hello_ack` with stage 3 |
| `eligible` / `ineligible` | logged by the supervisor | nothing (the stage reflects it) |
| (worker -> guard) | `slice_bytes` on every load/unload -> `runner.set_slice_bytes(n)` | |
| (every tick) AWDL | `GuardRunner._awdl_tick` applies `core.AwdlPolicy` through `runner.awdl_actuator`: on a Mac the client of the root helper (`guard/awdl.py`, `awdl_helper.py`), in trace mode a recorder. The supervisor supplies `worker_alive`, the worker's pid and (Mac) `route_wifi` from the addresses the worker reports (`peers`) | nothing |

`hello_ack` and `stats_ack` carry `guard {stage, budget, risk, safe_now}`, `intake`,
`floating`, `slice_bytes`.

A worker started without `--layers` is a floating spare: `load` now makes it drop one slice
and load another (it used to load once only).

### Measured (localhost, stand-in model, `tests/test_guard.py`)

"Docked, then unplugged": the display goes off 5 s before sleep; the guard samples once a
second, so the warning arrived 4.0 s before the sleep in every run.

| case | hand-off confirmed after the guard's stage 2 | longest gap between tokens around the hand-off | median gap |
|---|---|---|---|
| dedicated warm standby, relayed | 10 ms | 20 ms | 17 ms |
| dedicated warm standby, direct path | 3 ms | 22 ms | 18 ms |
| no standbys, one shared floating spare (loads, replays a few hundred positions, takes over) | 227 ms | 24 ms | 16 ms |

One run each. The client saw no pause: the standby is brought level while the old primary
keeps serving, and the switch is one message. With a real model the shared-spare row is
bounded by the weight load (1.1 s measured for 6.9 GB from a warm disk cache) plus the replay,
which still fits a 4 s warning but not a 2 s sleep hold on its own.

### Where this differs from the plan above, and what is missing

- **Stage 1 means "no new sessions" strictly.** A worker at stage 1 or 2 is therefore not
  given a *new* conversation even as a standby. It stays on as standby only for conversations
  it already holds (that is what happens after a stage-2 hand-off).
- **`gpu_op_max_ms` is not enforced.** It is carried in the report and stored
  (`Worker.guard`); no engine chunks its evaluations by it. A real MLX engine must.
- **`unload` frees memory only as far as the engine's destructor does.** The stand-in drops
  its arrays. For MLX, clearing the Metal cache has to be added to the engine (not done).
- **`load(budget)` loads the same home slice or nothing.** It does not pick a smaller slice
  to fit a smaller budget; the coordinator does not use `budget` to re-plan the chain.
- **Returning after an exit (stage 4)** needs someone to offer the address again
  (`Coordinator.add_worker`); the test does that by hand.
- **The sleep hold is untested.** `runner.handoff_done()` is called when the coordinators
  confirm, but whether macOS then sleeps earlier was never observed.
- **A hand-off needs somewhere to go.** With no standby and no free spare the worker's
  `goodbye(stay)` times out (`handoff_done ok=false`) and the slice is lost when the Mac goes.
- **Several coordinators.** The hooks talk to every coordinator connected to the worker, but
  only one coordinator at a time was tested.
- A yielding worker can still win a hedge and be promoted for a moment; it is then handed off
  again. Not exercised by a test.

## What the guard does not do

It does not talk to the network, load models or measure GPU time. It does not
know the worker's real memory use: `set_slice_bytes` is trusted.
