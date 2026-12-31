# gumichain prototype: results

Everything below was produced by the code in this directory on 2026-12-29, on one Linux machine
with 2 CPU cores, Python 3.13, numpy 2.5.3. All processes ran on localhost.

**Read the timings with two warnings.**

1. Localhost timings say nothing about Wi-Fi, Thunderbolt or any real network. A hop here costs
   well under a millisecond of transport. The point of the tables is that the mechanisms work with
   real processes, sockets and signals, and whether the pause grows with context.
2. The machine was busy with other people's jobs during every measurement (1-minute load average
   3 to 11 on 2 cores, recorded per trial). Absolute numbers are inflated and noisy, by roughly a
   factor of two between otherwise identical cells. Orders of magnitude and the trend with context
   are trustworthy; small differences between rows are not.

## 2026-12-30: pipelined speculation

Full account in `SPECULATION.md` (design, formula, tables, what to run on the Macs, risks).
Same Linux machine, stand-in and null models. **Nothing here ran on a Mac or on MLX.**

Tests, final state of the tree (system `python3`, from `prototype/`):

| suite | command | result |
|---|---|---|
| invariant | `python3 tests/test_invariant.py` | **249 of 249 runs** (9 directed, 96 relayed, 48 direct, 96 relayed with speculation: depth 1 to 3, draft accuracy 0 / 0.5 / 0.9 / 1 or a worker's hint, greedy or sampled, drawn per seed). 256 further speculative runs (seeds 1 to 8) also held. |
| speculation | `python3 tests/test_spec.py` | **14 of 14** (includes a grid of 144 fault runs: depth x accuracy x sampling x standbys) |
| link counts | `python3 tests/test_onetrip.py` | **12 of 12** (9 as before, 3 new with speculation on) |
| secure / fail-over / guard / low redundancy | `tests/test_secure.py`, `test_ha.py`, `test_guard.py`, `test_lowred.py` | 9 of 9, 7 of 7, 8 of 8, 8 of 8 (unchanged tests) |
| text path | `python3 chat.py --selftest` | 50 checks (13 new: speculation with each draft, the comparison run, the MLX engine's drafts on the numpy stand-in) |
| MLX adapter on the numpy stand-in | `python3 engines/fake_engine_test.py` | 148 checks in 4 layouts (drafts: bookkeeping only) |

Emulated links (`measure_spec.py`, 8 ms sleep per slice, 4.65 ms each way to remote slices,
250 tokens per cell, oracle draft):

| layout | no speculation | 50 % asked (45 % realised) | 70 % (66 %) | 90 % (91 %) | ceiling (every guess right) |
|---|---|---|---|---|---|
| 2 slices, 2 machines, depth 1 | 26.88 ms | 22.82 (1.18x) | 21.23 (1.27x) | 19.17 (1.40x) | 18.05 |
| 3 slices, 3 machines, depth 1 | 46.32 ms | 37.15 (1.25x) | 32.00 (1.45x) | 25.24 (1.84x) | 22.82 |
| 3 slices, 3 machines, depth 2 | 46.32 ms | 38.93 (1.19x) | 30.56 (1.52x) | 21.98 (2.11x) | 18.48 |

Found while building it:

- A frozen primary that is in the middle of acknowledging a rollback had not been asked for
  the next step, so the step was not hedged and the chain waited for the silence detector.
  Before speculation a rollback only followed an edit; with speculation it follows every
  wrong guess. Fixed for runs with speculation on (the step is hedged anyway).
- Events that arrived while nobody was pumping the coordinator (between two `generate()`
  calls) were read after the timers ran, so a reply that was already there could count as
  silence. `_pump` now reads the queue first. Applies with and without speculation.
- The last slice must not be handed a position before its token is released, or a sampler
  that takes the position from the length of the token list (the one in `node/`) would draw
  for the wrong position. The scheduler enforces it; the sampler in `text.py` now takes the
  position from the step.

## 2026-12-29, evening: owner-guard hooks, zero-trust gaps, one shared spare + checkpoint holders

Three additions, in this order, on top of everything below. Same Linux machine (2 cores,
Python 3.13), everything on localhost, stand-in model. **Nothing here ran on a Mac, across two
machines or with a real model.** The machine was shared during the measurements (1-minute load
2 to 3.5 on 2 cores): pauses that are dominated by a fixed delay are stable, tokens-per-second
figures are not (see the overhead table).

### Tests (final state of the tree; system `python3`, commands from `prototype/` unless noted)

| suite | command | result |
|---|---|---|
| invariant, relayed + direct | `python3 tests/test_invariant.py` | **153 of 153 runs** (9 directed, 96 relayed, 48 direct); one directed check is new (`spot_check`) |
| secure mode | `python3 tests/test_secure.py` | **9 of 9** (4 new: roles, default pinning, revocation spreading by itself, renewal with 16 s certificates) |
| coordinator fail-over | `python3 tests/test_ha.py` | **7 of 7** (1 new: the backup listens only to its designated primary) |
| owner guard driving a real chain | `python3 tests/test_guard.py` | **8 of 8** (new file) |
| low-redundancy mode | `python3 tests/test_lowred.py` | **8 of 8** (new file; 4 + 12 + 2 + 1 + 1 + 1 + 5 + 1 cluster runs) |
| secure join | `cd ../join && python3 tests/run_tests.py` | **23 of 23** (1 new: signed role list) |
| owner guard, decision logic | `python3 ../guard/tests/run_tests.py` | **93 of 93** (7 new: AWDL policy, helper logic, parsers) |
| text path | `python3 chat.py --selftest` | SELFTEST PASSED (26 checks) |
| engine bookkeeping | `python3 engines/fake_engine_test.py` | ALL PASS |

Not re-run after these changes: `tests/test_invariant.py --selfcheck` (injected bugs), the
larger seed sweeps, `examples/cli_demo.sh`. `examples/cli_demo_secure.sh` was run once and passes.

### Step 1: owner-guard hooks (`worker.py`, `coordinator.py`, new `supervised.py`)

Built: pause intake, goodbye without exiting, unload / reload, risk and leaving-soon reports
used by the coordinator, `slice_bytes` feedback, a supervisor process that maps guard events to
those hooks, an injectable sample source so the guard's synthetic traces drive a real chain on
Linux, and the AWDL switch (decision logic + helper script; see `../guard/README.md`). The
table of what each guard event does is in `../guard/INTEGRATION.md`.

**Planned hand-off on the "docked, then unplugged" trace** (display off 5 s before sleep; the
guard samples once a second, so the warning arrived 4.0 s before the sleep; one run each)

| case | tokens generated | hand-off confirmed after the guard's stage 2 | longest gap between tokens around the hand-off | median gap |
|---|---|---|---|---|
| dedicated warm standby, relayed | 760 | 10 ms | 20 ms | 17 ms |
| dedicated warm standby, direct path | 700 | 3 ms | 22 ms | 18 ms |
| no standbys, one shared spare (load 20 ms, replay a few hundred positions, take over) | 790 | 227 ms | 24 ms | 16 ms |

Output equal to the reference in every run, no primary dropped, no token lost or repeated. The
client-visible pause is within one token interval because the old primary keeps serving until
its replacement is level. With real weights the third row needs the load time (1.1 s measured)
inside the warning; 4 s leaves room, the 2 s sleep hold alone would not.

Other guard tests: memory squeeze walks 0-1-2-3 and back 3-2-1-0 with the chain correct and the
worker a standby again; three brief wakes with the lid shut never load weights and never get
attached; the pause file unloads the worker 0.4 s after it appears (trace at 2x speed) and
removing it brings the worker back; the shared spare follows the highest reported risk and a
confident warning becomes a hand-off with zero drops.

### Step 2: zero-trust gaps (`join/guminet/roles.py`, `secure.py`, `worker.py`, `coordinator.py`, `ha.py`)

What was built and what remains is written out in `../join/THREAT_MODEL.md`, section "Roles,
renewal, pinning and pushed lists". In one line each:

| gap (from the list further down) | now |
|---|---|
| any member can be a coordinator | only devices with the `coordinator` role in the founder's signed list; default, not opt-in |
| worker-only device can send `net` / `load` / `stats` | refused (connection closed, counted in `unauth`) |
| backup trusts whoever replicates | only the designated primary (role + same device id); others never reach it |
| certificates not renewed | renewed at half-life by every process; the founder's own too (it was not, a real bug) |
| revocation fetch off by default, no push | fetch every 60 s by default; a changed list is pushed to connected peers. Measured: founder revokes, worker dropped 0.6 s and 1.9 s later in two runs with a 1 s fetch interval |
| first device to answer at an address is trusted | refused unless `--trust-first-contact` |
| nothing checks a worker's output | optional `--spot-check N`; limits below |

**Still true, and not fixable by anything above:** an enrolled worker in the chain (and each
standby, and now each checkpoint holder) receives hidden states in the clear, which can be
turned back into the prompt with the public weights; and it can return wrong hidden states.
Spot checks sample, need a standby, cannot say which replica is wrong, and in direct mode
compare buffers rather than what was sent.

### Step 3: one shared spare + checkpoint holders (`Cfg.checkpoint`, `--holder`, `--checkpoint N`)

Built (relayed path with `log=coord` only):

- **Engine interface**: optional `export_state(session, since) -> (fixed, appended)` and
  `import_state(fixed, appended_parts)`, and the attribute `replay_exact`. Implemented for the
  stand-in only. **Not implemented for the MLX engine.**
- **Holder**: any worker process, no weights. Per slice of a conversation it keeps the newest
  fixed-size state, the append-only state (KV) in consecutive parts, and the input calls since
  the last snapshot. Whole messages only; older-epoch writers are ignored.
- **Primary**: after sending its output, pushes the input it just applied; every N positions
  the fixed state plus the KV rows since the previous snapshot; a complete snapshot when it
  becomes primary, when the holder changes, after a rollback and after a lost message.
- **Decision on the output rule: a token MAY be released before the holder has its input.**
  In this mode the coordinator holds every slice's inputs (`log=coord`), which is what makes
  the token safe; the holder only shortens recovery. Whatever the holder lacks, or all of it
  if the holder is gone, is replayed from the coordinator. A direct-path variant, where the
  coordinator holds no hidden states, would need the holder's receipt before release; that is
  not built.
- **Spare**: floating, no weights, or (`--preload`) holding the weights of the slice whose
  primary is ranked riskiest. On a failure: load, fetch snapshot + log from the holder,
  replay the log as the same calls the primary made, take over under a new epoch.
- **Start on suspicion** (`--suspect-ms`): when a step is overdue by that much with no sign of
  life, the spare is attached as a standby and prepares; if the primary answers it stands
  down (back to the pool, weights kept); if the detector fires it is already level.
- Dedicated standbys (`--shadow`) are unchanged and can be combined with holders.

**Recovery pause after `kill -9` of the primary of slice 1** (ms; time from the kill to the
next token; spare weight load set to 1100 ms, the measured value for a 14-layer slice; kill
after 150 generated tokens; "preload" = the spare already held the right slice's weights)

| mode | context 200 | context 1000 | context 5000 (1 trial) |
|---|---|---|---|
| dedicated warm standby | 4, 8 | 13, 8 | 31 |
| plain replay by the spare (all inputs from the coordinator) | 1281, 1289 | 1806, 1453 | 4828 |
| checkpoint every 16 | 1140, 1170 | 1153, 1157 | 1211 |
| checkpoint every 64 | 1161, 1159 | 1176, 1175 | 1235 |
| checkpoint every 256 | 1194, 1214 | 1288, 1293 | 1398 |
| checkpoint every 64 + preload | 42, 27 | 57, 68 | 134 |

Of which the restore itself (fetch + import + replay of the tail), ms:

| snapshot interval | tail replayed | context 200 | context 1000 | context 5000 |
|---|---|---|---|---|
| 16 | 5 | 18, 34 | 25, 37 | 85 |
| 64 | 21 | 30, 30 | 48, 48 | 105 |
| 256 | 149 | 74, 88 | 157, 164 | 266 |

Bytes fetched from the holder: 1.4 MB, 4.6 MB and 21 MB at the three contexts (the stand-in's KV
is 4,096 bytes per token per slice).

**With a simulated link and a real-sized fixed state** (context 1000; every payload between
workers, holder and coordinator delayed by bytes x 8 / speed; fixed state padded to 21.5 MB per
slice, a third of the 64.4 MB measured; 2 trials wired, 1 trial Wi-Fi)

| mode | 1 ms per hop, 1 Gbit/s | 10 ms per hop, 100 Mbit/s |
|---|---|---|
| dedicated warm standby | 10, 13 | 43 |
| plain replay | 1688, 1497 | 1714 |
| checkpoint every 64 | 1435, 1478 (restore 296, 324) | 3349 (restore 2179) |
| checkpoint every 256 | 1488, 1454 (restore 359, 332) | 3378 (restore 2227) |
| checkpoint every 64 + preload | 356, 398 | 2234 |

**Frozen primary (`SIGSTOP`: no connection close), context 1000, localhost, detector 1000 ms**

| mode | pause ms |
|---|---|
| checkpoint every 64, wait for the detector | 2167, 2149 |
| checkpoint every 64, start on suspicion at 100 ms | 1268, 1267 |
| checkpoint every 64, suspicion at 100 ms + preload | 1006, 1005 |
| plain replay, wait for the detector | 2662, 2694 |
| plain replay, start on suspicion at 100 ms | 1777, 1624 |
| dedicated warm standby, hedge at 30 ms | 37, 36 |

**Steady state, nothing failing** (context 200, 300 tokens, localhost; two runs of the whole
table, the machine under different load)

| mode | tokens/s, run 1 | run 2 | bytes per token to holders, 3 slices | held by the holder at the end |
|---|---|---|---|---|
| 3 primaries only | 655 | 409 | - | - |
| dedicated warm standbys | 341 | 90 | - | - |
| checkpoint every 16 | 554 | 217 | 13,939 | 6.3 MB |
| checkpoint every 64 | 122 | 164 | 11,482 | 5.7 MB |
| checkpoint every 256 | 122 | 148 | 11,377 | 5.7 MB |
| checkpoint every 64, fixed state 21.5 MB per slice | 86 | 119 | 857,384 | 70.2 MB |
| checkpoint every 256, fixed state 21.5 MB per slice | 100 | 146 | 222,853 | 70.2 MB |

How to read these:

- **Checkpoint + log makes the pause independent of context**: 1.15 to 1.4 s from context 200
  to 5000, against 1.3 to 4.8 s for plain replay (raw rows, including superseded earlier runs, in `out/lowred.md`). Nearly all of it is the weight load
  (1.1 s). With the weights already there the pause is 30 to 130 ms on localhost and about
  0.36 to 0.40 s on the simulated 1 Gbit/s link with a real-sized state: consistent with the
  emulation's 0.3 to 0.5 s.
- **On the simulated 100 Mbit/s link the holder loses at context 1000** (3.3 s against 1.7 s):
  moving 26 MB takes 2.1 s, more than recomputing 1,150 positions. The comparison is tilted
  towards replay here, because the stand-in's hidden rows are 512 bytes and the real ones
  8,192: a real replay of 1,150 positions would also ship 9.4 MB. Still, over Wi-Fi the
  fixed state should be fetched only when the context is long, or the holder should sit on a
  wired machine. Nothing in the code makes that choice; it always tries the holder first.
- **Snapshot interval**: the tail replay costs about 1 ms per position here, so 16 against 256
  is 25 ms against 160 ms of pause at context 1000. What an interval costs in traffic depends
  on the fixed state: negligible with the stand-in's 2 KB, 21.5 MB / N per slice per token at
  the real size (857 KB per token at N = 64, 223 KB at N = 256). For the real model
  (64.4 MB fixed, 20,480 bytes of KV and 2 x 8,192 bytes of hidden per token for the chain)
  that is arithmetic, not a measurement: about 1.0 MB per token at N = 64, 0.29 MB at
  N = 256, 0.1 MB at N = 1024, plus a tail replay of N/2 positions on average
  (15 to 27 ms each step by step: 4 to 7 s at N = 512, which is too slow, so a real engine
  needs either small N on a fast link or batched replay of the tail with its inexactness).
- **Start on suspicion** removes the detector's second from the pause when the spare needs
  that long anyway, and with preload brings it down to the detector time itself (1.0 s): the
  prepared spare still waits for the detector before it takes over. Letting it answer first
  (hedging onto the spare) is not enabled in this mode.
- The tokens-per-second columns disagree with each other by more than the modes differ. They
  say only that pushing to a holder is not free on a 2-core machine running 5 processes.

**Batched replay that is not bit-exact** (`standin:inexact=1`: a forward call over T > 1
positions scales its input by 1 + 1e-9 T; `tests/test_lowred.py`, last test)

| what is replayed how | result |
|---|---|
| snapshot's tail, as the calls the primary made (default) | bit-identical state; tokens equal the reference in every low-redundancy test, half of which use this engine |
| a gap of up to 64 original calls from the coordinator, as those calls (default, `replay_exact_max`) | bit-identical; exact spot checks ran 30 times, 0 mismatches |
| longer catch-up from the coordinator, in batches of `replay_chunk` | the replica works and the chain carries on, but its state differs in the low bits (largest difference seen in a hidden row 3.6e-07 with this stand-in; 0.125 in logits was measured on the real model) |
| exact comparison (spot check, tolerance 0) against such a replica | would be a false alarm: skipped 30 of 30 times, counted in `spot_skipped` |
| comparison with tolerance 1e-3 | ran 30 times, 0 mismatches |
| snapshot's tail as one batch (`ck_tail="batch"`) | tokens happened to equal the reference in the one run; not guaranteed |

Chosen default: tails and short gaps are replayed call by call. What stays correct either
way is consistency among consumers: every replica's state is a deterministic function of the
inputs it was given, the downstream slices only ever see one primary's outputs per epoch, and
the coordinator's token log is the single truth for the client. What breaks with batched
replay is equality with a from-scratch single-process run and any bit-exact cross-check
between replicas. A full replay after losing the holder is still batched (beyond 64 calls),
so on a real engine that path is "correct but not bit-identical"; the tests force it to be
call by call (`replay_exact_max=10**6`) to keep the reference comparison meaningful.

**Measured on two real Macs the same evening (not by this code's tests; reported to us):** a
chain with layers 0:20 on an M5 Pro and 20:40 on an M4 Max, greedy decoding, gave the same
tokens as a single-Mac run for 113 tokens and then diverged; two single-process runs on the
same Mac that differ only in how the prompt is chunked diverged from each other at token 74.
Honest replicas on different chips, or on one chip with different batching, do not produce
bit-identical hidden states, and a near-tie token eventually flips. What follows from that:

- "Equal to the single-process reference" is the invariant of the **tests**, and it is valid
  there because every stand-in replica computes identically (and, with `inexact=1`, because
  the tests replay call by call). It is **not** the product invariant. The product invariant
  is: every consumer of a step consumed the same agreed input stream (one primary per slice
  per epoch, inputs identified by input id, the coordinator's token log the only truth for
  the client).
- After a take-over by a replica on another chip, or one rebuilt by batched replay, the
  continuation is valid but may differ from what the original primary would have produced.
  Nothing in the protocol treats that as an error: stale replies are fenced by epoch, sync
  tag and input id, never "verified" by comparing values; a returning old primary keeps only
  the prefix whose input ids match and its buffered outputs for other positions are refused by
  id; duplicate requests are answered from the buffer of whoever is primary now. (Checked by
  reading the code paths; the only value comparison anywhere is the optional spot check,
  which only logs.)
- A spot check between a primary and a standby on real hardware must therefore use a
  tolerance (`spot_tol`), preferably between same-chip pairs, and a mismatch is evidence to
  look at, not proof of a lie. With the default `spot_tol=0` the check is skipped for any
  replica whose engine does not declare `replay_exact` and whose state came from a batched
  replay; it does **not** know about chips, so on a mixed-chip chain exact checks would raise
  false alarms: set a tolerance there. What tolerance separates honest chip noise from a
  deliberate change has not been measured, and may not exist for small changes.

### Bugs found while building this

- `guminet serve` never renewed the founder's own certificate: after one lifetime no member
  could renew. Found by the 16-second-certificate test. Fixed in `FounderService`.
- `--preload` told the spare to load another slice's weights at the very moment a primary died
  (the dead slice had no primary, so it was not in the ranking). Found by the measurement
  (pause 2.3 s instead of 0.1 s). Fixed: no preload while a slice is waiting.
- The supervisor sent the stage report after the hook, so the coordinator briefly saw a worker
  go 2 -> 1 -> 2. Found by the memory-squeeze test. Fixed.

### Not finished, known weaknesses (this section's additions only; the older list below still applies)

Owner guard
- The macOS path of `supervised.py` (LiveSampler, SleepWatcher, sleep hold, route lookup) has
  never run. The AWDL helper has never run as root and was never installed.
- `gpu_op_max_ms` is carried, not enforced. `unload` frees what the engine's destructor frees;
  nothing clears a Metal cache. `load(budget)` loads the same slice or nothing.
- A worker that exited (stage 4) and came back must be offered to the coordinator by hand.
- The hooks were not put into the randomized invariant suite; they are covered by 8 directed tests.
- Guard under a coordinator fail-over (HA) and guard in secure mode: not tested.

Security
- Everything under "What this does NOT change" in `THREAT_MODEL.md`.
- The checkpoint holder is one more device that sees hidden states and full slice state.
- Spot checks: tested only with a constant injected error on one primary, never with a
  standby rebuilt after a failure on an inexact engine in direct mode.
- The frozen-primary case of "impostor heartbeats cannot hold off the backup" is true by
  construction (they never reach the timer) but only the killed-primary case is tested.
- `test_secure.py` now takes about 80 s (the renewal test alone waits 32 s).

Low-redundancy mode
- Relayed path with `log=coord` only. Not with `--direct`, not with `--log neighbour`, not
  with the backup coordinator (holders are not in the replicated state).
- No export/import for the MLX engine, so with a real model a holder could keep only the
  input log and recovery would replay all of it.
- A restore holds the worker's lock: other conversations on that worker wait for it.
- A frozen holder is not detected until a restore times out (`ck_timeout_s`, 1 s), which is
  added to that recovery. A dead holder's slices move to the remaining holders, which start
  from a fresh complete snapshot; with no holder left the mode silently becomes plain replay.
- After a take-over the new primary sends a complete snapshot (the whole KV to date). Until it
  lands, a second failure of the same slice restores from the older data and replays more.
- The holder keeps every KV part for the whole conversation and never compacts or expires
  them except after 10 idle minutes; memory grows with context (measured 5.7 MB for 3 slices
  at 500 positions with the stand-in).
- The link simulation delays a payload by bytes / speed and then delivers it at once. It does
  not model shared capacity, loss or congestion; two transfers at once do not slow each other.
- One shared spare means the second simultaneous failure waits for another device (tested:
  it waits, then recovers). Nothing rebalances or warns.
- Start on suspicion uses silence since the last sign of life (busy beacons count), so a
  worker that is alive but slow is not suspected; a suspected one that then answers costs a
  load and a restore on the spare for nothing (4 of 6 suspicions in the random test were false).
- Trial counts are 1 or 2 per cell.

## 2026-12-29, later the same day: direct data path, secure mode, backup coordinator

Three additions, built in this order on top of everything below. Same machine (2 cores, Linux,
Python 3.13, OpenSSL 3.5 in Python, `openssl` 3.0 command), everything on localhost, stand-in
model. The measurements in this section were taken when the machine was nearly idle (1-minute
load 0.2 to 1.2), unlike the older ones below. Nothing here was run on two machines, on macOS or
with a real model.

### Tests (final state of the tree)

| suite | command | result |
|---|---|---|
| invariant, relayed + direct | `python3 tests/test_invariant.py` | **152 of 152 runs pass**: 8 directed checks, 32 relayed combinations x 3 seeds (96), 16 direct combinations x 3 seeds (48) |
| injected bugs | `python3 tests/test_invariant.py --selfcheck` | every injected bug caught (same pattern as before: all four by the directed suite, `truncate_only` also by the random suite) |
| secure mode | `python3 tests/test_secure.py` | **5 of 5 pass** (the last one is 16 randomized invariant runs over TLS, 8 relayed + 8 direct) |
| coordinator fail-over | `python3 tests/test_ha.py` | **6 of 6 pass** (16 + 2 + 12 + 1 + 2 + 2 = 35 cluster runs) |
| secure join (unchanged package) | `cd ../join && python3 tests/run_tests.py` | **22 of 22 pass** |

A larger direct-mode sweep (`--direct 1 --no-directed --seeds 8 --first-seed 100`, 128 runs) passed
128 of 128 on the step-1 build; it was not repeated after the later fixes listed under "Bugs found".
`scripts/dev test` itself was not run here (it wants the `.venv` that `setup.sh` makes); the commands
it calls were run directly with the system Python.

New directed checks in `test_invariant.py`:

- `direct_every_slice`: direct mode, `kill -9` and `SIGSTOP` of the primary of slice 0, 1 and 2 in
  turn, with warm standbys + hedging and with cold standbys (12 fault runs); output equals the
  reference, the victim is no longer primary, the coordinator holds no hidden states.
- `direct_lost_push`: a standby is frozen while tokens flow (it misses pushes), is dropped, wakes,
  rejoins, catches up by pulling from the upstream buffer and is then made primary by killing the
  primary.

### Step 1: direct worker-to-worker data path

Built: source-routed pushes from primary to next primary and next standby, the last slice returning
the token to the coordinator; control reports from every worker to the coordinator; `pull` as the
idempotent "make sure you hold it and deliver"; the `ensure_ms` timer for lost pushes. Relayed mode
is unchanged and still the default (`--direct` / `Cfg(direct=True)` selects the new path). Design
in the README.

**Gap between tokens, relayed against direct** (`python3 measure_direct.py --secure`, plain-TCP
half; ms, median (p90), 80 tokens per cell, 3 slices, hedging off)

| setup | delay model | delay per hop | relayed | direct | direct / relayed |
|---|---|---|---|---|---|
| 3 primaries, no standby | reply hop only | 0 ms | 1.65 (1.75) | 1.51 (1.87) | 0.92 |
| 3 primaries, no standby | reply hop only | 5 ms | 18.67 (20.06) | 18.13 (18.73) | 0.97 |
| 3 primaries, no standby | reply hop only | 20 ms | 64.63 (65.33) | 63.83 (64.22) | 0.99 |
| 3 primaries, no standby | both directions | 5 ms | 34.82 (35.41) | 23.63 (24.23) | 0.68 |
| 3 primaries, no standby | both directions | 20 ms | 125.40 (126.59) | 84.09 (85.11) | 0.67 |
| warm standbys + output rule | reply hop only | 0 ms | 2.41 (2.78) | 2.29 (2.81) | 0.95 |
| warm standbys + output rule | reply hop only | 5 ms | 19.11 (20.03) | 18.62 (19.33) | 0.97 |
| warm standbys + output rule | reply hop only | 20 ms | 64.77 (66.02) | 64.27 (65.08) | 0.99 |
| warm standbys + output rule | both directions | 5 ms | 34.91 (36.08) | 24.04 (25.16) | 0.69 |
| warm standbys + output rule | both directions | 20 ms | 125.37 (126.63) | 84.56 (85.43) | 0.67 |

How to read it:

- "reply hop only" is the delay model the harness had: a worker delays what it *sends*, the
  coordinator-to-worker hop is free. Under it relayed already pays only 3 delays per token and
  direct pays 3 too, so it **cannot show the difference**; the rows are there to say so.
- "both directions" (new: workers also delay what the coordinator sends them, `in_delay_ms`) is the
  honest model. Relayed pays 2n = 6 delays, direct n + 1 = 4. Measured: 125 ms against 84 ms at
  20 ms per hop, 35 ms against 24 ms at 5 ms: **direct takes 0.67 to 0.69 of the relayed time**,
  which is the 4/6 the hop count predicts. With more slices the ratio tends to 1/2.
- With no delay the two are within noise of each other on localhost (1.5 to 2.5 ms per token).
- These are artificial delays on one machine. Real links were not measured.

What direct mode costs elsewhere: on a failure the step in flight is re-asked from the first slice
that has not reported it and travels down the chain again (one hidden state per slice, answered
from buffers). The pause after a worker failure in direct mode was **not measured** (`measure.py`
still drives relayed mode only); the invariant runs show it recovers, not how fast.

### Step 2: secure join wired in

Built: `--secure` on worker, `run` and `coord`; all connections over `guminet` mutual TLS;
device-id binding as described in the README; revoked peers dropped from open connections;
`mknet` and `examples/cli_demo_secure.sh` (`scripts/dev demo-secure`). `scripts/dev demo` was left plain:
the secure demo needs the `openssl` command and eight enrolments first, and it has not been run on
macOS (where `openssl` is LibreSSL), so making it the default would put an untested dependency in
front of the first thing a new user runs.

`tests/test_secure.py`:

| test | what it shows |
|---|---|
| `unenrolled_cannot_attach` | a plain-TCP worker and a worker enrolled in another network are refused in the chain and as late joiners; a secure worker does not answer a plain-TCP `hello` and refuses a certificate from another CA; a coordinator with no certificate cannot build a chain of secure workers |
| `revoked_worker_dropped_and_kept_out` | the primary of slice 1 is revoked mid-answer; it keeps serving until the new list has been distributed (the window, asserted); then the coordinator drops it although the connection was open, the answer continues correctly, it cannot re-attach, and another worker refuses its connection |
| `identity_binding` | an enrolled device is refused at an address pinned to another device; cannot push forged hidden states into a session, reset it, or read its output buffer; cannot take over a dead worker's port |
| `coordinator_allow_list` | with `--coordinator-id` a worker refuses any other member as coordinator |
| `invariant_secure_under_faults` | 16 randomized runs (kills, freezes, SIGTERM, edits, slow links) over TLS, relayed and direct |

**TLS overhead per hop** (`python3 measure_tls.py`: one frame with payload to a worker and a tiny
reply, best batch median of 7 x 300 round trips)

| payload | plain TCP round trip | mutual TLS round trip | extra per hop |
|---|---|---|---|
| 64 x float64 (stand-in model) | 55 us | 61 us | 6 us |
| 4096 x float64 (a 4096-wide model, one token) | 57 us | 80 us | 23 us |
| 1 MB (a 128-token batch of those) | 486 us | 645 us | 159 us |

Opening a connection: plain TCP 0.07 ms, mutual TLS 2.02 ms (median of 30; best 0.05 / 1.73).

So about 6 to 25 microseconds per hop for one token's hidden state, and about 2 ms per **new**
connection (the handshake, with both certificates and the revocation list checked). New
connections happen at attach, on the first push between two workers, and on every `pull`
(replay), which opens a fresh one each time.

End to end (`measure_direct.py --secure`, TLS half; same cells as the table above):

| setup | delay model | delay per hop | relayed | direct | direct / relayed |
|---|---|---|---|---|---|
| 3 primaries, no standby | reply hop only | 0 ms | 1.74 (1.97) | 1.57 (1.86) | 0.90 |
| 3 primaries, no standby | reply hop only | 5 ms | 18.96 (19.79) | 18.21 (19.10) | 0.96 |
| 3 primaries, no standby | reply hop only | 20 ms | 64.93 (66.07) | 63.92 (64.70) | 0.98 |
| 3 primaries, no standby | both directions | 5 ms | 34.83 (35.74) | 23.41 (23.88) | 0.67 |
| 3 primaries, no standby | both directions | 20 ms | 125.87 (127.00) | 84.39 (84.91) | 0.67 |
| warm standbys + output rule | reply hop only | 0 ms | 2.46 (2.74) | 2.50 (2.76) | 1.01 |
| warm standbys + output rule | reply hop only | 5 ms | 19.62 (21.05) | 18.91 (19.68) | 0.96 |
| warm standbys + output rule | reply hop only | 20 ms | 65.23 (66.65) | 64.34 (65.59) | 0.99 |
| warm standbys + output rule | both directions | 5 ms | 34.81 (36.10) | 24.05 (24.95) | 0.69 |
| warm standbys + output rule | both directions | 20 ms | 125.74 (126.63) | 84.58 (85.37) | 0.67 |

Against the plain-TCP table the difference per token is 0.06 to 0.2 ms with no artificial delay,
which is at the edge of what this measurement resolves, and nothing visible once a link delay
of 5 ms is added.

### Step 3: backup coordinator

Built: `coord` subcommand (primary or `--backup-role`), `HAClient`; replicate-before-release;
take-over under the next term from the replicated token log; fencing at the backup and at the
workers; resume by token index. Design in the README and at the top of `gumichain/ha.py`.

`tests/test_ha.py` (3 primaries + 3 standbys, primary and backup coordinator as processes, the
client in the test process; the client raises if it is sent token i while holding another count):

| test | runs | what it shows |
|---|---|---|
| `kill_primary_coordinator_at_random_points` | 16 | `kill -9` at the first token, near the last and at two random points; direct and relayed; warm and cold standbys. Output equals the reference |
| `stale_coordinator_is_fenced` | 2 | primary frozen (SIGSTOP), backup takes over on silence, answer finishes; the old primary is woken, is refused, exits with status 7; 12 more tokens are then generated correctly |
| `worker_and_coordinator_killed_together` | 12 | coordinator and the primary of slice 0 / 1 / 2 killed at the same moment; direct and relayed; warm and cold |
| `backup_dies_first` | 1 | backup killed: primary continues unprotected, output correct |
| `frozen_backup_stops_primary` | 2 | backup frozen: the primary stops with status 8 (default), or continues with `--on-backup-silence continue` |
| `failover_secure` | 2 | fail-over over mutual TLS, direct and relayed: the backup is another enrolled device, allowed to take the session because the primary named it |

**Pause seen by the client** (`python3 measure_ha.py`; longest wait for a token after the fault, 5
runs per row, tokens correct in 40 of 40)

| data path | context | fault | pause median | pause worst | normal gap | runs | tokens correct |
|---|---|---|---|---|---|---|---|
| relayed | 20 | kill | 24 ms | 25 ms | 2.7 ms | 5 | 5/5 |
| relayed | 20 | freeze | 524 ms | 527 ms | 2.6 ms | 5 | 5/5 |
| direct | 20 | kill | 25 ms | 27 ms | 2.6 ms | 5 | 5/5 |
| direct | 20 | freeze | 523 ms | 523 ms | 2.8 ms | 5 | 5/5 |
| relayed | 1000 | kill | 27 ms | 29 ms | 5.3 ms | 5 | 5/5 |
| relayed | 1000 | freeze | 523 ms | 530 ms | 6.1 ms | 5 | 5/5 |
| direct | 1000 | kill | 25 ms | 27 ms | 5.8 ms | 5 | 5/5 |
| direct | 1000 | freeze | 521 ms | 523 ms | 5.0 ms | 5 | 5/5 |

- kill: about 25 ms on localhost, independent of context here. It is made of the client noticing
  the closed connection and retrying (20 ms sleeps), the backup noticing the closed replication
  connection, connecting to six workers, one sync round, and one repeated step.
- freeze: the pause equals the **timers**, not the work: the backup waited 300 ms of silence
  (`--takeover-ms`) and the client 500 ms (`silence_s`) before trying the other coordinator; the
  longer one decides. With the defaults (1000 ms and 1500 ms) expect about 1.5 s.
- The cost of replication in normal running (one round trip to the backup per token) was not
  measured separately; the "normal gap" column includes it.

### Bugs found while building these

- **A reply to "no control connection" crashed the connection handler** and the crash was
  swallowed by an exception filter I had widened. A worker that received a push while its
  coordinator was gone (exactly the fail-over case) silently closed the worker-to-worker
  connection, and the next push on it was lost. Found by the fail-over test (1 run in about 5
  hung). Fixed; handlers now print unexpected errors instead of hiding them.
- **A lost "done" report had no recovery when the worker already held the positions** (a repeated
  step): the lost-push timer only looked at positions, not at an output that was owed. Fixed
  (`_owes`).
- **A TLS socket was closed by one thread while another was still reading it**, so the file
  descriptor could be reused by a new connection that the old TLS object then wrote into: a
  legitimate handshake failed with "unexpected message" about once in 20 runs of one test. Fixed
  by closing each socket in one place after both threads have left it; 40 consecutive runs of that
  test then passed. It is the kind of race that may have a sibling.

### Limits and weaknesses of the new parts

Direct path:
- **On the data path the epoch is defence in depth, not the guarantee.** What makes a duplicate or
  a late push from a replaced worker harmless is the input-id check plus the engine being
  deterministic (two replicas produce the same bytes for the same inputs). A real engine that is
  not bit-identical across machines breaks this in direct mode exactly as it breaks hedging in
  relayed mode.
- A lost push costs `ensure_ms` (250 ms) before the coordinator reacts; a frozen mid-chain primary
  without hedging is replaced after about `detect_ms` from then. On slow links the timer also
  fires when nothing is lost and causes needless resyncs (counted as `ensures`; 75 in the 152-run
  suite, whose links are artificially stalled).
- Recovery of a slice needs a live upstream replica that still has its output buffer. If a slice
  and the slice upstream of it lose all replicas together, upstream is rebuilt first (same as
  `--log neighbour`). Workers' output buffers still grow without bound (already listed below).
- Workers must be able to reach each other directly. Nothing was done about NAT or firewalls.
- Pause after a worker failure in direct mode: not measured.

Secure mode:
- **One level of trust.** An enrolled worker still sees the hidden states it computes on and can
  return wrong ones; nothing verifies a worker's output. The "who may push into a session" list is
  every worker the coordinator has admitted, not just the upstream slice.
- **Revocation is only as fast as the list travels.** The founder has it at once; every other
  device keeps accepting the revoked one until it has fetched the list. Fetching is off unless
  `--crl-sync-s` is given and needs the founder reachable. The test distributes the list by
  calling the fetch for every device and asserts the window before it.
- Without `dev-id@host:port` in the chain the coordinator trusts whichever enrolled device first
  answers at an address.
- `net` (artificial delay), `stats`, `load` and `ping` are open to any member. By default any
  member may act as coordinator (`--coordinator-id` restricts it). A backup coordinator accepts
  replication from any member: an enrolled attacker could feed it a false state.
- Certificates last 7 days and nothing here renews them; a long-running worker keeps its open
  connections past expiry and fails new handshakes until it is renewed (`guminet renew`) —
  untested here.
- Every `pull` opens a new TLS connection (about 2 ms). Not pooled.
- Reader and writer threads share one TLS socket per connection. That is common practice with
  Python's `ssl` but one close race was found (above).
- Not run on macOS / LibreSSL, not run across machines. `scripts/dev demo` is still plain.

Backup coordinator:
- **One backup, one fail-over.** After taking over, the new coordinator has no backup and does not
  recruit one. The backup must be started with the same flags as the primary (settings are not
  replicated).
- **Two nodes cannot tell a dead peer from an unreachable one.** A backup that goes silent stops
  the primary (status 8): safe, but the answer ends, and the client then finds no coordinator.
  With `--on-backup-silence continue`, or when the replication connection is *reset* by a network
  fault while both are alive, the old primary carries on unprotected while the backup takes over.
  Until the workers have seen the new term both can hand tokens to a client. In this prototype
  those tokens are identical (greedy decoding is deterministic, the client de-duplicates by
  index), so the stream stays right; **with sampling it would not be**. A real deployment needs a
  third party (a witness or a quorum). Only freeze and kill were tested, not partitions.
- If the primary dies before the backup has received the first snapshot (the prompt), the backup
  has nothing to take over and the client gives up after its timeout.
- Take-over waits for a `hello` from every worker it knew: one frozen worker delays it by up to
  `--hello-s` (5 s). Not measured.
- A client that waits longer than its silence timer for a token (a long recovery) switches
  coordinators needlessly. Harmless (it resumes by index) but it adds delay.
- The `coord` server handles one conversation, one client at a time, generation only (no edits /
  rewinds over the client protocol), and needs `--direct` or `--log neighbour`.
- The workers' fence is per conversation: an old coordinator is shut out of the session that was
  taken over, not out of the worker.

## Summary

- **Invariant: holds.** Tokens equal `reference_generate` in 102 of 102 runs of the default suite
  (6 directed scenarios plus all 32 on/off combinations of shadow, hedge, floating spare, goodbye
  and log location, 3 seeds each) and in 256 of 256 runs of a larger sweep (8 more seeds per
  combination), under random `kill -9`, SIGSTOP/SIGCONT, SIGTERM, slow-network injection, refused
  messages and edits. All 182 measurement trials and all 80 blocks of the rule benchmark also matched.
- One failure was found on the way and fixed: a hang (not a wrong token) in 1 of 192 runs of an
  earlier sweep. See "Bugs found".
- **Pause after `kill -9`:** cold recovery 0.2 s / 0.8 s / 8.9 s at context 200 / 1000 / 5000.
  With a fed standby 20 to 54 ms at every context, with or without hedging.
- **Pause after a silent freeze (SIGSTOP):** cold recovery 1.2 s / 1.7 s / 7.1 s. Standby without
  hedging 1.0 s at every context (the detector timeout). Hedge plus standby 41 to 52 ms at every
  context.
- **Crash and freeze cost the same only with hedge plus standby** (28 / 20 / 46 ms against
  45 / 41 / 52 ms). Without hedging the freeze costs the detector timeout more than the crash.
- **Goodbye (SIGTERM):** 5 to 42 ms at every context for every mechanism, including cold
  recovery at context 5000, because the leaver keeps serving while its successor replays.
- **Output rule** (release a token only after the standbys acknowledged receipt of its inputs):
  no measurable cost without stalls; 14% slower when 5% of hops stall for 100 ms.
- **Lag bound:** never triggered without stalls; with stalls and a bound of 1 token it held the
  primary back on 125 of 1000 tokens (14% slower); a bound of 4 never triggered.

## Commands

```
python3 tests/test_invariant.py                                   # out/invariant.txt        110 s
python3 tests/test_invariant.py --seeds 8 --first-seed 100 --no-directed   # out/invariant_sweep.txt  281 s
python3 tests/test_invariant.py --selfcheck                       # out/selfcheck.txt        about 4 min
python3 measure.py --faults kill,silent --runs 5 --runs-big 3 --out out/measure      # 1034 s
python3 measure.py --faults term --runs 5 --runs-big 3 --mechs "cold,floating,hedge + shadow" --out out/goodbye   # 195 s
python3 measure_rule.py                                           # out/rule.md              about 2 min
sh examples/cli_demo.sh                                           # out/cli_demo.txt
```

The default suite meets the "few minutes on 2 cores" limit. The full measurement set does not
(about 20 minutes); `python3 measure.py --ctx 200 --runs 3` is the one-minute version.

## Invariant test

Each random run picks 2, 3 or 4 slices, a network (none; 1 ms + jitter; or jitter plus 8% of
replies stalled 20 or 60 ms, sometimes with 3% of forwards refused), thresholds (hedge 8 to 30 ms,
detector 150 or 250 ms), an undo window of 3, 6 or 16 positions, the output rule on or off and a
lag bound of 0, 1 or 4. It generates 3 to 6 segments of 2 to 10 tokens. Between segments it may
edit: drop the last 1 to 12 tokens and force a different one, which makes every replica roll back.
1 to 4 faults land at random tokens on a random attached replica: `kill -9`, SIGSTOP for 30 to
600 ms then SIGCONT, or SIGTERM. A killed or leaving worker is replaced by a new process (a
floating spare when the spare mechanism is on, otherwise a worker that already holds the slice).
Every segment is compared with `reference_generate` on the edited prefix.

Default suite (`out/invariant.txt`):

```
directed protocol               ok 
directed stale_reply            ok 
directed stale_rejoin           ok (undo by snapshot 6, by reset 0)
directed two_sessions           ok 
directed neighbour_only         ok (pulled 98 positions from neighbours, 0 from the coordinator)
directed engine_plug            ok 
shadow=0 hedge=0 spare=0 goodbye=0 log=coord      3/3 ok
shadow=0 hedge=0 spare=0 goodbye=0 log=neighbour  3/3 ok
...
shadow=1 hedge=1 spare=1 goodbye=0 log=neighbour  3/3 ok
shadow=1 hedge=1 spare=1 goodbye=1 log=coord      3/3 ok
shadow=1 hedge=1 spare=1 goodbye=1 log=neighbour  3/3 ok
runs=102 failures=0 wall=110s
totals: {'attaches': 597, 'drops': 132, 'eofs': 96, 'fault_kill': 88, 'fault_stop': 103, 'fault_term': 48, 'goodbyes': 45, 'hedge_wins': 74, 'hedges': 158, 'lag_wait_ms': 1108.8242530822754, 'lag_waits': 15, 'nacks': 105, 'promotions': 117, 'pulled': 2014, 'replayed': 2690, 'resyncs': 698, 'rollbacks': 203, 'rule_skipped': 768, 'rule_wait_ms': 2321.749687194824, 'rule_waits': 108, 'stale_rejoins': 1, 'stale_replies': 67, 'undo_by_reset': 297, 'undo_by_snapshot': 533}
INVARIANT HOLDS in all 102 runs
exit 0
```

Larger sweep, 8 seeds per combination (`out/invariant_sweep.txt`), every combination 8/8:

```
runs=256 failures=0 wall=281s
totals: {'attaches': 1558, 'drops': 383, 'eofs': 279, 'fault_kill': 259, 'fault_stop': 245, 'fault_term': 141, 'goodbyes': 133, 'hedge_wins': 170, 'hedges': 353, 'lag_wait_ms': 1210.7057571411133, 'lag_waits': 21, 'nacks': 244, 'promotions': 296, 'pulled': 4548, 'replayed': 9321, 'resyncs': 1788, 'rollbacks': 538, 'rule_skipped': 2050, 'rule_wait_ms': 4310.424566268921, 'rule_waits': 287, 'stale_rejoins': 9, 'stale_replies': 163, 'undo_by_reset': 780, 'undo_by_snapshot': 1285}
INVARIANT HOLDS in all 256 runs
exit 0
```

What the counters show was exercised in those 358 runs: 347 kills, 348 freezes, 189 SIGTERMs,
244 hedge wins, 413 promotions, 6562 positions pulled from a neighbour's buffer, 12011 replayed
from the coordinator's log, 741 edits, 1818 rollbacks done from snapshots and 1077 by throwing the
session away and replaying (edit deeper than the undo window), 230 replies fenced off as stale,
349 refused messages followed by a resync, 10 frozen workers that came back holding positions the
conversation had since dropped.

### Self-check: can the test fail?

Four bugs can be switched on with the environment variable `GUMICHAIN_BUG`:

- `truncate_only`: the engine's rollback truncates the KV cache and leaves the recurrent state.
- `accept_stale`: the coordinator accepts any reply for the position in flight (no epoch, tag or
  input-id check).
- `pos_only_dedupe`: a worker treats "same position" as a duplicate without comparing input ids.
- `no_epoch_fence`: a worker accepts messages from an older epoch.

```
injected bug truncate_only / random suite       -> CAUGHT (exit 1, 2s)
injected bug truncate_only / directed suite     -> CAUGHT (exit 1, 4s)
injected bug accept_stale / directed suite      -> CAUGHT (exit 1, 4s)
injected bug pos_only_dedupe / directed suite   -> CAUGHT (exit 1, 4s)
injected bug no_epoch_fence / directed suite    -> CAUGHT (exit 1, 4s)
injected bug accept_stale / random suite        -> CAUGHT (exit 1, 46s)
injected bug pos_only_dedupe / random suite     -> NOT CAUGHT (exit 0, 58s)
injected bug no_epoch_fence / random suite      -> NOT CAUGHT (exit 0, 56s)
self-check: every injected bug was caught
```

Every bug is caught by at least one suite, and the clean build passes both. Three caveats:

- `pos_only_dedupe` and `no_epoch_fence` are caught only by the directed protocol check. The random
  suite cannot reach them. With one ordered TCP stream per worker and a rollback sent before every
  new attempt, a worker never sees the same position with a different id, and a stale message can
  arrive after a newer one only through a second connection. Each check covers for the other.
- `accept_stale` was missed by the random suite in two earlier self-check runs (0 of 48 each) and
  caught in the last one. It needs an edit to land on a position while an old answer for that
  position is still in flight. The directed scenario `stale_reply` builds exactly that and fails
  every time under the bug.
- Removing only the coordinator's epoch comparison (`no_fence_check`) is caught by nothing here:
  the per-replica sync tag and the input id reject the same replies. The fence did fire 230 times
  in the runs above, but always on replies the other two checks would also have rejected.

## Measurements

`measure.py`. 3 slices of 4 layers. One conversation per cell with a random prompt of the stated
length. Each trial kills the primary of one slice (slices in rotation) at a random moment inside a
token interval, then the lost process is replaced and everything catches up before the next trial.
5 trials per cell, 3 at context 5000.

**pause = the longest wait for a token after the signal.** The brief's definition (signal to next
token) under-reports: when the killed slice has already passed the current token on, that token
still arrives a few milliseconds later and the stall hits the following one. With that definition
"cold recovery, silent freeze, context 1000" would read 5 ms instead of 1724 ms. The literal number
is kept per trial as `next_ms` in `out/measure.jsonl`. The normal gap is not subtracted; it is in
the third table.

Settings: hedge threshold 30 ms, detector timeout 1000 ms, spare weight-load delay 200 ms, log=coord, 3 slices of 4 layers, 2 CPU cores.  Total 1034 s.

**Pause after kill -9 (EOF visible)** (ms; longest wait for a token after the signal; median / worst over runs)

| mechanism | ctx 200 median | ctx 200 worst | runs | ctx 1000 median | ctx 1000 worst | runs | ctx 5000 median | ctx 5000 worst | runs |
|---|---|---|---|---|---|---|---|---|---|
| cold recovery (replay all) | 207 | 233 | 5 | 841 | 961 | 5 | 8863 | 9070 | 3 |
| floating spare | 403 | 441 | 5 | 1047 | 1208 | 5 | 19339 | 19948 | 3 |
| hedge only (cold standby) | 205 | 236 | 5 | 910 | 1037 | 5 | 15816 | 17594 | 3 |
| shadow only | 31 | 36 | 5 | 25 | 38 | 5 | 54 | 56 | 3 |
| hedge + shadow | 28 | 41 | 5 | 20 | 37 | 5 | 46 | 47 | 3 |

**Pause after silent stop (SIGSTOP, no EOF)** (ms; longest wait for a token after the signal; median / worst over runs)

| mechanism | ctx 200 median | ctx 200 worst | runs | ctx 1000 median | ctx 1000 worst | runs | ctx 5000 median | ctx 5000 worst | runs |
|---|---|---|---|---|---|---|---|---|---|
| cold recovery (replay all) | 1220 | 1282 | 5 | 1724 | 1812 | 5 | 7123 | 7751 | 3 |
| floating spare | 1464 | 1483 | 5 | 1868 | 2036 | 5 | 7704 | 7782 | 3 |
| hedge only (cold standby) | 211 | 253 | 5 | 660 | 885 | 5 | 4227 | 5521 | 3 |
| shadow only | 1003 | 1016 | 5 | 1008 | 1018 | 5 | 1016 | 1021 | 3 |
| hedge + shadow | 45 | 47 | 5 | 41 | 56 | 5 | 52 | 61 | 3 |

**Steady-state speed before the fault** (tokens per second = 1 / median gap, and that median gap in ms; median over all trials)

| mechanism | ctx 200 tok/s | ctx 200 gap ms | ctx 1000 tok/s | ctx 1000 gap ms | ctx 5000 tok/s | ctx 5000 gap ms |
|---|---|---|---|---|---|---|
| cold recovery (replay all) | 80 | 12.5 | 86 | 11.7 | 40 | 25.2 |
| floating spare | 136 | 7.4 | 92 | 10.9 | 37 | 27.2 |
| hedge only (cold standby) | 114 | 8.8 | 85 | 11.8 | 44 | 24.4 |
| shadow only | 53 | 18.9 | 51 | 19.8 | 26 | 39.2 |
| hedge + shadow | 48 | 21.0 | 50 | 20.0 | 31 | 32.4 |

1-minute load average during the trials: min 3.6, median 7.8, max 11.2 (2 cores).

Per-conversation state held by one slice (4 layers, largest replica): ctx 200: 0.9 MB, ctx 1000: 4.2 MB, ctx 5000: 20.5 MB

Tokens equal to the single-process reference in 130 of 130 trials.

**Pause after SIGTERM (goodbye)** (ms; longest wait for a token after the signal; median / worst over runs)

| mechanism | ctx 200 median | ctx 200 worst | runs | ctx 1000 median | ctx 1000 worst | runs | ctx 5000 median | ctx 5000 worst | runs |
|---|---|---|---|---|---|---|---|---|---|
| cold recovery (replay all) | 9 | 13 | 5 | 5 | 19 | 5 | 21 | 29 | 3 |
| floating spare | 5 | 11 | 5 | 7 | 14 | 5 | 11 | 15 | 3 |
| hedge only (cold standby) | 11 | 15 | 5 | 6 | 16 | 5 | 22 | 31 | 3 |
| hedge + shadow | 8 | 10 | 5 | 7 | 14 | 5 | 42 | 46 | 3 |

(`out/goodbye.md`; load average 2.7 to 3.7 during that run. The row labelled "hedge only" is there
because the filter word "cold" matched it.)

What the tables say:

- Replay dominates cold recovery and grows with context: about 0.7 to 0.8 ms per token per slice at
  context 200 and 1000, 1.8 ms at 5000 (attention over a longer cache, and a busier machine).
  A normal step through one slice took about 4 to 8 ms under the same load, most of it process
  scheduling. Replay in the stand-in is not batched, so a real engine should replay faster per token.
- The three cold rows (cold recovery, floating spare, hedge only) do the same replay. The spread
  between them at context 5000 (8.9 s, 15.8 s, 19.3 s) is machine load: the prompt build for the
  same context took 25 s, 52 s and 56 s in those three cells. The spare adds its 200 ms load delay.
- A fed standby removes the replay. The pause no longer depends on context.
- Hedging removes the wait for the detector. Hedge plus standby is the only row that is flat across
  context and across the kind of failure.
- Hedge with a cold standby helps on a freeze (no 1 s wait) but still replays.
- Feeding standbys halves the speed on this machine (about 50 against 80 to 136 tokens per second
  at context 200). That is two cores doing twice the arithmetic, not a protocol cost. On separate
  machines the standby computes on its own CPU.

### Output rule and lag bound

`measure_rule.py`: fed standby per slice, hedging on, variants interleaved on the same workers.
The receipt travels the same artificial network as other replies.

**localhost, no added delay** (4 blocks of 120 tokens per variant, load average 4.7)

| variant | tok/s median | min | max | vs rule off | rule waits per 1000 tokens | mean rule wait ms | lag waits per 1000 tokens | mean lag wait ms | hedges per 1000 tokens |
|---|---|---|---|---|---|---|---|---|---|
| rule off | 201.4 | 141.5 | 432.4 | +0% | 0 | 0.0 | 0 | 0.0 | 0 |
| output rule on | 247.3 | 140.6 | 432.8 | +23% | 167 | 1.0 | 0 | 0.0 | 0 |
| lag bound 4 | 193.9 | 148.1 | 448.8 | -4% | 0 | 0.0 | 0 | 0.0 | 0 |
| lag bound 1 | 222.4 | 120.5 | 426.8 | +10% | 0 | 0.0 | 0 | 0.0 | 0 |
| rule + lag bound 1 | 217.0 | 172.0 | 304.5 | +8% | 83 | 0.8 | 0 | 0.0 | 0 |

**5 ms per hop + 0-3 ms jitter** (4 blocks of 60 tokens per variant, load average 3.7)

| variant | tok/s median | min | max | vs rule off | rule waits per 1000 tokens | mean rule wait ms | lag waits per 1000 tokens | mean lag wait ms | hedges per 1000 tokens |
|---|---|---|---|---|---|---|---|---|---|
| rule off | 39.1 | 36.3 | 39.7 | +0% | 0 | 0.0 | 0 | 0.0 | 0 |
| output rule on | 40.5 | 39.0 | 41.3 | +4% | 12 | 0.8 | 0 | 0.0 | 0 |
| lag bound 4 | 40.3 | 39.1 | 42.6 | +3% | 0 | 0.0 | 0 | 0.0 | 0 |
| lag bound 1 | 38.5 | 37.2 | 41.9 | -2% | 0 | 0.0 | 0 | 0.0 | 0 |
| rule + lag bound 1 | 40.5 | 40.3 | 41.6 | +3% | 29 | 2.1 | 0 | 0.0 | 0 |

**20 ms per hop + 0-10 ms jitter** (4 blocks of 30 tokens per variant, load average 3.2)

| variant | tok/s median | min | max | vs rule off | rule waits per 1000 tokens | mean rule wait ms | lag waits per 1000 tokens | mean lag wait ms | hedges per 1000 tokens |
|---|---|---|---|---|---|---|---|---|---|
| rule off | 12.2 | 12.0 | 12.3 | +0% | 0 | 0.0 | 0 | 0.0 | 575 |
| output rule on | 12.2 | 11.9 | 12.5 | +0% | 0 | 0.0 | 0 | 0.0 | 467 |
| lag bound 4 | 12.3 | 11.8 | 12.5 | +1% | 0 | 0.0 | 0 | 0.0 | 658 |
| lag bound 1 | 12.4 | 12.2 | 12.4 | +2% | 0 | 0.0 | 0 | 0.0 | 450 |
| rule + lag bound 1 | 12.4 | 12.2 | 12.6 | +2% | 0 | 0.0 | 0 | 0.0 | 458 |

**5 ms per hop, 5% of hops stall 100 ms** (4 blocks of 60 tokens per variant, load average 3.1)

| variant | tok/s median | min | max | vs rule off | rule waits per 1000 tokens | mean rule wait ms | lag waits per 1000 tokens | mean lag wait ms | hedges per 1000 tokens |
|---|---|---|---|---|---|---|---|---|---|
| rule off | 37.1 | 34.9 | 38.1 | +0% | 0 | 0.0 | 0 | 0.0 | 188 |
| output rule on | 31.9 | 28.5 | 34.6 | -14% | 162 | 49.0 | 0 | 0.0 | 138 |
| lag bound 4 | 36.5 | 34.5 | 41.0 | -1% | 0 | 0.0 | 0 | 0.0 | 204 |
| lag bound 1 | 31.8 | 27.6 | 36.4 | -14% | 0 | 0.0 | 125 | 37.3 | 158 |
| rule + lag bound 1 | 28.5 | 26.3 | 33.3 | -23% | 192 | 48.9 | 0 | 0.0 | 171 |

Token mismatches against the reference: 0

- Without stalls the output rule is free within noise. The receipt leaves the standby as soon as
  the message is read, while the primary still has to compute and reply, so it usually arrives
  first. The "+23%" on localhost is noise (blocks ranged from 141 to 432 tokens per second).
- With 5% of hops stalling for 100 ms the rule costs 14%: a stalled receipt holds the token and
  a hedge cannot route around it, because the rule asks for that particular standby's receipt.
- The lag bound never triggered without stalls. With stalls, a bound of 1 token triggered on 125 of
  1000 tokens (mean wait 37 ms), a bound of 4 never. In the invariant runs (random settings) it
  triggered 36 times in 358 runs.
- With 20 ms + 0 to 10 ms per hop the 30 ms hedge threshold fires on about half the tokens. That is
  the threshold sitting inside the jitter band, not a failure, and it cost nothing visible here.
- Limits: the rule only waits for a standby that has been fully caught up at least once. A token
  released while a slice has no such standby is counted (`rule_skipped`) and not blocked. No test
  here proves the guarantee the rule is meant to give; with `--log coord` the coordinator holds the
  inputs anyway.

### CLI run

`sh examples/cli_demo.sh` (seven workers started through the CLI, 20 ms per hop, `kill -9` of the
slice-1 primary half a second in; lines filtered to layout events):

```
[   0.023] attach ('127.0.0.1', 7101) as primary of slice 0 (epoch 1)
  [   0.023] attach ('127.0.0.1', 7102) as primary of slice 1 (epoch 2)
  [   0.023] attach ('127.0.0.1', 7103) as primary of slice 2 (epoch 3)
  [   0.023] attach ('127.0.0.1', 7104) as standby of slice 0 (epoch 4)
  [   0.023] attach ('127.0.0.1', 7105) as standby of slice 1 (epoch 5)
  [   0.023] attach ('127.0.0.1', 7106) as standby of slice 2 (epoch 6)
   0  +  119.1 ms  360
>>> kill -9 primary of slice 1 (pid 20942)
  [   0.382] drop <127.0.0.1:7102 primary s1 sent=15 acked=14>: eof
  [   0.382] promote ('127.0.0.1', 7105) to primary of slice 1: primary lost (epoch 7)
  [   0.382] attach ('127.0.0.1', 7109) as standby of slice 1 [spare: load] (epoch 8)
60 tokens in 4.49 s (13.4 tok/s incl. prompt); stats {'hedges': 3, 'hedge_wins': 0, 'promotions': 1, 'drops': 1, 'eofs': 1, 'nacks': 0, 'stale_replies': 0, 'replayed': 22, 'pulled': 0, 'attaches': 7, 'goodbyes': 0, 'rollbacks': 0, 'resyncs': 7}
matches single-process reference: True
```

## Compared with the emulator

1. **`kill -9` is not a silent failure.** The kernel closes the dead process's sockets and the
   coordinator reads EOF within a millisecond. The emulator charged every death a 1000 ms detector
   wait; here "standby only" recovers from a kill in 25 to 54 ms. The emulator's numbers
   (about 1.0 s for shadow alone) are right for the other kind of failure: a frozen process, a
   sleeping laptop, a pulled cable. Measured for a freeze: 1003 / 1008 / 1016 ms.
2. **Hedge plus standby matches the emulator:** 41 to 52 ms after a freeze against the emulator's
   30 to 45 ms, flat in context.
3. **Replay cost is the opposite assumption.** The emulator assumed replay at a tenth of a step.
   Here an un-batched replay step costs about the same arithmetic as a normal step, but a normal
   step is dominated by the hop, so replay came out about 5 times cheaper per token per slice than
   a live step anyway.
4. **The hedge storm cannot occur in this build.** There is no speculation and no pipelining, so
   each slice has at most one unreturned step. The "time only the oldest unreturned step" rule is
   implemented but trivially satisfied. It is not evidence about the storm.
5. **A hedge must not be allowed to take the floating spare.** A stall made a slice claim the only
   spare as its hedge target; the spare was then bound to that slice and another slice that really
   lost its replica had nothing to rebuild on. The emulator's replacements were unlimited.
6. **A woken worker does little damage on its own.** It starts applying the messages queued before
   it was dropped, but its first reply hits a closed socket and it stops after one or two. The
   stale state it then holds is found by comparing input ids when it rejoins.
7. **Goodbye is as good as the emulator said**, and better for cold recovery: the pause is one
   normal gap even at context 5000 because the leaver serves until the successor has replayed. That
   needs the leaver to stay long enough (60 s grace in the measurement; the worker default is 3 s).
8. **Epoch, sync tag and input id overlap.** In this hub-and-spoke layout no single one of them is
   necessary; see the self-check.

## Bugs found while building

- **Hedge fired 50 ms late.** The loop ran timers after acting on the layout, so a hedge decided
  by a timer was only sent on the next wake-up of the event loop. Pause after a freeze was 91 ms
  instead of about 40. Found by the measurement, not by the invariant test. Fixed by running
  timers before layout maintenance.
- **Hedge consumed the floating spare (hang).** 1 of 192 runs of an earlier sweep
  (`out/invariant_sweep_before_fix.txt`: shadow=0 hedge=1 spare=1 goodbye=0 log=coord, seed 100)
  stopped for 15 s with one slice holding no replica while the spare sat idle as another slice's
  hedge target. Fixed: a hedge only uses a worker that already holds the slice. 256 of 256 after.
- **A promoted standby could lose its pending answer.** If it had already been asked for the
  output under the old epoch, the reply was fenced off and never asked for again. Found by reading
  the code before the first run; the new primary is now always asked again.
- **The pause metric was wrong** (see Measurements). First tables showed 5 ms pauses for cold
  recovery after a freeze.
- **Test seeds were not reproducible** (Python's randomized string hash). Fixed.

## What does not work or was not finished

(For the direct path, secure mode and the backup coordinator see "Limits and weaknesses of the
new parts" in the 2026-12-29 section near the top.)

- **Not run on two machines, on Wi-Fi, on Thunderbolt, or with MLX.** The two-machine walkthrough
  in the README is untested instructions. The MLX plug point is tested only with a template that
  wraps the stand-in.
- **Hub and spoke, not a true chain.** The coordinator relays every hop, so a token costs two
  network traversals per slice instead of one. Workers do not forward to each other.
- **The coordinator is a single point of failure.** It is never killed in any test. It holds the
  token list, and with `--log coord` every slice's inputs.
- **No speculation or pipelining**, so no hedge storm and no flushes from wrong guesses. Edits in
  the test stand in for flushes.
- **Replay is not shape-faithful.** A standby fed live sees the same call shapes as the primary. A
  replica rebuilt by replay gets its history in batches. With an engine whose batched and
  token-by-token results differ in the last bits, a rebuilt replica is not bit-identical. The
  stand-in hides this by construction. This is the first thing to check with MLX.
- **Deterministic engines only.** Nothing handles two replicas on different hardware producing
  slightly different hidden states.
- **Output rule guarantee not proven by a test**, and it does not block when a slice has no
  caught-up standby.
- **The hedge threshold is a fixed number.** Not adaptive to the link.
- **Memory is unbounded:** the coordinator's log, each worker's output buffer (512 bytes per
  position per slice here), and the full id list sent on every sync.
- **One standby per slice.** Two losses in the same slice before a replacement is ready are
  survived only by replay (tested: it works, with a pause).
- **A hedge-only slice with only a floating spare has no hedge target** (consequence of the fix
  above). It falls back to EOF or the detector.
- **Failure of a pull's source mid-transfer** is handled in code (retry from the other upstream
  replica) but no test hits it deliberately.
- **No authentication or encryption.** Workers accept commands from anyone who can connect.
- **Measurements were taken on a loaded machine** and not repeated on a quiet one.
- A worker holds one global lock, so two sessions on one worker run one after the other (tested for
  correctness with two concurrent clients, not for speed).
