# node/: the beta (`swarmnode`)

The product layer behind `./swarm init | join | up | chat | status ...`. User documentation is
`../BETA.md`; this file is for whoever works on the code.

**Everything here was written and tested on Linux.** The model is a stand-in (swarmchain's
numpy engine, and the MLX engine code against `prototype/engines/fake_mlx`), the owner guard's
readings are a fixed always-eligible source, and the firewall is a switch. No line of this
package has run on macOS. macOS-only paths are marked `macOS only, UNTESTED` (or `UNTESTED ON A
MAC`) where they live: the live guard wiring in `agent.py`, `awdlcmd.py`, `home.machine_info`,
and, new with the optimisations below: `links.parse_ifconfig` / `parse_hardware_ports` /
`hardware_kinds` (what `ifconfig` and `networksetup -listallhardwareports` print),
`home.rss_bytes` on macOS (`ps -o rss=`), `home.low_io_priority` (`setiopolicy_np`),
`home.trim_malloc` (`malloc_zone_pressure_relief`), `NodeWorker._mx_call` (MLX's
`get_active_memory` / `get_cache_memory` / `clear_cache` on the engine's own thread), the real
download from huggingface.co in `fetch.py`, and loading a folder that holds only some weight
files with the real MLX engine.

## What is built on what

| this package | uses, unchanged in behaviour |
|---|---|
| `worker.py` `NodeWorker` | `swarmchain.worker.Worker` (subclass): a floating worker; adds reverse attach, node facts, budget-checked `load`, `unload`, renewal over the link |
| `chain.py` `ChainCoordinator` | `swarmchain.coordinator.Coordinator` (subclass): connections through a dialler callback, top-k sampling, `NeedReplan`, per-answer timing, message counters, `repath()` / `path_dead()` (moving a connection to another network path) |
| `service.py` `Conv` | one `ChainCoordinator` per kept conversation (swarmchain's Coordinator holds exactly one conversation and is single-threaded; that is not changed) |
| `links.py`, `fetch.py`, `smooth.py` | nothing of swarmchain: interface kinds; partial downloads through `huggingface_hub`; steady output |
| `agent.py` | `swarmchain.supervised.Supervisor` (subclass `Slot`), `guard.runner.GuardRunner` |
| `enrol.py` | `swarmnet` founder / enrol; `netio.py` wraps `swarmchain.secure.Sec` |
| `chatfmt.py`, `service.py` | `swarmchain.text` (tokenizer, chat template, sampler) |

Changes made outside this folder, all additive:

- `prototype/swarmchain/text.py`: `top_k_of`, `pick_token_top_k`.
- `prototype/swarmchain/worker.py`: `want="topk:K"` in `_out` (wire version 2); a worker accepts
  an older coordinator (`check_version(..., older_ok=True)`).
- `prototype/swarmchain/wire.py`: `VERSION = 2`.
- `join/swarmnet/enroll.py`: `join(..., dial=)`: the TCP connection of an enrolment may be opened
  by the founder; `join/swarmnet/founder.py`: `FounderService.for_dialled`, `serve_dialled`.
- `swarm`: the beta commands; the old `chat` demo is now `chat-demo`; `SWARM_PYTHON`.

The macOS app and the dashboard talk to `control.py` (the local control server, with
`dashboard.html`); every endpoint is documented in `CONTROL_API.md`. `./swarm up` is that same
control process with the node started and its lines on the terminal.

## Processes and connections

```
Mac A (ran init): ./swarm up                         Mac B (ran join): ./swarm up
  node agent ── owner guard                             node agent ── owner guard
   ├ coordinator service (threads)                       ├ worker slot 0  (swarmnode.worker)
   │   links · planner · chain · jobs                    └ worker slot 1
   │   enrolment service (swarmnet)
   │   HTTP endpoint 127.0.0.1:8080
   ├ worker slot 0   (loopback to the service)
   └ worker slot 1
```

- **Link**: one standing connection per worker process to the coordinator service, mutual TLS,
  pinned device ids. Opened by whichever side can: the worker dials the coordinator's node
  port and sends `{"t":"attach","slot"}` (reverse attach), and the coordinator dials every
  address it knows for an enrolled Mac that has no link. After that the coordinator speaks
  first (`hello`), exactly as on a connection it dialled. Over the link: `hello`, `node` (the
  Mac's facts: budget of the whole Mac, model files, AWDL, addresses), guard reports, `ping`
  (round trip, four times a second), `load` / `unload`, `dialback`, `status` (pushed every 2 s so
  `./swarm status` works on a Mac that cannot reach the coordinator), `renew_req` / `renew_ack`.
- **Chain connection**: the Coordinator's own connection to each worker in the layout. If the
  link was dialled by the coordinator it dials again; if the worker dialled, the coordinator
  asks over the link (`dialback` + nonce) and the worker opens a second connection. Workers are
  named `("node:<device id>", slot)` inside the chain, so the direction can change without the
  chain noticing. **On this connection a generated token is exactly one request and one reply**
  (checked in `two_macs_join_up_chat` with counters at the coordinator's socket boundary, on
  the reverse-attached TLS path; `prototype/tests/test_onetrip.py` checks the same with a
  frame-counting proxy on plain TCP). Pings and status pushes travel on the link, not here.
- **Clients** (`chat`, `status`): a connection to the node port (or, on the coordinator Mac,
  its loopback port) whose first frame is `{"t":"client","op"}`. `status` is answered to any
  enrolled device, `chat` only to devices with the `client` or `coordinator` role.
- Only the relayed data path is used. Workers never send each other anything. With three or more
  Macs the coordinator may ask one to try a connection (mutual TLS, then closed) to another that
  went quiet: `reach` / `reach_ack`, see `HEALTH.md`.

## The service's rules

- **Plan** (`plan.py`, pure): usable Macs = connected, complete model with the same
  fingerprint as the coordinator's, guard stage 0, a budget. Coordinator's Mac first, then
  largest budgets, as few Macs as fit; cuts minimise the fullest Mac's share of its budget
  using per-layer bytes from the safetensors headers (`model.py`); 5% working room. Leftover
  budget: one warm spare for the riskiest slice (guard risk; a remote Mac before the
  coordinator's own), then standbys (then `shadow` + `hedge` are switched on in the chain).
- **A plan in force stays** while its Macs can hold their slices, unless a fresh plan has fewer
  Macs in the chain or brings the first slice home. Extras are added without rebuilding.
- **Is a Mac gone?** `health.py` and `HEALTH.md`. A Mac that is only suspected keeps its layers in
  the plan, and nothing is planned meanwhile.
- **Re-plan**: at idle when a Mac of the chain is gone, backing off (stage ≥ 2) or offers less
  than it holds; mid-answer only on `NeedReplan` (a slice with nobody left: at once
  when its Mac said goodbye or was judged gone, else after `SWARM_GRACE_S`) or any chain error. The answer's tokens
  so far are fed to the new chain and generation continues (sampling is keyed by position, so
  the continuation is the same).
- **Prefix re-use** (`chatfmt.py`, `Service._feed`): the request's ids are compared with the
  chain's token list; only what follows the common prefix is fed, after a rollback if needed.
  A follow-up that returns the previous answer unchanged re-uses the generated ids themselves.
- **Memory**: a worker refuses a `load` larger than the budget its guard gave it; a Mac's two
  slots share the Mac's budget (`Agent.slot_budget`).
- **Several conversations at once** (`Service.max_conv`, default 4; 4 more wait; then `Busy`,
  HTTP 429). Each kept conversation is a `Conv`: its own `ChainCoordinator` (own session id, own
  connections to every worker of the layout) and its own thread. The workers key all state by
  session id and serialise their engine behind one lock; `worker.FairRLock` grants it in
  arrival order, and a conversation has one request in flight, so the conversations take
  strict turns at each Mac. An **anchor** chain (`Service.chain`, never generates) is what the
  plan, spares and health are read from, as the single chain was before.
  - Which conversation a request belongs to: `Service._pick` (session id; else exact
    continuation; else longest common prefix if it covers half of the kept conversation; else a
    new one; else roll back the best match or evict the least recently used idle one).
  - State budget: `_evict` (count and the estimate 64 MB + 20 kB x tokens; the measured size
    the workers report is shown next to it). Eviction closes the Coordinator, which sends
    `drop` for its session to every worker.
  - Recovery: `plan_gen` goes up whenever the layout is (re)built (`_bump`), which also sets
    `.superseded` on every conversation's Coordinator so that its event loop raises within 50 ms
    in its own thread. The first conversation to fail takes `build_lock` and re-plans once
    (`_recover_shared`); the others find a newer generation and only build a Coordinator on it
    and replay. Idle conversations are forgotten at a re-plan.
  - **Limits that remain.** Interleaved, not batched: one engine step at a time per Mac. A
    floating spare told to load another slice drops every conversation's session on it. A
    conversation kept across a re-plan is replayed from its token list, not resumed
    (`Coordinator(resume=)` exists in swarmchain but changes terms and is not used here). With
    shadowing standbys every conversation is computed twice, as before. Revocation: the
    service retires every Coordinator when a certificate is revoked (swarmchain's own check
    answers only the first Coordinator that asks).
- **Paths** (`Service._path_loop`, `links.py`): candidates per Mac are `out:<its address>` (the
  coordinator dials) and `in:<our address>` (the worker dials back, `dialback` with `via`).
  Each is pinged over a real mutual-TLS connection (6 exchanges, first dropped; median and
  worst), every `SWARM_PROBE_S` (30) and when either side's interface list changes
  (`SWARM_IFACE_S`, 3). The best is used by `_dial_data`; a change is applied by
  `ChainCoordinator.repath()` in each Coordinator's own thread between answers (new connection
  dialled and greeted, then swapped in; the session survives because it belongs to the session
  id). A path that disappears: `_path_gone` -> `path_dead` -> the worker keeps its slice and is
  dialled again at once over what is left (`ChainCoordinator._hold`). The planner's cost is the sum of the chain's round trips (`plan.link_ms`).
- **Model files** (`model.py`, `fetch.py`): the manifest (which shard holds which layers),
  `have` (which layers a Mac can load), `NodeView.have` / `can()` in the planner, `Plan.proposal`
  and `Service._needs` when files are what is missing. The agent re-reads the folder every 5 s
  while the model is incomplete and restarts its workers when a model appears.
- **Loads**: `_hint_warm` sends `warm` as soon as a plan is computed (before the settle time
  and the load); the worker reads the slice's files at idle I/O priority while its guard is at
  stage 0. `NodeWorker.unload` reports memory before/after, calls the engine's cleanup hook if
  it has one (`close` / `cleanup` / `release` / `unload`), clears MLX's buffer cache and trims
  the allocator.
- **Not built: keeping loaded layers across a re-plan.** The engine interface is
  `Engine(model_path, layer_start, layer_end)`: a new range means a new engine, and the worker
  drops the old one first. The hook that would make "load only the difference" possible, to be
  added in `prototype/engines/mlx_engine.py` (not owned by this package):
  `Engine.reslice(layer_start, layer_end) -> dict(loaded_bytes, freed_bytes)`: keep the module
  tree, `mx.eval` only the parameters of layers that are new, replace the layers that left by
  empty modules and `mx.clear_cache()`, re-point `is_first` / `is_last` (embedding, norm, head),
  and invalidate sessions (their caches are per layer: `Session.caches` would be re-cut to the
  new range, or dropped). `NodeWorker._dispatch("load")` would call it when the new range
  overlaps `self.layers` and fall back to today's unload + load otherwise.

## History (numbers only)

The coordinator appends JSON lines to `$SWARM_HOME/history/usage-YYYY-MM.jsonl` (folder 0700, files
0600, newest 12 monthly files kept) for a future placement planner. Workers write nothing, and
nothing is sent anywhere. Kinds: `answer` (model, asking Mac or `api`, token counts, times, the Macs
that held slices; `new_tokens` = generated; `stop` is `replanned` when it finished after a re-plan),
`node` (online / goodbye / offline / dropped), `plan` (slices and spares, on change) and `sample`
(every 10 minutes, and at start and stop) and `blip` (a Mac went quiet or crashed: `HEALTH.md`). Never text, token ids, addresses or client session ids
(`session` is the coordinator's own counter). Device ids and model names are recorded as they are.
Off: `up --no-history`, `SWARM_HISTORY=0` or `"history": false` in `settings.json`. Read it with
`./swarm history [--days N] [--json]`; delete it by deleting the folder.

## Environment switches

`SWARM_HOME` (default `~/.swarm`), `SWARM_RESULTS_DIR`, `SWARM_API_KEY`, `SWARM_PYTHON` (launcher).
Failure detection: `SWARM_HEALTH_*` and `SWARM_OLD_TIMEOUTS=1` (`HEALTH.md`).
Only with the old time-outs: `SWARM_PING_S` (1), `SWARM_LINK_DEAD_S` (6), `SWARM_DETECT_MS` (5000
with a real model).
Tuning: `SWARM_SETTLE_S` (2), `SWARM_GRACE_S` (2), `SWARM_HANG_S` (120), `SWARM_LOAD_TIMEOUT_S` (900),
`SWARM_RENEW_CHECK_S` (300), `SWARM_MAX_CONVERSATIONS` (4), `SWARM_MAX_KEPT_CONVERSATIONS` (8),
`SWARM_CONV_STATE_MB` (1024), `SWARM_CONV_BASE_MB` (64), `SWARM_CONV_PER_TOKEN_KB` (20),
`SWARM_SESSION_TTL_S` (1800), `SWARM_PROBE_S` (30), `SWARM_IFACE_S` (3), `SWARM_MODEL_CHECK_S` (5),
`SWARM_WARM` (`0` = never warm the file cache).
Tests only: `SWARM_TEST_BUDGET`, `SWARM_TEST_TICK`, `SWARM_TEST_INBOUND` (`refuse` | `blackhole`),
`SWARM_TEST_ADDRS`, `SWARM_TEST_HOP_MS`, `SWARM_TEST_LOAD_DELAY_MS`, `SWARM_TEST_AWDL`, `SWARM_FAKE_MLX`,
`SWARM_TEST_COMPUTE_MS` (the stand-in takes this long per step, inside the engine lock),
`SWARM_TEST_IN_MS` (delay on requests), `SWARM_TEST_ADDR_MS` (delay per address prefix),
`SWARM_TEST_IFACES` / `<SWARM_HOME>/test-ifaces` (pretend interfaces), `SWARM_TEST_HWPORTS`,
`SWARM_TEST_NET` (a network that fails on command: `testnet.py`), `SWARM_TEST_HANG_FILE`,
`SWARM_TEST_DISK_BPS` (a pretend disk and file cache), `SWARM_FETCH_TOTAL`.
Debugging: `kill -USR2 <pid of up>` writes every thread's stack to `~/.swarm/run/stacks.log`;
worker stderr is in `~/.swarm/run/worker-N.log`.

## Tests

    python3 node/tests/run_tests.py            # everything, about TIMEFULL minutes on 2 cores
    python3 node/tests/run_tests.py --fast     # the subset in ./swarm test, a little over a minute
    python3 node/tests/run_tests.py --list
    python3 node/tests/bench_concurrency.py    # throughput against conversations at once, real Macs' timings injected

`tests/vmac.py` runs each virtual Mac as real `swarmnode` processes with its own `SWARM_HOME`.
`tests/fakehub.py` is a stand-in for the Hugging Face hub on localhost that the real
`huggingface_hub` library downloads from (`HF_ENDPOINT`).

### Results (2026-12-30, Linux, 2 cores, Python 3.13, system `python3`)

| suite | command | result |
|---|---|---|
| beta end to end | `python3 node/tests/run_tests.py` | **252 of 252 checks in 28 tests** (about 255 s) |
| beta, fast subset (in `./swarm test`) | `python3 node/tests/run_tests.py --fast` | 151 of 151 checks in 14 tests (71 to 78 s) |

Throughput with the real Macs' timings injected into the stand-in (8 ms of computing per slice
per token, one step at a time per Mac; 4.65 ms each way between the coordinator's Mac and
every other; `bench_concurrency.py --tokens 120`). "ideal" is what those timings allow if
software cost nothing: min(N / (slices x 8 + remote Macs x 9.3 ms), 1 / 8 ms).

| conversations at once | 2 Macs: together (ideal) | each | 3 Macs: together (ideal) | each |
|---|---|---|---|---|
| 1 | 35.3 (39.5) | 35.3 | 21.4 (23.5) | 21.4 |
| 2 | 71.5 (79.0) | 35.8 | 42.6 (47.0) | 21.3 |
| 3 | 107.2 (118.6) | 35.8 | 64.7 (70.4) | 21.6 |
| 4 | 113.0 (125.0) | 28.3 | 85.8 (93.9) | 21.4 |
| 8 | 112.9 (125.0) | 14.1 | 114.2 (125.0) | 14.3 |

Other numbers from the tests (all on the stand-in / pretend devices, none on a Mac):

- Paths: a link with 4 ms injected each way measures 8.2 to 8.3 ms, one with 0.2 ms each way
  under 1 ms; a new interface is in use about 1 to 2 s after it appears (probe every 1 s in the
  test, 30 s by default plus the 3 s interface poll); the second slice's round trip dropped by
  the difference; pulling the fast link mid-answer: the answer completes, no re-plan.
- Files: a Mac holding 2 of 6 layers fetched 38% of the weight bytes; the Mac given layers 3-6
  of a model whose layer 4 is split over two files fetched 64% (2 of 3 files; the layers
  themselves are 48%: the rest is the reported overhead); headers cost about 500 bytes per
  shard by ranged requests.
- Loads: with a pretend disk of 250 kB/s, a cold load of a 591 kB slice took 2.39 s, the warmed
  one of 508 kB 0.04 s instead of about 2.03 s (its files had been read, in 2.04 s, during the
  3.5 s between plan and load).
- Memory: a 47 MB slice (numpy): resident memory 97 MB loaded, back to the 46 MB from before
  the load after an unload, twice in a row.
- Steady output on the stall pattern of the real hop test with AWDL up (gaps: p95 68, p99 229,
  max 453 ms): worst pause seen 453 -> 269 ms, 99th percentile 229 -> 60 ms, end of the answer
  held back 122 ms (limit 150), text on average 140 ms behind.

What the 28 tests cover: everything the 21 earlier tests did (the control API: first run on
two Macs through the API alone, token / Host / Origin defences, the dashboard's HTML and
script, reverse join, exit with the parent; init → join → up on two and three virtual Macs;
join when only the joiner, only the first Mac, or neither can accept connections (refused and
silently dropped); the plan against budgets, with equal and unequal layer sizes; one-shot and
interactive chat; prefix re-use (the first slice's own step counter), rollback after an edit;
the HTTP endpoint (shape, streaming, usage, stop, seed, errors, API key, 429, a client that
hangs up); greedy equal to the single-process reference; sampled equal to the reference
sampler on the same top-64; one request and one reply per token; goodbye, kill and guard
back-off mid-answer with and without a spare; not enough room; a Mac returning; a second `up`;
revoke; roles; AWDL notice; incomplete model files; the MLX engine code path on the numpy fake
(plain and hybrid families); `--insecure`; certificate renewal when the first Mac is
firewalled; no stray processes after Ctrl-C), and: four interleaved conversations (greedy and
sampled) each equal to its solo run, follow-ups re-using each conversation's own state,
matching without ids, eviction, session header; three conversations in flight when a Mac is
killed (one re-plan, all resume; not enough room: all stop with the reason; with a spare: no
re-plan); the throughput gain with injected timings; interface kinds from sample macOS
command output, path measurement in both directions, moving to a faster path between answers
with the state kept, the fast path vanishing mid-answer, the planner's link cost, the cable
hint; the shard manifest, tensors not loaded, `get-model --for-layers / --for-plan / --dry-run`
against the stand-in hub, consent, an interrupted download, size and hash checks, planning with
the files each Mac has, a node picking up fetched files without a restart, `model-layout`;
warming the file cache, memory back after unload; steady output; `bench`.

Bugs these tests found in this package while it was written (all fixed): a child process
started with `preexec_fn` from a threaded parent could hang before exec; the worker's `READY`
line could interleave with another thread's output and never be seen; a name clash made every
sampled request fail; a returning Mac pushed a working one out of the chain; the service and
the chain shared a one-shot "revocation list changed" check, so a revoked Mac could stay linked.
Found while the optimisations were written: after an unload the process kept the weights'
memory (a stray reference to the engine in the unloading frame; and, on Linux only, the C
allocator keeping freed arrays in per-thread arenas: `home.child_env` sets
`MALLOC_MMAP_THRESHOLD_` for worker processes); a folder with a config file and a manifest but
no weight files passed for a complete fake-MLX model; a dial-back over a path that no longer
exists was waited for until its time-out, long enough for the chain to give the Mac up.
