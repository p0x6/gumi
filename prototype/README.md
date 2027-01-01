# gumichain prototype

One language model run as a chain of layer slices. Each slice lives in its own OS process and
talks over real TCP sockets. The chain keeps producing exactly the same tokens when processes
are killed (`kill -9`), frozen (`SIGSTOP`) or asked to leave (`SIGTERM`) in the middle of an answer.

Python 3 standard library plus numpy. Nothing else. The model is a small numpy stand-in behind a
fixed engine interface, so a real model (MLX) can be dropped in without touching the rest.

Added on 2026-12-29 (each has its own section below, and a dated section in `RESULTS.md`):

- **Direct data path** (`--direct`): each slice sends its output straight to the next slice
  instead of back through the coordinator. The relayed path is still the default and both are tested.
- **Secure mode** (`--secure` / `--net-home`): every connection is mutual TLS from the secure-join
  package in `../join` (`guminet`). Only enrolled, un-revoked devices can be a worker, a
  coordinator or a client. Needs the `openssl` command, as `guminet` does. Plain TCP is still
  the default.
- **Backup coordinator** (`coord` subcommand): a second coordinator process takes over mid-answer
  when the first one dies or freezes; the client's stream resumes without a lost or repeated token.

Added later on 2026-12-29 (sections "Owner guard", "Roles, renewal, pinning" and "Low-redundancy
mode" below; numbers in the newest dated section of `RESULTS.md`):

- **Owner-guard hooks**: a worker can pause intake, hand its slice off without exiting, unload
  and reload its weights, and report risk and "leaving soon" to the coordinator, which places
  the one shared spare by risk and starts a hand-off on a warning. `supervised` runs a worker
  under the guard in `../guard`. Tested on Linux with the guard's synthetic traces; **the macOS
  side has never run.**
- **Zero-trust gaps closed**: roles from the founder's signed list (only designated devices may
  coordinate), the backup coordinator listens only to its primary, certificates renew
  themselves, revocation lists are fetched by default and pushed on change, workers are pinned
  by device id by default, optional spot checks. **An enrolled worker in the chain still sees
  hidden states in the clear and can return wrong ones; nothing here changes that.**
- **Low-redundancy mode** (`--holder`, `--checkpoint N`, `--suspect-ms`, `--preload`): no
  dedicated standbys; one floating spare and checkpoint holders that keep a recent state
  snapshot plus the inputs since. Relayed path only.

Added on 2026-12-30 (own document: `SPECULATION.md`):

- **Pipelined speculation** (`Cfg(spec=depth)`, `chat.py --spec`; off by default, relayed path
  only): the slices before the last one start on the next position with a guessed token
  while the last slice is still producing the real one; a right guess is kept, a wrong one is
  rolled back. Only confirmed tokens are ever released. Guesses come from a pluggable draft
  (`gumichain/draft.py`), from the first slice's early exit or from the last slice's
  multi-token head. **The two real-model drafts are untested on MLX and their accuracy on the
  real model is unknown; nothing about speed on real hardware is claimed.**

Results, measured numbers, bugs found and the list of what is not finished are in `RESULTS.md`.

## Files

| file | what it is |
|---|---|
| `gumichain/engine.py` | The engine interface, `StandInEngine` (numpy transformer with a KV cache and an overwritten recurrent state in every layer), `reference_generate` (single process, the ground truth), and the plug point `load_engine_class`. |
| `gumichain/wire.py` | Frame format: two 32-bit lengths, a JSON header, raw payload bytes. Arrays travel as raw bytes with `dtype` and `shape` in the header. |
| `gumichain/worker.py` | Worker process. Holds one slice for any number of sessions. |
| `gumichain/coordinator.py` | Client. Builds the chain, generates greedily, streams tokens with timestamps, runs all recovery. |
| `gumichain/secure.py` | Glue to `guminet` (mutual TLS, device identity, revocation list), and `TestNet`: a throw-away network on localhost for tests and the demo. |
| `gumichain/ha.py` | Coordinator fail-over: replication to a backup, take-over, fencing, the client that follows the answer. |
| `gumichain/harness.py` | Starts worker and coordinator processes on localhost, sends signals, cleans up. |
| `gumichain/supervised.py` | Owner-guard supervisor: runs `../guard` next to one worker and maps guard events to the worker's hooks; trace mode for Linux. |
| `tests/test_guard.py` | The guard driving a real chain: planned hand-off on a 5 s warning, memory squeeze, brief wakes, pause file, risk placement. |
| `tests/test_lowred.py` | Low-redundancy mode: kills and freezes at every slice, holder loss, busy spare, kill during a snapshot, false suspicion, inexact replay. |
| `measure_lowred.py` | Recovery pause against context, snapshot interval and link speed; cost of the holders. |
| `gumichain/__main__.py` | CLI: `python3 -m gumichain worker ...`, `run ...`, `coord ...` (coordinator as a replaceable server), `mknet ...` (throw-away network). |
| `tests/test_invariant.py` | Randomized invariant test (relayed and direct), directed scenarios, injected-bug self-check. |
| `tests/test_secure.py` | Secure mode: outsiders, revoked devices, impostors, and the invariant runs over TLS. |
| `tests/test_ha.py` | Coordinator killed / frozen / killed together with a worker; stale coordinator fenced. A fault meant for the middle of an answer is made while the primary waits at a chosen token (`GUMICHAIN_HOLD=N:FOLDER`, test only, in `ha.py`), so it does not depend on how fast the machine is; each is also tried between two answers. |
| `measure.py` | Wall-clock measurements (pause after a failure, tokens per second). Relayed mode only. |
| `measure_direct.py` | Gap between tokens, relayed against direct, with artificial link delay; `--secure` adds TLS. |
| `measure_tls.py` | Cost of mutual TLS per hop and per new connection, without the model. |
| `measure_ha.py` | Pause seen by the client when the primary coordinator is killed or frozen. |
| `examples/cli_demo_secure.sh` | The CLI demo over mutual TLS with the direct path; ends by showing an outsider being refused. |
| `measure_rule.py` | Cost of the output rule and the lag bound. |
| `gumichain/draft.py` | Draft sources for speculation (oracle, repeat table, interface for a local model) and the timing model (`spec_model`, `break_even`). |
| `tests/test_spec.py` | Pipelined speculation: nothing unconfirmed released, stale branch fenced, stop / max_tokens, adaptive switch, guard stage, kill / freeze / take-over mid-speculation, a grid of depth x accuracy x sampling x standbys under faults. |
| `measure_spec.py` | ms per token with speculation on an emulated two- and three-machine chain (`engines/sleep_engine.py`), against the model. |
| `draft_diagnose.py` | What a model folder holds for drafts, from file headers alone; one file to send back. |
| `draft_measure.py` | On a Mac: acceptance rate, cost and memory of the real-model drafts. Never run on MLX. |
| `SPECULATION.md` | How speculation works, the break-even formula, stand-in numbers, what to run on the Macs, risks. |
| `examples/template_engine.py` | Skeleton for a real engine; also used to test the plug point. |
| `examples/cli_demo.sh` | Seven workers and a run through the CLI on one machine, with a `kill -9` halfway. |
| `out/` | Raw output of the runs quoted in `RESULTS.md`. |

## Run

All commands from this directory (`proto/`).

```
python3 -m gumichain.engine                 # stand-in model self-check, 2 s
python3 tests/test_invariant.py              # 9 directed checks + (32 relayed + 16 direct + 32 relayed with speculation) x 3 seeds, 3 to 5 min
python3 tests/test_invariant.py --direct 1   # only the direct data path (0 = only relayed)
python3 tests/test_secure.py                 # secure mode, 9 tests, about 80 s (needs the openssl command)
python3 tests/test_ha.py                     # coordinator fail-over, 7 tests, about 70 s
python3 tests/test_guard.py                  # owner guard driving a real chain, 8 tests, about 1.5 min
python3 tests/test_lowred.py                 # one shared spare + checkpoint holders, 8 tests, about 45 s
python3 tests/test_spec.py                   # pipelined speculation, 14 tests, about 2 min
python3 tests/test_invariant.py --spec 1 --direct 0   # only the random fault runs with speculation on
python3 measure_spec.py --quick              # speculation: ms per token on the emulated links, 1.5 min (full: 7 min)
python3 measure_lowred.py pause --ctx 1000   # recovery pause table (also: --link wired|wifi, freeze, overhead)
python3 measure_direct.py --secure           # relayed against direct, plain against TLS, about 3 min
python3 measure_tls.py                       # TLS cost per hop, 20 s
python3 measure_ha.py                        # fail-over pause, about 1 min
sh examples/cli_demo_secure.sh               # the CLI end to end over mutual TLS, direct path
python3 tests/test_invariant.py --selfcheck  # injected bugs must be caught, about 4 min
python3 tests/test_invariant.py --seeds 10 --first-seed 100          # bigger sweep
python3 tests/test_invariant.py --combo 1,1,0,1,neighbour --seed 7 -v   # one run with the event log
python3 measure.py                           # pause and speed tables into out/measure.md (long: see RESULTS.md)
python3 measure.py --ctx 200 --runs 3        # quick version, about 1 min
python3 measure_rule.py                      # cost of the output rule and the lag bound, about 2 min
sh examples/cli_demo.sh                      # the CLI end to end
```

`--combo` is `shadow,hedge,spare,goodbye,log`. The test exits non-zero on any token mismatch, hang
or exception. All child processes are killed on exit.

## How it works

```
                 tokens                 hidden                 hidden
  coordinator ----------> slice 0 ... ----------> slice 1 ... ----------> slice 2  --> next token
  (client)    <---------- primary     <---------- primary     <---------- primary
                 hidden   + standby      hidden   + standby     token id  + standby
```

By default the coordinator relays every hop (hub and spoke). Workers talk to each other only when
a replacement pulls its replay inputs from the upstream neighbour (`--log neighbour`). With
`--direct` the hidden states go from worker to worker; see "Direct data path" below.

Every session message carries:

- `sid`: session id. A worker keeps separate state per session.
- `pos`, `T`: the positions `[pos, pos+T)` the message is about.
- `iids`: one input id per position. The coordinator gives every token it appends a new id, and
  that id travels down the whole chain with the token. A worker remembers the id it used at each
  position. Same positions with the same ids is a duplicate and is answered from the worker's
  output buffer without recomputing. Same positions with different ids is refused.
- `epoch`: the layout version. It goes up by one on every attach and every promotion. A session
  on a worker refuses anything older than the newest epoch it has seen. The coordinator ignores
  a reply that was requested before the replica's current role began.
- `tag`: the replica's sync generation, echoed back. Replies from before the last resync or
  rollback are ignored.

A worker's state for a session is `(engine session, ids per position, output per position)`.
`forward` appends, `rollback` truncates. The engine keeps a snapshot of its recurrent state per
position until the coordinator confirms the position (`conf` in each forward message, `window`
positions behind the head). A rollback that needs a snapshot that is gone makes the worker start
the session empty, and the coordinator replays it.

The coordinator has one rule for every replica: replay positions `[sent, done)` from the input
log, then send the step in flight. Cold recovery, shadow catch-up, promotion, a spare joining and a
frozen worker coming back are all this rule. A worker that (re)joins is first sent the current list
of input ids and keeps only the prefix of its state that matches.

### Mechanisms

| | switch | what happens |
|---|---|---|
| a. cold recovery | (none: `--standby` given, no `--shadow`, no `--hedge`) | When the primary's connection closes, or it owes a reply and has been silent for `--detect-ms`, a worker that holds the slice's weights but no state becomes primary and replays the slice's whole input history. |
| b. input-fed shadow | `--shadow` | The standby receives the same forward messages as the primary, one per token, and computes them in the same shapes. It only acknowledges the position reached. |
| c. hedged hops | `--hedge`, `--hedge-ms` | If the step in flight at a slice is not back after the threshold, the standby is asked for the same output. The first answer wins. If the standby wins it is promoted and the epoch goes up, so anything the old primary still sends is ignored. The old primary becomes the standby. There is at most one unreturned step per slice, and the timer starts when that step is sent. |
| d. floating spare | `--spare host:port` (worker started without `--layers`) | The spare holds nothing. When a slice needs a replica it is told which layers to build (`--load-delay-ms` stands in for loading weights), then syncs and replays like any other replica. |
| e. goodbye | on by default, `--no-goodbye` to ignore | On SIGTERM a worker sends `goodbye` and keeps serving. The coordinator brings a standby up to date (attaching one if needed), promotes it, and releases the leaver, which then exits. No timeout is involved. If nobody releases it the worker exits after `--grace-ms`. |
| f. where the log lives | `--log coord` or `--log neighbour` | `coord`: the coordinator keeps every slice's inputs and replays from its copy. `neighbour`: the coordinator keeps no hidden states at all (only the tokens); every worker keeps its outputs, and a replacement is told to pull positions `[a, b)` from the worker upstream of it. Slice 0's upstream neighbour is the client, which holds the tokens. |

Two further switches, both off by default:

- `--output-rule`: a token is released to the client only after every slice's standby has
  acknowledged receipt (not computation) of the inputs that produced it.
- `--max-lag N`: no new token is started while a standby that had caught up is more than N
  positions behind in compute.

The slow path has one detector: a replica that owes a reply and has sent nothing (not even a
`busy` beacon, which workers send every 50 ms while computing) for `--detect-ms` is dropped.
Dropped workers are retried once a second and rejoin the pool if they answer.

## Direct data path (`run --direct`, `Cfg(direct=True)`)

```
                 tokens + route          hidden                 hidden
  coordinator ---------------> slice 0 ----------> slice 1 ----------> slice 2
       ^                       primary  \          primary  \          primary
       |                                 \-> standby 1       \-> standby 2    |
       +------------------------------- token id --------------------------------+
       ^............ "out" (no payload) / "ack" / "rcpt" from every worker ........  control only
```

The coordinator keeps the control plane (who is in the chain, epochs, promotion, hedging,
attach and resync) and sends nothing but the tokens. Per token it sends slice 0's primary one
message with a **source route**: for every later slice, the address of its primary and of its
standby, what the primary must return, and the epoch. Each primary computes, sends its output to
the next slice's primary (with the rest of the route) and to the next slice's standby (same input,
no route), and tells the coordinator "done" in a message without payload. The last primary returns
the token id to the coordinator. Messages per token with n slices: relayed 2n, direct n + 1.

What keeps it safe:

- A worker applies a pushed input under the same checks as any other: position must be the next
  one, input ids must match, the epoch must not be older than the newest it has seen. A duplicate
  (same positions, same ids) is answered from the buffer and passed on again, a conflict is
  reported to the coordinator, a push from an older epoch is dropped.
- Every worker answers the coordinator, never the upstream worker. The coordinator's bookkeeping
  (sent / acknowledged / done per slice, pending step) is therefore the same code as in relayed mode.
- The output rule still holds: a standby acknowledges **receipt** of a pushed input to the
  coordinator before computing it, and the token is released only after those receipts.
- The coordinator holds no hidden states. Whatever a replica is missing it gets with `pull`:
  "make sure you hold positions [a,b) with these input ids, fetching what you lack from the upstream
  slice's output buffer, then deliver the output along this route". It is safe to repeat and safe
  to race with a push. Promotion, hedging, cold replacement and a spare joining all use it.
- When a worker dies mid-chain the coordinator promotes or attaches a replacement under a new
  epoch; the next message it sends carries a new route under that epoch, which is how the upstream
  worker learns the new downstream address. The step in flight is re-asked from the first slice
  that has not reported it; slices that already hold it answer from their buffers, so no input is
  lost (the upstream buffer has it) or applied twice (input ids).
- A push can get lost (broken connection, frozen receiver, dropped as stale). The coordinator
  notices that a replica named in a route has not acknowledged within `ensure_ms` (250 ms) of the
  upstream slice reporting the step done, and resyncs it; the resync shows what it really holds
  and the ordinary feed rule supplies the rest.

`--log` has no meaning in direct mode (it behaves like `neighbour`).

## Secure mode (`--secure`, `--net-home DIR`, `--network NAME`)

Every process (worker, coordinator, client of a `coord` server) is a device enrolled in a
`guminet` network (see `../join/README.md`): it holds a private key and a certificate from the
network's CA. In secure mode every listening socket and every outgoing connection, control and
data alike (coordinator to worker, worker-to-worker pushes and pulls, coordinator to backup
coordinator, client to coordinator), is TLS 1.3 with certificates required and checked on both
sides against the CA and its revocation list. A process without a certificate, with one from
another CA, or with a revoked one cannot complete a handshake in either direction.

On top of "is a member", identity is bound as follows:

- The coordinator records the device id from each worker's certificate; the worker's own `hello`
  must state the same id. Every worker address must be written `dev-id@host:port`: the
  coordinator refuses an address without the device id expected there (pass
  `--trust-first-contact` for the old behaviour, where the first device to answer is trusted).
- Routes and pull sources carry the expected device id, so a worker pushes to and pulls from
  exactly the device the coordinator named.
- A worker lets only the device that created a session (and the backup coordinators that device
  named) control it, and accepts pushes and serves pulls only for the devices its coordinator
  listed as workers of the conversation. Another enrolled device cannot inject hidden states,
  reset the session or read its output buffer.
- Only a device with the `coordinator` (or `backup`) role in the founder's signed role list may
  act as coordinator at all; `worker --coordinator-id ID[,ID]` narrows it further. See "Roles,
  renewal, pinning" below.
- Revocation closes connections that are already open: the coordinator (every `crl_check_s`, 1 s)
  and the workers (every 0.5 s) look whether the revocation list file changed and drop peers whose
  certificate is on it. Every process fetches the list from the founder every `--crl-sync-s`
  seconds (default 60; 0 = never), and a process whose list changed pushes it to the peers it
  is connected to.

```
python3 -m gumichain worker --port 7001 --layers 0:6 --net-home ~/.guminet --network mynet
python3 -m gumichain run --chain mac-a-1a2b3c4d@10.0.0.1:7001,... --net-home ~/.guminet --network mynet --direct ...
python3 -m gumichain mknet /tmp/net --names w1,w2,coord      # throw-away network on one machine (demo, tests)
```

### Roles, renewal, pinning (added 2026-12-29, evening)

`../join/THREAT_MODEL.md` has the full account, including what this does not protect.

- **Roles.** On the founder: `python3 -m guminet role <device> coordinator,client` (roles:
  `coordinator`, `backup`, `client`; a device with none is worker-only). The list is signed
  with the CA key and travels with the revocation list. A worker refuses `hello`, session
  control and the harness messages (`net`, `load`, `stats`) from a device without the
  coordinator or backup role. A coordinator server answers only `client` devices. `mknet` gives
  the roles to names starting with `coord` (or `--coordinators a,b`).
- **Backup coordinator.** `coord --backup dev-id@host:port`: the primary replicates only to a
  device with the `backup` role. The backup accepts replication and heartbeats only from one
  device with the `coordinator` role (`--primary-id`, else the first to replicate).
- **Renewal.** The `--crl-sync-s` timer also renews the process's certificate (new key) at
  half-life. A connection is closed when the certificate it began with expires, and re-made.
- **Spot checks.** `run --spot-check N` (`Cfg(spot_check=N, spot_tol=0.0)`): every N tokens the
  standby's output for the last position is compared with the primary's (last slice: with the
  token released). Mismatches are logged and counted (`stats["spot_mismatch"]`,
  `Coordinator.mismatches`); nothing is done about them. A replica rebuilt by batched replay on
  an engine without `replay_exact` is skipped unless `spot_tol` allows a difference.

On real hardware use a tolerance: honest replicas on different chips, or on one chip with
different batching, were measured NOT to be bit-identical (see `RESULTS.md`), so an exact
mismatch there is noise, and any mismatch is evidence rather than proof.

**None of this hides the data from the workers that compute on it, or checks most of what they
return.** Each worker, standby and checkpoint holder in a conversation sees hidden states in
the clear.

## Owner guard (`supervised`, added 2026-12-29, evening)

```
python3 -m gumichain supervised -- --port 7001 --layers 0:6                    # a Mac: live guard (NEVER RUN)
python3 -m gumichain supervised --trace docked --trace-start 391 -- --port 7001 --layers 0:6   # any OS
```

The supervisor (standard library only) starts the worker as a child and drives it with JSON
lines on its stdin; if the supervisor dies the worker exits. Guard events map to worker hooks:
stage 1 `pause_intake` (no new sessions, open ones go on), stage 2 `goodbye(stay)` (the
coordinator moves the primary role to a standby or the shared spare, the worker stays as
standby), stage 3 `unload` (weights and sessions dropped, process and enrolment kept; the
coordinator is told first), back down `load(budget)`, stage 4 the process is stopped, and it
is started again when the guard returns to stage 3. `risk` and `leaving_soon` go to the
coordinator, which (without dedicated standbys) keeps the one free replica shadowing the
slice with the highest reported risk and starts a hand-off at once on a confident warning.
The worker reports its footprint to the guard (`slice_bytes`). Full table, what differs from
the original plan and what is missing: `../guard/INTEGRATION.md`.

`--trace NAME` replaces the Mac with one of the guard's synthetic traces (`steady`, `docked`,
`squeeze`, `brief-wakes`, ...), in a closed loop with the real worker; `--trace-start T` and
`--fast A:B` run parts of the trace instantly, `--speed` scales the rest; while the trace
sleeps the worker is frozen with SIGSTOP. `--awdl leave_on` keeps AirDrop and friends on (see
`../guard/README.md` for what the default costs the owner and for the helper it needs).

Coordinator options (`Cfg`): `risk_shadow`, `risk_min` (0.30), `risk_margin` (0.10),
`leave_conf` (0.5), `leave_lead_s` (30), `warn_hold_s` (60).

## Low-redundancy mode: one shared spare + checkpoint holders (added 2026-12-29, evening)

```
python3 -m gumichain worker --port 7001 --layers 0:4      # ... one per slice, no standbys
python3 -m gumichain worker --port 7009                   # the floating spare (no weights)
python3 -m gumichain worker --port 7010                   # a checkpoint holder (no weights, never loads any)
python3 -m gumichain run --chain ... --spare 127.0.0.1:7009 --holder 127.0.0.1:7010 \
        --checkpoint 64 --suspect-ms 100 --preload --prompt "hello" --max-tokens 200 --check
```

- **Holder.** Any worker process. Per slice of a conversation it keeps the newest fixed-size
  state, the append-only state (KV) and the input calls since the last snapshot. With several
  holders, slice i goes to holder i mod n.
- **Primary.** After sending its output it pushes the input it applied; every N positions a
  snapshot (fixed state whole, KV rows since the last one). It sends a complete snapshot when
  it becomes primary, when the holder changes, after a rollback and after a lost message.
- **A token may be released before the holder has its input.** The coordinator holds every
  input in this mode (relayed path, `--log coord`, enforced); the holder only makes recovery
  shorter. What the holder lacks, or everything if it is gone, comes from the coordinator.
- **Failure.** The spare loads the slice's weights, fetches snapshot and log from the holder
  (`sync` with `ck`), imports the snapshot, replays the logged calls exactly as the primary
  made them (`ck_tail="step"`; `"batch"` is faster and not exact on every engine), keeps only
  what matches the coordinator's input ids, and takes over under a new epoch.
- **`--suspect-ms`**: when a step is overdue by that much with no sign of life, the spare
  starts preparing as a standby without waiting for `--detect-ms`; if the primary answers it
  stands down. **`--preload`**: an idle spare loads the weights of the slice whose primary is
  ranked riskiest (ties: the first slice).
- **Exactness.** A catch-up of at most `replay_exact_max` (64) original calls is replayed as
  those calls; longer ones in batches of `replay_chunk`, which an engine with
  `replay_exact = False` does not reproduce bit for bit. `standin:inexact=1` imitates such an
  engine. See the table in `RESULTS.md`.
- Limits: not with `--direct`, `--log neighbour` or the backup coordinator; the MLX engine has
  no `export_state` / `import_state`; one spare means a second simultaneous failure waits for
  another device. More in `RESULTS.md`.

## Backup coordinator (`coord`)

```
python3 -m gumichain coord --port 7300 --backup-role --direct --shadow --hedge            # backup
python3 -m gumichain coord --port 7301 --backup 127.0.0.1:7300 --chain ... --standby ... \
        --direct --shadow --hedge                                                          # primary
```
and in Python: `HAClient([("127.0.0.1", 7301), ("127.0.0.1", 7300)]).generate(prompt_ids, n, on_token)`.

- The coordinator's state is small: the token log with one input id per token, the term/epoch and
  the membership. No hidden states (so this needs `--direct` or `--log neighbour`; the server
  forces the latter in relayed mode).
- **Replicate before release.** The primary sends each token, with the input id it will carry, to
  the backup and waits for the acknowledgement before the client or any worker sees it.
- **Take-over.** The backup takes over when the replication connection closes, or after
  `--takeover-ms` (1000) of silence. It connects to the workers under the next *term*
  (`epoch = term * 1 000 000 + layout version`), sends each the list of input ids (a worker keeps
  the matching prefix of its state, so nothing is recomputed that survived) and continues from the
  end of the log. The last position is always asked again, because its output may have died with
  the old coordinator; workers answer it from their buffers.
- **Fencing.** After deciding to take over, the backup answers the old primary only with
  "superseded", so it can never get another token acknowledged and never releases one. Workers
  refuse its messages once they have seen the new term. It exits with status 7.
- **The client** keeps the count of tokens it holds and, on a closed or silent connection, asks
  the other coordinator for everything from that index. It accepts token i only while holding
  exactly i tokens.

Limits are in `RESULTS.md` (one backup, one fail-over, no quorum: read them before relying on it).

## The engine boundary

```python
class Engine:
    # Engine(model_path, layer_start, layer_end); holds only those layers
    n_layers: int; hidden_size: int; vocab_size: int
    def new_session(self): ...
    def embed(self, token_ids): ...                     # list[int] -> [T, hidden]      (first slice only)
    def forward(self, session, hidden, start_pos): ...  # T new positions -> [T, hidden]; updates session
    def unembed(self, hidden): ...                      # [T, hidden] -> logits [T, vocab]   (last slice only)
    def rollback(self, session, pos): ...               # back to the state just before position pos
    def state_nbytes(self, session): ...
    # optional:
    def confirm(self, session, pos): ...
    def weight_nbytes(self): ...                        # for the owner guard's set_slice_bytes
    def export_state(self, session, since): ...         # -> (fixed bytes, appended bytes); checkpoint holders
    def import_state(self, fixed, appended_parts): ...  # -> session
    replay_exact: bool                                  # batched forward == token by token, bit for bit
```

To plug in a real model:

```
python3 -m gumichain worker --port 7001 --layers 0:8 --engine mlx --engine-module mypkg.mlx_engine --model /path/to/model
python3 -m gumichain run --chain ... --engine mlx --engine-module mypkg.mlx_engine --model /path/to/model --prompt "..."
```

`--engine-module` is an importable module with a class `Engine` (or `module:ClassName`). The MLX
engine lives in `engines/mlx_engine.py`; it has none of the optional methods, so with it there are no snapshots, no footprint report and no exact spot checks. `examples/template_engine.py` shows the shape and is exercised by the test
suite (`directed engine_plug`).

Things the signatures do not say, which this code assumes:

1. `n_layers` is the number of layers in the whole model, not in the slice. The coordinator uses
   it to check that the chain covers layers `0..n_layers`. `layer_end=None` means the last layer.
2. `embed` adds no positional information (it is not given a position). The stand-in adds its
   positional signal inside `forward` of layer 0, which knows `start_pos`.
3. `forward` is always called with `start_pos` equal to the number of positions already in the
   session. Arrays at the boundary are numpy arrays; whatever dtype `forward` returns is what the
   next slice receives.
4. `rollback` must raise (any exception) if it cannot restore the state exactly. The worker then
   drops the session and the coordinator replays it. Returning quietly with a wrong state is the
   one thing that breaks correctness.
5. Optional extra method `confirm(session, pos)`: no rollback below `pos` will be requested, so
   older undo snapshots can go. If the engine has no such method it is never called and the
   engine must limit its own undo memory.
6. The run side needs token ids. If the engine module has `Tokenizer(model_path)` with `encode`
   and `decode`, `run --prompt` uses it. Otherwise pass `--prompt-ids 1,2,3`. With the stand-in,
   `--prompt` is turned into bytes modulo the vocabulary size.
7. Exactness. A standby fed step by step sees the same call shapes as the primary. A replica
   rebuilt by replay does not: it is given its history in batches (512 positions per message from
   the coordinator's log, one batch per pull from a neighbour). The stand-in computes every
   position with the same kernel, so batching cannot change a bit. A real engine whose batched
   prefill differs from token-by-token decoding in the last bits will not be bit-identical after a
   replay. See "not finished" in `RESULTS.md`.
8. The comparison with a single-process reference (`--check`, and every test) is meaningful only
   when all replicas compute identically: the stand-in, or one chip with one chunking. On a real
   mixed chain the output is valid but need not equal a single-machine run (measured: diverged
   after 113 tokens). The protocol's guarantee is that every consumer of a step consumed the
   same agreed inputs, not that two machines would have produced the same numbers.

## Two machines

Machine A is `10.0.0.1`, machine B is `10.0.0.2`. Any network that gives the two an IP route
works: the same Wi-Fi or Ethernet LAN, or a Thunderbolt cable (macOS creates a "Thunderbolt
Bridge" interface; use the addresses shown for it in System Settings > Network). No internet
access is needed. Copy this directory to both machines.

On A (first half of the model, and the standby for B's half):

```
python3 -m gumichain worker --port 7001 --layers 0:6
python3 -m gumichain worker --port 7002 --layers 6:12 --standby
```

On B (second half, and the standby for A's half):

```
python3 -m gumichain worker --port 7001 --layers 6:12
python3 -m gumichain worker --port 7002 --layers 0:6 --standby
```

On either machine (the client):

```
python3 -m gumichain run --chain 10.0.0.1:7001,10.0.0.2:7001 \
    --standby 10.0.0.2:7002,10.0.0.1:7002 --shadow --hedge \
    --prompt "hello" --max-tokens 200 --check
```

Each token prints with the time since the previous one. Layout changes print to stderr. `--check`
runs the single-process reference afterwards and reports whether the tokens match (stand-in
engine: it loads the whole model on the client).

Things to try while it runs:

- `kill -9` the worker on port 7001 on B. The run continues on A's standby.
- `kill -STOP <pid>`, wait, `kill -CONT <pid>`. The hedge moves the slice to the standby after
  `--hedge-ms`; the frozen worker is dropped after `--detect-ms` and rejoins the pool when it wakes.
- `kill -TERM <pid>`. The worker says goodbye and exits once the coordinator has switched.
- Unplug the cable. In the layout above each machine holds every layer (one half as primary,
  the other half as standby), so with `--shadow --hedge` the run should continue on whichever
  machine the client is on. This has not been tried: nothing here was run on two machines.
- Add `--hop-delay-ms 20 --stall-prob 0.02 --stall-ms 200` to the workers to imitate a slow link.
- A third machine as a floating spare: `python3 -m gumichain worker --port 7009` there, and
  `--spare 10.0.0.3:7009` on the run command.

Notes for more than one machine:

- Workers listen on all interfaces by default (`--host`). Without `--secure` there is no
  authentication and no encryption: use plain mode only on a network you trust. With `--secure`
  every machine must first be enrolled (`../join`); the two-machine secure setup has not been tried.
- With `--direct`, as with `--log neighbour`, workers connect to each other.
- With `--log neighbour` workers connect to each other using the addresses given to `run`, so
  those must be reachable from every machine (do not use `127.0.0.1` for a worker another machine
  has to pull from).
- All machines must hold the same model files and produce the same numbers for the same input.
  With the stand-in that is true by construction. With a real engine on different hardware it has
  to be checked.
