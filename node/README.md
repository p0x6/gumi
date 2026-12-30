# node/: the beta (`swarmnode`)

The product layer behind `./swarm init | join | up | chat | status ...`. User documentation is
`../BETA.md`; this file is for whoever works on the code.

**Everything here was written and tested on Linux.** The model is a stand-in (swarmchain's
numpy engine, and the MLX engine code against `prototype/engines/fake_mlx`), the owner guard's
readings are a fixed always-eligible source, and the firewall is a switch. No line of this
package has run on macOS. macOS-only paths are marked `macOS only, UNTESTED` where they live:
the live guard wiring in `agent.py`, `awdlcmd.py`, `home.machine_info`.

## What is built on what

| this package | uses, unchanged in behaviour |
|---|---|
| `worker.py` `NodeWorker` | `swarmchain.worker.Worker` (subclass): a floating worker; adds reverse attach, node facts, budget-checked `load`, `unload`, renewal over the link |
| `chain.py` `ChainCoordinator` | `swarmchain.coordinator.Coordinator` (subclass): connections through a dialler callback, top-k sampling, `NeedReplan`, per-answer timing, message counters |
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
  (round trip, once a second), `load` / `unload`, `dialback`, `status` (pushed every 2 s so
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
- Only the relayed data path is used. Workers never connect to each other.

## The service's rules

- **Plan** (`plan.py`, pure): usable Macs = connected, complete model with the same
  fingerprint as the coordinator's, guard stage 0, a budget. Coordinator's Mac first, then
  largest budgets, as few Macs as fit; cuts minimise the fullest Mac's share of its budget
  using per-layer bytes from the safetensors headers (`model.py`); 5% working room. Leftover
  budget: one warm spare for the riskiest slice (guard risk; a remote Mac before the
  coordinator's own), then standbys (then `shadow` + `hedge` are switched on in the chain).
- **A plan in force stays** while its Macs can hold their slices, unless a fresh plan has fewer
  Macs in the chain or brings the first slice home. Extras are added without rebuilding.
- **Re-plan**: at idle when a Mac of the chain is gone, backing off (stage ≥ 2) or offers less
  than it holds; mid-answer only on `NeedReplan` (a slice with nobody left, after
  `SWARM_GRACE_S`; at once when its Mac said goodbye) or any chain error. The answer's tokens
  so far are fed to the new chain and generation continues (sampling is keyed by position, so
  the continuation is the same).
- **Prefix re-use** (`chatfmt.py`, `Service._feed`): the request's ids are compared with the
  chain's token list; only what follows the common prefix is fed, after a rollback if needed.
  A follow-up that returns the previous answer unchanged re-uses the generated ids themselves.
- **Memory**: a worker refuses a `load` larger than the budget its guard gave it; a Mac's two
  slots share the Mac's budget (`Agent.slot_budget`).
- **One job at a time**; up to 4 wait; the 5th gets `Busy` (HTTP 429).

## Environment switches

`SWARM_HOME` (default `~/.swarm`), `SWARM_RESULTS_DIR`, `SWARM_API_KEY`, `SWARM_PYTHON` (launcher).
Tuning: `SWARM_SETTLE_S` (2), `SWARM_GRACE_S` (2), `SWARM_PING_S` (1), `SWARM_LINK_DEAD_S` (6),
`SWARM_DETECT_MS` (5000 with a real model), `SWARM_HANG_S` (120), `SWARM_LOAD_TIMEOUT_S` (900),
`SWARM_RENEW_CHECK_S` (300).
Tests only: `SWARM_TEST_BUDGET`, `SWARM_TEST_TICK`, `SWARM_TEST_INBOUND` (`refuse` | `blackhole`),
`SWARM_TEST_ADDRS`, `SWARM_TEST_HOP_MS`, `SWARM_TEST_LOAD_DELAY_MS`, `SWARM_TEST_AWDL`, `SWARM_FAKE_MLX`.
Debugging: `kill -USR2 <pid of up>` writes every thread's stack to `~/.swarm/run/stacks.log`;
worker stderr is in `~/.swarm/run/worker-N.log`.

## Tests

    python3 node/tests/run_tests.py            # everything, about 3.5 minutes on 2 cores
    python3 node/tests/run_tests.py --fast     # the subset in ./swarm test, under a minute
    python3 node/tests/run_tests.py --list

`tests/vmac.py` runs each virtual Mac as real `swarmnode` processes with its own `SWARM_HOME`.

### Results (2026-12-30, Linux, 2 cores, Python 3.13, system `python3`)

| suite | command | result |
|---|---|---|
| beta end to end | `python3 node/tests/run_tests.py` | **173 of 173 checks in 21 tests** (191 s) |
| beta, fast subset (in `./swarm test`) | `python3 node/tests/run_tests.py --fast` | 129 of 129 checks in 12 tests (59 s) |

What the 21 tests cover: the control API (first run on two Macs through the API alone, token / Host / Origin defences, the dashboard's HTML and script, reverse join, exit with the parent); init → join → up on two and three virtual Macs; join when only the
joiner, only the first Mac, or neither can accept connections (refused and silently dropped);
the plan against budgets, with equal and unequal layer sizes; one-shot and interactive chat;
prefix re-use (the first slice's own step counter), rollback after an edit; the HTTP endpoint
(shape, streaming, usage, stop, seed, errors, API key, 429, a client that hangs up); greedy
equal to the single-process reference; sampled equal to the reference sampler on the same
top-64; one request and one reply per token; goodbye, kill and guard back-off mid-answer with
and without a spare; not enough room; a Mac returning; a second `up`; revoke; roles; AWDL
notice; incomplete model files; the MLX engine code path on the numpy fake (plain and hybrid
families); `--insecure`; certificate renewal when the first Mac is firewalled; no stray
processes after Ctrl-C (checked with `ps`).

Bugs these tests found in this package while it was written (all fixed): a child process
started with `preexec_fn` from a threaded parent could hang before exec; the worker's `READY`
line could interleave with another thread's output and never be seen; a name clash made every
sampled request fail; a returning Mac pushed a working one out of the chain; the service and
the chain shared a one-shot "revocation list changed" check, so a revoked Mac could stay linked.
