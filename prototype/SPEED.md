# Per-token overhead of the chain: what was measured, what changed, what is left

Work is in `/home/claude/swarm/speedwork/swarm` (baseline `eddb527`); the patch is
`/home/claude/swarm/speedwork/speed.patch`. All numbers below are from a shared 2-core Linux
machine with a null model (`prototype/engines/null_engine.py`: hidden size 2048, float32 rows
of 8,192 bytes, a few microseconds of compute). Nothing here ran on a Mac or on MLX.

## The short version

- The protocol already made **exactly one request and one reply per token on the remote link**
  (8,386 bytes out, 151 bytes back). There is no separate ack, done report, resync or stats
  ping on the token path. `TCP_NODELAY` is set on every connection at both ends, including
  accepted and TLS-wrapped sockets. A frame was already written with one send call. So there is
  no Nagle or delayed-ACK stall and no extra round trip to remove.
- The chain's own software cost on this machine was **0.46 ms per token** for two slices
  (0.93 ms for three slices with standbys). The patch brings that to **0.33 ms** (0.71 ms).
- On the emulated two-Mac link the result is **unchanged within noise: 10.26 ms before, 10.24 ms
  after**, against a floor of 9.30 ms of link delay plus about 0.25 ms that the emulation's
  sleeps overshoot. About 0.6 to 0.7 ms of software is left there.
- So the roughly 7 ms the Mac test could not explain is **not** in framing, serialisation or
  extra messages. Scaled by the one Mac data point available (below), the chain's software is
  an estimated 1 to 2 ms of the 32.5 ms, and this patch removes perhaps 0.2 to 0.4 ms of it.
  At least 5 ms is somewhere this machine cannot see: model time inside the chain being longer
  than model time measured back to back, or the link behaving differently under the chain's
  traffic than under the hop test. The patch adds the instrument that separates those on the
  Macs (`Coordinator.timing()`, see "What to run on the Macs").

## Task 1: where the time goes

`python3 prototype/measure_overhead.py --baseline-tree <eddb527 checkout>/prototype --tokens 400`.
Median ms per token (p10 to p90 in the raw output, `ab_final.txt`); "wifi" rows have 4.65 ms
each way between the coordinator's host and the last slice only.

| layout | before | after | messages per token (coordinator out / in) |
|---|---|---|---|
| 2 slices, relayed | 0.458 | 0.333 | 2 / 2 |
| 3 slices, relayed | 0.724 | 0.645 | 3 / 3 |
| 2 slices + standbys (shadow, hedge) | 0.595 | 0.446 | 4 / 4 |
| 3 slices + standbys | 0.930 | 0.710 | 6 / 6 |
| 2 slices, direct | 0.401 | 0.371 | 1 / 2 (plus 1 worker to worker) |
| 3 slices, direct | 0.506 | 0.531 | 1 / 3 (plus 2 worker to worker) |
| 3 slices + standbys, direct | 0.840 | 0.765 | |
| 2 slices, mTLS | 0.533 | 0.509 | 2 / 2 |
| 3 slices, mTLS | 0.824 | 0.790 | 3 / 3 |
| 3 slices + standbys, mTLS | 1.134 | 1.053 | 6 / 6 |
| 3 slices, mTLS, direct | 0.717 | 0.675 | |
| **wifi: 2 slices (the two-Mac layout)** | **10.258** | **10.242** | 2 / 2, of which 1 / 1 on the link |
| wifi: 2 slices + standbys | 10.414 | 10.253 | 4 / 4 |
| wifi: 2 slices, mTLS | 10.321 | 10.258 | 2 / 2 |
| wifi: 2 slices, direct | 10.035 | 10.012 | 1 / 2 |

Run-to-run spread of a median is about ±0.03 ms in the localhost rows and ±0.1 ms in the wifi
rows (fourteen more repeats of the two-Mac row gave 10.11 to 10.37 before and 10.11 to 10.46
after, in either order). Differences smaller than that, including the 3-slice direct row, are
noise. mTLS rows
gain little because TLS sockets keep the writer thread (see changes).

Breakdown per token, two slices on localhost, microseconds (instrumented run, which itself
adds about 10 %):

| | before | after |
|---|---|---|
| coordinator: serialise (JSON header + join) | 15 | 15 |
| coordinator: deserialise | 12 | 16 |
| coordinator: send calls | 27 | 12 |
| coordinator: hand-off to the writer thread | 61 | 0 |
| coordinator: reader thread to event loop hand-off | 43 | 33 |
| coordinator: handle events (epochs, input ids, accept) | 22 | 25 |
| coordinator: timers | 7 | 8 |
| coordinator: maintain / feed (4 passes per token) | 61 | 65 |
| workers: serialise + deserialise | 29 | 29 |
| workers: send calls | 49 | 35 |
| workers: engine boundary (null model, list and array handling) | 43 | 38 |
| workers: dispatch, buffers, reply build | 58 | 59 |
| token read to next request sent (coordinator turnaround) | 71 | 77 |

System calls per token in the two-Mac layout (`--strace`): coordinator futex 27.5 → 11.1,
recvfrom 6 → 2, sendto 2 → 2; each worker recvfrom 3 → 1, sendto 1 → 1. Nothing on the token
path sleeps or polls: the coordinator's loop blocks on its queue with a timeout that is only a
back-stop (50 ms or the next timer), and the worker's 50 ms beacon thread sends nothing unless
a step runs longer than 50 ms.

Bytes per token on the remote link: 8,386 to the worker (8 length bytes, a 186-byte JSON
header, 8,192 payload) and 151 back. The JSON header costs about 4 µs to write and 4 µs to
read; the payload was never JSON or base64.

In the wifi layout every piece costs about twice its localhost figure, because each process
wakes from idle once per token instead of running hot. That is where the remaining 0.6 to 0.7
ms above the link delay sits, and it is the pattern the Macs run in.

## Task 2: changes, smallest first

| change | where | what it bought here |
|---|---|---|
| A frame is built by `wire.encode` as one buffer and sent with one call (it already was one call; the extra copy of the payload is gone) | `wire.py` | nothing measurable |
| `wire.Reader`: buffered receive, one receive call per message instead of three | `wire.py`, worker `_handle_conn`, coordinator `Conn._reader` | 4 recv calls per token in the coordinator, 2 per worker; about 15 to 25 µs per token |
| Coordinator sends from the event loop with a non-blocking send (`wire.send_now`) and falls back to the writer thread only when the socket buffer is full; plain TCP only | coordinator `Conn` | the writer-thread wake-up per message: about 60 µs per token for two slices, 200 µs for three slices with standbys |
| Coordinator event queue is `queue.SimpleQueue` | coordinator | part of the futex drop; a few µs |
| `forward_tokens` (optional engine method, used when present): embed and forward as one trip to the MLX engine thread instead of two | `mlx_engine.py` (both copies, identical), worker `_apply` | not measurable here; one thread round trip per token on the first slice. Bit-identical by construction and checked against the fake MLX. **Untested on real MLX.** |
| Timing split, always on, two `perf_counter` calls per step: worker `fwd_s`, `engine_s`, `unembed_s`, `fwd_n` in its stats; `Coordinator.timing()` | worker, coordinator | the breakdown on real Macs |
| `wire.VERSION` (1) stated in `hello` and `hello_ack`; a mismatch is refused by either side with a sentence | wire, worker hello, coordinator hello_ack | old and new processes still interoperate today (the frame format did not change); the next incompatible change raises the number |
| `SWARM_SLOW_PATH=1` restores the old receive and send paths | `wire.py` | before/after on any machine without a second checkout |

Total: 11 to 27 % less chain overhead in the relayed plain-TCP layouts on localhost (most with
standbys, where the coordinator sends most), about 5 % on mTLS, within noise in direct mode,
nothing visible on the emulated link.

Not done, on purpose:

- **In-process or Unix-socket path for the coordinator's local slice.** The loopback hop is two
  messages and about 0.15 ms here. `--direct` already removes the relay through the
  coordinator and measured 0.2 ms better than relayed on the emulated link (10.01 against
  10.24). An in-process slice needs the coordinator to own an engine; that is a restructure.
- **Reading sockets in the event loop (no reader threads).** Saves one more thread wake-up per
  received message, an estimated 30 to 90 µs per token here. Needs the loop rebuilt around
  `select`; too large for this patch.
- **Raw bfloat16 on the wire** (4,096 instead of 8,192 bytes). An engine that receives it
  without knowing would read garbage silently, so it needs a capability in `hello_ack` and a
  version bump, and it cannot be tested without MLX. Expected gain is small: measure it first
  with `kit/hop_test.py --size 4096` against `--size 8192` on the real link.
- **argmax on the GPU.** Would avoid copying 248,320 logits to numpy per token (part of the
  2.3 ms unembed). Tie-breaking of `mx.argmax` against `np.argmax` is not known, and with
  bfloat16 logits ties at the top are plausible, so it could change tokens.

## Task 3: can the next token start earlier?

No. In the two-Mac relayed layout the coordinator waits for nothing it does not need: the next
request leaves 71 to 77 µs after the token's reply is read on localhost (145 to 240 µs when the
processes wake from idle), and that time is the reader hand-off, one accept, two bookkeeping
passes and one send. `generate_text` decodes and prints between tokens; that is two short
tokenizer calls.

Floor for the two-Mac relayed layout: model time plus one network round trip, 16.1 + 9.3 =
25.4 ms with the figures given. On the emulated link (no model) the floor is 9.30 ms, the
emulation's own sleeps add about 0.25 ms, and the chain measures 10.24 ms: 0.6 to 0.7 ms above
the floor, before and after.

Predicted two-Mac figure from this emulation: 16.1 + 10.2 = 26.3 ms if model time inside the
chain equals model time back to back and the Macs' software were as fast as this machine's.
The one Mac data point for software (tiny model, 3 workers + 3 standbys: 2.9 ms of overhead,
against 0.93 ms for the same layout here) says macOS costs up to about 3 times more per
message, so 27 to 28 ms is the honest prediction. Measured: 32.5 ms. After this patch the
prediction moves by 0.1 to 0.4 ms.

## What to run on the Macs to find the rest

1. After an answer, `co.timing()` (one row per slice): `round_trip_ms`, `worker_ms`,
   `engine_ms`, `unembed_ms`, `link_and_framing_ms`. If `engine_ms` for 20 layers is well
   above 7.4 ms, the model runs slower in bursts than back to back (each GPU is busy about a
   quarter of the time in the chain; power management is the suspect). If
   `link_and_framing_ms` of the remote slice is well above 9.3 + 1, it is the link.
   `chat.py` does not print this yet: it filters `worker_stats()` to a fixed key list.
2. The chain without a model across the real link (from `prototype/`). On Mac B:
   `python3 -m swarmchain worker --engine null --engine-module engines.null_engine --model null:layers=40,d=2048 --layers 20:40 --port 7001`,
   on Mac A the same with `--layers 0:20 --port 7000`, then
   `python3 -m swarmchain run --chain 127.0.0.1:7000,<B>:7001 --engine null --engine-module engines.null_engine --model null:layers=40,d=2048 --prompt-ids 1,2,3 --max-tokens 300`.
   The gap per token is link plus software and nothing else. Expect 9.3 + 1 to 2 ms.
3. `python3 prototype/measure_overhead.py --quick` on one Mac: the chain's software cost on
   macOS, old path against new.
4. `SWARM_MLX_THREAD=0` if `chat.py --diagnose` says calling MLX from another thread is safe:
   removes two thread wake-ups per engine call (four calls per token before this patch,
   three after).

## Task 4: below one round trip per token

Any layout in which a token's loop visits both Macs pays at least one round trip per token.
Only overlapping work across the link (speculation) or removing the link goes below it.

**(a) First and last slice on the coordinator's Mac, middle layers remote.** Still one round
trip, and the reply now carries 8,192 bytes instead of 8, so the round trip is if anything
slightly longer. Embed, unembed and the choice of token become local, which saves nothing in
greedy mode (they were never waited for across the link). It helps in one case: sampling.
With `--temperature > 0` the last slice returns the logits, 248,320 × 4 = 993 KB per token,
over the link. At a few hundred Mbit/s that is tens of milliseconds per token. Layout (a)
keeps them on one Mac. A cheaper fix with no layout change: let the last slice's worker call
`pick_token` itself with the seed and position (it is a pure function of logits, temperature,
top-p, seed and position, so every replica draws the same token) and return the id. That is a
message-set change and should raise `wire.VERSION`. Layout (a) is also what option (b) needs.

**(b) A draft that guesses the next token.** *(2026-12-30: the protocol side is built, see
`SPECULATION.md`. As built, a right guess removes the first slice's time from the token, not
the link: the last slice never runs a guess. The figures in this paragraph assume the link is
overlapped too, which is not built.)* With the guess for token t+2 available when
token t+1 is produced, the first slice runs position t+2 while the last slice is still on
t+1. When guesses hold, the chain is a pipeline and a token costs the slower stage, not the
sum plus the link: about max(7.4, 7.4 + 2.3 + draft) ≈ 10.5 to 13.5 ms depending on whether
the draft needs its own 2.3 ms unembed. A wrong guess costs a full unspeculated step plus a
one-position rollback, about 26 to 27 ms. With acceptance p the mean is
p × 12 + (1 − p) × 26.5: 18 ms at p = 0.6, 15 ms at p = 0.8, 13.5 ms at p = 0.9 (against the
25.4 ms floor and 32.5 ms measured). Published acceptance for multi-token-prediction heads on
their own models is 80 to 90 % for the next token; treat that as the upper end, and expect
less on code or unusual text. Needs: the head's weights present in the MLX conversion (many
conversions drop them; check the safetensors keys first), an MLX implementation of the head
(mlx-lm has none), the embedding table and the final hidden state in the same place (so
layout (a), or about 1 GB of embeddings loaded on the last slice too), and speculative steps
in the coordinator (input ids, rollback and `rewind` exist; the pipelining of two steps does
not). A separate small draft model has another vocabulary, so guesses go through text, its
acceptance is lower (assume 40 to 70 %) and it competes for the first Mac's GPU. Uncertainty
is large: none of this is measured.

**(c) Wired or Thunderbolt link.** Round trip 0.3 to 1 ms instead of 9.3: 16.1 + 0.3 to 1 +
1 to 2 of software = 17.5 to 19 ms, if the unexplained 5 ms is link-related; 22 to 24 ms if
it is model time in bursts. No new code, no change to the token stream, and it also shrinks
the cost of a wrong guess in (b). Do this first; it is worth about as much as (b) at 80 %
acceptance and has no failure mode.

## Tests

`prototype/tests/test_onetrip.py` (9 tests, 5 s): one request and one reply per token on the
remote link in the two-Mac relayed layout, counted by a frame-reading proxy (with and without
a shadowing standby); `TCP_NODELAY` on every socket end in plain relayed, plain direct and
mTLS direct; one write per frame and the reader against random splits; the fast send keeps
order when the far end stops reading; version mismatch refused in words; the timing split
adds up.

## Things in the hot path that look like risks (none introduced here)

- Sampling ships about 1 MB of logits per token across the link (above).
- Hedge, detect and ensure timers use `time.time()`; a wall-clock step (NTP, wake from sleep)
  can fire them or hold them back. `time.monotonic()` would not.
- The coordinator's input log (`Slice.inp`, with `log=coord`) and each worker's output buffer
  keep 8 KB per position per slice for the life of the conversation.
- Worker `stats` counters are updated from several connection threads without a lock (counts
  can be slightly off; the new timing fields share this).
- With a backup coordinator, `on_commit` replicates each token before it is released, which
  reads as one more blocking exchange per token on that link (not measured here).
- `.gitignore` has `models/`, which also hides `prototype/engines/fake_mlx/mlx_lm/models/`
  from git. A fresh clone fails `engines/fake_engine_test.py` (seen here) until those files
  are copied in (done here by hand from the bundle copy; they are not in the patch).
