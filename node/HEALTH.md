# Health checks, retries and resume

How the coordinator decides that a Mac is slow, unreachable or gone, and what it does about it.
Code: `swarmnode/health.py` (the judge), `chain.py` (what a conversation does), `service.py`
(links, planner, engine check), `worker.py` (the other end).

## Before

(As of commit eb7a9b8. `./swarm up --old-timeouts` still behaves this way.)

**Who watches whom.** Only the coordinator watches. There were two independent clocks:

| clock | constant | default | effect when it runs out |
|---|---|---|---|
| ping on each Mac's standing link | `SWARM_PING_S` | 1 s | sends a ping |
| silence on the standing link | `SWARM_LINK_DEAD_S` | 6 s | link closed: "disconnected (no answer for 6 s)" |
| silence on a conversation's own connection while a reply is owed | `SWARM_DETECT_MS` | 5000 ms (1000 stand-in) | the worker is dropped from the chain |
| a slice with no worker | `SWARM_GRACE_S` | 2 s (+3 s while a dial is in flight) | `NeedReplan` |
| links asked "still there?" before planning | `Service._probe` | 1.5 s | silent ones left out for 5 s |
| no progress at all in a step | `SWARM_HANG_S` | 120 s (20 stand-in) | `Hang`, then a re-plan |
| layout must be quiet before planning | `SWARM_SETTLE_S` | 2 s | |
| dial of a data connection / hello | `_dial`, `hello_s` | 3 s / 5 s | retried every `rejoin_s` = 1 s |

While a worker computes it sends `busy` every 50 ms, so a long prompt is not silence.

**What happened next.** A dropped worker's slice was empty at once. A warm spare or standby took it
(replaying the inputs from the coordinator's log). With no spare: after the grace, `NeedReplan` ->
`_recover_shared` -> every Coordinator retired (`_bump`), a new plan, weights loaded where the
layers changed, the whole conversation replayed. So on a real pair of Macs about 7 to 10 s of
silence cost a full reload, and a connection that was merely reset lost its slice at once.

**What was already good, and is reused.** Every input position has a unique input id. A worker
keeps a conversation's state by session id, not by connection. `sync` finds the longest matching
prefix of input ids; a repeated `fwd` with the same ids is answered from the output buffer without
computing again; the epoch fences off replies from an older layout. Resending is therefore safe.

**Goodbyes.** Ctrl-C (SIGTERM) sends `goodbye`; the owner guard sends `leaving` (lead time,
confidence) and `goodbye` with `stay` (stage 2, or the Mac is about to sleep). The chain hands the
slice to a spare first, or raises `NeedReplan(leaving)` at once. This path needed no timeouts.

**What the client saw.** Nothing during the silence (the stream just stopped), then the notes "A Mac
left in the middle of the answer ..." and "Back after N s ...", or an error if the remaining Macs
could not hold the model.

**An engine that hangs while the process lives** kept sending `busy`, so only `SWARM_HANG_S` caught
it, and the hung process was then offered the same layers again.

## Now

`up` uses this by default. `health.py` judges each worker process (Mac, slot) from evidence; the
rest of the code asks it. Two processes run per Mac; people see the worse of them.

```
             silence > suspect limit            silence > 2.5 x that limit         silence > grace
  HEALTHY ----------------------------> SUSPECT ---------------------> PROBABLY_GONE ------> GONE
     ^                                     |                                |                  |
     +------- any valid message -----------+--------------------------------+                  |
     +------- a new connection (same process: goes on; new process: a fresh joiner) -----------+

  straight to GONE:   goodbye; its port refuses us (it accepted before); its engine is stuck;
                      it announced it was leaving and then went quiet
```

| state | what happens |
|---|---|
| SUSPECT | the step in flight waits, the stream stays open, one notice "reconnecting to mac-b ..."; the link and the conversation's connection are dialled again beside the old ones (pause 0.1 s doubling to 0.5 s, with jitter; 1 s per attempt); a spare that **already holds** the layers is brought up to date; nothing is loaded; the planner plans nothing |
| PROBABLY_GONE | such a spare takes over; without one the answer goes on waiting |
| GONE | the link is closed; `NeedReplan`, one new layout for all conversations. If the rest cannot hold the model: up to 5 s for a crashed worker to come back, then the error that names the missing memory |

**Evidence besides silence**

- *Goodbye*: the old fast path, unchanged. `leaving` (confident, at most 30 s ahead) and `goodbye`
  with `stay` (hand-off, sleep) do **not** end the Mac's service at once: it still works and the
  planned hand-off needs it. They remove the grace: the first silence after them is GONE.
- *Risk*: limits x 0.6 while the Mac's guard reports a risk of leaving (`safe_now` false or risk at
  least 0.3; battery, lid and so on go into that number); x 1.25 over a cable.
- *Closed, not refused*: its end closed the link and nothing reopens it: PROBABLY_GONE after 1 s,
  GONE after 3 s (a crash on a Mac that we cannot dial).
- *Another Mac asked* (three or more Macs): the coordinator asks a healthy one to connect to the
  quiet one. It cannot either: GONE after 8 s instead of 15. It is refused: GONE. It can: no change
  (the path from the coordinator is what counts). With two Macs this step does not exist.
- *The coordinator itself was not running* for more than 1 s: that time is not counted.

**Resume.** On a new connection the worker states its boot id. Same process: `resume` returns the
number of positions it holds, its epoch and a checksum of their input ids; the coordinator compares
them with its own log. If they agree it sends only what is missing, or asks again for the one
output that was lost (the worker has it in its buffer). If not: the ordinary `sync`. Another boot
id: a fresh joiner that holds nothing.

**Is the engine working?** Every 15 s an idle worker with layers runs one position on a scratch
session through the same lock, thread and GPU as a real step. During answers it is only asked how
long the current engine call has been running. Stuck = unanswered or running for more than 15 s plus
0.05 s per position in the call. The worker process is then told to exit; its node starts another.

**The worker's side.** If nothing comes over the standing link for 2.5 s the worker drops it and
dials again. That is what brings a Mac back whose firewall blocks incoming connections.

### Settings

`"health": {"grace_s": 20}` in `~/.swarm/settings.json` on the first Mac, or `SWARM_HEALTH_GRACE_S=20`.
Read when `up` starts. `./swarm up --old-timeouts` (or `SWARM_OLD_TIMEOUTS=1`, or
`"old_timeouts": true`) switches all of it off.

| name | default | where it comes from |
|---|---|---|
| `heartbeat_s` | 0.25 | choice: several misses fit into a second |
| `suspect_min_s` | 0.8 | above the worst hop measured with AWDL on (453 ms) plus one heartbeat (250 ms) |
| `suspect_max_s` | 2.5 | choice: the most slack a jittery link gets |
| `probable_min_s`, `probable_max_s` | 3, 6 | choice; between them 2.5 x the suspect limit |
| `grace_s` | 15 | choice: Wi-Fi off for 10 s plus time to rejoin; a reload of a real slice costs a similar time |
| `unreachable_gone_s` | 8 | choice |
| `closed_probable_s`, `closed_gone_s` | 1, 3 | choice: 3 s is the old grace plus one dial |
| `dial_timeout_s`, `backoff_min_s`, `backoff_max_s` | 1, 0.1, 0.5 | choice |
| `risky_factor`, `wired_factor` | 0.6, 1.25 | choice |
| `probe_s`, `probe_timeout_s`, `probe_token_s` | 15, 15, 0.05 | choice; `probe_s` 0 = no engine check |
| `rejoin_wait_s` | 5 | choice: a worker process restarts in about 1 s here, slower on a Mac |

The suspect limit of a link is mean + 8 x spread + 2 x (worst - mean) of the gaps between its last
64 heartbeats, kept between the two bounds (the middle of them until 8 have come). Measured on your
Macs: Wi-Fi hop p50 9, p95 12, p99 32, max 99 ms with AWDL off; p95 61, p99 224, max 453 ms with
AWDL on; a token step is about 35 ms.

### What you can look at

`./swarm health` (state, last heard, jitter, limits, layouts rebuilt), the `health` column of
`./swarm status`, the dashboard's Network tab, `nodes[].health` in the control API.

History: one `blip` record per incident and Mac: device id, start, `duration_s`, `deepest`, `cause`,
`outcome` (`resumed`, `failed_over`, `replanned`, or `gone`: it went and nothing had to be or could
be done), `tokens_replayed` (positions computed again anywhere, also by a spare that got ready and
was not needed). No text, no addresses. `--no-history` switches it off with the rest.
`./swarm history` sums them up under "Short interruptions".

## What is NOT covered

- **Nothing here has run on a real Mac or over real Wi-Fi.** The tests use separate processes on one
  Linux machine, a stand-in model, and a relay inside the worker process that holds bytes back.
  How macOS behaves when Wi-Fi goes off (it may reset connections instead of going silent) and how
  long it takes to rejoin is unknown here. Defaults marked "choice" are judgement, not measurement.
- The engine check has run on the stand-in engine and the numpy fake of MLX only. On a real model it
  allocates a scratch state for a moment. If a first call after loading takes over 15 s, raise
  `probe_timeout_s`.
- A Mac that vanishes in plain silence, with no spare, is now replaced after 15 s (8 with a third
  Mac), which is slower than before (about 7 to 10 s). That is the price of waiting out blips.
- The indirect check needs three Macs, and an address at which the quiet one accepted us before.
- The coordinator's own failure is out of scope: the backup coordinator is not part of the beta.
- "Refused" is trusted: if another device took over the quiet Mac's address, that looks like a crash.
- `chat` typed on another Mac loses its own connection if that Mac drops off; the answer is then lost
  to that window.

## How to try it on two Macs

Both nodes up, `./swarm health` shows both healthy. On the first Mac start `./swarm chat` and ask for
something long. While it writes, on the **second** Mac:

1. Turn Wi-Fi off for 3 s, then on. Expected: the text stops, " [reconnecting to mac-b ...] " once,
   then it goes on. No "Laying the model out again".
2. The same for 10 s. The same, if the Mac has rejoined the network about 15 s after you began.
   If not: with two Macs that are both needed, a message that the rest cannot hold the model; ask
   again once `./swarm health` says healthy.
3. Meanwhile, in another window on the first Mac: `while sleep 1; do ./swarm health; done`

Paste back: the output of `./swarm health` before and after (jitter, suspect after, "Layouts rebuilt"
should still be 0), the "Short interruptions" lines of `./swarm history`, and the lines with
`"kind":"blip"` in `~/.swarm/history/usage-*.jsonl`. If something looks wrong, repeat it with
`./swarm up --old-timeouts` and say whether that differs.
