# Health checks, retries and resume

How the coordinator decides that a Mac is slow, unreachable or gone, and what it does about it.
Code: `swarmnode/health.py` (the judge), `chain.py` (what a conversation does), `service.py`
(links, planner, engine check), `worker.py` (the other end). Steps for two real Macs: `TRY-IT.md`.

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

  straight to GONE:   goodbye; its port refuses US (it accepted before, or its other worker did);
                      it announced it was leaving and then went quiet; its engine is stuck (only
                      with the engine check switched on; it is OFF by default)
```

| state | what happens |
|---|---|
| SUSPECT | also at once when a connection ends (reset or closed). The step in flight waits, the stream stays open, one notice "reconnecting to mac-b ..."; the link and the conversation's connection are dialled again beside the old ones (pause 0.1 s doubling to 0.5 s, with jitter; 1 s per attempt); a spare that **already holds** the layers is brought up to date; nothing is loaded; the planner plans nothing |
| PROBABLY_GONE | such a spare takes over; without one the answer goes on waiting |
| GONE | the link is closed; `NeedReplan`, one new layout for all conversations. If the rest cannot hold the model: up to 5 s for a crashed worker to come back, then the error that names the missing memory |

**Evidence besides silence**

- *Goodbye*: the old fast path, unchanged. `leaving` (confident, at most 30 s ahead) and `goodbye`
  with `stay` (hand-off, sleep) do **not** end the Mac's service at once: it still works and the
  planned hand-off needs it. They remove the grace: the first silence after them is GONE.
- *Risk*: PROBABLY_GONE and GONE come after 0.6 of the usual time while the Mac's guard reports a
  risk of leaving (`safe_now` false or risk at least 0.3; battery, lid and so on go into that
  number): gone after 9 s. The suspect limit is not shortened, so it never falls below
  `suspect_min_s`: how late a heartbeat can be depends on the link. Over a cable all three are x 1.25.
- *Its end closed or reset the connection*: suspected at once, and then as patient as with silence.
  A Mac whose Wi-Fi is switched off may well end its connections first and come back like any other.
  Only a new attempt of ours that is actually refused makes it GONE earlier.
- *Answers still arriving* over a conversation's own connection count as a sign of life, also when
  the standing link has closed.
- *Other Macs asked* (three Macs or more): the coordinator asks up to three healthy ones, on the same
  network as the quiet one (same first three numbers of the IPv4 address, not a cable), to connect to
  it. GONE after 8 s instead of 15 only if every one that answers says no **and** at least two of
  the coordinator's own attempts have failed too. One "yes": no change. A helper only says yes or no;
  its being refused is a "no". With two Macs this step does not exist.
- *The coordinator itself was not running* for more than 1 s (asleep, suspended): that time is not
  counted, neither as a Mac's silence nor as "no progress" of a step (`SWARM_HANG_S`). A quarter of a second
  of each such pause does count, so that being held up again and again cannot hide a dead Mac.

**A connection that ended while nothing was being answered** (between questions, or the anchor
chain): the clock starts when it ended, not when it was last used. It is held, dialled again and
resumed; no layout is rebuilt and no conversation is forgotten.

**Resume.** On a new connection the worker states its boot id. Same process: `resume` returns the
number of positions it holds and a checksum of their input ids (nothing, if the asker is not the
conversation's own coordinator or belongs to an older layout: the worker compares the epoch, and the
epoch in its reply is only the request's own). The coordinator compares count and checksum with its
own log. If they agree it sends only what is missing, or asks again for the one output that was lost
(the worker has it in its buffer). If not: the ordinary `sync`. Another boot id: a fresh joiner that
holds nothing.

**Is the engine working? OFF by default: this has never run on real MLX.** Two ways to switch it on:

- `probe_observe` = 1: the checks run (every `probe_s`, or every 15 s) and nothing is ever done about
  them. Every one is written to `~/.swarm/run/engine-check.log` on the first Mac with how long it
  took, and what would have been done; the numbers are also in `./swarm health --json`
  (`engine_check`). Start with this.
- `probe_s` = 15 (and `probe_observe` 0): the same, and a stuck worker is told to exit; its node starts another.

An idle worker with layers runs one position on a scratch session through the same lock, thread and
GPU as a real step. During answers it is only asked how long the current engine call has been
running. A check is bad if it fails, is unanswered for 15 s, or finds a call running for more than
15 s plus 0.05 s per position in it. One bad check does nothing. Stuck = three bad ones in a row, at
least 15 s apart, with no good one in between: a call that ends within about 45 s never costs a
worker. A single call that runs longer than that cannot be told from a hang, and would.
With `--insecure` a worker takes no such order from anybody.

**The worker's side.** If nothing comes over the standing link for 2.5 s the worker drops it. However
the link ended (that, a reset, a close), it dials again at once, then with pauses of 0.1 s growing to
0.5 s and 1 s per attempt for the first 60 s, after that up to 5 s apart; all known addresses of the coordinator
are tried at the same time. That is what brings a Mac back whose firewall blocks incoming connections.
Measured in simulation (only the second Mac can dial): heard again 0.0 to 0.5 s after the network was back,
for outages of 3 s and of 10 s, silent, reset or closed. How long macOS takes to rejoin Wi-Fi comes on top.

**Who may send these messages.** `probe`, `resume`, `reach` and `restart` need the coordinator role
in the signed list; `resume` also needs the conversation's owner; `reach` and `restart` are taken only
over the standing link, and never with `--insecure`.

### Settings

`"health": {"grace_s": 20}` in `~/.swarm/settings.json` on the first Mac, or `SWARM_HEALTH_GRACE_S=20`.
Read when `up` starts. `./swarm up --old-timeouts` (or `SWARM_OLD_TIMEOUTS=1`, or
`"old_timeouts": true`) switches all of it off. A value that makes no sense (zero, negative, not a
number, a lower bound above its upper bound) is not used, and `up` says so; 0 is allowed for
`probe_s`, `probe_observe` and `rejoin_wait_s`.

| name | default | where it comes from |
|---|---|---|
| `heartbeat_s` | 0.25 | choice: several misses fit into a second |
| `suspect_min_s` | 0.8 | above the worst hop measured with AWDL on (453 ms) plus one heartbeat (250 ms) |
| `suspect_max_s` | 2.5 | choice: the most slack a jittery link gets |
| `probable_min_s`, `probable_max_s` | 3, 6 | choice; between them 2.5 x the suspect limit |
| `grace_s` | 15 | choice: Wi-Fi off for 10 s plus time to rejoin; a reload of a real slice costs a similar time |
| `unreachable_gone_s` | 8 | choice |
| `dial_timeout_s`, `backoff_min_s`, `backoff_max_s` | 1, 0.1, 0.5 | choice |
| `risky_factor`, `wired_factor` | 0.6, 1.25 | choice; the first applies to the two later limits only |
| `probe_s`, `probe_observe` | 0, 0 | engine check off; see above |
| `probe_timeout_s`, `probe_token_s`, `probe_strikes` | 15, 0.05, 3 | choice; only used when it is on |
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
was not needed). A Mac whose standing link was fine but whose connection for a conversation could not
be brought back is recorded as `gone`, `replanned` too. No text, no addresses. `--no-history` switches it off with the rest.
`./swarm history` sums them up under "Short interruptions".

## What is NOT proven, or not covered

- **Nothing here has run on a real Mac or over real Wi-Fi.** The tests use separate processes on one
  Linux machine, a stand-in model, and a relay inside the worker process that holds bytes back, or
  resets or closes connections (seen by both ends or by one). Which of these macOS does when Wi-Fi
  goes off, and how long it takes to rejoin, is unknown here. Defaults marked "choice" are judgement.
- A sleeping coordinator was tried by stopping all its processes for 30 s and once for 9 minutes; 10
  minutes only by moving the clock that the chain reads. A real Mac that sleeps also turns
  its network off, and has to rejoin it within the 15 s after waking.
- The engine check has run on the stand-in engine and the numpy fake of MLX only.
  While it is off, an engine that hangs in a living process is noticed only during an answer, after
  `SWARM_HANG_S` (120 s) without progress, and may then be offered the same layers again, as before.
- A Mac that vanishes, silently or by closing its connections, with no spare, is replaced after 15 s
  (8 with a third Mac on the same network, 9 at risk of leaving). With
  `--old-timeouts` it is about 7 to 10 s of silence, and a reset costs the slice at once. That is the
  price of waiting out blips. A crash is still noticed at once where the coordinator can dial that Mac (its port refuses).
- The indirect check needs three Macs, and an address at which the quiet one accepted us before.
- The coordinator's own failure is out of scope: the backup coordinator is not part of the beta.
- "Refused" (when we meet it ourselves) is trusted: if another device took over the quiet Mac's
  address, that looks like a crash.
- `chat` typed on another Mac loses its own connection if that Mac drops off; the answer is then lost
  to that window.
