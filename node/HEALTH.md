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
