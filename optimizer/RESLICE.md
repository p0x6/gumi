# Moving a cut while conversations run

How two neighbouring Macs move a few layers between them (the "shift cut" action of
`DESIGN.md`, sections 3 and 6). **Built and tested:** the engine operations, in
`prototype/gumichain/reslice.py`, for the stand-in engine and the MLX engine. **Not built:** the
messages between Macs described here. **Not run on a real Mac yet:** any of it; use
`./gumi reslice-test`.

## The engine operations

| call | does | blocks conversations |
|---|---|---|
| `plan = prepare_reslice(a, b, order, room_bytes, state_bytes, covered)` | loads and tries out the added layers beside the old slice | between reads of at most 64 MB (or one larger tensor); call it from its own thread |
| `blob = export_layers(session, lo, hi, pos, tag, rollback_to)` | state of those layers at exactly `pos` | yes, short; read only |
| `stage_session(plan, session, blobs, tag, rollback_to)` | checks the bytes, builds the new state beside the old | yes, short; changes nothing visible |
| `unstage_session(plan, session)` | leaves a conversation out again | no |
| `commit_reslice(plan, epoch)` | the switch: reference assignments, undone if one fails | yes, shortest |
| `abort_reslice(plan)` | stay on the old slice | only after `free_first` |
| `reslice(a, b, sessions, ...)` | all of it at once, all or nothing | |

The giver uses the same calls with a smaller range: it has nothing to load.

**Which order was used** is in `plan.order` and in the report.
- `load_first`: the old slice serves until the commit. Needs room for the added layers.
- `free_first`: only for a slice that gains at one end and loses at the other. The dropped weights
  go first, and until commit or abort the engine refuses work (`SliceDown`). If loading fails, the
  dropped layers are read from disk again. If that fails too the engine says `SliceLost` and
  keeps refusing; `abort_reslice` tries again. **So `free_first` is all-or-nothing only as long as
  the old files can still be read.** `load_first` has no such condition.
- `auto` with `room_bytes` picks `load_first`, then, only with `covered=True` (another Mac can serve this
  slice meanwhile), `free_first`, then refuses (`NoRoom`) with nothing touched. Pass the owner guard's figure: without it nothing is checked, and a Mac that is
  short of memory swaps rather than fails.

**Conversation state counts too.** What the added weights leave of `room_bytes` is all that staged
state may use, the received bytes and the peak while building included (`StateNoRoom`; `plan.room_left`,
`plan.staged_bytes`). Pass the expected size as `state_bytes`, so that a move whose conversations will
not fit is refused before loading. The figure is computed from shapes, not measured on a real Mac.

A session that was not staged is refused after the commit (`StaleSession`). The worker discards
and replays it, as it does today.

**Rollback after a move.** A slice keeps its log of inputs if its first layer did not change;
then every position stays reachable that was before. If the first layer changed, the old log is for
the wrong layer and is dropped. Then every position from the move onwards is reachable, and
earlier ones only where all layers have a snapshot (the last 4 calls and up to 4 older ones by
default). Anything else raises, and the conversation is replayed.
The multi-token draft head's own cache does not travel: when the last layer changes hands,
drafts must be fed again from step 0.

## State bytes

`"SWLS" | u16 version | u32 header length | JSON header | arrays | sha256`. The header states engine,
model identity (hash of config and weight index), layer range, position, snapshot positions, the
tag and, per layer, dtypes, shapes and a fingerprint of the weights. The receiver does not
interpret these: it writes the header it expects and compares byte for byte. Shapes come from its
own trial run of the new layer. No allocation uses a number from the sender, there is no pickle, and
`plan.state_limit(pos, rollback_to)` gives the most bytes to read from the network: what is possible for
these layers and still fits. Both sides are given the same `rollback_to`, and more snapshots than it
allows are refused; without it up to 16 must be allowed for (at 8 layers and 8,192 tokens 253 MB
instead of about 59). The bytes are checked in place, not copied; the checksum comes last.

The fingerprint covers all tensor names, shapes and dtypes, but values only of the two norms: a
fine-tune that left a layer's norms and the config untouched would not be noticed.
The checksum finds damage, not forgery. A member of the group can invent plausible numbers, as it can
today with hidden states; only mutual TLS and admission stand against that. The bytes are
derived from the conversation: never write them to disk or logs.

## Hand-over

C is the coordinator, R the Mac that gains layers, G the one that gives them. The cut in force is
a number pair **(epoch, cut)**. Only C raises the epoch. Every step carries its epoch, and a worker
refuses any other than its own.

| # | who | what | conversations |
|---|---|---|---|
| 1 | C | checks files, room and guard stage on R; nothing else in flight; sends PREPARE(E+1, new cut) to both | run |
| 2 | R, G | `prepare_reslice`; answer PREPARED with order, bytes and seconds | run (R stops if `free_first`) |
| 3 | C | stops issuing steps; waits until every step has returned, hedged and shadow steps on standbys included; settles guesses: roll back unconfirmed positions, on R and G alike | **pause starts** |
| 4 | G | per conversation: `export_layers(..., pos, tag, rollback_to=confirmed)`, sent straight to R; stages its own sessions with the same tags | paused |
| 5 | R | reads at most `state_limit(pos, confirmed)`, `stage_session(..., rollback_to=confirmed)`; answers READY with the conversations it accepted | paused |
| 6 | C | **decides**: records (E+1, new cut), at the backup coordinator too | paused |
| 7 | R | on COMMIT(E+1): `commit_reslice(plan, E+1)`; acknowledges | paused |
| 8 | G | on COMMIT(E+1), sent only after R's acknowledgement: `commit_reslice(plan, E+1)`, which frees the layers | **pause ends** when G acknowledges |
| 9 | C | issues steps with epoch E+1; replays conversations R did not accept | run |

The tag is `state_tag(conversation, E+1, tokens)`. C sends R the value it expects, so state for another
conversation, another attempt, or the same length with different tokens is refused. The position
alone would not tell those apart. The tag has no default and no other form is accepted. Export, stage and
commit each check it against the session's exact position and `session.conversation`, **which the
worker must set when it creates a session**: a session without it is refused. Commit also needs the
epoch of the COMMIT message, and takes one session per conversation.

G frees last on purpose. Until R has acknowledged, G can still run the old cut.
The pause could end at R's acknowledgement (step 7) if C sends G the COMMIT ahead of the first new
step on the same connection; a slow G would then cost memory, not answers. To be decided when this is built.

### If something dies

Before step 6 there is one rule: **no decision means the old cut.** C sends ABORT(E+1), both call
`abort_reslice`, and steps go on under epoch E.

| dies during | outcome |
|---|---|
| 1-2, R or G or their link | abort. Conversations never paused (except `free_first` on R) |
| 3-5, link R-G | abort after a time limit C sets; the pause was that long. Old slices are complete on both |
| 3-5, G or R | abort, then ordinary recovery of the dead Mac under the old cut |
| 1-5, C | R and G hear nothing, keep the old slice and the plan. The backup finds no record of E+1 and sends ABORT |
| 6, C | the record decides. With the record at the backup: it continues at 7. Without: ABORT |
| 7, R (or its link to C) before acknowledging | C cannot know if R switched, and need not: it records (E+2, old cut), G aborts and keeps its layers, R is recovered as dead under the old cut. If R returns it reports E+1 and is refused until it rejoins |
| 8, G | new cut stands; G is recovered as dead with its new, smaller range |
| 8, link C-G | as G dead. When G returns with E and a pending plan, C tells it E+1 is in force: it commits, or rejoins |
| 9 on | ordinary failure under the new cut |

Rules that make this work:
- A waiting R or G never decides by itself after READY. It asks C. Waiting costs memory, not
  answers: it still has the old slice.
- `commit_reslice` can raise with the old slice intact and the plan still ready. The Mac then answers
  FAILED, not silence. For R, C goes to (E+2, old cut). For G, retry once, then treat G as dead.
- Repeated messages are harmless: a COMMIT or ABORT for an epoch already settled is only
  acknowledged. The epoch of the plan has to be kept by the worker; the engine only compares the one in
  the tags with the one given to `commit_reslice`.
- On reconnecting, a worker reports (epoch, range, pending epoch). C compares and never adopts it.

### Others that hold these layers

Spares, shadows and checkpoint holders are tied to a layer range. After the decision, one made for
the old range is useless for the slices that changed. It must be moved the same way (its own
sessions, staged from the same bytes) or dropped and warmed again. **A move therefore costs
redundancy until that is done; the optimizer has to price it.**

## What it costs

Nothing below was measured for a move. `./gumi reslice-test` prints the real figures.

| per moved layer | estimate | from |
|---|---|---|
| reading weights, from disk | about 0.75 s | 15 s for a slice of about 20 layers (`DESIGN.md`) |
| reading weights, still cached by macOS | about 0.1 s | 1.1 s for 6.9 GB (`prototype/RESULTS.md`), 0.55 GB per layer |
| once per move: building the empty model and reading file headers | unknown | |
| recurrent layer's state | 2.1 MB, plus 2.1 MB per rollback snapshot sent | 64.4 MB for 30 layers |
| attention layer's state | 2,048 bytes per token: 16.8 MB at 8,192 tokens | 20,480 bytes per token for 10 layers |

Every fourth layer is an attention layer. For long conversations it dominates the pause, and all
conversations pause together, so **prefer cuts that move only recurrent layers when contexts are
long.** On a link of 300 Mbit/s (assumed) 2.1 MB takes about 56 ms and 16.8 MB about 450 ms, per
conversation. KV rows never change once confirmed, so they could be sent ahead during step 2; that
is not built.

## Tolerance on real MLX

On one Mac: none. State and hidden rows keep their exact bits, and the same kernels get the same
inputs in the same call shapes, so tokens must be equal and logits may differ by no more than two
unmoved runs differ from each other (expected: 0). `reslice-test` fails otherwise.
Between Macs with different chips or macOS versions, the same layer may round differently, so after a
move the answer can legitimately continue differently than without it. It is still a correct
answer of the same model, but it is not the same bits, and no test on one Mac can show that.

## Tests

`./gumi reslice-fake-test` (anywhere): moves in random order with steps and rollbacks, compared bit
for bit with an unmoved run; any range to any range; a failure at every step in both orders; damaged,
forged and misplaced state; a fuzz of mixed-up tags; memory limits; a missing or shortened weight file; steps during loading.
`./gumi reslice-test` (a Mac with the model): needs memory for the whole model plus five layers.
