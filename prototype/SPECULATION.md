# Pipelined speculation: starting token t+1 before token t is confirmed

Written 2026-12-30. Everything here was built and measured on a shared 2-core Linux machine
with stand-in models. **Nothing in this file ran on a Mac, on MLX or on a real network, and no
speed-up on real hardware is claimed.** The Mac figures further down are estimates from a
formula; the section "What to run on the Macs" turns them into measurements.

## Status

| | |
|---|---|
| **Built and tested here** | Speculation in the coordinator for the relayed path (`Cfg(spec=depth)`, off by default); draft sources (oracle, repeat table, a worker's hint, an interface for a local model); adaptive switch and depth; the timing model; `tests/test_spec.py` (14 tests), speculative runs in `tests/test_invariant.py`, link counts in `tests/test_onetrip.py`; `measure_spec.py`; `draft_diagnose.py`; `chat.py --spec`. |
| **Built, tested only against the numpy stand-in for MLX** (bookkeeping, not numerics) | The two drafts in `engines/mlx_engine.py` (= `kit/mlx_engine.py`): the first slice's early exit and the last slice's multi-token head; `draft_measure.py`. **UNTESTED ON MLX.** |
| **Not built** | More than one step in flight per slice (which is what would let the *link* overlap, see "What this does not do"); speculation on the direct worker-to-worker path and with checkpoint holders (both refuse `Cfg(spec)` in words); a small local draft model (interface only); wiring into `node/` (not this change's to edit: see the last section); a `--spec` flag on `python -m gumichain run`. |
| **Unknown until measured on a Mac** | The acceptance rate of either real draft on this model, their cost in ms, whether the model folder holds the head's tensors, and therefore whether any of this is worth switching on. |

## The idea in one picture

Two Macs, relayed: coordinator and slice 0 on Mac A, slice 1 on Mac B. `c0`, `c1` = model
time of each slice, `L` = one direction of the link.

Without speculation every token walks the whole loop and slice 0 is idle two thirds of the time:

```
time ->
Mac A slice 0  [ t ]................................[t+1]................................[t+2]
link                \-- L -->                  <-- L --/  \-- L -->                  <-- L --/
Mac B slice 1            [   t   ]                              [  t+1  ]
token out                         t+1 known here ^                        t+2 known here ^
per token:     c0 + L + c1 + L
```

With speculation slice 0 runs position t+1 on a *guess* while slice 1 is still working on t.
When the real token arrives and equals the guess, slice 0's output for t+1 is already
waiting and goes to slice 1 at once:

```
Mac A slice 0  [ t ][t+1 guess]..............[t+2 guess]..............[t+3 guess]
link                \-- L -->        <-- L --/\-- L -->        <-- L --/\-- L -->
Mac B slice 1            [   t   ]                 [  t+1  ]                 [  t+2  ]
confirm                          t+1 = guess? yes ^        t+2 = guess? yes ^
per token (guess right):   L + c1 + L          (slice 0's time has left the loop)
per token (guess wrong):   c0 + L + c1 + L + rollback   (slice 0 undoes one position and runs the real token)
```

Three Macs (slice 0 on A, slice 1 on B, slice 2 on C), depth 2, every guess right. The two
slices that are not last both work ahead; the token period is the slowest single slice's own
round trip instead of the sum of all three:

```
without:  A [ t ]--> B [ t ]--> C [ t ]--> A [t+1]--> B [t+1]--> C [t+1]-->      per token: rt0 + rt1 + rt2

with:     A [ t ][t+1 g][t+2 g]      [t+3 g]            [t+4 g]
          B      [  t  ]      [t+1 g]        [ t+2 g ]          [ t+3 g ]
          C             [  t  ]       [ t+1 ]           [ t+2 ]                  per token: max(rt0, rt1, rt2)
                              ^ t+1 confirmed  ^ t+2 confirmed  ^ t+3 confirmed
```

("rt" of a slice = from the coordinator sending it a position to having its output: its model
time plus both directions of its link plus software. This is `round_trip_ms` in
`Coordinator.timing()`.)

**The last slice never runs a guess.** It is handed position t+1 only after it has itself
produced token t+1, so by then the input is known. Consequences: the link to the last slice
still carries exactly one request and one reply per token (tested), the last slice's Mac does
no wasted work, and a sampler that takes the position from the length of the token list (as
`node/guminode/chain.py` does) stays correct. The price: in the two-Mac layout the loop
`L + c1 + L` of the last slice is the floor of this design. Going below it needs two steps in
flight on the link at once, which is not built.

### "The last slice proposes" (multi-token head)

The head on the last slice reads the final hidden state of position t and the token t+1 just
chosen, and proposes token t+2. It is computed **after** the reply for t has been sent and
travels as a separate small message ("hint"), so it never holds a token back:

```
Mac B slice 1  [   t   ][head]                    [  t+1  ][head]
                        \ reply: token t+1        \ reply: token t+2
                         \ hint: guess for t+2     \ hint: guess for t+3
Mac A slice 0  ......[t+1]........[t+2 on the hint]...........[t+3 on the hint]
               (t+1 was itself run on the hint that came with token t)
```

When the reply with token t+1 arrives, slice 0 has already run t+1 on the previous hint; a
few ms later the hint for t+2 arrives and slice 0 runs t+2 **while slice 1 runs t+1**. In the
two-Mac layout this buys exactly what any instant draft buys at depth 1: per token
`L + c1 + L` instead of `c0 + L + c1 + L`. The head's own time (one layer plus one pass over
the vocabulary, a few ms: to be measured) falls into the gap in which Mac B would otherwise
wait for the next request (two link directions, about 9 ms on the measured Wi-Fi), and the
hint needs to arrive only before slice 0 would otherwise idle: it costs compute on Mac B, not
time, as long as it is shorter than that gap. The head cannot look further than one token
past the one being produced, so depth is 1 with this source.

## How it works in the coordinator

`gumichain/coordinator.py`, section "pipelined speculation". Switch: `Cfg(spec=depth)`
(0 = off, the default; nothing below runs then and the old code path is used unchanged).

**Working log.** `tokens` / `iids` stay what they were: the released, confirmed log. After
them comes a short working tail `wtok` / `wiid`: first at most one token the last slice has
confirmed but `generate()` has not handed out yet, then up to `depth` guesses. Every entry
gets an input id when it is created.

- Guess right: the entry simply becomes confirmed. **Same input id**, so every slice that
  already ran it holds exactly the state it needs; nothing is sent again.
- Guess wrong: every replica that was *sent* a position from the wrong one on is told
  `rollback` to that position. The real token is appended under a **new input id**. So a
  guessed input and the real one at the same position are always distinguishable by id, on
  the wire and in every worker's log.

**Fencing a wrong branch.** A reply computed on a wrong guess can still be on its way when
the real token's step for the same position is already in flight. Three independent things
keep it out: (1) the rollback raises that replica's sync generation and replies carry the
generation they were asked under (`tag`); (2) a reply is matched to the waiting step by
position *and* first/last input id, and the ids differ; (3) the worker itself answers in
order, so the stale reply precedes the rollback's acknowledgement. Test:
`stale_speculative_reply_is_never_accepted`, which also shows the scenario gives wrong tokens
when check (1)+(2) are disabled by the injected bug `accept_stale`.

**Release rule.** `generate()` hands out (and first replicates to a backup coordinator, and
checks the output rule for) only the confirmed head of the working tail. A guess is never
released, never shown, never in `coordinator.tokens`. Test: `nothing_unconfirmed_is_released`
(126 wrong guesses three deep, none visible at any callback).

**Who runs what.**

| positions | primaries of slices before the last | primary of the last slice | standbys |
|---|---|---|---|
| released | yes | yes | yes |
| confirmed, not yet handed out | yes | no | no |
| guessed | yes | no | no |

- **Standbys shadow released inputs only.** Decision, for three reasons: a standby then never
  needs a rollback because of a guess; the output rule ("release only after every standby has
  acknowledged receipt of the inputs behind the token") keeps its exact meaning; and it keeps
  the standbys' work and undo snapshots near what they are without speculation (the fleet
  emulator, `emufleet/results.md`: with three slices, peak snapshots held 150 when shadows
  follow guesses against 78 on confirmed inputs only; shadow work 117 % of a plain chain's
  steps against 99 %). Cost: after a promotion the
  new primary replays the few guessed positions the old one was ahead by; that is the ordinary
  "replay what it has not been sent" rule.
- **Hedging** only ever asks a standby for a step on released positions. A step that started
  on a guess becomes hedgeable when its position is released; its clock is the original send
  time, so a stalled primary is hedged immediately at that moment. One addition: with
  speculation on, a step is also hedged when its primary is silent *while acknowledging a
  rollback* (found by the freeze test: without it the chain waited for the silence detector).
- **Goodbye / planned hand-off**: the standby counts as caught up when it holds the released
  positions; guesses are replayed to it after promotion. No new guess is made while any
  primary is leaving, warned or suspected.
- **Kill / freeze**: recovery is the unchanged rule "replay `[sent, done)` then send the step
  in flight", over the working log. A resync sends the working log's ids; a replica that is
  in the middle of a resync when a guess turns out wrong is resynced again.
- **Epochs / coordinator fail-over**: replicated state is the released log only. A backup
  that takes over sends the workers those ids; they drop whatever the old coordinator had
  them compute on guesses, and the old coordinator is fenced by the term as before (tested).
- **Edits, new turns, prefix reuse** (`rewind`, `start`): the working tail is dropped first;
  `rewind` already rolls every replica back, `start` rolls back those that ran ahead.
- **Sampling**: the guess is compared with the token the *sampler* drew for (seed, position),
  because the comparison happens after the sampling coordinator has turned the last slice's
  logits into a token. A draft may return candidates with logits; the sampling coordinator
  then feeds what its sampler would draw from them for that position (same uniform number),
  a greedy one the most likely. Positions come from the step, not from the list length.
- **Stop tokens and max_tokens**: `generate_text` sets `coordinator.spec_stop` and
  `spec_until`. A stop token is never fed as a position and nothing is guessed behind it or
  behind the last token the limit allows (tested: no worker holds a position past the end).
- **Owner guard**: no new guess while any primary reports guard stage 1 or higher (tested
  with the worker's `report` hook). `coordinator.spec_hold = True` pauses guesses from
  outside, for a layer that knows other conversations are waiting for the same workers.
- **Messages on a link**: last slice: unchanged, one request and one reply per token. A
  middle slice at depth 1: per position at most one speculative exchange and, only after a
  wrong guess, one rollback and one confirming exchange. At depth d a position can be guessed
  up to d times (once per earlier guess it was chained to). `spec_hint="mtp"` adds one
  payload-free frame per token after the reply. All counted by a frame-reading proxy in
  `tests/test_onetrip.py`; the pre-existing tests there are unchanged.

A side change that applies with or without speculation: `_pump` now reads what arrived while
nobody was pumping before any timer looks at how long a replica has been silent (a reply that
sat in the queue between two `generate()` calls no longer counts as silence).

### Bounded cost

- `Cfg.spec` caps the number of unconfirmed guesses.
- **Adaptive switch** (`spec_adapt`, on by default). The acceptance rate over the last
  `spec_win` (32) checked guesses is compared with a threshold once `spec_min_n` (12) are in.
  Below it speculation is switched off: no more guesses are fed. The draft keeps being asked
  and scored against the real tokens, which costs nothing for the built-in sources, and when
  the rate is `spec_hyst` (0.10) above the threshold speculation comes back.
  Threshold = max(`spec_min_accept` (0.30), break-even of the formula below).
- **Adaptive depth** (same switch): never deeper than slices − 1 (deeper keeps no extra slice
  busy, it only wastes compute and makes a wrong guess wait for a step that is thrown away),
  and only as deep as `p ** depth >= 1/2` at the measured rate p.

## The break-even formula

From the coordinator's own counters (`Coordinator.spec_numbers()`; the per-slice round trips
are the ones `Coordinator.timing()` reports):

```
T0 = rt_0 + rt_1 + ... + rt_(n-1)       ms per token without speculation
H  = ms per token when every guess is right
     = max(rt_k) once depth >= slices - 1;  for less depth: draft.spec_period(rt, depth)
M  = measured time from a wrongly guessed token to the next token
R  = M - T0                              what a wrong guess costs beyond a plain step

ms per token at acceptance p  =  p * H  +  (1 - p) * (T0 + R)

speculation saves time  <=>  p > R / (T0 - H + R)
```

R has two parts. The rollback proper: with an undo snapshot for the position (the stand-in,
and the MLX engine for the last 4 positions) it is one small exchange with the slice, measured
0.3 ms on the local slice here; if a position had to be replayed instead it is that replay
(0.6 ms per token was measured on a Mac for batched replay). And the wait for a step on the
wrong branch that is already running: a slice cannot stop in the middle of a step, so the
rollback queues behind it. At depth 1 with two slices nothing is running on the wrong branch
when the real token arrives (R is about 0.3 ms, break-even about 3 %). At depth 3 with two
slices the first slice is usually in the middle of a deeper guess (R measured 4 to 5 ms).

Why a floor of 30 % on top of the formula: at depth 1 the formula says speculation saves
*time* at almost any acceptance rate, because a wrong guess is nearly free in time. It is not
free in compute: every wrong guess is one slice step thrown away on the first slice's Mac.
Below 30 % that is more than 0.7 wasted steps per token for less than a tenth off the token
time. The floor is `Cfg.spec_min_accept`.

The emulator's formula `s * (1 + (1 - p)(n - 1))` with cap `1 / (1 - p)` describes a deeper
pipeline than the one built here: every stage, including the last, works ahead and the hop is
overlapped too. It is the reference for "what this does not do" below, not for these tables.

## Measured on the stand-in

`python3 measure_spec.py` (`out/measure_spec.md`). Model time is a sleep of 8 ms per slice
and position (`engines/sleep_engine.py`), the link is 4.65 ms each way to every slice but the
first, the rollback uses an undo snapshot, the draft is an oracle that is wrong with the
stated probability and answers at once. 250 tokens per cell. The sleeps overshoot a little
and the chain's software adds its part, so a slice round trip here is 8.6 ms (local) and
18.1 to 18.5 ms (remote) instead of 8 and 17.3. Tokens equal the single-process reference in
every cell.

**Two slices, two machines.** Without speculation 26.88 ms per token (round trips 8.56 +
18.05).

| depth | accuracy (realised) | ms per token | against none | event model | closed form | wasted slice steps per token |
|---|---|---|---|---|---|---|
| 1 | 0.45 | 22.82 | 1.18x | 23.01 | 22.85 | 0.55 |
| 1 | 0.54 | 22.29 | 1.21x | 22.24 | 22.22 | 0.46 |
| 1 | 0.66 | 21.23 | 1.27x | 21.11 | 21.11 | 0.34 |
| 1 | 0.81 | 20.04 | 1.34x | 19.80 | 19.82 | 0.19 |
| 1 | 0.91 | 19.17 | 1.40x | 18.86 | 18.87 | 0.09 |
| 2 | 0.45 | 23.11 | 1.16x | 22.95 | 23.04 | 1.10 |
| 2 | 0.54 | 22.50 | 1.19x | 22.21 | 22.33 | 0.93 |
| 2 | 0.66 | 21.24 | 1.27x | 21.07 | 21.09 | 0.68 |
| 2 | 0.81 | 20.05 | 1.34x | 19.78 | 19.80 | 0.38 |
| 2 | 0.91 | 18.96 | 1.42x | 18.84 | 18.83 | 0.18 |
| 3 | 0.45 | 25.24 | 1.06x | 25.35 | 25.19 | 1.65 |
| 3 | 0.54 | 24.33 | 1.10x | 23.90 | 24.15 | 1.39 |
| 3 | 0.66 | 22.27 | 1.21x | 21.99 | 22.02 | 1.02 |
| 3 | 0.81 | 20.58 | 1.31x | 20.06 | 20.15 | 0.57 |
| 3 | 0.91 | 19.35 | 1.39x | 18.90 | 18.92 | 0.26 |

With two slices depth 1 is all there is to gain: deeper guesses keep nothing else busy, waste
two to three times the compute and, at depth 3, make a wrong guess wait (31 ms to the next
token after a wrong guess instead of 27). The ceiling is 18.05 ms (1.49x): the last slice's
own loop.

**Three slices, three machines.** Without speculation 46.32 ms per token (round trips 8.81 +
18.40 + 18.48).

| depth | accuracy (realised) | ms per token | against none | event model | closed form | wasted slice steps per token |
|---|---|---|---|---|---|---|
| 1 | 0.45 | 37.15 | 1.25x | 36.83 | 37.88 | 1.10 |
| 1 | 0.54 | 34.66 | 1.34x | 34.72 | 35.30 | 0.93 |
| 1 | 0.66 | 32.00 | 1.45x | 31.58 | 32.35 | 0.68 |
| 1 | 0.81 | 28.02 | 1.65x | 27.90 | 28.05 | 0.38 |
| 1 | 0.91 | 25.24 | 1.84x | 25.20 | 25.37 | 0.18 |
| 2 | 0.45 | 38.93 | 1.19x | 44.07 | 39.11 | 1.94 |
| 2 | 0.54 | 35.83 | 1.29x | 40.18 | 35.95 | 1.63 |
| 2 | 0.66 | 30.56 | 1.52x | 34.20 | 30.46 | 1.15 |
| 2 | 0.81 | 25.61 | 1.81x | 27.44 | 25.51 | 0.66 |
| 2 | 0.91 | 21.98 | 2.11x | 22.53 | 21.84 | 0.32 |
| 3 | 0.45 | 38.54 | 1.20x | 44.20 | 38.65 | 2.46 |
| 3 | 0.54 | 36.11 | 1.28x | 40.16 | 36.28 | 2.12 |
| 3 | 0.66 | 31.49 | 1.47x | 34.23 | 31.49 | 1.55 |
| 3 | 0.81 | 26.02 | 1.78x | 27.51 | 26.03 | 0.89 |
| 3 | 0.91 | 22.01 | 2.11x | 22.60 | 21.94 | 0.41 |

Depth 2 beats depth 1 above roughly 60 % acceptance and loses below (the rule
`p ** depth >= 1/2` switches at 71 %, a little late on this layout). After a wrong guess the
next token took 50 to 52 ms at depth 1 and 54 to 58 ms at depth 2 and 3, against 46 without:
R is 4 to 12 ms here.

- *Event model* = `draft.spec_model`: a simulation of the scheduling rules with the measured
  round trips, the realised accuracy, a rollback of 0.3 ms on the first slice and one link
  round trip on the others. It is within 3 % at two slices and up to 15 % too slow at three
  slices with depth 2 or 3 and low accuracy.
- *Closed form* = the formula above with H from the model and R measured in the same cell. It
  is within 3 % everywhere, which is what the adaptive switch rests on.
- **A bias to know about in the three-machine table.** The harness emulates a link by making
  the worker sleep before it reads and before it answers. A rollback for a middle slice
  therefore waits behind the emulated link time of the step in flight, which a real link would
  overlap. The wrong-guess cost of a *remote speculating* slice is overstated by up to one
  link round trip per wrong guess, so the three-machine numbers are pessimistic by at most
  (1 − p) × 9.3 ms per token. The two-machine table is not affected (its remote slice never
  runs a guess).

**Where it breaks even** (formula, this emulation's round trips):

| layout | depth | every guess right | break-even at R = 0.3 ms | at R = 2 ms | at R = 8 ms |
|---|---|---|---|---|---|
| 2 slices | 1 to 3 | 18.05 ms | 3 % | 19 % | 48 % |
| 3 slices | 1 | 22.82 ms | 1 % | 8 % | 26 % |
| 3 slices | 2 to 3 | 18.48 ms | 1 % | 7 % | 23 % |

Measured at the low end (two slices, asked depth 3, 250 tokens):

| draft | adaptive switch | ms per token | against none | wasted slice steps per token |
|---|---|---|---|---|
| always wrong | off | 34.88 | 0.77x | 2.99 |
| always wrong | on | 27.51 | 0.98x | 0.01 (switched off after 12 guesses) |
| right 20 % | off | 30.28 | 0.89x | 2.42 |
| right 20 % | on | 27.48 | 0.98x | 0.08 (switched off) |
| right 60 % | off | 24.08 | 1.12x | 1.39 |
| right 60 % | on | 23.13 | 1.16x | 0.46 (depth held at 1) |
| right 90 % | off | 19.36 | 1.39x | 0.26 |
| right 90 % | on | 19.55 | 1.37x | 0.09 |

So a draft that is always wrong, left unchecked at depth 3, makes the chain 23 % slower and
triples the first slice's work; with the switch the damage is 12 guesses.

## The drafts

`gumichain/draft.py`. A draft is `draft(position, context) -> token | (ids, logits) | None`,
set with `coordinator.draft = ...`.

| source | where it runs | cost | status |
|---|---|---|---|
| `OracleDraft(reference, p, seed)` | coordinator | none | tests and measurements only: knows the answer, wrong with probability 1 − p (seeded, a pure function of the position) |
| `NGramDraft(n)` | coordinator | a dictionary lookup | built. Repeats what followed the same last n tokens before. Silent on new text, right on repeated text (code, lists, quoted prompt). Accuracy on real chat unknown; `draft_measure.py` reports it. |
| `Cfg(spec_hint="lens")` | first slice's worker | one final-norm + output-head pass (2.3 ms was measured for the head on the last slice) | built; MLX side untested |
| `Cfg(spec_hint="mtp")` | last slice's worker | one extra layer + one head pass, to be measured | built; MLX side untested; needs the head's tensors on disk |
| `LocalModelDraft(step)` | coordinator's machine | a small model | **interface only** |
| `FirstOf(a, b)` | | | first source that has a guess |

### The multi-token head: what could and could not be established

**Could be established, from code.** Two independent implementations were read from PyPI and
agree on what the head computes:

- vLLM 0.36.0, `vllm/model_executor/models/qwen3_5_mtp.py` (`Qwen3_5MultiTokenPredictor`;
  vLLM with `qwen3_next_mtp` is what the model card recommends, per the research notes);
- mlx-vlm 0.8.6, `mlx_vlm/speculative/drafters/qwen3_5_mtp/qwen3_5_mtp.py`
  (`Qwen3_5MTPDraftModel`), an MLX implementation.

```
x      = fc( concat[ pre_fc_norm_embedding( embed(token_{j+1}) ),
                     pre_fc_norm_hidden( h_j ) ] )                  # Linear 2H -> H, no bias
x      = decoder_layer(x)          # mtp_num_hidden_layers of them (1): attention + MoE block,
                                   # built as the trunk's layer class with "full attention"
logits = lm_head( norm(x) )        # for token_{j+2}
```

- `h_j` is the trunk's last hidden state at position j **after the final norm** (in both
  codes the trunk's forward returns the normed state and that is what the head is handed).
- The embedding comes first in the concat. `embed` and `lm_head` are the trunk's own tables.
- The layer is an attention layer and keeps **its own KV cache over all earlier positions**:
  the head has state. It must be fed every position (the prompt in one batch), and a rollback
  trims it. mlx-vlm starts its position counter at 0 for the pair (hidden 0, token 1).
- Tensor names in the publisher's layout: `mtp.fc.weight`, `mtp.pre_fc_norm_embedding.weight`,
  `mtp.pre_fc_norm_hidden.weight`, `mtp.norm.weight`, `mtp.layers.0.*`. In that layout the
  norm weights are stored zero-centred and mlx-vlm adds 1.0 when it strips the `mtp.` prefix.
  This matches the research notes (19 tensors, `fc` [2048, 4096], seven norms needing +1.0).
- transformers 5.27.1 has a generic `MTPCandidateGenerator`, but its Qwen3.5 classes list
  `^mtp.*` under keys to ignore on load: it does not run this head. mlx-lm 0.32.2 drops every
  `mtp.` tensor in `sanitize` and only loads `model*.safetensors` from the folder's top level.

**Could not be established here.**

- **Whether the Macs' model folder holds the head.** The research notes say the publisher's
  card puts it in `optiq/mtp.safetensors`; the folder listing given for the Macs names only
  `optiq/optiq_vision.safetensors`. `draft_diagnose.py` answers this in two seconds.
- **The exact names, dtypes and quantisation inside that file** (the card says 4-bit
  projections and bf16 norms). The loader handles the layouts mlx-vlm handles (one
  `experts.gate_up_proj` per layer, one module per expert, already-converted `switch_mlp.*`,
  with `.scales` / `.biases`) and works out bits and group size from the shapes. If the file
  does not fit, it refuses with the missing and unexpected names instead of guessing.
- **Anything numerical.** The implementation in `mlx_engine.py` is checked against the numpy
  stand-in for: which hidden state (after the final norm), which token, concat order, the
  head's own cache position, trim and redo, +1.0 on prefixed norms, lazy loading of the
  embedding table on the last slice, and that the token path stays bit-identical with the head
  loaded. A wrong detail on real MLX would show as a low acceptance rate, never as wrong
  tokens.
- **Acceptance on this model in this chain.** Figures others published for this model's head,
  one or two tokens deep, range from 59 % (a third party on an M5 Max, with no speed-up) to
  86 % (llama.cpp on an M2 Ultra) and 89 % (the publisher of another runtime), all on single
  machines and none split by chat and code (`research_notes/.../draft_and_model_facts.md`,
  section 1).

Memory for the head on the last slice's Mac: its own tensors (the notes say 1.6 GB in bf16,
less if the sidecar is 4-bit) plus the embedding table, which the last slice does not hold
today (about 1 GB in bf16 for 248,320 × 2048, less if quantised). `draft_measure.py` reports
the real numbers.

### A draft that needs no new weights: early exit on the first slice

`Engine.draft_exit`: the model's own final norm and output head applied to the *first slice's*
output ("logit lens"). The guess for token t+1 exists as soon as slice 0 has run position t,
on the coordinator's Mac, with no link in between, so it can also chain (guess t+2 from the
guessed t+1). What it needs: the first slice loads the final norm and the output head on first
use (the head is 248,320 × 2048: about 0.25 GB at 4 bits, 0.5 GB at 8 bits, 1 GB in bf16;
measured by `draft_measure.py`). What it costs: one head pass per guess on Mac A, 2.3 ms if it
costs what the same pass costs on the last slice, in time slice 0 has to spare.

**Its accuracy is unknown.** The layers of this model were not trained to be read out at
layer 20 of 40. The research notes found no measurement of an untrained early exit used as a
draft on any model; the published acceptance rates for early-exit drafts (57 to 73 %) are all
for models trained or adapted for it. Expect less, possibly far less. That is why it is
measured before anything else and why the adaptive switch exists.

What is **not** possible: using the tiny model already on the Macs as the draft. It has a
different vocabulary, so its tokens are not this model's tokens. A small model of the same
family would do (the notes name a 4-bit Qwen3.5-4B build of about 3 GB whose table has the
same size; that the ids are identical is likely and unverified) and would plug in as
`LocalModelDraft`; it competes with slice 0 for Mac A's GPU and is not built.

## What to run on the Macs, in order

All from the bundle folder. `scripts/dev chat-demo` and `scripts/dev serve-slice` pass their arguments
through to `prototype/chat.py`, so they need no change; the two new tools have no launcher
entry yet (lines to add are in the hand-over report), so they are given as python commands.
`$PY` is the bundle's Python (`.venv/bin/python`), `$TARGET_MODEL` the model folder.

1. **What is on disk** (either Mac, 2 seconds, no MLX):
   `cd prototype && $PY draft_diagnose.py --model "$TARGET_MODEL"`
   Send `~/gumi-results/draft-diagnose-*.json`. It says whether the head is there.
2. **How good are the drafts** (Mac A alone, the whole model in one process, a few minutes):
   `cd prototype && $PY draft_measure.py --model "$TARGET_MODEL"`
   Send `~/gumi-results/draft-measure-*.json`. Acceptance of `lens`, `mtp` (if on disk) and
   `ngram`, chat and code separately, cost per guess, memory. If a step fails the file says
   which; the first run is also the first run of the engine's draft code on MLX.
   Add `--temperature 0.7 --top-p 0.9` once to see the rates under sampling.
3. **Baseline with the new timing lines** (Mac B: `scripts/dev serve-slice 1 --slices 2 --target`;
   Mac A): `scripts/dev chat-demo "Explain how a hash map works" --target --slices 2 --remote 1=<B>:7001 --max-tokens 300 --reference none`
   This now prints, per slice, round trip = worker (model, unembed) + link and framing. That
   is also the instrument for the 5 ms the two-Mac test could not explain.
4. **Speculation**, only if step 2 shows an acceptance above about 30 % for some draft:
   the same command plus `--spec 1 --spec-draft lens` (or `mtp`, or `lens+ngram`).
   It prints guesses checked, the share that was right, steps thrown away, the break-even,
   and then runs the same prompt again on the same workers without speculation: the token ids
   must be IDENTICAL (if not, that is a bug: send `~/gumi-results/chat-*.json`), and the two
   medians in ms per token are the measurement.
5. Optional: a code prompt, `--temperature 0.7`, and with three Macs `--spec 2`.

Both Macs must run the same bundle: a worker from before this change ignores the request for
a hint (no speculation happens, nothing breaks).

## What to expect on the measured Wi-Fi numbers (estimate, not a measurement)

Measured on the two Macs: 32.5 ms per token, of which about 16 ms model time in two slices of
about 8 ms, 9.3 ms link round trip and about 5 ms not yet explained. With depth 1 a right
guess removes the first slice's round trip `rt_0` from the token and a wrong one costs about
R = 0.5 ms more than today:

```
ms per token  =  32.5  -  p * rt_0  +  (1 - p) * 0.5
```

`rt_0` is not known exactly: about 7.4 ms of model time plus embed plus local software, and
possibly part of the unexplained 5 ms. Taking 7 to 10 ms:

| acceptance p | ms per token | tokens per second | against 32.5 ms |
|---|---|---|---|
| 0 (or speculation off) | 32.5 to 33.0 | 30.3 to 30.8 | 1.00x to 0.98x |
| 0.3 | 29.9 to 30.8 | 32.5 to 33.5 | 1.06x to 1.09x |
| 0.5 | 27.8 to 29.3 | 34.2 to 36.0 | 1.11x to 1.17x |
| 0.6 | 26.7 to 28.5 | 35.1 to 37.5 | 1.14x to 1.22x |
| 0.7 | 25.7 to 27.8 | 36.0 to 39.0 | 1.17x to 1.27x |
| 0.8 | 24.6 to 27.0 | 37.0 to 40.7 | 1.20x to 1.32x |
| 0.9 | 23.6 to 26.3 | 38.1 to 42.5 | 1.24x to 1.38x |
| 1.0 | 22.5 to 25.5 | 39.2 to 44.4 | 1.27x to 1.44x |

The row that applies is unknown: the multi-token head has been reported at 59 to 89 % on this
model elsewhere (if it is on disk and the port is right), the early exit has never been
measured and may sit in the first rows. The ceiling of this design on two Macs is the last
row, 1.27x to 1.44x, never more, because the last slice's loop (its model time plus the link
round trip) stays. A wired link (SPEED.md, option c) is worth more than
that and has no failure mode; the two add up, since speculation removes `rt_0` and the cable
shrinks the link part.

## Risks and costs

- **Wasted compute on a laptop someone owns.** Each wrong guess at depth 1 is one first-slice
  step thrown away (about 7.4 ms of Mac A's GPU). Per token that is (1 − p) steps, per
  accepted token (1 − p) / p. On top comes the draft itself for every token: 2.3 ms on Mac A
  for the early exit, an estimated 3 ms on Mac B for the head (to be measured). Against the
  14.8 ms of model time a token costs today:

  | acceptance | wasted first-slice time per token | plus early-exit draft | extra GPU work per token | time saved per token |
  |---|---|---|---|---|
  | 0.3 | 5.2 ms | 2.3 ms | +51 % | 5 to 8 % |
  | 0.5 | 3.7 ms | 2.3 ms | +41 % | 10 to 15 % |
  | 0.7 | 2.2 ms | 2.3 ms | +31 % | 15 to 21 % |
  | 0.9 | 0.7 ms | 2.3 ms | +21 % | 19 to 28 % |

  ("time saved" is the estimate table above read as a share of 32.5 ms.)

  Speculation trades energy on the first Mac for time. Deeper than slices − 1 it only wastes
  (depth 3 on two slices: up to 3 steps per token thrown away, measured). All of it lands on
  the Macs that are *not* last; the last slice's Mac does no speculative work, only the head.
- **Owner guard.** Guesses stop while any primary reports stage 1 or higher, and while a
  primary is leaving, warned or suspected. What is in flight at that moment (at most `depth`
  positions) finishes or is rolled back. The guard's own measurements (GPU contention) see
  the extra work as load like any other. Not built: telling the guard that load is
  speculative so it could ask for it to stop first.
- **Several conversations at once.** The fleet emulator found speculation matters much less
  when slices are shared (three slices: 22 against 53 tokens per second for one conversation
  without and with speculation at 90 % acceptance, but 64 against 64 in total for four
  conversations at once), because the first slice is then not idle while it waits: a guess
  takes the place of another conversation's real step. The coordinator cannot see other
  conversations. `coordinator.spec_hold` is the switch for the layer that can; nothing sets
  it yet.
- **Memory.** Early exit: the output head and final norm on the first slice's Mac. Head: its
  tensors plus the embedding table on the last slice's Mac. Undo snapshots: the MLX engine
  already keeps the last 4 recurrent states per slice and conversation whether or not
  speculation is on; depth above 3 would start to replay instead.
- **Sampling.** A guess is compared with the sampled token, so acceptance under sampling is
  lower than greedy acceptance. `draft_measure.py --temperature` shows by how much.
- **Different chips give different numbers.** Correctness here means every consumer consumed
  the same agreed stream. Speculation does not change who computes a confirmed position or
  how the calls are cut (guessed positions are single-position steps, like every generated
  token already is), so on the stand-in the tokens equal the non-speculative run exactly. On
  MLX the open question is the one that exists without speculation: whether restoring an undo
  snapshot and recomputing gives bit-identical state. `chat.py --spec` checks the outcome by
  running the same prompt without speculation on the same workers.
- **The head's first run.** A wiring mistake in the untested MLX code cannot produce a wrong
  token; it produces wrong guesses, which the switch turns off. A crash in the draft code is
  caught in the worker, counted (`draft_errors` in the worker's stats) and means no hint.

## What this does not do

- **Overlap the link.** One step is in flight per slice. Letting the last slice take t+1
  while its answer for t is still travelling (two steps in flight, the last slice computing on
  unconfirmed input) would bring the two-Mac token time from `L + c1 + L` towards
  `max(c0, c1)`: with the emulation's figures from about 18 ms to about 9 ms when every guess
  is right, and by the emulator's formula `s (1 + (1 − p)(n − 1))` with s = 9 and n = 3 to
  about 13 ms at 80 % acceptance. It needs a queue of steps per slice in the coordinator, the
  hedge clock moved to "reached the head of the queue", samplers that take the position from
  the step (the one in `text.py` already does; the one in `node/` does not), guesses several
  tokens deep (the head gives one), and it gives up the property that the last slice's Mac
  does no wasted work. Not built.
- The direct worker-to-worker path, checkpoint holders: `Cfg(spec)` is refused there.
- Showing provisional text. Deliberately: an earlier experiment with "draft bridging" rolled
  back hundreds of tokens on screen.

## Files

| file | what |
|---|---|
| `gumichain/coordinator.py` | `Cfg.spec*`, working log, `_spec_plan`, `_spec_out`, `_spec_flush`, adaptive switch, `spec_numbers()` |
| `gumichain/draft.py` | draft sources; `spec_model`, `spec_period`, `expected_ms`, `break_even` |
| `gumichain/worker.py` (additive) | `_hint` (reply first, then the proposal), `_draft_trim`, `draft` in `hello_ack`, `rb_link` for the harness |
| `gumichain/engine.py` (additive) | the optional engine methods documented; stand-in versions of them |
| `gumichain/text.py` | sampler takes the position from the step; `_draft_pick`; `generate_text` sets the end of the answer |
| `engines/mlx_engine.py`, `kit/mlx_engine.py` | `draft_caps`, `draft_exit`, `draft_feed` / `draft_next` / `draft_trim`, `mtp_probe`, `safetensors_header` (identical files; UNTESTED ON MLX) |
| `engines/sleep_engine.py` | the null model with a sleep per step, for `measure_spec.py` |
| `tests/test_spec.py`, `tests/spechelp.py` | 14 tests; the samplers and references they share with the invariant test |
| `tests/test_invariant.py` | `--spec 0/1/both`: every relayed combination once more with speculation |
| `tests/test_onetrip.py` | three tests on what crosses a link with speculation on |
| `measure_spec.py` | the tables above |
| `draft_diagnose.py`, `draft_measure.py` | the two on-Mac steps |
| `chat.py` | `--spec`, `--spec-draft`, per-slice timing, the comparison run |
