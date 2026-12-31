# One optimizer for the gumi: design contract (v2)

Every placement, balancing, spare and pacing decision comes from one place, reading one
picture of the group, scored against one goal. This replaces separate rules in
`plan.make_plan` / `plan.better` / `_redundancy`, and is where role detection and
multi-model placement will plug in.

## 1. Three layers, split by speed

| layer | period | where | decides |
|---|---|---|---|
| reflex | ms to 1 s | on each Mac, no coordinator needed | owner needs the GPU or memory: pace, stop; lid/sleep: goodbye; silence: health.py |
| balance | 5 to 30 s | coordinator | move the cut, warm/drop a spare, switch chain, do nothing |
| placement | hours | coordinator | which Mac stores which layers of which model, roles |

A reflex never waits for the optimizer. The optimizer never undoes a reflex: it sees the
result as a changed measurement and plans around it.

## 2. The picture (`types.Snapshot`)

Measured values only, each with age, sample count and source. Unknown is `None`, never a guess
disguised as a measurement; the predictor substitutes a documented pessimistic default.

What v2 added, and what each field protects against:

| field | protects against |
|---|---|
| `Snapshot.schema`, `Decision.schema` | reading an old log with new meanings |
| `NodeState.health`, constants `HEALTH` | two spellings of one state. Spelled as `health.py` spells it. An unknown word is not an error (the decision loop must survive it) but unsafe: no new load, no change while such a Mac computes, and the reason says so |
| `Measure.source` | a Mac that praises itself. `self` can make a Mac look slower, never faster; it is the default, so an unlabelled figure is not trusted |
| `ms_per_layer`, `slowdown` | (redefined) by the coordinator's clock, from steps that found the Mac busy. They contain the wait of a paced Mac, which is what the chain gets |
| `step_hot_ms` | a late or missing view from the coordinator. The Mac's own time for one step over the layers it holds in this snapshot, only steps without an idle gap, without the pacing wait, median of 20 s. Counts only when slower than what the coordinator sees |
| `slow_start_ms` | a fitted idle constant. How much slower a step gets at most after idling, learned per Mac by `learn.py`. Used to predict arrangements, never to reinterpret a measurement. (Not in the review's list; without it chains of many Macs are over-rated: `join_fast` fell from 149% to 104% of today) |
| `pace_share` | moving layers onto a Mac that brakes. Service time = own step / share. Below 0.95 it may give layers, never receive |
| `take_work` | a chain that starts no new answer because one Mac refuses. Barred like a guard stage; after `hold_s` the chain is rebuilt without it, if that is possible |
| `owner_gpu` | (redefined) the share others **want**, not what they get beside us. For a Mac we have no speed of, owner first means we get what they leave |
| `have_ranges` | planning on files nobody has seen. `None` = unknown = no new layers; `EVERYTHING` is said explicitly. Layers a Mac already holds are not questioned |
| `SliceState.model`, `.chain`, `Snapshot.models`, `.demands` | having to change every stored arrangement when a second chain comes. This version plans one chain of one model and says so when there are more |
| `SliceState.state` | counting on a spare that is still loading. Not part of `==`: an arrangement is who holds what |
| role `standby` | it computes along, so it costs its owner GPU time; it can take over like a spare |
| `ModelState.embed_bytes`, `norm_bytes`, `head_bytes` | overfilling the first and the last Mac |
| `Snapshot.change` | not knowing which change is in flight (replaces `changing`) |
| `Snapshot.recovering` | guessing the end of a recovery from health words. Macs the detector has not decided about; it must take a Mac out once it is gone for good, or nothing will be planned |
| `Snapshot.epoch`, `Action.base_epoch` | carrying out a decision made on a picture that is no longer true. The default, -1, is never valid |
| `Action.giver`, `receiver`, `lo`, `hi` | an executor that must compare two arrangements to learn what to do |
| action kind `download` | a proposal hidden in the list of rejections |
| `Action.load_first` | freezing the group for the time a new chain takes to load |
| `Outcome`, `decide(snap, last)` | taking "nobody carried it out" for "it was refused" |
| `Decision.repeated` | a log with the same proposal every 5 s |

**What the snapshot builder must supply** for this to hold: `Learner.seen` with sums over about 2 s of what
the coordinator's own clock shows (hot: time between two answers when the second step was already waiting;
cold: round trip less link time, with the idle gap before it), and `Learner.benchmark` with a trial run that
the coordinator timed when the Mac was admitted. A benchmark the Mac reports itself must stay marked `self`;
such a Mac is planned with the pessimistic default until it has served.

What remains possible: a Mac can lie slow (every owner has that right anyway), and one that serves nothing
can hide that its owner is busy; the first seconds of service show it.

## 3. Hard rules (filters, never weighed against speed)

1. Owner first: memory within the guard's budget; no new load at guard stage > 0, while paced, or while
   the Mac refuses work.
2. Privacy: a node below the job's required route level is not a candidate.
3. A slice only where its files are; otherwise the plan is a proposal to download.
4. At most one structural change in flight. No change during GONE recovery.
5. An answer in progress is never made wrong. A move happens between steps with exact state
   hand-off, or it waits.

## 4. The goal

    J(plan) = value(tokens/s delivered at current demand)
              - risk_cost(expected pause seconds from departures)
              - owner_cost(contention we cause)
    score(action) = [J(after) - J(now)] * horizon - transition_cost(action)

Single unit: **tokens delivered over the horizon** (a stall of p seconds costs p * rate).
Weights are few, named, documented in `config.py`, and each has a unit.
Act only if score > `min_gain` AND the gain has held for `hold_s`; after acting, `cooldown_s`.
Doing nothing is always a candidate and wins ties.

- A pause up to `pause_ok_s` costs its length, a longer one P * P / `pause_ok_s`: one stall of 20 s is worse
  than twenty of 1 s. A 20 s freeze therefore needs a gain of about 27%, not 7%. There is no absolute limit:
  with an owner training, one freeze is better than a tenth of the speed until they finish.
- While nothing has changed since our last move, a further move needs `second_look` times the gain.
  Such a second opinion must also hold as long as a fine correction (`fine_hold_s`): nothing has happened, so
  there is no hurry. A speed, a link time or the demand that changed since is news and has neither.
- The cooldown is there to see what our move did. News does not wait for it, only for its own hold; a move that
  would give layers back to the Mac that just lost some always waits.
- Smoothing happens once. `learn.py` reports the median of about 7 s (a change shows 4 s after it begins or ends),
  the hold (25 s) outlasts bursts of 20 s, the medians of the last five pictures choose the cut, and that move must
  also pay on the picture of this moment. A hiccup of another Mac that hides the gain for a moment does not start
  the hold again; the end of the slowness itself does.
- Where moves were overtaken soon, the next is charged for being undone: its price twice, and `hold_s` of what is
  lost if the old conditions return.
- With nobody there, plan for the usual number of conversations and price the change at zero: it interrupts
  no one. Holds and cooldown stay.

## 5. Predictor

The relayed chain is a closed queueing network: C conversations, each with one step in
flight. Slices are single servers (service time s_i), links are pure delay Z.
Exact mean value analysis gives throughput and per-conversation rate.
First check (500-run soak, C=4, tokens / wall): predicted 84.9 / 63.1 / 69.3 against
measured 87.1 / 61.1 / 69.8 for the clean, training and late stretches. NOT proof: answers have
unequal lengths, so C is below 4 near the end of each run, and engine_ms comes from one
conversation. The full-load rate is probably nearer the 1/max(s_i) bound (100.6). Resolve this
in the simulator before trusting absolute numbers; ranking of plans matters more.

Node speed is learned as `ms_per_layer` (idle-machine baseline) and `slowdown` (current / baseline),
within 10% of the baseline taken as 1. A GPU that idled is slower on its next step; the size is learned per
Mac. The policy shares no fitted constant with the simulator, and `python3 -m optimizer.sim.robust` repeats
the scenarios with that effect at 0, 0.5 and 2 times and setting in 3 times faster and slower, on held-out
seeds. Still shared: the load speed (section 6) and the idea of convoys. One recording on two Macs: do not
trust absolute numbers.
Contention = slowdown not explained by our own load. Bench field `aggregate_tok_s`
is the sum of per-conversation rates, NOT delivered throughput: never calibrate on it.

## 6. Actions and prices

| action | price |
|---|---|
| do nothing | 0 |
| shift cut by k layers | load k layers on the receiver (disk or cache) + 2.1 MB state per recurrent layer + KV; both sides need room |
| warm / drop a spare | load time; memory held |
| switch to spare | state replay |
| rebuild chain, `load_first` | replay (about 2 to 7 s of silence in the simulator); loading meanwhile only slows the Macs that compute; needs room for old and new layers together |
| rebuild chain | full load + replay; for repairs, and where that room is missing |

`Action.load_first`: every Mac loads what it lacks beside what it has while the old chain serves
(`prepare_reslice`, order `load_first`), then the chain is switched between two steps and the contexts are
computed again. If a Mac leaves meanwhile, the old chain stays. The executor must refuse it when the room is
gone, like a shift. What is left of the pause is the replay; doing that in the background too needs the new
slices to be fed while the old ones serve, which is not built and not simulated.

Known: about 0.55 GB per layer, 64.4 MB recurrent state for all 30 recurrent layers, KV 20,480
bytes per token for all 10 attention layers, cold load of a slice about 15 s.

## 7. Explainability

Every decision, including "nothing", yields a `Decision` with the inputs used, the top
alternatives with their scores, and one plain sentence. `./gumi why` will print it. If a
decision cannot be explained from its record, that is a bug.

The record holds what explains the decision and nothing more: a Mac is named with a cause only where that
cause is the decision ("mac is about to stop"). Whose Mac is slow, busy, paced or away is not written down;
hard rules are recorded as counts, and only when nothing was allowed. Snapshots do contain it: do not keep
them. Even so, moves away from a Mac say something about its owner: the log stays with the coordinator's admin.

## 8. Modes

`off` (today's planner) | `shadow` (decides and logs, changes nothing; the first release) |
`on`. Shadow on real Macs comes before `on`.

The core does not know the mode. In shadow the caller passes `Outcome(..., "not_attempted")` or nothing:
the proposal then stands and is repeated (`repeated=True`, log it once), no cooldown starts and nothing is
learned from it. In `on` it passes `applied`, `refused` or `failed`; the last two keep that arrangement from
being proposed again for 120 s, then twice as long each time.

## 9. Acceptance

- Replays today's bench: reacts to the training within 60 s; at most one move per real change.
- Noise only (no real change) for 8 simulated hours: zero structural actions.
- Never worse than today's planner by more than 3% in any scenario; hard rules never broken.
- Deterministic: same snapshots, same decisions. No I/O and no clock reads in the core.
