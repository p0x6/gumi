# GPU: the owner's work comes first

On a real M5 Pro the owner trained a model while Gumi served. Our steps got about 50% slower, the
what it cost the training was not measured, and nothing in the guard noticed: it looks at memory, power and departures,
not at the GPU. This adds the missing reflex (optimizer/DESIGN.md, section 1), on each Mac, without
the coordinator.

| file | what |
|---|---|
| `guard/gpu.py` | sensing: how much of the GPU other programs want |
| `guard/pace.py` | the decision: what share of the time Gumi may use the GPU, and the worker's interface |
| `guard/gpu_sim.py` | a pretend GPU for the tests and the tables below |
| `guard/config.py` | settings `gpu_*` and the three modes (`GPU_MODES`) |

**State: not wired into the worker yet, and never run on a Mac.** All numbers below are simulated.

## Sources

None should need root, an entitlement or a permission prompt.

| source | what is read | confidence | confirmed by us on a Mac |
|---|---|---|---|
| `clients` | IORegistry, children of `IOAccelerator`: `AppUsage[].accumulatedGPUTime`, a running total per program in nanoseconds | good: three independent open tools read it the same way ([Stats](https://github.com/exelban/stats) `Modules/GPU/reader.swift`, [agtop](https://github.com/binlecode/agtop) `actop/gpu_registry.py`, [darwin-perf](https://pypi.org/project/darwin-perf/0.2.0/)). Apple does not document it and may change it. | no |
| `device` | IORegistry, `IOAccelerator`: `PerformanceStatistics`, "Device Utilization %" | good that it exists (output captured on an M3 Pro is in [syswatch](https://docs.rs/crate/syswatch/0.7.1/source/src/collect/gpu.rs)'s tests); over what time it averages is unknown | no |
| `steps` | our own step time against its undisturbed value | certain to be readable; what it means is a guess scaled on one real run (1.5x during training) | the 1.5x only |

Read by direct library calls (tried in a child process first, so a crash there is harmless), else by
`ioreg -r -d 2 -w 0 -c IOAccelerator`. Twice a second while serving, every 5 s otherwise, and less
often if a reading is expensive: at most about 2% of one core. **If only the `ioreg` command works and
takes 50 ms, that means a reading every 2.5 s and a reaction of about 5 s, not 2.** After three
failures in a row it asks once a minute.

The best source that works is used, and `status()["source"]` says which:

1. `clients`, unless its figure for *our own* process does not match the time our engine really
   worked (outside 0.15 to 3 times). That catches a wrong unit, a dead counter or a changed format.
2. `device` minus our own busy time, helped by `steps`.
3. `steps` alone.
4. Nothing: carry on at full speed, reason `no_reading`.

`disagree` is true when our steps are 30% slower and yet nobody else uses the GPU (heat, a long
conversation, memory bandwidth). It is reported and not acted on.

**Privacy.** The registry field with a client's process id also holds its program name. The reading
function takes the digits out and drops the rest. Names are never returned, kept or logged; process
ids stay in memory; saved files hold numbers only (there is a test).

## Not fooling ourselves

When we slow down, our use falls and the owner's rises. A rule on "the owner's share" would chase its
own tail. What we see is what the owner *got*; what we need is what they *want*:

    got <= wanted <= got / (1 - ours)      (when the GPU has idle time: wanted = got)

The estimate moves only as far as needed to stay between the two. After we back off the limits still
contain the old estimate, so it does not move. Our own load is subtracted by process id, including the
other workers of this Mac (a node runs two), so it can never count as the owner's.

Slow steps are used to choose *within* the limits: GPU full and our steps slow means the owner is
being starved, so go towards the upper one, as far as the steps are slow (1.1 times: not at all, 1.4 times: all the way). If we then make room and it stays unused, the slowness had
another cause, and this shortcut is switched off for 5 minutes.

A GPU that rests between steps may run them slower (prototype/SPEED.md suspects this). So a step we
held back never counts as evidence. With `steps` alone we are therefore blind while slowed, and try
full pace for 1 s after 15 s, then every 30 to 60 s.

## Pacing

A step of c seconds is followed by enough rest that c is at most `share` of the total. Rest the chain
has anyway counts. One wait is at most 0.5 s, below the 0.8 s of silence the health checks tolerate.
After a very long step (a long prompt) at most 2 s of rest is owed, so **long prompts are held back
less than the share says**; splitting them into shorter steps is the worker's job.

| mode | no slow-down up to | floor reached at | floor | stops taking work |
|---|---|---|---|---|
| `owner-first` (default) | owner wants 15% | 60% | 15% | after 60 s at the floor, only if covered (below) |
| `balanced` | 30% | 90% | 40% | never |
| `full-speed` | always | - | 100% | never (still measures) |

Set in `~/.gumi/guard.json`: `{"gpu_pace": "balanced"}`, or change one number:
`{"gpu_modes": {"owner-first": {"stop_after_s": 0}}}`.

- Down: two readings in a row, then at once to the wanted share.
- Up: 5 s of calm, then 8 points a second. If the owner is back after we began to speed up, the
  calm needed doubles, up to 40 s; it resets once they have been away for 90 s.
- "Stop taking work" refuses new conversations. Running ones go on at the floor. Work is accepted
  again after 60 s of quiet. With `steps` alone it never stops, because then nothing could tell it
  when to start again.
- **A Mac whose slice nobody else can cover never refuses.** Every answer passes every Mac, so a
  refusal without cover would stop the whole gumi. It stays at its floor instead: slow, but alive.
  The caller says so with `Pacer(covered=...)` or `pacer.set_covered(...)`; the default is False. If the
  cover goes away while the Mac refuses, it takes work again at once.

## Layer moves

`pacer.slice_changed(n_layers)` scales the undisturbed step time to the new number of layers. It is
not forgotten: the move may be happening because the owner is training, and with `steps` alone the
training would be learned as normal and the pacing would end. Simulated, training running, layers
moved (20 to between 10 and 38): the owner loses at most 11%, as without a move. Forgetting lifted the
share to 100%.

**Fixed cost per step.** Part of a step may not depend on the number of layers; nobody has measured how
much on a real Mac. It is learned: once this Mac has had two slices of different size in quiet, the two
undisturbed times give it, and later moves are scaled exactly. Until then up to 20% of a step is allowed for:
after a move during the owner's work, steps that become at least a quarter faster and are no slower than that
fixed cost explains are taken as the new undisturbed time. Simulated with `steps` only, 0 to 20% fixed cost,
20 layers cut to between 3 and 10: the pacing never ends early, and full speed is back 70 s after the
training at the latest (before: with 10% fixed cost and less than half the layers, never). If the owner has been away
for 90 s, the first 20 steps after a move set the value directly. A first value is not learned while another
source says the owner is busy.

## Values for the optimizer

| | type | meaning |
|---|---|---|
| `pacer.pace_share` | float, above 0, at most 1 | share of the time our engine may work; 1 = not slowed |
| `pacer.take_work` | bool | False: no new conversations here |
| `pacer.hot_step_s` | float or None | median time of a single-position step that began within 2 ms of the last one's end; the owner's disturbance is in it, the cost of a GPU that had rested is not |

All three are in `status()` too. `hot_step_s` needs three such steps in 10 s, so it is None with one
conversation and usually while slowed. It knows when *our* process last used the GPU, not the other worker of this Mac.

For the service there is `pacer.hedge_after_s` (float, seconds; in `status()` too): 0.25 / `pace_share`. A step
of a paced Mac is late on purpose; asking a standby each time would double the work and gain nothing.

## Two workers on one Mac

They are two processes and one GPU. All pacers of a Mac share one budget (`MacBudget`, the file
`~/.gumi/gpu-budget`, numbers only): the rest that is owed is on a common account, and the lowest share that
a working one allows counts for all. Simulated: together 15% at the floor, not 30%. Each still senses for
itself, so none depends on another. `Pacer()` does this by default; `Pacer(budget=None)` paces alone. If the file
cannot be used, the worker says so once on stderr and paces by itself.

## What it costs (simulated; `./gumi gpu-watch --demo`)

Steps of 10 ms, as on the real Macs. "Chain busy half the time" is one conversation relayed between
Macs; "nearly always" is this Mac under several conversations. Source `clients`, mode `owner-first`.
Speed is this Mac's step rate against an undisturbed Mac. Every token passes through every Mac, so
the whole answer slows with it.

| owner's load | our speed, chain busy half the time | nearly always | owner's loss | without pacing (speed; loss) |
|---|---|---|---|---|
| none | 100% | 100% | - | 100%; - |
| video call, 10% in frames | 96% | 94% | 0%, frames 1.6 to 2.5 ms later | the same |
| steady 30% in frames | 91% | 75% | 0%, 0.3 to 2 ms later | 91 / 75%; 0%, 2 to 4 ms later |
| steady 50% in frames | 41% | 23% | 0%, about 2 ms later | 85 / 71%; 0 / 18% |
| bursts, 2 s on 6 s off | 22% | 13% | 10% | 95 / 93%; 40 / 59% |
| training | 17% | 10% | 10% | 82 / 73%; 40 / 59% |

If the system's counters turn out to include waiting time, light loads look bigger and cost us more
(steady 30%: 29% instead of 75%, nearly-always case).

| training starts / ends | slowed to 35% or less | back at 100% |
|---|---|---|
| `clients` | 1.0 to 1.9 s | 16 s |
| `device` | up to 1.9 s | 22 s |
| `steps` only | up to 1.9 s | 27 s here; up to about 80 s after a long training |

Known weak spots, all in the tests:
- `steps` only: heat or a long conversation is taken for the owner and stays that way; and work that
  was already running when Gumi started is not seen at all.
- `device` only: a steady 50% load is mostly missed (we stay at 80%).
- Bursty work costs us nearly as much as constant work. That is the price of not see-sawing.
- The pretend GPU has one measured number in it (1.5x). How a real GPU divides itself between
  programs is the biggest unknown.

## Check it on a real Mac

    ./gumi gpu-watch --label quiet          # one minute, no other GPU work
    ./gumi gpu-watch --label training       # again with a training or export running
    ./gumi gpu-watch --label both           # again with the training AND Gumi answering
    ./gumi gpu-watch --no-native --seconds 10    # the ioreg command: do the figures match?

It prints every reading and saves `~/gumi-results/gpu-watch-*.json` (numbers only). Expected:

1. Both sources found; one reading takes a few ms.
2. `quiet`: others below about 10%.
3. `training`: others near 100%, and "they agree".
4. `both`: `gumi %` clearly above 0. If gumi + others is far above 100, the counters include waiting.

Still open until then: whether the fields exist on this macOS version and need no permission, the unit
of the counter, the cost of a reading, the averaging time of the device figure, and whether 15% is
low enough that the owner's training is really left alone.

## Wiring it in (not done here; node/ is being changed on another branch)

`node/guminode/worker.py` only. Tried on a scratch copy with the pacer forced to the floor: the fast
node tests gave no failure that the untouched branch does not also give.

```diff
@@ -47,6 +47,8 @@
 import numpy as np                                         # noqa: E402
 from gumichain import wire                                # noqa: E402
 from gumichain.worker import Worker, _Conn, _Sess         # noqa: E402
+from guard.config import GuardConfig                       # noqa: E402
+from guard.pace import Pacer                               # noqa: E402
 
 
 T_START = time.time()
@@ -132,6 +134,9 @@
         self.seen_addrs = set()
         self.boot = secrets.token_hex(6)        # another process, even on the same port, has another one
         self.op = None                          # (since, positions) of the engine call that is running
+        self.want_intake, self.pace_layers = True, None
+        self.pacer = Pacer(GuardConfig.load(os.environ.get("GUMI_GUARD_JSON")), on_take_work=self._pace_work,
+                           covered=False).start()
         self.lost_at = None                     # when the standing link was last seen to die
         self.test_hang = os.environ.get("GUMI_TEST_HANG_FILE")        # TEST ONLY
 
@@ -288,7 +293,34 @@
         if self.test_compute:                   # TEST ONLY: the stand-in takes as long as a real slice would,
             time.sleep(self.test_compute)       # inside the engine lock (one GPU: one step at a time)
             self.stats["engine_s"] += self.test_compute
-        return super()._apply(c, s, pos, iids, x, tokens, conf)
+        if self.layers != self.pace_layers:
+            self.pace_layers = self.layers
+            self.pacer.slice_changed(self.layers[1] - self.layers[0])
+        wait = self.pacer.before_step()
+        if wait > 0:                            # under the engine lock on purpose: one GPU, one queue
+            c.busy_since = time.time()          # keeps the "busy" messages going meanwhile
+            time.sleep(wait)
+        t0 = time.monotonic()
+        try:
+            return super()._apply(c, s, pos, iids, x, tokens, conf)
+        finally:
+            self.pacer.after_step(time.monotonic() - t0, len(iids))
+
+    # ---- GPU pacing (guard/GPU.md): two switches for new work, the guard's and the pacer's
+    def pause_intake(self):
+        self.want_intake = False
+        super().pause_intake()
+
+    def resume_intake(self):
+        self.want_intake = True
+        if self.pacer.take_work:
+            super().resume_intake()
+
+    def _pace_work(self, ok):
+        if not ok:
+            super().pause_intake()
+        elif self.want_intake:
+            super().resume_intake()
 
     # ---- memory ----------------------------------------------------------------------------
     def _mx_call(self, eng_exec, name):
```

- `GuardConfig.load` without a path reads `~/.gumi/guard.json`. A node with another home should pass
  its path (`hm.guard_json`) in `GUMI_GUARD_JSON`.
- For the optimizer: `self.pacer.status()` has `pace_share`, `take_work`, `owner_gpu` and `slowdown` for
  `NodeState` (None = not measured), `hot_step_s`, plus `share`, `reason`, `source`.
- **Still missing: who sets `covered`.** Only the coordinator knows whether a standby holds this slice. It
  has to send that whenever it changes, and the worker then calls `self.pacer.set_covered(bool(h["covered"]))`.
  No such message exists yet. Until it does, no Mac ever refuses work because of pacing.
- **Tested before the calls `slice_changed(n)` and `covered` were added**; not tried again since.

### Hedging: the service must know that a paced step is late on purpose

`service.py` hedges after a fixed 250 ms, so with a paced Mac nearly every step would be asked for twice. The
worker puts the figure into its answer to the ping that comes every 0.25 s (`worker.py`, `_dispatch2`,
before `if t == "hello":`):

```diff
+        if t == "ping":
+            return c.send({"t": "pong", "hedge_after_s": self.pacer.hedge_after_s})
```

and the service follows it (`service.py`, `_link_msg`, first thing under `if t == "pong":`), two lines:

```diff
+            link.guard["hedge_after_s"] = h.get("hedge_after_s") or 0.0
+            for co in [self.chain] + [v.co for v in list(self.convs.values())]: co is None or setattr(co.cfg, "hedge_ms", max([self.cfg_kw["hedge_ms"]] + [1e3 * l.guard.get("hedge_after_s", 0.0) for l in list(self.links.values()) if l.layers]))
```

The slowest paced Mac that holds layers sets it for all; without pacing it stays at today's 250 ms (30 for the
stand-in). `Cfg.hedge_ms` is read at every step, and the 250 ms for batches never go below it. A conversation
that starts between two pings has the old value for at most 0.25 s. **Not run in the service**: only these two lines, with stand-in objects.
