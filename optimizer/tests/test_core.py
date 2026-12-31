"""Tests of the optimizer core.  Run: python3 optimizer/tests/test_core.py"""
import heapq
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import time
import unittest
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from optimizer.config import SPEC, Config                                             # noqa: E402
from optimizer.engine import Optimizer                                                # noqa: E402
from optimizer.learn import Learner                                                   # noqa: E402
from optimizer.predict import Predictor, interval, mva, throughput                              # noqa: E402
from optimizer.sim import rules                                                       # noqa: E402
from optimizer.types import (COORDINATOR, EVERYTHING, SELF, Change, Demand, Measure, ModelState, NodeState, Outcome,  # noqa: E402
                             SliceState, Snapshot)

GB = 10 ** 9
BENCH = os.path.join(os.path.dirname(HERE), "sim", "data", "bench-500-with-training.json")


# ------------------------------------------------------------------------------------ builders
def M(v, age=1.0, n=50, source=COORDINATOR):
    return Measure(v, age, n, source)


def model(n=40, layer=550_000_000):
    return ModelState("m", n, (layer,) * n, tuple(i % 4 != 3 for i in range(n)), 2_146_667, 20_480)


def node(id, ms=0.4, slow=1.0, gb=14.0, **kw):
    d = dict(connected=True, budget_bytes=int(gb * GB), ms_per_layer=M(ms), slowdown=M(slow), rtt_ms=M(7.3),
             leave_rate_per_h=M(0.0), have_ranges=EVERYTHING)
    d.update(kw)
    if d.get("local"):
        d["rtt_ms"] = M(0.0)
    return NodeState(id, **d)


def source(name):
    with open(os.path.join(os.path.dirname(HERE), name)) as f:
        return f.read()


def P(n, a, b):
    return SliceState(n, a, b)


def S(n, a, b):
    return SliceState(n, a, b, "spare")


def snap(nodes, slices, t=0.0, C=4.0, ctx=500.0, route=0, changing=False, m=None):
    return Snapshot(t, (m or model(),), tuple(nodes), tuple(slices), (Demand(C, ctx, route),),
                    Change("shift") if changing else None)


def two(slow=1.0, gb=14.0, t=0.0, cut=20, **kw):
    """The two real Macs of the recording."""
    return snap([node("mbp", 0.397, 1.0, gb, local=True), node("mac", 0.487, slow, gb)],
                [P("mbp", 0, cut), P("mac", cut, 40)], t=t, **kw)


def run(opt, s, until, step=5.0, start=0.0, result=None):
    """Same picture, time passing.  -> [(t, decision)] of the actions.  result: what became of each."""
    out, t, last = [], start, None
    while t <= until:
        d = opt.decide(replace(s, t=t), last)
        last = Outcome(d.action.base_epoch, result) if result and d.action.kind != "none" else None
        if d.action.kind != "none":
            out.append((t, d))
        t += step
    return out


def first(s, cfg=None, until=60.0):
    acts = run(Optimizer(cfg), s, until)
    return acts[0][1] if acts else None


# ------------------------------------------------------------------------------------ oracles
def violations(before, after, cfg):
    """The hard rules, written again without looking at the engine."""
    bad, nodes = [], {n.id: n for n in before.nodes}
    pr = [s for s in after if s.role == "primary"]
    if [x for s in pr for x in range(s.a, s.b)] != list(range(before.model.n_layers)):
        bad.append("coverage/contiguity")
    m, C = before.model, max(cfg.memory_conversations, math.ceil(before.demand.active))
    total, had = {}, {}
    for s in before.slices:
        had.setdefault(s.node, set()).update(range(s.a, s.b))
    for s in after:
        w = sum(m.layer_bytes[s.a:s.b]) + m.embed_bytes * (s.a == 0) + (m.norm_bytes + m.head_bytes) * (s.b == m.n_layers)
        st = sum((m.recurrent_state_bytes if m.recurrent[i] else m.kv_bytes_per_token * before.demand.context_tokens) * C
                 for i in range(s.a, s.b))
        total[s.node] = total.get(s.node, 0) + max(w * 1.05, w * 1.01 + st)
        n = nodes[s.node]
        if s.b <= s.a:
            bad.append("empty slice")
        if n.route_level < before.demand.min_route_level:
            bad.append("route level")
        if not any(a <= s.a and s.b <= b for a, b in n.have_ranges or ()) and not set(range(s.a, s.b)) <= had.get(s.node, set()):
            bad.append("files")
        if not n.connected or n.health in ("gone", "probably gone"):
            bad.append("dead node")
        if set(range(s.a, s.b)) - had.get(s.node, set()) and (
                n.guard_stage > 0 or n.health != "healthy" or not n.take_work or (n.pace_share.value or 1.0) < 0.95):
            bad.append("new load on a guarded or unhealthy node")
    bad += ["memory %s" % k for k, v in total.items() if v > nodes[k].budget_bytes]
    return bad


def simulate(services, delay, C, tokens, seed, dist):
    """Event by event: C conversations, first come first served at each server."""
    r = random.Random(seed)
    draw = (lambda s: r.expovariate(1.0 / s)) if dist == "exp" else (lambda s: s)
    free, done, k = [0.0] * len(services), 0, len(services)
    ev = [(draw(delay) if dist == "exp" else delay * (i + 1) / C, i, 0) for i in range(C)]
    heapq.heapify(ev)
    warm, t0 = tokens // 10, 0.0
    while True:
        t, i, stage = heapq.heappop(ev)
        if stage == k:
            done += 1
            if done == warm:
                t0 = t
            if done == tokens:
                return (tokens - warm) / (t - t0) * 1000.0
            heapq.heappush(ev, (t + (draw(delay) if dist == "exp" else delay), i, 0))
        else:
            free[stage] = max(free[stage], t) + draw(services[stage])
            heapq.heappush(ev, (free[stage], i, stage + 1))


# ==================================================================================== predictor
class TestPredict(unittest.TestCase):
    def test_hand_computed(self):
        # one conversation: 1000 / (delay + sum)
        self.assertAlmostEqual(mva([8, 10], 7, 1), 40.0)
        # two equal servers without delay: X(n) = n / (n + 1) / s
        for n in range(1, 8):
            self.assertAlmostEqual(mva([10, 10], 0, n), 1000.0 * n / (n + 1) / 10)
        # one server: always 1/s
        self.assertAlmostEqual(mva([5], 0, 6), 200.0)
        # s = (10, 20), Z = 30, n = 2.  n=1: X=1/60, Q=(1/6, 1/3); R=(70/6, 80/3); X=2/(30+230/6)
        self.assertAlmostEqual(mva([10, 20], 30, 2), 2000.0 / (30 + 230 / 6.0))
        self.assertEqual(mva([5], 0, 0), 0.0)

    def test_interval(self):
        # one Mac limits: its step; the round limits: the round / C (knee so high that there is no corner)
        self.assertAlmostEqual(interval([8, 10], 7, 4, 1e3), 10.0, places=2)
        self.assertAlmostEqual(interval([8, 10], 7, 2, 1e3), 12.5, places=2)
        self.assertAlmostEqual(interval([8, 10], 22, 4, 20), 10 * 2 ** (1 / 20))      # both: the rounded corner
        # one conversation, one Mac: step s, then z of idling: s + z + w, with w = 9.5 g / (g + 30), g = z + w
        t = interval([10], 20, 1, 1e3, (9.5,), 30.0)
        self.assertAlmostEqual(t, 30 + 9.5 * (t - 10) / (t - 10 + 30), places=1)
        self.assertAlmostEqual(interval([10], 20, 1, 1e3, (0.0,), 30.0), 30.0, places=1)

    def test_fractional(self):
        s, z = [8, 10], 7
        self.assertEqual(throughput(s, z, 0)[0], 0.0)
        for got, want in zip(throughput(s, z, 0) + throughput(s, z, 0.25), (0.0, 40.0, 10.0, 40.0)):
            self.assertAlmostEqual(got, want, places=2)
        x = throughput(s, z, 2.5)
        self.assertAlmostEqual(x[1], x[0] / 2.5)
        rates = [throughput(s, z, c / 10, 20, (9.5, 9.5), 30.0)[0] for c in range(0, 100)]
        self.assertEqual(rates, sorted(rates))
        self.assertEqual(throughput([], 0, 4), (0.0, 0.0))

    def test_event_simulation(self):
        r = random.Random(5)
        for i in range(8):
            s = [r.uniform(2, 20) for _ in range(r.randint(1, 5))]
            z, c = r.uniform(1, 30), r.randint(1, 8)
            sim, x = simulate(s, z, c, 120_000, i, "exp"), mva(s, z, c)
            self.assertLess(abs(sim / x - 1), 0.025, (s, z, c, sim, x))
            fixed = simulate(s, z, c, 20_000, i, "fixed")       # no variation: at least as fast
            self.assertGreater(fixed, x * 0.995)
            self.assertLessEqual(fixed, 1000.0 / max(s) * 1.005)

    def test_rate_against_events(self):
        """The formula against the simulator's own chain, 5% noise, GPUs that doze: rarely too fast."""
        from optimizer.sim.chain import Noise, Wake, batch
        r, err, moved = random.Random(9), [], []
        half = Config().slow_start_half_ms
        for i in range(60):
            s = [r.uniform(3, 16) for _ in range(r.randint(1, 4))]
            z = [0] + [r.uniform(1, 12) for _ in s[1:]]
            c, doze = r.choice((1, 2, 3, 4, 8)), [r.random() < 0.8 for _ in s]
            wall, _, _ = batch([x / 1e3 for x in s], [x / 1e3 for x in z], [800] * c, noise=Noise(i, 0.05),
                               wakes=[Wake(9.5e-3, 30e-3) if d else Wake() for d in doze])
            rate = 800 * c / wall
            # the chain that serves: the size of the slow start as learn.py finds it, at the gaps this chain has
            gaps = [max(0.1, c * (1000.0 / rate - x)) for x in s]
            seen = [9.5 * (1 - math.exp(-g / 30.0)) * (1 + half / g) if d else 0 for g, d in zip(gaps, doze)]
            err.append(throughput(s, sum(z), c, 20.0, seen, half)[0] / rate - 1)
            # any other chain: a size learned elsewhere, at long gaps; the shape is only guessed
            moved.append(throughput(s, sum(z), c, 20.0, [9.5 if d else 0 for d in doze], half)[0] / rate - 1)
        err.sort()
        moved.sort()
        self.assertLess(abs(err[30]), 0.03)
        self.assertGreater(err[3], -0.15)
        self.assertLess(err[-4], 0.03)
        self.assertGreater(moved[3], -0.15)
        self.assertLess(moved[-4], 0.05)        # the slow start has another shape here than in the simulator, on purpose
        print("\n  rate against events: 4th highest error %+.1f%%, with a slow start learned elsewhere %+.1f%%" % (100 * err[-4], 100 * moved[-4]))

    def test_chain(self):
        s = two(slow=1.5)
        c = Config(default_slow_start_ms=0.0)
        perf = Predictor(c, s).perf(s.slices)
        self.assertAlmostEqual(perf.rate, 1000 / interval([0.397 * 20, 0.487 * 1.5 * 20], 7.3, 4, 20))
        self.assertAlmostEqual(perf.busy["mac"], perf.rate * 0.487 * 1.5 * 20 / 1000)
        # two slices on one Mac share its server but cost two round trips and twice the overhead
        t = snap([node("a", 1.0, local=True), node("b", 1.0)], [P("b", 0, 10), P("a", 10, 30), P("b", 30, 40)])
        self.assertAlmostEqual(Predictor(c, t).perf(t.slices).rate, 1000 / interval([20, 20], 14.6, 4, 20))
        t2 = replace(t, nodes=tuple(replace(n, slowdown=Measure(None), owner_gpu=M(0.5)) for n in t.nodes))
        self.assertAlmostEqual(Predictor(c, t2).perf(t.slices).rate, 1000 / interval([40, 40], 14.6, 4, 20))

    def test_step_delay(self):
        s = two()
        self.assertAlmostEqual(Predictor(Config(step_delay_ms=30.0, default_slow_start_ms=0.0), s).perf(s.slices).rate,
                               1000 / interval([7.94, 9.74], 37.3, 4, 20))

    def test_defaults(self):
        c = Config()
        n = NodeState("x", budget_bytes=GB)
        p = Predictor(c, snap([n, NodeState("l", local=True)], []))
        self.assertAlmostEqual(p.cost["x"], c.default_ms_per_layer * c.default_slowdown)
        self.assertEqual((p.rtt["x"], p.rtt["l"]), (c.default_rtt_ms, 0.0))
        self.assertEqual((p.leave["x"], p.leave["l"]), (c.default_leave_per_h, c.default_leave_local_per_h))
        cost = lambda **k: Predictor(c, snap([node("x", **k)], [])).cost["x"]      # noqa: E731
        self.assertAlmostEqual(cost(slowdown=M(3.0, age=c.slowdown_stale_s)), 1.2)
        self.assertAlmostEqual(cost(slowdown=M(3.0, age=c.slowdown_stale_s + 1)), 0.48)
        self.assertAlmostEqual(cost(slowdown=M(3.0, n=3)), 1.2)
        self.assertAlmostEqual(cost(slowdown=M(3.0, n=2)), 0.48)
        self.assertAlmostEqual(cost(slowdown=M(3.0, n=0)), 1.2)           # no count given
        self.assertAlmostEqual(cost(ms_per_layer=M(0.4, n=1)), 0.4)       # one benchmark is a measurement
        self.assertAlmostEqual(cost(slowdown=Measure(None), owner_gpu=M(0.5)), 0.8)
        self.assertAlmostEqual(cost(slowdown=Measure(None), owner_gpu=M(0.5, age=121)), 0.48)
        self.assertAlmostEqual(cost(ms_per_layer=M(0.0)), 1.0)
        self.assertAlmostEqual(cost(slowdown=M(0.0)), 0.4 * 1.2)

    def test_memory(self):
        c, m = Config(), model()
        p = Predictor(c, two(ctx=0.0))
        self.assertEqual(p.need(0, 20), math.ceil(20 * 550_000_000 * 1.05))     # as plan.need_bytes
        w = 20 * 550_000_000
        def need(ctx, C=4.0): return Predictor(c, two(ctx=ctx, C=C)).need(0, 20)
        room = 0.04 * w - 4 * 15 * m.recurrent_state_bytes
        edge = room / (4 * 5 * m.kv_bytes_per_token)            # context at which the state fills the 5%
        self.assertEqual(need(edge * 0.99), math.ceil(w * 1.05))
        self.assertGreater(need(edge * 1.01), math.ceil(w * 1.05))
        self.assertEqual(need(5000, 1), need(5000, 4))          # memory_conversations is the least
        self.assertGreater(need(5000, 4.1), need(5000, 4))

    def test_pause_cost(self):
        c = Config()
        nodes = [node("a", local=True, leave_rate_per_h=M(1.0)), node("b", leave_rate_per_h=M(2.0)), node("c")]
        base = [P("a", 0, 20), P("b", 20, 40)]
        def share(sl): return Predictor(c, snap(nodes, sl)).pause_share(sl)
        self.assertAlmostEqual(share(base), 3 * 35 / 3600)
        self.assertAlmostEqual(share(base + [S("c", 20, 40)]), (35 + 2 * 4) / 3600)
        self.assertAlmostEqual(share(base + [S("c", 10, 40)]), 3 * 35 / 3600)       # not the same slice
        self.assertAlmostEqual(share(base + [S("c", 21, 40)]), 3 * 35 / 3600)       # does not cover it
        self.assertAlmostEqual(share(base + [S("b", 20, 40)]), 3 * 35 / 3600)       # on the same Mac
        nodes[2] = node("c", health="gone")
        self.assertAlmostEqual(share(base + [S("c", 20, 40)]), 3 * 35 / 3600)
        nodes[1] = node("b", leave_rate_per_h=M(1e9))
        self.assertEqual(share(base), 1.0)

    def test_recording(self):
        """Not proof (see DESIGN section 5): within 5% of the measured stretches, same order."""
        with open(BENCH) as f:
            rows = json.load(f)["rows"]
        for lo, hi in ((10, 220), (230, 345), (400, 500)):
            part = rows[lo:hi]
            s = [statistics.median(r["timing"][j]["engine_ms"] for r in part) for j in (0, 1)]
            real = sum(r["tokens"] for r in part) / sum(r["wall_s"] for r in part)
            self.assertLess(abs(mva(s, 7.294, 4) / real - 1), 0.05)


# ==================================================================================== engine
class TestRules(unittest.TestCase):
    def test_training_moves_layers_once(self):
        acts = run(Optimizer(), two(slow=1.44), 60)
        t, d = acts[0]
        self.assertEqual((t, d.action.kind), (Config().hold_s, "shift"))
        self.assertGreater(d.action.slices[0].b, 20)
        self.assertNotIn("slower", d.reason)
        s = replace(two(slow=1.44), slices=d.action.slices)
        self.assertEqual(run(Optimizer(), s, 3600), [])

    def test_shift_is_the_best_cut(self):
        s = two(slow=1.44)
        c = Config(max_shift=19, tie=0.0)
        d = first(s, c)
        p = Predictor(c, s)
        def score(cut):
            after = (P("mbp", 0, cut), P("mac", cut, 40))
            k = (min(20, cut), max(20, cut))
            pause = p.handoff_s(*k)
            price = p.perf(s.slices).rate * (pause * max(1.0, pause / 2.0) + 0.1 * p.load_s(*k))
            return (p.goal(after) - p.goal(s.slices)) * 900 - price
        near = first(s, Config(max_shift=19, tie=0.5))          # "as good": the smallest that passes
        self.assertLess(near.action.moved_layers, d.action.moved_layers)
        fits = [k for k in range(1, 40) if k != 20 and max(k, 40 - k) * 0.55 * 1.05 * 1.01 <= 14]
        self.assertEqual(d.action.slices[0].b, max(fits, key=score))
        self.assertAlmostEqual(d.chosen.score, max(map(score, fits)), places=3)

    def test_max_shift(self):
        for k in (3, 8):
            c, s = Config(max_shift=k), two(gb=30)
            cuts = sorted(a[0].slices[0].b for a in Optimizer(c)._shifts(Predictor(c, s)))
            self.assertEqual(cuts, [x for x in range(20 - k, 21 + k) if x != 20])

    def test_changing(self):
        s = two(slow=2.0)
        self.assertTrue(run(Optimizer(), s, 60))
        self.assertEqual(run(Optimizer(), replace(s, change=Change("shift")), 600), [])
        self.assertIn("change_in_flight", Optimizer().decide(replace(s, change=Change("shift"))).rejected)

    def test_recovery(self):
        def st(health, **k):
            return snap([node("mbp", local=True, gb=40), node("mac", health=health, **k)],
                        [P("mbp", 0, 20), P("mac", 20, 40)])
        for h in ("suspect", "probably gone"):
            self.assertEqual(run(Optimizer(), st(h), 600), [])
        for s in (st("gone"), st("healthy", connected=False), st("healthy", guard_stage=3)):
            t, d = run(Optimizer(), s, 60)[0]
            self.assertEqual((t, d.action.kind, d.action.slices), (0.0, "rebuild", (P("mbp", 0, 40),)))

    def test_refused(self):
        """Nothing changes after an order: the next best at once (repairs), the same only after 120, 240, ... s."""
        s = snap([node("mbp", local=True, gb=40), node("mac", health="gone")], [P("mbp", 0, 20), P("mac", 20, 40)])
        self.assertEqual([t for t, _ in run(Optimizer(), s, 1000, result="refused")], [0.0, 125.0, 370.0, 855.0])
        s = replace(s, nodes=s.nodes + (node("air", gb=40),))
        acts = run(Optimizer(), s, 100, result="refused")
        seen = [d.action.slices for _, d in acts]
        self.assertGreater(len(seen), 1)
        self.assertEqual(len(seen), len(set(seen)))
        # carried out: forgotten
        o = Optimizer()
        o.decide(replace(s, t=0.0))
        o.decide(replace(s, t=5.0, change=Change("shift")))
        self.assertEqual(o.refused, {})

    def test_leaving(self):
        def st(stage, gb, *more):
            return snap([node("a", local=True, gb=gb), node("b", guard_stage=stage), node("c")],
                        [P("a", 0, 20), P("b", 20, 40)] + list(more))
        self.assertNotEqual(Optimizer().decide(st(1, 14)).reason[-9:], "to stop.")
        d = Optimizer().decide(st(2, 14))
        self.assertIn("about to stop", d.reason)
        self.assertNotIn("b", {x.node for x in d.action.slices if x.role == "primary"} if d.action.kind != "warm_spare" else ())
        d = Optimizer().decide(st(2, 14, S("c", 20, 40)))
        self.assertEqual(d.action.slices[1].node, "c")

    def test_recovery_uses_spare(self):
        s = snap([node("a", local=True), node("b", health="gone"), node("c")],
                 [P("a", 0, 20), P("b", 20, 40), S("c", 20, 40)])
        d = first(s)
        self.assertEqual((d.action.kind, d.action.slices), ("use_spare", (P("a", 0, 20), P("c", 20, 40))))

    def test_start(self):
        d = Optimizer().decide(replace(two(), slices=()))
        self.assertEqual(d.action.kind, "rebuild")
        self.assertEqual(violations(two(), d.action.slices, Config()), [])
        d = Optimizer().decide(replace(two(C=0.0), slices=()))
        self.assertEqual(d.action.kind, "rebuild")

    def test_gap_in_layers_is_repaired(self):
        s = replace(two(), slices=(P("mbp", 0, 20), P("mac", 21, 40)))
        self.assertEqual(Optimizer().decide(s).action.kind, "rebuild")

    def test_route_level(self):
        nodes = [node("a", local=True, route_level=2, gb=26), node("b", route_level=1, gb=26)]
        s = snap(nodes, [P("a", 0, 20), P("b", 20, 40)], route=1)
        self.assertIsNone(first(s, Config(min_gain=9)))
        d = Optimizer().decide(replace(s, demands=(Demand(4, 500, 2),)))        # at once, no hold
        self.assertEqual(d.action.slices, (P("a", 0, 40),))
        self.assertEqual(d.rejected, {})
        d = Optimizer().decide(replace(s, demands=(Demand(4, 500, 3),)))
        self.assertEqual(d.action.kind, "none")
        self.assertIn("no allowed arrangement", d.reason)
        self.assertEqual(d.rejected, {"route_level": 2})

    def test_guard_stage(self):
        # b is busy, a third Mac would help
        def st(stage): return snap([node("a", local=True), node("b", 0.4, 3.0), node("c", 0.2, guard_stage=stage)],
                                   [P("a", 0, 20), P("b", 20, 40)])
        self.assertIn("c", {x.node for x in first(st(0)).action.slices})
        d = first(st(1))
        self.assertNotIn("c", {x.node for x in d.action.slices})
        # a Mac at stage 1 may give layers, never receive
        s = snap([node("a", local=True), node("b", 0.4, 1.5, guard_stage=1)], [P("a", 0, 20), P("b", 20, 40)])
        self.assertGreater(first(s).action.slices[0].b, 20)
        s = snap([node("a", 0.4, 2.0, local=True), node("b", 0.4, guard_stage=1)], [P("a", 0, 20), P("b", 20, 40)])
        d = first(s)
        self.assertTrue(d is None or d.action.slices[0].b >= 20)

    def test_suspect_gets_nothing(self):
        def st(h): return snap([node("a", 0.4, 2.0, local=True), node("b", health=h)], [P("a", 0, 20), P("b", 20, 40)])
        self.assertIsNotNone(first(st("healthy")))
        self.assertIsNone(first(st("suspect")))

    def test_files(self):
        def st(ranges): return snap([node("a", local=True, have_ranges=ranges), node("b", 0.4, 2.0)],
                                    [P("a", 0, 20), P("b", 20, 40)])
        self.assertEqual(first(st(((0, 22),))).action.slices[0].b, 22)
        self.assertIsNone(first(st(((0, 20),))))
        self.assertIsNone(first(st(((0, 20), (20, 40)))))       # two ranges are not one
        d = Optimizer().decide(replace(st(((5, 20),)), slices=()))
        self.assertEqual(d.action.kind, "download")
        self.assertEqual(violations(replace(st(EVERYTHING), slices=()), d.action.slices, Config()), [])

    def test_files_decide_the_order(self):
        s = snap([node("a", local=True, have_ranges=((18, 40),)), node("b", have_ranges=((0, 22),))], [])
        d = Optimizer().decide(s)
        self.assertEqual([x.node for x in d.action.slices], ["b", "a"])
        # b could reach 25, but c has nothing that starts there
        s = snap([node("b", gb=30, have_ranges=((0, 25),)), node("c", gb=30, have_ranges=((20, 40),))], [])
        s = replace(s, nodes=(s.nodes[0], replace(s.nodes[1], have_ranges=((20, 40), (30, 40)))))
        self.assertEqual(Optimizer().decide(s).action.kind, "rebuild")

    def test_memory_headroom(self):
        # two more layers on "a": 22 layers x 1.05, and 1% to spare
        need = Predictor(Config(), two()).need(0, 22)
        for budget, ok in ((math.ceil(need * 1.01) + 1, True), (int(need * 1.01) - 1, False)):
            s = snap([node("a", local=True, budget_bytes=budget), node("b", 0.4, 3.0)], [P("a", 0, 20), P("b", 20, 40)])
            d = first(s, Config(min_gain=0.0))
            self.assertEqual(d is not None and d.action.slices[0].b == 22, ok)

    def test_budget_shrinks(self):
        held = Predictor(Config(), two()).need(20, 40)
        def st(b): return snap([node("a", local=True, gb=30), node("b", budget_bytes=b)], [P("a", 0, 20), P("b", 20, 40)])
        off = Config(min_gain=9.0)                              # no gain is large enough: only a repair acts
        self.assertEqual(run(Optimizer(off), st(held), 300), [])
        t, d = run(Optimizer(off), st(held - 1), 300)[0]
        self.assertEqual(t, Config().hold_s)
        used = Predictor(off, st(held)).in_use(st(held).slices)["b"]     # really over: at once
        self.assertEqual(run(Optimizer(off), st(int(used) - 1), 300)[0][0], 0.0)
        self.assertEqual(Optimizer(off).decide(st(math.ceil(used))).action.kind, "none")
        self.assertEqual(violations(st(held - 1), d.action.slices, off), [])
        # a budget that only flickers below is left alone
        o = Optimizer(off)
        for i in range(100):
            self.assertEqual(o.decide(replace(st(held - (i % 3 == 0)), t=5.0 * i)).action.kind, "none")

    def test_slots(self):
        nodes = [node("a", local=True, gb=60, leave_rate_per_h=M(9)), node("b", leave_rate_per_h=M(9)),
                 node("c", leave_rate_per_h=M(9))]
        s = snap(nodes, [P("a", 0, 14), P("b", 14, 27), P("c", 27, 40), S("a", 14, 27)])
        def third(c):
            o = Optimizer(c)
            return [a for a in o._candidates(Predictor(c, s)) if sum(x.node == "a" for x in a[0].slices) > 2]
        self.assertFalse(third(Config(max_slices_per_node=2)))
        self.assertTrue(third(Config(max_slices_per_node=3)))


class TestSpares(unittest.TestCase):
    def st(self, leave=2.0, gb=14, slices=(), C=4.0):
        return snap([node("a", local=True), node("b", leave_rate_per_h=M(leave)), node("c", 0.8, gb=gb)],
                    [P("a", 0, 20), P("b", 20, 40)] + list(slices), C=C)

    def test_warm(self):
        d = first(self.st())
        self.assertEqual((d.action.kind, d.action.slices[-1]), ("warm_spare", S("c", 20, 40)))
        self.assertIsNone(first(self.st(leave=0.0)))
        self.assertIsNone(first(self.st(gb=11)))

    def test_min_gain_spare(self):
        s = self.st()
        base = first(s, Config(min_gain_spare=0.0)).chosen
        f = base.score / (base.rate_before * 900)
        self.assertIsNotNone(first(s, Config(min_gain_spare=f * 0.999)))
        self.assertIsNone(first(s, Config(min_gain_spare=f * 1.001)))

    def test_useless_spare_is_dropped(self):
        d = first(self.st(leave=0.0, slices=[S("c", 5, 15)]))
        self.assertEqual((d.action.kind, len(d.action.slices)), ("drop_spare", 2))
        self.assertIsNone(first(self.st(slices=[S("c", 20, 40)])))

    def test_drop_when_memory_shrinks(self):
        d = first(self.st(gb=3, slices=[S("c", 20, 40)]))
        self.assertEqual((d.action.kind, len(d.action.slices)), ("drop_spare", 2))

    def test_shift_gives_up_the_spare_that_no_longer_fits(self):
        s = snap([node("a", local=True), node("b", 0.4, 1.6), node("c", 2.0, gb=14)],
                 [P("a", 0, 20), P("b", 20, 40), S("c", 20, 40)])
        d = first(s)
        self.assertEqual(d.action.kind, "shift")
        self.assertEqual(len(d.action.slices), 2)

    def test_use_a_faster_spare(self):
        # no room to shift: every Mac holds exactly one slice
        gb = 20 * 0.55 * 1.05 * 1.001
        s = snap([node("a", 0.4, local=True, gb=gb), node("b", 0.4, 3.0, gb=gb), node("c", 0.4, gb=gb)],
                 [P("a", 0, 20), P("b", 20, 40), S("c", 20, 40)])
        d = first(s)
        self.assertEqual((d.action.kind, d.action.slices[:2]), ("use_spare", (P("a", 0, 20), P("c", 20, 40))))

    def test_spare_hosts(self):
        s = self.st()
        s = replace(s, nodes=s.nodes + (node("d", 0.8), node("e", 0.8)))
        def hosts(k):
            c = Config(spare_hosts=k)
            return {a[0].slices[-1].node for a in Optimizer(c)._warm(Predictor(c, s))}
        self.assertEqual((hosts(1), hosts(2)), ({"c"}, {"c", "d"}))


class TestHysteresis(unittest.TestCase):
    def test_min_gain(self):
        s = two(slow=1.44)
        best = first(s, Config(min_gain=0.0)).chosen
        f = best.score / (best.rate_before * 900)
        self.assertIsNotNone(first(s, Config(min_gain=f * 0.999)))
        self.assertIsNone(first(s, Config(min_gain=f * 1.001)))

    def test_hold(self):
        s = two(slow=1.44)
        hold = Config().hold_s
        self.assertEqual(run(Optimizer(), s, hold - 0.1, step=(hold - 0.1) / 10), [])
        self.assertEqual(run(Optimizer(), s, hold, step=hold / 10)[0][0], hold)

    def test_hold_starts_again(self):
        o = Optimizer()
        for i in range(200):                    # quiet for one decision in five: never 25 s in a row
            self.assertEqual(o.decide(two(slow=1.0 if i % 5 == 0 else 1.44, t=5.0 * i, cut=22)).action.kind, "none")

    def test_hold_grows_with_lapses(self):
        def first_after(lapse, idle=0.0, **k):
            """A gain of `lapse` s vanishes, then (idle s later) it comes to stay.  -> s until acted on"""
            o, t = Optimizer(Config(**k)), 0.0
            while t < lapse:
                o.decide(two(slow=1.44, t=t, cut=22))
                t += 1.0
            end = t + 10 + idle
            while t < end:
                o.decide(two(t=t, cut=22))
                t += 5.0
            began = t
            while o.decide(two(slow=1.44, t=t, cut=22)).action.kind == "none":
                t += 1.0
            return t - began
        self.assertEqual(first_after(20), 25)               # 1.25 x 20
        self.assertEqual(first_after(28), 35)
        self.assertEqual(first_after(28, lapse_factor=1.5), 42)
        self.assertEqual(first_after(28, hold_max_s=32.0), 32)
        self.assertEqual(first_after(28, idle=3540), 35)
        self.assertEqual(first_after(28, idle=3600), 25)    # forgotten

    def test_short_lived_gains(self):
        """Moves that paid only for a short time: the next is judged by that, a lasting gain is not."""
        def life(paid, began=None, **k):
            o = Optimizer(Config(**k))
            o.last_t, o.paid = 1000.0, [(900.0, x) for x in paid]
            if began is not None:
                o.since["move"] = 1000.0 - began
            return o._life()
        self.assertEqual(life([60.0]), 900.0)               # paid_min
        self.assertEqual(life([60.0], paid_min=1), 15.0)
        self.assertEqual(life([60.0, 60.0]), 15.0)
        self.assertEqual(life([300.0, 60.0, 280.0]), 235.0)
        self.assertEqual(life([60.0, 60.0], began=131.0), 15.0)       # 1.25 x (60 + 45) = 131.25
        self.assertEqual(life([60.0, 60.0], began=132.0), 900.0)

    def test_fine_correction_waits(self):
        # one layer is all that memory allows
        gb = 21 * 0.55 * 1.05 * 1.012
        s = snap([node("a", 0.3, local=True, gb=gb), node("b", 0.6, gb=14)], [P("a", 0, 20), P("b", 20, 40)])
        c = Config(min_gain=0.01)
        self.assertEqual(run(Optimizer(c), s, 400)[0][0], 300.0)
        self.assertEqual(run(Optimizer(Config(min_gain=0.01, fine_layers=0)), s, 400)[0][0], Config().hold_s)

    def test_wild_measurement_does_not_choose(self):
        def cut(wild, **k):
            o = Optimizer(Config(**k))
            for i in range(7):
                d = o.decide(two(slow=wild if i in (5, 6) else 1.44, t=5.0 * i, gb=30))
            return d.action.slices[0].b
        self.assertEqual(cut(3.0), cut(1.44))
        self.assertGreater(cut(3.0, pictures=3), cut(1.44))

    def test_hold_gap(self):
        for gap, kind in ((30.0, "shift"), (30.1, "none")):
            o = Optimizer()
            o.decide(two(slow=1.44))
            self.assertEqual(o.decide(two(slow=1.44, t=gap)).action.kind, kind)

    def test_cooldown(self):
        for wait, kind in ((119.0, "none"), (120.0, "shift")):
            o = Optimizer()
            o.decide(two(t=0.0))
            o.decide(two(t=10.0, cut=21))       # somebody else changed it at 10
            t = 10.0
            while t + 20 < 10.0 + wait:
                t += 20
                self.assertEqual(o.decide(two(slow=1.44, cut=21, t=t)).action.kind, "none")
            self.assertEqual(o.decide(two(slow=1.44, cut=21, t=10.0 + wait)).action.kind, kind)

    def test_clock_set_back(self):
        o = Optimizer()
        o.decide(two(slow=1.44, t=100.0))
        self.assertEqual(o.decide(two(slow=1.44, t=50.0)).action.kind, "none")
        self.assertEqual(o.decide(two(slow=1.44, t=74.0)).action.kind, "none")
        self.assertEqual(o.decide(two(slow=1.44, t=75.0)).action.kind, "shift")

    def test_ties_go_to_nothing(self):
        # free to move, equal by symmetry, no threshold at all: still nothing
        c = Config(min_gain=0.0, min_gain_spare=0.0, hold_s=0.0, cooldown_s=0.0, switch_s=0.0, load_interference=0.0,
                   load_bytes_per_s=1e30, state_bytes_per_s=1e30, replay_tokens_per_s=1e30, spare_hold_per_gb=0.0, default_slow_start_ms=0.0)
        s = snap([node("a", 0.5, local=True), node("b", 0.5, rtt_ms=M(0.0)), node("c", 0.5, rtt_ms=M(0.0))],
                 [P("a", 0, 14), P("b", 14, 27), P("c", 27, 40)])
        d = Optimizer(c).decide(s)
        self.assertEqual(d.action.kind, "none")
        self.assertEqual(d.alternatives[0].score, 0.0)

    def test_noise_only(self):
        """8 hours of 4% noise on both speeds, a decision every 5 s: no action."""
        r, o = random.Random(3), Optimizer()
        for i in range(8 * 720):
            s = snap([node("mbp", 0.397, r.gauss(1, 0.04), local=True), node("mac", 0.487, r.gauss(1, 0.04))],
                     [P("mbp", 0, 22), P("mac", 22, 40)], t=5.0 * i, C=r.uniform(2.5, 4))
            self.assertEqual(o.decide(s).action.kind, "none")

    def test_one_move_per_change(self):
        """Training starts, stops: carried out after 10 s, one move each way at the most."""
        o, cut, moves, pending = Optimizer(Config(default_slow_start_ms=0.0)), 22, [], None
        for i in range(720):
            t = 5.0 * i
            if pending and t >= pending[0]:
                cut, pending = pending[1], None
            d = o.decide(two(slow=1.44 if 600 <= t < 1800 else 1.0, cut=cut, t=t, changing=pending is not None))
            if d.action.kind != "none":
                moves.append(t)
                pending = (t + 10, d.action.slices[0].b)
        self.assertLessEqual(len(moves), 2)
        self.assertTrue(600 < moves[0] <= 660, moves)


class TestDecision(unittest.TestCase):
    def test_record(self):
        for s in (two(), two(slow=1.44), two(C=0.0), replace(two(), slices=()), two(changing=True),
                  snap([], []), snap([node("a", gb=1)], [])):
            d = Optimizer().decide(s)
            self.assertTrue(d.reason.endswith(".") and "\n" not in d.reason)
            self.assertEqual(d.chosen.action, d.action)
            self.assertEqual([a.score for a in d.alternatives], sorted((a.score for a in d.alternatives), reverse=True))
            if d.action.kind == "none":
                self.assertEqual((d.chosen.score, d.action.slices), (0.0, s.slices))
        for k in (1, 3):
            self.assertEqual(len(Optimizer(Config(alternatives=k)).decide(two()).alternatives), k)

    def test_config(self):
        self.assertRaises(TypeError, Config, min_gian=1)
        src = "".join(source(f) for f in ("engine.py", "predict.py", "learn.py"))
        for name, value, unit, basis, reason in SPEC:
            self.assertTrue(re.search(r"\b%s\b" % name, src), name + " is never used")
            self.assertTrue(unit and reason)
            self.assertIn(basis, ("measured", "derived", "code", "policy", "guess"))

    def test_pure(self):
        for f in ("config.py", "predict.py", "engine.py", "learn.py"):
            src = source(f)
            self.assertIsNone(re.search(r"^\s*(import|from)\s+(os|sys|time|random|socket|datetime|io)\b|\bopen\(|\bprint\(",
                                        src, re.M), f)


# ==================================================================================== properties
def random_snapshot(r):
    L = r.choice((6, 12, 24, 40, 60))
    m = ModelState("m", L, tuple(int(r.uniform(0.3, 0.8) * 22e9 / L) for _ in range(L)),
                   tuple(r.random() < 0.7 for _ in range(L)), 2_146_667, 20_480, r.choice((0, 300_000_000)), 4096,
                   r.choice((0, 300_000_000)))
    total, n = sum(m.layer_bytes), r.randint(1, 10)
    maybe = lambda v: M(v, source=r.choice((COORDINATOR, SELF))) if r.random() < 0.8 else Measure(None)       # noqa: E731
    nodes = []
    for i in range(n):
        have = EVERYTHING if r.random() > 0.05 else None
        if r.random() < 0.25:
            have = tuple(sorted(tuple(sorted(r.sample(range(L + 1), 2))) for _ in range(r.randint(1, 2))))
        nodes.append(NodeState(*(
            "n%d" % i, i == 0, r.random() > 0.05, int(total * r.choice((0.0, 0.2, 0.4, 0.7, 1.2, 2.5)) * r.uniform(0.8, 1.2)),
            r.choice((0,) * 8 + (1, 2, 3)), maybe(r.uniform(0.2, 1.5)), maybe(r.uniform(0.9, 3)), maybe(r.uniform(0, 20)),
            maybe(r.random()), maybe(r.uniform(0, 4)), r.choice(("healthy",) * 12 + ("suspect", "probably gone", "gone", "?")),
            r.choice((1, 1, 1, 0, 2)), have),
            pace_share=maybe(r.choice((0.15, 0.5, 1.0))) if r.random() < 0.2 else Measure(None), take_work=r.random() > 0.05,
            step_hot_ms=Measure(r.uniform(1, 40)) if r.random() < 0.5 else Measure(None), slow_start_ms=maybe(r.uniform(0, 12))))
    k = r.randint(0, min(n, 5, L))
    cuts = [0] + sorted(r.sample(range(1, L), k - 1)) + [L] if k else []
    slices = [P("n%d" % i, a, b) for i, a, b in zip(r.sample(range(n), k), cuts, cuts[1:])]
    if slices and r.random() < 0.1:
        slices.pop(r.randrange(len(slices)))            # a Mac that gave its slice up leaves a hole
    for s in list(slices):
        if r.random() < 0.2:
            slices.append(S("n%d" % r.randrange(n), s.a, s.b if r.random() < 0.7 else min(L, s.b + 1)))     # or a stale one
    return Snapshot(0.0, (m,), tuple(nodes), tuple(slices),
                    (Demand(r.choice((0, 0.3, 1, 2.5, 4, 9)), r.choice((0, 500, 8000)), r.choice((0, 0, 1))),),
                    Change("shift") if r.random() < 0.03 else None, ("n0",) if r.random() < 0.03 else (), r.randint(0, 9))


class TestProperties(unittest.TestCase):
    def test_hard_rules(self):
        cfg = Config(min_gain=0.0, min_gain_spare=0.0, hold_s=0.0, fine_hold_s=0.0)      # as eager as possible
        kinds, seen = {}, 0
        for seed in range(8000):
            s = random_snapshot(random.Random(seed))
            d = Optimizer(cfg).decide(s)
            kinds[d.action.kind] = kinds.get(d.action.kind, 0) + 1
            for x in ([d.action] if d.action.kind not in ("none", "download") else []) + [a.action for a in d.alternatives]:
                seen += 1
                self.assertEqual(violations(s, x.slices, cfg), [], (seed, x))
                self.assertEqual(rules.violations(s, replace(d, action=x)), [], (seed, x))      # the simulator's judge
            if s.change or any((n.health not in ("healthy", "gone") or n.id in s.recovering) and any(x.node == n.id and x.role == "primary" for x in s.slices)
                                 for n in s.nodes):
                self.assertEqual(d.action.kind, "none", seed)
        for k in ("none", "shift", "warm_spare", "drop_spare", "use_spare", "rebuild"):
            self.assertGreater(kinds.get(k, 0), 5, (kinds, seen))

    def test_deterministic(self):
        def sequence():
            o, out = Optimizer(), []
            for i in range(60):
                s = random_snapshot(random.Random(i // 12))
                out.append(repr(o.decide(replace(s, t=5.0 * i))))
            return out
        self.assertEqual(sequence(), sequence())
        for seed in range(200):                 # the order in which Macs are listed does not matter
            s = random_snapshot(random.Random(seed))
            a, b = (Optimizer(Config(hold_s=0.0)).decide(x)
                    for x in (s, replace(s, nodes=s.nodes[::-1])))
            self.assertEqual((a.action, a.reason), (b.action, b.reason), seed)

    def test_rebuild_against_exhaustive_search(self):
        """Small fleets, all orders and all cuts: how far is the start arrangement from the best?"""
        cfg, worst = Config(), 1.0
        for seed in range(60):
            r = random.Random(seed)
            nodes = [node("n%d" % i, r.uniform(0.5, 4), 1.0, r.uniform(4, 16), local=i == 0, rtt_ms=M(r.uniform(1, 9)))
                     for i in range(3)]
            s = snap(nodes, [], m=model(10, 1_000_000_000), C=float(r.choice((1, 4))))
            p, best = Predictor(cfg, s), 0.0
            for k in (1, 2, 3):
                for order in itertools.permutations(nodes, k):
                    for c in itertools.combinations(range(1, 10), k - 1):
                        cuts = (0,) + c + (10,)
                        sl = [P(n.id, a, b) for n, a, b in zip(order, cuts, cuts[1:])]
                        if all(p.need(x.a, x.b) * 1.03 <= n.budget_bytes for x, n in zip(sl, order)):
                            best = max(best, p.perf(sl).rate)
            d = Optimizer().decide(s)
            self.assertEqual(d.action.kind == "none", best == 0.0, seed)
            if best:
                worst = min(worst, d.chosen.rate_after / best)
        self.assertGreater(worst, 0.97)

    def test_pool_and_refine(self):
        # more Macs than the pool, none large: the growing chains still find one
        nodes = [node("n%02d" % i, gb=2.4) for i in range(30)]
        self.assertEqual(Optimizer().decide(snap(nodes, [])).action.kind, "rebuild")
        # refine_top: with one conversation the fast Mac should hold all it can
        s = snap([node("a", 1.0, local=True), node("b", 0.5, gb=20)], [], C=1.0)
        rate = lambda k: Optimizer(Config(refine_top=k)).decide(s).chosen.rate_after       # noqa: E731
        self.assertGreater(rate(1), rate(0))
        # the pool bounds the chain when there is no need to grow
        s = snap([node("n%d" % i, gb=9) for i in range(3)], [])
        self.assertEqual(Optimizer(Config(rebuild_pool=3)).decide(s).action.kind, "rebuild")

    def test_search_time(self):
        def fleet(n, L, k, C, gb):
            r = random.Random(1)
            nodes = [node("n%02d" % i, r.uniform(0.3, 0.8), r.uniform(1, 1.5), r.uniform(0.6, 1) * gb, local=i == 0,
                          leave_rate_per_h=M(r.random())) for i in range(n)]
            c = [L * i // k for i in range(k + 1)]
            return snap(nodes, [P("n%02d" % i, c[i], c[i + 1]) for i in range(k)], C=C, m=model(L, 22 * GB // L))
        print()
        for n, L, k, C, gb, limit in ((10, 60, 3, 4, 20, 50), (10, 60, 10, 4, 20, 50), (10, 60, 10, 64, 20, 50),
                                      (100, 60, 3, 4, 20, None), (100, 60, 30, 4, 20, None), (100, 60, 60, 4, 20, None)):
            s, ts = fleet(n, L, k, C, gb), []
            for _ in range(7):
                o, t = Optimizer(), time.process_time()     # CPU time: other programs do not count
                o.decide(s)
                ts.append(1000 * (time.process_time() - t))
            print("  search: %3d Macs, %d layers, %2d slices, %2d conversations: median %.1f ms, worst %.1f ms"
                  % (n, L, k, C, statistics.median(ts), max(ts)))
            if limit:
                self.assertLess(statistics.median(ts), limit)


# ==================================================================================== learning
class Feed:
    """Samples every second with 5% noise and 3% wild outliers."""

    def __init__(self, cfg=None, seed=1, fixed=0.0):
        self.l, self.r, self.t, self.fixed = Learner(cfg or Config()), random.Random(seed), 0.0, fixed

    def go(self, seconds, ms, layers=20, active=4, every=1.0):
        end = self.t + seconds
        while self.t < end:
            self.t += every
            v = (self.fixed + ms * layers) * self.r.gauss(1, 0.05) * (self.r.choice((0.2, 8)) if self.r.random() < 0.03 else 1)
            self.l.add("x", self.t, v, layers, active)
        return self.now()

    def now(self):
        a, b = self.l.measures("x", self.t)
        return a.value, b.value


class TestLearn(unittest.TestCase):
    def near(self, got, want, tol=0.06):
        for g, w in zip(got, want):
            self.assertLess(abs(g / w - 1), tol, (got, want))

    def test_unknown(self):
        l = Learner(Config())
        self.assertEqual([m.value for m in l.measures("x", 0.0)], [None, None])
        l.add("x", 1, 8, 20); l.add("x", 2, 8, 20)
        self.assertIsNone(l.measures("x", 2)[1].value)
        l.add("x", 3, 8, 20)
        self.assertAlmostEqual(l.measures("x", 3)[0].value, 0.4)
        self.assertAlmostEqual(l.measures("x", 3)[1].value, 1.0)
        self.assertEqual(l.measures("x", 53)[1].age_s, 50)
        for bad in ((4, None, 20), (4, 0, 20), (4, 8, 0)):
            l.add("x", *bad)
        l.add("x", 4, 8, 20, 0)
        self.assertEqual(l.measures("x", 3)[0].n, 3)

    def test_slow_chip_is_not_busy(self):
        self.near(Feed().go(3600, 1.5), (1.5, 1.0))

    def test_long_slowdown(self):
        f = Feed()
        self.near(f.go(900, 0.5), (0.5, 1.0))
        self.near(f.go(3 * 86400, 0.75, every=5.0), (0.5, 1.5))
        self.near(f.go(120, 0.5), (0.5, 1.0))

    def test_creeping_slowdown(self):
        f = Feed()
        f.go(900, 0.5)
        for i in range(48):                     # 1% more every hour, inside the 10% band at first
            f.go(3600, 0.5 * (1 + 0.01 * i), every=5.0)
        base, slow = f.now()
        self.assertLess(base, 0.5 * 1.11)
        self.near((base * slow,), (0.5 * 1.47,))

    def test_first_seen_busy(self):
        f = Feed()
        self.near(f.go(900, 0.75), (0.75, 1.0))
        self.near(f.go(120, 0.5), (0.5, 1.0))
        self.near(f.go(60, 0.75), (0.5, 1.5))

    def test_forget(self):
        for days, want in ((6.9, (0.5, 1.5)), (7.2, (0.75, 1.0))):
            f = Feed()
            f.go(600, 0.5)
            self.near(f.go(days * 86400, 0.75, every=5.0), want)

    def test_reaction_time(self):
        f = Feed()
        f.go(600, 0.5)
        self.assertLess(f.go(2, 0.75)[1], 1.1)              # one wild sample or two change nothing
        self.assertGreater(f.go(4, 0.75)[1], 1.35)          # and 6 s after it began the change is there
        self.assertLess(f.go(6, 0.5)[1], 1.1)               # as soon as it is over
        f = Feed(Config(recent_s=60.0))
        f.go(600, 0.5)
        self.assertLess(f.go(14, 0.75)[1], 1.1)

    def test_fast_band(self):
        for level, inside in ((1.07, True), (1.14, False)):
            f = Feed()
            f.go(600, 0.5)
            base = f.go(7200, 0.5 * level)[0]
            self.assertEqual(base > 0.5 * 1.04, inside, base)

    def exact(self, blocks, cfg=None):
        """blocks: [(samples, ms per layer)], each block 30 s long."""
        l, t = Learner(cfg or Config()), 0.0
        for n, v in blocks:
            for i in range(n):
                l.add("x", t + 30.0 * i / n, v * 20, 20)
            t += 30.0
        l.add("x", t, blocks[-1][1] * 20, 20)
        return l.measures("x", t)[0].value

    def test_blocks(self):
        ok = [(6, 0.5)] * 4
        self.assertAlmostEqual(self.exact(ok + [(6, 0.3), (6, 0.5)]), 0.5)          # one fast block proves nothing
        self.assertAlmostEqual(self.exact(ok + [(6, 0.3)] * 2), 0.3)
        self.assertAlmostEqual(self.exact(ok + [(5, 0.3)] * 2), 0.3)                # block_min
        self.assertAlmostEqual(self.exact(ok + [(4, 0.3)] * 2), 0.5)
        self.assertAlmostEqual(self.exact(ok + [(6, 0.3)] * 2, Config(block_s=61.0)), 0.5)
        self.assertAlmostEqual(self.exact([(6, 0.5)] * 9 + [(6, 0.54)] * 6, Config(fast_keep=4)), 0.54)
        self.assertAlmostEqual(self.exact([(6, 0.5)] * 9 + [(6, 0.54)] * 6, Config(fast_keep=64)), 0.5)

    def test_layers_change(self):
        for fixed in (0.0, 1.0, 1.5):
            for a, b in ((20, 14), (20, 26), (14, 20), (30, 10)):
                f = Feed(fixed=fixed, seed=a + b)
                f.go(600, 0.4, a)
                for _ in range(20):             # from the first sample on
                    self.assertLess(abs(f.go(1, 0.4, b)[1] - 1), 0.12, (fixed, a, b))
                self.near((f.go(900, 0.4, b)[1],), (1.0,))
                self.near((f.go(600, 0.4, a)[1],), (1.0,))

    def test_layers_change_while_busy(self):
        f = Feed(fixed=1.0)
        f.go(600, 0.4, 20)
        self.near((f.go(300, 0.6, 20)[1],), (1.45,))
        self.near((f.go(300, 0.6, 14)[1],), (1.45,), 0.08)          # still busy, not a new chip
        self.near((f.go(300, 0.4, 14)[1],), (1.0,), 0.08)

    def test_real_change_with_layers_change(self):
        f = Feed()
        f.go(600, 0.4, 20)
        self.near(f.go(60, 0.8, 14), (0.4, 2.0))                    # more than fixed cost can explain
        f = Feed(Config(fixed_share_max=0.0, layer_mix_tol=0.01), fixed=1.6)
        f.go(600, 0.32, 20)
        self.assertGreater(f.go(60, 0.32, 10)[1], 1.1)              # with no allowance it does look busy

    def test_own_load(self):
        f = Feed(Config(own_load_slope=0.1))
        f.go(600, 0.4, active=1)
        self.near((f.go(60, 0.4 * 1.3, active=4)[1],), (1.0,))

    def test_recording(self):
        """The real run: training on "mac" from about run 225 to 350, lighter from about 375."""
        with open(BENCH) as f:
            rows = json.load(f)["rows"]
        for cfg in (Config(),):
            l, t, at = Learner(cfg), 0.0, {}
            for r in rows:
                t += r["wall_s"]
                for x in r["timing"]:
                    l.add(x["name"], t, x["engine_ms"], x["layers"][1] - x["layers"][0], 4)
                at[r["run"]] = (t,) + l.measures("mac", t)
            for run_, (_, base, slow) in at.items():
                if run_ >= 50:
                    self.assertLess(abs(base.value / 0.487 - 1), 0.04, run_)
                if 100 <= run_ < 210:
                    self.assertLess(slow.value, 1.15, run_)
            self.assertGreater(statistics.median(at[i][2].value for i in range(240, 345)), 1.3)
            self.assertGreater(statistics.median(at[i][2].value for i in range(400, 500)), 1.2)

    def test_recording_decisions(self):
        """Learner and engine on the recording, moves not carried out: quiet before the training,
        a move of layers off "mac" within 60 s of its start."""
        with open(BENCH) as f:
            rows = json.load(f)["rows"]
        # 20/20 was not the best cut even before the training (about 16% better at 23/17), and the
        # recording cannot follow a move; so only a larger gain than that counts here
        l, o, t, acts, start = Learner(Config()), Optimizer(Config(min_gain=0.2)), 0.0, [], None
        for r in rows:
            if r["run"] == 225:                 # the training starts in this run (engine_ms 9.8, then 13.5 and 19.6)
                start = t
            t += r["wall_s"]
            for x in r["timing"]:
                l.add(x["name"], t, x["engine_ms"], 20, 4)
            nodes = []
            for id, local in (("mac-one", True), ("mac", False)):
                ms, slow = l.measures(id, t)
                nodes.append(node(id, local=local, ms_per_layer=ms, slowdown=slow))
            d = o.decide(snap(nodes, [P("mac-one", 0, 20), P("mac", 20, 40)], t=t))
            if d.action.kind != "none":
                acts.append((r["run"], t, d))
        self.assertGreater(acts[0][0], 215)
        self.assertLessEqual(acts[0][1] - start, 60)
        self.assertGreater(acts[0][2].action.slices[0].b, 20)
        print("\n  recording: training starts at %.0f s, first move at run %d, %.0f s: %s"
              % (start, acts[0][0], acts[0][1], acts[0][2].reason))


if __name__ == "__main__":
    unittest.main()
