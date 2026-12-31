"""One test (or more) for every point of the independent review of 2026-12-30 (contract, C1, C2, H1, H3, H4,
H6, medium items).  python3 -m unittest optimizer.tests.test_review"""
import math
import re
import unittest
from dataclasses import replace

from optimizer import config
from optimizer.config import Config
from optimizer.engine import Optimizer, primaries
from optimizer.learn import Learner
from optimizer.predict import Predictor
from optimizer.sim import recording, robust, rules, scenarios, world
from optimizer.sim.baselines import Nothing
from optimizer.sim.run import simulate
from optimizer.tests.test_core import GB, M, P, S, first, model, node, run, snap, source
from optimizer.types import (EVERYTHING, GONE, HEALTH, PROBABLY_GONE, SCHEMA, SELF, SUSPECT, Change, Demand, Measure,
                             NodeState, Outcome, SliceState, Snapshot)

MACS = {"mbp": (0.36, 0.0), "mac": (0.48, 6.5), "air": (0.62, 8.0)}      # ms per layer, round trip
START = (P("mbp", 0, 23), P("mac", 23, 40))


def three(slow=None, gb=16, **more):
    """The review's three Macs.  slow: {id: slowdown}, more: id=dict(fields of NodeState)."""
    return tuple(node(k, ms, (slow or {}).get(k, 1.0), gb, local=k == "mbp", route_level=1,
                      **{"rtt_ms": M(rtt), "leave_rate_per_h": M(0.05), **more.get(k, {})}) for k, (ms, rtt) in MACS.items())


def by(slices):
    out = {}
    for s in primaries(slices):
        out[s.node] = out.get(s.node, 0) + s.b - s.a
    return out


class Contract(unittest.TestCase):
    def test_fields(self):
        s = snap(three(), START)
        self.assertEqual((s.schema, Optimizer().decide(s).schema), (SCHEMA, SCHEMA))
        self.assertEqual((s.model, s.demand), (s.models[0], s.demands[0]))
        self.assertEqual(Measure(1.0).source, SELF)             # not labelled: not trusted

    def test_state_is_not_part_of_an_arrangement(self):
        self.assertEqual(SliceState("a", 0, 4), SliceState("a", 0, 4, state="serving"))
        self.assertNotEqual(SliceState("a", 0, 4), SliceState("a", 0, 4, chain="b"))
        self.assertNotEqual(SliceState("a", 0, 4), SliceState("a", 0, 4, "standby"))

    def test_loading_spare_protects_nobody_yet(self):
        nodes = [node("a", local=True), node("b", leave_rate_per_h=M(2.0)), node("c")]
        def share(state):
            sl = [P("a", 0, 20), P("b", 20, 40), SliceState("c", 20, 40, "spare", state=state)]
            return Predictor(Config(), snap(nodes, sl)).pause_share(sl)
        self.assertAlmostEqual(share("ready"), 2 * 4 / 3600)
        self.assertAlmostEqual(share("loading"), 2 * 35 / 3600)
        nodes[1] = node("b", health=GONE)
        s = snap(nodes, [P("a", 0, 20), P("b", 20, 40), SliceState("c", 20, 40, "spare", state="loading")])
        self.assertNotEqual(Optimizer().decide(s).action.kind, "use_spare")

    def test_standby_takes_over(self):
        s = snap([node("a", local=True), node("b", health=GONE), node("c")],
                 [P("a", 0, 20), P("b", 20, 40), SliceState("c", 20, 40, "standby")])
        self.assertEqual(Optimizer().decide(s).action.slices, (P("a", 0, 20), P("c", 20, 40)))

    def test_model_and_chain_are_kept(self):
        cur = tuple(replace(x, model="m", chain="k") for x in START)
        d = first(snap(three({"mac": 2.0}), cur))
        self.assertEqual({(x.model, x.chain) for x in d.action.slices}, {("m", "k")})
        two = snap(three({"mac": 2.0}), (cur[0], replace(cur[1], chain="other")))
        self.assertEqual(run(Optimizer(), two, 100), [])
        self.assertIn("one chain", Optimizer().decide(two).reason)

    def test_epoch(self):
        s = replace(snap(three({"mac": 1.44}), START), epoch=7)
        d = first(s)
        self.assertEqual(d.action.base_epoch, 7)
        self.assertEqual(rules.violations(s, d), [])
        self.assertEqual(rules.violations(replace(s, epoch=8), d), [rules.CONTRACT])
        w = world.World(scenarios.two_busy())
        self.assertFalse(w.apply(replace(d.action, base_epoch=w.epoch + 1)))

    def test_shift_names_who_gives_what(self):
        s = snap(three({"mac": 1.44})[:2], START)
        for a, _, _ in Optimizer()._shifts(Predictor(Config(), s)):
            before, after = by(START), by(a.slices)
            self.assertEqual(before[a.giver] - after[a.giver], a.hi - a.lo)
            self.assertEqual(after[a.receiver] - before[a.receiver], a.hi - a.lo)
        d = first(s)
        self.assertEqual((d.action.giver, d.action.receiver), ("mac", "mbp"))
        self.assertEqual(rules.violations(s, replace(d, action=replace(d.action, giver="mbp", receiver="mac"))), [rules.CONTRACT])

    def test_recovering(self):
        s = snap(three({"mac": 3.0}), START)
        self.assertTrue(run(Optimizer(), s, 60))
        self.assertEqual(run(Optimizer(), replace(s, recovering=("mac",)), 600), [])

    def test_change_in_flight(self):
        s = replace(snap(three({"mac": 3.0}), START), change=Change("shift", 0.0, 3))
        self.assertEqual(run(Optimizer(), s, 600), [])

    def test_unknown_files(self):
        """None is unknown: no new layers.  What the Mac holds already is not questioned."""
        nodes = three({"mbp": 3.0}, mac=dict(have_ranges=None), air=dict(have_ranges=None))
        self.assertEqual(run(Optimizer(), snap(nodes, START), 300), [])
        self.assertIsNotNone(first(snap(three({"mbp": 3.0}), START)))
        d = first(snap(three({"mac": 3.0}, gb=30, mac=dict(have_ranges=None))[:2], START))
        self.assertGreater(by(d.action.slices)["mbp"], 23)      # it may give

    def test_download_is_an_action(self):
        s = snap([node("a", local=True, have_ranges=((5, 20),)), node("b")], [])
        d = Optimizer().decide(replace(s, nodes=(s.nodes[0], replace(s.nodes[1], budget_bytes=12 * GB))))
        self.assertEqual(d.action.kind, "download")
        self.assertEqual(rules.violations(s, d), [])

    def test_embedding_and_head_count(self):
        m = replace(model(), embed_bytes=10 ** 9, norm_bytes=10 ** 6, head_bytes=2 * 10 ** 9)
        p, q = Predictor(Config(), snap([], [], m=m)), Predictor(Config(), snap([], []))
        self.assertEqual(p.weight(0, 5) - q.weight(0, 5), 10 ** 9)
        self.assertEqual(p.weight(5, 40) - q.weight(5, 40), 2 * 10 ** 9 + 10 ** 6)
        self.assertEqual(p.weight(5, 30), q.weight(5, 30))
        # 20 layers and the head do not fit where 20 layers do
        gb = 20 * 0.55 * 1.05 * 1.02
        nodes = [node("a", local=True, gb=gb), node("b", gb=gb)]
        self.assertEqual(Optimizer().decide(snap(nodes, [])).action.kind, "rebuild")
        self.assertEqual(Optimizer().decide(snap(nodes, [], m=m)).action.kind, "none")


# ============================================================================== C1
K = recording.constants()


def truth(slices, share, slow):
    """The review's paced chain (exp_pacing.py), with the slow start as recorded.
    -> tokens/s, {node: ms of one hot step without the pacing wait}"""
    k = K
    lay, C = by(slices), 4
    step = {n: x * MACS[n][0] * slow.get(n, 1.0) for n, x in lay.items()}
    link = sum(MACS[n][1] for n in lay)
    t = max(max(step[n] / share.get(n, 1.0) for n in step), (sum(step.values()) + link) / C)
    for _ in range(50):
        late = {n: k["most"] * (1 - math.exp(-max(0.0, t - step[n]) / k["tau"])) if slow.get(n, 1.0) < 1.15 else 0.0 for n in step}
        t = max(max(step[n] / share.get(n, 1.0) for n in step), max(step[n] + late[n] for n in step),
                (sum(step.values()) + sum(late.values()) + link) / C)
    return 1000.0 / t, step


def paced(t, slices, share, slow, wanted):
    """What the coordinator would report of that."""
    lay, more = by(slices), {}
    _, step = truth(slices, share, slow)
    for n in MACS:
        f = dict(owner_gpu=Measure(wanted.get(n, 0.0), 1.0, 50, SELF), slowdown=Measure(None))
        if n in lay:
            f["slowdown"] = M(step[n] / share.get(n, 1.0) / lay[n] / MACS[n][0])
            f["step_hot_ms"] = Measure(step[n], 1.0, 50, SELF)
            f["pace_share"] = Measure(share[n], 1.0) if n in share else Measure(None)
        more[n] = f
    return snap(three(**more), slices, t=t)


class C1Pacing(unittest.TestCase):
    def drive(self, slices, episodes, until, macs=3):
        """episodes: [(from, to)] of training on mac.  -> [(t, layers by Mac)], final true rate, last slices"""
        o, t, out = Optimizer(), 0.0, []
        while t < until:
            on = any(a <= t < b for a, b in episodes)
            share, slow = ({"mac": 0.15}, {"mac": 1.5}) if on else ({}, {})
            s = paced(t, slices, share, slow, {"mac": 1.0} if on else {})
            s = replace(s, nodes=s.nodes[:macs])
            d = o.decide(s)
            if d.action.kind != "none":
                slices = d.action.slices
                out.append((t, by(slices)))
                t += 20.0
            t += 5.0
        return out, truth(slices, share, slow)[0], slices

    def test_paced_mac_loses_layers(self):
        moves, rate, _ = self.drive(START, [(300, 9999)], 1500)
        n = 17
        for _, lay in moves:
            self.assertLessEqual(lay.get("mac", 0), n)
            n = lay.get("mac", 0)
        self.assertEqual(n, 0)
        self.assertGreater(rate, 95.0)                          # the review: 11.5, and 106 at best

    def test_return_only_after_hold_and_cooldown(self):
        moves, _, last = self.drive(START, [(300, 700)], 1500, macs=2)      # no third Mac: it wants them back
        gone, back = [m for m in moves if 300 <= m[0] < 700], [m for m in moves if m[0] >= 700]
        self.assertLess(gone[-1][1]["mac"], 17)
        self.assertGreaterEqual(back[0][0], 700 + Config().hold_s)
        self.assertGreater(back[0][1]["mac"], gone[-1][1]["mac"])

    def test_never_a_receiver(self):
        for f in (dict(pace_share=Measure(0.9, 1.0)), dict(take_work=False)):
            s = snap(three({"mbp": 3.0}, mac=f)[:2], START)     # mbp is slow; only the paced Mac could help
            self.assertEqual(run(Optimizer(), s, 600), [])
        bad = replace(first(snap(three({"mbp": 3.0})[:2], START)))
        self.assertEqual(rules.violations(s, bad), [rules.PACING])      # the simulator's judge knows it too

    def test_service_time_is_step_over_share(self):
        s = snap(three(mac=dict(slowdown=Measure(None), step_hot_ms=Measure(12.0, 1.0), pace_share=Measure(0.25, 1.0))), START)
        self.assertAlmostEqual(Predictor(Config(), s).cost["mac"] * 17, 48.0)

    def test_a_mac_that_refuses_work_is_replaced(self):
        cfg = Config(min_gain=9.0)                              # no gain would do
        d = run(Optimizer(cfg), snap(three(mac=dict(take_work=False)), START), 60)
        self.assertEqual(d[0][0], cfg.hold_s)
        self.assertNotIn("mac", by(d[0][1].action.slices))
        # nobody else can: then it is simply the chain we have
        self.assertEqual(run(Optimizer(cfg), snap(three(mac=dict(take_work=False))[:2], START), 60), [])

    def test_training_13_minutes(self):
        self.scenario("train13", 2)

    def test_training_on_and_off(self):
        self.scenario("train_onoff", 4)

    def scenario(self, name, moves):
        r, sc = simulate(name, "optimizer.engine:Optimizer"), scenarios.ALL[name]()
        self.assertEqual(scenarios.judge(sc, r, simulate(name, "Today")), [])
        self.assertLessEqual(r.moves, moves)

    def test_simulated_pacing(self):
        share, work = world.pacing(world.Steps((0, 1.0), (100, 1.5), (300, 1.0), (330, 1.5), (340, 1.0)), 1000)
        self.assertEqual([share.at(t) for t in (99, 101, 102, 299, 304)], [1.0, 1.0, 0.15, 0.15, 0.15])
        self.assertEqual((share.at(320), share.at(332), share.at(349), share.at(400)), (1.0, 0.15, 0.15, 1.0))
        self.assertEqual([work.at(t) for t in (161, 163, 339)], [True, False, False])
        a = world.World(replace_paced(True)).run(Nothing()).tokens
        b = world.World(replace_paced(False)).run(Nothing()).tokens
        self.assertLess(a, 0.8 * b)          # 13 of 45 minutes at a sixth of the speed


def replace_paced(on):
    sc = scenarios.train13()
    for m in sc.macs:
        m.paced = on
    return sc


# ============================================================================== C2
class C2LogOnly(unittest.TestCase):
    def test_one_stable_proposal(self):
        s = snap(three({"mac": 1.8}, mac=dict(owner_gpu=M(0.45))), START)
        for said in (None, "not_attempted"):
            o = Optimizer()
            acts = [d for _, d in run(o, s, 3600, result=said)]
            self.assertGreater(len(acts), 600)
            self.assertEqual(len({d.action for d in acts}), 1)
            self.assertEqual([d.repeated for d in acts], [False] + [True] * (len(acts) - 1))
            self.assertEqual((o.refused, o.paid, o.changed_t), ({}, [], None))
        self.assertEqual(acts[0].action, first(s).action)       # and it is what `on` would have done

    def test_simulated_log_only(self):
        r = simulate("slow_chip", "optimizer.engine:Optimizer", log_only=True)
        self.assertEqual((r.structural, r.error), (0, ""))
        self.assertLessEqual(len(r.proposals), 3)               # an hour of measuring noise

    def test_outcomes(self):
        s = snap(three({"mac": 1.8})[:2], START)
        def after(result):
            o = Optimizer()
            d = [o.decide(replace(s, t=5.0 * i)) for i in range(7)][-1]
            self.assertEqual(d.action.kind, "shift")
            n = o.decide(replace(s, t=35.0), Outcome(d.action.base_epoch, result))
            return o, d.action, n.action
        for bad in ("refused", "failed"):
            o, a, n = after(bad)
            self.assertIn(a.slices, o.refused)
            self.assertNotEqual(n.slices, a.slices)
        o, a, n = after("applied")
        self.assertEqual((o.changed_t, o.refused, n.kind), (35.0, {}, "none"))
        n = o.decide(replace(s, t=40.0), Outcome(a.base_epoch, "failed"))       # begun, then given up
        self.assertIn(a.slices, o.refused)


# ============================================================================== H1
class H1Health(unittest.TestCase):
    def test_spelled_as_the_detector_spells_it(self):
        import guminode.health as h                            # on the path through sim.baselines
        self.assertEqual(tuple(h.NAMES), HEALTH)

    def test_nothing_moves_while_a_mac_is_probably_gone(self):
        for h in (SUSPECT, PROBABLY_GONE, "probably_gone", "asleep", "", None):
            s = snap(three({"mbp": 2.0}, mac=dict(health=h, leave_rate_per_h=M(9.0))), START)
            self.assertEqual(run(Optimizer(), s, 600), [], h)
            d = Optimizer().decide(s)
            self.assertIn("mac", d.reason)
            self.assertEqual("unsafe" in d.reason, h not in HEALTH, h)

    def test_unknown_word_gets_no_layers(self):
        s = snap(three({"mac": 2.0}, air=dict(health="fine?")), START)
        for _, d in run(Optimizer(), s, 600):
            self.assertNotIn("air", {x.node for x in d.action.slices})
        self.assertIn("air", {x.node for x in first(snap(three({"mac": 2.0}), START)).action.slices})


# ============================================================================== H3
class H3Idling(unittest.TestCase):
    def test_no_constant_shared_with_the_simulator(self):
        k = recording.constants()
        ours = {n: v for n, v, unit, *_ in config.SPEC if unit == "ms"}
        for name in ("most", "tau", "over"):
            for n, v in ours.items():
                self.assertFalse(v and abs(v / k[name] - 1) < 0.02, (n, name))
        for f in ("config.py", "predict.py", "engine.py", "learn.py"):
            self.assertNotRegex(source(f), r"(from|import)\s+\S*(sim|recording)")

    def test_measurement_is_not_reinterpreted(self):
        """Same measured speed, whatever is believed about slow starts."""
        for ms in (0.0, 5.0, 30.0):
            s = snap(three({"mac": 1.5}, mbp=dict(slow_start_ms=M(ms)), mac=dict(slow_start_ms=M(ms))), START)
            p = Predictor(Config(), s)
            self.assertAlmostEqual(p.cost["mac"], 0.72)
            self.assertAlmostEqual(p.cost["mbp"], 0.36)

    def test_learned_from_hot_steps_only(self):
        for late in (0.0, 5.0, 14.0):
            l = Learner(Config())
            l.benchmark("x", 0.5)
            for i in range(120):                                # one step in four finds the GPU idle for 40 ms
                l.seen("x", 2.0 * i, 20, 10 * (10.0 + late), 10, 30 * 10.0, 30, 4, 40.0)
            base, slow = l.measures("x", 240.0)
            self.assertAlmostEqual(base.value * slow.value, 0.5)
            self.assertAlmostEqual(l.slow_start("x").value, late * 1.5)

    def test_cold_steps_only_bound_the_speed(self):
        def after(cold_ms):
            l = Learner(Config())
            l.benchmark("x", 0.5)
            for i in range(30):
                l.seen("x", 2.0 * i, 20, 15.0 * 30, 0, 15.0 * 30, 30)         # 1.5 times slow
            for i in range(30, 200):
                l.seen("x", 2.0 * i, 20, cold_ms * 30, 30)
            return l.measures("x", 400.0)[1]
        self.assertAlmostEqual(after(12.0).value, 1.2)          # no slower than what was seen
        self.assertGreater(after(12.0).age_s, Config().slowdown_stale_s)
        m = after(45.0)                                         # idling does not explain that
        self.assertAlmostEqual(m.value, 3.0)
        self.assertLess(m.age_s, 5)

    def test_variants_on_held_out_seeds(self):
        """A sample of the standing robustness runs; all of them: python3 -m optimizer.sim.robust"""
        for variant in robust.VARIANTS:
            _, ratio, r, bad, late = robust.job(("replay", variant, robust.HELD_OUT[0], "optimizer.engine:Optimizer"))
            self.assertEqual(bad, [], variant)
            self.assertLessEqual(late, 60, variant)


# ============================================================================== H4
class H4SecondOpinion(unittest.TestCase):
    def test_two_busy(self):
        for seed in range(2):
            r = simulate("two_busy", "optimizer.engine:Optimizer", seed)
            self.assertEqual(r.moves, 2, seed)

    def test_marginal_gain_after_our_own_move(self):
        """A gain between one and two times min_gain: taken at first, not as a second opinion on the same facts."""
        s = snap(three({"mac": 1.44})[:2], START)
        gain = first(s, Config(min_gain=0.0)).chosen
        c = Config(min_gain=gain.score / gain.rate_before / 900 / 1.5)
        self.assertTrue(run(Optimizer(c), s, 200))
        def follow_up(then):
            o = Optimizer(c)
            p = Predictor(c, then)
            o.basis = (p.cost, p.active, p.rtt, o._known(p))
            return run(o, s, 200)
        self.assertEqual(follow_up(s), [])
        self.assertTrue(follow_up(snap(three()[:2], START)))    # mac has slowed down since


# ============================================================================== H6
class H6Lies(unittest.TestCase):
    def test_a_claim_of_speed_is_worth_nothing(self):
        def layers(**air):
            sl = START
            for t, d in run(Optimizer(), snap(three({"mac": 2.0}, air=air), START), 60):
                sl = d.action.slices
                break
            return by(sl).get("air", 0)
        honest = layers()
        self.assertGreater(honest, 0)
        self.assertLessEqual(layers(ms_per_layer=Measure(0.10, 0.0, 100, SELF)), honest)
        self.assertLessEqual(layers(step_hot_ms=Measure(1.0, 1.0, 100, SELF)), honest)
        self.assertLessEqual(layers(slowdown=Measure(0.1, 1.0, 100, SELF)), honest)

    def test_a_claim_of_slowness_counts(self):
        def cost(ms): return Predictor(Config(), snap(three(mac=dict(step_hot_ms=Measure(ms, 1.0))), START)).cost["mac"]
        self.assertAlmostEqual(cost(1.0), 0.48)
        self.assertAlmostEqual(cost(17 * 0.48 * 3), 0.48 * 3)

    def test_answers_held_back(self):
        """Four steps of 10 ms: the first answer kept until all are done, then sent together."""
        l = Learner(Config())
        for i in range(60):
            l.seen("x", 2.0 * i, 20, 10 * 40.0, 10, 30 * 0.01, 30, 4, 5.0)
        self.assertGreater(l.measures("x", 120.0)[0].value, 0.49)

    def test_simulated_liar(self):
        def play(claims):
            sc = scenarios.liar()
            sc.macs[2].claims = claims
            w = world.World(sc)
            r = w.run(Optimizer())
            return by(w.slices).get("air", 0), r.tokens
        honest, lying = play(1.0), play(1 / 6)
        self.assertGreater(honest[0], 0)
        self.assertEqual(honest, lying)


# ============================================================================== after the review
class Reaction(unittest.TestCase):
    """The first move after a real change: under 60 s, whatever the seed and the physics."""
    # each of these took 80 to 180 s: a small change just before the training had started the cooldown; or
    # `mbp` had a hiccup of 5 s and the hold began afresh
    SLOW = (("double", 0), ("no effect", 1), ("no effect", 2), ("sets in 3x faster", 0), ("double", 3), ("double", 102),
            ("sets in 3x faster", 102))

    def test_seeds_that_were_slow(self):
        for variant, seed in self.SLOW:
            # (only the time: "double", 3 also makes 5 moves for 4 real changes, as it did before)
            late = robust.job(("replay", variant, seed, "optimizer.engine:Optimizer"))[4]
            self.assertLessEqual(late, 45, (variant, seed))

    def test_cooldown_is_for_our_own_move_only(self):
        """Speeds change 10 s after a move: that is news and waits for its own hold, not for the cooldown."""
        o, s, t = Optimizer(), snap(three({"mac": 1.44}, gb=24)[:2], START), 0.0
        while True:
            d = o.decide(replace(s, t=t))
            if d.action.kind != "none":
                break
            t += 5.0
        moved = replace(s, slices=d.action.slices, epoch=1)
        o.decide(replace(moved, t=t + 5), Outcome(0, "applied"))
        def next_move(slow):
            import copy
            q, u = copy.deepcopy(o), t + 10
            while u < t + 400:
                if q.decide(replace(moved, t=u, nodes=three({"mac": slow}, gb=24)[:2])).action.kind != "none":
                    return u - t - 10
                u += 5.0
        self.assertEqual(next_move(3.0), Config().hold_s)
        self.assertIsNone(next_move(1.44))

    def test_undoing_a_move_waits_for_the_cooldown(self):
        """30 s busy, 30 s quiet: one move, not one there and one back."""
        for seed in (0, 2):
            self.assertLessEqual(simulate("osc60", "optimizer.engine:Optimizer", seed).moves, 1)

    def test_another_macs_hiccup_does_not_start_the_hold_again(self):
        def when(**odd):
            o = Optimizer()
            for i in range(40):
                slow = {"mac": 1.8, **(odd if i == 4 else {})}
                if o.decide(snap(three(slow)[:2], START, t=5.0 * i)).action.kind != "none":
                    return 5.0 * i
        self.assertEqual(when(mbp=1.7), when())
        self.assertGreater(when(mac=1.0), when())               # it was the Mac itself: over, and begun again

    def test_no_moves_for_bursts(self):
        for seed in range(3):
            self.assertEqual(simulate("bursts", "optimizer.engine:Optimizer", seed).moves, 0)
            self.assertLessEqual(simulate("osc20", "optimizer.engine:Optimizer", seed).moves, 1)


class LoadFirst(unittest.TestCase):
    """A chain is replaced after its new layers were loaded, not before."""

    def test_joining_does_not_freeze_the_gumi(self):
        for seed in range(3):
            sc = scenarios.join_fast()
            sc.duration = 900.0
            r = simulate(sc, "optimizer.engine:Optimizer", seed)
            self.assertEqual([k for _, k, _ in r.actions][:1], ["rebuild"])
            self.assertLess(r.worst_pause_s, 5.0)               # was 23 s

    def test_only_with_room_for_old_and_new(self):
        sw = (P("air", 0, 14), P("mbp", 14, 40))                # mbp would need 0-14 beside 14-40
        s = snap(three(gb=16)[::2], sw)
        o = Optimizer()
        o.last_t = 0.0
        p = Predictor(Config(), s)
        turned = Optimizer()._legal
        a = first(snap(three({"mac": 3.0}), START)).action
        self.assertTrue(a.load_first)
        x = replace(a, slices=(P("mbp", 0, 26), P("air", 26, 40)))
        self.assertTrue(turned(p, replace(x, load_first=False)))
        self.assertFalse(turned(p, x))
        d = replace(first(snap(three({"mac": 3.0}), START)), action=replace(x, base_epoch=s.epoch))
        self.assertIn(rules.MEMORY, rules.violations(s, d))     # the simulator's judge counts both too
        self.assertEqual(rules.violations(s, replace(d, action=replace(d.action, load_first=False))), [])

    def test_a_repair_does_not_wait(self):
        s = snap(three(mac=dict(health=GONE)), START)
        self.assertFalse(Optimizer().decide(s).action.load_first)

    def test_office_day(self):
        """What pricing long freezes had cost (120.7% of Today) is back, because there are hardly any."""
        r, t = (simulate("office10", x, 1).tokens for x in ("optimizer.engine:Optimizer", "Today"))
        self.assertGreater(r / t, 1.21)                         # was 118.1%


# ============================================================================== medium items
class Medium(unittest.TestCase):
    BAD = (P("mbp", 0, 39), P("mac", 39, 40))

    def test_idle_time_is_used(self):
        s = snap(three(gb=24)[:2], self.BAD, C=0.0)
        acts = run(Optimizer(), s, 600)
        self.assertEqual(acts[0][0], Config().hold_s)           # not at once
        good = replace(s, slices=acts[0][1].action.slices)
        self.assertEqual(run(Optimizer(), good, 3600), [])      # and not for ever

    def test_idle_move_costs_nobody_anything(self):
        s = snap(three(gb=24)[:2], self.BAD, C=0.0)
        self.assertEqual(first(s).chosen.price, 0.0)
        self.assertGreater(first(replace(s, demands=(Demand(1.0, 500.0),))).chosen.price, 0.0)

    def test_idle_plans_for_the_usual_demand(self):
        o = Optimizer()
        o.decide(snap(three()[:2], START, C=4.0))
        self.assertEqual(o.usual, 4.0)
        d = [o.decide(snap(three(gb=24)[:2], self.BAD, C=0.0, t=5.0 * i)) for i in range(1, 60)]
        d = next(x for x in d if x.action.kind != "none")
        self.assertLess(by(d.action.slices)["mbp"], 26)         # balanced; for one conversation mbp would hold more

    def test_spare_is_warmed_while_idle(self):
        s = snap(three(mac=dict(leave_rate_per_h=M(2.0))), START, C=0.0)
        self.assertEqual(first(s).action.kind, "warm_spare")

    def test_long_freeze_needs_a_large_gain(self):
        def price(gb_per_s):
            """The price of the same rebuild, in seconds of output, by how long loading takes."""
            c = Config(load_bytes_per_s=gb_per_s * 1e9, min_gain=-9.0)
            s = snap(three({"mac": 1.8}), START)
            p, o = Predictor(c, s), Optimizer(c)
            o.last_t = 0.0
            a, _, _ = next(c for c in o._candidates(p) if c[0].kind == "rebuild" and "mac" not in by(c[0].slices))
            stops = max(o._new_load_s(p, s.slices, a.slices).values()) + p.replay_s()
            x, = o._score_all(p, [(replace(a, load_first=False), stops, 0.0)], p.goal(s.slices), p.perf(s.slices).rate)
            return x.price / x.rate_before
        short, long = price(100.0), price(0.5)
        self.assertLess(short, 6.0)
        self.assertGreater(long, 5 * 15.0)                      # about 17 s of freeze: over five times its length

    def test_log_does_not_say_what_owners_do(self):
        cases = [three({"mac": 1.8}, mac=dict(owner_gpu=M(0.45))), three(air=dict(guard_stage=1)),
                 three(air=dict(take_work=False)), three(air=dict(pace_share=M(0.15), health=SUSPECT)),
                 three(air=dict(guard_stage=2), mac=dict(leave_rate_per_h=M(3.0)))]
        for nodes in cases:
            o = Optimizer()
            for i in range(10):
                d = o.decide(snap(nodes, START, t=5.0 * i))
                self.assertFalse(re.search(r"slower|busy|owner|guard|paced|away", d.reason), d.reason)
                self.assertNotIn("air", str(d.rejected))
                self.assertTrue(all(isinstance(v, int) for v in d.rejected.values()))
                if d.action.kind == "none" and "allowed" not in d.reason:
                    self.assertEqual(d.rejected, {})

    def test_learner_runs_in_the_simulator(self):
        class Watch(Nothing):
            seen = {}

            def decide(self, s, last=None):
                self.seen[s.t] = {n.id: n for n in s.nodes}
                return super().decide(s, last)
        w = world.World(scenarios.cold_start())                 # no benchmark: all there is, learn.py found out
        w.sc.duration = 600.0
        self.assertIsInstance(w.tel.learner, Learner)
        o = Watch()
        w.run(o)
        n = o.seen[595.0]
        for id, ms in (("mbp", 0.36), ("mac", 0.48)):
            self.assertLess(abs(n[id].ms_per_layer.value * n[id].slowdown.value / ms - 1), 0.08)
        self.assertGreater(n["mac"].slow_start_ms.value, 1.0)


if __name__ == "__main__":
    unittest.main()
