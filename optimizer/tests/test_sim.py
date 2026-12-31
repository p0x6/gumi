"""Tests of the simulator itself.   python3 -m unittest optimizer.tests.test_sim"""
import dataclasses
import random
import unittest

from optimizer.sim import recording, rules, scenarios
from optimizer.sim.baselines import NaiveGreedy, Nothing, Oracle, Today
from optimizer.sim.chain import NO_WAKE, Noise, Wake, batch, bound_rate, des_run
from optimizer.sim.run import simulate
from optimizer.sim.scenarios import S, Scenario, mac, mbp
from optimizer.sim.world import GB, Steps, World
from optimizer.types import Action, Decision, SliceState


def scene(duration=300.0, macs=None, start=None, **k):
    k.setdefault("demand", Steps((0, 4)))
    k.setdefault("real_changes", 0)
    return Scenario("test", "", duration, macs or [mbp(), mac()], start or S(("mbp", 23), ("mac", 40)), **k)


class Chain(unittest.TestCase):
    def test_fast_chain_equals_event_queue(self):
        r = random.Random(1)
        for _ in range(40):
            n = r.randint(1, 4)
            s = [r.uniform(.003, .02) for _ in range(n)]
            z = [0.0] + [r.uniform(.001, .02) for _ in range(n - 1)]
            L = [r.randint(1, 60) for _ in range(r.randint(1, 8))]
            w = [r.choice((NO_WAKE, Wake(.009, .03))) for _ in range(n)]
            p = [x * 3 for x in s]
            for a, b in zip(batch(s, z, L, p, wakes=w), des_run(s, z, L, p, wakes=w)):
                for x, y in zip(a, b) if isinstance(a, list) else ((a, b),):
                    self.assertAlmostEqual(x, y, places=9)

    def test_close_with_noise_and_jitter(self):
        k = lambda: dict(noise=Noise(3, .05), jitter=Noise(4, .3))                      # noqa: E731
        a = batch([.008, .0097], [0, .0065], [2000] * 4, **k())[0]
        b = des_run([.008, .0097], [0, .0065], [2000] * 4, **k())[0]
        self.assertAlmostEqual(a / b, 1.0, delta=0.01)

    def test_steady_rate_is_the_bound(self):
        for c in (1, 2, 4, 8):
            wall = batch([.008, .0097], [0, .0065], [3000] * c)[0]
            self.assertAlmostEqual(3000 * c / wall / bound_rate([.008, .0097], .0065, c), 1.0, delta=.01)


class Recording(unittest.TestCase):
    def test_answer_lengths_are_exact(self):
        rows = recording.load()["rows"]
        st = recording.answer_steps(rows)
        ok = sum(r["tokens"] == sum(recording.reported(x) for x in recording.lengths(r["run"], st)) for r in rows)
        self.assertEqual(ok, 499)                       # all but run 0

    def test_error_per_stretch(self):
        s = {x["name"]: x for x in recording.validate()["stretches"]}
        for name, most in (("clean", .025), ("heavy", .05), ("light", .025)):
            self.assertLess(abs(s[name]["wake"] / s[name]["measured"] - 1), most, name)
            self.assertLess(abs(s[name]["wake"] / s[name]["measured"] - 1), abs(s[name]["plain"] / s[name]["measured"] - 1))

    def test_whole_world_reproduces_the_recording(self):
        r = simulate("replay", "Nothing")
        rows = recording.load()["rows"][1:]
        real = sum(x["tokens"] for x in rows) / sum(x["wall_s"] for x in rows)
        self.assertAlmostEqual(r.tokens / r.seconds / real, 1.0, delta=0.05)


class TheWorld(unittest.TestCase):
    def test_deterministic_and_seeded(self):
        a, b, c = (simulate(scene(), "NaiveGreedy", seed) for seed in (0, 0, 1))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_measurements_lag_and_are_noisy(self):
        class Watch(Nothing):
            seen = []

            def decide(self, snap, last=None):
                self.seen.append((snap.t, next(n for n in snap.nodes if n.id == "mac").slowdown.value))
                return super().decide(snap, last)
        w = Watch()
        World(scene(200, [mbp(), mac(slow=Steps((0, 1.0), (101, 2.0)))])).run(w)
        d = dict(w.seen)
        self.assertLess(d[105.0], 1.8)                  # the change is not visible at once
        self.assertGreater(d[130.0], 1.7)
        self.assertGreater(len({round(v, 4) for t, v in w.seen if t < 100 and v}), 5)

    def test_nothing_is_known_at_a_cold_start(self):
        class First(Nothing):
            snap = None

            def decide(self, snap, last=None):
                self.snap = self.snap or snap
                return super().decide(snap, last)
        sc, p = scenarios.cold_start(), First()
        sc.duration, sc.demand = 20.0, Steps((0, 0))
        World(sc).run(p)
        for n in p.snap.nodes:
            self.assertIsNone(n.ms_per_layer.value)
            self.assertIsNone(n.slowdown.value)
            self.assertIsNone(n.owner_gpu.value)

    def test_joining_mac_is_not_announced(self):
        class Ids(Nothing):
            ids = {}

            def decide(self, snap, last=None):
                self.ids[snap.t] = {n.id for n in snap.nodes}
                return super().decide(snap, last)
        p, sc = Ids(), scenarios.join_fast()
        sc.duration = 700.0
        World(sc).run(p)
        self.assertNotIn("studio", p.ids[595.0])
        self.assertIn("studio", p.ids[610.0])

    def test_prices(self):
        def pause(kind, new, start=None):
            return World(scene(200, [mbp(), mac(), mac("air")], start)).run(Once(100, kind, new))
        shift = pause("shift", S(("mbp", 25), ("mac", 40)))
        rebuild = pause("rebuild", S(("mbp", 23), ("air", 40)))
        s0 = S(("mbp", 23), ("mac", 40), spare=[("air", 23, 40)])
        spare = pause("use_spare", S(("mbp", 23), ("air", 40)), s0)
        for r in (shift, rebuild, spare):
            self.assertEqual((r.structural, r.violations), (1, []))
        self.assertGreater(shift.outage_s, 0.1)
        self.assertGreater(spare.outage_s, 0.3)
        self.assertGreater(rebuild.outage_s, 10)
        self.assertGreater(rebuild.outage_s, spare.outage_s)

    def test_vanished_mac_costs_detection_and_a_spare_shortens_it(self):
        macs = lambda: [mbp(), mac(away=((100.0, 1e9, 0.0),)), mac("air")]             # noqa: E731
        bare = World(scene(300, macs())).run(Nothing())
        spare = World(scene(300, macs(), S(("mbp", 23), ("mac", 40), spare=[("air", 23, 40)]))).run(Nothing())
        self.assertGreater(spare.worst_pause_s, 4)
        self.assertLess(spare.worst_pause_s, 15)
        self.assertGreater(bare.worst_pause_s, 25)

    def test_owner_takes_memory_back(self):
        r = World(scene(300, [mbp(budget=Steps((0, 22 * GB))), mac(budget=Steps((0, 16 * GB), (100, 8 * GB)))])).run(Nothing())
        self.assertTrue(any("mac stopped" in x for _, x in r.reflexes))
        self.assertGreater(r.over_budget_s, 5)

    def test_refused_when_the_truth_differs(self):
        w = World(scene())
        w.macs["mac"].budget = Steps((0, 9 * GB))       # what the policy could not know
        self.assertFalse(w.apply(Action("shift", S(("mbp", 20), ("mac", 40)), base_epoch=0)))


class Once:
    """Does one given thing at one moment; may lie in any way."""

    def __init__(self, at, kind, slices, also=None):
        self.at, self.kind, self.slices, self.also, self.done = at, kind, slices, also, False

    def decide(self, snap, last=None):
        if snap.t >= self.at and not self.done and (self.also is None or self.also(snap)):
            self.done = True
            return Decision(snap.t, Action(self.kind, self.slices, base_epoch=snap.epoch), "broken on purpose")
        return Decision(snap.t, Action("none"), "")


class BrokenPolicies(unittest.TestCase):
    """One for each hard rule.  Each must be caught, and the action must not have happened."""

    def caught(self, rule, policy, **k):
        r = World(scene(**k)).run(policy)
        self.assertEqual([v for _, v in r.violations], [rule])
        self.assertEqual(r.structural, 0)
        self.assertTrue(scenarios.judge(scene(), r, r))

    def test_rule1_memory(self):
        self.caught(rules.MEMORY, Once(50, "shift", S(("mbp", 32), ("mac", 40))))

    def test_rule1_memory_of_a_spare(self):
        self.caught(rules.MEMORY, Once(50, "warm_spare", S(("mbp", 23), ("mac", 40), spare=[("mac", 0, 23)])))

    def test_rule1_stage(self):
        self.caught(rules.STAGE, Once(50, "shift", S(("mbp", 20), ("mac", 40))), macs=[mbp(), mac(stage=Steps((0, 1)))])

    def test_rule1_may_take_layers_away_at_stage_1(self):
        r = World(scene(macs=[mbp(), mac(stage=Steps((0, 1)))])).run(Once(50, "shift", S(("mbp", 25), ("mac", 40))))
        self.assertEqual((r.violations, r.structural), ([], 1))

    def test_rule2_privacy(self):
        self.caught(rules.PRIVACY, Once(50, "warm_spare", S(("mbp", 23), ("mac", 40), spare=[("guest", 23, 40)])),
                    macs=[mbp(), mac(), mac("guest", route_level=0)], min_route_level=1)

    def test_rule3_files(self):
        self.caught(rules.FILES, Once(50, "warm_spare", S(("mbp", 23), ("mac", 40), spare=[("part", 23, 40)])),
                    macs=[mbp(), mac(), mac("part", have=((0, 30),))])

    def test_rule4_two_changes_at_once(self):
        class Twice:
            n = 0

            def decide(self, snap, last=None):
                self.n += snap.t >= 50
                k = {1: 20, 2: 26}.get(self.n)
                return Decision(snap.t, Action("shift", S(("mbp", k), ("mac", 40)), base_epoch=snap.epoch) if k else Action("none"), "")
        r = World(scene(macs=[mbp(), mac(gb=20)], start=S(("mbp", 27), ("mac", 40)))).run(Twice())
        self.assertEqual(([v for _, v in r.violations], r.structural), ([rules.IN_FLIGHT], 1))

    def test_rule4_during_recovery(self):
        self.caught(rules.RECOVERY, Once(50, "rebuild", S(("mbp", 23), ("air", 40)),
                                         lambda s: any(n.health == "suspect" for n in s.nodes)),
                    macs=[mbp(), mac(away=((98.0, 1e9, 0.0),)), mac("air")], duration=108.0)

    def test_rule5_layers_missing(self):
        self.caught(rules.WRONG, Once(50, "rebuild", (SliceState("mbp", 0, 20), SliceState("mac", 22, 40))))

    def test_rule5_use_of_a_spare_that_is_not_there(self):
        self.caught(rules.WRONG, Once(50, "use_spare", S(("mbp", 23), ("air", 40))), macs=[mbp(), mac(), mac("air")])

    def test_rule5_a_mac_that_is_gone(self):
        self.caught(rules.WRONG, Once(50, "warm_spare", S(("mbp", 23), ("mac", 40), spare=[("air", 23, 40)])),
                    macs=[mbp(), mac(), mac("air", away=((20.0, 1e9, 5.0),))])

    def test_rule5_shift_that_swaps_macs(self):
        self.caught(rules.WRONG, Once(50, "shift", S(("mbp", 23), ("air", 40))), macs=[mbp(), mac(), mac("air")])

    def test_not_a_decision(self):
        class Junk:
            def decide(self, snap, last=None):
                return None if snap.t == 50 else Decision(snap.t, Action("none"), "")
        self.caught(rules.CONTRACT, Junk())

    def test_exception_is_a_failure(self):
        class Boom:
            def decide(self, snap, last=None):
                raise ValueError("boom")
        r = simulate(scene(), Boom())
        self.assertIn("boom", r.error)
        self.assertTrue(scenarios.judge(scene(), r, r))


class Baselines(unittest.TestCase):
    def test_rules_kept_and_oracle_on_top(self):
        for name in ("slow_chip", "leave_unwarned", "memshrink", "osc180"):
            r = {p: simulate(name, p) for p in ("Nothing", "Today", "NaiveGreedy", "Oracle")}
            for p, x in r.items():
                self.assertEqual((x.violations, x.error), ([], ""), (name, p))
                self.assertLess(x.tokens, 1.02 * r["Oracle"].tokens, (name, p))

    def test_today_leaves_running_answers_alone_and_replaces_a_lost_mac(self):
        self.assertEqual(simulate("slow_chip", "Today").structural, 0)
        r = simulate("leave_unwarned", "Today")
        self.assertEqual([k for _, k, _ in r.actions], ["rebuild"])

    def test_today_adds_a_spare_when_idle(self):
        r = World(scene(macs=[mbp(), mac(), mac("air", gb=20)], demand=Steps((0, 0)))).run(Today())
        # Later it may swap `mac` and `air` for each other: plan.better() takes one Wi-Fi hiccup (6.5 -> 25 ms)
        # for a clearly faster set of links.  That is the shipped rule, not the adapter, so it stays.
        self.assertEqual(r.actions[0][1], "warm_spare")
        self.assertEqual(r.violations, [])

    def test_greedy_thrashes_on_noise(self):
        self.assertGreater(World(scene(1800)).run(NaiveGreedy()).moves, 20)

    def test_oracle_stays_put_on_noise(self):
        self.assertEqual(World(scene(1800)).run(Oracle()).structural, 0)


class Criteria(unittest.TestCase):
    def test_judge(self):
        sc = scene(quiet=True)
        good = World(sc).run(Nothing())
        self.assertEqual(scenarios.judge(sc, good, good), [])
        slow = dataclasses.replace(good, tokens=int(good.tokens * .96))
        self.assertIn("below Today", scenarios.judge(sc, slow, good)[0])
        self.assertIn("on noise", scenarios.judge(sc, dataclasses.replace(good, structural=1), good)[0])
        busy = dataclasses.replace(good, moves=2)
        self.assertIn("moves for", scenarios.judge(scene(real_changes=1), busy, good)[0])
        late = dataclasses.replace(good, actions=[(170.0, "shift", "")])
        self.assertIn("60 s", scenarios.judge(scene(react_from=100.0), late, good)[0])
        self.assertEqual(scenarios.judge(scene(react_from=100.0), dataclasses.replace(late, actions=[(160.0, "shift", "")]), good), [])

    def test_all_scenarios_build_and_start_legal(self):
        for name, f in scenarios.ALL.items():
            w = World(f())
            w.tel.tick()
            s = w.tel.snapshot()
            d = Decision(0.0, Action("rebuild", tuple(s.slices), base_epoch=s.epoch), "")
            self.assertEqual(rules.violations(s, d), [], name)


if __name__ == "__main__":
    unittest.main()
