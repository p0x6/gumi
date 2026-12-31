"""Judge a policy.

    python3 -m optimizer.sim.run --policy optimizer.engine:Optimizer [--scenario replay,bursts] [--seed 0]
                                 [--jobs 2] [--actions] [--twice]
    python3 -m optimizer.sim.run --baselines          all four baselines

Today and Oracle always run alongside.  --twice runs the policy twice and fails it if the results differ.
Exit code 1 if any scenario fails.
"""
import argparse
import importlib
import multiprocessing
import sys
import time

from . import scenarios
from .world import PolicyError, World

BASE = {n: "optimizer.sim.baselines:" + n for n in ("Nothing", "Today", "NaiveGreedy", "Oracle")}


def make(spec):
    mod, _, cls = BASE.get(spec, spec).partition(":")
    return getattr(importlib.import_module(mod), cls)()


def simulate(scenario, policy, seed=0, log_only=False, **physics):
    """scenario: name or Scenario, policy: spec or object -> Result (never raises for a policy's fault).
    physics: World's wake and tau.  log_only: proposals are recorded, never carried out."""
    sc = scenarios.ALL[scenario]() if isinstance(scenario, str) else scenario
    if policy == "Oracle":
        from .baselines import Nothing, Oracle
        runs = [World(sc, seed, **physics).run(p) for p in [Oracle(x) for x in Oracle.RELUCTANCE] + [Nothing()]]
        best = max(runs, key=lambda r: r.tokens)
        best.policy = "Oracle"
        return best
    try:
        pol = make(policy) if isinstance(policy, str) else policy
        w = World(sc, seed, **physics)
        w.log_only = log_only
        return w.run(pol)
    except PolicyError as e:
        return e.res


def _job(a):
    t = time.perf_counter()
    r = simulate(*a)
    return a, r, time.perf_counter() - t


def table(name, specs, results, twice=()):
    sc = scenarios.ALL[name]()
    today, oracle = results[(name, "Today")], results[(name, "Oracle")]
    out, ok = [], True
    for spec in specs:
        r = results[(name, spec)]
        bad = scenarios.judge(sc, r, today)
        if (name, spec) in twice and twice[(name, spec)] != r:
            bad.append("not deterministic")
        bound = spec.split(":")[-1] == "Oracle"         # a yardstick, not a candidate: it may move as it likes
        ok &= bound or not bad
        out.append("%-13s %-12s %9d %7.1f%% %7.1f%% %5d/%-4d %7.1f %7.0f %8.0f %6.0f %5d  %s" % (
            name, spec.split(":")[-1], r.tokens, 100.0 * r.tokens / max(1, today.tokens), 100.0 * r.tokens / max(1, oracle.tokens),
            r.moves, r.structural, r.worst_pause_s, r.outage_s, r.owner_gpu_s, r.over_budget_s, len(r.violations),
            "(bound)" if bound and not r.violations and not r.error else "pass" if not bad else "FAIL: " + "; ".join(bad)))
    return out, ok


HEAD = "%-13s %-12s %9s %8s %8s %10s %7s %7s %8s %6s %5s  %s" % (
    "scenario", "policy", "tokens", "vs Today", "vs Oracle", "moves/acts", "pause s", "down s", "owner s", "over s", "viol.", "verdict")
NOTE = """moves/acts: changes of who computes / all structural actions. pause: longest wait of one user for a token.
down: chain standing still, summed. owner: our GPU seconds on Macs whose owner was using theirs.
over: Mac-seconds above an owner's memory budget (before the guard took it back)."""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", action="append", default=[])
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--scenario", default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--actions", action="store_true", help="also print what was done and when")
    ap.add_argument("--twice", action="store_true")
    a = ap.parse_args(argv)
    specs = (list(BASE) if a.baselines else []) + a.policy
    if not specs:
        ap.error("--policy module:Class or --baselines")
    for s in specs:
        make(s)                                         # a bad name should fail here, not in a worker
    names = list(scenarios.ALL) if a.scenario == "all" else a.scenario.split(",")
    for n in names:
        if n not in scenarios.ALL:
            ap.error("no scenario %r; there are: %s" % (n, ", ".join(scenarios.ALL)))
    jobs = [(n, s, a.seed) for n in names for s in dict.fromkeys(specs + ["Today", "Oracle"])]
    again = [(n, s, a.seed) for n in names for s in specs] if a.twice else []
    results, twice, ok = {}, {}, True
    print(HEAD, flush=True)
    waiting = list(names)
    with multiprocessing.Pool(max(1, a.jobs)) as pool:
        for k, (job, r, dt) in enumerate(pool.imap(_job, jobs + again)):
            (results if k < len(jobs) else twice)[job[:2]] = r
            while waiting and all((waiting[0], j[1]) in results for j in jobs if j[0] == waiting[0]) and not again:
                ok &= show(waiting.pop(0), specs, results, twice, a.actions)
    for n in waiting:
        ok &= show(n, specs, results, twice, a.actions)
    print(NOTE)
    return 0 if ok else 1


def show(name, specs, results, twice, actions):
    lines, ok = table(name, specs, results, twice)
    print("\n".join(lines), flush=True)
    if actions:
        for s in specs:
            r = results[(name, s)]
            for t, k, x in r.actions[:40]:
                print("    %-12s %7.0f s  %-10s %s" % (s.split(":")[-1], t, k, x))
            for t, x in r.reflexes[:20]:
                print("    %-12s %7.0f s  (%s)" % (s.split(":")[-1], t, x))
            for t, x in r.violations[:10]:
                print("    %-12s %7.0f s  RULE BROKEN: %s" % (s.split(":")[-1], t, x))
    return ok


if __name__ == "__main__":
    sys.exit(main())
