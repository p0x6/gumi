"""Does a policy still pass when the physics is not what one recording suggested?

    python3 -m optimizer.sim.robust [--policy optimizer.engine:Optimizer] [--scenario two_busy,replay]
                                    [--seeds 100,101,102] [--jobs 2]

Only the simulator's truth changes: how much slower a step is after its GPU idled, and how fast that sets
in.  The policy is not told and has no such constant to adjust.  Judged by the same criteria as always.
Seeds 0 to 3 were looked at while the policy was written; HELD_OUT were not.
"""
import argparse
import multiprocessing
import sys

from . import scenarios
from .run import simulate

VARIANTS = {"as recorded": (1, 1), "no effect": (0, 1), "half": (0.5, 1), "double": (2, 1),
            "sets in 3x slower": (1, 3), "sets in 3x faster": (1, 0.33)}
SCENARIOS = ("two_busy", "replay", "osc600", "noise8h", "train13", "train_onoff")
HELD_OUT = (100, 101, 102)


def job(a):
    name, variant, seed, policy = a
    wake, tau = VARIANTS[variant]
    today = simulate(name, "Today", seed, wake=wake, tau=tau)
    r = simulate(name, policy, seed, wake=wake, tau=tau)
    sc = scenarios.ALL[name]()
    first = next((t - sc.react_from for t, k, _ in r.actions if sc.react_from is not None and t > sc.react_from), None)
    return a, r.tokens / max(1, today.tokens), r, scenarios.judge(sc, r, today), first


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="optimizer.engine:Optimizer")
    ap.add_argument("--scenario", default=",".join(SCENARIOS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default=",".join(map(str, HELD_OUT)))
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args(argv)
    names = list(scenarios.ALL) if a.scenario == "all" else a.scenario.split(",")
    jobs = [(n, v, int(s), a.policy) for n in names for v in a.variants.split(",") for s in a.seeds.split(",")]
    failed = 0
    with multiprocessing.Pool(a.jobs) as pool:
        for (n, v, s, _), ratio, r, bad, first in pool.imap(job, jobs):
            failed += bool(bad)
            print("%-14s %-18s seed %-4d vs Today %6.1f%%  moves/acts %d/%-3d pause %5.1f s  %s%s" % (
                n, v, s, 100 * ratio, r.moves, r.structural, r.worst_pause_s,
                "" if first is None else "first move after %.0f s  " % first, "; ".join(bad) or "pass"), flush=True)
    print("%d of %d runs pass" % (len(jobs) - failed, len(jobs)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
