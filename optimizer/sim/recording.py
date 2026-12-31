"""The real recording, and the simulator checked against it.

    python3 -m optimizer.sim.recording

ANSWER LENGTHS.  They are exactly recoverable, not just approximately.  Run r gives conversation i
prompt (i + r) % 8, and the timing block belongs to conversation 0, so `steps` over r gives every
prompt's length: steps is one less than the tokens sampled, and an answer that stops by itself
samples one token more (the stop token) than it reports.  The sums reproduce `tokens` in 499 of
500 runs (run 0 gave 304 for 301).

TWO MODELS.
  plain   service = the run's own engine_ms, delay = its own link_and_framing_ms.  Fits when four
          answers are in flight, and is up to 15% too fast on runs whose answers end at different
          times: with one or two conversations left the real chain takes 30 to 36 ms a step, not 24.
  wake    the same, plus: a GPU that sat idle is slower on its next step (chain.Wake), unless another
          job keeps it awake.  The same term explains why slice 0 got slower (7.8 -> 9.3 ms) while the
          heavy job ran on the OTHER Mac: it waited longer between steps.  That is not contention.

WHAT IS FITTED, all on clean runs 1 to 99 and never on wall_s of any run: OVERHEAD_MS (time a slice is
taken beyond engine_ms), PREFILL_STEPS (prompt cost, from first_token_s), and the wake term with the
idle-free speed of slice 0 (from the round trips of conversation 0, runs with prompt mix 3 to 7).
Caution: in mixes 3 to 7 conversation 0 is the last to finish, so there wall_s is nearly its round
trips by another name.  Held out: mixes 0 to 2 of the clean stretch, everything heavy and light.
"""
import json
import os
from math import exp
from statistics import mean, median

from .chain import NO_WAKE, Wake, batch, bound_rate, mva_rate

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bench-500-with-training.json")
STRETCHES = (("clean", 1, 225), ("heavy", 226, 352), ("light", 378, 500))      # [first, last) run
STEPS = 128


def load():
    with open(PATH) as f:
        return json.load(f)


def answer_steps(rows):
    """prompt index -> passes through the chain (tokens sampled)"""
    out = {}
    for r in rows[1:]:
        out.setdefault(r["run"] % 8, set()).add(r["timing"][0]["steps"] + 1)
    assert all(len(v) == 1 for v in out.values()), out
    return {k: v.pop() for k, v in out.items()}


def reported(steps):
    return steps if steps == STEPS else steps - 1


def lengths(run, steps):
    return [steps[(i + run) % 8] for i in range(4)]


def calibrate(rows, steps, upto=100):
    full = [r for r in rows[1:upto] if r["tokens"] == 4 * STEPS]
    over = median(1000.0 / r["aggregate_tok_s"] - max(t["engine_ms"] for t in r["timing"]) for r in full)
    # first_token_s in the file is the third of four sorted values; find the prompt cost that gives it
    best = None
    for k in range(10, 100):
        p = k / 10.0
        e = median(plain(r, steps, over, p)[1] - r["first_token_s"] for r in rows[1:upto])
        if best is None or abs(e) < abs(best[0]):
            best = (e, p)
    return over, best[1]


def plain(row, steps, over_ms, prefill_steps):
    """-> (wall_s, first_token_s as the bench reports it)"""
    s = [(t["engine_ms"] + over_ms) / 1e3 for t in row["timing"]]
    z = [t["link_and_framing_ms"] / 1e3 for t in row["timing"]]
    wall, first, _ = batch(s, z, lengths(row["run"], steps), [x * prefill_steps for x in s])
    return wall, sorted(first)[2]


def with_wake(s1_ms, z_ms, run, steps, c, awake1):
    """One run under the wake model: slice 1's service time, both delays -> batch() result."""
    s = [(c["b0"] + c["over"]) / 1e3, (s1_ms + c["over"]) / 1e3]
    w = Wake(c["most"] / 1e3, c["tau"] / 1e3)
    return batch(s, [z_ms[0] / 1e3, z_ms[1] / 1e3], lengths(run, steps), [x * c["prefill"] for x in s],
                 wakes=[w, NO_WAKE if awake1 else w])


def fit_wake(rows, steps, over, prefill, upto=100):
    med = lambda m, g: median(g(r) for r in rows[1:upto] if r["run"] % 8 == m)         # noqa: E731
    rt = {m: med(m, lambda r: sum(t["round_trip_ms"] for t in r["timing"])) for m in (3, 5, 6, 7)}
    eng0 = med(3, lambda r: r["timing"][0]["engine_ms"])
    s1 = med(3, lambda r: r["timing"][1]["engine_ms"])
    z = [med(3, lambda r, s=s: r["timing"][s]["link_and_framing_ms"]) for s in (0, 1)]
    best = None
    for most in [x / 2 for x in range(0, 25)]:
        for tau in (2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 30):
            # slice 0 waits (s1 - eng0) between steps at full load and shows eng0 there
            b0 = eng0 - most * (1 - exp(-(s1 - eng0) / tau))
            c = dict(over=over, prefill=prefill, most=most, tau=tau, b0=b0)
            err = 0.0
            for m in rt:
                _, f, l = with_wake(s1, z, m, steps, c, False)
                err += ((l[0] - f[0]) / (STEPS - 1) * 1e3 / rt[m] - 1) ** 2
            if best is None or err < best[0]:
                best = (err, c)
    return best[1]


def saturated_s1(rows, i):
    """Slice 1's service time around run i: its own engine_ms if conversation 0 finished while the
    slice was still saturated (mixes 0 to 5), else the mean of the nearest such runs."""
    ok = [j for j in range(max(1, i - 3), min(len(rows), i + 4)) if j % 8 <= 5]
    d = min(abs(j - i) for j in ok)
    return mean(rows[j]["timing"][1]["engine_ms"] for j in ok if abs(j - i) == d)


def constants():
    rows = load()["rows"]
    steps = answer_steps(rows)
    return fit_wake(rows, steps, *calibrate(rows, steps))


def validate():
    rows = load()["rows"]
    steps = answer_steps(rows)
    over, pre = calibrate(rows, steps)
    c = fit_wake(rows, steps, over, pre)
    out = dict(constants=c, steps=steps, stretches=[])
    for name, a, b in STRETCHES:
        R = rows[a:b]
        z = [median(r["timing"][s]["link_and_framing_ms"] for r in R if r["run"] % 8 in (3, 4)) for s in (0, 1)]
        # Wi-Fi: about one run in 50 had 20 to 40 ms instead of 6.5 for seconds on end, so a run's own link time
        # counts when it is that far off; otherwise the median (it reads too low when few answers are left)
        own = lambda r: max(z[1], r["timing"][1]["link_and_framing_ms"])               # noqa: E731
        P = [with_wake(saturated_s1(rows, r["run"]), (z[0], own(r)), r["run"], steps, c, name != "clean") for r in R]
        pw = [p[0] for p in P]
        pp = [plain(r, steps, over, pre)[0] for r in R]
        tok, wall = sum(r["tokens"] for r in R), sum(r["wall_s"] for r in R)
        rate = tok / wall
        eng = [mean(r["timing"][s]["engine_ms"] for r in R) / 1e3 for s in (0, 1)]
        held = [i for i, r in enumerate(R) if name != "clean" or r["run"] % 8 <= 2]
        errs = sorted(p / r["wall_s"] - 1 for p, r in zip(pw, R))
        q = lambda x: errs[int(x * (len(errs) - 1))]                                   # noqa: E731
        full = [r["aggregate_tok_s"] for r in R if r["tokens"] == 4 * STEPS]
        out["stretches"].append(dict(
            name=name, runs=len(R), measured=rate, plain=tok / sum(pp), wake=tok / sum(pw),
            held_out=sum(R[i]["wall_s"] for i in held) / sum(pw[i] for i in held) - 1,
            plain_by_mix=[sum(r["wall_s"] for r in R if r["run"] % 8 == m)
                          / sum(p for p, r in zip(pp, R) if r["run"] % 8 == m) - 1 for m in range(8)],
            wake_by_mix=[sum(r["wall_s"] for r in R if r["run"] % 8 == m)
                         / sum(p for p, r in zip(pw, R) if r["run"] % 8 == m) - 1 for m in range(8)],
            mva=mva_rate(eng, sum(z) / 1e3, 4), full_load=bound_rate([e + over / 1e3 for e in eng], sum(z) / 1e3, 4),
            measured_full=mean(full), run_err_p5=q(.05), run_err_p50=q(.5), run_err_p95=q(.95)))
    return out


def contention():
    """The recording as conditions over real time, for the Mac that had the training job.  Slice 0's own
    rise is left out: it is idling, which the simulator produces by itself.  -> dict(slow=[(t, factor)],
    end, ms (idle-free ms per layer of both Macs), changes=[start of heavy, its end, start of light])"""
    rows = load()["rows"]
    base = median(r["timing"][1]["engine_ms"] for r in rows[1:225] if r["run"] % 8 in (3, 4))
    c = constants()
    t, slow, at = 0.0, [], {}
    for r in rows[1:]:                                       # run 0 is the cold start
        slow.append((t, saturated_s1(rows, r["run"]) / base))
        at[r["run"]] = t
        t += r["wall_s"]
    return dict(slow=slow, end=t, ms=(c["b0"] / 20, base / 20), changes=[at[k] for k in (226, 352, 378)])


def clean_noise():
    """How much a quiet Mac and quiet Wi-Fi vary from one 5 s run to the next: (service factors, delay
    factors), median 1, from the clean stretch.  Includes the Wi-Fi's bad moments."""
    R = [r for r in load()["rows"][1:225] if r["run"] % 8 <= 5]
    s = [r["timing"][1]["engine_ms"] for r in R]
    z = [r["timing"][1]["link_and_framing_ms"] for r in R]
    return [x / median(s) for x in s], [x / median(z) for x in z]


def main():
    v = validate()
    c = v["constants"]
    print("answer steps by prompt: %s" % v["steps"])
    print("fitted: overhead %.2f ms, prompt %.1f steps, wake up to %.1f ms (tau %.0f ms), slice 0 without idling %.2f ms" % (
        c["over"], c["prefill"], c["most"], c["tau"], c["b0"]))
    print("tokens / wall_s, error against measured")
    for s in v["stretches"]:
        e = lambda x: "%6.1f (%+.1f%%)" % (x, 100 * (x / s["measured"] - 1))           # noqa: E731
        print("%-6s %3d runs  measured %5.1f | wake model %s, held-out runs %+.1f%% | plain %s | MVA C=4 %s" % (
            s["name"], s["runs"], s["measured"], e(s["wake"]), 100 * s["held_out"], e(s["plain"]), e(s["mva"])))
        print("       wall_s error per run, wake model: p5 %+.1f%% p50 %+.1f%% p95 %+.1f%%;  four in flight: measured %.1f, 1/max(s) %.1f" % (
            100 * s["run_err_p5"], 100 * s["run_err_p50"], 100 * s["run_err_p95"], s["measured_full"], s["full_load"]))
        print("       rate error by prompt mix 0-7: wake %s | plain %s" % tuple(
            " ".join("%+.0f" % (100 * x) for x in s[k]) for k in ("wake_by_mix", "plain_by_mix")))


if __name__ == "__main__":
    main()
