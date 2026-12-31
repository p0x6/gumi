#!/usr/bin/env python3
"""Which warning signs actually come before a Mac leaves? (from the live log)

Reads the file written by signals_live.py and, for each warning sign, reports:

  - the share of departures it preceded within 5 s, 30 s, 2 min and 10 min
  - the share where it gave enough notice to act on (default: at least 5 s)
  - the median notice, counted from the last time the sign fired before leaving
  - false alarms per day: times it fired with no departure in the next 10 min

then names the single sign and the simple pair of signs with the best balance
of departures caught against false alarms.

A departure is: the Mac going to sleep or shutting down (a hole in the log),
or losing its network route for 10 s or more while awake. Brief wake-ups with
the display still off (macOS waking itself for housekeeping) count as part of
the time away, not as a return.

    python3 signals_analyze.py                    newest log in ~/gumi-results
    python3 signals_analyze.py path/to/log.jsonl
    python3 signals_analyze.py --demo             made-up data, to see the output

Uses only the Python standard library.
"""
import argparse
import bisect
import glob
import itertools
import json
import os
import random
import sys
import time

from signals_common import fmt_dur, median, save_json

WINDOWS = (5, 30, 120, 600)
SIGNS = {
    "ac_unplug":     "power adapter unplugged",
    "display_sleep": "display went to sleep",
    "screen_lock":   "screen locked",
    "lid_closed":    "lid closed (seen while still awake)",
    "monitor_gone":  "external monitor unplugged",
    "idle_1min":     "no input for 1 minute",
    "idle_5min":     "no input for 5 minutes",
    "battery_low":   "battery fell to 10% on battery power",
    "wifi_weak":     "Wi-Fi signal fell below -75 dBm",
    "net_change":    "network interface or address changed",
    "mem_pressure":  "memory pressure rose above normal",
}


# ----------------------------------------------------------------- loading

def read_lines(paths):
    lines, bad = [], 0
    for p in paths:
        with open(p, errors="replace") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    lines.append(json.loads(raw))
                except ValueError:
                    bad += 1                # a half-written last line after a power cut
    return lines, bad


def build_segments(lines, gap_after=30.0):
    """Cut the log into stretches of continuous logging.

    Each segment: start, end, recs [(t, state)], end_kind:
      sleep     the Mac slept
      shutdown  the logger stopped and the next start shows a different boot time
      hole      the logger was stopped or held up; we do not know what happened
      eof       the log ends here
    """
    segs, cur = [], None
    boot_t, stop_sig = None, "none"

    def close(kind, end=None):
        nonlocal cur
        if cur is not None and cur["recs"]:
            cur["end"] = end if end is not None else cur["recs"][-1][0]
            cur["end"] = max(cur["end"], cur["recs"][-1][0])
            cur["end_kind"] = kind
            segs.append(cur)
        cur = None

    for ln in lines:
        typ = ln.get("type")
        if typ == "start":
            new_boot = ln.get("boot_t")
            if cur is not None:
                rebooted = (boot_t is not None and new_boot is not None and abs(new_boot - boot_t) > 60)
                close("shutdown" if rebooted and stop_sig != "SIGINT" else "hole")
            boot_t, stop_sig = new_boot, "none"
        elif typ == "stop":
            stop_sig = ln.get("signal") or "none"
        elif typ == "gap":
            close("sleep" if ln.get("kind") == "sleep" else "hole", ln.get("last_t"))
        elif typ in ("change", "hb") and "t" in ln and isinstance(ln.get("s"), dict):
            if cur is not None and cur["recs"] and ln["t"] - cur["recs"][-1][0] > gap_after:
                close("hole")               # lines missing with no explanation
            if cur is None:
                cur = {"start": ln["t"], "recs": []}
            cur["recs"].append((ln["t"], ln["s"]))
    close("eof")
    return segs


def mark_dark_wakes(segs, min_awake=60.0):
    """A short stretch between two sleeps with the display never on is the Mac
    waking itself, not the user coming back."""
    for i, s in enumerate(segs):
        after_sleep = i > 0 and segs[i - 1]["end_kind"] == "sleep"
        short = s["end"] - s["start"] < min_awake
        display_on = any(st.get("display_asleep") is False for _, st in s["recs"])
        user_seen = any(st.get("idle_s") is not None and st["idle_s"] < 5 for _, st in s["recs"])
        s["dark"] = bool(after_sleep and short and s["end_kind"] == "sleep" and not display_on and not user_seen)
    return segs


def find_departures(segs, net_loss_min=10.0):
    """Returns (departures, covered_seconds). Each departure: t, kind, since
    (start of the awake stretch it ended), away_s (None if unknown)."""
    deps = []
    real = [s for s in segs if not s["dark"]]
    for s in real:
        if s["end_kind"] in ("sleep", "shutdown"):
            away, known = None, True
            for nxt in segs[segs.index(s) + 1:]:
                if not nxt["dark"]:
                    away = nxt["start"] - s["end"] if known else None
                    break
                if nxt["end_kind"] not in ("sleep", "shutdown"):
                    known = False
            deps.append({"t": s["end"], "kind": s["end_kind"], "since": s["start"], "away_s": away})
        down_at = None
        for (t0, a), (t1, b) in zip(s["recs"], s["recs"][1:]):
            if a.get("net_up") is True and b.get("net_up") is False:
                down_at = t1
            elif down_at is not None and b.get("net_up") is True:
                if t1 - down_at >= net_loss_min:
                    deps.append({"t": down_at, "kind": "network", "since": s["start"], "away_s": t1 - down_at})
                down_at = None
        if down_at is not None and s["end"] - down_at >= net_loss_min:
            deps.append({"t": down_at, "kind": "network", "since": s["start"], "away_s": None})
    deps.sort(key=lambda d: d["t"])
    covered = 0.0
    for i, s in enumerate(segs):
        covered += s["end"] - s["start"]
        if s["end_kind"] in ("sleep", "shutdown") and i + 1 < len(segs):
            covered += max(0.0, segs[i + 1]["start"] - s["end"])
    return deps, covered


def find_firings(segs):
    """Times each warning sign fired: a change between two consecutive readings
    in the same awake stretch. Changes that happened while asleep do not count."""
    fired = {k: [] for k in SIGNS}
    for s in segs:
        if s["dark"]:
            continue
        for (_, a), (t, b) in zip(s["recs"], s["recs"][1:]):
            def went(key, frm, to):
                return a.get(key) is frm and b.get(key) is to

            def crossed_up(key, mark):
                return a.get(key) is not None and b.get(key) is not None and a[key] < mark <= b[key]

            if went("ac", True, False):
                fired["ac_unplug"].append(t)
            if went("display_asleep", False, True):
                fired["display_sleep"].append(t)
            if went("locked", False, True):
                fired["screen_lock"].append(t)
            if went("lid_closed", False, True):
                fired["lid_closed"].append(t)
            if (a.get("ext_displays") is not None and b.get("ext_displays") is not None
                    and b["ext_displays"] < a["ext_displays"]):
                fired["monitor_gone"].append(t)
            if crossed_up("idle_s", 60):
                fired["idle_1min"].append(t)
            if crossed_up("idle_s", 300):
                fired["idle_5min"].append(t)
            if (b.get("ac") is False and a.get("batt_pct") is not None and b.get("batt_pct") is not None
                    and a["batt_pct"] > 10 >= b["batt_pct"]):
                fired["battery_low"].append(t)
            if (a.get("wifi_rssi") is not None and b.get("wifi_rssi") is not None
                    and a["wifi_rssi"] >= -75 > b["wifi_rssi"]):
                fired["wifi_weak"].append(t)
            if a.get("net_up") and b.get("net_up") and (a.get("net_if") != b.get("net_if")
                                                        or a.get("net_gen") != b.get("net_gen")):
                fired["net_change"].append(t)
            if a.get("mem") is not None and b.get("mem") is not None and b["mem"] > a["mem"] >= 1:
                fired["mem_pressure"].append(t)
    return fired


# ---------------------------------------------------------------- scoring

def evaluate(firings, deps, days, horizon=600.0, need_lead=5.0):
    """Score one sign (a sorted list of firing times) against the departures."""
    firings = sorted(firings)
    dep_times = [d["t"] for d in deps]
    hits = {w: 0 for w in WINDOWS}
    noticed, leads = 0, []
    for d in deps:
        lo = max(d["t"] - horizon, d["since"])
        i, j = bisect.bisect_left(firings, lo), bisect.bisect_right(firings, d["t"])
        if i >= j:
            continue
        last_lead = d["t"] - firings[j - 1]
        leads.append(last_lead)
        for w in WINDOWS:
            if last_lead <= w:
                hits[w] += 1
        if d["t"] - firings[i] >= need_lead:      # the earliest firing in the window gave enough notice
            noticed += 1
    false = 0
    for f in firings:
        k = bisect.bisect_left(dep_times, f)
        if k >= len(dep_times) or dep_times[k] - f > horizon:
            false += 1
    n = len(deps)
    recall = noticed / n if n else 0.0
    precision = (len(firings) - false) / len(firings) if firings else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {
        "fired": len(firings),
        "recall": {str(w): (hits[w] / n if n else None) for w in WINDOWS},
        "recall_with_notice": recall if n else None,
        "median_lead_s": median(leads),
        "false_alarms": false,
        "false_alarms_per_day": (false / days) if days > 0 else None,
        "precision": precision if firings else None,
        "score": f1,
    }


def both_within(a, b, within=60.0):
    """Fires when one sign fires and the other fired in the previous `within` seconds."""
    a, b, out = sorted(a), sorted(b), []
    for x, other in ((a, b), (b, a)):
        for t in x:
            i = bisect.bisect_left(other, t - within)
            if i < len(other) and other[i] <= t:
                out.append(t)
    return sorted(set(out))


def analyze(lines, horizon=600.0, need_lead=5.0, net_loss_min=10.0, min_awake=60.0):
    segs = mark_dark_wakes(build_segments(lines), min_awake)
    deps, covered = find_departures(segs, net_loss_min)
    days = covered / 86400.0
    fired = find_firings(segs)
    singles = {k: evaluate(v, deps, days, horizon, need_lead) for k, v in fired.items()}
    combos = {}
    for a, b in itertools.combinations(SIGNS, 2):
        if not fired[a] or not fired[b]:
            continue
        combos[f"{a} OR {b}"] = evaluate(sorted(fired[a] + fired[b]), deps, days, horizon, need_lead)
        combos[f"{a} AND {b}"] = evaluate(both_within(fired[a], fired[b]), deps, days, horizon, need_lead)

    def best(table):
        ranked = sorted(table.items(), key=lambda kv: (-kv[1]["score"], kv[1]["false_alarms"]))
        return ranked[0][0] if ranked and ranked[0][1]["score"] > 0 else None

    real = [s for s in segs if not s["dark"]]
    awake = [s["end"] - s["start"] for s in real if s["end_kind"] in ("sleep", "shutdown")]
    return {
        "days_covered": days,
        "departures": len(deps),
        "departures_by_kind": {k: sum(1 for d in deps if d["kind"] == k) for k in ("sleep", "shutdown", "network")},
        "departures_per_day": (len(deps) / days) if days > 0 else None,
        "self_wakes_ignored": sum(1 for s in segs if s["dark"]),
        "holes_in_log": sum(1 for s in segs if s["end_kind"] == "hole"),
        "median_awake_s": median(awake),
        "median_away_s": median([d["away_s"] for d in deps if d["away_s"] is not None]),
        "horizon_s": horizon, "need_lead_s": need_lead,
        "signs": singles, "combinations": combos,
        "best_single": best(singles), "best_combination": best(combos),
        "departure_list": deps,
    }


# ----------------------------------------------------------------- report

def pct(x):
    return "  n/a" if x is None else f"{100 * x:4.0f}%"


def row(name, r):
    lead = "n/a" if r["median_lead_s"] is None else fmt_dur(r["median_lead_s"])
    fa = "n/a" if r["false_alarms_per_day"] is None else f"{r['false_alarms_per_day']:.1f}"
    return (f"  {name:<30} {pct(r['recall']['5'])} {pct(r['recall']['30'])} {pct(r['recall']['120'])} "
            f"{pct(r['recall']['600'])}   {pct(r['recall_with_notice'])}   {lead:>8}   {fa:>7}")


def print_report(res):
    n = res["departures"]
    k = res["departures_by_kind"]
    print(f"\nLive log: {res['days_covered']:.1f} days covered, {n} departures "
          f"({k['sleep']} sleep, {k['shutdown']} shutdown, {k['network']} network loss)")
    if res["departures_per_day"] is not None:
        print(f"  {res['departures_per_day']:.1f} departures per day; median time up {fmt_dur(res['median_awake_s'])}, "
              f"median time away {fmt_dur(res['median_away_s'])}")
    if res["self_wakes_ignored"]:
        print(f"  {res['self_wakes_ignored']} brief wake-ups with the display off were counted as time away")
    if res["holes_in_log"]:
        print(f"  {res['holes_in_log']} holes where the logger was not running (left out of the counts)")
    if n == 0:
        print("\nNo departures in this log yet. Leave the logger running across a few sleeps and try again.")
        return
    if n < 20:
        print(f"  Caution: only {n} departures. Treat the percentages as rough until there are 20 or more.")
    nl = res["need_lead_s"]
    print(f"\nShare of departures each sign came before (and how long before)")
    print(f"  {'sign':<30} {'5 s':>5} {'30 s':>5} {'2 min':>5} {'10min':>5}   {'>=' + format(nl, 'g') + 's':>5}   "
          f"{'median':>8}   {'false':>7}")
    print(f"  {'':<30} {'':>5} {'':>5} {'':>5} {'':>5}   {'ahead':>5}   {'notice':>8}   {'per day':>7}")
    for name in SIGNS:
        r = res["signs"][name]
        if r["fired"] == 0:
            print(f"  {name:<30} never fired")
        else:
            print(row(name, r))
    print("  (5 s .. 10 min: the sign last fired no longer than that before the departure.")
    print(f"   >={nl:g}s ahead: it fired in the 10 minutes before, at least {nl:g} s ahead. A false alarm is")
    print("   a firing with no departure in the following 10 minutes.)")

    bs, bc = res["best_single"], res["best_combination"]
    print("\nBest balance of departures caught against false alarms")
    if bs is None:
        print("  No sign gave usable notice before any departure.")
        return
    r = res["signs"][bs]
    print(f"  single sign:  {bs} ({SIGNS[bs]})")
    print(f"                catches {pct(r['recall_with_notice']).strip()} of departures with notice, "
          f"{r['false_alarms_per_day']:.1f} false alarms a day")
    if bc is not None:
        c = res["combinations"][bc]
        verdict = "better than the single sign" if c["score"] > r["score"] + 0.02 else "no real gain over the single sign"
        print(f"  pair:         {bc}")
        print(f"                catches {pct(c['recall_with_notice']).strip()} of departures with notice, "
              f"{c['false_alarms_per_day']:.1f} false alarms a day ({verdict})")
        print("  (OR fires when either sign fires; AND fires when both fire within a minute.)")
    never = [name for name in SIGNS if res["signs"][name]["fired"] and not res["signs"][name]["recall"]["600"]]
    if never:
        print("  Fired but never before a departure: " + ", ".join(never))


# ------------------------------------------------- made-up data for testing

class FakeClock:
    """A clock where time passes only when asked, and the Mac 'sleeps' on schedule."""

    def __init__(self, start, sleeps):
        self.w, self.m = start, 0.0
        self.sleeps = sorted(sleeps)        # (wall time the sleep starts, seconds asleep)

    def wall(self):
        return self.w

    def mono(self):
        return self.m

    def sleep(self, dt):
        self.w += dt
        self.m += dt
        while self.sleeps and self.sleeps[0][0] <= self.w:
            start, dur = self.sleeps.pop(0)
            self.w = max(self.w, start) + dur     # the steady clock does not move during sleep


class ScriptedReader:
    """Plays back a list of (time, key, value) changes as if read from hardware."""

    def __init__(self, clock, timeline):
        self.clock, self.timeline, self.i = clock, sorted(timeline, key=lambda e: e[0]), 0
        self.state = {"ac": True, "batt_pct": 80, "lid_closed": False, "display_asleep": False,
                      "locked": False, "net_up": True, "net_if": "en0", "net_gen": 0,
                      "wifi_rssi": -55, "mem": 1}
        self.idle_since = None              # None: the user is active

    def refresh_all(self):
        pass

    def sample(self, _mono):
        now = self.clock.wall()
        while self.i < len(self.timeline) and self.timeline[self.i][0] <= now:
            _, key, value = self.timeline[self.i]
            if key == "idle":
                self.idle_since = value
            else:
                self.state[key] = value
            self.i += 1
        st = dict(self.state)
        st["idle_s"] = 0.3 if self.idle_since is None else round(now - self.idle_since, 1)
        return st


def synth_lines(days=5, seed=1):
    """Simulate `days` office days through the real logging loop.

    Three ways of leaving, with known warning times:
      lock-and-walk  screen locked 30-50 s before sleep
      lid-slam       no warning, except the charger pulled 3-12 s before in half the cases
      idle-out       idle from 5 min before; display off and lock 2 min before
    plus locks, unplugs and idle spells that lead nowhere, a self-wake during
    some absences, and an occasional loss of network after the signal weakens.
    Returns (log lines, truth).
    """
    from signals_live import log_loop
    rng = random.Random(seed)
    day0 = 1764547200.0 + 9 * 3600          # 2025-12-01 09:00 UTC, a Monday
    timeline, sleeps = [], []
    truth = {"lock": 0, "lid": 0, "lid_unplugged": 0, "idle": 0, "network": 0, "self_wakes": 0}

    def wake_reset(t):
        for key, val in (("lid_closed", False), ("display_asleep", False), ("locked", False),
                         ("idle", None), ("ac", True)):
            timeline.append((t, key, val))

    for day in range(days):
        t = day0 + day * 86400
        day_end = t + 9 * 3600
        while True:
            stretch = 120 + rng.expovariate(1 / 3000.0)
            d = t + stretch
            last_of_day = d >= day_end
            if last_of_day:
                d = day_end
            # things that look like warnings but lead nowhere
            room = d - 320 - (t + 60)
            if room > 300:
                if rng.random() < 0.35:
                    a = t + 60 + rng.random() * (room - 200)
                    timeline += [(a, "locked", True), (a + 30 + rng.random() * 90, "locked", False)]
                if rng.random() < 0.4:
                    a = t + 60 + rng.random() * (room - 200)
                    timeline += [(a, "ac", False), (a + 100 + rng.random() * 90, "ac", True)]
                for _ in range(rng.randint(0, 3)):
                    a = t + 60 + rng.random() * (room - 250)
                    timeline += [(a, "idle", a), (a + 70 + rng.random() * 150, "idle", None)]
            if not last_of_day and rng.random() < 0.12 and room > 300:
                a = t + 60 + rng.random() * (room - 200)
                timeline += [(a - 25, "wifi_rssi", -80), (a, "net_up", False),
                             (a + 60, "net_up", True), (a + 60, "wifi_rssi", -55)]
                truth["network"] += 1
            u = rng.random()
            if u < 0.40:
                lead = 30 + rng.random() * 20
                timeline += [(d - lead - 10, "idle", d - lead - 10), (d - lead, "locked", True),
                             (d - lead + 2, "display_asleep", True)]
                truth["lock"] += 1
            elif u < 0.75:
                truth["lid"] += 1
                if rng.random() < 0.5:
                    timeline.append((d - 3 - rng.random() * 9, "ac", False))
                    truth["lid_unplugged"] += 1
            else:
                timeline += [(d - 300, "idle", d - 300), (d - 120, "display_asleep", True), (d - 120, "locked", True)]
                truth["idle"] += 1
            # asleep: the lid and display state change where the logger cannot see
            timeline += [(d + 0.01, "lid_closed", True), (d + 0.01, "display_asleep", True), (d + 0.01, "idle", d)]
            away = (day0 + (day + 1) * 86400 - d) if last_of_day else 120 + rng.random() * 2300
            if not last_of_day and rng.random() < 0.3:
                first = away * 0.4          # the Mac wakes itself for 8 s, display off, then sleeps on
                sleeps += [(d, first), (d + first + 8, away - first - 8)]
                truth["self_wakes"] += 1
            else:
                sleeps.append((d, away))
            t = d + away
            wake_reset(t - 0.01)
            if last_of_day:
                break
    end = day0 + days * 86400 + 60          # one minute into the morning after, so the last night is logged
    clock = FakeClock(day0, sleeps)
    reader = ScriptedReader(clock, timeline)
    lines = [{"type": "start", "t": day0, "version": 1, "boot_t": day0 - 500, "interval": 1.0}]
    log_loop(reader, lines.append, clock, lambda: clock.wall() >= end, 1.0, 10.0)
    lines.append({"type": "stop", "t": clock.wall(), "signal": "SIGINT"})
    truth["departures"] = truth["lock"] + truth["lid"] + truth["idle"] + truth["network"]
    return lines, truth


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", help="log files from signals_live.py (default: the newest in --out)")
    ap.add_argument("--need-lead", type=float, default=5.0, help="seconds of notice needed to act (default 5)")
    ap.add_argument("--horizon", type=float, default=600.0,
                    help="how long after a sign a departure still counts as predicted (default 600 s)")
    ap.add_argument("--net-loss", type=float, default=10.0, help="seconds without a network route that count as leaving")
    ap.add_argument("--demo", action="store_true", help="analyze made-up data instead of a real log")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="~/gumi-results")
    args = ap.parse_args()

    if args.demo:
        print("Demo with made-up data (5 simulated office days). These numbers say nothing about real Macs.")
        lines, truth = synth_lines()
        source, bad = ["demo"], 0
    else:
        paths = args.logs
        if not paths:
            found = sorted(glob.glob(os.path.join(os.path.expanduser(args.out), "signals-live-*.jsonl")),
                           key=os.path.getmtime)
            if not found:
                sys.exit("No live log found. Start one with: scripts/dev signals-log")
            paths = [found[-1]]
        print("Reading " + ", ".join(paths))
        lines, bad = read_lines(paths)
        source = paths
    res = analyze(lines, args.horizon, args.need_lead, args.net_loss)
    print_report(res)
    if bad:
        print(f"\n{bad} unreadable lines skipped.")
    if not args.demo:
        info = {"tool": "signals_analyze", "source": source, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "label": args.label, "sign_meanings": SIGNS}
        print("Saved " + save_json({"info": info, "result": res}, args.out, "signals-report", args.label))


if __name__ == "__main__":
    main()
