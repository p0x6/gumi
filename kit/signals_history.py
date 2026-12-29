#!/usr/bin/env python3
"""How often does this Mac leave, and how long does it stay up? (from history)

macOS already keeps a power log covering days to weeks. This reads it with
`pmset -g log` (no admin rights needed) and works out:

  - the intervals when the Mac was fully awake and usable
  - each departure (sleep, lid close, shutdown) and the cause macOS recorded

What counts as "usable": the time between a full wake (or a boot) and the next
sleep. A Mac in a "dark wake" or "maintenance wake" has woken briefly by itself
with the screen off to check mail or renew its network lease; it goes back to
sleep within seconds, so those periods count as away, and the sleep that ends
them is not a new departure. A Mac that is awake with its display off or its
screen locked still counts as usable.

    python3 signals_history.py                 read this Mac's power log
    python3 signals_history.py --file dump.txt read a saved `pmset -g log` dump

Records only power and hardware state. The power log also contains lines
naming applications (Assertions, Wake Requests); those are counted and
discarded, never stored.

Uses only the Python standard library.
"""
import argparse
import bisect
import datetime
import platform
import re
import subprocess
import sys
import time

from signals_common import fmt_dur, median, percentile, save_json, sh, share

# ------------------------------------------------------------------ parsing

LINE_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?: ([+-]\d{4}))?[ \t]+(.*)$")
BOOT_RE = re.compile(r"since boot at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?: ([+-]\d{4}))?")
POWER_RE = re.compile(r"\bUsing (AC|BATT)\b", re.I)
CHARGE_RE = re.compile(r"\(Charge:\s*(\d+)%?\)")
SECS_RE = re.compile(r"(\d+) secs\s*$")
SLEEP_RE = re.compile(r"Entering (Sleep|DarkWake) state due to '([^']*)'")
DUE_RE = re.compile(r"due to (.*?)(?:\s+Using (?:AC|BATT)\b|\s*$)", re.I)

# Longest first, so "Wake Requests" is not read as "Wake".
DOMAINS = ["Kernel Client Acks", "PM Client Acks", "Wake Requests", "Notification", "Assertions",
           "WakeDetails", "HibernateStats", "WakeTime", "DarkWake", "Sleep", "Wake"]

CAUSES = ["lid closed", "idle", "user-initiated", "low battery", "shutdown or restart", "other"]


def to_epoch(stamp, offset, default_offset_s):
    """'2025-11-16 00:26:38', '+0100' -> (seconds since 1970, offset in seconds)."""
    dt = datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    if offset:
        off = (int(offset[1:3]) * 3600 + int(offset[3:5]) * 60) * (-1 if offset[0] == "-" else 1)
    else:
        off = default_offset_s
    return (dt - datetime.datetime(1970, 1, 1)).total_seconds() - off, off


def split_domain(rest):
    """Split 'Sleep   \\tEntering Sleep state ...' into (domain, message)."""
    if "\t" in rest:
        dom, msg = rest.split("\t", 1)
        return dom.strip(), msg.replace("\t", " ").strip()
    for d in DOMAINS:                       # pasted logs often lose their tabs
        if rest.startswith(d + " "):
            return d, rest[len(d):].strip()
    parts = re.split(r" {2,}", rest, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    parts = rest.split(" ", 1)
    return parts[0], (parts[1].strip() if len(parts) == 2 else "")


def sleep_cause(reason):
    """Map the reason macOS gives for a sleep onto our categories."""
    r = reason.lower()
    if "clamshell" in r:
        return "lid closed"
    if "low power" in r:
        return "low battery"
    if "maintenance" in r or "sleep service" in r or "sleepservice" in r or "back to sleep" in r:
        return "maintenance"                # going back to sleep after a dark wake
    if "idle" in r:
        return "idle"
    if "software" in r or "power button" in r:
        return "user-initiated"
    return "other"


def wake_kind(reason):
    r = reason.lower()
    if "lid" in r:
        return "lid opened"
    if "hid" in r or "useractivity" in r or "pwrb" in r or "power button" in r:
        return "user input"
    return "other"


def classify(domain, message):
    """Return (kind, fields) for the lines we care about, else (None, {})."""
    f = {}
    m = POWER_RE.search(message)
    if m:
        f["power"] = "ac" if m.group(1).upper() == "AC" else "battery"
    m = CHARGE_RE.search(message)
    if m:
        f["charge"] = int(m.group(1))
    m = SECS_RE.search(message)
    if m:
        f["secs"] = int(m.group(1))
    m = SLEEP_RE.search(message)
    if m:
        reason = re.sub(r"\s*pid=\d+", "", m.group(2)).strip()
        f.update(reason=reason, cause=sleep_cause(reason), into=m.group(1).lower())
        return "sleep", f
    # Judge by the message, not the domain column: "DarkWake to FullWake" is a
    # full wake wherever it is filed.
    if message.startswith("DarkWake to FullWake") or message.startswith("Wake from"):
        m = DUE_RE.search(message)
        reason = m.group(1).strip() if m else ""
        f.update(reason=reason, wake=wake_kind(reason))
        return "wake", f
    if message.startswith("DarkWake from") or (domain == "DarkWake" and "DarkWake" in message):
        m = DUE_RE.search(message)
        f["reason"] = m.group(1).strip() if m else ""
        return "darkwake", f
    if message.startswith("Display is turned off"):
        return "display_off", {}
    if message.startswith("Display is turned on"):
        return "display_on", {}
    return None, {}


def parse_pmset_log(lines, default_offset_s=None):
    """Turn `pmset -g log` text into a time-ordered list of state events.

    Returns (events, meta). Each event is a dict with t (epoch seconds), off
    (UTC offset of the log line, seconds), kind and the fields from classify().
    Lines naming applications are counted in meta and dropped.
    """
    if default_offset_s is None:
        default_offset_s = -time.timezone
    events, boots, stamps = [], [], []
    meta = {"lines": 0, "timestamped": 0, "unparsed": 0, "by_domain": {}, "first_t": None, "last_t": None}
    last_off = default_offset_s
    for line in lines:
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        meta["lines"] += 1
        b = BOOT_RE.search(line)
        if b:
            bt, _ = to_epoch(b.group(1), b.group(2), last_off)
            if not boots or abs(boots[-1] - bt) > 60:
                boots.append(bt)
        m = LINE_RE.match(line)
        if not m:
            if not b:
                meta["unparsed"] += 1       # headers, UUID lines, wrapped continuation lines
            continue
        try:
            t, last_off = to_epoch(m.group(1), m.group(2), last_off)
        except ValueError:
            meta["unparsed"] += 1
            continue
        meta["timestamped"] += 1
        stamps.append(t)
        meta["first_t"] = t if meta["first_t"] is None else min(meta["first_t"], t)
        meta["last_t"] = t if meta["last_t"] is None else max(meta["last_t"], t)
        domain, message = split_domain(m.group(3))
        meta["by_domain"][domain] = meta["by_domain"].get(domain, 0) + 1
        kind, fields = classify(domain, message)
        if kind:
            ev = {"t": t, "off": last_off, "kind": kind}
            ev.update(fields)
            events.append(ev)
    # A changed "since boot at" time means the Mac was shut down or restarted.
    # The first boot time seen is only a boot inside the log if it is later
    # than the first line.
    for bt in sorted(set(boots)):
        if meta["first_t"] is not None and bt > meta["first_t"]:
            events.append({"t": bt, "off": last_off, "kind": "boot"})
    order = {"boot": 0}                     # a boot sorts before a wake at the same second
    events.sort(key=lambda e: (e["t"], order.get(e["kind"], 1)))
    seen, unique = set(), []                # overlapping dumps repeat lines
    for e in events:
        key = (e["t"], e["kind"], e.get("reason"))
        if key not in seen:
            seen.add(key)
            unique.append(e)
    # prev_t: the last log line of any kind before this event. It is the best
    # guess for when an awake interval really ended if the sleep itself is
    # missing (shutdown, or a hole in the log).
    stamps.sort()
    for e in unique:
        i = bisect.bisect_left(stamps, e["t"])
        e["prev_t"] = stamps[i - 1] if i > 0 else None
    meta["boots_seen"] = len(boots)
    return unique, meta


# ------------------------------------------------- intervals and departures

# macOS writes "Clamshell Sleep" both when the lid is shut and when a Mac that
# is already closed and driving an external monitor loses that monitor (or its
# power). The log cannot tell them apart, but the power source can: a session
# that began on mains and ended on a still-full battery was unplugged from a
# dock, and one that lasted a few seconds was a wake with the lid already shut.
LID_DETAILS = ["docked, then unplugged", "lid shut after use on battery", "lid shut on mains",
               "brief wake with the lid shut", "cannot tell"]
BRIEF_WAKE_S = 60


def lid_detail(dep):
    if dep["cause"] != "lid closed":
        return None
    if dep["awake_s"] is None or dep["power_start"] is None or dep["power"] is None:
        return "cannot tell"
    if dep["awake_s"] < BRIEF_WAKE_S:
        return "brief wake with the lid shut"
    if dep["power_start"] == "ac" and dep["power"] == "battery":
        return "docked, then unplugged"
    if dep["power_start"] == "battery":
        return "lid shut after use on battery"
    return "lid shut on mains"


def session_power(dep):
    """Where the session got its power: the source at its start is what an
    AC-only rule would have seen. The source at the moment of sleep is
    misleading when the departure was the unplugging itself."""
    return dep.get("power_start") or dep.get("power")

def build_intervals(events, log_end=None):
    """Walk the events and return (intervals, departures, anomalies).

    interval:  start, end, dur_s, start_known, ended (False if still awake when
               the log stops or the log lost track), end_cause
    departure: t, cause, reason, power, charge, awake_s, away_s, approx
    """
    intervals, departures, anomalies = [], [], []
    state, cur, last_t = "unknown", None, None
    display_off_at = None

    def close(t, ended, cause=None):
        nonlocal cur
        if cur is not None:
            cur.update(end=t, dur_s=max(0.0, t - cur["start"]), ended=ended, end_cause=cause)
            intervals.append(cur)
            cur = None

    def open_(t, off, how, reason="", ev=None):
        nonlocal cur, display_off_at
        ev = ev or {}
        cur = {"start": t, "off": off, "start_known": True, "started_by": how, "wake_reason": reason,
               "power_start": ev.get("power"), "charge_start": ev.get("charge")}
        display_off_at = None
        if departures and departures[-1]["away_s"] is None:
            departures[-1]["away_s"] = max(0.0, t - departures[-1]["t"])

    def depart(t, off, cause, reason, ev, approx=False):
        lead = (t - display_off_at) if display_off_at is not None else None
        departures.append({
            "t": t, "off": off, "cause": cause, "reason": reason,
            "power": ev.get("power"), "charge": ev.get("charge"),
            "power_start": cur.get("power_start") if cur is not None else None,
            "charge_start": cur.get("charge_start") if cur is not None else None,
            "awake_s": (t - cur["start"]) if cur is not None else None,
            "away_s": None, "approx": approx, "display_off_lead_s": lead,
        })
        departures[-1]["detail"] = lid_detail(departures[-1])

    for ev in events:
        t, kind = ev["t"], ev["kind"]
        if ev.get("prev_t") is not None:
            last_t = ev["prev_t"] if last_t is None else max(last_t, ev["prev_t"])
        if kind == "display_off":
            if state == "awake":
                display_off_at = t
        elif kind == "display_on":
            display_off_at = None
        elif kind == "wake":
            if state == "awake":
                # Two full wakes with no sleep between: the log lost a sleep.
                anomalies.append({"t": t, "what": "wake while already awake (a sleep is missing from the log)"})
                close(last_t if last_t is not None else t, ended=False, cause="unknown (missing log)")
            open_(t, ev["off"], "wake", ev.get("reason", ""), ev)
            state = "awake"
        elif kind == "darkwake":
            if state == "awake":
                anomalies.append({"t": t, "what": "dark wake while awake (a sleep is missing from the log)"})
                close(last_t if last_t is not None else t, ended=False, cause="unknown (missing log)")
            state = "darkwake"
        elif kind == "sleep":
            if state == "awake" or (state == "unknown" and ev["cause"] != "maintenance"):
                cause = ev["cause"] if ev["cause"] != "maintenance" else "other"
                depart(t, ev["off"], cause, ev["reason"], ev)
                close(t, ended=True, cause=cause)
            state = "darkwake" if ev.get("into") == "darkwake" else "asleep"
        elif kind == "boot":
            if state == "awake":
                # We only know the Mac went down some time between the last
                # log line and the boot; use the last line as the best guess.
                end = last_t if last_t is not None else t
                depart(end, ev["off"], "shutdown or restart", "inferred from a new boot time", {}, approx=True)
                close(end, ended=True, cause="shutdown or restart")
            open_(t, ev["off"], "boot")
            state = "awake"
        last_t = t
    if cur is not None:
        close(log_end if log_end is not None else (last_t or cur["start"]), ended=False, cause=None)
    return intervals, departures, anomalies


# ----------------------------------------------------------------- summary

def local(t, off):
    return datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=t + off)


def survival_table(intervals, more_s=900, marks_min=(0, 1, 5, 15, 30, 60, 120, 240)):
    """Of the intervals that lasted at least T, what share lasted `more_s` longer?

    Intervals cut off by the end of the log count only where we can tell.
    """
    rows = []
    for mark in marks_min:
        t0 = mark * 60
        at_risk = made_it = 0
        for iv in intervals:
            if not iv.get("start_known", True) or iv["dur_s"] < t0:
                continue
            if iv["dur_s"] >= t0 + more_s:
                at_risk += 1
                made_it += 1
            elif iv["ended"]:
                at_risk += 1
        if at_risk:
            rows.append({"already_up_min": mark, "intervals": at_risk, "share_lasting_longer": made_it / at_risk})
    return rows


def hazard_verdict(rows, min_n=8):
    good = [r for r in rows if r["intervals"] >= min_n]
    if len(good) < 3:
        return "too few intervals to say"
    first, last = good[0]["share_lasting_longer"], good[-1]["share_lasting_longer"]
    if last - first > 0.10:
        return ("yes: the longer it has been up, the more likely it is to stay up "
                "(departures are front-loaded, so old intervals are safer)")
    if first - last > 0.10:
        return "no: the longer it has been up, the more likely it is to leave soon"
    return "no clear trend: time already up tells you little"


def summarize(intervals, departures, meta, work_hours=(8, 19), more_s=900):
    out = {}
    first, last = meta.get("first_t"), meta.get("last_t")
    span = (last - first) if first is not None and last is not None else 0
    out["days_covered"] = span / 86400.0
    out["departures"] = len(departures)

    days, workdays, work_hour_deps = set(), set(), 0
    for iv in intervals:
        d = local(iv["start"], iv["off"])
        end = local(iv["end"], iv["off"])
        while d.date() <= end.date():
            days.add(d.date())
            if d.weekday() < 5:
                workdays.add(d.date())
            d += datetime.timedelta(days=1)
    for dep in departures:
        d = local(dep["t"], dep["off"])
        days.add(d.date())
        if d.weekday() < 5:
            workdays.add(d.date())
            if work_hours[0] <= d.hour < work_hours[1]:
                work_hour_deps += 1
    weekday_deps = sum(1 for dep in departures if local(dep["t"], dep["off"]).weekday() < 5)
    out["days_with_activity"] = len(days)
    out["working_days_with_activity"] = len(workdays)
    out["departures_per_working_day"] = weekday_deps / len(workdays) if workdays else None
    out["departures_per_working_day_in_work_hours"] = work_hour_deps / len(workdays) if workdays else None
    out["work_hours"] = list(work_hours)

    complete = [iv["dur_s"] for iv in intervals if iv["ended"] and iv.get("start_known", True)]
    out["awake_intervals"] = len(intervals)
    out["awake_intervals_complete"] = len(complete)
    out["awake_s"] = {"p10": percentile(complete, 10), "median": median(complete),
                      "p90": percentile(complete, 90), "mean": (sum(complete) / len(complete)) if complete else None}
    total_awake = sum(iv["dur_s"] for iv in intervals)
    out["share_of_time_awake"] = (total_awake / span) if span else None
    out["survival"] = survival_table(intervals, more_s)
    out["survival_more_s"] = more_s
    out["long_lived_keep_going"] = hazard_verdict(out["survival"])

    away = [d["away_s"] for d in departures if d["away_s"] is not None]
    out["away_s"] = {"p10": percentile(away, 10), "median": median(away), "p90": percentile(away, 90)}
    out["share_away_under_5_min"] = (sum(1 for a in away if a < 300) / len(away)) if away else None

    out["by_cause"] = {c: sum(1 for d in departures if d["cause"] == c) for c in CAUSES}
    out["by_power"] = {p: sum(1 for d in departures if d["power"] == p) for p in ("ac", "battery")}
    out["by_power"]["unknown"] = sum(1 for d in departures if d["power"] not in ("ac", "battery"))
    out["by_session_power"] = {p: sum(1 for d in departures if session_power(d) == p) for p in ("ac", "battery")}
    out["by_session_power"]["unknown"] = sum(1 for d in departures if session_power(d) not in ("ac", "battery"))
    out["lid_detail"] = {k: sum(1 for d in departures if d.get("detail") == k) for k in LID_DETAILS}
    real = [d for d in departures if d.get("detail") != "brief wake with the lid shut"]
    out["brief_wakes"] = len(departures) - len(real)
    out["real_sessions"] = len(real)
    real_awake = [d["awake_s"] for d in real if d["awake_s"] is not None]
    out["real_awake_s"] = {"p10": percentile(real_awake, 10), "median": median(real_awake),
                           "p90": percentile(real_awake, 90)}
    docked = [d["awake_s"] for d in real if d.get("detail") == "docked, then unplugged"]
    out["docked_awake_median_s"] = median(docked) if docked else None
    hours = [0] * 24
    for dep in departures:
        hours[local(dep["t"], dep["off"]).hour] += 1
    out["by_hour"] = hours
    leads = [d["display_off_lead_s"] for d in departures if d["display_off_lead_s"] is not None]
    out["display_off_before_departure"] = {"departures": len(leads), "median_lead_s": median(leads)}
    return out


def print_report(s, meta, anomalies, stats):
    n = s["departures"]
    print(f"\nPower history: {s['days_covered']:.1f} days covered, "
          f"{s['days_with_activity']} days with activity ({s['working_days_with_activity']} of them Mon-Fri)")
    if s["days_covered"] < 3:
        print("  Note: under 3 days of history. macOS rotates this log; run again later, or keep dumps with")
        print("  `pmset -g log > file` and pass several --file arguments.")
    print(f"\nDepartures (full wake ending in sleep or shutdown): {n}")
    if s["departures_per_working_day"] is not None:
        print(f"  per working day (Mon-Fri):            {s['departures_per_working_day']:.1f}")
        print(f"  of those, between {s['work_hours'][0]}:00 and {s['work_hours'][1]}:00:      "
              f"{s['departures_per_working_day_in_work_hours']:.1f}")
    a = s["awake_s"]
    print(f"\nHow long it stays up ({s['awake_intervals_complete']} complete awake intervals)")
    print(f"  10% are shorter than {fmt_dur(a['p10'])}, median {fmt_dur(a['median'])}, 10% are longer than {fmt_dur(a['p90'])}")
    if s["share_of_time_awake"] is not None:
        print(f"  awake and usable {100 * s['share_of_time_awake']:.0f}% of the period covered")
    print(f"\nDo long-lived intervals keep going? Share still up {s['survival_more_s'] // 60} minutes later:")
    for r in s["survival"]:
        print(f"  already up {r['already_up_min']:>4} min: {100 * r['share_lasting_longer']:5.0f}%   ({r['intervals']} intervals)")
    print(f"  -> {s['long_lived_keep_going']}")
    w = s["away_s"]
    if w["median"] is not None:
        print(f"\nHow long it stays away: median {fmt_dur(w['median'])} "
              f"(10% under {fmt_dur(w['p10'])}, 10% over {fmt_dur(w['p90'])}); "
              f"{100 * s['share_away_under_5_min']:.0f}% are back within 5 minutes")
    print("\nCause of departure")
    for c in CAUSES:
        label = "lid closed or monitor unplugged" if c == "lid closed" else c
        print(f"  {label:<32} {s['by_cause'][c]:>5}  {share(s['by_cause'][c], n):>5}")
    if s["by_cause"]["lid closed"]:
        print("    of those (macOS logs both the same way; told apart by the power source):")
        for k in LID_DETAILS:
            if s["lid_detail"][k]:
                print(f"      {k:<30} {s['lid_detail'][k]:>3}")
    if s["brief_wakes"]:
        ra = s["real_awake_s"]
        print(f"\nLeaving out {s['brief_wakes']} brief wakes under {BRIEF_WAKE_S} s: {s['real_sessions']} real sessions, "
              f"median {fmt_dur(ra['median'])}")
    if s["docked_awake_median_s"] is not None:
        print(f"Docked sessions (on mains until unplugged): median {fmt_dur(s['docked_awake_median_s'])}")
    sp, bp = s["by_session_power"], s["by_power"]
    print(f"\nPower during the session (at its start): on battery {share(sp['battery'], n)}, on AC {share(sp['ac'], n)}"
          + (f", not recorded {share(sp['unknown'], n)}" if sp["unknown"] else ""))
    print(f"Power at the moment of sleep: on battery {share(bp['battery'], n)}, on AC {share(bp['ac'], n)}"
          " (an unplug that causes the sleep shows as battery)")
    d = s["display_off_before_departure"]
    if d["departures"]:
        print(f"Display had already turned off before {share(d['departures'], n)} of departures "
              f"(median {fmt_dur(d['median_lead_s'])} earlier)")
    peak = max(s["by_hour"]) or 1
    print("\nDepartures by hour of day")
    for h, c in enumerate(s["by_hour"]):
        if c:
            print(f"  {h:02d}:00  {'#' * max(1, round(30 * c / peak)):<30} {c}")
    if stats:
        print("\nmacOS counters since boot: " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    if anomalies:
        print(f"\n{len(anomalies)} places where the log lost track (an interval was cut short there, not counted as a departure)")
    print(f"\nRead {meta['lines']} log lines; {meta['unparsed']} had no time stamp (headers and wrapped lines).")


def parse_stats(text):
    """`pmset -g stats`: 'Sleep Count:12' style lines."""
    return {m.group(1).strip(): int(m.group(2)) for m in re.finditer(r"^([A-Za-z ]+):\s*(\d+)\s*$", text, re.M)}


def read_live_log():
    try:
        p = subprocess.Popen(["pmset", "-g", "log"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, errors="replace")
    except OSError:
        return None
    lines = list(p.stdout)
    p.wait()
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", action="append", default=[],
                    help="read a saved `pmset -g log` dump instead of running pmset (repeatable)")
    ap.add_argument("--work-hours", default="8-19", help="working hours, default 8-19")
    ap.add_argument("--more-minutes", type=float, default=15, help="look-ahead for the keep-going check")
    ap.add_argument("--label", default="", help="name for this Mac, e.g. laptop-3 (the host name is not recorded)")
    ap.add_argument("--out", default="~/swarm-results")
    args = ap.parse_args()
    try:
        lo, hi = [int(x) for x in args.work_hours.split("-")]
    except ValueError:
        sys.exit("--work-hours looks like 8-19")

    lines, stats = [], {}
    if args.file:
        for path in args.file:
            with open(path, errors="replace") as f:
                lines.extend(f.readlines())
    else:
        if platform.system() != "Darwin":
            sys.exit("This reads the macOS power log. On another system, pass --file with a saved `pmset -g log` dump.")
        print("Reading the power log (this can take a few seconds)...", flush=True)
        lines = read_live_log()
        if not lines:
            sys.exit("`pmset -g log` returned nothing. Try: pmset -g log > dump.txt and pass --file dump.txt")
        stats = parse_stats(sh(["pmset", "-g", "stats"]))

    events, meta = parse_pmset_log(lines)
    if not events:
        sys.exit(f"No sleep or wake lines found in {meta['lines']} lines. The log format may have changed; "
                 "send a sample of `pmset -g log` back.")
    # When reading live, the Mac is awake now, so the last interval runs to now.
    log_end = time.time() if not args.file else meta["last_t"]
    if not args.file:
        meta["last_t"] = max(meta["last_t"], log_end)
    intervals, departures, anomalies = build_intervals(events, log_end)
    summary = summarize(intervals, departures, meta, (lo, hi), int(args.more_minutes * 60))
    print_report(summary, meta, anomalies, stats)

    info = {"tool": "signals_history", "label": args.label, "macos": platform.mac_ver()[0],
            "source": args.file or "pmset -g log", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "log_lines": meta["lines"], "lines_by_domain": meta["by_domain"], "pmset_stats": stats,
            "usable_definition": "full wake or boot until the next sleep; dark and maintenance wakes count as away"}
    path = save_json({"info": info, "summary": summary, "intervals": intervals, "departures": departures,
                      "anomalies": anomalies, "events": events}, args.out, "signals-history", args.label)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
