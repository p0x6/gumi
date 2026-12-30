"""The coordinator's numbers-only history: JSON lines in $SWARM_HOME/history/usage-YYYY-MM.jsonl,
kept for a future placement planner (ROADMAP.md, "Placement").

Only numbers, booleans, fixed code words, device ids and model names go in: never text, token
ids, addresses, host or user names, keys or the session ids clients choose.  Nothing is sent
anywhere.  Writing never raises: a record that cannot be written is dropped.
"""
import glob
import json
import os
import statistics
import sys
import threading
import time

KEEP_FILES = 12
SAMPLE_S = 600.0
GAP_S = 660.0               # longer than this with no record at all: the coordinator was not running


def folder(home_dir):
    return os.path.join(home_dir, "history")


def model_name(mid):
    """A model given as a folder is named by the folder alone (a full path can hold a user name)."""
    mid = str(mid)
    if mid.startswith(("/", "~", ".")) or os.path.exists(mid):
        return os.path.basename(mid.rstrip("/"))
    return mid


class History:
    def __init__(self, home_dir):
        self.dir = folder(home_dir)
        self.lock = threading.Lock()
        self.complained = False

    def write(self, kind, **fields):
        try:
            now = time.time()
            line = json.dumps(dict(t=round(now, 3), kind=kind, **fields), separators=(",", ":")) + "\n"
            path = os.path.join(self.dir, "usage-%s.jsonl" % time.strftime("%Y-%m", time.localtime(now)))
            with self.lock:
                new = not os.path.exists(path)
                if new:
                    os.makedirs(self.dir, mode=0o700, exist_ok=True)
                    os.chmod(self.dir, 0o700)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                try:
                    if new:
                        os.fchmod(fd, 0o600)
                    os.write(fd, line.encode())
                finally:
                    os.close(fd)
                if new:
                    for old in _files(self.dir)[:-KEEP_FILES]:
                        os.unlink(old)
        except Exception as e:
            if not self.complained:                 # one line, not one per record
                self.complained = True
                sys.stderr.write("history: a record was dropped (%s)\n" % type(e).__name__)


def _files(d):
    return sorted(glob.glob(os.path.join(glob.escape(d), "usage-[0-9][0-9][0-9][0-9]-[0-9][0-9].jsonl")))


def read(home_dir):
    out = []
    for path in _files(folder(home_dir)):
        try:
            with open(path, errors="replace") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        if isinstance(r, dict) and isinstance(r.get("t"), (int, float)) and r.get("kind"):
                            out.append(r)
                    except ValueError:
                        pass                        # a line cut short by a crash
        except OSError:
            pass
    return sorted(out, key=lambda r: r["t"])


def _median(xs):
    return round(statistics.median(xs), 2) if xs else None


def summary(records, days=None, now=None):
    now = now or time.time()
    since = now - days * 86400 if days else 0.0
    covered = 0.0
    sessions, drops, open_at = {}, {}, {}          # device -> [seconds], count, start
    start = last = None

    def add(dev, a, b):
        a = max(a, since)
        if b >= a and b >= since:
            sessions.setdefault(dev, []).append(b - a)

    def end_stretch():
        nonlocal covered
        if last is None:
            return
        covered += max(0.0, last - max(start, since))
        for dev, a in open_at.items():
            add(dev, a, last)
        open_at.clear()

    for r in records:
        t = r["t"]
        if last is None or t - last > GAP_S:
            end_stretch()
            start = t
        last = t
        if r["kind"] == "node":
            dev, ev = r.get("device"), r.get("event")
            if ev == "online":
                open_at.setdefault(dev, t)
            elif ev in ("offline", "dropped"):
                if dev in open_at:
                    add(dev, open_at.pop(dev), t)
                if ev == "dropped" and t >= since:
                    drops[dev] = drops.get(dev, 0) + 1
    end_stretch()

    macs = {}
    for dev in sorted(set(sessions) | set(drops), key=str):
        s = sessions.get(dev, [])
        macs[dev] = dict(online_share=round(min(1.0, sum(s) / covered), 3) if covered > 0 else None,
                         sessions=len(s), median_session_s=_median(s), drops=drops.get(dev, 0))
    answers = [r for r in records if r["kind"] == "answer" and r["t"] >= since]
    models = {}
    for r in answers:
        models.setdefault(r.get("model"), []).append(r)
    by_hour = [0] * 24
    for r in answers:
        by_hour[time.localtime(r["t"]).tm_hour] += 1

    def total(rs, key):
        return sum(r.get(key) or 0 for r in rs)

    blips = {}
    for r in records:
        if r["kind"] == "blip" and r["t"] >= since:
            b = blips.setdefault(r.get("device"), dict(count=0, longest_s=0.0, tokens_replayed=0, outcomes={}))
            b["count"] += 1
            b["longest_s"] = max(b["longest_s"], r.get("duration_s") or 0.0)
            b["tokens_replayed"] += r.get("tokens_replayed") or 0
            b["outcomes"][r.get("outcome")] = b["outcomes"].get(r.get("outcome"), 0) + 1

    return dict(days=days, blips=blips, covered_s=round(covered, 1), macs=macs,
                models={m: dict(answers=len(rs), prompt_tokens=total(rs, "prompt_tokens"),
                                new_tokens=total(rs, "new_tokens"),
                                median_tok_s=_median([r["tok_s"] for r in rs if r.get("tok_s")]))
                        for m, rs in sorted(models.items(), key=lambda kv: str(kv[0]))},
                answers_by_hour=by_hour,
                totals=dict(answers=len(answers), failed=sum(1 for r in answers if not r.get("ok")),
                            prompt_tokens=total(answers, "prompt_tokens"), reused_tokens=total(answers, "reused_tokens"),
                            new_tokens=total(answers, "new_tokens")))


def _dur(s):
    if s is None:
        return "-"
    return "%.0f s" % s if s < 120 else "%.0f min" % (s / 60) if s < 7200 else "%.1f h" % (s / 3600)


def render(s):
    t = s["totals"]
    out = ["History%s: %s covered, %d answers (%d failed), %d prompt tokens (%d reused), %d new tokens" % (
        " of the last %g days" % s["days"] if s["days"] else "", _dur(s["covered_s"]), t["answers"], t["failed"],
        t["prompt_tokens"], t["reused_tokens"], t["new_tokens"])]
    out.append("\nPer Mac                   online  sessions  median session  drops without goodbye")
    for dev, m in s["macs"].items():
        share = "-" if m["online_share"] is None else "%.0f%%" % (100 * m["online_share"])
        out.append("  %-22s %7s  %8d  %14s  %5d" % (dev, share, m["sessions"], _dur(m["median_session_s"]), m["drops"]))
    if s.get("blips"):
        out.append("\nShort interruptions       count  longest  tokens replayed  what came of it")
        for dev, b in sorted(s["blips"].items(), key=str):
            out.append("  %-22s %6d  %7s  %15d  %s" % (dev, b["count"], _dur(b["longest_s"]), b["tokens_replayed"], ", ".join(
                "%d %s" % (n, str(k).replace("_", " ")) for k, n in sorted(b["outcomes"].items(), key=str))))
    out.append("\nPer model                 answers  prompt tokens  new tokens  median tok/s")
    for name, m in s["models"].items():
        out.append("  %-22s %8d  %13d  %10d  %12s" % (name, m["answers"], m["prompt_tokens"], m["new_tokens"],
                                                    "-" if m["median_tok_s"] is None else m["median_tok_s"]))
    out.append("\nAnswers by hour of day (this Mac's clock)")
    hours = ["%02d:00  %d" % (h, n) for h, n in enumerate(s["answers_by_hour"]) if n]
    out += ["  " + h for h in hours] or ["  none"]
    return "\n".join(out)
