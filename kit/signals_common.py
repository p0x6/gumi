"""Small helpers shared by signals_history.py, signals_live.py and signals_analyze.py.

Uses only the Python standard library.
"""
import json
import os
import re
import subprocess
import time


def sh(cmd, timeout=10):
    """Run a command and return its text output, or "" if it fails or is missing."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def percentile(values, p):
    """p in 0..100, linear interpolation. None for an empty list."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def median(values):
    return percentile(values, 50)


def fmt_dur(seconds):
    """Human-readable duration: 42 s, 3.5 min, 2.1 h, 1.3 days."""
    if seconds is None:
        return "n/a"
    s = float(seconds)
    if s < 90:
        return f"{s:.0f} s"
    if s < 90 * 60:
        return f"{s / 60:.1f} min"
    if s < 36 * 3600:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} days"


def share(part, whole):
    return "n/a" if not whole else f"{100.0 * part / whole:.0f}%"


def save_json(obj, out_dir, prefix, label=""):
    out_dir = os.path.expanduser(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    name = prefix + "-" + time.strftime("%Y%m%d-%H%M%S")
    label = re.sub(r"[^A-Za-z0-9]+", "-", label or "").strip("-")
    if label:
        name += "-" + label
    path = os.path.join(out_dir, name + ".json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    return path
