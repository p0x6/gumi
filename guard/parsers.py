"""Parsers for the macOS command output the guard reads. Pure text -> numbers.

Written on Linux from documentation and from memory of real output; the formats
are ASSUMED (see NOTES.md, "Untested on a Mac"). Each returns None for anything
it cannot find, and none of them returns text from the command: only numbers
and booleans leave this module.
"""
import re


def parse_vm_stat(text):
    """`vm_stat` -> bytes: mem_free, mem_reclaimable, mem_wired, mem_compressed, swapout_bytes."""
    m = re.search(r"page size of (\d+) bytes", text)
    if not m:
        return None
    page = int(m.group(1))
    v = {}
    for name, num in re.findall(r'^"?([A-Za-z][A-Za-z \-]*?)"?:\s+(\d+)\.?\s*$', text, re.M):
        v[name.strip().lower()] = int(num)
    if "pages free" not in v:
        return None

    def b(name):
        return None if name not in v else v[name] * page

    file_backed, purgeable = b("file-backed pages"), b("pages purgeable")
    recl = None if file_backed is None and purgeable is None else (file_backed or 0) + (purgeable or 0)
    return {"mem_free": b("pages free"), "mem_reclaimable": recl, "mem_wired": b("pages wired down"),
            "mem_compressed": b("pages occupied by compressor"), "swapout_bytes": b("swapouts"),
            "page_size": page}


def parse_swapusage(text):
    """`sysctl -n vm.swapusage` ('total = 2048.00M  used = 1203.25M  free = ...') -> bytes used."""
    m = re.search(r"used\s*=\s*([\d.]+)([KMG])", text)
    if not m:
        return None
    return int(float(m.group(1)) * {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}[m.group(2)])


def parse_pmset_settings(text):
    """`pmset -g` -> sleep_timer_s, display_sleep_timer_s, sleep_prevented, low_power.

    The "sleep" line can end with "(sleep prevented by <process names>)". Only the
    fact that it is there is kept; the names are never returned or stored.
    """
    out = {"sleep_timer_s": None, "display_sleep_timer_s": None, "sleep_prevented": None, "low_power": None}
    m = re.search(r"^\s*sleep\s+(\d+)(.*)$", text, re.M)
    if m:
        out["sleep_timer_s"] = int(m.group(1)) * 60.0
        out["sleep_prevented"] = "sleep prevented" in m.group(2)
    m = re.search(r"^\s*displaysleep\s+(\d+)", text, re.M)
    if m:
        out["display_sleep_timer_s"] = int(m.group(1)) * 60.0
    m = re.search(r"^\s*lowpowermode\s+(\d+)", text, re.M)
    if m:
        out["low_power"] = m.group(1) != "0"
    else:
        m = re.search(r"^\s*powermode\s+(\d+)", text, re.M)     # 0 automatic, 1 low power, 2 high power
        if m:
            out["low_power"] = m.group(1) == "1"
    return out


def parse_pmset_therm(text):
    """`pmset -g therm` -> 0..3 on the NSProcessInfo scale, or None. A rough mapping."""
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", text)
    if m:
        limit = int(m.group(1))
        return 0 if limit >= 100 else (1 if limit >= 80 else (2 if limit >= 50 else 3))
    m = re.search(r"[Tt]hermal [Ww]arning [Ll]evel\D{0,5}(\d+)", text)
    if m:
        return min(3, int(m.group(1)) + 1) if int(m.group(1)) > 0 else 0
    if re.search(r"No thermal warning level has been recorded", text):
        return 0
    return None
