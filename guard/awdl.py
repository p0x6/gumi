"""AWDL switch, unprivileged side: where the worker's traffic goes, whether awdl0 is up, and the
client of the privileged helper (awdl_helper.py).  The decision is core.AwdlPolicy (pure, tested).

EVERYTHING THAT TOUCHES macOS HERE IS UNTESTED ON A MAC: the `route`, `networksetup` and
`ifconfig` output formats are assumed (the parsers are tested against those assumed formats
only), and the helper has never been installed or run as root.  See NOTES.md.

No password prompt, ever: this side only talks to a Unix socket.  If the helper is not
installed, not running, or refuses, available() is False and nothing else happens.
"""
import os
import re
import socket
import subprocess

IFACE = "awdl0"


def sh(cmd, timeout=3.0):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


# ---- parsers (pure; assumed formats)
def parse_wifi_devices(text):
    """`networksetup -listallhardwareports` -> set of device names that are Wi-Fi (usually {'en0'})."""
    out, port = set(), None
    for line in text.splitlines():
        m = re.match(r"\s*Hardware Port:\s*(.+)", line)
        if m:
            port = m.group(1).strip()
        m = re.match(r"\s*Device:\s*(\S+)", line)
        if m and port and port.lower() in ("wi-fi", "airport"):
            out.add(m.group(1))
    return out


def parse_route_interface(text):
    """`route -n get <ip>` -> interface name, or None."""
    m = re.search(r"^\s*interface:\s*(\S+)", text, re.M)
    return m.group(1) if m else None


def parse_if_up(text):
    """`ifconfig awdl0` -> True / False, or None if the interface is not there.
    Up means the UP flag is set (what `ifconfig awdl0 down` clears)."""
    m = re.search(r"flags=\w+<([^>]*)>", text)
    if not m:
        return None
    return "UP" in m.group(1).split(",")


def route_is_wifi(ips, run=sh, wifi=None):
    """True if traffic to ANY of the peers leaves over Wi-Fi, False if every one is wired
    (Ethernet, Thunderbolt bridge, loopback), None if it cannot be told.  Addresses are used
    for the lookup only and never logged."""
    wifi = parse_wifi_devices(run(["networksetup", "-listallhardwareports"])) if wifi is None else wifi
    if not wifi or not ips:
        return None
    seen = [parse_route_interface(run(["route", "-n", "get", ip])) for ip in ips]
    seen = [i for i in seen if i]
    if not seen:
        return None
    return any(i in wifi for i in seen)


def awdl_is_up(run=sh):
    return parse_if_up(run(["ifconfig", IFACE]))


class HelperClient:
    """Talks to awdl_helper.py over its Unix socket.  One line out, one line back."""

    def __init__(self, path, run=sh):
        self.path, self.run = path, run

    def _ask(self, line):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(2.0)
            s.connect(self.path)
            s.sendall(line.encode() + b"\n")
            return s.recv(64).decode(errors="replace").strip()
        finally:
            s.close()

    def available(self):
        return os.path.exists(self.path) and os.access(self.path, os.W_OK)

    def down(self, pid=None):
        return self._ask("down %d" % (pid or os.getpid())) == "ok"

    def up(self):
        return self._ask("up") == "ok"

    def is_up(self):
        return awdl_is_up(self.run)
