"""Which network interfaces this Mac has, and what kind each probably is.

The coordinator measures every candidate path itself (service.py, "paths"); the kind is only
a label for people ("Thunderbolt 0.4 ms", "Wi-Fi 9.3 ms") and a hint for `./swarm up`.

    interfaces(home) -> [{"addr": "169.254.12.7", "ifname": "bridge0", "kind": "thunderbolt"}, ...]

kinds: loopback | thunderbolt | link-local | ethernet | wifi | other

macOS only, UNTESTED ON A MAC: parse_ifconfig and parse_hardware_ports were written against
the documented output of `ifconfig` and `networksetup -listallhardwareports` and are checked
here only against sample text typed from memory of that format (tests: links_and_paths).  They
are defensive: anything they do not understand becomes kind "other", which still gets probed
and used if it is the fastest.

TEST ONLY: the file <SWARM_HOME>/test-ifaces, or SWARM_TEST_IFACES, replaces all of it:
    127.0.2.2=thunderbolt,127.0.1.2=wifi
(the file can be rewritten while the node runs: a cable plugged in or pulled).
"""
import os
import re

from . import home

KINDS = ("loopback", "thunderbolt", "link-local", "ethernet", "wifi", "other")
LABEL = {"loopback": "this Mac", "thunderbolt": "Thunderbolt", "link-local": "direct cable", "ethernet": "Ethernet",
         "wifi": "Wi-Fi", "other": "network"}
# rough expectations, used ONLY to word a hint (never to choose a path: paths are measured)
SKIP_IF = ("awdl", "llw", "utun", "gif", "stf", "anpi", "ap", "lo")


def parse_ifconfig(text):
    """`ifconfig` output -> [{"ifname", "addrs": [ipv4...], "active": True|False|None, "members": [...]}]"""
    out, cur = [], None
    for line in (text or "").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+):?\s+(?:flags=|Link encap)", line)
        if m:
            cur = dict(ifname=m.group(1), addrs=[], active=None, members=[], up="UP" in line)
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r"\binet (?:addr:)?(\d+\.\d+\.\d+\.\d+)", line)
        if m:
            cur["addrs"].append(m.group(1))
            continue
        m = re.search(r"\bstatus:\s*(\S+)", line)
        if m:
            cur["active"] = m.group(1) == "active"
            continue
        m = re.search(r"\bmember:\s*(\S+)", line)
        if m:
            cur["members"].append(m.group(1))
    return out


def parse_hardware_ports(text):
    """`networksetup -listallhardwareports` output -> {device name: hardware port name}"""
    out, port = {}, None
    for line in (text or "").splitlines():
        m = re.match(r"\s*Hardware Port:\s*(.+?)\s*$", line)
        if m:
            port = m.group(1)
            continue
        m = re.match(r"\s*Device:\s*(\S+)", line)
        if m and port:
            out[m.group(1)] = port
            port = None
    return out


def classify(ifname, addr, ports=None, members=()):
    """A guess at the kind of link behind one address."""
    ports = ports or {}
    if addr.startswith("127."):
        return "loopback"
    names = [ports.get(ifname, "")] + [ports.get(m, "") for m in members]
    p = " ".join(names).lower()
    if "thunderbolt" in p or "firewire" in p:
        return "thunderbolt"
    if "wi-fi" in p or "wifi" in p or "airport" in p or "wlan" in p:
        return "wifi"
    if "ethernet" in p or " lan" in (" " + p) or "10/100" in p or "gigabit" in p:
        return "ethernet"
    if ifname.startswith("bridge") and addr.startswith("169.254."):
        return "thunderbolt"                    # the Thunderbolt Bridge is the usual bridge with a self-assigned address
    if addr.startswith("169.254."):
        return "link-local"
    if ifname.startswith(("wl", "wlan")):
        return "wifi"
    if ifname.startswith(("eth", "enp", "eno", "ens")):
        return "ethernet"
    return "other"


def from_text(ifconfig_text, ports_text=""):
    """The pure part of interfaces(): both command outputs -> the list."""
    ports = parse_hardware_ports(ports_text)
    out, seen = [], set()
    for i in parse_ifconfig(ifconfig_text):
        if i["ifname"].startswith(SKIP_IF) or i["active"] is False:
            continue
        for a in i["addrs"]:
            if a.startswith("127.") or a in seen:
                continue
            seen.add(a)
            out.append(dict(addr=a, ifname=i["ifname"], kind=classify(i["ifname"], a, ports, i["members"])))
    return out


def _test_spec(hm=None):
    text = None
    try:
        with open(os.path.join((hm or home.Home()).dir, "test-ifaces")) as f:
            text = f.read().strip()
    except OSError:
        text = os.environ.get("SWARM_TEST_IFACES")
    if text is None:
        return None
    out = []
    for part in text.replace("\n", ",").split(","):
        if "=" in part:
            a, k = part.strip().split("=", 1)
            out.append(dict(addr=a, ifname="test", kind=k if k in KINDS else "other"))
    return out


def interfaces(hm=None):
    """Every IPv4 address another Mac could use to reach this one, with a kind.  Never raises."""
    try:
        t = _test_spec(hm)
        if t is not None:
            return t
        if os.environ.get("SWARM_TEST_ADDRS") is not None:      # the older test switch: addresses, no kinds
            return [dict(addr=a, ifname="test", kind="other") for a in home.local_addresses()]
        import sys
        ports = home.sh(["networksetup", "-listallhardwareports"]) if sys.platform == "darwin" else ""
        out = from_text(home.sh(["ifconfig"]), ports)
        known = {i["addr"] for i in out}
        for a in home.local_addresses():                         # whatever ifconfig did not show (routing-table trick)
            if a not in known and not a.startswith("127."):
                out.append(dict(addr=a, ifname="?", kind=classify("?", a)))
        return out
    except Exception:
        return []


def hardware_kinds(ports_text=None):
    """Which kinds of network port this Mac HAS, connected or not: from the names in
    `networksetup -listallhardwareports` ("Thunderbolt 1", "Wi-Fi", "Ethernet").  -> sorted list.
    macOS only, UNTESTED ON A MAC.  TEST ONLY: SWARM_TEST_HWPORTS="thunderbolt,wifi"."""
    t = os.environ.get("SWARM_TEST_HWPORTS")
    if t is not None:
        return sorted(x for x in t.split(",") if x)
    if ports_text is None:
        import sys
        if sys.platform != "darwin":
            return []
        ports_text = home.sh(["networksetup", "-listallhardwareports"])
    out = set()
    for dev, port in parse_hardware_ports(ports_text).items():
        k = classify(dev, "0.0.0.0", {dev: port})
        if k in ("thunderbolt", "ethernet", "wifi"):
            out.add(k)
    return sorted(out)


def label(kind):
    return LABEL.get(kind, "network")


def describe(kind, rtt_ms):
    """'Thunderbolt 0.4 ms' / 'Wi-Fi 9.3 ms' / 'Wi-Fi' when not measured yet."""
    if rtt_ms is None:
        return label(kind)
    return "%s %.1f ms" % (label(kind), rtt_ms)
