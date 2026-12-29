"""Finding other members on the local network.

DISCOVERY IS UNTRUSTED BY DESIGN.  Anything on the same Wi-Fi or cable can
advertise a service called _swarmnet._tcp with any name and any TXT record.
A discovered (host, port) is therefore only a *hint about where to try*:
nothing is sent to it until tls.connect() has completed a mutual TLS
handshake, and the peer's identity is taken from its verified certificate
(tls.peer_device_id), never from what it advertised.

Three sources, merged by find_peers():
  1. explicit peers (--peer host:port)
  2. a static file, <network dir>/peers.txt, one host:port per line
  3. Bonjour/mDNS via the macOS `dns-sd` command (macOS only)

The dns-sd part is written from documentation and Apple's published source,
and has NOT been run on a Mac (see README, "Not tested on macOS"):
  * dns-sd(1) man page: synopsis `dns-sd -R name type domain port [key=value ...]`,
    `dns-sd -B type domain`, `dns-sd -L name type domain`; -R and -B run until
    interrupted.
    https://android.googlesource.com/platform/external/mdnsresponder/+/79bf54e0160febe3d18ac294c46d9695c642d12f/mDNSShared/dns-sd.1
    https://docs.oracle.com/cd/E86824_01/html/E54764/dns-sd-1m.html
  * Clients/dns-sd.c in Apple's mDNSResponder, for the exact output:
    browse rows are printed with "%s %8X %3d %-20s %-20s %s" (Add|Rmv, flags,
    interface, domain, service type, instance name) after a timestamp;
    resolve prints "<fullname> can be reached at %s:%u (interface %d)" and the
    TXT strings on the following line, each preceded by a space.
    https://github.com/apple-oss-distributions/mDNSResponder/blob/main/Clients/dns-sd.c
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import NamedTuple, Optional

from . import pki, store

SERVICE_TYPE = "_swarmnet._tcp"
DOMAIN = "local"


class Peer(NamedTuple):
    host: str
    port: int
    claimed_id: Optional[str]     # what the advertiser SAYS it is; not verified
    source: str                   # "arg", "file" or "dns-sd"


def network_tag(net):
    """Short public tag so several swarms on one LAN can tell their adverts apart."""
    with open(net.ca_pem) as f:
        return pki.fingerprint(f.read()).hex()[:16]


# ---- sources 1 and 2: explicit and static ---------------------------------
def static_peers(net, extra=()):
    peers = [Peer(*store.parse_hostport(p), None, "arg") for p in extra]
    if os.path.exists(net.peers_txt):
        with open(net.peers_txt) as f:
            for line in f:
                line = line.split("#")[0].strip()
                if line:
                    peers.append(Peer(*store.parse_hostport(line), None, "file"))
    return peers


# ---- source 3: dns-sd (macOS) ----------------------------------------------
BROWSE_RE = re.compile(r"^\s*\S+\s+(Add|Rmv)\s+[0-9A-Fa-f]+\s+\d+\s+(\S+)\s+(\S+)\s+(.+?)\s*$")
RESOLVE_RE = re.compile(r"can be reached at\s+(\S+?)\.?:(\d+)\s+\(interface\s+\d+\)")


def parse_browse(lines):
    """Instance names currently advertised, from `dns-sd -B` output lines."""
    present = []
    for line in lines:
        m = BROWSE_RE.match(line)
        if not m:
            continue                      # DATE:, ...STARTING..., header row
        action, name = m.group(1), m.group(4)
        if action == "Add" and name not in present:
            present.append(name)
        elif action == "Rmv" and name in present:
            present.remove(name)
    return present


def parse_resolve(lines):
    """(host, port, txt_dict) from `dns-sd -L` output lines, or None."""
    for i, line in enumerate(lines):
        m = RESOLVE_RE.search(line)
        if not m:
            continue
        txt = {}
        if i + 1 < len(lines) and lines[i + 1].startswith(" "):
            for item in lines[i + 1].split():
                key, _, value = item.partition("=")
                txt[key] = value
        return m.group(1), int(m.group(2)), txt
    return None


def dns_sd_available():
    return sys.platform == "darwin" and shutil.which("dns-sd") is not None


def _run_for(cmd, seconds, done=None):
    """Run a never-ending dns-sd command for a while and return its lines."""
    lines = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def reader():
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))

    threading.Thread(target=reader, daemon=True).start()
    deadline = time.time() + seconds
    while time.time() < deadline and proc.poll() is None:
        if done and done(lines):
            time.sleep(0.2)               # let a trailing TXT line arrive
            break
        time.sleep(0.05)
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
    return list(lines)


def dns_sd_browse(net, seconds=2.0):
    """Peers advertised on the local link for this network.  Untrusted hints."""
    if not dns_sd_available():
        return []
    tag, me = network_tag(net), net.device_id
    peers = []
    for name in parse_browse(_run_for(["dns-sd", "-B", SERVICE_TYPE, DOMAIN], seconds)):
        if name == me:
            continue
        found = parse_resolve(_run_for(["dns-sd", "-L", name, SERVICE_TYPE, DOMAIN], 3.0,
                                       done=lambda ls: parse_resolve(ls) is not None))
        if found and found[2].get("net", tag) == tag:
            peers.append(Peer(found[0], found[1], name, "dns-sd"))
    return peers


class Advert:
    """A running `dns-sd -R` registration; the service is withdrawn on stop()."""

    def __init__(self, proc):
        self.proc = proc

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def advertise(network, port, home=None):
    """Advertise this device on the local link (macOS).  Returns an Advert, or
    None where dns-sd does not exist; callers then rely on peers.txt/--peer.
    Only public values are advertised: the device id and a tag derived from
    the CA certificate fingerprint."""
    net = store.open_network(network, home)
    if not dns_sd_available():
        return None
    proc = subprocess.Popen(
        ["dns-sd", "-R", net.device_id, SERVICE_TYPE, DOMAIN, str(port),
         f"net={network_tag(net)}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return Advert(proc)


def find_peers(network=None, home=None, extra=(), browse_seconds=2.0):
    """All candidate peers: explicit, then peers.txt, then dns-sd.  Every one
    is an untrusted address until tls.connect() succeeds."""
    net = store.open_network(network, home)
    seen, out = set(), []
    for p in static_peers(net, extra) + dns_sd_browse(net, browse_seconds):
        if (p.host, p.port) not in seen:
            seen.add((p.host, p.port))
            out.append(p)
    return out
