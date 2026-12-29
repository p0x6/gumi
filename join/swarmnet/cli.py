"""Command line: python3 -m swarmnet <command>."""
import argparse
import os
import signal
import socket
import subprocess
import sys
import threading
import time

from . import discovery, enroll, pki, store, tls
from .errors import SwarmnetError, Rejected
from .founder import (Founder, FounderService, DEFAULT_PORT, DEFAULT_CERT_DAYS,
                      DEFAULT_INVITE_TTL)

LISTEN_PORT = 7444


def default_advertise_host():
    """The name other Macs should use to reach this one.  On macOS the Bonjour
    name (<LocalHostName>.local) resolves on any shared link, including a
    Thunderbolt cable, with no DNS server.  (macOS branch untested.)"""
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True,
                                 text=True, timeout=5).stdout.strip()
            if out:
                return out + ".local"
        except (OSError, subprocess.SubprocessError):
            pass
    return socket.gethostname()


def say(*a):
    print(*a, flush=True)


def when(epoch):
    left = epoch - time.time()
    return f"{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(epoch))} ({left / 86400:+.1f} days)"


def cmd_create(a):
    f = Founder.create(a.network or "swarm", a.name, a.host or default_advertise_host(),
                       a.port, a.home, a.days)
    cfg = f.net.config()
    say(f"Created network {f.net.name!r} in {f.net.dir}")
    say(f"This device: {cfg['device_id']} (founder; holds the CA key)")
    say(f"Now run:  python3 -m swarmnet serve     (leave it running)")
    say(f"Invite (one device, valid {a.ttl // 60} min) - give it to the other Mac privately:")
    say(f.new_invite(a.ttl))


def cmd_invite(a):
    say(Founder(store.open_network(a.network, a.home)).new_invite(a.ttl, a.host))


def _wait_forever():
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()


def cmd_serve(a):
    net = store.open_network(a.network, a.home)
    svc = FounderService(net, a.bind, a.port, log=say).start()
    # Not advertised over Bonjour: members reach the founder at the address
    # stored when they joined (or --peer).
    say(f"SERVING {svc.port}")
    _wait_forever()
    svc.close()


def cmd_join(a):
    invite = sys.stdin.readline() if a.invite == "-" else a.invite
    net = enroll.join(invite, a.name, a.home, a.peer, a.force)
    say(f"Joined network {net.name!r} as {net.device_id}")
    say(f"Certificate valid until {when(enroll.cert_expiry(net))}")


def cmd_renew(a):
    say(f"Renewed; certificate valid until {when(enroll.renew(a.network, a.home, a.peer))}")


def cmd_sync(a):
    changed = enroll.sync(a.network, a.home, a.peer)
    say("Revocation list updated" if changed else "Revocation list already current")


def cmd_revoke(a):
    dev = Founder(store.open_network(a.network, a.home)).revoke(a.device)
    say(f"Revoked {dev}. Members reject it once they have the new revocation list "
        f"(they fetch it with 'sync', and on renewal).")


def cmd_devices(a):
    f = Founder(store.open_network(a.network, a.home))
    roles = f.roles()
    for dev_id, d in sorted(f.devices().items()):
        state = "REVOKED" if d["revoked"] else "active"
        say(f"{dev_id:32} {state:8} last certificate until {when(d['not_after'])}"
            f"  roles: {','.join(roles.get(dev_id, [])) or '-'}")


def cmd_role(a):
    names = [r for r in a.roles.split(",") if r and r != "none"]
    dev = Founder(store.open_network(a.network, a.home)).set_roles(a.device, names)
    say(f"{dev} now has roles: {', '.join(names) or 'none'}. Members learn this with the "
        f"revocation list ('sync', renewal, or a push from a peer).")


def cmd_status(a):
    net = store.open_network(a.network, a.home)
    cfg = net.config()
    say(f"network   {net.name}  ({net.dir})")
    say(f"device    {cfg['device_id']}  role={cfg['role']}")
    say(f"founder   {cfg.get('founder_id')} at {cfg['founder']}")
    say(f"cert      valid until {when(enroll.cert_expiry(net))}")
    with open(net.crl_pem) as f:
        number, nxt = pki.crl_check(net.ca_pem, f.read())
    say(f"crl       number {number}, must be refreshed before {when(nxt)}")


def cmd_peers(a):
    net = store.open_network(a.network, a.home)
    peers = discovery.find_peers(net, extra=a.peer or (), browse_seconds=a.seconds)
    if not discovery.dns_sd_available():
        say("(dns-sd not available on this system: showing --peer and peers.txt only)")
    for p in peers:
        say(f"{store.format_hostport(p.host, p.port):40} {p.source:7} "
            f"claims={p.claimed_id or '-'}  (unverified until TLS handshake)")


def cmd_listen(a):
    """Minimal mutual-TLS echo service, for checking that a network works."""
    net = store.open_network(a.network, a.home)
    me = net.device_id
    sock = store.listen_socket(a.bind, a.port)
    listener = tls.wrap_listener(
        sock, net, on_reject=lambda addr, why: say(f"REJECTED {addr[0]}: {why}"))
    port = sock.getsockname()[1]
    advert = discovery.advertise(net, port)
    say(f"LISTENING {port}")

    def serve_one(conn):
        try:
            with conn:
                peer = tls.peer_device_id(conn)
                conn.settimeout(10)
                msg = conn.makefile("r").readline().strip()
                say(f"MESSAGE from {peer}: {msg}")
                conn.sendall(f"{me} received from {peer}: {msg}\n".encode())
        except (OSError, SwarmnetError) as e:
            say(f"connection error: {e}")

    def loop():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=serve_one, args=(conn,), daemon=True).start()

    threading.Thread(target=loop, daemon=True).start()
    _wait_forever()
    if advert:
        advert.stop()


def cmd_ping(a):
    net = store.open_network(a.network, a.home)
    peers = discovery.find_peers(net, extra=a.peer or (), browse_seconds=a.seconds)
    if not peers:
        raise SwarmnetError("no peers found; pass --peer host:port or add them to "
                            + net.peers_txt)
    ok = 0
    for p in peers:
        where = store.format_hostport(p.host, p.port)
        try:
            # The address is untrusted; trust begins only when connect() returns.
            with tls.connect(p.host, p.port, net, expect_device=p.claimed_id, timeout=5) as s:
                s.settimeout(10)
                s.sendall((a.message + "\n").encode())
                say(f"OK {where} is {tls.peer_device_id(s)}: {s.makefile('r').readline().strip()}")
                ok += 1
        except (SwarmnetError, OSError) as e:
            say(f"REJECTED {where}: {e}")
    return 0 if ok == len(peers) else 1


def cmd_demo(a):
    from .demo import run_demo
    return run_demo()


def main(argv=None):
    p = argparse.ArgumentParser(prog="swarmnet", description=__doc__)
    p.add_argument("--home", help="state folder (default ~/.swarmnet or $SWARMNET_HOME)")
    p.add_argument("--network", help="network name (needed only if you have several)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help):
        sp = sub.add_parser(name, help=help)
        sp.set_defaults(fn=fn)
        return sp

    s = add("create", cmd_create, "found a new network on this device and print an invite")
    s.add_argument("--name", help="this device's name (default: hostname)")
    s.add_argument("--host", help="address other devices use to reach this one")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--days", type=float, default=DEFAULT_CERT_DAYS, help="certificate lifetime")
    s.add_argument("--ttl", type=int, default=DEFAULT_INVITE_TTL, help="invite lifetime, seconds")
    s = add("serve", cmd_serve, "founder: run the enrolment/renewal/CRL service")
    s.add_argument("--bind", default="*", help="address to listen on (default: all, IPv4 and IPv6)")
    s.add_argument("--port", type=int)
    s = add("invite", cmd_invite, "founder: print a new one-time invite")
    s.add_argument("--ttl", type=int, default=DEFAULT_INVITE_TTL)
    s.add_argument("--host", help="override the founder address written into the invite")
    s = add("join", cmd_join, "join a network with an invite ('-' reads it from stdin)")
    s.add_argument("invite")
    s.add_argument("--name")
    s.add_argument("--peer", help="founder host:port, overriding the address in the invite")
    s.add_argument("--force", action="store_true")
    for name, fn, help in (("renew", cmd_renew, "get a fresh key and certificate"),
                           ("sync", cmd_sync, "fetch the current revocation list")):
        s = add(name, fn, help)
        s.add_argument("--peer", help="founder host:port, if it has moved")
    s = add("revoke", cmd_revoke, "founder: remove a device from the network")
    s.add_argument("device")
    add("devices", cmd_devices, "founder: list enrolled devices and their roles")
    s = add("role", cmd_role, "founder: set a device's roles (signed list), e.g. role mac-b coordinator,client")
    s.add_argument("device")
    s.add_argument("roles", help="comma-separated role names, or 'none'")
    add("status", cmd_status, "show this device's identity and expiry times")
    for name, fn, help in (("peers", cmd_peers, "list candidate peers (unverified)"),
                           ("ping", cmd_ping, "send a test message to peers over mutual TLS")):
        s = add(name, fn, help)
        s.add_argument("--peer", action="append", help="host:port (repeatable)")
        s.add_argument("--seconds", type=float, default=2.0, help="dns-sd browse time")
        if name == "ping":
            s.add_argument("--message", default="hello")
    s = add("listen", cmd_listen, "run a small mutual-TLS echo service")
    s.add_argument("--bind", default="*", help="address to listen on (default: all, IPv4 and IPv6)")
    s.add_argument("--port", type=int, default=LISTEN_PORT)
    add("demo", cmd_demo, "three processes on localhost, plus four rejected cases")

    a = p.parse_args(argv)
    try:
        return a.fn(a) or 0
    except Rejected as e:
        print(f"REJECTED: {e}", file=sys.stderr)
        return 2
    except SwarmnetError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
