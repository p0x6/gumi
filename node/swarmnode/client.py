"""Client side of the coordinator's node port: used by `./swarm chat` and `./swarm status`."""
import os
import time

from . import home, netio

home.add_paths()
from swarmchain import wire                                # noqa: E402


class ClientError(Exception):
    pass


def _targets(hm, node):
    """Addresses of the coordinator's node port, the most likely first."""
    out = []
    up = hm.running()
    if node.get("role") == "coordinator":
        port = (up or {}).get("local_port") or (up or {}).get("node_port") or node.get("node_port")
        out.append(("127.0.0.1", port))
    c = node.get("coordinator") or {}
    for a in c.get("addrs", []):
        if (a, c.get("port")) not in out and c.get("port"):
            out.append((a, c["port"]))
    return out


def connect(hm=None, insecure=None, timeout=3.0):
    """-> (socket, node dict).  Mutual TLS as this Mac's enrolled device, pinned to the coordinator."""
    hm = hm or home.Home()
    node = hm.node()
    if insecure:
        host, port = home.hostport(insecure, home.DEFAULT_NODE_PORT)
        try:
            return wire.connect((host, port), timeout=timeout), {"role": "client"}
        except OSError as e:
            raise ClientError("cannot reach %s:%d: %s" % (host, port, e))
    if node is None:
        raise ClientError("this Mac is not part of a swarm yet (./swarm init on the first Mac, ./swarm join on the others)")
    from swarmchain.secure import Sec
    try:
        sec = Sec(hm.net_home, node["network"])
    except Exception as e:
        raise ClientError("cannot load this Mac's identity from %s: %s" % (hm.net_home, e))
    net = netio.Net(sec)
    errs = []
    for addr in _targets(hm, node):
        try:
            sock, _ = net.connect(addr, expect=(node.get("coordinator") or {}).get("device"), timeout=timeout)
            return sock, node
        except Exception as e:
            errs.append("%s:%s (%s)" % (addr[0], addr[1], str(e) or type(e).__name__))
    if node.get("role") == "coordinator":
        raise ClientError("the swarm is not running on this Mac. Start it with: ./swarm up\n  tried " + ", ".join(errs))
    raise ClientError("cannot reach the coordinator (%s).\nIs `./swarm up` running there? If its firewall blocks "
                      "incoming connections, use chat and the HTTP endpoint on that Mac instead." % ", ".join(errs))


def request(first, hm=None, insecure=None, timeout=3.0):
    """Send one request frame and yield every reply frame until the connection closes."""
    sock, _ = connect(hm, insecure, timeout)
    try:
        wire.send_msg(sock, dict(first, t="client"))
        while True:
            try:
                h, _ = wire.recv_msg(sock)
            except (EOFError, OSError):
                return
            yield h
            if h.get("t") in ("done", "error", "status", "ok"):
                return
    finally:
        netio.close(sock)


def status(hm=None, insecure=None):
    """The coordinator's status, asked directly; if it cannot be reached from here, the copy it
    last pushed to this Mac's running node (with its age).  -> (data, age seconds or None)"""
    hm = hm or home.Home()
    try:
        for h in request({"op": "status"}, hm, insecure):
            if h.get("t") == "status":
                return h["data"], None
            if h.get("t") == "error":
                raise ClientError(h.get("message"))
        raise ClientError("the coordinator closed the connection")
    except ClientError as e:
        snap = hm.read(hm.status_json) if hm.running() is not None else None
        if snap and time.time() - snap.get("received", 0) < 30:
            return snap, time.time() - snap.get("received", 0)
        raise e
