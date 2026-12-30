"""Creating the private network, inviting, joining (in either direction of reachability).

Identity is swarmnet's (../../join): the first Mac holds the network's CA; a joiner proves it
has the invite and gets a certificate; afterwards every connection is mutual TLS.  This module
adds what the beta needs around that:

  * the invite also carries every address of the first Mac, its two ports and the model name;
  * `join` tries each address; if none answers (the first Mac's firewall blocks incoming
    connections) the joiner LISTENS instead and the first Mac dials it (`./swarm admit`).
    The enrolment protocol and all its checks are unchanged: only who opens the TCP
    connection differs.  The joiner still verifies the CA against the fingerprint in the
    invite and the founder's proof of the invite secret before it accepts anything.
"""
import base64
import json
import socket
import time

from . import home, netio

home.add_paths()

PREFIX = "swarm1:"
DEFAULT_TTL = 30 * 60


class EnrolError(Exception):
    pass


def _sn():
    import swarmnet                                        # noqa: F401
    from swarmnet import enroll, founder, store, errors
    return enroll, founder, store, errors


def encode_invite(d):
    return PREFIX + base64.urlsafe_b64encode(json.dumps(d, separators=(",", ":")).encode()).rstrip(b"=").decode()


def decode_invite(text):
    text = "".join(str(text).split())
    if not text.startswith(PREFIX):
        raise EnrolError("that is not a swarm invite (it should start with %s). Copy the whole line that "
                         "`./swarm init` or `./swarm invite` printed." % PREFIX)
    try:
        raw = text[len(PREFIX):]
        d = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        d["inv"], d["addrs"], d["ep"], d["cp"]
    except Exception:
        raise EnrolError("the invite is damaged (was part of it cut off when copying?)")
    return d


# --------------------------------------------------------------------------- first Mac
def init(hm, name=None, network=None, model=None, node_port=None, enrol_port=None, cert_days=None):
    enroll, founder, store, errors = _sn()
    if hm.node():
        raise EnrolError("this Mac is already set up (%s). To start again, delete that folder." % hm.dir)
    name = store.clean_name(name or home.default_name())
    import secrets
    network = network or "swarm-" + secrets.token_hex(2)
    node_port = node_port or home.pick_port(home.DEFAULT_NODE_PORT)
    enrol_port = enrol_port or home.pick_port(home.DEFAULT_ENROL_PORT, avoid=(node_port,))
    addrs = home.local_addresses()
    hm.ensure()
    kw = {"cert_days": cert_days} if cert_days else {}
    try:
        f = founder.Founder.create(network, name, addrs[0], enrol_port, hm.net_home, **kw)
    except errors.SwarmnetError as e:
        raise EnrolError(str(e))
    dev = f.net.device_id
    f.grant(dev, "coordinator", "client")
    hm.save_node(dict(role="coordinator", network=network, name=name, device=dev, model=model,
                      node_port=node_port, enrol_port=enrol_port, api_port=home.DEFAULT_API_PORT,
                      coordinator=dict(device=dev, addrs=addrs, port=node_port)))
    return hm.node()


def new_invite(hm, ttl=DEFAULT_TTL):
    enroll, founder, store, errors = _sn()
    node = hm.node()
    if not node or node.get("role") != "coordinator":
        raise EnrolError("only the Mac that ran `./swarm init` can invite others")
    up = hm.running() or {}
    addrs = home.local_addresses()
    ep = up.get("enrol_port") or node["enrol_port"]
    cp = up.get("node_port") or node["node_port"]
    f = founder.Founder(store.open_network(node["network"], hm.net_home))
    inv = f.new_invite(ttl, host=addrs[0], port=ep)
    return encode_invite(dict(inv=inv, addrs=addrs, ep=ep, cp=cp, model=node.get("model"),
                              name=node.get("name"), exp=int(time.time() + ttl)))


def start_founder_service(net, port, log=None):
    """The enrolment / renewal / revocation-list service of the first Mac (a thread).
    Honours the test firewall: with inbound blocked nothing is accepted."""
    enroll, founder, store, errors = _sn()
    if netio.INBOUND != "open":
        hold, _, _ = netio.listener(port)                  # refused, or accepted and never answered
        return hold
    return founder.FounderService(net, "*", port, log=log).start()


def admit(hm, address, log=None, timeout=20.0):
    """First Mac: dial a joiner that is waiting in `./swarm join` and enrol it.  Returns the new
    device id."""
    enroll, founder, store, errors = _sn()
    node = hm.node()
    if not node or node.get("role") != "coordinator":
        raise EnrolError("only the Mac that ran `./swarm init` can admit others")
    try:
        host, port = home.hostport(address, home.DEFAULT_NODE_PORT)
    except ValueError as e:
        raise EnrolError(str(e))
    got = []

    def note(msg):
        if msg.startswith("ENROLLED "):
            got.append(msg.split()[1])
        if log:
            log(msg)
    svc = founder.FounderService.for_dialled(store.open_network(node["network"], hm.net_home), note)
    end = time.time() + timeout
    err = None
    n = 0
    while time.time() < end and not got:
        try:
            conn = socket.create_connection((host, port), timeout=5.0)
        except OSError as e:
            err = e
            if n:                                           # it was there a moment ago: between two steps
                time.sleep(0.2)
                continue
            raise EnrolError(
                "cannot connect to %s:%d (%s).\nIs `./swarm join` still waiting on that Mac, and is this the "
                "address it printed? If that Mac's firewall blocks incoming connections too, neither Mac can "
                "reach the other: allow incoming connections for Python on ONE of them (System Settings > "
                "Network > Firewall) and try again." % (host, port, e))
        n += 1
        svc.serve_dialled(conn, (host, port))
    if not got:
        raise EnrolError("the Mac at %s:%d answered but did not enrol (%s). Is the invite it was given still "
                         "valid? Make a new one with ./swarm invite." % (host, port, err or "no enrolment request"))
    dev = got[0]
    name = (svc.founder.devices().get(dev) or {}).get("name")
    hm.note_peer(dev, "%s:%d" % (host, port), name=name, enrolled=int(time.time()))
    return dev


# --------------------------------------------------------------------------- other Macs
class Unreachable(EnrolError):
    """The first Mac could not be reached at any address in the invite.  .node_port is the port
    this Mac would listen on for `admit`."""

    def __init__(self, msg, node_port):
        super().__init__(msg)
        self.node_port = node_port


def join(hm, invite_text, name=None, model=None, node_port=None, listen=False, wait_s=600.0, say=print,
         fallback=True):
    """Enrol this Mac.  Tries to reach the first Mac; if that fails, waits to be reached
    (fallback=False: raises Unreachable instead, so the caller can decide)."""
    enroll, founder, store, errors = _sn()
    if hm.node():
        raise EnrolError("this Mac is already set up (%s). To join another network, delete that folder first." % hm.dir)
    d = decode_invite(invite_text)
    if d.get("exp") and time.time() > d["exp"]:
        raise EnrolError("this invite has expired. On the first Mac run `./swarm invite` for a fresh one.")
    name = store.clean_name(name or home.default_name())
    node_port = node_port or home.pick_port(home.DEFAULT_NODE_PORT)
    hm.ensure()
    net = None
    errs = []
    if not listen:
        for a in d["addrs"]:
            try:
                net = _try(lambda a=a: enroll.join(d["inv"], name, hm.net_home, peer="%s:%d" % (a, d["ep"]), dial=None),
                           errors)
                via = a
                break
            except _Unreachable as e:
                errs.append("%s:%d (%s)" % (a, d["ep"], e))
    if net is None:
        if not listen and not fallback:
            raise Unreachable("Could not reach the first Mac at %s." % ", ".join(errs), node_port)
        if not listen:
            say("Could not reach the first Mac at %s." % ", ".join(errs))
            say("Its firewall may be blocking incoming connections. That is fine: this Mac now waits for the "
                "first Mac to connect here instead.")
        net = _join_listening(hm, d, name, node_port, wait_s, say, enroll, errors)
        via = d["addrs"][0]
    hm.save_node(dict(role="worker", network=net.name, name=name, device=net.device_id,
                      model=model or d.get("model"), node_port=node_port,
                      coordinator=dict(device=net.config()["founder_id"], name=d.get("name"),
                                       addrs=[via] + [a for a in d["addrs"] if a != via], port=d["cp"])))
    return hm.node()


class _Unreachable(Exception):
    pass


def _try(fn, errors):
    try:
        return fn()
    except errors.Rejected as e:
        if "founder connection failed" in str(e):           # connected, then silence: a firewall that drops
            raise _Unreachable(str(e).split(": ", 1)[-1])
        raise EnrolError("the first Mac refused the invite: %s" % e)
    except errors.SwarmnetError as e:
        if "cannot reach" in str(e):
            raise _Unreachable(str(e).split(": ", 1)[-1])
        raise EnrolError(str(e))


def _join_listening(hm, d, name, node_port, wait_s, say, enroll, errors):
    lsock, port, accepting = netio.listener(node_port)
    mine = home.local_addresses()
    say("")
    say("On the first Mac%s, run:" % (" (%s)" % d["name"] if d.get("name") else ""))
    say("")
    say("    ./swarm admit %s:%d" % (mine[0], port))
    say("")
    if len(mine) > 1:
        say("(if that address does not work, this Mac also has: %s)" % ", ".join(mine[1:]))
    say("Waiting up to %d s ... (Ctrl-C to stop)" % wait_s)
    end = time.time() + wait_s

    def dial():
        if not accepting:
            time.sleep(max(0.0, min(1.0, end - time.time())))
            raise OSError("nothing can connect to this Mac")
        lsock.settimeout(max(0.1, min(5.0, end - time.time())))
        conn, _ = lsock.accept()
        return conn
    last = None
    try:
        while time.time() < end:
            try:
                return enroll.join(d["inv"], name, hm.net_home, dial=dial)
            except errors.Rejected as e:
                if "already been used" in str(e) or "expired" in str(e) or "unknown invite" in str(e):
                    raise EnrolError("the first Mac refused the invite: %s. Make a new one there with "
                                     "./swarm invite." % e)
                last = e                                     # a stray connection: keep waiting
            except errors.SwarmnetError as e:
                last = e
    finally:
        lsock.close()
    raise EnrolError(
        "nobody connected to this Mac within %d s%s.\nNeither Mac could reach the other. Usually that means "
        "both have a firewall that blocks incoming connections, or they are not on the same network. Allow "
        "incoming connections for Python on ONE of the two Macs (System Settings > Network > Firewall), check "
        "that both are on the same Wi-Fi or cable, and run the join again." % (
            wait_s, "" if last is None or "timed out" in str(last) or "nothing can connect" in str(last)
            else " (last attempt: %s)" % last))
