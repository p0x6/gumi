"""Glue between swarmchain and swarmnet (the secure-join package in ../join).

swarmnet gives every enrolled device a certificate from the network's CA and makes connections
that are TLS 1.3 with certificates required and checked on both sides, including the network's
revocation list.  This module is the only place swarmchain touches it:

    sec = Sec(home, network)          # this process's identity: ~/.swarmnet/<network> by default
    sock = sec.connect(addr, expect)  # outgoing; `expect` pins the device id of the far end
    sock, device, serial = sec.accept(tcp_sock)      # incoming, after accept()
    sec.revoked_if_changed()          # serial numbers on the revocation list, when the file changed
    sec.has_role(device, "coordinator")   # the founder's signed role list (swarmnet/roles.py)
    sec.start_maintain(60)            # background: fetch revocation + role lists, renew the certificate
    sec.lists() / sec.install_lists() # hand the signed lists to a peer / take them from one (push)

Roles used by the prototype (a device without the role is refused, whatever its certificate says):
    coordinator   may say hello to workers, create and control conversations, send the harness
                  messages (net, load, stats), and replicate to a backup coordinator
    backup        may be named as a backup coordinator and take a conversation over
    client        may ask a coordinator server (ha.py) for an answer
A device with none of them can only be a worker.

TestNet makes a throw-away network on localhost (a founder plus any number of enrolled devices,
each with its own key in its own folder) for the tests, the measurements and the demo.
"""
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time


def _swarmnet():
    try:
        import swarmnet                     # noqa: F401
    except ImportError:
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.environ.get("SWARMNET_PATH") or os.path.join(here, "join")
        if not os.path.isdir(os.path.join(path, "swarmnet")):
            raise RuntimeError("secure mode needs the swarmnet package: expected it in %s "
                               "(or set SWARMNET_PATH to the folder that contains swarmnet/)" % path)
        sys.path.insert(0, path)
        import swarmnet                     # noqa: F401
    return sys.modules["swarmnet"]


def _serial(sock):
    cert = sock.getpeercert() or {}
    try:
        return int(cert.get("serialNumber", ""), 16)
    except ValueError:
        return None


def not_after(sock):
    """When the peer's certificate expires (epoch seconds), or None.  TLS checks expiry only in
    the handshake; the prototype closes connections that outlive the certificate they began with."""
    import ssl
    try:
        return ssl.cert_time_to_seconds((sock.getpeercert() or {})["notAfter"])
    except Exception:
        return None


class Sec:
    """One device's identity in one swarmnet network."""

    def __init__(self, home=None, network=None):
        _swarmnet()
        from swarmnet import store, tls
        self._tls = tls
        self.net = store.open_network(network, home)
        self.device_id = self.net.device_id
        self._listener = tls.Listener(None, self.net, handshake_timeout=5.0)
        self._lock = threading.Lock()
        self._stamp = None
        from swarmnet import roles
        self._roles_mod = roles
        self.roles = roles.RoleView(self.net)
        self.maintain_log = []          # (time, text): what the background maintenance did
        self.on_lists = None            # called (from the maintenance thread) when a list changed

    def has_role(self, device, *roles):
        """True if the founder's signed role list gives `device` at least one of the roles."""
        return bool(device) and self.roles.has(device, *roles)

    def lists(self):
        """(revocation list PEM, signed role list text or None): safe to hand to any peer."""
        with open(self.net.crl_pem) as f:
            crl = f.read()
        return crl, self._roles_mod.blob(self.net)

    def install_lists(self, crl=None, roles=None):
        """Install lists received from a peer.  Both are verified against the network CA and
        refused if older than what is held, so the sender needs no trust.  True if anything changed."""
        changed = False
        for text, fn in ((crl, lambda t: self._tls.install_crl(self.net, t)),
                         (roles, lambda t: self._roles_mod.install(self.net, t))):
            if text:
                try:
                    changed = bool(fn(text)) or changed
                except Exception:
                    pass
        return changed

    def cert_remaining(self):
        from swarmnet import enroll
        return enroll.cert_expiry(self.net) - time.time()

    def maintain_once(self):
        """Fetch the revocation list and the role list from the founder; renew this device's
        certificate (new key) once half its life is used.  Renewal goes over mutual TLS with the
        current certificate, so a revoked or expired device cannot renew."""
        from swarmnet import enroll
        before = (self._file_stamp(self.net.crl_pem), self.roles.version)
        try:
            what = enroll.maintain(self.net)
        except Exception as e:
            what = "failed: %s" % e
        self.roles._refresh()
        changed = (self._file_stamp(self.net.crl_pem), self.roles.version) != before
        if what != "ok" or changed:
            self.maintain_log.append((time.time(), what))
        if changed and self.on_lists:
            try:
                self.on_lists()
            except Exception:
                pass
        return what

    @staticmethod
    def _file_stamp(path):
        try:
            st = os.stat(path)
            return (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def start_maintain(self, every_s):
        """maintain_once() in the background every `every_s` seconds (and sooner when the
        certificate is close to half-life, so short-lived certificates are renewed in time).
        A founder that cannot be reached is retried next round; meanwhile the lists on disk stay
        in force until the revocation list expires, then every handshake fails closed."""
        def loop():
            while True:
                try:
                    life = self.net.config().get("cert_lifetime_s", 7 * 86400)
                    wait = min(every_s, max(0.5, self.cert_remaining() - life / 2.0))
                except Exception:
                    wait = every_s
                time.sleep(wait)
                self.maintain_once()
        threading.Thread(target=loop, daemon=True, name="swarmnet-maintain").start()

    def connect(self, addr, expect=None, timeout=3.0):
        """Mutual TLS to addr.  Raises (swarmnet.Rejected / SwarmnetError, both OSError-like for
        our purposes) if the far end is not an un-revoked member, or is not the device `expect`."""
        sock = self._tls.connect(addr[0], addr[1], self.net, expect_device=expect, timeout=timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def accept(self, sock):
        """TLS handshake on a freshly accepted TCP socket -> (tls socket, device id, cert serial)."""
        t = self._listener.handshake(sock, None)
        return t, self._tls.peer_device_id(t), _serial(t)

    def peer(self, sock):
        return self._tls.peer_device_id(sock), _serial(sock)

    def revoked(self):
        """Serial numbers on the revocation list currently on disk."""
        from swarmnet import pki
        with open(self.net.crl_pem, "rb") as f:
            out, _ = pki.openssl(["crl", "-noout", "-text"], input=f.read())
        return {int(m, 16) for m in re.findall(r"Serial Number:\s*([0-9A-Fa-f]+)", out.decode(errors="replace"))}

    def revoked_if_changed(self):
        """The revoked serials if the list on disk changed since the last call, else None."""
        try:
            st = os.stat(self.net.crl_pem)
        except OSError:
            return None
        stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
        with self._lock:
            if stamp == self._stamp:
                return None
            bad = self.revoked()
            self._stamp = stamp
            return bad

    def sync(self):
        """Fetch the current revocation list from the founder (True if a newer one was installed)."""
        from swarmnet import enroll
        return enroll.sync(self.net)

    def start_sync(self, every_s):
        """Old name of start_maintain()."""
        self.start_maintain(every_s)


class TestNet:
    """A throw-away network on 127.0.0.1: a founder (CA + enrolment service, a thread in this
    process) and devices enrolled through the real invite protocol, one folder each."""

    def __init__(self, root=None, name="swarmtest", cert_lifetime_s=None):
        _swarmnet()
        from swarmnet.founder import Founder, FounderService
        self.own = root is None
        self.root = root or tempfile.mkdtemp(prefix="swarmchain-net-")
        os.makedirs(self.root, exist_ok=True)
        self.name = name
        self.founder = Founder.create(name, "founder", "127.0.0.1", 1, os.path.join(self.root, "founder"),
                                      **({"cert_days": cert_lifetime_s / 86400.0} if cert_lifetime_s else {}))
        self.svc = FounderService(self.founder.net, "127.0.0.1", 0).start()
        self.closed = False
        if cert_lifetime_s:
            # the founder's own certificate expires too (`swarmnet serve` renews it the same way)
            def keep():
                from swarmnet import enroll
                while not self.closed:
                    time.sleep(max(0.5, cert_lifetime_s / 8.0))
                    try:
                        enroll.maintain(self.founder.net)
                    except Exception:
                        pass
            threading.Thread(target=keep, daemon=True).start()
        self.lock = threading.Lock()
        self.n = 0
        self.homes = {}                 # device id -> home folder

    # Test convenience: the roles a device gets when none are named, by the device name's prefix.
    DEFAULT_ROLES = (("coord", ("coordinator", "backup", "client")), ("primary", ("coordinator", "client")),
                     ("backup", ("coordinator", "backup", "client")), ("client", ("client",)))

    def new_device(self, name=None, home=None, roles=None):
        """Enrol one more device.  Returns (home folder, device id).  roles: names for the
        founder's signed role list; None picks by name prefix (DEFAULT_ROLES), else worker only."""
        from swarmnet import enroll
        with self.lock:
            self.n += 1
            name = name or "dev%d" % self.n
            home = os.path.join(self.root, home or "%s-%d" % (name, self.n))
        net = enroll.join(self.founder.new_invite(600, port=self.svc.port), name, home)
        self.homes[net.device_id] = home
        if roles is None:
            roles = next((r for p, r in self.DEFAULT_ROLES if name.startswith(p)), ())
        if roles:
            self.grant(net.device_id, *roles)
        return home, net.device_id

    def grant(self, device_id, *roles):
        """Give a device roles and let every enrolled device fetch the new list (in a real
        network each device fetches on its own timer, or is pushed the list by its coordinator)."""
        self.founder.grant(device_id, *roles)
        self.sync_all()

    def identity(self, name=None, roles=None):
        return Sec(self.new_device(name, roles=roles)[0], self.name)

    def revoke(self, device_id):
        return self.founder.revoke(device_id)

    def sync_all(self):
        """Every device fetches the revocation list now (in a real network each device does this
        on its own timer; see Sec.start_sync)."""
        from swarmnet import enroll
        for home in list(self.homes.values()):
            try:
                enroll.sync(self.name, home)
            except Exception:
                pass

    def close(self):
        self.closed = True
        try:
            self.svc.close()
        except Exception:
            pass
        if self.own:
            shutil.rmtree(self.root, ignore_errors=True)
