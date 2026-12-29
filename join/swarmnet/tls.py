"""Mutual TLS helpers.

Every context made here:
  * speaks TLS 1.3 only;
  * presents this device's certificate and REQUIRES one from the peer;
  * accepts only certificates signed by this network's CA, inside their
    validity period, and not listed in the network's signed revocation list
    (the CRL is handed to OpenSSL, which checks it during the handshake and
    fails closed if the CRL is missing or past its nextUpdate);
  * does not check hostnames.  Addresses come from discovery, which is
    untrusted; identity is the device id inside the verified certificate.
    Pass expect_device= to connect() when you mean to reach one device.

Contexts are snapshots of the files on disk.  wrap_listener() and connect()
rebuild them whenever the certificate or CRL file changes, so a new CRL takes
effect on the next handshake.  If you call server_context()/client_context()
yourself, call them again after renew/sync.
"""
import contextlib
import os
import socket
import ssl
import threading
import time

from . import pki, store
from .errors import SwarmnetError, Rejected

ACK = b"\x06"


def _require_tls13():
    if not getattr(ssl, "HAS_TLSv1_3", False):
        raise SwarmnetError(
            "this Python's ssl module has no TLS 1.3 (" + ssl.OPENSSL_VERSION + "). "
            "Use a Python built against OpenSSL 1.1.1 or newer.")


def _base_unchecked(purpose, net, verify_peer=True, use_crl=True, present_cert=True):
    _require_tls13()
    ctx = ssl.SSLContext(purpose)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_REQUIRED if verify_peer else ssl.CERT_NONE
    if verify_peer:
        ctx.load_verify_locations(cafile=net.ca_pem)      # the ONLY trust anchor
        ctx.verify_flags |= ssl.VERIFY_X509_STRICT
        if use_crl:
            ctx.load_verify_locations(cafile=net.crl_pem)  # raises if missing
            ctx.verify_flags |= ssl.VERIFY_CRL_CHECK_LEAF
    if present_cert:
        store.check_private(net.device_pem)
        ctx.load_cert_chain(net.device_pem)
    return ctx


def _base(purpose, net, **kw):
    try:
        return _base_unchecked(purpose, net, **kw)
    except (OSError, ssl.SSLError) as e:
        raise SwarmnetError(f"cannot load identity for network {net.name!r} "
                            f"from {net.dir}: {e}") from e


def server_context(network=None, home=None, client_cert="required"):
    """ssl.SSLContext for accepting connections from network members."""
    net = store.open_network(network, home)
    ctx = _base(ssl.PROTOCOL_TLS_SERVER, net)
    if client_cert == "optional":      # founder's enrolment port only
        ctx.verify_mode = ssl.CERT_OPTIONAL
    elif client_cert != "required":
        raise ValueError("client_cert must be 'required' or 'optional'")
    # No session tickets: every connection is a full handshake, so expiry and
    # revocation are re-checked every time.
    ctx.num_tickets = 0
    return ctx


def client_context(network=None, home=None):
    """ssl.SSLContext for connecting to another network member."""
    return _base(ssl.PROTOCOL_TLS_CLIENT, store.open_network(network, home))


def bootstrap_context(net, verify_peer):
    """Client context for talking to the founder before this device can do
    mutual TLS: no client certificate, no CRL.  Used only for (1) reading the
    CA certificate, which is then checked against the invite fingerprint,
    (2) enrolment, which is protected by the invite secret, and (3) fetching
    the CRL, which is verified by its signature."""
    return _base(ssl.PROTOCOL_TLS_CLIENT, net, verify_peer=verify_peer,
                 use_crl=False, present_cert=False)


def peer_device_id(sock):
    """Device id of the authenticated peer (the CN of its verified certificate)."""
    cached = getattr(sock, "swarmnet_peer_id", None)
    if cached:                      # set by Listener.handshake() and connect()
        return cached
    cert = sock.getpeercert()
    if not cert:
        raise SwarmnetError("peer presented no verified certificate")
    for rdn in cert.get("subject", ()):
        for key, value in rdn:
            if key == "commonName":
                return value
    raise SwarmnetError("peer certificate has no device id")


def _stamp(net):
    out = []
    for p in (net.ca_pem, net.crl_pem, net.device_pem):
        try:
            st = os.stat(p)
            out.append((st.st_ino, st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            out.append(None)
    return tuple(out)


class _Cached:
    """Rebuild a context when ca.pem, crl.pem or device.pem changes on disk."""

    def __init__(self, net, build):
        self.net, self.build = net, build
        self.lock = threading.Lock()
        self.stamp = self.ctx = self.cert_der = None

    def get(self):
        with self.lock:
            stamp = _stamp(self.net)
            if self.ctx is None or stamp != self.stamp:
                self.ctx = self.build()
                with open(self.net.device_pem) as f:
                    self.cert_der = pki.cert_der(f.read())
                self.stamp = stamp
            return self.ctx, self.cert_der


class Listener:
    """A listening socket that only hands out mutually authenticated connections."""

    def __init__(self, sock, network=None, home=None, client_cert="required",
                 ack=True, handshake_timeout=5.0, on_reject=None):
        self.sock = sock
        self.net = store.open_network(network, home)
        self.ack = ack
        self.handshake_timeout = handshake_timeout
        self.on_reject = on_reject
        self._cache = _Cached(self.net, lambda: server_context(self.net, client_cert=client_cert))
        self._cache.get()              # fail early if files are missing

    def accept_tcp(self):
        return self.sock.accept()

    def handshake(self, conn, addr):
        """TLS handshake on an accepted TCP connection.  Raises Rejected."""
        try:
            conn.settimeout(self.handshake_timeout)
            ctx, cert_der = self._cache.get()
            tls_sock = ctx.wrap_socket(conn, server_side=True)
            if self.ack:
                # Tell the client its certificate was accepted (see connect()).
                tls_sock.sendall(ACK)
            tls_sock.settimeout(None)
        except (ssl.SSLError, OSError, SwarmnetError) as e:
            with contextlib.suppress(OSError):
                conn.close()
            raise Rejected(_reason(e)) from e
        tls_sock.swarmnet_local_cert = cert_der
        if tls_sock.getpeercert():
            tls_sock.swarmnet_peer_id = peer_device_id(tls_sock)
        return tls_sock

    def accept(self):
        """Block until a member connects; returns (ssl_socket, address).
        Failed handshakes are reported to on_reject(address, reason) and skipped.
        Handshakes run one at a time; a server that must not be stalled by a
        slow stranger should call accept_tcp() and handshake() from threads."""
        while True:
            conn, addr = self.accept_tcp()
            try:
                return self.handshake(conn, addr), addr
            except Rejected as e:
                if self.on_reject:
                    self.on_reject(addr, str(e))

    def close(self):
        self.sock.close()

    def fileno(self):
        return self.sock.fileno()


def wrap_listener(sock, network=None, home=None, on_reject=None):
    """Wrap a bound, listening TCP socket.  Use .accept() on the result."""
    return Listener(sock, network, home, on_reject=on_reject)


_client_caches = {}
_client_lock = threading.Lock()


def connect(host, port, network=None, home=None, expect_device=None, timeout=10.0):
    """Connect to a member and return an ssl socket, or raise Rejected.

    Returns only after the *server* has accepted our certificate too: in
    TLS 1.3 the client finishes its handshake before the server has checked
    the client certificate, so the Listener sends one acknowledgement byte
    after a successful handshake and we wait for it here.  (Use connect()
    with wrap_listener(); a plain server_context() server sends no such byte.)
    """
    net = store.open_network(network, home)
    with _client_lock:
        cache = _client_caches.setdefault(net.dir, _Cached(net, lambda: client_context(net)))
    ctx, _ = cache.get()
    try:
        raw = socket.create_connection((host, port), timeout=timeout)
    except OSError as e:
        raise SwarmnetError(f"cannot reach {store.format_hostport(host, port)}: {e}") from e
    try:
        sock = ctx.wrap_socket(raw)
        if sock.recv(1) != ACK:
            raise Rejected("peer closed the connection without accepting our certificate")
        sock.swarmnet_peer_id = peer_device_id(sock)
        if expect_device is not None and sock.swarmnet_peer_id != expect_device:
            raise Rejected(f"peer is {sock.swarmnet_peer_id!r}, expected {expect_device!r}")
        sock.settimeout(None)
        return sock
    except (ssl.SSLError, OSError, SwarmnetError) as e:
        with contextlib.suppress(OSError):
            raw.close()
        if isinstance(e, Rejected):
            raise
        raise Rejected(_reason(e)) from e


def _reason(e):
    if isinstance(e, ssl.SSLCertVerificationError):
        return f"certificate verification failed: {e.verify_message}"
    if isinstance(e, ssl.SSLError):
        return (e.reason or str(e)).replace("_", " ").lower()
    if isinstance(e, socket.timeout):
        return "timed out"
    return str(e) or type(e).__name__


def install_crl(network, crl_pem, home=None):
    """Install a revocation list received from anywhere (founder or any peer).
    It must be signed by the network CA and must not be older than the one we
    have (no rollback to a list that predates a revocation).  Returns True if
    it replaced the current list."""
    net = store.open_network(network, home)
    number, next_update = pki.crl_check(net.ca_pem, crl_pem)
    if next_update < time.time():
        raise SwarmnetError("received revocation list has already expired")
    if os.path.exists(net.crl_pem):
        with open(net.crl_pem) as f:
            try:
                have, _ = pki.crl_check(net.ca_pem, f.read())
            except SwarmnetError:
                have = -1
        if number < have:
            raise SwarmnetError("received revocation list is older than the current one")
        if number == have:
            return False
    store.write_public(net.crl_pem, crl_pem)
    return True
