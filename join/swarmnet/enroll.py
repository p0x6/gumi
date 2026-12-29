"""Member side: join with an invite, renew the certificate, fetch the CRL."""
import contextlib
import hashlib
import hmac
import os
import secrets
import shutil
import socket
import ssl
import time

from . import pki, roles, store, tls, wire
from .errors import SwarmnetError, Rejected
from .founder import Founder, decode_invite, enrol_mac, b64e, b64d


def _dial(ctx, host, port, timeout=10.0, dial=None):
    """TLS-connect to the founder service and read its hello message.

    dial: optional callable returning a connected TCP socket to use instead of connecting to
    host:port.  It lets the TCP connection be opened by the founder (a joiner that the founder
    can reach but not the other way round: the joiner listens, the founder dials).  Nothing
    else changes: this side is still the TLS client and checks the founder exactly as before."""
    try:
        raw = dial() if dial is not None else socket.create_connection((host, port), timeout=timeout)
        raw.settimeout(timeout)
    except OSError as e:
        raise SwarmnetError(f"cannot reach founder at {store.format_hostport(host, port)}: {e}")
    try:
        sock = ctx.wrap_socket(raw)
        return sock, wire.recv_msg(sock)
    except (ssl.SSLError, OSError, SwarmnetError) as e:
        with contextlib.suppress(OSError):
            raw.close()
        raise Rejected(f"founder connection failed: {tls._reason(e)}") from e


def _request(sock, msg):
    try:
        wire.send_msg(sock, msg)
        reply = wire.recv_msg(sock)
    except (ssl.SSLError, OSError) as e:
        raise Rejected(f"founder connection failed: {tls._reason(e)}") from e
    finally:
        with contextlib.suppress(OSError):
            sock.close()
    if not reply.get("ok"):
        raise Rejected(f"founder refused: {reply.get('error', 'no reason given')}")
    return reply


def _check_issued(net_ca_file, cert_pem, key_pem, device_id):
    """A certificate from the founder is only installed if it is for OUR key,
    chains to the pinned CA, and names the device id we were told."""
    if pki.cert_spki_der(cert_pem) != pki.key_spki_der(key_pem):
        raise Rejected("issued certificate is not for this device's key")
    if not pki.verify_chain(net_ca_file, cert_pem):
        raise Rejected("issued certificate does not verify against the network CA")
    if pki.cert_info(cert_pem)["cn"] != device_id:
        raise Rejected("issued certificate names a different device")


def join(invite, name=None, home=None, peer=None, force=False, dial=None):
    """Enrol this device using an invite string.  Returns the Network.

    peer: optional 'host:port' to use instead of the address in the invite
    (e.g. a Thunderbolt link-local address).  Safe: the address is never
    trusted, the CA fingerprint and secret in the invite are.
    """
    inv = decode_invite(invite)
    name = store.check_name("device", name or store.default_device_name())
    host, port = store.parse_hostport(peer) if peer else (inv["host"], inv["port"])
    net = store.Network(inv["net"], home)
    if net.exists() and not force:
        raise SwarmnetError(f"already a member of {net.name!r} ({net.dir}); use --force to replace")
    if time.time() > inv["exp"]:
        raise SwarmnetError("invite has expired; ask the founder for a new one")

    # Everything is assembled in a private staging folder and moved into place
    # only after every check has passed; a failed join changes nothing.
    final = net
    store.make_private_dir(net.home)
    net = store.Network(inv["net"], home, dirname=f".{inv['net']}.joining.{secrets.token_hex(4)}")
    store.make_private_dir(net.dir)
    try:
        _join_staged(net, inv, name, host, port, dial)
        store.make_private_dir(final.dir)
        for f in ("ca.pem", "crl.pem", "device.pem", "config.json", roles.FILE):
            if f != roles.FILE or os.path.exists(os.path.join(net.dir, f)):
                os.replace(os.path.join(net.dir, f), os.path.join(final.dir, f))
    finally:
        shutil.rmtree(net.dir, ignore_errors=True)
    return final


def _join_staged(net, inv, name, host, port, dial=None):
    # Step 1: read the CA certificate over an UNVERIFIED connection and check
    # it against the fingerprint carried in the invite.  Nothing secret is
    # sent on this connection.
    sock, hello = _dial(tls.bootstrap_context(net, verify_peer=False), host, port, dial=dial)
    sock.close()
    ca_pem = hello.get("ca", "")
    if not hmac.compare_digest(pki.fingerprint(ca_pem), inv["fp"]):
        raise Rejected("the server's CA does not match the fingerprint in the invite "
                       "(wrong machine, or someone is intercepting the connection)")
    store.write_public(net.ca_pem, ca_pem)

    # Step 2: reconnect, this time verifying the server against that CA.
    sock, hello = _dial(tls.bootstrap_context(net, verify_peer=True), host, port, dial=dial)
    server_cert = sock.getpeercert(binary_form=True)
    key = pki.gen_key_pem()                 # private key: generated here, stays here
    csr = pki.make_csr(key, name)
    csr_hash = hashlib.sha256(pki.pem_body_der(csr, "CERTIFICATE REQUEST")).digest()
    client_nonce = secrets.token_bytes(32)
    fields = [net.name.encode(), inv["id"].encode(), b64d(hello["nonce"]), client_nonce,
              hashlib.sha256(server_cert).digest(), csr_hash, name.encode()]
    # Step 3: prove knowledge of the secret without sending it.
    reply = _request(sock, {"op": "enrol", "invite": inv["id"], "name": name, "csr": csr,
                            "nonce": b64e(client_nonce),
                            "proof": b64e(enrol_mac(inv["secret"], b"client", fields))})
    cert = reply["cert"]
    expected = enrol_mac(inv["secret"], b"server", fields + [pki.fingerprint(cert)])
    if not hmac.compare_digest(expected, b64d(reply.get("mac", ""))):
        raise Rejected("server did not prove knowledge of the invite secret")
    _check_issued(net.ca_pem, cert, key, reply["device_id"])
    tls.install_crl(net, reply["crl"])
    _install_roles(net, reply)
    store.write_private(net.device_pem, key + cert.encode())
    net.save_config({"network": net.name, "role": "member", "name": name,
                     "device_id": reply["device_id"], "founder_id": reply["founder_id"],
                     "founder": store.format_hostport(host, port),
                     "cert_lifetime_s": int(reply["cert_lifetime_s"])})


def _install_roles(net, reply):
    """The founder's replies carry the signed role list next to the CRL."""
    if reply.get("roles"):
        try:
            return roles.install(net, reply["roles"])
        except SwarmnetError:
            return False            # a bad or older list changes nothing
    return False


def sync(network=None, home=None, peer=None):
    """Fetch the current revocation list (and the signed role list) from the
    founder.  Returns True if a newer revocation list was installed.  Works even
    if our own certificate or CRL has expired, because both lists are trusted
    for their signature, not their transport."""
    net = store.open_network(network, home)
    if net.is_founder():
        return Founder(net).refresh_crl()
    host, port = store.parse_hostport(peer or net.config()["founder"])
    sock, _ = _dial(tls.bootstrap_context(net, verify_peer=True), host, port)
    reply = _request(sock, {"op": "crl"})
    _install_roles(net, reply)
    return tls.install_crl(net, reply["crl"])


def renew(network=None, home=None, peer=None):
    """Replace this device's key and certificate.  Only works while the current
    certificate is still valid and not revoked (it authenticates the request).
    Returns the new expiry time (epoch seconds)."""
    net = store.open_network(network, home)
    cfg = net.config()
    key = pki.gen_key_pem()                 # rotate the key on every renewal
    csr = pki.make_csr(key, cfg["device_id"])
    if net.is_founder():
        f = Founder(net)
        cert = f.issue(csr, cfg["device_id"], cfg["name"])
        f.gen_crl()
    else:
        with contextlib.suppress(SwarmnetError):
            sync(net, peer=peer)            # a fresh CRL first, if reachable
        host, port = store.parse_hostport(peer or cfg["founder"])
        sock, _ = _dial(tls.client_context(net), host, port)
        if tls.peer_device_id(sock) != cfg["founder_id"]:
            sock.close()
            raise Rejected("the renewal server is not this network's founder")
        reply = _request(sock, {"op": "renew", "csr": csr})
        cert = reply["cert"]
        _check_issued(net.ca_pem, cert, key, cfg["device_id"])
        tls.install_crl(net, reply["crl"])
        _install_roles(net, reply)
    store.write_private(net.device_pem, key + cert.encode())   # one atomic rename
    return pki.cert_info(cert)["not_after"]


def cert_expiry(network=None, home=None):
    net = store.open_network(network, home)
    with open(net.device_pem) as f:
        return pki.cert_info(f.read())["not_after"]


def maintain(network=None, home=None):
    """Call this about once an hour from a long-running process.  Fetches the
    revocation list and renews the certificate once half its life is used.
    Returns a short status string; raises SwarmnetError if the founder cannot
    be reached."""
    net = store.open_network(network, home)
    changed = sync(net)
    remaining = cert_expiry(net) - time.time()
    if remaining < net.config().get("cert_lifetime_s", 7 * 86400) / 2:
        renew(net)
        return "renewed"
    return "crl updated" if changed else "ok"
