#!/usr/bin/env python3
"""swarmnet tests.  Plain python3, no framework:  python3 tests/run_tests.py

Everything runs on localhost with real TCP sockets and the real `openssl`
tool.  The founder service and listeners run as threads here; the separate
`python3 -m swarmnet demo` exercises the same paths with separate processes.
"""
import contextlib
import hashlib
import json
import os
import secrets
import shutil
import socket
import ssl
import stat
import sys
import tempfile
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swarmnet import discovery, enroll, pki, store, tls, wire          # noqa: E402
from swarmnet.errors import Rejected, SwarmnetError                      # noqa: E402
from swarmnet.founder import (Founder, FounderService, MAX_INVITE_FAILURES,   # noqa: E402
                              b64d, b64e, decode_invite, encode_invite, enrol_mac)

for var in ("SWARMNET_HOME", "SWARMNET_NETWORK"):
    os.environ.pop(var, None)


# ---------------------------------------------------------------- helpers --
class Env:
    """A throw-away founder (service on 127.0.0.1) plus any number of joiners."""

    def __init__(self, cert_days=7):
        self.tmp = tempfile.mkdtemp(prefix="swarmnet-test-")
        self.closers = []
        self.founder = Founder.create("testnet", "founder", "127.0.0.1", 1,
                                      self.home("founder"), cert_days)
        self.fnet = self.founder.net
        self.log = []
        self.svc = FounderService(self.fnet, "127.0.0.1", 0, log=self.log.append).start()
        self.closers.append(self.svc.close)
        self.addr = f"127.0.0.1:{self.svc.port}"

    def home(self, who):
        return os.path.join(self.tmp, who)

    def invite(self, ttl=600):
        return self.founder.new_invite(ttl, port=self.svc.port)

    def join(self, who, invite=None, **kw):
        return enroll.join(invite or self.invite(), who, self.home(who), **kw)

    def invite_record(self, invite):
        return self.founder._load("invites.json")[decode_invite(invite)["id"]]

    def echo(self, net):
        """Mutual-TLS echo listener for `net`.  Returns (port, list_of_rejections)."""
        sock = socket.create_server(("127.0.0.1", 0))
        sock.settimeout(0.2)           # so the loop can stop without a dangling accept()
        rejects, stop = [], threading.Event()
        listener = tls.wrap_listener(sock, net, on_reject=lambda a, why: rejects.append(why))

        def loop():
            while not stop.is_set():
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(5)
                    with contextlib.suppress(OSError):
                        data = conn.recv(100)
                        if data:
                            conn.sendall(tls.peer_device_id(conn).encode() + b"|" + data)
            sock.close()

        t = threading.Thread(target=loop, daemon=True)
        t.start()
        self.closers.append(lambda: (stop.set(), t.join(timeout=5)))
        return sock.getsockname()[1], rejects

    def close(self):
        for c in self.closers:
            with contextlib.suppress(Exception):
                c()
        shutil.rmtree(self.tmp, ignore_errors=True)


def talk(net, port, expect_device=None):
    """Connect as `net` to a local echo listener; returns 'peer_seen_by_server|msg'."""
    with tls.connect("127.0.0.1", port, net, expect_device=expect_device, timeout=5) as s:
        s.settimeout(5)
        s.sendall(b"hi")
        return tls.peer_device_id(s), s.recv(200).decode()


def raises(exc, needle, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        assert needle.lower() in str(e).lower(), f"expected {needle!r} in error, got: {e}"
        return str(e)
    raise AssertionError(f"expected {exc.__name__}({needle!r}), but the call succeeded")


def wait_for(pred, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def edit_invite(invite, **changes):
    d = json.loads(b64d(invite[len("swarmnet1:"):]))
    d.update(changes)
    return encode_invite(d)


def device_parts(net):
    """(key_pem, cert_pem) from a device.pem."""
    with open(net.device_pem) as f:
        text = f.read()
    i = text.index("-----BEGIN CERTIFICATE-----")
    return text[:i].encode(), text[i:]


def raw_enrol(env, invite, csr_sent, csr_for_mac=None, name="mallory", nonce_from=None):
    """Hand-built enrolment request, for sending things join() never would."""
    inv = decode_invite(invite)
    ctx = tls.bootstrap_context(env.fnet, verify_peer=True)
    sock, hello = enroll._dial(ctx, "127.0.0.1", env.svc.port)
    server_nonce = b64d((nonce_from or hello)["nonce"])
    client_nonce = secrets.token_bytes(32)
    mac_csr = csr_for_mac or csr_sent
    try:
        csr_hash = hashlib.sha256(pki.pem_body_der(mac_csr, "CERTIFICATE REQUEST")).digest()
    except SwarmnetError:
        csr_hash = b"\0" * 32
    fields = [inv["net"].encode(), inv["id"].encode(), server_nonce, client_nonce,
              hashlib.sha256(sock.getpeercert(True)).digest(), csr_hash, name.encode()]
    return enroll._request(sock, {
        "op": "enrol", "invite": inv["id"], "name": name, "csr": csr_sent,
        "nonce": b64e(client_nonce),
        "proof": b64e(enrol_mac(inv["secret"], b"client", fields))})


def new_csr(name="mallory"):
    key = pki.gen_key_pem()
    return key, pki.make_csr(key, name)


# ------------------------------------------------------------------ tests --
def test_enrolment_happy_path(env):
    bob = env.join("bob")
    carol = env.join("carol")
    assert bob.device_id.startswith("bob-") and carol.device_id.startswith("carol-")
    _, cert = device_parts(bob)
    info = pki.cert_info(cert)
    assert info["cn"] == bob.device_id and info["ou"] == "bob"
    assert 6.9 * 86400 < info["not_after"] - time.time() <= 7 * 86400, "default lifetime is 7 days"
    text = pki.openssl(["x509", "-noout", "-text"], input=cert.encode())[0].decode()
    assert "CA:FALSE" in text and "prime256v1" in text
    # The key in device.pem was generated locally and matches the certificate.
    key, _ = device_parts(bob)
    assert pki.key_spki_der(key) == pki.cert_spki_der(cert)
    # Mutual TLS in every direction; each side reads the other's id from its certificate.
    port_b, rej = env.echo(bob)
    port_f, _ = env.echo(env.fnet)
    assert talk(carol, port_b) == (bob.device_id, f"{carol.device_id}|hi")
    assert talk(env.fnet, port_b) == (bob.device_id, f"{env.fnet.device_id}|hi")
    assert talk(bob, port_f) == (env.fnet.device_id, f"{bob.device_id}|hi")
    assert rej == []
    assert env.invite_record(env.invite())["used"] is False


def test_tls13_and_context_settings(env):
    bob = env.join("bob")
    for ctx in (tls.server_context(bob), tls.client_context(bob)):
        assert ctx.minimum_version == ctx.maximum_version == ssl.TLSVersion.TLSv1_3
        assert ctx.verify_mode == ssl.CERT_REQUIRED
        assert ctx.verify_flags & ssl.VERIFY_CRL_CHECK_LEAF
    port, rej = env.echo(bob)
    with tls.connect("127.0.0.1", port, env.fnet) as s:
        assert s.version() == "TLSv1.3"
    # A client that only offers TLS 1.2 gets nowhere.
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    ctx.load_verify_locations(env.fnet.ca_pem)
    ctx.load_cert_chain(env.fnet.device_pem)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
            ctx.wrap_socket(raw)
        raise AssertionError("TLS 1.2 handshake succeeded")
    except ssl.SSLError:
        pass
    assert wait_for(lambda: len(rej) == 1), rej


def test_private_key_file_permissions(env):
    bob = env.join("bob")
    private = [os.path.join(env.fnet.ca_dir, "ca.key"), env.fnet.device_pem, bob.device_pem,
               os.path.join(env.fnet.ca_dir, "invites.json"), bob.config_json]
    for p in private:
        assert mode(p) == 0o600, f"{p} has mode {mode(p):o}"
    for d in (env.fnet.dir, env.fnet.ca_dir, bob.dir, bob.home):
        assert mode(d) == 0o700, f"{d} has mode {mode(d):o}"
    # No private key anywhere else under either state folder.
    for root in (env.home("founder"), env.home("bob")):
        for dirpath, _, files in os.walk(root):
            for f in files:
                p = os.path.join(dirpath, f)
                with open(p, "rb") as fh:
                    if b"PRIVATE KEY" in fh.read():
                        assert p in private and mode(p) == 0o600, f"key material in {p}"
    assert not os.path.exists(os.path.join(bob.dir, "ca")), "a member must not hold CA files"
    # A key file that others can read is refused, not silently used.
    os.chmod(bob.device_pem, 0o644)
    raises(SwarmnetError, "readable by other users", tls.client_context, bob)
    raises(SwarmnetError, "readable by other users", tls.server_context, bob)


def test_expired_invite(env):
    inv = env.invite(ttl=1)
    time.sleep(2.1)
    # The joiner notices by itself...
    raises(SwarmnetError, "expired", env.join, "bob", inv)
    # ...and a joiner that lies about the expiry is refused by the founder.
    forged = edit_invite(inv, exp=int(time.time()) + 3600)
    raises(Rejected, "invite has expired", env.join, "bob", forged)
    assert not os.path.exists(env.home("bob") + "/testnet")
    assert env.invite_record(inv)["used"] is False


def test_reused_invite(env):
    inv = env.invite()
    env.join("bob", inv)
    raises(Rejected, "already been used", env.join, "carol", inv)
    assert not os.path.exists(os.path.join(env.home("carol"), "testnet")), "failed join left state"
    assert sorted(d["name"] for d in env.founder.devices().values()) == ["bob", "founder"]


def test_invite_race_enrols_exactly_one(env):
    inv = env.invite()
    results = []

    def attempt(who):
        try:
            env.join(who, inv)
            results.append("ok")
        except Rejected as e:
            results.append(str(e))

    threads = [threading.Thread(target=attempt, args=(f"racer{i}",)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count("ok") == 1, results
    assert len(env.founder.devices()) == 2, env.founder.devices()


def test_wrong_fingerprint(env):
    inv = env.invite()
    bad = edit_invite(inv, fp=b64e(hashlib.sha256(b"some other CA").digest()))
    raises(Rejected, "does not match the fingerprint", env.join, "bob", bad)
    rec = env.invite_record(inv)
    assert rec["used"] is False and rec["failures"] == 0, "nothing may reach the founder"
    assert not any("enrol" in line for line in env.log), env.log
    assert not os.path.exists(os.path.join(env.home("bob"), "testnet"))
    # Same thing seen from the other side: an impostor "founder" with its own CA
    # sitting at the address in a genuine invite.
    other = Env()
    try:
        redirected = edit_invite(inv, port=other.svc.port)
        raises(Rejected, "does not match the fingerprint", env.join, "bob", redirected)
        assert not any("enrol" in line.lower() for line in other.log), other.log
    finally:
        other.close()


def test_wrong_secret(env):
    inv = env.invite()
    bad = edit_invite(inv, secret=b64e(secrets.token_bytes(20)))
    raises(Rejected, "proof is wrong", env.join, "bob", bad)
    rec = env.invite_record(inv)
    assert rec["used"] is False and rec["failures"] == 1
    assert len(env.founder.devices()) == 1
    env.join("bob", inv)                       # the real invite still works once
    # Guessing is capped: after MAX_INVITE_FAILURES wrong proofs the invite is void,
    # even for someone who then presents the right secret.
    inv2 = env.invite()
    bad2 = edit_invite(inv2, secret=b64e(secrets.token_bytes(20)))
    for _ in range(MAX_INVITE_FAILURES):
        raises(Rejected, "proof is wrong", env.join, "eve", bad2)
    raises(Rejected, "locked", env.join, "carol", inv2)
    raises(Rejected, "unknown invite", env.join, "eve", edit_invite(inv2, id="000000000000"))


def test_replayed_proof(env):
    """A proof computed for one connection is useless on another."""
    inv = env.invite()
    _, csr = new_csr()
    ctx = tls.bootstrap_context(env.fnet, verify_peer=True)
    sock, old_hello = enroll._dial(ctx, "127.0.0.1", env.svc.port)   # first connection
    sock.close()
    raises(Rejected, "proof is wrong", raw_enrol, env, inv, csr, nonce_from=old_hello)
    assert env.invite_record(inv)["used"] is False
    assert raw_enrol(env, inv, csr)["ok"]      # same request, fresh nonce: accepted


def test_tampered_csr(env):
    inv = env.invite()
    _, csr = new_csr()
    # (a) one bit of the CSR's signature flipped: not a valid proof of possession.
    der = bytearray(pki.pem_body_der(csr, "CERTIFICATE REQUEST"))
    der[-3] ^= 0x01
    import base64
    broken = ("-----BEGIN CERTIFICATE REQUEST-----\n" + base64.encodebytes(bytes(der)).decode()
              + "-----END CERTIFICATE REQUEST-----\n")
    raises(Rejected, "signature is invalid", raw_enrol, env, inv, broken)
    # (b) the subject changed after signing.
    der = bytearray(pki.pem_body_der(csr, "CERTIFICATE REQUEST"))
    i = bytes(der).index(b"mallory")
    der[i] ^= 0x01
    broken2 = ("-----BEGIN CERTIFICATE REQUEST-----\n" + base64.encodebytes(bytes(der)).decode()
               + "-----END CERTIFICATE REQUEST-----\n")
    raises(Rejected, "invalid", raw_enrol, env, inv, broken2)
    # (c) a valid proof for CSR A sent with CSR B (key substitution in transit).
    _, other_csr = new_csr()
    raises(Rejected, "proof is wrong", raw_enrol, env, inv, other_csr, csr_for_mac=csr)
    # (d) not a CSR at all.
    raises(Rejected, "", raw_enrol, env, inv, "-----BEGIN CERTIFICATE REQUEST-----\nAAAA\n"
           "-----END CERTIFICATE REQUEST-----\n")
    rec = env.invite_record(inv)
    assert rec["used"] is False and rec["failures"] == 1, rec   # only (c) reached the proof check
    assert len(env.founder.devices()) == 1, "no certificate may have been issued"


def test_csr_cannot_request_ca_powers(env):
    """A CSR asking for CA:TRUE gets an ordinary leaf certificate."""
    key = pki.gen_key_pem()
    cnf = ("[req]\ndistinguished_name=dn\nprompt=no\nreq_extensions=ext\n[dn]\nCN=evil\n"
           "[ext]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=keyCertSign\n")
    csr = pki._with_temp(cnf, lambda c: pki._with_temp(key, lambda k: pki.openssl(
        ["req", "-new", "-key", k, "-config", c])[0])).decode()
    assert "CA:TRUE" in pki.openssl(["req", "-noout", "-text"], input=csr.encode())[0].decode()
    cert = raw_enrol(env, env.invite(), csr)["cert"]
    text = pki.openssl(["x509", "-noout", "-text"], input=cert.encode())[0].decode()
    assert "CA:FALSE" in text and "CA:TRUE" not in text and "Certificate Sign" not in text
    assert "O = testnet" in text or "O=testnet" in text


def test_member_cannot_relay_enrolment(env):
    """An existing member sits between a joiner and the founder, forwarding
    messages.  Its certificate is valid for the network, so TLS alone would not
    notice; the proof is bound to the TLS server certificate, so the founder does."""
    mallory = env.join("mallory")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(mallory.device_pem)
    lsock = socket.create_server(("127.0.0.1", 0))
    lsock.settimeout(0.2)
    stop = threading.Event()

    def relay():
        while not stop.is_set():
            try:
                conn, _ = lsock.accept()
            except socket.timeout:
                continue
            try:
                conn.settimeout(5)
                with ctx.wrap_socket(conn, server_side=True) as victim:
                    up, hello = enroll._dial(tls.bootstrap_context(mallory, True),
                                             "127.0.0.1", env.svc.port)
                    with up:
                        wire.send_msg(victim, hello)
                        wire.send_msg(up, wire.recv_msg(victim))
                        wire.send_msg(victim, wire.recv_msg(up))
            except (SwarmnetError, OSError):
                pass

    t = threading.Thread(target=relay, daemon=True)
    t.start()
    env.closers.append(lambda: (stop.set(), t.join(timeout=5), lsock.close()))
    inv = env.invite()
    raises(Rejected, "proof is wrong", env.join, "victim", inv,
           peer=f"127.0.0.1:{lsock.getsockname()[1]}")
    assert env.invite_record(inv)["used"] is False
    assert "victim" not in [d["name"] for d in env.founder.devices().values()]


def test_no_certificate_and_wrong_ca(env):
    bob = env.join("bob")
    port, rej = env.echo(bob)
    other = Env()
    try:
        def attempt(cert_file):
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.check_hostname = False
            ctx.load_verify_locations(bob.ca_pem)       # the attacker knows the public CA cert
            if cert_file:
                ctx.load_cert_chain(cert_file)
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
                    with ctx.wrap_socket(raw) as s:
                        return s.recv(1)
            except (ssl.SSLError, OSError) as e:
                return e
        got = attempt(None)
        assert isinstance(got, Exception) or got == b"", got
        assert wait_for(lambda: len(rej) == 1) and "did not return a certificate" in rej[0], rej
        got = attempt(other.fnet.device_pem)
        assert isinstance(got, Exception) or got == b"", got
        assert wait_for(lambda: len(rej) == 2) and "verification failed" in rej[1], rej
        # A member of the other network using the real helpers is refused as well,
        # here because it does not trust our CA.
        raises(Rejected, "verification failed", talk, other.fnet, port)
        # And our own client refuses a server from the other network.
        port_other, _ = other.echo(other.fnet)
        raises(Rejected, "verification failed", talk, bob, port_other)
        # Plain TCP garbage.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
            raw.sendall(b"GET / HTTP/1.0\r\n\r\n")
            raw.settimeout(5)
            with contextlib.suppress(OSError):
                assert raw.recv(100) != b"\x06"
        assert talk(env.fnet, port)[1].endswith("|hi"), "listener must still serve members"
    finally:
        other.close()


def test_expect_device(env):
    """An address that turns out to be a different member is refused when the
    caller says which device it meant to reach."""
    bob, carol = env.join("bob"), env.join("carol")
    port_c, _ = env.echo(carol)
    assert talk(bob, port_c, expect_device=carol.device_id)[0] == carol.device_id
    raises(Rejected, "expected", talk, bob, port_c, expect_device=env.fnet.device_id)


def test_expired_certificate(env):
    bob = env.join("bob")
    port_f, rej = env.echo(env.fnet)
    assert talk(bob, port_f)[1].startswith(bob.device_id)
    key, _ = device_parts(bob)
    # (a) A certificate whose validity ended an hour ago, genuinely signed by the CA.
    past = env.founder.issue(pki.make_csr(key, "x"), bob.device_id, "bob",
                             not_before=time.time() - 7200, not_after=time.time() - 3600)
    store.write_private(bob.device_pem, key + past.encode())
    raises(Rejected, "expired", talk, bob, port_f)                 # as a client
    assert wait_for(lambda: rej) and "certificate has expired" in rej[-1], rej
    port_b, _ = env.echo(bob)
    raises(Rejected, "certificate has expired", talk, env.fnet, port_b)    # as a server
    raises(Rejected, "expired", enroll.renew, bob)                 # too late to renew
    # (b) A certificate that expires while we watch.
    short = env.founder.issue(pki.make_csr(key, "x"), bob.device_id, "bob",
                              not_after=time.time() + 2)
    store.write_private(bob.device_pem, key + short.encode())
    assert talk(bob, port_f)[1].startswith(bob.device_id), "valid for two more seconds"
    time.sleep(3.2)
    n = len(rej)
    raises(Rejected, "expired", talk, bob, port_f)
    assert wait_for(lambda: len(rej) > n) and "certificate has expired" in rej[-1], rej


def test_revoked_certificate(env):
    bob, carol = env.join("bob"), env.join("carol")
    port_f, rej_f = env.echo(env.fnet)
    port_c, rej_c = env.echo(carol)
    port_b, _ = env.echo(bob)
    assert talk(bob, port_f) and talk(bob, port_c) and talk(env.fnet, port_b)
    old_crl = open(env.fnet.crl_pem).read()

    assert env.founder.revoke("bob") == bob.device_id
    # The founder has the new list at once: bob is refused as a client...
    raises(Rejected, "revoked", talk, bob, port_f)
    assert wait_for(lambda: rej_f) and "certificate revoked" in rej_f[-1], rej_f
    # ...and as a server.
    raises(Rejected, "certificate revoked", talk, env.fnet, port_b)
    # Carol has not fetched the new list yet.  This is the revocation window,
    # asserted here so that it is not forgotten: she still accepts bob.
    assert talk(bob, port_c)[1].startswith(bob.device_id)
    assert enroll.sync(carol) is True
    raises(Rejected, "revoked", talk, bob, port_c)      # same listener, no restart
    assert wait_for(lambda: rej_c) and "certificate revoked" in rej_c[-1], rej_c
    raises(Rejected, "certificate revoked", talk, carol, port_b)
    # A revoked device cannot renew, and fetching the CRL does not help it.
    raises(Rejected, "revoked", enroll.renew, bob)
    # Carol cannot be talked back into the older list, nor into a list from another CA.
    raises(SwarmnetError, "older than the current one", tls.install_crl, carol, old_crl)
    other = Env()
    try:
        raises(SwarmnetError, "not signed by this network", tls.install_crl, carol,
               open(other.fnet.crl_pem).read())
    finally:
        other.close()
    raises(Rejected, "revoked", talk, bob, port_c)
    # Everyone else carries on.
    assert talk(carol, port_f)[1].startswith(carol.device_id)
    assert env.founder.devices()[bob.device_id]["revoked"] is True


def test_revocation_list_fails_closed(env):
    bob = env.join("bob")
    port_f, _ = env.echo(env.fnet)
    # Past its nextUpdate: bob can no longer verify anyone, so he connects to no one.
    stale, _ = pki.openssl(["ca", "-gencrl", "-config", "openssl.cnf", "-crlexts", "crl_ext",
                            "-crlsec", "1"], cwd=env.fnet.ca_dir)
    store.write_public(bob.crl_pem, stale)
    time.sleep(2.1)
    raises(Rejected, "crl has expired", talk, bob, port_f)
    # sync still works in that state (the list is trusted by signature), and repairs it.
    env.founder.gen_crl()
    assert enroll.sync(bob) is True
    assert talk(bob, port_f)[1].startswith(bob.device_id)
    # Missing: no context at all.
    os.unlink(bob.crl_pem)
    raises(SwarmnetError, "cannot load identity", tls.server_context, bob)
    raises(SwarmnetError, "cannot load identity", tls.client_context, bob)
    # Garbage is not installed.
    raises(SwarmnetError, "", tls.install_crl, bob, "not a crl")


def test_renewal(env):
    bob = env.join("bob")
    port_b, _ = env.echo(bob)                 # listener started BEFORE the renewal
    port_f, _ = env.echo(env.fnet)
    key1, cert1 = device_parts(bob)
    info1 = pki.cert_info(cert1)
    time.sleep(1.1)
    expiry = enroll.renew(bob)                # old certificate still valid: allowed
    key2, cert2 = device_parts(bob)
    info2 = pki.cert_info(cert2)
    assert info2["serial"] != info1["serial"]
    assert info2["cn"] == info1["cn"] == bob.device_id, "device id survives renewal"
    assert key2 != key1 and pki.key_spki_der(key2) == pki.cert_spki_der(cert2), "key is rotated"
    assert expiry == info2["not_after"] > info1["not_after"]
    assert mode(bob.device_pem) == 0o600
    assert talk(bob, port_f)[1].startswith(bob.device_id)
    # bob's running listener now presents the NEW certificate, without a restart.
    with tls.connect("127.0.0.1", port_b, env.fnet) as s:
        assert s.getpeercert()["serialNumber"].upper() == info2["serial"]
    # Renewal needs the client certificate: without one the founder refuses.
    sock, _ = enroll._dial(tls.bootstrap_context(bob, True), "127.0.0.1", env.svc.port)
    raises(Rejected, "requires your current certificate", enroll._request, sock,
           {"op": "renew", "csr": new_csr()[1]})
    # The founder renews its own certificate locally.
    f1 = pki.cert_info(device_parts(env.fnet)[1])["serial"]
    enroll.renew(env.fnet)
    assert pki.cert_info(device_parts(env.fnet)[1])["serial"] != f1
    assert talk(bob, port_f)[1].startswith(bob.device_id)
    # maintain(): nothing to do with a fresh certificate; renews once half its life is gone.
    assert enroll.maintain(bob) in ("ok", "crl updated")
    key, _ = device_parts(bob)
    half_gone = env.founder.issue(pki.make_csr(key, "x"), bob.device_id, "bob",
                                  not_after=time.time() + 3 * 86400)
    store.write_private(bob.device_pem, key + half_gone.encode())
    assert enroll.maintain(bob) == "renewed"
    assert enroll.cert_expiry(bob) - time.time() > 6.9 * 86400


def test_discovery_is_only_a_hint(env):
    # Parsers, fed text laid out as Apple's dns-sd.c prints it.  SYNTHETIC input:
    # this was not captured from a Mac.
    browse = [
        "Browsing for _swarmnet._tcp.local",
        "DATE: ---Tue 29 Dec 2026---",
        "17:01:02.123  ...STARTING...",
        "Timestamp     A/R    Flags  if Domain               Service Type         Instance Name",
        "17:01:02.300  Add        3  14 local.               _swarmnet._tcp.      alice-0a1b2c3d",
        "17:01:02.301  Add        2  14 local.               _swarmnet._tcp.      bob-99887766",
        "17:01:03.000  Add        2  15 local.               _swarmnet._tcp.      bob-99887766",
        "17:01:04.500  Rmv        0  14 local.               _swarmnet._tcp.      alice-0a1b2c3d",
    ]
    assert discovery.parse_browse(browse) == ["bob-99887766"]
    resolve = [
        "Lookup bob-99887766._swarmnet._tcp.local",
        "DATE: ---Tue 29 Dec 2026---",
        "17:01:05.000  ...STARTING...",
        "17:01:05.120  bob-99887766._swarmnet._tcp.local. can be reached at Bobs-MacBook.local.:7444 (interface 14)",
        " net=0123456789abcdef v=1",
    ]
    assert discovery.parse_resolve(resolve) == (
        "Bobs-MacBook.local", 7444, {"net": "0123456789abcdef", "v": "1"})
    assert discovery.parse_resolve(resolve[:3]) is None
    assert discovery.parse_resolve(["x can be reached at h.local.:1 (interface 4) Flags: 1"])[:2] == ("h.local", 1)
    # host:port forms, including IPv6 link-local with a scope (Thunderbolt bridge).
    assert store.parse_hostport("10.0.0.2:7444") == ("10.0.0.2", 7444)
    assert store.parse_hostport("[fe80::1%en5]:7444") == ("fe80::1%en5", 7444)
    assert store.format_hostport("fe80::1%en5", 7444) == "[fe80::1%en5]:7444"
    raises(SwarmnetError, "host:port", store.parse_hostport, "nonsense")
    # Static peers file plus explicit peers; duplicates removed.
    bob = env.join("bob")
    port_f, _ = env.echo(env.fnet)
    stranger = socket.create_server(("127.0.0.1", 0))        # accepts TCP, speaks no TLS
    env.closers.append(stranger.close)
    with open(bob.peers_txt, "w") as f:
        f.write(f"# my peers\n127.0.0.1:{port_f}\n127.0.0.1:{stranger.getsockname()[1]}  # ?\n")
    peers = discovery.find_peers(bob, extra=[f"127.0.0.1:{port_f}"])
    assert [(p.port, p.source) for p in peers] == [(port_f, "arg"),
                                                   (stranger.getsockname()[1], "file")]
    # A listed address is used only after the handshake: the real member works,
    # the stranger is refused and nothing was sent to it beyond the TLS hello.
    assert talk(bob, peers[0].port)[0] == env.fnet.device_id
    threading.Thread(target=lambda: stranger.accept()[0].close(), daemon=True).start()
    raises(Rejected, "", talk, bob, peers[1].port)
    if sys.platform != "darwin":
        assert discovery.dns_sd_available() is False and discovery.advertise(bob, 1) is None


def test_dual_stack_listener_and_crl_refresh(env):
    bob = env.join("bob")
    sock = store.listen_socket("*", 0)
    sock.settimeout(0.2)
    stop = threading.Event()
    listener = tls.wrap_listener(sock, env.fnet)

    def loop():
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            conn.close()
        sock.close()

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    env.closers.append(lambda: (stop.set(), t.join(timeout=5)))
    port = sock.getsockname()[1]
    hosts = ["127.0.0.1"] + (["::1"] if socket.has_dualstack_ipv6() else [])
    for host in hosts:
        with tls.connect(host, port, bob, expect_device=env.fnet.device_id) as s:
            assert tls.peer_device_id(s) == env.fnet.device_id
    # A fresh CRL is not reissued needlessly; a revocation always issues one.
    n1, _ = pki.crl_check(env.fnet.ca_pem, open(env.fnet.crl_pem).read())
    assert env.founder.refresh_crl() is False and enroll.sync(bob) is False
    env.founder.revoke("bob")
    n2, _ = pki.crl_check(env.fnet.ca_pem, open(env.fnet.crl_pem).read())
    assert n2 == n1 + 1


def test_large_binary_payload(env):
    """The larger prototype sends big arrays with sendall()/recv_into(); check
    that 8 MB crosses a mutual-TLS connection intact in both directions."""
    bob = env.join("bob")
    sock = store.listen_socket("127.0.0.1", 0)
    listener = tls.wrap_listener(sock, env.fnet)
    env.closers.append(sock.close)
    payload = os.urandom(8 * 1024 * 1024)

    def recv_all(s, n):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = s.recv_into(view[got:], n - got)
            assert k, "connection closed early"
            got += k
        return bytes(buf)

    def server():
        conn, _ = listener.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.sendall(hashlib.sha256(recv_all(conn, len(payload))).digest() + payload[::-1])

    t = threading.Thread(target=server, daemon=True)
    t.start()
    with tls.connect("127.0.0.1", sock.getsockname()[1], bob) as s:
        s.sendall(payload)
        assert recv_all(s, 32) == hashlib.sha256(payload).digest()
        assert recv_all(s, len(payload)) == payload[::-1]
    t.join(timeout=10)


def test_founder_only_operations(env):
    bob = env.join("bob")
    raises(SwarmnetError, "does not hold the network CA key", Founder, bob)
    raises(SwarmnetError, "already exists", Founder.create, "testnet", "x", "127.0.0.1", 1,
           env.home("founder"))
    raises(SwarmnetError, "already a member", env.join, "bob")
    raises(SwarmnetError, "no single device", env.founder.revoke, "nobody")
    raises(SwarmnetError, "name must be", env.join, "Bad Name!")
    raises(SwarmnetError, "not a swarmnet invite", enroll.join, "hello", "x", env.home("x"))


def test_signed_role_list(env):
    """Roles come from the founder's signed list: distributed with the revocation list, verified
    against the pinned CA, never rolled back, never accepted from anyone else, gone on revoke."""
    from swarmnet import roles
    bob = env.join("bob")
    assert roles.read(bob) == (0, {}) and not roles.RoleView(bob).has(bob.device_id, "coordinator")
    env.founder.set_roles("bob", ["coordinator", "client"])
    view = roles.RoleView(bob)
    assert not view.has(bob.device_id, "coordinator")            # bob has not fetched the list yet
    enroll.sync(bob)
    assert view.has(bob.device_id, "coordinator") and view.has(bob.device_id, "client")
    assert not view.has(bob.device_id, "backup") and not view.has("somebody-else", "coordinator")
    carol = env.join("carol")                                    # a later joiner gets the list with its certificate
    assert roles.RoleView(carol).has(bob.device_id, "coordinator")
    v1 = roles.blob(bob)
    # a member cannot write its own list: unsigned, re-signed with its own key, or edited
    d = json.loads(v1)
    doc = json.loads(d["payload"])
    doc["roles"][carol.device_id] = ["coordinator"]
    doc["version"] += 5
    forged = json.dumps({"payload": json.dumps(doc), "sig": d["sig"]})
    raises(SwarmnetError, "not signed by this network", roles.install, bob, forged)
    key, _ = device_parts(carol)
    payload = json.dumps(doc)
    sig = pki._with_temp(key, lambda kf: pki.openssl(["dgst", "-sha256", "-sign", kf], input=payload.encode())[0])
    import base64
    own = json.dumps({"payload": payload, "sig": base64.b64encode(sig).decode()})
    raises(SwarmnetError, "not signed by this network", roles.install, bob, own)
    raises(SwarmnetError, "malformed", roles.install, bob, "{}")
    # a list from another network's CA is refused
    other = Founder.create("othernet", "x", "127.0.0.1", 1, env.home("other"))
    other.set_roles(other.net.device_id, ["coordinator"])
    raises(SwarmnetError, "", roles.install, bob, roles.blob(other.net))
    # no rollback to a list that predates a change
    env.founder.set_roles("bob", ["client"])
    enroll.sync(bob)
    assert not view.has(bob.device_id, "coordinator") and view.has(bob.device_id, "client")
    raises(SwarmnetError, "older than the current", roles.install, bob, v1)
    assert roles.install(carol, roles.blob(bob)) is True         # any member may relay the current list
    assert not roles.RoleView(carol).has(bob.device_id, "coordinator")
    # a corrupted file on disk counts as no roles at all (fail closed)
    with open(roles.path(carol), "w") as f:
        f.write(forged)
    assert not roles.RoleView(carol).has(bob.device_id, "client")
    # revoking a device removes its roles
    env.founder.revoke("bob")
    assert bob.device_id not in env.founder.roles()
    raises(SwarmnetError, "revoked", env.founder.set_roles, "bob", ["coordinator"])


# ----------------------------------------------------------------- runner --
def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    failed = 0
    print(f"python {sys.version.split()[0]} | ssl: {ssl.OPENSSL_VERSION} | "
          f"cli: {pki.openssl(['version'])[0].decode().strip()} | {sys.platform}")
    for name, fn in tests:
        if only and not any(o in name for o in only):
            continue
        env = Env()
        t0 = time.time()
        try:
            fn(env)
            print(f"PASS  {name}  ({time.time() - t0:.1f}s)")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
            if env.log:
                print("  founder log:", *env.log[-5:], sep="\n    ")
        finally:
            env.close()
    print(f"\n{len(tests) - failed} passed, {failed} failed" if not only else f"{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
