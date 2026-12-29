"""Founder side: the network CA, invites, revocation, and the small service
that enrols new devices, renews certificates and hands out the signed CRL."""
import base64
import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import secrets
import shutil
import socket
import threading
import time

from . import pki, store, tls, wire
from .errors import SwarmnetError, Rejected

DEFAULT_PORT = 7443
DEFAULT_CERT_DAYS = 7
DEFAULT_INVITE_TTL = 15 * 60
MAX_INVITE_FAILURES = 5
INVITE_PREFIX = "swarmnet1:"
CLOCK_SKEW = 300            # certificates are back-dated by this many seconds

CA_CNF = """\
# Written by swarmnet.  Paths are relative: openssl is run inside this folder.
[ ca ]
default_ca = swarm
[ swarm ]
database = index.txt
new_certs_dir = newcerts
serial = serial
crlnumber = crlnumber
certificate = ../ca.pem
private_key = ca.key
default_md = sha256
policy = pol
unique_subject = no
email_in_dn = no
# Never copy extensions from a request: a joiner cannot ask for CA:TRUE.
copy_extensions = none
default_days = 7
default_crl_days = 7
[ pol ]
organizationName = supplied
organizationalUnitName = supplied
commonName = supplied
[ req ]
distinguished_name = dn
[ dn ]
[ v3_ca ]
basicConstraints = critical,CA:TRUE,pathlen:0
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
[ leaf ]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = serverAuth,clientAuth
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
[ crl_ext ]
authorityKeyIdentifier = keyid
"""


def enrol_mac(secret, label, fields):
    """HMAC-SHA256 over an unambiguous (length-prefixed) transcript."""
    h = hmac.new(secret, digestmod=hashlib.sha256)
    h.update(b"swarmnet-enrol-v1\0" + label + b"\0")
    for f in fields:
        h.update(len(f).to_bytes(4, "big") + f)
    return h.digest()


def b64e(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def b64d(s):
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def encode_invite(d):
    return INVITE_PREFIX + b64e(json.dumps(d, separators=(",", ":"), sort_keys=True).encode())


def decode_invite(text):
    text = "".join(text.split())
    if not text.startswith(INVITE_PREFIX):
        raise SwarmnetError("not a swarmnet invite")
    try:
        d = json.loads(b64d(text[len(INVITE_PREFIX):]))
        out = {"net": store.check_name("network", d["net"]), "host": str(d["host"]),
               "port": int(d["port"]), "fp": b64d(d["fp"]), "id": str(d["id"]),
               "secret": b64d(d["secret"]), "exp": int(d["exp"])}
    except SwarmnetError:
        raise
    except Exception:
        raise SwarmnetError("invite is corrupt")
    if len(out["fp"]) != 32 or len(out["secret"]) < 16:
        raise SwarmnetError("invite is corrupt")
    return out


class Founder:
    """All operations that need the CA private key."""

    def __init__(self, net):
        self.net = store.open_network(net)
        if not self.net.is_founder():
            raise SwarmnetError("this device does not hold the network CA key "
                                "(only the founder can do this)")
        self.cadir = self.net.ca_dir

    # ---- creation -------------------------------------------------------
    @classmethod
    def create(cls, network, name=None, host=None, port=DEFAULT_PORT, home=None,
               cert_days=DEFAULT_CERT_DAYS):
        net = store.Network(network, home)
        if net.exists() or os.path.exists(net.device_pem):
            raise SwarmnetError(f"network {network!r} already exists in {net.dir}")
        name = store.check_name("device", name or store.default_device_name())
        store.make_private_dir(net.home)
        store.make_private_dir(net.dir)
        try:
            return cls._create(net, network, name, host, port, cert_days)
        except BaseException:
            shutil.rmtree(net.dir, ignore_errors=True)    # no half-made network
            raise

    @classmethod
    def _create(cls, net, network, name, host, port, cert_days):
        store.make_private_dir(net.ca_dir)
        os.makedirs(os.path.join(net.ca_dir, "newcerts"), mode=0o700, exist_ok=True)
        j = lambda f: os.path.join(net.ca_dir, f)
        store.write_private(j("openssl.cnf"), CA_CNF)
        store.write_private(j("index.txt"), "")
        store.write_private(j("index.txt.attr"), "unique_subject = no\n")
        store.write_private(j("crlnumber"), "01\n")
        store.write_private(j("invites.json"), "{}")
        store.write_private(j("devices.json"), "{}")
        store.write_private(j("ca.key"), pki.gen_key_pem())
        ca_pem, _ = pki.openssl(
            ["req", "-new", "-x509", "-key", "ca.key", "-config", "openssl.cnf",
             "-extensions", "v3_ca", "-sha256", "-days", "3650",
             "-subj", f"/O={network}/CN=swarmnet CA {network}"], cwd=net.ca_dir)
        store.write_public(net.ca_pem, ca_pem)
        net.save_config({"network": network, "role": "founder", "name": name,
                         "device_id": "", "founder": store.format_hostport(host or "127.0.0.1", port),
                         "cert_lifetime_s": int(cert_days * 86400)})
        self = cls(net)
        key = pki.gen_key_pem()
        spki = pki.key_spki_der(key)
        device_id = f"{name}-{hashlib.sha256(spki).hexdigest()[:8]}"
        cert = self.issue(pki.make_csr(key, device_id), device_id, name)
        store.write_private(net.device_pem, key + cert.encode())
        cfg = net.config()
        cfg.update(device_id=device_id, founder_id=device_id)
        net.save_config(cfg)
        self.gen_crl()
        return self

    # ---- locking and small JSON databases --------------------------------
    @contextlib.contextmanager
    def _lock(self):
        """Serialise CA operations across threads and processes."""
        with open(os.path.join(self.cadir, "lock"), "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _load(self, name):
        with open(os.path.join(self.cadir, name)) as f:
            return json.load(f)

    def _save(self, name, obj):
        store.write_private(os.path.join(self.cadir, name), json.dumps(obj, indent=1))

    def cert_lifetime(self):
        return int(self.net.config().get("cert_lifetime_s", DEFAULT_CERT_DAYS * 86400))

    # ---- certificates ----------------------------------------------------
    def issue(self, csr_pem, device_id, name, not_before=None, not_after=None):
        """Sign a device certificate.  The subject is set by the founder, the
        request contributes only its public key."""
        pki.csr_check(csr_pem)
        store.check_name("device", name)
        now = time.time()
        not_before = now - CLOCK_SKEW if not_before is None else not_before
        not_after = now + self.cert_lifetime() if not_after is None else not_after
        # Random positive 127-bit serial.
        serial = f"{secrets.randbelow(127) + 1:02X}{secrets.token_hex(15).upper()}"
        tag = secrets.token_hex(6)
        req, out = f"req-{tag}.pem", f"out-{tag}.pem"
        with self._lock():
            try:
                store.write_private(os.path.join(self.cadir, req), csr_pem)
                store.write_private(os.path.join(self.cadir, "serial"), serial + "\n")
                pki.openssl(
                    ["ca", "-batch", "-config", "openssl.cnf", "-in", req, "-out", out,
                     "-notext", "-md", "sha256", "-extensions", "leaf",
                     "-subj", f"/O={self.net.name}/OU={name}/CN={device_id}",
                     "-startdate", pki.asn1_time(not_before),
                     "-enddate", pki.asn1_time(not_after)], cwd=self.cadir)
                with open(os.path.join(self.cadir, out)) as f:
                    cert = f.read()
            finally:
                for p in (req, out):
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(os.path.join(self.cadir, p))
            devs = self._load("devices.json")
            d = devs.setdefault(device_id, {"name": name, "serials": [], "revoked": False,
                                            "enrolled": int(now)})
            d["serials"].append(serial)
            d["not_after"] = int(not_after)
            self._save("devices.json", devs)
        return cert

    def devices(self):
        return self._load("devices.json")

    def revoke(self, device):
        """Revoke every certificate ever issued to a device and publish a new CRL.
        `device` is a device id, or a device name if that is unambiguous."""
        with self._lock():
            devs = self._load("devices.json")
            ids = [device] if device in devs else [i for i, d in devs.items()
                                                   if d["name"] == device]
            if len(ids) != 1:
                raise SwarmnetError(f"no single device matches {device!r}; "
                                    f"known: {', '.join(sorted(devs)) or 'none'}")
            dev_id = ids[0]
            for serial in devs[dev_id]["serials"]:
                _, err = pki.openssl(["ca", "-config", "openssl.cnf", "-revoke",
                                      f"newcerts/{serial}.pem", "-crl_reason", "cessationOfOperation"],
                                     cwd=self.cadir, check=False)
                if "Revoking Certificate" not in err and "lready revoked" not in err:
                    raise SwarmnetError(f"openssl could not revoke {serial}: {err.strip()[-200:]}")
            devs[dev_id]["revoked"] = True
            self._save("devices.json", devs)
            self._gen_crl_locked()
            self._set_roles_locked(dev_id, ())       # a revoked device holds no roles either
        return dev_id

    def renew_self_if_due(self):
        """The founder's own device certificate expires like any other; without this the
        service would stop being reachable for renewals after one lifetime.  Renews (new key)
        once half the lifetime is used.  Returns True if it renewed."""
        with open(self.net.device_pem) as f:
            text = f.read()
        cert = text[text.index("-----BEGIN CERTIFICATE-----"):]
        remaining = pki.cert_info(cert)["not_after"] - time.time()
        if remaining >= self.cert_lifetime() / 2:
            return False
        cfg = self.net.config()
        key = pki.gen_key_pem()
        new = self.issue(pki.make_csr(key, cfg["device_id"]), cfg["device_id"], cfg["name"])
        store.write_private(self.net.device_pem, key + new.encode())
        return True

    # ---- roles (see roles.py) ---------------------------------------------
    def roles(self):
        from . import roles
        return roles.read(self.net)[1]

    def _set_roles_locked(self, device_id, names):
        from . import roles
        cur = roles.read(self.net)[1]
        names = sorted(set(names))
        if cur.get(device_id, []) == names:
            return None
        if names:
            cur[device_id] = names
        else:
            cur.pop(device_id, None)
        return roles.publish(self, cur)

    def set_roles(self, device, names):
        """Replace the roles of one enrolled, un-revoked device and publish a new signed list."""
        for n in names:
            store.check_name("role", n)
        with self._lock():
            devs = self._load("devices.json")
            ids = [device] if device in devs else [i for i, d in devs.items() if d["name"] == device]
            if len(ids) != 1:
                raise SwarmnetError(f"no single device matches {device!r}")
            if devs[ids[0]]["revoked"] and names:
                raise SwarmnetError(f"{ids[0]} is revoked")
            self._set_roles_locked(ids[0], names)
        return ids[0]

    def grant(self, device, *names):
        from . import roles
        cur = roles.read(self.net)[1]
        devs = self.devices()
        ids = [device] if device in devs else [i for i, d in devs.items() if d["name"] == device]
        have = cur.get(ids[0], []) if len(ids) == 1 else []
        return self.set_roles(device, sorted(set(have) | set(names)))

    def gen_crl(self):
        with self._lock():
            return self._gen_crl_locked()

    def refresh_crl(self):
        """Issue a fresh CRL only once the current one is half-way to its
        nextUpdate.  (Each new CRL is dated 'now' by the founder's clock, and a
        member whose clock is behind rejects it as not yet valid until its own
        clock catches up, so new lists are not issued more often than needed.)"""
        with self._lock():
            try:
                with open(self.net.crl_pem) as fh:
                    _, nxt = pki.crl_check(self.net.ca_pem, fh.read())
            except (OSError, SwarmnetError):
                nxt = 0
            if nxt - time.time() < self.cert_lifetime() / 2:
                self._gen_crl_locked()
                return True
        return False

    def _gen_crl_locked(self):
        hours = max(1, -(-self.cert_lifetime() // 3600))    # same lifetime as certs
        out, _ = pki.openssl(["ca", "-gencrl", "-config", "openssl.cnf", "-crlexts", "crl_ext",
                              "-crlhours", str(hours)], cwd=self.cadir)
        pki.crl_check(self.net.ca_pem, out)
        store.write_public(self.net.crl_pem, out)
        return out.decode()

    # ---- invites ---------------------------------------------------------
    def new_invite(self, ttl=DEFAULT_INVITE_TTL, host=None, port=None):
        """Create a one-time invite string.  The secret is stored only in
        ca/invites.json (0600) until it is used or expires."""
        fhost, fport = store.parse_hostport(self.net.config()["founder"])
        inv_id, secret = secrets.token_hex(6), secrets.token_bytes(20)
        exp = int(time.time() + ttl)
        with self._lock():
            inv = {k: v for k, v in self._load("invites.json").items()
                   if v["exp"] > time.time() - 86400}          # forget old ones
            inv[inv_id] = {"secret": secret.hex(), "exp": exp, "used": False,
                           "failures": 0, "used_by": None}
            self._save("invites.json", inv)
        with open(self.net.ca_pem) as f:
            fp = pki.fingerprint(f.read())
        return encode_invite({"net": self.net.name, "host": host or fhost,
                              "port": port or fport, "fp": b64e(fp), "id": inv_id,
                              "secret": b64e(secret), "exp": exp})

    def redeem_invite(self, inv_id, proof, mac_fields):
        """Check a proof of knowledge of the invite secret and consume the invite.
        Check-and-mark happens under the CA lock, so an invite enrols at most
        one device even if two requests race.  Returns the secret."""
        with self._lock():
            invites = self._load("invites.json")
            inv = invites.get(inv_id) if isinstance(inv_id, str) else None
            if inv is None:
                raise Rejected("unknown invite")
            if inv["used"]:
                raise Rejected("invite has already been used")
            if time.time() > inv["exp"]:
                raise Rejected("invite has expired")
            if inv["failures"] >= MAX_INVITE_FAILURES:
                raise Rejected("invite is locked after too many failed attempts")
            secret = bytes.fromhex(inv["secret"])
            expected = enrol_mac(secret, b"client", mac_fields)
            if not hmac.compare_digest(expected, proof):        # constant time
                inv["failures"] += 1
                self._save("invites.json", invites)
                raise Rejected("invite proof is wrong")
            inv["used"] = True
            self._save("invites.json", invites)
        return secret

    def _note_invite_user(self, inv_id, device_id):
        with self._lock():
            invites = self._load("invites.json")
            invites[inv_id]["used_by"] = device_id
            self._save("invites.json", invites)


class FounderService:
    """TCP service on the founder.  One request per connection:

      enrol  no client certificate; authorised by the invite secret
      renew  client certificate required (so: still valid and not revoked)
      crl    anyone; the CRL is signed, so the transport needs no trust
    """

    def __init__(self, net, host="*", port=None, log=None, crl_refresh_s=3600):
        self.founder = Founder(net)
        self.net = self.founder.net
        self.log = log or (lambda msg: None)
        if port is None:
            port = store.parse_hostport(self.net.config()["founder"])[1]
        self.sock = store.listen_socket(host, port)
        self.port = self.sock.getsockname()[1]
        # Client certificates are optional here (an enrolling device has none),
        # but one that is presented must pass the same checks as anywhere else.
        self.listener = tls.Listener(self.sock, self.net, client_cert="optional", ack=False)
        self.crl_refresh_s = crl_refresh_s
        self._stop = threading.Event()
        self._thread = None

    @classmethod
    def for_dialled(cls, net, log=None):
        """A service object without a listening socket, for serving connections that the founder
        itself opened towards a joiner (see enroll._dial, `dial`): call serve_dialled(conn, addr)."""
        self = cls.__new__(cls)
        self.founder = Founder(net)
        self.net = self.founder.net
        self.log = log or (lambda msg: None)
        self.sock = None
        self.port = None
        self.listener = tls.Listener(None, self.net, client_cert="optional", ack=False)
        self.crl_refresh_s = 3600
        self._stop = threading.Event()
        self._thread = None
        self.founder.refresh_crl()
        return self

    def serve_dialled(self, conn, addr):
        """One enrolment-protocol exchange on a TCP connection this side opened.  The founder is
        still the TLS server on it; every check is the same as for an accepted connection."""
        self._handle(conn, addr)

    def start(self):
        self.founder.refresh_crl()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        threading.Thread(target=self._refresh_crl, daemon=True).start()
        return self

    def _refresh_crl(self):
        while not self._stop.wait(self.crl_refresh_s):
            try:
                self.founder.refresh_crl()
                if self.founder.renew_self_if_due():
                    self.log("RENEWED the founder's own certificate")
            except SwarmnetError as e:
                self.log(f"CRL refresh failed: {e}")

    def close(self):
        """Stop accepting.  The accept loop closes the socket itself, so a
        thread is never left blocked in accept() on a closed descriptor."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def serve_forever(self):
        self.sock.settimeout(0.25)
        try:
            while not self._stop.is_set():
                try:
                    conn, addr = self.listener.accept_tcp()
                except socket.timeout:
                    continue
                except OSError:
                    return
                threading.Thread(target=self._handle, args=(conn, addr), daemon=True).start()
        finally:
            self.sock.close()

    def _handle(self, conn, addr):
        try:
            sock = self.listener.handshake(conn, addr)
        except Rejected as e:
            self.log(f"REJECTED handshake from {addr[0]}: {e}")
            return
        try:
            sock.settimeout(15)
            nonce = secrets.token_bytes(32)
            with open(self.net.ca_pem) as f:
                ca_pem = f.read()
            wire.send_msg(sock, {"v": 1, "network": self.net.name, "ca": ca_pem,
                                 "nonce": b64e(nonce)})
            try:
                req = wire.recv_msg(sock)
            except SwarmnetError:
                return        # client only wanted the hello (step 1 of a join)
            op = req.get("op")
            try:
                if op == "enrol":
                    reply = self._enrol(sock, req, nonce)
                elif op == "renew":
                    reply = self._renew(sock, req)
                elif op == "crl":
                    reply = {}
                else:
                    raise Rejected("unknown request")
                with open(self.net.crl_pem) as f:
                    reply.update(ok=True, crl=f.read())
                from . import roles
                reply["roles"] = roles.blob(self.net)       # signed: needs no trust in the transport
            except SwarmnetError as e:
                self.log(f"REJECTED {op} from {addr[0]}: {e}")
                reply = {"ok": False, "error": str(e)}
            wire.send_msg(sock, reply)
        except (SwarmnetError, OSError, ValueError, KeyError) as e:
            self.log(f"connection from {addr[0]} dropped: {e}")
        finally:
            with contextlib.suppress(OSError):
                sock.close()

    def _enrol(self, sock, req, server_nonce):
        try:
            inv_id, name, csr = req["invite"], req["name"], req["csr"]
            client_nonce, proof = b64d(req["nonce"]), b64d(req["proof"])
        except Exception:
            raise Rejected("malformed enrolment request")
        store.check_name("device", name)
        if len(client_nonce) < 16:
            raise Rejected("malformed enrolment request")
        # 1. The request must be well-formed and signed by its own key.  This
        #    needs no secret, so a bad request never consumes an invite.
        spki = pki.csr_check(csr)
        csr_hash = hashlib.sha256(pki.pem_body_der(csr, "CERTIFICATE REQUEST")).digest()
        # 2. The proof covers both nonces (no replay), this server's own
        #    certificate (no relay through another TLS endpoint) and the CSR
        #    (nobody can swap in their own key).
        fields = [self.net.name.encode(), inv_id.encode() if isinstance(inv_id, str) else b"",
                  server_nonce, client_nonce,
                  hashlib.sha256(sock.swarmnet_local_cert).digest(), csr_hash, name.encode()]
        device_id = f"{name}-{hashlib.sha256(spki).hexdigest()[:8]}"
        if device_id in self.founder.devices():
            raise Rejected("this key is already enrolled")
        secret = self.founder.redeem_invite(inv_id, proof, fields)   # consumes it
        # 3. Issue.
        cert = self.founder.issue(csr, device_id, name)
        self.founder._note_invite_user(inv_id, device_id)
        self.log(f"ENROLLED {device_id} from {sock.getpeername()[0]}")
        mac = enrol_mac(secret, b"server", fields + [pki.fingerprint(cert)])
        cfg = self.net.config()
        return {"cert": cert, "device_id": device_id, "mac": b64e(mac),
                "founder_id": cfg["device_id"], "cert_lifetime_s": self.founder.cert_lifetime()}

    def _renew(self, sock, req):
        peer = sock.getpeercert()
        if not peer:
            raise Rejected("renewal requires your current certificate")
        device_id = tls.peer_device_id(sock)
        dev = self.founder.devices().get(device_id)
        if dev is None or dev["revoked"]:
            raise Rejected("device is not an active member")
        csr = req.get("csr")
        if not isinstance(csr, str):
            raise Rejected("malformed renewal request")
        cert = self.founder.issue(csr, device_id, dev["name"])
        self.log(f"RENEWED {device_id}")
        return {"cert": cert, "device_id": device_id,
                "cert_lifetime_s": self.founder.cert_lifetime()}
