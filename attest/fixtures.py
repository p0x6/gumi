"""Fixtures: fake certificate authorities and a fixture evidence helper.

NONE OF THIS TALKS TO APPLE.  It builds self-generated certificate hierarchies that stand in for
Apple's App Attest root and Apple's Managed Device Attestation roots, and a `FixtureHelper` that
produces evidence in the same normalised shape the real Mac helper (`macos/attest-helper`) would
-- so the whole challenge -> evidence -> verify round trip can run on any machine with openssl.

The ONLY differences from a real deployment are (a) the roots are fake, and (b) the claims are
carried in a generic enterprise-OID extension rather than Apple's own OIDs.  The verification
logic in attestor.py is exactly the logic that would run against real evidence.
"""
import json
import tempfile
import time

from . import cryptoutil as C


def _self_signed_ca(cn, days=3650):
    """A self-signed CA (CA:TRUE).  Returns (cert_pem_bytes, key_pem_bytes)."""
    key = C.gen_ec_key()

    def with_key(keypath):
        ext = ("[v3]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign\n"
               "subjectKeyIdentifier=hash\n")

        def with_ext(extpath):
            out, _ = C.openssl(["req", "-x509", "-new", "-key", keypath, "-sha256", "-days", str(days),
                                "-subj", "/CN=%s" % cn, "-extensions", "v3", "-config", extpath])
            return out
        return C._with_temp(ext, with_ext)
    cert = C._with_temp(key, with_key)
    return cert, key


def _issue(ca_cert, ca_key, subject_cn, is_ca=False, claims=None, days=30):
    """Issue a certificate signed by (ca_cert, ca_key).  Generates the subject key and returns
    (cert_pem_bytes, key_pem_bytes).  If `claims` is a dict it is carried in the claim extension."""
    key = C.gen_ec_key()
    csr = _csr(key, subject_cn)
    lines = ["subjectKeyIdentifier=hash"]
    if is_ca:
        lines.append("basicConstraints=critical,CA:TRUE")
        lines.append("keyUsage=critical,keyCertSign,cRLSign")
    else:
        lines.append("basicConstraints=critical,CA:FALSE")
    if claims is not None:
        # base64url(JSON): avoids openssl config quoting of JSON's own quote characters.  The
        # verifier decodes the same way (attestor._leaf_claims).
        import base64
        payload = base64.urlsafe_b64encode(
            json.dumps(claims, separators=(",", ":"), sort_keys=True).encode()).decode().rstrip("=")
        lines.append("%s=ASN1:UTF8String:%s" % (C.CLAIM_OID, payload))
    ext = "\n".join(lines) + "\n"

    def with_ca_cert(capath):
        def with_ca_key(cakeypath):
            def with_csr(csrpath):
                def with_ext(extpath):
                    out, _ = C.openssl(["x509", "-req", "-in", csrpath, "-CA", capath, "-CAkey", cakeypath,
                                        "-CAcreateserial", "-days", str(days), "-sha256",
                                        "-extfile", extpath])
                    return out
                return C._with_temp(ext, with_ext)
            return C._with_temp(csr, with_csr)
        return C._with_temp(ca_key, with_ca_key)
    cert = C._with_temp(ca_cert, with_ca_cert)
    return cert, key


def _csr(key_pem, cn):
    def run(keypath):
        out, _ = C.openssl(["req", "-new", "-key", keypath, "-subj", "/CN=%s" % cn])
        return out
    return C._with_temp(key_pem, run)


# -------------------------------------------------------------------- the fixture helper
class FixtureHelper:
    """Stands in for the Mac helper.  Holds an attested key and a precomputed attestation chain,
    and produces a fresh channel-bound assertion for each challenge.

    Construct one per fake Mac with `make_app_attest_mac` / `make_managed_mac`.
    """

    def __init__(self, app_evidence=None, managed_evidence=None):
        self._app = app_evidence           # dict: {chain, key_pem, app_id}
        self._managed = managed_evidence   # dict: {chain, key_pem, device_id, attested_at}

    def app_attest(self, nonce):
        if self._app is None:
            raise RuntimeError("this fixture Mac has no App Attest identity")
        a = self._app
        return {"backend": "app-attest",
                "attestation": {"chain": [c.decode() if isinstance(c, bytes) else c for c in a["chain"]],
                                "app_id": a["app_id"], "key_id": a.get("key_id", "fixture"),
                                "attested_at": a.get("attested_at", int(time.time()))},
                "assertion": {"sig": _b64(C.sign(a["key_pem"], nonce)), "counter": a.get("counter", 1)}}

    def managed(self, nonce):
        if self._managed is None:
            raise RuntimeError("this fixture Mac has no Managed Device Attestation identity")
        m = self._managed
        return {"backend": "managed",
                "chain": [c.decode() if isinstance(c, bytes) else c for c in m["chain"]],
                "assertion": {"sig": _b64(C.sign(m["key_pem"], nonce))},
                "device_id": m["device_id"],
                "attested_at": m.get("attested_at", int(time.time()))}


def _b64(b):
    import base64
    return base64.b64encode(b).decode()


# -------------------------------------------------------------------- scenario builders
class World:
    """A set of fake roots plus helpers for making fixture Macs under them."""

    def __init__(self):
        self.app_root_cert, self.app_root_key = _self_signed_ca("Fake Apple App Attest Root")
        self.mda_root_cert, self.mda_root_key = _self_signed_ca("Fake Apple MDA Root")
        # one intermediate under the MDA root, to exercise chain building
        self.mda_int_cert, self.mda_int_key = _issue(self.mda_root_cert, self.mda_root_key,
                                                      "Fake Apple MDA Sub-CA", is_ca=True, days=1800)

    def app_roots(self):
        return [self.app_root_cert]

    def mda_roots(self):
        return [self.mda_root_cert]

    def make_app_attest_mac(self, app_id="TEAMID.io.swarm.worker", sip=True, security="full",
                            attested_at=None):
        claims = {"sip": sip, "security": security, "environment": "production"}
        leaf_cert, leaf_key = _issue(self.app_root_cert, self.app_root_key, app_id, claims=claims)
        return FixtureHelper(app_evidence={
            "chain": [leaf_cert, self.app_root_cert], "key_pem": leaf_key, "app_id": app_id,
            "attested_at": attested_at or int(time.time())})

    def make_managed_mac(self, device_id="mac-abc123", enrolled_cn=None, sip=True,
                         secure_boot="full", kext="restricted", mdm="acme-corp-mdm",
                         attested_at=None):
        enrolled_cn = enrolled_cn or device_id
        claims = {"sip": sip, "secure_boot": secure_boot, "kext": kext, "mdm": mdm,
                  "udid": enrolled_cn}
        leaf_cert, leaf_key = _issue(self.mda_int_cert, self.mda_int_key, enrolled_cn, claims=claims)
        return FixtureHelper(managed_evidence={
            "chain": [leaf_cert, self.mda_int_cert, self.mda_root_cert], "key_pem": leaf_key,
            "device_id": device_id, "attested_at": attested_at or int(time.time())})


def tls_spki():
    """A throwaway TLS SubjectPublicKeyInfo DER (stands in for a swarmnet device key)."""
    return C.spki_der(C.gen_ec_key())
