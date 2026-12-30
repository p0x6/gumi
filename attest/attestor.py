"""Attestation back ends behind one interface.

An `Attestor` answers two questions:

    local_evidence(nonce)        -> evidence  (what THIS Mac can prove about itself, bound to a
                                               challenge the admission layer already folded the
                                               peer's TLS key into)
    verify(evidence, nonce, pol) -> AttestationResult

Three back ends implement it:

  * `DevAttestor`          no real attestation; a self-signed key.  INSECURE; for --insecure and
                           for tests.  Establishes nothing about the hardware or the app.
  * `AppAttestAttestor`    App Attest (macOS 27+), the path for UNMANAGED Macs (e.g. a friends'
                           network).  Hardware-rooted evidence that the attested key lives in a
                           genuine, Apple-signed copy of THIS app on a real Apple device with
                           SIP on and full security.
  * `ManagedDeviceAttestor` Managed Device Attestation (ACME device-attest-01), the path for an
                           MDM-ENROLLED fleet.  Attests device identity + SIP + secure boot +
                           kext policy + the enrolled-device identifier.

WHAT A PASSING RESULT MEANS, AND WHAT IT DOES NOT.  A pass says "these claims held at attestation
time": the key is in genuine Apple hardware, the running app is the official unmodified build, the
OS was configured as required.  It is an admission/identity/integrity check about WHO runs the
code.  It is NOT secrecy of data from the machine.  As the research findings state, hidden states
remain invertible to the prompt with public weights, and attestation does not change that:

    "prompts are not accessible to the device's user through supported macOS mechanisms on an
     attested, unmodified Mac"

is the strongest honest reading, and only on a managed Mac whose user is not an administrator.
Each back end also returns, in `unestablished`, exactly which things it CANNOT prove, so callers
and docs never overstate.  See LIMITS on each class and attest/THREAT_MODEL_ADDED.md.

Platform split: `verify` is pure Python + openssl and runs anywhere (tested here with fixtures).
`local_evidence` on a Mac needs Apple APIs, which are reached through a `helper` object that runs
`macos/attest-helper` (UNTESTED ON A MAC).  Tests inject a fixture helper, so the full
challenge -> evidence -> verify round trip is exercised here.
"""
import base64
import json
import time

from . import cryptoutil as C

# -------------------------------------------------------------------- levels
LEVEL_NONE = "none"
LEVEL_APP = "app-attested"
LEVEL_MANAGED = "managed"
# Ordering used by routing / network policy.  Higher is stronger.
LEVEL_ORDER = {LEVEL_NONE: 0, LEVEL_APP: 1, LEVEL_MANAGED: 2}


def level_rank(level):
    return LEVEL_ORDER.get(level, -1)


# -------------------------------------------------------------------- claim vocabulary
# Each is a thing a verifier may or may not be able to establish.  Kept as plain strings so
# status and logs can show exactly what held.
CLAIM_GENUINE_APPLE = "genuine_apple_device"      # hardware-rooted: a real Apple device
CLAIM_APP_IDENTITY = "app_identity"               # the attested key belongs to app id X
CLAIM_APP_UNMODIFIED = "app_unmodified"           # a genuine Apple-signed copy of the official app
CLAIM_SIP = "sip_enabled"                         # System Integrity Protection on
CLAIM_SECURE_BOOT_FULL = "secure_boot_full"       # Secure Boot at full security
CLAIM_KEXT_POLICY = "kext_policy"                 # third-party kernel-extension policy as required
CLAIM_MDM_ENROLLED = "mdm_enrolled"               # enrolled in the expected MDM, device identity
CLAIM_CHANNEL_BOUND = "channel_bound"             # evidence bound to this nonce + TLS device key

# Things a back end inherently CANNOT prove, surfaced so nothing is overstated.
CANNOT_OWNER_LOCKED_OUT = "owner_cannot_read_memory"   # admin/root/physical owner is never excluded
CANNOT_NO_DEBUGGER = "debugger_not_attached"           # App Attest alone does not prove this
CANNOT_DAEMON = "daemon_context"                        # App Attest cannot attest a daemon/sysext
CANNOT_HARDWARE = "hardware_isolation"                  # no GPU TEE / enclave for the model on macOS


class AttestationResult:
    """The outcome of verifying one peer's evidence."""

    def __init__(self, ok, level, device_id=None, established=None, unestablished=None,
                 reasons=None, attested_at=None, expires_at=None, app_id=None, mdm=None):
        self.ok = bool(ok)
        self.level = level
        self.device_id = device_id
        self.established = set(established or ())
        self.unestablished = set(unestablished or ())
        self.reasons = list(reasons or ())
        self.attested_at = attested_at
        self.expires_at = expires_at
        self.app_id = app_id
        self.mdm = mdm

    def expired(self, now=None):
        now = now or time.time()
        return self.expires_at is not None and now > self.expires_at

    def as_dict(self):
        return dict(ok=self.ok, level=self.level, device_id=self.device_id,
                    established=sorted(self.established), unestablished=sorted(self.unestablished),
                    reasons=list(self.reasons), attested_at=self.attested_at,
                    expires_at=self.expires_at, app_id=self.app_id, mdm=self.mdm)

    def __repr__(self):
        return "AttestationResult(ok=%r, level=%r, device=%r, reasons=%r)" % (
            self.ok, self.level, self.device_id, self.reasons)


class Policy:
    """What a verifier requires and what it trusts, for one back end.

    Modelling TRUST and LIMITS here means `verify` can say exactly which claims it checked.
    """

    def __init__(self, roots=None, expected_app_id=None, expected_team_id=None,
                 expected_mdm=None, require_sip=True, require_secure_boot_full=True,
                 require_kext_restricted=False, max_age_s=300, allow_dev=False):
        self.roots = list(roots or [])                 # trusted root certificate PEMs
        self.expected_app_id = expected_app_id         # e.g. "TEAMID.io.swarm.worker"
        self.expected_team_id = expected_team_id
        self.expected_mdm = expected_mdm               # expected MDM identity / org for the fleet
        self.require_sip = require_sip
        self.require_secure_boot_full = require_secure_boot_full
        self.require_kext_restricted = require_kext_restricted
        self.max_age_s = max_age_s
        self.allow_dev = allow_dev


def _b64e(b):
    return base64.b64encode(b).decode()


def _b64d(s):
    return base64.b64decode(s, validate=True)


class Attestor:
    """Interface.  `backend` is the evidence tag this attestor understands."""
    backend = None
    level = LEVEL_NONE

    def local_evidence(self, nonce):
        raise NotImplementedError

    def verify(self, evidence, nonce, policy):
        raise NotImplementedError

    # Common guard: the evidence must be a dict tagged for this back end.
    def _tagged(self, evidence):
        return isinstance(evidence, dict) and evidence.get("backend") == self.backend


# ==================================================================== dev / insecure
class DevAttestor(Attestor):
    """No real attestation.  A self-signed P-256 key proves only continuity of a key that the
    machine made up itself; anyone can make one.  Clearly labelled insecure.  It still performs
    the channel-binding signature, so the admission *protocol* can be tested without a Mac.

    LIMITS: establishes nothing about the hardware, the OS or the app.  `verify` refuses unless
    the policy sets allow_dev=True (so a real network never silently accepts it)."""
    backend = "dev"
    level = LEVEL_NONE

    def __init__(self, key_pem=None):
        self.key_pem = key_pem or C.gen_ec_key()
        self.pub = C.pub_pem(self.key_pem)

    def local_evidence(self, nonce):
        return {"backend": self.backend,
                "pub": self.pub.decode(),
                "assertion": _b64e(C.sign(self.key_pem, nonce))}

    def verify(self, evidence, nonce, policy):
        if not self._tagged(evidence):
            return AttestationResult(False, LEVEL_NONE, reasons=["not dev-attestor evidence"])
        try:
            pub = evidence["pub"].encode()
            sig = _b64d(evidence["assertion"])
        except Exception:
            return AttestationResult(False, LEVEL_NONE, reasons=["malformed dev evidence"])
        if not C.verify(pub, nonce, sig):
            return AttestationResult(False, LEVEL_NONE,
                                     reasons=["assertion does not match the challenge (not channel-bound)"])
        established = {CLAIM_CHANNEL_BOUND}
        unestablished = {CLAIM_GENUINE_APPLE, CLAIM_APP_IDENTITY, CLAIM_APP_UNMODIFIED, CLAIM_SIP,
                         CLAIM_SECURE_BOOT_FULL, CLAIM_MDM_ENROLLED, CANNOT_OWNER_LOCKED_OUT}
        if not policy.allow_dev:
            return AttestationResult(False, LEVEL_NONE, established=established,
                                     unestablished=unestablished,
                                     reasons=["INSECURE dev attestation refused by policy "
                                              "(no hardware, OS or app proof)"])
        return AttestationResult(True, LEVEL_NONE, established=established, unestablished=unestablished,
                                 reasons=["INSECURE: dev attestation accepted (allow_dev)"])


# ==================================================================== App Attest (unmanaged Macs)
class AppAttestAttestor(Attestor):
    """App Attest path (macOS 27+), for Macs that are NOT MDM-enrolled.

    Evidence (normalised; the Mac helper produces it from Apple's CBOR attestation object):
        {"backend":"app-attest",
         "attestation": {"chain":[leaf_pem, ...], "app_id": "...", "key_id": "...",
                         "attested_at": epoch},
         "assertion": {"sig": b64, "counter": int}}

    verify():
      1. the attestation certificate chain verifies to the App Attest root in policy.roots;
      2. the app id matches policy.expected_app_id (and team id if given);
      3. the attested public key is the one in the leaf;
      4. the per-challenge assertion is a signature over the (channel-bound) nonce by that key
         -> replay- and relay-resistant;
      5. the leaf's attested policy records full security + SIP (as the WWDC26 session describes
         the key's policy being recorded in the leaf).

    On success -> level "app-attested" with claims GENUINE_APPLE, APP_IDENTITY, APP_UNMODIFIED,
    SIP, SECURE_BOOT_FULL, CHANNEL_BOUND established.

    LIMITS (always returned in `unestablished`): App Attest works for a FULL APP IN A USER
    CONTEXT only -- it cannot attest a daemon or system extension (CANNOT_DAEMON); on its own it
    does not prove the app was not started under a debugger (CANNOT_NO_DEBUGGER); and it does not
    exclude the machine's owner, who is an administrator on an unmanaged Mac (CANNOT_OWNER_LOCKED_OUT,
    CANNOT_HARDWARE).  So this is strong admission control against a non-admin user, and NOT a
    secrecy guarantee against the owner."""
    backend = "app-attest"
    level = LEVEL_APP

    def __init__(self, helper=None):
        self.helper = helper

    def local_evidence(self, nonce):
        if self.helper is None:
            raise RuntimeError("AppAttestAttestor needs a helper to produce evidence on this host "
                               "(a Mac runs macos/attest-helper; tests inject a fixture helper)")
        return self.helper.app_attest(nonce)

    def verify(self, evidence, nonce, policy):
        if not self._tagged(evidence):
            return AttestationResult(False, LEVEL_NONE, reasons=["not app-attest evidence"])
        unestablished = {CANNOT_NO_DEBUGGER, CANNOT_DAEMON, CANNOT_OWNER_LOCKED_OUT, CANNOT_HARDWARE}
        try:
            att = evidence["attestation"]
            chain = att["chain"]
            app_id = att.get("app_id")
            assertion = _b64d(evidence["assertion"]["sig"])
            attested_at = att.get("attested_at")
        except Exception:
            return AttestationResult(False, LEVEL_NONE, reasons=["malformed app-attest evidence"])

        if not policy.roots:
            return AttestationResult(False, LEVEL_NONE, reasons=["no App Attest root configured in policy"])
        if not C.verify_chain(policy.roots, chain):
            return AttestationResult(False, LEVEL_NONE,
                                     reasons=["attestation chain does not verify to the App Attest root"])
        if policy.expected_app_id and app_id != policy.expected_app_id:
            return AttestationResult(False, LEVEL_NONE,
                                     reasons=["app id %r is not the expected %r" % (app_id, policy.expected_app_id)])
        if policy.expected_team_id and not (app_id or "").startswith(policy.expected_team_id + "."):
            return AttestationResult(False, LEVEL_NONE, reasons=["app id is not under the expected team id"])

        leaf = chain[0]
        attested_pub = C.cert_pub_pem(leaf)
        if not C.verify(attested_pub, nonce, assertion):
            return AttestationResult(False, LEVEL_NONE,
                                     reasons=["assertion is not a signature over this challenge by the "
                                              "attested key (replayed, relayed, or wrong key)"])
        # Leaf policy: full security + SIP, recorded by the platform in the leaf.
        claims = _leaf_claims(leaf)
        established = {CLAIM_GENUINE_APPLE, CLAIM_APP_IDENTITY, CLAIM_APP_UNMODIFIED, CLAIM_CHANNEL_BOUND}
        reasons = []
        if policy.require_sip:
            if claims.get("sip") is True:
                established.add(CLAIM_SIP)
            else:
                return AttestationResult(False, LEVEL_NONE, established=established,
                                         unestablished=unestablished,
                                         reasons=["leaf does not record SIP enabled"])
        if policy.require_secure_boot_full:
            if claims.get("security") == "full":
                established.add(CLAIM_SECURE_BOOT_FULL)
            else:
                return AttestationResult(False, LEVEL_NONE, established=established,
                                         unestablished=unestablished,
                                         reasons=["leaf does not record full security mode"])
        expires_at = (attested_at + policy.max_age_s) if attested_at else None
        if expires_at is not None and time.time() > expires_at:
            return AttestationResult(False, LEVEL_NONE, established=established, unestablished=unestablished,
                                     reasons=["attestation is older than the policy max age; re-attest"],
                                     attested_at=attested_at, expires_at=expires_at)
        return AttestationResult(True, LEVEL_APP, established=established, unestablished=unestablished,
                                 reasons=reasons, attested_at=attested_at, expires_at=expires_at,
                                 app_id=app_id)


# ==================================================================== Managed Device Attestation
class ManagedDeviceAttestor(Attestor):
    """Managed Device Attestation path, for an MDM-enrolled fleet.

    The device obtains, via ACME device-attest-01, a certificate whose chain roots in Apple's
    Managed Device Attestation roots and whose leaf carries the attested device posture (SIP,
    secure boot, kext policy) and the enrolled-device identifier.  Acquisition is described and
    stubbed in the helper (it needs the MDM/ACME server and Apple); verification is here.

    Evidence (normalised):
        {"backend":"managed",
         "chain":[leaf_pem, intermediate_pem, ...],
         "assertion": {"sig": b64},
         "device_id": "<swarmnet device id>",
         "attested_at": epoch}

    verify():
      1. chain verifies to a Managed Device Attestation root in policy.roots;
      2. the attested claims are READ FROM THE VERIFIED LEAF (not trusted from any side channel):
         SIP, secure boot = full, kext policy, the enrolled identifier, and the MDM identity;
      3. the MDM identity matches policy.expected_mdm (the fleet's own);
      4. the per-challenge assertion is a signature over the channel-bound nonce by the leaf key,
         binding the device certificate to this live, mutually-authenticated connection.

    On success -> level "managed".  LIMITS (in `unestablished`): the machine's administrator /
    root still defeats it (CANNOT_OWNER_LOCKED_OUT) -- on a managed fleet the point is that an
    ORDINARY user is not an admin; a physical/DMA attack defeats it (CANNOT_HARDWARE); and a
    compromised MDM can vouch for a machine it should not.  See THREAT_MODEL_ADDED.md."""
    backend = "managed"
    level = LEVEL_MANAGED

    def __init__(self, helper=None):
        self.helper = helper

    def local_evidence(self, nonce):
        if self.helper is None:
            raise RuntimeError("ManagedDeviceAttestor needs a helper to produce evidence on this host "
                               "(a Mac runs macos/attest-helper; tests inject a fixture helper)")
        return self.helper.managed(nonce)

    def verify(self, evidence, nonce, policy):
        if not self._tagged(evidence):
            return AttestationResult(False, LEVEL_NONE, reasons=["not managed-attestation evidence"])
        unestablished = {CANNOT_OWNER_LOCKED_OUT, CANNOT_HARDWARE}
        try:
            chain = evidence["chain"]
            assertion = _b64d(evidence["assertion"]["sig"])
            device_id = evidence.get("device_id")
            attested_at = evidence.get("attested_at")
        except Exception:
            return AttestationResult(False, LEVEL_NONE, reasons=["malformed managed evidence"])

        if not policy.roots:
            return AttestationResult(False, LEVEL_NONE,
                                     reasons=["no Managed Device Attestation root configured in policy"])
        if not C.verify_chain(policy.roots, chain):
            return AttestationResult(False, LEVEL_NONE,
                                     reasons=["certificate chain does not verify to a Managed Device "
                                              "Attestation root"])
        leaf = chain[0]
        if not C.verify(C.cert_pub_pem(leaf), nonce, assertion):
            return AttestationResult(False, LEVEL_NONE,
                                     reasons=["assertion is not a signature over this challenge by the "
                                              "device certificate key (replayed, relayed, or wrong key)"])
        claims = _leaf_claims(leaf)
        enrolled_id = C.cert_subject_cn(leaf) or claims.get("udid")
        mdm = claims.get("mdm")
        established = {CLAIM_GENUINE_APPLE, CLAIM_MDM_ENROLLED, CLAIM_CHANNEL_BOUND}
        if policy.expected_mdm and mdm != policy.expected_mdm:
            return AttestationResult(False, LEVEL_NONE, established=established, unestablished=unestablished,
                                     reasons=["device is enrolled in MDM %r, not the fleet's %r"
                                              % (mdm, policy.expected_mdm)])
        if policy.require_sip:
            if claims.get("sip") is True:
                established.add(CLAIM_SIP)
            else:
                return AttestationResult(False, LEVEL_NONE, established=established, unestablished=unestablished,
                                         reasons=["device does not attest SIP enabled"])
        if policy.require_secure_boot_full:
            if claims.get("secure_boot") == "full":
                established.add(CLAIM_SECURE_BOOT_FULL)
            else:
                return AttestationResult(False, LEVEL_NONE, established=established, unestablished=unestablished,
                                         reasons=["device does not attest full secure boot"])
        if claims.get("kext"):
            established.add(CLAIM_KEXT_POLICY)
        if policy.require_kext_restricted and claims.get("kext") != "restricted":
            return AttestationResult(False, LEVEL_NONE, established=established, unestablished=unestablished,
                                     reasons=["device kext policy is %r, not 'restricted'" % claims.get("kext")])
        expires_at = (attested_at + policy.max_age_s) if attested_at else None
        if expires_at is not None and time.time() > expires_at:
            return AttestationResult(False, LEVEL_NONE, established=established, unestablished=unestablished,
                                     reasons=["attestation is older than the policy max age; re-attest"],
                                     attested_at=attested_at, expires_at=expires_at)
        return AttestationResult(True, LEVEL_MANAGED, device_id=enrolled_id or device_id,
                                 established=established, unestablished=unestablished,
                                 attested_at=attested_at, expires_at=expires_at, mdm=mdm)


def _leaf_claims(leaf_pem):
    """The normalised claim set carried in a leaf certificate, as a dict (or {}).

    The value is base64url(JSON) in the claim extension (see fixtures / helper NOTES).  Plain
    JSON is also accepted for forward compatibility."""
    raw = C.read_claim_ext(leaf_pem)
    if not raw:
        return {}
    for decode in (lambda s: json.loads(base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))),
                   json.loads):
        try:
            d = decode(raw)
            if isinstance(d, dict):
                return d
        except Exception:
            continue
    return {}


# -------------------------------------------------------------------- registry
def attestor_for(backend, helper=None, key_pem=None):
    """Make the back end that understands `backend`'s evidence."""
    if backend == DevAttestor.backend:
        return DevAttestor(key_pem=key_pem)
    if backend == AppAttestAttestor.backend:
        return AppAttestAttestor(helper=helper)
    if backend == ManagedDeviceAttestor.backend:
        return ManagedDeviceAttestor(helper=helper)
    raise ValueError("unknown attestation backend %r" % backend)
