"""The admission protocol: a challenge-response that composes with swarmnet's mutual TLS.

It runs during enrolment and on every reconnect.  Each side sends a fresh nonce; the peer
returns attestation evidence bound to BOTH that nonce AND its own swarmnet TLS device key, so the
evidence cannot be replayed from another machine or relayed through a man in the middle.

Channel binding.  The attestor interface signs one challenge (`local_evidence(nonce)` /
`verify(evidence, nonce, policy)`).  This layer folds the TLS key into that challenge:

    composite = SHA256( "swarm-attest-v1" || raw_nonce || peer_TLS_SPKI_DER )

The responder signs the composite built from ITS OWN TLS key; the verifier rebuilds the composite
from the TLS key of the actual authenticated connection (swarmnet gives it the peer certificate).
If the two keys differ -- a relay presenting someone else's evidence over its own TLS session --
the composite differs and the assertion signature fails.  A replay from a past session fails
because the raw nonce is fresh.

Downgrade resistance: the required level comes from the coordinator's NetworkPolicy, never from
the node.  A node that sends weaker (or no) evidence to a `managed` / `app-attested` network is
refused; a node that claims to be on an `open` network has no say over a `managed` coordinator.
"""
import hashlib
import secrets
import time

from . import attestor as A
from . import cryptoutil as C
from . import policy as P

NONCE_BYTES = 32


class AdmissionError(Exception):
    pass


def new_nonce():
    """A fresh challenge nonce (bytes)."""
    return secrets.token_bytes(NONCE_BYTES)


def composite(raw_nonce, tls_spki_der):
    """The channel-bound challenge the attestor actually signs/verifies:

        SHA256( domain || raw_nonce || peer_TLS_SPKI_DER )
    """
    if isinstance(raw_nonce, str):
        raw_nonce = bytes.fromhex(raw_nonce)
    h = hashlib.sha256()
    h.update(C.BINDING_DOMAIN)
    h.update(raw_nonce)
    h.update(tls_spki_der)
    return h.digest()


def respond(attestor, raw_nonce, my_tls_spki_der):
    """RESPONDER side: produce evidence for a received nonce, bound to my own TLS key."""
    return attestor.local_evidence(composite(raw_nonce, my_tls_spki_der))


class Admission:
    """VERIFIER side.  Holds the network policy and admits or refuses a peer's evidence.

    `tls_spki_of` is a callable mapping a peer (whatever token the caller uses) to the peer's TLS
    SubjectPublicKeyInfo DER, taken from the certificate of the live connection.  Passing the TLS
    key explicitly to `admit` is also supported.
    """

    def __init__(self, netpol):
        self.netpol = netpol

    def admit(self, device_id, evidence, raw_nonce, peer_tls_spki_der, now=None):
        """Decide whether `device_id`, which presented `evidence` over a connection whose TLS key
        is `peer_tls_spki_der`, may be admitted.  Returns an AttestationResult whose .ok is the
        admission decision and whose .level/.established/.reasons describe what was proven."""
        now = now or time.time()
        required = self.netpol.required_level(device_id)
        challenge = composite(raw_nonce, peer_tls_spki_der)

        # No evidence at all.
        if not isinstance(evidence, dict) or "backend" not in evidence:
            if required == A.LEVEL_NONE:
                return A.AttestationResult(True, A.LEVEL_NONE, device_id=device_id,
                                           reasons=["open network: admitted without attestation (INSECURE)"])
            return A.AttestationResult(False, A.LEVEL_NONE, device_id=device_id,
                                       reasons=["no attestation evidence, but this network requires %s "
                                                "(attestation step cannot be stripped)" % required])

        backend = evidence.get("backend")
        if not self.netpol.allowed_backend(backend):
            return A.AttestationResult(False, A.LEVEL_NONE, device_id=device_id,
                                       reasons=["attestation back end %r is not trusted on this network"
                                                % backend])
        pol = self.netpol.policy_for(backend)
        if pol is None:
            # open network, no configured policy: dev is allowed for continuity only.
            if self.netpol.is_open() and backend == A.DevAttestor.backend:
                pol = A.Policy(allow_dev=True)
            elif self.netpol.is_open():
                # open network verifying real evidence without trust anchors: best-effort, cannot
                # establish a level, still admit (open admits everyone) and say so.
                return A.AttestationResult(True, A.LEVEL_NONE, device_id=device_id,
                                           reasons=["open network: evidence present but no trust anchor "
                                                    "configured to check it; recorded as unverified"])
            else:
                return A.AttestationResult(False, A.LEVEL_NONE, device_id=device_id,
                                           reasons=["no policy configured for back end %r" % backend])

        att = A.attestor_for(backend)
        result = att.verify(evidence, challenge, pol)
        result.device_id = result.device_id or device_id

        if required == A.LEVEL_NONE:
            # Open network: admit regardless, but keep the real verified level and reasons.
            if not result.ok:
                result.reasons.append("open network: admitted despite verification failure (INSECURE); "
                                      "recorded attestation level is 'none'")
                return A.AttestationResult(True, A.LEVEL_NONE, device_id=device_id,
                                           established=result.established, unestablished=result.unestablished,
                                           reasons=result.reasons, app_id=result.app_id, mdm=result.mdm)
            return result

        # A level is required.
        if not result.ok:
            return result
        if not P.level_meets(result.level, required):
            return A.AttestationResult(False, result.level, device_id=result.device_id,
                                       established=result.established, unestablished=result.unestablished,
                                       reasons=result.reasons + ["attestation level %r is below the required %r"
                                                                 % (result.level, required)],
                                       attested_at=result.attested_at, expires_at=result.expires_at,
                                       app_id=result.app_id, mdm=result.mdm)
        return result
