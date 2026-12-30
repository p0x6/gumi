"""Coordinator-side record of each member's attestation, re-checking, and routing.

The coordinator records every member's attestation status, re-checks it periodically and on
reconnect, and drops a node that stops attesting.  It also answers two user-facing questions
honestly:

  * a routing filter: "only route my conversations through nodes at attestation level >= X",
    with a clear refusal/warning when the available nodes cannot meet it;
  * a per-conversation "who could see this" summary: the Macs that handled a conversation's
    hidden states, each one's attestation level, the specific claims that were verified, and its
    admin posture -- so a user can see, before and after a prompt, exactly which machines
    processed it and how trusted each was.

Honesty: the level/claims are what attestation actually established.  Admin posture is DERIVED
from those claims; it is never a claim that the owner cannot read the data.  A managed device is
one where the fleet's MDM policy is expected to keep ordinary users off admin -- which is a
policy statement, not a proof.  See attest/THREAT_MODEL_ADDED.md.
"""
import time

from . import attestor as A
from . import policy as P


def admin_posture(result):
    """A short, honest description of the machine's administrative posture, derived from the
    verified claims.  Returns (posture, caveat)."""
    if result is None or result.level == A.LEVEL_NONE:
        return ("unattested", "identity and integrity are unproven; treat as fully untrusted")
    if result.level == A.LEVEL_MANAGED:
        bits = []
        if A.CLAIM_SIP in result.established:
            bits.append("SIP on")
        if A.CLAIM_SECURE_BOOT_FULL in result.established:
            bits.append("full secure boot")
        if A.CLAIM_KEXT_POLICY in result.established:
            bits.append("kext policy set")
        extra = (" (%s)" % ", ".join(bits)) if bits else ""
        return ("managed device, MDM-enrolled" + extra,
                "the fleet's MDM is expected to keep ordinary users off administrator; an admin, "
                "root, a compromised MDM or a physical/DMA attack still defeats this")
    # app-attested
    return ("unmanaged Mac, app-attested",
            "the machine's owner is an administrator and can, with effort, read the process; "
            "attestation proves the app and hardware, not secrecy from the owner")


class Member:
    """One member's current attestation state."""

    def __init__(self, device_id, name=None):
        self.device_id = device_id
        self.name = name or device_id
        self.result = None                 # last AttestationResult (admitted one)
        self.recorded_at = None            # wall time the result was recorded
        self.failures = 0

    def level(self):
        return self.result.level if (self.result and self.result.ok) else A.LEVEL_NONE

    def admitted(self):
        return bool(self.result and self.result.ok)

    def status(self, now=None):
        now = now or time.time()
        posture, caveat = admin_posture(self.result if self.admitted() else None)
        r = self.result
        return dict(
            device_id=self.device_id,
            name=self.name,
            attestation_level=self.level(),
            admitted=self.admitted(),
            claims_verified=sorted(r.established) if r else [],
            claims_unestablished=sorted(r.unestablished) if r else [],
            app_id=r.app_id if r else None,
            mdm=r.mdm if r else None,
            admin_posture=posture,
            posture_caveat=caveat,
            age_s=round(now - self.recorded_at, 1) if self.recorded_at else None,
            expires_at=r.expires_at if r else None,
            reasons=list(r.reasons) if r else [],
        )


class Membership:
    """Tracks the attestation of every member for one network."""

    def __init__(self, netpol, reattest_s=300):
        self.netpol = netpol
        self.reattest_s = reattest_s
        self.members = {}                  # device_id -> Member

    def record(self, device_id, result, name=None, now=None):
        """Store the outcome of admitting (or trying to admit) a member.  A result whose .ok is
        False means the member is NOT admitted; if it was admitted before, it is dropped."""
        now = now or time.time()
        m = self.members.get(device_id)
        if m is None:
            m = self.members[device_id] = Member(device_id, name)
        if name:
            m.name = name
        m.result = result            # the latest decision governs; a failed result drops admission
        m.recorded_at = now
        m.failures = 0 if result.ok else m.failures + 1
        return m

    def drop(self, device_id):
        """Remove a member (it left, was revoked, or stopped attesting)."""
        return self.members.pop(device_id, None)

    def level_of(self, device_id):
        m = self.members.get(device_id)
        return m.level() if m else A.LEVEL_NONE

    def admitted_devices(self):
        return [d for d, m in self.members.items() if m.admitted()]

    def due_for_recheck(self, now=None, reconnected=()):
        """Device ids that should be re-attested: attestation expired, older than reattest_s, or
        just reconnected."""
        now = now or time.time()
        due = set(reconnected)
        for d, m in self.members.items():
            if not m.admitted():
                continue
            if m.result.expires_at is not None and now > m.result.expires_at:
                due.add(d)
            elif m.recorded_at is not None and now - m.recorded_at > self.reattest_s:
                due.add(d)
        return sorted(due)

    def status(self, now=None):
        now = now or time.time()
        return [m.status(now) for m in sorted(self.members.values(), key=lambda m: m.name)]

    # ---------------------------------------------------------------- routing
    def route_filter(self, min_level, device_ids=None, now=None):
        """Which members are eligible to carry a conversation at `min_level`, and which are not.

        Returns dict(eligible=[ids], excluded=[{device_id, name, level, reason}], ok=bool).
        `ok` is False when NOTHING is eligible.  Callers combine this with the model layout to
        decide whether the conversation can actually be laid out (see can_route)."""
        now = now or time.time()
        ids = device_ids if device_ids is not None else list(self.members.keys())
        eligible, excluded = [], []
        for d in ids:
            m = self.members.get(d)
            lvl = m.level() if m else A.LEVEL_NONE
            # An expired attestation does not count until re-attested.
            expired = bool(m and m.admitted() and m.result.expires_at and now > m.result.expires_at)
            if m and m.admitted() and not expired and P.level_meets(lvl, min_level):
                eligible.append(d)
            else:
                reason = "attestation expired; awaiting re-attestation" if expired else \
                    "attestation level %r is below the required %r" % (lvl, min_level)
                excluded.append(dict(device_id=d, name=(m.name if m else d), level=lvl, reason=reason))
        return dict(eligible=eligible, excluded=excluded, ok=bool(eligible), min_level=min_level)

    def can_route(self, min_level, slices_needed=1, device_ids=None, now=None):
        """Whether a conversation restricted to `min_level` can be carried: enough eligible Macs
        for the number of slices the layout needs.  Returns dict with ok, a decision ('route',
        'warn', 'refuse') and a human reason."""
        f = self.route_filter(min_level, device_ids, now)
        n = len(f["eligible"])
        if n >= slices_needed:
            return dict(ok=True, decision="route", eligible=f["eligible"], excluded=f["excluded"],
                        reason="%d eligible Mac%s at level >= %s" % (n, "" if n == 1 else "s", min_level))
        if n == 0:
            return dict(ok=False, decision="refuse", eligible=[], excluded=f["excluded"],
                        reason="no Mac meets attestation level >= %s; refusing to route this "
                               "conversation" % min_level)
        return dict(ok=False, decision="refuse", eligible=f["eligible"], excluded=f["excluded"],
                    reason="only %d Mac%s meet level >= %s but %d slice-holders are needed; "
                           "refusing to route" % (n, "" if n == 1 else "s", min_level, slices_needed))

    # ---------------------------------------------------------------- who could see this
    def who_saw(self, device_ids, now=None):
        """The per-conversation "who could see this" summary: for each Mac that handled the
        conversation's hidden states, its attestation level, verified claims and admin posture.

        IMPORTANT, and stated in the summary: every listed Mac received hidden states IN THE
        CLEAR and, with public weights, those invert back to the prompt.  Attestation says WHO
        ran the code and how trusted the machine is, NOT that the data was hidden from it."""
        now = now or time.time()
        rows = []
        min_rank = 99
        for d in device_ids:
            m = self.members.get(d)
            st = m.status(now) if m else dict(
                device_id=d, name=d, attestation_level=A.LEVEL_NONE, admitted=False,
                claims_verified=[], claims_unestablished=[], app_id=None, mdm=None,
                admin_posture="unknown (not a current member)",
                posture_caveat="not tracked; treat as untrusted", age_s=None, expires_at=None, reasons=[])
            rows.append(st)
            min_rank = min(min_rank, A.level_rank(st["attestation_level"]))
        weakest = next((lvl for lvl, r in A.LEVEL_ORDER.items() if r == min_rank), A.LEVEL_NONE)
        return dict(
            handlers=rows,
            weakest_level=weakest,
            note="Each Mac listed received this conversation's hidden states in the clear; with "
                 "public weights those can be turned back into the prompt. Attestation shows who "
                 "ran the code and how trusted each machine is, not that the data was hidden from "
                 "it. The conversation is only as protected as its weakest handler.",
        )
