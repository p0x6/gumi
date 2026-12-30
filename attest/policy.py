"""Per-network attestation policy.

A network runs at one of four policy levels:

  open          today's behaviour: attestation is OPTIONAL and the network is loudly labelled
                insecure for sensitive work.  Every node is admitted; the level each node reached
                (if it sent evidence at all) is still recorded and surfaced.
  app-attested  every node must pass App Attest (or Managed Device Attestation, which is stronger).
  managed       every node must pass Managed Device Attestation with the fleet's expected MDM
                identity.
  mixed         per-node requirements: a default level plus a map of device id -> required level.

The policy is the COORDINATOR's; a node cannot talk the coordinator down to a weaker level
(downgrade resistance).  A node's own claim about what level it runs at is never consulted here:
`required_level` is read from this object, which the coordinator controls.
"""
from . import attestor as A


MODES = ("open", "app-attested", "managed", "mixed")

# Which attestation level each mode demands of a node by default.
_MODE_LEVEL = {
    "open": A.LEVEL_NONE,
    "app-attested": A.LEVEL_APP,
    "managed": A.LEVEL_MANAGED,
    "mixed": A.LEVEL_NONE,       # overridden by default_level / per_node
}


class NetworkPolicy:
    """What the coordinator requires of the Macs in this network.

    policies:   backend name -> attestor.Policy (trust anchors + requirements).  Supply the
                back ends this network trusts, e.g. {"managed": Policy(roots=[...], expected_mdm=...)}.
    per_node:   device id -> required level (for mixed, or to pin one node tighter/looser).
    default_level: for mixed, the level required of nodes not in per_node.
    """

    def __init__(self, mode="open", policies=None, per_node=None, default_level=None):
        if mode not in MODES:
            raise ValueError("unknown policy mode %r (one of %s)" % (mode, ", ".join(MODES)))
        self.mode = mode
        self.policies = dict(policies or {})
        self.per_node = dict(per_node or {})
        self.default_level = default_level or _MODE_LEVEL[mode]

    # -- what is required
    def required_level(self, device_id=None):
        if self.mode == "mixed":
            if device_id is not None and device_id in self.per_node:
                return self.per_node[device_id]
            return self.default_level
        if device_id is not None and device_id in self.per_node:
            return self.per_node[device_id]
        return _MODE_LEVEL[self.mode]

    def policy_for(self, backend):
        """The attestor.Policy for a back end, or None if this network does not trust it."""
        return self.policies.get(backend)

    def allowed_backend(self, backend):
        """Whether a back end may even be attempted.  In `open`, dev evidence is allowed (so the
        insecure path works); otherwise only back ends with a configured policy."""
        if self.mode == "open":
            return True
        return backend in self.policies

    def is_open(self):
        return self.mode == "open"

    def as_dict(self):
        return dict(mode=self.mode, default_level=self.default_level,
                    per_node=dict(self.per_node),
                    backends=sorted(self.policies.keys()))


def level_meets(achieved, required):
    """True iff an achieved level is at least the required level."""
    return A.level_rank(achieved) >= A.level_rank(required)
