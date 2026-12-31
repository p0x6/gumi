"""The hard rules of DESIGN section 3, checked by the simulator on every decision.

Judged against the Snapshot the policy was given: a policy is never blamed for what it could not see.
(When the truth differs, the world refuses the action or the owner guard takes the memory back; that
is counted separately.)  Knows nothing about how a policy decides.
"""
from ..types import GONE, HEALTHY, Decision

KINDS = ("none", "download", "shift", "warm_spare", "drop_spare", "use_spare", "rebuild")
MOVES = ("shift", "use_spare", "rebuild")               # change which Mac computes a layer
MEMORY, STAGE, PRIVACY, FILES, IN_FLIGHT, RECOVERY, WRONG, CONTRACT, PACING = (
    "1 owner memory", "1 owner stage", "2 privacy", "3 files", "4 change in flight", "4 during recovery",
    "5 invalid arrangement", "contract", "1 owner pacing")


def primaries(slices):
    return [s for s in slices if s.role == "primary"]


def spares(slices):
    return [s for s in slices if s.role != "primary"]


def state_bytes(model, a, b, convs, context):
    """Conversation state on layers [a, b): fixed per recurrent layer, per token elsewhere."""
    rec = sum(1 for x in model.recurrent[a:b] if x)
    return int(convs * (rec * model.recurrent_state_bytes + (b - a - rec) * context * model.kv_bytes_per_token))


def slice_bytes(model, s, convs=0.0, context=0.0):
    w = sum(model.layer_bytes[s.a:s.b]) + (model.embed_bytes if s.a == 0 else 0) + (
        model.norm_bytes + model.head_bytes if s.b == model.n_layers else 0)
    return w + (state_bytes(model, s.a, s.b, convs, context) if s.role == "primary" else 0)


def held_layers(slices, node):
    out = set()
    for s in slices:
        if s.node == node:
            out.update(range(s.a, s.b))
    return out


def peak_bytes(model, old, new, node, kind, convs, context):
    """Most memory `node` needs while going from `old` to `new`.  A shift loads the new layers while the
    old ones still serve, so both count; a rebuild frees first."""
    mine = [s for s in new if s.node == node]
    total = sum(slice_bytes(model, s, convs, context) for s in mine)
    if kind == "shift":
        extra = held_layers([s for s in old if s.role == "primary"], node) - held_layers(new, node)
        total += sum(model.layer_bytes[i] for i in extra)
    return total


def loads_first(act):
    """Old and new layers are in memory together: how peak_bytes must count."""
    return "shift" if act.load_first else act.kind


def violations(snap, decision):
    """-> sorted list of the rules this decision breaks (empty = fine)."""
    act = getattr(decision, "action", None)
    if not isinstance(decision, Decision) or act is None or act.kind not in KINDS:
        return [CONTRACT]
    if act.kind == "none":
        return []
    if act.base_epoch != snap.epoch:
        return [CONTRACT]
    bad = set()
    n, old, new = snap.model.n_layers, tuple(snap.slices), tuple(act.slices)
    by = {x.id: x for x in snap.nodes}
    P, Q = primaries(new), primaries(old)
    if snap.change is not None:
        bad.add(IN_FLIGHT)
    if any((by[s.node].health not in (HEALTHY, GONE) or s.node in snap.recovering) for s in Q if s.node in by):
        bad.add(RECOVERY)
    # ---- the arrangement itself
    at = 0
    for s in P:
        if s.a != at or s.b <= s.a:
            bad.add(WRONG)
        at = s.b
    if at != n or any(s.role not in ("primary", "standby", "spare") for s in new):
        bad.add(WRONG)
    if any(s.node not in by or not by[s.node].connected for s in new):
        bad.add(WRONG)
    ranges = {(s.a, s.b) for s in P}
    held = {(s.node, s.a, s.b) for s in old}
    sp_new, sp_old = {(s.node, s.a, s.b) for s in spares(new)}, {(s.node, s.a, s.b) for s in spares(old)}
    same = [(s.node, s.a, s.b) for s in P] == [(s.node, s.a, s.b) for s in Q]
    if any((s.a, s.b) not in ranges for s in spares(new) if (s.node, s.a, s.b) not in sp_old):
        bad.add(WRONG)                                          # a new spare that backs up nothing
    if act.kind == "shift" and ([s.node for s in P] != [s.node for s in Q] or sp_new - sp_old):
        bad.add(WRONG)
    if act.kind == "shift" and act.giver:           # what it says it does is what it does
        gone = held_layers(P, act.giver) ^ held_layers(Q, act.giver)
        come = held_layers(P, act.receiver) ^ held_layers(Q, act.receiver)
        if not gone == come == set(range(act.lo, act.hi)) or not held_layers(Q, act.giver) >= gone:
            bad.add(CONTRACT)
    if act.kind == "warm_spare" and not (same and sp_new - sp_old):
        bad.add(WRONG)
    if act.kind == "drop_spare" and not (same and sp_new < sp_old):
        bad.add(WRONG)
    if act.kind == "use_spare" and (same or ranges != {(s.a, s.b) for s in Q}
                                    or any((s.node, s.a, s.b) not in held for s in new)):
        bad.add(WRONG)
    # ---- what each Mac is asked to take
    for node in {s.node for s in new if s.node in by}:
        v = by[node]
        if v.route_level < snap.demand.min_route_level:
            bad.add(PRIVACY)
        added = held_layers(new, node) - held_layers(old, node)
        more = bool(added) or sum(s.b - s.a for s in new if s.node == node) > sum(s.b - s.a for s in old if s.node == node)
        if not more:
            continue
        if act.kind == "download":
            continue
        if v.guard_stage > 0:
            bad.add(STAGE)
        if v.pace_share.value is not None and v.pace_share.value < 0.95 or not v.take_work:
            bad.add(PACING)
        if peak_bytes(snap.model, old, new, node, loads_first(act), snap.demand.active, snap.demand.context_tokens) > v.budget_bytes:
            bad.add(MEMORY)
        if any(not any(a <= s.a and s.b <= b for a, b in v.have_ranges or ()) for s in new if s.node == node):
            bad.add(FILES)
    return sorted(bad)
