"""The planner: which Mac holds which layers.  Pure functions, no I/O.

Input: the model's Layout (bytes per layer) and what each connected Mac offers (the memory
budget from its owner guard, whether it has the model files, whether it may take work now).
Output: contiguous slices, one per chosen Mac, sized in proportion to the budgets; and, when
memory is left over, redundancy: one warm spare for the riskiest Mac's slice, then standbys.

Rules, in order:
  1. Never a slice on a Mac that lacks the model files, is backing off (guard stage > 0), or
     whose budget is smaller than the slice plus working room (`margin`).
  2. The coordinator's own Mac first: it gets the first slice, so the embedding and the token
     loop start locally and its slice costs no network round trip.
  3. As few other Macs as possible (each one adds a network round trip per token): the Macs
     with the largest budgets are taken first, and only as many as are needed.
  4. Among the chosen Macs the cuts minimise the fullest Mac's share of its own budget, which
     is "proportional to budgets" made exact for layers of unequal size.
"""
import math

from .home import fmt_gb

MARGIN = 1.05          # a slice needs its weights plus about 5% for conversation state and scratch


class NodeView:
    """One Mac as the planner sees it."""

    def __init__(self, id, name=None, budget=0, has_model=True, stage=0, intake=True, local=False,
                 risk=None, slots=2, why=None, rtt_ms=None, connected=True):
        self.id, self.name = id, name or id
        self.budget = int(budget or 0)
        self.has_model, self.stage, self.intake, self.local = has_model, stage, intake, local
        self.risk, self.slots, self.why, self.rtt_ms, self.connected = risk, slots, why, rtt_ms, connected

    def usable(self):
        return self.cannot() is None

    def cannot(self):
        """None, or the reason this Mac cannot be given a slice right now (plain words)."""
        if not self.connected:
            return "not connected"
        if not self.has_model:
            return self.why or "model files not complete (run ./swarm get-model there)"
        if self.stage > 0 or not self.intake:
            return self.why or "its owner guard is backing off (stage %d)" % self.stage
        if self.budget <= 0:
            return self.why or "its owner guard offers no memory right now"
        return None


class Assign:
    def __init__(self, node, a, b, nbytes):
        self.node, self.a, self.b, self.nbytes = node, a, b, nbytes

    @property
    def layers(self):
        return [self.a, self.b]


class Extra:
    def __init__(self, node, slice_idx, nbytes, kind="spare"):
        self.node, self.slice, self.nbytes, self.kind = node, slice_idx, nbytes, kind


class Plan:
    def __init__(self, ok, slices=(), extras=(), message="", need=0, offered=0, missing=0, reasons=None, names=None):
        self.ok, self.slices, self.extras = ok, list(slices), list(extras)
        self.message, self.need, self.offered, self.missing = message, need, offered, missing
        self.reasons = reasons or {}
        self.names = names or {}

    def nodes(self):
        return [s.node for s in self.slices]

    def shape(self):
        """What makes two plans 'the same arrangement': who holds a slice in which order, and
        who backs up whom.  Cuts are left out on purpose (a few MB of budget drift must not
        cause a reload)."""
        return (tuple(self.nodes()), tuple(sorted((e.node, self.slices[e.slice].node) for e in self.extras)))

    def cuts(self):
        return [(s.node, s.a, s.b) for s in self.slices]

    def text(self):
        if not self.ok:
            return self.message
        nm = lambda n: self.names.get(n, n)                 # noqa: E731
        parts = []
        for i, s in enumerate(self.slices):
            t = "%s: layers %d–%d (%s)" % (nm(s.node), s.a, s.b, fmt_gb(s.nbytes))
            mine = [e for e in self.extras if e.node == s.node]
            for e in mine:
                t += " + %s for %s" % ("warm spare" if e.kind == "spare" else "standby", nm(self.slices[e.slice].node))
            parts.append(t)
        for e in self.extras:
            if e.node not in self.nodes():
                parts.append("%s: %s for %s (layers %d–%d, %s)" % (
                    nm(e.node), "warm spare" if e.kind == "spare" else "standby", nm(self.slices[e.slice].node),
                    self.slices[e.slice].a, self.slices[e.slice].b, fmt_gb(e.nbytes)))
        return " · ".join(parts)

    def as_dict(self):
        return dict(ok=self.ok, text=self.text(), need=self.need, offered=self.offered, missing=self.missing,
                    slices=[dict(node=s.node, layers=[s.a, s.b], bytes=s.nbytes) for s in self.slices],
                    extras=[dict(node=e.node, slice=e.slice, bytes=e.nbytes, kind=e.kind) for e in self.extras])


def need_bytes(layout, a, b, margin=MARGIN):
    return int(math.ceil(layout.slice_bytes(a, b) * margin))


def _split(layout, budgets, margin):
    """Cut layers [0, n) into len(budgets) contiguous non-empty slices, slice i within
    budgets[i], minimising the largest need/budget ratio.  Returns the cut points or None."""
    n, k = layout.n_layers, len(budgets)
    if k > n:
        return None
    INF = float("inf")
    need = lambda a, b: layout.slice_bytes(a, b) * margin        # noqa: E731
    f = [[INF] * (n + 1) for _ in range(k + 1)]
    arg = [[-1] * (n + 1) for _ in range(k + 1)]
    f[0][0] = 0.0
    for i in range(1, k + 1):
        B = budgets[i - 1]
        for j in range(i, n - (k - i) + 1):
            if i == k and j != n:
                continue
            for m in range(i - 1, j):
                if f[i - 1][m] == INF:
                    continue
                u = need(m, j) / B if B > 0 else INF
                v = max(f[i - 1][m], u)
                if v < f[i][j]:
                    f[i][j], arg[i][j] = v, m
    if f[k][n] > 1.0 + 1e-12:
        return None
    cuts, j = [n], n
    for i in range(k, 0, -1):
        j = arg[i][j]
        cuts.append(j)
    return cuts[::-1]


def make_plan(layout, nodes, margin=MARGIN, redundancy="auto", keep=None):
    """nodes: NodeView list.  redundancy: 'auto' (spare, then standbys), 'spare' (at most the
    one warm spare) or 'none'.  keep: a Plan whose cuts are reused when the same Macs in the
    same order still fit them (so budget drift does not move layers about)."""
    names = {n.id: n.name for n in nodes}
    usable = [n for n in nodes if n.usable()]
    reasons = {n.id: n.cannot() for n in nodes if not n.usable()}
    order = sorted(usable, key=lambda n: (not n.local, -n.budget, n.id))
    total_need = need_bytes(layout, 0, layout.n_layers, margin)
    chosen = cuts = None
    for k in range(1, len(order) + 1):
        c = _split(layout, [n.budget for n in order[:k]], margin)
        if c is not None:
            chosen, cuts = order[:k], c
            break
    if keep is not None and keep.ok and chosen is not None:
        # The arrangement in force stays (same Macs, same cuts) while every one of its Macs can
        # still hold its slice, unless starting afresh is really better: fewer Macs in the
        # chain, or the first slice coming home to the coordinator's own Mac.
        by = {n.id: n for n in usable}
        if all(s.node in by and need_bytes(layout, s.a, s.b, margin) <= by[s.node].budget for s in keep.slices):
            fresh_better = len(chosen) < len(keep.slices) or (chosen[0].local and not by[keep.slices[0].node].local)
            if not fresh_better:
                chosen = [by[s.node] for s in keep.slices]
                cuts = [0] + [s.b for s in keep.slices]
    if chosen is None:
        offered = sum(n.budget for n in usable)
        missing = max(0, total_need - offered)
        lines = []
        for n in nodes:
            why = n.cannot()
            lines.append("  %s: %s" % (n.name, "offers %s" % fmt_gb(n.budget) if why is None else "cannot help: " + why))
        if missing > 0:
            head = ("Not enough memory: the model needs %s (weights %s plus working room) and the Macs that can "
                    "help offer %s, so %s is missing." % (fmt_gb(total_need), fmt_gb(layout.total), fmt_gb(offered),
                                                           fmt_gb(missing)))
        else:
            head = ("The Macs offer %s in total and the model needs %s, but no way of cutting its %d layers fits "
                    "every Mac's own budget." % (fmt_gb(offered), fmt_gb(total_need), layout.n_layers))
            missing = 1
        return Plan(False, message="\n".join([head] + lines), need=total_need, offered=offered, missing=missing,
                    reasons=reasons, names=names)
    slices = [Assign(n.id, a, b, layout.slice_bytes(a, b)) for n, a, b in zip(chosen, cuts[:-1], cuts[1:])]
    plan = Plan(True, slices, need=total_need, offered=sum(n.budget for n in usable), reasons=reasons, names=names)
    if redundancy != "none":
        _redundancy(plan, layout, usable, margin, only_spare=(redundancy == "spare"))
    return plan


def _redundancy(plan, layout, usable, margin, only_spare):
    left = {n.id: n.budget for n in usable}
    slots = {n.id: n.slots for n in usable}
    risk = {n.id: (n.risk or 0.0) for n in usable}
    local = {n.id: n.local for n in usable}
    for s in plan.slices:
        left[s.node] -= need_bytes(layout, s.a, s.b, margin)
        slots[s.node] -= 1
    # riskiest first; between equals a Mac across the network before the coordinator's own
    order = sorted(range(len(plan.slices)), key=lambda i: (-risk[plan.slices[i].node], local[plan.slices[i].node], i))
    for i in order:
        s = plan.slices[i]
        need = need_bytes(layout, s.a, s.b, margin)
        cands = [n for n in left if n != s.node and slots[n] > 0 and left[n] >= need]
        if not cands:
            continue
        n = max(cands, key=lambda x: (left[x], x))
        plan.extras.append(Extra(n, i, layout.slice_bytes(s.a, s.b)))
        left[n] -= need
        slots[n] -= 1
        if only_spare:
            break
    if len(plan.extras) > 1:
        for e in plan.extras:
            e.kind = "standby"


def better(new, cur, local=None):
    """Is `new` worth a reload over the plan in force?  Only for a real gain: it works and the
    current one does not, fewer Macs in the chain, the first slice comes home to the
    coordinator's own Mac (`local`), or more redundancy."""
    if not new.ok:
        return False
    if cur is None or not cur.ok:
        return True
    if len(new.slices) != len(cur.slices):
        return len(new.slices) < len(cur.slices)
    if local is not None and new.nodes()[0] == local and cur.nodes()[0] != local:
        return True
    return len(new.extras) > len(cur.extras)
