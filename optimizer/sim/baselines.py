"""Policies to compare against.

    Nothing      never acts.  (The service still recovers by itself; world.World._recover.)
    Today        the shipped planner: node/guminode/plan.py, called as service.py _idle() calls it
    NaiveGreedy  the best looking plan, at once, every time
    Oracle       knows the truth, past and future; an estimated upper bound

attach(world) gives a policy the simulator itself.  Oracle uses all of it.  Today uses one number, how
many answers are running this instant, which the real service knows and the Snapshot only has smoothed.
"""
import os
import sys

from ..types import EVERYTHING, GONE, HEALTHY, Action, Decision, SliceState
from . import rules
from .search import plans, rate

_NODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "node")
if _NODE not in sys.path:
    sys.path.append(_NODE)
from guminode import plan as P                                                         # noqa: E402


def none(snap, why):
    return Decision(snap.t, Action("none", base_epoch=snap.epoch), why)


def act(snap, kind, slices, why):
    was = {i: s.node for s in rules.primaries(snap.slices) for i in range(s.a, s.b)}
    moved = sum(1 for s in rules.primaries(slices) for i in range(s.a, s.b) if was.get(i) != s.node)
    return Decision(snap.t, Action(kind, tuple(slices), moved, snap.epoch), why)


class Nothing:
    def decide(self, snap, last=None):
        return none(snap, "never acts")


# --------------------------------------------------------------------------- today's planner
class _Layout:
    """What plan.py needs of guminode.model.Layout."""

    def __init__(self, model):
        self.b, self.n_layers, self.total = model.layer_bytes, model.n_layers, sum(model.layer_bytes)

    def slice_bytes(self, a, b):
        return sum(self.b[a:b])


def _views(snap):
    """NodeViews as Service.views() makes them.  Privacy is not in plan.py; the admission check keeps such
    Macs out before it is asked, so they are left out here."""
    out = []
    for v in snap.nodes:
        if v.route_level < snap.demand.min_route_level:
            continue
        have = None if v.have_ranges in (None, EVERYTHING) else {"ranges": [list(x) for x in v.have_ranges]}
        slots = 2                                       # two worker processes per Mac
        out.append(P.NodeView(v.id, v.id, v.budget_bytes, True, v.guard_stage, True, v.local, v.leave_rate_per_h.value,
                              slots, None, v.rtt_ms.value, v.connected and v.health == HEALTHY, have=have))
    return out


def _slices(plan, extras=False):
    out = [SliceState(s.node, s.a, s.b) for s in plan.slices]
    if extras:
        out += [SliceState(e.node, plan.slices[e.slice].a, plan.slices[e.slice].b, "spare") for e in plan.extras]
    return tuple(out)


def today_plan(snap):
    p = P.make_plan(_Layout(snap.model), _views(snap), redundancy="none")
    return _slices(p) if p.ok else None


def start_plan(macs, min_route):
    """The arrangement today's planner would have made at the start of a scenario."""
    from .world import MODEL
    v = [P.NodeView(m.id, m.id, m.budget.at(0), True, m.stage.at(0), True, m.local, m.leave_rate, 2, None, m.rtt.at(0),
                    m.online(0), have=None if m.have is None else {"ranges": [list(x) for x in m.have]})
         for m in macs if m.route_level >= min_route]
    return _slices(P.make_plan(_Layout(MODEL), v))


class Today:
    """service.py: re-plans at once when the chain cannot go on; otherwise only while no answer is being
    generated, only if plan.better() says so, and adds spares then.  It never looks at speed."""

    def __init__(self):
        self.world = None

    def attach(self, world):
        self.world = world

    def decide(self, snap, last=None):
        if snap.change is not None:
            return none(snap, "a change is in flight")
        by = {v.id: v for v in snap.nodes}
        cur = rules.primaries(snap.slices)
        if any(by[s.node].health not in (HEALTHY, GONE) for s in cur):
            return none(snap, "a Mac may come back")
        layout, views = _Layout(snap.model), _views(snap)
        lost = [s.node for s in cur if not by[s.node].connected or by[s.node].guard_stage >= 2]
        if sum(s.b - s.a for s in cur) != snap.model.n_layers:
            lost.append("a slice nobody holds")
        active = sum(self.world.running) if self.world else snap.demand.active
        if not lost and active >= 0.5:
            return none(snap, "answers are running")
        small = [s.node for s in cur if P.need_bytes(layout, s.a, s.b) > by[s.node].budget_bytes]
        if lost or small:
            new = P.make_plan(layout, views, redundancy="auto")
            if not new.ok or _slices(new) == tuple(cur):
                return none(snap, "no plan fits")
            return act(snap, "rebuild", _slices(new), "%s cannot go on" % (lost + small)[0])
        idx = {(s.a, s.b): i for i, s in enumerate(cur)}
        vs = {v.id: v for v in views}
        keep = P.Plan(True, [P.Assign(s.node, s.a, s.b, layout.slice_bytes(s.a, s.b)) for s in cur],
                      [P.Extra(s.node, idx[(s.a, s.b)], layout.slice_bytes(s.a, s.b)) for s in rules.spares(snap.slices)
                       if (s.a, s.b) in idx],
                      link_ms=P.link_ms([vs[s.node] for s in cur]) if all(s.node in vs for s in cur) else None)
        new = P.make_plan(layout, views, redundancy="auto", keep=keep)
        if not new.ok:
            return none(snap, "no plan fits")
        if new.cuts() != keep.cuts():
            if P.better(new, keep, next((v.id for v in snap.nodes if v.local), None)):
                return act(snap, "rebuild", _slices(new), "a better layout is possible while idle")
            return none(snap, "not better by plan.better()")
        have = {(s.node, s.a, s.b) for s in snap.slices}
        add = tuple(s for s in _slices(new, True)[len(cur):] if (s.node, s.a, s.b) not in have)
        if add:
            return act(snap, "warm_spare", tuple(snap.slices) + add, "room for a spare")
        return none(snap, "nothing better")


# --------------------------------------------------------------------------- greedy
class NaiveGreedy:
    """The best looking plan for the last measured numbers, taken at once: no price, no patience.
    Keeps the hard rules."""
    GUESS_MS, GUESS_RTT = 0.5, 10.0

    def decide(self, snap, last=None):
        if snap.change is not None:
            return none(snap, "a change is in flight")
        cur = rules.primaries(snap.slices)
        mine = {s.node: s.b - s.a for s in cur}
        m, n, d = snap.model, snap.model.n_layers, snap.demand
        per = max(rules.state_bytes(m, i, i + 1, d.active, d.context_tokens) for i in range(n)) + max(m.layer_bytes)
        macs = []
        for v in snap.nodes:
            if not v.connected or v.health != HEALTHY or v.route_level < d.min_route_level or v.guard_stage >= 2:
                continue
            cap = min(n, int(v.budget_bytes / per))
            if v.guard_stage > 0:
                cap = min(cap, mine.get(v.id, 0))
            slow = v.slowdown.value
            if slow is None or v.slowdown.age_s > 60:
                slow = 1.0 / max(0.2, 1.0 - (v.owner_gpu.value or 0.0))
            ms = (v.ms_per_layer.value if v.ms_per_layer.value is not None else self.GUESS_MS) * slow
            rtt = v.rtt_ms.value if v.rtt_ms.value is not None else self.GUESS_RTT
            macs.append((v.id, v.local, ms, cap, None if v.have_ranges == EVERYTHING else v.have_ranges, rtt / 1e3, False))
        best = plans(n, macs, max(1.0, d.active))
        if not best:
            return none(snap, "nothing fits")
        new = tuple(SliceState(*x) for x in best[0][1])
        if new == tuple(cur):
            return none(snap, "already the best")
        kind = "shift" if [s.node for s in new] == [s.node for s in cur] else "rebuild"
        out = act(snap, kind, new, "looks like %.0f tokens/s" % best[0][0])
        bad = rules.violations(snap, out)
        if bad and kind == "shift":                     # e.g. no room for both halves of a shift
            out = act(snap, "rebuild", new, out.reason)
            bad = rules.violations(snap, out)
        return none(snap, "best plan breaks: %s" % bad) if bad else out


# --------------------------------------------------------------------------- oracle
class Oracle:
    """Plans the whole scenario in advance by dynamic programming over a list of candidate arrangements,
    with true speeds, true departures and the true price of every change, then carries it out.

    An ESTIMATE of the upper bound: candidates are a list, time is a grid, and noise is not foreseen.
    Another policy may beat it by a percent or two; more than that means the Oracle needs work.
    reluctance: seconds of output a move must bring beyond its price.  run.simulate() plays several and
    keeps the best, since a plan of many small moves loses in practice what it wins on the grid."""
    RELUCTANCE = (0.0, 2.0, 6.0, 20.0)

    def __init__(self, reluctance=0.0):
        self.path, self.reluctance = [], reluctance

    def attach(self, w):
        from . import world as W
        self.w = w
        T, macs = w.sc.duration, w.macs
        self.dt = dt = 10.0 if T <= 2 * 3600 else 30.0
        grid = [i * dt for i in range(int(T / dt) + 1)]
        ctx = 23.0 if w.sc.bench else 900.0
        n, model = w.model.n_layers, w.model
        need = min(w.sc.min_route_level, 99)

        def layer_cap(m, t):
            c = w.sc.demand.at(t)
            per = model.layer_bytes[0] + max(rules.state_bytes(model, i, i + 1, c, ctx) for i in range(n))
            return min(n, int((m.budget.at(t) - 0.2e9) / per))

        def key(t):
            return tuple((m.online(t), round(m.slow.at(t), 2), m.stage.at(t), layer_cap(m, t), round(m.rtt.at(t), 1))
                         for m in macs.values()) + (w.sc.demand.at(t),)

        # ---- candidates: the best few for every situation that occurs
        cand, seen = {tuple((s.node, s.a, s.b) for s in rules.primaries(w.sc.start)): 1e9}, set()
        for t in grid:
            k = key(t)
            if k in seen:
                continue
            seen.add(k)
            ms = [(m.id, m.local, m.ms * m.slow.at(t), layer_cap(m, t), m.have, m.rtt.at(t) / 1e3, True) for m in macs.values()
                  if m.online(t) and m.route_level >= need and m.stage.at(t) == 0]
            for r, a in plans(n, ms, w.sc.demand.at(t), W.OVER)[:4]:
                cand[a] = cand.get(a, 0.0) + r
        for a in sorted(cand, key=lambda a: -cand[a])[:12]:         # the same cut with one Mac replaced:
            for i, (m, x, y) in enumerate(a):                       # the way over through a warm spare
                for o in macs.values():
                    if o.id not in {q[0] for q in a} and o.route_level >= need and not o.local and (
                            o.have is None or any(p <= x and y <= q for p, q in o.have)):
                        cand.setdefault(a[:i] + ((o.id, x, y),) + a[i + 1:], 0.0)
        two = {}
        for a in cand:                                              # cuts between those found (two Macs)
            if len(a) == 2:
                two.setdefault((a[0][0], a[1][0]), []).append(a[0][2])
        for (p, q), c in two.items():
            for b in range(min(c), max(c) + 1):
                if len(cand) < 140 and macs[p].have is None and macs[q].have is None:
                    cand.setdefault(((p, 0, b), (q, b, n)), 0.0)
        A = sorted(cand, key=lambda a: (-cand[a], a))[:110]
        K = range(len(A))
        # ---- what each earns, and what each change costs
        memo = {}

        def earn(a, t):
            c = w.sc.demand.at(t)
            s, z, doze = [], 0.0, []
            for m, x, y in a:
                v = macs[m]
                if not v.online(t) or y - x > layer_cap(v, t):
                    return 0.0
                k = v.slow.at(t)
                s.append(round((y - x) * v.ms * k / 1e3 + W.OVER, 5))
                doze.append(k < W.AWAKE)
                z += v.rtt.at(t) / 1e3
            q = (tuple(s), round(z, 4), c, tuple(doze))
            if q not in memo:
                memo[q] = rate(s, z, c, (*w.wake, doze))
            return memo[q]

        c = max(1, w.sc.demand.at(0))
        replay1 = c * W.prefill_steps(ctx)

        def pause(a, b):
            """(seconds without an answer, seconds of loading beforehand, Macs that take layers)"""
            if a == b:
                return 0.0, 0.0, ()
            A0 = {i: m for m, x, y in a for i in range(x, y)}
            adds = {}
            for m, x, y in b:
                for i in range(x, y):
                    if A0[i] != m:
                        adds.setdefault(m, []).append(i)
            load = max(sum(model.layer_bytes[i] for i in v) for v in adds.values()) / W.LOAD_BPS if adds else 0.0
            if [q[0] for q in a] == [q[0] for q in b]:
                by = sum(rules.state_bytes(model, i, i + 1, c, ctx) for v in adds.values() for i in v)
                hops = 2 if len(a) > 2 else 1
                return 0.1 + hops * by / W.LINK_BPS + 0.1 * load, load, tuple(adds)
            rep = 0.3 + sum(replay1 * (y - x) * macs[m].ms / 1e3 for m, x, y in b if (m, x, y) not in a)
            if [q[1:] for q in a] == [q[1:] for q in b]:
                return rep + 0.05 * load, load, tuple(adds)
            return 1.0 + load + rep, 0.0, tuple(adds)

        cost = [[pause(a, b) for b in A] for a in A]
        first = A.index(tuple((s.node, s.a, s.b) for s in rules.primaries(w.sc.start)))
        V = [0.0 if i == first else -1e18 for i in K]
        back = []
        for t in grid:
            e = [earn(a, t) for a in A]
            shut = {m.id for m in macs.values() if m.stage.at(t) > 0}
            best = max(K, key=lambda i: V[i])
            alive = [i for i in K if V[i] > V[best] - 3000 or i == best]
            N, B = [], []
            for j in K:
                v, arg = V[j], j
                if e[j] > 0:
                    for i in alive:
                        if i != j and V[i] > v:
                            p, _, adds = cost[i][j]
                            x = V[i] - (p + self.reluctance) * e[j]
                            if x > v and not (shut and any(m in shut for m in adds)):
                                v, arg = x, i
                N.append(v + e[j] * dt)
                B.append(arg)
            V = N
            back.append(B)
        j = max(K, key=lambda i: V[i])
        path = []
        for B in reversed(back):
            path.append(j)
            j = B[j]
        self.path, self.A, self.cost = [A[i] for i in reversed(path)], A, cost
        self.expected = max(V)

    def decide(self, snap, last=None):
        t, cur = snap.t, tuple((s.node, s.a, s.b) for s in rules.primaries(snap.slices))
        if snap.change is not None:
            return none(snap, "a change is in flight")
        k = min(len(self.path) - 1, int(t / self.dt))
        at, new = None, None
        for i in range(k, min(len(self.path), k + 1 + int(60 / self.dt))):
            if self.path[i] != cur:
                at, new = i * self.dt, self.path[i]
                break
        if new is None:
            return none(snap, "on the planned path")
        load = self.cost[self.A.index(cur)][self.A.index(new)][1] if cur in self.A else 0.0
        P_ = tuple(SliceState(*x) for x in new)
        broken = self.w.broken is not None
        held = {(s.node, s.a, s.b) for s in snap.slices}
        if [x[0] for x in new] == [x[0] for x in cur] and not broken:
            kind, out, when = "shift", P_, at - load - 2.5
        elif [x[1:] for x in new] == [x[1:] for x in cur] and not broken:
            if all(x in held for x in new):
                kind, out, when = "use_spare", P_, at - 2.5
            else:
                kind, when = "warm_spare", at - load - 7.5
                out = tuple(s for s in snap.slices if s.role == "primary") + tuple(
                    SliceState(*x, "spare") for x in new if x not in cur)
        else:
            kind, out, when = "rebuild", P_, at - 2.5
        if t < when:
            return none(snap, "not yet")
        d = act(snap, kind, out, "planned with knowledge of the future")
        bad = rules.violations(snap, d)
        if bad and kind != "rebuild" and bad == [rules.MEMORY]:
            d = act(snap, "rebuild", P_, d.reason)
            bad = rules.violations(snap, d)
        return none(snap, "blocked: %s" % bad) if bad else d
