"""The one decision maker.  Optimizer(config).decide(Snapshot) -> Decision.

Order of work: is a change allowed at all (rule 4) -> is the arrangement in force broken or
against a hard rule (then it is repaired, without asking for a gain) -> otherwise the best
candidate that clears its threshold, once the gain has held and the cooldown is over.

Hard rules are filters (`_allowed`); no score can buy one.  The only memory between calls is
timing: since when a gain has held, when the arrangement last changed, and what became of the last
proposal.  The caller reports that (types.Outcome).  A proposal nobody carried out is not a refusal: it
stands, the clocks go on, and the same one is given again (Decision.repeated).

Privacy: a Decision may be kept for days, so it says what was decided and what that is worth, not which
owner was busy, away or at their Mac.  A Mac is named with a cause only where that cause is the decision.

Search size, n Macs, L layers, k slices (one evaluation costs k steps):
  shifts    2 * max_shift * (k - 1)
  spares    spare_hosts * k, found in n * k
  rebuilds  2^rebuild_pool subsets + 6 growing chains, whatever n is
so the time grows with k and only linearly with n.  With 100 Macs the
subsets come from the `rebuild_pool` most promising ones (Macs in use, fastest, largest) and the
growing chains cover fleets so small-memoried that more Macs are needed; the best chain of all is
then no longer guaranteed, only the best of those tried.
"""
from collections import namedtuple
from itertools import combinations
from copy import copy
from dataclasses import replace
from statistics import median

from .config import Config
from .predict import Predictor, covers, holds
from .types import GONE, HEALTH, HEALTHY, PROBABLY_GONE, SUSPECT, Action, Decision, Scored, SliceState

MOVES = ("shift", "use_spare", "rebuild")
RANK = {"none": 0, "shift": 1, "drop_spare": 2, "warm_spare": 3, "use_spare": 4, "rebuild": 5, "download": 6}
Forced = namedtuple("Forced", "cause wait text")


def primaries(slices):
    return tuple(s for s in slices if s.role == "primary")


def spares(slices):
    return tuple(s for s in slices if s.role != "primary")


def complete(slices, n_layers):
    """The primaries cover every layer once, in chain order, with no empty slice."""
    at = 0
    for s in primaries(slices):
        if s.a != at or s.b <= s.a:
            return False
        at = s.b
    return at == n_layers and n_layers > 0


class Optimizer:
    def __init__(self, config=None):
        self.cfg = config or Config()
        self.last_t = None          # time of the previous decision
        self.seen = None            # arrangement at the previous decision
        self.changed_t = None       # last structural change, ours or anybody's
        self.since = {}             # what is being waited for (_class), or "!" + cause of a repair -> since when
        self.lapses = []            # (t, how long) of gains that vanished by themselves
        self.pictures = []          # (t, chain, {node: (slowdown, link time, owner's share, own step time)}), the last few
        self.moved_t = None         # our last move, until the next change is seen
        self.paid = []              # (t, how long) moves paid before the situation changed again
        self.basis = None           # ({node: ms per layer}, conversations, {node: link time}, Macs measured) our last action was decided on
        self.gave = set()           # Macs that lost layers in our last move
        self.usual = None           # conversations running, averaged over the time there were any
        self.proposal = None        # (arrangement before, epoch, after, is it a move), until its fate is known
        self.ordered = None         # (epoch, after) of the last one carried out: it may still fail
        self.refused = {}           # arrangement -> (times, not again before)

    # ============================================================================ decide
    def decide(self, snap, last=None):
        """last: types.Outcome of the previous proposal; None or "not_attempted" says nothing about it."""
        cfg, now = self.cfg, snap.t
        self._track(snap, last)
        idle = snap.demand.active < cfg.idle_active
        # Nobody there: plan for the usual number of conversations; whatever is done now interrupts no one.
        p = Predictor(cfg, snap, max(1.0, self.usual or 1.0) if idle else None)
        cur = snap.slices
        whole = complete(cur, p.n_layers)
        dead = tuple(sorted({s.node for s in primaries(cur) if not p.alive(s.node)}))
        serving = whole and not dead
        perf = p.perf(cur) if serving else None
        rate = perf.rate if serving else 0.0
        rejected = {}

        def stay(reason, alternatives=(), explain=False):
            none = Action("none", cur, base_epoch=snap.epoch)
            if explain:
                rejected.update(self._rejected_nodes(p))
            return Decision(now, none, reason, Scored(none, 0.0, rate, rate, 0.0, "leaves everything as it is"),
                            self._top(alternatives), rejected)

        if len(snap.models) != 1 or len({(s.model, s.chain) for s in cur}) > 1:
            return stay("Nothing to do: this version plans one chain of one model, and there are more.")
        if snap.change is not None:
            self.since.clear()
            rejected["change_in_flight"] = 1
            return stay("Nothing to do now: a change is already in progress.")
        mine = [p.nodes[s.node] for s in primaries(cur) if s.node in p.nodes]
        odd = sorted({n.id for n in mine if n.health not in HEALTH})
        if odd:
            self.since.clear()
            rejected["unknown_health"] = len(odd)
            return stay("Nothing to do now: the health of %s is reported in a word this version does not know, "
                        "so it is treated as unsafe." % self._names(odd))
        waiting = sorted({n.id for n in mine if n.health in (SUSPECT, PROBABLY_GONE) or n.id in snap.recovering})
        if waiting:
            self.since.clear()
            rejected["recovery"] = len(waiting)
            return stay("Nothing to do now: %s has stopped answering and recovery has not finished."
                        % self._names(waiting))

        forced = self._forced(p, cur, whole, dead)
        for f in ("start", "broken", "leaving", "route", "memory", "margin", "files", "refuses"):
            if forced is None or forced.cause != f:
                self.since.pop("!" + f, None)
        if forced is not None:
            d = self._repair(p, forced, rate, serving, rejected, stay)
            if d is not None:
                return d

        base = p.goal(cur, perf)
        scored = self._score_all(p, self._candidates(p), base, rate)
        passing = [s for s in scored if s.score > self._threshold(p, s, rate)]
        kinds = {self._class(p, s.action) for s in passing}
        if "move" in self.since and "move" not in kinds and self._hidden(snap, p.active):
            kinds.add("move")                   # nothing is done now, but the clock goes on
        self._keep_since(kinds)
        life = self._life()
        if life < cfg.horizon_s and any(s.action.kind in MOVES for s in passing):
            # moves were overtaken soon, again and again: count what one brings in that time, there and back
            scored = self._score_all(p, self._candidates(p), base, rate, life)
            passing = [s for s in scored if s.score > self._threshold(p, s, rate, life)]
        if not passing:
            if scored:
                b = scored[0]
                return stay("Nothing to change: the best alternative (%s) is worth %s of the output, less than it must be."
                            % (self._what(p, b.action), self._pct(b.score, rate)), scored)
            return stay("Nothing to change: no other arrangement is allowed.", explain=True)
        lasted = lambda s: now - self.since.get(self._class(p, s.action), now)     # noqa: E731
        held = [s for s in passing if lasted(s) >= self._hold(self._class(p, s.action))]
        if not held:
            b = passing[0]
            return stay("Waiting: it looks better to %s, but that has been true for only %d of %d s."
                        % (self._what(p, b.action), lasted(b), self._hold(self._class(p, b.action))), scored)
        resting = self._resting()
        if resting and self._news(p):
            fresh = [s for s in held if not self._undoes(cur, s.action.slices)]
            held, resting = fresh or held, not fresh
        if resting:
            return stay("Waiting: it looks better to %s, but the last change was only %d s ago."
                        % (self._what(p, held[0].action), now - self.changed_t), scored)
        # That something is better has been seen again and again; WHAT is best is judged on the medians
        # of the last few pictures, so that one wild measurement at this moment does not choose the cut.
        # And it must be worth it at this moment too: a disturbance that just ended still fills the medians.
        p0, base0, rate0, span = p, base, rate, min(life, cfg.horizon_s)
        pays = lambda s: (p0.goal(s.action.slices) - base0) * span > self._threshold(p0, s, rate0, life)     # noqa: E731
        p = Predictor(cfg, self._steady(snap), p.active)
        if "move" in self.since and any(p.cost[s.node] > p0.cost[s.node] * cfg.news_speed for s in primaries(cur)):
            self.since["move"] = now            # some Mac of the chain just came free: what was waited for is over, and
            return stay("Waiting: the speeds have just changed.", scored)       # the medians mix before and after
        base, rate = p.goal(cur), p.perf(cur).rate
        scored = self._score_all(p, self._candidates(p), base, rate, life)
        # A second opinion on the facts of our last move is in no hurry: like a fine correction, it waits until the
        # noise has averaged out.
        calm = cfg.fine_hold_s if self._same_facts(p) else 0.0
        held = [s for s in scored if s.score > self._threshold(p, s, rate, life)
                and pays(s) and not (self._resting() and self._undoes(cur, s.action.slices)) and self._class(p, s.action) in self.since
                and lasted(s) >= max(self._hold(self._class(p, s.action)), calm if s.action.kind in MOVES else 0.0)]
        if not held:
            return stay("Waiting: what looks better at this moment does not when the last %d s are taken together."
                        % (now - self.pictures[0][0]), scored)
        best = held[0]
        if best.action.kind in MOVES:           # as good as we can tell, and less to undo if we are wrong
            near = [s for s in held if s.action.kind in MOVES and s.score >= best.score - cfg.tie * rate * life]
            # every Mac more is one more that can leave and one more hop
            best = min(near, key=lambda s: (len(primaries(s.action.slices)), s.action.moved_layers, -s.score))
        return self._act(p, best, scored, rejected, self._why(p, best), move=True)

    # ============================================================================ time
    def _steady(self, snap):
        """The snapshot with its speeds, link times and owners' shares replaced by their medians over the last pictures of
        the same chain (a slowdown depends on what else the chain does)."""
        def mid(i, m, node):
            vals = [x[2][node][i] for x in self.pictures if node in x[2] and x[2][node][i] is not None]
            return replace(m, value=median(vals)) if vals and m.value is not None else m
        return replace(snap, nodes=tuple(
            replace(n, slowdown=mid(0, n.slowdown, n.id), rtt_ms=mid(1, n.rtt_ms, n.id), owner_gpu=mid(2, n.owner_gpu, n.id),
                    step_hot_ms=mid(3, n.step_hot_ms, n.id))
            for n in snap.nodes))

    def _track(self, snap, last=None):
        now = snap.t
        chain = primaries(snap.slices)
        self.pictures = [x for x in self.pictures if x[1] == chain and 0 < now - x[0] <= self.cfg.hold_s
                         ][-(self.cfg.pictures - 1):] if snap.change is None else []
        self.pictures.append((now, chain, {n.id: (n.slowdown.value, n.rtt_ms.value, n.owner_gpu.value, n.step_hot_ms.value) for n in snap.nodes}))
        if self.last_t is not None:
            if now < self.last_t:                       # the clock was set back: nothing is proven
                self.since.clear()
                self.lapses, self.paid, self.refused, self.moved_t = [], [], {}, None
                self.changed_t = now if self.changed_t is not None else None
            elif now - self.last_t > self.cfg.hold_gap_s:
                self.since.clear()
        if last is not None and last.result in ("refused", "failed"):
            for what in (self.proposal and self.proposal[1:3], self.ordered):
                if what and what[0] == last.base_epoch:
                    times = self.refused.get(what[1], (0,))[0] + 1
                    self.refused[what[1]] = (times, now + self.cfg.refused_wait_s * 2 ** (times - 1))
                    self.proposal = self.ordered = None
                    self.since.clear()
                    break
        if self.proposal is not None:
            before, epoch, after, move = self.proposal
            if last is not None and last.result == "applied" and last.base_epoch == epoch:
                self.proposal, self.ordered = None, (epoch, after)
                self.changed_t = now
                self.since.clear()
                self.basis = self.considered    # a spare too: every move was looked at then, and none was worth it
                if move:
                    self.moved_t = now
                if primaries(before) != primaries(after):
                    self.gave = {s.node for s in primaries(before) if sum(x.b - x.a for x in primaries(before) if x.node == s.node)
                                 > sum(x.b - x.a for x in primaries(after) if x.node == s.node)}
            elif snap.change is not None or snap.slices != before or snap.epoch != epoch:
                if move and snap.slices == after:
                    self.moved_t, self.basis = now, self.considered     # carried out, though nobody said so
                self.proposal = None            # the picture it was made for is gone
        if self.last_t is not None and (snap.change is not None or snap.slices != self.seen):
            self.refused = {}
            self.changed_t = now
            self.since = {k: v for k, v in self.since.items() if k.startswith("!")}
        if snap.demand.active >= self.cfg.idle_active:
            dt = 0.0 if self.last_t is None else max(0.0, min(self.cfg.hold_gap_s, now - self.last_t))
            old = snap.demand.active if self.usual is None else self.usual
            self.usual = old + (snap.demand.active - old) * dt / (dt + self.cfg.usual_tau_s)
        self.last_t, self.seen = now, snap.slices

    def _hidden(self, snap, active):
        """Is a gain that this picture does not show only hidden by some Mac's hiccup?  Quiet Macs are 20 to 30%
        slower for a few seconds now and then; starting afresh after each would put off the answer to a lasting
        change elsewhere.  So: is the gain there if every Mac is as fast as now or as it lately was, whichever is
        faster?  A Mac that was slow and no longer is ends the gain at once."""
        def best(now, usual):
            return replace(now, value=min(now.value, usual.value)) if now.value is not None else now
        calm = {n.id: n for n in self._steady(snap).nodes}
        p = Predictor(self.cfg, replace(snap, nodes=tuple(
            replace(n, slowdown=best(n.slowdown, calm[n.id].slowdown), step_hot_ms=best(n.step_hot_ms, calm[n.id].step_hot_ms))
            for n in snap.nodes)), active)
        rate = p.perf(snap.slices).rate
        return any(s.score > self._threshold(p, s, rate) and self._class(p, s.action) == "move"
                   for s in self._score_all(p, self._candidates(p), p.goal(snap.slices), rate))

    def _hold(self, kind):
        """How long a gain must have lasted.  Where gains come and go (GPU bursts), longer than those
        that went by themselves; a spare does not depend on speeds and is not affected."""
        c = self.cfg
        if kind == "fine":
            return c.fine_hold_s
        if kind != "move":
            return c.hold_s
        self.lapses = [x for x in self.lapses if self.last_t - x[0] <= c.lapse_memory_s]
        return min(max([c.hold_s] + [c.lapse_factor * d for _, d in self.lapses]), max(c.hold_s, c.hold_max_s))

    def _gain_began(self):
        return self.since.get("move")

    def _life(self):
        """Seconds a move is expected to pay.  Where moves were overtaken by the next change after so
        many seconds, that long, less the time until the end is noticed (when the move costs as much as
        it brought).  A gain that has outlasted the usual disturbance is taken for a lasting one."""
        c, now, began = self.cfg, self.last_t, self._gain_began()
        if self.moved_t is not None and began is not None and now - began >= c.hold_s:
            self.paid.append((now, max(0.0, began - self.moved_t)))
            self.moved_t = None
        self.paid = [x for x in self.paid if now - x[0] <= c.lapse_memory_s]
        if len(self.paid) < c.paid_min:
            return c.horizon_s
        usual = median([d for _, d in self.paid])
        if began is not None and now - began > c.lapse_factor * (usual + c.hold_max_s):
            return c.horizon_s
        return min(c.horizon_s, max(0.0, usual - c.hold_max_s))

    def _keep_since(self, kinds):
        for k in [k for k in self.since if not k.startswith("!") and k not in kinds]:
            if k == "move":
                self.lapses.append((self.last_t, self.last_t - self.since[k]))
            del self.since[k]
        for k in kinds:
            self.since.setdefault(k, self.last_t)

    def _act(self, p, best, scored, rejected, reason, move=False):
        """Propose.  What was proposed before and not carried out is preferred while it is about as good."""
        snap, repeated = p.snap, False
        if self.proposal is not None:
            old = next((s for s in scored if s.action.slices == self.proposal[2]), None)
            slack = self.cfg.min_gain * max(best.rate_before, best.rate_after) * self.cfg.horizon_s
            if old is not None and old.score >= best.score - slack and (
                    old is best or old.score > self._threshold(p, old, best.rate_before)):
                if old is not best:
                    best, reason = old, self._why(p, old)
                repeated = True
        self.proposal = (snap.slices, snap.epoch, best.action.slices, move and self._class(p, best.action) == "move")
        self.considered = (dict(p.cost), p.active, dict(p.rtt), self._known(p))
        return Decision(self.last_t, best.action, reason, best,
                        self._top([s for s in scored if s is not best]), rejected, repeated)

    def _top(self, scored):
        return tuple(scored[:self.cfg.alternatives])

    # ============================================================================ repairs
    def _forced(self, p, cur, whole, dead):
        c, snap = self.cfg, p.snap
        if not primaries(cur):
            return Forced("start", 0.0, "the model is not loaded anywhere")
        if not whole:
            return Forced("broken", 0.0, "the slices do not cover all %d layers" % p.n_layers)
        if dead:
            return Forced("broken", 0.0, "%s no longer serves its layers" % self._names(dead))
        going = sorted({s.node for s in primaries(cur) if p.nodes[s.node].guard_stage >= c.leaving_stage})
        if going:
            return Forced("leaving", 0.0, "%s is about to stop" % self._names(going))
        low = sorted({s.node for s in cur if s.node in p.nodes
                      and p.nodes[s.node].route_level < snap.demand.min_route_level})
        if low:
            return Forced("route", 0.0, "%s is not trusted enough for the present jobs" % self._names(low))
        over = sorted(n for n, b in p.in_use(cur).items() if n in p.nodes and b > p.nodes[n].budget_bytes)
        if over:                                # the guard is about to take it back: no time to wait
            return Forced("memory", 0.0, "%s holds more than its owner now offers" % self._names(over))
        over = sorted(n for n, b in p.held(cur).items() if n in p.nodes and b > p.nodes[n].budget_bytes)
        if over:
            return Forced("margin", c.hold_s, "%s has no working room left in what its owner offers" % self._names(over))
        bad = sorted({s.node for s in cur if s.node in p.nodes and p.nodes[s.node].have_ranges is not None
                      and not has_files(p.nodes[s.node], s.a, s.b)})
        if bad:
            return Forced("files", c.hold_s, "%s lacks files for its layers" % self._names(bad))
        # every token passes every Mac: one that takes nothing new stops all new answers
        bad = sorted({s.node for s in primaries(cur) if not p.nodes[s.node].take_work})
        if bad:
            return Forced("refuses", c.hold_s, "%s takes no new conversations" % self._names(bad))
        return None

    def _repair(self, p, f, rate, serving, rejected, stay):
        key, now = "!" + f.cause, self.last_t
        self.since.setdefault(key, now)
        self._keep_since(())
        waited = now - self.since[key]
        if f.cause == "refuses" and not self._without_refusers(p, self._candidates(p)):
            return None                         # not to be had: improve what there is
        if waited < f.wait:
            return stay("Waiting: %s; this is repaired here if it lasts %d s." % (f.text, f.wait))
        p1 = Predictor(self.cfg, p.snap, max(1.0, p.active))        # plan for at least one conversation
        base = p1.goal(p.snap.slices) if serving else 0.0
        now_rate = p1.perf(p.snap.slices).rate if serving else 0.0
        found = self._candidates(p1, repair=not serving, leaving=f.cause == "leaving")
        if f.cause == "refuses":
            found = self._without_refusers(p, found)
        scored = self._score_all(p1, found, base, now_rate)
        if not scored and self.refused:
            return stay("Waiting: %s; what could be done was ordered and not carried out." % f.text)
        if not scored:
            files = self._rebuilds(p1, files=False)
            if files:
                best = max(files, key=lambda x: (p1.goal(x), -len(x)))
                rejected.update(self._rejected_nodes(p))
                perf = p1.perf(best)
                s = Scored(Action("download", best, base_epoch=p.snap.epoch), 0.0, now_rate, perf.rate, 0.0, "")
                return self._act(p1, s, [s], rejected,
                                 "Files are missing: %s, and the Macs that have the memory lack the files; downloading "
                                 "them for %s would work." % (f.text, self._layout(best)))
            return stay("Nothing can be done: %s, and no allowed arrangement holds the whole model." % f.text, explain=True)
        best = scored[0]
        return self._act(p1, best, scored, rejected,
                         "%s because %s." % (self._cap(self._what(p1, best.action)), f.text))

    @staticmethod
    def _without_refusers(p, candidates):
        return [c for c in candidates if all(p.nodes[s.node].take_work for s in primaries(c[0].slices))]

    # ============================================================================ hard rules
    def _rejected_nodes(self, p):
        """How many Macs may not be given new layers, by the first rule each one breaks."""
        out = {}
        for n in p.nodes.values():
            why = self._barred(p, n)
            if why:
                out[why] = out.get(why, 0) + 1
        return dict(sorted(out.items()))

    def _barred(self, p, n):
        if not n.connected:
            return "not_connected"
        if n.health != HEALTHY or n.id in p.snap.recovering:
            return "health"
        if n.route_level < p.snap.demand.min_route_level:
            return "route_level"
        if n.guard_stage > 0:
            return "guard_stage"
        if p.share[n.id] < self.cfg.paced_below:
            return "paced"
        if not n.take_work:
            return "refuses"
        if n.budget_bytes <= 0:
            return "memory"
        if n.have_ranges is None:
            return "files_unknown"
        if not n.have_ranges:
            return "files"
        return None

    def _legal(self, p, action):
        """The last gate: is this a valid arrangement, and one that this kind of action can produce?"""
        old, new, kind = p.snap.slices, action.slices, action.kind
        P, Q = primaries(new), primaries(old)
        ranges, same = {(s.a, s.b) for s in P}, P == Q
        had, has = set(spares(old)), set(spares(new))
        if len(set(new)) != len(new) or any((s.a, s.b) not in ranges for s in has - had):
            return False
        if kind == "shift":
            ok = not same and [s.node for s in P] == [s.node for s in Q] and has <= had
        elif kind == "warm_spare":
            ok = same and bool(has - had)
        elif kind == "drop_spare":
            ok = same and has < had
        elif kind == "use_spare":
            held = {(s.node, s.a, s.b) for s in old}
            ok = not same and ranges == {(s.a, s.b) for s in Q} and all((s.node, s.a, s.b) in held for s in new)
        else:
            ok = kind == "rebuild" and not same
        return ok and self._allowed(p, new, kind, action.load_first)

    def _allowed(self, p, after, kind="", load_first=False):
        """Every hard rule, on the whole arrangement after a change."""
        if not complete(after, p.n_layers):
            return False
        before, count = {}, {}
        if kind == "shift":                     # the old layers serve until the new ones are loaded
            old = {s.node: s for s in primaries(p.snap.slices)}
            for s in primaries(after):
                o = old.get(s.node)
                if o is not None and (s.a < o.a or s.b > o.b) and p.need(min(s.a, o.a), max(s.b, o.b)) > p.nodes[s.node].budget_bytes:
                    return False
        for s in p.snap.slices:
            before.setdefault(s.node, set()).update(range(s.a, s.b))
        if load_first:                          # the same, for a whole chain
            for node, b in p.held(after).items():
                kept = {i for s in after if s.node == node for i in range(s.a, s.b)}
                old = sum(p.weight(i, i + 1) for i in before.get(node, set()) - kept)
                if node not in p.nodes or b + old * self.cfg.memory_margin > p.nodes[node].budget_bytes:
                    return False
        gains, total = set(), {}
        for s in after:
            n = p.nodes.get(s.node)
            if (n is None or not p.alive(s.node)
                    or not (has_files(n, s.a, s.b) or n.have_ranges is None and set(range(s.a, s.b)) <= before.get(s.node, set()))
                    or n.route_level < p.snap.demand.min_route_level):
                return False
            total[s.node] = total.get(s.node, 0) + p.need(s.a, s.b)
            count[s.node] = count.get(s.node, 0) + 1
            if s.node not in gains and not before.get(s.node, set()).issuperset(range(s.a, s.b)):
                gains.add(s.node)
        for node, b in total.items():
            n = p.nodes[node]
            if node in gains:
                if self._barred(p, n) or b * self.cfg.gain_headroom > n.budget_bytes:
                    return False
                if count[node] > self.cfg.max_slices_per_node:
                    return False
            elif b > n.budget_bytes:
                return False
        return True

    # ============================================================================ candidates
    def _candidates(self, p, repair=False, leaving=False):
        """[(action, pause seconds, seconds of loading on a Mac of the chain)], all legal.
        repair: the chain does not serve.  leaving: a Mac of it stops soon."""
        cur = p.snap.slices
        used = {s.node for s in primaries(cur)}
        out = list(self._use_spares(p))
        if leaving:                             # a spare now (loaded meanwhile), or a chain without that Mac
            going = {n.id for n in p.snap.nodes if n.guard_stage >= self.cfg.leaving_stage}
            out = [c for c in out if not any(s.node in going for s in primaries(c[0].slices))]
            if not out:
                out = self._warm(p, going)
        elif not repair:
            out += self._shifts(p) + self._warm(p) + self._drop(p)
        for after in self._rebuilds(p):
            if primaries(after) != primaries(cur):
                loads = self._new_load_s(p, cur, after)
                a = Action("rebuild", after, self._moved(cur, after), p.snap.epoch)
                first = replace(a, load_first=True)
                if not repair and not leaving and self._legal(p, first):
                    # the group waits for the switch only; loading slows the Macs that compute meanwhile
                    out.append((first, p.replay_s(), max([t for n, t in loads.items() if n in used], default=0.0)))
                else:
                    out.append((a, max(loads.values(), default=0.0) + p.replay_s(), 0.0))
        seen, keep = set(), []
        for c in out:
            if c[0].slices not in seen and not self._was_refused(c[0].slices) and self._legal(p, c[0]):
                seen.add(c[0].slices)
                keep.append(c)
        return keep

    def _was_refused(self, slices):
        return slices in self.refused and self.last_t < self.refused[slices][1]

    @staticmethod
    def _new_load_s(p, before, after):
        """Seconds each Mac needs to load what it does not hold yet."""
        had, out = {}, {}
        for s in before:
            had.setdefault(s.node, set()).update(range(s.a, s.b))
        for s in after:
            out[s.node] = out.get(s.node, 0.0) + sum(
                p.load_s(i, i + 1) for i in range(s.a, s.b) if i not in had.get(s.node, ()))
        return out

    @staticmethod
    def _moved(before, after):
        """Layers a Mac must load that it did not hold."""
        had = {}
        for s in before:
            had.setdefault(s.node, set()).update(range(s.a, s.b))
        return sum(len(set(range(s.a, s.b)) - had.get(s.node, set())) for s in after)

    def _shifts(self, p):
        """Move one cut by 1..max_shift layers.  Spares that then match no slice are given up."""
        cur, out = p.snap.slices, []
        chain, extra = primaries(cur), spares(cur)
        extra = tuple(e for e in extra if p.alive(e.node))
        for i in range(len(chain) - 1):
            x, y = chain[i], chain[i + 1]
            if x.node == y.node or any(p.nodes[s.node].health != HEALTHY for s in (x, y)):
                continue
            for k in range(1, self.cfg.max_shift + 1):
                for d in (k, -k):
                    cut = x.b + d
                    if not x.a < cut < y.b:
                        continue
                    nx, ny = replace(x, b=cut), replace(y, a=cut)
                    new = chain[:i] + (nx, ny) + chain[i + 2:]
                    lo, hi = min(cut, x.b), max(cut, x.b)
                    after = new + tuple(e for e in extra if any(covers(e, s) for s in new))
                    giver, receiver = (y.node, x.node) if d > 0 else (x.node, y.node)
                    out.append((Action("shift", after, self._moved(cur, after), p.snap.epoch, giver, receiver, lo, hi), p.handoff_s(lo, hi), p.load_s(lo, hi)))
        return out

    def _warm(self, p, only=None):
        cur = p.snap.slices
        chain = primaries(cur)
        extra = tuple(e for e in spares(cur) if p.alive(e.node))
        used = {s.node for s in chain}
        held, out = p.held(chain + extra), []
        for s in chain:
            if any(covers(e, s) for e in extra) or (only and s.node not in only):
                continue
            need = p.need(s.a, s.b)
            hosts = [n for n in p.nodes.values() if n.id != s.node and not self._barred(p, n)
                     and has_files(n, s.a, s.b) and held.get(n.id, 0) + need <= n.budget_bytes]
            hosts.sort(key=lambda n: (n.id in used, p.leave[n.id], p.cost[n.id], p.rtt[n.id], n.id))
            for n in hosts[:self.cfg.spare_hosts]:
                after = chain + extra + (replace(s, node=n.id, role="spare", state="ready"),)
                out.append((Action("warm_spare", after, self._moved(cur, after), p.snap.epoch), 0.0,
                            p.load_s(s.a, s.b) if n.id in used else 0.0))
        return out

    def _drop(self, p):
        cur, out = p.snap.slices, []
        extra = spares(cur)
        for e in extra:
            after = tuple(s for s in cur if s is not e and (s.role == "primary" or p.alive(s.node)))
            out.append((Action("drop_spare", after, 0, p.snap.epoch), 0.0, 0.0))
        if len(extra) > 1:
            out.append((Action("drop_spare", primaries(cur), 0, p.snap.epoch), 0.0, 0.0))
        return out

    def _use_spares(self, p):
        """The spare takes over a slice; the old Mac keeps its copy as the spare if it can."""
        cur, out = p.snap.slices, []
        chain, extra = primaries(cur), tuple(e for e in spares(cur) if p.alive(e.node))
        if not complete(cur, p.n_layers):
            return out
        dead = [i for i, s in enumerate(chain) if not p.alive(s.node)]
        fit = lambda e: (holds(e) and p.nodes[e.node].health == HEALTHY and p.nodes[e.node].guard_stage == 0      # noqa: E731
                         and p.share[e.node] >= self.cfg.paced_below and p.nodes[e.node].take_work)
        for i, s in enumerate(chain):
            if dead and i != dead[0]:
                continue
            for e in extra:
                if not covers(e, s) or not fit(e):
                    continue
                new, rest = list(chain), [x for x in extra if x is not e]
                new[i] = replace(e, role="primary")
                if not dead:
                    rest.append(replace(s, role="spare"))
                for j in dead[1:]:              # more than one Mac lost: all of them need a spare
                    f = next((x for x in rest if covers(x, chain[j]) and fit(x)), None)
                    if f is None:
                        break
                    rest.remove(f)
                    new[j] = replace(f, role="primary")
                out.append((Action("use_spare", tuple(new) + tuple(rest), 0, p.snap.epoch), p.replay_s(), 0.0))
                if not dead:
                    out.append((Action("use_spare", tuple(new) + tuple(rest[:-1]), 0, p.snap.epoch), p.replay_s(), 0.0))
        return out

    # ---------------------------------------------------------------------------- rebuilds
    def _rebuilds(self, p, files=True):
        """Chains over other sets of Macs, each with its cuts balanced for speed within memory."""
        if p.n_layers <= 0:
            return []
        ok = [n for n in p.nodes.values()
              if (self._barred(p, n) in ((None,) if files else (None, "files", "files_unknown")))]
        if not ok:
            return []
        reach, cur = {}, p.snap.slices
        key = (cur[0].model, cur[0].chain) if cur else ("", "")

        def chain(nodes):
            for n in nodes:
                if n.id not in reach:
                    reach[n.id] = self._reach(p, n, files)
            best = None
            for order in self._orders(nodes, files, p.n_layers):
                cuts = self._balance([reach[n.id] for n in order], [p.cost[n.id] for n in order], p.n_layers)
                if cuts:
                    c = tuple(SliceState(n.id, a, b, "primary", *key) for n, a, b in zip(order, cuts, cuts[1:]))
                    r = p.perf(c).rate
                    if best is None or r > best[0] * (1 + 1e-9):
                        best = (r, c)
            return best

        used = {s.node for s in p.snap.slices}
        views = [sorted(ok, key=lambda n: (n.id not in used, n.id)),
                 sorted(ok, key=lambda n: (p.cost[n.id] * p.n_layers + p.rtt[n.id], n.id)),
                 sorted(ok, key=lambda n: (-n.budget_bytes, n.id))]
        views[0] = [n for n in views[0] if n.id in used]
        pool, size = [n for n in ok if n.local], self.cfg.rebuild_pool
        for i in range(len(ok)):
            for v in views:
                if i < len(v) and v[i] not in pool and len(pool) < size:
                    pool.append(v[i])
        pool.sort(key=lambda n: n.id)
        found = []
        for k in range(1, len(pool) + 1):
            for nodes in combinations(pool, k):
                c = chain(nodes)
                if c:
                    found.append(c)
        if len(ok) > len(pool):                 # more Macs than the pool: chains grown one by one
            for v in views[1:]:
                v = sorted(v, key=lambda n: not n.local)
                room, first = 0, None
                for i, n in enumerate(v[:p.n_layers]):
                    room += n.budget_bytes
                    if room < p.need(0, p.n_layers) or i + 1 <= 1:
                        continue
                    c = chain(v[:i + 1])
                    if c:
                        found.append(c)
                        first = i if first is None else first
                    if first is not None and i >= first + 2:
                        break
        found.sort(key=lambda c: (-c[0], len(c[1]), [(s.node, s.a) for s in c[1]]))
        out = [c for _, c in found]
        better = [self._refine(p, c, reach) for c in out[:self.cfg.refine_top]]
        extra = spares(p.snap.slices)
        return [self._with_spares(p, c, extra) for c in better + out]

    def _with_spares(self, p, chain, extra):
        """Keep the warm spares that still back up a slice and still fit."""
        held = p.held(chain)
        keep = []
        for e in extra:
            need = p.need(e.a, e.b)
            n = p.nodes.get(e.node)
            if (n is not None and p.alive(e.node) and any(covers(e, s) for s in chain)
                    and not any(s.node == e.node for s in chain)
                    and held.get(e.node, 0) + need <= n.budget_bytes):
                keep.append(e)
                held[e.node] = held.get(e.node, 0) + need
        return chain + tuple(keep)

    @staticmethod
    def _orders(nodes, files, L):
        first = sorted(nodes, key=lambda n: (not n.local, -n.budget_bytes, n.id))
        orders = [first]
        if files and any(not has_files(n, 0, L) for n in nodes):     # the files decide the place
            start = lambda n: min(n.have_ranges)[0]                     # noqa: E731
            end = lambda n: max(b for _, b in n.have_ranges)            # noqa: E731
            for key in (lambda n: (start(n), end(n), n.id), lambda n: (end(n), start(n), n.id)):
                o = sorted(nodes, key=key)
                if o not in orders:
                    orders.append(o)
        return orders

    def _reach(self, p, n, files):
        """reach[a] = the furthest b such that this Mac can hold [a, b); a itself if none."""
        out, b, L = [], 0, p.n_layers
        for a in range(L):
            b = max(a, b)
            while b < L and p.need(a, b + 1) * self.cfg.gain_headroom <= n.budget_bytes:
                b += 1
            end = b
            if files:
                end = max(a, min(b, max([y for x, y in n.have_ranges if x <= a < y] or [a])))
            out.append(end)
        return out

    @staticmethod
    def _balance(reach, cost, L):
        """Cuts minimising the slowest slice (cost * layers), each Mac at least one layer.  Greedy:
        every Mac takes as much as memory, files and the time limit allow."""
        k = len(reach)
        if k > L:
            return None

        def fill(limit):
            cuts, a = [0], 0
            for i in range(k):
                most = L - (k - 1 - i)
                b = min(reach[i][a] if a < L else a, most)
                if limit is not None:
                    b = min(b, a + max(1, int(limit / cost[i] + 1e-9)) if cost[i] > 0 else b)
                if i + 1 < k:           # the next Mac must have files that start where this one ends
                    while b > a and reach[i + 1][b] <= b:
                        b -= 1
                if b <= a:
                    return None
                cuts.append(b)
                a = b
            return cuts if a == L else None

        best = fill(None)
        if best is None:
            return None
        lo, hi = 0.0, max(c * (b - a) for c, a, b in zip(cost, best, best[1:]))
        for _ in range(9):
            mid = (lo + hi) / 2
            cuts = fill(mid)
            if cuts:
                best, hi = cuts, mid
            else:
                lo = mid
        return best

    def _refine(self, p, chain, reach):
        """Hand layers from one Mac to another while the goal improves (the balanced cut is best only at
        full load).  The cuts between the two move along; in a long chain only neighbours trade."""
        k, best, value = len(chain), chain, p.goal(chain)
        far = k if k <= self.cfg.rebuild_pool else 2
        pairs = [(i, j) for i in range(k) for j in range(k) if i != j and abs(i - j) < far]
        for step in (4, 2, 1, 2, 1):
            for _ in range(8):
                new = None
                for i, j in pairs:
                    size = [s.b - s.a for s in best]
                    size[i] -= step
                    size[j] += step
                    if size[i] < 1:
                        continue
                    at, c = 0, []
                    for s, n in zip(best, size):
                        if at + n > reach[s.node][at]:
                            break
                        c.append(SliceState(s.node, at, at + n, "primary", s.model, s.chain))
                        at += n
                    if len(c) < k:
                        continue
                    v = p.goal(tuple(c))
                    if v > value + 1e-9:
                        new, value = tuple(c), v
                if new is None:
                    break
                best = new
        return best

    # ============================================================================ scores
    def _score_all(self, p, candidates, base, rate, life=None):
        out, before = [], None
        if life is not None and life < self.cfg.horizon_s and self.basis is not None:
            before = copy(p)                        # the conditions our last move was made for
            before.cost = {**p.cost, **self.basis[0]}
        for action, pause, loading in candidates:
            perf = p.perf(action.slices)
            lost = rate if rate > 0 else perf.rate          # repairing: every second is one of silence
            if rate > 0:                            # a long stall in the middle of an answer is worse than its length
                pause *= max(1.0, pause / self.cfg.pause_ok_s)
            price = lost * (pause + loading * self.cfg.load_interference)
            if p.snap.demand.active < self.cfg.idle_active:
                price = 0.0                             # nobody waits
            span = self.cfg.horizon_s
            if life is not None and life < span and action.kind in MOVES:
                span, price = life, 2 * price
                if before is not None:              # they come back, and it takes a while until we have acted on it
                    price += self.cfg.hold_s * max(0.0, before.perf(p.snap.slices).rate - before.perf(action.slices).rate)
            score = (p.goal(action.slices, perf) - base) * span - price
            out.append(Scored(action, round(score, 6), rate, perf.rate, price, self._what(p, action)))
        out.sort(key=lambda s: (-s.score, RANK[s.action.kind], s.action.moved_layers,
                                [(x.node, x.a, x.b, x.role) for x in s.action.slices]))
        return out

    def _class(self, p, action):
        """What has to hold for how long: "move" for all that change who computes (they compete, so they
        share one clock), a kind of spare action, or "fine" for a correction so small that
        measuring noise alone may ask for it (same Macs, every cut within `fine_layers`)."""
        if action.kind in ("shift", "rebuild"):
            P, Q = primaries(action.slices), primaries(p.snap.slices)
            if ([s.node for s in P] == [s.node for s in Q]
                    and max(abs(x.b - y.b) for x, y in zip(P, Q)) <= self.cfg.fine_layers):
                return "fine"
        return "move" if action.kind in MOVES else action.kind

    @staticmethod
    def _known(p):
        """The Macs whose speed is measured: once it is, the guess it replaces was no fact."""
        return {n for n in p.nodes if p.nodes[n].ms_per_layer.value is not None}

    def _same_facts(self, p):
        """Is all this still what our last move was decided on?  Then a further one is a second opinion."""
        if self.basis is None:
            return False
        cost, active, rtt, known = self.basis
        near = lambda x, y, by: max(x, y) <= min(x, y) * by         # noqa: E731
        return (cost.keys() == p.cost.keys() and known >= self._known(p) and near(max(1.0, active), max(1.0, p.active), self.cfg.news_demand)
                and all(near(cost[n], p.cost[n], self.cfg.news_speed) for n in cost)
                and all(near(max(self.cfg.default_rtt_ms, rtt[n]), max(self.cfg.default_rtt_ms, p.rtt[n]), self.cfg.news_speed) for n in rtt))

    def _resting(self):
        return self.changed_t is not None and self.last_t - self.changed_t < self.cfg.cooldown_s

    def _news(self, p):
        """Has a speed, a link or the demand changed since our last move?  The cooldown is there to see what a move
        did before the next one.  It says nothing about a change that came after it: that has its own hold.  Except
        where the next move would undo the last (_undoes): what comes and goes is waited out."""
        return self.basis is not None and not self._same_facts(p)

    def _undoes(self, cur, after):
        """Gives layers back to a Mac that our last move took some from."""
        size = lambda sl, n: sum(s.b - s.a for s in primaries(sl) if s.node == n)      # noqa: E731
        return any(size(after, n) > size(cur, n) for n in self.gave)

    def _threshold(self, p, s, rate, life=None):
        """Tokens the action must gain over the horizon.  Letting go of a spare that backs up
        nothing needs no gain."""
        c = self.cfg
        if s.action.kind == "drop_spare":
            chain = primaries(p.snap.slices)
            gone = [e for e in spares(p.snap.slices) if e not in s.action.slices]
            if not any(p.alive(e.node) and any(covers(e, x) for x in chain) for e in gone):
                return 0.0
        frac = c.min_gain_spare if s.action.kind in ("warm_spare", "drop_spare") else (
            c.min_gain * (c.second_look if self._same_facts(p) else 1.0))
        return frac * rate * (life if life is not None and s.action.kind in MOVES else c.horizon_s)

    # ============================================================================ words
    @staticmethod
    def _names(ids):
        return " and ".join(ids)

    @staticmethod
    def _cap(text):
        return text[:1].upper() + text[1:]

    def _pct(self, score, rate):
        return "%.1f%%" % (100.0 * score / (rate * self.cfg.horizon_s)) if rate > 0 else "nothing"

    @staticmethod
    def _layout(slices):
        return ", ".join("%s %d-%d" % (s.node, s.a, s.b) for s in primaries(slices))

    def _what(self, p, action):
        cur, after = p.snap.slices, action.slices
        if action.kind == "shift":
            for x, y, nx in zip(primaries(cur), primaries(cur)[1:], primaries(after)):
                if x.b != nx.b:
                    k = abs(nx.b - x.b)
                    a, b = (y.node, x.node) if nx.b > x.b else (x.node, y.node)
                    return "move %d layer%s from %s to %s" % (k, "" if k == 1 else "s", a, b)
        if action.kind == "warm_spare":
            e = after[-1]
            return "keep a spare of layers %d-%d on %s" % (e.a, e.b, e.node)
        if action.kind == "drop_spare":
            gone = sorted({e.node for e in spares(cur) if e not in after})
            return "drop the spare on %s" % self._names(gone)
        if action.kind == "use_spare":
            new = [y.node for x, y in zip(primaries(cur), primaries(after)) if x.node != y.node]
            return "let the spare on %s take over" % self._names(new)
        if action.kind == "rebuild":
            return "rebuild the chain as %s" % self._layout(after)
        return "do nothing"

    def _why(self, p, s):
        what = self._cap(self._what(p, s.action))
        if s.action.kind == "warm_spare":
            return "%s: a Mac that leaves would then cost about %d s instead of %d s." % (
                what, self.cfg.pause_with_spare_s, self.cfg.pause_no_spare_s)
        if s.action.kind == "drop_spare":
            return "%s: it no longer earns the memory it holds." % what
        return "%s: the group should go from %.0f to %.0f tokens/s." % (what, s.rate_before, s.rate_after)


def has_files(n, a, b):
    """Known to be on its disk."""
    return n.have_ranges is not None and any(x <= a and b <= y for x, y in n.have_ranges)
