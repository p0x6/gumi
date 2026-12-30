"""Is a Mac slow, unreachable or gone?  Staged, from evidence, instead of one fixed time-out.

    HEALTHY -> SUSPECT -> PROBABLY_GONE -> GONE        (and back to HEALTHY when it is heard again)

One Peer per worker process, keyed (device id, slot).  This module only judges; it opens no
connection and starts no thread.  Every method takes the time from the injected clock, so the
tests can run it on simulated time.  What is done at each stage is in chain.py and service.py;
the numbers and where they come from are in ../HEALTH.md.
"""
import collections
import os
import random
import threading
import time
import zlib

HEALTHY, SUSPECT, PROBABLY_GONE, GONE = range(4)
NAMES = ("healthy", "suspect", "probably gone", "gone")

DEFAULTS = dict(
    heartbeat_s=0.25,           # a ping on every standing link this often
    suspect_min_s=0.8,          # silence before SUSPECT: adapted to the link between these two
    suspect_max_s=2.5,
    probable_min_s=3.0,         # PROBABLY_GONE at 2.5 x the link's suspect limit, between these two
    probable_max_s=6.0,
    grace_s=15.0,               # plain silence this long is GONE; until then its place is kept
    unreachable_gone_s=8.0,     # ... this long is enough when another Mac cannot reach it either
    dial_timeout_s=1.0,         # one attempt to reconnect
    backoff_min_s=0.1,          # pause between attempts, doubling, with jitter
    backoff_max_s=0.5,
    risky_factor=0.6,           # PROBABLY_GONE and GONE x this when the Mac's guard reports a risk of leaving
    wired_factor=1.25,          # limits x this when it is reached over a cable
    probe_s=0.0,                # engine check of an idle worker this often (0 = OFF: never tried on real MLX)
    probe_observe=0.0,          # 1 = run the checks (every probe_s, or 15 s) but only log what they would have done
    probe_timeout_s=15.0,       # an engine call running or unanswered this long is stuck ...
    probe_token_s=0.05,         # ... plus this per position in the call (a long prompt is one call)
    probe_strikes=3,            # so many bad checks in a row, at least probe_timeout_s apart, before anything is done
    rejoin_wait_s=5.0,          # after a crash, how long to wait for it to come back before an error
)
MAY_BE_0 = ("probe_s", "probe_observe", "rejoin_wait_s")
ORDER = (("heartbeat_s", "suspect_min_s"), ("suspect_min_s", "suspect_max_s"),
         ("probable_min_s", "probable_max_s"), ("backoff_min_s", "backoff_max_s"))
PAUSE = 0.25                    # of a time in which WE were not running, this much counts as silence (see tick)
WINDOW, WARM = 64, 8            # heartbeats remembered; fewer than WARM: the link is not known yet


class Config:
    """Defaults, then "health": {...} in settings.json, then SWARM_HEALTH_<NAME> in the environment.
    A value that makes no sense (not a number, zero or less, a lower bound above its upper bound) is
    not used; .ignored says which, for the person who wrote it."""

    def __init__(self, settings=None, env=None, **kw):
        env = os.environ if env is None else env
        self.ignored = []
        for k, v in DEFAULTS.items():
            for x in ((settings or {}).get(k), env.get("SWARM_HEALTH_" + k.upper()), kw.get(k)):
                if x is None:
                    continue
                try:
                    f = float(x)
                    good = 0 < f < 1e9 or (f == 0 and k in MAY_BE_0)
                except (TypeError, ValueError):
                    good = False
                if good:
                    v = f
                else:
                    self.ignored.append("%s = %s" % (k, x))
            setattr(self, k, v)
        for lo, hi in ORDER:
            if getattr(self, lo) > getattr(self, hi):
                self.ignored.append("%s = %g with %s = %g" % (lo, getattr(self, lo), hi, getattr(self, hi)))
                for k in {k for pair in ORDER for k in pair}:        # they depend on each other: all of them back
                    setattr(self, k, DEFAULTS[k])
                break

    def probe_every(self):
        """Seconds between engine checks; 0 = there are none."""
        return self.probe_s or (15.0 if self.probe_observe else 0.0)


def ids_sum(iids):
    """A cheap tag of a conversation's state: the state is a function of the input ids applied."""
    return zlib.crc32(",".join(map(str, iids)).encode())


class Detector:
    """How long may this link be silent?  From the gaps between its last heartbeats: the mean, the
    spread and the worst one seen (Wi-Fi gaps have a long tail that the spread alone misses)."""

    def __init__(self, cfg):
        self.cfg, self.gaps, self.last = cfg, collections.deque(maxlen=WINDOW), None

    def beat(self, now):
        if self.last is not None:
            self.gaps.append(min(now - self.last, self.cfg.suspect_max_s))
        self.last = now

    def spread(self):
        n = len(self.gaps)
        if not n:
            return 0.0, 0.0
        m = sum(self.gaps) / n
        return m, (sum((g - m) ** 2 for g in self.gaps) / n) ** 0.5

    def limit(self):
        c = self.cfg
        if len(self.gaps) < WARM:
            return (c.suspect_min_s + c.suspect_max_s) / 2
        m, sd = self.spread()
        return min(c.suspect_max_s, max(c.suspect_min_s, m + 8 * sd + 2 * (max(self.gaps) - m)))


class Peer:
    def __init__(self, key, cfg, now):
        self.key, self.cfg = key, cfg
        self.det = Detector(cfg)
        self.boot = None                # id of the worker process we know
        self.last_heard = now
        self.state, self.since, self.why = HEALTHY, now, None
        self.left = None                # "goodbye" or "revoked": it is not coming back by itself
        self.refused = None             # its port refuses: no process there
        self.closed_at = None           # its end closed the standing link
        self.stuck = None               # connected, but its engine does not answer
        self.announced = -1e18          # until when "about to leave" counts
        self.unreachable = False        # another Mac could not reach it either
        self.risky = self.wired = False
        self.stalls = {}                # conversation -> state of its own connection to this worker
        self.probe_at = None            # engine check sent, not answered
        self.probe_last = now
        self.probe_soon = False         # it was in the middle of a call: look again soon
        self.strikes, self.strike_at = 0, None      # bad engine checks in a row; when the last one was counted
        self.checks = dict(n=0, last_ms=None, max_ms=None, bad=0, would_restart=0)

    def limits(self):
        """Silence before SUSPECT, PROBABLY_GONE, GONE.  A risk of leaving shortens the two later
        ones only: how late a heartbeat can be is a property of the link, not of the Mac's plans."""
        c = self.cfg
        f = c.risky_factor if self.risky else c.wired_factor if self.wired else 1.0
        s = self.det.limit() * max(1.0, f)
        g = max(s, c.grace_s * f)
        return s, min(g, max(s, min(c.probable_max_s, max(c.probable_min_s, 2.5 * self.det.limit())) * f)), g

    def grade(self, quiet):
        s, p, g = self.limits()
        return GONE if quiet >= g else PROBABLY_GONE if quiet >= p else SUSPECT if quiet >= s else HEALTHY

    def judge(self, now):
        """-> (state, code word for the reason)"""
        c = self.cfg
        if self.left:
            return GONE, self.left
        if self.refused:
            return GONE, "refused"
        if self.stuck:
            return GONE, "stuck"
        quiet = now - self.last_heard
        st, why = self.grade(quiet), "silent"
        if st >= SUSPECT and now < self.announced:
            return GONE, "announced"            # it said it was about to go, and then it went quiet
        if self.unreachable and quiet >= min(c.unreachable_gone_s, self.limits()[2]):
            st = GONE
        if self.closed_at is not None:          # as patient as with silence: a Mac whose Wi-Fi goes off may well
            st, why = max(st, SUSPECT), "closed"        # close its connections first, and come back like any other
        return st, why if st else None


class Monitor:
    """All peers.  Thread-safe.  tick() is called often by one thread and returns what changed."""

    def __init__(self, cfg=None, clock=time.monotonic, wall=time.time, on_blip=None, rng=None):
        self.cfg, self.clock, self.wall = cfg or Config(), clock, wall
        self.on_blip = on_blip or (lambda rec: None)
        self.on_check = lambda rec: None        # every engine check: how long it took, what it leads to
        self.said = collections.deque()         # ... those not told yet: on_check is called without the lock
        self.rng = rng or random.Random()
        self.lock = threading.RLock()
        self.peers = {}
        self.blips = {}                 # device -> the incident being recorded (one per Mac, not per process)
        self.written = set()            # devices that are gone and whose incident has been recorded
        self.ticked = None

    # ---- evidence
    def attached(self, key, boot=None):
        """A worker process introduced itself on a standing link.  -> True if it is another process
        than before (a crash or a restart): it holds nothing and is a fresh joiner."""
        with self.lock:
            now = self.clock()                  # (only this makes a Peer: asking about one does not)
            p = self.peers.get(key)
            if p is None:
                p = self.peers[key] = Peer(key, self.cfg, now)
            new = p.boot is not None and boot is not None and boot != p.boot
            if not new and (p.stuck or p.left) and p.boot is not None:
                return False                    # the same process that hangs, or that is leaving
            if new:
                if key[0] not in self.blips and not p.left:
                    self._open(p, now)
                if key[0] in self.blips:
                    b = self.blips[key[0]]
                    b.update(deepest=GONE, cause=b["cause"] if b["cause"] in ("stuck", "refused") else "restarted")
                p.det = Detector(self.cfg)
            p.boot = boot or p.boot
            p.left, p.refused, p.closed_at, p.stuck, p.unreachable = None, None, None, None, False
            p.announced, p.last_heard, p.probe_at, p.strikes, p.strike_at = -1e18, now, None, 0, None
            p.probe_last, p.probe_soon = now, False
            return new

    def heard(self, key, beat=False):
        """Valid traffic, on any connection to this worker: also when its standing link has closed, an
        answer that keeps coming says that the Mac is there.  Not from a worker already judged gone:
        that is a late message, and only a new connection (attached) brings it back."""
        with self.lock:
            p = self.peers.get(key)
            if p is None or p.state == GONE:
                return                          # (unknown: it never got past the greeting; nobody waits for it)
            p.last_heard = self.clock()
            p.unreachable = False
            if beat:
                p.det.beat(p.last_heard)

    def _set(self, key, **kw):
        with self.lock:
            p = self.peers.get(key)
            if p is not None:
                for k, v in kw.items():
                    setattr(p, k, v)

    def goodbye(self, key):
        self._set(key, left="goodbye")

    def revoked(self, key):
        """The owner removed this Mac: gone at once, and not an incident."""
        with self.lock:
            self._set(key, left="revoked")
            self.blips.pop(key[0], None)

    def announce(self, key, seconds=60.0):
        self._set(key, announced=self.clock() + seconds)

    def closed(self, key):
        with self.lock:
            p = self.peers.get(key)
            if p is not None and p.closed_at is None:
                p.closed_at = self.clock()

    def refused(self, key):
        """Its port refused US, although it accepted before: the Mac is up, the process is not."""
        self._set(key, refused=True)

    def unreachable(self, key, yes=True):
        """Neither we nor any other Mac asked can reach it (Service._ask_others)."""
        self._set(key, unreachable=bool(yes))

    def hint(self, key, risky=None, wired=None):
        with self.lock:
            p = self.peers.get(key)
            if p is None:
                return
            p.risky = p.risky if risky is None else bool(risky)
            p.wired = p.wired if wired is None else bool(wired)

    # ---- the engine check: "connected but stuck".  OFF unless probe_s or probe_observe is set: it has
    # never run on real MLX, where a first call after loading or a call on a Mac that swaps can be
    # slow without anything being wrong.  One bad check is only a strike.
    def probe_due(self, key, busy):
        """None, "full" (run one tiny step on a scratch conversation) or, while answers are being
        generated, "ask" (only say how long the current engine call has been running)."""
        c, every = self.cfg, self.cfg.probe_every()
        with self.lock:
            p, now = self.peers.get(key), self.clock()
            if p is None or not every or p.state != HEALTHY or p.probe_at is not None:
                return None
            often = c.probe_timeout_s / 3 if busy or p.probe_soon else every
            if now - p.probe_last < min(often, every):
                return None
            p.probe_at = p.probe_last = now
            return "ask" if busy else "full"

    def probe_skip(self, key):
        """It is loading or unloading: that has its own time-out."""
        self._set(key, probe_at=None, probe_last=self.clock(), strikes=0, strike_at=None)

    def probe_reply(self, key, ok=True, busy_s=None, busy_n=0, took_s=None, why=None):
        """busy_s: the engine call that is running has run for so long; took_s: the check's own step."""
        with self.lock:
            p, c, now = self.peers.get(key), self.cfg, self.clock()
            if p is None:
                return
            trip = now - p.probe_at if p.probe_at is not None else None
            p.probe_at, p.probe_soon = None, busy_s is not None
            if busy_s is None:
                bad = None if ok else "the check failed (%s)" % (why or "error")
            else:
                bad = "one engine call has been running for %.1f s" % busy_s \
                    if busy_s > c.probe_timeout_s + c.probe_token_s * (busy_n or 0) else None
            self._checked(p, now, bad, took_s if took_s is not None else trip if busy_s is None else None, busy_s)
        self._tell()

    def _checked(self, p, now, bad, took_s=None, busy_s=None):
        """One engine check is finished.  Bad ones count at most once per probe_timeout_s; only
        probe_strikes of them with no good one in between mean stuck, and then only if we may act."""
        c, n, does = self.cfg, p.checks, None
        n["n"] += 1
        if took_s is not None:
            n["last_ms"] = round(took_s * 1e3, 1)
            n["max_ms"] = max(n["max_ms"] or 0.0, n["last_ms"])
        if bad is None:
            p.strikes, p.strike_at = 0, None
        else:
            n["bad"] += 1
            if p.strike_at is None or now - p.strike_at >= c.probe_timeout_s:
                p.strikes, p.strike_at = p.strikes + 1, now
            if p.strikes < c.probe_strikes:
                does = "nothing yet (%d of %d)" % (p.strikes, c.probe_strikes)
            elif c.probe_observe:
                does = "would have restarted this worker (observing only)"
                n["would_restart"] += 1
                p.strikes, p.strike_at = 0, None
            else:
                does, p.stuck = "restart this worker", True
        self.said.append(dict(device=p.key[0], slot=p.key[1], took_ms=n["last_ms"] if took_s is not None else None,
                           running_s=busy_s, bad=bad, action=does))

    def _tell(self):
        while self.said:
            try:
                self.on_check(self.said.popleft())
            except IndexError:
                return

    # ---- what the callers ask
    def state(self, key):
        with self.lock:
            p = self.peers.get(key)
            return p.state if p is not None else HEALTHY

    def grade(self, key, quiet):
        with self.lock:
            p = self.peers.get(key)
            return (p if p is not None else Peer(key, self.cfg, self.clock())).grade(quiet)

    def why(self, key):
        with self.lock:
            p = self.peers.get(key)
            return p.why if p is not None else None

    def unsettled(self, key, seconds=5.0):
        """Not healthy, or only just healthy again: a failure now says nothing about one path."""
        with self.lock:
            p = self.peers.get(key)
            return p is not None and (p.state != HEALTHY or self.clock() - p.since < seconds)

    def quiet(self, key):
        """Not suspected yet, perhaps, but several heartbeats are missing."""
        with self.lock:
            p = self.peers.get(key)
            return p is not None and (p.state != HEALTHY or self.clock() - p.last_heard > 3 * self.cfg.heartbeat_s)

    def incident(self, device):
        """When the incident of this Mac began (None: there is none)."""
        with self.lock:
            return self.blips.get(device, {}).get("t0")

    def undecided(self, keys=None):
        """Peers that may still come back by themselves."""
        with self.lock:
            return [k for k, p in self.peers.items()
                    if p.state in (SUSPECT, PROBABLY_GONE) and (keys is None or k in keys)]

    def backoff(self, n):
        c = self.cfg
        return min(c.backoff_max_s, c.backoff_min_s * 2 ** min(n, 16)) * (0.5 + self.rng.random() / 2)

    # ---- a conversation's own connection to the peer, and the record of the incident
    def stall(self, key, who, state):
        with self.lock:
            p = self.peers.get(key)
            if p is not None:
                p.stalls[who] = state

    def gave_up(self, key, why=None):
        """A conversation's own connection to it did not come back in time, whatever the standing
        link says: that is part of the record too."""
        with self.lock:
            p = self.peers.get(key)
            if p is None or p.left or (key[0] in self.written and p.state == GONE):
                return
            if key[0] not in self.blips:
                self._open(p, self.clock())
            b = self.blips[key[0]]
            b["deepest"], b["cause"] = GONE, b["cause"] or why or "connection"
            if p.state != GONE and b["outcome"] is None:
                b["outcome"] = "replanned"                  # (there was no copy: a new layout is the only way on)

    def unstall(self, key, who, replayed=0):
        with self.lock:
            p = self.peers.get(key)
            if p is not None and p.stalls.pop(who, None) is not None and key[0] in self.blips:
                self.blips[key[0]]["replayed"] += max(0, int(replayed))

    def outcome(self, key, what, going_on=False):
        """What had to be done about it: "failed_over" or "replanned" (the stronger one stays).
        going_on: the record stays open until this is called again without it."""
        with self.lock:
            b = self.blips.get(key[0])
            if b is not None:
                b["going_on"] = going_on
                if b["outcome"] != "replanned":
                    b["outcome"] = what

    def replayed(self, key, n):
        with self.lock:
            b = self.blips.get(key[0])
            if b is not None:
                b["replayed"] += int(n)

    def answered_by(self):
        """Peers whose going away a new layout would be the answer to."""
        with self.lock:
            return [k for k in self.peers if self.blips.get(k[0], {}).get("deepest") == GONE]

    def _open(self, p, now):
        quiet = max(0.0, now - p.last_heard)
        self.blips[p.key[0]] = dict(t0=now - quiet, start=round(self.wall() - quiet, 3), deepest=SUSPECT, outcome=None,
                                    replayed=0, cause=None, end=None, going_on=False)

    def _close(self, device, gone, now):
        b = self.blips.pop(device)
        if gone:
            self.written.add(device)
        end = b["end"] if b["end"] is not None else now
        self.on_blip(dict(device=device, start=b["start"], duration_s=round(end - b["t0"], 3),
                          deepest=NAMES[b["deepest"]].replace(" ", "_"), cause=b["cause"],
                          outcome=b["outcome"] or ("gone" if b["deepest"] == GONE else "resumed"),
                          tokens_replayed=b["replayed"]))

    def tick(self):
        """Judge everybody again.  -> [(key, old state, new state, why)]"""
        out = []
        with self.lock:
            now = self.clock()
            away = now - self.ticked if self.ticked is not None else 0.0
            self.ticked = now
            if away > 1.0:                      # WE were not running (asleep, starved): that is not their silence,
                skip = away - PAUSE             # but for a moment of it, so that being held up again and again
                for p in self.peers.values():   # does not hide a Mac that is gone
                    p.last_heard = min(now, p.last_heard + skip)    # (heard since we woke: not in the future)
                    p.det.last = None
                    p.probe_at = p.probe_at and min(now, p.probe_at + skip)
            for p in self.peers.values():
                if p.probe_at is not None and now - p.probe_at > self.cfg.probe_timeout_s and p.state == HEALTHY:
                    p.probe_at, p.probe_last, p.probe_soon = None, now, True        # it answers pings but not this
                    self._checked(p, now, "no answer to the check for %.0f s" % self.cfg.probe_timeout_s)
                st, why = p.judge(now)
                if st != p.state:
                    out.append((p.key, p.state, st, why))
                    p.state, p.since, p.why = st, now, why
            for device in {k[0] for k in self.peers}:
                self._record([p for k, p in self.peers.items() if k[0] == device], device, now)
        self._tell()
        return out

    def _record(self, ps, device, now):
        """Keep the one record of a Mac's incident: opened when any of its workers is not healthy,
        written when all are again, or when it is gone and what was done about it is finished."""
        p = max(ps, key=lambda p: (self.shown(p), -p.key[1]))        # the worst one speaks for the Mac
        shown, b = self.shown(p), self.blips.get(device)
        if p.state != GONE:
            self.written.discard(device)
        if b is None:
            if shown == HEALTHY or device in self.written or any(x.left for x in ps):
                return
            self._open(p, now)
            b = self.blips[device]
        if shown > HEALTHY:
            b["deepest"], b["end"] = max(b["deepest"], shown), None
            if b["cause"] is None or p.state == GONE and p.why:
                b["cause"] = p.why or "stalled"
            if p.state == GONE and not p.stalls and not b["going_on"] and (b["outcome"] == "replanned" or now - p.since > 10.0):
                self._close(device, True, now)
        elif b["end"] is None:
            b["end"] = now
        elif now - b["end"] >= 1.0 and not b["going_on"]:            # another one within a second is the same incident
            self._close(device, False, now)

    @staticmethod
    def shown(p):
        return max([p.state] + list(p.stalls.values()))

    def row(self, key):
        """For status, the dashboard and `./swarm health`."""
        with self.lock:
            p = self.peers.get(key)
            if p is None:
                return None
            now = self.clock()
            m, sd = p.det.spread()
            s, pr, g = p.limits()
            return dict(state=NAMES[self.shown(p)], why=p.why, last_heard_s=round(max(0.0, now - p.last_heard), 2),
                        since_s=round(now - p.since, 1), jitter_ms=round(sd * 1e3, 1) if len(p.det.gaps) >= WARM else None,
                        suspect_after_s=round(s, 2), probably_gone_after_s=round(pr, 2), gone_after_s=round(g, 1),
                        engine_check=dict(p.checks, acts=not self.cfg.probe_observe) if self.cfg.probe_every() else None)
