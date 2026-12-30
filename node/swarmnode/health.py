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
    closed_probable_s=1.0,      # its end closed the connections (nothing refused, nothing reopened)
    closed_gone_s=3.0,
    dial_timeout_s=1.0,         # one attempt to reconnect
    backoff_min_s=0.1,          # pause between attempts, doubling, with jitter
    backoff_max_s=0.5,
    risky_factor=0.6,           # limits x this when the Mac's guard reports a risk of leaving
    wired_factor=1.25,          # limits x this when it is reached over a cable
    probe_s=15.0,               # engine check of an idle worker this often (0 = never)
    probe_timeout_s=15.0,       # an engine call running or unanswered this long is stuck ...
    probe_token_s=0.05,         # ... plus this per position in the call (a long prompt is one call)
    rejoin_wait_s=5.0,          # after a crash, how long to wait for it to come back before an error
)
WINDOW, WARM = 64, 8            # heartbeats remembered; fewer than WARM: the link is not known yet


class Config:
    """Defaults, then "health": {...} in settings.json, then SWARM_HEALTH_<NAME> in the environment."""

    def __init__(self, settings=None, env=None, **kw):
        env = os.environ if env is None else env
        for k, v in DEFAULTS.items():
            for x in ((settings or {}).get(k), env.get("SWARM_HEALTH_" + k.upper()), kw.get(k)):
                try:
                    if x is not None and float(x) >= 0:
                        v = float(x)
                except (TypeError, ValueError):
                    pass
            setattr(self, k, v)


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
        self.left = False               # said goodbye
        self.refused = None             # its port refuses: no process there
        self.closed_at = None           # its end closed the standing link
        self.stuck = None               # connected, but its engine does not answer
        self.announced = -1e18          # until when "about to leave" counts
        self.unreachable = False        # another Mac could not reach it either
        self.risky = self.wired = False
        self.stalls = {}                # conversation -> state of its own connection to this worker
        self.blip = None                # the incident being recorded
        self.written = False            # its end (GONE) has been recorded
        self.probe_at = None            # engine check sent, not answered
        self.probe_last = now
        self.probe_soon = False         # it was in the middle of a call: look again soon
        self.probe_fails = 0

    def limits(self):
        c = self.cfg
        f = c.risky_factor if self.risky else c.wired_factor if self.wired else 1.0
        s = self.det.limit()
        return s * f, min(c.probable_max_s, max(c.probable_min_s, 2.5 * s)) * f, c.grace_s * f

    def grade(self, quiet):
        s, p, g = self.limits()
        return GONE if quiet >= g else PROBABLY_GONE if quiet >= p else SUSPECT if quiet >= s else HEALTHY

    def judge(self, now):
        """-> (state, code word for the reason)"""
        c = self.cfg
        if self.left:
            return GONE, "goodbye"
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
        if self.closed_at is not None:
            t = now - self.closed_at
            cl = GONE if t >= c.closed_gone_s else PROBABLY_GONE if t >= c.closed_probable_s else SUSPECT
            if cl >= st:
                st, why = cl, "closed"
        return st, why if st else None


class Monitor:
    """All peers.  Thread-safe.  tick() is called often by one thread and returns what changed."""

    def __init__(self, cfg=None, clock=time.monotonic, wall=time.time, on_blip=None, rng=None):
        self.cfg, self.clock, self.wall = cfg or Config(), clock, wall
        self.on_blip = on_blip or (lambda rec: None)
        self.rng = rng or random.Random()
        self.lock = threading.RLock()
        self.peers = {}
        self.ticked = None

    def _p(self, key):
        p = self.peers.get(key)
        if p is None:
            p = self.peers[key] = Peer(key, self.cfg, self.clock())
        return p

    # ---- evidence
    def attached(self, key, boot=None):
        """A worker process introduced itself on a standing link.  -> True if it is another process
        than before (a crash or a restart): it holds nothing and is a fresh joiner."""
        with self.lock:
            p, now = self._p(key), self.clock()
            new = p.boot is not None and boot is not None and boot != p.boot
            if not new and (p.stuck or p.left) and p.boot is not None:
                return False                    # the same process that hangs, or that is leaving
            if new:
                if p.blip is None and not p.left:
                    self._open(p, now)
                if p.blip is not None:
                    p.blip.update(deepest=GONE, cause="restarted")
                p.det = Detector(self.cfg)
            p.boot = boot or p.boot
            p.left, p.refused, p.closed_at, p.stuck, p.unreachable = False, None, None, None, False
            p.announced, p.last_heard, p.probe_at, p.probe_fails = -1e18, now, None, 0
            p.probe_last, p.probe_soon = now, False
            return new

    def heard(self, key, beat=False):
        """Valid traffic.  Not from a worker already judged gone or whose link closed: that is a
        late message of a dead connection, and only a new connection (attached) brings it back."""
        with self.lock:
            p = self._p(key)
            if p.state == GONE or p.closed_at is not None:
                return
            p.last_heard = self.clock()
            p.unreachable = False
            if beat:
                p.det.beat(p.last_heard)

    def goodbye(self, key):
        with self.lock:
            self._p(key).left = True

    def announce(self, key, seconds=60.0):
        with self.lock:
            self._p(key).announced = self.clock() + seconds

    def closed(self, key):
        with self.lock:
            p = self._p(key)
            if p.closed_at is None:
                p.closed_at = self.clock()

    def refused(self, key):
        """Its port refused us, although it accepted before: the Mac is up, the process is not."""
        with self.lock:
            self._p(key).refused = True

    def unreachable(self, key, yes=True):
        with self.lock:
            self._p(key).unreachable = bool(yes)

    def hint(self, key, risky=None, wired=None):
        with self.lock:
            p = self._p(key)
            p.risky = p.risky if risky is None else bool(risky)
            p.wired = p.wired if wired is None else bool(wired)

    # ---- the engine check: "connected but stuck"
    def probe_due(self, key, busy):
        """None, "full" (run one tiny step on a scratch conversation) or, while answers are being
        generated, "ask" (only say how long the current engine call has been running)."""
        c = self.cfg
        with self.lock:
            p, now = self._p(key), self.clock()
            often = c.probe_timeout_s / 3 if busy or p.probe_soon else c.probe_s
            if not c.probe_s or p.state != HEALTHY or p.probe_at is not None or now - p.probe_last < min(often, c.probe_s):
                return None
            p.probe_at = p.probe_last = now
            return "ask" if busy else "full"

    def probe_skip(self, key):
        """It is loading or unloading: that has its own time-out."""
        with self.lock:
            p = self._p(key)
            p.probe_at, p.probe_last = None, self.clock()

    def probe_reply(self, key, ok=True, busy_s=None, busy_n=0):
        with self.lock:
            p, c = self._p(key), self.cfg
            p.probe_at, p.probe_soon = None, busy_s is not None
            if busy_s is not None:
                if busy_s > c.probe_timeout_s + c.probe_token_s * (busy_n or 0):
                    p.stuck = True
                return
            p.probe_fails = 0 if ok else p.probe_fails + 1
            if p.probe_fails >= 2:
                p.stuck = True

    # ---- what the callers ask
    def state(self, key):
        with self.lock:
            p = self.peers.get(key)
            return p.state if p is not None else HEALTHY

    def grade(self, key, quiet):
        with self.lock:
            return self._p(key).grade(quiet)

    def why(self, key):
        with self.lock:
            p = self.peers.get(key)
            return p.why if p is not None else None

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
            self._p(key).stalls[who] = state

    def unstall(self, key, who, replayed=0):
        with self.lock:
            p = self._p(key)
            if p.stalls.pop(who, None) is not None and p.blip is not None:
                p.blip["replayed"] += max(0, int(replayed))

    def outcome(self, key, what, going_on=False):
        """What had to be done about it: "failed_over" or "replanned" (the stronger one stays).
        going_on: the record stays open until this is called again without it."""
        with self.lock:
            b = self._p(key).blip
            if b is not None:
                b["going_on"] = going_on
                if b["outcome"] != "replanned":
                    b["outcome"] = what

    def replayed(self, key, n):
        with self.lock:
            b = self._p(key).blip
            if b is not None:
                b["replayed"] += int(n)

    def _open(self, p, now):
        quiet = max(0.0, now - p.last_heard)
        p.blip = dict(t0=now - quiet, start=round(self.wall() - quiet, 3), deepest=SUSPECT, outcome=None,
                      replayed=0, cause=None, end=None, going_on=False)

    def _close(self, p, now):
        b, p.blip = p.blip, None
        p.written = p.state == GONE
        end = b["end"] if b["end"] is not None else now
        self.on_blip(dict(device=p.key[0], start=b["start"], duration_s=round(end - b["t0"], 3),
                          deepest=NAMES[b["deepest"]].replace(" ", "_"), cause=b["cause"],
                          outcome=b["outcome"] or ("gone" if p.state == GONE or b["cause"] == "restarted" else "resumed"),
                          tokens_replayed=b["replayed"]))

    def tick(self):
        """Judge everybody again.  -> [(key, old state, new state, why)]"""
        out = []
        with self.lock:
            now = self.clock()
            away = now - self.ticked if self.ticked is not None else 0.0
            self.ticked = now
            if away > 1.0:                      # WE were not running (asleep, starved): that is not their silence
                for p in self.peers.values():
                    p.last_heard += away
                    p.det.last = None
                    p.closed_at = p.closed_at and p.closed_at + away
                    p.probe_at = p.probe_at and p.probe_at + away
            for p in self.peers.values():
                if p.probe_at is not None and now - p.probe_at > self.cfg.probe_timeout_s and p.state == HEALTHY:
                    p.stuck = True              # it answers pings but not this
                st, why = p.judge(now)
                if st != p.state:
                    out.append((p.key, p.state, st, why))
                    p.state, p.since, p.why = st, now, why
                self._record(p, now)
        return out

    def _record(self, p, now):
        shown = self.shown(p)
        if p.state != GONE:
            p.written = False
        if p.blip is None and (p.left or p.written):
            return
        if shown > HEALTHY:
            if p.blip is None:
                self._open(p, now)
            b = p.blip
            b["deepest"], b["end"] = max(b["deepest"], shown), None
            if b["cause"] is None or p.state == GONE and b["cause"] != "restarted":
                b["cause"] = p.why or "stalled"
            if p.state == GONE and not p.stalls and not b["going_on"] and (b["outcome"] == "replanned" or now - p.since > 10.0):
                self._close(p, now)
        elif p.blip is not None:
            if p.blip["end"] is None:
                p.blip["end"] = now
            elif now - p.blip["end"] >= 1.0 and not p.blip["going_on"]:    # quiet for a second: another blip within it is the same one
                self._close(p, now)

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
                        suspect_after_s=round(s, 2), probably_gone_after_s=round(pr, 2), gone_after_s=round(g, 1))

    def forget(self, key):
        with self.lock:
            self.peers.pop(key, None)
