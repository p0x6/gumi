"""Coordinator / client: builds the chain, drives greedy generation, recovers from failures.

Data path, two modes:

  relayed (default, cfg.direct False): the coordinator relays each slice's output to the next
    slice (hub and spoke, the Petals arrangement).  Workers talk to each other only when a
    replacement pulls its replay inputs from the upstream neighbour (cfg.log == "neighbour").

  direct (cfg.direct True): the coordinator sends the tokens to slice 0 together with a source
    route (one hop per downstream slice: primary, standby, what the primary must return).  Each
    primary sends its output straight to the next slice's primary and standby; the last slice
    returns the token id to the coordinator.  Every worker also reports to the coordinator on
    its control connection ("out" without payload, "ack", "rcpt"), so the bookkeeping below
    (sent / acked / done / pending per slice) is the same in both modes.  The coordinator holds
    no hidden states in this mode: whatever a replica is missing it pulls from the upstream
    neighbour's output buffer ("pull", which also means "make sure you hold these positions
    and deliver their output").  A replica that was named in a route but does not acknowledge
    the positions within ensure_ms of the upstream slice reporting them done is resynced; the
    resync finds out what it really holds and the ordinary feed rule supplies the rest.

One event loop.  Reader threads turn socket traffic into events; everything else happens in
`_handle` (an event arrived), `_timers` (something is overdue) and `_maintain` (make the
layout whole again and send whatever each replica is owed).  `_maintain` is idempotent and is
run after every event, so every recovery path is the same code as the normal path:

    replica.sent  = next position this replica has not been sent
    slice.done    = positions whose output the coordinator has accepted
    slice.pending = the step in flight (positions [pos, pos+T))

    feed(replica): replay [sent, done) from the log, then send the pending step.

Mechanisms (Cfg):
    shadow   keep a standby per slice fed with the same per-token inputs as the primary
    hedge    if the pending step is not back in hedge_ms, ask the standby too; first answer wins,
             the winner is promoted and the epoch bumped
    goodbye  honour a worker's "goodbye" (SIGTERM): hand off first, no timeout
    log      "coord": replay from the coordinator's copy of each slice's inputs
             "neighbour": the coordinator keeps no hidden states; a replacement pulls its
             inputs from the upstream slice's output buffer
    (cold recovery = shadow and hedge off;  floating spare = a pool worker started without layers)
"""
import collections
import os
import queue
import socket
import threading
import time
import uuid
import numpy as np

from . import wire
from .engine import BUGS

REPLIES = ("ack", "out", "nack", "stale", "load_ack", "sync_ack", "rb_ack", "hello_ack", "stats_ack", "pong")


class Hang(RuntimeError):
    pass


class Superseded(RuntimeError):
    """Another coordinator has taken this conversation over under a higher term.  This one must
    stop: it may not send workers anything more and may not release another token."""


# epoch = term * TERM + layout version.  The term belongs to the coordinator: a backup that takes
# over uses term + 1, so everything it sends outranks everything the old coordinator ever sent
# and the workers' ordinary epoch fence shuts the old one out.
TERM = 1000000


class Cfg:
    shadow = False
    hedge = False
    goodbye = True
    log = "coord"            # or "neighbour"
    hedge_ms = 30.0          # hedge threshold for an ordinary single-token step
    detect_ms = 1000.0       # a replica that owes a reply and has been silent this long is dropped
    long_ms = 250.0          # hedge threshold (measured from the last sign of life) for batches and replays
    window = 16              # positions kept un-confirmed (cheap rollback depth)
    replay_chunk = 512       # positions per replay message from the coordinator's log
    hang_s = 20.0
    rejoin_s = 1.0           # retry period for workers that were dropped (0 = never)
    hello_s = 5.0
    pull_timeout = 5.0
    output_rule = False      # release a token only after every slice's standby has acknowledged RECEIPT
                             # of the inputs that produced it (receipt, not computation)
    max_lag = 0              # >0: do not start a new token while a standby that had caught up is more
                             # than this many positions behind in COMPUTE (backpressure)
    direct = False           # True: workers pass hidden states straight to the next slice
    crl_check_s = 1.0        # secure mode: how often to look whether the revocation list changed
    ensure_ms = 250.0        # direct mode: a replica that should have been pushed an input and has not
                             # acknowledged it this long after the upstream slice finished is resynced
    # low-redundancy mode: one shared spare + checkpoint holders (relayed path, log=coord)
    checkpoint = 0           # N > 0: each slice's primary sends a holder every input it applies and,
                             # every N positions, its state; a replacement restores from the holder
    ck_tail = "step"         # how a restoring replica replays the holder's log: "step" = the same calls
                             # the primary made (exact on any engine), "batch" = one call (fast)
    ck_timeout_s = 1.0       # how long a restoring replica waits for the holder before giving up on it
    suspect_ms = 0.0         # > 0: when a step is overdue by this much, start preparing a replacement
                             # (load, restore, replay) without waiting for detect_ms; it stands down
                             # if the primary answers
    preload = False          # an idle floating spare loads the weights of the slice ranked riskiest
    replay_exact_max = 64    # a catch-up of at most this many original calls is replayed as those
                             # same calls (exact on any engine); longer ones go in replay_chunk batches
    trust_first = False      # secure mode: False = every worker address must come with the device id
                             # expected there; True = trust whichever enrolled device answers first
    spot_check = 0           # >0: every this many tokens, compare a standby's output for the last
                             # position with the primary's (see _spot_check); mismatches are counted
    spot_tol = 0.0           # 0: hidden states must be bit-identical; >0: largest difference allowed
    # owner guard (workers report stage / risk / leaving_soon; see ../guard/INTEGRATION.md)
    risk_shadow = True       # without `shadow`: a free replica shadows the slice whose primary reports
                             # the highest risk (or a leaving_soon warning), and moves when that changes
    risk_min = 0.30          # ... only when that risk is at least this (the guard's "not safe_now")
    risk_margin = 0.10       # ... and moves only for a slice this much riskier (no flapping)
    leave_conf = 0.5         # leaving_soon with at least this confidence and at most leave_lead_s of
    leave_lead_s = 30.0      # warning starts a hand-off at once; a weaker one only attaches a standby
    warn_hold_s = 60.0       # how long a leaving_soon warning counts
    # pipelined speculation (relayed path only; see ../SPECULATION.md).  Off by default.
    spec = 0                 # depth: at most this many UNCONFIRMED guessed positions past the confirmed log
    spec_hint = None         # "lens": slice 0 proposes the next token from its own output (early exit);
                             # "mtp": the last slice proposes the token after the one it returns
    spec_k = 4               # how many candidates a worker's hint carries
    spec_adapt = True        # switch speculation off (and on again) by the measured acceptance rate
    spec_min_accept = 0.30   # floor for the switch: below this the wasted compute is not worth it
    spec_min_n = 12          # guesses scored before the switch may act
    spec_win = 32            # the acceptance rate is taken over this many most recent guesses
    spec_hyst = 0.10         # switched off, it comes back on only this far above the threshold

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(Cfg, k):
                raise TypeError("unknown option " + k)
            setattr(self, k, v)


class Conn:
    """One connection to a worker: a reader thread and a writer thread.  The socket is closed in
    exactly one place, by the writer, after BOTH threads have stopped using it.  (Closing a TLS
    socket while another thread is still inside it lets the file descriptor be reused by a new
    connection that the old TLS object then writes into.)

    On plain TCP a frame is first offered to the kernel from the caller's thread without
    blocking (no thread wake-up on a token's path); the writer thread gets only what did not fit,
    and everything after it until it has caught up, so the order on the wire never changes."""

    def __init__(self, addr, sock, q):
        self.addr, self.sock, self.q = addr, sock, q
        self.wq = queue.SimpleQueue()
        self.wlock = threading.Lock()
        self.wbusy = 0              # frames the writer thread holds and has not finished writing
        self.wclosed = False        # the writer is closing (or has closed) the socket
        self.fast = wire.can_send_now(sock)
        self.rdone = threading.Event()
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._writer, daemon=True).start()

    def _reader(self):
        try:
            rd = wire.Reader(self.sock)
            while True:
                h, payload = rd.recv_msg()
                self.q.put(("msg", self, h, payload))
        except (EOFError, OSError, ValueError):
            self.q.put(("eof", self))
        finally:
            self.rdone.set()
            self.wq.put(None)

    def _writer(self):
        while True:
            item = self.wq.get()
            if item is None:
                break
            try:
                self.sock.sendall(item)
            except (OSError, ValueError):
                break
            with self.wlock:
                self.wbusy -= 1
        with self.wlock:
            self.wclosed = True                         # no send from another thread after this
        try:
            self.sock.shutdown(socket.SHUT_RDWR)        # wakes the reader
        except OSError:
            pass
        self.rdone.wait(10)
        self.sock.close()

    def send(self, hdr, payload=b""):
        data = wire.encode(hdr, payload)
        with self.wlock:
            if self.fast and self.wbusy == 0 and not self.wclosed:
                n = wire.send_now(self.sock, data)
                if n == len(data):
                    return
                data = memoryview(data)[n:]             # buffer full or socket dead: the writer's job
            self.wbusy += 1
        self.wq.put(data)

    def close(self):
        self.wq.put(None)


class Rep:
    """One worker as the coordinator sees it."""
    def __init__(self, addr, conn):
        self.addr, self.conn = tuple(addr), conn
        self.layers = None
        self.info = {}
        self.ready = False          # hello answered
        self.slice = None
        self.role = None
        self.sent = 0
        self.acked = 0
        self.rcpt = 0               # positions the worker has acknowledged RECEIVING (>= acked)
        self.caught = False         # has been fully caught up at least once since it was attached
        self.gen = 0                # sync generation, echoed by the worker as "tag"
        self.synced = False
        self.loading = False
        self.fed = False
        self.asked = None           # id of the pending step whose output we asked this replica for
        self.fence = 0              # replies older than this epoch are ignored
        self.last_heard = time.time()
        self.due = None             # direct mode: since when a pushed input should have arrived
        self.device = None          # secure mode: device id from the worker's verified certificate
        self.serial = None
        self.not_after = None       # secure mode: when that certificate expires
        self.replayed = False       # part of its state came from a catch-up batch, not token by token
        self.outstanding = 0
        self.wait_since = time.time()
        self.leaving = False
        self.bad_src = set()
        self.pull_src = None
        self.stats = None
        # owner guard, as reported by the worker
        self.stage = 0              # 0 serve, 1 no new sessions, 2 hand off (standby only), 3 unloaded
        self.intake = True
        self.floating = False       # a spare: loads whichever slice it is told
        self.risk = None
        self.safe_now = None
        self.budget = None
        self.warn = None            # (until, lead_s, confidence, cause) of the last leaving_soon
        self.bye = False            # said goodbye-but-stay and has not been answered yet
        self.for_risk = False       # attached as the shared shadow of a risky slice
        self.for_suspect = False    # attached on suspicion: stands down if the primary answers
        self.holder = False         # a checkpoint holder, not a compute replica

    def __repr__(self):
        return "<%s:%d %s s%s sent=%d acked=%d%s>" % (
            self.addr[0], self.addr[1], self.role, self.slice.idx if self.slice else "-",
            self.sent, self.acked, "" if self.synced else " unsynced")


class Slice:
    def __init__(self, idx, layers):
        self.idx, self.layers = idx, list(layers)
        self.primary = None
        self.standby = None
        self.done = 0
        self.pending = None
        self.suspect = False        # the step in flight is overdue: a replacement is being prepared
        self.inp = {}               # pos -> input row (hidden); slice 0 reads the token list instead


class Pending:
    _n = 0

    def __init__(self, pos, T, iids):
        Pending._n += 1
        self.id = Pending._n
        self.pos, self.T, self.iids = pos, T, iids
        self.t0 = time.time()
        self.simple = False
        self.suspected = False
        self.hedged = False
        self.hedge_t = 0.0


class Coordinator:
    def __init__(self, chain, standbys=(), spares=(), cfg=None, sid=None, log=None, sec=None,
                 resume=None, holders=()):
        """Addresses are (host, port), or (host, port, device_id) to pin the device expected there
        (secure mode).  sec: swarmchain.secure.Sec for mutual TLS, None for plain TCP."""
        self.cfg = cfg or Cfg()
        self.sec = sec
        self.pins = {}              # addr -> device id that must answer there
        self.banned = set()         # device ids dropped because their certificate was revoked
        self.coords = []            # device ids of backup coordinators allowed to take the session over
        self._crl_next = 0.0
        self.term = 0               # coordinator term (see TERM)
        self.superseded = False     # set (from any thread) when a higher term has been seen
        self.on_commit = None       # called as on_commit(index, token, input_id) before a token is released
        self.meta = {}              # opaque, replicated with the state (the server keeps the prompt length here)
        self.sid = sid or uuid.uuid4().hex[:12]
        self.q = queue.SimpleQueue()
        self.epoch = 0
        self.tokens = []
        self.iids = []
        self._iid = 0
        self.by_conn = {}
        self.pool = []              # ready workers not attached to a slice
        self.greeting = []          # connected, hello not answered yet
        self.lost = {}              # addr -> next retry time
        self.connecting = set()
        self.stamps = []
        self.events = []            # (time, text): layout changes, for the harness and the CLI
        self.logf = log
        self.stats = dict(hedges=0, hedge_wins=0, promotions=0, drops=0, eofs=0, nacks=0, stale_replies=0,
                          replayed=0, pulled=0, attaches=0, goodbyes=0, rollbacks=0, resyncs=0, ensures=0,
                          routed=0, rejected=0, revoked=0,
                          rule_waits=0, rule_wait_ms=0.0, rule_skipped=0, lag_waits=0, lag_wait_ms=0.0,
                          undo_by_snapshot=0, undo_by_reset=0, stale_rejoins=0,
                          warnings=0, planned_handoffs=0, unloads=0, risk_moves=0, intake_refused=0,
                          expired=0, lists_pushed=0, lists_in=0,
                          spot_checks=0, spot_checks_token=0, spot_mismatch=0, spot_skipped=0, spot_max_diff=0.0)
        self._roles_seen = sec.roles.version if sec is not None else 0
        self._chk = {}              # spot checks in flight: id -> dict
        self._chk_n = 0
        self.mismatches = []        # spot-check mismatches: dicts (slice, pos, max_diff, ...)
        self.holders = []           # checkpoint holders that answered hello
        self.holder_addrs = set()
        self.calls = {}             # pos -> T: the forward calls as the primaries first received them
        self.restores = []          # what each restore from a holder reported
        self.stats.update(restores=0, restore_fallbacks=0, suspicions=0, false_suspicions=0, preloads=0,
                          exact_replays=0, batch_replays=0)
        # ---- pipelined speculation ----
        # The working log is tokens + wtok: wtok[0] is the entry at index len(tokens).  Its first
        # wconf entries are CONFIRMED (produced by the last slice) but not yet released by
        # generate(); the rest are guesses that slices may already be computing on.
        self.wtok, self.wiid, self.wconf = [], [], 0
        self.draft = None           # draft(position, context) -> token | (ids, logits) | None
        self.hints = {}             # index -> hint a worker sent (Cfg.spec_hint)
        self.spec_stop = set()      # token ids that end the answer: nothing is fed past one
        self.spec_until = None      # the answer ends before this index (prompt + max_tokens)
        self.spec_hold = False      # set by the owner of this object to pause new guesses (for example
                                    # while other conversations are waiting for the same workers)
        self.accept_pos = 0         # index of the token the reply being accepted predicts
        self._gen_live = False
        self._sp_on = True
        self._sp_hist = collections.deque(maxlen=max(1, self.cfg.spec_win))
        self._sp_thr = (0.0, None)
        self._flush_t = None
        self._last_conf = None      # (time, "hit" | "miss" | "none") of the newest confirmed token
        self._gen_exit = 0.0
        # seconds from one confirmed token to the next, by what the earlier one was
        self.sp = dict(rb_n=0, rb_s=0.0, hit_n=0, hit_s=0.0, miss_n=0, miss_s=0.0, none_n=0, none_s=0.0)
        self.stats.update(spec_guesses=0, spec_hits=0, spec_misses=0, spec_wasted=0, spec_off=0, spec_on=0,
                          spec_scored_off=0, spec_hints=0, spec_fed=0)
        if self.cfg.spec and (self.cfg.direct or self.cfg.checkpoint):
            raise RuntimeError("speculation (Cfg.spec) is built for the relayed data path without checkpoint "
                               "holders: with --direct the coordinator does not see the hidden states it "
                               "would have to hold back, and a holder would log guessed inputs")
        if self.cfg.checkpoint and (self.cfg.direct or self.cfg.log != "coord"):
            raise RuntimeError("checkpoint mode needs the relayed data path with log=coord: the coordinator's "
                               "copy of every input is what makes the holders optional")
        self.last_progress = time.time()
        self._next_tok = None
        self.slices = []
        self.rt = {}                # slice index -> [steps, seconds]: see timing()
        self.refused = {}           # addr -> why a worker that answered was not taken
        if resume is not None:
            self._resume(resume)
            return
        chain, standbys, spares = [[self._pin(a) for a in xs] for xs in (chain, standbys, spares)]
        holders = [self._pin(a) for a in holders]
        self.holder_addrs = set(holders)
        self._need_pins(list(chain) + list(standbys) + list(spares) + holders)
        for a in list(chain) + list(standbys) + list(spares) + holders:
            self._greet(a, self._dial(a))
        self._pump(lambda: not self.greeting, what="hello from all workers")
        reps = {r.addr: r for r in self.pool}
        missing = [a for a in chain if a not in reps or reps[a].layers is None]
        if missing:
            raise RuntimeError("chain workers not usable (dead, or started without --layers): %s%s" % (
                missing, "".join("; " + self.refused[a] for a in missing if a in self.refused)))
        prim = sorted((reps[a] for a in chain), key=lambda r: r.layers[0])
        self.n_layers = prim[0].info["n_layers"]
        self.hidden, self.vocab = prim[0].info["hidden"], prim[0].info["vocab"]
        edge = 0
        for r in prim:
            if r.layers[0] != edge:
                raise RuntimeError("chain does not cover the layers contiguously at layer %d" % edge)
            edge = r.layers[1]
        if edge != self.n_layers:
            raise RuntimeError("chain covers layers 0..%d of %d" % (edge, self.n_layers))
        self.slices = [Slice(i, r.layers) for i, r in enumerate(prim)]
        for s, r in zip(self.slices, prim):
            self.pool.remove(r)
            self._attach(r, s, "primary")
        self._pump(lambda: all(s.primary and s.primary.synced for s in self.slices), what="initial sync")

    # ================================================================== fail-over of the coordinator
    def members(self):
        A = lambda r: [r.addr[0], r.addr[1], r.device] if r is not None else None      # noqa: E731
        return {"slices": [{"layers": s.layers, "primary": A(s.primary), "standby": A(s.standby)}
                           for s in self.slices],
                "pool": [A(r) for r in self.pool], "lost": [list(a) for a in self.lost]}

    def state(self):
        """Everything a backup needs to carry the conversation on: no hidden states, no model
        data, just the token log with its input ids, the term/epoch and who is in the chain."""
        return dict(self.members(), sid=self.sid, term=self.term, epoch=self.epoch, tokens=list(self.tokens),
                    iids=list(self.iids), iid=self._iid, n_layers=self.n_layers, hidden=self.hidden,
                    vocab=self.vocab, meta=self.meta)

    def _resume(self, st):
        """Take over a conversation from replicated state, under the next term.  The workers keep
        their sessions: each is sent the list of input ids and keeps the prefix that matches."""
        self.term = st["term"] + 1
        self.epoch = self.term * TERM
        self.sid = st["sid"]
        self.tokens, self.iids = list(st["tokens"]), list(st["iids"])
        self._iid = self.term * 10 ** 9 + st["iid"]      # never collides with ids the old coordinator may still mint
        self.n_layers, self.hidden, self.vocab = st["n_layers"], st["hidden"], st["vocab"]
        self.meta = dict(st.get("meta") or {})
        if not self.cfg.direct:
            self.cfg.log = "neighbour"       # the old coordinator's copy of the hidden states died with it
        known = []
        for x in st["slices"]:
            known += [x["primary"], x["standby"]]
        known += st["pool"] + st["lost"]
        for a in known:
            if a is not None:
                self._connect_async(self._pin(a))
        self._pump(lambda: not self.connecting and not self.greeting, what="hello from the workers (take-over)")
        reps = {r.addr: r for r in self.pool}
        self.slices = [Slice(i, x["layers"]) for i, x in enumerate(st["slices"])]
        for s, x in zip(self.slices, st["slices"]):
            for a in (x["primary"], x["standby"]):       # the old primary first: it is the warm one
                r = reps.get((a[0], a[1])) if a else None
                if r is not None and r in self.pool and r.layers == s.layers:
                    self.pool.remove(r)
                    self._attach(r, s, "primary" if s.primary is None else "standby")
        self._note("take-over: term %d, %d tokens in the log" % (self.term, len(self.tokens)))
        self._pump(lambda: all(s.primary and s.primary.synced for s in self.slices), what="sync after take-over")
        # Positions every slice's primary still holds need not be sent again, except the last one:
        # its output (the next token) may have died with the old coordinator.  What a worker
        # already holds it answers from its buffer.
        n = len(self.tokens)
        done = max(0, min([n - 1] + [s.primary.acked for s in self.slices]))
        for s in self.slices:
            s.done = done

    # ================================================================== public API
    def start(self, prompt_tokens):
        self._spec_reset()
        for t in prompt_tokens:
            self._append(int(t))

    def generate(self, n, on_token=None):
        """Greedy-decode n tokens.  on_token(token, index, wall_time) is called as each arrives."""
        out = []
        for _ in range(n):
            if self.cfg.max_lag:
                self._gate(self._lag_ok, "lag")
            spec = bool(self.cfg.spec)
            tok = self._advance_spec() if spec else self._advance()
            if self.cfg.output_rule:
                self._gate(self._rule_ok, "rule")
                if not self._rule_covered():
                    self.stats["rule_skipped"] += 1     # released without a standby holding its inputs
            if self.on_commit:
                # replicate before release: the backup coordinator has the token (and the input
                # id it will carry) before the client or any worker sees it.  Raises Superseded.
                self.on_commit(len(self.tokens), tok, self.wiid[0] if spec else self._iid + 1)
            if spec:
                self._spec_release()    # the confirmed head of the working log becomes a released token
            else:
                self._append(tok)
            if self.cfg.spot_check and len(self.tokens) % self.cfg.spot_check == 0:
                self._spot_check()
            now = time.time()
            self.stamps.append(now)
            out.append(tok)
            if on_token:
                on_token(tok, len(out) - 1, now)
        return out

    def rewind(self, k, forced_token):
        """Drop the last k tokens and put forced_token in their place (an edit, or what a
        speculation flush does).  Every replica rolls back; the next generate() continues."""
        q = len(self.tokens) - k
        assert q >= 0
        # every replica is rolled back to q below, which also undoes whatever was computed on
        # guesses: only the coordinator's own speculative state has to go
        self.wtok, self.wiid, self.wconf = [], [], 0
        self.hints.clear()
        del self.tokens[q:]
        del self.iids[q:]
        for p in [p for p in self.calls if p + self.calls[p] > q]:
            del self.calls[p]
        self.stats["rollbacks"] += 1
        if self.cfg.direct:
            self.epoch += 1         # pushes of the abandoned positions still in flight are refused
        for s in self.slices:
            s.done = min(s.done, q)
            s.pending = None
            for p in [p for p in s.inp if p >= q]:
                del s.inp[p]
            for r in (s.primary, s.standby):
                if r is not None:
                    r.gen += 1
                    r.synced = False
                    r.asked = None
                    r.due = None
                    self._send(r, {"t": "rollback", "pos": q})
        self._append(int(forced_token))

    def add_worker(self, addr):
        """Thread-safe: offer a worker (replacement, spare, or one that came back) to the pool."""
        self.q.put(("add", tuple(addr)))

    def layout(self):
        return [(s.idx, role, r.addr) for s in self.slices
                for role, r in (("primary", s.primary), ("standby", s.standby)) if r is not None]

    def idle(self, seconds):
        """Keep the event loop running without generating (lets shadows catch up, spares load)."""
        end = time.time() + seconds
        self._pump(lambda: time.time() >= end, what="idle", hang=False)

    def settle(self, timeout=30.0):
        """Wait until every attached replica has caught up with everything it is owed."""
        def ok():
            for s in self.slices:
                for r in (s.primary, s.standby):
                    if r is not None and (r is s.primary or r.fed) and not (
                            r.synced and not r.loading and r.acked >= self._owed(s, r)):
                        return False
                if self.cfg.shadow and s.standby is None and self._candidates(s):
                    return False
            return True
        end = time.time() + timeout
        self._pump(lambda: ok() or time.time() > end, what="settle", hang=False)
        return ok()

    def worker_stats(self, timeout=5.0):
        reps = [r for s in self.slices for r in (s.primary, s.standby) if r is not None]
        for r in reps:
            r.stats = None
            self._send(r, {"t": "stats"})
        end = time.time() + timeout
        self._pump(lambda: all(r.stats is not None or r.conn not in self.by_conn for r in reps)
                   or time.time() > end, what="stats", hang=False)
        return {"%s:%d" % r.addr: dict(r.stats or {}, slice=r.slice.idx if r.slice else None, role=r.role)
                for r in reps}

    def timing(self, timeout=5.0):
        """Where a step's time went, per slice, in ms per forward call (averages since each
        worker started and since this coordinator was made: read it after one answer on fresh
        workers).  round_trip is what the coordinator waited from sending the step to accepting
        its output; worker is the time the worker spent on the message, reply sent; engine and
        unembed are the model's share of that.  round_trip - worker = both directions of the
        link plus the framing, sockets and thread hand-offs on both ends; worker - engine -
        unembed = the worker's own software.  (Artificial link delays count as worker time.  The
        worker's clock stops after its reply is sent, so on a tiny model the difference can come
        out a few tens of microseconds negative.)"""
        ws = {(v.get("slice"), v.get("role")): v for v in self.worker_stats(timeout).values()}
        out = []
        for s in self.slices:
            n, sec = self.rt.get(s.idx, (0, 0.0))
            w = ws.get((s.idx, "primary")) or {}
            k = max(1, w.get("fwd_n", 0))
            row = dict(slice=s.idx, layers=s.layers, steps=n, round_trip_ms=sec / max(1, n) * 1e3)
            if "fwd_s" in w:
                row.update(worker_ms=w["fwd_s"] / k * 1e3, engine_ms=w["engine_s"] / k * 1e3,
                           unembed_ms=w["unembed_s"] / k * 1e3)
                row["link_and_framing_ms"] = row["round_trip_ms"] - row["worker_ms"]
            out.append(row)
        return out

    def close(self):
        for r in list(self.by_conn.values()):
            r.conn.send({"t": "drop", "sid": self.sid})
            r.conn.close()
        self.by_conn.clear()

    # ================================================================== spot checks
    def _spot_check(self):
        """Ask each slice's standby for its output at the last finished position and compare it
        with the primary's.  Detects a replica that computes something else (a fault, different
        hardware or weights, or a crude lie); it does not say WHICH of the two is wrong, and a
        worker that keeps the honest value in its buffer while sending another one is caught only
        where the coordinator itself holds what was delivered: always for the last slice (the
        token), and for hidden states only in relayed mode with log=coord.

        Exactness: the comparison is bit-for-bit only when that is meaningful.  A replica whose
        state was rebuilt by a batched replay on an engine that does not promise replay_exact is
        skipped (counted in spot_skipped) unless spot_tol allows a difference."""
        cfg = self.cfg
        last = len(self.slices) - 1
        for s in self.slices:
            P, S = s.primary, s.standby
            pos = min(s.done, len(self.tokens)) - 1
            if pos < 0 or pos + 1 >= len(self.tokens) or P is None or S is None:
                continue
            if not (S.synced and S.fed and S.caught and not S.loading and S.acked > pos and P.synced and P.acked > pos):
                continue
            exact = all(r.info.get("replay_exact") or not r.replayed for r in (P, S))
            if s.idx != last and not exact and cfg.spot_tol <= 0:
                self.stats["spot_skipped"] += 1
                continue
            self._chk_n += 1
            e = dict(slice=s.idx, pos=pos, want="argmax" if s.idx == last else "hidden", got={}, need=[S.addr],
                     expect=None, primary=P.addr, standby=S.addr)
            if s.idx == last:
                e["expect"] = np.asarray([self.tokens[pos + 1]])          # what the client was given
            elif not cfg.direct and cfg.log == "coord" and pos in self.slices[s.idx + 1].inp:
                e["expect"] = np.asarray(self.slices[s.idx + 1].inp[pos])[None]     # what was delivered downstream
            else:
                e["need"].append(P.addr)                               # the coordinator holds no copy: ask both
            self._chk[self._chk_n] = e
            for r in (S, P):
                if r.addr in e["need"]:
                    self._send(r, {"t": "get", "pos": pos, "T": 1, "iids": [self.iids[pos]], "want": e["want"],
                                   "chk": self._chk_n, "dm": cfg.direct})
        for k in [k for k in self._chk if k < self._chk_n - 64]:
            del self._chk[k]                                           # never answered (replica lost)

    def _chk_reply(self, rep, h, payload):
        e = self._chk.get(h["chk"])
        if e is None or rep.addr not in e["need"]:
            return
        e["got"][rep.addr] = np.array(wire.unpack(h, payload))
        if len(e["got"]) < len(e["need"]):
            return
        del self._chk[h["chk"]]
        a = e["got"][e["standby"]]
        b = e["expect"] if e["expect"] is not None else e["got"][e["primary"]]
        self.stats["spot_checks"] += 1
        if a.shape != b.shape:
            diff = float("inf")
        elif e["want"] == "argmax":
            diff = float(int(a[-1]) != int(b[-1]))
            self.stats["spot_checks_token"] += 1
        else:
            diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
            self.stats["spot_max_diff"] = max(self.stats["spot_max_diff"], diff)
        if diff > (self.cfg.spot_tol if e["want"] == "hidden" else 0.0):
            self.stats["spot_mismatch"] += 1
            m = dict(slice=e["slice"], pos=e["pos"], what=e["want"], max_diff=diff,
                     primary=e["primary"], standby=e["standby"])
            self.mismatches.append(m)
            self._note("SPOT-CHECK MISMATCH at slice %d, position %d (%s, difference %g): primary %s:%d and "
                       "standby %s:%d disagree; one of them is wrong" % (
                           e["slice"], e["pos"], e["want"], diff, *(e["primary"] + e["standby"])))

    # ================================================================== output rule, lag bound
    def _gate(self, ok, name):
        if ok():
            return
        t = time.time()
        self._pump(ok, what=name)
        self.stats[name + "_waits"] += 1
        self.stats[name + "_wait_ms"] += (time.time() - t) * 1e3

    def _rule_ok(self):
        """Every slice's standby has RECEIVED the inputs behind the token about to be released.
        A slice with no usable standby does not block (counted in rule_skipped): its inputs are
        then held only by the coordinator (log=coord) or the upstream neighbour (log=neighbour)."""
        for s in self.slices:
            S = s.standby
            if S is not None and S.synced and not S.loading and S.fed and S.caught and S.rcpt < self._owed(s, S):
                return False
        return True

    def _rule_covered(self):
        return all(s.standby is not None and s.standby.caught and s.standby.rcpt >= self._owed(s, s.standby)
                   for s in self.slices)

    def _lag_ok(self):
        for s in self.slices:
            S = s.standby
            if S is not None and S.synced and not S.loading and S.fed:
                if S.caught and self._owed(s, S) - S.acked > self.cfg.max_lag:
                    return False
        return True

    # ================================================================== generation
    def _append(self, tok):
        self._iid += 1
        self.tokens.append(tok)
        self.iids.append(self._iid)

    # ---- pipelined speculation ---------------------------------------------------------------
    # Positions and what may run on them (n = len(tokens), the released log):
    #   [0, n)            released: every slice, primaries and standbys
    #   [n, n + wconf)    confirmed by the last slice, not yet handed to the caller: primaries of
    #                     every slice but the last
    #   [n + wconf, ...)  guesses: primaries of every slice but the last.  A guess gets its own
    #                     input id.  If the last slice then produces the same token the entry
    #                     simply counts as confirmed (same id: the work done on it stands); if
    #                     not, every replica that was sent it is rolled back under a new sync
    #                     generation and the real token is appended under a NEW id.
    # The last slice only ever runs released positions, so each of its outputs is the token for
    # index n exactly, and nothing it computes can be wasted.  Standbys are fed released
    # positions only ("shadow on confirmed inputs"), and a step is hedged only once its
    # positions are released.
    def _mint(self):
        self._iid += 1
        return self._iid

    def _wlen(self):
        return len(self.tokens) + len(self.wtok)

    def _wt(self, lo, hi):
        n = len(self.tokens)
        return self.tokens[lo:hi] if hi <= n else self.tokens[lo:n] + self.wtok[max(0, lo - n):hi - n]

    def _wi(self, lo, hi):
        n = len(self.iids)
        return self.iids[lo:hi] if hi <= n else self.iids[lo:n] + self.wiid[max(0, lo - n):hi - n]

    def _owed(self, s, r):
        """Positions replica r of slice s must hold to count as caught up: a standby is never
        given more than the released log."""
        return s.done if r is s.primary else min(s.done, len(self.tokens))

    def _advance_spec(self):
        self._gen_live = True
        if time.time() - self._gen_exit > 0.05:
            self._last_conf = None          # the caller paused: that gap is not the chain's time
        try:
            self._pump(lambda: self.wconf > 0, what="token %d (speculation depth %d)" % (len(self.tokens), self.cfg.spec))
        finally:
            self._gen_live = False
            self._gen_exit = time.time()
        return self.wtok[0]

    def _spec_release(self):
        self.tokens.append(self.wtok.pop(0))
        self.iids.append(self.wiid.pop(0))
        self.wconf -= 1

    def _spec_reset(self):
        """Forget everything past the released log (a new turn, an edit)."""
        if self.wtok:
            self._spec_flush(len(self.tokens))
        self.wtok, self.wiid, self.wconf = [], [], 0
        self.hints.clear()

    def _spec_flush(self, q):
        """Positions >= q were computed on a wrong guess (or are being abandoned): drop them from
        the working log and roll back every replica that was sent any of them.  The rollback
        raises the replica's sync generation, so a reply from the abandoned branch that is still
        on its way carries an old tag and is ignored; it also names input ids that no step will
        ever wait for again."""
        n = len(self.tokens)
        del self.wtok[q - n:]
        del self.wiid[q - n:]
        self.wconf = min(self.wconf, len(self.wtok))
        for p in [p for p in self.calls if p + self.calls[p] > q]:
            del self.calls[p]
        for k in [k for k in self.hints if k > q]:
            del self.hints[k]
        now = time.time()
        for s in self.slices:
            if s.pending is not None and s.pending.pos + s.pending.T > q:
                self.stats["spec_wasted"] += 1
                s.pending = None
            if s.done > q:
                self.stats["spec_wasted"] += s.done - q
                s.done = q
            for p in [p for p in s.inp if p >= q]:
                del s.inp[p]
            for r in (s.primary, s.standby):
                if r is None or r.loading:
                    continue
                if not r.synced:
                    self._sync(r)           # mid-(re)sync: what it will report was matched against the old ids
                elif r.sent > q:
                    r.gen += 1
                    r.synced = False
                    r.asked = None
                    r.due = None
                    self._send(r, {"t": "rollback", "pos": q})
                    if s.idx == 0 and r is s.primary:
                        self._flush_t = now

    def _spec_out(self, p, tok):
        """The last slice produced `tok` for index p.pos + p.T.  Confirm or refute the guess."""
        idx = p.pos + p.T
        if idx != len(self.tokens) or self.wconf:
            return                          # a position repeated after a recovery: its token is already known
        now = time.time()
        kind = "none" if not self.wtok else ("hit" if self.wtok[0] == tok else "miss")
        if self._last_conf is not None:
            self.sp[self._last_conf[1] + "_n"] += 1
            self.sp[self._last_conf[1] + "_s"] += now - self._last_conf[0]
        self._last_conf = (now, kind)
        if self.wtok:
            hit = self.wtok[0] == tok
            self._sp_score(hit)
            if hit:
                self.stats["spec_hits"] += 1
                self.wconf = 1
                return
            self.stats["spec_misses"] += 1
            self._spec_flush(idx)
        elif not self._sp_on and self.cfg.spec_adapt:
            g = self._guess(idx)            # switched off: keep scoring the draft, feed nothing
            if g is not None:
                self.stats["spec_scored_off"] += 1
                self._sp_score(g == tok)
        self.wtok.append(tok)
        self.wiid.append(self._mint())
        self.wconf = 1

    def _hint_in(self, rep, h):
        s = rep.slice
        if s is None or rep is not s.primary or "at" not in h:
            return
        self.stats["spec_hints"] += 1
        self.hints[h["at"]] = h
        for k in [k for k in self.hints if k < len(self.tokens)]:
            del self.hints[k]

    def _hint_for(self, i):
        """A worker's proposal for index i, if it was made from what the working log now holds."""
        h = self.hints.get(i)
        if h is None or not h.get("ids"):
            return None
        if h.get("kind") == "mtp":          # made from the hidden state at i-2 and the token `cand` at i-1
            if i < 2 or self._wi(i - 2, i - 1) != [h.get("i1")] or self._wt(i - 1, i) != [h.get("cand")]:
                return None
        elif i < 1 or self._wi(i - 1, i) != [h.get("i1")]:
            return None                     # lens: made from this slice's output at i-1
        return h["ids"], h.get("lg")

    def _draft_pick(self, position, ids, logits):
        """Which of a draft's candidates to feed.  Greedy decoding: the most likely one.  A
        sampling coordinator overrides this with its own sampler for (seed, position)."""
        return int(ids[0])

    def _feedable(self, i, tok):
        """May `tok`, not yet released, be fed as position i?  Not past the end of the answer."""
        if tok in self.spec_stop:
            return False
        return self.spec_until is None or i + 1 < self.spec_until

    def _guess(self, i):
        g = self._hint_for(i) if self.cfg.spec_hint else None
        if g is None and self.draft is not None:
            g = self.draft(i, self.tokens + self.wtok)
        if g is None:
            return None
        if isinstance(g, (tuple, list)):
            ids, lg = g
            if len(ids) == 0:
                return None
            g = self._draft_pick(i, ids, lg) if lg is not None else int(ids[0])
        return int(g)

    def _spec_allowed(self, now):
        """New guesses only while every slice's primary is healthy and its owner is away: no
        guard stage above 0, nobody leaving, warned or suspected (speculation burns compute on
        a machine that is being asked to back off)."""
        if not self._sp_on or self.spec_hold or (self.draft is None and not self.cfg.spec_hint):
            return False
        if len(self.slices) < 2:
            return False                    # the last slice never runs a guess: nothing to gain
        for s in self.slices:
            P = s.primary
            if P is None or P.stage >= 1 or P.leaving or P.bye or s.suspect or self._warned(P, now):
                return False
        return True

    def _spec_plan(self):
        """Give every free slice its next step.  Runs from _maintain while generate() waits."""
        n = len(self.tokens)
        s0 = self.slices[0]
        W = n + len(self.wtok)
        if (s0.pending is None and s0.done >= W and len(self.wtok) - self.wconf < self._spec_depth()
                and (not self.wtok or self._feedable(W - 1, self.wtok[-1])) and self._spec_allowed(time.time())):
            g = self._guess(W)
            if g is not None and self._feedable(W, g):
                self.wtok.append(g)
                self.wiid.append(self._mint())
                self.stats["spec_guesses"] += 1
                W += 1
        last = len(self.slices) - 1
        for s in self.slices:
            if s.pending is not None:
                continue
            lo = s.done
            avail = W if s.idx == 0 else self.slices[s.idx - 1].done
            if s.idx == last:
                avail = min(avail, n)
            if lo >= avail:
                continue
            if lo < n:
                hi = min(avail, n)                      # released positions: one step, as without speculation
            else:
                if not self._feedable(lo, self.wtok[lo - n]):
                    continue
                hi = lo + 1                             # past the released log: one position per step
                self.stats["spec_fed"] += 1
            self.calls.setdefault(lo, hi - lo)
            s.pending = Pending(lo, hi - lo, self._wi(lo, hi))

    def _spec_depth(self):
        """How many guesses deep to go right now.  Cfg.spec exactly when the adaptive switch is
        off.  With it on: never deeper than there are slices to keep busy (slices - 1: deeper
        only wastes compute and makes a wrong guess wait for a step that will be thrown away),
        and only as deep as the whole run of guesses is still more likely right than wrong at
        the measured acceptance rate p:  p ** depth >= 1/2."""
        cfg = self.cfg
        if not cfg.spec_adapt:
            return cfg.spec
        d = max(1, min(cfg.spec, len(self.slices) - 1))
        if d > 1 and len(self._sp_hist) >= cfg.spec_min_n:
            p = sum(self._sp_hist) / float(len(self._sp_hist))
            k = 1
            while k < d and p ** (k + 1) >= 0.5:
                k += 1
            d = k
        return d

    def _sp_score(self, hit):
        self._sp_hist.append(1 if hit else 0)
        cfg = self.cfg
        if not cfg.spec_adapt or len(self._sp_hist) < cfg.spec_min_n:
            return
        rate = sum(self._sp_hist) / float(len(self._sp_hist))
        thr = self.spec_threshold()
        if self._sp_on and rate < thr:
            self._sp_on = False
            self.stats["spec_off"] += 1
            self._note("speculation off: %.0f%% of the last %d guesses were right, break-even is %.0f%%" % (
                rate * 100, len(self._sp_hist), thr * 100))
        elif not self._sp_on and rate >= thr + cfg.spec_hyst:
            self._sp_on = True
            self.stats["spec_on"] += 1
            self._note("speculation on again: %.0f%% of the last %d guesses were right" % (
                rate * 100, len(self._sp_hist)))

    def spec_threshold(self):
        """Acceptance rate below which speculation is switched off: the larger of the configured
        floor and the break-even of the timing model, from this coordinator's own counters
        (per-slice round trips as in timing(), and the measured wait for a rollback)."""
        return max(self.cfg.spec_min_accept, self.spec_numbers().get("break_even", 0.0))

    def spec_numbers(self):
        """The inputs and outputs of the break-even formula (ms; see ../SPECULATION.md):
            T0 = sum of the slices' round trips      time per token without speculation
            H  = time per token when every guess is right, at this depth (draft.spec_period)
            M  = measured time from a wrongly guessed token to the next token
            R  = M - T0: what a wrong guess costs beyond a plain step (rollbacks, and waiting
                 for steps on the wrong branch that were already running)
            a token costs  p * H + (1 - p) * (T0 + R),  so speculation gains when  p > R / (T0 - H + R)."""
        n_steps = [self.rt.get(s.idx, (0, 0.0)) for s in self.slices]
        out = dict(on=self._sp_on, recent=len(self._sp_hist),
                   recent_rate=(sum(self._sp_hist) / float(len(self._sp_hist))) if self._sp_hist else None,
                   depth_now=self._spec_depth() if self.slices else 0,
                   guesses=self.stats["spec_guesses"], hits=self.stats["spec_hits"],
                   misses=self.stats["spec_misses"], wasted_steps=self.stats["spec_wasted"])
        if any(k < 8 for k, _ in n_steps):
            return out
        key = tuple(k for k, _ in n_steps) + (self.sp["miss_n"],)
        if self._sp_thr[1] == key:
            return dict(out, **self._sp_thr[0])
        from .draft import spec_period
        rts = [sec / k * 1e3 for k, sec in n_steps]
        T0 = sum(rts)
        H = spec_period(rts, max(1, min(self.cfg.spec, len(rts) - 1)))
        sp = self.sp
        M = sp["miss_s"] / sp["miss_n"] * 1e3 if sp["miss_n"] >= 4 else None
        R = max(0.0, M - T0) if M is not None else 0.0
        m = dict(round_trips_ms=rts, T0_ms=T0, H_ms=H, rollback_ms=R, after_miss_ms=M,
                 after_hit_ms=sp["hit_s"] / sp["hit_n"] * 1e3 if sp["hit_n"] else None,
                 first_slice_rollback_ms=sp["rb_s"] / sp["rb_n"] * 1e3 if sp["rb_n"] else None,
                 break_even=(R / (T0 - H + R)) if T0 - H + R > 0 else 1.0)
        self._sp_thr = (m, key)
        return dict(out, **m)

    def _advance(self):
        pos = min(s.done for s in self.slices)
        T = len(self.tokens) - pos
        assert T >= 1
        self.calls.setdefault(pos, T)
        if self.cfg.direct:
            # one step for the whole chain: every slice is pending at once, the data flows from
            # worker to worker, and the token is taken when every slice has reported
            iids = self.iids[pos:pos + T]
            for s in self.slices:
                if s.done < pos + T:
                    s.pending = Pending(pos, T, iids)
            self._pump(lambda: all(s.pending is None for s in self.slices),
                       what="positions %d..%d (direct)" % (pos, pos + T))
            return self._next_tok
        for s in self.slices:
            if s.done >= pos + T:
                continue
            s.pending = Pending(pos, T, self.iids[pos:pos + T])
            self._pump(lambda: s.pending is None, what="slice %d positions %d..%d" % (s.idx, pos, pos + T))
        return self._next_tok

    def _want(self, s):
        if s.idx == len(self.slices) - 1:
            return "argmax"
        return "push" if self.cfg.direct else "hidden"

    def _dest(self, r):
        return [r.addr[0], r.addr[1], r.gen, r.device]

    def _route(self, s, p):
        """Source route for the step p, from the slice after s to the end of the chain.  A replica
        named here is assumed to receive the input from its upstream neighbour: it is marked as
        sent, and its primary as asked.  The route stops at the first slice whose primary cannot
        take a push right now; the coordinator drives that slice itself (see _feed)."""
        route = []
        end = p.pos + p.T
        for k in range(s.idx + 1, len(self.slices)):
            nx = self.slices[k]
            q = nx.pending
            if q is None or q.pos != p.pos or q.T != p.T:
                break
            hop = {"want": self._want(nx), "rcpt": bool(self.cfg.output_rule)}
            P, S = nx.primary, nx.standby
            ok = P is not None and P.synced and not P.loading and (P.sent == p.pos or P.sent >= end)
            if ok:
                hop["p"] = self._dest(P)
                P.sent = max(P.sent, end)
                P.asked = q.id
            if S is not None and S.fed and S.synced and not S.loading and S.sent == p.pos:
                hop["s"] = self._dest(S)
                S.sent = end
            route.append(hop)
            self.stats["routed"] += 1
            if not ok:
                break
        return route

    def _handoff(self, k, now):
        """Slice k-1 has reported the step done, so slice k's replicas should have their input:
        start the clocks that notice if they do not."""
        if k >= len(self.slices):
            return
        nx = self.slices[k]
        q, P = nx.pending, nx.primary
        if q is not None:
            q.t0 = now
            q.simple = q.T == 1 and P is not None and P.acked >= q.pos
        for r in (nx.primary, nx.standby):
            if r is not None and r.synced and r.due is None and (r.acked < r.sent or self._owes(r)):
                r.due = now

    def _owes(self, r):
        """A primary that was asked for the output of the step in flight and has not delivered.
        (It may hold the positions already, when a step is repeated: then only this tells.)"""
        s = r.slice
        return s is not None and r is s.primary and s.pending is not None and r.asked == s.pending.id

    def _rows(self, s, lo, hi):
        if s.idx == 0:
            return "tokens", np.asarray(self._wt(lo, hi), dtype=np.int64)
        return "hidden", np.stack([s.inp[p] for p in range(lo, hi)])

    def _accept(self, s, rep, h, payload):
        p = s.pending
        s.done = p.pos + p.T
        s.pending = None
        if s.suspect and rep is s.primary:
            s.suspect = False                           # it was only slow: the replacement stands down
            self.stats["false_suspicions"] += 1
        self.last_progress = time.time()
        e = self.rt.setdefault(s.idx, [0, 0.0])         # steps, seconds from asking to accepting
        e[0] += 1
        e[1] += self.last_progress - p.t0
        if s.idx == len(self.slices) - 1:
            self._next_tok = int(wire.unpack(h, payload)[-1])
            if self.cfg.spec:
                self._spec_out(p, self._next_tok)
        elif self.cfg.direct:
            self._handoff(s.idx + 1, self.last_progress)     # the data went worker to worker
        else:
            arr = wire.unpack(h, payload)
            nxt = self.slices[s.idx + 1]
            for k in range(p.T):
                nxt.inp[p.pos + k] = arr[k]
        if self.cfg.log == "neighbour" and s.idx > 0:
            for q in range(p.pos, p.pos + p.T):     # the upstream neighbour holds the copy that matters
                s.inp.pop(q, None)
        if rep is s.standby:
            self.stats["hedge_wins"] += 1
            self._promote(s, "hedge win")

    # ================================================================== event loop
    def _pump(self, cond, what="", hang=True):
        self.last_progress = time.time()
        while True:                         # what arrived while nobody was pumping is not silence:
            try:                            # read it before any timer looks at how long a replica has been quiet
                self._handle(self.q.get_nowait())
            except queue.Empty:
                break
        while True:
            if self.superseded:
                raise Superseded("a coordinator with a higher term has taken over (own term %d)" % self.term)
            now = time.time()
            due = self._timers(now)         # timers first: what they decide, _maintain acts on at once
            self._maintain()
            if cond():
                return
            try:
                ev = self.q.get(timeout=min(0.05, max(0.0005, due - now)))
            except queue.Empty:
                ev = None
            while ev is not None:
                self._handle(ev)
                try:
                    ev = self.q.get_nowait()
                except queue.Empty:
                    ev = None
            t = time.time()
            if t - now > 1.0:               # one round takes 50 ms: WE were not running (asleep, suspended), and
                self.last_progress = min(t, self.last_progress + (t - now) - 0.25)    # that is not a lack of progress
            if hang and t - self.last_progress > self.cfg.hang_s:
                raise Hang("no progress for %.0f s waiting for %s; layout=%s pool=%s lost=%s" % (
                    self.cfg.hang_s, what, [(s.idx, s.done, s.primary, s.standby) for s in self.slices],
                    self.pool, list(self.lost)))

    def _note(self, text):
        self.events.append((time.time(), text))
        if self.logf:
            self.logf(text)

    def _send(self, rep, hdr, payload=b"", expect=True):
        hdr["sid"] = self.sid
        hdr["epoch"] = self.epoch
        hdr["tag"] = rep.gen
        if expect:
            if rep.outstanding == 0:
                rep.wait_since = time.time()
            rep.outstanding += 1
        rep.conn.send(hdr, payload)

    def _pin(self, a):
        a = tuple(a)
        if len(a) > 2 and a[2]:
            self.pins[a[:2]] = a[2]
        return (a[0], a[1])

    def _need_pins(self, addrs):
        """Secure mode: no trust-on-first-answer.  Every address must name the device expected
        there (dev-id@host:port), unless cfg.trust_first says otherwise."""
        if self.sec is None or self.cfg.trust_first:
            return
        missing = ["%s:%d" % tuple(a) for a in addrs if tuple(a) not in self.pins]
        if missing:
            raise RuntimeError("secure mode: no device id given for %s. Write each worker as "
                               "device-id@host:port (ids: `swarmnet devices` on the founder), or pass "
                               "--trust-first-contact / Cfg(trust_first=True) to trust whichever "
                               "enrolled device answers first" % ", ".join(missing))

    def _dial(self, addr, timeout=3.0):
        if self.sec is None:
            return wire.connect(addr, timeout=timeout)
        return self.sec.connect(addr, expect=self.pins.get(tuple(addr)), timeout=timeout)

    def _peers(self):
        return sorted({r.device for r in self.by_conn.values() if r.ready and r.device})

    def _tell_peers(self):
        """Secure mode: tell every attached worker which devices belong to this conversation.
        A worker accepts pushes and serves pulls only for those."""
        if self.sec is None:
            return
        m = {"t": "peers", "peers": self._peers(), "coords": self.coords}
        for s in self.slices:
            for r in (s.primary, s.standby):
                if r is not None:
                    self._send(r, dict(m), expect=False)

    def _greet(self, addr, sock):
        conn = Conn(addr, sock, self.q)
        r = Rep(addr, conn)
        if self.sec is not None:
            from .secure import not_after
            r.device, r.serial = self.sec.peer(sock)
            r.not_after = not_after(sock)
        self.by_conn[conn] = r
        self.greeting.append(r)
        r.wait_since = time.time()
        r.outstanding = 1
        conn.send({"t": "hello", "v": wire.VERSION})

    def _connect_async(self, addr):
        if addr in self.connecting:
            return
        self.connecting.add(addr)

        def run():
            try:
                sock = self._dial(addr, timeout=2.0)
                self.q.put(("conn", addr, sock, None))
            except Exception as e:      # OSError, or swarmnet's Rejected / SwarmnetError
                self.q.put(("conn", addr, None, e))
        threading.Thread(target=run, daemon=True).start()

    def _known(self, addr):
        return any(r.addr == addr for r in self.by_conn.values())

    def _handle(self, ev):
        kind = ev[0]
        if kind == "add":
            addr = self._pin(ev[1])
            if self.sec is not None and not self.cfg.trust_first and addr not in self.pins:
                self.stats["rejected"] += 1
                self._note("refused %s:%d: no device id given for it (secure mode pins every worker)" % addr)
                return
            if not self._known(addr):
                self.lost.pop(addr, None)
                self._connect_async(addr)
            return
        if kind == "conn":
            _, addr, sock, err = ev
            self.connecting.discard(addr)
            if sock is None:
                refused = isinstance(err, ConnectionRefusedError) or "refused" in str(err).lower()
                if type(err).__name__ == "Rejected":
                    # TLS said no: not a member, revoked, or not the device pinned to this address
                    self.stats["rejected"] += 1
                    self._note("refused %s:%d: %s" % (addr[0], addr[1], err))
                    self.lost.pop(addr, None)
                elif refused:
                    self.lost.pop(addr, None)                # nobody listening: gone for good
                elif addr in self.lost:
                    self.lost[addr] = time.time() + self.cfg.rejoin_s
                return
            if self._known(addr):
                sock.close()
                return
            self.lost.pop(addr, None)
            self._greet(addr, sock)
            return
        rep = self.by_conn.get(ev[1])
        if rep is None:
            return                                           # a connection we already gave up on
        if kind == "eof":
            self.stats["eofs"] += 1
            self._drop(rep, "eof")
            return
        _, _, h, payload = ev
        t = h["t"]
        rep.last_heard = time.time()
        if t in REPLIES and not h.get("u"):
            rep.outstanding = max(0, rep.outstanding - 1)
            if rep.outstanding:
                rep.wait_since = rep.last_heard
        if t == "busy":
            return
        if t == "lists":                     # signed revocation / role lists passed on by a worker
            if self.sec is not None and self.sec.install_lists(h.get("crl"), h.get("roles")):
                self.stats["lists_in"] += 1
                self._crl_next = 0.0
            return
        if t == "rcpt":
            if h.get("tag") == rep.gen and rep.slice is not None:
                rep.rcpt = max(rep.rcpt, h["pos"] + h["T"])
            return
        if t in ("hello_ack", "hello_nak"):
            bad = wire.check_version(h.get("v"), "the worker at %s:%d" % rep.addr)
            if bad or t == "hello_nak":
                bad = bad or str(h.get("why"))
                self.stats["rejected"] += 1
                self.refused[rep.addr] = bad
                self._note("refused %s:%d: %s" % (rep.addr + (bad,)))
                self._forget(rep)
                return
            if self.sec is not None:
                # identity binding: the worker is whoever its certificate says, the address it
                # was reached at stays tied to that device, and a revoked device is not let back
                if h.get("device") != rep.device or rep.device in self.banned:
                    self.stats["rejected"] += 1
                    self._note("refused %s: identity %r does not match its certificate %r, or revoked" % (
                        rep.addr, h.get("device"), rep.device))
                    self._forget(rep)
                    return
                self.pins.setdefault(rep.addr, rep.device)
            rep.info = h
            rep.layers = h["layers"]
            rep.ready = True
            rep.floating = bool(h.get("floating", h["layers"] is None))
            rep.intake = h.get("intake", True)
            self._guard_update(rep, h.get("guard") or {})
            if rep in self.greeting:
                self.greeting.remove(rep)
                if h.get("leaving"):
                    self._forget(rep)
                elif rep.addr in self.holder_addrs:
                    rep.holder = True
                    self.holders.append(rep)
                    self._note("checkpoint holder %s:%d" % rep.addr)
                    self._ck_open()
                else:
                    self.pool.append(rep)
                    self._tell_peers()
                    self._ck_open()
            return
        if t == "guard":
            self._guard_msg(rep, h)
            return
        if t == "leaving":
            now = time.time()
            self.stats["warnings"] += 1
            rep.warn = (now + self.cfg.warn_hold_s, h.get("lead_s") or 0.0, h.get("confidence") or 0.0, h.get("cause"))
            self._note("leaving_soon from %s: lead %.0f s, confidence %.2f, %s" % (
                rep, rep.warn[1], rep.warn[2], rep.warn[3]))
            return
        if t == "goodbye" and h.get("stay"):
            # owner guard, stage 2: move the primary role away, the worker stays (as a standby)
            self.stats["goodbyes"] += 1
            if not self.cfg.goodbye:
                return
            rep.stage = max(rep.stage, 2)
            if rep.slice is not None and rep.slice.primary is rep:
                rep.bye = True
                self._note("goodbye (staying) from %s" % (rep,))
            else:
                rep.conn.send({"t": "bye_ack"})
            return
        if t == "goodbye":
            self.stats["goodbyes"] += 1
            if rep.slice is None:
                rep.conn.send({"t": "bye_ack"})
                self._forget(rep)
            elif self.cfg.goodbye:
                rep.leaving = True
                self._note("goodbye from %s" % (rep,))
            return
        if t == "stats_ack":
            rep.stats = h["stats"]
            return
        if rep.slice is None:
            if t == "load_ack":                              # a preload finished
                rep.loading = False
                if h.get("ok"):
                    rep.layers = h["layers"]
                    rep.info = dict(rep.info, replay_exact=h.get("replay_exact"))
            return
        if t == "load_ack":
            if h.get("ok") and h["layers"] != rep.slice.layers:
                return                                       # an earlier (pre)load for another slice
            if not h.get("ok"):
                if h.get("why") == "intake paused":
                    rep.intake = False
                    rep.loading = False
                    self._unattach(rep, "intake paused")
                    return
                self._drop(rep, "load refused")
                return
            rep.layers = h["layers"]
            rep.info = dict(rep.info, replay_exact=h.get("replay_exact"))
            rep.loading = False
            self.last_progress = time.time()
            self._sync(rep)
            return
        accept_stale = "accept_stale" in BUGS                # injected bug, tests only
        if h.get("tag") != rep.gen and not accept_stale:
            return                                           # answer to something from before the last resync
        if t == "hint":
            if h.get("epoch", 0) >= rep.fence:
                self._hint_in(rep, h)
            return
        if t in ("sync_ack", "rb_ack"):
            if self._flush_t is not None and rep.slice is self.slices[0] and rep is rep.slice.primary:
                self.sp["rb_n"] += 1        # how long a wrong guess kept the first slice from restarting
                self.sp["rb_s"] += time.time() - self._flush_t
                self._flush_t = None
            if h.get("was", 0) > h["len"]:
                # the worker really had to undo something (not just a no-op)
                k = "undo_by_snapshot" if h["len"] == min(h.get("keep", 0), h["was"]) else "undo_by_reset"
                self.stats[k] += 1
                if t == "sync_ack":
                    self.stats["stale_rejoins"] += 1     # a returning worker held state we had moved past
            if h.get("restored") is not None:
                good = h["restored"] >= 0 and h["len"] > 0
                self.stats["restores" if good else "restore_fallbacks"] += 1
                self.restores.append(dict(slice=rep.slice.idx, addr=rep.addr, len=h["len"], pos=h["restored"],
                                          tail=h.get("tail", 0), ms=h.get("restore_ms"), nbytes=h.get("restore_bytes")))
                self._note("%s restored from the holder: snapshot at %d + %d replayed, now holds %d of %d%s" % (
                    rep, h["restored"], h.get("tail", 0), h["len"], rep.slice.done,
                    "" if good else " (holder had nothing usable: full replay)"))
            rep.sent = rep.acked = rep.rcpt = h["len"]
            rep.synced = True
            rep.asked = None
            rep.due = None
            self.last_progress = time.time()
            return
        if t in ("nack", "stale"):
            if h.get("chk"):
                self._chk.pop(h["chk"], None)                # a spot check it could not answer: no harm
                return
            if t == "stale" and h.get("cur", 0) // TERM > self.term:
                self.superseded = True                       # fenced: _pump raises
                return
            self.stats["nacks"] += 1
            if h.get("why") == "intake paused":
                self.stats["intake_refused"] += 1
                rep.intake = False                           # owner guard: no new sessions there for now
                self._unattach(rep, "intake paused")
                return
            if rep.pull_src and str(h.get("why", "")).startswith("pull: source"):
                rep.bad_src.add(rep.pull_src)
            self._note("%s from %s: %s" % (t, rep, h.get("why", h.get("cur"))))
            self._sync(rep)
            return
        if t in ("ack", "out"):
            if h["epoch"] < rep.fence and not accept_stale and "no_fence_check" not in BUGS:
                self.stats["stale_replies"] += 1             # sent under an older layout: fenced off
                return
            if h.get("chk"):
                self._chk_reply(rep, h, payload)
                return
            if h["len"] > rep.acked:
                self.last_progress = time.time()
            rep.acked = h["len"]
            rep.rcpt = max(rep.rcpt, rep.acked)
            if rep.acked >= rep.sent and not (t == "ack" and self._owes(rep)):
                rep.due = None
            if rep.acked >= rep.slice.done:
                rep.caught = True
            if t == "out":
                s = rep.slice
                p = s.pending
                if p is None:
                    return
                if accept_stale:
                    ok = h.get("pos") == p.pos
                else:
                    ok = (h.get("pos") == p.pos and h.get("T") == p.T and h.get("i0") == p.iids[0]
                          and h.get("i1") == p.iids[-1] and h.get("want") == self._want(s))
                if ok:
                    self.accept_pos = p.pos + p.T        # index of the token this output predicts
                    self._accept(s, rep, h, payload)

    def _timers(self, now):
        cfg = self.cfg
        nxt = now + 0.05
        for s in self.slices:
            p, P = s.pending, s.primary
            # With speculation a primary is often waiting to acknowledge a rollback (a wrong guess)
            # when the next step for it already exists; if it stalls right there it has not been
            # asked for that step yet, and the step is hedged all the same.
            rb_wait = bool(cfg.spec) and P is not None and not P.synced and not P.loading
            if cfg.hedge and p is not None and not p.hedged and P is not None and (P.asked == p.id or rb_wait) and (
                    not cfg.direct or s.idx == 0 or self.slices[s.idx - 1].done >= p.pos + p.T) and (
                    p.pos + p.T <= len(self.tokens)):       # never a step on unreleased (guessed) input
                if p.simple and not rb_wait:
                    due = p.t0 + cfg.hedge_ms / 1e3
                else:
                    due = max(p.t0, P.last_heard) + max(cfg.hedge_ms, cfg.long_ms) / 1e3
                if now >= due:
                    p.hedged = True
                    p.hedge_t = now
                    self.stats["hedges"] += 1
                else:
                    nxt = min(nxt, due)
            if cfg.suspect_ms and p is not None and not p.suspected and P is not None and P.asked == p.id:
                due = max(p.t0, P.last_heard) + cfg.suspect_ms / 1e3
                if now >= due:
                    p.suspected = True
                    s.suspect = True
                    self.stats["suspicions"] += 1
                    self._note("slice %d: step overdue by %.0f ms, preparing a replacement" % (s.idx, cfg.suspect_ms))
                else:
                    nxt = min(nxt, due)
            for r in (s.primary, s.standby):
                if r is not None and r.due is not None:
                    # direct mode: named in a route, upstream finished, still nothing from it
                    if (r.acked >= r.sent and not self._owes(r)) or not r.synced:
                        r.due = None
                    else:
                        due = max(r.due, r.last_heard) + cfg.ensure_ms / 1e3
                        if now >= due:
                            self.stats["ensures"] += 1
                            since, quiet = r.due, r.outstanding == 0
                            self._sync(r)
                            if quiet:
                                r.wait_since = since     # the silence detector counts from the push
                        else:
                            nxt = min(nxt, due)
                if r is not None and r.outstanding > 0:
                    due = max(r.wait_since, r.last_heard) + cfg.detect_ms / 1e3
                    if now >= due:
                        self._drop(r, "silent for %.0f ms" % cfg.detect_ms)
                    else:
                        nxt = min(nxt, due)
        for r in list(self.greeting):
            if now - r.wait_since > cfg.hello_s:
                self._drop(r, "no hello")
        if self.sec is not None and now >= self._crl_next:
            self._crl_next = now + cfg.crl_check_s
            self._check_revoked()
        if cfg.rejoin_s:
            for addr, when in list(self.lost.items()):
                if now >= when:
                    self.lost[addr] = now + cfg.rejoin_s
                    self._connect_async(addr)
        return nxt

    # ================================================================== layout
    def _candidates(self, s):
        """Pool workers that may be attached to slice s: holding its layers, or a floating spare
        (which loads them).  Not one whose owner guard has paused intake or told it to yield."""
        return [r for r in self.pool if r.ready and not r.leaving and r.intake and r.stage == 0 and not r.loading
                and (r.layers == s.layers or r.floating)]

    def _take(self, s, spare_ok=True):
        c = [r for r in self._candidates(s) if spare_ok or r.layers == s.layers]
        if not c:
            return None
        # a worker that already holds the slice first; then the one its guard calls safest
        c.sort(key=lambda r: (r.layers != s.layers, r.safe_now is False, r.risk or 0.0))
        self.pool.remove(c[0])
        return c[0]

    # ---- owner guard -------------------------------------------------------------------------
    def _guard_update(self, rep, g):
        for k in ("stage", "risk", "safe_now", "budget"):
            if g.get(k) is not None:
                setattr(rep, k, g[k])

    def _guard_msg(self, rep, h):
        was = rep.stage
        self._guard_update(rep, h)
        rep.intake = h.get("intake", rep.intake)
        if rep.stage != was:
            self._note("guard: %s stage %d -> %d" % (rep, was, rep.stage))
        if "layers" in h and h["layers"] != rep.layers and not rep.loading:
            if h["layers"] is None:
                # unloaded (stage 3): its weights and sessions are gone, the process is not
                self.stats["unloads"] += 1
                rep.layers = None
                if rep.slice is not None:
                    self._unattach(rep, "unloaded its weights")
            else:
                rep.layers = h["layers"]

    def _warned(self, rep, now):
        return rep.warn is not None and now < rep.warn[0]

    def _yielding(self, rep, now):
        """This worker should not be primary if it can be avoided: its guard is at stage 2 or
        above, it said goodbye (staying), or a confident leaving_soon arrived."""
        if rep.stage >= 2 or rep.bye:
            return True
        w = rep.warn
        return w is not None and now < w[0] and w[2] >= self.cfg.leave_conf and w[1] <= self.cfg.leave_lead_s

    def _risk(self, rep, now):
        return (rep.risk or 0.0) + (1.0 if self._warned(rep, now) else 0.0)

    def _risk_target(self, now):
        """Without dedicated standbys: the slice the shared replica should shadow, or None."""
        cfg = self.cfg
        if cfg.shadow or not cfg.risk_shadow:
            return None
        cur = [s for s in self.slices if s.standby is not None and s.standby.for_risk and s.primary is not None]
        best = None
        for s in self.slices:
            if s.primary is not None and (best is None or self._risk(s.primary, now) > self._risk(best.primary, now)):
                best = s
        if best is None or self._risk(best.primary, now) < cfg.risk_min:
            return None
        if cur and cur[0] is not best:
            if self._risk(best.primary, now) < self._risk(cur[0].primary, now) + cfg.risk_margin:
                return cur[0]                        # not enough riskier to be worth moving for
        return best

    def _unattach(self, rep, why):
        """Take a replica off its slice and put it back in the pool (its connection stays)."""
        s = rep.slice
        if s is None:
            return
        self._note("unattach %s: %s" % (rep, why))
        if s.primary is rep:
            s.primary = None
        if s.standby is rep:
            s.standby = None
        rep.slice = rep.role = None
        rep.gen += 1
        rep.outstanding = 0
        rep.asked = rep.due = None
        rep.synced = rep.loading = rep.fed = rep.for_risk = rep.for_suspect = False
        if rep.bye:
            rep.bye = False
            rep.conn.send({"t": "bye_ack"})
        rep.conn.send({"t": "drop", "sid": self.sid})
        if rep not in self.pool:
            self.pool.append(rep)

    def _attach(self, rep, s, role):
        self.epoch += 1
        self.stats["attaches"] += 1
        rep.slice, rep.role = s, role
        rep.fence = self.epoch
        rep.asked = None
        rep.due = None
        rep.bad_src = set()
        rep.fed = False
        rep.synced = False
        rep.caught = False
        rep.replayed = False
        if role == "primary":
            s.primary = rep
            if s.pending:
                s.pending.t0 = time.time()
                s.pending.simple = False
        else:
            s.standby = rep
        self._ck_open()             # (secure mode: the holder learns the new device may read / write)
        self._note("attach %s as %s of slice %d%s (epoch %d)" % (
            rep.addr, role, s.idx, " [spare: load]" if rep.layers != s.layers else "", self.epoch))
        if rep.layers != s.layers:
            rep.loading = True
            self._send(rep, {"t": "load", "layers": s.layers})
        else:
            self._sync(rep)

    def _sync(self, rep):
        rep.gen += 1
        rep.synced = False
        rep.asked = None
        rep.due = None
        self.stats["resyncs"] += 1
        self._send(rep, self._sync_msg(rep))

    def _sync_msg(self, rep=None):
        m = {"t": "sync", "iids": self.iids + self.wiid if self.wiid else self.iids}
        if self.sec is not None:
            m["peers"], m["coords"] = self._peers(), self.coords
        H = self._holder_for(rep.slice) if rep is not None and rep.slice is not None else None
        if H is not None:
            # a replica that holds nothing first asks the holder for the snapshot and the log after it
            m["ck"] = {"src": [H.addr[0], H.addr[1], H.device], "slice": rep.slice.idx, "tail": self.cfg.ck_tail,
                       "timeout": self.cfg.ck_timeout_s}
        return m

    # ---- checkpoint holders ----------------------------------------------------------------
    def _holder_for(self, s):
        if not self.cfg.checkpoint or not self.holders:
            return None
        return self.holders[s.idx % len(self.holders)]

    def _ck_hdr(self, s, live):
        H = self._holder_for(s)
        if H is None:
            return None
        return {"dst": [H.addr[0], H.addr[1], H.device], "n": self.cfg.checkpoint, "slice": s.idx, "live": live}

    def _ck_open(self):
        """Tell each holder which slices it holds for this conversation and (secure mode) which
        devices may write to and read from that record."""
        if not self.cfg.checkpoint:
            return
        for s in self.slices:
            H = self._holder_for(s)
            if H is not None:
                H.conn.send({"t": "ck_open", "sid": self.sid, "slice": s.idx, "peers": self._peers(),
                             "coords": self.coords})

    def _preload(self, now):
        """cfg.preload: an idle floating spare loads the weights of the slice whose primary is
        ranked riskiest (ties: the first), so a failure there costs no load time."""
        spares = [r for r in self.pool if r.floating and r.ready and not r.loading and r.stage == 0 and r.intake]
        cands = [s for s in self.slices if s.primary is not None]
        if not spares or not cands:
            return
        best = max(cands, key=lambda s: (self._risk(s.primary, now), -s.idx))
        r = spares[0]
        if r.layers != best.layers:
            r.loading = True
            self.stats["preloads"] += 1
            self._note("preload: spare %s:%d loads slice %d" % (r.addr + (best.idx,)))
            r.conn.send({"t": "load", "layers": best.layers})

    def _check_revoked(self):
        """Revocation and expiry do not close connections that are already open.  Drop every
        worker whose certificate has expired (it is dialled again: a worker that renewed in time
        comes straight back, with its conversation state) and, when the revocation list on disk
        changes, every worker whose certificate is on it.  A changed list (revocations or roles)
        is pushed to every connected worker at once, so they need not wait for their own fetch."""
        now = time.time()
        for r in list(self.by_conn.values()):
            if r.not_after is not None and now > r.not_after:
                self.stats["expired"] += 1
                self._drop(r, "its certificate expired (reconnecting)")
        try:
            bad = self.sec.revoked_if_changed()
            self.sec.roles._refresh()
        except Exception as e:
            self._note("could not read the revocation list: %s" % e)
            return
        if bad is not None or self.sec.roles.version != self._roles_seen:
            self._roles_seen = self.sec.roles.version
            try:
                crl, roles = self.sec.lists()
                for r in list(self.by_conn.values()):
                    r.conn.send({"t": "lists", "crl": crl, "roles": roles})
                    self.stats["lists_pushed"] += 1
            except Exception as e:
                self._note("could not push the lists: %s" % e)
        if not bad:
            return
        hit = [r for r in list(self.by_conn.values()) if r.serial in bad]
        for r in hit:
            self.banned.add(r.device)
            self.stats["revoked"] += 1
            self._note("drop %s: certificate of %s revoked" % (r, r.device))
            self._forget(r)                 # not put in `lost`: it is not retried
        if hit:
            self._tell_peers()

    def _promote(self, s, why):
        S, P = s.standby, s.primary
        self.epoch += 1
        self.stats["promotions"] += 1
        s.primary = S
        S.role = "primary"
        S.for_risk = S.for_suspect = False
        s.suspect = False
        S.fence = self.epoch
        S.asked = None
        self._send(S, {"t": "role", "role": "primary"})
        s.standby = None
        if P is not None:
            if P.leaving:
                self._release(P)
            else:
                s.standby = P
                P.role = "standby"
                P.fence = self.epoch
                P.asked = None
                P.for_risk = False
                self._send(P, {"t": "role", "role": "standby"})
                if P.bye:                       # goodbye-but-stay: the hand-off it asked for is done
                    P.bye = False
                    P.conn.send({"t": "bye_ack"})
        if s.pending:
            s.pending.t0 = time.time()
            s.pending.simple = False
            s.pending.hedged = False
        self._note("promote %s to primary of slice %d: %s (epoch %d)" % (S.addr, s.idx, why, self.epoch))

    def _detach(self, rep):
        s = rep.slice
        if s is not None:
            if s.primary is rep:
                s.primary = None
            if s.standby is rep:
                s.standby = None
        rep.slice = None
        if rep in self.holders:
            self.holders.remove(rep)
            self._note("checkpoint holder %s:%d lost" % rep.addr)
            self._ck_open()                     # the slices it held move to the holders that are left
        if rep in self.pool:
            self.pool.remove(rep)
        if rep in self.greeting:
            self.greeting.remove(rep)
        self.by_conn.pop(rep.conn, None)

    def _forget(self, rep):
        self._detach(rep)
        rep.conn.close()

    def _release(self, rep):
        """A worker that said goodbye and is no longer needed: let it go."""
        self._note("release %s" % (rep,))
        rep.conn.send({"t": "bye_ack"})
        self._forget(rep)

    def _drop(self, rep, why):
        self.stats["drops"] += 1
        self._note("drop %s: %s" % (rep, why))
        self._forget(rep)
        self.lost[rep.addr] = time.time() + (self.cfg.rejoin_s or 1e9)

    def _maintain(self):
        cfg = self.cfg
        now = time.time()
        risky = self._risk_target(now)
        if cfg.spec and self._gen_live and self.slices and not self.superseded:
            self._spec_plan()
        for s in self.slices:
            if s.standby is not None and s.standby.leaving:
                self._release(s.standby)
            if s.primary is None:
                if s.standby is not None:
                    self._promote(s, "primary lost")
                else:
                    r = self._take(s)
                    if r is not None:
                        self._attach(r, s, "primary")
            P = s.primary
            if P is None:
                continue
            going = P.leaving or self._yielding(P, now)          # the primary role should move away
            if s.suspect and s.pending is None:
                s.suspect = False
            planned = going or self._warned(P, now) or s is risky or s.suspect
            want_standby = cfg.shadow or planned or (s.pending is not None and s.pending.hedged)
            S = s.standby
            if S is not None and S.for_suspect and not s.suspect and not want_standby:
                self._unattach(S, "the primary answered: stand down")
                S = None
            if S is not None and S.for_risk and not want_standby:
                self._unattach(S, "no longer the riskiest slice")    # the shared replica is free again
                self.stats["risk_moves"] += 1
                S = None
            if S is not None and want_standby and self._yielding(S, now):
                # the standby seat is held by a worker that is itself on its way out: swap it for a
                # healthy one if there is one
                r = self._take(s, spare_ok=cfg.shadow or planned)
                if r is not None:
                    self._unattach(S, "yielding standby replaced")
                    self._attach(r, s, "standby")
                    r.for_risk = not cfg.shadow and not P.leaving
            if s.standby is None and want_standby:
                # a hedge alone never claims the floating spare: a mere stall would bind the one
                # spare to this slice and leave nothing for a slice that really loses its replica
                r = self._take(s, spare_ok=cfg.shadow or planned)
                if r is not None:
                    self._attach(r, s, "standby")
                    r.for_suspect = s.suspect and not (going or self._warned(P, now) or s is risky)
                    r.for_risk = not cfg.shadow and planned and not P.leaving and not r.for_suspect
            S = s.standby
            if S is not None:
                S.fed = bool(want_standby)
                if going and S.synced and not S.loading and S.acked >= self._owed(s, S) and not self._yielding(S, now):
                    if not P.leaving:
                        self.stats["planned_handoffs"] += 1
                    self._promote(s, "goodbye handoff")
            for r in (s.primary, s.standby):
                if r is not None:
                    self._feed(r, s)
        if cfg.preload and all(s.primary is not None for s in self.slices):
            self._preload(now)                  # only while nothing is waiting for the spare

    def _source(self, i, b, rep):
        up = self.slices[i]
        cands = [r for r in (up.primary, up.standby)
                 if r is not None and r.synced and not r.loading and r.acked >= b]
        for r in cands:
            if r.addr not in rep.bad_src:
                return r
        if cands:
            rep.bad_src.clear()
        return None

    def _feed(self, rep, s):
        if not rep.synced or rep.loading:
            return
        is_p = rep is s.primary
        if not (is_p or rep.fed):
            return
        cfg = self.cfg
        direct = cfg.direct
        conf = max(0, len(self.tokens) - cfg.window)
        owed = self._owed(s, rep)
        hint = self._hint_hdr(s) if is_p and cfg.spec_hint else {}
        if rep.sent < owed:                         # replay what it is missing
            a, b = rep.sent, owed
            if (cfg.log == "coord" and not direct) or s.idx == 0:
                # A short catch-up is replayed as the very calls the primary received (exact on an
                # engine whose batched forward differs from token-by-token); a long one in batches.
                cuts, lo = [], a
                while lo < b and len(cuts) <= cfg.replay_exact_max:
                    T = self.calls.get(lo)
                    if not T or lo + T > b:
                        cuts = None
                        break
                    cuts.append((lo, lo + T))
                    lo += T
                if cuts is None or lo < b:
                    cuts = [(lo, min(b, lo + cfg.replay_chunk)) for lo in range(a, b, cfg.replay_chunk)]
                    rep.replayed = True
                    self.stats["batch_replays"] += 1
                else:
                    self.stats["exact_replays"] += 1
                ck = self._ck_hdr(s, False) if is_p else None
                for lo, hi in cuts:
                    kind, x = self._rows(s, lo, hi)
                    meta, payload = wire.pack(x)
                    self._send(rep, dict({"t": "fwd", "pos": lo, "T": hi - lo, "iids": self._wi(lo, hi),
                                          "kind": kind, "conf": conf, "rcpt": cfg.output_rule,
                                          "dm": direct, "ck": ck}, **dict(meta, **self._hint_tok(hint, lo, hi))),
                               payload)
                self.stats["replayed"] += b - a
            else:
                src = self._source(s.idx - 1, b, rep)
                if src is None:
                    return                          # upstream has to be whole first
                rep.pull_src = src.addr
                self._send(rep, {"t": "pull", "a": a, "b": b, "iids": self._wi(a, b), "dm": direct,
                                 "src": [src.addr[0], src.addr[1], src.device], "timeout": cfg.pull_timeout})
                self.stats["pulled"] += b - a
                rep.replayed = True
            rep.sent = b
        p = s.pending
        if p is None:
            return
        wanted = is_p or p.hedged
        end = p.pos + p.T
        if not is_p and end > len(self.tokens):
            return                  # a standby is never given an unreleased (possibly guessed) position
        if p.pos < rep.sent < end:
            rep.sent = p.pos        # holds part of the step (only after a coordinator take-over): send
                                    # all of it, the worker skips the positions it already has
        if direct and s.idx > 0:
            # Normally the upstream primary pushes the step here and nothing is sent at all.  The
            # coordinator steps in when this replica was not in the route (sent == p.pos) or has
            # the input but was never asked for the output (promotion, hedge): once the upstream
            # slice has the positions, tell the replica to make sure it holds them (pulling what
            # is missing from the upstream buffer) and, if wanted, to deliver along a new route.
            need_in = rep.sent == p.pos
            need_out = rep.sent >= end and wanted and rep.asked != p.id
            if not (need_in or need_out) or self.slices[s.idx - 1].done < end:
                return
            src = self._source(s.idx - 1, end, rep)
            if src is None:
                return
            rep.pull_src = src.addr
            m = {"t": "pull", "a": p.pos, "b": end, "iids": p.iids, "dm": True, "conf": conf,
                 "src": [src.addr[0], src.addr[1], src.device], "timeout": cfg.pull_timeout}
            if wanted:
                m["want"] = self._want(s)
                m["route"] = self._route(s, p)
                rep.asked = p.id
            self._send(rep, m)
            if need_in:
                self.stats["pulled"] += p.T
            rep.sent = max(rep.sent, end)
            if is_p:
                p.t0 = time.time()
                p.simple = False
            return
        if rep.sent == p.pos:
            kind, x = self._rows(s, p.pos, end)
            meta, payload = wire.pack(x)
            m = dict({"t": "fwd", "pos": p.pos, "T": p.T, "iids": p.iids, "kind": kind, "conf": conf,
                      "rcpt": cfg.output_rule and not is_p, "dm": direct,
                      "want": self._want(s) if wanted else None,
                      "ck": self._ck_hdr(s, True) if is_p else None},
                     **dict(meta, **dict(hint, **self._hint_tok(hint, p.pos, end))))
            if direct and wanted:
                m["route"] = self._route(s, p)
            self._send(rep, m, payload)
            if is_p:
                p.t0 = time.time()
                p.simple = p.T == 1 and rep.acked == p.pos
            rep.sent = end
            if wanted:
                rep.asked = p.id
        elif rep.sent >= end and wanted and rep.asked != p.id:
            # it already has the input (it was fed as a shadow): just ask for the output
            m = {"t": "get", "pos": p.pos, "T": p.T, "iids": p.iids, "want": self._want(s), "dm": direct}
            if direct:
                m["route"] = self._route(s, p)
            self._send(rep, m)
            rep.asked = p.id
            if is_p:
                p.t0 = time.time()
                p.simple = p.T == 1

    def _hint_hdr(self, s):
        """What to add to a forward message so the worker also proposes a token (Cfg.spec_hint):
        "lens" asks slice 0, "mtp" asks the last slice."""
        how = self.cfg.spec_hint
        if not self.cfg.spec or len(self.slices) < 2:
            return {}
        if (how == "lens" and s.idx == 0) or (how == "mtp" and s.idx == len(self.slices) - 1):
            caps = (s.primary.info.get("draft") or {}) if s.primary is not None else {}
            if caps.get(how):               # only a worker whose engine says it can
                return {"dn": int(self.cfg.spec_k), "dnk": how}
        return {}

    def _hint_tok(self, hint, lo, hi):
        """The multi-token head needs the token AT each position next to the hidden state."""
        if hint.get("dnk") != "mtp":
            return {}
        return {"tok": [int(t) for t in self._wt(lo, hi)]}
