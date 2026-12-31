"""Moving a few layers between neighbouring Macs: the part every engine shares.

Used by StandInEngine (engine.py) and by the MLX engine (engines/mlx_engine.py), so that a
protocol tested on the stand-in runs the same transaction code as a real Mac.  The hand-over
between two Macs is described in optimizer/RESLICE.md; no networking here.

    plan   = eng.prepare_reslice(a, b, order="auto", room_bytes=None)
                    loads and checks the added layers.  The old slice keeps serving (unless
                    plan.order == "free_first").  Raises ResliceFailed with the old slice intact.
    blob   = giver.export_layers(session, lo, hi, pos, tag, rollback_to=None)
                    the state of layers [lo, hi) of one conversation at exactly `pos` positions.
    eng.stage_session(plan, session, [blob, ...], tag, rollback_to=None)
                    checks and decodes the state; changes nothing in the session.
                    unstage_session(plan, session) leaves a conversation out again.
    report = eng.commit_reslice(plan, epoch)    the switch: reference assignments only.
    eng.abort_reslice(plan)                 forget the plan; the old slice stays.

    report = eng.reslice(a, b, sessions=[(session, [blobs], tag), ...], ...)
                    all of the above in one call.

tag is state_tag(conversation, epoch, tokens) and is never optional: it is what keeps the state of
one conversation out of another.  It is checked at export, stage and commit, against the session
too: set session.conversation when the session is created, or none of these calls accepts it.

After a commit, a session that was not staged is refused with StaleSession: discard and replay it.
"""
import hashlib
import json
import re
import struct
import threading
import time
import traceback

import numpy as np

MAGIC = b"SWLS"
STATE_VERSION = 1
MAX_HEADER = 1 << 18          # bytes of JSON
MAX_TAG = 256                 # characters
MAX_SNAPSHOTS = 16            # rollback snapshots per hand-over, besides the state at pos itself
MAX_BLOB = 1 << 33            # nothing larger is looked at, whatever the slice would allow
PARTS = ("embed", "norm", "head")
_PRE = struct.Struct("<4sHI")
_DTYPES = {"f2": "<f2", "f4": "<f4", "f8": "<f8", "bf16": "<u2"}     # bf16 travels as its raw 16 bits


class ResliceFailed(RuntimeError):
    """The slice did not change: the old one is in place and usable."""


class NoRoom(ResliceFailed):
    """Refused before touching anything: the added layers do not fit in room_bytes."""


class StateRefused(ValueError):
    """State bytes were not accepted.  Nothing was changed."""


class StateNoRoom(StateRefused, NoRoom):
    """Accepting this conversation's state would go over room_bytes.  Nothing was changed."""


class StaleSession(RuntimeError):
    """The session was not carried through a reslice; discard it and replay."""


class SliceDown(RuntimeError):
    """free_first is between freeing and committing: this engine cannot run its layers now."""


class SliceLost(RuntimeError):
    """free_first failed AND the freed layers could not be loaded again.  abort_reslice(plan)
    tries again; otherwise build a new engine."""


def state_tag(conversation, epoch, tokens):
    """A tag both sides can compute: which conversation, for which cut, after which exact tokens."""
    conversation = "" if conversation is None else str(conversation)
    if not conversation.strip() or len(conversation) > MAX_TAG - 80 or int(epoch) < 0:
        raise ValueError("a tag needs a conversation (1 to %d characters) and an epoch >= 0" % (MAX_TAG - 80))
    h = hashlib.sha256(b"".join(struct.pack("<q", int(t)) for t in tokens)).hexdigest()
    return "%s/%d/%d/%s" % (conversation, int(epoch), len(tokens), h[:32])


_TAG = re.compile(r"(.*)/(0|[1-9][0-9]*)/(0|[1-9][0-9]*)/[0-9a-f]{32}", re.DOTALL)


def parse_tag(tag, pos):
    """-> (conversation, epoch), or ValueError unless this is a state_tag for exactly `pos` tokens."""
    m = _TAG.fullmatch(tag) if isinstance(tag, str) and len(tag) <= MAX_TAG else None
    if m is None or not m.group(1).strip():
        raise ValueError("the tag must be state_tag(conversation, epoch, tokens)")
    if int(m.group(3)) != pos:
        raise ValueError("the tag is for %s tokens but the state is at %d" % (m.group(3), pos))
    return m.group(1), int(m.group(2))


# ------------------------------------------------------------------ the byte format
#
#   "SWLS" | u16 version | u32 header length | header (canonical JSON) | arrays | sha256
#
# Per layer the header states a weights fingerprint and dtype + shape of its arrays:
# "kv" grows with the position (-1 marks that axis), "rec" is overwritten every token.
# Arrays, layer by layer: each kv array, then the rec arrays at every position of "at", then
# those at "pos".  The receiver knows what it must get, so it compares the header byte for byte
# with the one it would write itself; no size used here is taken from the sender.

def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _header(ident, lo, hi, pos, tag, at, layers):
    return dict(engine=ident["engine"], model=ident["model"], n_layers=ident["n_layers"],
                lo=lo, hi=hi, pos=pos, tag=tag, at=list(at),
                layers=[dict(fp=x["fp"], kv=[list(s) for s in x["kv"]], rec=[list(s) for s in x["rec"]])
                        for x in layers])


def _nbytes(spec, pos):
    dt, shape = spec
    n = np.dtype(_DTYPES[dt]).itemsize
    for d in shape:
        n *= pos if d == -1 else d
    return n


def _payload_nbytes(layers, pos, n_at):
    return sum(sum(_nbytes(s, pos) for s in x["kv"]) + (n_at + 1) * sum(_nbytes(s, pos) for s in x["rec"])
               for x in layers)


def _spec(arr, tag, grow=None):
    return [tag, [-1 if i == grow else int(d) for i, d in enumerate(arr.shape)]]


def encode_state(ident, lo, hi, pos, tag, at, layers, states):
    """layers: [{"fp","kv","rec"}]; states: [{"kv": [arrays], "rec": {q: [arrays]}}], numpy."""
    parse_tag(tag, pos)
    head = _canon(_header(ident, lo, hi, pos, tag, at, layers))
    if len(head) > MAX_HEADER:
        raise ValueError("header too large")
    parts = [_PRE.pack(MAGIC, STATE_VERSION, len(head)), head]

    def put(spec, arr):
        dt, shape = spec
        want = tuple(pos if d == -1 else d for d in shape)
        arr = np.ascontiguousarray(arr)
        if arr.shape != want or arr.dtype != np.dtype(_DTYPES[dt]):
            raise ValueError("state array is %s %s, expected %s %s" % (arr.dtype, arr.shape, dt, want))
        parts.append(arr.tobytes())
    for lay, st in zip(layers, states):
        for s, arr in zip(lay["kv"], st["kv"]):
            put(s, arr)
        if lay["rec"]:
            for q in list(at) + [pos]:
                for s, arr in zip(lay["rec"], st["rec"][q]):
                    put(s, arr)
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    parts.append(h.digest())
    return b"".join(parts)


def max_snapshots(pos, rollback_to=None):
    """How many rollback snapshots an honest export with this rollback_to can hold: those above
    it, and one at or below it."""
    return MAX_SNAPSHOTS if rollback_to is None else max(0, min(MAX_SNAPSHOTS, pos - int(rollback_to)))


def _view(blob):
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise StateRefused("state is not bytes")
    try:
        return memoryview(blob).cast("B").toreadonly()
    except TypeError:
        raise StateRefused("state is not a plain run of bytes") from None


def decode_state(blob, ident, pos, tag, allowed, rollback_to=None):
    """Bytes from another machine -> (lo, hi, at, [{"kv","rec"}]) or StateRefused.
    allowed: {layer: {"fp","kv","rec"}}, what THIS engine expects for each layer it is adding.
    The arrays returned are views of `blob`: besides the header nothing is copied."""
    try:
        parse_tag(tag, pos)
    except ValueError as e:
        raise StateRefused(str(e)) from None
    blob = _view(blob)
    size = blob.nbytes
    limit = min(MAX_BLOB, state_limit(allowed.values(), pos, rollback_to))
    if size > limit:
        raise StateRefused("state is %d bytes; at most %d are possible here" % (size, limit))
    if size < _PRE.size + 32:
        raise StateRefused("state is cut short")
    magic, ver, hlen = _PRE.unpack_from(blob)
    if magic != MAGIC:
        raise StateRefused("not layer state")
    if ver != STATE_VERSION:
        raise StateRefused("state format version %d, this side speaks %d" % (ver, STATE_VERSION))
    if hlen > MAX_HEADER or _PRE.size + hlen + 32 > size:
        raise StateRefused("implausible header length")
    raw = bytes(blob[_PRE.size:_PRE.size + hlen])
    try:
        h = json.loads(raw.decode("ascii"))
        lo, hi, at = h["lo"], h["hi"], h["at"]
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise StateRefused("unreadable header (%s)" % type(e).__name__) from None
    if type(lo) is not int or type(hi) is not int or not (lo < hi and hi - lo <= len(allowed)) \
            or any(i not in allowed for i in range(lo, hi)):
        raise StateRefused("state is for layers this side is not adding")
    if type(at) is not list or len(at) > MAX_SNAPSHOTS or any(type(q) is not int for q in at) \
            or any(not 0 < q < pos for q in at) or any(x >= y for x, y in zip(at, at[1:])):
        raise StateRefused("bad list of snapshot positions")
    if len(at) > max_snapshots(pos, rollback_to) or (rollback_to is not None and sum(q <= rollback_to for q in at) > 1):
        raise StateRefused("more snapshots than were asked for")
    layers = [allowed[i] for i in range(lo, hi)]
    if at and not any(x["rec"] for x in layers):
        raise StateRefused("snapshots for layers that have none")
    want = _header(ident, lo, hi, pos, tag, at, layers)
    if raw != _canon(want):
        diff = [k for k in want if h.get(k) != want[k]] or ["encoding"]
        raise StateRefused("mismatch in: %s" % ", ".join(diff))
    if size != _PRE.size + hlen + 32 + _payload_nbytes(layers, pos, len(at)):
        raise StateRefused("wrong length for its contents")
    # Last, because it is the only check whose cost grows with what the sender sent.
    if hashlib.sha256(blob[:-32]).digest() != bytes(blob[-32:]):
        raise StateRefused("checksum does not match")
    off = _PRE.size + hlen
    out = []

    def take(spec):
        nonlocal off
        shape = tuple(pos if d == -1 else d for d in spec[1])
        n = _nbytes(spec, pos)
        arr = np.frombuffer(blob, dtype=_DTYPES[spec[0]], count=n // np.dtype(_DTYPES[spec[0]]).itemsize,
                            offset=off).reshape(shape)
        off += n
        return arr
    for lay in layers:
        st = {"kv": [take(s) for s in lay["kv"]], "rec": {}}
        if lay["rec"]:
            for q in at + [pos]:
                st["rec"][q] = [take(s) for s in lay["rec"]]
        out.append(st)
    return lo, hi, at, out


def state_limit(layers, pos, rollback_to=None):
    """The most bytes a valid state of these layers at `pos` can have: bound the network read
    with this BEFORE receiving."""
    return _PRE.size + MAX_HEADER + 32 + _payload_nbytes(list(layers), pos, max_snapshots(pos, rollback_to))


# ------------------------------------------------------------------ the transaction

_SLOT = threading.Lock()


class ReslicePlan:
    def __init__(self, old, new):
        self.old, self.new = old, new
        self.state = "loading"        # loading | ready | committed | aborted | lost
        self.order = "load_first"     # which order was really used: load_first | free_first
        self.added, self.dropped = [], []       # layer numbers and names from PARTS
        self.loaded, self.specs = {}, {}
        self.staged = {}              # id(session): (session, version, new fields, tag, bytes kept)
        self.room = None              # bytes left for conversation state; None = not limited
        self.released = False         # free_first: the dropped weights are gone from memory
        self.report = {}

    @property
    def added_layers(self):
        return [p for p in self.added if p not in PARTS]

    @property
    def staged_bytes(self):
        """Memory held by the state staged so far, beside what the old slice holds."""
        return sum(x[4] for x in list(self.staged.values()))

    @property
    def room_left(self):
        return None if self.room is None else max(0, self.room - self.staged_bytes)

    def state_limit(self, pos, rollback_to=None):
        """Upper bound in bytes of any one state blob this plan can accept now at `pos`: what is
        possible for these layers, and what still fits in room_bytes.  Give the same rollback_to
        as to export_layers: without it up to MAX_SNAPSHOTS snapshots have to be allowed for."""
        n = min(MAX_BLOB, state_limit(self.specs.values(), pos, rollback_to))
        return n if self.room is None else min(n, self.room_left)


def _assign(obj, new, undo):
    """Set attributes; `undo` gets a function that puts the old ones back."""
    old = {k: getattr(obj, k) for k in new}

    def back():
        for k, v in old.items():
            setattr(obj, k, v)
    undo.append(back)
    for k, v in new.items():
        setattr(obj, k, v)


class ResliceMixin:
    """Engine side.  An engine provides (all called through _rs_run, i.e. on its own thread):

        _rs_ident()                      {"engine", "model", "n_layers"}: equal on both Macs
        _rs_parts(a, b)                  which of PARTS a slice [a, b) holds
        _rs_open(pieces)                 (loader, {piece: nbytes}); raises if one is not on disk
        _rs_jobs(loader, piece)          [callables] that read it in small steps
        _rs_take(loader, piece)          the loaded object
        _rs_probe(layer, i)              {"kv": [spec], "rec": [spec]} of its per-conversation state
        _rs_print(layer)                 fingerprint of the layer's weights
        _rs_get(i)                       the layer object currently held
        _rs_nbytes(pieces)               bytes held now by these pieces
        _rs_release(pieces)              forget these weights (free_first)
        _rs_install(a, b, loaded, undo)  become [a, b); assignments only
        _rs_tidy()                       give freed memory back
        _rs_pos(session)                 positions processed
        _rs_export(session, i, at)       ({"kv","rec"} specs, {"kv","rec"} numpy arrays)
        _rs_at(session)                  positions below pos with a complete rollback snapshot
        _rs_session(session, plan, added)  {attribute: value} of the session after the switch;
                                           must not modify the session
        _rs_state_cost(session, plan, added, at)   (bytes kept, bytes at the peak) of _rs_session
                                           (the default suits engines that share what they keep)
    """
    _rs_kv_step = 1         # growing arrays are allocated in multiples of this many positions
    _down = None            # a sentence while the engine cannot run its layers
    _rs_plan = None
    slice_generation = 0    # +1 per committed reslice (local; the gumi-wide number is the epoch)
    reslice_hook = None     # tests: called with the name of each step, may raise

    def _rs_run(self, fn, *args):
        return fn(*args)

    def _rs_step(self, name):
        if self.reslice_hook is not None:
            self.reslice_hook(name)

    def _rs_ready(self, session=None):
        if self._down is not None:
            raise SliceDown(self._down)
        if session is not None and session.bounds != (self.layer_start, self.layer_end):
            raise StaleSession("this session holds state for layers [%d, %d) but the engine now runs [%d, %d)"
                               % (session.bounds + (self.layer_start, self.layer_end)))

    # -------------------------------------------------------------- prepare / abort

    def prepare_reslice(self, new_a, new_b, order="auto", room_bytes=None, state_bytes=0, covered=False):
        """Load what [new_a, new_b) needs and this slice lacks.  Call it from a thread of its own:
        the reads are split into small jobs and conversations keep running in between.

        order: "load_first"  old slice serves throughout; both sets of weights held for a while.
               "free_first"  dropped weights are freed first; the engine cannot run (SliceDown)
                             until commit or abort.  A failure loads them again from disk.
               "auto"        load_first if it fits room_bytes, else free_first if `covered`, else NoRoom.
        covered: another Mac can serve this slice meanwhile (a spare).  Without one free_first would
               stop every answer for the whole load, so it is then used only when asked for by name.
        room_bytes: how much more memory may be used; None = not limited here (a Mac short of
        memory swaps rather than fails, so callers should pass the owner guard's figure).  What the added weights leave of it is the limit
               for staged conversation state (plan.room_left; StateNoRoom beyond it).
        state_bytes: expected size of that state, set aside when choosing the order, so that a
               move that cannot take its conversations along is refused before anything is loaded.
        plan.order says which order was used."""
        if order not in ("auto", "load_first", "free_first"):
            raise ValueError("unknown order %r" % (order,))
        new_a, new_b = int(new_a), self.n_layers if new_b is None else int(new_b)
        if not 0 <= new_a < new_b <= self.n_layers:
            raise ValueError("layer range [%d, %d) is invalid for %d layers" % (new_a, new_b, self.n_layers))
        with _SLOT:
            if self._rs_plan is not None:
                raise ResliceFailed("another reslice is in progress")
            old = (self.layer_start, self.layer_end)
            plan = self._rs_plan = ReslicePlan(old, (new_a, new_b))
        t0 = time.perf_counter()
        loader = job = None
        try:
            had = list(range(*old)) + list(self._rs_parts(*old))
            want = list(range(new_a, new_b)) + list(self._rs_parts(new_a, new_b))
            plan.added = [p for p in want if p not in had]
            plan.dropped = [p for p in had if p not in want]
            need = frees = 0
            secs = {}
            frees = self._rs_run(self._rs_nbytes, plan.dropped) if plan.dropped else 0
            t_open = 0.0
            if plan.added:
                self._rs_step("open")
                loader, sizes = self._rs_run(self._rs_open, plan.added)
                t_open = time.perf_counter() - t0
                need = sum(sizes.values())
                plan.order = self._rs_choose(order, need, frees, room_bytes, max(0, int(state_bytes)), covered)
                if plan.order == "free_first":
                    self._rs_run(self._rs_let_go, plan)
                for p in plan.added:
                    t1 = time.perf_counter()
                    self._rs_step("load:%s" % p)
                    for job in self._rs_run(self._rs_jobs, loader, p):
                        self._rs_run(job)
                    self._rs_run(self._rs_accept, plan, loader, p)
                    secs[p] = time.perf_counter() - t1
                loader = job = None
            elif room_bytes is not None and state_bytes > room_bytes:
                raise NoRoom("the conversations need %d bytes and may use %d" % (state_bytes, room_bytes))
            if room_bytes is not None:
                plan.room = max(0, room_bytes - need + (frees if plan.order == "free_first" else 0))
            plan.report = dict(old=list(old), new=[new_a, new_b], order=plan.order, added=list(plan.added),
                               dropped=list(plan.dropped), bytes_loaded=need, bytes_freed=frees,
                               open_seconds=t_open, load_seconds=secs,
                               prepare_seconds=time.perf_counter() - t0)
            plan.state = "ready"
            return plan
        except BaseException as e:
            loader = job = None                  # nothing may keep half-loaded weights in memory
            traceback.clear_frames(e.__traceback__)
            self._rs_back_out(plan, e)
            if isinstance(e, ResliceFailed) or not isinstance(e, Exception):
                raise
            raise ResliceFailed("could not prepare layers [%d, %d): %s: %s; still running [%d, %d)"
                                % (new_a, new_b, type(e).__name__, e, old[0], old[1])) from e

    @staticmethod
    def _rs_choose(order, need, frees, room, state=0, covered=False):
        fits = room is None or need + state <= room
        fits_after = room is None or need - frees + state <= room
        if order == "auto":
            order = "load_first" if fits or not covered else "free_first"
        if order == "free_first" and not frees:
            order = "load_first"                 # nothing to free: same thing, and never down
        if not (fits if order == "load_first" else fits_after):
            raise NoRoom("%s needs %d bytes and %d for conversations, frees %d, and may use %d"
                         % (order, need, state, frees, room))
        return order

    def _rs_let_go(self, plan):
        for p in plan.dropped:                   # still needed to export their conversations
            if p not in PARTS:
                self._rs_fp(p)
        self._rs_step("free")
        self._down = "layers were freed for a move that is not finished"
        plan.released = True
        self._rs_release(plan.dropped)
        self._rs_tidy()

    def _rs_accept(self, plan, loader, p):
        obj = self._rs_take(loader, p)
        if p not in PARTS:
            self._rs_step("probe:%s" % p)
            spec = self._rs_probe(obj, p)
            fp = self._rs_print(obj)
            plan.specs[p] = dict(fp=fp, kv=spec["kv"], rec=spec["rec"])
            self._rs_fps()[p] = fp
        plan.loaded[p] = obj

    def _rs_back_out(self, plan, cause=None):
        plan.loaded, plan.specs, plan.staged = {}, {}, {}
        try:
            if plan.released:
                self._rs_step("restore")
                loader, _ = self._rs_run(self._rs_open, plan.dropped)
                for p in plan.dropped:
                    for job in self._rs_run(self._rs_jobs, loader, p):
                        self._rs_run(job)
                got = {p: self._rs_run(self._rs_take, loader, p) for p in plan.dropped}
                self._rs_run(self._rs_install, plan.old[0], plan.old[1], got, [])
                plan.released = False
        except Exception as e:
            plan.state = "lost"                  # keeps the slot, so abort_reslice can try again
            self._down = "freed layers could not be loaded again (%s: %s)" % (type(e).__name__, e)
            raise SliceLost(self._down) from (cause or e)
        self._down = None
        plan.state = "aborted"
        self._rs_plan = None
        try:
            self._rs_run(self._rs_tidy)
        except Exception:
            pass

    def abort_reslice(self, plan):
        """Stay on the old slice.  Safe to call twice.  After free_first this reloads from disk."""
        if plan.state in ("aborted", "committed"):
            return
        if plan is not self._rs_plan or plan.state == "loading":
            raise ResliceFailed("this plan cannot be aborted now")
        self._rs_back_out(plan)

    # -------------------------------------------------------------- conversation state

    def _rs_fps(self):
        d = self.__dict__.get("_rs_fp_cache")
        if d is None:
            d = self._rs_fp_cache = {}
        return d

    def _rs_fp(self, i):
        d = self._rs_fps()
        if i not in d:
            d[i] = self._rs_print(self._rs_get(i))
        return d[i]

    def export_layers(self, session, lo, hi, pos, tag, rollback_to=None):
        """The state of layers [lo, hi) of this conversation as bytes.  `pos` must be exactly
        where the session is.  rollback_to: the lowest position that may still be rolled back to
        (normally the confirmed one); older snapshots are then left out, except the newest at or
        below it; with rollback_to=pos there are none (smallest).  None sends every snapshot held.
        tag: state_tag(conversation, epoch, tokens), the one the receiver was told to expect.
        Reads only."""
        return self._rs_run(self._rs_do_export, session, int(lo), int(hi), int(pos), tag, rollback_to)

    def _rs_do_export(self, session, lo, hi, pos, tag, rollback_to):
        a, b = self.layer_start, self.layer_end
        if session.bounds != (a, b):
            self._rs_ready(session)
        if not a <= lo < hi <= b:
            raise ValueError("layers [%d, %d) are not in this slice [%d, %d)" % (lo, hi, a, b))
        have = self._rs_pos(session)
        if pos != have:
            raise ValueError("asked for the state at %d but the session is at %d" % (pos, have))
        if pos == 0:
            raise ValueError("a conversation at position 0 has no state: stage it without bytes")
        self._rs_check_tag(session, tag)
        self._rs_step("export")
        at = [q for q in sorted(self._rs_at(session)) if 0 < q < pos]
        if rollback_to is not None:
            low = [q for q in at if q <= rollback_to]
            at = [] if rollback_to >= pos else low[-1:] + [q for q in at if q > rollback_to]
        at = at[-MAX_SNAPSHOTS:]
        layers, states = [], []
        for i in range(lo, hi):
            spec, st = self._rs_export(session, i, at)
            layers.append(dict(fp=self._rs_fp(i), kv=spec["kv"], rec=spec["rec"]))
            states.append(st)
        if not any(x["rec"] for x in layers):
            at = []
        return encode_state(self._rs_ident(), lo, hi, pos, tag, at, layers, states)

    def _rs_check_tag(self, session, tag):
        """-> (conversation, epoch) if the tag is for this session exactly where it is now."""
        conv, epoch = parse_tag(tag, self._rs_pos(session))
        own = getattr(session, "conversation", None)
        if own is None:
            raise ValueError("session.conversation is not set: whose state this is cannot be checked")
        if str(own) != conv:
            raise ValueError("the tag is for another conversation than this session")
        return conv, epoch

    def _rs_state_cost(self, session, plan, added, at):
        pos, step = self._rs_pos(session), self._rs_kv_step
        room = -(-pos // step) * step
        specs = [plan.specs[i] for i, st in added.items() if st is not None]
        keep = sum(sum(_nbytes(s, room) for s in x["kv"]) + (len(at) + 1) * sum(_nbytes(s, pos) for s in x["rec"])
                   for x in specs)
        return keep, 2 * keep               # the arrays taken from the bytes, then the laid-out copy

    def stage_session(self, plan, session, blobs, tag, rollback_to=None):
        """Check the bytes for one conversation and build its state for the new slice, beside the
        old.  StateRefused leaves everything as it was (stage it again, or leave it out and
        replay it).  A step or rollback after staging makes the staging void: commit refuses.
        tag: the one the coordinator says to expect, for a session without bytes too.
        rollback_to: as given to export_layers; more snapshots than it allows are refused."""
        self._rs_run(self._rs_do_stage, plan, session, blobs, tag, rollback_to)

    def unstage_session(self, plan, session):
        """Leave this conversation out of the commit after all (it ended, or moved on)."""
        plan.staged.pop(id(session), None)

    def _rs_do_stage(self, plan, session, blobs, tag, rollback_to):
        if plan is not self._rs_plan or plan.state != "ready":
            raise ResliceFailed("this plan is not ready (%s)" % plan.state)
        if session.bounds != plan.old:
            raise StaleSession("session is for layers %s, not %s" % (session.bounds, plan.old))
        if isinstance(blobs, (bytes, bytearray, memoryview)):
            blobs = [blobs]
        blobs = list(blobs)
        need = plan.added_layers
        pos = self._rs_pos(session)
        try:
            conv, epoch = self._rs_check_tag(session, tag)
        except ValueError as e:
            raise StateRefused(str(e)) from None
        others = [x for k, x in plan.staged.items() if k != id(session)]
        for x in others:
            c, e = parse_tag(x[3], self._rs_tag_pos(x[3]))
            if c == conv:
                raise StateRefused("another session is already staged for this conversation")
            if e != epoch:
                raise StateRefused("the tag is for epoch %d, the sessions staged before for %d" % (epoch, e))
        self._rs_step("stage:decode")
        added = {}
        ats = {}
        if pos == 0:
            if blobs:
                raise StateRefused("state given for a conversation at position 0")
            added = {i: None for i in need}
        else:
            if len(blobs) > len(need):
                raise StateRefused("more pieces of state than added layers")
            # Together they may not be larger than one piece for all layers (each has a header).
            got = sum(_view(raw).nbytes for raw in blobs)
            most = state_limit(plan.specs.values(), pos, rollback_to) + (len(blobs) - 1) * (_PRE.size + MAX_HEADER + 32)
            if got > most:
                raise StateRefused("state is %d bytes; at most %d are possible here" % (got, most))
            for raw in blobs:
                lo, hi, at, sts = decode_state(raw, self._rs_ident(), pos, tag, plan.specs, rollback_to)
                for i, st in zip(range(lo, hi), sts):
                    if i in added:
                        raise StateRefused("layer %d given twice" % i)
                    added[i] = st
                    if plan.specs[i]["rec"]:
                        ats[i] = at
            missing = [i for i in need if i not in added]
            if missing:
                raise StateRefused("no state for added layers %s" % missing)
        at = max(ats.values(), key=len) if ats else []
        keep, peak = self._rs_state_cost(session, plan, added, at)
        if plan.room is not None:
            # Until this returns, the received bytes are held as well.
            total = sum(x[4] for x in others) + peak + sum(_view(raw).nbytes for raw in blobs)
            if total > plan.room:
                raise StateNoRoom("conversation state would take %d bytes and may use %d" % (total, plan.room))
        self._rs_step("stage:build")
        new = self._rs_session(session, plan, added)
        new["bounds"] = plan.new
        plan.staged[id(session)] = (session, session.version, new, tag, keep)

    @staticmethod
    def _rs_tag_pos(tag):
        return int(tag.rsplit("/", 2)[1])

    # -------------------------------------------------------------- the switch

    def commit_reslice(self, plan, epoch=None):
        """Become the new slice, with every staged session, or raise and stay as before (the plan
        then remains ready: stage again, retry or abort).
        epoch: the one in the coordinator's COMMIT.  Needed when any session is staged; every
        session must have been staged for it."""
        report = self._rs_run(self._rs_do_commit, plan, epoch)
        t0 = time.perf_counter()
        try:
            self._rs_step("tidy")
            self._rs_run(self._rs_tidy)
        except Exception as e:                   # the switch is done; do not report it as failed
            report["tidy_error"] = "%s: %s" % (type(e).__name__, e)
        report["free_seconds"] = time.perf_counter() - t0
        return report

    def _rs_do_commit(self, plan, epoch):
        if plan is not self._rs_plan or plan.state != "ready":
            raise ResliceFailed("this plan is not ready (%s)" % plan.state)
        t0 = time.perf_counter()
        seen = set()
        for session, version, _, tag, _ in plan.staged.values():
            if session.version != version:
                raise ResliceFailed("a conversation moved on after it was staged; stage it again")
            try:
                conv, e = self._rs_check_tag(session, tag)
            except ValueError as err:
                raise ResliceFailed("a staged conversation no longer matches its tag: %s" % err) from None
            if epoch is None or e != epoch:
                raise ResliceFailed("state was staged for epoch %d, the commit is for %s" % (e, epoch))
            if conv in seen:
                raise ResliceFailed("two sessions are staged for one conversation")
            seen.add(conv)
        undo = []
        try:
            self._rs_step("commit:engine")
            self._rs_install(plan.new[0], plan.new[1], plan.loaded, undo)
            for session, _, new, _, _ in plan.staged.values():
                self._rs_step("commit:session")
                _assign(session, new, undo)
            self._rs_step("commit:last")
        except BaseException as e:
            for back in reversed(undo):
                back()
            if not isinstance(e, Exception):
                raise
            raise ResliceFailed("switch undone: %s: %s" % (type(e).__name__, e)) from e
        self._down = None
        self.slice_generation += 1
        plan.state = "committed"
        self._rs_plan = None
        report = dict(plan.report, sessions=len(plan.staged), generation=self.slice_generation)
        plan.report = report
        plan.loaded, plan.staged = {}, {}
        plan.released = False
        report["switch_seconds"] = time.perf_counter() - t0
        return report

    def reslice(self, new_a, new_b, sessions=(), order="auto", room_bytes=None, epoch=None, covered=False,
                rollback_to=None):
        """Change this slice to [new_a, new_b), all or nothing.  sessions: the conversations to
        carry, each (session, [state bytes], tag); no bytes if only layers are dropped or at
        position 0.  epoch: None takes the one all tags must share.  Any refusal or failure
        leaves the old slice and all sessions as they were."""
        plan = self.prepare_reslice(new_a, new_b, order, room_bytes, covered=covered)
        try:
            for s, blobs, tag in sessions:
                self.stage_session(plan, s, blobs, tag, rollback_to)
                if epoch is None:
                    epoch = self._rs_check_tag(s, tag)[1]
            return self.commit_reslice(plan, epoch)
        except BaseException:
            if plan.state == "ready":
                self.abort_reslice(plan)
            raise
