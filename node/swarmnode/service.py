"""The coordinator service: runs inside `./swarm up` on the Mac that created the network.

    links      one standing connection per worker process of every Mac (whoever opened it)
    planner    lays the model out over the Macs that are there, and again when that changes
    chain      a swarmchain Coordinator over the current layout
    jobs       several conversations at once (default 4), interleaved through the same Macs:
               every conversation has its own Coordinator, its own connections and its own
               session on each worker, and a thread of its own, so while one conversation's
               token is on another Mac this Mac's slice computes a token of another one
    health     how sure are we that a silent Mac is gone (health.py, ../HEALTH.md): its place is kept
               while it may come back; its link is dialled again; its engine is checked
    recovery   a Mac leaves mid-answer: the spare takes over inside the chain, or the model is
               laid out again on what is left and the conversation is replayed

Threads: an accept loop, one reader per link, a housekeeping loop (dial, ping, status push,
revocation), ONE planner thread that owns the anchor chain (a Coordinator that never generates:
it is what the plan, the spares and "is the layout healthy" are read from), and one thread per
kept conversation that owns that conversation's Coordinator (a Coordinator is single-threaded
and holds exactly one conversation; that is swarmchain's design and it is not changed here).
A worker serialises its engine behind one lock, taken in arrival order (worker.FairRLock), and
a conversation has at most one request in flight, so the conversations take turns at every Mac.

Privacy: prompts, answers and token ids exist only in memory here.  Events and status carry
names, numbers and layer ranges, never text.
"""
import collections
import os
import queue
import secrets
import threading
import time

from . import health as HL, home, netio, plan as P, chatfmt, history as H
from .chain import ChainCoordinator, NeedReplan, Cfg, Superseded, node_addr, dev_of
from .home import fmt_gb

home.add_paths()
from swarmchain import wire                                # noqa: E402
from swarmchain import text as T                           # noqa: E402

STAGES = ("serving", "no new work", "handing off", "unloaded", "stopped")


class Busy(RuntimeError):
    pass


class Unavailable(RuntimeError):
    pass


def _f(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


class Link:
    """The standing connection to one worker process."""

    def __init__(self, svc, device, slot, sock, direction, peer_addr, serial=None):
        self.svc, self.device, self.slot = svc, device, slot
        self.ss = netio.SafeSock(sock)
        self.direction, self.peer_addr, self.serial = direction, peer_addr, serial
        self.hello = None
        self.info = {}
        self.guard = {}
        self.intake = True
        self.layers = None
        self.slice_bytes = 0
        self.rtt = None
        self.pings = collections.deque()
        self.t0 = self.last_heard = time.monotonic()
        self.alive = True
        self.leaving = False
        self.suspect_until = 0.0
        self.warn = None
        self.waits = {}
        self.tag = 0
        self.lock = threading.Lock()
        self.why_closed = None
        self.loading = 0                # load / unload requests under way
        self.before = None              # the link this one replaces, until we know which process it is
        self.kept = False               # it broke off, and its Mac may still come back (Service.held)
        self.hist_online = False        # an "online" history record awaits its end

    def send(self, hdr, payload=b""):
        try:
            self.ss.send(hdr, payload)
            return True
        except (OSError, ValueError):
            return False

    def request(self, hdr, timeout):
        """Send and wait for the reply that echoes our tag.  Returns the reply header, or None."""
        if hdr["t"] in ("load", "unload"):
            self.loading += 1
            try:
                return self._request(hdr, timeout)
            finally:
                self.loading -= 1
        return self._request(hdr, timeout)

    def _request(self, hdr, timeout):
        with self.lock:
            self.tag += 1
            tag = "m%d" % self.tag
            box = [threading.Event(), None]
            self.waits[tag] = box
        if not self.send(dict(hdr, tag=tag)):
            return None
        box[0].wait(timeout)
        with self.lock:
            self.waits.pop(tag, None)
        return box[1]

    def close(self, why=None):
        if self.alive:
            self.why_closed = why
        self.ss.close()

    def ready(self):
        return self.alive and self.hello is not None and bool(self.info)


class Job:
    def __init__(self, ids, prompt_text, messages, opts, tok):
        self.ids, self.prompt_text, self.messages, self.opts, self.tok = ids, prompt_text, messages, opts, tok
        self.out = queue.Queue()
        self.cancel = threading.Event()
        self.t_submit = time.monotonic()
        self.result = None
        self.conv = None                # the conversation this request runs in
        self.late = False               # ids are worked out when its turn comes (the conversation was busy)
        self.origin, self.via = "local", "control"      # for the history: who asked, through what
        self.run = {}                   # numbers filled in while it runs (history)
        self.told = None                # the incident its reader has been told about
        self.stop_hit = False           # a stop string ended it

    def events(self, keepalive=None):
        """Run in the requester's thread: yields ("text", piece), ("note", words) and finally
        ("done", result dict) or ("error", message).  Decodes tokens and applies stop strings.
        keepalive: also ("keepalive", None) whenever nothing happened for that many seconds."""
        dec = self.tok.stream_decoder()
        stop = chatfmt.StopFilter(self.opts.get("stop"))
        shown = []
        hit = False
        while True:
            try:
                kind, data = self.out.get(timeout=keepalive)
            except queue.Empty:
                yield "keepalive", None
                continue
            if kind == "tok":
                if hit:
                    continue
                piece = dec.push(data)
                if piece:
                    text, hit = stop.push(piece)
                    if text:
                        shown.append(text)
                        yield "text", text
                    if hit:
                        self.stop_hit = True
                        self.cancel.set()
            elif kind == "note":
                yield "note", data
            elif kind == "error":
                yield "error", data
                return
            elif kind == "done":
                if not hit:
                    tail = dec.finish()
                    text, hit2 = stop.push(tail) if tail else ("", False)
                    text += "" if hit2 else stop.finish()
                    hit = hit or hit2
                    if text:
                        shown.append(text)
                        yield "text", text
                res = dict(data, text="".join(shown))
                if hit:
                    res["finish"] = "stop"
                yield "done", res
                return


class Conv:
    """One kept conversation: its own Coordinator (and so its own session on every worker),
    what is needed for prefix re-use, and a thread that owns both."""

    def __init__(self, cid, key=None):
        self.id, self.key = cid, key
        self.co = None                  # ChainCoordinator; touched only by this conversation's thread
        self.gen = -1                   # Service.plan_gen the Coordinator was built for
        self.last = None                # chatfmt.Last of the last finished request
        self.ids = []                   # prompt + generated ids the chain holds (in memory only)
        self.busy = False               # a request is running in it or reserved it
        self.job = None                 # the request that is running
        self.jobs = queue.Queue()
        self.pending = collections.deque()      # requests with the same session id that arrived meanwhile
        self.used = time.monotonic()
        self.dead = False
        self.measured = None            # state bytes on the workers as they reported after the last answer
        self.tok_s = None
        self.answers = 0
        self.thread = None


class Service:
    def __init__(self, hm, node, net, model_info, layout, tok, say=None, port=0, redundancy="auto",
                 top_k=64, founder=None,
                 history=None, health=None):
        self.history = history          # history.History, or None: nothing is recorded
        self.hist_lock = threading.Lock()
        self.hist_plan = None           # (layout signature, what the fleet looked like) last recorded
        self.home, self.node, self.net = hm, node, net
        self.model, self.layout, self.tok = model_info, layout, tok
        self.prompter = chatfmt.Prompter(tok)
        self.say = say or (lambda s: None)
        self.redundancy, self.top_k = redundancy, top_k
        self.founder = founder
        self.local_device = net.device
        self.lsock, self.port, self.accepting = netio.listener(port)
        # This Mac's own workers and commands come in over loopback, on a port of their own: a
        # firewall that blocks incoming connections does not block loopback.
        import socket as _s
        self.local_sock = _s.socket()
        self.local_sock.bind(("127.0.0.1", 0))
        self.local_sock.listen(64)
        self.local_port = self.local_sock.getsockname()[1]
        self.links = {}                 # (device, slot) -> Link
        self.lock = threading.RLock()
        self.banned = set()
        self._crl_stamp = None
        self.names = {}
        self.data_waits = {}            # nonce -> [Event, sock]
        self.dial_next = {}
        self.events = collections.deque(maxlen=50)
        self.changed_at = time.monotonic()
        self.started = time.time()
        self.stop = threading.Event()
        # engine thread state
        self.chain = None               # the anchor chain (never generates)
        self.plan = None                # the Plan the chain was built from
        self.plan_gen = 0               # goes up whenever the layout is (re)built: older Coordinators are finished
        self.build_lock = threading.RLock()     # planning, loading, building: one thread at a time
        self.revoked_kick = False
        self.warm_sent = {}             # (device, slot) -> layers last hinted for warming
        # which weight files hold which layers (None for the stand-in, or when it cannot be told)
        self.manifest = None
        if model_info.get("kind") == "mlx" and model_info.get("path"):
            try:
                from . import model as M
                self.manifest = M.local_manifest(model_info["path"])
            except Exception:
                self.manifest = None
        self.proposal = None            # dict(text, needs={device: ...}) when files are what is missing
        self.cfg_kw = {}
        self.recover_fail = None        # (plan_gen, message): the recovery for that layout failed
        # conversations
        self.clock = threading.RLock()  # the scheduler's lock: convs, waitq, n_active
        self.convs = {}                 # id -> Conv
        self.by_key = {}                # session id given by the client -> Conv
        self.waitq = collections.deque()        # admitted requests waiting for a free place, first come first served
        self.n_active = 0
        self.conv_seq = 0
        self.max_conv = max(1, int(_f("SWARM_MAX_CONVERSATIONS", 4)))       # answers generated at once
        self.max_kept = max(1, int(_f("SWARM_MAX_KEPT_CONVERSATIONS", 8)))  # conversations whose state is kept
        # what one conversation's state costs across the chain (measured on the real model, see
        # BETA.md): about 64 MB of recurrent state + 20 kB per token of context
        self.conv_base = int(_f("SWARM_CONV_BASE_MB", 64) * 1e6)
        self.conv_per_token = int(_f("SWARM_CONV_PER_TOKEN_KB", 20) * 1e3)
        self.state_budget = int(_f("SWARM_CONV_STATE_MB", 1024) * 1e6)
        # paths
        import weakref
        from . import links
        self.paths = {}                 # device -> {"cands": {key: record}, "best": key}
        self.path_gen = 0               # goes up when any Mac's best path changes
        self.path_kick = True           # probe now
        self.probed_at = None
        self.probe_s = _f("SWARM_PROBE_S", 30.0)
        self.iface_s = _f("SWARM_IFACE_S", 3.0)
        self.own_ifaces = links.interfaces(hm)
        self._sock_path = weakref.WeakKeyDictionary()
        self.tok_stamps = collections.deque(maxlen=8192)   # when each token (of any conversation) was made
        self.served = dict(answers=0, tokens=0, evicted=0, peak_active=0)
        self.problem = "starting"
        self.problem_since, self.problem_said, self.problem_said_at = time.monotonic(), None, 0.0
        self.last = None                # chatfmt.Last
        self.last_stats = None
        self.last_build = dict(seconds=0.0, load_s=0.0, what="")
        self.building = False
        self.missing = 0                # bytes of memory missing, when that is why it is not serving
        self.think_default = False
        self.max_queue = 4
        self.settle_s = _f("SWARM_SETTLE_S", 2.0)
        self.grace_s = _f("SWARM_GRACE_S", 2.0)
        self.ping_s = _f("SWARM_PING_S", 1.0)
        self.dead_s = _f("SWARM_LINK_DEAD_S", 6.0)
        self.load_timeout = _f("SWARM_LOAD_TIMEOUT_S", 900.0)
        standin = model_info["kind"] == "standin"
        self.detect_ms = _f("SWARM_DETECT_MS", 1000.0 if standin else 5000.0)
        self.hang_s = _f("SWARM_HANG_S", 20.0 if standin else 120.0)
        self.stop_ids = set(tok.eos_ids)
        self.health = None              # None: the fixed time-outs above (--old-timeouts)
        if health is not None:
            self.health = HL.Monitor(health, on_blip=self._hist_blip)
            self.health.on_check = self._engine_checked
            self.detect_ms = 1e12       # silence is judged by self.health, not by one number
        self.held = {}                  # (device, slot) -> Link that broke off and whose place is kept
        self.accepts = {}               # (device, slot) -> addresses at which it has accepted us
        self.redial = {}                # (device, slot) -> [attempts, not before]
        self.replans = None             # layouts built after the first one (None: not even that)
        self.api_addr = None

    # ================================================================== lifecycle
    def start(self):
        for fn in (self._house_loop, self._engine_loop, self._path_loop) + ((self._health_loop,) if self.health else ()):
            threading.Thread(target=fn, daemon=True, name=fn.__name__).start()
        threading.Thread(target=self._accept_loop, args=(self.local_sock,), daemon=True).start()
        if self.accepting:
            threading.Thread(target=self._accept_loop, args=(self.lsock,), daemon=True).start()
        return self

    def close(self):
        self.stop.set()
        with self.lock:
            links = list(self.links.values())
        if self.history is not None:
            for l in links:
                self._hist_gone(l)
            self._hist_sample()
            self.history = None
        for l in links:
            l.close("coordinator stopping")
        for sk in (self.lsock, self.local_sock):
            try:
                sk.close()
            except OSError:
                pass

    def note(self, text):
        if self.stop.is_set():
            return
        self.events.append((time.time(), text))
        self.say(text)

    def _changed(self):
        self.changed_at = time.monotonic()

    # ================================================================== connections in
    def _accept_loop(self, lsock):
        lsock.settimeout(0.5)               # so that close() really frees the port (a thread blocked in
        while not self.stop.is_set():       # accept() would keep the socket alive)
            try:
                tcp, addr = lsock.accept()
                tcp.settimeout(None)
            except TimeoutError:
                continue
            except OSError:
                if self.stop.is_set():
                    return
                time.sleep(0.05)
                continue
            threading.Thread(target=self._on_conn, args=(tcp, addr), daemon=True).start()

    def _on_conn(self, tcp, addr):
        try:
            if self.net.sec is not None:
                sock, device, serial = self.net.sec.accept(tcp)
            else:
                (sock, device), serial = self.net.accept(tcp), None
        except Exception:
            return                                          # not a member (or not TLS at all)
        try:
            h, _ = netio.recv_first(sock, 5.0)
        except Exception:
            netio.close(sock)
            return
        t = h.get("t")
        if t == "attach":
            if device is None:
                device = str(h.get("name") or "node")       # --insecure: whatever the node calls itself
            slot = h.get("slot") or 0
            if device in self.banned or type(slot) is not int or not 0 <= slot < 8:     # (two are used)
                netio.close(sock)
                return
            if h.get("nonce"):
                box = self.data_waits.get(h["nonce"])
                if box is None:
                    netio.close(sock)
                else:
                    box[1] = sock
                    box[0].set()
                return
            self._new_link(device, slot, sock, "in", addr[:2], serial)
        elif t == "client":
            from . import clientproto
            clientproto.serve(self, sock, device, h)
        else:
            netio.close(sock)

    def _new_link(self, device, slot, sock, direction, peer_addr, serial=None):
        link = Link(self, device, slot, sock, direction, tuple(peer_addr), serial)
        self.warm_sent.pop((device, slot), None)            # a new worker process has warmed nothing yet
        with self.lock:
            old = self.links.get((device, slot)) or self.held.get((device, slot))
            self.links[(device, slot)] = link
            if self.health is not None and old is not None:
                link.before = old if old.info else old.before      # the same process on a new connection? (_same_as_before)
        if old is not None and old.alive:
            old.close("replaced by a new connection")
        threading.Thread(target=self._link_reader, args=(link,), daemon=True).start()
        link.send({"t": "hello", "monitor": True, "v": wire.VERSION,
                   "hb": self.health.cfg.heartbeat_s if self.health is not None else None})

    def _link_reader(self, link):
        try:
            while True:
                h, payload = wire.recv_msg(link.ss.sock)
                link.last_heard = time.monotonic()
                if self.health is not None:
                    self.health.heard((link.device, link.slot), beat=h.get("t") == "pong")
                self._link_msg(link, h)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            # whose place may be kept?  This link's; or, if it ended before its worker had said who it
            # is, that of the link it was to replace
            kept = link if link.ready() else link.before
            keep = (self.health is not None and kept is not None and not kept.leaving and link.why_closed is None
                    and not self.stop.is_set() and link.device not in self.banned)
            link.alive = False
            for box in list(link.waits.values()):
                box[0].set()
            try:
                link.ss.sock.close()
            except OSError:
                pass
            with self.lock:
                key = (link.device, link.slot)
                if self.links.get(key) is link:
                    del self.links[key]
                    if keep and self.health.state(key) != HL.GONE:      # its end broke off without a word: is the Mac gone?
                        kept.kept, kept.why_closed = True, None
                        self.held[key] = kept
                        self.redial[key] = [0, 0.0]
                        self.health.closed(key)
            if not (keep and kept.kept):
                self._farewell(link)
                b = link.before
                if b is not None and not link.ready():      # nobody will take its "online" over any more
                    b.why_closed = link.why_closed
                    self._hist_gone(b)

    def _farewell(self, link):
        self._hist_gone(link)
        if link.slot == 0 and link.hello is not None and link.why_closed != "replaced by a new connection":
            self.note("%s disconnected%s" % (self._name(link.device),
                                             " (%s)" % link.why_closed if link.why_closed else ""))
        self._changed()

    # ================================================================== health (health.py, ../HEALTH.md)
    def _attached(self, link, h):
        """A worker said who it is.  -> True if it is the process we knew, back on a new connection."""
        key = (link.device, link.slot)
        new = self.health.attached(key, h.get("boot"))
        with self.lock:
            old, link.before = link.before, None
            held = self.held.pop(key, None)
            self.redial.pop(key, None)
        same = old is not None and not new and old.info.get("boot") == h.get("boot") and not old.leaving
        if same:
            link.hist_online, old.hist_online = old.hist_online, False
            if link.layers is None:
                link.layers = old.layers
        elif held is not None:
            held.kept, held.why_closed = False, "it started again" if new else held.why_closed
            self._farewell(held)
        elif old is not None and old.hist_online:           # another process took the place of a link that still stood
            old.why_closed = "it started again"
            self._hist_gone(old)
        return same

    def _health_loop(self):
        last_ping = last_hint = 0.0
        while not self.stop.wait(0.05):
            now = time.monotonic()
            try:
                if now - last_ping >= self.health.cfg.heartbeat_s:
                    last_ping = now
                    self._ping_all(now)
                if now - last_hint >= 1.0:
                    last_hint = now
                    self._hint_health()
                for key, was, st, why in self.health.tick():
                    self._health_changed(key, was, st, why)
                self._redial_links(now)
                self._check_engines()
            except Exception as e:                          # must never die
                self.events.append((time.time(), "internal (health): %s: %s" % (type(e).__name__, e)))

    def _hint_health(self):
        with self.lock:
            links = list(self.links.items())
        for key, l in links:
            risk, best = l.guard.get("risk"), self._best(key[0])
            self.health.hint(key, risky=l.guard.get("safe_now") is False or (risk or 0.0) >= Cfg.risk_min,
                             wired=best is not None and best["kind"] in ("thunderbolt", "ethernet", "link-local"))

    def _health_changed(self, key, was, st, why):
        device, slot = key
        name = self._name(device) + ("" if slot == 0 else " (its second worker)")
        if why in ("goodbye", "revoked"):
            return                                          # said and handled where it arrived
        if st == HL.HEALTHY:
            self.events.append((time.time(), "%s answers again" % name))
            if self._best(device) is None:
                self.path_kick = True
            return
        self.events.append((time.time(), "%s: %s (%s)" % (name, HL.NAMES[st], why)))
        with self.lock:
            link, held = self.links.get(key), self.held.pop(key, None) if st == HL.GONE else None
        if st == HL.GONE:
            if why == "stuck" and link is not None:
                if self.net.sec is not None:
                    self.note("%s is connected but its engine does not answer: starting its worker again" % name)
                    link.send({"t": "restart", "why": "no answer to the engine check"})
                else:                                       # (nobody can prove to be the coordinator: worker._dispatch2)
                    self.note("%s is connected but its engine does not answer: start it again there" % name)
            text = {"stuck": "its engine is stuck", "announced": "it announced that it was leaving",
                    "refused": None, "closed": "its connection ended and it did not come back"}.get(why, "no answer for %.0f s" % (
                        self.health.row(key)["last_heard_s"]))
            if held is not None:
                held.kept, held.why_closed = False, text
                self._farewell(held)
            elif link is not None:
                link.close(text)
        elif was == HL.HEALTHY:
            self._ask_others(key)

    def _redial_links(self, now):
        """The standing link of a Mac that went quiet: another connection beside the old one, at the
        addresses where it accepted us before.  (If it never did, it is the one that dials: worker.py.)"""
        for key in self.health.undecided():
            with self.lock:
                rd = self.redial.setdefault(key, [0, 0.0])
                addrs = self._accept_addrs(key)
                if now < rd[1] or not addrs or (key not in self.links and key not in self.held):
                    continue
                n = rd[0]
                rd[:] = [n + 1, float("inf")]               # one attempt at a time
            threading.Thread(target=self._redial_link, args=(key, addrs[n % len(addrs)], n), daemon=True).start()

    def _accept_addrs(self, key):
        """lock held.  Addresses at which this worker accepts: where it has done so, or else where
        another worker of the same Mac has (so no firewall is in the way), with this one's port."""
        own = list(self.accepts.get(key, ()))
        l = self.links.get(key) or self.held.get(key)
        port = (l.info or (l.before.info if l.before is not None else {})).get("port") if l is not None and not own else None
        if port:
            own = list(dict.fromkeys((a[0], int(port)) for (d, _), v in self.accepts.items() if d == key[0] for a in v))
        return own

    def _redial_link(self, key, addr, n):
        try:
            sock = self._dial_accepted(key, addr)
            with self.lock:
                ok = key in self.health.undecided() and key[0] not in self.banned
            if ok:
                self._new_link(key[0], key[1], sock, "out", addr, self.net.sec.peer(sock)[1] if self.net.sec else None)
            else:
                netio.close(sock)
        except Exception:
            pass
        finally:
            with self.lock:
                if key in self.redial:
                    self.redial[key][1] = time.monotonic() + self.health.backoff(n)

    def _dial_accepted(self, key, addr):
        """Dial an address at which this worker accepted us before: refused there now = no process."""
        try:
            return self.net.connect(addr, expect=key[0] if self.net.sec else None, timeout=self.health.cfg.dial_timeout_s)[0]
        except Exception as e:
            if netio.was_refused(e):
                self.health.refused(key)
            raise

    def _accepted(self, device, slot, addr):
        with self.lock:
            a = self.accepts.setdefault((device, slot), [])
            if addr in a:
                a.remove(addr)
            a.insert(0, addr)
            del a[4:]

    def _helpers(self, key):
        """Which other Macs can say something about this one?  -> [(link, addresses to try, port)].
        Only one on the same network (the same first three numbers of an IPv4 address): that a Mac
        cannot reach an address of a cable or a network it is not on says nothing."""
        net = lambda a: str(a).rsplit(".", 1)[0]                                    # noqa: E731
        usable = lambda info: [i["addr"] for i in info.get("ifaces") or []          # noqa: E731
                               if i.get("addr") and i.get("kind") not in ("loopback", "thunderbolt", "link-local")]
        with self.lock:
            quiet = self.links.get(key) or self.held.get(key)
            if quiet is not None and not quiet.info:
                quiet = quiet.before
            others = [l for (d, s), l in self.links.items() if s == 0 and l.ready() and l.info.get("boot")
                      and d not in (key[0], self.local_device)]
            ever = bool(self.accepts.get(key))
        if quiet is None or not ever or self.net.sec is None:       # (it never accepted us: why should it accept them?)
            return []
        port = (quiet.info.get("ports") or {}).get(str(key[1])) or quiet.info.get("port")
        out = []
        for l in others:
            near = {net(a) for a in usable(l.info)}
            hosts = [a for a in usable(quiet.info) if net(a) in near]
            if hosts and port and self.health.state((l.device, 0)) == HL.HEALTHY:
                out.append((l, hosts[:3], int(port)))
        return out

    def _ask_others(self, key):
        """Three Macs or more: can another one reach it?  Two: there is nobody to ask.  What others say
        only shortens the wait, and only when nobody asked can reach it AND our own attempts since
        it went quiet have failed too.  "Refused" counts only when we meet it ourselves."""
        def ask():
            while key in self.health.undecided() and not self.stop.is_set():
                answers, threads = [], []
                for l, hosts, port in self._helpers(key)[:3]:
                    def one(l=l, hosts=hosts, port=port):
                        r = l.request({"t": "reach", "hosts": hosts, "port": port, "device": key[0]}, 4.0)
                        answers.append((r or {}).get("result"))
                    threads.append(threading.Thread(target=one, daemon=True))
                    threads[-1].start()
                for t in threads:
                    t.join(5.0)
                self._heard_from_others(key, answers)
                time.sleep(0.5)
        if self._helpers(key):
            threading.Thread(target=ask, daemon=True).start()

    def _heard_from_others(self, key, answers):
        with self.lock:
            tried = self.redial.get(key, [0])[0]
        said = [a for a in answers if a is not None]        # (no answer, or "not allowed": no evidence)
        self.health.unreachable(key, bool(said) and all(a in ("no", "refused") for a in said) and tried >= 3)

    def _check_engines(self):
        """Connected but stuck?  Ask each worker that holds layers to run one tiny step (idle), or
        only how long its current step has been running (while answers are being generated)."""
        with self.lock:
            links = list(self.links.items())
        for key, l in links:
            if not l.ready() or l.layers is None or not l.info.get("boot"):
                continue
            if l.loading:
                self.health.probe_skip(key)
                continue
            how = self.health.probe_due(key, self.busy)
            if how:
                l.send({"t": "probe", "how": how})

    def _engine_checked(self, rec):
        """Every engine check in a file of its own; what is not as it should be also in the node's log."""
        name = "%s%s" % (self._name(rec["device"]), "" if rec["slot"] == 0 else " (second worker)")
        line = "%s %s: %s%s" % (time.strftime("%Y-%m-%d %H:%M:%S"), name,
                                rec["bad"] or ("busy for %.1f s" % rec["running_s"] if rec["running_s"] is not None else "ok"),
                                ", took %.1f ms" % rec["took_ms"] if rec["took_ms"] is not None else "")
        if rec["action"]:
            line += "; " + rec["action"]
        try:
            p = os.path.join(self.home.run, "engine-check.log")
            if os.path.exists(p) and os.path.getsize(p) > 1 << 20:
                os.replace(p, p + ".old")
            with open(p, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass
        if rec["action"]:
            self.note("engine check: " + line.split(" ", 2)[2])

    def _hist_blip(self, rec):
        if self.history is not None:
            self.history.write("blip", **rec)

    def _link_msg(self, link, h):
        t = h.get("t")
        if t == "pong":
            if link.pings:
                dt = (time.monotonic() - link.pings.popleft()) * 1e3
                link.rtt = dt if link.rtt is None else 0.7 * link.rtt + 0.3 * dt
            return
        if t == "busy":
            return
        if t in ("hello_ack", "hello_nak"):
            bad = wire.check_version(h.get("v"), self._name(link.device))
            if bad or t == "hello_nak":
                self.note("refused %s: %s" % (self._name(link.device), bad or h.get("why")))
                link.close("different swarm release")
                return
            link.hello = h
            link.layers = h.get("layers")
            link.intake = h.get("intake", True)
            link.guard.update({k: v for k, v in (h.get("guard") or {}).items() if v is not None})
            link.slice_bytes = h.get("slice_bytes") or 0
            self._changed()
            return
        if t == "node":
            first = not link.info
            if first and self.health is not None and self._attached(link, h):
                first = False                               # nothing new: it only lost the connection
            old = (link.info.get("node_budget"), link.info.get("has_model"))
            if link.slot == 0 and link.device != self.local_device:
                a0 = {i.get("addr") for i in link.info.get("ifaces") or []}
                a1 = {i.get("addr") for i in h.get("ifaces") or []}
                if a0 != a1:
                    link.info = h
                    self._path_gone(link.device, ["out:" + a for a in a0 - a1], "that link went away")
                    self.path_kick = True
            link.info = h
            self._name(link.device)
            if first and link.slot == 0:
                self.note("%s connected (%s)" % (self._name(link.device), self._via(link)))
                if link.device != self.local_device:
                    self._remember(link)
                link.hist_online = True
                self._hist_node(link, "online", None)
            if first or old != (h.get("node_budget"), h.get("has_model")):
                self._changed()
            return
        if t == "guard":
            old = (link.guard.get("stage"), link.layers, link.intake)
            link.guard.update({k: h[k] for k in ("stage", "budget", "risk", "safe_now") if h.get(k) is not None})
            link.intake = h.get("intake", link.intake)
            if "layers" in h:
                link.layers = h["layers"]
            link.slice_bytes = h.get("slice_bytes") or 0
            if old != (link.guard.get("stage"), link.layers, link.intake):
                self._changed()
            return
        if t == "leaving":
            link.warn = (time.monotonic(), h.get("lead_s"), h.get("confidence"), h.get("cause"))
            if self.health is not None and (h.get("confidence") or 0) >= Cfg.leave_conf \
                    and (h.get("lead_s") or 0) <= Cfg.leave_lead_s:
                self.health.announce((link.device, link.slot))
            return
        if t == "goodbye":
            if not h.get("stay"):
                if not link.leaving and link.slot == 0:
                    self.note("%s says goodbye" % self._name(link.device))
                    self._hist_node(link, "goodbye", None)
                link.leaving = True
                if self.health is not None:
                    self.health.goodbye((link.device, link.slot))
                self._changed()
            elif self.health is not None:                   # it hands off and stays, or it is about to sleep
                self.health.announce((link.device, link.slot))
            link.send({"t": "bye_ack"})
            return
        if t == "probe_ack":
            if self.health is not None:
                self.health.probe_reply((link.device, link.slot), h.get("ok", True), h.get("busy_s"), h.get("busy_n") or 0,
                                        h.get("took_s"), h.get("why"))
            return
        if t in ("load_ack", "unload_ack", "reach_ack"):
            if t == "load_ack" and h.get("ok"):
                link.layers = h.get("layers")
            box = link.waits.get(h.get("tag"))
            if box is not None:
                box[1] = h
                box[0].set()
            return
        if t == "lists":
            if self.net.sec is not None:
                self.net.sec.install_lists(h.get("crl"), h.get("roles"))
            return
        if t == "dialback_fail":                            # it could not reach the address we named
            box = self.data_waits.get(h.get("nonce"))
            if box is not None:
                box[0].set()
            return
        if t == "renew_req":
            self._renew_for(link, h)
            return

    def _renew_for(self, link, h):
        """A member whose ordinary renewal (dialling this Mac) is overdue asks over its link.
        The link is mutual TLS and link.device is the id in the certificate it presented, so
        this is the check swarmnet's own renewal service makes: an active, un-revoked member
        gets a new certificate for the same device id, nothing else."""
        sec = self.net.sec
        if sec is None or not sec.net.is_founder() or not isinstance(h.get("csr"), str):
            return
        try:
            from swarmnet.founder import Founder
            f = Founder(sec.net)
            dev = f.devices().get(link.device)
            if dev is None or dev.get("revoked") or link.device in self.banned:
                return
            cert = f.issue(h["csr"], link.device, dev["name"])
            crl, roles = sec.lists()
            link.send({"t": "renew_ack", "cert": cert, "crl": crl, "roles": roles})
            self.events.append((time.time(), "renewed the certificate of %s over its link" % self._name(link.device)))
        except Exception as e:
            self.events.append((time.time(), "could not renew %s: %s" % (self._name(link.device), e)))

    def _remember(self, link):
        """Where this Mac can be dialled next time (its own listening addresses and port)."""
        info = link.info
        port = (info.get("ports") or {}).get("0") or info.get("port")
        addrs = ["%s:%d" % (a, port) for a in (info.get("addrs") or []) if port]
        try:
            peers = self.home.peers()
            p = peers.setdefault(link.device, {"addrs": []})
            for a in addrs:
                if a not in p["addrs"]:
                    p["addrs"].append(a)
            del p["addrs"][8:]
            p.update(name=info.get("name"), last_seen=int(time.time()))
            self.home.save_peers(peers)
        except OSError:
            pass

    def _name(self, device):
        with self.lock:
            l = self.links.get((device, 0))
        if l is not None and l.info.get("name"):
            self.names[device] = l.info["name"]
        if device not in self.names:
            p = self.home.peers().get(device) or {}
            if not p.get("name"):
                return device
            self.names[device] = p["name"]
        return self.names[device]

    def _via(self, link):
        if link.device == self.local_device:
            return "this Mac"
        return "it dialled in" if link.direction == "in" else "dialled out to it"

    # ================================================================== history (numbers only, history.py)
    def _hist_path(self, device, link):
        best = self._best(device)
        if device == self.local_device:
            kind = "loopback"
        elif best is None:
            kind = None
        else:
            kind = best["kind"] if best["kind"] in ("wifi", "ethernet", "thunderbolt", "loopback") else "other"
        rtt = best["rtt_ms"] if best is not None else link.rtt
        return kind, None if rtt is None else round(rtt, 3)

    def _hist_node(self, link, event, why):
        h = self.history
        if h is None or link.slot != 0:
            return
        try:
            kind, rtt = self._hist_path(link.device, link)
            h.write("node", device=link.device, event=event, why=why, link=kind, rtt_ms=rtt,
                    offered_bytes=link.info.get("node_budget"))
        except Exception:
            pass

    def _hist_gone(self, link):
        """The end of an "online": "offline" if it was announced or is our doing, else "dropped"."""
        if link.why_closed == "replaced by a new connection":
            return                                          # the new one takes the "online" over (_attached)
        with self.hist_lock:
            was, link.hist_online = link.hist_online, False
        if not was:
            return
        why = link.why_closed or ""
        if link.leaving:
            event, why = "offline", "goodbye"
        elif self.stop.is_set():
            event, why = "offline", "coordinator_stopping"
        else:
            event = "dropped"
            why = ("timeout" if why.startswith("no answer") else "revoked" if why == "revoked"
                   else "version" if why.startswith("different") else "connection_lost")
        self._hist_node(link, event, why)

    def _hist_sample(self):
        h = self.history
        if h is None:
            return
        try:
            with self.lock:
                links = sorted((d, l) for (d, s), l in self.links.items() if s == 0 and l.ready())
            members = {d for d, p in self.home.peers().items() if not p.get("revoked")}
            members |= {d for d, _ in links} | {self.local_device}
            rows = [dict(device=d, offered_bytes=l.info.get("node_budget"), stage=l.guard.get("stage"),
                         rtt_ms=self._hist_path(d, l)[1]) for d, l in links]
            h.write("sample", online=len(rows), members=len(members),
                    offered_bytes_total=sum(r["offered_bytes"] or 0 for r in rows), per_node=rows,
                    active=self.n_active, waiting=self.waiting)
        except Exception:
            pass

    def _hist_plan(self):
        """Record the arrangement in force if it differs from the last one recorded."""
        h, co = self.history, self.chain
        if h is None or co is None:
            return
        try:
            arr = co.arrangement()
            slices = [(d, ly[0], ly[1]) for d, ly, role, _ in arr if role == "primary"]
            if len(slices) != len(co.slices):
                return                                      # in the middle of a take-over
            spares = sorted(d for d, ly, role, _ in arr if role != "primary")
            with self.lock:
                up = {d: l.info for (d, s), l in self.links.items() if s == 0 and l.ready() and not l.leaving}
            seen = (set(up), {d: i.get("node_budget") for d, i in up.items()},
                    {d: i.get("has_model") for d, i in up.items()}, self.path_gen)
            sig = (tuple(slices), tuple(spares))
            with self.hist_lock:
                old = self.hist_plan
                if old is not None and old[0] == sig:
                    return
                self.hist_plan = (sig, seen)
            if old is None:
                why = "start"
            else:
                was = old[1]
                why = ("leave" if was[0] - seen[0] else "join" if seen[0] - was[0] else "budget" if was[1] != seen[1]
                       else "files" if was[2] != seen[2] else "link" if was[3] != seen[3] else None)
            h.write("plan", model=H.model_name(self.model["id"]),
                    slices=[dict(device=d, layers=[a, b], bytes=self.layout.slice_bytes(a, b)) for d, a, b in slices],
                    spares=spares, why=why)
        except Exception:
            pass

    def _hist_holders(self, job, co):
        try:
            job.run.setdefault("handlers", set()).update(d for d, _, role, _ in co.arrangement() if role == "primary")
        except Exception:
            pass

    def _hist_answer(self, conv, job):
        h = self.history
        if h is None:
            return
        try:
            r = job.run
            gen, stamps = r.get("gen", []), r.get("stamps", [])
            finish = r.get("finish")                        # None: it did not get to the end
            stop = ("error" if finish is None else "replanned" if r.get("recoveries") else
                    "eos" if finish == "stop" or job.stop_hit else
                    "cancelled" if finish == "cancelled" else "max_tokens")
            tps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 and stamps[-1] > stamps[0] else None
            h.write("answer", model=H.model_name(self.model["id"]), origin=job.origin, via=job.via,
                    session=int(conv.id[1:]) if conv.key is not None else None,   # our counter, not the client's id
                    prompt_tokens=len(job.ids), reused_tokens=r.get("reused"), new_tokens=len(gen),
                    seconds=round(time.monotonic() - r["t0"], 3) if "t0" in r else None,
                    first_token_s=round(stamps[0], 3) if stamps else None,
                    tok_s=None if tps is None else round(tps, 2), concurrent=r.get("peak", self.n_active),
                    handlers=sorted(r.get("handlers", ())), ok=finish is not None, stop=stop)
        except Exception:
            pass

    # ================================================================== housekeeping
    def _house_loop(self):
        last_ping = last_push = last_crl = 0.0
        last_sample = -1e18
        sample_s = _f("SWARM_HISTORY_SAMPLE_S", H.SAMPLE_S)
        while not self.stop.wait(0.2):
            now = time.monotonic()
            try:
                self._dial_known(now)
                if self.health is None and now - last_ping >= self.ping_s:
                    last_ping = now
                    self._ping_all(now)
                if now - last_push >= 2.0:
                    last_push = now
                    snap = self.status()
                    with self.lock:
                        links = [l for l in self.links.values() if l.slot == 0 and l.ready()]
                    if self.health is not None:             # not into a connection that nobody may be reading
                        links = [l for l in links if self.health.state((l.device, 0)) == HL.HEALTHY]
                    for l in links:
                        l.send({"t": "status", "data": snap})
                    self._touch_seen(links)
                    self._hist_plan()
                if now - last_sample >= sample_s:
                    last_sample = now
                    self._hist_sample()
                if self.net.sec is not None and now - last_crl >= 1.0:
                    last_crl = now
                    self._check_revoked()
            except Exception as e:                          # housekeeping must never die
                self.events.append((now, "internal: %s" % e))

    def _touch_seen(self, links):
        try:
            peers = self.home.peers()
            ch = False
            for l in links:
                if l.device in peers and time.time() - peers[l.device].get("last_seen", 0) > 30:
                    peers[l.device]["last_seen"] = int(time.time())
                    ch = True
            if ch:
                self.home.save_peers(peers)
        except OSError:
            pass

    def _ping_all(self, now):
        with self.lock:
            links = list(self.links.values())
        for l in links:
            if self.health is None and now - l.last_heard > self.dead_s and now - l.t0 > self.dead_s:
                l.close("no answer for %.0f s" % self.dead_s)
                continue
            if len(l.pings) < 20:
                l.pings.append(now)
                l.send({"t": "ping"})

    def _dial_known(self, now):
        """Coordinator dials worker: for every enrolled Mac with a known address and no link."""
        if self.net.sec is None:
            return
        peers = self.home.peers()
        for device, p in peers.items():
            if device == self.local_device or device in self.banned or p.get("revoked"):
                continue
            with self.lock:
                l0 = self.links.get((device, 0))
            targets = []
            if l0 is None:
                targets = [(0, a) for a in p.get("addrs", [])]
            elif l0.ready() and l0.direction == "out":
                for slot, port in (l0.info.get("ports") or {}).items():
                    with self.lock:
                        have = (device, int(slot)) in self.links
                    if int(slot) != 0 and not have:
                        targets.append((int(slot), "%s:%d" % (l0.peer_addr[0], port)))
            for slot, a in targets:
                key = (device, slot, a)
                nxt, back = self.dial_next.get(key, (0.0, 1.0))
                if now < nxt:
                    continue
                self.dial_next[key] = (now + back, min(back * 1.7, 15.0))
                threading.Thread(target=self._dial_one, args=(device, slot, a), daemon=True).start()

    def _dial_one(self, device, slot, a):
        try:
            addr = home.hostport(a)
            sock, dev = self.net.connect(addr, expect=device, timeout=2.5)
        except Exception:
            return
        with self.lock:
            if (device, slot) in self.links or device in self.banned:
                netio.close(sock)
                return
        self.dial_next.pop((device, slot, a), None)
        self._accepted(device, slot, tuple(addr))
        self._new_link(device, slot, sock, "out", addr, self.net.sec.peer(sock)[1])

    def _check_revoked(self):
        sec = self.net.sec
        # Our own look at the file: sec.revoked_if_changed() answers only the first caller after a
        # change, and the chain's Coordinator (same identity, same process) asks it too.
        try:
            stamp = sec._file_stamp(sec.net.crl_pem)
            sec.roles._refresh()
            if stamp == self._crl_stamp:
                return
            bad = sec.revoked()
            self._crl_stamp = stamp
        except Exception:
            return
        with self.lock:
            links = list(self.links.values()) + list(self.held.values())     # (its own end may have closed first)
        try:
            crl, roles = sec.lists()
            for l in links:
                l.send({"t": "lists", "crl": crl, "roles": roles})
        except Exception:
            pass
        for l in links:
            if l.serial in bad:
                if l.device not in self.banned:
                    self.banned.add(l.device)
                    self.note("%s was revoked: dropped" % self._name(l.device))
                l.close("revoked")
                if self.health is not None:
                    self.health.revoked((l.device, l.slot))
                    with self.lock:
                        held = self.held.pop((l.device, l.slot), None)
                    if held is not None:                    # its place is not kept
                        held.kept, held.why_closed = False, "revoked"
                        self._farewell(held)
                self.revoked_kick = True                    # the planner thread retires every Coordinator
        self._changed()

    # ================================================================== data connections (the chain's own)
    def _dial_data(self, addr, timeout=3.0):
        device, slot = dev_of(addr), addr[1]
        key = (device, slot)
        with self.lock:
            link = self.links.get(key)
            addrs = list(self.accepts.get(key, ()))
        if self.health is not None and (link is None or self.health.quiet(key)) and addrs:
            sock = self._dial_accepted(key, addrs[0])        # it is quiet as a whole: that says nothing about paths
            with self.lock:
                self._sock_path[sock] = "link"
            return sock
        if link is None or not link.alive:
            raise OSError("no link to %s" % device)
        best = self._best(device) if device != self.local_device else None
        if best is not None:                                 # the fastest measured path to that Mac
            try:
                sock = self._open_path(device, slot, best["mode"], best["host"], min(timeout, 1.0))
                with self.lock:
                    self._sock_path[sock] = best["key"]
                return sock
            except Exception:                                # it died since it was measured: the old way, now
                if self.health is None or not self.health.unsettled(key):
                    self._path_gone(device, [best["key"]], "it stopped answering")
        sock = self._dial_data_link(link, device, timeout)
        with self.lock:
            self._sock_path[sock] = "link"
        return sock

    def _dial_data_link(self, link, device, timeout):
        """The way of the standing link (whoever opened it)."""
        if link.direction == "out":
            sock, _ = self.net.connect(link.peer_addr, expect=device if self.net.sec else None, timeout=timeout)
            self._accepted(device, link.slot, tuple(link.peer_addr))
            return sock
        nonce = secrets.token_hex(8)
        box = [threading.Event(), None]
        self.data_waits[nonce] = box
        try:
            link.send({"t": "dialback", "nonce": nonce})
            box[0].wait(timeout + (2.0 if self.health is None else 0.5))
        finally:
            self.data_waits.pop(nonce, None)
        if box[1] is None:
            raise OSError("%s did not open a data connection in time" % device)
        return box[1]

    # ================================================================== paths: the fastest link to each Mac
    # Every Mac reports all its interface addresses (links.py).  For each other Mac the candidates are
    #   out:<its address>      the coordinator dials that address of the Mac
    #   in:<our address>       the Mac dials that address of the coordinator (asked over the link)
    # Each is measured with a few pings over a real authenticated connection of the same kind the
    # chain uses; the lowest median wins and is what _dial_data uses for the chain's connections.
    def path_key_of(self, sock):
        with self.lock:
            return self._sock_path.get(sock)

    def _open_path(self, device, slot, mode, host, timeout):
        with self.lock:
            link = self.links.get((device, slot))
        if link is None or not link.alive:
            raise OSError("no link to %s" % device)
        if mode == "out":
            port = (link.info.get("ports") or {}).get(str(slot)) or (link.info.get("port") if slot == link.slot else None)
            if not port:
                raise OSError("no port known for %s" % device)
            sock, _ = self.net.connect((host, int(port)), expect=device if self.net.sec else None, timeout=timeout)
            self._accepted(device, slot, (host, int(port)))
            return sock
        nonce = secrets.token_hex(8)
        box = [threading.Event(), None]
        self.data_waits[nonce] = box
        try:
            link.send({"t": "dialback", "nonce": nonce, "via": [host, self.port]})
            box[0].wait(timeout + 1.0)
        finally:
            self.data_waits.pop(nonce, None)
        if box[1] is None:
            raise OSError("%s did not connect to %s in time" % (device, host))
        return box[1]

    def _ping_path(self, device, mode, host, n=6):
        """-> (median ms, worst ms) of n-1 small request/reply exchanges on a fresh connection."""
        sock = self._open_path(device, 0, mode, host, 1.5)
        try:
            sock.settimeout(2.0)
            wire.send_msg(sock, {"t": "hello", "v": wire.VERSION})
            while True:
                h, _ = wire.recv_msg(sock)
                if h.get("t") == "hello_ack":
                    break
                if h.get("t") == "hello_nak":
                    raise OSError("refused")
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                wire.send_msg(sock, {"t": "ping"})
                while True:
                    h, _ = wire.recv_msg(sock)
                    if h.get("t") == "pong":
                        break
                ts.append((time.perf_counter() - t0) * 1e3)
            ts = sorted(ts[1:])                              # the first one pays for warming the connection
            return ts[len(ts) // 2], ts[-1]
        finally:
            netio.close(sock)

    def _cands(self, link):
        info = link.info
        theirs = info.get("ifaces")
        if theirs is None:
            theirs = [dict(addr=a, kind="other") for a in info.get("addrs") or []]
        out = {}
        for i in theirs:
            if i.get("kind") != "loopback" and i.get("addr"):
                out["out:" + i["addr"]] = ("out", i["addr"], i.get("kind") or "other")
        if self.accepting:
            for i in self.own_ifaces:
                if i.get("kind") != "loopback":
                    out["in:" + i["addr"]] = ("in", i["addr"], i.get("kind") or "other")
        return out

    def _probe_device(self, link):
        device = link.device
        cands = self._cands(link)
        res = {}

        def one(key, mode, host):
            try:
                res[key] = self._ping_path(device, mode, host)
            except Exception:
                res[key] = None
        ths = [threading.Thread(target=one, args=(k,) + v[:2], daemon=True) for k, v in cands.items()]
        for t in ths:
            t.start()
        for t in ths:
            t.join(8.0)
        now = time.monotonic()
        with self.lock:
            p = self.paths.setdefault(device, dict(cands={}, best=None))
            for k in [k for k in p["cands"] if k not in cands]:
                del p["cands"][k]
            for k, (mode, host, kind) in cands.items():
                r = p["cands"].setdefault(k, dict(key=k, mode=mode, host=host, kind=kind, ok=False, rtt_ms=None,
                                                  worst_ms=None, at=None, fails=0))
                r["kind"] = kind
                got = res.get(k)
                if got is None:
                    r["fails"] += 1
                    r.update(ok=False, at=now)
                else:
                    r.update(ok=True, rtt_ms=round(got[0], 3), worst_ms=round(got[1], 3), at=now, fails=0)
        self._choose(device)

    def _choose(self, device, why=None):
        """Pick the reachable path with the lowest median.  The one in use is kept unless another
        is clearly better (20% and 0.1 ms), so two similar links do not take turns."""
        with self.lock:
            p = self.paths.get(device)
            if p is None:
                return
            ok = [r for r in p["cands"].values() if r["ok"]]
            cur = p["cands"].get(p["best"])
            if not ok:
                new = None
            else:
                b = min(ok, key=lambda r: (r["rtt_ms"], r["mode"] != "out", r["key"]))
                if cur is not None and cur["ok"] and not b["rtt_ms"] < 0.8 * cur["rtt_ms"] - 0.1:
                    b = cur
                new = b["key"]
            if new == p["best"]:
                return
            old, p["best"] = cur, new
            self.path_gen += 1
            nr = p["cands"].get(new)
        from . import links
        if nr is not None:
            self.note("%s: using %s%s" % (self._name(device), links.describe(nr["kind"], nr["rtt_ms"]),
                                          " (was %s%s)" % (links.describe(old["kind"], old["rtt_ms"]),
                                                           ": " + why if why else "") if old is not None else ""))
        elif old is not None:
            self.note("%s: no measured path left (%s); using its standing connection" % (self._name(device), why or "none answers"))
        self._changed_paths()

    def _changed_paths(self):
        pass

    def _best(self, device):
        with self.lock:
            p = self.paths.get(device)
            return dict(p["cands"][p["best"]]) if p and p["best"] in p["cands"] else None

    def _best_map(self):
        with self.lock:
            return {d: p["best"] for d, p in self.paths.items() if p["best"]}

    def _path_gone(self, device, keys, why):
        """These paths cannot be used any more (the interface went away, or a dial over one
        failed): choose again now and tell every Coordinator, so connections on them are dropped
        and dialled over what is left without waiting for a time-out."""
        with self.lock:
            p = self.paths.get(device)
            if p is None:
                return
            hit = [k for k in keys if k in p["cands"]]
            for k in hit:
                p["cands"][k]["ok"] = False
            was_best = p["best"] in hit
            convs = [v.co for v in self.convs.values() if v.co is not None]
        if not hit:
            return
        self._choose(device, why)
        if self.chain is not None:
            convs.append(self.chain)
        for co in convs:
            for k in hit:
                co.path_dead(device, k)
        self.path_kick = True
        return was_best

    def _path_loop(self):
        from . import links
        last = last_own = 0.0
        while not self.stop.wait(0.2):
            now = time.monotonic()
            try:
                if now - last_own >= self.iface_s:
                    last_own = now
                    own = links.interfaces(self.home)
                    if [i["addr"] for i in own] != [i["addr"] for i in self.own_ifaces]:
                        gone = {i["addr"] for i in self.own_ifaces} - {i["addr"] for i in own}
                        self.own_ifaces = own
                        with self.lock:
                            devs = list(self.paths)
                        for d in devs:
                            self._path_gone(d, ["in:" + a for a in gone], "a link of this Mac went away")
                        self.path_kick = True
                if not (self.path_kick or now - last >= self.probe_s):
                    continue
                self.path_kick, last = False, now
                with self.lock:
                    links_ = [l for (d, s), l in self.links.items() if s == 0 and l.ready() and d != self.local_device]
                    for d in [d for d in self.paths if (d, 0) not in self.links]:
                        del self.paths[d]
                for l in links_:
                    self._probe_device(l)
                self.probed_at = time.monotonic()
            except Exception as e:
                self.events.append((time.time(), "internal (paths): %s" % e))

    def _repath(self, co):
        """Between answers, in the thread that owns `co`: move its connections to better paths."""
        if getattr(co, "path_seen", None) == self.path_gen:
            return
        co.path_seen = self.path_gen
        try:
            n = co.repath(self._best_map())
            if n:
                self.events.append((time.time(), "moved %d connection%s to a faster path" % (n, "" if n == 1 else "s")))
        except Exception as e:
            self.events.append((time.time(), "path change: %s" % e))

    def path_status(self, device, link):
        from . import links
        if device == self.local_device:
            return dict(kind="loopback", label="this Mac", rtt_ms=round(link.rtt, 2) if link.rtt is not None else None,
                        text="this Mac", via=None, mode=None, worst_ms=None, measured=False, candidates=[])
        now = time.monotonic()
        with self.lock:
            p = self.paths.get(device) or dict(cands={}, best=None)
            cands = [dict(r) for r in p["cands"].values()]
            best = dict(p["cands"][p["best"]]) if p["best"] in p["cands"] else None
        rows = [dict(kind=r["kind"], label=links.label(r["kind"]), via=r["host"], mode=r["mode"], ok=r["ok"],
                     rtt_ms=r["rtt_ms"], worst_ms=r["worst_ms"],
                     age_s=round(now - r["at"], 1) if r["at"] is not None else None, in_use=best is not None and r["key"] == best["key"])
                for r in sorted(cands, key=lambda r: (not r["ok"], r["rtt_ms"] if r["rtt_ms"] is not None else 1e9, r["key"]))]
        if best is None:
            rtt = round(link.rtt, 2) if link.rtt is not None else None
            return dict(kind="other", label="network", rtt_ms=rtt, worst_ms=None, via=link.peer_addr[0], mode=None,
                        text=links.describe("other", rtt), measured=False, candidates=rows)
        return dict(kind=best["kind"], label=links.label(best["kind"]), rtt_ms=best["rtt_ms"], worst_ms=best["worst_ms"],
                    via=best["host"], mode=best["mode"], text=links.describe(best["kind"], best["rtt_ms"]),
                    measured=True, candidates=rows)

    # ================================================================== the planner's view
    def views(self, now=None):
        now = now or time.monotonic()
        with self.lock:
            links = dict(self.links)
        out = []
        for (device, slot), l in sorted(links.items()):
            if slot != 0:
                continue
            info, g = l.info, l.guard
            why = None
            ok_model = bool(info.get("has_model"))
            could = False
            have = info.get("model_have") if self.manifest is not None else None
            if ok_model and info.get("model_fp") != self.model["fp"]:
                ok_model, why = False, "has different model files than the coordinator (%s)" % info.get("model_id")
            elif not ok_model:
                why = "model files not complete: %s (run ./swarm get-model there)" % (info.get("model_why") or "missing")
                # with no files at all it could still fetch the ones a plan gives it
                could = self.manifest is not None and info.get("model_fp") in (None, self.model["fp"])
            stage = g.get("stage", 3)
            if why is None and (stage > 0 or not l.intake):
                rs = ", ".join(info.get("reasons") or [])
                why = "its owner guard says %s%s" % (STAGES[min(stage, 4)], " (%s)" % rs if rs else "")
            connected = l.ready() and not l.leaving and now >= l.suspect_until and (
                self.health is None or self.health.state((device, 0)) == HL.HEALTHY)
            if l.leaving:
                why = "is leaving"
            slots = sum(1 for (d, s), x in links.items() if d == device and x.ready())
            best = self._best(device)
            rtt = 0.0 if device == self.local_device else (best["rtt_ms"] if best is not None else l.rtt)
            out.append(P.NodeView(device, info.get("name") or device, info.get("node_budget") or 0, ok_model,
                                  stage, l.intake, device == self.local_device, g.get("risk"), slots, why,
                                  rtt, connected, have=have, could=could))
        return out

    def _fits(self, rep, layers):
        if rep.budget is None:
            return True
        return P.need_bytes(self.layout, layers[0], layers[1]) <= rep.budget

    # ================================================================== engine thread
    @property
    def busy(self):
        return self.n_active > 0

    @property
    def waiting(self):
        with self.clock:
            return len(self.waitq) + sum(len(v.pending) for v in self.convs.values())

    def _engine_loop(self):
        """The planner thread: keeps the anchor chain alive and (only while no answer is being
        generated) plans, re-plans and adds spares."""
        while not self.stop.wait(0.1):
            try:
                with self.build_lock:
                    self._idle()
            except Exception as e:
                import traceback
                self.events.append((time.time(), "internal error: %s" % e))
                self.say("internal error in the coordinator (it carries on): %s\n%s" % (e, traceback.format_exc()))
                with self.build_lock:
                    self._drop_chain()
        with self.clock:
            convs = list(self.convs.values())
        for v in convs:
            v.dead = True
        self._drop_chain()

    def _drop_chain(self):
        co, self.chain = self.chain, None
        if co is not None:
            try:
                co.close()
            except Exception:
                pass

    def _effective(self):
        """The arrangement actually in force (after any take-over inside the chain), as a Plan."""
        co = self.chain
        if co is None:
            return None
        arr = co.arrangement()
        prim = [(d, ly) for d, ly, role, _ in arr if role == "primary"]
        if len(prim) != len(co.slices):
            return None
        slices = [P.Assign(d, ly[0], ly[1], self.layout.slice_bytes(ly[0], ly[1])) for d, ly in prim]
        idx = {tuple(s.layers): i for i, s in enumerate(slices)}
        extras = [P.Extra(d, idx[tuple(ly)], slices[idx[tuple(ly)]].nbytes, "standby" if role == "standby" else "spare")
                  for d, ly, role, _ in arr if role != "primary" and tuple(ly) in idx]
        views = self.views()
        names = {v.id: v.name for v in views}
        by = {v.id: v for v in views}
        return P.Plan(True, slices, extras, names=names,
                      link_ms=P.link_ms([by[x.node] for x in slices]) if all(x.node in by for x in slices) else None)

    def _idle(self):
        co = self.chain
        if co is not None:
            try:
                self._repath(co)
                co.idle(0.02)
            except Exception as e:
                self.note("the layout stopped working while idle: %s" % e)
                self._mark_failed(e)
                self._drop_chain()
                co = None
        if self.revoked_kick:
            self.revoked_kick = False                       # a Mac was revoked: no Coordinator keeps talking to it
            self._bump()
            self._drop_chain()
            co = None
        if self.n_active > 0:
            return                      # answers in flight: nothing is re-arranged under them (if the
                                        # layout broke, their own failure starts the recovery)
        if self.health is not None:                         # a Mac that may come back keeps its place meanwhile
            keys = None if co is None else {(d, addr[1]) for d, _, role, addr in co.arrangement() if role == "primary"}
            if self.health.undecided(keys):
                return
        views = self.views()
        settled = time.monotonic() - self.changed_at >= self.settle_s
        if co is None:
            new = P.make_plan(self.layout, views, redundancy=self.redundancy)
            if not new.ok:
                self.missing = new.missing
                self.proposal = self._needs(new.proposal)
                self._set_problem(new.message + self._needs_text(self.proposal))
                return
            self.missing = 0
            self.proposal = None
            self._hint_warm(new)                             # the Macs read their weight files while things settle
            if settled:
                self._build(new, "plan")
            return
        cur = self._effective()
        if cur is None:
            return
        by = {v.id: v for v in views}
        invalid = None
        for s in cur.slices:
            v = by.get(s.node)
            if v is None or not v.connected:
                invalid = "%s is not connected" % self._name(s.node)
            elif v.stage >= 2:
                invalid = "%s is backing off for its owner" % v.name
            elif P.need_bytes(self.layout, s.a, s.b) > v.budget:
                invalid = "%s now offers less memory than its layers need" % v.name
        if invalid:
            new = P.make_plan(self.layout, views, redundancy=self.redundancy)
            if new.ok and settled:
                self.note("re-planning: %s" % invalid)
                self._build(new, "re-plan")
            return
        if not settled:
            return
        new = P.make_plan(self.layout, views, redundancy=self.redundancy, keep=cur)
        if not new.ok:
            return
        if new.cuts() != cur.cuts():
            if P.better(new, cur, self.local_device):
                self.note("a better layout is possible now: re-planning while idle")
                self._build(new, "re-plan")
            return
        have = {(e.node, e.slice) for e in cur.extras}
        add = [e for e in new.extras if (e.node, e.slice) not in have]
        if add:
            self._add_extras(new, add)

    def _needs(self, prop):
        """For a proposal (the plan that would work if files were fetched): what each Mac would
        have to download.  -> dict(text, needs={device: {...}}) or None."""
        if prop is None or self.manifest is None:
            return None
        from . import model as M
        with self.lock:
            infos = {d: l.info for (d, s), l in self.links.items() if s == 0}
        by = {e["file"]: e["size"] for e in self.manifest["shards"]}
        needs = {}
        for s in prop.slices:
            info = infos.get(s.node) or {}
            here = set((info.get("model_have") or {}).get("present") or []) if not info.get("model_complete") else set(by)
            cost = M.slice_cost(self.manifest, s.a, s.b)
            miss = [f for f in cost["files"] if f not in here]
            needs[s.node] = dict(layers=[s.a, s.b], files=cost["files"], bytes=cost["download_bytes"],
                                 needed_bytes=cost["needed_bytes"], overhead_bytes=cost["overhead_bytes"],
                                 missing_files=miss, missing_bytes=sum(by[f] for f in miss), name=self._name(s.node))
        return dict(text=prop.text(), needs=needs, link_ms=prop.link_ms)

    def _needs_text(self, prop):
        if not prop:
            return ""
        lines = []
        for d, n in prop["needs"].items():
            if n["missing_files"]:
                lines.append("  %s needs %d more weight file%s for layers %d–%d: %s. On that Mac: ./swarm get-model --for-plan" % (
                    n["name"], len(n["missing_files"]), "" if len(n["missing_files"]) == 1 else "s", n["layers"][0],
                    n["layers"][1], fmt_gb(n["missing_bytes"])))
        return ("\n" + "\n".join(lines)) if lines else ""

    def _hint_warm(self, plan):
        """Tell each Mac which layers it is about to be asked to load, so it can bring their weight
        files into the OS file cache meanwhile (worker.py, "warm").  Once per Mac and layer range."""
        want = {(s.node, 0): s.layers for s in plan.slices}
        used = dict(want)
        for e in plan.extras:
            slot = self._slot_for(used, e.node)
            if slot is not None:
                used[(e.node, slot)] = plan.slices[e.slice].layers
        with self.lock:
            links = dict(self.links)
        for key, layers in used.items():
            l = links.get(key)
            if l is None or not l.ready() or l.layers == list(layers) or self.warm_sent.get(key) == tuple(layers):
                continue
            self.warm_sent[key] = tuple(layers)
            l.send({"t": "warm", "layers": list(layers)})

    def _set_problem(self, msg):
        """Remember why the swarm is not serving (status shows it at once) and say it once it
        has lasted a few seconds: while Macs are still starting, the reason changes every moment."""
        now = time.monotonic()
        if self.problem is None or self.problem == "starting":
            self.problem_since, self.problem_said = now, None
        self.problem = msg
        if now - self.problem_since >= 3.0 and self.problem_said != msg and (
                self.problem_said is None or now - self.problem_said_at >= 30.0):
            self.problem_said, self.problem_said_at = msg, now
            self.note("cannot serve right now:\n" + msg)

    def _slot_for(self, used, device):
        slot = 1 if (device, 0) in used else 0
        return slot if (device, slot) not in used else None

    def _load(self, device, slot, layers, results, key):
        with self.lock:
            link = self.links.get((device, slot))
        t0 = time.monotonic()
        if link is None or not link.ready():
            results[key] = (False, "not connected", 0.0)
            return
        if link.layers == list(layers):
            results[key] = (True, "", 0.0)
            return
        r = link.request({"t": "load", "layers": list(layers)}, self.load_timeout)
        dt = time.monotonic() - t0
        if r is None:
            results[key] = (False, "no answer", dt)
        elif not r.get("ok"):
            why = r.get("why") or "refused"
            if why == "over budget":
                why = "its owner guard allows %s, the layers need %s" % (fmt_gb(r.get("budget")), fmt_gb(r.get("need")))
            results[key] = (False, why, dt)
        else:
            results[key] = (True, "", dt)

    def _build(self, plan, what):
        """Load the layers the plan gives each Mac and start a chain over them.  Returns True."""
        self.building = True
        # whose going away does this answer?  (their records stay open until it is done)
        gone = self.health.answered_by() if self.health is not None and self.replans is not None else []
        for k in gone:
            self.health.outcome(k, "replanned", going_on=True)
        try:
            ok = self._build2(plan, what)
            if ok:
                self.replans = 0 if self.replans is None else self.replans + 1
            return ok
        finally:
            self.building = False
            for k in gone:
                self.health.outcome(k, "replanned")

    def _build2(self, plan, what):
        t0 = time.monotonic()
        self._bump()
        self._drop_chain()
        self._hint_warm(plan)
        used = {}
        for s in plan.slices:
            used[(s.node, 0)] = s.layers
        extra_at = []
        for e in plan.extras:
            slot = self._slot_for(used, e.node)
            if slot is None:
                continue
            used[(e.node, slot)] = plan.slices[e.slice].layers
            extra_at.append((e, slot))
        with self.lock:
            links = dict(self.links)
        # free what is no longer wanted first, so a Mac never holds old and new layers together
        waits = []
        for key, l in links.items():
            if l.ready() and l.layers is not None and used.get(key) != l.layers:
                th = threading.Thread(target=l.request, args=({"t": "unload"}, 20.0), daemon=True)
                th.start()
                waits.append(th)
        for th in waits:
            th.join(25.0)
        results, threads = {}, []
        for key, layers in used.items():
            th = threading.Thread(target=self._load, args=(key[0], key[1], layers, results, key), daemon=True)
            th.start()
            threads.append(th)
        for th in threads:
            th.join(self.load_timeout + 5.0)
        bad = [(s, results.get((s.node, 0), (False, "no answer", 0.0))) for s in plan.slices
               if not results.get((s.node, 0), (False,))[0]]
        if bad:
            for s, r in bad:
                with self.lock:
                    l = self.links.get((s.node, 0))
                if l is not None:
                    l.suspect_until = time.monotonic() + 5.0      # leave it out of the next plan for a moment
                self.note("%s could not load layers %d–%d: %s" % (self._name(s.node), s.a, s.b, r[1]))
            self._changed()
            return False
        load_s = max([r[2] for r in results.values()] or [0.0])
        extras = [(e, slot) for e, slot in extra_at if results.get((e.node, slot), (False,))[0]]
        plan.extras = [e for e, _ in extras]
        if len(plan.extras) == 1:
            plan.extras[0].kind = "spare"
        shadow = len(extras) > 1
        self.cfg_kw = dict(goodbye=True, log="coord", detect_ms=self.detect_ms,
                           hang_s=self.hang_s, rejoin_s=1.0, hello_s=5.0, risk_shadow=True,
                           hedge_ms=30.0 if self.model["kind"] == "standin" else 250.0)
        cfg = Cfg(**dict(self.cfg_kw, shadow=shadow, hedge=shadow))
        pin = lambda d, slot: node_addr(d, slot) + (d,)      # noqa: E731
        chain = [pin(s.node, 0) for s in plan.slices]
        others = [pin(e.node, slot) for e, slot in extras]
        try:
            co = ChainCoordinator(chain, others if shadow else (), () if shadow else others, cfg,
                                  sec=self.net.sec, dialer=self._dial_data, fits=self._fits, top_k=self.top_k,
                                  grace_s=self.grace_s, log=self._chain_note, path_key=self.path_key_of,
                                  health=self.health)
        except Exception as e:
            self.note("could not start the chain: %s" % e)
            self._mark_failed(e)
            self._changed()
            return False
        self.chain, self.plan, self.problem = co, plan, None
        self.last_build = dict(seconds=round(time.monotonic() - t0, 2), load_s=round(load_s, 2), what=what)
        self.note("%s: %s  (ready in %.1f s, weights loaded in %.1f s)" % (
            what, plan.text(), time.monotonic() - t0, load_s))
        self._hist_plan()
        return True

    def _add_extras(self, plan, add):
        co = self.chain
        used = {(d, addr[1]): ly for d, ly, _, addr in co.arrangement()}
        for e in add:
            slot = self._slot_for(used, e.node)
            if slot is None:
                continue
            layers = plan.slices[e.slice].layers
            res = {}
            self._load(e.node, slot, layers, res, 0)
            if not res[0][0]:
                with self.lock:
                    l = self.links.get((e.node, slot))
                if l is not None:
                    l.suspect_until = time.monotonic() + 10.0
                continue
            used[(e.node, slot)] = layers
            co.add_worker(node_addr(e.node, slot) + (e.node,))
            n_extra = sum(1 for _, _, role, _ in co.arrangement() if role != "primary") + 1
            if n_extra > 1 and not co.cfg.shadow:
                co.cfg.shadow = co.cfg.hedge = True
            with self.clock:
                others = [v.co for v in self.convs.values() if v.co is not None]
            for oc in others:                            # every conversation's Coordinator learns of it too
                oc.add_worker(node_addr(e.node, slot) + (e.node,))      # (thread-safe: goes through its queue)
                oc.cfg.shadow, oc.cfg.hedge = co.cfg.shadow, co.cfg.hedge
            self.note("%s now also holds layers %d–%d as a %s for %s (loaded in %.1f s)" % (
                self._name(e.node), layers[0], layers[1], "standby" if co.cfg.shadow else "warm spare",
                self._name(plan.slices[e.slice].node), res[0][2]))
        self._changed_quiet()

    def _changed_quiet(self):
        pass

    def _chain_note(self, text):
        if text.startswith("promote ") or text.startswith("goodbye") or text.startswith("drop "):
            self.events.append((time.time(), "chain: " + text.replace("node:", "")))

    def _mark_failed(self, e):
        if self.health is not None:
            return                                          # self.health knows who can be planned with
        dev = getattr(e, "device", None)
        if dev and not getattr(e, "leaving", False):
            with self.lock:
                l = self.links.get((dev, 0))
            if l is not None:
                l.suspect_until = time.monotonic() + 2.0

    def _probe(self, wait=1.5):
        """Before planning after a failure: which links still answer?"""
        t0 = time.monotonic()
        with self.lock:
            links = list(self.links.values())
        for l in links:
            l.pings.append(t0)
            l.send({"t": "ping"})
        end = t0 + wait
        while time.monotonic() < end and any(l.alive and l.last_heard < t0 for l in links):
            time.sleep(0.02)
        for l in links:
            if l.alive and l.last_heard < t0:
                l.suspect_until = time.monotonic() + 5.0

    # ---- the layout generation
    def _bump(self):
        """The layout is being (re)built: every Coordinator made for the old one is finished.
        Setting .superseded makes its event loop raise within 50 ms, in its own thread, so a
        conversation in the middle of a token lets go at once instead of waiting for a time-out."""
        self.plan_gen += 1
        with self.clock:
            convs = list(self.convs.values())
        for v in convs:
            co = v.co
            if co is not None:
                co.superseded = True

    def _new_chain(self, on_stall=None):
        """A Coordinator of its own for one conversation, over the arrangement in force (read from
        the anchor, so it follows take-overs that happened inside the chain).  build_lock held."""
        co = self.chain
        arr = co.arrangement()
        prim = [(d, addr) for d, ly, role, addr in arr if role == "primary"]
        if len(prim) != len(co.slices):
            raise NeedReplan("a slice has no Mac right now")
        pin = lambda d, addr: tuple(addr) + (d,)             # noqa: E731
        others = [pin(d, addr) for d, ly, role, addr in arr if role != "primary"]
        shadow = bool(co.cfg.shadow)
        cfg = Cfg(**dict(self.cfg_kw, shadow=shadow, hedge=shadow))
        return ChainCoordinator([pin(d, a) for d, a in prim], others if shadow else (), () if shadow else others,
                                cfg, sec=self.net.sec, dialer=self._dial_data, fits=self._fits, top_k=self.top_k,
                                grace_s=self.grace_s, path_key=self.path_key_of, health=self.health,
                                on_stall=on_stall)

    # ---- conversations
    def _est(self, conv):
        """What a conversation's state costs across the chain, by the measured rule of thumb."""
        return self.conv_base + self.conv_per_token * len(conv.ids)

    def _new_conv(self, key=None):
        self.conv_seq += 1
        v = Conv("c%d" % self.conv_seq, key)
        self.convs[v.id] = v
        if key is not None:
            self.by_key[key] = v
        return v

    def _forget(self, conv):
        """clock held.  The conversation's thread closes its Coordinator (the workers drop the
        session and its memory) and ends."""
        conv.dead = True
        self.convs.pop(conv.id, None)
        if conv.key is not None and self.by_key.get(conv.key) is conv:
            del self.by_key[conv.key]

    def _evict(self, room_for_new=False):
        """clock held.  Idle conversations go, least recently used first, while more are kept than
        allowed or their state is estimated above the budget.  Conversations with a request
        running or waiting are never touched."""
        while True:
            n = len(self.convs) + (1 if room_for_new else 0)
            est = sum(self._est(v) for v in self.convs.values()) + (self.conv_base if room_for_new else 0)
            if n <= self.max_kept and est <= self.state_budget:
                return True
            idle = [v for v in self.convs.values() if not v.busy]
            if not idle:
                return False
            self._forget(min(idle, key=lambda v: v.used))
            self.served["evicted"] += 1

    def _has_room(self):
        return (len(self.convs) < self.max_kept and
                sum(self._est(v) for v in self.convs.values()) + self.conv_base <= self.state_budget)

    def _pick(self, messages, thinking, ids, text, session):
        """clock held.  Which conversation does a request belong to?  -> (conv, ids, text, late)

          with a session id   the conversation of that id (made if new).  If it is busy the
                              request waits for it; nothing else may use it.
          without             1. an idle conversation this request continues exactly (its messages
                                 plus the answer it gave plus something new);
                              2. else the idle conversation sharing the longest prefix of token
                                 ids, when that prefix is at least half of what it holds (an
                                 edit, a regeneration, the same question again);
                              3. else a new conversation if there is room for one;
                              4. else the idle one sharing the longest prefix (rolled back to
                                 it), or, with nothing in common, the least recently used idle
                                 conversation is forgotten to make room."""
        if session is not None:
            conv = self.by_key.get(session) or self._new_conv(session)
            if conv.busy:
                if ids is None:
                    ids, text = self.prompter.build(messages, thinking)      # checks it; redone at its turn
                return conv, ids, text, messages is not None
            if ids is None:
                ext = self.prompter.extend(conv.last, messages, thinking)
                ids, text = ext if ext is not None else self.prompter.build(messages, thinking)
            return conv, ids, text, False
        idle = sorted((v for v in self.convs.values() if not v.busy and v.key is None), key=lambda v: -v.used)
        if ids is None:
            for v in idle:
                ext = self.prompter.extend(v.last, messages, thinking)
                if ext is not None:
                    return v, ext[0], ext[1], False
            ids, text = self.prompter.build(messages, thinking)
        best, L = None, 0
        for v in idle:
            n = chatfmt.common_prefix(v.ids, ids)
            if n > L:
                best, L = v, n
        if best is not None and 2 * L >= len(best.ids):
            return best, ids, text, False
        if self._has_room():
            return self._new_conv(), ids, text, False
        if best is not None:
            return best, ids, text, False
        self._evict(room_for_new=True)
        return self._new_conv(), ids, text, False

    def _start(self, job):
        """clock held."""
        conv = job.conv
        conv.busy = True
        self.n_active += 1
        self.served["peak_active"] = max(self.served["peak_active"], self.n_active)
        if conv.thread is None:
            conv.thread = threading.Thread(target=self._conv_loop, args=(conv,), daemon=True, name="conv-" + conv.id)
            conv.thread.start()
        conv.jobs.put(job)

    def _job_done(self, conv):
        with self.clock:
            self.n_active -= 1
            conv.used = time.monotonic()
            if conv.pending:                             # same session, next request: to the back of the line
                self.waitq.append(conv.pending.popleft())
            else:
                conv.busy = False
            while self.waitq and self.n_active < self.max_conv:
                self._start(self.waitq.popleft())
            self._evict()

    def _conv_loop(self, conv):
        try:
            while not self.stop.is_set() and not conv.dead:
                try:
                    job = conv.jobs.get(timeout=0.25)
                except queue.Empty:
                    self._conv_idle(conv)
                    continue
                conv.job = job
                try:
                    self._run_job(conv, job)
                except Exception as e:
                    import traceback
                    self.events.append((time.time(), "internal error: %s" % e))
                    self.say("internal error in the coordinator (it carries on): %s\n%s" % (e, traceback.format_exc()))
                    job.out.put(("error", "internal error: %s" % e))
                    self._close_chain(conv)
                finally:
                    conv.job = None
                    self._hist_answer(conv, job)
                    self._job_done(conv)
        finally:
            self._close_chain(conv)
            while True:                                  # never leave a requester waiting
                try:
                    conv.jobs.get_nowait().out.put(("error", "the swarm is stopping"))
                except queue.Empty:
                    break

    def _conv_idle(self, conv):
        """Between answers: keep the conversation's connections serviced (goodbyes are answered,
        a take-over by a spare happens now and not at the next question).  If the layout was
        rebuilt, or its chain broke, the state on the workers is gone: forget the conversation."""
        co = conv.co
        if co is None:
            return
        try:
            if conv.gen != self.plan_gen:
                raise Superseded("the layout changed")
            self._repath(co)
            co.idle(0.01)
        except Exception:
            self._close_chain(conv)
            with self.clock:
                if not conv.busy:
                    self._forget(conv)

    def _close_chain(self, conv):
        co, conv.co = conv.co, None
        if co is not None:
            try:
                co.close()
            except Exception:
                pass

    def _conv_chain(self, conv, first):
        """This conversation's Coordinator on the layout in force; made (and the layout itself
        made, if there is none) when needed.  Raises Unavailable."""
        co = conv.co
        if co is not None and conv.gen == self.plan_gen and not co.superseded:
            return co
        self._close_chain(conv)
        with self.build_lock:
            if self.chain is None:
                if self.recover_fail and self.recover_fail[0] == self.plan_gen and not first:
                    raise Unavailable(self.recover_fail[1])
                self._recover(first)
            conv.co, conv.gen = self._new_chain(lambda dev: self._on_stall(conv, dev)), self.plan_gen
        return conv.co

    def _on_stall(self, conv, device):
        """An answer waits for a Mac that went quiet: one short notice to whoever reads it."""
        t0 = self.health.incident(device)
        if conv.job is not None and (t0 is None or conv.job.told != t0):
            conv.job.told = t0
            conv.job.out.put(("note", "reconnecting to %s ..." % self._name(device)))

    def _recover_shared(self, conv, gen_seen, err, job):
        """A conversation's chain failed mid-answer.  The first conversation to get here lays the
        model out again, ONCE, for everybody: the others (kicked out of the old layout by _bump)
        find a newer generation and only make themselves a Coordinator on it.  -> seconds it took."""
        t0 = time.monotonic()
        mine = False
        if self.health is not None:
            for k in self.health.answered_by():
                if k[1] == 0:
                    self.health.replayed(k, len(job.ids) + len(job.run.get("gen", ())))
        with self.build_lock:
            if self.plan_gen == gen_seen:
                mine = True
                self.note("mid-answer: %s" % err)
                job.out.put(("note", "A Mac left in the middle of the answer (%s). Laying the model out again ..." % err))
                self._mark_failed(err)
                self._bump()
                self._drop_chain()
                try:
                    self._recover(first=False, left=getattr(err, "leaving", False))
                except Unavailable as u:
                    self.recover_fail = (self.plan_gen, str(u))
                    raise
            co = self._conv_chain(conv, first=False)
        dt = time.monotonic() - t0
        if mine:
            job.out.put(("note", "Back after %.1f s (weights reloaded in %.1f s): %s. Replaying the "
                         "conversation and continuing." % (dt, self.last_build["load_s"], self.plan.text())))
        else:
            job.out.put(("note", "The model was laid out again (%s). Replaying the conversation and "
                         "continuing." % self.plan.text()))
        return co, dt

    # ---- jobs
    def _feed(self, co, ids):
        cur = co.tokens
        done0 = min(s.done for s in co.slices)
        L = chatfmt.common_prefix(cur, ids)
        if L == len(cur):
            if len(ids) > L:
                co.start(ids[L:])
        elif L == len(ids):
            co.rewind(len(cur) - (L - 1), ids[L - 1])
        else:
            co.rewind(len(cur) - L, ids[L])
            co.start(ids[L + 1:])
        return min(L, done0)

    def _run_job(self, conv, job):
        o = job.opts
        if job.late and job.messages is not None:        # it waited for its conversation: continue from what that holds now
            thinking = bool(o.get("thinking"))
            ext = self.prompter.extend(conv.last, job.messages, thinking)
            job.ids, job.prompt_text = ext if ext is not None else self.prompter.build(job.messages, thinking)
        ids = [int(x) for x in job.ids]
        max_tokens = int(o.get("max_tokens") or 512)
        temp = float(o.get("temperature") or 0.0)
        sample = (temp, float(o.get("top_p") or 1.0), int(o.get("seed") or 0)) if temp > 0 else None
        gen, stamps, recoveries = [], [], []
        finish = "length"
        reused = None
        t0 = time.monotonic()
        attempts = 0
        snap0 = frames0 = None
        n0 = 0
        res_frames = {}
        co = None
        peak = self.n_active
        job.run = dict(gen=gen, stamps=stamps, t0=t0, peak=peak)
        while True:
            try:
                if co is None:
                    co = self._conv_chain(conv, first=not attempts)
                co.sample = sample
                if not gen:
                    self._repath(co)                         # between answers, never inside one
                r = self._feed(co, ids + gen)
                if reused is None:
                    reused = r
                    job.run["reused"] = r
                self._hist_holders(job, co)
                snap0 = frames0 = None
                while len(gen) < max_tokens:
                    if job.cancel.is_set():
                        finish = "cancelled"
                        break
                    tok = int(co.generate(1)[0])
                    now = time.monotonic()
                    stamps.append(now - t0)
                    self.tok_stamps.append(now)
                    peak = max(peak, self.n_active)
                    job.run["peak"] = peak
                    if snap0 is None:                       # after the first token: the prompt is behind us
                        try:
                            snap0 = co.timing_snapshot()
                            frames0 = {k: list(v) for k, v in co.frames.items()}
                            n0 = len(stamps)
                        except Superseded:
                            raise
                        except Exception:
                            snap0 = {}
                    if tok in self.stop_ids:
                        finish = "stop"
                        break
                    gen.append(tok)
                    job.out.put(("tok", tok))
                break
            except Unavailable as e:
                self._close_chain(conv)
                job.out.put(("error", str(e)))
                return
            except Exception as e:
                attempts += 1
                gen_seen = conv.gen
                self._close_chain(conv)
                co = None
                if attempts > 5:
                    job.out.put(("error", "gave up after %d failures in one answer; last: %s" % (attempts, e)))
                    return
                try:
                    co, dt = self._recover_shared(conv, gen_seen, e, job)
                except Unavailable as u:
                    job.out.put(("error", str(u)))
                    return
                except Exception as e2:                     # the new layout broke at once: next round decides
                    self.events.append((time.time(), "recovery: %s" % e2))
                    continue
                recoveries.append(round(dt, 2))
                job.run["recoveries"] = len(recoveries)
        job.run["finish"] = finish
        self._hist_holders(job, co)
        first = stamps[0] if stamps else None
        tps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 and stamps[-1] > stamps[0] else None
        res = dict(finish=finish, prompt_tokens=len(ids), completion_tokens=len(gen), reused_tokens=reused or 0,
                   fed_tokens=len(ids) - (reused or 0), first_token_s=first, tok_s=tps, seed=o.get("seed"),
                   recoveries=recoveries, total_s=time.monotonic() - t0, conversation=conv.id, concurrent=peak)
        timing = None
        try:
            if co is not None and snap0 and len(stamps) > n0:
                timing = co.timing_between(snap0, co.timing_snapshot())
                for row in timing or []:
                    row["name"] = self._name(row["device"])
                if o.get("return_ids") and timing:
                    # messages on each slice's own connection per generated token (the two stats
                    # requests of the timing itself taken out): the "one exchange per token" check
                    per = len(stamps) - n0
                    res_frames = {}
                    for s in co.slices:
                        f1, f0 = co.frames.get(s.primary.addr), (frames0 or {}).get(s.primary.addr)
                        if f1 and f0:
                            res_frames[str(s.idx)] = [(f1[0] - f0[0] - 1) / per, (f1[1] - f0[1] - 1) / per]
        except Exception:
            timing = None
        res["timing"] = timing
        if o.get("return_ids") and timing:
            res["frames_per_token"] = res_frames
        if o.get("return_ids"):                             # asked for by the requester; never stored
            res.update(ids=list(gen), prompt_ids=list(ids))
            try:                                            # positions each slice's worker has computed, ever
                res["worker_steps"] = {str(v["slice"]): v.get("steps") for v in co.worker_stats(2.0).values()
                                       if v.get("role") == "primary"}
            except Exception:
                pass
        try:
            answer = self.tok.decode(gen)
        except Exception:
            answer = ""
        conv.last = chatfmt.Last(job.messages, bool(o.get("thinking")), job.prompt_text, ids + gen, answer) \
            if job.messages is not None else None
        conv.ids = ids + gen
        conv.tok_s, conv.answers = tps, conv.answers + 1
        if co is not None and co.state_bytes is not None:
            conv.measured = co.state_bytes
        res["state_bytes"] = conv.measured
        self.served["answers"] += 1
        self.served["tokens"] += len(gen)
        self.last_stats = dict(tok_s=tps, first_token_s=first, tokens=len(gen), at=time.time(),
                               recoveries=len(recoveries), timing=timing, concurrent=peak)
        job.out.put(("done", res))

    def _recover(self, first, left=False):
        """Get a working layout (the anchor chain) or raise Unavailable with words a person can
        act on.  build_lock held.  left: the Mac said goodbye, so there is no point in waiting."""
        if not first and self.health is None:
            self._probe()
        new = None
        until = time.monotonic() + (0.0 if first or left or self.health is None else self.health.cfg.rejoin_wait_s)
        for attempt in range(4):
            new = P.make_plan(self.layout, self.views(), redundancy=self.redundancy)
            while not new.ok and self.health is not None and not self.stop.is_set() and (
                    time.monotonic() < until or self.health.undecided()):
                time.sleep(0.1)                             # another one may still come back, or this one start again
                new = P.make_plan(self.layout, self.views(), redundancy=self.redundancy)
            if not new.ok:
                break
            if self._build(new, "plan" if first else "re-plan"):
                return
        msg = new.message if new is not None and not new.ok else "the Macs could not load the layers (see the node's log)"
        self._set_problem(msg)
        if first:
            raise Unavailable("The swarm cannot serve right now.\n%s" % msg)
        raise Unavailable("A Mac left in the middle of the answer and the Macs that remain cannot hold the whole "
                          "model, so this answer stops here.\n%s\nThe service recovers by itself when a Mac "
                          "comes back." % msg)

    # ================================================================== public: requests
    def chat(self, messages=None, opts=None, prompt_ids=None, session=None, origin="local", via="control"):
        """Queue one generation.  Returns a Job (iterate job.events()).  Raises Busy.
        session: the conversation's id, if the client gave one (see _pick)."""
        opts = dict(opts or {})
        if opts.get("seed") is None:
            opts["seed"] = secrets.randbelow(2 ** 31)
        ids = text = None
        if prompt_ids is not None:
            ids, messages = [int(x) for x in prompt_ids], None
        else:
            if opts.get("thinking") is None:
                opts["thinking"] = self.think_default
            messages = chatfmt._norm(messages)
        if session is not None:
            session = str(session)[:200]
        with self.clock:
            queued = len(self.waitq) + sum(len(v.pending) for v in self.convs.values())
            if self.n_active >= self.max_conv and queued >= self.max_queue:
                raise Busy("%d answers are being generated and %d more requests are waiting; try again in a "
                           "moment" % (self.n_active, queued))
            conv, ids, text, late = self._pick(messages, bool(opts.get("thinking")), ids, text, session)
            if not ids:
                if not conv.busy and not conv.ids:
                    self._forget(conv)
                raise ValueError("empty prompt")
            job = Job(ids, text, messages, opts, self.tok)
            job.conv, job.late = conv, late
            job.origin, job.via = origin, via
            if conv.busy:
                conv.pending.append(job)
            elif self.n_active < self.max_conv:
                self._start(job)
            else:
                conv.busy = True                         # reserved: nobody else may match it meanwhile
                self.waitq.append(job)
        return job

    def reset(self, session=None):
        """Forget a conversation (by its session id), or every idle one."""
        with self.clock:
            if session is not None:
                v = self.by_key.get(str(session)[:200])
                if v is not None and not v.busy:
                    self._forget(v)
                return
            for v in [v for v in self.convs.values() if not v.busy]:
                self._forget(v)

    def hints(self):
        """Things that would make it faster and that can be known for sure.  Today one: a Mac
        of the chain is reached over Wi-Fi although both it and this Mac HAVE Thunderbolt ports
        (as their own port lists say).  The gain is worked out from the measured round trip and,
        when one conversation ran alone, the last answer's speed; nothing is guessed."""
        out = []
        co = self.chain
        if co is None:
            return out
        try:
            from . import links
            mine = set(links.hardware_kinds())
            prim = {d for d, ly, role, addr in co.arrangement() if role == "primary"}
        except Exception:
            return out
        with self.lock:
            infos = {d: l.info for (d, s), l in self.links.items() if s == 0}
        for d in sorted(prim):
            if d == self.local_device:
                continue
            best = self._best(d)
            theirs = set((infos.get(d) or {}).get("hw_ports") or [])
            if best is None or best["kind"] not in ("wifi",) or best["rtt_ms"] is None or best["rtt_ms"] < 3.0:
                continue
            if "thunderbolt" not in mine or "thunderbolt" not in theirs:
                continue
            text = ("%s is reached over Wi-Fi: %.1f ms per token goes to that link. Both Macs have Thunderbolt ports; "
                    "joined by a Thunderbolt cable that link would take well under 1 ms" % (self._name(d), best["rtt_ms"]))
            ls = self.last_stats
            if ls and ls.get("tok_s") and ls.get("concurrent", 1) <= 1:
                T = 1e3 / ls["tok_s"]
                saved = best["rtt_ms"] - 0.5
                if T - saved > 1.0:
                    text += " (at the last answer's %.1f tokens/s that would be about %.1f tokens/s)" % (ls["tok_s"], 1e3 / (T - saved))
            out.append(dict(key="cable:" + d, device=d, kind="cable", text=text + ". The swarm starts using it by itself."))
        return out

    def _files_row(self, info):
        """Which of the model's weight files a Mac has: counts and layer ranges."""
        h = info.get("model_have")
        if info.get("model_complete") or (h is None and info.get("has_model")):
            return dict(complete=True, layers=[[0, self.layout.n_layers]], files=None, of_files=None, bytes=None)
        if not h:
            return dict(complete=False, layers=[], files=0, of_files=None, bytes=0)
        return dict(complete=False, layers=h.get("ranges"), files=h.get("files"), of_files=h.get("of_files"),
                    bytes=h.get("bytes"), embed=h.get("embed"), head=h.get("head"))

    def _shards_row(self, plan):
        """For the plan in force: per slice, the weight files it needs and how many bytes of
        them are not its own layers (sharding that does not follow the layers)."""
        if self.manifest is None:
            return None
        from . import model as M
        rows = []
        try:
            for s in (plan.slices if plan is not None else []):
                c = M.slice_cost(self.manifest, s.a, s.b)
                rows.append(dict(node=s.node, layers=[s.a, s.b], files=len(c["files"]), file_bytes=c["download_bytes"],
                                 needed_bytes=c["needed_bytes"], overhead_bytes=c["overhead_bytes"]))
        except Exception:
            return None
        return dict(weight_files=len(self.manifest["shards"]), whole_model_bytes=sum(e["size"] for e in self.manifest["shards"]),
                    not_loaded=self.manifest.get("not_loaded") or {}, slices=rows)

    def conversations(self):
        """Numbers only: no text, no ids, not even the session id a client chose."""
        now = time.monotonic()
        with self.clock:
            convs = list(self.convs.values())
            queued = len(self.waitq) + sum(len(v.pending) for v in convs)
            active = self.n_active
        rows = [dict(id=v.id, session=v.key is not None, active=bool(v.busy), tokens=len(v.ids),
                     state_bytes_est=self._est(v), state_bytes_measured=v.measured,
                     idle_s=None if v.busy else round(now - v.used, 1),
                     tok_s=round(v.tok_s, 2) if v.tok_s else None, answers=v.answers) for v in convs]
        w = 3.0
        n = sum(1 for t in list(self.tok_stamps) if now - t <= w)
        return dict(active=active, waiting=queued, kept=len(convs), max_active=self.max_conv, max_kept=self.max_kept,
                    max_waiting=self.max_queue, state_bytes_est=sum(r["state_bytes_est"] for r in rows),
                    state_budget_bytes=self.state_budget, per_conversation_bytes=self.conv_base,
                    per_token_bytes=self.conv_per_token, aggregate_tok_s=round(n / w, 2) if active else 0.0,
                    window_s=w, answers=self.served["answers"], tokens=self.served["tokens"],
                    evicted=self.served["evicted"], peak_active=self.served["peak_active"], list=rows)

    def _health_row(self, device):
        """The Mac's state for people: that of its worst worker process that is in use."""
        if self.health is None:
            return None
        with self.lock:
            keys = [k for k in list(self.links) + list(self.held) if k[0] == device]
        rows = [r for r in (self.health.row(k) for k in sorted(set(keys)) or [(device, 0)]) if r is not None]
        return max(rows, key=lambda r: HL.NAMES.index(r["state"])) if rows else None

    def status(self):
        now = time.time()
        with self.lock:
            links = dict(self.held)
            links.update(self.links)
        co = self.chain
        roles = {}
        if co is not None:
            try:
                for d, ly, role, addr in co.arrangement():
                    roles[(d, addr[1])] = (role, ly)
            except Exception:
                pass
        nodes = []
        seen = set()
        for (device, slot), l in sorted(links.items()):
            if slot != 0:
                continue
            seen.add(device)
            info, g = l.info, l.guard
            held = []
            used = 0
            for (d2, s2), l2 in sorted(links.items()):
                if d2 == device and l2.layers is not None:
                    role = roles.get((d2, s2), ("loaded", l2.layers))[0]
                    held.append({"layers": l2.layers, "role": role, "bytes": l2.slice_bytes})
                    used += l2.slice_bytes or 0
            warn = []
            stage = g.get("stage", 3)
            need = ((self.proposal or {}).get("needs") or {}).get(device) if co is None else None
            if need and need["missing_files"]:
                warn.append("needs %s of weight files for layers %d–%d (./swarm get-model --for-plan there)" % (
                    fmt_gb(need["missing_bytes"]), need["layers"][0], need["layers"][1]))
            elif not info.get("has_model"):
                warn.append("model files not complete (run ./swarm get-model there)")
            elif info.get("model_fp") != self.model["fp"]:
                warn.append("different model files than the coordinator")
            if info.get("awdl_up") and not info.get("awdl_helper"):
                warn.append("AWDL is up (halves speed over Wi-Fi)")
            if stage > 0:
                warn.append("owner guard: %s%s" % (STAGES[min(stage, 4)], " (%s)" % ", ".join(info["reasons"])
                                                   if info.get("reasons") else ""))
            if l.leaving:
                warn.append("leaving")
            nodes.append(dict(
                device=device, name=info.get("name") or device,
                role="coordinator + worker" if device == self.local_device else "worker",
                connected=l.ready(), via=self._via(l), held=held, mem_used=used,
                mem_offered=info.get("node_budget"), rtt_ms=round(l.rtt, 2) if l.rtt is not None else None,
                path=self.path_status(device, l), ifaces=info.get("ifaces"),
                model_files=self._files_row(info), needs=need, warm=info.get("warm"), last_load=info.get("last_load"),
                memory=[dict(slot=s2, **(l2.info.get("memory") or {})) for (d2, s2), l2 in sorted(links.items())
                        if d2 == device and l2.info.get("memory")],
                awdl=("up" if info.get("awdl_up") else "down") if info.get("awdl_up") is not None else "n/a",
                awdl_helper=bool(info.get("awdl_helper")), stage=stage, stage_name=STAGES[min(stage, 4)],
                chip=info.get("chip"), os=info.get("os"), has_model=bool(info.get("has_model")), warnings=warn,
                health=self._health_row(device)))
            if l.kept:
                nodes[-1]["last_seen"] = time.time() - (time.monotonic() - l.last_heard)
        for device, p in sorted(self.home.peers().items()):
            if device not in seen and device != self.local_device:
                nodes.append(dict(device=device, name=p.get("name") or device, role="worker", connected=False,
                                  via=None, held=[], mem_used=0, mem_offered=None, rtt_ms=None, awdl="n/a",
                                  path=None, ifaces=None, model_files=None, needs=None, warm=None, last_load=None, memory=[],
                                  awdl_helper=False, stage=None, stage_name="not connected", chip=None, os=None,
                                  has_model=None, last_seen=p.get("last_seen"), health=self._health_row(device),
                                  warnings=["revoked" if p.get("revoked") else "not connected"]))
        try:
            plan = self._effective() if co is not None else None
        except Exception:
            plan = self.plan
        return dict(time=now, network=self.node.get("network"), model=self.model["id"],
                    coordinator=self.node.get("name"), serving=co is not None, busy=self.busy, waiting=self.waiting,
                    conversations=self.conversations(),
                    proposal=(dict(text=self.proposal["text"]) if self.proposal and co is None else None),
                    shards=self._shards_row(plan), hints=self.hints(),
                    plan=plan.text() if plan is not None else None, problem=None if co is not None else self.problem,
                    link_ms_per_token=getattr(plan, "link_ms", None) if plan is not None else None,
                    paths_probed_s_ago=round(time.monotonic() - self.probed_at, 1) if self.probed_at else None,
                    layout_source=self.layout.source, model_bytes=self.layout.total,
                    last=self.last_stats, api=self.api_addr, secure=self.net.secure, nodes=nodes,
                    replans=self.replans or 0, health=None if self.health is None else vars(self.health.cfg),
                    building=self.building, missing=0 if co is not None else self.missing,
                    n_layers=self.layout.n_layers,
                    events=[(round(t, 1), s) for t, s in list(self.events)[-12:]])
