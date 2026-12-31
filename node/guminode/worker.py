"""The worker process of a node: gumichain's Worker plus what the beta needs.

    python3 -m guminode.worker --port 7700 --slot 0 --home ~/.gumi ... --ctl-stdin --start-unloaded

It is a *floating* worker: it holds no layers until the coordinator tells it which to load.
Added here (the chain protocol itself is untouched: see gumichain/worker.py):

  reverse attach   the worker dials the coordinator and that connection is then used exactly
                   as if the coordinator had dialled the worker.  The first frame it sends is
                   {"t": "attach", "slot", "nonce"}.  One such connection is the node's standing
                   link ("monitor"); when the coordinator needs another one (the chain's own
                   connection) it asks over the link: {"t": "dialback", "nonce"}.
  node             after hello the worker tells the coordinator what the Mac is and has (name,
                   chip, model files, memory budget of the whole Mac, AWDL): {"t": "node", ...}
  load             refused when the slice (by the model's own layer sizes) is larger than the
                   budget the owner guard gave this worker; the load time is reported
  unload           the coordinator may tell the worker to drop its weights (a re-plan)
  (top-k sampling, want="topk:K", is part of gumichain's worker since wire version 2)
  status           the coordinator's status snapshot, handed to the node agent for `gumi status`
  warm             {"t": "warm", "layers"}: the coordinator says which layers this worker is about
                   to be asked to load.  The worker reads the weight files of those layers once, in
                   the background and at low I/O priority, so that they are in the OS file cache
                   when the load comes (only while the owner guard lets this Mac serve)
  memory           what the process holds before and after an unload (resident memory and, with
                   MLX, its active and cached bytes); after dropping an engine the engine's own
                   cleanup hook is called if it has one and MLX's buffer cache is cleared
  health           a boot id (which process is this?); "resume": how far a conversation's state goes,
                   so that a coordinator that lost the connection continues instead of replaying;
                   "probe": is the engine working?; "reach": can this Mac reach that one?; and the
                   standing link is dialled again when nothing has come over it for a while (../HEALTH.md)
  taking turns     several conversations (each with its own coordinator connection and its own
                   session here) are served in the order their requests arrive: the engine lock
                   is first-come-first-served (FairRLock), so no conversation is starved
"""
import argparse
import collections
import json
import os
import queue
import secrets
import sys
import threading
import time

from . import health, home, netio

if home.SOURCE and os.environ.get("GUMI_TEST_NET"):      # TEST ONLY; not part of an installed Gumi
    from . import testnet
else:
    class testnet:
        wrap = staticmethod(lambda sock: sock)
        via = staticmethod(lambda addr, timeout: addr)

home.add_paths()
import numpy as np                                         # noqa: E402
from gumichain import wire                                # noqa: E402
from gumichain.worker import Worker, _Conn, _Sess         # noqa: E402


T_START = time.time()
QUICK_S = 60.0          # so long after losing the standing link it is dialled with short tries and short pauses


class FairRLock:
    """A re-entrant lock that is granted strictly in arrival order.  (threading.RLock gives no
    order: a thread that releases and asks again at once usually wins.  With several
    conversations on one engine that would let one of them run ahead of the others.)"""

    def __init__(self):
        self._m = threading.Lock()
        self._owner = None
        self._count = 0
        self._waiters = collections.deque()

    def acquire(self, blocking=True, timeout=-1):
        me = threading.get_ident()
        with self._m:
            if self._owner == me:
                self._count += 1
                return True
            if self._owner is None and not self._waiters:
                self._owner, self._count = me, 1
                return True
            if not blocking:
                return False
            ev = threading.Event()
            self._waiters.append((me, ev))
        ev.wait()                                # release() hands the lock to us before setting it
        return True

    def release(self):
        with self._m:
            self._count -= 1
            if self._count:
                return
            if self._waiters:
                self._owner, ev = self._waiters.popleft()
                self._count = 1
                ev.set()
            else:
                self._owner = None

    __enter__ = acquire

    def __exit__(self, *a):
        self.release()


class NodeWorker(Worker):
    def __init__(self, *a, slot=0, coord_addrs=(), coord_device=None, layout=None, name=None,
                 accepting=True, **kw):
        super().__init__(*a, **kw)
        self.slot = slot
        self.coord_addrs = [tuple(x) for x in coord_addrs]
        self.coord_device = coord_device
        self.layout = layout                    # guminode.model.Layout or None
        self.name = name
        self.accepting = accepting              # False: the test firewall (see netio)
        self.node_info = {}
        self.monitor = None                     # the standing link to the coordinator
        self.last_load = None
        self.link_state = None
        self.lock = FairRLock()                 # conversations take turns at the engine (see FairRLock)
        # A conversation's state is dropped when its coordinator says so (it keeps a budget, see
        # Service._evict).  This is only the backstop for sessions nobody dropped.
        self.session_ttl = float(os.environ.get("GUMI_SESSION_TTL_S") or 1800.0)
        self.test_compute = float(os.environ.get("GUMI_TEST_COMPUTE_MS") or 0) / 1e3    # TEST ONLY
        self.warm = None                        # the file-cache warm-up in progress or last finished
        self.warm_gen = 0
        self._manifest = None
        self.disk_bps = float(os.environ.get("GUMI_TEST_DISK_BPS") or 0)     # TEST ONLY: pretend disk speed
        self._tcache = set()
        self.last_unload = None
        self.mem_loaded = self.mem_before_load = None
        self.last_load_info = None
        self.addr_ms = []                       # TEST ONLY: [(address prefix, one-way ms)]
        for part in (os.environ.get("GUMI_TEST_ADDR_MS") or "").split(","):
            if "=" in part:
                self.addr_ms.append((part.split("=")[0].strip(), float(part.split("=")[1])))
        self.dead_prefixes = set()
        self.seen_addrs = set()
        self.boot = secrets.token_hex(6)        # another process, even on the same port, has another one
        self.op = None                          # (since, positions) of the engine call that is running
        self.lost_at = None                     # when the standing link was lost, however it ended
        self.test_hang = os.environ.get("GUMI_TEST_HANG_FILE")        # TEST ONLY

    def _sess(self, sid):
        s = self.sessions.get(sid)
        if s is None:
            now = time.time()
            for k in [k for k, v in self.sessions.items() if now - v.used > self.session_ttl]:
                del self.sessions[k]
            s = self.sessions[sid] = _Sess(self.engine)
        s.used = time.time()
        return s

    def _tx(self, c, h, r, payload=b"", out=False):
        """TEST ONLY path: gumichain's artificial reply delay sleeps in the computing thread, which
        holds the engine lock, so an emulated link would keep the emulated GPU busy.  Here the
        delayed reply goes through the connection's own delay queue instead and the engine is free
        for the next conversation, as with a real link."""
        if out and not (h.get("dm") or h.get("direct")):
            d = self._cdelay(c)
            if d or self.hop_delay or self.hop_jitter or self.stall_prob:
                c.send_later(d + self._delay(), r, payload)
                return
        super()._tx(c, h, r, payload, out)

    # ---- TEST ONLY: links with different delays, and links that go away ---------------------------
    # GUMI_TEST_ADDR_MS="127.0.2.=0.2,127.0.1.=4.65": one-way delay in ms for connections whose
    # address at this end or at the far end starts with the prefix (a "network").
    def _cdelay(self, c):
        d = getattr(c, "t_delay", None)
        if d is None:
            d = 0.0
            if self.addr_ms:
                ends = []
                for fn in (c.sock.getsockname, c.sock.getpeername):
                    try:
                        ends.append(fn()[0])
                    except Exception:
                        pass
                c.t_ends = ends
                for prefix, ms in self.addr_ms:
                    if any(e.startswith(prefix) for e in ends):
                        d = ms / 1e3
                        break
            c.t_delay = d
        return d

    def _addr_dead(self, host):
        return any(host.startswith(p) for p in self.dead_prefixes)

    def _ifaces_changed(self, old, new):
        """A test interface disappeared: what a pulled cable does.  Connections over it end, and
        nothing new is accepted on it or dialled over it."""
        net = lambda a: a.rsplit(".", 1)[0] + "."            # noqa: E731
        self.dead_prefixes = {net(a) for a in self.seen_addrs - set(new)} if self.addr_ms else set()
        self.seen_addrs |= set(new)
        if not self.dead_prefixes:
            return
        for c in list(self.conns):
            self._cdelay(c)
            if any(self._addr_dead(e) for e in getattr(c, "t_ends", [])):
                try:
                    c.sock.shutdown(2)
                except OSError:
                    pass

    # ---- health (see ../HEALTH.md) ----------------------------------------------------------
    def _fwd(self, c, h, payload, s):
        self.op = (time.monotonic(), h.get("T") or 1)
        try:
            super()._fwd(c, h, payload, s)
        finally:
            self.op = None

    def _probe_engine(self, c, h):
        """Is the engine working?  Free: one position on a scratch session, through the same lock,
        thread and GPU as a real step.  Not free (or only asked): how long has the call run?"""
        r = dict(t="probe_ack", tag=h.get("tag"), ok=True)
        op = self.op
        if op is not None:
            r.update(busy_s=round(time.monotonic() - op[0], 3), busy_n=op[1])
        elif h.get("how") == "full" and self.lock.acquire(blocking=False):
            try:
                eng = self.engine
                if eng is not None:
                    t0 = time.monotonic()
                    self.op = (t0, 1)
                    self._test_hang()
                    np.asarray(eng.forward(eng.new_session(), np.zeros((1, eng.hidden_size), dtype=np.float32), 0))
                    r["took_s"] = round(time.monotonic() - t0, 4)
            except Exception as e:
                r.update(ok=False, why=type(e).__name__)
            finally:
                self.op = None
                self.lock.release()
        c.send(r)

    def _resume(self, c, h):
        """How far this conversation's state goes here: nothing is changed, the coordinator decides."""
        r = self._reply(h, "resume_ack", len=-1)
        with self.lock:                         # a step that is still being computed counts: wait for it
            s = self.sessions.get(h["sid"])
            if s is not None and self.engine is not None and self._may_control(c, s) and h["epoch"] >= s.epoch:
                s.used, s.epoch, s.ctrl = time.time(), h["epoch"], c
                r.update(len=len(s.iids), sum=health.ids_sum(s.iids))
        c.send(r)

    def _reach(self, c, h):
        """The coordinator cannot reach a Mac: can this one?  Connect as to any member, say nothing.
        Only yes or no: whether a port is closed or silent is nobody's business."""
        res = "no"
        for host in (h.get("hosts") or [])[:3]:
            try:
                self._connect((str(host), int(h["port"])), h["device"], timeout=1.0).close()
                res = "yes"
                break
            except Exception:
                pass
        c.send({"t": "reach_ack", "tag": h.get("tag"), "result": res})

    def _watch_monitor(self):
        """The coordinator pings the standing link several times a second.  When nothing at all
        has come for a while the connection is dead whatever TCP says: end it, so that the
        attach loop dials a new one (the only way back when the coordinator cannot dial us)."""
        last = time.monotonic()
        while not self.leaving.is_set():
            time.sleep(0.2)
            now = time.monotonic()
            c = self.monitor
            if c is not None and now - last > 1.0:
                c.heard = min(now, getattr(c, "heard", now) + now - last)       # this process was not running
            last = now
            hb = getattr(c, "hb", None)
            if hb and not c.closed and not c.working and now - c.heard > max(2.5, 10 * hb):
                try:
                    c.sock.shutdown(2)                                # (_close notes when it was lost)
                except OSError:
                    pass

    def _connect(self, addr, device=None, timeout=3.0):
        return super()._connect(testnet.via(addr, timeout), device, timeout)

    def _accept_secure(self, sock):
        super()._accept_secure(testnet.wrap(sock))

    def _test_hang(self):
        """TEST ONLY: the engine never comes back, in processes started before the time in the file."""
        if self.test_hang:
            try:
                with open(self.test_hang) as f:
                    t = float(f.read() or 0)
            except (OSError, ValueError):
                return
            while T_START < t:
                time.sleep(1)

    def _apply(self, c, s, pos, iids, x, tokens, conf):
        self._test_hang()
        if self.test_compute:                   # TEST ONLY: the stand-in takes as long as a real slice would,
            time.sleep(self.test_compute)       # inside the engine lock (one GPU: one step at a time)
            self.stats["engine_s"] += self.test_compute
        return super()._apply(c, s, pos, iids, x, tokens, conf)

    # ---- memory ----------------------------------------------------------------------------
    def _mx_call(self, eng_exec, name):
        """An MLX function by name, run on the engine's own thread when it has one (every MLX
        call of the engine goes through that thread).  -> its result, or None.  UNTESTED ON A MAC."""
        mx = sys.modules.get("mlx.core")
        if mx is None:
            return None
        fn = getattr(mx, name, None) or getattr(getattr(mx, "metal", None), name, None)
        if fn is None:
            return None
        try:
            if eng_exec is not None:
                return eng_exec.submit(fn).result(timeout=10)
            return fn()
        except Exception:
            return None

    def mem_now(self, eng_exec=None):
        """Resident memory of this process and, when MLX is loaded, MLX's active and cached bytes."""
        out = dict(rss=home.rss_bytes(), mlx_active=None, mlx_cache=None)
        if "mlx.core" in sys.modules:
            if eng_exec is None and self.engine is not None:
                eng_exec = getattr(self.engine, "_exec", None)
            if eng_exec is None and os.environ.get("GUMI_FAKE_MLX") != "1":
                return out                      # MLX is only ever called on the engine's own thread
            a, c = self._mx_call(eng_exec, "get_active_memory"), self._mx_call(eng_exec, "get_cache_memory")
            out.update(mlx_active=int(a) if a is not None else None, mlx_cache=int(c) if c is not None else None)
        return out

    def unload(self):
        """Worker.unload(), then: the engine's own cleanup hook if it has one, a collection, and
        MLX's buffer cache handed back (MLX keeps freed buffers for re-use; without this the
        memory of an unloaded slice stays with the process).  What the process held before and
        after is kept for the status."""
        import gc
        eng = self.engine
        if eng is None:
            return super().unload()
        before = self.mem_now()
        weights = self.slice_bytes()
        self.warm_gen += 1                      # a warm-up for layers that are no longer wanted stops
        super().unload()
        ex = getattr(eng, "_exec", None)
        hook = None
        for name in ("close", "cleanup", "release", "unload"):
            fn = getattr(eng, name, None)
            if callable(fn):
                hook = name
                try:
                    fn()
                except Exception:
                    pass
                break
        del eng, fn                             # the last references to the engine in this frame
        gc.collect()
        if ex is not None or os.environ.get("GUMI_FAKE_MLX") == "1":
            self._mx_call(ex, "clear_cache")
        gc.collect()
        home.trim_malloc()                      # freed memory goes back to the system, not into the allocator's pool
        after = self.mem_now(ex)
        self.last_unload = dict(before=before, after=after, weights=weights, hook=hook, at=round(time.time(), 3),
                                freed_rss=(before["rss"] - after["rss"]) if None not in (before["rss"], after["rss"]) else None)
        self._ctl(ev="slice", layers=None, bytes=0)
        self._tell_node()

    # ---- warming the file cache --------------------------------------------------------------
    def _slice_files(self, layers):
        """[(path, size)] of the weight files layers [a, b) are in, as far as they are here."""
        if not self.model_path or not os.path.isdir(str(self.model_path)):
            return []
        try:
            from . import model as M
            if self._manifest is None:
                self._manifest = M.local_manifest(self.model_path) or False
            if not self._manifest:
                return []
            here = M.present(self.model_path, self._manifest)
            by = {e["file"]: e["size"] for e in self._manifest["shards"]}
            return [(os.path.join(self.model_path, f), by[f]) for f in M.need_files(self._manifest, layers[0], layers[1])
                    if f in here]
        except Exception:
            return []

    def _read_file(self, path, size, should_stop=lambda: False, on=lambda n: None):
        """Read a file once, discarding it: afterwards it is in the OS file cache.
        TEST ONLY with GUMI_TEST_DISK_BPS: a pretend disk of that speed and a pretend cache."""
        CH = 4 << 20
        if self.disk_bps:
            CH = 64 << 10
            for k in range(0, max(1, (size + CH - 1) // CH)):
                if should_stop():
                    return False
                n = min(CH, size - k * CH)
                if (path, k) not in self._tcache:
                    time.sleep(n / self.disk_bps)
                    self._tcache.add((path, k))
                on(n)
            return True
        buf = bytearray(CH)
        try:
            with open(path, "rb", buffering=0) as f:
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)      # not on macOS: harmless there
                except (AttributeError, OSError):
                    pass
                while not should_stop():
                    n = f.readinto(buf)
                    if not n:
                        return True
                    on(n)
        except OSError:
            pass
        return False

    def _warm(self, layers):
        layers = [int(layers[0]), int(layers[1])]
        if os.environ.get("GUMI_WARM") == "0" or self.layers == layers:
            return
        w = self.warm
        if w is not None and w["layers"] == layers and (w["done"] or w["running"]):
            return
        files = self._slice_files(layers)
        if not files:
            return
        self.warm_gen += 1
        gen = self.warm_gen
        w = self.warm = dict(layers=layers, bytes=0, total=sum(s for _, s in files), files=len(files), done=False,
                             running=True, seconds=None, waited_s=0.0)

        def run():
            home.low_io_priority()
            t0 = time.monotonic()
            stop = lambda: gen != self.warm_gen or self.leaving.is_set()      # noqa: E731

            def add(n):
                w["bytes"] += n
            ok = True
            for path, size in files:
                while not stop() and not (self.intake and (self.guard.get("stage") or 0) == 0):
                    time.sleep(0.5)                          # the owner guard says not now: wait, read nothing
                    w["waited_s"] += 0.5
                if stop() or not self._read_file(path, size, stop, add):
                    ok = False
                    break
            w.update(done=ok, running=False, seconds=round(time.monotonic() - t0, 3))
            self._tell_node()
        threading.Thread(target=run, daemon=True, name="warm").start()

    # ---- engine --------------------------------------------------------------------------
    def _load(self, layers, delay=True):
        t0 = time.monotonic()
        self.mem_before_load = self.mem_now()
        if self.disk_bps:                       # TEST ONLY: the load reads the slice's files from the pretend disk
            for path, size in self._slice_files(layers):
                self._read_file(path, size)
        super()._load(layers, delay)
        if not self.weight_bytes:               # the MLX engine reports weights_nbytes, not weight_nbytes()
            self.weight_bytes = int(getattr(self.engine, "weights_nbytes", 0) or 0)
        if self.layout is not None and (not self.weight_bytes or self.layout.source == "stand-in"
                                        or os.environ.get("GUMI_FAKE_MLX") == "1"):
            # no measurement (or a test engine, whose real size means nothing): what the file headers say
            self.weight_bytes = int(self.layout.slice_bytes(self.layers[0], self.layers[1]))
        self.last_load = round(time.monotonic() - t0, 3)
        self.mem_loaded = self.mem_now()
        w = self.warm
        self.last_load_info = dict(seconds=self.last_load, layers=list(self.layers),
                                   warmed_bytes=w["bytes"] if w is not None and w["layers"] == list(self.layers) else 0,
                                   file_bytes=sum(s for _, s in self._slice_files(self.layers)))
        self._ctl(ev="slice", layers=self.layers, bytes=self.slice_bytes(), load_s=self.last_load)

    def _need(self, layers):
        if self.layout is None:
            return 0
        from .plan import need_bytes
        return need_bytes(self.layout, layers[0], layers[1])

    # ---- node facts ------------------------------------------------------------------------
    def _node_msg(self):
        w = self.warm
        return dict(self.node_info, t="node", slot=self.slot, pid=os.getpid(), last_load_s=self.last_load,
                    accepting=self.accepting, port=self.port, boot=self.boot,
                    warm=dict(w) if w is not None else None, last_load=self.last_load_info,
                    memory=dict(now=self.mem_now() if self.engine is None or not hasattr(self.engine, "_exec") else None,
                                loaded=self.mem_loaded, before_load=self.mem_before_load, last_unload=self.last_unload))

    def _tell_node(self):
        m = self._node_msg()
        for c in self._coords():
            try:
                c.send(dict(m))
            except OSError:
                pass

    def ctl(self, m):
        op = m.get("op")
        if op == "node_info":
            old = [i.get("addr") for i in self.node_info.get("ifaces") or []]
            self.node_info = {k: v for k, v in m.items() if k not in ("op", "seq")}
            new = [i.get("addr") for i in self.node_info.get("ifaces") or []]
            if old != new:
                self._ifaces_changed(old, new)
            self._tell_node()
        elif op == "coords":
            self.coord_addrs = [tuple(x) for x in m.get("addrs") or []]
        return super().ctl(m)

    # ---- reverse attach ----------------------------------------------------------------------
    def _monitor_alive(self):
        c = self.monitor
        return c is not None and not c.closed

    def _attach(self, addr, nonce=None, timeout=3.0):
        """Dial the coordinator at addr and serve that connection (blocks until it closes)."""
        sock = self._connect(addr, self.coord_device, timeout=timeout)
        peer = serial = None
        if self.sec is not None:
            peer, serial = self.sec.peer(sock)
        c = _Conn(sock, peer, serial)
        if self.sec is not None:
            from gumichain.secure import not_after
            c.not_after = not_after(sock)
        c.send({"t": "attach", "slot": self.slot, "nonce": nonce, "name": self.name, "v": 1})
        self.conns.add(c)
        if nonce is None:
            self._link(True, "out", addr)
        self._handle_conn(c)

    def _link(self, up, direction=None, addr=None, why=None):
        st = (up, direction)
        if st != self.link_state:
            self.link_state = st
            self._ctl(ev="link", up=up, dir=direction, why=why)

    def _first_open(self, addrs, timeout):
        """The first of these addresses at which the coordinator answers.  All are tried at once: with
        one after the other, each dead one would cost a whole time-out."""
        got = queue.Queue()

        def one(addr):
            try:
                self._connect(addr, self.coord_device, timeout=timeout).close()
                got.put((addr, None))
            except Exception as e:           # OSError, guminet Rejected / GuminetError
                got.put((None, e))
        for addr in addrs:
            threading.Thread(target=one, args=(addr,), daemon=True).start()
        err = None
        for _ in addrs:
            addr, e = got.get()
            if addr is not None:
                return addr
            err = e
        raise err

    def _quick(self):
        """Was the standing link lost a moment ago?  Then the coordinator is probably about to be back."""
        return self.lost_at is not None and time.monotonic() - self.lost_at < QUICK_S

    def _attach_loop(self):
        """Keep one standing link to the coordinator.  If the coordinator has dialled us there
        is nothing to do; otherwise try each of its known addresses, with back-off."""
        back, lost = 0.3, None
        while not self.leaving.is_set():
            if self._monitor_alive() or not self.coord_addrs:
                time.sleep(0.1)
                continue
            if self.lost_at != lost:                         # lost again: start with short pauses
                back, lost = 0.1, self.lost_at
            quick, err = self._quick(), None
            addrs, limit = list(self.coord_addrs), 1.0 if quick else 3.0
            if len(addrs) > 1:
                try:
                    addrs = [self._first_open(addrs, limit)]
                except Exception as e:
                    addrs, err = [], str(e) or type(e).__name__
            for addr in addrs:
                if self._monitor_alive() or self.leaving.is_set():
                    break
                t0 = time.monotonic()
                try:
                    self._attach(addr, timeout=limit)
                    if time.monotonic() - t0 > 5.0:
                        back = 0.3
                    err = "the connection to the coordinator closed"
                except Exception as e:           # OSError, guminet Rejected / GuminetError
                    err = str(e) or type(e).__name__
            if not self._monitor_alive():
                self._link(False, None, why=err)
            if self.lost_at != lost:                         # it was up in between: dial at once
                continue
            time.sleep(back)
            back = min(back * 1.7, 0.5 if self._quick() else 5.0)

    def _dialback(self, nonce, via=None):
        """Open another connection to the coordinator.  via = [host, port]: over exactly that
        address of the coordinator (it is measuring, or has chosen, that path), nothing else."""
        if via:
            try:
                if self._addr_dead(str(via[0])):
                    raise OSError("that interface is gone")
                self._attach((str(via[0]), int(via[1])), nonce=nonce, timeout=1.5)
            except Exception:
                c = self.monitor                             # say so: the coordinator need not wait for a time-out
                if c is not None and not c.closed:
                    try:
                        c.send({"t": "dialback_fail", "nonce": nonce})
                    except OSError:
                        pass
            return
        c = self.monitor
        addrs = []
        try:
            addrs.append(c.sock.getpeername()[:2])
        except Exception:
            pass
        for addr in addrs + list(self.coord_addrs):
            try:
                self._attach(tuple(addr), nonce=nonce)
                return
            except Exception:
                continue

    # ---- certificate renewal over the standing link -------------------------------------------
    # A device normally renews by dialling the first Mac (guminet's `renew`).  When the first
    # Mac cannot accept connections that never works, so once the ordinary renewal is overdue
    # the request goes over the link the coordinator (= the founder) opened to us.  Same rule
    # as guminet's own renewal: the request is authenticated by the current certificate of a
    # mutually authenticated TLS connection, and what comes back is installed only if it is
    # for our new key, chains to the network CA and names this device.
    def _renew_loop(self):
        every = float(os.environ.get("GUMI_RENEW_CHECK_S") or 300.0)
        while not self.leaving.is_set():
            time.sleep(every)
            try:
                net = self.sec.net
                if net.is_founder():
                    return
                life = net.config().get("cert_lifetime_s", 7 * 86400)
                c = self.monitor
                if self.sec.cert_remaining() < 0.4 * life and c is not None and not c.closed \
                        and c.peer == net.config().get("founder_id"):
                    from guminet import pki
                    key = pki.gen_key_pem()
                    self._renew_key = key
                    c.send({"t": "renew_req", "csr": pki.make_csr(key, net.device_id)})
            except Exception:
                pass

    def _renewed(self, c, h):
        from guminet import enroll, store, tls, roles
        net = self.sec.net
        key = getattr(self, "_renew_key", None)
        if key is None or c.peer != net.config().get("founder_id"):
            return
        self._renew_key = None
        enroll._check_issued(net.ca_pem, h["cert"], key, net.device_id)      # raises unless it is really ours
        if h.get("crl"):
            try:
                tls.install_crl(net, h["crl"])
            except Exception:
                pass
        if h.get("roles"):
            try:
                roles.install(net, h["roles"])
            except Exception:
                pass
        store.write_private(net.device_pem, key + h["cert"].encode())
        self._ctl(ev="renewed")

    # ---- serving ---------------------------------------------------------------------------
    def serve(self):
        """Worker.serve() with two differences: READY is printed before anything else can write
        to stdout (the node agent reads stdout line by line, and the reverse-attach thread
        reports there too), and with the test firewall on nothing is accepted."""
        import signal
        import socket
        signal.signal(signal.SIGTERM, lambda *_: self.leaving.set())
        threading.Thread(target=self._beacons, daemon=True).start()
        threading.Thread(target=self._goodbye, daemon=True).start()
        print("READY %d" % self.port, flush=True)
        threading.Thread(target=self._attach_loop, daemon=True).start()
        threading.Thread(target=self._watch_monitor, daemon=True).start()
        if self.sec is not None and self.slot == 0:
            threading.Thread(target=self._renew_loop, daemon=True).start()
        while not self.accepting:
            time.sleep(3600)
        while True:
            try:
                sock, _ = self.lsock.accept()
            except InterruptedError:
                continue
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self.dead_prefixes and self._addr_dead(sock.getsockname()[0]):
                sock.close()                                 # TEST ONLY: that interface is gone
                continue
            if self.sec is None:
                c = _Conn(testnet.wrap(sock))
                self.conns.add(c)
                threading.Thread(target=self._handle_conn, args=(c,), daemon=True).start()
            else:                           # the TLS handshake must not hold up the accept loop
                threading.Thread(target=self._accept_secure, args=(sock,), daemon=True).start()

    def _close(self, c):
        super()._close(c)
        if c is self.monitor:
            now = time.monotonic()
            # A link that worked was lost now.  One that ended right after the greeting was not a link
            # (another release, a flapping network): the time since the last real one goes on.
            if getattr(c, "hb", None):       # (not with --old-timeouts on the first Mac)
                self.lost_at = now if now - c.since > 2.0 else c.lost_before
            self.monitor = None
            self._link(False, None, why="the connection to the coordinator closed")

    def _dispatch(self, c, h, payload):
        c.working = True                        # (its reader is busy: silence on it means nothing)
        c.heard = time.monotonic()
        if h["t"] in ("fwd", "get", "sync", "resume", "stats", "unload") and c.busy_since is None:
            c.busy_since = time.time()          # also while it waits for its turn behind another conversation
        try:
            self._dispatch2(c, h, payload)
        finally:
            c.busy_since = None
            c.working, c.heard = False, time.monotonic()

    def _dispatch2(self, c, h, payload):
        t = h["t"]
        if self.addr_ms and t in ("fwd", "get", "pull", "ping"):     # TEST ONLY: this connection's link delay
            d = self._cdelay(c)
            if d:
                if t == "ping":
                    c.send_later(2 * d, {"t": "pong"})
                    return
                time.sleep(d)                                # in this connection's reader thread, engine not held
        if t == "hello":
            super()._dispatch(c, h, payload)
            c.send(self._node_msg())
            if h.get("monitor"):
                old, self.monitor = self.monitor, c
                c.hb, c.since, c.lost_before = h.get("hb"), time.monotonic(), self.lost_at
                if old is not None and old is not c and not old.closed:
                    try:
                        old.sock.shutdown(2)                 # its reader thread closes it
                    except OSError:
                        pass
                if self.link_state is None or not self.link_state[0]:
                    self._link(True, "in")
            return
        if t in ("dialback", "unload", "status", "renew_ack", "warm", "probe", "resume", "reach", "restart") and not self._coord_ok(c):
            self.stats["unauth"] += 1
            raise EOFError("not an allowed coordinator")
        if t in ("reach", "restart") and (self.sec is None or c is not self.monitor):
            # They make this Mac dial somewhere, or end its worker: only over the standing link of a
            # coordinator whose certificate says so.  With --insecure nobody can prove to be one.
            self.stats["unauth"] += 1
            if t == "reach":
                c.send({"t": "reach_ack", "tag": h.get("tag"), "result": "not allowed"})
            return
        if t == "dialback":
            threading.Thread(target=self._dialback, args=(h.get("nonce"), h.get("via")), daemon=True).start()
            return
        if t == "resume":
            self._resume(c, h)
            return
        if t in ("probe", "reach"):                          # not in this thread: pings must still be answered
            fn = self._probe_engine if t == "probe" else self._reach

            def run():
                try:
                    fn(c, h)
                except OSError:
                    pass
            threading.Thread(target=run, daemon=True).start()
            return
        if t == "restart":                                   # the engine hangs: only a new process helps
            print("worker: the coordinator says the engine is stuck (%s); starting again" % h.get("why"),
                  file=sys.stderr, flush=True)
            os._exit(3)
        if t == "warm":
            if isinstance(h.get("layers"), list) and len(h["layers"]) == 2:
                self._warm(h["layers"])
            return
        if t == "unload":
            self.unload()
            c.send({"t": "unload_ack", "tag": h.get("tag")})
            return
        if t == "status":
            self._ctl(ev="status", data=h.get("data"))
            return
        if t == "renew_ack":
            if self.sec is not None:
                self._renewed(c, h)
            return
        if t == "load":
            want = list(h["layers"])
            budget = self.guard.get("budget")
            need = self._need(want)
            if self.layers != want and budget is not None and need > budget:
                # memory comes from the owner guard, not from what the coordinator would like
                c.send({"t": "load_ack", "ok": False, "layers": self.layers, "tag": h.get("tag"),
                        "why": "over budget", "need": need, "budget": budget})
                return
            was = self.layers
            try:
                super()._dispatch(c, h, payload)
            except (EOFError, OSError):
                raise
            except Exception as e:                           # the engine could not load them (a weight file missing,
                self.engine, self.layers = None, None        # for example): say so instead of dropping the link
                c.send({"t": "load_ack", "ok": False, "layers": None, "tag": h.get("tag"),
                        "why": "could not load: %s" % (str(e).strip().splitlines() or [type(e).__name__])[-1][:300]})
                return
            if self.layers == want and was != want:
                self.report()                                # every coordinator connection learns the new layers
                self._tell_node()                            # ... and how long the load took, what was warm, the memory
            return
        return super()._dispatch(c, h, payload)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="guminode.worker")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--net-home", default=None, help="guminet home; omit for --insecure")
    ap.add_argument("--network", default=None)
    ap.add_argument("--coord", action="append", default=[], help="host:port of the coordinator (repeatable)")
    ap.add_argument("--coord-device", default=None)
    ap.add_argument("--engine", default="standin")
    ap.add_argument("--engine-module", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--layout", default=None, help="JSON file with the model's per-layer sizes")
    ap.add_argument("--load-delay-ms", type=float, default=0)
    ap.add_argument("--hop-delay-ms", type=float, default=float(os.environ.get("GUMI_TEST_HOP_MS") or 0),
                    help="TEST ONLY: artificial delay on every reply")
    ap.add_argument("--in-delay-ms", type=float, default=float(os.environ.get("GUMI_TEST_IN_MS") or 0),
                    help="TEST ONLY: artificial delay on every request from the coordinator")
    ap.add_argument("--grace-ms", type=float, default=3000)
    ap.add_argument("--crl-sync-s", type=float, default=60)
    ap.add_argument("--ctl-stdin", action="store_true")
    ap.add_argument("--start-unloaded", action="store_true")
    a = ap.parse_args(argv)
    if sys.platform.startswith("linux"):             # die with the node agent even if it is killed -9
        try:                                         # (everywhere: the agent's end of stdin closing ends us too)
            import ctypes
            import signal as _sig
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, _sig.SIGKILL)
        except Exception:
            pass
    from gumichain.engine import load_engine_class
    from .model import Layout
    sec = None
    if a.net_home:
        from gumichain.secure import Sec
        sec = Sec(a.net_home, a.network)
        if a.crl_sync_s:
            sec.start_maintain(a.crl_sync_s)
    layout = None
    if a.layout:
        with open(a.layout) as f:
            layout = Layout.from_dict(json.load(f))
    lsock, port, accepting = netio.listener(a.port, a.host)
    w = NodeWorker.__new__(NodeWorker)
    # Worker.__init__ makes its own listening socket; build on a throw-away port and swap in ours
    # so that the test firewall and the port chosen by the node agent are both honoured.
    NodeWorker.__init__(w, 0, load_engine_class(a.engine, a.engine_module), a.model, None, host="127.0.0.1",
                        load_delay_ms=a.load_delay_ms, grace_ms=a.grace_ms, sec=sec, hop_delay_ms=a.hop_delay_ms,
                        in_delay_ms=a.in_delay_ms,
                        slot=a.slot, coord_addrs=[home.hostport(x) for x in a.coord],
                        coord_device=a.coord_device, layout=layout, name=a.name, accepting=accepting)
    w.lsock.close()
    w.lsock, w.port = lsock, port
    import signal
    try:                                             # debugging aid: `kill -USR2 <pid>` dumps stacks to the log
        import faulthandler
        faulthandler.register(signal.SIGUSR2, all_threads=True)
    except Exception:
        pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl-C in the terminal goes to the node agent, which
                                                     # stops this process properly (goodbye first)
    if a.ctl_stdin:
        w.ctl_stdin()
    try:
        w.serve()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
