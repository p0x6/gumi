"""The worker process of a node: swarmchain's Worker plus what the beta needs.

    python3 -m swarmnode.worker --port 7700 --slot 0 --home ~/.swarm ... --ctl-stdin --start-unloaded

It is a *floating* worker: it holds no layers until the coordinator tells it which to load.
Added here (the chain protocol itself is untouched: see swarmchain/worker.py):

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
  (top-k sampling, want="topk:K", is part of swarmchain's worker since wire version 2)
  status           the coordinator's status snapshot, handed to the node agent for `./swarm status`
  taking turns     several conversations (each with its own coordinator connection and its own
                   session here) are served in the order their requests arrive: the engine lock
                   is first-come-first-served (FairRLock), so no conversation is starved
"""
import argparse
import collections
import json
import os
import sys
import threading
import time

from . import home, netio

home.add_paths()
import numpy as np                                         # noqa: E402
from swarmchain import wire                                # noqa: E402
from swarmchain.worker import Worker, _Conn, _Sess         # noqa: E402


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
        self.layout = layout                    # swarmnode.model.Layout or None
        self.name = name
        self.accepting = accepting              # False: the test firewall (see netio)
        self.node_info = {}
        self.monitor = None                     # the standing link to the coordinator
        self.last_load = None
        self.link_state = None
        self.lock = FairRLock()                 # conversations take turns at the engine (see FairRLock)
        # A conversation's state is dropped when its coordinator says so (it keeps a budget, see
        # Service._evict).  This is only the backstop for sessions nobody dropped.
        self.session_ttl = float(os.environ.get("SWARM_SESSION_TTL_S") or 1800.0)
        self.test_compute = float(os.environ.get("SWARM_TEST_COMPUTE_MS") or 0) / 1e3    # TEST ONLY
        self.addr_ms = []                       # TEST ONLY: [(address prefix, one-way ms)]
        for part in (os.environ.get("SWARM_TEST_ADDR_MS") or "").split(","):
            if "=" in part:
                self.addr_ms.append((part.split("=")[0].strip(), float(part.split("=")[1])))
        self.dead_prefixes = set()
        self.seen_addrs = set()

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
        """TEST ONLY path: swarmchain's artificial reply delay sleeps in the computing thread, which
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
    # SWARM_TEST_ADDR_MS="127.0.2.=0.2,127.0.1.=4.65": one-way delay in ms for connections whose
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

    def _apply(self, c, s, pos, iids, x, tokens, conf):
        if self.test_compute:                   # TEST ONLY: the stand-in takes as long as a real slice would,
            time.sleep(self.test_compute)       # inside the engine lock (one GPU: one step at a time)
            self.stats["engine_s"] += self.test_compute
        return super()._apply(c, s, pos, iids, x, tokens, conf)

    # ---- engine --------------------------------------------------------------------------
    def _load(self, layers, delay=True):
        t0 = time.monotonic()
        super()._load(layers, delay)
        if not self.weight_bytes:               # the MLX engine reports weights_nbytes, not weight_nbytes()
            self.weight_bytes = int(getattr(self.engine, "weights_nbytes", 0) or 0)
        if self.layout is not None and (not self.weight_bytes or self.layout.source == "stand-in"
                                        or os.environ.get("SWARM_FAKE_MLX") == "1"):
            # no measurement (or a test engine, whose real size means nothing): what the file headers say
            self.weight_bytes = int(self.layout.slice_bytes(self.layers[0], self.layers[1]))
        self.last_load = round(time.monotonic() - t0, 3)
        self._ctl(ev="slice", layers=self.layers, bytes=self.slice_bytes(), load_s=self.last_load)

    def unload(self):
        super().unload()
        self._ctl(ev="slice", layers=None, bytes=0)

    def _need(self, layers):
        if self.layout is None:
            return 0
        from .plan import need_bytes
        return need_bytes(self.layout, layers[0], layers[1])

    # ---- node facts ------------------------------------------------------------------------
    def _node_msg(self):
        return dict(self.node_info, t="node", slot=self.slot, pid=os.getpid(), last_load_s=self.last_load,
                    accepting=self.accepting, port=self.port)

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
            from swarmchain.secure import not_after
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

    def _attach_loop(self):
        """Keep one standing link to the coordinator.  If the coordinator has dialled us there
        is nothing to do; otherwise try each of its known addresses, with back-off."""
        back = 0.3
        while not self.leaving.is_set():
            if self._monitor_alive() or not self.coord_addrs:
                time.sleep(0.2)
                continue
            err = None
            for addr in list(self.coord_addrs):
                if self._monitor_alive() or self.leaving.is_set():
                    break
                t0 = time.monotonic()
                try:
                    self._attach(addr)
                    if time.monotonic() - t0 > 5.0:
                        back = 0.3
                    err = "the connection to the coordinator closed"
                except Exception as e:           # OSError, swarmnet Rejected / SwarmnetError
                    err = str(e) or type(e).__name__
            if not self._monitor_alive():
                self._link(False, None, why=err)
            time.sleep(back)
            back = min(back * 1.7, 5.0)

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
    # A device normally renews by dialling the first Mac (swarmnet's `renew`).  When the first
    # Mac cannot accept connections that never works, so once the ordinary renewal is overdue
    # the request goes over the link the coordinator (= the founder) opened to us.  Same rule
    # as swarmnet's own renewal: the request is authenticated by the current certificate of a
    # mutually authenticated TLS connection, and what comes back is installed only if it is
    # for our new key, chains to the network CA and names this device.
    def _renew_loop(self):
        every = float(os.environ.get("SWARM_RENEW_CHECK_S") or 300.0)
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
                    from swarmnet import pki
                    key = pki.gen_key_pem()
                    self._renew_key = key
                    c.send({"t": "renew_req", "csr": pki.make_csr(key, net.device_id)})
            except Exception:
                pass

    def _renewed(self, c, h):
        from swarmnet import enroll, store, tls, roles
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
                c = _Conn(sock)
                self.conns.add(c)
                threading.Thread(target=self._handle_conn, args=(c,), daemon=True).start()
            else:                           # the TLS handshake must not hold up the accept loop
                threading.Thread(target=self._accept_secure, args=(sock,), daemon=True).start()

    def _close(self, c):
        super()._close(c)
        if c is self.monitor:
            self.monitor = None
            self._link(False, None, why="the connection to the coordinator closed")

    def _dispatch(self, c, h, payload):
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
                if old is not None and old is not c and not old.closed:
                    try:
                        old.sock.shutdown(2)                 # its reader thread closes it
                    except OSError:
                        pass
                if self.link_state is None or not self.link_state[0]:
                    self._link(True, "in")
            return
        if t in ("dialback", "unload", "status", "renew_ack") and not self._coord_ok(c):
            self.stats["unauth"] += 1
            raise EOFError("not an allowed coordinator")
        if t == "dialback":
            threading.Thread(target=self._dialback, args=(h.get("nonce"), h.get("via")), daemon=True).start()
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
            return
        return super()._dispatch(c, h, payload)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="swarmnode.worker")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--net-home", default=None, help="swarmnet home; omit for --insecure")
    ap.add_argument("--network", default=None)
    ap.add_argument("--coord", action="append", default=[], help="host:port of the coordinator (repeatable)")
    ap.add_argument("--coord-device", default=None)
    ap.add_argument("--engine", default="standin")
    ap.add_argument("--engine-module", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--layout", default=None, help="JSON file with the model's per-layer sizes")
    ap.add_argument("--load-delay-ms", type=float, default=0)
    ap.add_argument("--hop-delay-ms", type=float, default=float(os.environ.get("SWARM_TEST_HOP_MS") or 0),
                    help="TEST ONLY: artificial delay on every reply")
    ap.add_argument("--in-delay-ms", type=float, default=float(os.environ.get("SWARM_TEST_IN_MS") or 0),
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
    from swarmchain.engine import load_engine_class
    from .model import Layout
    sec = None
    if a.net_home:
        from swarmchain.secure import Sec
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
