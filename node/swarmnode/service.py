"""The coordinator service: runs inside `./swarm up` on the Mac that created the network.

    links      one standing connection per worker process of every Mac (whoever opened it)
    planner    lays the model out over the Macs that are there, and again when that changes
    chain      a swarmchain Coordinator over the current layout
    jobs       one generation at a time; chat clients and the HTTP endpoint queue here
    recovery   a Mac leaves mid-answer: the spare takes over inside the chain, or the model is
               laid out again on what is left and the conversation is replayed

Threads: an accept loop, one reader per link, a housekeeping loop (dial, ping, status push,
revocation), and ONE engine thread that owns the chain (the Coordinator is single-threaded).

Privacy: prompts, answers and token ids exist only in memory here.  Events and status carry
names, numbers and layer ranges, never text.
"""
import collections
import os
import queue
import secrets
import threading
import time

from . import home, netio, plan as P, chatfmt
from .chain import ChainCoordinator, NeedReplan, Cfg, node_addr, dev_of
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

    def send(self, hdr, payload=b""):
        try:
            self.ss.send(hdr, payload)
            return True
        except (OSError, ValueError):
            return False

    def request(self, hdr, timeout):
        """Send and wait for the reply that echoes our tag.  Returns the reply header, or None."""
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

    def events(self):
        """Run in the requester's thread: yields ("text", piece), ("note", words) and finally
        ("done", result dict) or ("error", message).  Decodes tokens and applies stop strings."""
        dec = self.tok.stream_decoder()
        stop = chatfmt.StopFilter(self.opts.get("stop"))
        shown = []
        hit = False
        while True:
            kind, data = self.out.get()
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


class Service:
    def __init__(self, hm, node, net, model_info, layout, tok, say=None, port=0, redundancy="auto",
                 top_k=64, founder=None):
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
        self.jobs = queue.Queue()
        self.waiting = 0
        self.busy = False
        self.chain = None
        self.plan = None                # the Plan the chain was built from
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
        self.api_addr = None

    # ================================================================== lifecycle
    def start(self):
        for fn in (self._house_loop, self._engine_loop):
            threading.Thread(target=fn, daemon=True, name=fn.__name__).start()
        threading.Thread(target=self._accept_loop, args=(self.local_sock,), daemon=True).start()
        if self.accepting:
            threading.Thread(target=self._accept_loop, args=(self.lsock,), daemon=True).start()
        return self

    def close(self):
        self.stop.set()
        self.jobs.put(None)
        with self.lock:
            links = list(self.links.values())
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
            slot = int(h.get("slot") or 0)
            if device in self.banned:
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
        with self.lock:
            old = self.links.get((device, slot))
            self.links[(device, slot)] = link
        if old is not None and old.alive:
            old.close("replaced by a new connection")
        threading.Thread(target=self._link_reader, args=(link,), daemon=True).start()
        link.send({"t": "hello", "monitor": True, "v": wire.VERSION})

    def _link_reader(self, link):
        try:
            while True:
                h, payload = wire.recv_msg(link.ss.sock)
                link.last_heard = time.monotonic()
                self._link_msg(link, h)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            link.alive = False
            for box in list(link.waits.values()):
                box[0].set()
            try:
                link.ss.sock.close()
            except OSError:
                pass
            with self.lock:
                if self.links.get((link.device, link.slot)) is link:
                    del self.links[(link.device, link.slot)]
            if link.slot == 0 and link.hello is not None and link.why_closed != "replaced by a new connection":
                self.note("%s disconnected%s" % (self._name(link.device),
                                                 " (%s)" % link.why_closed if link.why_closed else ""))
            self._changed()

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
            old = (link.info.get("node_budget"), link.info.get("has_model"))
            link.info = h
            self._name(link.device)
            if first and link.slot == 0:
                self.note("%s connected (%s)" % (self._name(link.device), self._via(link)))
                if link.device != self.local_device:
                    self._remember(link)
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
            return
        if t == "goodbye":
            if not h.get("stay"):
                if not link.leaving and link.slot == 0:
                    self.note("%s says goodbye" % self._name(link.device))
                link.leaving = True
                self._changed()
            link.send({"t": "bye_ack"})
            return
        if t in ("load_ack", "unload_ack"):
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

    # ================================================================== housekeeping
    def _house_loop(self):
        last_ping = last_push = last_crl = 0.0
        while not self.stop.wait(0.2):
            now = time.monotonic()
            try:
                self._dial_known(now)
                if now - last_ping >= self.ping_s:
                    last_ping = now
                    self._ping_all(now)
                if now - last_push >= 2.0:
                    last_push = now
                    snap = self.status()
                    with self.lock:
                        links = [l for l in self.links.values() if l.slot == 0 and l.ready()]
                    for l in links:
                        l.send({"t": "status", "data": snap})
                    self._touch_seen(links)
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
            if now - l.last_heard > self.dead_s and now - l.t0 > self.dead_s:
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
            links = list(self.links.values())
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
        self._changed()

    # ================================================================== data connections (the chain's own)
    def _dial_data(self, addr, timeout=3.0):
        device, slot = dev_of(addr), addr[1]
        with self.lock:
            link = self.links.get((device, slot))
        if link is None or not link.alive:
            raise OSError("no link to %s" % device)
        if link.direction == "out":
            sock, _ = self.net.connect(link.peer_addr, expect=device if self.net.sec else None, timeout=timeout)
            return sock
        nonce = secrets.token_hex(8)
        box = [threading.Event(), None]
        self.data_waits[nonce] = box
        try:
            link.send({"t": "dialback", "nonce": nonce})
            box[0].wait(timeout + 2.0)
        finally:
            self.data_waits.pop(nonce, None)
        if box[1] is None:
            raise OSError("%s did not open a data connection in time" % device)
        return box[1]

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
            if ok_model and info.get("model_fp") != self.model["fp"]:
                ok_model, why = False, "has different model files than the coordinator (%s)" % info.get("model_id")
            elif not ok_model:
                why = "model files not complete: %s (run ./swarm get-model there)" % (info.get("model_why") or "missing")
            stage = g.get("stage", 3)
            if why is None and (stage > 0 or not l.intake):
                rs = ", ".join(info.get("reasons") or [])
                why = "its owner guard says %s%s" % (STAGES[min(stage, 4)], " (%s)" % rs if rs else "")
            connected = l.ready() and not l.leaving and now >= l.suspect_until
            if l.leaving:
                why = "is leaving"
            slots = sum(1 for (d, s), x in links.items() if d == device and x.ready())
            out.append(P.NodeView(device, info.get("name") or device, info.get("node_budget") or 0, ok_model,
                                  stage, l.intake, device == self.local_device, g.get("risk"), slots, why,
                                  l.rtt, connected))
        return out

    def _fits(self, rep, layers):
        if rep.budget is None:
            return True
        return P.need_bytes(self.layout, layers[0], layers[1]) <= rep.budget

    # ================================================================== engine thread
    def _engine_loop(self):
        while not self.stop.is_set():
            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                job = None
            if self.stop.is_set():
                break
            try:
                if job is None:
                    self._idle()
                else:
                    self.busy = True
                    try:
                        self._run_job(job)
                    finally:
                        self.busy = False
                        self.waiting -= 1
            except Exception as e:
                import traceback
                self.events.append((time.time(), "internal error: %s" % e))
                self.say("internal error in the coordinator (it carries on): %s\n%s" % (e, traceback.format_exc()))
                if job is not None:
                    job.out.put(("error", "internal error: %s" % e))
                self._drop_chain()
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
        names = {v.id: v.name for v in self.views()}
        return P.Plan(True, slices, extras, names=names)

    def _idle(self):
        co = self.chain
        if co is not None:
            try:
                co.idle(0.02)
            except Exception as e:
                self.note("the layout stopped working while idle: %s" % e)
                self._mark_failed(e)
                self._drop_chain()
                co = None
        views = self.views()
        settled = time.monotonic() - self.changed_at >= self.settle_s
        if co is None:
            new = P.make_plan(self.layout, views, redundancy=self.redundancy)
            if not new.ok:
                self.missing = new.missing
                self._set_problem(new.message)
                return
            self.missing = 0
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
        try:
            return self._build2(plan, what)
        finally:
            self.building = False

    def _build2(self, plan, what):
        t0 = time.monotonic()
        self._drop_chain()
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
        cfg = Cfg(shadow=shadow, hedge=shadow, goodbye=True, log="coord", detect_ms=self.detect_ms,
                  hang_s=self.hang_s, rejoin_s=1.0, hello_s=5.0, risk_shadow=True,
                  hedge_ms=30.0 if self.model["kind"] == "standin" else 250.0)
        pin = lambda d, slot: node_addr(d, slot) + (d,)      # noqa: E731
        chain = [pin(s.node, 0) for s in plan.slices]
        others = [pin(e.node, slot) for e, slot in extras]
        try:
            co = ChainCoordinator(chain, others if shadow else (), () if shadow else others, cfg,
                                  sec=self.net.sec, dialer=self._dial_data, fits=self._fits, top_k=self.top_k,
                                  grace_s=self.grace_s, log=self._chain_note)
        except Exception as e:
            self.note("could not start the chain: %s" % e)
            self._mark_failed(e)
            self._changed()
            return False
        self.chain, self.plan, self.problem = co, plan, None
        self.last_build = dict(seconds=round(time.monotonic() - t0, 2), load_s=round(load_s, 2), what=what)
        self.note("%s: %s  (ready in %.1f s, weights loaded in %.1f s)" % (
            what, plan.text(), time.monotonic() - t0, load_s))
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

    def _run_job(self, job):
        o = job.opts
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
        while True:
            try:
                if self.chain is None:
                    self._recover(job, first=not attempts)
                co = self.chain
                co.sample = sample
                r = self._feed(co, ids + gen)
                if reused is None:
                    reused = r
                snap0 = frames0 = None
                while len(gen) < max_tokens:
                    if job.cancel.is_set():
                        finish = "cancelled"
                        break
                    tok = int(co.generate(1)[0])
                    stamps.append(time.monotonic() - t0)
                    if snap0 is None:                       # after the first token: the prompt is behind us
                        try:
                            snap0 = co.timing_snapshot()
                            frames0 = {k: list(v) for k, v in co.frames.items()}
                            n0 = len(stamps)
                        except Exception:
                            snap0 = {}
                    if tok in self.stop_ids:
                        finish = "stop"
                        break
                    gen.append(tok)
                    job.out.put(("tok", tok))
                break
            except Unavailable as e:
                job.out.put(("error", str(e)))
                return
            except Exception as e:
                attempts += 1
                t_fail = time.monotonic()
                self._mark_failed(e)
                self._drop_chain()
                if attempts > 5:
                    job.out.put(("error", "gave up after %d failures in one answer; last: %s" % (attempts, e)))
                    return
                self.note("mid-answer: %s" % e)
                job.out.put(("note", "A Mac left in the middle of the answer (%s). Laying the model out again ..." % e))
                try:
                    self._recover(job, first=False)
                except Unavailable as u:
                    job.out.put(("error", str(u)))
                    return
                dt = time.monotonic() - t_fail
                recoveries.append(round(dt, 2))
                job.out.put(("note", "Back after %.1f s (weights reloaded in %.1f s): %s. Replaying the "
                             "conversation and continuing." % (dt, self.last_build["load_s"], self.plan.text())))
        first = stamps[0] if stamps else None
        tps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 and stamps[-1] > stamps[0] else None
        res = dict(finish=finish, prompt_tokens=len(ids), completion_tokens=len(gen), reused_tokens=reused or 0,
                   fed_tokens=len(ids) - (reused or 0), first_token_s=first, tok_s=tps, seed=o.get("seed"),
                   recoveries=recoveries, total_s=time.monotonic() - t0)
        timing = None
        co = self.chain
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
                res["worker_steps"] = {str(v["slice"]): v.get("steps") for v in self.chain.worker_stats(2.0).values()
                                       if v.get("role") == "primary"}
            except Exception:
                pass
        try:
            answer = self.tok.decode(gen)
        except Exception:
            answer = ""
        self.last = chatfmt.Last(job.messages, bool(o.get("thinking")), job.prompt_text, ids + gen, answer) \
            if job.messages is not None else None
        self.last_stats = dict(tok_s=tps, first_token_s=first, tokens=len(gen), at=time.time(),
                               recoveries=len(recoveries), timing=timing)
        job.out.put(("done", res))

    def _recover(self, job, first):
        """Get a working chain or raise Unavailable with words a person can act on."""
        if not first:
            self._probe()
        new = None
        for attempt in range(4):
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
    def chat(self, messages=None, opts=None, prompt_ids=None):
        """Queue one generation.  Returns a Job (iterate job.events()).  Raises Busy."""
        opts = dict(opts or {})
        if self.waiting >= self.max_queue:
            raise Busy("%d requests are already waiting; the beta answers one at a time" % self.waiting)
        if opts.get("seed") is None:
            opts["seed"] = secrets.randbelow(2 ** 31)
        text = None
        if prompt_ids is not None:
            ids, messages = [int(x) for x in prompt_ids], None
        else:
            if opts.get("thinking") is None:
                opts["thinking"] = self.think_default
            thinking = bool(opts.get("thinking"))
            ext = self.prompter.extend(self.last, messages, thinking)
            ids, text = ext if ext is not None else self.prompter.build(messages, thinking)
            messages = chatfmt._norm(messages)
        if not ids:
            raise ValueError("empty prompt")
        job = Job(ids, text, messages, opts, self.tok)
        with self.lock:
            self.waiting += 1
        self.jobs.put(job)
        return job

    def reset(self):
        self.last = None

    def status(self):
        now = time.time()
        with self.lock:
            links = dict(self.links)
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
            if not info.get("has_model"):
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
                awdl=("up" if info.get("awdl_up") else "down") if info.get("awdl_up") is not None else "n/a",
                awdl_helper=bool(info.get("awdl_helper")), stage=stage, stage_name=STAGES[min(stage, 4)],
                chip=info.get("chip"), os=info.get("os"), has_model=bool(info.get("has_model")), warnings=warn))
        for device, p in sorted(self.home.peers().items()):
            if device not in seen and device != self.local_device:
                nodes.append(dict(device=device, name=p.get("name") or device, role="worker", connected=False,
                                  via=None, held=[], mem_used=0, mem_offered=None, rtt_ms=None, awdl="n/a",
                                  awdl_helper=False, stage=None, stage_name="not connected", chip=None, os=None,
                                  has_model=None, last_seen=p.get("last_seen"),
                                  warnings=["revoked" if p.get("revoked") else "not connected"]))
        try:
            plan = self._effective() if co is not None else None
        except Exception:
            plan = self.plan
        return dict(time=now, network=self.node.get("network"), model=self.model["id"],
                    coordinator=self.node.get("name"), serving=co is not None, busy=self.busy,
                    waiting=max(0, self.waiting - (1 if self.busy else 0)),
                    plan=plan.text() if plan is not None else None, problem=None if co is not None else self.problem,
                    layout_source=self.layout.source, model_bytes=self.layout.total,
                    last=self.last_stats, api=self.api_addr, secure=self.net.secure, nodes=nodes,
                    building=self.building, missing=0 if co is not None else self.missing,
                    n_layers=self.layout.n_layers,
                    events=[(round(t, 1), s) for t, s in list(self.events)[-12:]])
