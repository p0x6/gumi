"""Coordinator fail-over: a primary coordinator, a backup that can take over mid-answer, and a
client that follows the answer from one to the other.

    python3 -m gumichain coord --port 7300 --backup-role [cfg flags]                       # backup
    python3 -m gumichain coord --port 7301 --backup HOST:7300 --chain ... [cfg flags]      # primary
    HAClient([primary_addr, backup_addr]).generate(prompt_ids, n)

Design (the simplest one that is sound for one fail-over; limits are listed in RESULTS.md):

  * The coordinator's state is small: the token log with one input id per token, the term/epoch,
    and who is in the chain.  No hidden states (HA runs with log=neighbour or direct, where the
    coordinator holds none).
  * REPLICATE BEFORE RELEASE.  The primary sends every token (index, value, the input id it will
    carry) to the backup and waits for the acknowledgement before it appends the token, hands it
    to the client, or lets any worker see that input id.  So the backup's log always contains
    everything a client has been given and every input id a worker can hold.
  * TAKE-OVER.  The backup takes over when the replication connection closes (the primary's
    process died) or has been silent for --takeover-ms (frozen, or unreachable).  It builds a
    coordinator from the replicated state under term + 1: it connects to the workers, sends each
    the list of input ids (the worker keeps what matches), and carries on from the end of the log.
  * FENCING.  From the moment it decides to take over, the backup answers everything the old
    primary sends with "superseded", so the old primary can never get another token acknowledged
    and therefore never releases one.  The workers refuse the old primary's messages as soon as
    they have seen the new term (the ordinary epoch fence).  The old primary stops at the first
    sign of either and exits with status 7.
  * THE CLIENT keeps the count of tokens it has; on a broken or silent connection it asks the other
    coordinator for "everything from index k".  The server sends the log from k and continues.
    The client accepts token i only when it has exactly i tokens, so nothing is lost or doubled.

Client protocol (wire frames):  -> {"t":"gen","prompt":[ids],"n":N,"have":k}
                                <- {"t":"tok","i":i,"tok":id} ... {"t":"done"}  |  {"t":"standby"}  |  {"t":"error"}
Replication (primary -> backup): state (full), tok (one token + membership), hb; answered ok /
resync / superseded.
"""
import os
import queue
import socket
import sys
import threading
import time

from . import wire
from .coordinator import Coordinator, Superseded, Hang

FENCED, BACKUP_SILENT = 7, 8


class BackupSilent(RuntimeError):
    """The backup stopped answering without closing the connection.  It may have taken over, so
    the primary must not release anything more."""


def _dial(addr, sec, timeout=2.0, expect=None):
    if sec is None:
        return wire.connect(addr, timeout=timeout)
    return sec.connect(addr, expect=expect, timeout=timeout)


class Replicator:
    """Primary side of the replication link."""

    def __init__(self, addr, co, sec=None, timeout_s=3.0, hb_s=0.1, on_silence="stop", log=None, expect=None):
        self.addr, self.co, self.sec = tuple(addr)[:2], co, sec
        self.expect = expect or (addr[2] if len(addr) > 2 else None)    # secure mode: the backup's device id
        self.timeout, self.hb, self.on_silence = timeout_s, hb_s, on_silence
        self.log = log or (lambda s: None)
        self.sock = None
        self.wlock = threading.Lock()
        self.replies = queue.Queue()
        self.seq = 0
        self.next_try = 0.0
        self.protected = False
        co.on_commit = self.commit
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def _send(self, sock, msg):
        with self.wlock:
            wire.send_msg(sock, msg)

    def _connect(self):
        if time.time() < self.next_try:
            return
        self.next_try = time.time() + 1.0
        try:
            sock = _dial(self.addr, self.sec, expect=self.expect)
        except Exception as e:
            self.log("no backup coordinator at %s:%d (%s): running unprotected" % (self.addr[0], self.addr[1], e))
            return
        if self.sec is not None:
            dev = self.sec.peer(sock)[0]
            if not self.sec.has_role(dev, "backup"):
                # whoever answers at the backup's address must be a device the founder made a backup
                # coordinator: the whole conversation is about to be sent to it
                self.log("device %s at %s:%d does not hold the backup role: not replicating to it" % (
                    dev, self.addr[0], self.addr[1]))
                sock.close()
                return
            if dev not in self.co.coords:
                self.co.coords.append(dev)          # workers let this device take the session over
                self.co._tell_peers()
        self.replies = queue.Queue()
        self.sock = sock
        threading.Thread(target=self._reader, args=(sock, self.replies), daemon=True).start()
        self.log("backup coordinator connected")
        self.snapshot()

    def _reader(self, sock, replies):
        try:
            while True:
                h, _ = wire.recv_msg(sock)
                if h["t"] == "superseded":
                    self.co.superseded = True
                if h["t"] != "hb_ok":
                    replies.put(h)
        except (EOFError, OSError, ValueError):
            replies.put({"t": "eof"})
        finally:
            with self.wlock:
                sock.close()

    def _heartbeat(self):
        while True:
            time.sleep(self.hb)
            sock = self.sock
            if sock is not None:
                try:
                    self._send(sock, {"t": "hb"})
                except OSError:
                    pass

    def _lost(self, why):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)        # the reader thread closes it when it returns
        except OSError:
            pass
        self.sock = None
        self.protected = False
        self.log("backup coordinator lost (%s): running unprotected" % why)

    def _call(self, msg):
        if self.sock is None:
            self._connect()
            if self.sock is None or msg["t"] == "state":
                return
        self.seq += 1
        msg["seq"] = self.seq
        try:
            self._send(self.sock, msg)
        except OSError:
            return self._lost("send failed")
        end = time.time() + self.timeout
        while True:
            try:
                r = self.replies.get(timeout=max(0.0, end - time.time()))
            except queue.Empty:
                if self.on_silence == "continue":
                    return self._lost("silent for %.1f s" % self.timeout)
                raise BackupSilent("backup coordinator silent for %.1f s" % self.timeout)
            if r["t"] == "superseded":
                raise Superseded("the backup coordinator has taken over")
            if r["t"] == "eof":
                return self._lost("connection closed")      # its process is gone: it cannot have taken over
            if r.get("seq") != self.seq:
                continue
            if r["t"] == "resync":
                self.seq += 1
                self._send(self.sock, dict(self.co.state(), t="state", seq=self.seq))
                continue
            self.protected = True
            return

    def snapshot(self):
        self._call(dict(self.co.state(), t="state"))

    def commit(self, index, tok, iid):
        if self.co.superseded:
            raise Superseded("a coordinator with a higher term has taken over")
        self._call(dict(self.co.members(), t="tok", i=index, tok=int(tok), iid=iid, epoch=self.co.epoch))


class Backup:
    """Backup side: holds the replicated state, decides when to take over."""

    def __init__(self, takeover_s=1.0, log=None, primary=None):
        self.takeover = takeover_s
        self.log = log or (lambda s: None)
        self.lock = threading.Lock()
        self.primary = primary      # secure mode: the one device whose replication and heartbeats count
        self.refused = 0            # replication attempts from anybody else
        self.state = None
        self.active = False
        self.links = 0              # open replication connections
        self.last = None            # when the primary was last heard

    def handle(self, sock, h):
        """Serve one replication connection (h is its first message)."""
        with self.lock:
            self.links += 1
        try:
            while True:
                with self.lock:
                    self.last = time.time()
                    t = h["t"]
                    if self.active:
                        r = {"t": "superseded"}
                    elif t == "hb":
                        r = {"t": "hb_ok"}
                    elif t == "state":
                        self.state = {k: v for k, v in h.items() if k not in ("t", "seq")}
                        r = {"t": "ok"}
                    elif t == "tok":
                        st = self.state
                        if st is None or h["i"] != len(st["tokens"]):
                            r = {"t": "resync"}
                        else:
                            st["tokens"].append(h["tok"])
                            st["iids"].append(h["iid"])
                            st["iid"] = h["iid"]
                            st["epoch"] = h["epoch"]
                            st["slices"], st["pool"], st["lost"] = h["slices"], h["pool"], h["lost"]
                            r = {"t": "ok"}
                    else:
                        r = {"t": "error"}
                r["seq"] = h.get("seq")
                wire.send_msg(sock, r)
                h, _ = wire.recv_msg(sock)
        except (EOFError, OSError, ValueError, KeyError):
            pass
        finally:
            with self.lock:
                self.links -= 1
                self.last = time.time() - (0 if self.active else 1e9)   # closed: no need to wait out the timer
            try:
                sock.close()
            except OSError:
                pass

    def wait_takeover(self):
        """Block until the primary is gone (connection closed, or silent too long); returns the state."""
        while True:
            time.sleep(0.005)
            with self.lock:
                if self.state is None or self.last is None:
                    continue
                if time.time() - self.last > self.takeover:
                    self.active = True      # from here on the old primary only ever hears "superseded"
                    why = "connection closed" if self.links == 0 else "silent for %.0f ms" % (self.takeover * 1e3)
                    self.log("primary coordinator lost (%s): taking over" % why)
                    return self.state


class Server:
    """One coordinator process: the listener (clients, and for a backup the replication link),
    and the loop that serves the conversation."""

    def __init__(self, port, host="127.0.0.1", sec=None, log=None):
        self.sec = sec
        self.log = log or (lambda s: None)
        self.clients = queue.Queue()
        self.backup = None
        self.serving = False
        self.co = None
        self.repl = None
        self.test_hold = os.environ.get("GUMICHAIN_HOLD")      # TEST ONLY: see _hold
        self.lsock = socket.socket()
        self.lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.lsock.bind((host, port))
        self.lsock.listen(16)
        self.port = self.lsock.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            sock, _ = self.lsock.accept()
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._first, args=(sock,), daemon=True).start()

    def _first(self, sock):
        try:
            peer = None
            if self.sec is not None:
                sock, peer, _ = self.sec.accept(sock)   # members only, clients included
            sock.settimeout(10)
            h, _ = wire.recv_msg(sock)
            sock.settimeout(None)
            if h["t"] == "gen":
                if self.sec is not None and not self.sec.has_role(peer, "client", "coordinator"):
                    self.log("refused a request from %s: it does not hold the client role" % peer)
                    wire.send_msg(sock, {"t": "error", "why": "this device may not be a client"})
                    sock.close()
                    return
                if self.serving:
                    self.clients.put((sock, h))
                    return
                wire.send_msg(sock, {"t": "standby"})
            elif h["t"] in ("state", "tok", "hb") and self.backup is not None:
                if self._may_replicate(peer):
                    return self.backup.handle(sock, h)
            sock.close()
        except Exception:
            try:
                sock.close()
            except OSError:
                pass

    def _may_replicate(self, peer):
        """Secure mode: replication and heartbeats count only from the designated primary: a
        device holding the coordinator role, and always the same one (the id given with
        --primary-id, else the first role-holder that replicates).  Anything else is refused and
        does not hold off a take-over, because it never reaches Backup.handle."""
        if self.sec is None:
            return True
        b = self.backup
        with b.lock:
            ok = self.sec.has_role(peer, "coordinator") and b.primary in (None, peer)
            if ok and b.primary is None:
                b.primary = peer
                self.log("primary coordinator is %s" % peer)
            if not ok:
                b.refused += 1
                self.log("refused replication from %s (not the designated primary coordinator)" % peer)
            return ok

    def run(self):
        """Serve clients for ever.  Returns an exit status only when fenced or stuck."""
        self.serving = True
        co = self.co
        while True:
            try:
                sock, h = self.clients.get(timeout=0.2)
            except queue.Empty:
                if co.superseded:
                    self.log("FENCED: another coordinator has taken over; stopping")
                    return FENCED
                continue
            try:
                self._gen(sock, h)
            except Superseded as e:
                self.log("FENCED: %s; stopping" % e)
                return FENCED
            except BackupSilent as e:
                self.log("STOPPED: %s; it may have taken over, so nothing more is released" % e)
                return BACKUP_SILENT
            except (OSError, EOFError):
                pass                                    # the client went away; it will ask again
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

    def _gen(self, sock, h):
        co = self.co
        prompt = [int(x) for x in h["prompt"]]
        if "plen" not in co.meta:
            co.meta["plen"] = len(prompt)
            co.start(prompt)
            if self.repl:
                self.repl.snapshot()                    # the backup has the prompt before any worker does
        plen = co.meta["plen"]
        if co.tokens[:plen] != prompt:
            wire.send_msg(sock, {"t": "error", "why": "this coordinator serves a different conversation"})
            return
        sent = int(h.get("have", 0))
        while True:
            have = len(co.tokens) - plen
            while sent < have:
                wire.send_msg(sock, {"t": "tok", "i": sent, "tok": co.tokens[plen + sent]})
                sent += 1
            if have >= h["n"]:
                break
            if self.test_hold:
                self._hold(have)
            co.generate(1)
        wire.send_msg(sock, {"t": "done"})

    def _hold(self, have):
        """TEST ONLY.  GUMICHAIN_HOLD=N:FOLDER: once, with exactly N tokens of the answer released and more asked
        for, make the file FOLDER/held and wait for the file FOLDER/go.  A test does its damage in between, so that
        it lands in the middle of an answer for certain, however slow the machine.  (Heartbeats go on meanwhile.)"""
        n, folder = self.test_hold.split(":", 1)
        if have != int(n):
            return
        self.test_hold = None
        open(os.path.join(folder, "held"), "w").close()
        while not os.path.exists(os.path.join(folder, "go")):
            time.sleep(0.002)


class HAClient:
    """Follows one answer across coordinators.  addrs: the coordinators' client addresses."""

    def __init__(self, addrs, sec=None, silence_s=1.5, give_up_s=60.0):
        self.addrs, self.sec = [tuple(a) for a in addrs], sec
        self.silence, self.give_up = silence_s, give_up_s
        self.at = 0                 # index of the coordinator in use
        self.switches = 0
        self.stamps = []

    def generate(self, prompt, n, on_token=None, out=None):
        """Returns the first n generated tokens (continuing `out` if given)."""
        out = [] if out is None else out
        last_ok = time.time()
        while len(out) < n:
            if time.time() - last_ok > self.give_up:
                raise Hang("no coordinator produced a token for %.0f s" % self.give_up)
            sock = None
            try:
                sock = _dial(self.addrs[self.at], self.sec)
                sock.settimeout(self.silence)
                wire.send_msg(sock, {"t": "gen", "prompt": list(prompt), "n": n, "have": len(out)})
                while len(out) < n:
                    h, _ = wire.recv_msg(sock)
                    if h["t"] == "tok":
                        if h["i"] != len(out):
                            raise RuntimeError("stream error: got token %d while holding %d" % (h["i"], len(out)))
                        out.append(h["tok"])
                        last_ok = now = time.time()
                        self.stamps.append(now)
                        if on_token:
                            on_token(h["tok"], h["i"], now)
                    elif h["t"] == "done":
                        break
                    elif h["t"] == "error":
                        raise RuntimeError("coordinator: %s" % h.get("why"))
                    else:
                        raise EOFError("standby")
            except RuntimeError:
                raise
            except Exception:
                self.at = (self.at + 1) % len(self.addrs)
                self.switches += 1
                time.sleep(0.02)
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
        return out


def main(a, cfg, sec, split):
    t0 = time.time()
    say = (lambda s: None) if a.quiet else (lambda s: print("  [%8.3f] %s" % (time.time() - t0, s), file=sys.stderr, flush=True))
    srv = Server(a.port, a.host, sec, say)
    if a.backup_role:
        srv.backup = Backup(a.takeover_ms / 1e3, say, primary=getattr(a, "primary_id", None))
        print("READY %d" % srv.port, flush=True)
        state = srv.backup.wait_takeover()
        t = time.time()
        srv.co = Coordinator((), cfg=cfg, log=say, sec=sec, resume=state)
        say("take-over complete in %.0f ms" % ((time.time() - t) * 1e3))
    else:
        if not cfg.direct:
            cfg.log = "neighbour"           # the coordinator must hold no hidden states to be replaceable
        srv.co = Coordinator(split([a.chain]), split(a.standby), split(a.spare), cfg, log=say, sec=sec)
        if a.backup:
            srv.repl = Replicator(wire.parse_addr(a.backup), srv.co, sec, a.repl_timeout_ms / 1e3,
                                  on_silence=a.on_backup_silence, log=say)
            srv.repl._connect()
        srv.serving = True
        print("READY %d" % srv.port, flush=True)
    try:
        rc = srv.run()
    except Hang as e:
        say("HANG: %s" % e)
        rc = 3
    sys.stdout.flush()
    os._exit(rc)
