#!/usr/bin/env python3
"""The token path costs what it should: one exchange per token on the remote link, no
Nagle anywhere, frames in one piece, and a clear refusal between incompatible versions.

    python3 tests/test_onetrip.py            # all, about 15 s
    python3 tests/test_onetrip.py nodelay    # tests whose name contains "nodelay"

"Two-Mac relayed layout": the coordinator and slice 0 on one machine, the last slice on
another.  The remote link is a TCP proxy in this process that reads every frame in both
directions, so the count does not depend on any counter inside the code under test.
"""
import os
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from swarmchain import wire                             # noqa: E402
from swarmchain.harness import Fleet                    # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg, Conn   # noqa: E402
from swarmchain.engine import reference_generate        # noqa: E402
import measure_overhead as mo                           # noqa: E402


class Link:
    """A listening port that forwards to `target` and logs every frame: (direction, type,
    bytes, time).  Direction ">" is towards the worker."""

    def __init__(self, target):
        self.target = tuple(target)
        self.frames = []
        self.ls = socket.socket()
        self.ls.bind(("127.0.0.1", 0))
        self.ls.listen(8)
        self.addr = ("127.0.0.1", self.ls.getsockname()[1])
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                c, _ = self.ls.accept()
            except OSError:
                return
            w = wire.connect(self.target)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for src, dst, d in ((c, w, ">"), (w, c, "<")):
                threading.Thread(target=self._pipe, args=(src, dst, d), daemon=True).start()

    def _pipe(self, src, dst, d):
        try:
            while True:
                h, payload = wire.recv_msg(src)
                self.frames.append((d, h.get("t"), len(payload), time.time()))
                wire.send_msg(dst, h, payload)
        except (EOFError, OSError):
            for s in (src, dst):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


def _per_token(frames, n):
    """Frames on a link during n tokens -> (to worker, from worker), liveness beacons aside."""
    to = [f[1] for f in frames if f[0] == ">"]
    back = [f[1] for f in frames if f[0] == "<" and f[1] != "busy"]
    return to, back


def test_one_exchange_per_token_on_the_remote_link():
    """Relayed, slice 0 local, slice 1 behind the link: every token is exactly one request
    (the hidden state) and one reply (the token id) on that link.  Anything more (a separate
    acknowledgement, a done report, a resync, a stats ping, a second request) fails."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws = fl.spawn_many([(0, 6), (6, 12)])
        link = Link(ws[1].addr)
        co = Coordinator([ws[0].addr, link.addr], [], [], Cfg(detect_ms=5000, hang_s=30))
        prompt, n = [3, 1, 4, 1, 5], 80
        co.start(prompt)
        out = co.generate(8)
        time.sleep(0.1)
        k = len(link.frames)
        out += co.generate(n)
        time.sleep(0.1)
        fr = link.frames[k:]
        to, back = _per_token(fr, n)
        ok = (out == reference_generate(prompt, 8 + n) and to == ["fwd"] * n and back == ["out"] * n)
        # strictly alternating: the reply to token t is read before the request for t+1 leaves
        seq = [f[0] for f in fr if f[1] != "busy"]
        ok = ok and seq == [">", "<"] * n
        big = max(f[2] for f in fr if f[0] == "<")
        co.close()
        return ok, "%d tokens: %d requests (%s), %d replies (%s), largest reply payload %d bytes" % (
            n, len(to), ",".join(sorted(set(to))), len(back), ",".join(sorted(set(back))), big)
    finally:
        fl.close()


def test_one_exchange_per_token_with_a_shadowing_standby():
    """The same with a warm standby of the remote slice on its own link: the primary's link
    still carries one request and one reply per token; the standby's link one input and one
    acknowledgement (in parallel, never waited for by the token)."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws = fl.spawn_many([(0, 6), (6, 12), (6, 12)])
        lp, lsb = Link(ws[1].addr), Link(ws[2].addr)
        co = Coordinator([ws[0].addr, lp.addr], [lsb.addr], [], Cfg(shadow=True, hedge=True, hedge_ms=2000,
                                                                     detect_ms=5000, hang_s=30))
        prompt, n = [2, 7, 1, 8], 60
        co.start(prompt)
        out = co.generate(8)
        co.settle(10)
        time.sleep(0.1)
        k1, k2 = len(lp.frames), len(lsb.frames)
        out += co.generate(n)
        co.settle(10)
        time.sleep(0.1)
        to, back = _per_token(lp.frames[k1:], n)
        sto, sback = _per_token(lsb.frames[k2:], n)
        ok = (out == reference_generate(prompt, 8 + n) and to == ["fwd"] * n and back == ["out"] * n
              and sto == ["fwd"] * n and sback == ["ack"] * n and co.stats["hedges"] == 0)
        co.close()
        return ok, "primary link %d/%d, standby link %d/%d frames for %d tokens" % (
            len(to), len(back), len(sto), len(sback), n)
    finally:
        fl.close()


def _nodelay(secure, direct):
    """Every TCP connection that touches a worker port, seen from both ends, has TCP_NODELAY."""
    testnet = sec = None
    if secure:
        from swarmchain.secure import TestNet
        testnet = TestNet()
        sec = testnet.identity("coordinator")
    sl = [(0, 4), (4, 8), (8, 12)]
    model = "null:layers=12,d=64,vocab=64"
    ws = mo.spawn(HERE, sl + sl, model, False, testnet)
    try:
        co = Coordinator([w.pin for w in ws[:3]], [w.pin for w in ws[3:]], [],
                         Cfg(shadow=True, hedge=True, direct=direct, output_rule=True, detect_ms=5000, hang_s=30), sec=sec)
        co.start([1, 2, 3])
        co.generate(20)
        co.settle(10)
        ports = {w.port for w in ws}
        seen = [("coordinator", s) for s in mo.tcp_sockets() if s[1] in ports]
        for i, w in enumerate(ws):
            seen += [("worker%d" % i, s) for s in w.ask("socks")["socks"] if s[0] in ports or s[1] in ports]
        bad = [x for x in seen if not x[1][2]]
        kinds = sorted({x[1][3] for x in seen})
        # both ends of every coordinator connection, and in direct mode the worker-to-worker links
        need = 2 * len(ws) + (2 * 4 if direct else 0)
        ok = not bad and len(seen) >= need and kinds == (["tls"] if secure else ["tcp"])
        co.close()
        return ok, "%d socket ends checked (%s), %d without TCP_NODELAY %s" % (len(seen), "/".join(kinds), len(bad), bad or "")
    finally:
        mo.kill(ws)
        if testnet:
            testnet.close()


def test_nodelay_on_every_connection_plain_relayed():
    return _nodelay(False, False)


def test_nodelay_on_every_connection_plain_direct():
    return _nodelay(False, True)


def test_nodelay_on_every_connection_mutual_tls_direct():
    return _nodelay(True, True)


class _CountingSock:
    """Stands in for a socket: remembers the size of every write it is handed."""

    def __init__(self):
        self.writes = []

    def sendall(self, data):
        self.writes.append(len(data))

    def send(self, data, flags=0):
        self.writes.append(len(data))
        return len(data)


def test_a_frame_is_one_write_and_the_reader_copes_with_any_split():
    import random
    rnd = random.Random(5)
    s = _CountingSock()
    wire.send_msg(s, {"t": "fwd", "pos": 1, "iids": [1, 2, 3]}, bytes(8192))
    one = len(s.writes) == 1 and s.writes[0] > 8192
    a, b = socket.socketpair()
    msgs = [({"t": "x", "i": i, "pad": "y" * rnd.choice([0, 10, 70000, 200000])},
             os.urandom(rnd.choice([0, 1, 8192, 65536, 300000]))) for i in range(120)]

    def tx():
        for h, p in msgs:
            d = wire.encode(h, p)
            k = rnd.randrange(0, len(d))
            a.sendall(d[:k])
            a.sendall(d[k:])
        a.close()
    threading.Thread(target=tx, daemon=True).start()
    r = wire.Reader(b, size=4096)
    same = all((lambda g: g[0] == h and bytes(g[1]) == p)(r.recv_msg()) for h, p in msgs)
    try:
        r.recv_msg()
        eof = False
    except EOFError:
        eof = True
    b.close()
    return one and same and eof, "one write per frame: %s; %d frames split at random read back intact: %s" % (one, len(msgs), same)


def test_fast_send_keeps_order_when_the_far_end_stops_reading():
    """The coordinator's non-blocking send must hand over to the writer thread when the socket
    buffer fills (a frozen worker) without blocking the caller, losing or reordering a frame."""
    import queue
    a, b = socket.socketpair()
    for s in (a, b):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16384)
    c = Conn(("x", 0), a, queue.SimpleQueue())
    n, pay = 600, os.urandom(8192)
    t0 = time.time()
    for i in range(n):
        c.send({"t": "fwd", "i": i}, pay)
    blocked = time.time() - t0
    fast, queued = c.fast, c.wbusy
    r = wire.Reader(b)
    got = [r.recv_msg() for _ in range(n)]
    order = [h["i"] for h, _ in got] == list(range(n)) and all(bytes(p) == pay for _, p in got)
    for _ in range(200):
        if c.wbusy == 0:
            break
        time.sleep(0.01)
    c.send({"t": "last"})                   # the writer has caught up: direct again
    last = r.recv_msg()[0]["t"] == "last" and c.wbusy == 0
    c.close()
    ok = fast and queued > 0 and blocked < 1.0 and order and last
    return ok, "fast path %s, %d of %d frames went through the writer thread, caller blocked %.3f s, order kept: %s" % (
        fast, queued, n, blocked, order)


def test_version_mismatch_is_refused_in_words():
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws = fl.spawn_many([(0, 6), (6, 12)])
        s = wire.connect(ws[0].addr)
        s.settimeout(5)
        wire.send_msg(s, {"t": "hello", "v": wire.VERSION + 1})
        h = wire.recv_msg(s)[0]
        s.close()
        worker_says = h.get("t") == "hello_nak" and "wire version" in h.get("why", "")
        s = wire.connect(ws[0].addr)
        s.settimeout(5)
        wire.send_msg(s, {"t": "hello"})          # a coordinator from before the field existed
        old_ok = wire.recv_msg(s)[0].get("t") == "hello_ack"
        s.close()
        real = wire.VERSION
        wire.VERSION = real + 1                    # this process is now "newer" than the workers
        try:
            Coordinator([w.addr for w in ws], [], [], Cfg(hello_s=2))
            coord_says = False
        except RuntimeError as e:
            coord_says = "wire version" in str(e)
        finally:
            wire.VERSION = real
        return worker_says and old_ok and coord_says, "worker refuses: %s; pre-version hello still accepted: %s; coordinator explains: %s" % (
            worker_says, old_ok, coord_says)
    finally:
        fl.close()


def test_timing_split_adds_up():
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws = fl.spawn_many([(0, 6), (6, 12)])
        co = Coordinator([w.addr for w in ws], [], [], Cfg())
        co.start([1, 2, 3])
        co.generate(40)
        t = co.timing()
        co.close()
        ok = len(t) == 2 and all(r["steps"] == 40 and r["round_trip_ms"] > r["engine_ms"] + r["unembed_ms"]
                               and r["worker_ms"] >= r["engine_ms"] > 0 for r in t) \
            and t[0]["unembed_ms"] == 0 and t[1]["unembed_ms"] > 0
        return ok, "; ".join("slice %d: round trip %.2f ms = worker %.2f (engine %.2f, unembed %.2f) + link and framing %.2f" % (
            r["slice"], r["round_trip_ms"], r["worker_ms"], r["engine_ms"], r["unembed_ms"], r["link_and_framing_ms"]) for r in t)
    finally:
        fl.close()


TESTS = [test_one_exchange_per_token_on_the_remote_link, test_one_exchange_per_token_with_a_shadowing_standby,
         test_nodelay_on_every_connection_plain_relayed, test_nodelay_on_every_connection_plain_direct,
         test_nodelay_on_every_connection_mutual_tls_direct,
         test_a_frame_is_one_write_and_the_reader_copes_with_any_split,
         test_fast_send_keeps_order_when_the_far_end_stops_reading, test_version_mismatch_is_refused_in_words,
         test_timing_split_adds_up]


def main():
    pick = [a for a in sys.argv[1:] if not a.startswith("-")]
    tests = [t for t in TESTS if not pick or any(p in t.__name__ for p in pick)]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            ok, note = t()
        except Exception:
            import traceback
            ok, note = False, traceback.format_exc()
        failed += not ok
        print("%s  %s  (%.1fs) %s" % ("PASS" if ok else "FAIL", t.__name__, time.time() - t0, note), flush=True)
    print("%d passed, %d failed" % (len(tests) - failed, failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
