"""TEST ONLY: a virtual Mac's network that can be made to fail.  Does nothing unless SWARM_TEST_NET
names a control file (tests/vmac.py writes it).  Every connection of the worker process, accepted
or dialled, then runs through a relay inside the process, and the relay obeys the file:

    {"from": t0, "to": t1}   nothing passes in either direction between these times, and nothing is
                             closed or refused: a Wi-Fi blip.  What was sent meanwhile arrives later,
    "rto": x                 on connections from before the blip x times its length later (TCP's
                             own retransmission backs off, so old connections revive late)
    "cut": t                 connections older than t never carry another byte, and are not closed:
                             half-open.  New ones work.
    "jitter": true           random delay per chunk, like Wi-Fi with AWDL on (AWDL_ON below)
    "end": t                 connections made before t END at t (once; also in the middle of a blip), as
    "how": "reset"|"close"   a reset (RST) or an orderly close (FIN), noticed by
    "side": "both"|"far"|"near"   both ends, only the other Mac, or only this one; an end that is not told
                             keeps an open connection that never carries another byte
    "down": true             during a blip a new connection from this Mac fails at once ("network is
                             unreachable", a Mac whose Wi-Fi is off) instead of waiting for a time-out
"""
import errno
import json
import os
import random
import select
import socket
import struct
import threading
import time

FILE = os.environ.get("SWARM_TEST_NET")
# measured one-hop round trips with AWDL on: p50 about 9 ms, p95 61, p99 224, max 453
AWDL_ON = ((0.50, 9.0), (0.95, 61.0), (0.99, 224.0), (1.0, 453.0))
_cache = [0.0, {}]


def awdl_ms(rng):
    """One round trip drawn from that distribution (straight lines between the measured points)."""
    u, p0, v0 = rng.random(), 0.0, 5.0
    for p, v in AWDL_ON:
        if u <= p:
            return v0 + (v - v0) * (u - p0) / (p - p0)
        p0, v0 = p, v
    return v0


def _rules():
    now = time.time()
    if now - _cache[0] > 0.01:
        try:
            with open(FILE) as f:
                _cache[1] = json.load(f)
        except (OSError, ValueError):
            pass
        _cache[0] = now
    return _cache[1]


def _blocked(born):
    r, now = _rules(), time.time()
    if born < r.get("cut", 0):
        return True
    a, b = r.get("from", 0), r.get("to", 0)
    return a <= now < b + ((b - a) * r.get("rto", 0) if born < a else 0)


def _ended(born):
    """The rules, if they say that this connection has ended."""
    r = _rules()
    t = r.get("end")
    return r if t is not None and born < t <= time.time() else None


class _End(Exception):
    pass


def _pump(src, dst, born, shut):
    rng = random.Random()

    def hold():
        while True:
            if _ended(born) or shut.is_set():
                raise _End
            if not _blocked(born):
                return
            time.sleep(0.01)
    try:
        while True:
            hold()
            if not select.select([src], [], [], 0.05)[0]:
                continue
            data = src.recv(1 << 16)
            hold()
            if data and _rules().get("jitter"):
                time.sleep(awdl_ms(rng) / 2e3)
            if not data:
                break
            dst.sendall(data)
    except _End:
        return
    except (OSError, ValueError):
        try:
            hold()
        except _End:
            return
    for s, how in ((dst, socket.SHUT_WR), (src, socket.SHUT_RD)):
        try:
            s.shutdown(how)
        except OSError:
            pass


def _finish(s, how):
    """End one socket so that its other end notices: a FIN, or a RST with nothing before it."""
    try:
        if how == "reset":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        else:
            s.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    s.close()


def _relay(real, inner):
    """real: towards the other Mac.  inner: towards this worker."""
    born, shut = time.time(), threading.Event()
    ths = [threading.Thread(target=_pump, args=(x, y, born, shut), daemon=True) for x, y in ((real, inner), (inner, real))]
    for t in ths:
        t.start()

    def end():
        for t in ths:
            t.join()
        r = _ended(born)
        if r is None:
            real.close()
            inner.close()
            return
        how, side = r.get("how", "reset"), r.get("side", "both")
        for s, name in ((real, "far"), (inner, "near")):
            if side in ("both", name):
                _finish(s, how)
            else:                                       # this end is not told: keep it open, swallow what it sends
                threading.Thread(target=_deaf, args=(s,), daemon=True).start()
    threading.Thread(target=end, daemon=True).start()


def _deaf(s):
    try:
        while s.recv(1 << 16):
            pass
    except OSError:
        pass
    s.close()


def _listen():
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen(1)
    return ls


def wrap(sock):
    """An accepted TCP connection -> what the program should use instead of it."""
    if not FILE:
        return sock
    with _listen() as ls:
        out = socket.create_connection(ls.getsockname())
        inner, _ = ls.accept()
    for s in (sock, out, inner):
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    _relay(sock, inner)
    return out


def via(addr, timeout):
    """An address to dial -> the address to dial instead of it."""
    if not FILE:
        return addr
    end = time.time() + timeout
    while _blocked(time.time()):
        if _rules().get("down"):
            raise OSError(errno.ENETUNREACH, "Network is unreachable")
        if time.time() > end:
            raise TimeoutError("timed out")
        time.sleep(0.01)
    real = socket.create_connection(tuple(addr)[:2], timeout=timeout)
    real.settimeout(None)
    real.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    ls = _listen()

    def run():
        with ls:
            inner, _ = ls.accept()
        inner.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _relay(real, inner)
    threading.Thread(target=run, daemon=True).start()
    return ls.getsockname()
