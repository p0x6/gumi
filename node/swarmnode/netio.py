"""Connections between nodes: mutual TLS through swarmnet (the default), or plain TCP when a
node is started with --insecure (debugging only: no authentication, no encryption).

Frames are swarmchain.wire frames (JSON header + raw payload), the same on every link.

TEST ONLY: SWARM_TEST_INBOUND imitates a firewall that blocks incoming connections.
    refuse      nothing listens on the advertised port (the dialler gets "connection refused")
    blackhole   the port accepts the TCP connection and then never answers (the dialler must
                time out by itself: what a firewall that silently drops looks like)
"""
import os
import socket
import threading

from . import home

home.add_paths()
from swarmchain import wire                                # noqa: E402

INBOUND = os.environ.get("SWARM_TEST_INBOUND", "open")    # open | refuse | blackhole


class Net:
    """This process's way of making and accepting connections."""

    def __init__(self, sec=None, device=None):
        self.sec = sec
        self.device = sec.device_id if sec is not None else device
        self.secure = sec is not None

    def connect(self, addr, expect=None, timeout=3.0):
        """-> (socket, device id of the far end or None).  Raises OSError / swarmnet errors."""
        if self.sec is None:
            return wire.connect(addr, timeout=timeout), None
        sock = self.sec.connect(tuple(addr), expect=expect, timeout=timeout)
        return sock, self.sec.peer(sock)[0]

    def accept(self, tcp_sock):
        """Server side of a freshly accepted TCP connection -> (socket, device id or None)."""
        tcp_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self.sec is None:
            return tcp_sock, None
        sock, device, _serial = self.sec.accept(tcp_sock)
        return sock, device

    def has_role(self, device, *roles):
        if self.sec is None:
            return True
        return self.sec.has_role(device, *roles)


def listener(port, host="0.0.0.0"):
    """A listening TCP socket on `port` (0 = any).  Returns (socket, port, accepting): with the
    test firewall on, the socket exists but `accepting` is False and nobody must accept on it."""
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    if INBOUND == "refuse":
        return s, s.getsockname()[1], False                # bound, not listening: connections are refused
    s.listen(64)
    return s, s.getsockname()[1], INBOUND == "open"


def recv_first(sock, timeout=5.0):
    """The first frame of a connection, with a deadline (a silent peer must not hold a thread)."""
    sock.settimeout(timeout)
    try:
        h, payload = wire.recv_msg(sock)
    finally:
        try:
            sock.settimeout(None)
        except OSError:
            pass
    return h, payload


def was_refused(e):
    """Did this failed connect meet a closed port?  (swarmnet wraps the socket's own error.)"""
    return isinstance(e, ConnectionRefusedError) or isinstance(e.__cause__, ConnectionRefusedError)


def close(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


class SafeSock:
    """A socket several threads may send on (one frame at a time)."""

    def __init__(self, sock):
        self.sock = sock
        self.lock = threading.Lock()
        self.closed = False

    def send(self, hdr, payload=b""):
        with self.lock:
            if self.closed:
                raise OSError("closed")
            wire.send_msg(self.sock, hdr, payload)

    def close(self):
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)           # wakes a reader; the reader closes
        except OSError:
            pass
