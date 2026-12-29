"""Length-prefixed binary frames over TCP.

    frame  = header_len:u32  payload_len:u32  header(JSON, utf-8)  payload(raw bytes)

The header is a small JSON object ("t" is the message type).  Hidden states and token ids
travel as raw array bytes in the payload; the header carries "dtype" and "shape".

A frame is always written with ONE send call (encode() joins the three parts), so a token's
message leaves as one train of segments; Reader reads with one receive call per message when
the kernel already has all of it.  VERSION is the protocol generation each side states in
hello / hello_ack ("v"; absent = 1): see check_version.
"""
import json
import os
import socket
import struct
import numpy as np

_HDR = struct.Struct("!II")
MAX_FRAME = 1 << 30
VERSION = 2                 # frame format and message set; raise it when either stops being compatible
#   1  the original message set
#   2  + want="topk:K" (the last slice answers with the K most likely token ids and their logits)
_DONTWAIT = getattr(socket, "MSG_DONTWAIT", 0)
# SWARM_SLOW_PATH=1: the token path as it was before Reader and send_now (three receive calls
# per message, every coordinator send through its writer thread).  For before/after
# measurements (measure_overhead.py) and for ruling the new path out when something looks odd.
SLOW = bool(os.environ.get("SWARM_SLOW_PATH"))


def check_version(theirs, who="peer", older_ok=False):
    """None if a peer that states protocol generation `theirs` (None = it predates the field,
    which is generation 1) can be talked to, else one line for a human.

    older_ok: the caller only ANSWERS requests (a worker), so an older peer is fine: it never
    asks for anything this generation added.  The side that asks (a coordinator) needs its
    workers to be exactly its own generation."""
    theirs = 1 if theirs is None else theirs
    if theirs == VERSION or (older_ok and isinstance(theirs, int) and 1 <= theirs < VERSION):
        return None
    return ("%s speaks swarmchain wire version %s and this process speaks %s: run the same swarm "
            "release on every machine" % (who, theirs, VERSION))


def encode(hdr, payload=b""):
    """One frame as one bytes object (header and payload are never sent separately)."""
    h = json.dumps(hdr, separators=(",", ":")).encode()
    return b"".join((_HDR.pack(len(h), len(payload)), h, payload))


def send_msg(sock, hdr, payload=b""):
    sock.sendall(encode(hdr, payload))


def can_send_now(sock):
    """True for a plain TCP socket on a system with MSG_DONTWAIT (not TLS: no flags there)."""
    return bool(_DONTWAIT) and type(sock) is socket.socket and not SLOW


def send_now(sock, data):
    """Hand `data` to the kernel without ever blocking.  Returns the number of bytes taken:
    all of it in the normal case; less when the socket buffer is full (the far end is slow or
    frozen) and 0 on an error.  The caller gives the rest to a thread that is allowed to
    block, which also is where a dead socket gets noticed."""
    try:
        return sock.send(data, _DONTWAIT)
    except OSError:
        return 0


def _recv_exact(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise EOFError("connection closed")
        got += k
    return buf


def recv_msg(sock):
    hl, pl = _HDR.unpack(_recv_exact(sock, _HDR.size))
    if hl > MAX_FRAME or pl > MAX_FRAME:
        raise EOFError("bad frame")
    hdr = json.loads(bytes(_recv_exact(sock, hl)))
    payload = _recv_exact(sock, pl) if pl else b""
    return hdr, payload


class Reader:
    """Frames from one socket through a buffer: the 8-byte prefix, the header and the payload
    of a message usually arrive together and then cost one receive call instead of three.
    One thread per socket; do not mix with recv_msg() on the same socket."""

    def __init__(self, sock, size=1 << 16):
        self.sock = sock
        self.buf = bytearray(size)
        self.view = memoryview(self.buf)
        self.r = self.w = 0             # unread bytes are buf[r:w]

    def _need(self, n):
        have = self.w - self.r
        if have >= n:
            return
        if self.r + n > len(self.buf):  # does not fit behind what is there: move it to the front
            rest = bytes(self.view[self.r:self.w])
            if n > len(self.buf):
                self.buf = bytearray(max(n, 2 * len(self.buf)))
                self.view = memoryview(self.buf)
            self.view[:have] = rest
            self.r, self.w = 0, have
        while self.w - self.r < n:
            k = self.sock.recv_into(self.view[self.w:])
            if k == 0:
                raise EOFError("connection closed")
            self.w += k

    def recv_msg(self):
        if SLOW:
            return recv_msg(self.sock)
        self._need(_HDR.size)
        hl, pl = _HDR.unpack_from(self.buf, self.r)
        if hl > MAX_FRAME or pl > MAX_FRAME:
            raise EOFError("bad frame")
        self.r += _HDR.size
        self._need(hl)
        hdr = json.loads(bytes(self.view[self.r:self.r + hl]))
        self.r += hl
        payload = b""
        if pl:
            have = min(pl, self.w - self.r)
            payload = bytearray(pl)     # the caller's own copy: the buffer is reused
            payload[:have] = self.view[self.r:self.r + have]
            self.r += have
            if have < pl:               # a large payload: the rest goes straight into place
                view = memoryview(payload)
                while have < pl:
                    k = self.sock.recv_into(view[have:], pl - have)
                    if k == 0:
                        raise EOFError("connection closed")
                    have += k
        if self.r == self.w:
            self.r = self.w = 0
        return hdr, payload


def pack(a):
    """array -> (meta dict to merge into the header, payload bytes)"""
    a = np.ascontiguousarray(a)
    return {"dtype": a.dtype.str, "shape": list(a.shape)}, a.tobytes()


def unpack(hdr, payload):
    return np.frombuffer(payload, dtype=np.dtype(hdr["dtype"])).reshape(hdr["shape"])


def connect(addr, timeout=3.0):
    s = socket.create_connection(tuple(addr), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.settimeout(None)
    return s


def parse_addr(s):
    """'host:port' -> (host, port);  'device-id@host:port' -> (host, port, device-id): the device
    expected at that address (secure mode)."""
    dev, _, s = s.rpartition("@")
    host, _, port = s.rpartition(":")
    return (host or "127.0.0.1", int(port), dev) if dev else (host or "127.0.0.1", int(port))
