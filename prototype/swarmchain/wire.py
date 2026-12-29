"""Length-prefixed binary frames over TCP.

    frame  = header_len:u32  payload_len:u32  header(JSON, utf-8)  payload(raw bytes)

The header is a small JSON object ("t" is the message type).  Hidden states and token ids
travel as raw array bytes in the payload; the header carries "dtype" and "shape".
"""
import json
import socket
import struct
import numpy as np

_HDR = struct.Struct("!II")
MAX_FRAME = 1 << 30


def send_msg(sock, hdr, payload=b""):
    h = json.dumps(hdr, separators=(",", ":")).encode()
    sock.sendall(_HDR.pack(len(h), len(payload)) + h + bytes(payload))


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
