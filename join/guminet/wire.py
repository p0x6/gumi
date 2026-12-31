"""Length-prefixed JSON messages used by the founder's enrolment service."""
import json
import struct

from .errors import GuminetError

MAX_MSG = 256 * 1024


def send_msg(sock, obj):
    data = json.dumps(obj, separators=(",", ":")).encode()
    sock.sendall(struct.pack(">I", len(data)) + data)


def _read_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise GuminetError("connection closed by peer")
        buf += chunk
    return buf


def recv_msg(sock):
    (n,) = struct.unpack(">I", _read_exact(sock, 4))
    if n > MAX_MSG:
        raise GuminetError("message too large")
    obj = json.loads(_read_exact(sock, n))
    if not isinstance(obj, dict):
        raise GuminetError("malformed message")
    return obj
