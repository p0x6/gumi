"""numpy stand-in for mlx.core (TEST ONLY).  mx.array IS numpy.ndarray."""
import numpy as np

FAKE = True
float16 = np.dtype("float16")
float32 = np.dtype("float32")
int32 = np.dtype("int32")
bfloat16 = "bfloat16-not-available-in-fake"
_peak = [0]


def array(x, dtype=None):
    a = np.array(x, dtype=dtype)
    if a.dtype == np.int64:
        a = a.astype(np.int32)
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    return a


def eval(*args):
    return None


async_eval = eval


def clear_cache():
    return None


def get_active_memory():
    return 0


def get_peak_memory():
    return 0


def get_cache_memory():
    return 0


def zeros(shape, dtype=float32):
    return np.zeros(shape, dtype=dtype)


def load(path):
    """mx.load for a .safetensors file: {name: array}.  (The real one is lazy.)"""
    import json
    import struct
    names = {"F16": "float16", "F32": "float32", "F64": "float64", "I32": "int32", "I64": "int64", "U32": "uint32"}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode())
        data = f.read()
    out = {}
    for k, e in hdr.items():
        if k == "__metadata__":
            continue
        a, b = e["data_offsets"]
        out[k] = np.frombuffer(data[a:b], dtype=names[e["dtype"]]).reshape(e["shape"]).copy()
    return out


def concatenate(xs, axis=0):
    return np.concatenate(xs, axis=axis)


def argmax(x, axis=None):
    return np.argmax(x, axis=axis)


def default_device():
    return "fake-cpu"


def default_stream(device=None):
    import threading
    return "fake-stream-%d" % threading.get_ident()
