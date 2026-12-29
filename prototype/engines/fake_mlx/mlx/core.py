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


def concatenate(xs, axis=0):
    return np.concatenate(xs, axis=axis)


def argmax(x, axis=None):
    return np.argmax(x, axis=axis)


def default_device():
    return "fake-cpu"


def default_stream(device=None):
    import threading
    return "fake-stream-%d" % threading.get_ident()
