"""Where a node keeps its state, and small machine facts.

Everything lives under one folder: $GUMI_HOME, default ~/.gumi.  Nothing else on the machine
is written by the everyday commands.

    $GUMI_HOME/
        node.json        this Mac's part in the network (role, ports, model, how to reach the coordinator)
        peers.json       coordinator only: where each enrolled Mac can be dialled, last seen
        net/             the guminet home (CA on the first Mac, this device's key and certificate)
        guard.json       optional owner-guard threshold overrides
        guard-pause      owner's switch: while this file exists the Mac serves nothing
        models/          downloaded models ($GUMI_MODELS changes the place)
        run/up.lock      held while `gumi up` runs (a second copy is refused)
        run/up.json      pid and ports of the running node
        run/status.json  the last status the coordinator sent this Mac (numbers and names only)

No prompt, answer or token id is ever written here.
"""
import fcntl
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit"   # the same as in models.env

# Run from a clone of the repository (developers), or installed as a package (everyone else)?
_root = os.path.dirname(os.path.dirname(HERE))
SOURCE = _root if os.path.isfile(os.path.join(_root, "pyproject.toml")) \
    and os.path.isdir(os.path.join(_root, "prototype", "gumichain")) else None
SITE = os.path.dirname(HERE)                             # installed: the folder that holds every package
IMPORT_PATHS = [SITE, os.path.join(SOURCE, "prototype"), os.path.join(SOURCE, "join"), SOURCE] if SOURCE else [SITE]

DEFAULT_NODE_PORT = 7700        # every Mac: the port other Macs of the network connect to
DEFAULT_ENROL_PORT = 7701       # first Mac only: where `gumi join` enrols
DEFAULT_API_PORT = 8080         # first Mac only: the OpenAI-compatible endpoint (loopback)


def add_paths():
    """Make gumichain, guminet and guard importable (the launcher also sets PYTHONPATH)."""
    for p in IMPORT_PATHS:
        if p not in sys.path:
            sys.path.insert(0, p)


def child_env(extra=None):
    """Environment for child processes: the same import path, no .pyc files."""
    paths = list(IMPORT_PATHS)
    if SOURCE and os.environ.get("GUMI_FAKE_MLX") == "1":  # TEST ONLY: numpy stand-in for mlx
        paths.insert(0, os.path.join(SOURCE, "prototype", "engines", "fake_mlx"))
    old = os.environ.get("PYTHONPATH", "")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths + ([old] if old else [])),
               PYTHONDONTWRITEBYTECODE="1")
    if sys.platform.startswith("linux"):
        # glibc otherwise raises its mmap threshold as it goes and then keeps freed weight arrays in
        # per-thread arenas for good: an unloaded slice would never leave the process.  (Linux only;
        # macOS's allocator returns large blocks when they are freed.)
        env["MALLOC_MMAP_THRESHOLD_"] = "131072"
        env.pop("MALLOC_TRIM_THRESHOLD_", None)
    env.update(extra or {})
    return env


def gumi_home():
    return os.path.abspath(os.path.expanduser(os.environ.get("GUMI_HOME") or "~/.gumi"))


def models_dir():
    """Where models are downloaded to.  One place per person, not per clone or version."""
    return os.path.abspath(os.path.expanduser(os.environ.get("GUMI_MODELS") or os.path.join(gumi_home(), "models")))


def models_dirs():
    """Where models are looked for: the folder above, then models/ in a clone (where they were kept before)."""
    return [models_dir()] + ([os.path.join(SOURCE, "models")] if SOURCE else [])


def prepare_env():
    """Settings the Hugging Face libraries read when they are imported."""
    os.environ["GUMI_MODELS"] = models_dir()              # child processes look in the same place
    if "HF_HOME" not in os.environ:
        old = os.path.join(SOURCE, "models", "hf") if SOURCE else ""
        os.environ["HF_HOME"] = old if old and os.path.isdir(old) else os.path.join(models_dir(), "hf")
    if os.environ.get("GUMI_OFFLINE") == "1":
        os.environ["HF_HUB_OFFLINE"] = "1"


class Home:
    def __init__(self, path=None):
        self.dir = os.path.abspath(os.path.expanduser(path)) if path else gumi_home()
        self.net_home = os.path.join(self.dir, "net")
        self.node_json = os.path.join(self.dir, "node.json")
        self.peers_json = os.path.join(self.dir, "peers.json")
        self.guard_json = os.path.join(self.dir, "guard.json")
        self.pause_file = os.path.join(self.dir, "guard-pause")
        self.quit_file = os.path.join(self.dir, "guard-quit")
        self.run = os.path.join(self.dir, "run")
        self.lock_file = os.path.join(self.run, "up.lock")
        self.up_json = os.path.join(self.run, "up.json")
        self.status_json = os.path.join(self.run, "status.json")
        self.control_json = os.path.join(self.dir, "control.json")
        self.settings_json = os.path.join(self.dir, "settings.json")
        self.node_log = os.path.join(self.run, "node.log")
        self._lock_fd = None

    # ---- small JSON files (atomic, private)
    def ensure(self):
        for d in (self.dir, self.run):
            os.makedirs(d, mode=0o700, exist_ok=True)

    @staticmethod
    def read(path, default=None):
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return default

    def write(self, path, obj):
        self.ensure()
        tmp = "%s.tmp.%d" % (path, os.getpid())
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)

    def node(self):
        return self.read(self.node_json)

    def save_node(self, cfg):
        self.write(self.node_json, cfg)

    def peers(self):
        return self.read(self.peers_json, {}) or {}

    def save_peers(self, peers):
        self.write(self.peers_json, peers)

    def note_peer(self, device, addr=None, **kw):
        """Coordinator: remember where a device can be dialled and anything else known about it."""
        peers = self.peers()
        p = peers.setdefault(device, {"addrs": []})
        if addr and addr not in p["addrs"]:
            p["addrs"].insert(0, addr)
            del p["addrs"][6:]
        p.update(kw)
        self.save_peers(peers)

    # ---- one running node per home
    def lock(self):
        """Take the 'a node is running here' lock.  Returns None on success, else the pid (or 0)
        of the copy that holds it.  The lock goes away with the process, however it dies."""
        self.ensure()
        fd = os.open(self.lock_file, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return (self.read(self.control_json) or self.read(self.up_json) or {}).get("pid") or 0
        self._lock_fd = fd
        return None

    def running(self):
        """The up.json of a node that is running in this home right now, else None."""
        self.ensure()
        try:
            fd = os.open(self.lock_file, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return None
        except OSError:
            return self.read(self.up_json) or {}
        finally:
            os.close(fd)


# --------------------------------------------------------------------------- machine facts
def sh(cmd, timeout=3.0):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def how_it_ended(code):
    """A process's exit status in words."""
    if code >= 0:
        return "exit code %d" % code
    try:
        return "killed by " + signal.Signals(-code).name
    except ValueError:
        return "killed by signal %d" % -code


def error_kind(text):
    """The kind of error a process's last words name, such as "PermissionError"; "" if they name none.
    Only the name, and only of an error Python itself has: the message beside it can hold addresses and file
    names, and any other name could be made to carry them."""
    import builtins
    for line in reversed(text.splitlines()[-40:]):
        m = re.match(r"(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)(?::|$)", line)
        kind = getattr(builtins, m.group(1), None) if m else None
        if isinstance(kind, type) and issubclass(kind, BaseException):
            return m.group(1)
    return ""


def rss_bytes(pid=None):
    """Resident memory of a process now, in bytes (None if it cannot be read).
    Linux: /proc.  macOS: `ps -o rss=` (kilobytes) -- macOS path UNTESTED ON A MAC."""
    pid = pid or os.getpid()
    try:
        with open("/proc/%d/statm" % pid) as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        pass
    if sys.platform == "darwin":            # asks the kernel; `ps` is not allowed in the worker's sandbox
        try:
            import ctypes
            buf = ctypes.create_string_buffer(512)               # struct rusage_info_v0
            if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 0, buf) == 0:
                return int.from_bytes(buf.raw[64:72], sys.byteorder)      # ri_resident_size
        except (OSError, AttributeError):
            pass
    try:
        out = sh(["ps", "-o", "rss=", "-p", str(pid)], timeout=2.0).strip()
        return int(out) * 1024 if out else None
    except ValueError:
        return None


def trim_malloc():
    """Ask the C allocator to give freed memory back to the system now (it otherwise keeps it for
    re-use, and the process looks as large as before).  Linux: malloc_trim(0).
    macOS: malloc_zone_pressure_relief(NULL, 0) -- UNTESTED ON A MAC.  -> True if called."""
    try:
        import ctypes
        import ctypes.util
        if sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
            return True
        if sys.platform == "darwin":
            libc = ctypes.CDLL(ctypes.util.find_library("c"))
            libc.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.malloc_zone_pressure_relief.restype = ctypes.c_size_t
            libc.malloc_zone_pressure_relief(None, 0)
            return True
    except Exception:
        pass
    return False


def low_io_priority():
    """Make the CALLING THREAD's disk reads give way to everything else.
    macOS: setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_THROTTLE) -- UNTESTED ON A MAC.
    Linux: ioprio_set(idle class) for this thread.  -> True if something was set."""
    try:
        import ctypes
        import ctypes.util
        if sys.platform == "darwin":
            libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
            return libc.setiopolicy_np(0, 1, 3) == 0        # IOPOL_TYPE_DISK=0, IOPOL_SCOPE_THREAD=1, IOPOL_THROTTLE=3
        if sys.platform.startswith("linux"):
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            import threading
            nr = {"x86_64": 251, "aarch64": 30}.get(os.uname().machine)
            if nr is None:
                return False
            return libc.syscall(nr, 1, threading.get_native_id(), (3 << 13)) == 0      # IOPRIO_WHO_PROCESS, class idle
    except Exception:
        pass
    return False


def default_name():
    s = re.sub(r"[^a-z0-9]+", "-", socket.gethostname().lower().split(".")[0]).strip("-")[:20].strip("-")
    return s or "mac"


def phys_ram():
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 0


def machine_info():
    """Chip and OS, for the status table only (never used for a decision)."""
    chip = platform.machine()
    osname = "%s %s" % (platform.system(), platform.release())
    if sys.platform == "darwin":                           # macOS only, UNTESTED
        chip = sh(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or chip
        osname = "macOS " + (platform.mac_ver()[0] or "?")
    return {"chip": chip, "os": osname, "mem_total": phys_ram()}


def local_addresses():
    """Every IPv4 address another machine could use to reach this one, most likely first.
    `ifconfig` where it exists (macOS, most Linux), else the routing-table trick."""
    out = []
    text = os.environ.get("GUMI_TEST_ADDRS")              # TEST ONLY: pretend these are our addresses
    if text is not None:
        return [a for a in text.split(",") if a]
    for line in sh(["ifconfig"]).splitlines():
        m = re.search(r"\binet (?:addr:)?(\d+\.\d+\.\d+\.\d+)", line)
        if m and not m.group(1).startswith("127.") and m.group(1) not in out:
            out.append(m.group(1))
    for probe in ("192.0.2.1", "169.254.1.1"):             # no packet is sent: asks the routing table
        try:
            sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sk.connect((probe, 9))
            ip = sk.getsockname()[0]
            sk.close()
            if not ip.startswith("127."):
                if ip in out:
                    out.remove(ip)
                    out.insert(0, ip)                      # the default route's address first
                elif probe == "192.0.2.1":
                    out.insert(0, ip)
        except OSError:
            pass
    # link-local (169.254) addresses last: they only work on a direct cable
    out.sort(key=lambda ip: ip.startswith("169.254."))
    return out or ["127.0.0.1"]


def port_free(port, host="0.0.0.0"):
    s = socket.socket()
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def pick_port(preferred, avoid=(), span=40):
    """The preferred port if nothing is listening there, else the next free one after it."""
    for p in range(preferred, preferred + span):
        if p not in avoid and port_free(p):
            return p
    s = socket.socket()
    s.bind(("0.0.0.0", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def fmt_gb(n):
    if n is None:
        return "?"
    n = float(n)
    if n >= 1e8:
        return "%.1f GB" % (n / 1e9)
    if n >= 1e5:
        return "%.1f MB" % (n / 1e6)
    return "%.1f kB" % (n / 1e3)


def hostport(text, default_port=None):
    text = text.strip()
    host, sep, port = text.rpartition(":")
    if not sep:
        host, port = text, default_port
    if not host or port in (None, ""):
        raise ValueError("expected host:port, got %r" % text)
    return host, int(port)


def now():
    return time.time()
