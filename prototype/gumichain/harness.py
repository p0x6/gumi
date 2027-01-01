"""Test harness: start worker processes on localhost, inject faults, clean up."""
import atexit
import os
import signal
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class W:
    def __init__(self, proc, port, layers, device=None, home=None):
        self.proc, self.port, self.layers = proc, port, layers
        self.device, self.home = device, home          # secure mode: the worker's enrolled identity
        self.addr = ("127.0.0.1", port)
        self.stopped = False

    @property
    def pin(self):
        """The address as a coordinator in secure mode wants it: with the device id expected there."""
        return self.addr + (self.device,) if self.device else self.addr

    def alive(self):
        return self.proc.poll() is None

    def ctl(self, op, **kw):
        """Owner-guard hook by hand (worker started with ctl=True): one JSON line on its stdin."""
        import json
        self.proc.stdin.write((json.dumps(dict(kw, op=op)) + "\n").encode())
        self.proc.stdin.flush()


class Fleet:
    """Spawns `python3 -m gumichain worker` processes and remembers them so they can be killed."""

    def __init__(self, env=None, worker_args=(), testnet=None):
        self.testnet = testnet          # gumichain.secure.TestNet: every worker gets its own identity
        self.env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""),
                        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.env.update(env or {})
        self.worker_args = list(worker_args)
        self.workers = []
        self.lock = threading.Lock()
        atexit.register(self.close)

    def spawn_many(self, specs, extra=(), ctl=False, env=None):
        """specs: list of layers tuples (a, b) or None (floating spare).  Starts them in parallel.
        ctl: start with --ctl-stdin so the owner-guard hooks can be driven with W.ctl()."""
        started = []
        for layers in specs:
            cmd = [sys.executable, "-m", "gumichain", "worker", "--port", "0", "--host", "127.0.0.1"]
            if layers is not None:
                cmd += ["--layers", "%d:%d" % tuple(layers)]
            ident = (None, None)
            if self.testnet is not None:
                ident = self.testnet.new_device()
                cmd += ["--net-home", ident[0], "--network", self.testnet.name]
            cmd += self.worker_args + list(extra) + (["--ctl-stdin"] if ctl else [])
            p = subprocess.Popen(cmd, env=dict(self.env, **env) if env else self.env, stdout=subprocess.PIPE,
                                 cwd=HERE, stdin=subprocess.PIPE if ctl else None)
            started.append((p, layers, ident))
        out = []
        for p, layers, ident in started:
            line = p.stdout.readline().decode().split()
            if len(line) != 2 or line[0] != "READY":
                raise RuntimeError("worker failed to start: %r" % (line,))
            w = W(p, int(line[1]), tuple(layers) if layers is not None else None, ident[1], ident[0])
            with self.lock:
                self.workers.append(w)
            out.append(w)
        return out

    def spawn_supervised(self, layers, sup_args=(), extra=()):
        """One worker under the owner-guard supervisor (gumichain/supervised.py).  The process
        remembered (and signalled) is the supervisor; the worker is its child and dies with it."""
        cmd = [sys.executable, "-m", "gumichain", "supervised"] + list(sup_args) + [
            "--", "--port", "0", "--host", "127.0.0.1"]
        if layers is not None:
            cmd += ["--layers", "%d:%d" % tuple(layers)]
        ident = (None, None)
        if self.testnet is not None:
            ident = self.testnet.new_device()
            cmd += ["--net-home", ident[0], "--network", self.testnet.name]
        cmd += self.worker_args + list(extra)
        p = subprocess.Popen(cmd, env=self.env, stdout=subprocess.PIPE, cwd=HERE)
        line = p.stdout.readline().decode().split()
        if len(line) != 2 or line[0] != "READY":
            raise RuntimeError("supervised worker failed to start: %r" % (line,))
        w = W(p, int(line[1]), tuple(layers) if layers is not None else None, ident[1], ident[0])
        with self.lock:
            self.workers.append(w)
        return w

    def spawn(self, layers=None, extra=(), ctl=False, env=None):
        return self.spawn_many([layers], extra, ctl, env)[0]

    def by_addr(self, addr):
        for w in self.workers:
            if w.addr == tuple(addr):
                return w
        return None

    def signal(self, w, sig):
        try:
            os.kill(w.proc.pid, sig)
        except ProcessLookupError:
            pass
        if sig == signal.SIGSTOP:
            w.stopped = True
        elif sig == signal.SIGCONT:
            w.stopped = False

    def kill(self, w):
        self.signal(w, signal.SIGKILL)

    def reap(self):
        with self.lock:
            self.workers = [w for w in self.workers if w.alive()]

    def close(self):
        with self.lock:
            ws, self.workers = self.workers, []
        for w in ws:
            try:
                os.kill(w.proc.pid, signal.SIGCONT)
                os.kill(w.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for w in ws:
            try:
                w.proc.wait(timeout=5)
            except Exception:
                pass
            for f in (w.proc.stdout, w.proc.stdin):
                if f:
                    try:
                        f.close()
                    except OSError:
                        pass


class Coord:
    """One `python3 -m gumichain coord` process."""

    def __init__(self, proc, port):
        self.proc, self.port, self.addr = proc, port, ("127.0.0.1", port)

    def alive(self):
        return self.proc.poll() is None


def spawn_coord(fleet, args, home=None, network=None, stderr=None, env=None):
    """Start a coordinator server (primary or backup) next to a Fleet's workers; it is killed
    with the fleet.  Returns Coord."""
    cmd = [sys.executable, "-m", "gumichain", "coord", "--port", "0"] + list(args)
    if home:
        cmd += ["--net-home", home, "--network", network]
    p = subprocess.Popen(cmd, env=dict(fleet.env, **(env or {})), stdout=subprocess.PIPE, stderr=stderr, cwd=HERE)
    line = p.stdout.readline().decode().split()
    if len(line) != 2 or line[0] != "READY":
        raise RuntimeError("coordinator failed to start: %r" % (line,))
    c = Coord(p, int(line[1]))
    w = W(p, c.port, "coord")
    with fleet.lock:
        fleet.workers.append(w)
    return c


def set_net(addr, delay_ms=0.0, jitter_ms=0.0, stall_prob=0.0, stall_ms=0.0, seed=0, nack_prob=0.0,
            in_delay_ms=0.0, sec=None, bw_mbps=0.0):
    """Tell one worker to behave like a slow network.  delay/jitter/stall apply to everything the
    worker sends (its reply to the coordinator, and in direct mode its push to the next slice);
    in_delay_ms applies to what the coordinator sends it (fwd/get/pull).  bw_mbps (0 = unlimited)
    is a link speed: every payload this worker sends to another worker or holder, serves as a
    holder, or receives from the coordinator takes bytes*8/bw longer."""
    from . import wire
    sock = wire.connect(addr) if sec is None else sec.connect(addr)
    try:
        sock.settimeout(5)
        wire.send_msg(sock, {"t": "net", "delay_ms": delay_ms, "jitter_ms": jitter_ms,
                             "stall_prob": stall_prob, "stall_ms": stall_ms, "seed": seed,
                             "nack_prob": nack_prob, "in_delay_ms": in_delay_ms, "bw_mbps": bw_mbps})
        wire.recv_msg(sock)
    finally:
        sock.close()
