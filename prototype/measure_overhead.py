#!/usr/bin/env python3
"""Where a token's time goes in the chain's own software, with the model taken out.

    python3 prototype/measure_overhead.py                 # all layouts, about 4 minutes
    python3 prototype/measure_overhead.py --quick         # the two-Mac layouts only, 1 minute
    python3 prototype/measure_overhead.py --baseline-tree /path/to/older/prototype
                                                          # "before" from another checkout instead

Two columns: "old path" is this same code with SWARM_SLOW_PATH=1 (three receive calls per
message and a writer-thread hop for every coordinator send, as before the speed work) and
"now".  With --baseline-tree the first column is a real older checkout.
    python3 prototype/measure_overhead.py --only wifi --strace     # syscalls per token (needs strace)
    python3 prototype/measure_overhead.py --only wifi --cprofile   # coordinator main thread, top functions

Real worker processes and a real coordinator on localhost; the engine is engines/null_engine.py
(hidden size 2048 as float32, so every hand-off is the 8,192 bytes the 35B model hands over;
compute per slice is a few microseconds).  What is left is the chain: framing, sockets,
threads, bookkeeping.

"wifi" layouts reproduce the two-Mac test: slice 0 next to the coordinator on loopback, the
last slice behind an artificial link of --hop-ms each way (default 4.65 ms, no jitter: the
measured 9.3 ms round trip for an 8 KB message and a small reply).  The delay is the worker's
own --in-delay-ms / --hop-delay-ms, applied only to the remote worker.

Instrumentation is switched on by SWARM_PROF=1 (set by this script for the processes it
starts; never on otherwise) and lives entirely in this file: it wraps functions of
swarmchain.wire / worker / coordinator at start-up and counts with time.perf_counter.
The un-instrumented per-token time is measured first and reported next to it.
"""
import argparse
import collections
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
pc = time.perf_counter
P = collections.defaultdict(float)          # this process's counters


# --------------------------------------------------------------------------- instrumentation
def _timed(key, fn, count=None):
    def w(*a, **k):
        t = pc()
        try:
            return fn(*a, **k)
        finally:
            P[key] += pc() - t
            if count:
                P[count] += 1
    return w


def instrument_wire(wire):
    real = wire.json

    class TJ:
        JSONDecodeError = getattr(real, "JSONDecodeError", ValueError)

        @staticmethod
        def dumps(o, **k):
            t = pc()
            s = real.dumps(o, **k)
            P["ser_s"] += pc() - t
            P["msgs_out"] += 1
            P["bytes_out"] += 8 + len(s)
            return s

        @staticmethod
        def loads(s, **k):
            t = pc()
            o = real.loads(s, **k)
            P["deser_s"] += pc() - t
            P["msgs_in"] += 1
            P["bytes_in"] += 8 + len(s)
            return o
    wire.json = TJ
    send0 = wire.send_msg

    def send_msg(sock, hdr, payload=b""):
        t = pc()
        try:
            return send0(sock, hdr, payload)
        finally:
            P["send_s"] += pc() - t             # serialise + the send system call
            P["bytes_out"] += len(payload)
    wire.send_msg = send_msg
    if hasattr(wire, "send_now"):               # non-blocking send of an encoded frame (coordinator)
        wire.send_now = _timed("send_s", wire.send_now)
    if hasattr(wire, "encode"):
        enc0 = wire.encode

        def encode(hdr, payload=b""):
            P["bytes_out"] += len(payload)
            return enc0(hdr, payload)
        wire.encode = encode

        def send_msg2(sock, hdr, payload=b""):  # send_msg calls encode: do not count the payload twice
            t = pc()
            try:
                return send0(sock, hdr, payload)
            finally:
                P["send_s"] += pc() - t
        wire.send_msg = send_msg2

    def count_in(payload):
        P["bytes_in"] += len(payload)
    for name in ("recv_msg",):
        r0 = getattr(wire, name)

        def recv_msg(sock, _r=r0):
            h, payload = _r(sock)
            count_in(payload)
            if isinstance(h, dict):
                h["_rt"] = pc()                 # when the frame was complete in user space
            return h, payload
        setattr(wire, name, recv_msg)
    if hasattr(wire, "Reader"):
        g0 = wire.Reader.recv_msg

        def rrecv(self):
            if getattr(wire, "SLOW", False):
                return g0(self)                 # goes through recv_msg above
            h, payload = g0(self)
            count_in(payload)
            h["_rt"] = pc()
            return h, payload
        wire.Reader.recv_msg = rrecv


def instrument_worker(wmod):
    W = wmod.Worker
    d0 = W._dispatch

    def dispatch(self, c, h, payload):
        t = pc()
        rt = h.pop("_rt", None)
        if rt is not None and h.get("t") in ("fwd", "get"):
            # frame read -> handler running (the artificial in-delay sleeps in between: taken out)
            P["w_wake_s"] += t - rt - (self.in_delay if getattr(c, "is_coord", False) else 0.0)
        s0, e0, z0 = P["send_s"], P["w_engine_s"], P["w_sleep_s"]
        try:
            return d0(self, c, h, payload)
        finally:
            dt = pc() - t
            if h.get("t") in ("fwd", "get"):
                P["w_steps"] += 1
                P["w_other_s"] += dt - (P["send_s"] - s0) - (P["w_engine_s"] - e0) - (P["w_sleep_s"] - z0)
    W._dispatch = dispatch
    W._apply = _timed("w_engine_s", W._apply)
    W._net_delay = _timed("w_sleep_s", W._net_delay)


def instrument_coordinator(cmod, wire):
    C, Conn = cmod.Coordinator, cmod.Conn
    sent_at = {}
    s0 = Conn.send

    last = [None]                               # when the last slice's reply was read off the socket

    def send(self, hdr, payload=b""):
        sent_at[id(hdr)] = pc()
        first = hdr.get("kind") == "tokens" and hdr.get("T") == 1
        try:
            return s0(self, hdr, payload)
        finally:
            if first and last[0] is not None:   # reply for token t read -> request for t+1 handed on
                P["c_turn_s"] += pc() - last[0]
                P["c_turns"] += 1
                last[0] = None
    Conn.send = send
    if not hasattr(wire, "send_now"):           # baseline: the writer thread calls wire.send_msg(hdr)
        sm = wire.send_msg

        def send_msg(sock, hdr, payload=b""):
            t = sent_at.pop(id(hdr), None)
            if t is not None:
                P["c_writer_hop_s"] += pc() - t
            return sm(sock, hdr, payload)
        wire.send_msg = send_msg
    h0 = C._handle

    def handle(self, ev):
        t = pc()
        if ev[0] == "msg":
            rt = ev[2].pop("_rt", None)
            if rt is not None and ev[2].get("want") in ("argmax", "logits"):
                last[0] = rt
            if rt is not None:
                P["c_reader_hop_s"] += t - rt
                P["c_events"] += 1
        try:
            return h0(self, ev)
        finally:
            P["c_handle_s"] += pc() - t
    C._handle = handle
    C._timers = _timed("c_timers_s", C._timers)
    m0 = C._maintain

    def maintain(self):
        t = pc()
        s = P["send_s"]
        try:
            return m0(self)
        finally:
            P["c_maintain_s"] += pc() - t - (P["send_s"] - s)     # without the sends it makes
            P["c_loops"] += 1
    C._maintain = maintain


def tcp_sockets():
    """Every connected TCP socket object alive in this process (plain or TLS-wrapped, dialled
    or accepted): [local port, peer port, TCP_NODELAY as 0/1, "tls" or "tcp"]."""
    import gc
    import socket
    out = []
    for o in gc.get_objects():
        try:
            if not isinstance(o, socket.socket) or o.fileno() < 0 or o.family not in (socket.AF_INET, socket.AF_INET6) \
                    or o.type != socket.SOCK_STREAM:
                continue
            peer = o.getpeername()
            out.append([o.getsockname()[1], peer[1], int(bool(o.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))),
                        "tls" if hasattr(o, "getpeercert") else "tcp"])
        except (OSError, ValueError, ReferenceError):
            pass                                # a listening or closed socket
    return out


# --------------------------------------------------------------------------- worker launcher
def worker_main(tree, argv):
    sys.path[:0] = [tree, HERE]
    if os.environ.get("SWARM_PROF"):
        from swarmchain import wire, worker
        instrument_wire(wire)
        instrument_worker(worker)

    def ctl():
        for line in sys.stdin:
            cmd = line.strip()
            if cmd == "reset":
                P.clear()
            if cmd in ("reset", "dump"):
                print("PROF " + json.dumps(dict(P)), flush=True)
            if cmd == "socks":
                print("PROF " + json.dumps({"socks": tcp_sockets()}), flush=True)
        os._exit(0)
    threading.Thread(target=ctl, daemon=True).start()
    from swarmchain.__main__ import main
    sys.argv = ["swarmchain"] + argv
    sys.exit(main())


class Wk:
    def __init__(self, proc, port, device=None):
        self.proc, self.port, self.device = proc, port, device
        self.addr = ("127.0.0.1", port)
        self.pin = self.addr + (device,) if device else self.addr

    def ask(self, cmd):
        self.proc.stdin.write((cmd + "\n").encode())
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline().decode()
            if not line:
                return {}
            if line.startswith("PROF "):
                return json.loads(line[5:])


def spawn(tree, specs, model, prof, testnet=None, extra=()):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    env.pop("SWARM_PROF", None)
    if prof:
        env["SWARM_PROF"] = "1"
    out = []
    for a, b in specs:
        cmd = [sys.executable, os.path.abspath(__file__), "--as-worker", tree, "worker", "--port", "0",
               "--host", "127.0.0.1", "--layers", "%d:%d" % (a, b), "--engine", "null",
               "--engine-module", "engines.null_engine", "--model", model, "--grace-ms", "250"] + list(extra)
        dev = None
        if testnet is not None:
            home, dev = testnet.new_device()
            cmd += ["--net-home", home, "--network", testnet.name]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stdin=subprocess.PIPE, cwd=tree)
        out.append((p, dev))
    ws = []
    for p, dev in out:
        line = p.stdout.readline().decode().split()
        if len(line) != 2 or line[0] != "READY":
            raise RuntimeError("worker failed to start: %r" % (line,))
        ws.append(Wk(p, int(line[1]), dev))
    return ws


def kill(ws):
    for w in ws:
        try:
            os.kill(w.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for w in ws:
        try:
            w.proc.wait(timeout=5)
        except Exception:
            pass
        for f in (w.proc.stdin, w.proc.stdout):
            try:
                f.close()
            except OSError:
                pass


# --------------------------------------------------------------------------- one layout
LAYOUTS = [
    # key, slices, standbys, secure, direct, wifi
    ("2 slices", 2, False, False, False, False),
    ("3 slices", 3, False, False, False, False),
    ("2 slices + standbys", 2, True, False, False, False),
    ("3 slices + standbys", 3, True, False, False, False),
    ("2 slices, direct", 2, False, False, True, False),
    ("3 slices, direct", 3, False, False, True, False),
    ("3 slices + standbys, direct", 3, True, False, True, False),
    ("2 slices, mTLS", 2, False, True, False, False),
    ("3 slices, mTLS", 3, False, True, False, False),
    ("3 slices + standbys, mTLS", 3, True, True, False, False),
    ("3 slices, mTLS, direct", 3, False, True, True, False),
    ("wifi: 2 slices (two-Mac layout)", 2, False, False, False, True),
    ("wifi: 2 slices + standbys", 2, True, False, False, True),
    ("wifi: 2 slices, mTLS", 2, False, True, False, True),
    ("wifi: 2 slices, direct", 2, False, False, True, True),
]


def cuts(n_layers, n):
    step = n_layers // n
    edges = [i * step for i in range(n)] + [n_layers]
    return list(zip(edges, edges[1:]))


def reference(Engine, model, slices, prompt, n):
    """The same slices in one process, no chain: what the tokens must be."""
    import numpy as np
    es = [Engine(model, x, y) for x, y in slices]
    ss = [e.new_session() for e in es]
    toks, pos, out = list(prompt), 0, []
    while len(out) < n:
        h = es[0].embed(toks[pos:])
        for e, s in zip(es, ss):
            h = e.forward(s, h, pos)
        pos = len(toks)
        toks.append(int(np.argmax(es[-1].unembed(h[-1:])[0])))
        out.append(toks[-1])
    return out


def run_layout(tree, lay, a, prof, strace=False, cprofile=False):
    """Runs in a fresh interpreter (see child_main): returns a dict of numbers."""
    key, n, standby, secure, direct, wifi = lay
    sys.path[:0] = [tree, HERE]
    from swarmchain import wire, coordinator, harness
    from engines.null_engine import Engine
    if prof:
        instrument_wire(wire)
        instrument_coordinator(coordinator, wire)
    model = "null:layers=%d,d=%d,vocab=512,compute_us=%d" % (a.layers, a.hidden, a.compute_us)
    testnet = sec = None
    if secure:
        from swarmchain.secure import TestNet
        testnet = TestNet()
        sec = testnet.identity("coordinator")
    sl = cuts(a.layers, n)
    ws = spawn(tree, sl + (sl if standby else []), model, prof, testnet)
    res = {"layout": key}
    try:
        if wifi:        # only the last slice is "on the other Mac"; its standby too
            for w in [ws[n - 1]] + ([ws[2 * n - 1]] if standby else []):
                # relayed: coordinator -> remote (in_delay) and remote -> coordinator (delay).
                # direct: the hidden state crosses the link from the local slice (its send delay,
                # which also holds back its small report to the coordinator: not on the token's
                # path) and the token comes back from the remote slice.
                harness.set_net(w.addr, delay_ms=a.hop_ms, in_delay_ms=0 if direct else a.hop_ms, sec=sec)
            if direct:
                harness.set_net(ws[n - 2].addr, delay_ms=a.hop_ms, sec=sec)
        cfg = coordinator.Cfg(direct=direct, shadow=standby, hedge=standby, hedge_ms=30.0 + (2 * a.hop_ms if wifi else 0),
                              detect_ms=5000, ensure_ms=2000, hang_s=60)
        co = coordinator.Coordinator([w.pin for w in ws[:n]], [w.pin for w in ws[n:]], [], cfg, sec=sec)
        prompt = [7, 8, 9, 10]
        co.start(prompt)
        got = co.generate(a.warm)
        co.settle(10)
        for w in ws:
            w.ask("reset")
        P.clear()
        st0 = dict(co.stats)
        tracers = []
        if strace:
            for pid in [os.getpid()] + [w.proc.pid for w in ws]:
                f = "/tmp/swarm-strace-%d.txt" % pid
                tracers.append((pid, f, subprocess.Popen(["strace", "-f", "-c", "-q", "-p", str(pid), "-o", f],
                                                         stderr=subprocess.DEVNULL)))
            time.sleep(1.0)
        prf = None
        if cprofile:
            import cProfile
            prf = cProfile.Profile()
            prf.enable()
        k = len(co.stamps)
        t0 = pc()
        got += co.generate(a.tokens)
        wall = pc() - t0
        if prf:
            prf.disable()
        counters = dict(P)
        st = co.stamps[k - 1:]
        gaps = sorted((y - x) * 1e3 for x, y in zip(st, st[1:]))
        res.update(median_ms=statistics.median(gaps), p10_ms=gaps[len(gaps) // 10], p90_ms=gaps[len(gaps) * 9 // 10],
                   mean_ms=wall / a.tokens * 1e3, tokens=a.tokens,
                   ok=got == reference(Engine, model, sl, prompt, a.warm + a.tokens),
                   stats={k2: v - st0.get(k2, 0) for k2, v in co.stats.items() if v != st0.get(k2, 0)})
        if prof:
            res["coord"] = counters
            res["workers"] = [w.ask("dump") for w in ws]
            res["remote"] = n - 1
        if strace:
            time.sleep(0.2)
            res["strace"] = {}
            for pid, f, tp in tracers:
                tp.send_signal(signal.SIGINT)
                tp.wait(timeout=10)
                rows = {}
                for line in open(f):
                    c = line.split()
                    if len(c) >= 4 and c[0].replace(".", "").isdigit() and c[-1] != "total":
                        rows[c[-1]] = int(c[3])
                os.unlink(f)
                res["strace"]["coordinator" if pid == os.getpid() else "worker%d" % [w.proc.pid for w in ws].index(pid)] = rows
        if prf:
            import io
            import pstats
            s = io.StringIO()
            pstats.Stats(prf, stream=s).sort_stats("tottime").print_stats(14)
            res["cprofile"] = s.getvalue()
        co.close()
        time.sleep(0.05)
    finally:
        kill(ws)
        if testnet:
            testnet.close()
    return res


def child_main(a):
    lay = [x for x in LAYOUTS if x[0] == a.child][0]
    res = run_layout(a.tree, lay, a, a.prof, a.strace, a.cprofile)
    print("RESULT " + json.dumps(res), flush=True)
    os._exit(0)


def run_child(tree, key, a, prof, strace=False, cprofile=False, slow=False):
    cmd = [sys.executable, os.path.abspath(__file__), "--child", key, "--tree", tree, "--tokens", str(a.tokens),
           "--warm", str(a.warm), "--hop-ms", str(a.hop_ms), "--layers", str(a.layers), "--hidden", str(a.hidden),
           "--compute-us", str(a.compute_us)]
    cmd += (["--prof"] if prof else []) + (["--strace"] if strace else []) + (["--cprofile"] if cprofile else [])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("SWARM_SLOW_PATH", None)
    if slow:
        env["SWARM_SLOW_PATH"] = "1"
    r = subprocess.run(cmd, stdout=subprocess.PIPE, env=env, timeout=a.timeout)
    for line in r.stdout.decode().splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError("layout %r failed in %s (exit %s)" % (key, tree, r.returncode))


# --------------------------------------------------------------------------- report
def breakdown(res):
    """Per-token numbers from the instrumented run of one layout."""
    n = res["tokens"]
    c = res["coord"]
    ws = res["workers"]
    us = lambda v: v / n * 1e6                                         # noqa: E731
    g = lambda d, k: d.get(k, 0.0)                                     # noqa: E731
    rw = ws[res["remote"]]
    out = collections.OrderedDict()
    out["coord msgs out/in"] = "%.2f / %.2f" % (g(c, "msgs_out") / n, g(c, "msgs_in") / n)
    out["coord bytes out/in"] = "%.0f / %.0f" % (g(c, "bytes_out") / n, g(c, "bytes_in") / n)
    out["remote link msgs to/from last slice"] = "%.2f / %.2f" % (g(rw, "msgs_in") / n, g(rw, "msgs_out") / n)
    out["remote link bytes to/from last slice"] = "%.0f / %.0f" % (g(rw, "bytes_in") / n, g(rw, "bytes_out") / n)
    out["all workers msgs in/out"] = "%.2f / %.2f" % (sum(g(w, "msgs_in") for w in ws) / n, sum(g(w, "msgs_out") for w in ws) / n)
    out["coord serialise (json+join) us"] = us(g(c, "ser_s"))
    out["coord deserialise (json) us"] = us(g(c, "deser_s"))
    timed = g(c, "send_s") > 0
    out["coord send calls (minus serialise) us"] = us(g(c, "send_s") - g(c, "ser_s")) if timed else "not timed"
    out["coord writer-thread hand-off us"] = us(g(c, "c_writer_hop_s")) if timed else "not timed"
    out["coord reader->loop hand-off us"] = us(g(c, "c_reader_hop_s"))
    out["coord handle events us"] = us(g(c, "c_handle_s"))
    out["coord timers us"] = us(g(c, "c_timers_s"))
    out["coord maintain/feed us"] = us(g(c, "c_maintain_s"))
    out["coord loop turns"] = g(c, "c_loops") / n
    out["coord: token read -> next request sent us"] = g(c, "c_turn_s") / max(1, g(c, "c_turns")) * 1e6
    out["workers serialise us"] = us(sum(g(w, "ser_s") for w in ws))
    out["workers deserialise us"] = us(sum(g(w, "deser_s") for w in ws))
    out["workers send calls us"] = us(sum(g(w, "send_s") - g(w, "ser_s") for w in ws))
    out["workers engine (null model) us"] = us(sum(g(w, "w_engine_s") for w in ws))
    out["workers reader->compute hand-off us"] = us(sum(g(w, "w_wake_s") for w in ws))
    out["workers other (dispatch, buffers, reply build) us"] = us(sum(g(w, "w_other_s") for w in ws))
    out["artificial link sleep ms (remote worker)"] = g(rw, "w_sleep_s") / n * 1e3
    return out


def fmt(v):
    return v if isinstance(v, str) else ("%.2f" % v if v < 100 else "%.0f" % v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--hop-ms", type=float, default=4.65, help="artificial link delay each way in the wifi layouts")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--compute-us", type=int, default=0, help="busy-wait per forward call (model time stand-in)")
    ap.add_argument("--quick", action="store_true", help="only the two-Mac layouts")
    ap.add_argument("--only", default=None, help="only layouts whose name contains this")
    ap.add_argument("--baseline-tree", default=None, help="another checkout's prototype/ folder to compare against")
    ap.add_argument("--no-breakdown", action="store_true", help="skip the instrumented pass")
    ap.add_argument("--strace", action="store_true", help="count system calls per token (slow, separate pass)")
    ap.add_argument("--cprofile", action="store_true", help="profile the coordinator's main thread (separate pass)")
    ap.add_argument("--json", default=None, help="write everything to this file")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--tree", default=HERE, help=argparse.SUPPRESS)
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--prof", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child_main(a)
    lays = [x for x in LAYOUTS if (not a.quick or x[5]) and (not a.only or a.only in x[0])]
    trees = [("before", os.path.abspath(a.baseline_tree), False) if a.baseline_tree else ("old path", HERE, True),
             ("now", HERE, False)]
    allres = {}
    print("null engine: %d layers, hidden %d (float32 rows of %d bytes), %d tokens per cell after %d warm-up; "
          "link delay in wifi layouts %.2f ms each way" % (a.layers, a.hidden, a.hidden * 4, a.tokens, a.warm, a.hop_ms))
    print()
    print("%-34s %s" % ("ms per token: median (p10..p90)", "   ".join("%-24s" % t for t, _, _ in trees)))
    for lay in lays:
        cells = []
        for tname, tree, slow in trees:
            r = run_child(tree, lay[0], a, False, slow=slow)
            allres[(tname, lay[0], "plain")] = r
            cells.append("%6.3f (%6.3f..%6.3f)%s" % (r["median_ms"], r["p10_ms"], r["p90_ms"], "" if r["ok"] else " WRONG TOKENS"))
        print("%-34s %s" % (lay[0], "   ".join("%-24s" % c for c in cells)), flush=True)
    if not a.no_breakdown:
        for lay in lays:
            rows = []
            for tname, tree, slow in trees:
                r = run_child(tree, lay[0], a, True, slow=slow)
                allres[(tname, lay[0], "prof")] = r
                rows.append((tname, r, breakdown(r)))
            print()
            print("breakdown per token, %s  (instrumented run: %s)" % (
                lay[0], ", ".join("%s %.3f ms" % (t, r["median_ms"]) for t, r, _ in rows)))
            if not a.baseline_tree:
                print("  (old path: the coordinator's writer-thread hop and its send calls are not timed in this column)")
            for k in rows[0][2]:
                print("  %-52s %s" % (k, "   ".join("%-18s" % fmt(b[k]) for _, _, b in rows)))
            for t, r, _ in rows:
                if r["stats"]:
                    print("  coordinator counters that moved (%s): %s" % (t, r["stats"]))
    for flag, name in ((a.strace, "strace"), (a.cprofile, "cprofile")):
        if not flag:
            continue
        for lay in lays:
            for tname, tree, slow in trees:
                r = run_child(tree, lay[0], a, False, strace=name == "strace", cprofile=name == "cprofile", slow=slow)
                allres[(tname, lay[0], name)] = r
                print()
                if name == "strace":
                    print("system calls per token, %s (%s; under strace %.2f ms/token):" % (lay[0], tname, r["median_ms"]))
                    for proc, rows in r["strace"].items():
                        top = sorted(rows.items(), key=lambda kv: -kv[1])[:8]
                        print("  %-12s %s" % (proc, "  ".join("%s %.2f" % (k, v / r["tokens"]) for k, v in top)))
                else:
                    print("cProfile, coordinator main thread, %s (%s):" % (lay[0], tname))
                    print(r["cprofile"])
    if a.json:
        json.dump({"|".join(k): v for k, v in allres.items()}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--as-worker":
        worker_main(sys.argv[2], sys.argv[3:])
    else:
        main()
