"""Owner-guard supervisor: runs the guard (../guard) next to one worker process and turns guard
events into the worker's hooks.

    python3 -m swarmchain supervised [guard options] -- --port 7001 --layers 0:6 [worker options]

The supervisor is a small process (standard library only, no model).  It starts the worker as a
child with --ctl-stdin --start-unloaded and talks to it through JSON lines on the child's stdin;
the child answers on stdout ("CTL {...}").  If the supervisor dies the child's stdin closes and
the worker exits: nothing serves without its guard.

    guard event                 worker hook (worker.py)
    stage 0                     resume_intake
    stage 1                     pause_intake           (no NEW sessions; open ones go on)
    stage 2, going up           goodbye(stay=True)     (hand the primary role off, stay as standby)
    stage 2, coming down        load(budget)           (reload the home slice if it fits the budget)
    stage 3                     unload                 (drop weights and sessions, keep process + enrolment)
    stage 4                     the worker process is stopped (SIGTERM: goodbye, then exit)
    stage 3 after 4             the worker process is started again, unloaded, on the same port
    budget                      remembered; sizes the next load; forwarded in the report
    risk, eligible/ineligible   report(stage, budget, risk, safe_now) -> coordinator ("guard" message)
    leaving_soon                leaving_soon(lead_s, confidence, cause) -> coordinator ("leaving")
    wake                        wake() (the worker closes its coordinator connections)
    worker -> guard             slice_bytes (GuardRunner.set_slice_bytes, BEFORE a load allocates),
                                handoff_done (GuardRunner.handoff_done: releases the sleep hold)

Where the samples come from:

  * On a Mac, with no --trace: guard.macos.LiveSampler and SleepWatcher.  THIS PATH HAS NEVER RUN
    (no Mac here); it follows guard/INTEGRATION.md.
  * --trace NAME: one of the guard's synthetic traces (guard/traces.py: docked, squeeze,
    brief-wakes, ...; plus "steady": docked for ever) through ScenarioSampler, the same closed
    loop as traces.simulate() but with the real worker in it: the memory model sees the bytes the
    worker reports.  The clock is the trace's clock (WarpClock): instant up to --trace-start, then
    --speed trace seconds per real second (--fast A:B runs further spans instantly).  While the trace says the Mac is asleep the child is
    frozen with SIGSTOP (what a sleeping laptop looks like from the network) and thawed on wake.
    This is what makes the whole path testable on Linux.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _guard_pkg():
    try:
        import guard                         # noqa: F401
    except ImportError:
        root = os.environ.get("SWARM_GUARD_PATH") or os.path.dirname(HERE)
        if not os.path.isdir(os.path.join(root, "guard")):
            raise RuntimeError("the owner guard package was not found: expected %s/guard "
                               "(or set SWARM_GUARD_PATH to the folder that contains guard/)" % root)
        sys.path.insert(0, root)
        import guard                         # noqa: F401
    return sys.modules["guard"]


def scenario(name, cfg=None):
    """A guard trace by name: guard.traces.DEMOS, or 'steady' (docked on mains, nothing happens)."""
    _guard_pkg()
    from guard import traces
    if name == "steady":
        return traces.Scenario("steady", 10 ** 9, base=dict(lid_closed=True, ext_displays=1, idle_s=40.0),
                               since_wake_s=3 * 3600.0, cfg=cfg, note="docked, nothing happens")
    if name not in traces.DEMOS:
        raise SystemExit("unknown trace %r; known: steady, %s" % (name, ", ".join(sorted(traces.DEMOS))))
    make = traces.DEMOS[name]
    try:
        return make(cfg=cfg)
    except TypeError:                        # the lambdas in DEMOS take no cfg
        sc = make()
        if cfg is not None:
            sc.cfg = cfg
        return sc


class ScenarioSampler:
    """Injectable sample source: a guard.traces.Scenario with the real worker in the loop.
    Same construction as guard.traces.simulate(), except that what the worker holds is what the
    worker reported (set_slice_bytes), and the owner's pause / quit files are honoured."""

    def __init__(self, sc):
        from guard import traces
        self.sc = sc
        self.mm = traces.MemModel(sc.total)
        self.slice_bytes = 0
        self.first = True
        self.pause_file = os.path.expanduser(sc.cfg.pause_file)
        self.quit_file = os.path.expanduser(sc.cfg.quit_file)

    def sample(self, wall, mono):
        sc, t = self.sc, wall
        s = sc.signals(t)
        s["t"] = t
        if self.first and sc.since_wake_s is not None:
            s["since_wake_s"] = sc.since_wake_s
        self.first = False
        s.update(self.mm.step(sc.owner_mem(t), self.slice_bytes))
        if sc.pressure is not None:
            lvl = sc.pressure(t)
            if lvl is not None:
                s["mem"] = lvl
        s["slice_bytes"] = self.slice_bytes
        s.setdefault("route_wifi", True)        # traces are Wi-Fi laptops unless the script says otherwise
        s["paused"] = bool(s.get("paused")) or os.path.exists(self.pause_file)
        s["quit"] = bool(s.get("quit")) or os.path.exists(self.quit_file)
        return s


class WarpClock:
    """The trace's clock.  Instant until `fast_until`, then `speed` trace seconds per real second.
    A span in which the trace says the Mac is asleep takes `sleep_real_s` real seconds, with
    on_sleep() before and on_wake() after."""

    def __init__(self, sc, fast_until=0.0, speed=1.0, sleep_real_s=1.0, on_sleep=None, on_wake=None, fast=()):
        self.sc, self.speed, self.sleep_real_s = sc, speed, sleep_real_s
        self.spans = [(0.0, fast_until)] + [tuple(x) for x in fast]     # trace spans run instantly
        self.on_sleep, self.on_wake = on_sleep, on_wake
        self.t = 0.0

    def now(self):
        return self.t

    def fast(self):
        return any(a <= self.t < b for a, b in self.spans)

    def sleep(self, d):
        if not self.fast():
            time.sleep(d / self.speed)
        self.t += d
        for a, b in self.sc.sleeps:
            if a <= self.t < b:
                if self.on_sleep:
                    self.on_sleep(self.t)
                if not self.fast():
                    time.sleep(self.sleep_real_s)
                self.t = b
                if self.on_wake:
                    self.on_wake(self.t)
                break


class SimAwdl:
    """Trace mode: stands in for the privileged AWDL helper.  Touches nothing; records what the
    guard asked for in the event log."""

    def __init__(self, log):
        self.log, self.is_down = log, False

    def available(self):
        return True

    def down(self, pid=None):
        if not self.is_down:
            self.is_down = True
            self.log("awdl", ev="down", simulated=True)

    def up(self):
        if self.is_down:
            self.is_down = False
            self.log("awdl", ev="up", simulated=True)

    def is_up(self):
        return not self.is_down


class RouteSampler:
    """Mac: adds route_wifi to the live samples.  The worker tells the supervisor which
    addresses it talks to; `route -n get` says which interface each leaves by.  UNTESTED."""

    def __init__(self, inner, sup_ref, every_s=10.0):
        self.inner, self.sup_ref, self.every = inner, sup_ref, every_s
        self.last, self.value = None, None

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def __setattr__(self, k, v):
        if k in ("inner", "sup_ref", "every", "last", "value"):
            object.__setattr__(self, k, v)
        else:
            setattr(self.inner, k, v)

    def sample(self, wall, mono):
        s = self.inner.sample(wall, mono)
        sup = self.sup_ref[0]
        if sup is not None and (self.last is None or mono - self.last >= self.every):
            self.last = mono
            from guard import awdl
            sup.send("peers")
            self.value = awdl.route_is_wifi(list(sup.peer_ips))
        s["route_wifi"] = self.value
        return s


def _pdeathsig():
    """Linux: the child is killed if the supervisor dies (it could be frozen and unable to notice)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)
    except Exception:
        pass


class Supervisor:
    def __init__(self, worker_args, runner, log=None, python=None, trace_clock=None):
        self.args = list(worker_args)
        self.runner = runner
        self.cfg = runner.cfg
        self.logf = log
        self.python = python or sys.executable
        self.clock = trace_clock
        self.child = None
        self.port = None
        self.ready = threading.Event()
        self.wlock = threading.Lock()
        self.cv = threading.Condition()
        self.seq = 0
        self.acked = 0
        self.sync = False                   # wait for the worker to finish each command (fast-forward)
        self.stage = 3                      # the guard's first event is always stage 3
        self.budget = 0
        self.gpu_op_max_ms = None
        self.risk = self.safe_now = None
        self.frozen = False
        self.child_state = {}
        self.peer_ips = []                  # addresses the worker talks to (never logged)
        runner.worker_alive = self.alive
        runner.worker_pid = lambda: self.child.pid if self.child is not None else None
        runner.subscribe(self.on_event)

    # ---- log
    def log(self, kind, **kw):
        if self.logf:
            d = dict(kw, kind=kind, wall=round(time.time(), 4))
            if self.clock is not None:
                d["t"] = round(self.clock.now(), 3)
            self.logf(d)

    # ---- child process
    def start_child(self):
        cmd = [self.python, "-m", "swarmchain", "worker"] + self.args + ["--ctl-stdin", "--start-unloaded"]
        if self.port is not None:           # a restart keeps the address the coordinators know
            i = cmd.index("--port")
            cmd[i + 1] = str(self.port)
        env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self.ready.clear()
        self.child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=HERE,
                                      preexec_fn=_pdeathsig if sys.platform.startswith("linux") else None)
        threading.Thread(target=self._reader, args=(self.child,), daemon=True).start()
        if not self.ready.wait(30):
            raise RuntimeError("the worker did not start")
        self.log("child", ev="started", pid=self.child.pid, port=self.port)
        self.send("pause_intake")           # nothing new until the guard says stage 0

    def _reader(self, child):
        for raw in child.stdout:
            line = raw.decode(errors="replace").strip()
            if line.startswith("READY "):
                self.port = int(line.split()[1])
                self.ready.set()
            elif line.startswith("CTL "):
                try:
                    self._from_child(json.loads(line[4:]))
                except ValueError:
                    pass
        with self.cv:
            self.acked = self.seq           # nobody will answer any more
            self.cv.notify_all()

    def _from_child(self, d):
        ev = d.get("ev")
        if ev == "slice_bytes":
            self.runner.set_slice_bytes(d.get("bytes") or 0)      # feedback: the guard knows our own footprint
        elif ev == "handoff_done":
            self.runner.handoff_done()                             # releases the sleep hold early (macOS)
        elif ev == "done":
            self.child_state = d
            with self.cv:
                self.acked = max(self.acked, d.get("seq") or 0)
                self.cv.notify_all()
        elif ev == "peers":
            self.peer_ips = list(d.get("ips") or [])
        if ev not in ("done", "peers"):
            self.log("worker", **d)

    def alive(self):
        return self.child is not None and self.child.poll() is None

    def send(self, op, **kw):
        if not self.alive():
            return
        with self.wlock:
            self.seq += 1
            seq = self.seq
            try:
                self.child.stdin.write((json.dumps(dict(kw, op=op, seq=seq)) + "\n").encode())
                self.child.stdin.flush()
            except (OSError, ValueError):
                return
        if self.sync:
            self.wait_done(seq, 10.0)

    def wait_done(self, seq=None, timeout=10.0):
        seq = self.seq if seq is None else seq
        end = time.time() + timeout
        with self.cv:
            while self.acked < seq and self.alive() and time.time() < end:
                self.cv.wait(0.05)
        return self.acked >= seq

    def stop_child(self, grace=3.0):
        c = self.child
        if c is None or c.poll() is not None:
            return
        self.thaw()
        try:
            c.send_signal(signal.SIGTERM)       # the worker says goodbye, waits to be released, exits
            c.wait(grace)
        except subprocess.TimeoutExpired:
            c.kill()
        except OSError:
            pass
        self.runner.awdl_release()              # no worker: AWDL goes back to the owner at once
        self.log("child", ev="stopped")

    def freeze(self, t=None):
        if self.alive() and not self.frozen:
            self.frozen = True
            os.kill(self.child.pid, signal.SIGSTOP)
            self.log("child", ev="frozen")

    def thaw(self, t=None):
        if self.child is not None and self.frozen:
            self.frozen = False
            try:
                os.kill(self.child.pid, signal.SIGCONT)
            except OSError:
                pass
            self.log("child", ev="thawed")

    # ---- guard events -> hooks
    def _report(self):
        self.send("report", stage=self.stage, budget=self.budget, risk=self.risk, safe_now=self.safe_now,
                  gpu_op_max_ms=self.gpu_op_max_ms)

    def on_event(self, e):
        k, d = e.kind, e.data
        self.log("guard", ev=k, **{a: b for a, b in d.items() if a != "kind"})
        if k == "stage":
            self._stage(d["n"])
        elif k == "budget":
            self.budget, self.gpu_op_max_ms = d.get("bytes"), d.get("gpu_op_max_ms")
            self._report()
        elif k == "risk":
            self.risk, self.safe_now = d.get("score"), d.get("safe_now")
            self._report()
        elif k == "leaving_soon":
            self.send("leaving_soon", lead_s=d.get("lead_s"), confidence=d.get("confidence"), cause=d.get("cause"))
        elif k == "wake":
            self.send("wake")

    def _stage(self, n):
        was, self.stage = self.stage, n
        if n >= 4:
            self.stop_child()
            return
        if not self.alive():
            self.start_child()                  # unloaded, intake paused
        self._report()                          # the coordinator hears the stage before the hook acts
        if n == 3 and was < 3:
            self.send("unload")
        elif n == 2 and was > 2:
            self.send("load", budget=self.budget)
        elif n == 2 and was < 2:
            self.send("goodbye", stay=True, timeout=self.cfg.handoff_window_s)
        if n >= 1:
            self.send("pause_intake")
        else:
            self.send("resume_intake")


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="swarmchain supervised",
                                 description="one worker under the owner guard; worker options go after --")
    ap.add_argument("--trace", default=None, help="drive the guard with a synthetic trace instead of this Mac: "
                    "steady, docked, lid, brief-wakes, idle, squeeze, flap, lock, battery")
    ap.add_argument("--trace-start", type=float, default=0.0, help="trace seconds to run through instantly first")
    ap.add_argument("--fast", action="append", default=[], metavar="A:B",
                    help="also run trace seconds A..B instantly (repeatable)")
    ap.add_argument("--speed", type=float, default=1.0, help="trace seconds per real second otherwise")
    ap.add_argument("--sleep-real-s", type=float, default=1.0, help="real seconds a trace sleep takes")
    ap.add_argument("--no-freeze", action="store_true", help="trace: do not SIGSTOP the worker while the trace sleeps")
    ap.add_argument("--guard-config", default=None, help="JSON file of guard threshold overrides")
    ap.add_argument("--event-log", default=None, help="write one JSON line per guard event / hook here")
    ap.add_argument("--no-native", action="store_true", help="Mac: command-line readings only")
    ap.add_argument("--awdl", choices=["off_while_serving", "leave_on"], default=None,
                    help="AWDL (AirDrop, AirPlay, Handoff, Universal Control, Sidecar) while this Mac serves over "
                         "Wi-Fi: off_while_serving (default; needs the helper, see guard/README.md) or leave_on")
    if "--" not in argv:
        ap.error("worker options must follow --")
    i = argv.index("--")
    a, wargs = ap.parse_args(argv[:i]), argv[i + 1:]
    if "--port" not in wargs:
        ap.error("the worker needs --port")
    _guard_pkg()
    from guard import GuardConfig
    from guard.runner import GuardRunner
    cfg = GuardConfig.load(a.guard_config) if a.guard_config else GuardConfig.load()
    if a.awdl:
        cfg.awdl = a.awdl
    logf = None
    if a.event_log:
        f = open(a.event_log, "a", buffering=1)
        lk = threading.Lock()

        def logf(d):
            with lk:
                f.write(json.dumps(d, separators=(",", ":")) + "\n")
    if a.trace:
        sc = scenario(a.trace, cfg)
        cfg = sc.cfg
        clock = WarpClock(sc, a.trace_start, a.speed, a.sleep_real_s,
                          fast=[[float(v) for v in x.split(":")] for x in a.fast])
        runner = GuardRunner(cfg, ScenarioSampler(sc), wall=clock.now, mono=clock.now, sleep=clock.sleep)
        sup = Supervisor(wargs, runner, logf, trace_clock=clock)
        runner.awdl_actuator = SimAwdl(sup.log)
        if not a.no_freeze:
            clock.on_sleep, clock.on_wake = sup.freeze, sup.thaw
    else:
        if sys.platform != "darwin":
            raise SystemExit("the live guard needs macOS; here use --trace NAME (see --help)")
        from guard import macos                           # UNTESTED: never run on a Mac
        from guard import awdl
        ref = [None]
        runner = GuardRunner(cfg, RouteSampler(macos.LiveSampler(cfg, native=not a.no_native), ref))
        sup = Supervisor(wargs, runner, logf)
        ref[0] = sup
        runner.awdl_actuator = awdl.HelperClient(cfg.awdl_helper_socket)
        if cfg.awdl == "off_while_serving" and not runner.awdl_actuator.available():
            print("AWDL left on: no helper (see guard/README.md)", file=sys.stderr, flush=True)
        policy = macos.SleepPolicy(runner.on_will_sleep, runner.on_wake, cfg.handoff_window_s,
                                   on_cancelled=runner.on_sleep_cancelled)
        macos.SleepWatcher(policy).start()
        runner.worker_attached = True                     # the sleep hold waits for handoff_done()
        clock = None

    def bye(*_):
        sup.stop_child(1.0)
        runner.awdl_release()
        os._exit(0)
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    sup.start_child()
    announced = [False]

    def on_tick(r, evs):
        if clock is not None:
            sup.sync = clock.fast()
        if not announced[0] and (clock is None or clock.now() >= a.trace_start):
            sup.wait_done()
            announced[0] = True
            print("READY %d" % sup.port, flush=True)       # same line a bare worker prints

    sup.sync = clock is not None and clock.fast()
    runner.run(should_stop=(lambda: clock.now() > sc.duration) if clock is not None else None, on_tick=on_tick)
    sup.log("trace", ev="end")
    while True:                                           # trace over: keep the worker as it is
        time.sleep(3600)


if __name__ == "__main__":
    main(sys.argv[1:])
