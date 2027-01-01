"""Virtual Macs: each is a home folder plus the real `guminode` commands run as separate
processes on localhost.  Nothing is mocked except what cannot exist here: the model (stand-in
engines), the owner guard's readings (the fixed, always-eligible source with a budget set per
Mac) and the firewall (GUMI_TEST_INBOUND).  Every connection is real TCP with real mutual TLS.
"""
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NODE = os.path.dirname(HERE)
BUNDLE = os.path.dirname(NODE)
PATHS = [NODE, os.path.join(BUNDLE, "prototype"), os.path.join(BUNDLE, "join"), BUNDLE]
for p in PATHS:
    if p not in sys.path:
        sys.path.insert(0, p)

MODEL = "standin:layers=12,lb=1000"        # 12 layers of 1000 "bytes" each: budgets below are in those units

_next_port = [21000 + (os.getpid() % 500) * 20]


def free_port():
    while True:
        _next_port[0] += 1
        p = _next_port[0]
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", p))
            return p
        except OSError:
            continue
        finally:
            s.close()


class Failed(Exception):
    pass


class VMac:
    def __init__(self, world, name, budget, firewall="open", env=None):
        self.world, self.name, self.budget, self.firewall = world, name, budget, firewall
        self.home = os.path.join(world.root, name)
        self.port = free_port()
        self.api_port = None
        self.proc = None
        self.log = os.path.join(world.root, name + ".out")
        self.extra_env = dict(env or {})
        self.up_args = []
        self.faults = False             # True (before `up`): its network and engine can be made to fail

    # ---- faults (guminode/testnet.py, worker._test_hang)
    def net(self, **rules):
        """New rules for this Mac's network, in force at once in all its worker processes."""
        p = os.path.join(self.home, "test-net")
        with open(p + ".new", "w") as f:
            json.dump(rules, f)
        os.replace(p + ".new", p)

    def blip(self, seconds, rto=1.0):
        t = time.time()
        self.net(**{"from": t, "to": t + seconds, "rto": rto})

    def end(self, how="reset", side="both", away=0.0, down=False):
        """Every connection of this Mac ends now (testnet.py), and for `away` seconds from now it is
        off the network besides."""
        t = time.time()
        self.net(**{"end": t, "how": how, "side": side, "from": t, "to": t + away, "rto": 1.0, "down": down})

    def away_then_end(self, seconds, how="reset", side="both"):
        """Silence first; the connections end when it is back."""
        t = time.time()
        self.net(**{"from": t, "to": t + seconds, "rto": 1.0, "end": t + seconds, "how": how, "side": side})

    def half_open(self):
        self.net(cut=time.time())

    def hang_engine(self):
        with open(os.path.join(self.home, "test-hang"), "w") as f:
            f.write(str(time.time()))

    def kill_worker(self):
        """Only the worker process of slot 0 crashes; the node agent starts another."""
        kids = subprocess.run(["pgrep", "-P", str(self.proc.pid), "-f", "--", "--slot 0"], capture_output=True, text=True).stdout.split()
        os.kill(int(kids[0]), signal.SIGKILL)

    def env(self, **kw):
        e = dict(os.environ, PYTHONPATH=os.pathsep.join(PATHS), PYTHONDONTWRITEBYTECODE="1",
                 GUMI_HOME=self.home, GUMI_TEST_ADDRS="127.0.0.1", GUMI_TEST_BUDGET=str(self.budget),
                 GUMI_TEST_TICK="0.1", GUMI_SETTLE_S="0.5", GUMI_GRACE_S="1.0", GUMI_PING_S="0.3",
                 GUMI_LINK_DEAD_S="3", GUMI_TEST_INBOUND=self.firewall, GUMI_RESULTS_DIR=os.path.join(self.world.root, "results"),
                 OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if self.faults:
            e.update(GUMI_TEST_NET=os.path.join(self.home, "test-net"), GUMI_TEST_HANG_FILE=os.path.join(self.home, "test-hang"))
        e.pop("GUMI_FAKE_MLX", None)
        e.pop("PYTHONUNBUFFERED", None)          # users do not have it: it hides output that is held back
        e.update(self.world.env)
        e.update({k: str(v) for k, v in self.extra_env.items()})
        e.update({k: str(v) for k, v in kw.items()})
        return e

    # ---- commands that finish
    def run(self, *args, timeout=60, input=None, check=False, **env):
        p = subprocess.run([sys.executable, "-m", "guminode"] + [str(a) for a in args], env=self.env(**env),
                           capture_output=True, text=True, timeout=timeout, input=input, cwd=self.world.root)
        if check and p.returncode != 0:
            raise Failed("%s: gumi %s -> exit %d\n%s\n%s" % (self.name, " ".join(map(str, args)), p.returncode,
                                                             p.stdout[-2000:], p.stderr[-2000:]))
        return p

    def popen(self, *args, **env):
        return subprocess.Popen([sys.executable, "-m", "guminode"] + [str(a) for a in args], env=self.env(**env),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=self.world.root)

    # ---- the node
    def up(self, *args, wait="is up", timeout=30, **env):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.wait(20)                       # a stop requested a moment ago is still finishing
        if self.is_coord() and self.api_port is None:
            self.api_port = free_port()
        cmd = [sys.executable, "-m", "guminode", "up"] + [str(a) for a in list(self.up_args) + list(args)]
        if self.is_coord() and "--no-api" not in cmd:
            cmd += ["--api-port", str(self.api_port)]
        out = open(self.log, "ab")
        self.mark = os.path.getsize(self.log)
        self.proc = subprocess.Popen(cmd, env=self.env(**env), stdout=out, stderr=subprocess.STDOUT,
                                     cwd=self.world.root, start_new_session=True)
        out.close()
        if wait:
            self.wait_log(wait, timeout)
        return self

    # ---- the control server (what the macOS app talks to)
    def app_serve(self, *args, **env):
        """`guminode app-serve`: returns once it printed its CONTROL line."""
        cmd = [sys.executable, "-m", "guminode", "app-serve"] + [str(a) for a in args]
        self.mark = os.path.getsize(self.log) if os.path.exists(self.log) else 0
        self.proc = subprocess.Popen(cmd, env=self.env(**env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     cwd=self.world.root, start_new_session=True, text=True)
        line = self.proc.stdout.readline()
        if not line.startswith("CONTROL "):
            raise Failed("%s: app-serve did not print CONTROL: %r %s" % (self.name, line, self.proc.stdout.read()[-1500:]
                                                                        if self.proc.poll() is not None else ""))
        self.control = json.loads(line[8:])
        self.control_line = line
        return self.control

    def read_control(self):
        with open(os.path.join(self.home, "control.json")) as f:
            self.control = json.load(f)
        return self.control

    def ctl(self, method, path, body=None, token=True, headers=None, raw_body=None, ctype="application/json", timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.control["port"], timeout=timeout)
        h = {}
        if token:
            h["X-Gumi-Token"] = self.control["token"] if token is True else token
        data = raw_body
        if body is not None:
            data = json.dumps(body).encode()
        if data is not None and ctype:
            h["Content-Type"] = ctype
        h.update(headers or {})
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            return r.status, json.loads(raw)
        except ValueError:
            return r.status, raw.decode(errors="replace")

    def ctl_stream(self, method, path, body=None, max_events=None, timeout=60):
        """A server-sent-event response: -> (status, [parsed data objects])."""
        c = http.client.HTTPConnection("127.0.0.1", self.control["port"], timeout=timeout)
        h = {"X-Gumi-Token": self.control["token"]}
        data = None
        if body is not None:
            data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        out = []
        if r.status != 200:
            raw = r.read()
            c.close()
            return r.status, [json.loads(raw)]
        while True:
            line = r.readline()
            if not line:
                break
            if line.startswith(b"data: "):
                out.append(json.loads(line[6:]))
                if max_events and len(out) >= max_events:
                    break
        c.close()
        return r.status, out

    def wait_state(self, states, timeout=25, cond=None):
        end = time.time() + timeout
        st = None
        while time.time() < end:
            code, st = self.ctl("GET", "/api/status")
            if code == 200 and st["state"] in states and (cond is None or cond(st)):
                return st
            time.sleep(0.2)
        try:
            log = open(os.path.join(self.home, "run", "node.log")).read()[-2500:]
        except OSError:
            log = self.output()[-2500:]
        raise Failed("%s: state %s not reached within %s s; last: %s\n%s\n%s" % (
            self.name, states, timeout, json.dumps(st)[:300], json.dumps((st or {}).get("nodes"))[:1200], log))

    def is_coord(self):
        try:
            with open(os.path.join(self.home, "node.json")) as f:
                return json.load(f).get("role") == "coordinator"
        except OSError:
            return False

    def output(self, since_mark=True):
        try:
            with open(self.log, "rb") as f:
                if since_mark:
                    f.seek(getattr(self, "mark", 0))
                return f.read().decode(errors="replace")
        except OSError:
            return ""

    def wait_log(self, text, timeout=20, since_mark=True):
        end = time.time() + timeout
        while time.time() < end:
            o = self.output(since_mark)
            if text in o:
                return o
            if self.proc is not None and self.proc.poll() is not None:
                raise Failed("%s: `up` exited with %s before printing %r:\n%s" % (self.name, self.proc.returncode, text, o[-3000:]))
            time.sleep(0.05)
        raise Failed("%s: %r did not appear within %s s:\n%s\n%s" % (self.name, text, timeout, self.output(since_mark)[-3000:],
                                                                   self.stacks()))

    def stacks(self):
        """Debugging: every thread's stack of the node agent and its workers (kill -USR2)."""
        if self.proc is None or self.proc.poll() is not None:
            return ""
        out = []
        kids = subprocess.run(["pgrep", "-P", str(self.proc.pid)], capture_output=True, text=True).stdout.split()
        marks = {}
        for k in (0, 1):
            f = os.path.join(self.home, "run", "worker-%d.log" % k)
            marks[f] = os.path.getsize(f) if os.path.exists(f) else 0
        for pid in [self.proc.pid] + [int(k) for k in kids]:
            try:
                os.kill(pid, signal.SIGUSR2)
            except OSError:
                pass
        time.sleep(0.7)
        if sys.platform == "darwin" and "--sandbox" in self.proc.args:       # what did macOS refuse?
            r = subprocess.run(["/usr/bin/log", "show", "--last", "2m", "--style", "compact", "--predicate",
                                'eventMessage CONTAINS "deny" AND sender == "Sandbox"'], capture_output=True, text=True)
            out.append("---- refused by the sandbox\n" + "\n".join(own_denials(r.stdout, [self.proc.pid] + kids, self.world.root)[-40:]))
        try:
            with open(os.path.join(self.home, "run", "stacks.log")) as f:
                out.append("---- agent stacks (children: %s)\n%s" % (kids, f.read()[-6000:]))
        except OSError:
            pass
        for f, m in marks.items():
            try:
                with open(f) as fh:
                    fh.seek(m)
                    out.append("---- %s\n%s" % (os.path.basename(f), fh.read()[-5000:]))
            except OSError:
                pass
        return "\n".join(out)

    def pids(self):
        """The node agent and its children, as up.json records them."""
        try:
            with open(os.path.join(self.home, "run", "up.json")) as f:
                d = json.load(f)
            return [d["pid"]] + list(d.get("children", []))
        except (OSError, ValueError, KeyError):
            return [self.proc.pid] if self.proc else []

    def stop(self, timeout=15):
        """Ctrl-C."""
        if self.proc is None or self.proc.poll() is not None:
            return None
        os.kill(self.proc.pid, signal.SIGINT)
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            raise Failed("%s: `up` did not stop within %s s of Ctrl-C:\n%s" % (self.name, timeout, self.output()[-2000:]))

    def kill(self):
        """The Mac vanishes: every process of the node dies at once (kill -9), no goodbye."""
        if self.proc is None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            pass

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    # ---- asking
    def status(self):
        p = self.run("status", "--json", timeout=20)
        if p.returncode != 0:
            raise Failed("%s: status failed: %s" % (self.name, p.stderr[-500:]))
        return json.loads(p.stdout)

    def chat(self, prompt, *args, timeout=90, **kw):
        p = self.run("chat", prompt, "--json", *args, timeout=timeout)
        if p.returncode != 0:
            return {"error": (p.stderr or p.stdout).strip()}
        return json.loads(p.stdout.strip().splitlines()[-1])

    def http(self, method, path, body=None, headers=None, timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.api_port, timeout=timeout)
        h = dict(headers or {})
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            h.setdefault("Content-Type", "application/json")
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            return r.status, json.loads(raw)
        except ValueError:
            return r.status, raw.decode(errors="replace")

    def sse(self, body, timeout=60, on_chunk=None, hangup_after=None):
        """POST a streaming chat completion; returns (status, [parsed chunks], raw text)."""
        c = http.client.HTTPConnection("127.0.0.1", self.api_port, timeout=timeout)
        c.request("POST", "/v1/chat/completions", body=json.dumps(dict(body, stream=True)).encode(),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        chunks, raw, n = [], [], 0
        if r.status != 200:
            data = r.read().decode(errors="replace")
            c.close()
            return r.status, [], data
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode(errors="replace")
            raw.append(line)
            if line.startswith("data: "):
                d = line[6:].strip()
                if d == "[DONE]":
                    chunks.append("[DONE]")
                    break
                obj = json.loads(d)
                chunks.append(obj)
                n += 1
                if on_chunk:
                    on_chunk(obj, n)
                if hangup_after and n >= hangup_after:
                    c.sock.close()                      # the client goes away mid-stream
                    return r.status, chunks, "".join(raw)
        c.close()
        return r.status, chunks, "".join(raw)


def own_denials(text, pids, root):
    """Of everything the sandbox refused on this Mac lately, only what these processes did or what concerns
    the test's own folder: the rest is other programs' business and names them."""
    mine = re.compile(r"\((%s)\) deny\b" % "|".join(str(int(p)) for p in pids))
    said = {line.split("Sandbox:")[-1].strip() for line in text.splitlines() if "Sandbox:" in line}
    return sorted(x for x in said if mine.search(x) or root in x)


class World:
    """A set of virtual Macs in one temporary folder; kills everything it started on close()."""

    def __init__(self, model=MODEL, env=None):
        self.root = tempfile.mkdtemp(prefix="gumi-beta-test-")
        self.model = model
        self.env = dict(env or {})
        self.macs = []

    def mac(self, name, budget, firewall="open", **env):
        m = VMac(self, name, budget, firewall, env)
        self.macs.append(m)
        return m

    def found(self, name="mac-a", budget=8000, firewall="open", **env):
        """init on a new Mac -> (mac, invite function)."""
        a = self.mac(name, budget, firewall, **env)
        a.enrol_port = free_port()
        a.run("init", "--name", name, "--model", self.model, "--port", a.port, "--enrol-port", a.enrol_port, check=True)
        return a

    def invite(self, a):
        return a.run("invite", "--bare", check=True).stdout.strip()

    def join(self, a, name, budget, firewall="open", **env):
        b = self.mac(name, budget, firewall, **env)
        b.run("join", self.invite(a), "--name", name, "--port", b.port, check=True)
        return b

    def wait_connected(self, mac, n):
        return self.wait_status(mac, lambda s: sum(bool(x.get("connected")) for x in s["nodes"]) >= n, what="%d Macs connected" % n)

    def wait_status(self, mac, cond, timeout=20, what="condition"):
        end = time.time() + timeout
        last = None
        while time.time() < end:
            try:
                last = mac.status()
                if cond(last):
                    return last
            except Failed as e:
                last = str(e)
            time.sleep(0.2)
        raise Failed("%s not reached within %s s; last status:\n%s" % (
            what, timeout, json.dumps(last, indent=1)[:3000] if isinstance(last, dict) else last))

    def all_pids(self):
        out = []
        for m in self.macs:
            out += m.pids()
        return out

    def close(self):
        for m in self.macs:
            m.kill()
        subprocess.run(["pkill", "-9", "-f", self.root], capture_output=True)
        shutil.rmtree(self.root, ignore_errors=True)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().split(") ")[-1].split()[0] != "Z"     # a zombie is not running
    except OSError:
        return False


def processes_matching(text):
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    return [l.strip() for l in out.splitlines() if text in l and "ps -eo" not in l]
