"""python3 -m swarmnet demo

Three long-running processes on localhost, each with its own state folder:
the founder's service, and one echo listener on each of two joiners.  All
commands go through the real CLI in separate processes and real TCP sockets.
"""
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Demo:
    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="swarmnet-demo-")
        self.procs = []
        self.results = []
        self.env = dict(os.environ, PYTHONPATH=PKG_PARENT, PYTHONUNBUFFERED="1")
        self.env.pop("SWARMNET_HOME", None)
        self.env.pop("SWARMNET_NETWORK", None)

    def home(self, who):
        return os.path.join(self.tmp, who)

    def run(self, who, *args):
        """Run one CLI command as its own process; returns (exit code, output)."""
        p = subprocess.run([sys.executable, "-m", "swarmnet", "--home", self.home(who), *args],
                           env=self.env, capture_output=True, text=True, timeout=60)
        out = (p.stdout + p.stderr).strip()
        print(f"  [{who}] $ swarmnet {' '.join(a if len(a) < 60 else a[:24] + '...' for a in args)}")
        for line in out.splitlines():
            print(f"  [{who}]   {line if len(line) < 110 else line[:60] + '...'}")
        return p.returncode, out

    def spawn(self, who, *args):
        """Start a long-running CLI process; returns (process, list of its output lines)."""
        p = subprocess.Popen([sys.executable, "-m", "swarmnet", "--home", self.home(who), *args],
                             env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = []
        threading.Thread(target=lambda: [lines.append(l.rstrip()) for l in p.stdout],
                         daemon=True).start()
        self.procs.append(p)
        return p, lines

    @staticmethod
    def wait_line(lines, needle, start=0, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            for line in lines[start:]:
                if needle in line:
                    return line
            time.sleep(0.05)
        return None

    def check(self, label, ok, detail=""):
        self.results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f"  -- {detail}" if detail else ""))
        print()

    def raw_attempt(self, port, ca_file, cert_file=None):
        """Hand-rolled TLS 1.3 client (not using swarmnet.tls) that trusts the
        network CA and optionally presents some certificate.  Returns True if
        the listener accepted it (sent its acknowledgement byte)."""
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.check_hostname = False
        ctx.load_verify_locations(cafile=ca_file)
        if cert_file:
            ctx.load_cert_chain(cert_file)
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
                with ctx.wrap_socket(raw) as s:
                    return s.recv(1) == b"\x06"
        except (ssl.SSLError, OSError) as e:
            print(f"  [attacker] client saw: {type(e).__name__}: {getattr(e, 'reason', None) or e}")
            return False

    def close(self):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)


def run_demo():
    d = Demo()
    try:
        return _run(d)
    finally:
        d.close()


def _run(d):
    fport = free_port()
    print(f"== 1. Founder creates the network (state under {d.tmp})")
    rc, out = d.run("founder", "--network", "demo", "create", "--name", "founder",
                    "--host", "127.0.0.1", "--port", str(fport))
    invite_b = out.splitlines()[-1] if rc == 0 else ""
    _, serve_log = d.spawn("founder", "serve", "--bind", "127.0.0.1")
    d.check("founder created network and started its service",
            rc == 0 and d.wait_line(serve_log, "SERVING") is not None)

    print("== 2. Two devices join, each with its own one-time invite")
    rc_b, _ = d.run("bravo", "join", invite_b, "--name", "bravo")
    rc, invite_c = d.run("founder", "invite")
    rc_c, _ = d.run("charlie", "join", invite_c.splitlines()[-1], "--name", "charlie")
    d.check("bravo and charlie enrolled with invites", rc_b == 0 and rc == 0 and rc_c == 0)

    _, log_b = d.spawn("bravo", "listen", "--bind", "127.0.0.1", "--port", "0")
    _, log_c = d.spawn("charlie", "listen", "--bind", "127.0.0.1", "--port", "0")
    line_b, line_c = d.wait_line(log_b, "LISTENING"), d.wait_line(log_c, "LISTENING")
    if not (line_b and line_c):
        d.check("listeners started", False, f"bravo={log_b} charlie={log_c}")
        return 1
    port_b, port_c = int(line_b.split()[1]), int(line_c.split()[1])
    peer_b, peer_c = f"127.0.0.1:{port_b}", f"127.0.0.1:{port_c}"

    print("== 3. Messages over mutual TLS (three processes: founder, bravo, charlie)")
    r1, o1 = d.run("founder", "ping", "--peer", peer_b, "--message", "hello from founder")
    r2, o2 = d.run("bravo", "ping", "--peer", peer_c, "--message", "hello from bravo")
    r3, o3 = d.run("charlie", "ping", "--peer", peer_b, "--message", "hello from charlie")
    ok = (r1 == r2 == r3 == 0 and "bravo-" in o1 and "received from founder-" in o1
          and "charlie-" in o2 and "received from bravo-" in o2
          and "received from charlie-" in o3)
    d.check("members exchanged messages; each side named the other from its certificate", ok)

    ca = os.path.join(d.home("founder"), "demo", "ca.pem")

    print("== 4. Rejected: client with no certificate")
    n = len(log_b)
    accepted = d.raw_attempt(port_b, ca)
    why = d.wait_line(log_b, "REJECTED", start=n)
    print(f"  [bravo]   {why}")
    d.check("client with no certificate is rejected", not accepted and why is not None)

    print("== 5. Rejected: client with a certificate from a different CA")
    rc, _ = d.run("mallory", "--network", "demo", "create", "--name", "mallory",
                  "--host", "127.0.0.1", "--port", str(free_port()))
    n = len(log_b)
    accepted = d.raw_attempt(port_b, ca, os.path.join(d.home("mallory"), "demo", "device.pem"))
    why = d.wait_line(log_b, "REJECTED", start=n)
    print(f"  [bravo]   {why}")
    d.check("client with a certificate from a different CA is rejected",
            rc == 0 and not accepted and why is not None)

    print("== 6. Rejected: revoked device")
    rc_rev, out = d.run("founder", "revoke", "charlie")
    rc_sync, _ = d.run("bravo", "sync")          # bravo fetches the new signed CRL
    n = len(log_b)
    rc_ping, out_ping = d.run("charlie", "ping", "--peer", peer_b, "--message", "still here?")
    why = d.wait_line(log_b, "REJECTED", start=n)
    print(f"  [bravo]   {why}")
    rc_renew, _ = d.run("charlie", "renew")
    rc_ok, _ = d.run("founder", "ping", "--peer", peer_b, "--message", "others still work")
    d.check("revoked device is rejected by a member and cannot renew; others unaffected",
            rc_rev == 0 and rc_sync == 0 and rc_ping != 0 and "REJECTED" in out_ping
            and why is not None and "revoked" in why and rc_renew != 0 and rc_ok == 0)

    print("== 7. Rejected: reused invite")
    rc, out = d.run("delta", "join", invite_b, "--name", "delta")
    d.check("an invite that was already used cannot enrol a second device",
            rc != 0 and "already been used" in out
            and not os.path.exists(os.path.join(d.home("delta"), "demo")))

    failed = d.results.count(False)
    print(f"== {len(d.results) - failed} passed, {failed} failed")
    return 1 if failed else 0
