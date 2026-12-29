#!/usr/bin/env python3
"""Privileged AWDL helper.  UNTESTED ON A MAC: never installed, never run as root.

Runs as root (a LaunchDaemon, see com.swarm.awdl-helper.plist and README.md) because
`ifconfig awdl0 down` needs root.  It is deliberately tiny.  Its whole surface:

    a Unix socket (default /var/run/swarm-awdl-helper.sock, root:staff 0660) taking ONE line:

        down <pid>     run  /sbin/ifconfig awdl0 down ; remember <pid> ; (re)start the dead-man timer
        up             run  /sbin/ifconfig awdl0 up

    answered "ok" or "no".  Nothing else is accepted: no other interface, no other command, no
    arguments passed through.  The interface name and the ifconfig path are constants.

It gives AWDL back (`up`) on its own when
  * the process <pid> no longer exists (the worker crashed or was killed),
  * no `down` has arrived for DEADMAN_S seconds (the guard died or hung; the guard repeats
    `down` every second while serving, which is the heartbeat),
  * it is told to stop (SIGTERM from launchd), or it starts (a crash of the helper itself must
    not leave AWDL off).

Who may ask: any local user in the socket's group.  The worst a local user can do through it is
turn AirDrop/AirPlay/Handoff off for as long as they keep asking, or back on.

Standard library only, Python 3.9+.
"""
import os
import select
import signal
import socket
import subprocess
import sys
import time

IFACE = "awdl0"                         # constant: never taken from a request
IFCONFIG = "/sbin/ifconfig"             # absolute path, no shell
SOCKET = "/var/run/swarm-awdl-helper.sock"
DEADMAN_S = 30.0
MAX_LINE = 32


def ifconfig(state):
    assert state in ("up", "down")
    return subprocess.run([IFCONFIG, IFACE, state], timeout=10).returncode == 0


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Helper:
    """The state machine, with the side effects injected so it can be tested anywhere."""

    def __init__(self, set_iface=ifconfig, alive=pid_alive, clock=time.monotonic, deadman_s=DEADMAN_S):
        self.set_iface, self.alive, self.clock, self.deadman = set_iface, alive, clock, deadman_s
        self.held = False               # we took it down and have not given it back
        self.pid = None
        self.last = 0.0
        self.restores = 0

    def request(self, line):
        """One request line -> "ok" or "no"."""
        parts = line.strip().split(" ")
        if parts == ["up"]:
            return "ok" if self.release() else "no"
        if len(parts) == 2 and parts[0] == "down" and parts[1].isdigit() and len(parts[1]) <= 9:
            pid = int(parts[1])
            if pid <= 1 or not self.alive(pid):
                return "no"
            if not self.set_iface("down"):
                return "no"
            self.held, self.pid, self.last = True, pid, self.clock()
            return "ok"
        return "no"

    def release(self):
        ok = self.set_iface("up")
        self.held, self.pid = False, None
        return ok

    def tick(self):
        """Call about once a second: give AWDL back if the watched process is gone or silent."""
        if self.held and (not self.alive(self.pid) or self.clock() - self.last > self.deadman):
            self.restores += 1
            self.release()


def serve(path=SOCKET, group="staff"):
    h = Helper()
    h.release()                         # never start with AWDL left off by a previous run
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o117)
    try:
        srv.bind(path)
    finally:
        os.umask(old)
    try:
        import grp
        os.chown(path, 0, grp.getgrnam(group).gr_gid)
    except Exception:
        pass
    os.chmod(path, 0o660)
    srv.listen(4)

    def stop(*_):
        h.release()
        try:
            os.unlink(path)
        except OSError:
            pass
        os._exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while True:
        r, _, _ = select.select([srv], [], [], 1.0)
        if r:
            conn, _ = srv.accept()
            try:
                conn.settimeout(1.0)
                line = conn.recv(MAX_LINE).decode("ascii", errors="replace")
                conn.sendall((h.request(line) + "\n").encode())
            except Exception:
                pass
            finally:
                conn.close()
        h.tick()


if __name__ == "__main__":
    if sys.platform != "darwin" or os.geteuid() != 0:
        sys.exit("awdl_helper: run as root on macOS (see guard/README.md); nothing done")
    serve()
