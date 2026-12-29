"""./swarm awdl-helper install | uninstall | status

macOS only, UNTESTED ON A MAC (like the helper itself: see guard/README.md).

AWDL is the second Wi-Fi interface macOS keeps for AirDrop, AirPlay, Handoff, Universal Control
and Sidecar.  While it is up, ordinary Wi-Fi traffic stalls (measured between two Macs: p99
224 ms against 32 ms; the two-Mac chain ran at 15.7 instead of 28.9 tokens/s).  Turning the
interface off needs administrator rights, so a tiny root helper does it: only for `awdl0`,
only while this Mac's node is serving over Wi-Fi, and it gives AWDL back by itself if the node
stops or dies.

This command only runs `sudo` because you typed it.  It prints every command first.
"""
import os
import shutil
import subprocess
import sys

from . import home

GUARD = os.path.join(home.BUNDLE, "guard")
HELPER_SRC = os.path.join(GUARD, "awdl_helper.py")
PLIST_SRC = os.path.join(GUARD, "com.swarm.awdl-helper.plist")
HELPER_DST = "/usr/local/libexec/swarm-awdl-helper"
PLIST_DST = "/Library/LaunchDaemons/com.swarm.awdl-helper.plist"
LABEL = "com.swarm.awdl-helper"
SOCKET = "/var/run/swarm-awdl-helper.sock"

INSTALL = [
    ["sudo", "mkdir", "-p", "/usr/local/libexec"],
    ["sudo", "install", "-o", "root", "-g", "wheel", "-m", "755", HELPER_SRC, HELPER_DST],
    ["sudo", "install", "-o", "root", "-g", "wheel", "-m", "644", PLIST_SRC, PLIST_DST],
    ["sudo", "launchctl", "bootstrap", "system", PLIST_DST],
]
UNINSTALL = [
    ["sudo", "launchctl", "bootout", "system/" + LABEL],
    ["sudo", "rm", "-f", PLIST_DST, HELPER_DST],
]


def _show(cmds):
    for c in cmds:
        print("    " + " ".join(c))


def status(out=print):
    installed = os.path.exists(PLIST_DST) and os.path.exists(HELPER_DST)
    running = os.path.exists(SOCKET)
    usable = running and os.access(SOCKET, os.W_OK)
    up = None
    if sys.platform == "darwin":
        home.add_paths()
        from guard import awdl
        up = awdl.awdl_is_up()
    out("AWDL interface (awdl0): %s" % ("up" if up else "down" if up is False else "not present on this system"))
    out("Helper installed:       %s" % ("yes" if installed else "no"))
    out("Helper running:         %s%s" % ("yes" if running else "no",
                                          "" if not running or usable else " (but this user may not use its socket)"))
    if up and not installed:
        out("")
        out("While AWDL is up, the swarm runs at roughly half speed over Wi-Fi. Two ways out:")
        out("  ./swarm awdl-helper install     the node turns AWDL off while it serves (AirDrop, AirPlay,")
        out("                                  Handoff and Universal Control pause on this Mac meanwhile)")
        out("  ./swarm up --awdl leave-on      keep AWDL, accept the speed, silence the reminder")
    return 0


def main(a):
    if a.action == "status":
        return status()
    cmds = INSTALL if a.action == "install" else UNINSTALL
    if a.action == "install":
        print("This installs a small helper that runs as root and can do exactly two things: turn the AWDL")
        print("interface (awdl0) off, and on again. The node asks it to turn AWDL off only while this Mac is")
        print("serving over Wi-Fi. While off, AirDrop, AirPlay, Handoff, Universal Clipboard, Universal Control")
        print("and Sidecar do not work on this Mac; ordinary Wi-Fi and Bluetooth are unaffected.")
        print("The helper is %s (read it: it is short). The plist starts it with /usr/bin/python3," % HELPER_SRC)
        print("which exists once Apple's command line tools are installed (xcode-select --install).")
    else:
        print("This stops and removes the AWDL helper. AWDL is turned back on by the helper as it stops.")
    print("\nCommands (each needs your password through sudo):\n")
    _show(cmds)
    print("")
    if a.dry_run:
        print("--dry-run: nothing was run.")
        return 0
    if sys.platform != "darwin":
        print("This is not a Mac: nothing was run.")
        return 1
    if a.action == "install":
        for f in (HELPER_SRC, PLIST_SRC):
            if not os.path.isfile(f):
                print("Missing %s: nothing was run." % f)
                return 1
    if not shutil.which("sudo"):
        print("sudo was not found: nothing was run.")
        return 1
    if not a.yes:
        try:
            if input("Run them now? [y/N] ").strip().lower() not in ("y", "yes"):
                print("Nothing was run.")
                return 1
        except (EOFError, KeyboardInterrupt):
            print("\nNothing was run.")
            return 1
    for c in cmds:
        print("+ " + " ".join(c))
        rc = subprocess.call(c)
        if rc != 0 and not (a.action == "uninstall" and "bootout" in c):
            print("That command failed (exit %d). Stopping here; `./swarm awdl-helper uninstall` undoes a partial install." % rc)
            return rc
    print("")
    return status()
