"""gumi info | update | reset: looking after the installed program itself."""
import os
import platform
import shutil
import subprocess
import sys

from . import VERSION, home


def info(a):
    if sys.platform == "darwin":
        for line in home.sh(["system_profiler", "SPHardwareDataType"], timeout=20).splitlines():
            if any(k in line for k in ("Model Name", "Chip", "Memory")):
                print(line.strip())
        print("macOS " + platform.mac_ver()[0])
    else:
        print(platform.platform())
    print("Gumi %s, Python %s" % (VERSION, platform.python_version()))
    print("Program:  " + (home.SOURCE or home.SITE) + ("   (a clone, for development)" if home.SOURCE else ""))
    print("Settings: " + home.gumi_home())
    print("Models:   " + ", ".join(home.models_dirs()))
    try:
        from kit import hop_test
        print("Addresses:")
        for dev, name, ip in hop_test.local_addresses():
            print("  %-16s %s (%s)" % (ip, name, dev))
        print("AWDL (AirDrop's radio) is up: %s" % hop_test.awdl_active())
    except Exception as e:
        print("Addresses could not be read: %s" % e)
    return 0


def update(a):
    """Replaces the installed program with the newest one from where it was installed from."""
    if home.SOURCE:
        print("This is a clone of the repository. Update it with:  git pull && ./setup.sh")
        return 1
    uv = shutil.which("uv") or next((p for p in map(os.path.expanduser, ("~/.local/bin/uv", "/opt/homebrew/bin/uv",
                                                                       "/usr/local/bin/uv")) if os.access(p, os.X_OK)), None)
    if uv is None or not os.path.isfile(os.path.join(sys.prefix, "uv-receipt.toml")):
        print("This copy was not installed with install.sh, so it cannot update itself. Update it the way you installed it.")
        return 1
    if home.Home().running() is not None:
        print("Gumi is running on this Mac. Stop it first (Ctrl-C in the window of `gumi up`), then update.")
        return 1
    r = subprocess.run([uv, "tool", "upgrade", "gumi"])
    if r.returncode:
        print("The update failed. The version you had is still there: %s" % VERSION)
        return 1
    exe = shutil.which("gumi") or os.path.join(os.path.expanduser("~/.local/bin"), "gumi")
    new = home.sh([exe, "--version"], timeout=60).strip()
    if not new:
        print("The new version does not start. Please report this, and run install.sh again to repair it.")
        return 1
    print("%s  (before: %s)\nUpdate the other Macs too, then run `gumi up` on each." % (new, VERSION))
    return 0


def reset(a):
    """Leaves the network: deletes this Mac's identity, settings and history.  Models stay."""
    hm = home.Home()
    if hm.running() is not None:
        print("Gumi is running on this Mac. Stop it first (Ctrl-C in the window of `gumi up`).")
        return 1
    if not (os.path.isfile(hm.node_json) or os.path.isdir(hm.net_home)):
        print("Nothing to reset: this Mac is not part of a group (%s)." % hm.dir)
        return 0
    first = (hm.node() or {}).get("role") == "coordinator"
    print("This deletes this Mac's Gumi identity, settings and usage history in %s.\nDownloaded models are kept." % hm.dir)
    if first:
        print("This is the group's FIRST Mac: the whole group ends, and every other Mac has to join a new one.")
    if not a.yes:
        try:
            if input("Type yes to continue: ").strip().lower() != "yes":
                print("Nothing was deleted.")
                return 1
        except EOFError:
            print("\nNothing was deleted.")
            return 1
    # Only what Gumi itself writes, by name: GUMI_HOME may point at a folder that holds other things.
    for p in (hm.node_json, hm.peers_json, hm.net_home, hm.guard_json, hm.pause_file, hm.quit_file, hm.run,
              hm.control_json, hm.settings_json, os.path.join(hm.dir, "history")):
        if not os.path.lexists(p):
            continue
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
        else:
            os.unlink(p)
    print("Done. Start again with `gumi init` or `gumi join`.")
    return 0
