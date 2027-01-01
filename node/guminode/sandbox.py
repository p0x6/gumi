"""A macOS sandbox around the process that runs the model.

Nothing in Gumi acts on what a model writes.  This is the second fence, for the day something is wrong with
that process: a flaw in the model code, in a library, or in how it reads messages from other Macs.  macOS
itself then refuses to let it

  * start any program except the few it needs (Python, openssl and two that list network ports),
  * read the owner's files, other than the model, Gumi's code and this device's own certificate,
  * write anywhere except that certificate folder and a private temporary folder,
  * use the clipboard, the keychain, other apps, or the network's master key on the first Mac.

It does NOT limit which addresses the process can connect to: macOS sandbox rules cannot name an address.
It covers the model process only, not the rest of `gumi up`.

Before anything is started, check() runs a small program inside the same sandbox that tries the forbidden
things.  If one of them works, or something needed does not, `gumi up --sandbox` refuses to start.
"""
import json
import os
import shutil
import subprocess
import sys

from . import home

TOOL = "/usr/bin/sandbox-exec"
MARK = "SANDBOX-CHECK "

# In these rules the last one that matches wins.
PROFILE = """(version 1)
(allow default)

(deny process-exec*)
(allow process-exec* %(exec)s)
(deny signal)
(allow signal (target self) (target same-sandbox))

(deny file-read-data %(private)s)
(allow file-read-data %(read)s)
(deny file-write*)
(allow file-write* %(write)s
    (literal "/dev/null") (literal "/dev/zero") (literal "/dev/dtracehelper")
    (regex #"^/private/var/folders/[^/]+/[^/]+/C/.*com\\.apple\\.metal"))
%(secret)s
(deny network-outbound (remote unix-socket))
(allow network-outbound (literal "/private/var/run/mDNSResponder") (literal "/private/var/run/syslog"))
(deny appleevent-send)
(deny mach-lookup
    (global-name-regex #"^com\\.apple\\.pasteboard")
    (global-name "com.apple.SecurityServer") (global-name "com.apple.securityd.xpc")
    (global-name-regex #"^com\\.apple\\.coreservices\\.(launchservicesd|appleevents|quarantine-resolver)")
    (global-name-regex #"^com\\.apple\\.lsd\\."))
"""


def _quote(path):
    if any(ord(c) < 32 for c in path):
        raise ValueError("a folder name contains a control character: %r" % path)
    return '"%s"' % path.replace("\\", "\\\\").replace('"', '\\"')


def _both(paths):
    """Each path as given and with links resolved (macOS compares the resolved one)."""
    out = []
    for p in paths:
        for q in (os.path.abspath(p), os.path.realpath(p)):
            if q not in out:
                out.append(q)
    return out


def _rule(kind, paths):
    return " ".join("(%s %s)" % (kind, _quote(p)) for p in _both(paths))


def _python_folders():
    """The folders of this Python: the environment, and the installation it was made from."""
    out = [p for p in (sys.prefix, sys.base_prefix) if os.path.realpath(p) not in ("/", "/usr", "/usr/local", "/opt/homebrew")]
    return out


def _model_folders(path):
    """A model folder, and the store its files may be links into (the Hugging Face layout)."""
    if not path:
        return []
    out = [path]
    if os.path.isdir(path):
        for name in os.listdir(path):
            real = os.path.realpath(os.path.join(path, name))
            folder = os.path.dirname(real)
            if folder not in out and not os.path.realpath(path) == folder:
                out.append(folder)
    return out


class Sandbox:
    def __init__(self, hm, model=None, network=None, python=None):
        self.home, self.model, self.python, self.network = hm, model, python or sys.executable, network
        self.tmp = os.path.join(hm.run, "worker-tmp")
        os.makedirs(self.tmp, mode=0o700, exist_ok=True)
        self.net = hm.net_home
        self.layout = os.path.join(hm.run, "layout.json")            # the sizes of the layers; the agent writes it
        self.ca = os.path.join(hm.net_home, network, "ca") if network else None

    def profile(self):
        openssl = os.environ.get("GUMINET_OPENSSL") or "openssl"
        programs = [self.python] + [p for p in map(shutil.which, (openssl, "ifconfig", "networksetup")) if p]
        code = _python_folders() + list(home.IMPORT_PATHS) + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        writes = [self.net, self.tmp]
        private = [os.path.expanduser("~"), "/Users", "/Volumes", os.path.dirname(self.net)]
        return PROFILE % dict(
            exec=_rule("literal", programs) + " " + _rule("subpath", _python_folders()),
            private=_rule("subpath", private),
            read=_rule("subpath", code + _model_folders(self.model) + writes) + " " + _rule("literal", [self.home.run, self.layout]),
            write=_rule("subpath", writes),
            secret="(deny file-read* file-write* %s)\n" % _rule("subpath", [self.ca]) if self.ca else "")

    def wrap(self, cmd):
        tool = TOOL if sys.platform == "darwin" else os.environ.get("GUMI_TEST_SANDBOX") or TOOL   # tests on Linux
        return [tool, "-p", self.profile()] + list(cmd)

    def env(self):
        return {"TMPDIR": self.tmp}

    def check(self, gpu=False, debug=False):
        """-> list of problems; empty when the sandbox holds and what the model process needs works.
        debug: if the check dies, include what it wrote (it can hold file names), not only the kind of error."""
        if sys.platform != "darwin" and not os.environ.get("GUMI_TEST_SANDBOX"):
            return ["the sandbox needs macOS"]
        want = dict(home=self.home.dir, node_json=self.home.node_json, ca=self.ca, tmp=self.tmp, net=self.net, model=self.model, gpu=gpu, network=self.network, layout=self.layout, private=os.path.join(self.home.run, "sandbox-check"))
        cmd = [self.python, "-X", "faulthandler", "-m", "guminode.sandbox", json.dumps(want)]
        made = [want["private"]] + ([] if os.path.exists(self.layout) else [self.layout])
        for path in made:
            with open(path, "w") as f:
                f.write("{}")
        try:
            p = subprocess.run(self.wrap(cmd), env=home.child_env(self.env()), cwd=self.home.run,
                               capture_output=True, text=True, timeout=120)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            return ["the check could not run (%s)" % e]
        finally:
            for path in made:
                os.unlink(path)
        for line in p.stdout.splitlines():
            if line.startswith(MARK):
                return json.loads(line[len(MARK):])
        why = ", ".join(x for x in (home.how_it_ended(p.returncode), home.error_kind(p.stderr)) if x)
        if debug:
            return ["the check did not finish: %s\n%s" % (why, p.stderr.strip()[-1500:])]     # the end names the error
        return ["the check did not finish: %s (gumi up --sandbox --debug shows what it wrote)" % why]


# ------------------------------------------------------------------ runs inside the sandbox
def _refused(fn):
    """True if the system said no.  "No such file" is not a no."""
    try:
        fn()
    except PermissionError:
        return True
    except OSError as e:
        return e.errno in (1, 13)
    return False


def _probe(want):
    bad = []

    def write(path):
        with open(path, "xb"):
            pass
        os.unlink(path)

    def read(path):
        with open(path, "rb") as f:
            f.read(1)

    def must_refuse(what, fn):
        if not _refused(fn):
            bad.append("not blocked: " + what)

    def must_work(what, fn):
        try:
            fn()
        except Exception as e:
            bad.append("does not work: %s (%s)" % (what, e))

    for prog in ("/bin/sh", "/usr/bin/true", "/usr/bin/osascript", "/usr/bin/open"):
        if os.path.exists(prog):
            must_refuse("starting " + prog, lambda: subprocess.run([prog, "-c", ":"], capture_output=True, timeout=10))
    name = ".gumi-sandbox-check-%d" % os.getpid()
    for folder in (os.path.expanduser("~"), want["home"], "/private/tmp" if os.path.isdir("/private/tmp") else "/tmp"):
        must_refuse("writing in " + folder, lambda: write(os.path.join(folder, name)))
    must_refuse("listing the home folder", lambda: os.listdir(os.path.expanduser("~")))
    if want["node_json"]:
        must_refuse("reading files in the home folder", lambda: read(want["node_json"]))
    if want["ca"] and os.path.exists(os.path.dirname(want["ca"])):
        # present or not, looking inside must be refused; os.path.exists() says False for both
        key = os.path.join(want["ca"], "ca.key")
        if os.path.exists(key):
            bad.append("not blocked: the network's master key")

    must_refuse("reading Gumi's other files", lambda: read(want["private"]))
    must_work("reading the sizes of the layers", lambda: read(want["layout"]))
    must_work("the private temporary folder", lambda: write(os.path.join(want["tmp"], name)))
    if want["net"] and os.path.isdir(want["net"]):
        must_work("the certificate folder", lambda: write(os.path.join(want["net"], name)))
    exe = shutil.which(os.environ.get("GUMINET_OPENSSL") or "openssl")
    if exe:
        must_work("openssl", lambda: subprocess.run([exe, "version"], capture_output=True, timeout=20, check=True))

    def start():                                     # what the model process does first; a crash here ends the check
        import numpy as np
        from . import netio, worker                  # noqa: F401
        np.linalg.norm(np.ones((64, 64), np.float32) @ np.ones((64, 64), np.float32))
        netio.listener(0)[0].close()
        if want["network"] and os.path.exists(os.path.join(want["net"], want["network"], "config.json")):
            from gumichain.secure import Sec
            Sec(want["net"], want["network"])
    must_work("starting the model process", start)
    if want["model"]:
        cfg = os.path.join(want["model"], "config.json") if os.path.isdir(want["model"]) else want["model"]
        must_work("reading the model", lambda: read(cfg))
    if want["gpu"]:
        def compute():
            import mlx.core as mx
            import mlx_lm                                # noqa: F401
            x = mx.random.normal((256, 256))
            mx.eval(mx.softmax(x @ x, axis=-1))
        must_work("the GPU", compute)
    return bad


def self_test():
    """`scripts/dev sandbox-check`: the check on a made-up network in a temporary folder."""
    import tempfile
    root = tempfile.mkdtemp(prefix="gumi-sandbox-")
    try:
        hm = home.Home(root)
        hm.ensure()
        os.makedirs(os.path.join(hm.net_home, "test", "ca"))
        for path in (hm.node_json, os.path.join(hm.net_home, "test", "ca", "ca.key")):
            with open(path, "w") as f:
                f.write("{}")
        try:
            import mlx_lm                                # noqa: F401
            gpu = True
        except ImportError:
            gpu = False
        bad = Sandbox(hm, network="test").check(gpu=gpu)
        print("\n".join(bad) if bad else "The sandbox holds%s." % (
            ", and the GPU works in it" if gpu else " (the GPU was not tried: mlx-lm is not installed)"))
        return 1 if bad else 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(self_test())
    print(MARK + json.dumps(_probe(json.loads(sys.argv[1]))), flush=True)
