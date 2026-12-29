"""On-disk layout and safe file writing.

    ~/.swarmnet/<network>/            0700
        ca.pem        network CA certificate (public)
        crl.pem       current signed revocation list (public)
        device.pem    this device's private key + certificate, 0600
        config.json   network name, device id, founder address, lifetimes
        peers.txt     optional static peers, one "host:port" per line
        ca/           founder only, 0700: ca.key (0600), openssl CA database,
                      invites.json (0600), devices.json
"""
import json
import os
import re
import socket
import stat

from .errors import SwarmnetError

NAME_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,30}[a-z0-9])?$")


def home_dir(home=None):
    return os.path.abspath(os.path.expanduser(
        home or os.environ.get("SWARMNET_HOME") or "~/.swarmnet"))


def clean_name(text, fallback="mac"):
    """Reduce a hostname to the [a-z0-9-] alphabet used in certificate names."""
    s = re.sub(r"[^a-z0-9]+", "-", text.lower().split(".")[0]).strip("-")[:20].strip("-")
    return s or fallback


def default_device_name():
    return clean_name(socket.gethostname())


def check_name(kind, name):
    if not NAME_RE.match(name or ""):
        raise SwarmnetError(f"{kind} name must be 1-32 chars of a-z, 0-9, '-': {name!r}")
    return name


def _write(path, data, mode):
    if isinstance(data, str):
        data = data.encode()
    tmp = f"{path}.tmp.{os.getpid()}.{os.urandom(4).hex()}"
    # O_EXCL + explicit mode: the file never exists with wider permissions.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)          # atomic on POSIX
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_private(path, data):
    _write(path, data, 0o600)


def write_public(path, data):
    _write(path, data, 0o644)


def make_private_dir(path):
    os.makedirs(path, mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)


def check_private(path):
    """Refuse to use a private key file that other users could read."""
    st = os.stat(path)
    if st.st_mode & 0o077:
        raise SwarmnetError(
            f"{path} is readable by other users (mode {stat.S_IMODE(st.st_mode):04o}); "
            "refusing to use it. Fix with: chmod 600")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise SwarmnetError(f"{path} is not owned by the current user")


class Network:
    def __init__(self, name, home=None, dirname=None):
        self.name = check_name("network", name)
        self.home = home_dir(home)
        self.dir = os.path.join(self.home, dirname or name)
        self.ca_pem = os.path.join(self.dir, "ca.pem")
        self.crl_pem = os.path.join(self.dir, "crl.pem")
        self.device_pem = os.path.join(self.dir, "device.pem")
        self.config_json = os.path.join(self.dir, "config.json")
        self.peers_txt = os.path.join(self.dir, "peers.txt")
        self.ca_dir = os.path.join(self.dir, "ca")

    def exists(self):
        return os.path.exists(self.config_json)

    def is_founder(self):
        return os.path.exists(os.path.join(self.ca_dir, "ca.key"))

    def config(self):
        with open(self.config_json) as f:
            return json.load(f)

    def save_config(self, cfg):
        write_private(self.config_json, json.dumps(cfg, indent=1, sort_keys=True) + "\n")

    @property
    def device_id(self):
        return self.config()["device_id"]


def open_network(network=None, home=None):
    """Return an existing Network.  With no name, the only one present is used."""
    if isinstance(network, Network):
        return network
    root = home_dir(home)
    name = network or os.environ.get("SWARMNET_NETWORK")
    if not name:
        found = sorted(d for d in (os.listdir(root) if os.path.isdir(root) else [])
                       if os.path.exists(os.path.join(root, d, "config.json")))
        if len(found) != 1:
            raise SwarmnetError(
                f"expected exactly one network under {root}, found {found or 'none'}; "
                "pass --network")
        name = found[0]
    net = Network(name, home)
    if not net.exists():
        raise SwarmnetError(f"no network {name!r} under {root}")
    return net


def parse_hostport(text, default_port=None):
    """'host:port', '1.2.3.4:port' or '[fe80::1%en5]:port' -> (host, port)."""
    text = text.strip()
    m = re.match(r"^\[(.+)\](?::(\d+))?$", text)
    if m:
        host, port = m.group(1), m.group(2)
    elif text.count(":") == 1:
        host, port = text.split(":")
    else:
        host, port = text, None
    port = int(port) if port else default_port
    if not host or port is None or not 0 < port < 65536:
        raise SwarmnetError(f"expected host:port, got {text!r}")
    return host, port


def format_hostport(host, port):
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def listen_socket(bind="*", port=0):
    """A listening TCP socket.  '*' listens on every interface, IPv4 and IPv6
    (a .local name on a Thunderbolt link may resolve to either)."""
    if bind in ("*", "", None):
        if socket.has_dualstack_ipv6():
            return socket.create_server(("::", port), family=socket.AF_INET6,
                                        dualstack_ipv6=True)
        return socket.create_server(("0.0.0.0", port))
    family = socket.AF_INET6 if ":" in bind else socket.AF_INET
    return socket.create_server((bind, port), family=family)
