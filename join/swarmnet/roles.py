"""Signed role list: which devices may do more than be a member.

Mutual TLS answers "is this an enrolled, un-revoked device".  The role list answers "what is
that device allowed to be": the founder signs, with the network CA key, a small JSON document

    {"network": "...", "version": 7, "issued": 1798580000, "roles": {"<device id>": ["coordinator", ...]}}

and members verify it against the CA certificate they already pin.  It travels wherever the
revocation list travels (the founder's service hands both out; anyone may relay it, because it
is trusted for its signature, not its transport) and, like the revocation list, a member never
goes back to an older version.

A device that is not in the list has no roles.  No list at all means nobody has any role:
callers that require a role fail closed.

Role names are plain strings; swarmnet does not interpret them.  The chain prototype uses
"coordinator", "backup" (backup coordinator) and "client".

Honest limits: the list is signed with the CA key through `openssl dgst` (the key's X.509
keyUsage says certificates and CRLs only; nothing enforces that for a raw signature).  The list
has no expiry of its own: a member that cannot reach the founder keeps the last version it saw,
so taking a role AWAY is only as fast as the list spreads.  Revoking the device is the fast path.
"""
import base64
import json
import os
import threading
import time

from . import pki, store
from .errors import SwarmnetError

FILE = "roles.json"


def path(net):
    return os.path.join(net.dir, FILE)


def _verify(net, payload, sig):
    """True only if sig is the CA key's signature over payload."""
    with open(net.ca_pem, "rb") as f:
        pub, _ = pki.openssl(["x509", "-pubkey", "-noout"], input=f.read())

    def run(pubfile):
        def run2(sigfile):
            out, err = pki.openssl(["dgst", "-sha256", "-verify", pubfile, "-signature", sigfile],
                                   input=payload, check=False)
            text = out.decode(errors="replace") + err
            return "Verified OK" in text and "Failure" not in text
        return pki._with_temp(sig, run2)
    return pki._with_temp(pub, run)


def parse(net, blob):
    """Verify a role list (as text) against the network CA.  Returns (version, {device: [roles]})."""
    try:
        d = json.loads(blob)
        payload, sig = d["payload"].encode(), base64.b64decode(d["sig"], validate=True)
        doc = json.loads(payload)
        version, roles = int(doc["version"]), doc["roles"]
        if doc["network"] != net.name or not isinstance(roles, dict):
            raise ValueError
        roles = {str(k): sorted({str(r) for r in v}) for k, v in roles.items()}
    except SwarmnetError:
        raise
    except Exception:
        raise SwarmnetError("role list is malformed or is for another network")
    if not _verify(net, payload, sig):
        raise SwarmnetError("role list is not signed by this network's CA")
    return version, roles


def read(net):
    """The verified role list on disk: (version, {device: [roles]}); (0, {}) if there is none."""
    net = store.open_network(net)
    try:
        with open(path(net)) as f:
            blob = f.read()
    except FileNotFoundError:
        return 0, {}
    return parse(net, blob)


def blob(net):
    """The signed list as text, for handing to another device; None if there is none."""
    try:
        with open(path(store.open_network(net))) as f:
            return f.read()
    except FileNotFoundError:
        return None


def install(net, blob_text):
    """Install a role list received from anywhere.  It must be signed by the network CA and must
    not be older than the one held.  Returns True if it replaced the current list."""
    net = store.open_network(net)
    version, _ = parse(net, blob_text)
    try:
        have, _ = read(net)
    except SwarmnetError:
        have = -1
    if version < have:
        raise SwarmnetError("received role list is older than the current one")
    if version == have:
        return False
    store.write_public(path(net), blob_text)
    return True


def publish(founder, roles):
    """Founder only: sign and store a new version of the list.  Returns the signed text."""
    net = founder.net
    try:
        have, _ = read(net)
    except SwarmnetError:
        have = 0
    doc = {"network": net.name, "version": have + 1, "issued": int(time.time()),
           "roles": {k: sorted(set(v)) for k, v in sorted(roles.items()) if v}}
    payload = json.dumps(doc, separators=(",", ":"), sort_keys=True)
    sig, _ = pki.openssl(["dgst", "-sha256", "-sign", "ca.key"], input=payload.encode(), cwd=founder.cadir)
    text = json.dumps({"payload": payload, "sig": base64.b64encode(sig).decode()})
    if not _verify(net, payload.encode(), sig):
        raise SwarmnetError("could not sign the role list")
    store.write_public(path(net), text)
    return text


class RoleView:
    """Cached, verified view of the list on disk; re-read when the file changes.  A list that
    fails verification counts as empty (fail closed)."""

    def __init__(self, net):
        self.net = store.open_network(net)
        self.lock = threading.Lock()
        self.stamp = ()
        self.version, self.roles = 0, {}

    def _refresh(self):
        try:
            st = os.stat(path(self.net))
            stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            stamp = None
        with self.lock:
            if stamp != self.stamp:
                try:
                    self.version, self.roles = read(self.net) if stamp else (0, {})
                except SwarmnetError:
                    self.version, self.roles = 0, {}
                self.stamp = stamp

    def of(self, device):
        self._refresh()
        return set(self.roles.get(device, ()))

    def has(self, device, *roles):
        """True if the device holds at least one of the named roles."""
        have = self.of(device)
        return any(r in have for r in roles)
