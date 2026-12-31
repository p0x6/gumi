#!/usr/bin/env python3
"""Command line for the attestation layer.

    python3 attest/cli.py test        # run the test suite (same as scripts/dev attest-test)
    python3 attest/cli.py selftest    # end-to-end demo of the dev/fixture path on THIS machine
    python3 attest/cli.py status       # the attestation of each Mac, from the running node

`test` and `selftest` need only the standard library and `openssl`; no MLX, no model, no network.
`status` reads the running node's local control API (loopback) if the node build exposes the
attestation fields described in attest/CONTROL_API_ADDED.md; otherwise it says so.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from attest import attestor as A         # noqa: E402
from attest import admission as AD       # noqa: E402
from attest import policy as P           # noqa: E402
from attest import membership as M       # noqa: E402


def _line(c="-"):
    print(c * 68)


def selftest():
    """Build a fake Apple world, run every path end to end, and print what the layer reports.

    This uses fixtures (fake App Attest / MDA roots); it proves the protocol and policy logic on
    any machine.  It does NOT contact Apple and does NOT prove anything about THIS machine's
    hardware.  On a real Mac, the Swift helper (macos/attest-helper) supplies the evidence."""
    from attest import fixtures as F
    print("Attestation self-test (fixtures; no Apple contact, no model).")
    _line()
    W = F.World()
    spki, nonce = F.tls_spki(), AD.new_nonce()

    print("1. Managed fleet policy: every node must pass Managed Device Attestation.")
    pol = P.NetworkPolicy("managed", policies={
        "managed": A.Policy(roots=W.mda_roots(), expected_mdm="acme-corp-mdm")})
    h = W.make_managed_mac(device_id="mac-studio", enrolled_cn="C02XYZ-mac-studio")
    ev = AD.respond(A.ManagedDeviceAttestor(helper=h), nonce, spki)
    r = AD.Admission(pol).admit("mac-studio", ev, nonce, spki)
    print("   admitted=%s  level=%s  device=%s" % (r.ok, r.level, r.device_id))
    print("   verified claims :", ", ".join(sorted(r.established)))
    print("   NOT established  :", ", ".join(sorted(r.unestablished)))

    print("\n2. The same evidence RELAYED over a different TLS connection:")
    r2 = AD.Admission(pol).admit("mac-studio", ev, nonce, F.tls_spki())
    print("   admitted=%s  (%s)" % (r2.ok, r2.reasons[0] if r2.reasons else ""))

    print("\n3. An unmanaged, App-Attested Mac offered to the managed network:")
    ha = W.make_app_attest_mac()
    eva = AD.respond(A.AppAttestAttestor(helper=ha), nonce, spki)
    r3 = AD.Admission(pol).admit("macbook", eva, nonce, spki)
    print("   admitted=%s  (%s)" % (r3.ok, r3.reasons[-1] if r3.reasons else ""))

    print("\n4. Membership, routing filter and the 'who could see this' summary:")
    mem = M.Membership(pol)
    mem.record("mac-studio", r, name="mac-studio")
    # add an app-attested node under a mixed policy so routing has something to exclude
    mixed = P.NetworkPolicy("mixed", default_level=A.LEVEL_APP, policies={
        "app-attest": A.Policy(roots=W.app_roots(), expected_app_id="TEAMID.io.gumi.worker"),
        "managed": A.Policy(roots=W.mda_roots(), expected_mdm="acme-corp-mdm")})
    ra = AD.Admission(mixed).admit("macbook", eva, nonce, spki)
    mem.record("macbook", ra, name="macbook")
    for s in mem.status():
        print("   %-12s level=%-12s posture=%s" % (s["name"], s["attestation_level"], s["admin_posture"]))
    dec = mem.can_route(A.LEVEL_MANAGED, slices_needed=1)
    print("   route at level>=managed: %s (%s)" % (dec["decision"], dec["reason"]))
    who = mem.who_saw(["mac-studio", "macbook"])
    print("   who could see a conversation across both:")
    for hdl in who["handlers"]:
        print("     - %s: %s" % (hdl["name"], hdl["attestation_level"]))
    print("   weakest handler level:", who["weakest_level"])
    _line()
    print("HONEST READING: a pass means the listed claims held (genuine Apple hardware, the")
    print("official unmodified app, the OS configured as required). It does NOT mean the data")
    print("is hidden from the machine: every handler above received the hidden states in the")
    print("clear, and with public weights those invert back to the prompt. Attestation is about")
    print("WHO runs the code, not about hiding data from code. See attest/THREAT_MODEL_ADDED.md.")

    # On a real Mac, also try the real helper (UNTESTED here).
    if sys.platform == "darwin":
        _try_real_helper()
    return 0


def _try_real_helper():
    helper = os.path.join(os.path.dirname(__file__), "macos", "attest-helper", ".build",
                          "release", "attest-helper")
    print("\n(macOS detected. Real helper at %s)" % helper)
    if not os.path.exists(helper):
        print("Build it first: attest/macos/attest-helper/build.sh  (UNTESTED ON A MAC).")
        return
    import subprocess
    try:
        out = subprocess.run([helper, "capabilities"], capture_output=True, timeout=10)
        print("helper capabilities:", out.stdout.decode(errors="replace").strip() or out.stderr.decode(errors="replace").strip())
    except Exception as e:
        print("helper did not run:", e)


def status():
    """Show each member's attestation from the running node's control API, if it exposes it."""
    home = os.environ.get("GUMI_HOME") or os.path.expanduser("~/.gumi")
    ctl = os.path.join(home, "control.json")
    if not os.path.exists(ctl):
        print("No running node found (%s is missing). Start one with gumi up." % ctl)
        print("To exercise the attestation logic without a node, run: scripts/dev attest-selftest")
        return 1
    try:
        with open(ctl) as f:
            info = json.load(f)
        data = _get_status(info["port"], info["token"])
    except Exception as e:
        print("Could not read the node status: %s" % e)
        return 1
    nodes = data.get("nodes") or []
    has_attest = any("attestation" in (n or {}) for n in nodes) or "attestation" in data
    if not has_attest:
        print("The running node does not expose attestation fields yet.")
        print("They are described in attest/CONTROL_API_ADDED.md for the node build to merge.")
        print("The attestation logic itself is exercised by: scripts/dev attest-selftest")
        return 0
    netpol = (data.get("attestation") or {}).get("policy")
    if netpol:
        print("Network attestation policy: %s" % netpol.get("mode"))
    print("%-16s %-12s %-14s %s" % ("MAC", "LEVEL", "ADMITTED", "CLAIMS"))
    for n in nodes:
        a = (n or {}).get("attestation") or {}
        print("%-16s %-12s %-14s %s" % (n.get("name", "?"), a.get("level", "none"),
                                        a.get("admitted", False), ",".join(a.get("claims", []))))
    return 0


def _get_status(port, token):
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=5)
    conn.request("GET", "/api/status", headers={"X-Gumi-Token": token, "Host": "127.0.0.1:%d" % int(port)})
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    if resp.status != 200:
        raise RuntimeError("control API returned %d" % resp.status)
    return json.loads(body)


def test():
    import runpy
    path = os.path.join(os.path.dirname(__file__), "tests", "run_tests.py")
    runpy.run_path(path, run_name="__main__")


def main(argv):
    cmd = argv[0] if argv else "selftest"
    if cmd in ("selftest", "self-test"):
        return selftest()
    if cmd == "status":
        return status()
    if cmd == "test":
        return test()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
