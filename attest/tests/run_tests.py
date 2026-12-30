#!/usr/bin/env python3
"""Tests for the attestation / admission / membership layer.

Run from the swarm folder:

    python3 attest/tests/run_tests.py

Needs only the standard library and the `openssl` command line tool.  No MLX, no model, no
network.  Everything Apple-specific is replaced by fixtures (attest/fixtures.py): fake App
Attest / Managed Device Attestation roots and a fixture evidence helper.  The VERIFICATION logic
exercised here is the same logic that would run against real evidence.
"""
import os
import sys
import time

sys.dont_write_bytecode = True           # leave no __pycache__ behind
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from attest import attestor as A         # noqa: E402
from attest import admission as AD       # noqa: E402
from attest import policy as P           # noqa: E402
from attest import membership as M       # noqa: E402
from attest import fixtures as F         # noqa: E402

_passed = 0
_failed = 0


def check(cond, msg):
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print("  FAIL:", msg)


def section(name):
    print(name)


# Build the fake world and a few fixture Macs once (openssl calls are not free).
W = F.World()
MANAGED_POL = P.NetworkPolicy("managed", policies={
    "managed": A.Policy(roots=W.mda_roots(), expected_mdm="acme-corp-mdm")})
APP_POL = P.NetworkPolicy("app-attested", policies={
    "app-attest": A.Policy(roots=W.app_roots(), expected_app_id="TEAMID.io.swarm.worker")})


def evidence_for(attestor, nonce, spki):
    return AD.respond(attestor, nonce, spki)


# ==================================================================== dev attestor
def test_dev():
    section("dev attestor (insecure)")
    dev = A.DevAttestor()
    spki, nonce = F.tls_spki(), AD.new_nonce()
    ev = evidence_for(dev, nonce, spki)
    challenge = AD.composite(nonce, spki)
    # refused unless allow_dev
    r = dev.verify(ev, challenge, A.Policy(allow_dev=False))
    check(not r.ok, "dev evidence refused when allow_dev is False")
    check(A.CLAIM_CHANNEL_BOUND in r.established, "dev still proves channel binding")
    r2 = dev.verify(ev, challenge, A.Policy(allow_dev=True))
    check(r2.ok and r2.level == A.LEVEL_NONE, "dev accepted at level none when allow_dev")
    # channel binding: wrong tls key fails
    r3 = dev.verify(ev, AD.composite(nonce, F.tls_spki()), A.Policy(allow_dev=True))
    check(not r3.ok, "dev evidence bound to a different TLS key is refused")


# ==================================================================== managed path
def test_managed_valid():
    section("managed device attestation")
    h = W.make_managed_mac(device_id="mac-b", enrolled_cn="mac-b-udid")
    att = A.ManagedDeviceAttestor(helper=h)
    spki, nonce = F.tls_spki(), AD.new_nonce()
    ev = evidence_for(att, nonce, spki)
    r = AD.Admission(MANAGED_POL).admit("mac-b", ev, nonce, spki)
    check(r.ok and r.level == A.LEVEL_MANAGED, "valid managed evidence is admitted at level managed")
    check(r.device_id == "mac-b-udid", "enrolled identifier is read from the verified leaf")
    for c in (A.CLAIM_SIP, A.CLAIM_SECURE_BOOT_FULL, A.CLAIM_KEXT_POLICY, A.CLAIM_MDM_ENROLLED,
              A.CLAIM_GENUINE_APPLE, A.CLAIM_CHANNEL_BOUND):
        check(c in r.established, "managed establishes %s" % c)
    check(A.CANNOT_OWNER_LOCKED_OUT in r.unestablished, "managed does NOT claim the owner is locked out")
    check(A.CANNOT_HARDWARE in r.unestablished, "managed does NOT claim hardware isolation")
    # a long enrolled identifier pushes the claim extension past 127 bytes (long-form DER length)
    h2 = W.make_managed_mac(device_id="mac-long", enrolled_cn="C02ABCDEF1234567-serial-number-long")
    ev2 = evidence_for(A.ManagedDeviceAttestor(helper=h2), nonce, spki)
    r2 = AD.Admission(MANAGED_POL).admit("mac-long", ev2, nonce, spki)
    check(r2.ok and A.CLAIM_SIP in r2.established, "claims with a long-form DER length decode correctly")


def test_managed_refusals():
    section("managed refusals")
    spki, nonce = F.tls_spki(), AD.new_nonce()
    # wrong MDM identity
    h = W.make_managed_mac(device_id="mac-x", mdm="some-other-mdm")
    ev = evidence_for(A.ManagedDeviceAttestor(helper=h), nonce, spki)
    r = AD.Admission(MANAGED_POL).admit("mac-x", ev, nonce, spki)
    check(not r.ok, "device enrolled in the wrong MDM is refused")
    # SIP off
    h2 = W.make_managed_mac(device_id="mac-y", sip=False)
    ev2 = evidence_for(A.ManagedDeviceAttestor(helper=h2), nonce, spki)
    r2 = AD.Admission(MANAGED_POL).admit("mac-y", ev2, nonce, spki)
    check(not r2.ok, "device with SIP off is refused")
    # secure boot not full
    h3 = W.make_managed_mac(device_id="mac-z", secure_boot="reduced")
    ev3 = evidence_for(A.ManagedDeviceAttestor(helper=h3), nonce, spki)
    r3 = AD.Admission(MANAGED_POL).admit("mac-z", ev3, nonce, spki)
    check(not r3.ok, "device without full secure boot is refused")
    # untrusted root
    other = F.World()
    h4 = other.make_managed_mac(device_id="mac-w")
    ev4 = evidence_for(A.ManagedDeviceAttestor(helper=h4), nonce, spki)
    r4 = AD.Admission(MANAGED_POL).admit("mac-w", ev4, nonce, spki)
    check(not r4.ok, "device whose chain does not reach the trusted MDA root is refused")


def test_managed_expired():
    section("managed re-attestation on expiry")
    h = W.make_managed_mac(device_id="mac-old", attested_at=int(time.time()) - 10_000)
    ev = evidence_for(A.ManagedDeviceAttestor(helper=h), AD.new_nonce(), F.tls_spki())
    spki, nonce = F.tls_spki(), AD.new_nonce()
    ev = evidence_for(A.ManagedDeviceAttestor(helper=h), nonce, spki)
    r = AD.Admission(MANAGED_POL).admit("mac-old", ev, nonce, spki)
    check(not r.ok, "an attestation older than the policy max age is refused (re-attest)")


# ==================================================================== app attest path
def test_app_valid_and_refusals():
    section("app attest")
    spki, nonce = F.tls_spki(), AD.new_nonce()
    h = W.make_app_attest_mac()
    ev = evidence_for(A.AppAttestAttestor(helper=h), nonce, spki)
    r = AD.Admission(APP_POL).admit("mac-c", ev, nonce, spki)
    check(r.ok and r.level == A.LEVEL_APP, "valid app-attest evidence is admitted at level app-attested")
    for c in (A.CLAIM_APP_IDENTITY, A.CLAIM_APP_UNMODIFIED, A.CLAIM_GENUINE_APPLE, A.CLAIM_SIP):
        check(c in r.established, "app-attest establishes %s" % c)
    check(A.CANNOT_NO_DEBUGGER in r.unestablished, "app-attest does NOT claim no debugger")
    check(A.CANNOT_DAEMON in r.unestablished, "app-attest states it cannot attest a daemon")
    # wrong app id
    h2 = W.make_app_attest_mac(app_id="TEAMID.io.evil.app")
    ev2 = evidence_for(A.AppAttestAttestor(helper=h2), nonce, spki)
    r2 = AD.Admission(APP_POL).admit("mac-d", ev2, nonce, spki)
    check(not r2.ok, "evidence from a different app id is refused")
    # wrong root
    other = F.World()
    h3 = other.make_app_attest_mac()
    ev3 = evidence_for(A.AppAttestAttestor(helper=h3), nonce, spki)
    r3 = AD.Admission(APP_POL).admit("mac-e", ev3, nonce, spki)
    check(not r3.ok, "app evidence not chaining to the App Attest root is refused")


# ==================================================================== channel binding
def test_channel_binding():
    section("channel binding: replay and relay")
    spki, nonce = F.tls_spki(), AD.new_nonce()
    h = W.make_managed_mac(device_id="mac-b2", enrolled_cn="mac-b2")
    ev = evidence_for(A.ManagedDeviceAttestor(helper=h), nonce, spki)
    # relay: same evidence, different TLS connection key
    r = AD.Admission(MANAGED_POL).admit("mac-b2", ev, nonce, F.tls_spki())
    check(not r.ok, "evidence relayed over a connection with a different TLS key is refused")
    # replay: same TLS key, a different (fresh) nonce the attestation never signed
    r2 = AD.Admission(MANAGED_POL).admit("mac-b2", ev, AD.new_nonce(), spki)
    check(not r2.ok, "evidence replayed against a fresh nonce is refused")
    # control: correct binding still works
    r3 = AD.Admission(MANAGED_POL).admit("mac-b2", ev, nonce, spki)
    check(r3.ok, "correct nonce + TLS key is admitted")


# ==================================================================== downgrade resistance
def test_downgrade():
    section("downgrade resistance")
    spki, nonce = F.tls_spki(), AD.new_nonce()
    # app-attested node offered to a managed coordinator
    ha = W.make_app_attest_mac()
    eva = evidence_for(A.AppAttestAttestor(helper=ha), nonce, spki)
    r = AD.Admission(MANAGED_POL).admit("mac-c", eva, nonce, spki)
    check(not r.ok, "app-attest node is refused by a managed network (back end not trusted)")
    # dev node to a managed coordinator
    evd = evidence_for(A.DevAttestor(), nonce, spki)
    r2 = AD.Admission(MANAGED_POL).admit("mac-dev", evd, nonce, spki)
    check(not r2.ok, "dev node is refused by a managed network")
    # stripping the attestation step entirely
    r3 = AD.Admission(MANAGED_POL).admit("mac-none", {}, nonce, spki)
    check(not r3.ok, "a node that sends no evidence is refused by a managed network")
    r4 = AD.Admission(APP_POL).admit("mac-none", None, nonce, spki)
    check(not r4.ok, "a node that sends no evidence is refused by an app-attested network")
    # a managed node still satisfies an app-attested network (stronger >= weaker)
    hm = W.make_managed_mac(device_id="mac-strong", mdm="acme-corp-mdm")
    # app network must also trust the managed back end for this to be attempted
    app_plus = P.NetworkPolicy("mixed", default_level=A.LEVEL_APP, policies={
        "app-attest": A.Policy(roots=W.app_roots(), expected_app_id="TEAMID.io.swarm.worker"),
        "managed": A.Policy(roots=W.mda_roots(), expected_mdm="acme-corp-mdm")})
    evm = evidence_for(A.ManagedDeviceAttestor(helper=hm), nonce, spki)
    r5 = AD.Admission(app_plus).admit("mac-strong", evm, nonce, spki)
    check(r5.ok and r5.level == A.LEVEL_MANAGED, "a managed node satisfies an app-attested requirement")


# ==================================================================== policy modes
def test_open_and_mixed():
    section("open and mixed policies")
    spki, nonce = F.tls_spki(), AD.new_nonce()
    openp = P.NetworkPolicy("open")
    # open admits a node with no evidence, at level none
    r = AD.Admission(openp).admit("mac-free", {}, nonce, spki)
    check(r.ok and r.level == A.LEVEL_NONE, "open network admits a node with no attestation")
    # open records a real level when a trust anchor is configured
    openp2 = P.NetworkPolicy("open", policies={
        "managed": A.Policy(roots=W.mda_roots(), expected_mdm="acme-corp-mdm")})
    hm = W.make_managed_mac(device_id="mac-om")
    evm = evidence_for(A.ManagedDeviceAttestor(helper=hm), nonce, spki)
    r2 = AD.Admission(openp2).admit("mac-om", evm, nonce, spki)
    check(r2.ok and r2.level == A.LEVEL_MANAGED, "open network records the real level it could verify")
    # mixed: one node must be managed, another may be app-attested
    mixed = P.NetworkPolicy("mixed", default_level=A.LEVEL_APP,
                            per_node={"mac-secure": A.LEVEL_MANAGED},
                            policies={"app-attest": A.Policy(roots=W.app_roots(),
                                                             expected_app_id="TEAMID.io.swarm.worker"),
                                      "managed": A.Policy(roots=W.mda_roots(),
                                                          expected_mdm="acme-corp-mdm")})
    ha = W.make_app_attest_mac()
    eva = evidence_for(A.AppAttestAttestor(helper=ha), nonce, spki)
    # app node where only app is required: ok
    r3 = AD.Admission(mixed).admit("mac-ordinary", eva, nonce, spki)
    check(r3.ok, "mixed: app-attest satisfies a node whose required level is app-attested")
    # app node where managed is required: refused
    r4 = AD.Admission(mixed).admit("mac-secure", eva, nonce, spki)
    check(not r4.ok, "mixed: app-attest is refused where the node is required to be managed")


# ==================================================================== membership + routing
def _admit(netpol, device, helper, backend, spki=None, nonce=None):
    spki = spki or F.tls_spki()
    nonce = nonce or AD.new_nonce()
    att = A.attestor_for(backend, helper=helper)
    ev = AD.respond(att, nonce, spki)
    return AD.Admission(netpol).admit(device, ev, nonce, spki)


def test_membership_and_routing():
    section("membership, re-check, routing filter, who-saw")
    mem = M.Membership(MANAGED_POL, reattest_s=300)
    now = time.time()
    # two managed Macs admitted
    rb = _admit(MANAGED_POL, "mac-b", W.make_managed_mac("mac-b", "mac-b"), "managed")
    rc = _admit(MANAGED_POL, "mac-c", W.make_managed_mac("mac-c", "mac-c"), "managed")
    mem.record("mac-b", rb, name="mac-b", now=now)
    mem.record("mac-c", rc, name="mac-c", now=now)
    check(mem.level_of("mac-b") == A.LEVEL_MANAGED, "membership records the managed level")
    st = {s["device_id"]: s for s in mem.status(now)}
    check(st["mac-b"]["attestation_level"] == "managed", "status surfaces the real level")
    check("sip_enabled" in st["mac-b"]["claims_verified"], "status lists the verified claims")
    check("MDM-enrolled" in st["mac-b"]["admin_posture"], "status gives an honest admin posture")

    # a node that stops attesting (a failed re-attestation) is dropped from admission
    bad = AD.Admission(MANAGED_POL).admit("mac-c", {}, AD.new_nonce(), F.tls_spki())
    mem.record("mac-c", bad, name="mac-c", now=now)
    check(mem.level_of("mac-c") == A.LEVEL_NONE, "a node that stops attesting is no longer admitted")
    check("mac-c" not in mem.admitted_devices(), "dropped node is not in admitted set")

    # re-check is due on reconnect and on expiry
    due = mem.due_for_recheck(now=now, reconnected=["mac-b"])
    check("mac-b" in due, "a reconnected node is due for re-attestation")
    mem_exp = M.Membership(MANAGED_POL, reattest_s=1)
    r_old = _admit(MANAGED_POL, "mac-e", W.make_managed_mac("mac-e", "mac-e"), "managed")
    mem_exp.record("mac-e", r_old, now=now - 10)
    check("mac-e" in mem_exp.due_for_recheck(now=now), "a node past the re-attest interval is due")

    # routing filter + can_route
    mem2 = M.Membership(P.NetworkPolicy("mixed", default_level=A.LEVEL_NONE))
    rman = _admit(app_managed_policy(), "mac-m", W.make_managed_mac("mac-m", "mac-m"), "managed")
    rapp = _admit(app_managed_policy(), "mac-a", W.make_app_attest_mac(), "app-attest")
    mem2.record("mac-m", rman, name="mac-m")
    mem2.record("mac-a", rapp, name="mac-a")
    filt = mem2.route_filter(A.LEVEL_MANAGED)
    check(filt["eligible"] == ["mac-m"], "routing filter keeps only managed Macs at min_level managed")
    check(any(e["device_id"] == "mac-a" for e in filt["excluded"]), "app Mac is excluded with a reason")
    dec = mem2.can_route(A.LEVEL_MANAGED, slices_needed=2)
    check(dec["decision"] == "refuse" and not dec["ok"],
          "can_route refuses when too few Macs meet the level for the slices needed")
    dec2 = mem2.can_route(A.LEVEL_APP, slices_needed=2)
    check(dec2["ok"] and dec2["decision"] == "route", "can_route allows when enough Macs meet the level")

    # who-saw summary
    summary = mem2.who_saw(["mac-m", "mac-a"])
    levels = {h["device_id"]: h["attestation_level"] for h in summary["handlers"]}
    check(levels == {"mac-m": "managed", "mac-a": "app-attested"}, "who-saw lists each handler's level")
    check(summary["weakest_level"] == "app-attested", "who-saw reports the weakest handler's level")
    check("hidden states in the clear" in summary["note"],
          "who-saw states plainly that handlers saw the data in the clear")
    unknown = mem2.who_saw(["mac-unknown"])
    check(unknown["handlers"][0]["attestation_level"] == "none", "who-saw treats an untracked Mac as untrusted")


def app_managed_policy():
    return P.NetworkPolicy("mixed", default_level=A.LEVEL_NONE, policies={
        "app-attest": A.Policy(roots=W.app_roots(), expected_app_id="TEAMID.io.swarm.worker"),
        "managed": A.Policy(roots=W.mda_roots(), expected_mdm="acme-corp-mdm")})


# ==================================================================== run
def main():
    t0 = time.time()
    for fn in (test_dev, test_managed_valid, test_managed_refusals, test_managed_expired,
               test_app_valid_and_refusals, test_channel_binding, test_downgrade,
               test_open_and_mixed, test_membership_and_routing):
        fn()
    dt = time.time() - t0
    print("\n%d checks passed, %d failed  (%.1f s)" % (_passed, _failed, dt))
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
