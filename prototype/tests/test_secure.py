#!/usr/bin/env python3
"""Secure mode: workers and coordinator talk over swarmnet mutual TLS (../join).

    python3 tests/test_secure.py            # about 1.5 minutes
    python3 tests/test_secure.py -k revoked

Each test builds on a throw-away network on localhost: a founder (CA) and devices enrolled
through the real invite protocol, one identity per worker process and one for the coordinator.
Exit status is non-zero if any test fails.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

import numpy as np                                            # noqa: E402
from swarmchain import wire                                   # noqa: E402
from swarmchain.harness import Fleet, set_net                 # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg           # noqa: E402
from swarmchain.engine import reference_generate              # noqa: E402
from swarmchain.secure import TestNet, Sec                    # noqa: E402
import test_invariant as inv                                  # noqa: E402

L = [(0, 4), (4, 8), (8, 12)]
ARGS = ["--grace-ms", "250"]


def layout(co):
    return {(i, r): a for i, r, a in co.layout()}


def wstats(sec, addr, sid=None):
    s = sec.connect(addr)
    try:
        s.settimeout(5)
        wire.send_msg(s, {"t": "stats", "sid": sid})
        return wire.recv_msg(s)[0]["stats"]
    finally:
        s.close()


def wait(pred, co=None, timeout=8.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        co.idle(0.05) if co else time.sleep(0.05)
    return pred()


def test_unenrolled_cannot_attach(tn):
    """(a) a worker with no certificate (plain TCP), (b) a worker enrolled in ANOTHER network,
    (c) a process with no certificate dialling a secure worker: none gets anywhere."""
    sec = tn.identity("coord")
    good = Fleet(worker_args=ARGS, testnet=tn)
    plain = Fleet(worker_args=ARGS)
    other_net = TestNet(name="othernet")
    other = Fleet(worker_args=ARGS, testnet=other_net)
    try:
        ws = good.spawn_many(L)
        pw = plain.spawn((4, 8))
        ow = other.spawn((4, 8))
        for bad, what in ((pw, "plain"), (ow, "other CA")):
            try:
                Coordinator([ws[0].addr, bad.addr, ws[2].addr], [], [], Cfg(hello_s=2, trust_first=True), sec=sec)
                raise AssertionError("a %s worker was accepted in the chain" % what)
            except AssertionError:
                raise
            except Exception as e:
                assert "Rejected" in type(e).__name__ or "certificate" in str(e).lower() or "wrong version" in str(e).lower() \
                    or "ssl" in str(e).lower() or "accepting" in str(e).lower(), repr(e)
        # as late joiners (standby / replacement): refused, never in the layout, and the answer is right
        co = Coordinator([w.pin for w in ws], [], [], Cfg(shadow=True, direct=True, rejoin_s=0.2), sec=sec)
        co.start([1, 2, 3])
        co.add_worker(pw.addr + ("no-such-device",))
        co.add_worker(ow.pin)
        got = co.generate(20)
        assert wait(lambda: co.stats["rejected"] >= 2, co), co.stats
        assert got == reference_generate([1, 2, 3], 20)
        assert not any(a in (pw.addr, ow.addr) for a in layout(co).values())
        assert not any(r.addr in (pw.addr, ow.addr) for r in co.by_conn.values())
        co.close()
        # (c) no certificate -> the worker never answers; wrong CA -> handshake refused
        before = wstats(sec, ws[1].addr)["rejected"]
        s = wire.connect(ws[1].addr)
        s.settimeout(3)
        try:
            wire.send_msg(s, {"t": "hello"})
            wire.recv_msg(s)
            raise AssertionError("a secure worker answered a plain-TCP hello")
        except (OSError, EOFError, ValueError):
            pass
        finally:
            s.close()
        try:
            Sec(ow.home, "othernet").connect(ws[1].addr)
            raise AssertionError("a secure worker accepted a certificate from another CA")
        except AssertionError:
            raise
        except Exception:
            pass
        assert wait(lambda: wstats(sec, ws[1].addr)["rejected"] >= before + 2)
        # an un-enrolled coordinator cannot use secure workers either
        try:
            Coordinator([w.addr for w in ws], [], [], Cfg(hello_s=1.5))
            raise AssertionError("a coordinator without a certificate built a chain of secure workers")
        except AssertionError:
            raise
        except Exception:
            pass
    finally:
        good.close(), plain.close(), other.close(), other_net.close()


def test_revoked_worker_dropped_and_kept_out(tn):
    """Revoke the device of a serving primary mid-answer.  Once the new revocation list has
    reached the devices, the coordinator drops the worker although its connection was open, the
    answer continues correctly on the standby, the other workers close its connections, and it
    cannot attach again."""
    sec = tn.identity("coord")
    fl = Fleet(worker_args=ARGS, testnet=tn)
    try:
        ws = fl.spawn_many(L + L)
        co = Coordinator([w.pin for w in ws[:3]], [w.pin for w in ws[3:]], [],
                         Cfg(shadow=True, hedge=True, direct=True, rejoin_s=0.2, crl_check_s=0.2), sec=sec)
        prompt = [5, 6, 7]
        co.start(prompt)
        want = reference_generate(prompt, 45)
        got = co.generate(15)
        co.settle(5)
        victim = fl.by_addr(layout(co)[(1, "primary")])
        tn.revoke(victim.device)
        got += co.generate(5)                      # nobody has the new list yet: still served (the window)
        assert layout(co)[(1, "primary")] == victim.addr, "dropped before the list was distributed?"
        tn.sync_all()                              # every device fetches the list (their own timers in real use)
        assert wait(lambda: co.stats["revoked"] == 1, co), co.stats
        got += co.generate(15)
        assert victim.addr not in layout(co).values()
        assert victim.alive(), "the revoked worker process is still running; it was shut out, not killed"
        co.add_worker(victim.pin)                  # it tries to come back
        assert wait(lambda: co.stats["rejected"] >= 1, co), co.stats
        got += co.generate(10)
        assert got == want, "MISMATCH"
        assert victim.addr not in layout(co).values()
        assert not any(r.addr == victim.addr for r in co.by_conn.values())
        # the other workers refuse it too: its data connections were closed and a new one fails
        try:
            Sec(victim.home, tn.name).connect(ws[0].addr)
            raise AssertionError("a worker accepted a connection from the revoked device")
        except AssertionError:
            raise
        except Exception:
            pass
        co.close()
    finally:
        fl.close()


def test_identity_binding(tn):
    """An enrolled device cannot pass for another one.
    (a) the device pinned to an address must be the one that answers there;
    (b) after a worker dies, another enrolled device that takes over its port is refused;
    (c) an enrolled device that is not part of the conversation cannot push data into it,
    (d) nor take control of it, (e) nor read its hidden states."""
    sec = tn.identity("coord")
    fl = Fleet(worker_args=ARGS, testnet=tn)
    procs = []
    try:
        ws = fl.spawn_many(L + [(4, 8)])
        w0, w1, w2, m = ws
        # (a) coordinator expects w1's device at an address where m (also enrolled, same layers) listens
        try:
            Coordinator([w0.pin, m.addr + (w1.device,), w2.pin], [], [], Cfg(), sec=sec)
            raise AssertionError("device %s was accepted where %s was expected" % (m.device, w1.device))
        except AssertionError:
            raise
        except Exception as e:
            assert "expected" in str(e), repr(e)
        co = Coordinator([w0.addr + (w0.device,), w1.addr + (w1.device,), w2.addr + (w2.device,)], [], [],
                         Cfg(direct=True, detect_ms=300, rejoin_s=0.2, hang_s=30), sec=sec)
        prompt = [8, 1, 8]
        co.start(prompt)
        want = reference_generate(prompt, 30)
        got = co.generate(10)
        mallory = Sec(m.home, tn.name)             # an enrolled device, not in this conversation
        # (c) push forged data for the next position straight into slice 1
        pos = len(co.tokens) - 1
        before = wstats(sec, w1.addr, co.sid)
        s = mallory.connect(w1.addr)
        meta, payload = wire.pack(np.ones((1, co.hidden)))
        wire.send_msg(s, dict({"t": "fwd", "sid": co.sid, "epoch": co.epoch + 5, "tag": 1, "pos": pos + 1, "T": 1,
                               "iids": [co._iid + 1], "kind": "hidden", "direct": True, "want": "push",
                               "route": []}, **meta), payload)
        # (d) try to take the session over: wipe it with a sync under a higher epoch
        wire.send_msg(s, {"t": "sync", "sid": co.sid, "epoch": co.epoch + 5, "tag": 1, "iids": []})
        s.settimeout(5)
        r, _ = wire.recv_msg(s)
        assert r["t"] == "nack" and "coordinator" in r.get("why", ""), r
        # (e) ask for its output buffer
        wire.send_msg(s, {"t": "getout", "sid": co.sid, "a": 0, "b": 1, "iids": co.iids[:1]})
        r, _ = wire.recv_msg(s)
        assert r["t"] == "nack", r
        s.close()
        after = wstats(sec, w1.addr, co.sid)
        assert after["unauth"] >= before["unauth"] + 3, (before, after)
        assert after["len"] == before["len"], "the forged push or sync changed the session"
        got += co.generate(10)
        assert got == want[:20], "MISMATCH after forged messages"
        # (b) w1 dies; an enrolled impostor starts on the same port
        port = w1.addr[1]
        fl.kill(w1)
        w1.proc.wait(timeout=5)
        p = subprocess.Popen([sys.executable, "-m", "swarmchain", "worker", "--port", str(port), "--host", "127.0.0.1",
                              "--layers", "4:8", "--net-home", m.home, "--network", tn.name],
                             env=fl.env, stdout=subprocess.PIPE, cwd=HERE)
        procs.append(p)
        assert p.stdout.readline().split()[0] == b"READY"
        assert wait(lambda: co.stats["rejected"] >= 1, co), co.stats
        assert (1, "primary") not in layout(co), "the impostor on the dead worker's port was attached"
        real = fl.spawn((4, 8))                    # a genuine replacement (new device, new address) is fine
        co.add_worker(real.pin)
        got += co.generate(10)
        assert got == want, "MISMATCH"
        assert layout(co)[(1, "primary")] == real.addr
        co.close()
    finally:
        for p in procs:
            p.kill()
        fl.close()


def test_coordinator_allow_list(tn):
    """--coordinator-id: a worker that names its coordinator refuses any other member as one."""
    sec = tn.identity("coord")
    other = tn.identity("other", roles=("coordinator",))     # may coordinate in general, but is not the one named
    fl = Fleet(worker_args=ARGS + ["--coordinator-id", sec.device_id], testnet=tn)
    try:
        ws = fl.spawn_many(L)
        try:
            Coordinator([w.pin for w in ws], [], [], Cfg(hello_s=1.5), sec=other)
            raise AssertionError("a member that is not the named coordinator built a chain")
        except AssertionError:
            raise
        except Exception:
            pass
        co = Coordinator([w.pin for w in ws], [], [], Cfg(), sec=sec)
        co.start([4])
        assert co.generate(8) == reference_generate([4], 8)
        co.close()
    finally:
        fl.close()


def test_invariant_secure_under_faults(tn):
    """The randomized invariant runs (kill -9, freeze, SIGTERM, edits, slow links) over mutual TLS,
    relayed and direct."""
    farm = inv.Farm(testnet=tn)
    combos = [(1, 1, 0, 1, "neighbour"), (0, 0, 1, 1, "neighbour"), (1, 0, 1, 0, "coord"), (0, 1, 0, 1, "coord")]
    bad, n = [], 0
    try:
        for direct in (False, True):
            for combo in combos:
                for seed in (0, 1):
                    ok, info = inv.one_run(farm, combo, seed, direct=direct)
                    n += 1
                    if not ok:
                        bad.append("%s seed %d: %s" % (inv.name(combo, direct), seed, info["why"][:300]))
    finally:
        farm.fleet.close()
    assert not bad, "; ".join(bad)
    return "%d runs" % n


def _refused(fn):
    try:
        fn()
    except Exception as e:      # noqa
        return e
    return None


def test_roles_worker_only_device_cannot_coordinate(tn):
    """The founder's signed role list decides who may coordinate.  An enrolled device without
    the coordinator role cannot build a chain, cannot send a worker any control or harness
    message, and gains the right only when the founder signs it in."""
    sec = tn.identity("coord")
    pleb = tn.identity("laptop")                      # enrolled, no roles: a worker-only device
    fl = Fleet(worker_args=ARGS, testnet=tn)
    try:
        ws = fl.spawn_many(L)
        assert not pleb.has_role(pleb.device_id, "coordinator") and sec.has_role(sec.device_id, "coordinator")
        e = _refused(lambda: Coordinator([w.pin for w in ws], [], [], Cfg(hello_s=1.5), sec=pleb))
        assert e is not None, "a device without the coordinator role built a chain"
        before = wstats(sec, ws[0].addr)["unauth"]
        for m in ({"t": "hello"}, {"t": "net", "delay_ms": 500}, {"t": "load", "layers": [0, 4]}, {"t": "stats"},
                  {"t": "bye_ack"}):
            s = pleb.connect(ws[0].addr)
            s.settimeout(3)
            try:
                wire.send_msg(s, m)
                got = _refused(lambda: wire.recv_msg(s))
                assert got is not None, "worker answered %r from a worker-only device" % m["t"]
            finally:
                s.close()
        s = pleb.connect(ws[0].addr)                  # a session message: refused by name
        s.settimeout(3)
        wire.send_msg(s, {"t": "sync", "sid": "x", "epoch": 1, "tag": 0, "iids": []})
        r, _ = wire.recv_msg(s)
        s.close()
        assert r["t"] == "nack" and "coordinator" in r.get("why", ""), r
        after = wstats(sec, ws[0].addr)
        assert after["unauth"] >= before + 6, (before, after)
        assert after["sessions"] == 0, "the refused sync left a session behind"
        # the real coordinator is unaffected (the artificial delay above was not applied)
        co = Coordinator([w.pin for w in ws], [], [], Cfg(), sec=sec)
        co.start([4, 2])
        t = time.time()
        assert co.generate(8) == reference_generate([4, 2], 8)
        assert time.time() - t < 2.0
        co.close()
        # a member cannot promote itself: a list it writes is not signed by the CA
        import json as _json
        from swarmnet import roles
        forged = _json.dumps({"payload": _json.dumps({"network": tn.name, "version": 99, "issued": 0,
                                                      "roles": {pleb.device_id: ["coordinator"]}}), "sig": "AAAA"})
        s = pleb.connect(ws[0].addr)
        wire.send_msg(s, {"t": "lists", "crl": None, "roles": forged})
        s.close()
        time.sleep(0.3)
        assert _refused(lambda: Coordinator([w.pin for w in ws], [], [], Cfg(hello_s=1.5), sec=pleb)) is not None
        assert roles.read(Sec(ws[0].home, tn.name).net)[0] < 99
        # the founder signs it in: now it may
        tn.grant(pleb.device_id, "coordinator")
        co = Coordinator([w.pin for w in ws], [], [], Cfg(), sec=pleb)
        co.start([4, 2])
        assert co.generate(8) == reference_generate([4, 2], 8)
        co.close()
    finally:
        fl.close()


def test_workers_are_pinned_by_default(tn):
    """No trust-on-first-answer: in secure mode a coordinator refuses an address that comes
    without the device id expected there, at start and for late joiners."""
    sec = tn.identity("coord")
    fl = Fleet(worker_args=ARGS, testnet=tn)
    try:
        ws = fl.spawn_many(L + [(4, 8)])
        e = _refused(lambda: Coordinator([w.addr for w in ws[:3]], [], [], Cfg(), sec=sec))
        assert e is not None and "device id" in str(e), repr(e)
        co = Coordinator([w.pin for w in ws[:3]], [], [], Cfg(shadow=True, rejoin_s=0.2), sec=sec)
        co.start([6])
        co.add_worker(ws[3].addr)                      # no device id: not even dialled
        got = co.generate(10)
        assert co.stats["rejected"] == 1 and (1, "standby") not in layout(co), (co.stats, layout(co))
        co.add_worker(ws[3].pin)
        got += co.generate(10)
        assert wait(lambda: layout(co).get((1, "standby")) == ws[3].addr, co), layout(co)
        assert got == reference_generate([6], 20)
        co.close()
        co = Coordinator([w.addr for w in ws[:3]], [], [], Cfg(trust_first=True), sec=sec)   # the old behaviour, on request
        co.start([6])
        assert co.generate(5) == reference_generate([6], 5)
        co.close()
    finally:
        fl.close()


def test_revocation_spreads_without_manual_distribution(tn):
    """Nobody runs `sync` by hand.  The coordinator fetches the lists on its timer (1 s here,
    60 s by default) and pushes a changed list to every worker it is connected to.  The workers'
    own timers are set far away, so what reaches them is the push."""
    sec = tn.identity("coord")
    sec.start_maintain(1.0)
    fl = Fleet(worker_args=ARGS + ["--crl-sync-s", "3600"], testnet=tn)
    try:
        ws = fl.spawn_many(L + L)
        co = Coordinator([w.pin for w in ws[:3]], [w.pin for w in ws[3:]], [],
                         Cfg(shadow=True, hedge=True, direct=True, rejoin_s=0.2, crl_check_s=0.2), sec=sec)
        prompt = [5, 6, 7]
        co.start(prompt)
        got = co.generate(15)
        co.settle(5)
        victim = fl.by_addr(layout(co)[(1, "primary")])
        t0 = time.time()
        tn.revoke(victim.device)                       # on the founder only
        while co.stats["revoked"] == 0 and time.time() - t0 < 10:
            got += co.generate(2)
        took = time.time() - t0
        assert co.stats["revoked"] == 1, "the revoked worker was still served after %.1f s" % took
        assert took < 1.0 + 0.2 + 2.0, "took %.1f s with a 1 s fetch interval" % took
        got += co.generate(10)
        assert got == reference_generate(prompt, len(got)), "MISMATCH"
        assert victim.addr not in layout(co).values()
        other = ws[0]
        assert wait(lambda: wstats(sec, other.addr)["lists_in"] >= 1, co, 5), "the list was not pushed to the workers"
        e = _refused(lambda: Sec(victim.home, tn.name).connect(other.addr))
        assert e is not None, "another worker still accepts the revoked device"
        co.close()
        return "dropped %.1f s after the founder revoked it (fetch every 1 s); list pushed to workers" % took
    finally:
        fl.close()


def test_certificates_renew_before_they_expire(tn_unused):
    """Certificates that live 16 s.  Every process renews its own at half-life over mutual TLS
    (new key each time) and the chain keeps answering correctly well past the first expiry.
    Connections opened under a certificate are closed when it expires and re-made with the new
    one.  A device revoked at the start cannot renew: it is left with an expired certificate."""
    from swarmnet import enroll
    life = 16.0
    tn = TestNet(cert_lifetime_s=life)
    fl = Fleet(worker_args=ARGS + ["--crl-sync-s", "2"], testnet=tn)
    try:
        sec = tn.identity("coord")
        sec.start_maintain(2.0)
        t_first = time.time()
        ws = fl.spawn_many(L + L + [(4, 8)])
        outcast = ws[6]
        serial0 = {w.device: enroll.cert_expiry(tn.name, w.home) for w in ws}
        co = Coordinator([w.pin for w in ws[:3]], [w.pin for w in ws[3:6]], [],
                         Cfg(shadow=True, hedge=True, rejoin_s=0.3, crl_check_s=0.3, hang_s=30), sec=sec)
        tn.revoke(outcast.device)
        prompt = [3, 3, 1]
        co.start(prompt)
        got = []
        while time.time() < t_first + life * 1.9:       # well past the first certificates' expiry, and the second's half-life
            got += co.generate(8)
            co.idle(0.4)
        assert got == reference_generate(prompt, len(got)), "MISMATCH"
        now = time.time()
        for w in ws[:6]:
            exp = enroll.cert_expiry(tn.name, w.home)
            assert exp > serial0[w.device] and exp > now, "%s did not renew in time" % w.device
        assert any(what == "renewed" for _, what in sec.maintain_log), sec.maintain_log
        assert enroll.cert_expiry(tn.name, outcast.home) < now, "a revoked device renewed its certificate"
        assert len(layout(co)) == 6, "chain is not whole after the expiries: %s" % layout(co)
        # cut by whichever end notices first: the coordinator ("expired") or the worker (seen here as eof)
        assert co.stats["expired"] + co.stats["eofs"] >= 3, "no connection was cut at expiry: %s" % co.stats
        e = _refused(lambda: Sec(outcast.home, tn.name).connect(ws[0].addr))
        assert e is not None
        n = co.stats["expired"] + co.stats["eofs"]
        co.close()
        return "%d tokens over %.0f s with %.0f s certificates; %d connections cut at expiry and re-made" % (
            len(got), now - t_first, life, n)
    finally:
        fl.close()
        tn.close()


TESTS = [test_unenrolled_cannot_attach, test_revoked_worker_dropped_and_kept_out, test_identity_binding,
         test_coordinator_allow_list, test_roles_worker_only_device_cannot_coordinate,
         test_workers_are_pinned_by_default, test_revocation_spreads_without_manual_distribution,
         test_certificates_renew_before_they_expire, test_invariant_secure_under_faults]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="")
    a = ap.parse_args()
    passed = failed = 0
    for fn in TESTS:
        if a.k not in fn.__name__:
            continue
        tn = TestNet()
        t = time.time()
        try:
            note = fn(tn) or ""
            passed += 1
            print("PASS  %s  (%.1fs) %s" % (fn.__name__, time.time() - t, note), flush=True)
        except Exception:
            failed += 1
            print("FAIL  %s  (%.1fs)\n%s" % (fn.__name__, time.time() - t, traceback.format_exc()), flush=True)
        finally:
            tn.close()
    print("%d passed, %d failed" % (passed, failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
