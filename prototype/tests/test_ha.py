#!/usr/bin/env python3
"""Coordinator fail-over: a backup coordinator takes over mid-answer (gumichain/ha.py).

    python3 tests/test_ha.py              # about 2 minutes
    python3 tests/test_ha.py -k fenced -v

Every test runs real processes: 3 slice primaries + 3 standbys, a primary coordinator, a backup
coordinator, and the client in this process.  The client's stream must equal the single-process
reference, token for token, with no index repeated or skipped (the client raises if the
coordinator sends token i while it holds a different count).
"""
import argparse
import os
import random
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gumichain.harness import Fleet, spawn_coord              # noqa: E402
from gumichain.engine import reference_generate               # noqa: E402
from gumichain.ha import HAClient, FENCED                     # noqa: E402

L = [(0, 4), (4, 8), (8, 12)]
VERBOSE = False


class Cluster:
    def __init__(self, direct=True, warm=True, takeover_ms=400, testnet=None, extra=(), backup=True, hold=None):
        """hold=N: the primary coordinator waits with exactly N tokens released until run_with_fault has done its
        damage (GUMICHAIN_HOLD in gumichain/ha.py)."""
        self.tn = testnet
        self.fleet = Fleet(worker_args=["--grace-ms", "250"], testnet=testnet)
        self.ws = self.fleet.spawn_many(L + L)
        flags = ["--detect-ms", "300", "--ensure-ms", "100", "--hello-s", "1", "--rejoin-s", "0.2"]
        flags += ["--direct"] if direct else ["--log", "neighbour"]
        flags += ["--shadow", "--hedge", "--output-rule"] if warm else []
        flags += list(extra)
        err = None if VERBOSE else open(os.devnull, "w")
        ident = lambda n: dict(home=testnet.new_device(n)[0], network=testnet.name) if testnet else {}   # noqa: E731
        self.backup = spawn_coord(self.fleet, ["--backup-role", "--takeover-ms", str(takeover_ms)] + flags,
                                  stderr=err, **ident("backup")) if backup else None
        a = lambda ws: ",".join(("%s@" % w.device if w.device else "") + "127.0.0.1:%d" % w.port   # noqa: E731
                                for w in ws)
        pargs = ["--chain", a(self.ws[:3]), "--standby", a(self.ws[3:])] + flags
        if backup:
            pargs += ["--backup", "127.0.0.1:%d" % self.backup.port]
        self.hold = tempfile.mkdtemp(prefix="gumi-hold-") if hold is not None else None
        env = {"GUMICHAIN_HOLD": "%d:%s" % (hold, self.hold)} if self.hold else None
        self.primary = spawn_coord(self.fleet, pargs, stderr=err, env=env, **ident("primary"))
        sec = testnet.identity("client") if testnet else None
        self.client = HAClient([self.primary.addr] + ([self.backup.addr] if backup else []), sec=sec, silence_s=1.0,
                               give_up_s=30)

    def close(self):
        self.fleet.close()
        if self.hold:
            shutil.rmtree(self.hold, ignore_errors=True)


def run_with_fault(c, prompt, n, at, fault, more=0):
    """Generate n tokens with fault() called on the way.  Returns (tokens, longest gap after the fault in ms).

    A Cluster made with hold=at: the primary coordinator waits with exactly `at` tokens released until fault() has
    returned.  The fault is then in the middle of the answer for certain; tests that claim that must use this.

    Otherwise fault() is called from a timer a random few ms after the client has seen token `at`, so it lands
    anywhere in a token interval -- or, when the client is slow, after the whole answer was sent.  Only for a test
    that holds wherever the fault lands."""
    info = {}
    if c.hold:
        def watch():
            held, end = os.path.join(c.hold, "held"), time.time() + 60
            while not os.path.exists(held) and time.time() < end:
                time.sleep(0.002)
            try:
                if os.path.exists(held):
                    info["t"] = time.time()
                    fault()
            finally:
                open(os.path.join(c.hold, "go"), "w").close()
        th = threading.Thread(target=watch, daemon=True)
        th.start()
        try:
            out = c.client.generate(prompt, n)
        finally:
            th.join()
        assert "t" in info, "the primary coordinator never reached the hold at token %d" % at
        st = [info["t"]] + [x for x in c.client.stamps if x > info["t"]]
        return out, max([b - a for a, b in zip(st, st[1:])] or [0]) * 1e3

    def on_token(tok, i, now):
        if i == at:
            t = threading.Timer(random.random() * 0.006, lambda: (info.setdefault("t", time.time()), fault()))
            info["timer"] = t
            t.start()
    out = c.client.generate(prompt, n, on_token)
    if "timer" in info:
        info["timer"].join()
    st = [info["t"]] + [x for x in c.client.stamps if x > info["t"]] if "t" in info else []
    pause = max([b - a for a, b in zip(st, st[1:])] or [0]) * 1e3
    return out, pause


def kill_primary(c):
    c.fleet.kill(c.fleet.by_addr(c.primary.addr))


def test_kill_primary_coordinator_at_random_points(tn=None):
    """kill -9 the primary coordinator at a random moment of the answer (the first token, the
    last one and the prompt included) and between two answers, relayed and direct, warm and cold standbys.
    The moment is random on purpose, so nothing here may depend on it: whenever the kill lands, the answer is
    right, and what is asked for afterwards can only come from the backup."""
    rng = random.Random(5)
    n, more, runs, pauses, switched = 30, 4, 0, [], 0
    for direct in (True, False):
        for warm in (True, False):
            for at in (0, n - 2, rng.randrange(2, n - 3), rng.randrange(2, n - 3), n):
                prompt = [rng.randrange(512) for _ in range(rng.randint(1, 20))]
                c = Cluster(direct=direct, warm=warm)
                try:
                    want = reference_generate(prompt, n + more)
                    if at == n:                                 # between two answers, on purpose
                        out, pause = c.client.generate(prompt, n), 0
                        kill_primary(c)
                    else:
                        out, pause = run_with_fault(c, prompt, n, at, lambda: kill_primary(c))
                    assert out == want[:n], "MISMATCH direct=%s warm=%s at=%d" % (direct, warm, at)
                    switched += c.client.switches >= 1          # the kill came before the end of the answer
                    out = c.client.generate(prompt, n + more, out=out)
                    assert out == want, "MISMATCH after the kill direct=%s warm=%s at=%d" % (direct, warm, at)
                    assert c.backup.alive() and c.client.switches >= 1
                    if at != n:
                        pauses.append(pause)
                    runs += 1
                finally:
                    c.close()
    pauses.sort()
    return "%d runs (%d needed the backup); pause after the kill: median %.0f ms, worst %.0f ms" % (
        runs, switched, pauses[len(pauses) // 2], pauses[-1])


def test_stale_coordinator_is_fenced(tn=None):
    """Freeze the primary coordinator mid-answer.  The backup takes over after the silence
    timeout and the client finishes the answer there.  Then the old primary wakes up, still
    believing it is in charge: it must be refused by the backup and the workers, release nothing,
    and stop (exit status 7).  The conversation then continues correctly on the backup."""
    notes = []
    for direct in (True, False):
        for mid in (True, False):
            prompt, n = [3, 1, 4, 1, 5], 24
            c = Cluster(direct=direct, takeover_ms=300, hold=8 if mid else None)
            try:
                old = c.fleet.by_addr(c.primary.addr)
                want = reference_generate(prompt, n + 12)
                if mid:             # frozen with 8 of the 24 tokens released: the rest must come from the backup
                    out, pause = run_with_fault(c, prompt, n, 8, lambda: c.fleet.signal(old, signal.SIGSTOP))
                    assert out == want[:n], "MISMATCH before the old coordinator came back"
                else:               # frozen between two answers, with nothing to do
                    out, pause = c.client.generate(prompt, n), 0
                    assert out == want[:n] and c.client.switches == 0, "MISMATCH before the freeze"
                    c.fleet.signal(old, signal.SIGSTOP)
                    out = c.client.generate(prompt, n + 4, out=out)
                    assert out == want[:n + 4], "MISMATCH on the backup"
                # it is woken only now that the backup has taken over: before that it would rightly carry on
                assert c.client.switches >= 1, "the backup did not take over"
                c.fleet.signal(old, signal.SIGCONT)
                end = time.time() + 10
                while old.alive() and time.time() < end:
                    time.sleep(0.05)
                assert not old.alive(), "the superseded coordinator kept running"
                assert old.proc.returncode == FENCED, "exit status %r, expected %d (fenced)" % (old.proc.returncode, FENCED)
                out = c.client.generate(prompt, n + 12, out=out)
                assert out == want, "MISMATCH after the old coordinator came back"
                assert len(out) == n + 12
                if mid:
                    notes.append("%s: pause %.0f ms" % ("direct" if direct else "relayed", pause))
            finally:
                c.close()
    return "; ".join(notes) + " (take-over timer 300 ms + client silence timer 1000 ms); also frozen between two answers"


def test_worker_and_coordinator_killed_together(tn=None):
    """kill -9 the primary coordinator and a slice's primary worker at the same moment; every
    slice in turn; warm standbys, and cold standbys (which must rebuild the slice by replay)."""
    runs, pauses = 0, []
    for direct in (True, False):
        for warm in (True, False):
            for idx in range(3):
                prompt, n = [40 + idx, 2, 9], 28
                c = Cluster(direct=direct, warm=warm, hold=10 + idx)
                try:
                    def both():
                        kill_primary(c)
                        c.fleet.kill(c.ws[idx])
                    out, pause = run_with_fault(c, prompt, n, 10 + idx, both)
                    assert out == reference_generate(prompt, n), "MISMATCH direct=%s warm=%s slice=%d" % (direct, warm, idx)
                    pauses.append(pause)
                    runs += 1
                finally:
                    c.close()
    pauses.sort()
    return "%d runs; pause: median %.0f ms, worst %.0f ms" % (runs, pauses[len(pauses) // 2], pauses[-1])


def test_backup_dies_first(tn=None):
    """The backup coordinator is killed mid-answer: the primary sees the connection close, carries
    on unprotected and the answer is still right."""
    prompt, n = [7, 7, 7], 30
    c = Cluster(direct=True, hold=9)
    try:
        out, _ = run_with_fault(c, prompt, n, 9, lambda: c.fleet.kill(c.fleet.by_addr(c.backup.addr)))
        assert out == reference_generate(prompt, n), "MISMATCH"
        assert c.primary.alive() and c.client.switches == 0, (c.primary.proc.poll(), c.client.switches)
    finally:
        c.close()


def test_frozen_backup_stops_primary(tn=None):
    """Honest limit of a two-node design: if the backup goes SILENT (frozen, not dead) the primary
    cannot tell whether it has taken over, so by default it stops rather than risk two
    coordinators releasing tokens.  With --on-backup-silence continue it carries on."""
    prompt, n = [2, 4, 6], 20
    for mode, expect_alive in (("stop", False), ("continue", True)):
        c = Cluster(direct=True, extra=["--repl-timeout-ms", "400", "--on-backup-silence", mode], takeover_ms=60000, hold=5)
        c.client.give_up = 4
        try:
            b = c.fleet.by_addr(c.backup.addr)
            try:
                out, _ = run_with_fault(c, prompt, n, 5, lambda: c.fleet.signal(b, signal.SIGSTOP))
            except Exception:
                out = None
            if expect_alive:
                assert out == reference_generate(prompt, n), "MISMATCH with --on-backup-silence continue"
            else:
                end = time.time() + 10                      # stopping takes a moment on a busy machine
                while c.primary.alive() and time.time() < end:
                    time.sleep(0.05)
                assert out is None and not c.primary.alive() and c.primary.proc.returncode == 8, \
                    "primary should have stopped (status 8), got %r" % (c.primary.proc.poll(),)
        finally:
            c.close()


def test_failover_secure(tn=None):
    """The same over mutual TLS: the backup is a different enrolled device; workers let it take
    the session over only because the primary named it."""
    from gumichain.secure import TestNet
    tn = TestNet()
    try:
        for direct in (True, False):
            prompt, n = [11, 22, 33], 26
            c = Cluster(direct=direct, testnet=tn, hold=12)
            try:
                out, pause = run_with_fault(c, prompt, n, 12, lambda: kill_primary(c))
                assert out == reference_generate(prompt, n), "MISMATCH direct=%s" % direct
                assert c.client.switches >= 1
            finally:
                c.close()
    finally:
        tn.close()


def test_backup_listens_only_to_the_designated_primary(tn=None):
    """Secure mode.  An enrolled device that is not the primary coordinator (a worker-only
    device, and another device that does hold the coordinator role) connects to the backup and
    sends a false conversation and a stream of heartbeats.  The backup refuses both, keeps the
    real state, and its take-over is not held off; a device without the client role gets no answer."""
    from gumichain.secure import TestNet
    from gumichain import wire
    tn = TestNet()
    try:
        prompt, n = [11, 22, 33], 26
        c = Cluster(direct=True, testnet=tn, hold=12)
        try:
            pleb = tn.identity("laptop")                       # worker-only
            rival = tn.identity("rival", roles=("coordinator",))   # may coordinate, but is not this backup's primary
            stop = threading.Event()
            answers = []

            def attack(sec):
                fake = {"t": "state", "seq": 1, "sid": "evil", "term": 5, "epoch": 5, "tokens": [1, 2, 3], "iids": [1, 2, 3],
                        "iid": 3, "n_layers": 12, "hidden": 64, "vocab": 512, "meta": {"plen": 3}, "slices": [],
                        "pool": [], "lost": []}
                while not stop.is_set():
                    try:
                        s = sec.connect(c.backup.addr)
                        s.settimeout(1)
                        wire.send_msg(s, fake)
                        try:
                            answers.append(wire.recv_msg(s)[0]["t"])
                        except Exception:
                            answers.append("closed")
                        wire.send_msg(s, {"t": "hb"})
                        s.close()
                    except Exception:
                        answers.append("closed")
                    time.sleep(0.05)
            ths = [threading.Thread(target=attack, args=(x,), daemon=True) for x in (pleb, rival)]
            out, pause = [], 0
            c.client.generate(prompt, 4)                        # the real primary replicates first
            for t in ths:
                t.start()
            time.sleep(0.5)
            out, pause = run_with_fault(c, prompt, n, 12, lambda: kill_primary(c))
            stop.set()
            for t in ths:
                t.join(3)
            assert out == reference_generate(prompt, n), "MISMATCH: the backup carried on a different conversation"
            assert c.client.switches >= 1
            assert answers and set(answers) == {"closed"}, "the backup answered an impostor: %s" % set(answers)
            assert pause < 5000, "take-over was held off: %.0f ms" % pause
            # a worker-only device is not a client either
            from gumichain.ha import HAClient
            try:
                HAClient([c.backup.addr], sec=pleb, silence_s=1.0, give_up_s=3).generate(prompt, 2)
                raise AssertionError("a device without the client role was served")
            except AssertionError:
                raise
            except Exception:
                pass
            return "%d forged replication attempts refused; take-over pause %.0f ms" % (len(answers), pause)
        finally:
            c.close()
    finally:
        tn.close()


TESTS = [test_backup_listens_only_to_the_designated_primary, test_kill_primary_coordinator_at_random_points, test_stale_coordinator_is_fenced,
         test_worker_and_coordinator_killed_together, test_backup_dies_first, test_frozen_backup_stops_primary,
         test_failover_secure]


def main():
    global VERBOSE
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    VERBOSE = a.v
    passed = failed = 0
    for fn in TESTS:
        if a.k not in fn.__name__:
            continue
        t = time.time()
        try:
            note = fn() or ""
            passed += 1
            print("PASS  %s  (%.1fs) %s" % (fn.__name__, time.time() - t, note), flush=True)
        except Exception:
            failed += 1
            print("FAIL  %s  (%.1fs)\n%s" % (fn.__name__, time.time() - t, traceback.format_exc()), flush=True)
    print("%d passed, %d failed" % (passed, failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
