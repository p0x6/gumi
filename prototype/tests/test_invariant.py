#!/usr/bin/env python3
"""Invariant test: tokens produced by the chain of worker processes must equal the
single-process reference, for every mechanism combination, under random kill -9, SIGSTOP/SIGCONT,
SIGTERM, slow-network injection and rewinds (edits).

    python3 tests/test_invariant.py                 # default suite: (32 relayed + 16 direct + 32 relayed with
                                                    #   speculation) combinations x 3 seeds
    python3 tests/test_invariant.py --spec 1 --direct 0   # only the runs with pipelined speculation
    python3 tests/test_invariant.py --seeds 10      # more
    python3 tests/test_invariant.py --selfcheck     # prove the test can fail: injected bugs must be caught
    python3 tests/test_invariant.py --combo 1,1,0,1,neighbour --seed 7 -v     # one run, verbose

Exit status is non-zero on any token mismatch, hang or exception.
"""
import argparse
import itertools
import os
import random
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gumichain.harness import Fleet, set_net          # noqa: E402
from gumichain.coordinator import Coordinator, Cfg, Hang   # noqa: E402
from gumichain.engine import reference_generate       # noqa: E402
import spechelp as spectest                             # noqa: E402  (tests/spechelp.py)

SPLITS = {3: [(0, 4), (4, 8), (8, 12)], 2: [(0, 6), (6, 12)], 4: [(0, 3), (3, 6), (6, 9), (9, 12)]}
COMBOS = list(itertools.product((0, 1), (0, 1), (0, 1), (0, 1), ("coord", "neighbour")))
#          shadow, hedge, spare, goodbye, log


class Farm:
    """Keeps worker processes alive between runs so a run does not pay 7 process starts."""

    def __init__(self, env=None, testnet=None):
        self.fleet = Fleet(env=env, worker_args=["--grace-ms", "250", "--load-delay-ms", "20"], testnet=testnet)
        self.sec = testnet.identity("coordinator") if testnet is not None else None   # secure mode
        self.idle = {}          # layers -> [W]

    def get(self, specs):
        out, need = [None] * len(specs), []
        for i, layers in enumerate(specs):
            pool = self.idle.get(layers) or []
            while pool:
                w = pool.pop()
                if w.alive():
                    out[i] = w
                    break
            if out[i] is None:
                need.append(i)
        new = self.fleet.spawn_many([specs[i] for i in need])
        for i, w in zip(need, new):
            out[i] = w
        return out

    def give_back(self, ws):
        for w in ws:
            if w.stopped:
                self.fleet.signal(w, signal.SIGCONT)
            if w.layers is None or w.leaving or not w.alive():
                self.fleet.kill(w)          # used spares and leavers are not reused
            else:
                self.idle.setdefault(w.layers, []).append(w)
        self.fleet.reap()


def one_run(farm, combo, seed, verbose=False, stress=False, direct=False, spec=None):
    """Returns (ok, info).  Never raises for a test failure: reports it.
    spec: None, or True to run the same scenario with pipelined speculation switched on
    (depth 1-3, a draft of accuracy 0 / 0.5 / 0.9 / 1 or a worker's hint, greedy or sampled:
    all drawn from the seed), or a dict fixing some of those (spechelp.Plan's arguments).
    The tokens must equal the non-speculative reference exactly."""
    shadow, hedge, spare, goodbye, log = combo
    rng = random.Random(repr((seed, combo)))
    n_slices = rng.choice([3, 3, 3, 2, 4])
    layers = SPLITS[n_slices]
    cfg = Cfg(shadow=bool(shadow), hedge=bool(hedge), goodbye=bool(goodbye), log=log,
              hedge_ms=rng.choice([8, 15, 30]), detect_ms=rng.choice([150, 250]), long_ms=80,
              window=rng.choice([3, 6, 16]), replay_chunk=rng.choice([2, 7, 512]),
              hang_s=15, rejoin_s=0.15, hello_s=1.0, pull_timeout=1.0,
              output_rule=rng.random() < 0.5, max_lag=rng.choice([0, 0, 1, 4]),
              direct=direct, ensure_ms=80)
    sp = spectest.Plan(random.Random(repr((seed, combo, "spec"))), cfg,
                       **(spec if isinstance(spec, dict) else {})) if spec else None
    refgen = sp.reference if sp else reference_generate
    standbys = layers if (shadow or not spare) else []
    specs = list(layers) + list(standbys) + ([None] if spare else [])
    ws = farm.get(specs)
    for w in ws:
        w.leaving = False
    used = list(ws)
    net = rng.choice(["none", "delay", "stall", "stall"]) if not stress else "stall"
    for w in ws:
        if net == "none":
            set_net(w.addr, sec=farm.sec)
        elif net == "delay":
            set_net(w.addr, delay_ms=1, jitter_ms=3, seed=rng.randrange(1 << 30), sec=farm.sec)
        else:
            set_net(w.addr, delay_ms=1, jitter_ms=2, stall_prob=0.08 if not stress else 0.15,
                    stall_ms=rng.choice([20, 60]), seed=rng.randrange(1 << 30),
                    nack_prob=rng.choice([0, 0.03]), sec=farm.sec)
    logs = []
    say = (lambda s: (logs.append("%.3f %s" % (time.time(), s)), verbose and print("    ", s)))
    co = (sp.cls if sp else Coordinator)(
        [w.pin for w in ws[:n_slices]], [w.pin for w in ws[n_slices:n_slices + len(standbys)]],
        [w.pin for w in ws[n_slices + len(standbys):]], cfg, log=say, sec=farm.sec)
    if sp:
        sp.attach(co)
        say("SPEC %s" % sp.what)
    timers = []
    lock = threading.Lock()

    def replenish(layers_lost):
        def run():
            try:
                w = farm.fleet.spawn(None if spare else layers_lost)
            except Exception:
                return
            w.leaving = False
            with lock:
                used.append(w)
            co.add_worker(w.pin)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        timers.append(t)

    def fault(kind):
        lay = co.layout()
        if not lay:
            return
        idx, role, addr = rng.choice(lay)
        w = farm.fleet.by_addr(addr)
        if w is None or not w.alive() or w.stopped or w.leaving:
            return
        say("FAULT %s -> slice %d %s %s" % (kind, idx, role, addr))
        if kind == "kill":
            farm.fleet.kill(w)
            replenish(tuple(layers[idx]))
        elif kind == "term":
            w.leaving = True
            farm.fleet.signal(w, signal.SIGTERM)
            replenish(tuple(layers[idx]))
        else:
            farm.fleet.signal(w, signal.SIGSTOP)
            t = threading.Timer(rng.choice([0.03, 0.1, 0.3, 0.6]), farm.fleet.signal, (w, signal.SIGCONT))
            t.daemon = True
            t.start()
            timers.append(t)

    prompt = [rng.randrange(512) for _ in range(rng.randint(1, 12))]
    n_seg = rng.randint(3, 6)
    seg_len = [rng.randint(2, 10) for _ in range(n_seg)]
    total = sum(seg_len)
    n_faults = rng.randint(1, 4)
    fault_at = {}
    for _ in range(n_faults):
        fault_at.setdefault(rng.randrange(total), []).append(rng.choice(["kill", "kill", "stop", "stop", "term"]))
    counter = [0]

    def on_token(tok, i, now):
        for kind in fault_at.get(counter[0], ()):
            fault(kind)
        counter[0] += 1

    ok, why = True, ""
    t0 = time.time()
    try:
        co.start(prompt)
        tokens = list(prompt)
        for si, n in enumerate(seg_len):
            want = refgen(tokens, n + (4 if sp else 0))
            if sp:
                sp.future(tokens + want)        # the oracle draft may look past the segment's end
                want = want[:n]
            got = co.generate(n, on_token)
            if got != want:
                ok, why = False, "MISMATCH in segment %d: got %s want %s" % (si, got, want)
                break
            if sp and co.tokens != tokens + got:
                ok, why = False, "the released log holds something else than what was handed out"
                break
            tokens += got
            if si + 1 < n_seg and rng.random() < (0.9 if stress else 0.6):
                k = rng.randint(1, min(12, len(tokens) - 1)) if len(tokens) > 1 else 0
                if k:
                    forced = rng.randrange(512)
                    co.rewind(k, forced)
                    tokens = tokens[:len(tokens) - k] + [forced]
                    say("EDIT rewind %d force %d" % (k, forced))
    except Hang as e:
        ok, why = False, "HANG: %s" % e
    except Exception as e:      # noqa
        import traceback
        ok, why = False, "EXCEPTION: %s" % traceback.format_exc()
    stats = dict(co.stats)
    try:
        co.close()
    except Exception:
        pass
    for t in timers:
        if isinstance(t, threading.Timer):
            t.cancel()
        else:
            t.join(timeout=10)
    with lock:
        farm.give_back(used)
    info = dict(combo=combo, seed=seed, n_slices=n_slices, net=net, faults=sorted(sum(fault_at.values(), [])),
                tokens=total, secs=round(time.time() - t0, 2), stats=stats, why=why, logs=logs,
                spec=sp.what if sp else "")
    return ok, info


def keep_log(title, combo, seed, direct, with_spec, info):
    """A failure under load may not come back: keep everything about it.  -> path"""
    import tempfile
    fd, path = tempfile.mkstemp(prefix="invariant-seed%d-" % seed, suffix=".log")
    with os.fdopen(fd, "w") as f:
        f.write("%s\nagain: python3 tests/test_invariant.py --combo %s --seed %d --direct %d --spec %d\n" % (
            title, ",".join(str(x if isinstance(x, str) else int(x)) for x in combo), seed, direct, with_spec))
        f.write("load average: %s\n" % (os.getloadavg(),))
        for k, v in info.items():
            if k != "logs":
                f.write("%s: %s\n" % (k, v))
        f.write("\n".join(str(x) for x in info["logs"]) + "\n")
    return path


# ---------------------------------------------------------------------------------------------
# Directed checks.  The random suite cannot reach every defensive check (see RESULTS.md), so two
# scenarios are built by hand.  Both must pass on the clean build and fail under the matching bug.

def directed_protocol(farm):
    """Talk to one worker over a raw socket: duplicates, conflicting input ids, stale epochs,
    gaps and rollback must each get the right answer."""
    import numpy as np
    from gumichain import wire
    w = farm.get([(0, 4)])[0]
    set_net(w.addr)
    sock = wire.connect(w.addr)
    sock.settimeout(10)
    sid = "proto-%d" % random.randrange(1 << 30)
    errs = []

    def call(h, x=None):
        h = dict(h, sid=sid, tag=0)
        payload = b""
        if x is not None:
            meta, payload = wire.pack(np.asarray(x, dtype=np.int64))
            h.update(meta, kind="tokens")
        wire.send_msg(sock, h, payload)
        while True:
            rh, rp = wire.recv_msg(sock)
            if rh["t"] != "busy":
                return rh, bytes(rp)

    def steps():
        return call({"t": "stats"})[0]["stats"]["steps"]
    try:
        r, _ = call({"t": "sync", "epoch": 5, "iids": []})
        if r["t"] != "sync_ack" or r["len"] != 0:
            errs.append("sync: %s" % r)
        f = {"t": "fwd", "epoch": 5, "pos": 0, "T": 2, "iids": [1, 2], "want": "hidden"}
        r1, a = call(f, [7, 8])
        n1 = steps()
        r2, a2 = call(f, [7, 8])
        if not (r1["t"] == r2["t"] == "out" and a == a2 and steps() == n1):
            errs.append("duplicate delivery was not idempotent")
        r, _ = call(dict(f, iids=[3, 4]), [9, 10])
        if r["t"] != "nack":
            errs.append("same positions with different input ids answered %r instead of nack" % r["t"])
        r, _ = call({"t": "fwd", "epoch": 4, "pos": 2, "T": 1, "iids": [5], "want": "hidden"}, [11])
        if r["t"] != "stale":
            errs.append("message with an older epoch answered %r instead of stale" % r["t"])
        r, _ = call({"t": "fwd", "epoch": 5, "pos": 7, "T": 1, "iids": [9], "want": "hidden"}, [11])
        if r["t"] != "nack":
            errs.append("gap answered %r instead of nack" % r["t"])
        r, _ = call({"t": "get", "epoch": 5, "pos": 0, "T": 2, "iids": [3, 4], "want": "hidden"})
        if r["t"] != "nack":
            errs.append("get with wrong input ids answered %r" % r["t"])
        r, _ = call({"t": "sync", "epoch": 5, "iids": [1, 2]})
        if r.get("len") != 2:
            errs.append("state not intact before the rollback step: %s" % r)
        r, _ = call({"t": "rollback", "epoch": 5, "pos": 1})
        if r["t"] != "rb_ack" or r["len"] != 1:
            errs.append("rollback: %s" % r)
        r, b = call({"t": "fwd", "epoch": 5, "pos": 1, "T": 1, "iids": [6], "want": "hidden"}, [8])
        if r["t"] != "out" or b != a[len(a) // 2:]:
            errs.append("recomputing a position after rollback gave different bytes")
        wire.send_msg(sock, {"t": "drop", "sid": sid})
    except Exception as e:      # noqa
        errs.append("exception %r" % e)
    finally:
        sock.close()
        w.leaving = False
        farm.give_back([w])
    return (not errs), "; ".join(errs)


def directed_stale_reply(farm):
    """A stopped primary loses a hedge, the conversation is then edited at the very position it
    was computing, and it wakes up and answers the OLD input while the new step is in flight.
    That reply has a stale epoch, a stale sync tag and a stale input id and must be ignored."""
    layers = SPLITS[3]
    ws = farm.get(layers + layers)
    for w in ws:
        w.leaving = False
        set_net(w.addr)
    cfg = Cfg(shadow=True, hedge=True, hedge_ms=20, detect_ms=8000, hang_s=15, rejoin_s=0)
    co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:]], [], cfg)
    ok, why = True, ""
    timer = None
    try:
        tokens = [5, 6, 7]
        co.start(tokens)
        tokens += co.generate(6)
        if not co.settle(10):
            raise RuntimeError("standbys did not catch up")
        addr = {(i, role): a for i, role, a in co.layout()}
        P, S = farm.fleet.by_addr(addr[(2, "primary")]), farm.fleet.by_addr(addr[(2, "standby")])
        farm.fleet.signal(P, signal.SIGSTOP)
        tokens += co.generate(1)                     # the standby wins the hedge
        if tokens[3:] != reference_generate([5, 6, 7], 7):
            raise RuntimeError("wrong tokens before the edit")
        if co.stats["hedge_wins"] != 1:
            raise RuntimeError("scenario did not produce a hedge win: %s" % co.stats)
        g = tokens[-1]
        for forced in range(100, 400):
            want = reference_generate(tokens[:-2] + [forced], 4)
            if want[0] != g:
                break
        set_net(S.addr, delay_ms=400)                # keep the new step in flight for a while
        co.rewind(2, forced)
        timer = threading.Timer(0.15, farm.fleet.signal, (P, signal.SIGCONT))
        timer.start()
        got = co.generate(4)
        if got != want:
            ok, why = False, "MISMATCH after edit: got %s want %s (stale answer would be %d)" % (got, want, g)
    except Exception as e:      # noqa
        ok, why = False, "EXCEPTION %r" % e
    finally:
        if timer:
            timer.join()
        co.close()
        farm.give_back(ws)
    return ok, why


def directed_two_sessions(farm):
    """Two coordinators (two conversations) share the same three workers at the same time."""
    ws = farm.get(SPLITS[3])
    for w in ws:
        w.leaving = False
        set_net(w.addr)
    res = {}

    def run(name, prompt):
        try:
            co = Coordinator([w.addr for w in ws], [], [], Cfg(hang_s=15, rejoin_s=0))
            co.start(prompt)
            res[name] = co.generate(40) == reference_generate(prompt, 40)
            co.close()
        except Exception as e:      # noqa
            res[name] = repr(e)
    ts = [threading.Thread(target=run, args=(n, p)) for n, p in (("a", [1, 2, 3]), ("b", [400, 9]))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    farm.give_back(ws)
    ok = res.get("a") is True and res.get("b") is True
    return ok, "" if ok else str(res)


def directed_neighbour_only(farm):
    """Recovery from the upstream neighbour's output buffer alone: the coordinator keeps no
    hidden states, the primaries of slices 1 and 2 are killed, the cold replacements pull their
    whole input history from the worker upstream of them."""
    layers = SPLITS[3]
    ws = farm.get(layers + layers[1:])
    for w in ws:
        w.leaving = False
        set_net(w.addr)
    co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:]], [],
                     Cfg(log="neighbour", detect_ms=300, hang_s=15, rejoin_s=0))
    ok, why = True, ""
    try:
        prompt = list(range(30, 70))
        co.start(prompt)
        want = reference_generate(prompt, 30)

        def on_token(tok, i, now):
            held = sum(len(s.inp) for s in co.slices)
            if held > 1:
                raise RuntimeError("coordinator is holding %d hidden-state rows" % held)
            if i == 9:
                farm.fleet.kill(ws[1])
                farm.fleet.kill(ws[2])
        got = co.generate(30, on_token)
        if got != want:
            ok, why = False, "MISMATCH got %s want %s" % (got, want)
        elif co.stats["pulled"] < 2 * 49 or co.stats["replayed"] != 0:
            ok, why = False, "expected both replacements to pull >= 49 positions and nothing replayed from the coordinator: %s" % co.stats
        else:
            why = "(pulled %d positions from neighbours, %d from the coordinator)" % (co.stats["pulled"], co.stats["replayed"])
    except Exception as e:      # noqa
        ok, why = False, "EXCEPTION %r" % e
    finally:
        co.close()
        farm.give_back(ws)
    return ok, why


def directed_stale_rejoin(farm):
    """Alive but unreachable, returns stale: a standby is frozen, dropped as silent, the
    conversation is edited behind its back, it wakes up holding positions that no longer exist,
    rejoins, must undo them (matched by input id), and is then made primary by killing the primary."""
    layers = SPLITS[3]
    ws = farm.get(layers + layers)
    for w in ws:
        w.leaving = False
        set_net(w.addr)
    co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:]], [],
                     Cfg(shadow=True, detect_ms=200, hang_s=15, rejoin_s=0.1))
    ok, why = True, ""
    try:
        tokens = [11, 12, 13]
        co.start(tokens)
        tokens += co.generate(10)
        co.settle(10)
        addr = {(i, role): a for i, role, a in co.layout()}
        S, P = farm.fleet.by_addr(addr[(1, "standby")]), farm.fleet.by_addr(addr[(1, "primary")])
        farm.fleet.signal(S, signal.SIGSTOP)
        tokens += co.generate(6)
        co.idle(0.5)
        if (1, "standby") in {(i, r) for i, r, _ in co.layout()}:
            raise RuntimeError("frozen standby was not dropped")
        co.rewind(9, 77)                 # deeper than anything the frozen worker missed
        tokens = tokens[:-9] + [77]
        tokens += co.generate(3)
        farm.fleet.signal(S, signal.SIGCONT)
        end = time.time() + 5
        while co.stats["stale_rejoins"] < 1 and time.time() < end:
            co.idle(0.05)
        if co.stats["stale_rejoins"] < 1 or not co.settle(5):
            raise RuntimeError("the woken worker did not rejoin with stale state: %s" % co.stats)
        farm.fleet.kill(P)
        got = co.generate(10)
        want = reference_generate(tokens, 10)
        if got != want:
            ok, why = False, "MISMATCH got %s want %s" % (got, want)
        elif {(i, r): a for i, r, a in co.layout()}.get((1, "primary")) != S.addr:
            ok, why = False, "the rejoined worker did not become primary"
        else:
            why = "(undo by snapshot %d, by reset %d)" % (co.stats["undo_by_snapshot"], co.stats["undo_by_reset"])
    except Exception as e:      # noqa
        ok, why = False, "EXCEPTION %r" % e
    finally:
        co.close()
        farm.give_back(ws)
    return ok, why


def directed_engine_plug(farm):
    """--engine mlx --engine-module examples.template_engine: workers built on a foreign Engine class."""
    fl = Fleet(worker_args=["--engine", "mlx", "--engine-module", "examples.template_engine"])
    try:
        ws = fl.spawn_many(SPLITS[3] + [None])
        co = Coordinator([w.addr for w in ws[:3]], [], [ws[3].addr], Cfg(hang_s=15, rejoin_s=0))
        co.start([9, 8, 7])
        got = co.generate(12, lambda tok, i, now: i == 4 and fl.kill(ws[1]))
        co.close()
        ok = got == reference_generate([9, 8, 7], 12)
        return ok, "" if ok else "MISMATCH"
    except Exception as e:      # noqa
        return False, "EXCEPTION %r" % e
    finally:
        fl.close()


def directed_direct_every_slice(farm):
    """Direct data path (workers pass hidden states to each other): kill -9 and freeze the primary
    of every slice in turn, first and last included, once with warm standbys and hedging and once
    with cold standbys only.  After every fault the output must match the reference and the
    coordinator must hold no hidden states."""
    layers = SPLITS[3]
    bad, n, ens = [], 0, 0
    for label, kw in (("warm", dict(shadow=True, hedge=True, hedge_ms=20)), ("cold", dict())):
        for kind in ("kill", "stop"):
            for idx in range(3):
                ws = farm.get(layers + layers)
                for w in ws:
                    w.leaving = False
                    set_net(w.addr)
                co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:]], [],
                                 Cfg(direct=True, detect_ms=250, ensure_ms=80, hang_s=15, rejoin_s=0.2,
                                     output_rule=True, **kw))
                n += 1
                try:
                    prompt = [3 + idx, 50, 60, 70]
                    co.start(prompt)
                    want = reference_generate(prompt, 24)
                    victim = farm.fleet.by_addr({(i, r): a for i, r, a in co.layout()}[(idx, "primary")])

                    def on_token(tok, i, now):
                        if i == 7:
                            farm.fleet.signal(victim, signal.SIGKILL if kind == "kill" else signal.SIGSTOP)
                        if sum(len(x.inp) for x in co.slices):
                            raise RuntimeError("coordinator holds hidden states in direct mode")
                    got = co.generate(24, on_token)
                    now_p = {(i, r): a for i, r, a in co.layout()}.get((idx, "primary"))
                    if got != want:
                        bad.append("%s %s slice %d: MISMATCH" % (label, kind, idx))
                    elif now_p == victim.addr:
                        bad.append("%s %s slice %d: the victim is still primary" % (label, kind, idx))
                    elif co.stats["replayed"] and idx != 0 and label == "warm":
                        bad.append("%s %s slice %d: replayed %d from the coordinator" % (
                            label, kind, idx, co.stats["replayed"]))
                    ens += co.stats["ensures"]
                except Exception as e:      # noqa
                    bad.append("%s %s slice %d: EXCEPTION %r" % (label, kind, idx, e))
                finally:
                    co.close()
                    farm.give_back(ws)
    return (not bad), "; ".join(bad) or "(%d fault runs, %d ensure-resyncs)" % (n, ens)


def directed_direct_lost_push(farm):
    """Direct data path, a standby that misses pushes: the standby of the middle slice is frozen
    while tokens flow, is dropped as silent, wakes up (reading pushes that are stale by then),
    rejoins, must be brought up to date by pulling from the upstream buffer, and must then be
    able to take over as primary when the primary is killed."""
    layers = SPLITS[3]
    ws = farm.get(layers + layers)
    for w in ws:
        w.leaving = False
        set_net(w.addr)
    co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:]], [],
                     Cfg(direct=True, shadow=True, detect_ms=150, ensure_ms=60, hang_s=15, rejoin_s=0.1))
    ok, why = True, ""
    try:
        prompt = [9, 9, 8]
        co.start(prompt)
        want = reference_generate(prompt, 40)
        got = co.generate(10)
        co.settle(5)
        addr = {(i, r): a for i, r, a in co.layout()}
        S, P = farm.fleet.by_addr(addr[(1, "standby")]), farm.fleet.by_addr(addr[(1, "primary")])
        farm.fleet.signal(S, signal.SIGSTOP)         # it misses pushes; it is dropped as silent
        got += co.generate(10)
        farm.fleet.signal(S, signal.SIGCONT)         # wakes up, reads stale pushes, rejoins
        got += co.generate(10)
        if not co.settle(5):
            raise RuntimeError("standby did not catch up after rejoining: %s" % co.stats)
        farm.fleet.kill(P)
        got += co.generate(10)
        if got != want:
            ok, why = False, "MISMATCH"
        elif {(i, r): a for i, r, a in co.layout()}.get((1, "primary")) != S.addr:
            ok, why = False, "the rejoined standby did not become primary"
        else:
            why = "(pulled %d, ensure-resyncs %d, drops %d)" % (co.stats["pulled"], co.stats["ensures"], co.stats["drops"])
    except Exception as e:      # noqa
        ok, why = False, "EXCEPTION %r" % e
    finally:
        co.close()
        farm.give_back(ws)
    return ok, why


def directed_spot_check(farm):
    """Optional spot checks (Cfg.spot_check): the standby's output for a position is compared
    with the primary's.  A healthy chain never trips it; a primary that returns slightly wrong
    numbers is flagged at its slice, relayed and direct."""
    errs = []
    for direct in (False, True):
        for faulty in (False, True):
            ws = farm.get(SPLITS[3] + SPLITS[3])
            used = list(ws)
            if faulty:
                bad = farm.fleet.spawn(SPLITS[3][1], env={"GUMICHAIN_BUG": "corrupt_out"})
                bad.leaving = True                  # never reused
                used.append(bad)
                farm.idle.setdefault(ws[1].layers, []).append(ws[1])
                ws[1] = bad
            for w in ws:
                w.leaving = getattr(w, "leaving", False)
                set_net(w.addr)
            co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:]], [],
                             Cfg(shadow=True, direct=direct, spot_check=4, hang_s=15, rejoin_s=0))
            try:
                co.start([2, 7, 1])
                got = co.generate(40)
                co.idle(0.3)
                st = co.stats
                tag = "%s %s" % ("direct" if direct else "relayed", "faulty" if faulty else "clean")
                if st["spot_checks"] < 10:
                    errs.append("%s: only %d spot checks ran" % (tag, st["spot_checks"]))
                if not faulty and (st["spot_mismatch"] or got != reference_generate([2, 7, 1], 40)):
                    errs.append("%s: %d false alarms" % (tag, st["spot_mismatch"]))
                if faulty and not any(m["slice"] == 1 for m in co.mismatches):
                    errs.append("%s: a primary returning wrong numbers was not flagged: %s" % (tag, co.mismatches[:2]))
            except Exception as e:      # noqa
                errs.append("EXCEPTION %r" % e)
            finally:
                co.close()
                farm.give_back([w for w in used if w not in farm.idle.get(w.layers, [])])
    return (not errs), "; ".join(errs)


DIRECTED = None


def directed(farm):
    n = 0
    for fn in DIRECTED:
        ok, why = fn(farm)
        print("directed %-22s %s %s" % (fn.__name__[9:], "ok" if ok else "FAIL", why), flush=True)
        n += not ok
    return n


DIRECTED = (directed_protocol, directed_stale_reply, directed_stale_rejoin, directed_two_sessions,
            directed_neighbour_only, directed_engine_plug, directed_direct_every_slice,
            directed_direct_lost_push, directed_spot_check)


def name(combo, direct=False, spec=False):
    sh, he, sp, gb, log = combo
    return "%s shadow=%d hedge=%d spare=%d goodbye=%d log=%-9s" % (
        "direct " if direct else ("relayed+spec" if spec else "relayed"), sh, he, sp, gb, "-" if direct else log)


def suite(seeds, first_seed, combos, verbose, stress=False, stop_on_fail=False, env=None, with_directed=True,
          modes=(False, True), spec=(False, True)):
    farm = Farm(env=env)
    fails, runs = [], 0
    t0 = time.time()
    if with_directed:
        nd = directed(farm)
        runs += len(DIRECTED)
        fails += [None] * nd
        if nd and stop_on_fail:
            combos = []
    agg = {}
    watchdog = [time.time()]

    def dog():
        while True:
            time.sleep(1)
            if time.time() - watchdog[0] > 90:
                print("WATCHDOG: a run took more than 90 s -> hang", flush=True)
                farm.fleet.close()
                os._exit(3)
    threading.Thread(target=dog, daemon=True).start()
    try:
        # direct mode has no coordinator-side log of hidden states, so "log" does not apply to it
        plan = [(c, d, False) for d in modes for c in combos if not d or c[4] == "neighbour" or len(combos) == 1]
        # speculation exists on the relayed path only: every relayed combination once more with it on
        plan += [(c, False, True) for c in combos if True in spec and False in modes]
        if False not in spec:
            plan = [x for x in plan if x[2]]
        for combo, direct, with_spec in plan:
            c_ok = 0
            for seed in range(first_seed, first_seed + seeds):
                watchdog[0] = time.time()
                ok, info = one_run(farm, combo, seed, verbose, stress, direct, spec=with_spec)
                runs += 1
                c_ok += ok
                for k, v in info["stats"].items():
                    agg[k] = agg.get(k, 0) + v
                for f in info["faults"]:
                    agg["fault_" + f] = agg.get("fault_" + f, 0) + 1
                if not ok:
                    fails.append(info)
                    print("FAIL %s seed=%d slices=%d net=%s faults=%s %s\n     %s" % (
                        name(combo, direct, with_spec), seed, info["n_slices"], info["net"], info["faults"],
                        info["spec"], info["why"]), flush=True)
                    print("     its log: %s" % keep_log(name(combo, direct, with_spec), combo, seed, direct, with_spec, info),
                          flush=True)
                    if verbose:
                        print("\n".join("       " + l for l in info["logs"][-40:]))
                    if stop_on_fail:
                        raise StopIteration
            print("%s  %d/%d ok" % (name(combo, direct, with_spec), c_ok, seeds), flush=True)
    except StopIteration:
        pass
    finally:
        farm.fleet.close()
    print("runs=%d failures=%d wall=%.0fs" % (runs, len(fails), time.time() - t0))
    print("totals:", {k: agg[k] for k in sorted(agg)})
    return len(fails), runs


def selfcheck(seeds):
    """Each injected bug must make the suite fail; the clean build must pass the same runs."""
    me = os.path.abspath(__file__)
    results = []
    plan = [("truncate_only", "random"), ("truncate_only", "directed"), ("accept_stale", "directed"),
            ("pos_only_dedupe", "directed"), ("no_epoch_fence", "directed"),
            ("accept_stale", "random"), ("pos_only_dedupe", "random"), ("no_epoch_fence", "random")]
    for bug, mode in plan:
        env = dict(os.environ, GUMICHAIN_BUG=bug)
        t = time.time()
        cmd = [sys.executable, me, "--seeds", str(seeds), "--stress", "--stop-on-fail", "--combos", "stress"]
        cmd += ["--directed-only"] if mode == "directed" else ["--no-directed"]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        tail = [l for l in p.stdout.splitlines() if "FAIL" in l or l.startswith(("     ", "runs="))][:3]
        bug = "%s / %s suite" % (bug, mode)
        caught = p.returncode != 0
        results.append((bug, caught))
        print("injected bug %-34s -> %s (exit %d, %.0fs)" % (bug, "CAUGHT" if caught else "NOT CAUGHT",
                                                             p.returncode, time.time() - t))
        for l in tail:
            print("      " + l[:230])
    # required: every bug is caught by at least one of the two suites
    bugs = sorted(set(b.split(" / ")[0] for b, _ in results))
    return all(any(c for b, c in results if b.split(" / ")[0] == bug) for bug in bugs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--combo", default=None, help="shadow,hedge,spare,goodbye,log  e.g. 1,1,0,1,coord")
    ap.add_argument("--combos", default="all", help="all | stress (the 8 combinations used by the self-check)")
    ap.add_argument("--stress", action="store_true", help="more stalls and edits")
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--directed-only", action="store_true")
    ap.add_argument("--no-directed", action="store_true")
    ap.add_argument("--direct", default="both", choices=["0", "1", "both"],
                    help="data path for the random runs: 0 relayed through the coordinator, 1 worker to worker")
    ap.add_argument("--spec", default="both", choices=["0", "1", "both"],
                    help="pipelined speculation in the relayed random runs: 0 without, 1 only with, both")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        ok = selfcheck(a.seeds if a.seeds != 3 else 6)
        print("self-check:", "every injected bug was caught" if ok else "SOME INJECTED BUG WAS NOT CAUGHT")
        sys.exit(0 if ok else 1)
    combos = COMBOS
    if a.combos == "stress":
        combos = [c for c in COMBOS if c[2] == 0 and c[3] == 1]
    if a.combo:
        p = a.combo.split(",")
        combos = [(int(p[0]), int(p[1]), int(p[2]), int(p[3]), p[4])]
    seeds, first = (1, a.seed) if a.seed is not None else (a.seeds, a.first_seed)
    if os.environ.get("GUMICHAIN_BUG"):
        print("NOTE: running with injected bug:", os.environ["GUMICHAIN_BUG"])
    if a.directed_only:
        combos = []
    nfail, runs = suite(seeds, first, combos, a.v, a.stress, a.stop_on_fail,
                        with_directed=not a.no_directed and a.combo is None,
                        modes={"0": (False,), "1": (True,), "both": (False, True)}[a.direct],
                        spec={"0": (False,), "1": (True,), "both": (False, True)}[a.spec])
    print("INVARIANT %s" % ("HOLDS in all %d runs" % runs if nfail == 0 else "VIOLATED"))
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
