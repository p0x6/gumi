#!/usr/bin/env python3
"""Pipelined speculation (Cfg.spec): whatever the draft guesses, the tokens handed out are the
tokens of the same chain without speculation, and nothing unconfirmed is ever handed out.

    python3 tests/test_spec.py              # all, about 3 min
    python3 tests/test_spec.py stale        # tests whose name contains "stale"
    python3 tests/test_spec.py --quick      # the grid at one seed instead of two

The random fault runs with speculation are in tests/test_invariant.py (--spec 1); the message
counts on the link are in tests/test_onetrip.py.
"""
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

from swarmchain import wire                                     # noqa: E402
from swarmchain.harness import Fleet, set_net                   # noqa: E402
from swarmchain.coordinator import Coordinator, Cfg, Hang, Superseded   # noqa: E402
from swarmchain.engine import reference_generate, StandInEngine   # noqa: E402
from swarmchain.draft import (OracleDraft, NGramDraft, FirstOf, LocalModelDraft,      # noqa: E402
                              spec_model, spec_period, expected_ms, break_even)
import spechelp                                                 # noqa: E402
import test_invariant as inv                                    # noqa: E402

L3 = [(0, 4), (4, 8), (8, 12)]
L2 = [(0, 6), (6, 12)]
QUICK = False


def _chain(fl, layers, cfg, standbys=(), spares=(), cls=Coordinator, ctl=False):
    ws = fl.spawn_many(list(layers) + list(standbys) + [None] * len(spares), ctl=ctl)
    n = len(layers)
    co = cls([w.addr for w in ws[:n]], [w.addr for w in ws[n:n + len(standbys)]],
             [w.addr for w in ws[n + len(standbys):]], cfg)
    return ws, co


# --------------------------------------------------------------------------- the grid
def test_grid_depth_accuracy_sampling_standbys_under_faults():
    """depth 1-3 x accuracy 0 / 0.5 / 0.9 / 1 x greedy / sampled (whole vocabulary, top-k) x
    with and without standbys: each cell is an invariant run (random kill -9, SIGSTOP, SIGTERM,
    slow and stalling links, rejected messages, edits) and must give the reference tokens."""
    farm = inv.Farm()
    bad, runs, agg = [], 0, {}
    try:
        seeds = (0,) if QUICK else (0, 1)
        cell = 0
        for depth in (1, 2, 3):
            for acc in (0.0, 0.5, 0.9, 1.0):
                for sample in ("greedy", "logits", "topk"):
                    for stand in (0, 1):
                        cell += 1
                        combo = (stand, stand, cell % 2 if not stand else 0, 1, ("coord", "neighbour")[(cell // 2) % 2])
                        for seed in seeds:
                            ok, info = inv.one_run(farm, combo, 1000 * seed + cell, spec=dict(
                                depth=depth, acc=acc, sample=sample, source="oracle", adapt=False))
                            runs += 1
                            for k, v in info["stats"].items():
                                agg[k] = agg.get(k, 0) + v
                            for f in info["faults"]:
                                agg["fault_" + f] = agg.get("fault_" + f, 0) + 1
                            if not ok:
                                bad.append("%s seed %d %s: %s" % (info["spec"], 1000 * seed + cell,
                                                                  inv.name(combo, False, True), info["why"][:300]))
    finally:
        farm.fleet.close()
    keys = ("spec_guesses", "spec_hits", "spec_misses", "spec_wasted", "fault_kill", "fault_stop", "fault_term",
            "rollbacks", "promotions", "hedge_wins")
    return not bad, "%d runs; %s%s" % (runs, ", ".join("%s=%d" % (k, agg.get(k, 0)) for k in keys),
                                       "".join("\n      " + b for b in bad[:5]))


def test_hint_sources_under_faults():
    """The same with the workers proposing (the first slice's early exit, the last slice's
    head) and with the repeat table: their guesses are mostly wrong on the stand-in, which is
    the point."""
    farm = inv.Farm()
    bad, runs, hints = [], 0, 0
    try:
        cell = 0
        for source in ("lens", "mtp", "ngram"):
            for sample in ("greedy", "topk"):
                for stand in (0, 1):
                    for depth in (1, 3):
                        cell += 1
                        combo = (stand, stand, 0, 1, ("coord", "neighbour")[cell % 2])
                        ok, info = inv.one_run(farm, combo, 5000 + cell, spec=dict(
                            depth=depth, sample=sample, source=source, adapt=False))
                        runs += 1
                        hints += info["stats"]["spec_hints"]
                        if not ok:
                            bad.append("%s: %s" % (info["spec"], info["why"][:300]))
    finally:
        farm.fleet.close()
    return not bad and hints > 0, "%d runs, %d hints received%s" % (runs, hints, "".join("\n      " + b for b in bad[:5]))


# --------------------------------------------------------------------------- stale branch
def _stale_scenario():
    """Three slices, every guess wrong, the middle slice's link slow: its answer to the guessed
    position is still on the way when the position has been rolled back and the real token's
    step for the SAME position is in flight.  Returns (tokens ok, stats)."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws, co = _chain(fl, L3, Cfg(spec=1, spec_adapt=False, detect_ms=5000, hang_s=6, rejoin_s=0))
        prompt = [9, 8, 7]
        ref = prompt + reference_generate(prompt, 24)
        co.draft = OracleDraft(ref, 0.0)
        set_net(ws[1].addr, delay_ms=40)
        co.start(prompt)
        got = co.generate(20)
        st = dict(co.stats)
        co.close()
        return got == ref[3:23], st
    finally:
        fl.close()


def test_stale_speculative_reply_is_never_accepted():
    """A reply computed on a wrong guess that arrives late must be ignored: it carries the sync
    generation from before the rollback and an input id no step waits for.  With the injected
    bug "accept_stale" (the coordinator matches replies by position only) the same scenario
    must give wrong tokens or hang: that proves the scenario really delivers such a reply."""
    ok, st = _stale_scenario()
    if not ok or st["spec_misses"] < 15:
        return False, "clean build: tokens %s, stats %s" % ("ok" if ok else "WRONG", st)
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--scenario", "stale"],
                       env=dict(os.environ, SWARMCHAIN_BUG="accept_stale", PYTHONDONTWRITEBYTECODE="1"),
                       capture_output=True, text=True, timeout=120)
    return p.returncode != 0, "clean build ok with %d wrong guesses rolled back; with accept_stale injected: %s" % (
        st["spec_misses"], "caught (exit %d)" % p.returncode if p.returncode else "NOT CAUGHT")


# --------------------------------------------------------------------------- release rule
def test_nothing_unconfirmed_is_released():
    """Every token given to the caller (on_token), replicated (on_commit) or visible in
    coordinator.tokens is a confirmed one, at every moment, while the chain is working three
    guesses ahead on drafts that are wrong half the time or always."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        errs, misses = [], 0
        for acc in (0.0, 0.5):
            for cls, refgen in ((Coordinator, reference_generate),
                                (spechelp.topk_coordinator(0.8, 0.95, 11),
                                 lambda p, n: spechelp.reference_sample(p, n, "topk", 0.8, 0.95, 11))):
                ws, co = _chain(fl, L3, Cfg(spec=3, spec_adapt=False, hang_s=10), cls=cls)
                prompt = [1, 2, 3, 4]
                ref = prompt + refgen(prompt, 44)
                co.draft = OracleDraft(ref, acc, seed=5)
                seen, commits = [], []

                def on_commit(index, tok, iid):
                    commits.append((index, tok, iid))
                    if co.tokens != ref[:index]:
                        errs.append("on_commit %d: the released log is not the confirmed prefix" % index)

                def on_token(tok, i, now):
                    seen.append(tok)
                    k = len(prompt) + len(seen)
                    if co.tokens != ref[:k]:
                        errs.append("token %d: coordinator.tokens is %s, confirmed prefix is %s" % (i, co.tokens[-3:], ref[k - 3:k]))
                    if co.iids[-1] != commits[-1][2]:
                        errs.append("token %d was released under another input id than was replicated" % i)
                co.on_commit = on_commit
                co.start(prompt)
                got = co.generate(15, on_token) + co.generate(25, on_token)
                if got != ref[4:44] or seen != ref[4:44]:
                    errs.append("acc %.1f: tokens differ from the reference" % acc)
                if [c[1] for c in commits] != ref[4:44] or len(set(co.iids)) != len(co.iids):
                    errs.append("acc %.1f: commit stream or input ids wrong" % acc)
                misses += co.stats["spec_misses"]
                co.close()
        return not errs and misses > 60, "%d wrong guesses, none released%s" % (misses, "; " + "; ".join(errs[:4]) if errs else "")
    finally:
        fl.close()


# --------------------------------------------------------------------------- bounded cost
def test_adaptive_switch_turns_speculation_off_and_on_again():
    """A draft that is always wrong is switched off after spec_min_n guesses and nothing more is
    fed on guesses; it keeps being scored for free, and when it becomes right speculation
    comes back.  Tokens are the reference throughout."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws, co = _chain(fl, L3, Cfg(spec=2, spec_adapt=True, spec_min_n=8, spec_win=16, hang_s=10))
        prompt = [3, 3, 3]
        ref = prompt + reference_generate(prompt, 130)
        d = co.draft = OracleDraft(ref, 0.0)
        co.start(prompt)
        got = co.generate(40)
        off_at = (co.stats["spec_off"], co.stats["spec_guesses"], co.stats["spec_misses"])
        got += co.generate(20)
        quiet = co.stats["spec_guesses"] == off_at[1] and co.stats["spec_scored_off"] >= 20
        d.p = 1.0
        got += co.generate(60)
        ok = (got == ref[3:123] and off_at[0] == 1 and off_at[2] <= 10 and quiet and co.stats["spec_on"] == 1
              and co.stats["spec_hits"] >= 30)
        nums = co.spec_numbers()
        ok = ok and nums.get("break_even") is not None and 0.0 <= nums["break_even"] < 1.0
        st = {k: v for k, v in co.stats.items() if k.startswith("spec")}
        co.close()
        return ok, "off after %d wrong guesses, scored %d while off, on again, %d hits; break-even here %.1f%%" % (
            off_at[2], st["spec_scored_off"], st["spec_hits"], 100 * nums.get("break_even", -1))
    finally:
        fl.close()


def test_no_step_past_a_stop_token_or_max_tokens():
    """With every guess right and depth 3 the chain would run three positions ahead.  It must
    not run past the end of the answer: no worker may hold the stop token's position, nor a
    position whose output max_tokens rules out."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        errs = []
        prompt = [7, 7, 1]
        ref = prompt + reference_generate(prompt, 60)
        for mode in ("stop", "max"):
            ws, co = _chain(fl, L3, Cfg(spec=3, spec_adapt=False, hang_s=10))
            co.draft = OracleDraft(ref, 1.0)
            co.start(prompt)
            end = 30
            if mode == "stop":
                stop = ref[end]
                first = ref.index(stop, len(prompt))        # the first time that token is generated
                co.spec_stop = {stop}
            else:
                first = end
                co.spec_until = first + 1
            got = []
            while len(co.tokens) <= first:
                got += co.generate(1)
            co.idle(0.2)
            held = [v["len"] for v in co.worker_stats().values()]
            if got != ref[3:first + 1]:
                errs.append("%s: tokens differ" % mode)
            if max(held) > first or co.wtok:
                errs.append("%s: answer ends at index %d but workers hold %s positions, working log %s" % (
                    mode, first, held, co.wtok))
            if co.stats["spec_hits"] < first - 8:
                errs.append("%s: speculation did not run (%d hits)" % (mode, co.stats["spec_hits"]))
            co.close()
        return not errs, "; ".join(errs) or "workers stop exactly at the end of the answer"
    finally:
        fl.close()


def test_guard_stage_one_stops_new_guesses():
    """A worker whose owner guard reports stage 1 (owner active) is not made to burn compute on
    guesses: no new guess while any primary is above stage 0; back at 0 they resume."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws, co = _chain(fl, L3, Cfg(spec=2, spec_adapt=False, hang_s=10), ctl=True)
        prompt = [4, 5, 6]
        ref = prompt + reference_generate(prompt, 80)
        co.draft = OracleDraft(ref, 0.5, seed=2)
        co.start(prompt)
        got = co.generate(15)
        g0 = co.stats["spec_guesses"]
        ws[1].ctl("report", stage=1)
        end = time.time() + 3
        while co.slices[1].primary.stage != 1 and time.time() < end:
            co.idle(0.02)
        got += co.generate(3)                       # what was guessed before the report drains
        g1 = co.stats["spec_guesses"]
        got += co.generate(25)
        g2 = co.stats["spec_guesses"]
        ws[1].ctl("report", stage=0)
        end = time.time() + 3
        while co.slices[1].primary.stage != 0 and time.time() < end:
            co.idle(0.02)
        got += co.generate(25)
        g3 = co.stats["spec_guesses"]
        ok = got == ref[3:71] and g0 > 5 and g2 == g1 and g3 > g2 + 5
        co.close()
        return ok, "guesses: %d before, %d during stage 1 (after drain), %d after it cleared" % (g0, g2 - g1, g3 - g2)
    finally:
        fl.close()


# --------------------------------------------------------------------------- failures
def test_kill_and_freeze_in_the_middle_of_speculation():
    """The last slice's link is slow, so the other slices are always ahead on guesses when a
    fault hits: kill -9 of the first slice with a cold spare (it replays guessed positions
    too), then a freeze of the middle slice with a hedging standby."""
    fl = Fleet(worker_args=["--grace-ms", "250", "--load-delay-ms", "20"])
    try:
        errs = []
        prompt = [2, 4, 6, 8]
        ref = prompt + reference_generate(prompt, 60)
        # (a) cold: no standbys, one spare
        ws, co = _chain(fl, L3, Cfg(spec=2, spec_adapt=False, detect_ms=200, hang_s=15, rejoin_s=0), spares=[None])
        co.draft = OracleDraft(ref, 0.7, seed=1)
        set_net(ws[2].addr, delay_ms=15)

        def kill0(tok, i, now):
            if i == 12:
                fl.kill(ws[0])
        co.start(prompt)
        got = co.generate(40, kill0)
        if got != ref[4:44] or co.stats["attaches"] < 4 or co.stats["spec_hits"] < 10:
            errs.append("cold recovery: tokens %s, stats %s" % (got == ref[4:44], co.stats))
        co.close()
        # (b) warm: shadows + hedging, freeze the middle primary while it works on a guess
        ws, co = _chain(fl, L3, Cfg(spec=2, spec_adapt=False, shadow=True, hedge=True, hedge_ms=20, detect_ms=8000,
                                    hang_s=15, rejoin_s=0), standbys=L3)
        co.draft = OracleDraft(ref, 0.7, seed=1)
        set_net(ws[2].addr, delay_ms=15)
        timers = []

        def stop1(tok, i, now):
            if i == 10:
                fl.signal(ws[1], signal.SIGSTOP)
                t = threading.Timer(3.0, fl.signal, (ws[1], signal.SIGCONT))
                t.start()
                timers.append(t)
        co.start(prompt)
        t0 = time.time()
        got = co.generate(40, stop1)        # frozen for 3 s, not dropped for 8: only a hedge gets past it
        took = time.time() - t0
        for t in timers:
            t.join()
        if got != ref[4:44] or co.stats["hedge_wins"] < 1 or took > 2.5:
            errs.append("freeze with hedging: tokens %s, %.1f s, stats %s" % (got == ref[4:44], took, co.stats))
        # standbys were only ever given released positions
        co.settle(5)
        st = co.worker_stats()
        over = [v["len"] for v in st.values() if v["role"] == "standby" and v["len"] > len(co.tokens)]
        if over:
            errs.append("a standby holds %s positions, only %d are released" % (over, len(co.tokens)))
        co.close()
        return not errs, "; ".join(errs) or "cold replay and hedged promotion both gave the reference tokens"
    finally:
        fl.close()


def test_coordinator_take_over_in_the_middle_of_speculation():
    """A second coordinator resumes from the first one's replicated state (released tokens and
    their input ids only) while the first still has guesses in flight.  The workers drop the
    guessed positions (their ids are not in the new coordinator's list), the answer continues
    unchanged, and the old coordinator is fenced."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws, co = _chain(fl, L3, Cfg(spec=3, spec_adapt=False, hang_s=10))
        prompt = [6, 1, 6]
        ref = prompt + reference_generate(prompt, 60)
        co.draft = OracleDraft(ref, 1.0)
        set_net(ws[2].addr, delay_ms=10)
        co.start(prompt)
        got = co.generate(12)
        ahead = len(co.wtok)
        st = co.state()
        clean = st["tokens"] == ref[:15] and len(st["iids"]) == 15
        co2 = Coordinator([], cfg=Cfg(spec=3, spec_adapt=False, hang_s=10), resume=st)
        co2.draft = OracleDraft(ref, 0.6, seed=4)
        got += co2.generate(30)
        fenced = False
        try:
            co.generate(3)
        except Superseded:
            fenced = True
        except Hang:
            pass
        ok = got == ref[3:45] and clean and ahead >= 1 and fenced
        co2.close()
        return ok, "old coordinator was %d guesses ahead; state held %d tokens; old one fenced: %s" % (
            ahead, len(st["tokens"]), fenced)
    finally:
        fl.close()


def test_start_and_rewind_discard_speculation():
    """Edits and new turns (the node layer's prefix reuse) while guesses are in flight."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        ws, co = _chain(fl, L3, Cfg(spec=3, spec_adapt=False, hang_s=10))
        toks = [5, 5, 2]
        co.start(toks)
        errs = []
        ora = co.draft = OracleDraft([], 0.6, seed=9)
        for step in range(8):
            ref = toks + reference_generate(toks, 12)
            ora.ref = ref
            got = co.generate(8)
            if got != ref[len(toks):len(toks) + 8]:
                errs.append("step %d: tokens differ" % step)
                break
            toks += got
            if step % 3 == 0:
                co.start([40 + step, 41])               # a new turn appended
                toks += [40 + step, 41]
            elif step % 3 == 1:
                co.rewind(5, 300 + step)                # an edit five tokens back
                toks = toks[:-5] + [300 + step]
            else:
                co.rewind(0, 200 + step)                # a forced token at the head
                toks += [200 + step]
            if co.wtok or co.tokens != toks:
                errs.append("step %d: speculative state survived the edit" % step)
        co.settle(5)
        held = [v["len"] for v in co.worker_stats().values()]
        if max(held) > len(toks):
            errs.append("workers hold %s positions of %d" % (held, len(toks)))
        co.close()
        return not errs, "; ".join(errs) or "8 edits / new turns with guesses in flight"
    finally:
        fl.close()


# --------------------------------------------------------------------------- protocol pieces
def test_worker_hints_follow_the_protocol():
    """Raw socket to one worker: a forward with dn/dnk gets its ordinary reply FIRST and then a
    hint; the head redoes a step when told the token was another one; a rollback trims it."""
    fl = Fleet(worker_args=["--grace-ms", "250"])
    try:
        w = fl.spawn((0, 12))
        sock = wire.connect(w.addr)
        sock.settimeout(10)
        errs = []

        def send(h, x=None):
            h = dict(h, sid="hint-test", tag=0, epoch=1)
            payload = b""
            if x is not None:
                meta, payload = wire.pack(np.asarray(x, dtype=np.int64))
                h.update(meta, kind="tokens")
            wire.send_msg(sock, h, payload)

        def recv(n):
            out = []
            while len(out) < n:
                rh, rp = wire.recv_msg(sock)
                if rh["t"] != "busy":
                    out.append((rh, bytes(rp)))
            return out
        send({"t": "sync", "iids": []})
        recv(1)
        eng = StandInEngine(None, 0, None)
        es = eng.new_session()
        toks = [5, 9, 2, 7]
        hid = eng.forward(es, eng.embed(toks), 0)
        # lens on the whole model == the real next-token ranking
        send({"t": "fwd", "pos": 0, "T": 4, "iids": [1, 2, 3, 4], "want": "argmax", "dn": 4, "dnk": "lens"}, toks)
        (o, op), (hh, _) = recv(2)
        top = spechelp.top_k_of(np.asarray(eng.unembed(hid[-1:]))[0], 4)[0].tolist()
        if o["t"] != "out" or hh["t"] != "hint" or hh["kind"] != "lens" or hh["at"] != 4 or hh["i1"] != 4 or hh["ids"] != top:
            errs.append("lens: %s then %s (want ids %s)" % (o["t"], hh, top))
        t4 = int(np.frombuffer(op, dtype=np.int64)[-1])
        # mtp: needs the tokens at the positions ("tok"); proposes index pos+2 given its own argmax
        send({"t": "rollback", "pos": 0})
        recv(1)
        send({"t": "fwd", "pos": 0, "T": 4, "iids": [1, 2, 3, 4], "want": "argmax", "dn": 3, "dnk": "mtp", "tok": toks}, toks)
        (o, _), (h1, _) = recv(2)
        eng.draft_feed(es, 0, hid[:3], toks[1:])
        want = eng.draft_next(es, 3, hid[3], t4, 3)[0].tolist()
        if h1.get("kind") != "mtp" or h1["at"] != 5 or h1["cand"] != t4 or h1["ids"] != want or h1["i1"] != 4:
            errs.append("mtp: %s (want at=5 cand=%d ids=%s)" % (h1, t4, want))
        # the coordinator sampled ANOTHER token at index 4: the next forward says so, the step is redone
        other = (t4 + 3) % 512
        send({"t": "fwd", "pos": 4, "T": 1, "iids": [5], "want": "argmax", "dn": 3, "dnk": "mtp", "tok": [other]}, [other])
        (o, op), (h2, _) = recv(2)
        t5 = int(np.frombuffer(op, dtype=np.int64)[-1])
        h4 = eng.forward(es, eng.embed([other]), 4)
        eng.draft_trim(es, 3)
        eng.draft_feed(es, 3, hid[3:4], [other])
        want = eng.draft_next(es, 4, h4[0], t5, 3)[0].tolist()
        if h2.get("at") != 6 or h2["cand"] != t5 or h2["ids"] != want:
            errs.append("mtp after a different sampled token: %s (want %s)" % (h2, want))
        # rollback to 3, forward position 3 again with a different token: the head follows
        send({"t": "rollback", "pos": 3})
        recv(1)
        send({"t": "fwd", "pos": 3, "T": 1, "iids": [9], "want": "argmax", "dn": 3, "dnk": "mtp", "tok": [11]}, [11])
        (o, op), (h3, _) = recv(2)
        t4b = int(np.frombuffer(op, dtype=np.int64)[-1])
        eng.rollback(es, 3)
        eng.draft_trim(es, 2)
        h3b = eng.forward(es, eng.embed([11]), 3)
        eng.draft_feed(es, 2, hid[2:3], [11])
        want = eng.draft_next(es, 3, h3b[0], t4b, 3)[0].tolist()
        if h3.get("at") != 5 or h3["ids"] != want:
            errs.append("mtp after rollback: %s (want %s)" % (h3, want))
        send({"t": "stats"})
        st = recv(1)[0][0]["stats"]
        if st.get("draft_errors"):
            errs.append("draft errors: %s" % st["draft_errors"])
        sock.close()
        return not errs, "; ".join(errs) or "reply first, then hint; head redone after another token and after rollback"
    finally:
        fl.close()


def test_drafts_and_timing_model():
    errs = []
    ref = list(range(100, 400))
    for p in (0.0, 0.5, 0.9, 1.0):
        d = OracleDraft(ref, p, seed=7)
        g = [d(i, ref[:i]) for i in range(300)]
        right = sum(a == b for a, b in zip(g, ref)) / 300.0
        if abs(right - p) > 0.08 or g != [OracleDraft(ref, p, seed=7)(i, ref[:i]) for i in range(300)]:
            errs.append("oracle p=%.1f gave %.2f or is not repeatable" % (p, right))
        if any(a != b and a != (b + 1) % 512 for a, b in zip(g, ref)):
            errs.append("oracle wrong guess is not reference+1")
    if OracleDraft(ref, 1.0)(999, []) is not None:
        errs.append("oracle guessed past its reference")
    ng = NGramDraft(3, 2)
    ctx = [1, 2, 3, 4, 9, 9, 1, 2, 3]
    if ng(9, ctx) != 4 or ng(2, ctx[:2]) is not None:
        errs.append("ngram: wrong continuation")
    ctx2 = [1, 2, 3, 7, 5, 1, 2, 3]                     # an edit: the table must not remember "4"
    if ng(8, ctx2) != 7:
        errs.append("ngram kept a continuation from before an edit")
    if FirstOf(lambda p, c: None, lambda p, c: 5)(0, []) != 5:
        errs.append("FirstOf")
    try:
        LocalModelDraft()(0, [])
        errs.append("LocalModelDraft without a model did not refuse")
    except NotImplementedError:
        pass
    rt2, rt3 = [8.0, 17.3], [8.0, 17.3, 17.3]
    for rt in (rt2, rt3):
        if abs(spec_model(rt, 0, 0.7) - sum(rt)) > 1e-6:
            errs.append("model: depth 0 is not the plain chain")
        if abs(spec_model(rt, len(rt) - 1, 1.0) - max(rt)) > 0.2:
            errs.append("model: all guesses right at full depth is not the slowest slice (%s)" % spec_model(rt, len(rt) - 1, 1.0))
        if abs(spec_model(rt, 1, 0.0, tokens=2000) - sum(rt)) > 0.2:
            errs.append("model: depth 1 with every guess wrong should cost the plain chain")
    for p in (0.5, 0.8):
        a, b = spec_model(rt2, 1, p, 0.3, tokens=6000), expected_ms(rt2, 1, p, 0.3)
        if abs(a - b) / b > 0.03:
            errs.append("model: 2 slices depth 1 p=%.1f simulated %.2f, closed form %.2f" % (p, a, b))
    be = break_even(rt2, 1, 0.3)
    if not 0.03 < be < 0.04:
        errs.append("break-even %.3f" % be)
    return not errs, "; ".join(errs) or "oracle, repeat table, fallback, model against closed form"


def test_refused_where_it_is_not_built():
    errs = []
    for kw in (dict(direct=True), dict(checkpoint=4)):
        try:
            Coordinator([], cfg=Cfg(spec=1, **kw))
            errs.append("accepted %s" % kw)
        except RuntimeError as e:
            if "speculation" not in str(e):
                errs.append("wrong refusal: %s" % e)
        except Exception as e:      # noqa
            errs.append("%r" % e)
    return not errs, "; ".join(errs) or "direct path and checkpoint holders refuse Cfg.spec in words"


def test_draft_tools_run_on_a_model_folder_without_mlx():
    """draft_diagnose.py (headers only) and draft_measure.py (against the numpy stand-in for
    mlx): both find the multi-token head of a fake model folder, write a numbers-only file,
    and say so when the head is not there."""
    import glob
    import json
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="swarm-draft-tools-")
    errs = []
    try:
        sys.path.insert(0, os.path.join(HERE, "engines", "fake_mlx"))
        from fake_model import make_fake_model
        sys.path.remove(os.path.join(HERE, "engines", "fake_mlx"))
        with_head = make_fake_model(os.path.join(tmp, "with"), "hybrid", mtp=True)
        without = make_fake_model(os.path.join(tmp, "without"), "hybrid")
        env = dict(os.environ, SWARM_RESULTS_DIR=os.path.join(tmp, "res"), PYTHONDONTWRITEBYTECODE="1")
        for folder, found in ((with_head, True), (without, False)):
            p = subprocess.run([sys.executable, os.path.join(HERE, "draft_diagnose.py"), "--model", folder],
                               env=env, capture_output=True, text=True, timeout=60)
            f = sorted(glob.glob(os.path.join(tmp, "res", "draft-diagnose-*.json")))
            rep = json.load(open(f[-1])) if f else {}
            if p.returncode or rep.get("verdict", {}).get("mtp_tensors_on_disk") is not found:
                errs.append("diagnose on %s: exit %d, verdict %s\n%s" % (os.path.basename(folder), p.returncode,
                                                                           rep.get("verdict"), p.stderr[-400:]))
            if found and (rep["verdict"]["mtp_tensors"] != 12 or rep["verdict"]["expected_names_missing"]
                          or "ON DISK in optiq/mtp.safetensors" not in p.stdout):
                errs.append("diagnose did not describe the head: %s" % rep.get("verdict"))
            for x in f:
                os.remove(x)
            p = subprocess.run([sys.executable, os.path.join(HERE, "draft_measure.py"), "--fake-mlx", "--model", folder,
                                "--tokens", "20", "--prompts", "1"], env=env, capture_output=True, text=True, timeout=120)
            f = sorted(glob.glob(os.path.join(tmp, "res", "draft-measure-*.json")))
            rep = json.load(open(f[-1])) if f else {}
            steps = {s["step"].split(":")[0]: s for s in rep.get("steps", [])}
            chat = (steps.get("chat") or {}).get("detail") or {}
            if p.returncode or rep.get("summary", {}).get("failed") != [] or not chat.get("lens"):
                errs.append("measure on %s: exit %d\n%s" % (os.path.basename(folder), p.returncode, (p.stdout + p.stderr)[-600:]))
            elif bool(chat.get("mtp")) is not found:
                errs.append("measure on %s: mtp scored=%s" % (os.path.basename(folder), bool(chat.get("mtp"))))
            blob = open(f[-1]).read() if f else ""
            if "sky" in blob or "Fibonacci" in blob or '"ids"' in blob:
                errs.append("the measurement file holds text or token ids")
            for x in f:
                os.remove(x)
        return not errs, "; ".join(errs) or "both tools: head found / reported missing, numbers-only files"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TESTS = [test_drafts_and_timing_model, test_refused_where_it_is_not_built, test_worker_hints_follow_the_protocol,
         test_draft_tools_run_on_a_model_folder_without_mlx,
         test_nothing_unconfirmed_is_released, test_stale_speculative_reply_is_never_accepted,
         test_no_step_past_a_stop_token_or_max_tokens, test_adaptive_switch_turns_speculation_off_and_on_again,
         test_guard_stage_one_stops_new_guesses, test_start_and_rewind_discard_speculation,
         test_kill_and_freeze_in_the_middle_of_speculation, test_coordinator_take_over_in_the_middle_of_speculation,
         test_hint_sources_under_faults, test_grid_depth_accuracy_sampling_standbys_under_faults]


def main():
    global QUICK
    args = sys.argv[1:]
    if args[:2] == ["--scenario", "stale"]:
        ok, st = _stale_scenario()
        sys.exit(0 if ok else 1)
    if "--quick" in args:
        QUICK = True
        args.remove("--quick")
    tests = [t for t in TESTS if not args or any(p in t.__name__ for p in args)]
    bad = 0
    t00 = time.time()
    for t in tests:
        t0 = time.time()
        try:
            ok, why = t()
        except Exception:
            import traceback
            ok, why = False, traceback.format_exc()
        bad += not ok
        print("%-4s %-62s %5.1fs  %s" % ("ok" if ok else "FAIL", t.__name__[5:], time.time() - t0, why), flush=True)
    print("%d of %d passed in %.0f s" % (len(tests) - bad, len(tests), time.time() - t00))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
