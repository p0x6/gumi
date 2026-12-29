#!/usr/bin/env python3
"""End-to-end tests of the beta: virtual Macs (separate processes, own home folders, real
mutual TLS on localhost) driven only through the commands a person types.

    python3 node/tests/run_tests.py             # everything (several minutes)
    python3 node/tests/run_tests.py --fast      # the subset wired into ./swarm test (under a minute)
    python3 node/tests/run_tests.py --only kill # tests whose name contains "kill"
    python3 node/tests/run_tests.py --list

What is NOT real here: the model (swarmchain's stand-in engine, and the MLX engine code
against the numpy fake of mlx), the owner guard's readings (a fixed, always-eligible source)
and the firewall (a switch that stops a virtual Mac from accepting connections).
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vmac                                                # noqa: E402
from vmac import World, Failed, MODEL                      # noqa: E402

import numpy as np                                         # noqa: E402
from swarmchain.engine import reference_generate, StandInEngine   # noqa: E402
from swarmchain import text as T                           # noqa: E402

TESTS = []
FAST = set()


def test(fast=False):
    def deco(fn):
        TESTS.append(fn)
        if fast:
            FAST.add(fn.__name__)
        return fn
    return deco


class Checks:
    def __init__(self, verbose):
        self.n = self.failed = 0
        self.verbose = verbose

    def ok(self, cond, what, detail=""):
        self.n += 1
        if cond:
            if self.verbose:
                print("    ok    %s" % what, flush=True)
        else:
            self.failed += 1
            print("    FAIL  %s%s" % (what, ("\n          " + str(detail).replace("\n", "\n          ")) if detail else ""),
                  flush=True)
        return bool(cond)


def prompt_ids(text):
    return list(text.encode()) + [10]          # the byte stand-in tokenizer: user text + newline


def ref_greedy(text, n, model=MODEL):
    return reference_generate(prompt_ids(text), n, model)


def ref_sampled(ids, n, temperature, top_p, seed, k, model=MODEL):
    """Single process, full logits; the sampler restricted to the same top-k the chain uses."""
    eng = StandInEngine(model, 0, None)
    s = eng.new_session()
    toks = list(ids)
    h = eng.forward(s, eng.embed(toks), 0)
    out = []
    for _ in range(n):
        tid, lg = T.top_k_of(np.asarray(eng.unembed(h[-1:]))[0], k)
        t = T.pick_token_top_k(tid, lg, temperature, top_p, seed, position=len(toks))
        out.append(t)
        toks.append(t)
        h = eng.forward(s, eng.embed([t]), len(toks) - 1)
    return out


def serving(n_macs=None, n_slices=None):
    def cond(st):
        if not st.get("serving"):
            return False
        if n_macs is not None and sum(1 for n in st["nodes"] if n["connected"]) != n_macs:
            return False
        if n_slices is not None and sum(1 for n in st["nodes"] for h in n["held"] if h["role"] == "primary") != n_slices:
            return False
        return True
    return cond


def layers_of(st, name, role="primary"):
    for n in st["nodes"]:
        if n["name"] == name:
            for h in n["held"]:
                if h["role"] == role:
                    return h["layers"]
    return None


def no_processes(c, where, pids, what):
    """where: a World (nothing of any Mac may run) or one VMac (nothing of that Mac)."""
    end = time.time() + 5
    while time.time() < end and any(vmac.pid_alive(p) for p in pids):
        time.sleep(0.1)
    left = [p for p in pids if vmac.pid_alive(p)]
    stray = vmac.processes_matching(where.root if isinstance(where, World) else where.home + "/")
    c.ok(not left and not stray, what, "still alive: %s\n%s" % (left, "\n".join(stray)))


# =========================================================================== M1
@test(fast=True)
def two_macs_join_up_chat(c):
    """init -> join -> up on two Macs (the second cannot accept connections, so it dials out:
    reverse attach) -> plan follows budgets -> one-shot chat equals the single-process reference
    -> second `up` refused -> Ctrl-C leaves nothing -> not-enough-memory message -> the Mac returns."""
    w = World()
    try:
        a = w.found("mac-a", 8000)
        a.up()
        b = w.join(a, "mac-b", 9000, firewall="refuse")
        c.ok(os.path.isfile(os.path.join(b.home, "net", json.load(open(os.path.join(b.home, "node.json")))["network"], "device.pem")),
             "join stored this Mac's key and certificate")
        b.up()
        st = w.wait_status(a, serving(2, 2), what="serving on two Macs")
        c.ok(layers_of(st, "mac-a") == [0, 6] and layers_of(st, "mac-b") == [6, 12],
             "automatic plan: first slice on the coordinator's Mac, cut 6/6 for budgets 8000/9000", st["plan"])
        nb = [n for n in st["nodes"] if n["name"] == "mac-b"][0]
        c.ok(nb["via"] == "it dialled in", "the firewalled Mac is attached by dialling out (reverse attach)", nb["via"])
        c.ok(nb["mem_offered"] == 9000 and nb["mem_used"] == 6000 and nb["rtt_ms"] is not None and nb["stage"] == 0,
             "status has memory used/offered, round trip and guard stage per Mac", nb)
        c.ok(st["secure"] is True, "links are mutual TLS by default")
        r = a.chat("hello swarm", "--temperature", 0, "--max-tokens", 40)
        c.ok(r.get("ids") == ref_greedy("hello swarm", 40), "one-shot chat (greedy) == single-process reference",
             r.get("error") or r.get("ids"))
        c.ok(r.get("prompt_ids") == prompt_ids("hello swarm") and r.get("completion_tokens") == 40 and r.get("tok_s"),
             "the answer comes with token counts and tokens/s")
        stb = b.status()
        c.ok(stb.get("serving") and len(stb["nodes"]) == 2, "`status` works from the other Mac too")
        r = b.chat("x", "--max-tokens", 3)
        c.ok("client role" in r.get("error", ""), "a worker-only Mac may not chat (no client role)", r)
        p = a.run("role", "mac-b", "worker,client")
        end = time.time() + 10
        while time.time() < end and "error" in r:
            time.sleep(0.3)
            r = b.chat("hello swarm", "--temperature", 0, "--max-tokens", 8)
        c.ok(p.returncode == 0 and r.get("ids") == ref_greedy("hello swarm", 8),
             "`role mac-b worker,client` lets it chat, without restarting anything", (p.stderr, r))
        p = a.run("up")
        c.ok(p.returncode == 5 and "already running" in p.stdout, "a second `up` in the same home is refused", p.stdout + p.stderr)
        pids = b.pids()
        c.ok(len(pids) == 3, "a node is the agent plus two worker processes", pids)
        rc = b.stop()
        c.ok(rc == 0, "Ctrl-C on a worker Mac exits cleanly", rc)
        no_processes(c, b, pids, "Ctrl-C leaves no process of that Mac behind (checked with ps)")
        st = w.wait_status(a, lambda s: not s["serving"] and "Not enough memory" in (s.get("problem") or ""), what="not serving")
        c.ok("4.6 kB is missing" in st["problem"] and "mac-a: offers 8.0 kB" in st["problem"],
             "not enough memory: says exactly how much is missing and what each Mac offers", st["problem"])
        r = a.chat("hello", "--temperature", 0, "--max-tokens", 5)
        c.ok("Not enough memory" in r.get("error", ""), "chat reports the same in plain words", r)
        code, body = a.http("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        c.ok(code == 503 and "Not enough memory" in body["error"]["message"], "the HTTP endpoint answers 503 with the reason", (code, body))
        b.up()
        st = w.wait_status(a, serving(2, 2), what="serving again after the Mac returned")
        r = a.chat("hello swarm", "--temperature", 0, "--max-tokens", 40)
        c.ok(r.get("ids") == ref_greedy("hello swarm", 40), "the returned Mac is used again and the answer is right")
        pids = a.pids() + b.pids()
        c.ok(a.stop() == 0 and "nothing is left running" in a.output(), "Ctrl-C on the coordinator exits cleanly")
        b.stop()
        no_processes(c, w, pids, "nothing is left running anywhere")
    finally:
        w.close()


@test(fast=True)
def firewalled_first_mac(c):
    """The FIRST Mac cannot accept connections: join falls back to listening, `admit` dials the
    joiner, and afterwards the coordinator dials the worker."""
    w = World()
    try:
        a = w.found("mac-a", 8000, firewall="refuse")
        a.up()
        b = w.mac("mac-b", 9000)
        j = b.popen("join", w.invite(a), "--name", "mac-b", "--port", b.port, "--wait", 40)
        lines = []
        addr = None
        end = time.time() + 30
        while time.time() < end and addr is None:
            line = j.stdout.readline()
            if not line:
                break
            lines.append(line)
            m = re.search(r"\./swarm admit (\S+)", line)
            if m:
                addr = m.group(1)
        c.ok(addr is not None and any("Could not reach the first Mac" in x for x in lines),
             "join says it cannot reach the first Mac and prints the admit command", "".join(lines))
        p = a.run("admit", addr or "127.0.0.1:1")
        c.ok(p.returncode == 0 and "Enrolled mac-b" in p.stdout, "`admit` on the first Mac enrols the waiting Mac", p.stdout + p.stderr)
        out, err = j.communicate(timeout=30)
        c.ok(j.returncode == 0 and "Joined network" in out, "the waiting join completes", out + err)
        b.up()
        st = w.wait_status(b, serving(2, 2), what="serving on two Macs")
        nb = [n for n in st["nodes"] if n["name"] == "mac-b"][0]
        c.ok(nb["via"] == "dialled out to it", "the coordinator dials the worker when it cannot be dialled itself", nb["via"])
        r = a.chat("firewall", "--temperature", 0, "--max-tokens", 30)
        c.ok(r.get("ids") == ref_greedy("firewall", 30), "chat through that layout == reference", r.get("error"))
        r = b.chat("x", "--max-tokens", 3)
        c.ok("cannot reach the coordinator" in r.get("error", "") and "on that Mac instead" in r["error"],
             "chat from the other Mac explains that the coordinator cannot be reached from there", r)
        c.ok(b.status().get("serving"), "`status` on the other Mac still works (the coordinator pushes it a copy)")
    finally:
        w.close()


@test(fast=True)
def firewall_on_both_sides(c):
    """Neither Mac can accept connections: a clear failure on both, in bounded time, no hang."""
    w = World()
    try:
        a = w.found("mac-a", 8000, firewall="refuse")
        a.up()
        b = w.mac("mac-b", 9000, firewall="refuse")
        t0 = time.time()
        p = b.run("join", w.invite(a), "--name", "mac-b", "--port", b.port, "--wait", 3, timeout=60)
        c.ok(p.returncode != 0 and "Neither Mac could reach the other" in p.stderr and time.time() - t0 < 30,
             "join gives up with a clear message", p.stdout + p.stderr)
        c.ok(not os.path.exists(os.path.join(b.home, "node.json")), "a failed join leaves the Mac not set up")
        p = a.run("admit", "127.0.0.1:%d" % b.port)
        c.ok(p.returncode != 0 and "cannot connect" in p.stderr and "firewall" in p.stderr,
             "admit says it cannot connect and why that might be", p.stderr)
    finally:
        w.close()


# =========================================================================== runner
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    tests = [t for t in TESTS if (not a.fast or t.__name__ in FAST) and (not a.only or a.only in t.__name__)]
    if a.list:
        for t in tests:
            print("%-34s %s" % (t.__name__, (t.__doc__ or "").strip().split("\n")[0]))
        return 0
    c = Checks(a.verbose)
    t_all = time.time()
    bad = []
    for t in tests:
        n0, f0, t0 = c.n, c.failed, time.time()
        print("== %s" % t.__name__, flush=True)
        try:
            t(c)
        except Exception as e:
            c.n += 1
            c.failed += 1
            print("    FAIL  %s stopped: %s\n%s" % (t.__name__, e, "" if isinstance(e, Failed) else traceback.format_exc()), flush=True)
        if c.failed > f0:
            bad.append(t.__name__)
        print("   %s  %d checks, %.1f s" % ("ok  " if c.failed == f0 else "FAIL", c.n - n0, time.time() - t0), flush=True)
    print("%d of %d checks passed in %d tests (%.0f s)%s" % (
        c.n - c.failed, c.n, len(tests), time.time() - t_all, "" if not bad else "; FAILED: " + ", ".join(bad)))
    return 1 if c.failed else 0


if __name__ == "__main__":
    sys.exit(main())
