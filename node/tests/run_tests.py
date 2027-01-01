#!/usr/bin/env python3
"""End-to-end tests of the beta: virtual Macs (separate processes, own home folders, real
mutual TLS on localhost) driven only through the commands a person types.

    python3 node/tests/run_tests.py             # everything (several minutes)
    python3 node/tests/run_tests.py --fast      # the subset wired into scripts/dev test (under a minute)
    python3 node/tests/run_tests.py --only kill # tests whose name contains "kill"
    python3 node/tests/run_tests.py --list

What is NOT real here: the model (gumichain's stand-in engine, and the MLX engine code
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
from gumichain.engine import reference_generate, StandInEngine   # noqa: E402
from gumichain import text as T                           # noqa: E402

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
        r = a.chat("hello gumi", "--temperature", 0, "--max-tokens", 40)
        c.ok(r.get("ids") == ref_greedy("hello gumi", 40), "one-shot chat (greedy) == single-process reference",
             r.get("error") or r.get("ids"))
        c.ok(r.get("prompt_ids") == prompt_ids("hello gumi") and r.get("completion_tokens") == 40 and r.get("tok_s"),
             "the answer comes with token counts and tokens/s")
        a.read_control()
        code, cst = a.ctl("GET", "/api/status")
        c.ok(code == 200 and cst["state"] == "serving" and cst["me"]["layers"] == [0, 6] and cst["nodes"][0]["role"] == "coordinator",
             "`up` also runs the local control server (control.json, /api/status)", cst.get("state_detail"))
        fr, tm = r.get("frames_per_token") or {}, r.get("timing") or []
        c.ok(fr.get("1") == [1.0, 1.0] and fr.get("0") == [1.0, 1.0],
             "exactly one request and one reply per token on each slice's connection (reverse-attached, mutual TLS)", fr)
        c.ok(len(tm) == 2 and tm[1]["name"] == "mac-b" and all(k in tm[1] for k in ("round_trip_ms", "engine_ms", "link_and_framing_ms")),
             "the answer comes with the per-slice split: round trip, model, link and framing", tm)
        p = a.run("chat", "hello gumi", "--temperature", 0, "--max-tokens", 10)
        saved = re.search(r"numbers saved in (\S+)", p.stderr)
        blob = open(saved.group(1)).read() if saved else ""
        c.ok("per token: mac-a (layers 0–6): round trip" in p.stderr and "link and framing" in p.stderr,
             "`chat` prints the split in one line after the answer", p.stderr)
        c.ok(saved and '"timing"' in blob and '"tok_s"' in blob and "hello" not in blob and '"ids"' not in blob and '"text"' not in blob,
             "the result file holds numbers only: no text, no token ids", blob[:300])
        stb = b.status()
        c.ok(stb.get("serving") and len(stb["nodes"]) == 2 and stb["last"]["timing"], "`status` works from the other Mac too, with the split")
        r = b.chat("x", "--max-tokens", 3)
        c.ok("client role" in r.get("error", ""), "a worker-only Mac may not chat (no client role)", r)
        p = a.run("role", "mac-b", "worker,client")
        end = time.time() + 10
        while time.time() < end and "error" in r:
            time.sleep(0.3)
            r = b.chat("hello gumi", "--temperature", 0, "--max-tokens", 8)
        c.ok(p.returncode == 0 and r.get("ids") == ref_greedy("hello gumi", 8),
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
        r = a.chat("hello gumi", "--temperature", 0, "--max-tokens", 40)
        c.ok(r.get("ids") == ref_greedy("hello gumi", 40), "the returned Mac is used again and the answer is right")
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
            m = re.search(r"gumi admit (\S+)", line)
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


@test()
def blackhole_firewall_times_out(c):
    """A firewall that silently drops (connections open, then nothing): join must time out by
    itself, fall back to listening, and still get in through `admit`."""
    w = World()
    try:
        a = w.found("mac-a", 8000, firewall="blackhole")
        a.up()
        b = w.mac("mac-b", 9000)
        t0 = time.time()
        j = b.popen("join", w.invite(a), "--name", "mac-b", "--port", b.port, "--wait", 60)
        addr = None
        while time.time() - t0 < 40 and addr is None:
            line = j.stdout.readline()
            if not line:
                break
            m = re.search(r"gumi admit (\S+)", line)
            if m:
                addr = m.group(1)
        c.ok(addr is not None, "join gives up on a silent first Mac by itself (%.0f s) and waits to be dialled" % (time.time() - t0))
        p = a.run("admit", addr or "127.0.0.1:1")
        out, err = j.communicate(timeout=30)
        c.ok(p.returncode == 0 and j.returncode == 0, "admit completes the join", p.stderr + err)
        b.up()
        st = w.wait_status(b, serving(2, 2), what="serving on two Macs")
        c.ok(a.chat("drop", "--temperature", 0, "--max-tokens", 20).get("ids") == ref_greedy("drop", 20),
             "the group works with the coordinator behind a silent firewall")
    finally:
        w.close()


@test(fast=True)
def three_macs_plan_and_spare(c):
    """Three Macs: two hold the model, the third becomes the warm spare of the riskier slice."""
    w = World()
    try:
        a = w.found("mac-a", 7000)
        a.up()
        b = w.join(a, "mac-b", 7000)
        cc = w.join(a, "mac-c", 7000)
        b.up()
        w.wait_connected(a, 2)                 # in this order, or mac-c may get mac-b's layers
        cc.up()
        st = w.wait_status(a, lambda s: serving(3, 2)(s) and layers_of(s, "mac-c", "spare"), what="two slices and a spare")
        c.ok(layers_of(st, "mac-a") == [0, 6] and layers_of(st, "mac-b") == [6, 12] and layers_of(st, "mac-c", "spare") == [6, 12],
             "plan: mac-a 0-6, mac-b 6-12, mac-c pre-loads mac-b's layers as warm spare", st["plan"])
        c.ok("warm spare for mac-b" in st["plan"], "the plan is printed in plain words", st["plan"])
        c.ok("plan: mac-a: layers 0–6 (6.0 kB) · mac-b: layers 6–12 (6.0 kB)" in a.output(), "`up` prints the plan", a.output()[-800:])
        r = a.chat("three macs", "--temperature", 0, "--max-tokens", 30)
        c.ok(r.get("ids") == ref_greedy("three macs", 30), "chat == reference", r.get("error"))
        p = a.run("devices")
        c.ok(p.returncode == 0 and p.stdout.count("connected now") == 2 and "coordinator" in p.stdout,
             "`devices` lists the members with roles and last seen", p.stdout + p.stderr)
    finally:
        w.close()


def api_chat(mac, messages, **kw):
    body = dict(messages=messages, gumi_return_ids=True, temperature=0, max_tokens=24, user="t1")
    body.update(kw)
    code, r = mac.http("POST", "/v1/chat/completions", body)
    if code != 200:
        raise Failed("HTTP %s: %s" % (code, r))
    return r


# =========================================================================== M2
@test(fast=True)
def multi_turn_prefix_reuse(c):
    """A second turn feeds only what is new; an edited history rolls back to the common prefix;
    every answer equals a single-process run on the same token ids."""
    w = World()
    try:
        a = w.found("mac-a", 8000)
        a.up()
        b = w.join(a, "mac-b", 9000)
        b.up()
        w.wait_status(a, serving(2, 2), what="serving")
        m1 = [{"role": "user", "content": "Tell me about groups."}]
        r1 = api_chat(a, m1)
        p1, g1 = r1["gumi"]["prompt_token_ids"], r1["gumi"]["token_ids"]
        c.ok(g1 == reference_generate(p1, 24, MODEL) and r1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
             "turn 1 == reference, nothing re-used")
        s1 = int(r1["gumi"]["worker_steps"]["0"])
        m2 = m1 + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
                   {"role": "user", "content": "And bees?"}]
        r2 = api_chat(a, m2)
        p2, g2 = r2["gumi"]["prompt_token_ids"], r2["gumi"]["token_ids"]
        cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
        c.ok(p2[:len(p1) + len(g1)] == p1 + g1, "turn 2's prompt begins with exactly the tokens the chain already holds")
        c.ok(cached == len(p1) + len(g1) - 1, "turn 2 re-uses everything already computed (%d of %d prompt tokens)" % (cached, len(p2)))
        s2 = int(r2["gumi"]["worker_steps"]["0"])
        new = len(p2) - cached + len(g2) - 1
        c.ok(s2 - s1 == new and new < len(p2),
             "the first slice's worker computed only the new positions in turn 2 (%d, not %d)" % (s2 - s1, len(p2) + len(g2) - 1))
        c.ok(g2 == reference_generate(p2, 24, MODEL), "turn 2 == reference on the same ids")
        # an edit early in the history: roll back to the common prefix
        m3 = [{"role": "user", "content": "Tell me about swans."}]
        r3 = api_chat(a, m3)
        p3 = r3["gumi"]["prompt_token_ids"]
        common = len(os.path.commonprefix([bytes(x % 256 for x in p3), bytes(x % 256 for x in p2)]))
        c.ok(r3["usage"]["prompt_tokens_details"]["cached_tokens"] == common and common < len(p3),
             "an edited conversation re-uses the common prefix only (%d tokens)" % common, r3["usage"])
        c.ok(r3["gumi"]["token_ids"] == reference_generate(p3, 24, MODEL), "the answer after a rollback == reference")
        r4 = api_chat(a, m3)
        c.ok(r4["gumi"]["token_ids"] == r3["gumi"]["token_ids"] and
             r4["usage"]["prompt_tokens_details"]["cached_tokens"] == len(p3),
             "asking the same again re-uses the whole prompt and gives the same answer", r4["usage"])
        # the interactive chat, driven through its standard input
        p = a.run("chat", "--temperature", 0, "--max-tokens", 12, "--system", "Be brief.",
                  input="first question\n/status\nsecond question\n/reset\nthird\n/nonsense\n/quit\n", timeout=60)
        reused = [int(x) for x in re.findall(r"of which (\d+) already in the chain", p.stdout)]
        c.ok(p.returncode == 0 and len(reused) == 3 and reused[1] > reused[0] and "tokens/s" in p.stdout,
             "interactive chat: three answers with tokens/s, the second turn re-uses the first", p.stdout[-1500:] + p.stderr[-500:])
        c.ok("(conversation cleared)" in p.stdout and "Serving" in p.stdout and "commands: /reset" in p.stdout,
             "interactive chat: /reset, /status and unknown commands behave")
    finally:
        w.close()


@test(fast=True)
def openai_endpoint(c):
    """The HTTP endpoint: models, non-stream, stream, usage, stop, errors, API key, busy, hang-up."""
    w = World(env={"GUMI_TEST_HOP_MS": "3"})
    try:
        a = w.found("mac-a", 20000)
        a.up_args = ["--api-key", "sekret"]
        a.up()
        w.wait_status(a, serving(1, 1), what="serving")
        H = {"Authorization": "Bearer sekret"}
        code, r = a.http("GET", "/v1/models")
        c.ok(code == 401 and r["error"]["code"] == "invalid_api_key", "without the API key: 401", (code, r))
        code, r = a.http("GET", "/v1/models", headers=H)
        mid = r["data"][0]["id"] if code == 200 else None
        c.ok(code == 200 and r["object"] == "list" and mid, "GET /v1/models lists the model", (code, r))
        a.stop()
        a.up_args = []
        a.up()
        w.wait_status(a, serving(1, 1), what="serving")
        msgs = [{"role": "user", "content": "Say something."}]
        code, r = a.http("POST", "/v1/chat/completions", dict(model=mid, messages=msgs, temperature=0, max_tokens=20,
                                                               gumi_return_ids=True))
        ok = code == 200 and r["object"] == "chat.completion" and r["choices"][0]["message"]["role"] == "assistant" \
            and r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 20 \
            and r["usage"]["total_tokens"] == r["usage"]["prompt_tokens"] + 20
        c.ok(ok, "non-streaming answer has the OpenAI shape, max_tokens honoured", (code, r))
        text = r["choices"][0]["message"]["content"] if code == 200 else ""
        ids = r["gumi"]["token_ids"] if code == 200 else []
        c.ok(ids == reference_generate(r["gumi"]["prompt_token_ids"], 20, MODEL), "temperature 0 == greedy reference")
        code, chunks, raw = a.sse(dict(messages=msgs, temperature=0, max_tokens=20, stream_options={"include_usage": True}))
        body = [x for x in chunks if x != "[DONE]"]
        streamed = "".join(x["choices"][0]["delta"].get("content", "") for x in body if x.get("choices"))
        fins = [x["choices"][0]["finish_reason"] for x in body if x.get("choices")]
        c.ok(code == 200 and chunks and chunks[-1] == "[DONE]" and body[0]["choices"][0]["delta"].get("role") == "assistant"
             and body[0]["object"] == "chat.completion.chunk", "streaming: SSE chunks, role first, [DONE] last", raw[:400])
        c.ok(streamed == text, "streaming: the pieces add up to the non-streaming text", (streamed, text))
        c.ok(fins.count("length") == 1 and fins[:-2].count(None) == len(fins[:-2]) and
             any(x.get("usage", {}).get("completion_tokens") == 20 for x in body),
             "streaming: one finish_reason, usage chunk when asked for", fins)
        # stop strings: cut the text at the first occurrence
        stop = text[6:9]
        code, r = a.http("POST", "/v1/chat/completions", dict(messages=msgs, temperature=0, max_tokens=20, stop=[stop]))
        c.ok(code == 200 and r["choices"][0]["message"]["content"] == text[:text.find(stop)] and
             r["choices"][0]["finish_reason"] == "stop", "`stop` cuts the answer before the stop string", (r, text, stop))
        # seed: same seed same answer, different seed different answer (temperature > 0)
        q = dict(messages=msgs, temperature=1.0, top_p=0.9, max_tokens=30, gumi_return_ids=True)
        x1 = a.http("POST", "/v1/chat/completions", dict(q, seed=11))[1]
        x2 = a.http("POST", "/v1/chat/completions", dict(q, seed=11))[1]
        x3 = a.http("POST", "/v1/chat/completions", dict(q, seed=12))[1]
        if "gumi" not in x1:
            raise Failed("sampled request failed: %s" % (x1,))
        c.ok(x1["gumi"]["token_ids"] == x2["gumi"]["token_ids"] != x3["gumi"]["token_ids"],
             "`seed`: same seed, same answer; another seed, another answer")
        c.ok(x1["gumi"]["token_ids"] == ref_sampled(x1["gumi"]["prompt_token_ids"], 30, 1.0, 0.9, 11, 64),
             "sampled answer == the reference sampler restricted to the same top-64")
        # errors
        code, r = a.http("POST", "/v1/chat/completions", b"{not json")
        c.ok(code == 400 and "JSON" in r["error"]["message"], "bad JSON: 400", (code, r))
        code, r = a.http("POST", "/v1/chat/completions", {"model": mid})
        c.ok(code == 400 and "messages" in r["error"]["message"], "no messages: 400", (code, r))
        code, r = a.http("POST", "/v1/chat/completions", dict(messages=msgs, n=2))
        c.ok(code == 400, "n=2: 400 that says it is not supported", (code, r))
        code, r = a.http("POST", "/v1/chat/completions", dict(messages=msgs, temperature=9))
        c.ok(code == 400 and "temperature" in r["error"]["message"], "temperature out of range: 400", (code, r))
        code, r = a.http("GET", "/v1/nothing")
        c.ok(code == 404, "unknown path: 404", (code, r))
        code, r = a.http("GET", "/health")
        c.ok(code == 200 and r["serving"] is True, "/health", (code, r))
        # a client that hangs up mid-stream: the generation stops, the group is free again
        t0 = time.time()
        code, chunks, raw = a.sse(dict(messages=msgs, temperature=0, max_tokens=3000), hangup_after=12)
        st = w.wait_status(a, lambda s: not s["busy"], timeout=8, what="idle after the client hung up")
        c.ok(st["last"]["tokens"] < 1500 and time.time() - t0 < 12,
             "a client that disconnects mid-stream stops the generation (%d of 3000 tokens were made)" % st["last"]["tokens"])
        # four at a time, four more wait: beyond that -> 429
        res = []

        def one(i):
            res.append(a.http("POST", "/v1/chat/completions", dict(messages=msgs, temperature=0, max_tokens=150,
                                                                   user="u%d" % i))[0])
        ths = [threading.Thread(target=one, args=(i,)) for i in range(14)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(90)
        c.ok(res.count(200) >= 8 and res.count(429) >= 1 and res.count(200) + res.count(429) == 14,
             "fourteen at once: four are answered together, four wait, the overflow gets 429", sorted(res))
        st = a.status()["conversations"]
        c.ok(st["peak_active"] == 4 and st["active"] == 0 and st["kept"] <= st["max_kept"],
             "never more than 4 at once; afterwards no more conversations are kept than allowed", st)
    finally:
        w.close()


# =========================================================================== several conversations at once
def together(fns):
    """Run the callables at the same moment; -> their results in order (an exception is a result)."""
    out = [None] * len(fns)
    go = threading.Event()

    def run(i, fn):
        go.wait()
        try:
            out[i] = fn()
        except Exception as e:
            out[i] = e
    ths = [threading.Thread(target=run, args=(i, fn)) for i, fn in enumerate(fns)]
    for t in ths:
        t.start()
    go.set()
    for t in ths:
        t.join(180)
    return out


@test(fast=True)
def concurrent_conversations(c):
    """Four conversations interleaved through two Macs: each answer equals its solo run (greedy
    and sampled), so nothing of one conversation entered another; follow-ups re-use each
    conversation's own state; conversations without an id are told apart by their prefix; idle
    state is forgotten least-recently-used first when more are kept than allowed."""
    w = World()
    try:
        a = w.found("mac-a", 8000, GUMI_MAX_KEPT_CONVERSATIONS=5)
        a.up()
        b = w.join(a, "mac-b", 9000, GUMI_TEST_COMPUTE_MS=2)     # a slow second slice: the answers must overlap
        b.up()
        w.wait_status(a, serving(2, 2), what="serving")
        qs = ["Tell me about groups.", "What is a bee?", "Count to ten slowly.", "Why is the sky blue?"]
        seeds = [None, 5, None, 9]

        def ask(i, msgs, n=40):
            kw = dict(max_tokens=n, user="u%d" % i)
            if seeds[i] is not None:
                kw.update(temperature=1.0, top_p=0.9, seed=seeds[i])
            return api_chat(a, msgs, **kw)

        def solo(i, r, n=40):
            p = r["gumi"]["prompt_token_ids"]
            return reference_generate(p, n, MODEL) if seeds[i] is None else ref_sampled(p, n, 1.0, 0.9, seeds[i], 64)
        m = [[{"role": "user", "content": q}] for q in qs]
        r1 = together([lambda i=i: ask(i, m[i]) for i in range(4)])
        bad = [x for x in r1 if isinstance(x, Exception)]
        if bad:
            raise Failed("a concurrent request failed: %s" % bad[0])
        c.ok(all(r1[i]["gumi"]["token_ids"] == solo(i, r1[i]) for i in range(4)),
             "four interleaved conversations (two greedy, two sampled): every answer == its solo run")
        c.ok(max(r["gumi"]["concurrent"] for r in r1) >= 3 and len({r["gumi"]["conversation"] for r in r1}) == 4,
             "they really ran at the same time, each in a conversation of its own",
             [(r["gumi"]["conversation"], r["gumi"]["concurrent"]) for r in r1])
        # second turns, again all at once: each continues from its OWN state
        m2 = [m[i] + [{"role": "assistant", "content": r1[i]["choices"][0]["message"]["content"]},
                      {"role": "user", "content": "And then? (%d)" % i}] for i in range(4)]
        r2 = together([lambda i=i: ask(i, m2[i]) for i in range(4)])
        if any(isinstance(x, Exception) for x in r2):
            raise Failed("a concurrent follow-up failed: %s" % [x for x in r2 if isinstance(x, Exception)][0])
        ok_reuse = all(r2[i]["usage"]["prompt_tokens_details"]["cached_tokens"] ==
                       len(r1[i]["gumi"]["prompt_token_ids"]) + len(r1[i]["gumi"]["token_ids"]) - 1 for i in range(4))
        c.ok(ok_reuse and all(r2[i]["gumi"]["conversation"] == r1[i]["gumi"]["conversation"] for i in range(4)),
             "interleaved follow-ups: each re-uses everything its own conversation had computed")
        c.ok(all(r2[i]["gumi"]["token_ids"] == solo(i, r2[i]) for i in range(4)),
             "interleaved follow-ups: every answer == its solo run on the same ids")
        st = a.status()["conversations"]
        c.ok(st["kept"] == 4 and st["active"] == 0 and st["max_active"] == 4 and
             all(x["state_bytes_est"] == st["per_conversation_bytes"] + st["per_token_bytes"] * x["tokens"] and
                 x["state_bytes_measured"] > 0 and x["session"] for x in st["list"]) and
             st["state_bytes_est"] == sum(x["state_bytes_est"] for x in st["list"]),
             "status lists the kept conversations with tokens and state size (estimate and measured), never text", st)
        c.ok("gumi" not in json.dumps(st).lower() and "u0" not in json.dumps(st),
             "status does not carry prompts or the session ids clients chose")
        # the same session id twice at once: one after the other, in the same conversation
        rr = together([lambda: ask(0, m[0]), lambda: ask(0, m[0])])
        c.ok(not any(isinstance(x, Exception) for x in rr) and rr[0]["gumi"]["conversation"] == rr[1]["gumi"]["conversation"]
             and rr[0]["gumi"]["token_ids"] == rr[1]["gumi"]["token_ids"] == r1[0]["gumi"]["token_ids"],
             "two requests with one session id are answered in turn by the same conversation")
        # no ids: told apart by content
        def anon(msgs, **kw):
            body = dict(messages=msgs, gumi_return_ids=True, temperature=0, max_tokens=20)
            body.update(kw)
            code, r = a.http("POST", "/v1/chat/completions", body)
            if code != 200:
                raise Failed("HTTP %s: %s" % (code, r))
            return r
        x1 = anon([{"role": "user", "content": "Alpha question, quite long."}])
        y1 = anon([{"role": "user", "content": "Something else entirely."}])
        c.ok(x1["gumi"]["conversation"] != y1["gumi"]["conversation"],
             "without ids: an unrelated request gets a conversation of its own instead of rolling another back")
        x2 = anon([{"role": "user", "content": "Alpha question, quite long."},
                   {"role": "assistant", "content": x1["choices"][0]["message"]["content"]},
                   {"role": "user", "content": "more"}])
        c.ok(x2["gumi"]["conversation"] == x1["gumi"]["conversation"] and
             x2["usage"]["prompt_tokens_details"]["cached_tokens"] ==
             len(x1["gumi"]["prompt_token_ids"]) + len(x1["gumi"]["token_ids"]) - 1,
             "without ids: a follow-up finds its conversation and re-uses all of it", x2["usage"])
        x3 = anon([{"role": "user", "content": "Something else entirely."}])
        c.ok(x3["gumi"]["conversation"] == y1["gumi"]["conversation"] and
             x3["usage"]["prompt_tokens_details"]["cached_tokens"] == len(y1["gumi"]["prompt_token_ids"]),
             "without ids: the same question again goes to the conversation with the longest common prefix")
        st = a.status()["conversations"]
        c.ok(st["kept"] <= 5 and st["evicted"] >= 1,
             "more conversations than may be kept: the least recently used idle ones were forgotten", st)
        code, r = a.http("POST", "/v1/chat/completions", dict(messages=m[3], temperature=0, max_tokens=5),
                         headers={"X-Gumi-Session": "hdr"})
        code2, r2b = a.http("POST", "/v1/chat/completions", dict(messages=m[3], temperature=0, max_tokens=5),
                            headers={"X-Gumi-Session": "hdr"})
        c.ok(code == 200 and code2 == 200 and r2b["gumi"]["conversation"] == r["gumi"]["conversation"] and
             r2b["usage"]["prompt_tokens_details"]["cached_tokens"] > 0,
             "the X-Gumi-Session header names a conversation too", (code, code2))
    finally:
        w.close()


def concurrent_streams(mac, prompts, n_tokens, after, action):
    """Several streamed greedy answers at once; action() runs once, when the first of them has
    shown `after` chunks.  -> list of dicts like stream_and's."""
    fired = []

    def one(i):
        def on_chunk(obj, n):
            if n == after and not fired:
                fired.append(1)
                threading.Thread(target=action, daemon=True).start()
        body = dict(messages=[{"role": "user", "content": prompts[i]}], temperature=0, max_tokens=n_tokens,
                    gumi_return_ids=True, user="s%d" % i)
        code, chunks, raw = mac.sse(body, timeout=150, on_chunk=on_chunk)
        err = next((x["error"]["message"] for x in chunks if isinstance(x, dict) and "error" in x), None)
        if code != 200:
            err = raw
        sw = next((x["gumi"] for x in chunks if isinstance(x, dict) and "gumi" in x), None)
        notes = [l[2:].strip() for l in raw.splitlines() if l.startswith(": ")]
        return dict(ids=sw and sw.get("token_ids"), err=err, rec=sw and sw.get("recoveries"),
                    prompt=sw and sw.get("prompt_token_ids"), notes=notes)
    return together([lambda i=i: one(i) for i in range(len(prompts))])


@test()
def concurrent_conversations_survive_a_mac_leaving(c):
    """Three conversations in flight when a Mac is killed: with no spare the model is laid out
    again ONCE and all three continue to exactly their solo answers; when the Macs that remain
    cannot hold the model all three stop with the message; with a spare all three carry on."""
    prompts = ["Tell me a long story.", "Explain bees in detail.", "List many numbers."]
    w = World()
    try:
        a, b, cc = three(w, "none")
        for m_ in (b, cc):
            m_.extra_env["GUMI_TEST_COMPUTE_MS"] = "1"
        st = w.wait_status(a, serving(3, 2), what="serving on two of three Macs")
        victim = b if layers_of(st, "mac-b") else cc
        mark = len(a.output())
        rs = concurrent_streams(a, prompts, 220, 30, victim.kill)
        if any(isinstance(x, Exception) for x in rs):
            raise Failed("a stream failed: %s" % [x for x in rs if isinstance(x, Exception)][0])
        c.ok(all(r["err"] is None and r["ids"] == reference_generate(r["prompt"], 220, MODEL) for r in rs),
             "a Mac killed under three conversations (no spare): all three finish with their solo answers",
             [(r["err"], r["rec"]) for r in rs])
        log = a.output()[mark:]
        c.ok(log.count("re-plan: ") == 1 and sum(1 for r in rs if r["rec"]) == 3,
             "the model was laid out again exactly once, and every conversation resumed on it",
             (log.count("re-plan: "), [r["rec"] for r in rs]))
        c.ok(sum(1 for r in rs if any("A Mac left" in n for n in r["notes"])) == 1 and
             sum(1 for r in rs if any("laid out again" in n for n in r["notes"])) == 2,
             "one conversation announces the re-plan, the others say they are replaying on it",
             [r["notes"] for r in rs])
        # now the remaining two cannot hold it once another leaves
        st = w.wait_status(a, serving(2, 2), timeout=25, what="serving on the two that remain")
        other = cc if victim is b else b
        rs = concurrent_streams(a, prompts, 400, 30, other.kill)
        c.ok(all(not isinstance(r, Exception) and r["err"] and "Not enough memory" in r["err"] for r in rs),
             "when what remains cannot hold the model, every conversation in flight stops with the reason",
             [r if isinstance(r, Exception) else r["err"] for r in rs])
        st = w.wait_status(a, lambda s: s["conversations"]["active"] == 0, timeout=15, what="no conversation left active")
        c.ok(st["serving"] is False and st["conversations"]["waiting"] == 0, "nothing is left running or waiting", st["conversations"])
    finally:
        w.close()
    w = World()
    try:
        a, b, cc = three(w, "spare")
        st = w.wait_status(a, lambda s: serving(3, 2)(s) and any(h["role"] == "spare" for n in s["nodes"] for h in n["held"]),
                           timeout=30, what="serving with a warm spare")
        victim = b if layers_of(st, "mac-b") else cc
        for m_ in (b, cc):
            m_.extra_env["GUMI_TEST_COMPUTE_MS"] = "1"
        mark = len(a.output())
        rs = concurrent_streams(a, prompts, 200, 30, victim.kill)
        if any(isinstance(x, Exception) for x in rs):
            raise Failed("a stream failed: %s" % [x for x in rs if isinstance(x, Exception)][0])
        c.ok(all(r["err"] is None and r["ids"] == reference_generate(r["prompt"], 200, MODEL) for r in rs),
             "a Mac killed under three conversations (warm spare): all three finish with their solo answers",
             [(r["err"], r["rec"]) for r in rs])
        c.ok("re-plan: " not in a.output()[mark:] and not any(r["rec"] for r in rs),
             "the spare took over inside every conversation's chain: no re-plan, no reload",
             a.output()[mark:][-800:])
    finally:
        w.close()



@test()
def concurrency_throughput_with_real_timings(c):
    """The idle-time argument, measured: with 8 ms of compute per slice and 4.65 ms each way on
    the link (the real Macs' numbers) four conversations give well over twice the tokens/s of
    one, and they are served evenly."""
    import bench_concurrency as B
    rows = B.measure(2, [1, 4], 60, say=lambda s: None)
    one, four = rows[0], rows[1]
    c.ok(four["aggregate_tok_s"] >= 2.2 * one["aggregate_tok_s"],
         "2 Macs: 4 conversations give %.1f tok/s against %.1f for one (ideal %.1f / %.1f)" % (
             four["aggregate_tok_s"], one["aggregate_tok_s"], four["ideal_tok_s"], one["ideal_tok_s"]), rows)
    c.ok(four["slowest_tok_s"] >= 0.85 * four["fastest_tok_s"],
         "the four are served evenly (slowest %.1f, fastest %.1f tok/s)" % (four["slowest_tok_s"], four["fastest_tok_s"]))
    c.ok(one["aggregate_tok_s"] >= 0.75 * one["ideal_tok_s"],
         "one conversation alone is within 25%% of what the injected timings allow (%.1f of %.1f tok/s)" % (
             one["aggregate_tok_s"], one["ideal_tok_s"]))


# =========================================================================== the fastest link
IFCONFIG_SAMPLE = """lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tether a0:b1:c2:d3:e4:f5
\tinet 192.168.1.10 netmask 0xffffff00 broadcast 192.168.1.255
\tstatus: active
en1: flags=8963<UP,BROADCAST,SMART,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500
\tstatus: active
en5: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.0.0.7 netmask 0xffffff00 broadcast 10.0.0.255
\tstatus: active
en6: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.9.9.9 netmask 0xffffff00 broadcast 10.9.9.255
\tstatus: inactive
awdl0: flags=8943<UP,BROADCAST,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500
\tinet 169.254.77.1 netmask 0xffff0000
\tstatus: active
bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 169.254.12.7 netmask 0xffff0000 broadcast 169.254.255.255
\tmember: en1 flags=3<LEARNING,DISCOVER>
\tstatus: active
"""
PORTS_SAMPLE = """
Hardware Port: Wi-Fi
Device: en0
Ethernet Address: a0:b1:c2:d3:e4:f5

Hardware Port: Thunderbolt 1
Device: en1
Ethernet Address: 36:aa:bb:cc:dd:01

Hardware Port: USB 10/100/1000 LAN
Device: en5
Ethernet Address: 00:e0:4c:68:00:01

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: 36:aa:bb:cc:dd:01
"""


def set_ifaces(mac, spec):
    tmp = os.path.join(mac.home, "test-ifaces.tmp")
    with open(tmp, "w") as f:
        f.write(spec)
    os.replace(tmp, os.path.join(mac.home, "test-ifaces"))


def node_of(st, name):
    return [n for n in st["nodes"] if n["name"] == name][0]


@test()
def links_and_paths(c):
    """Interface kinds from (sample) macOS command output; two virtual Macs with a slow and a
    fast link: the fast one is found by measuring, used for the chain's connections without
    losing the conversation, and when it disappears in the middle of an answer the answer goes
    on over the slow one; a firewalled Mac's paths are measured the other way round; the
    planner prefers the Mac behind the faster link."""
    from guminode import links as LK, plan as P
    from guminode.model import Layout
    got = {i["addr"]: i["kind"] for i in LK.from_text(IFCONFIG_SAMPLE, PORTS_SAMPLE)}
    c.ok(got == {"192.168.1.10": "wifi", "10.0.0.7": "ethernet", "169.254.12.7": "thunderbolt"},
         "sample ifconfig + networksetup text: Wi-Fi, Ethernet and the Thunderbolt Bridge are told apart; "
         "loopback, AWDL and inactive interfaces are left out", got)
    got = {i["addr"]: i["kind"] for i in LK.from_text(IFCONFIG_SAMPLE, "")}
    c.ok(got["169.254.12.7"] == "thunderbolt" and got["192.168.1.10"] == "other" and LK.from_text("garbage\n\x00", "??") == [],
         "without networksetup the bridge with a self-assigned address is still called Thunderbolt; nonsense gives nothing", got)
    c.ok(LK.describe("thunderbolt", 0.42) == "Thunderbolt 0.4 ms" and LK.describe("wifi", 9.31) == "Wi-Fi 9.3 ms", "labels")
    c.ok(LK.hardware_kinds(PORTS_SAMPLE) == ["ethernet", "thunderbolt", "wifi"], "which ports a Mac has (sample networksetup text)")
    # the planner: same number of Macs, the faster link wins when it is clearly faster
    lay = Layout([1000] * 12)
    V = lambda i, b, rtt, local=False: P.NodeView(i, i, b, local=local, rtt_ms=rtt)      # noqa: E731
    pl = P.make_plan(lay, [V("a", 7000, 0, True), V("b", 9000, 9.3), V("c", 7000, 0.4)])
    c.ok(pl.nodes() == ["a", "c"] and pl.link_ms == 0.4, "planner: of two Macs that fit, the one behind the faster link", (pl.text(), pl.link_ms))
    pl2 = P.make_plan(lay, [V("a", 7000, 0, True), V("b", 9000, 9.3), V("c", 3000, 0.4)])
    c.ok(pl2.nodes() == ["a", "b"] and pl2.link_ms == 9.3, "planner: memory still comes first (the fast Mac is too small)", pl2.text())
    pl3 = P.make_plan(lay, [V("a", 7000, 0, True), V("b", 9000, 9.3), V("c", 7000, 8.9)])
    c.ok(pl3.nodes() == ["a", "b"], "planner: links that measure about the same do not change the choice", pl3.text())
    keep = P.make_plan(lay, [V("a", 7000, 0, True), V("b", 9000, 9.3)], redundancy="none")
    pl4 = P.make_plan(lay, [V("a", 7000, 0, True), V("b", 9000, 9.3), V("c", 7000, 0.4)], keep=keep, redundancy="none")
    pl5 = P.make_plan(lay, [V("a", 7000, 0, True), V("b", 9000, 9.3), V("c", 7000, 8.9)], keep=keep, redundancy="none")
    c.ok(pl4.nodes() == ["a", "c"] and P.better(pl4, keep, "a") and pl5.nodes() == ["a", "b"] and not P.better(pl5, keep, "a"),
         "planner: a plan in force gives way to one over a clearly faster link (at an idle moment)", pl4.text())
    w = World()
    try:
        env = dict(GUMI_PROBE_S=1.0, GUMI_IFACE_S=0.3)
        delays = "127.0.2.=0.2,127.0.1.=4.0,127.0.0.=4.0"
        a = w.found("mac-a", 8000, GUMI_TEST_HWPORTS="thunderbolt,wifi", **env)
        set_ifaces(a, "127.0.1.1=wifi")
        a.up()
        b = w.join(a, "mac-b", 9000, GUMI_TEST_ADDR_MS=delays, GUMI_TEST_COMPUTE_MS=1, GUMI_TEST_HWPORTS="thunderbolt,wifi", **env)
        set_ifaces(b, "127.0.1.2=wifi")
        b.up()
        cc = w.join(a, "mac-c", 2000, firewall="refuse", GUMI_TEST_ADDR_MS=delays, **env)
        set_ifaces(cc, "127.0.1.3=wifi,127.0.2.3=thunderbolt")
        cc.up()
        st = w.wait_status(a, lambda s: serving(3, 2)(s) and node_of(s, "mac-b")["path"]["measured"]
                           and node_of(s, "mac-c")["path"]["measured"], what="serving, paths measured")
        pb, pc = node_of(st, "mac-b")["path"], node_of(st, "mac-c")["path"]
        c.ok(pb["kind"] == "wifi" and any(x["ok"] and x["mode"] == "out" for x in pb["candidates"]) and 7.0 < pb["rtt_ms"] < 14 and pb["worst_ms"] >= pb["rtt_ms"]
             and pb["text"].startswith("Wi-Fi "), "with only Wi-Fi the measured path is Wi-Fi, about 8 ms (median and worst)", pb)
        c.ok(pc["mode"] == "in" and pc["via"] == "127.0.1.1" and pc["kind"] == "wifi" and
             any(not x["ok"] and x["mode"] == "out" for x in pc["candidates"]),
             "a Mac that cannot accept connections is measured over connections it opens to the coordinator", pc)
        c.ok(node_of(st, "mac-a")["path"]["kind"] == "loopback" and node_of(st, "mac-b")["ifaces"] == [
            {"addr": "127.0.1.2", "ifname": "test", "kind": "wifi"}], "status carries each Mac's interfaces and the coordinator's own path")
        m1 = [{"role": "user", "content": "Tell me about links."}]
        r1 = api_chat(a, m1, max_tokens=30)
        rt1 = r1["gumi"]["timing"][1]["round_trip_ms"]
        c.ok(r1["gumi"]["token_ids"] == reference_generate(r1["gumi"]["prompt_token_ids"], 30, MODEL) and rt1 > 8.0,
             "over Wi-Fi the second slice's round trip includes the link (%.1f ms)" % rt1)
        a.wait_log("Hint: mac-b is reached over Wi-Fi", 10)
        st = a.status()
        c.ok(len(st["hints"]) == 1 and "Thunderbolt cable" in st["hints"][0]["text"] and "mac-b" in st["hints"][0]["text"]
             and "tokens/s" in st["hints"][0]["text"] and a.output().count("Hint: mac-b is reached over Wi-Fi") == 1,
             "both Macs have Thunderbolt ports and the link in use is Wi-Fi: `up` says once what a cable would gain", st["hints"])
        # the cable is plugged in: both ends get a second interface
        set_ifaces(a, "127.0.1.1=wifi,127.0.2.1=thunderbolt")
        set_ifaces(b, "127.0.1.2=wifi,127.0.2.2=thunderbolt")
        st = w.wait_status(a, lambda s: node_of(s, "mac-b")["path"]["kind"] == "thunderbolt" and
                           any("faster path" in e[1] for e in s["events"]), timeout=15, what="the Thunderbolt path chosen and connections moved")
        pb = node_of(st, "mac-b")["path"]
        c.ok(pb["rtt_ms"] < 3.0 and pb["text"].startswith("Thunderbolt ") and len([x for x in pb["candidates"] if x["ok"]]) >= 2,
             "a new interface is measured within seconds and the faster path is chosen (%s)" % pb["text"], pb)
        st = w.wait_status(a, lambda s: node_of(s, "mac-c")["path"]["kind"] == "thunderbolt", timeout=10, what="mac-c on Thunderbolt too")
        c.ok(node_of(st, "mac-c")["path"]["via"] == "127.0.2.1", "the firewalled Mac now dials the coordinator's Thunderbolt address")
        m2 = m1 + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}, {"role": "user", "content": "more"}]
        r2 = api_chat(a, m2, max_tokens=30)
        rt2 = r2["gumi"]["timing"][1]["round_trip_ms"]
        c.ok(r2["gumi"]["conversation"] == r1["gumi"]["conversation"] and
             r2["usage"]["prompt_tokens_details"]["cached_tokens"] == len(r1["gumi"]["prompt_token_ids"]) + 29 and
             r2["gumi"]["token_ids"] == reference_generate(r2["gumi"]["prompt_token_ids"], 30, MODEL),
             "the conversation moved to the new path between answers with all of its state", r2["usage"])
        c.ok(rt2 < rt1 - 5.0, "the same slice's round trip dropped from %.1f to %.1f ms" % (rt1, rt2))
        # the cable is pulled in the middle of an answer
        mark = len(a.output())

        def pull():
            set_ifaces(a, "127.0.1.1=wifi")
            set_ifaces(b, "127.0.1.2=wifi")
        r = stream_and(a, 250, 40, pull, prompt="A long answer please.")
        c.ok(r["err"] is None and r["ids"] == reference_generate(r["prompt"], 250, MODEL),
             "the fast link disappears mid-answer: the answer continues and equals the reference", (r["err"], r["notes"]))
        log = a.output()[mark:]
        c.ok("re-plan" not in log and not r["rec"] and "using Wi-Fi" in log and "was Thunderbolt" in log,
             "no re-plan and no reload: the chain fell back to the Wi-Fi path by itself", log[-600:])
        st = w.wait_status(a, lambda s: node_of(s, "mac-b")["path"]["kind"] == "wifi" and s["serving"], timeout=10, what="back on Wi-Fi")
        r3 = api_chat(a, m1, max_tokens=10, user="after")
        c.ok(r3["gumi"]["timing"][1]["round_trip_ms"] > 8.0 and st["link_ms_per_token"] is not None,
             "afterwards answers run over Wi-Fi again (%.1f ms per round trip)" % r3["gumi"]["timing"][1]["round_trip_ms"])
    finally:
        w.close()



# =========================================================================== only the files a Mac needs
def sharded_model(root, name="repo", layer_kb=120):
    """A fake-MLX model (6 layers) whose weights are three shard files that do NOT follow the
    layers exactly (layer 4 is split over two files), an index, and a vision tower in a
    sub-folder that no text slice loads.  -> (folder, {file: size})"""
    d = fake_model(root, name)
    os.unlink(os.path.join(d, "model.safetensors"))
    K = layer_kb * 1000
    L = lambda i: {"model.layers.%d.self_attn.q_proj.weight" % i: K // 2, "model.layers.%d.mlp.w" % i: K // 2}   # noqa: E731
    s1 = {"model.embed_tokens.weight": 50000}
    s1.update(L(0))
    s1.update(L(1))
    s2 = dict(L(2))
    s2.update(L(3))
    s2["model.layers.4.self_attn.q_proj.weight"] = K // 2
    s3 = {"model.layers.4.mlp.w": K // 2, "model.norm.weight": 100, "lm_head.weight": 20000, "extra_head.weight": 7000}
    s3.update(L(5))
    files = {}
    wm = {}
    for i, t in enumerate((s1, s2, s3)):
        fn = "model-0000%d-of-00003.safetensors" % (i + 1)
        write_safetensors(os.path.join(d, fn), t)
        files[fn] = os.path.getsize(os.path.join(d, fn))
        wm.update({k: fn for k in t})
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    os.makedirs(os.path.join(d, "optiq"))
    write_safetensors(os.path.join(d, "optiq", "vision.safetensors"),
                      {"vision_tower.encoder.layers.%d.w" % i: 30000 for i in range(4)})
    files["optiq/vision.safetensors"] = os.path.getsize(os.path.join(d, "optiq", "vision.safetensors"))
    return d, files


def hub_env(hub, root):
    return dict(HF_ENDPOINT=hub.url, NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
                HF_HOME=os.path.join(root, "hf-home"), HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1",
                HF_HUB_OFFLINE="0", GUMI_MODEL_CHECK_S="0.5")


@test()
def only_the_files_a_mac_needs(c):
    """Which weight file holds which layers (headers, index); tensors no slice loads are not
    counted; `get-model --for-layers` against a local stand-in hub fetches only the shards of
    those layers, asks first, resumes a dropped download, checks size and hash; a Mac with some
    of the files is planned only for the layers it has; a Mac with none is told what the plan
    would give it, fetches just that (`--for-plan`) and joins the chain without a restart."""
    import shutil
    from fakehub import FakeHub
    from guminode import model as M
    w = World(env={"GUMI_FAKE_MLX": "1"})
    os.environ["GUMI_FAKE_MLX"] = "1"
    hub = None
    try:
        repo, sizes = sharded_model(w.root)
        shard = lambda i: "model-0000%d-of-00003.safetensors" % i       # noqa: E731
        whole = sum(v for k, v in sizes.items() if not k.startswith("optiq"))
        man = M.local_manifest(repo)
        L = M.layout(repo)
        c.ok(man["n_layers"] == 6 and man["text_prefix"] == "model." and not man["tied"] and
             [sorted(int(i) for i in e["layers"]) for e in man["shards"]] == [[0, 1], [2, 3, 4], [4, 5]],
             "the manifest says which shard holds which layers (layer 4 is split over two files)")
        c.ok(L.layer_bytes == [120000] * 6 and L.embed == 50000 and L.head == 20100 and L.not_loaded == {"extra_head.weight": 7000}
             and L.total == 6 * 120000 + 50000 + 20100,
             "layer sizes count only what a slice loads: the extra head is listed as not loaded, the vision tower "
             "in optiq/ is not counted into the last slice", L.as_dict())
        c.ok(M.need_files(man, 0, 2) == [shard(1)] and M.need_files(man, 4, 6) == [shard(2), shard(3)] and M.need_files(man, 5, 6, coordinator=True) == [shard(1), shard(3)] and
             M.need_files(man, 2, 4) == [shard(2)] and M.need_files(man, 3, 5) == [shard(2), shard(3)],
             "files per slice: the first slice needs the embedding's shard, the last the head's; a split layer needs both its files")
        cost = M.slice_cost(man, 2, 4)
        c.ok(cost["download_bytes"] == sizes[shard(2)] and cost["needed_bytes"] == 240000 and
             cost["overhead_bytes"] == sizes[shard(2)] - 240000 > 59000,
             "the overhead of sharding that does not follow the layers is reported per slice (half of layer 4 rides along)", cost)
        hub = FakeHub({"org/fake6": repo}).start()
        env = hub_env(hub, w.root)
        x = w.mac("mac-x", 1)
        dest = os.path.join(w.root, "x-model")
        p = x.run("get-model", dest, "--repo", "org/fake6", "--for-layers", "2:4", "--dry-run", **env)
        got = sum(hub.served.values())
        c.ok(p.returncode == 0 and "need 1 of the model's 3 weight files" in p.stdout and not os.path.exists(os.path.join(dest, shard(2)))
             and got < 4000, "--dry-run reads only the headers (%d bytes by ranged requests) and says what it would fetch" % got,
             p.stdout + p.stderr)
        c.ok(any(r[2] and r[2].startswith("bytes=0-") for r in hub.requests if r[0] == "GET" and "resolve" in r[1]),
             "the shard headers are fetched with Range requests")
        p = x.run("get-model", dest, "--repo", "org/fake6", "--for-layers", "2:4", input="", **env)
        c.ok("no terminal" in p.stdout and not os.path.exists(os.path.join(dest, shard(2))) and p.returncode == 1,
             "without a yes nothing is downloaded", p.stdout + p.stderr)
        hub.served.clear()
        p = x.run("get-model", dest, "--repo", "org/fake6", "--for-layers", "2:4", "--yes", timeout=120, **env)
        wb = sum(v for k, v in hub.served.items() if k.endswith(".safetensors"))
        c.ok(p.returncode == 0 and os.path.getsize(os.path.join(dest, shard(2))) == sizes[shard(2)]
             and not os.path.exists(os.path.join(dest, shard(1))) and not os.path.exists(os.path.join(dest, "optiq")),
             "--for-layers 2:4 fetched shard 2 only (not shard 1, not shard 3, not the vision tower)", p.stdout + p.stderr)
        # interrupted in the middle of the next file: what is whole stays, the rest is fetched by the same command
        dest2 = os.path.join(w.root, "y-model")
        hub.rate = 400000
        pp = x.popen("get-model", dest2, "--repo", "org/fake6", "--for-layers", "3:5", "--yes", **env)
        end = time.time() + 30
        while time.time() < end and not (os.path.exists(os.path.join(dest2, shard(2))) and hub.served.get(shard(3), 0) > 60000):
            time.sleep(0.02)
        pp.kill()
        pp.wait()
        hub.rate = 0
        n0 = len(hub.requests)
        half = M.find(dest2)
        p = x.run("get-model", dest2, "--repo", "org/fake6", "--for-layers", "3:5", "--yes", timeout=120, **env)
        again = [r[1].rsplit("/", 1)[-1] for r in hub.requests[n0:] if r[0] == "GET" and "resolve" in r[1] and not r[2]]
        c.ok(half["have"]["ranges"] == [[2, 4]] and not half["complete"] and p.returncode == 0 and again == [shard(3)]
             and M.find(dest2)["have"]["ranges"] == [[2, 6]] and "To download now: 1 file" in p.stdout,
             "killed in the middle of the second shard: the half-fetched file is not taken for a whole one, and the "
             "same command fetches only what is missing", (half["have"], again, p.stdout[-400:] + p.stderr[-400:]))
        c.ok(100.0 * wb / whole < 45 and os.path.isfile(os.path.join(dest, "config.json")),
             "a Mac holding 2 of 6 layers downloaded %.0f%% of the weight bytes (plus the small files)" % (100.0 * wb / whole))
        rec = json.load(open(os.path.join(dest, M.RECORD)))
        info = M.find(dest)
        c.ok(rec[shard(2)]["checked"] == "sha256" and rec[shard(2)]["size"] == sizes[shard(2)] and rec["config.json"]["checked"] == "size"
             and not os.path.exists(os.path.join(dest, M.MARKER)) and not info["complete"] and info["usable"]
             and info["have"]["ranges"] == [[2, 4]] and not info["have"]["embed"] and not info["have"]["head"],
             "each file is recorded with how it was checked; the folder is known to hold layers 2–4 only, not the whole model",
             (rec.get(shard(2)), info["why"]))
        c.ok(info["fp"] == M.find(repo)["fp"], "a partial folder has the same fingerprint as the whole model it is part of")
        p = x.run("model-layout", repo)
        c.ok(p.returncode == 0 and "layers split over two files: 4" in p.stdout and "extra_head.weight 7000 bytes" in p.stdout
             and "optiq/vision.safetensors" in p.stdout and "cut in 2" in p.stdout and
             any(f.startswith("gumi-model-layout-") for f in os.listdir(os.path.join(w.root, "results"))),
             "model-layout prints shard / layer sizes from the files and saves the numbers", p.stdout[-1500:] + p.stderr)
        # ---- two Macs: the first has everything, the second nothing
        a = w.mac("mac-a", 520000)
        a.enrol_port = vmac.free_port()
        a.run("init", "--name", "mac-a", "--model", repo, "--port", a.port, "--enrol-port", a.enrol_port, check=True)
        a.up()
        bdir = os.path.join(w.root, "b-model")
        b = w.mac("mac-b", 520000, **env)
        b.run("join", w.invite(a), "--name", "mac-b", "--port", b.port, "--model", bdir, check=True)
        b.up()
        st = w.wait_status(a, lambda s: len(s["nodes"]) == 2 and s["nodes"][1]["connected"] and s.get("proposal"),
                           what="a proposal while mac-b has no files")
        nb = node_of(st, "mac-b")
        c.ok(not st["serving"] and "not all the model files" in st["problem"] and "gumi get-model --for-plan" in st["problem"]
             and nb["needs"]["layers"] == [3, 6] and nb["needs"]["missing_files"] == [shard(2), shard(3)],
             "not serving: the status says which Mac needs which files for the plan that would work", st["problem"])
        b.wait_log("This Mac needs 2 more weight files for layers 3–6", 10)
        c.ok("asks before it starts" in b.output(), "the Mac itself says what it needs and how much; nothing downloads by itself")
        hub.served.clear()
        p = b.run("get-model", "--for-plan", "--repo", "org/fake6", "--yes", timeout=120)
        c.ok(p.returncode == 0 and "The plan gives this Mac layers %d–%d" % tuple(nb["needs"]["layers"]) in p.stdout,
             "get-model --for-plan asks the group which layers this Mac gets", p.stdout[-800:] + p.stderr[-800:])
        st = w.wait_status(a, serving(2, 2), timeout=40, what="serving on two Macs after the download")
        c.ok(layers_of(st, "mac-b") == nb["needs"]["layers"] and "Starting this Mac's workers again" in b.output(),
             "the node notices the files, restarts its workers with the model and gets the layers of the proposal", st["plan"])
        got_b = sum(v for k, v in hub.served.items() if k.endswith(".safetensors"))
        nbf = node_of(st, "mac-b")["model_files"]
        c.ok(0 <= got_b - nb["needs"]["missing_bytes"] < 4000 and got_b < 0.7 * whole and not nbf["complete"] and nbf["files"] == 2 and nbf["layers"] == [[2, 6]]
             and st["shards"]["slices"][1]["overhead_bytes"] == nb["needs"]["overhead_bytes"] and st["proposal"] is None,
             "it downloaded %d of %d weight bytes (%.0f%%); status shows files held and the per-slice overhead" % (
                 got_b, whole, 100.0 * got_b / whole), (nbf, st["shards"]))
        code, r = a.http("POST", "/v1/chat/completions", dict(messages=[{"role": "user", "content": "partial"}],
                                                               temperature=0, max_tokens=12, gumi_return_ids=True))
        c.ok(code == 200 and r["gumi"]["token_ids"] == fake_reference(repo, r["gumi"]["prompt_token_ids"], 12),
             "the group answers with the second Mac holding only its own shards", (code, r if code != 200 else ""))
        # a Mac that holds only SOME layers is never given others: the first Mac loses room, the plan
        # would move layer 2 or 3 to the second Mac... which has their files (shard 2), but never layers 0-1
        from guminode import plan as P
        V = lambda i, bud, have=None, local=False: P.NodeView(i, i, bud, local=local, have=have, rtt_ms=1.0)     # noqa: E731
        hb = dict(ranges=nbf["layers"], embed=False, head=True)
        p1 = P.make_plan(L, [V("a", 400000, local=True), V("b", 700000, hb)], redundancy="none")
        p2 = P.make_plan(L, [V("a", 200000, local=True), V("b", 900000, hb)], redundancy="none")
        c.ok(p1.ok and p1.cuts() == [("a", 0, 2), ("b", 2, 6)] and not p2.ok and p2.proposal is not None and
             "not all the model files" in p2.message,
             "planner: a Mac is given only layers it has the files for; otherwise the plan says what would have to be fetched",
             (p1.text(), p2.message))
    finally:
        os.environ.pop("GUMI_FAKE_MLX", None)
        if hub is not None:
            hub.stop()
        w.close()



# =========================================================================== loads: warm files, memory back
@test()
def warm_file_cache_and_memory_returns(c):
    """A pretend disk of fixed speed: the Mac told in advance which layers it will hold has read
    their weight files before the load comes (load in a fraction of the cold time); a Mac whose
    guard is backing off reads nothing.  With a real (numpy) model of 96 MB: after an unload the
    process's resident memory is back at what it was before the load, twice in a row."""
    w = World(env={"GUMI_FAKE_MLX": "1"})
    os.environ["GUMI_FAKE_MLX"] = "1"
    try:
        repo, sizes = sharded_model(w.root)
        env = dict(GUMI_TEST_DISK_BPS=250000, GUMI_SETTLE_S=3.5)
        a = w.mac("mac-a", 520000, GUMI_WARM=0, **env)                 # this one is not allowed to warm: the cold case
        a.enrol_port = vmac.free_port()
        a.run("init", "--name", "mac-a", "--model", repo, "--port", a.port, "--enrol-port", a.enrol_port, check=True)
        a.up()
        b = w.mac("mac-b", 520000, **env)
        b.run("join", w.invite(a), "--name", "mac-b", "--port", b.port, "--model", repo, check=True)
        b.up()
        st = w.wait_status(a, serving(2, 2), timeout=40, what="serving")
        la, lb = node_of(st, "mac-a")["last_load"], node_of(st, "mac-b")["last_load"]
        wb = node_of(st, "mac-b")["warm"]
        cold_expect = la["file_bytes"] / 250000.0
        c.ok(la["warmed_bytes"] == 0 and la["seconds"] > 0.8 * cold_expect > 1.5,
             "cold: loading %d bytes of weight files from a 250 kB/s disk took %.2f s" % (la["file_bytes"], la["seconds"]), la)
        c.ok(wb and wb["done"] and wb["bytes"] == lb["file_bytes"] == lb["warmed_bytes"] and wb["layers"] == lb["layers"],
             "the other Mac was told its layers when the plan was known and read their files in the background (%.2f s)" % (
                 wb or {}).get("seconds", -1), (wb, lb))
        c.ok(lb["seconds"] < 0.25 * (lb["file_bytes"] / 250000.0),
             "warmed: its load of %d bytes took %.2f s instead of about %.2f s" % (
                 lb["file_bytes"], lb["seconds"], lb["file_bytes"] / 250000.0), lb)
    finally:
        os.environ.pop("GUMI_FAKE_MLX", None)
        w.close()
    big = "standin:layers=12,d=256,mlp=1024"
    w = World(model=big)
    try:
        a = w.found("mac-a", 60e6)
        a.up()
        b = w.join(a, "mac-b", 60e6)
        b.up()
        st = w.wait_status(a, serving(2, 2), timeout=40, what="serving the 96 MB stand-in")
        r = a.chat("memory check", "--temperature", 0, "--max-tokens", 8)
        c.ok(r.get("ids") == reference_generate(prompt_ids("memory check"), 8, big), "the larger stand-in answers like one process")
        real = 6 * (7 * 256 * 256 + 2 * 256 * 1024 + 1024) * 8
        seen = []
        for k in range(2):
            open(os.path.join(b.home, "guard-pause"), "w").close()            # the owner wants the memory back
            st = w.wait_status(a, lambda s: (node_of(s, "mac-b")["memory"] or [{}])[0].get("last_unload") and
                               not node_of(s, "mac-b")["held"] and
                               (node_of(s, "mac-b")["memory"][0]["last_unload"]["at"] not in [x["at"] for x in seen] or k == 0),
                               timeout=20, what="mac-b unloaded (%d)" % k)
            m = node_of(st, "mac-b")["memory"][0]
            seen.append(dict(m["last_unload"], base=m["before_load"]["rss"]))
            os.unlink(os.path.join(b.home, "guard-pause"))
            if k == 0:
                time.sleep(1.1)
                w.wait_status(a, serving(2, 2), timeout=40, what="serving again")
        u0, u1 = seen
        c.ok(u0["freed_rss"] > 0.8 * real and u0["before"]["rss"] - u0["base"] > 0.8 * real,
             "unload gave back %.0f MB of resident memory (the slice's weights are %.0f MB)" % (u0["freed_rss"] / 1e6, real / 1e6), u0)
        c.ok(abs(u0["after"]["rss"] - u0["base"]) < 0.15 * real,
             "after the unload the process is back at its size before the load (%.0f MB against %.0f MB)" % (
                 u0["after"]["rss"] / 1e6, u0["base"] / 1e6))
        c.ok(u1["at"] != u0["at"] and abs(u1["after"]["rss"] - u0["after"]["rss"]) < 0.15 * real,
             "load and unload again: the same size again (%.0f MB), nothing accumulates" % (u1["after"]["rss"] / 1e6), u1)
    finally:
        w.close()



# =========================================================================== smaller things
@test(fast=True)
def smooth_output_and_bench(c):
    """Steady output on a virtual clock with the stall pattern of the real hop test (AWDL up):
    the worst pause a reader sees, the delay at the end.  `gumi bench` against two Macs."""
    from guminode import smooth as SM
    arr = SM.stall_pattern()
    gaps = sorted((y - x) * 1e3 for x, y in zip(arr, arr[1:]))
    q = lambda p: gaps[int(p * (len(gaps) - 1))]            # noqa: E731
    c.ok(55 <= q(0.95) <= 70 and 200 <= q(0.99) <= 250 and 452 <= gaps[-1] <= 454,
         "the injected pattern has the measured gaps: p95 %.0f, p99 %.0f, max %.0f ms" % (q(0.95), q(0.99), gaps[-1]))
    off, on = SM.simulate(arr, enabled=False), SM.simulate(arr)
    c.ok(off["worst_gap_ms"] > 450 and on["worst_gap_ms"] < 0.7 * off["worst_gap_ms"] and on["p99_gap_ms"] < 0.5 * off["p99_gap_ms"],
         "steady output: worst pause %.0f -> %.0f ms, 99th percentile %.0f -> %.0f ms" % (
             off["worst_gap_ms"], on["worst_gap_ms"], off["p99_gap_ms"], on["p99_gap_ms"]), (off, on))
    c.ok(on["end_delay_ms"] <= 151 and on["max_delay_ms"] < 260 and off["end_delay_ms"] < 2,
         "the end of the answer is held back %.0f ms (limit 150); no text is ever more than %.0f ms late" % (
             on["end_delay_ms"], on["max_delay_ms"]), on)
    short = SM.simulate([0.0, 0.03, 0.06])
    c.ok(short["end_delay_ms"] <= 151, "a three-token answer ends within the limit too", short)
    s = SM.Smoother(enabled=False)
    s.push("a", 0.0)
    s.push("b", 0.0)
    c.ok(s.due(0.0) == ["a", "b"], "switched off, everything passes straight through")
    w = World()
    try:
        a = w.found("mac-a", 8000)
        a.up()
        b = w.join(a, "mac-b", 9000, GUMI_TEST_COMPUTE_MS=1, GUMI_TEST_HOP_MS=2, GUMI_TEST_IN_MS=2)
        b.up()
        w.wait_status(a, serving(2, 2), what="serving")
        p = a.run("bench", "--tokens", 30, "--conversations", "1,3", timeout=120)
        files = [f for f in os.listdir(os.path.join(w.root, "results")) if f.startswith("gumi-bench-")]
        d = json.load(open(os.path.join(w.root, "results", files[0]))) if files else {}
        c.ok(p.returncode == 0 and "1 at once:" in p.stdout and "3 at once:" in p.stdout and "per token:" in p.stdout
             and "link:" in p.stdout, "bench prints tokens/s, first-token time, the timing split and each Mac's link", p.stdout + p.stderr)
        rows = d.get("rows") or [{}, {}]
        c.ok(len(rows) == 2 and rows[1]["conversations"] == 3 and rows[1]["aggregate_tok_s"] > 1.5 * rows[0]["aggregate_tok_s"]
             and rows[0]["timing"] and d["plan"][1]["link"] and "sky" not in json.dumps(d),
             "bench saves numbers only; three at once gave %.0f tokens/s against %.0f alone" % (
                 rows[1].get("aggregate_tok_s", 0), rows[0].get("aggregate_tok_s", 0)), d)
        st = a.status()["conversations"]
        c.ok(st["kept"] == 0, "bench leaves no conversations behind", st)
        p = a.run("chat", "--temperature", 0, "--max-tokens", 12, "--no-smooth", "plain", timeout=60)
        c.ok(p.returncode == 0 and "tokens/s" in p.stderr, "chat --no-smooth works", p.stderr[-300:])
    finally:
        w.close()



# =========================================================================== M3
def stream_and(mac, n_tokens, after, action, prompt="Tell me a long story."):
    """Start a streamed greedy answer; after `after` chunks run action() in the background.
    Returns (ids or None, error message or None, notes, recoveries, prompt ids)."""
    fired = []

    def on_chunk(obj, n):
        if n == after and not fired:
            fired.append(1)
            threading.Thread(target=action, daemon=True).start()
    body = dict(messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=n_tokens, gumi_return_ids=True)
    code, chunks, raw = mac.sse(body, timeout=120, on_chunk=on_chunk)
    notes = [l[2:].strip() for l in raw.splitlines() if l.startswith(": ")]
    err = next((x["error"]["message"] for x in chunks if isinstance(x, dict) and "error" in x), None)
    if code != 200:
        err = raw
    sw = next((x["gumi"] for x in chunks if isinstance(x, dict) and "gumi" in x), None)
    text = "".join(x["choices"][0]["delta"].get("content", "") for x in chunks if isinstance(x, dict) and x.get("choices"))
    return dict(ids=sw and sw.get("token_ids"), err=err, notes=notes, rec=sw and sw.get("recoveries"),
                prompt=sw and sw.get("prompt_token_ids"), text=text)


def three(w, redundancy=None):
    a = w.found("mac-a", 7000)
    if redundancy:
        a.up_args = ["--redundancy", redundancy]
    a.up()
    b = w.join(a, "mac-b", 7000)
    cc = w.join(a, "mac-c", 7000)
    b.up()
    w.wait_connected(a, 2)                 # in this order, or mac-c may get mac-b's layers
    cc.up()
    return a, b, cc


@test(fast=True)
def goodbye_with_spare(c):
    """Ctrl-C on a worker Mac in the middle of an answer; a warm spare holds its layers: the
    answer continues without a re-plan and is exactly what a single process produces."""
    w = World(env={"GUMI_TEST_HOP_MS": "4"})
    try:
        a, b, cc = three(w)
        w.wait_status(a, lambda s: serving(3, 2)(s) and layers_of(s, "mac-c", "spare"), what="two slices and a spare")
        r = stream_and(a, 260, 40, b.stop)
        c.ok(r["err"] is None and r["ids"] == reference_generate(r["prompt"], 260, MODEL),
             "the answer is complete and == reference although mac-b left mid-answer", r["err"] or r["notes"])
        c.ok(r["rec"] == [], "no re-plan was needed: the spare took the slice over inside the chain", r["rec"])
        st = w.wait_status(a, lambda s: serving(2, 2)(s), what="serving on mac-a + mac-c")
        c.ok(layers_of(st, "mac-c") == [6, 12], "mac-c is now the primary for mac-b's layers", st["plan"])
        c.ok(b.proc.wait(10) == 0, "mac-b's node exited cleanly")
    finally:
        w.close()


@test()
def goodbye_without_spare_replans(c):
    """Ctrl-C on a worker Mac mid-answer, no spare, but another Mac has room: the model is laid
    out again (weights reloaded), the conversation replayed, the answer completed."""
    w = World(env={"GUMI_TEST_HOP_MS": "4", "GUMI_TEST_LOAD_DELAY_MS": "300"})
    try:
        a, b, cc = three(w, "none")
        st = w.wait_status(a, serving(3, 2), what="two slices")
        c.ok(layers_of(st, "mac-c") is None and not st["nodes"][2]["held"], "with --redundancy none the third Mac holds nothing", st["plan"])
        r = stream_and(a, 200, 40, b.stop)
        c.ok(r["err"] is None and r["ids"] == reference_generate(r["prompt"], 200, MODEL),
             "the answer is complete and == reference after a re-plan mid-answer", r["err"] or r["notes"])
        c.ok(r["rec"] and len(r["rec"]) == 1 and any("Laying the model out again" in n for n in r["notes"])
             and any(re.search(r"weights reloaded in \d+\.\d s", n) for n in r["notes"]),
             "the stream says what happened and how long the reload took", r["notes"])
        st = w.wait_status(a, serving(2, 2), what="serving on mac-a + mac-c")
        c.ok(layers_of(st, "mac-c") == [6, 12], "mac-c now holds mac-b's layers", st["plan"])
        # the Mac comes back: re-admitted, and at the next idle moment it becomes the warm spare
        a.stop()
        a.up_args = []
        a.up()
        b.up()
        st = w.wait_status(a, lambda s: serving(3, 2)(s) and any(h["role"] == "spare" for n in s["nodes"] for h in n["held"]),
                           what="spare assigned after everything is back", timeout=30)
        c.ok(True, "after a coordinator restart the workers re-attach by themselves and the plan includes a spare", st["plan"])
    finally:
        w.close()


@test(fast=True)
def goodbye_no_room_fails_clearly_then_recovers(c):
    """A Mac leaves mid-answer and what remains cannot hold the model: the answer fails with a
    clear message, and the service comes back by itself when the Mac returns."""
    w = World(env={"GUMI_TEST_HOP_MS": "4"})
    try:
        a = w.found("mac-a", 8000)
        a.up()
        b = w.join(a, "mac-b", 9000)
        b.up()
        w.wait_status(a, serving(2, 2), what="serving")
        r = stream_and(a, 300, 30, b.stop)
        c.ok(r["err"] is not None and "cannot hold the whole model" in r["err"] and "4.6 kB is missing" in r["err"]
             and "recovers by itself" in r["err"], "the in-flight answer ends with a clear message", r["err"] or r["notes"])
        c.ok(len(r["text"]) > 0, "what had been generated before was delivered")
        b.up()
        w.wait_status(a, serving(2, 2), what="serving again by itself")
        r = a.chat("again", "--temperature", 0, "--max-tokens", 20)
        c.ok(r.get("ids") == ref_greedy("again", 20), "after the Mac returned the group answers again, correctly", r.get("error"))
    finally:
        w.close()


@test(fast=True)
def kill_with_spare(c):
    """A worker Mac dies without warning (kill -9) mid-answer; the spare takes over."""
    w = World(env={"GUMI_TEST_HOP_MS": "4"})
    try:
        a, b, cc = three(w)
        w.wait_status(a, lambda s: serving(3, 2)(s) and layers_of(s, "mac-c", "spare"), what="two slices and a spare")
        t = {}
        r = stream_and(a, 260, 40, lambda: (t.setdefault("k", time.time()), b.kill()))
        c.ok(r["err"] is None and r["ids"] == reference_generate(r["prompt"], 260, MODEL),
             "the answer is complete and == reference although mac-b was killed mid-answer", r["err"] or r["notes"])
        c.ok(r["rec"] == [], "the spare took over inside the chain (no re-plan)", r["rec"])
        st = w.wait_status(a, lambda s: serving(2, 2)(s) and layers_of(s, "mac-c") == [6, 12], what="mac-c primary")
        c.ok(any("disconnected" in e[1] for e in st["events"]), "status lists the event", st["events"])
    finally:
        w.close()


@test()
def kill_without_spare_replans_and_node_returns(c):
    """A worker Mac dies without warning mid-answer and there is no spare: after detection the
    model is laid out on the Macs that remain; when the dead Mac returns it is used again."""
    w = World(env={"GUMI_TEST_HOP_MS": "4"})
    try:
        a, b, cc = three(w, "spare")
        st = w.wait_status(a, lambda s: serving(3, 2)(s) and layers_of(s, "mac-c", "spare"), what="two slices and a spare")
        # take the spare away first, so the kill finds no replacement inside the chain
        cc.kill()
        w.wait_status(a, serving(2, 2), what="spare gone")
        cc.up()
        w.wait_status(a, lambda s: serving(3, 2)(s) and layers_of(s, "mac-c", "spare"), what="spare re-admitted and re-used", timeout=30)
        c.ok(True, "a Mac that returns is re-admitted and becomes the spare again at an idle moment")
        a.stop()
        a.up_args = ["--redundancy", "none"]
        a.up()
        st = w.wait_status(a, lambda s: serving(3, 2)(s) and not any(h["role"] == "spare" for n in s["nodes"] for h in n["held"]),
                           what="two slices, no spare", timeout=30)
        b = b if layers_of(st, "mac-b") else cc              # whichever of the two the plan uses (their links measure alike)
        r = stream_and(a, 200, 40, b.kill)
        c.ok(r["err"] is None and r["ids"] == reference_generate(r["prompt"], 200, MODEL),
             "the answer is complete and == reference after a sudden death and a re-plan", r["err"] or r["notes"])
        c.ok(r["rec"] and len(r["rec"]) >= 1, "it took a re-plan (%s s)" % r["rec"], r["notes"])
        b.up()
        w.wait_status(a, serving(3, 2), what="the killed Mac back", timeout=30)
        r = a.chat("after", "--temperature", 0, "--max-tokens", 20)
        c.ok(r.get("ids") == ref_greedy("after", 20), "with the Mac back the group still answers correctly", r.get("error"))
    finally:
        w.close()


# =========================================================================== guard, members, AWDL, model files
@test()
def guard_backoff_hands_over(c):
    """The owner guard of a worker Mac backs off mid-answer (the owner's pause switch: weights
    are unloaded at once): the spare takes over; when the guard lets go the Mac is used again."""
    w = World(env={"GUMI_TEST_HOP_MS": "4"})
    try:
        a, b, cc = three(w)
        w.wait_status(a, lambda s: serving(3, 2)(s) and layers_of(s, "mac-c", "spare"), what="two slices and a spare")
        pause = os.path.join(b.home, "guard-pause")
        r = stream_and(a, 240, 40, lambda: open(pause, "w").close())
        c.ok(r["err"] is None and r["ids"] == reference_generate(r["prompt"], 240, MODEL),
             "the answer is complete and == reference although mac-b's guard unloaded it mid-answer", r["err"] or r["notes"])
        st = w.wait_status(a, lambda s: serving(3, 2)(s) and layers_of(s, "mac-c") == [6, 12], what="mac-c primary")
        nb = [n for n in st["nodes"] if n["name"] == "mac-b"][0]
        c.ok(nb["stage"] == 3 and not nb["held"] and any("owner guard" in x and "paused" in x for x in nb["warnings"]),
             "status shows mac-b unloaded by its guard, and why", nb)
        c.ok(b.alive() and "guard: unloaded (paused)" in b.output(), "mac-b's node keeps running and its status line says so",
             b.output()[-600:])
        os.unlink(pause)
        st = w.wait_status(a, lambda s: layers_of(s, "mac-b", "spare") == [6, 12], what="mac-b back as the spare", timeout=30)
        c.ok(True, "when the guard lets go, mac-b becomes the warm spare at an idle moment", st["plan"])
    finally:
        w.close()


@test()
def revoke_and_awdl(c):
    """`revoke` drops a Mac for good; AWDL shows on the status line, in `status`, and is
    explained once."""
    w = World()
    try:
        a = w.found("mac-a", 7000)
        a.up()
        b = w.join(a, "mac-b", 7000, GUMI_TEST_AWDL="up")
        cc = w.join(a, "mac-c", 7000)
        b.up()
        w.wait_connected(a, 2)                 # in this order, or mac-c may get mac-b's layers
        cc.up()
        st = w.wait_status(a, lambda s: serving(3, 2)(s) and layers_of(s, "mac-c", "spare")
                           and [n for n in s["nodes"] if n["name"] == "mac-b"][0]["awdl"] == "up", what="two slices and a spare")
        nb = [n for n in st["nodes"] if n["name"] == "mac-b"][0]
        c.ok(nb["awdl"] == "up" and any("AWDL is up" in x for x in nb["warnings"]) and st["nodes"][0]["awdl"] == "n/a",
             "status: AWDL up on mac-b, with a warning", nb)
        out = b.wait_log("AWDL up", 10)
        c.ok(out.count("AWDL (AirDrop/AirPlay radio) is up on this Mac") == 1 and "gumi awdl-helper install" in out
             and "--awdl leave-on" in out, "`up` explains the AWDL speed cost once, with the two fixes", out[-900:])
        p = a.run("status")
        c.ok(p.returncode == 0 and "  link  " in p.stdout and "Conversations:" in p.stdout and "mac-b: AWDL is up" in p.stdout
             and "Serving" in p.stdout,
             "`status` prints the table and the warnings", p.stdout)
        p = a.run("revoke", "mac-c")
        c.ok(p.returncode == 0 and "Revoked mac-c" in p.stdout, "`revoke mac-c`", p.stdout + p.stderr)
        st = w.wait_status(a, lambda s: serving(2, 2)(s), what="mac-c dropped", timeout=10)
        nc = [n for n in st["nodes"] if n["name"] == "mac-c"][0]
        c.ok(not nc["connected"] and "revoked" in nc["warnings"], "the revoked Mac is dropped within seconds", nc)
        cc.wait_log("not connected to the coordinator", 15)
        time.sleep(2.0)
        c.ok(not [n for n in a.status()["nodes"] if n["name"] == "mac-c" and n["connected"]],
             "it cannot reconnect (its node keeps trying and is refused)")
        p = a.run("devices")
        c.ok("REVOKED" in p.stdout, "`devices` shows it as revoked", p.stdout)
        r = a.chat("still here", "--temperature", 0, "--max-tokens", 20)
        c.ok(r.get("ids") == ref_greedy("still here", 20), "the group goes on without it", r.get("error"))
        p = a.run("revoke", "mac-a")
        c.ok(p.returncode != 0 and "coordinator" in p.stderr, "revoking the coordinator itself is refused", p.stderr)
        b.stop()
        b.up("--awdl", "leave-on")
        w.wait_status(a, serving(2, 2), what="mac-b back")
        time.sleep(1.0)
        c.ok("AirDrop/AirPlay radio" not in b.output(), "--awdl leave-on silences the reminder")
        p = a.run("awdl-helper", "install", "--dry-run")
        c.ok(p.returncode == 0 and "sudo launchctl bootstrap system" in p.stdout and "nothing was run" in p.stdout,
             "`awdl-helper install --dry-run` prints the sudo commands and runs nothing", p.stdout)
        p = a.run("awdl-helper", "status")
        c.ok(p.returncode == 0 and "Helper installed:" in p.stdout, "`awdl-helper status`", p.stdout)
    finally:
        w.close()


def write_safetensors(path, tensors, truncate=0):
    """A real safetensors file: 8-byte header length, JSON header, data.  tensors: name -> nbytes."""
    import struct
    hdr, off = {}, 0
    for name, n in tensors.items():
        hdr[name] = {"dtype": "U8", "shape": [n], "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"\0" * (off - truncate))


def fake_model(root, name, family="plain", truncate=0):
    fm = os.path.join(vmac.BUNDLE, "prototype", "engines", "fake_mlx")
    sys.path.insert(0, fm)
    try:
        from fake_model import make_fake_model
    finally:
        sys.path.remove(fm)
    d = make_fake_model(os.path.join(root, name), family)
    n = 6 if family == "plain" else 8
    t = {"model.embed_tokens.weight": 5000, "model.norm.weight": 100}
    for i in range(n):
        t["model.layers.%d.self_attn.q_proj.weight" % i] = 1000 * (i + 1)
        t["model.layers.%d.mlp.w" % i] = 500
    if family != "plain":
        t["lm_head.weight"] = 3000
    write_safetensors(os.path.join(d, "model.safetensors"), t, truncate)
    return d


def fake_reference(model_dir, ids, n):
    import subprocess
    code = ("import sys,json\nfrom gumichain.engine import reference_generate\nfrom engines.mlx_engine import Engine\n"
            "print(json.dumps(reference_generate(json.loads(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Engine)))")
    proto = os.path.join(vmac.BUNDLE, "prototype")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(proto, "engines", "fake_mlx"), proto]),
               PYTHONDONTWRITEBYTECODE="1", GUMI_FAKE_MLX="1")
    p = subprocess.run([sys.executable, "-c", code, json.dumps(ids), str(n), model_dir], env=env, cwd=proto,
                       capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise Failed("reference on the fake MLX failed: " + p.stderr[-1500:])
    return json.loads(p.stdout.strip().splitlines()[-1])


@test(fast=True)
def model_files_and_layer_sizes(c):
    """Layer sizes are read from the safetensors headers; a partial download is noticed; a Mac
    without the complete model gets no layers and is named in the message."""
    from guminode import model as M
    w = World(env={"GUMI_FAKE_MLX": "1"})
    os.environ["GUMI_FAKE_MLX"] = "1"
    try:
        good = fake_model(w.root, "model-ok")
        L = M.layout(good)
        c.ok(L.exact and L.n_layers == 6 and L.layer_bytes == [1500, 2500, 3500, 4500, 5500, 6500] and L.embed == 5000
             and L.head == 5100, "per-layer bytes, embedding and head come from the safetensors header (tied embeddings counted twice)",
             L.as_dict())
        c.ok(M.complete(good) == (True, ""), "a whole file passes the size check")
        bad = fake_model(w.root, "model-partial", truncate=700)
        ok, why = M.complete(bad)
        c.ok(not ok and "incomplete" in why, "a partial weight file is noticed without the marker", why)
        open(os.path.join(bad, M.MARKER), "w").close()
        c.ok(M.complete(bad)[0], "the .download-complete marker from get-model is trusted")
        os.unlink(os.path.join(bad, M.MARKER))
        a = w.mac("mac-a", 22000)
        a.enrol_port = vmac.free_port()
        a.run("init", "--name", "mac-a", "--model", good, "--port", a.port, "--enrol-port", a.enrol_port, check=True)
        a.up()
        # Too little memory for the two layers it would get, so that fetching the files would not help
        # either: the message is then the same however soon its guard has spoken.
        b = w.mac("mac-b", 10000)
        p = b.run("join", w.invite(a), "--name", "mac-b", "--port", b.port, "--model", bad)
        c.ok(p.returncode == 0 and "is not on this Mac yet" in p.stdout and "gumi get-model" in p.stdout,
             "join says the model is not complete here and how to get it", p.stdout + p.stderr)
        b.up()
        c.ok("is not complete on this Mac" in b.output() and "gumi get-model" in b.output(),
             "`up` says so too and does not download anything by itself", b.output())
        st = w.wait_status(a, lambda s: len(s["nodes"]) == 2 and s["nodes"][1]["connected"] and not s["serving"]
                           and "mac-b" in (s.get("problem") or ""), what="not serving, mac-b named")
        c.ok("mac-b: cannot help: model files not complete" in st["problem"] and "is missing" in st["problem"]
             and not st["nodes"][1]["held"], "no layers go to the Mac without the model; the message names it", st["problem"])
        b.stop()
        b.budget = 22000
        b.up()
        st = w.wait_status(a, lambda s: "have the memory, but not all the model files" in (s.get("problem") or ""), what="files are what is missing")
        c.ok("mac-b needs 1 more weight file for layers 4–6" in st["problem"] and "get-model --for-plan" in st["problem"]
             and not st["serving"] and not st["nodes"][1]["held"], "with memory enough: which file it needs, and how to get it", st["problem"])
        b.stop()
        nb = json.load(open(os.path.join(b.home, "node.json")))
        nb["model"] = good
        json.dump(nb, open(os.path.join(b.home, "node.json"), "w"))
        b.up()
        st = w.wait_status(a, serving(2, 2), what="serving on two Macs")
        la, lb = layers_of(st, "mac-a"), layers_of(st, "mac-b")
        c.ok(la == [0, 4] and lb == [4, 6], "unequal layers are cut by bytes, not by count: 4 small layers + 2 big ones", st["plan"])
        code, r = a.http("POST", "/v1/chat/completions", dict(messages=[{"role": "user", "content": "fake mlx"}],
                                                               temperature=0, max_tokens=16, gumi_return_ids=True))
        ok = code == 200 and r["gumi"]["token_ids"] == fake_reference(good, r["gumi"]["prompt_token_ids"], 16)
        c.ok(ok, "MLX engine path (numpy fake of mlx): two Macs == one process", (code, r if code != 200 else ""))
    finally:
        os.environ.pop("GUMI_FAKE_MLX", None)
        w.close()


@test()
def fake_mlx_hybrid_multi_turn(c):
    """The MLX engine path for the hybrid family (recurrent state, snapshots): prefix re-use,
    rollback after an edit, a worker lost mid-answer; always equal to one process."""
    w = World(env={"GUMI_FAKE_MLX": "1", "GUMI_TEST_HOP_MS": "3"})
    os.environ["GUMI_FAKE_MLX"] = "1"
    try:
        good = fake_model(w.root, "model-hybrid", "hybrid")
        a = w.mac("mac-a", 30000)
        a.enrol_port = vmac.free_port()
        a.run("init", "--name", "mac-a", "--model", good, "--port", a.port, "--enrol-port", a.enrol_port, check=True)
        a.up()
        b = w.mac("mac-b", 30000)
        b.run("join", w.invite(a), "--name", "mac-b", "--port", b.port, "--model", good, check=True)
        cc = w.mac("mac-c", 30000)
        cc.run("join", w.invite(a), "--name", "mac-c", "--port", cc.port, "--model", good, check=True)
        b.up()
        w.wait_connected(a, 2)                 # in this order, or mac-c may get mac-b's layers
        cc.up()
        w.wait_status(a, lambda s: serving(3, 2)(s) and any(h["role"] == "spare" for n in s["nodes"] for h in n["held"]),
                      what="two slices and a spare")
        m1 = [{"role": "user", "content": "one"}]
        r1 = api_chat(a, m1, max_tokens=12)
        c.ok(r1["gumi"]["token_ids"] == fake_reference(good, r1["gumi"]["prompt_token_ids"], 12), "turn 1 == one process")
        m2 = m1 + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}, {"role": "user", "content": "two"}]
        r2 = api_chat(a, m2, max_tokens=12)
        c.ok(r2["usage"]["prompt_tokens_details"]["cached_tokens"] >= len(r1["gumi"]["prompt_token_ids"]) + 11 and
             r2["gumi"]["token_ids"] == fake_reference(good, r2["gumi"]["prompt_token_ids"], 12),
             "turn 2 re-uses turn 1 and == one process", (r2["usage"], a.output()))
        r3 = api_chat(a, [{"role": "user", "content": "other"}], max_tokens=12)
        c.ok(r3["gumi"]["token_ids"] == fake_reference(good, r3["gumi"]["prompt_token_ids"], 12),
             "after an edit (rollback) == one process")
        victim = b if layers_of(a.status(), "mac-b") else cc
        r = stream_and(a, 60, 15, victim.kill, prompt="long")
        c.ok(r["err"] is None and r["ids"] == fake_reference(good, r["prompt"], 60),
             "a worker killed mid-answer: the answer completes and == one process", r["err"] or r["notes"])
    finally:
        os.environ.pop("GUMI_FAKE_MLX", None)
        w.close()


RULES_IN_PYTHON = r'''
import os, sys, traceback
try:
    import re
    def rules(kind):
        line = next(l for l in os.environ["RULES"].splitlines() if l.startswith("(%s file-read-data " % kind))
        return re.findall('[(](subpath|literal) "([^"]*)"[)]', line)
    no, yes = rules("deny"), rules("allow")
    assert no and yes
    def match(p, which):
        return any(p == r or (k == "subpath" and p.startswith(r.rstrip("/") + "/")) for k, r in which)
    def hook(event, args):
        if event == "open" and isinstance(args[0], str) and not (args[2] or 0) & (os.O_WRONLY | os.O_CREAT):
            p = os.path.realpath(args[0])
            if match(p, no) and not match(p, yes):
                raise PermissionError(1, "Operation not permitted", args[0])
    sys.addaudithook(hook)
except BaseException:                    # Python itself would only mention it and go on
    traceback.print_exc()
    os._exit(97)
'''


@test(fast=True)
def sandbox_is_checked_and_used(c):
    """`gumi up --sandbox`: refuses to start when the sandbox does not hold; otherwise every model process runs
    in it and answers stay the same.  On a Mac this is the real sandbox.  Elsewhere stand-ins for sandbox-exec
    test our side only: that a sandbox that lets things through is noticed, and what it is asked to do."""
    from guminode import home, sandbox
    mac = sys.platform == "darwin"
    w = World()
    try:
        a = w.found("mac-a", 20000)
        hm = home.Home(a.home)
        net = json.load(open(hm.node_json))["network"]
        box = sandbox.Sandbox(hm, model=MODEL, network=net)
        text = box.profile()
        bare = re.sub(r'"(\\.|[^"\\])*"', '""', text)
        c.ok(bare.count("(") == bare.count(")") and "%(" not in text, "the rules are well formed", text)
        order = [text.index(x) for x in ("(allow default)", "(deny process-exec*)", "(allow process-exec*", "(deny file-read-data",
                                         "(allow file-read-data", "(deny file-write*)", "(allow file-write*", "(deny file-read* file-write*")]
        c.ok(order == sorted(order), "every ban comes before its exceptions, the master key's ban after all of them")
        c.ok('(deny file-read* file-write* (subpath "%s' % os.path.join(hm.net_home, net, "ca") in text, "the master key is out of reach")
        try:
            sandbox._quote("a\nb")
            c.ok(False, "a folder name with a line break is refused")
        except ValueError:
            c.ok(sandbox._quote('a"b\\c') == '"a\\"b\\\\c"', "folder names cannot add rules")
        env = {}
        if not mac:
            log = os.path.join(w.root, "wrapped")
            leaky, tight, deadly = (os.path.join(w.root, x) for x in ("leaky", "tight", "deadly"))
            with open(leaky, "w") as f:
                f.write('#!/bin/sh\nshift 2\nexec "$@"\n')
            # this one keeps the rules about reading files, inside Python: so a file the model process needs and
            # may not read fails here too, not only on a Mac
            os.makedirs(os.path.join(w.root, "rules"))
            with open(os.path.join(w.root, "rules", "sitecustomize.py"), "w") as f:
                f.write(RULES_IN_PYTHON)
            with open(tight, "w") as f:
                f.write('#!/bin/sh\nexport RULES="$2" PYTHONPATH="%s:$PYTHONPATH"\nshift 2\necho "$5 tmp=$TMPDIR" >> "%s"\n'
                        '[ "$5" = guminode.sandbox ] && { echo "SANDBOX-CHECK []"; exit 0; }\nexec "$@"\n' % (os.path.join(w.root, "rules"), log))
            os.chmod(leaky, 0o755)
            os.chmod(tight, 0o755)
            p = a.run("up", "--sandbox", GUMI_TEST_SANDBOX=leaky)
            out = p.stdout + p.stderr
            c.ok(p.returncode == 6 and "nothing was started" in out and "starting /bin/sh" in out and "writing in" in out
                 and "master key" in out, "a sandbox that lets things through is noticed, and nothing starts", out)
            p = a.run("up", "--sandbox")
            c.ok(p.returncode == 6 and "needs macOS" in p.stdout + p.stderr, "elsewhere it says it needs macOS", p.stdout + p.stderr)
            with open(deadly, "w") as f:                # the check passes, then the model process dies
                f.write('#!/bin/sh\nshift 2\n[ "$5" = guminode.sandbox ] && { echo "SANDBOX-CHECK []"; exit 0; }\nkill -9 $$\n')
            os.chmod(deadly, 0o755)
            t = time.time()
            p = a.run("up", "--sandbox", GUMI_TEST_SANDBOX=deadly)
            out = p.stdout + p.stderr
            c.ok(p.returncode != 0 and time.time() - t < 15 and "stopped while starting: killed by SIGKILL" in out,
                 "a model process that dies while starting is reported at once, with the reason", out)
            # ... or dies with a message: what it wrote may hold an address, so only the kind of error is passed on
            chatty, said = os.path.join(w.root, "chatty"), "no-such-place-7341"
            with open(chatty, "w") as f:
                f.write('#!/bin/sh\nshift 2\n[ "$5" = guminode.sandbox ] && { echo "SANDBOX-CHECK []"; exit 0; }\n'
                        'echo "Traceback (most recent call last):" >&2\necho "ValueError: expected host:port, got %s" >&2\nexit 3\n' % said)
            os.chmod(chatty, 0o755)
            p = a.run("up", "--sandbox", GUMI_TEST_SANDBOX=chatty)
            out = p.stdout + p.stderr
            logs = "".join(open(x, errors="replace").read() for x in (hm.node_log,) if os.path.exists(x))
            c.ok(p.returncode != 0 and "stopped while starting: exit code 3, ValueError (" in out and said not in out + logs,
                 "what a dying model process wrote stays in its own log: only the kind of error is reported", out)
            p = a.run("up", "--sandbox", "--debug", GUMI_TEST_SANDBOX=chatty)
            out = p.stdout + p.stderr
            c.ok(p.returncode != 0 and "DEBUGGING MODE" in out and "got %s" % said in out,
                 "with --debug it is shown, and gumi says that this is debugging", out)
            env = dict(GUMI_TEST_SANDBOX=tight)
        a.up("--sandbox", **env)
        w.wait_status(a, serving(1, 1), what="serving in the sandbox")
        r = a.chat("in the box", "--temperature", 0, "--max-tokens", 20)
        c.ok(r.get("ids") == ref_greedy("in the box", 20), "the answer is the same in the sandbox", r.get("error"))
        c.ok("runs in a sandbox" in a.output(), "`up` says so")
        if not mac:
            lines = open(log).read().splitlines()
            c.ok(sum(x.startswith("guminode.worker") for x in lines) >= 1 and all(x.endswith("tmp=" + box.tmp) for x in lines),
                 "every model process went through it, with its private temporary folder", lines)
    finally:
        w.close()


@test(fast=True)
def answers_cannot_control_the_terminal(c):
    """Text from a model or another Mac is shown, never obeyed: no control codes reach the Terminal, on any
    path, and a request to let the model use tools is refused."""
    import io
    from guminode import agent, cli, client, terminal
    evil = "ok\x1b]52;c;ZXZpbA==\x07\x1b[2J\x1b[1A\rfake\x9b31m\x00\u202egnp.exe\tend\nnext é 日本 👍"
    safe = terminal.clean(evil)
    c.ok(safe == "ok\u241b]52;c;ZXZpbA==\u241b[2J\u241b[1Afake31mgnp.exe\tend\nnext é 日本 👍", "control codes are taken out, text stays", safe)
    c.ok("".join(terminal.clean(ch) for ch in evil) == safe, "the same when the text arrives in pieces")
    frames = [dict(t="piece", text=evil), dict(t="note", text="reconnecting" + evil), dict(t="piece", text=evil), dict(t="done")]
    real_req, real_err = client.request, sys.stderr
    class Tty(io.StringIO):
        def isatty(self):
            return True
    try:
        for name, out, no_smooth in (("steady", Tty(), False), ("direct", Tty(), True), ("piped", io.StringIO(), True)):
            client.request = lambda *a, **k: iter([dict(f) for f in frames])
            sys.stderr = io.StringIO()
            a = argparse.Namespace(insecure=False, no_smooth=no_smooth, json=False)
            cli._ask([], {}, a, out)
            shown = out.getvalue() + sys.stderr.getvalue()
            c.ok(out.getvalue() == safe + safe and not terminal._BAD.search(shown), "%s chat output is clean" % name, shown)
    finally:
        client.request, sys.stderr = real_req, real_err
    said = io.StringIO()
    ag = agent.Agent.__new__(agent.Agent)
    ag.out, ag.tty, ag.line, ag.last_line, ag.plock = said, False, "", "", threading.RLock()
    ag.say("mac " + evil)
    ag.show("status " + evil)
    c.ok(not terminal._BAD.search(said.getvalue()) and "fake" in said.getvalue(), "names and messages from other Macs are clean too")


@test(fast=True)
def starting_does_not_wait_for_a_name_server(c):
    """Offline, looking up this Mac's own name can take half a minute.  Starting must not do it."""
    import socket
    from http.server import BaseHTTPRequestHandler
    from guminode import api, control, webserver
    real = socket.getfqdn
    asked = []
    socket.getfqdn = lambda *a: asked.append(a) or "name"
    try:
        webserver.Server(("127.0.0.1", 0), BaseHTTPRequestHandler).server_close()
    finally:
        socket.getfqdn = real
    c.ok(not asked, "no name is looked up")
    c.ok(all(m.Server is webserver.Server and not hasattr(m, "ThreadingHTTPServer") for m in (api, control)),
         "the API and the dashboard both use that server")


@test(fast=True)
def planner_unit(c):
    """The planner by itself."""
    from guminode import plan as P
    from guminode.model import Layout
    L = Layout([1000] * 40, 300, 500)
    V = P.NodeView
    p = P.make_plan(L, [V("b", "Mac B", 22000), V("a", "Mac A", 24000, local=True)])
    c.ok(p.ok and p.cuts() == [("a", 0, 21), ("b", 21, 40)], "two Macs: the coordinator's first, cut in proportion to budgets", p.text())
    p = P.make_plan(L, [V("a", "Mac A", 60000, local=True), V("b", "Mac B", 60000)])
    c.ok(p.cuts() == [("a", 0, 40)] and [(e.node, e.slice) for e in p.extras] == [("b", 0)] and "warm spare for Mac A" in p.text(),
         "one Mac is enough: no network crossing; the other becomes the warm spare", p.text())
    p = P.make_plan(L, [V("a", "Mac A", 12000, local=True), V("b", "Mac B", 8000), V("c", "Mac C", 99999, has_model=False),
                        V("d", "Mac D", 50000, stage=3, why="its owner guard says unloaded (on_battery)")])
    c.ok(not p.ok and p.missing == 42840 - 20000 and "Mac C: cannot help: model files not complete" in p.message
         and "Mac D: cannot help: its owner guard says unloaded (on_battery)" in p.message and "22.8 kB is missing" in p.message,
         "not enough memory: the exact shortfall, and why each Mac that cannot help cannot", p.message)
    p = P.make_plan(L, [V("a", "A", 30000, local=True), V("b", "B", 30000, risk=0.1), V("c", "C", 30000, risk=0.6),
                        V("d", "D", 40000), V("e", "E", 40000)], redundancy="auto")
    c.ok(len(p.slices) == 2 and p.nodes() == ["a", "d"] and len(p.extras) == 2 and all(e.kind == "standby" for e in p.extras),
         "as few Macs in the chain as possible (largest budgets first); more leftover memory becomes standbys", p.text())
    p2 = P.make_plan(L, [V("a", "A", 30000, local=True), V("d", "D", 40000)], redundancy="none")
    c.ok(not p2.extras, "--redundancy none")
    big = Layout([100, 100, 100, 5000, 5000], 0, 0)
    p = P.make_plan(big, [V("a", "A", 6000, local=True), V("b", "B", 6000)], redundancy="none")
    c.ok(p.cuts() == [("a", 0, 4), ("b", 4, 5)], "unequal layers: cut where the bytes balance", p.text())
    p = P.make_plan(big, [V("a", "A", 5500, local=True), V("b", "B", 5500)])
    c.ok(not p.ok and "no way of cutting" in p.message, "enough in total but no cut fits: said plainly", p.message)
    cur = P.make_plan(L, [V("a", "A", 24000, local=True), V("b", "B", 22000)])
    new = P.make_plan(L, [V("a", "A", 23000, local=True), V("b", "B", 22500)], keep=cur)
    c.ok(new.cuts() == cur.cuts() and not P.better(new, cur, "a"), "a little budget drift moves no layers")
    new = P.make_plan(L, [V("a", "A", 50000, local=True), V("b", "B", 22500)], keep=cur)
    c.ok(new.cuts() == [("a", 0, 40)] and P.better(new, cur, "a"), "a real gain (one Mac now suffices) is taken")
    cur = P.make_plan(L, [V("a", "A", 24000, local=True), V("c", "C", 22000)], redundancy="none")
    new = P.make_plan(L, [V("a", "A", 24000, local=True), V("b", "B", 30000), V("c", "C", 22000)], keep=cur)
    c.ok(new.cuts() == cur.cuts() and [(e.node, new.slices[e.slice].node) for e in new.extras] == [("b", "c")],
         "a Mac that returns does not push a working Mac out: it becomes the spare", new.text())


@test()
def insecure_mode(c):
    """--insecure (debugging only): plain TCP, loudly labelled, no enrolment."""
    w = World()
    try:
        a = w.mac("mac-a", 8000)
        a.api_port = vmac.free_port()
        a.up("--insecure", "--model", MODEL, "--port", a.port, "--name", "mac-a", "--api-port", a.api_port)
        c.ok("INSECURE MODE: no encryption, no authentication" in a.output(), "the coordinator says INSECURE loudly", a.output())
        b = w.mac("mac-b", 9000)
        b.up("--insecure", "--model", MODEL, "--coordinator", "127.0.0.1:%d" % a.port, "--name", "mac-b")
        end = time.time() + 20
        st = {}
        while time.time() < end and not (st.get("serving") and len(st["nodes"]) == 2):
            time.sleep(0.3)
            p = a.run("status", "--json", "--insecure", "127.0.0.1:%d" % a.port)
            st = json.loads(p.stdout) if p.returncode == 0 else {}
        c.ok(st.get("serving") and st.get("secure") is False and len(st["nodes"]) == 2, "two Macs serve without enrolment", st)
        p = a.run("chat", "plain", "--json", "--temperature", 0, "--max-tokens", 20, "--insecure", "127.0.0.1:%d" % a.port)
        r = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {}
        c.ok(r.get("ids") == ref_greedy("plain", 20), "chat over plain TCP == reference", p.stderr)
        p = a.run("status", "--insecure", "127.0.0.1:%d" % a.port)
        c.ok("INSECURE MODE" in p.stdout, "`status` labels it too", p.stdout)
    finally:
        w.close()


@test()
def renewal_when_first_mac_is_firewalled(c):
    """Certificates that live one minute; the first Mac cannot accept connections, so the other
    Mac cannot renew the ordinary way.  It renews over the link the coordinator opened."""
    from guminet import enroll
    w = World(env={"GUMI_RENEW_CHECK_S": "2"})
    try:
        a = w.mac("mac-a", 8000, firewall="refuse")
        a.enrol_port = vmac.free_port()
        a.run("init", "--name", "mac-a", "--model", MODEL, "--port", a.port, "--enrol-port", a.enrol_port,
              "--cert-days", 60.0 / 86400, check=True)
        a.up()
        b = w.mac("mac-b", 9000)
        j = b.popen("join", w.invite(a), "--name", "mac-b", "--port", b.port, "--wait", 40)
        addr = None
        while addr is None:
            line = j.stdout.readline()
            if not line:
                break
            m = re.search(r"gumi admit (\S+)", line)
            addr = m.group(1) if m else None
        a.run("admit", addr, check=True)
        j.communicate(timeout=30)
        net = json.load(open(os.path.join(b.home, "node.json")))["network"]
        exp0 = enroll.cert_expiry(net, os.path.join(b.home, "net"))
        b.up()
        w.wait_status(b, serving(2, 2), what="serving")
        end = time.time() + 60
        exp1 = exp0
        while time.time() < end and exp1 <= exp0:
            time.sleep(1.0)
            exp1 = enroll.cert_expiry(net, os.path.join(b.home, "net"))
        c.ok(exp1 > exp0, "mac-b got a new certificate over the coordinator's link (%.0f s later expiry)" % (exp1 - exp0))
        wait = exp0 - time.time() + 4
        if wait > 0:
            time.sleep(wait)
        st = w.wait_status(b, serving(2, 2), what="serving after the first certificates expired", timeout=30)
        r = a.chat("renewed", "--temperature", 0, "--max-tokens", 20)
        c.ok(r.get("ids") == ref_greedy("renewed", 20), "after the original certificates expired the group still answers", r.get("error"))
    finally:
        w.close()


# =========================================================================== the control server (macOS app / dashboard)
STATUS_KEYS = {"version", "state", "state_detail", "me", "network", "nodes", "plan", "last_answer", "api", "warnings", "busy"}
ME_KEYS = {"device_id", "name", "role", "is_coordinator", "chip", "ram_bytes", "offered_bytes", "used_bytes", "layers",
           "guard_stage", "guard_reasons", "awdl", "awdl_helper", "on_ac", "model_present"}
NODE_KEYS = {"device_id", "name", "online", "role", "layers", "spare_for", "offered_bytes", "used_bytes", "rtt_ms", "awdl",
             "guard_stage", "chip", "last_seen_s"}


@test(fast=True)
def control_api_first_run(c):
    """The whole first-run flow through the local control API on two virtual Macs, as the macOS
    app will drive it; and the API's defences against other web pages."""
    import stat as _stat
    import subprocess
    w = World()
    try:
        a, b = w.mac("mac-a", 8000), w.mac("mac-b", 9000)
        a.api_port, a.enrol_port = vmac.free_port(), vmac.free_port()
        ctl = a.app_serve("--model", MODEL, "--port", a.port, "--enrol-port", a.enrol_port, "--api-port", a.api_port)
        b.app_serve("--port", b.port)
        cj = os.path.join(a.home, "control.json")
        d = json.load(open(cj))
        c.ok(d["port"] == ctl["port"] and d["token"] == ctl["token"] and len(d["token"]) >= 32 and d["version"] == 1
             and d["pid"] == a.proc.pid and _stat.S_IMODE(os.stat(cj).st_mode) == 0o600,
             "control.json: port, token, pid, version; mode 0600; same as the CONTROL line", d)
        code, st = a.ctl("GET", "/api/status")
        c.ok(code == 200 and st["state"] == "not_set_up" and STATUS_KEYS <= set(st) and ME_KEYS <= set(st["me"])
             and st["network"] is None and st["nodes"] == [], "before set-up: state not_set_up, every key present", st)
        # ---- defences
        c.ok(a.ctl("GET", "/api/status", token=False)[0] == 401 and a.ctl("GET", "/api/status", token="0" * 48)[0] == 401
             and a.ctl("POST", "/api/start", {}, token=False)[0] == 401, "missing or wrong token: 401")
        c.ok(a.ctl("GET", "/api/status", headers={"Host": "evil.example:%d" % ctl["port"]})[0] == 403
             and a.ctl("GET", "/", token=False, headers={"Host": "evil.example"})[0] == 403,
             "a Host header that is not this server's own: 403 (DNS rebinding)")
        r = a.ctl("POST", "/api/init", {"name": "x"}, headers={"Origin": "http://evil.example"})
        c.ok(r[0] == 403 and r[1]["error"]["code"] == "cross_origin" and a.ctl("OPTIONS", "/api/init", token=False)[0] == 403,
             "a cross-origin POST (and a preflight) is refused", r)
        r = a.ctl("POST", "/api/init", raw_body=b'{"name":"x"}', ctype="text/plain")
        c.ok(r[0] == 415, "a POST that is not application/json: 415", r)
        r1, r2 = a.ctl("GET", "/api/start"), a.ctl("GET", "/api/init?name=x")
        c.ok(r1[0] == 404 and r2[0] == 404 and a.ctl("GET", "/api/status")[1]["state"] == "not_set_up"
             and not os.path.exists(os.path.join(a.home, "node.json")), "GET never changes state")
        conn = __import__("http.client").client.HTTPConnection("127.0.0.1", ctl["port"], timeout=10)
        conn.request("GET", "/")
        resp = conn.getresponse()
        html = resp.read().decode()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        c.ok(resp.status == 200 and "access-control-allow-origin" not in hdrs and "default-src 'none'" in hdrs.get("content-security-policy", ""),
             "the dashboard is served without the token, with a strict content policy and no CORS header", hdrs)
        import html.parser as hp

        class P(hp.HTMLParser):
            def __init__(self):
                super().__init__()
                self.stack, self.bad, self.ext, self.ids = [], [], [], set()

            def handle_starttag(self, tag, attrs):
                at = dict(attrs)
                if at.get("id"):
                    self.ids.add(at["id"])
                for k in ("src", "href"):
                    if at.get(k):
                        self.ext.append(at[k])
                if tag not in ("meta", "input", "br", "link", "img"):
                    self.stack.append(tag)

            def handle_endtag(self, tag):
                if not self.stack or self.stack.pop() != tag:
                    self.bad.append(tag)
        prs = P()
        prs.feed(html)
        js = re.search(r"<script>(.*)</script>", html, re.S).group(1)
        used = set(re.findall(r'\$\("([a-z0-9-]+)"\)', js))
        c.ok(not prs.bad and not prs.stack and not prs.ext and "http://" not in html.replace("http://127.0.0.1:port", "")
             and "https://" not in html and used <= prs.ids and "localStorage" not in js,
             "dashboard: well-formed, self-contained (no external resource), every element the script uses exists, no localStorage",
             (prs.bad, prs.stack, prs.ext, sorted(used - prs.ids)))
        jf = os.path.join(w.root, "dash.js")
        open(jf, "w").write(js)
        import shutil
        if shutil.which("node"):
            p = subprocess.run(["node", "--check", jf], capture_output=True, text=True)
            c.ok(p.returncode == 0, "dashboard: the script has no syntax errors (node --check)", p.stderr)
        # ---- first run: init on A, join on B, both through the API
        code, r = a.ctl("POST", "/api/init", {"name": "mac-a"})
        c.ok(code == 200 and r["invite"].startswith("gumi1:") and r["started"], "POST /api/init creates the network and returns an invite", r)
        code, r2 = a.ctl("POST", "/api/invite", {})
        c.ok(code == 200 and r2["invite"].startswith("gumi1:") and r2["invite"] != r["invite"] and r2["expires_s"] > 0,
             "POST /api/invite gives a fresh invite", r2)
        c.ok(b.ctl("POST", "/api/invite", {})[0] == 403 and b.ctl("POST", "/api/join", {"invite": "nonsense"})[0] == 400,
             "invite on a Mac that is not the coordinator, and a bad invite: clear errors")
        code, r = b.ctl("POST", "/api/join", {"invite": r2["invite"], "name": "mac-b"})
        c.ok(code == 200 and r["joined"] and r["started"], "POST /api/join enrols the second Mac", r)
        sa = a.wait_state(("serving",))
        sb = b.wait_state(("serving",), cond=lambda s: len(s["nodes"]) == 2)
        c.ok(sa["me"]["layers"] == [0, 6] and sb["me"]["layers"] == [6, 12] and sa["me"]["is_coordinator"] and not sb["me"]["is_coordinator"]
             and sa["network"]["members"] == 2 and sa["network"]["online"] == 2 and sa["network"]["n_layers"] == 12
             and all(NODE_KEYS <= set(n) for n in sa["nodes"]) and "mac-b: layers 6–12" in sa["plan"]["text"]
             and sa["plan"]["missing_bytes"] == 0 and sa["api"]["openai_url"] == "http://127.0.0.1:%d/v1" % a.api_port
             and sb["me"]["offered_bytes"] == 9000 and sb["me"]["used_bytes"] == 6000,
             "status reaches `serving` on both Macs, with the plan, the nodes and this Mac's share", (sa, sb))
        code, ev = a.ctl_stream("GET", "/api/events", max_events=1)
        c.ok(code == 200 and ev and ev[0]["state"] == "serving", "GET /api/events streams status events")
        # ---- chat pane
        code, ev = a.ctl_stream("POST", "/api/chat", {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 20, "temperature": 0})
        text = "".join(e.get("delta", "") for e in ev)
        c.ok(code == 200 and text and ev[-1].get("done") and ev[-1]["stats"]["completion_tokens"] == 20 and ev[-1]["stats"]["tok_s"],
             "POST /api/chat streams text, then done with the numbers", ev[-2:])
        code, ev2 = a.ctl_stream("POST", "/api/chat", {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": text},
                                                                      {"role": "user", "content": "more"}], "max_tokens": 10, "temperature": 0})
        c.ok(ev2[-1].get("done") and ev2[-1]["stats"]["reused_tokens"] >= 20, "the chat pane's follow-up re-uses the first turn", ev2[-1])
        st = a.wait_state(("serving",), cond=lambda s: s["last_answer"] is not None)
        la = st["last_answer"]
        c.ok(la["n_tokens"] == 10 and la["tokens_per_s"] and len(la["timing"]) == 2 and
             {"layers", "round_trip_ms", "engine_ms", "link_ms"} <= set(la["timing"][0]), "status has the last answer with its timing split", la)
        gen = {}

        def long_chat():
            gen["r"] = a.ctl_stream("POST", "/api/chat", {"messages": [{"role": "user", "content": "long"}], "max_tokens": 200000, "temperature": 0})
        th = threading.Thread(target=long_chat)
        th.start()
        a.wait_state(("serving",), cond=lambda s: s["busy"])
        code, r = a.ctl("POST", "/api/chat/cancel", {})
        th.join(20)
        c.ok(code == 200 and r["cancelled"] and not th.is_alive() and gen["r"][1][-1].get("done")
             and gen["r"][1][-1]["stats"]["completion_tokens"] < 200000, "POST /api/chat/cancel stops the answer", gen.get("r", [0, [0]])[1][-1])
        # ---- pause / resume, settings, stop / start
        c.ok(b.ctl("POST", "/api/pause", {})[0] == 200, "POST /api/pause")
        sb = b.wait_state(("paused",))
        sa = a.wait_state(("waiting_for_peers",), cond=lambda s: s["plan"]["missing_bytes"] > 0)
        c.ok(sa["plan"]["missing_bytes"] == 4600 and any(x["code"] == "not_enough_memory" for x in sa["warnings"]),
             "paused Mac: the coordinator says how much memory is missing", sa["plan"])
        b.ctl("POST", "/api/resume", {})
        b.wait_state(("serving",))
        code, r = b.ctl("POST", "/api/settings", {"max_memory_bytes": 7000, "think": True, "api_port": 9911, "start_at_login": True})
        c.ok(code == 200 and "max_memory_bytes" in r["applied_live"] and r["needs_restart"] == ["api_port"] and r["settings"]["start_at_login"],
             "POST /api/settings: says what was applied live and what needs a restart", r)
        sb = b.wait_state(("serving",), cond=lambda s: s["me"]["offered_bytes"] == 7000)
        code, r = b.ctl("GET", "/api/settings")
        c.ok(r["settings"]["max_memory_bytes"] == 7000 and json.load(open(os.path.join(b.home, "settings.json")))["think"] is True
             and b.ctl("POST", "/api/settings", {"awdl": "sometimes"})[0] == 400,
             "the memory ceiling is applied live, settings persist, a bad value is refused", r)
        code, r = a.ctl("GET", "/api/devices")
        c.ok(code == 200 and len(r["devices"]) == 2 and b.ctl("GET", "/api/devices")[0] == 403, "GET /api/devices on the coordinator only", r)
        c.ok(a.ctl("POST", "/api/model/download", {})[0] == 400, "model download is refused when there is nothing to download")
        c.ok(b.ctl("POST", "/api/stop", {})[0] == 200, "POST /api/stop")
        sb = b.wait_state(("stopped",))
        c.ok(len(b.pids()) <= 1 or not any(vmac.pid_alive(p) for p in b.pids()[1:]), "stopped: the workers are gone, the control server still answers")
        b.ctl("POST", "/api/start", {})
        b.wait_state(("serving",))
        a.wait_state(("serving",), cond=lambda s: any(n["name"] == "mac-b" and n["layers"] for n in s["nodes"]))
        code, r = a.ctl("POST", "/api/revoke", {"device_id": sb["me"]["device_id"]})
        sa = a.wait_state(("waiting_for_peers",), cond=lambda s: any(n["name"] == "mac-b" and not n["online"] for n in s["nodes"]))
        c.ok(code == 200 and [n for n in sa["nodes"] if n["name"] == "mac-b" and not n["online"]], "POST /api/revoke drops the Mac", (r, sa["nodes"], sa["state_detail"]))
        # ---- `open`, and leaving
        p = a.run("open", "--print")
        c.ok(p.stdout.strip() == "http://127.0.0.1:%d/#token=%s" % (ctl["port"], ctl["token"]), "`gumi open --print` gives the dashboard address with the token fragment", p.stdout)
        pids = a.pids()
        os.kill(a.proc.pid, 15)
        a.proc.wait(20)
        c.ok(not os.path.exists(cj), "control.json is removed on a clean exit")
        no_processes(c, a, pids, "nothing of that Mac is left running")
    finally:
        w.close()


@test()
def control_api_reverse_join_and_parent_death(c):
    """Through the control API: join when the first Mac cannot be reached (the error carries the
    address to admit), admit from the first Mac; and app-serve --foreground exits with its parent."""
    import subprocess
    w = World()
    try:
        a = w.found("mac-a", 8000, firewall="refuse")
        a.up()
        a.read_control()
        b = w.mac("mac-b", 9000)
        b.app_serve("--port", b.port)
        code, r = b.ctl("POST", "/api/join", {"invite": w.invite(a), "name": "mac-b", "wait_s": 40}, timeout=120)
        addr = (r.get("error") or {}).get("admit_address")
        c.ok(code == 503 and r["error"]["code"] == "founder_unreachable" and addr and "admit" in r["error"]["text"].lower(),
             "join: the first Mac is unreachable -> a clear error with the address to admit", r)
        st = b.ctl("GET", "/api/status")[1]
        c.ok(st["state"] == "not_set_up" and st["join_pending"]["admit_address"] == addr and addr in st["state_detail"],
             "status says it is waiting to be admitted", st["state_detail"])
        code, r = a.ctl("POST", "/api/admit", {"address": addr})
        c.ok(code == 200 and r["device_id"].startswith("mac-b"), "POST /api/admit on the first Mac enrols it", r)
        sb = b.wait_state(("serving",), timeout=40)
        c.ok(sb["join_pending"] is None and sb["me"]["layers"] == [6, 12], "the waiting Mac continues by itself and serves", sb["state_detail"])
        code, ev = b.ctl_stream("POST", "/api/chat", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 5})
        c.ok(ev and "error" in ev[-1], "chat on a Mac that cannot reach the coordinator ends with an error event, not a hang", ev)
        # app-serve --foreground under a parent that dies
        cc = w.mac("mac-c", 5000)
        launcher = ("import subprocess,sys,time\np=subprocess.Popen([sys.executable,'-m','guminode','app-serve','--foreground'],"
                    "stdin=subprocess.PIPE)\nprint(p.pid,flush=True)\ntime.sleep(600)\n")
        par = subprocess.Popen([sys.executable, "-c", launcher], env=cc.env(), stdout=subprocess.PIPE, text=True, cwd=w.root)
        child = int(par.stdout.readline())
        end = time.time() + 15
        while time.time() < end and not os.path.exists(os.path.join(cc.home, "control.json")):
            time.sleep(0.1)
        ok_up = os.path.exists(os.path.join(cc.home, "control.json"))
        par.kill()
        par.wait()
        end = time.time() + 10
        while time.time() < end and vmac.pid_alive(child):
            time.sleep(0.1)
        c.ok(ok_up and not vmac.pid_alive(child) and not os.path.exists(os.path.join(cc.home, "control.json")),
             "app-serve --foreground exits (and removes control.json) when its parent dies")
    finally:
        w.close()


# =========================================================================== history
def history_of(mac):
    d = os.path.join(mac.home, "history")
    recs, blob = [], ""
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        text = open(os.path.join(d, f)).read()
        blob += text
        recs += [json.loads(line) for line in text.splitlines()]
    return recs, blob


@test(fast=True)
def history_one_mac(c):
    """One Mac, one answer: records are written, hold no text or session id, and `history` prints."""
    w = World()
    try:
        a = w.found("mac-a", 14000)
        a.up()
        w.wait_status(a, serving(1, 1), what="serving on one Mac")
        r = a.chat("ZQXMARKER", "--temperature", 0, "--max-tokens", 4, "--session", "sess-ZQXMARKER")
        a.stop()
        recs, blob = history_of(a)
        c.ok("error" not in r and {"answer", "node", "plan", "sample"} <= {x["kind"] for x in recs} and "ZQXMARKER" not in blob,
             "history has all record kinds and no text or session id", (r.get("error"), blob))
        p = a.run("history")
        c.ok(p.returncode == 0 and "Per model" in p.stdout, "`history` prints", p.stdout + p.stderr)
    finally:
        w.close()


@test()
def history_numbers_only(c):
    """Join, two answers from different origins, one Mac leaves politely, one is killed: the
    coordinator's history has the records and no text or client session id; --no-history writes nothing."""
    import stat
    mark = "ZQXMARKER"
    w = World()
    try:
        a = w.found("mac-a", 14000)
        a.up("--no-history")
        a.chat(mark, "--temperature", 0, "--max-tokens", 4)
        a.stop()
        c.ok(not os.path.exists(os.path.join(a.home, "history")), "up --no-history writes nothing")
        a.up()
        b = w.join(a, "mac-b", 9000)
        b.up()
        w.wait_status(a, lambda s: s["serving"] and sum(n["connected"] for n in s["nodes"]) == 2, what="two Macs")
        r = a.chat(mark, "--temperature", 0, "--max-tokens", 6, "--session", "sess-" + mark)
        code, body = a.http("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": mark}],
                            "max_tokens": 5}, headers={"X-Gumi-Session": "http-" + mark})
        c.ok("error" not in r and code == 200, "two answers", (r.get("error"), code))
        b.stop()
        w.wait_status(a, lambda s: sum(n["connected"] for n in s["nodes"]) == 1, what="mac-b gone")
        b.up()
        w.wait_status(a, lambda s: sum(n["connected"] for n in s["nodes"]) == 2, what="mac-b back")
        time.sleep(0.5)
        b.kill()
        w.wait_status(a, lambda s: sum(n["connected"] for n in s["nodes"]) == 1, what="mac-b killed")
        time.sleep(0.5)
        recs, blob = history_of(a)
        by = {k: [x for x in recs if x["kind"] == k] for k in ("answer", "node", "plan", "sample")}
        ans = by["answer"]
        want = {"model", "origin", "via", "prompt_tokens", "reused_tokens", "new_tokens", "seconds", "first_token_s",
                "tok_s", "concurrent", "handlers", "ok", "stop"}
        c.ok(len(ans) == 2 and all(want <= set(x) and x["ok"] and x["handlers"] for x in ans) and
             [x["via"] for x in ans] == ["chat", "api"] and ans[0]["origin"].startswith("mac-a") and
             ans[1]["origin"] == "api" and ans[0]["new_tokens"] == 6 and ans[0]["stop"] == "max_tokens",
             "answer records: fields, origins, handlers", ans)
        ev = [(x["event"], x["why"]) for x in by["node"] if x["device"].startswith("mac-b")]
        c.ok(ev[:3] == [("online", None), ("goodbye", None), ("offline", "goodbye")] and ev[3] == ("online", None)
             and ev[-1][0] == "dropped", "node records: join, polite leave, kill", ev)
        c.ok(by["plan"] and by["plan"][0]["why"] == "start" and by["plan"][0]["slices"][0]["bytes"] > 0
             and by["sample"] and "per_node" in by["sample"][0], "plan and sample records", (by["plan"], by["sample"][:1]))
        c.ok(mark not in blob and "127.0.0.1" not in blob, "no prompt, session id or address in the history")
        d = os.path.join(a.home, "history")
        c.ok(stat.S_IMODE(os.stat(d).st_mode) == 0o700 and
             all(stat.S_IMODE(os.stat(os.path.join(d, f)).st_mode) == 0o600 for f in os.listdir(d)), "0700 folder, 0600 files")
        p = a.run("history")
        j = a.run("history", "--json", "--days", "1")
        s = json.loads(j.stdout) if j.returncode == 0 else {}
        mb = [m for d, m in s.get("macs", {}).items() if d.startswith("mac-b")]
        c.ok(p.returncode == 0 and "Per model" in p.stdout and s["totals"]["answers"] == 2 and mb and mb[0]["drops"] == 1
             and mb[0]["sessions"] == 2, "`history` summarises", p.stdout + p.stderr + j.stdout)
        a.stop()
        c.ok(not os.path.exists(os.path.join(b.home, "history")), "a worker records nothing")
    finally:
        w.close()


# =========================================================================== health: blips, crashes, hangs (HEALTH.md)
class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def monitor(**kw):
    from guminode import health as HL
    clk, recs = Clock(), []
    return HL.Monitor(HL.Config(env={}, **kw), clock=clk, wall=clk, on_blip=recs.append), clk, recs


def run_link(m, clk, key, seconds, rtt=lambda: 0.010, until=None):
    """Simulated time: a ping every heartbeat, its answer one round trip later (in order), a tick
    every 50 ms.  Returns every state change."""
    out, arrivals, last, nxt, end = [], [], 0.0, clk.t, clk.t + seconds
    while clk.t < end:
        if clk.t >= nxt:
            nxt += m.cfg.heartbeat_s
            last = max(last, clk.t + rtt())
            arrivals.append(last)
        while arrivals and arrivals[0] <= clk.t:
            arrivals.pop(0)
            m.heard(key, beat=True)
        out += m.tick()
        clk.t += 0.01
    return out


def silent(m, clk, seconds, step=0.05):
    out, end = [], clk.t + seconds
    t0 = max(p.last_heard for p in m.peers.values())        # times are counted from the last sign of life
    while clk.t < end:
        clk.t += step
        out += [(round(clk.t - t0, 2), HL_NAMES[st], why) for _, _, st, why in m.tick()]
    return out


HL_NAMES = ("healthy", "suspect", "probably gone", "gone")


@test(fast=True)
def health_detector_on_simulated_time(c):
    """The detector and the state machine alone, on an injected clock: thresholds, evidence, jitter."""
    import random
    from guminode import health as HL, testnet
    K = ("b", 0)
    m, clk, recs = monitor()
    m.attached(K, "boot1")
    c.ok(run_link(m, clk, K, 20) == [] and 0.7 < m.row(K)["suspect_after_s"] < 1.0, "a steady link: never suspected, limit about 1 s", m.row(K))
    s = silent(m, clk, 20)
    c.ok([x[1] for x in s] == ["suspect", "probably gone", "gone"] and s[0][0] < 1.1 and 2.9 < s[1][0] < 3.3 and 14.9 < s[2][0] < 15.3,
         "silence: suspect in about 1 s, probably gone at 3 s, gone at 15 s", s)
    m.heard(K)
    c.ok(m.tick() == [] and m.state(K) == HL.GONE, "a late message of a dead connection does not revive a Mac that is gone")
    m.attached(K, "boot1")
    c.ok([x[2] for x in m.tick()] == [HL.HEALTHY], "a new connection does")
    silent(m, clk, 0.3)

    # the AWDL-on distribution: 2,000 token steps with a heartbeat clock running beside them
    worst = []
    for seed in range(5):
        rng = random.Random(seed)
        m, clk, recs = monitor()
        m.attached(K, "b")
        ch, steps = [], 0
        while steps < 2000:
            ch += run_link(m, clk, K, 1.0, rtt=lambda: testnet.awdl_ms(rng) / 1e3)
            steps += 1000 / (35 + 27)           # a step: about 35 ms of compute and a jittery hop
        worst.append(max([x[2] for x in ch] or [0]))
        slack = m.row(K)["suspect_after_s"]
    c.ok(max(worst) == HL.HEALTHY and slack > 1.0, "AWDL on, 5 x 2,000 steps: not one false alarm, and more slack than a steady link",
         (worst, slack))
    # steps one by one: each round trip itself is graded as the chain does it
    rng = random.Random(9)
    bad = [x for x in (0.035 + testnet.awdl_ms(rng) / 1e3 for _ in range(2000)) if m.grade(K, x) >= HL.SUSPECT]
    c.ok(not bad, "no single step of 2,000 on that link is late enough to be suspected", bad)

    def fresh(**kw):
        m, clk, recs = monitor(**kw)
        m.attached(K, "boot1")
        run_link(m, clk, K, 5)
        m.heard(K)
        return m, clk, recs
    m, clk, recs = fresh()
    m.refused(K)
    s = silent(m, clk, 0.1)
    c.ok(s and s[0][1:] == ("gone", "refused") and s[0][0] <= 0.05, "connection refused: gone at once", s)
    m, clk, recs = fresh()
    m.goodbye(K)
    c.ok(silent(m, clk, 0.1)[0][1:] == ("gone", "goodbye"), "goodbye: gone at once")
    silent(m, clk, 20)
    c.ok(recs == [], "a goodbye is not recorded as a blip", recs)
    m, clk, recs = fresh()
    m.heard(("stranger", 0))
    m.hint(("stranger", 0), risky=True)
    c.ok(("stranger", 0) not in m.peers, "a Mac that was turned away at the greeting (another release) is never waited for")
    m.closed(K)
    silent(m, clk, 0.5)
    m.revoked(K)
    c.ok(silent(m, clk, 0.1)[0][1:] == ("gone", "revoked") and m.undecided() == [] and not silent(m, clk, 20) and recs == [],
         "revoked while its place was being kept: gone at once, nothing waits for it, not a blip", recs)
    m, clk, recs = fresh()
    m.announce(K)
    c.ok(run_link(m, clk, K, 2) == [], "announced (guard: about to leave), still talking: still used")
    s = silent(m, clk, 2)
    c.ok(s[0][1:] == ("gone", "announced") and s[0][0] < 1.1, "announced and then quiet: gone at the first suspicion", s)
    m, clk, recs = fresh()
    m.closed(K)
    s = silent(m, clk, 20)
    c.ok([x[1:] for x in s] == [("suspect", "closed"), ("probably gone", "closed"), ("gone", "closed")] and s[0][0] < 0.2
         and 2.9 < s[1][0] < 3.3 and 14.9 < s[2][0] < 15.3,
         "its end closed the connection and nothing comes back: suspected at once, gone after 15 s, like silence", s)
    m, clk, recs = fresh()
    m.hint(K, risky=True)
    a = silent(m, clk, 20)
    m, clk, recs = fresh()
    m.hint(K, wired=True)
    b = silent(m, clk, 20)
    c.ok(a[2][0] < 9.2 and 18.5 < b[2][0] < 19.2, "at risk of leaving: shorter; on a cable: longer", (a, b))
    m, clk, recs = fresh()
    silent(m, clk, 2)
    m.unreachable(K)
    s = silent(m, clk, 8)
    c.ok(s[-1][1] == "gone" and 7.9 < s[-1][0] < 8.3, "another Mac cannot reach it either: gone after 8 s of silence", s)

    m, clk, recs = fresh()
    clk.t += 60
    c.ok(m.tick() == [] and m.state(K) == HL.HEALTHY, "the coordinator itself slept for a minute: nobody is blamed")
    m, clk, recs = fresh()
    for _ in range(3):                              # three gaps within a second of each other are one incident
        silent(m, clk, 1.5)
        run_link(m, clk, K, 0.5)
    run_link(m, clk, K, 2)
    c.ok(len(recs) == 1 and recs[0]["outcome"] == "resumed" and recs[0]["deepest"] == "suspect", "one record per incident", recs)

    m, clk, recs = fresh(probe_s=2, probe_timeout_s=3)
    c.ok(m.probe_due(K, False) == "full" and m.probe_due(K, False) is None, "idle: a full engine check, one at a time")
    m.probe_reply(K, True)
    ch = run_link(m, clk, K, 3)
    c.ok(ch == [] and m.probe_due(K, True) == "ask", "answered: fine.  While answers are generated it only asks")
    m.probe_reply(K, True, busy_s=20.0, busy_n=4000)
    c.ok(run_link(m, clk, K, 1) == [], "20 s into a prompt of 4,000 tokens is not stuck")
    m.probe_due(K, True)
    m.probe_reply(K, True, busy_s=4.0, busy_n=1)
    c.ok(run_link(m, clk, K, 2.9) == [], "4 s in one token is late, but one slow call is not a reason to act")
    m.probe_reply(K, True, busy_s=6.9, busy_n=1)
    c.ok(run_link(m, clk, K, 3.1) == [], "the same at the next check, before it counts again")
    m.probe_reply(K, True, busy_s=10.0, busy_n=1)
    c.ok(run_link(m, clk, K, 3.1) == [], "two strikes: still nothing")
    m.probe_reply(K, True, busy_s=13.1, busy_n=1)
    c.ok([x[2:] for x in run_link(m, clk, K, 1)] == [(HL.GONE, "stuck")], "three in a row, 3 s apart, with no good check between: stuck")
    m.attached(K, "boot1")
    c.ok(m.tick() == [], "the same process reconnecting is still stuck")
    c.ok(m.attached(K, "boot2") and m.tick()[0][2] == HL.HEALTHY, "a new process is not, and is known to be new")
    m, clk, recs = fresh(probe_s=2, probe_timeout_s=3)
    ch = []
    for i in range(3):
        c.ok(ch == [], "pings answered but not the check, %d times: nothing yet" % i, ch)
        m.probe_due(K, False)
        ch += run_link(m, clk, K, 4)
    c.ok((HL.GONE, "stuck") in [x[2:] for x in ch], "pings answered but not the check, three times: stuck")
    m, clk, recs = fresh(probe_s=0)
    clk.t += 0.9
    c.ok(m.probe_due(K, False) is None and m.probe_due(K, True) is None, "probe_s = 0 switches the check off")
    cf = HL.Config({"grace_s": 30, "probe_s": 9}, env={"GUMI_HEALTH_PROBE_S": "7", "GUMI_HEALTH_GRACE_S": "x"})
    c.ok((cf.grace_s, cf.probe_s, cf.suspect_min_s) == (30, 7, 0.8), "settings.json, then the environment; nonsense is ignored")


class Faulty:
    """A world whose worker Macs can be cut off, with what the health tests ask again and again."""
    PROMPT = "Tell me a long story."

    def __init__(self, macs, args=(), **env):
        self.w = World(env=dict({"GUMI_TEST_HOP_MS": "4"}, **env))
        self.a = self.w.found("mac-a", 7000)
        self.a.up_args = list(args)
        self.a.up()
        self.macs = []
        for i in range(macs - 1):
            m = self.w.join(self.a, "mac-" + "bcd"[i], 7000)
            m.faults = True
            m.up()
            self.macs.append(m)

    def wait(self, n_macs, n_slices, cond=lambda s: True, timeout=30):
        return self.w.wait_status(self.a, lambda s: serving(n_macs, n_slices)(s) and cond(s), timeout=timeout, what="%d Macs, %d slices" % (n_macs, n_slices))

    def blips(self, n=1, timeout=14):
        """The history's blip records once there are n (they are written when the incident is over)."""
        end = time.time() + timeout
        while True:
            r = [x for x in history_of(self.a)[0] if x["kind"] == "blip"]
            if len(r) >= n or time.time() > end:
                return r
            time.sleep(0.2)

    def run(self, action, n=260, after=40):
        seen, stop = [], threading.Event()

        def look():
            while not stop.wait(0.25):
                try:
                    seen.append(self.a.status())
                except Failed:
                    pass
        th = threading.Thread(target=look, daemon=True)
        th.start()
        r = stream_and(self.a, n, after, action, self.PROMPT)
        stop.set()
        th.join(10)
        r["states"] = [{x["name"]: (x.get("health") or {}).get("state") for x in s["nodes"]} for s in seen]
        r["replans"] = self.a.status()["replans"]
        return r


def undisturbed(f, n=260):
    r = stream_and(f.a, n, 10 ** 9, None, f.PROMPT)
    if r["ids"] != reference_generate(r["prompt"], n, MODEL):
        raise Failed("the undisturbed run itself is wrong: %s" % r["err"])
    return r["ids"]


def reconnecting(r):
    return [x for x in r["notes"] if "reconnecting" in x]


def loads(st):
    return {n["name"]: (n.get("last_load"), n["held"]) for n in st["nodes"]}


@test(fast=True)
def blip_short_resumes(c):
    """Two Macs; one is off the network for 0.3 s, then for 2 s, in the middle of an answer: no
    reload, no replay, the same tokens; `status`, `health` and the history say what happened."""
    f = Faulty(2)
    try:
        st = f.wait(2, 2)
        ref = undisturbed(f, 140)
        b = f.macs[0]
        before = loads(st)
        r = f.run(lambda: b.blip(0.3), n=140)
        c.ok(r["ids"] == ref and r["rec"] == [] and r["replans"] == 0, "0.3 s: the same tokens as undisturbed", r["err"] or r["notes"])
        c.ok(not r["notes"] and all(s.get("mac-b") in ("healthy", "suspect") for s in r["states"]), "0.3 s: nobody is told anything", (r["notes"], r["states"]))
        n0 = len(f.blips(0))
        # the link remembers its last 64 heartbeats (16 s): until the gap just made is forgotten, 2 s of
        # silence is hardly late and "suspect" lasts a tenth of a second, too short to be seen in `status`
        f.wait(2, 2, lambda s: all(n["health"]["suspect_after_s"] < 1.3 for n in s["nodes"]))
        r = f.run(lambda: b.blip(2.0), n=140)
        c.ok(r["ids"] == ref and r["rec"] == [] and r["replans"] == 0, "2 s: the same tokens as undisturbed, no re-plan", r["err"] or r["notes"])
        c.ok(r["notes"] == ["reconnecting to mac-b ..."], "2 s: one short notice", r["notes"])
        c.ok("suspect" in [s.get("mac-b") for s in r["states"]], "2 s: status showed it as suspect", r["states"])
        st = f.wait(2, 2, lambda s: all(n["health"]["state"] == "healthy" for n in s["nodes"]))
        c.ok(loads(st) == before, "nothing was loaded again", (before, loads(st)))
        rec = f.blips(n0 + 1)[n0:]
        c.ok(len(rec) == 1 and rec[0]["device"].startswith("mac-b") and rec[0]["outcome"] == "resumed" and rec[0]["tokens_replayed"] <= 1
             and rec[0]["deepest"] in ("suspect", "probably_gone") and 1.5 < rec[0]["duration_s"] < 6, "history: one record, resumed, nothing replayed", rec)
        p = f.a.run("health")
        c.ok(p.returncode == 0 and "mac-b" in p.stdout and "healthy" in p.stdout and "jitter" in p.stdout, "`gumi health` prints the table", p.stdout + p.stderr)
        h = f.a.run("history")
        c.ok("Short interruptions" in h.stdout, "`gumi history` has a line for it", h.stdout)
    finally:
        f.w.close()


@test()
def blip_long_two_macs(c):
    """Two Macs, nobody else to turn to: 5 s and 10 s off the network are waited out (also with
    old connections that never carry another byte); past the grace the answer ends with a clear error."""
    f = Faulty(2)
    try:
        f.wait(2, 2)
        ref = undisturbed(f)
        b = f.macs[0]
        n = len(f.blips(0))
        for what, act in (("5 s", lambda: b.blip(5)), ("10 s", lambda: b.blip(10)), ("half-open connections", b.half_open)):
            r = f.run(act)
            c.ok(r["ids"] == ref and r["rec"] == [] and r["replans"] == 0, "%s: the same tokens, no re-plan" % what, r["err"] or r["notes"])
            c.ok(len(reconnecting(r)) == 1 and len(r["notes"]) <= 4, "%s: one notice" % what, r["notes"])
            rec = f.blips(n + 1)[n:]
            c.ok(len(rec) == 1 and rec[0]["outcome"] == "resumed" and rec[0]["tokens_replayed"] <= 1, "%s: recorded as resumed" % what, rec)
            n += len(rec)
            if what == "10 s":
                c.ok(any("keep-alive" in x for x in r["notes"]), "10 s: the HTTP stream is kept open with comment lines", r["notes"])
        ask = ("chat", "--temperature", 0, "--max-tokens", 400, "Say something long.")
        quiet = f.a.run(*ask, check=True)
        p = f.a.popen(*ask)
        f.w.wait_status(f.a, lambda s: s["busy"], what="answering")
        time.sleep(0.5)
        b.blip(5)
        out, err = p.communicate(timeout=60)
        c.ok(p.returncode == 0 and out == quiet.stdout and err.count("reconnecting") == 1 and "Laying" not in err,
             "`gumi chat`: one notice, the same text", (out[-200:], err))
        n = len(f.blips(n + 1))
        r = f.run(lambda: b.blip(24))
        c.ok(r["err"] is not None and "cannot hold the whole model" in r["err"] and r["text"], "past the grace: a clear error after what was generated",
             r["err"] or r["notes"])
        f.wait(2, 2)
        c.ok(undisturbed(f) == ref, "when the Mac is back the group serves again")
    finally:
        f.w.close()


@test()
def blip_three_macs_failover_and_replan(c):
    """Three Macs.  With a warm copy: a 10 s blip makes the copy take over, no re-plan.  Without
    one: 5 s is waited out, and past the grace the model is laid out again exactly once."""
    f = Faulty(3)
    try:
        st = f.wait(3, 2, lambda s: layers_of(s, "mac-c", "spare") or layers_of(s, "mac-b", "spare"))
        ref = undisturbed(f)
        p = f.macs[0] if layers_of(st, "mac-b") else f.macs[1]
        r = f.run(lambda: p.blip(10))
        c.ok(r["ids"] == ref and r["rec"] == [] and r["replans"] == 0, "a warm copy exists: it takes over inside the chain", r["err"] or r["notes"])
        rec = f.blips(1)
        c.ok(len(rec) == 1 and rec[0]["outcome"] == "failed_over" and rec[0]["tokens_replayed"] > 0, "recorded as failed over, with the replay", rec)
        f.wait(3, 2)
        r = f.run(lambda: [m.blip(2) for m in f.macs])
        c.ok(r["ids"] == ref and r["rec"] == [] and r["replans"] == 0, "both other Macs blip for 2 s at once: the same tokens, no re-plan", r["err"] or r["notes"])
        f.a.stop()
        f.a.up_args = ["--redundancy", "none"]
        f.a.up()
        st = f.wait(3, 2, lambda s: not any(h["role"] == "spare" for n in s["nodes"] for h in n["held"]))
        p = f.macs[0] if layers_of(st, "mac-b") else f.macs[1]
        r = f.run(lambda: p.blip(5))
        c.ok(r["ids"] == ref and r["rec"] == [] and r["replans"] == 0, "no copy, 5 s: waited out", r["err"] or r["notes"])
        n = len(f.blips(0))
        t0 = time.time()
        r = f.run(lambda: p.blip(30), n=200)
        c.ok(r["ids"] == ref[:200] and len(r["rec"]) == 1 and r["replans"] == 1, "no copy, past the limit: laid out again exactly once", (r["err"], r["notes"], r["rec"], r["replans"]))
        c.ok(time.time() - t0 < 14, "and sooner than the 15 s grace: the third Mac could not reach it either", time.time() - t0)
        rec = [x for x in f.blips(n + 1) if x["outcome"] == "replanned"]
        c.ok(len(rec) == 1 and rec[0]["deepest"] == "gone" and rec[0]["tokens_replayed"] > 0, "recorded once as re-planned", rec)
    finally:
        f.w.close()


@test()
def crash_restart_and_hang(c):
    """A worker process is killed and comes back as another process; an engine hangs while its
    process keeps answering pings (during an answer, and idle); the whole node is killed."""
    f = Faulty(2, GUMI_HEALTH_PROBE_S="1", GUMI_HEALTH_PROBE_TIMEOUT_S="2")
    try:
        f.wait(2, 2)
        ref = undisturbed(f)
        b = f.macs[0]
        t = {}

        def boot():
            return [x for x in f.blips(0) if x["device"].startswith("mac-b")]
        t0 = time.time()
        r = f.run(b.kill_worker)
        c.ok(r["ids"] == ref and len(r["rec"]) == 1 and r["replans"] == 1, "worker process killed: it returns as a fresh joiner, one re-plan, the same tokens",
             (r["err"], r["notes"], r["replans"]))
        c.ok(time.time() - t0 < 12, "without waiting for any grace", time.time() - t0)
        rec = f.blips(1)
        c.ok(len(rec) == 1 and rec[0]["outcome"] == "replanned" and rec[0]["cause"] in ("refused", "restarted"), "recorded once", rec)
        r = f.run(b.hang_engine)
        c.ok(r["ids"] == ref and len(r["rec"]) == 1 and r["replans"] == 2, "engine hangs in a step: noticed, its worker started again, the same tokens",
             (r["err"], r["notes"], r["replans"]))
        rec = f.blips(2)
        c.ok(len(rec) == 2 and rec[1]["cause"] == "stuck", "recorded as stuck", rec)
        b.hang_engine()
        st = f.w.wait_status(f.a, lambda s: any("engine does not answer" in e[1] and e[0] > time.time() - 8 for e in s["events"]), what="idle hang noticed")
        f.wait(2, 2, lambda s: s["replans"] == 3)
        c.ok(undisturbed(f) == ref, "engine hangs while idle: the engine check finds it before the next question does")
        r = f.run(lambda: (t.setdefault("k", time.time()), b.kill()))
        c.ok(r["err"] is not None and "cannot hold the whole model" in r["err"] and time.time() - t["k"] < 9,
             "the whole node killed: refused, so gone at once; a clear error once it does not come back", (r["err"], r["notes"]))
        ev = [(e[0] - t["k"], e[1]) for e in f.a.status()["events"] if "gone (refused)" in e[1]]
        c.ok(ev and ev[-1][0] < 1.0, "gone within a second of the kill, because its port refuses", (ev, f.a.status()["events"]))
    finally:
        f.w.close()


@test()
def blip_when_only_the_worker_can_dial(c):
    """The worker Mac accepts no connections, so only it can restore the link: it notices the silence itself."""
    w = World(env={"GUMI_TEST_HOP_MS": "4"})
    try:
        a = w.found("mac-a", 8000)
        a.up()
        b = w.join(a, "mac-b", 9000, firewall="refuse")
        b.faults = True
        b.up()
        w.wait_status(a, serving(2, 2), what="serving")
        r = stream_and(a, 260, 40, lambda: b.blip(5))
        c.ok(r["ids"] == reference_generate(r["prompt"], 260, MODEL) and r["rec"] == [] and a.status()["replans"] == 0,
             "5 s off the network: resumed without a re-plan", r["err"] or r["notes"])
        r = stream_and(a, 260, 40, b.half_open)
        c.ok(r["ids"] == reference_generate(r["prompt"], 260, MODEL) and r["rec"] == [], "half-open connections: resumed", r["err"] or r["notes"])
    finally:
        w.close()


@test()
def waiting_for_a_turn_is_not_silence(c):
    """Four answers at once on Macs whose steps take 2.5 s: a conversation waits several seconds for
    its turn at the engine, and that is not mistaken for a dead Mac (before, this never finished)."""
    w = World(env={"GUMI_TEST_COMPUTE_MS": "2500"})
    try:
        a = w.found("mac-a", 8000)
        a.up()
        b = w.join(a, "mac-b", 9000)
        b.up()
        w.wait_status(a, serving(2, 2), what="serving")
        rs = together([lambda i=i: a.chat("q%d" % i, "--temperature", 0, "--max-tokens", 2, "--session", "s%d" % i) for i in range(4)])
        c.ok(all(r.get("ids") == ref_greedy("q%d" % i, 2) and not r["recoveries"] for i, r in enumerate(rs)) and a.status()["replans"] == 0,
             "all four are right, without a recovery", rs)
    finally:
        w.close()


@test()
def old_timeouts_switch(c):
    """`up --old-timeouts`: the fixed limits, no health state; a 6 s blip then costs a re-plan or an error."""
    f = Faulty(2, args=["--old-timeouts"])
    try:
        st = f.wait(2, 2)
        c.ok(st["health"] is None and all(n["health"] is None for n in st["nodes"]), "no staged state", st["health"])
        c.ok("old fixed time-outs" in f.a.run("health").stdout, "`health` says so")
        r = f.run(lambda: f.macs[0].blip(8))
        c.ok(r["err"] is not None, "8 s off the network ends the answer, as before", r["notes"])
    finally:
        f.w.close()


# =========================================================================== connections that END (the review of HEALTH.md)
@test(fast=True)
def health_review_on_simulated_time(c):
    """Risk, closed links, several opinions, settings and the engine check, on an injected clock."""
    import random
    from guminode import health as HL, testnet
    K = ("b", 0)

    def fresh(**kw):
        m, clk, recs = monitor(**kw)
        m.attached(K, "boot1")
        run_link(m, clk, K, 5)
        m.heard(K)
        return m, clk, recs
    # a risk of leaving never makes ordinary jitter suspicious
    false, gone, low = 0, 0, 9.0
    for seed in range(5):
        rng = random.Random(seed)
        m, clk, recs = monitor()
        m.attached(K, "b")
        m.hint(K, risky=True)
        for _ in range(20):
            m.announce(K)
            ch = run_link(m, clk, K, 30, rtt=lambda: testnet.awdl_ms(rng) / 1e3)
            false += sum(x[2] == HL.SUSPECT for x in ch)
            gone += sum(x[2] == HL.GONE for x in ch)
            low = min(low, m.row(K)["suspect_after_s"])
    c.ok((false, gone) == (0, 0) and low >= 0.8, "at risk, about to leave, AWDL on, 5 x 10 min: never suspected, never gone", (false, gone, low))
    for risky, wired in ((True, False), (False, True), (False, False)):
        m, clk, recs = fresh()
        m.hint(K, risky=risky, wired=wired)
        s, p, g = m.peers[K].limits()
        c.ok(m.cfg.suspect_min_s <= s <= p <= g, "limits in order, never below suspect_min_s (risky %s, wired %s)" % (risky, wired), (s, p, g))
    m, clk, recs = fresh(risky_factor=0.01)
    m.hint(K, risky=True)
    c.ok(min(m.peers[K].limits()) >= 0.8, "even with an absurd factor", m.peers[K].limits())

    # the link has closed, but tokens keep coming over the conversation's own connection
    m, clk, recs = fresh()
    m.closed(K)
    ch = []
    for _ in range(2000):
        m.heard(K)
        ch += m.tick()
        clk.t += 0.01
    c.ok([x[2:] for x in ch] == [(HL.SUSPECT, "closed")], "link closed, answers still arriving for 20 s: suspected, not gone", ch)

    # nobody becomes a peer by being asked about
    m, clk, recs = monitor()
    G = ("ghost", 1)
    m.grade(G, 0.0), m.stall(G, 1, HL.SUSPECT), m.probe_skip(G), m.closed(G), m.refused(G), m.announce(G), m.goodbye(G)
    m.unreachable(G), m.probe_reply(G), m.unstall(G, 1), m.probe_due(G, False)
    silent2 = [m.tick() for _ in range(600) if not setattr(clk, "t", clk.t + 0.05)]
    c.ok(not m.peers and not any(silent2) and recs == [], "asking about a Mac that never attached leaves no trace", (list(m.peers), recs))

    # held up again and again for a little over a second: that must not hide a Mac that is gone
    m, clk, recs = fresh()
    ch = []
    for _ in range(70):
        clk.t += 1.1
        ch += m.tick()
    c.ok([x[2] for x in ch] == [HL.SUSPECT, HL.PROBABLY_GONE, HL.GONE], "77 s of silence seen by a thread that is late every time: gone", ch)
    m, clk, recs = fresh()
    clk.t += 600
    m.heard(K)                                      # read by another thread before the first tick
    m.tick()
    c.ok(m.peers[K].last_heard <= clk.t and [x[1] for x in silent(m, clk, 20)] == ["suspect", "probably gone", "gone"],
         "after ten minutes' sleep a Mac is judged as before, not ten minutes later", m.peers[K].last_heard - clk.t)

    # only one conversation's connection could not be brought back
    m, clk, recs = fresh()
    m.gave_up(K, "silent") if hasattr(m, "gave_up") else m.stall(K, 1, HL.SUSPECT)
    run_link(m, clk, K, 3)
    c.ok(len(recs) == 1 and (recs[0]["outcome"], recs[0]["deepest"]) == ("replanned", "gone"), "that is recorded as what it was", recs)

    cf = HL.Config({"grace_s": 0, "suspect_min_s": 3, "suspect_max_s": 1, "dial_timeout_s": -1, "rejoin_wait_s": 0}, env={"GUMI_HEALTH_BACKOFF_MAX_S": "nan"})
    c.ok((cf.grace_s, cf.suspect_min_s, cf.suspect_max_s, cf.dial_timeout_s, cf.rejoin_wait_s, cf.backoff_max_s) == (15, 0.8, 2.5, 1, 0, 0.5)
         and len(cf.ignored) == 4, "settings that make no sense are not used, and are named", vars(cf))

    # the engine check
    m, clk, recs = fresh()
    said = []
    clk.t += 0.5
    m.on_check = said.append
    asked = []
    for _ in range(120):
        asked.append(m.probe_due(K, False) or m.probe_due(K, True))
        run_link(m, clk, K, 1)
    c.ok(not any(asked) and m.row(K).get("engine_check") is None, "the engine check is off unless somebody turns it on", asked)
    m, clk, recs = fresh(probe_observe=1, probe_timeout_s=3)
    said = []
    m.on_check = said.append
    c.ok(m.probe_due(K, False) is None and run_link(m, clk, K, 11) == [] and m.probe_due(K, False) == "full", "observing: every 15 s", )
    m.probe_reply(K, True, took_s=0.2)
    ch = []
    for i in range(30):
        m.probe_due(K, False)
        ch += run_link(m, clk, K, 1)
        if i > 2:
            m.probe_reply(K, True, busy_s=1.0 + i, busy_n=1)
    row = m.row(K).get("engine_check") or {}
    c.ok(ch == [] and row.get("would_restart", 0) >= 1 and row.get("last_ms") == 200.0,
         "observing: a hung engine is counted and nothing is done", (ch, row))
    c.ok(said and said[0]["took_ms"] == 200.0 and any("would have restarted" in (x["action"] or "") for x in said), "... and said, with how long the check took", said[:3])
    m, clk, recs = fresh(probe_s=2, probe_timeout_s=3)
    ch = []
    for i in range(20):                             # every other call takes 10 s, none hangs
        m.probe_due(K, True)
        m.probe_reply(K, True, busy_s=10.0 if i % 2 else 0.1, busy_n=1)
        ch += run_link(m, clk, K, 4)
    c.ok(ch == [], "slow calls that do end never cost the worker", ch)
    m, clk, recs = fresh(probe_s=2, probe_timeout_s=3)
    for _ in range(2):
        m.probe_due(K, False)
        m.probe_reply(K, False)
        ch += run_link(m, clk, K, 4)
    c.ok(ch == [], "a check that fails twice does not either", ch)


class Rig:
    """The chain alone: real worker processes (no TLS, no node around them) and a ChainCoordinator in
    this process, so that its counters can be read.  A thread plays the standing links."""

    def __init__(self, cuts=((0, 6), (6, 12)), spares=0, env=None, **health):
        import tempfile
        from gumichain import wire
        from guminode import health as HL
        from guminode.chain import ChainCoordinator, Cfg, node_addr
        self.wire, self.root = wire, tempfile.mkdtemp(prefix="gumi-rig-")
        self.procs, self.ports, self.env, self.blocked, self.dials = [], [], env or {}, set(), 0
        self.layers = list(cuts) + [cuts[0]] * spares
        for i, ly in enumerate(self.layers):
            self.ports.append(vmac.free_port())
            self.procs.append(None)
            self.start(i)
        self.m = HL.Monitor(HL.Config(env={}, **health))
        self.silent, self.stop = set(), threading.Event()
        for i in range(len(self.layers)):
            self.m.attached(("w%d" % i, 0), self.boot(i))
        threading.Thread(target=self._links, daemon=True).start()
        cfg = Cfg(goodbye=True, log="coord", detect_ms=1e12, hang_s=20.0, rejoin_s=1.0, hello_s=5.0)
        n = len(cuts)
        self.co = ChainCoordinator([node_addr("w%d" % i, 0) for i in range(n)], (), [node_addr("w%d" % i, 0) for i in range(n, len(self.layers))],
                                   cfg, dialer=self.dial, grace_s=1.0, health=self.m)

    def start(self, i):
        import subprocess
        e = dict(os.environ, PYTHONPATH=os.pathsep.join(vmac.PATHS), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                 GUMI_HOME=self.root, GUMI_TEST_NET=os.path.join(self.root, "net-%d" % i), GUMI_TEST_HOP_MS="4", **self.env)
        self.procs[i] = subprocess.Popen([sys.executable, "-m", "guminode.worker", "--port", str(self.ports[i]), "--host", "127.0.0.1", "--model", MODEL,
                                          "--start-unloaded"], env=e, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=self.root)
        if not self.procs[i].stdout.readline().startswith("READY"):
            raise Failed("worker %d did not start" % i)
        s = self.raw(i)
        self.ask(s, {"t": "load", "layers": list(self.layers[i])}, "load_ack")
        s.close()

    def raw(self, i):
        s = self.wire.connect(("127.0.0.1", self.ports[i]), timeout=3.0)
        s.settimeout(5.0)
        self.hello = self.ask(s, {"t": "hello", "v": self.wire.VERSION}, "node")
        return s

    def ask(self, s, h, want):
        self.wire.send_msg(s, h)
        while True:
            r, _ = self.wire.recv_msg(s)
            if r["t"] == want:
                return r

    def boot(self, i):
        self.raw(i).close()
        return self.hello["boot"]

    def dial(self, addr, timeout):
        i = int(addr[0].split("w")[-1])
        self.dials += 1
        if i in self.blocked:
            raise OSError("no way there")
        return self.wire.connect(("127.0.0.1", self.ports[i]), timeout=timeout)

    def _links(self):
        while not self.stop.wait(0.05):
            for k in list(self.m.peers):
                if k[0] not in self.silent:
                    self.m.heard(k, beat=True)
            self.m.tick()

    def net(self, i, **rules):
        p = os.path.join(self.root, "net-%d" % i)
        with open(p + ".new", "w") as f:
            json.dump(rules, f)
        os.replace(p + ".new", p)

    def end(self, how="reset", side="both"):
        for i in range(len(self.procs)):
            self.net(i, end=time.time(), how=how, side=side)

    def reps(self):
        return [r for s in self.co.slices for r in (s.primary, s.standby) if r is not None]

    def close(self):
        self.stop.set()
        try:
            self.co.close()
        except Exception:
            pass
        import shutil
        for p in self.procs:
            p.kill()
            p.wait()
        shutil.rmtree(self.root, ignore_errors=True)


class ShiftedTime:
    """`time` for a module, with the wall clock moved: what a coordinator sees that slept."""

    def __init__(self):
        self.off = 0.0

    def time(self):
        return time.time() + self.off

    def __getattr__(self, name):
        return getattr(time, name)


@test(fast=True)
def chain_holds_and_resumes(c):
    """Every connection of a conversation ends (reset or closed; both ends or one), between
    answers and in the middle of one: held, dialled again, resumed; nothing dropped or repeated."""
    from guminode import chain as CH
    g = Rig()
    try:
        co, prompt = g.co, prompt_ids("Tell me a long story.")
        co.start(prompt)
        got = [int(x) for x in co.generate(20)]

        def count():
            return {k: co.stats.get(k, 0) for k in ("holds", "drops", "resumes", "reconnects", "replayed")}
        for how in ("reset", "close"):
            for r in g.reps():                      # nothing was said on these connections for a minute
                r.last_heard -= 60
                r.wait_since -= 60
            a = count()
            g.end(how)
            try:
                co.idle(1.5)
                err = None
            except Exception as e:
                err = e
                break
            finally:
                b = count()
                c.ok(err is None and {k: b[k] - a[k] for k in a} == dict(holds=2, drops=0, resumes=2, reconnects=2, replayed=0),
                     "idle for a minute, then every connection ends (%s): held and resumed" % how, (err, a, b))
        n = 60
        for how, side in (("reset", "both"), ("close", "both"), ("reset", "far"), ("reset", "near")):
            a = count()
            threading.Timer(0.15, g.end, (how, side)).start()
            got += [int(x) for x in co.generate(n)]
            b = count()
            c.ok(b["drops"] == a["drops"] and b["replayed"] == a["replayed"] and b["resumes"] > a["resumes"],
                 "in the middle of an answer (%s, noticed by %s): resumed, not repeated" % (how, side), (a, b))
        ref = [int(x) for x in reference_generate(prompt, len(got), MODEL)]
        c.ok(got == ref, "the same tokens as undisturbed", (got[-5:], ref[-5:]))

        # an edit is made while the worker is away: it holds more than we want, so "resume" must not be believed
        g.blocked = {0, 1}
        g.end("reset")
        co.idle(0.4)
        keep = len(co.tokens) - 30
        a, sync0 = count(), co.stats["resyncs"]
        co.rewind(len(co.tokens) - keep, 7)
        g.blocked = set()
        out = [int(x) for x in co.generate(15)]
        b = count()
        c.ok(b["resumes"] == a["resumes"] and co.stats["resyncs"] >= sync0 + 2, "it holds another conversation than we do: synchronised, not resumed", (a, b))
        c.ok(out == [int(x) for x in reference_generate(list(co.tokens[:keep]) + [7], 15, MODEL)], "and the tokens are right", out)
        bad = [k for k, kw in (("count", dict(len=len(co.iids) + 5)), ("sum", dict(sum=1)), ("nothing held", dict(len=-1)), ("epoch", dict(epoch=co.epoch - 1)))
               if resume_believed(co, **kw)]
        c.ok(not bad and resume_believed(co), "count, checksum and epoch each decide", bad)

        # another process on the same port, holding the same layers
        g.blocked = {0}
        g.procs[0].kill()
        g.procs[0].wait()
        co.idle(0.3)
        g.start(0)
        g.blocked = set()
        a = count()
        try:
            co.idle(2.0)
            err = None
        except CH.NeedReplan as e:
            err = e
        b = count()
        c.ok(b["drops"] == a["drops"] + 1 and b["reconnects"] == a["reconnects"], "another process, even with the same layers, is not the one we knew", (err, a, b))
    finally:
        g.close()


def resume_believed(co, **kw):
    from guminode import health as HL
    r = co.slices[0].primary
    n, was = len(co.iids), co.stats.get("resumes", 0)
    h = dict(dict(t="resume_ack", tag=r.gen, len=n, epoch=co.epoch, sum=HL.ids_sum(co.iids)), **kw)
    sync, co._sync = co._sync, lambda rep: None
    try:
        co._resumed(r, h)
    finally:
        co._sync = sync
    return co.stats.get("resumes", 0) == was + 1


@test(fast=True)
def chain_bookkeeping(c):
    """The coordinator slept; two workers of one slice stall; the conversation ends while a dial is
    under way; a goodbye whose own connection is gone."""
    from gumichain import coordinator as CO
    from guminode import chain as CH, health as HL
    g = Rig(spares=1)
    shift = ShiftedTime()
    try:
        co, prompt = g.co, prompt_ids("Tell me a long story.")
        co.start(prompt)
        got = [int(x) for x in co.generate(5)]
        CO.time = CH.time = shift
        for sleep in (30, 600):
            d0 = co.stats["drops"]

            def nap():                              # it falls asleep while a reply is under way, and wakes `sleep` s later
                t = time.time()
                for i in range(3):
                    g.net(i, **{"from": t, "to": t + 1.0})
                time.sleep(0.4)
                shift.off += sleep
            threading.Timer(0.1, nap).start()
            try:
                got += [int(x) for x in co.generate(60)]
                err = None
            except Exception as e:
                err = e
                break
            finally:
                c.ok(err is None and co.stats["drops"] == d0, "the coordinator sleeps %d s in the middle of an answer: it goes on" % sleep, err)
        c.ok(got == [int(x) for x in reference_generate(prompt, len(got), MODEL)], "with the same tokens")
        r, now = co.slices[0].primary, shift.time()
        co._timers(now)
        r.last_heard = r.wait_since = now + 600     # read after waking, before the first look at the clock
        co._timers(now + 600)
        c.ok(r.last_heard <= now + 600 and r.wait_since <= now + 600, "nothing is heard in the future", r.last_heard - now - 600)
        co.ticked = shift.time()

        # two workers of the same slice stall before it delivers
        s, w2 = co.slices[0], next(r for r in co.pool)
        t = shift.time()
        s.pending, keep = object(), s.pending
        for r in (s.primary, w2):
            was, s.primary = s.primary, r
            sl, r.slice = r.slice, s
            r.outstanding, r.last_heard, r.wait_since, r.redialling = 1, t - 2, t - 2, True
            co._watch(s, r, t)
            r.outstanding, r.last_heard, r.redialling, r.slice, s.primary = 0, t, False, sl, was
        s.pending = keep
        c.ok(all(g.m.peers[("w%d" % i, 0)].stalls for i in (0, 2)), "both are noted as stalled")
        co._moving(0)
        c.ok(not any(p.stalls for p in g.m.peers.values()), "and taken back when the slice delivers", {k: p.stalls for k, p in g.m.peers.items()})

    finally:
        CO.time = CH.time = time
        g.close()
    g = Rig()                                       # nobody who could take a slice over
    try:                                            # one says goodbye over its link while its own connection here is gone
        co = g.co
        g.blocked = {1}
        g.end("reset")
        co.idle(0.3)
        g.m.goodbye(("w1", 0))
        t0 = time.time()
        try:
            co.idle(3.0)
            err = None
        except CH.NeedReplan as e:
            err = e
        c.ok(err is not None and err.leaving and time.time() - t0 < 1.0, "goodbye, and no connection left to hand over with: planned anew at once", err)
    finally:
        g.close()
    g = Rig(cuts=((0, 12),))
    try:
        co, opened = g.co, []
        real, go = g.dial, threading.Event()

        def slow(addr, timeout):
            go.wait(5)
            opened.append(real(addr, timeout))
            return opened[-1]
        co._dialer = slow
        g.end("reset")
        co.idle(0.4)
        co.close()
        go.set()
        end = time.time() + 5
        while time.time() < end and not (opened and opened[0].fileno() < 0):
            time.sleep(0.05)
        c.ok(opened and all(x.fileno() < 0 for x in opened), "a dial that succeeds after the conversation ended leaves no open connection", opened)
    finally:
        g.close()


@test(fast=True)
def who_may_send_the_new_messages(c):
    """probe, resume, reach, restart: only a coordinator; reach and restart only over the standing
    link; resume only the conversation's own coordinator, and it waits for the step in flight."""
    from guminode import health as HL, worker as WK

    class Sec:
        device_id, sent = "me", None

        def has_role(self, d, *roles):
            return d.startswith("coord")

    class C:
        def __init__(self, peer):
            self.peer, self.out, self.closed, self.busy_since, self.is_coord = peer, [], False, None, True

        def send(self, h, payload=b""):
            self.out.append(h)
    class Exited(Exception):
        pass

    def leave(code):                                # (os._exit does not return)
        exits.append(code)
        raise Exited

    def send(conn, h):
        try:
            w._dispatch(conn, h, b"")
        except Exited:
            pass
    exits, real_exit = [], WK.os._exit
    w = WK.NodeWorker(0, StandInEngine, MODEL, None, host="127.0.0.1")
    w._load([0, 12], delay=False)
    w.sec = Sec()
    WK.os._exit = leave
    try:
        boss, other, plain = C("coord-1"), C("coord-2"), C("worker-9")
        s = w._sess("s1")
        s.owner, s.epoch, s.iids = {"coord-1"}, 5, [1, 2, 3]
        w.monitor = boss
        msgs = dict(probe=dict(how="ask"), resume=dict(sid="s1", epoch=5), reach=dict(hosts=["127.0.0.1"], port=1, device="x"), restart=dict(why="test"))
        for t, kw in msgs.items():
            try:
                w._dispatch(plain, dict(kw, t=t, tag=1), b"")
                res = "accepted"
            except (EOFError, Exited):
                res = "refused"
            time.sleep(0.05)
            c.ok(res == "refused" and not exits and not plain.out, "%s from a Mac that is not a coordinator: hung up on" % t, (res, exits, plain.out))
        for t in ("restart", "reach"):
            send(other, dict(msgs[t], t=t, tag=1))
            time.sleep(0.1)
            c.ok(exits == [] and all(x.get("result") not in ("yes", "no") for x in other.out), "%s from a coordinator, but not over the standing link: nothing is done" % t, (exits, other.out))

        def resume(conn, epoch):
            conn.out.clear()
            w._dispatch(conn, dict(t="resume", sid="s1", epoch=epoch, tag=3), b"")
            return conn.out[-1]["len"]
        c.ok(resume(other, 9) == -1 and s.epoch == 5, "resume by another coordinator than the conversation's: told nothing", other.out)
        c.ok(resume(boss, 4) == -1 and s.epoch == 5, "resume from an older layout: told nothing", boss.out)
        c.ok(resume(boss, 6) == 3 and boss.out[-1]["sum"] == HL.ids_sum([1, 2, 3]) and s.epoch == 6, "resume by its own: count and checksum", boss.out)
        boss.out.clear()
        w.lock.acquire()
        th = threading.Thread(target=w._dispatch, args=(boss, dict(t="resume", sid="s1", epoch=6, tag=3), b""), daemon=True)
        th.start()
        time.sleep(0.2)
        early, s.iids = list(boss.out), [1, 2, 3, 4]
        w.lock.release()
        th.join(3)
        c.ok(not early and boss.out[-1]["len"] == 4, "resume waits for the step that is being computed, and counts it", (early, boss.out))
        send(boss, dict(t="restart", why="test"))
        c.ok(exits == [3], "restart by the coordinator over the standing link works")
        w.sec = None
        send(boss, dict(t="restart", why="test"))
        send(boss, dict(msgs["reach"], t="reach", tag=1))
        time.sleep(0.1)
        c.ok(exits == [3] and boss.out[-1].get("result") not in ("yes", "no", "refused"), "with --insecure nobody can make a worker restart or dial somewhere", (exits, boss.out[-1]))
    finally:
        WK.os._exit = real_exit
        w.lsock.close()


@test(fast=True)
def one_helper_is_not_enough(c):
    """What other Macs say about a quiet one: "refused" is not our own refusal, one that is on another
    network is not asked, one "yes" outweighs, and nothing counts before our own dials have failed."""
    from guminode import health as HL, service as SV
    K = ("quiet", 0)

    class L:
        def __init__(self, name, says, addr="10.0.0.9", kind="wifi"):
            self.device, self.says, self.asked, self.before = name, says, [], None
            self.info = dict(boot="b", port=7700, ifaces=[dict(addr=addr, kind=kind)])

        def ready(self):
            return True

        def request(self, h, timeout):
            self.asked.append(h)
            time.sleep(0.05)
            return dict(result=self.says)

    def ask(quiet_s, tried, *helpers):
        svc = SV.Service.__new__(SV.Service)
        clk = Clock()
        svc.health = HL.Monitor(HL.Config(env={}), clock=clk, wall=clk)
        svc.lock, svc.stop, svc.local_device = threading.RLock(), threading.Event(), "me"
        svc.net = type("N", (), dict(sec=object()))()
        q = L("quiet", None, "10.0.0.5")
        svc.links, svc.held = {(h.device, 0): h for h in helpers}, {K: q}
        svc.accepts, svc.redial = {K: [("10.0.0.5", 7700)]}, {K: [tried, 0.0]}
        for k in list(svc.links) + [K]:
            svc.health.attached(k, "b")
        for _ in range(int(quiet_s / 0.05)):
            clk.t += 0.05
            for h in helpers:
                svc.health.heard((h.device, 0))
            svc.health.tick()
        svc._ask_others(K)
        end = time.time() + 0.4
        while time.time() < end:
            svc.health.tick()
            time.sleep(0.02)
        svc.stop.set()
        return svc.health.state(K), svc.health.why(K)
    c.ok(ask(2, 5, L("h", "refused"))[0] == HL.SUSPECT, "one helper is refused after 2 s: only suspected")
    c.ok(ask(9, 0, L("h", "no"))[0] == HL.PROBABLY_GONE, "one helper cannot reach it, we have not tried ourselves: not gone")
    c.ok(ask(9, 5, L("h", "no"))[0] == HL.GONE, "9 s, our own dials failed and the helper's too: gone")
    c.ok(ask(9, 5, L("h", "no"), L("i", "yes"))[0] == HL.PROBABLY_GONE, "one of two reaches it: not gone")
    c.ok(ask(9, 5, L("h", "no"), L("i", "no"))[0] == HL.GONE, "neither of two does: gone")
    far = L("h", "no", "192.168.7.2")
    c.ok(ask(9, 5, far)[0] == HL.PROBABLY_GONE and not far.asked, "a helper on another network is not asked")
    cable = L("h", "no", "10.0.0.9", "thunderbolt")
    c.ok(ask(9, 5, cable)[0] == HL.PROBABLY_GONE and not cable.asked, "nor one that is only on a cable")


def kept(mac):
    return [x.get("id") or x for x in (mac.status().get("conversations") or {}).get("list") or []]


@test()
def connections_end_idle_and_busy(c):
    """Two Macs.  Every connection of one ends, reset or closed, seen by both ends or one, alone or
    with an absence of up to 10 s before or after; idle for longer than the grace, and mid-answer."""
    f = Faulty(2)
    try:
        st = f.wait(2, 2)
        ref, b, before = undisturbed(f), f.macs[0], loads(st)
        healthy = lambda s: all((n.get("health") or {}).get("state") == "healthy" for n in s["nodes"])       # noqa: E731
        said = [{"role": "user", "content": "One."}]
        r1 = api_chat(f.a, said, temperature=0, max_tokens=40, user="s1")
        for how, side in (("reset", "both"), ("close", "both"), ("reset", "far"), ("close", "near")):
            time.sleep(16.5 if how == "reset" and side == "both" else 3)
            k0 = len(kept(f.a))
            b.end(how, side)
            time.sleep(3)
            st = f.wait(2, 2, healthy)
            c.ok(st["replans"] == 0 and loads(st) == before and len(kept(f.a)) == k0 and k0 >= 1,
                 "idle, %s noticed by %s: nothing rebuilt, no conversation dropped" % (how, side), (st["replans"], k0, kept(f.a), st["events"]))
        r2 = api_chat(f.a, said + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}, {"role": "user", "content": "Two."}],
                      temperature=0, max_tokens=20, user="s1")
        c.ok(r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 20 and not r2["gumi"]["recoveries"], "the next question continues the kept conversation", (r2["usage"], r2["gumi"]))
        for what, act in (
                ("reset", lambda: b.end("reset")), ("closed", lambda: b.end("close")),
                ("reset, only the first Mac notices", lambda: b.end("reset", "far")),
                ("reset, only the second Mac notices", lambda: b.end("reset", "near")),
                ("reset, then 3 s away", lambda: b.end("reset", away=3)),
                ("reset, then 10 s away, network unreachable there", lambda: b.end("reset", away=10, down=True)),
                ("closed, then 10 s away", lambda: b.end("close", away=10)),
                ("10 s of silence, then reset", lambda: b.away_then_end(10))):
            r = f.run(act)
            c.ok(r["ids"] == ref and r["rec"] == [] and r["replans"] == 0, "%s: the same tokens, no re-plan" % what, r["err"] or (r["notes"], r["replans"]))
            st = f.wait(2, 2, healthy)
            time.sleep(1.2)
        c.ok(loads(st) == before, "nothing was loaded again in all of this", (before, loads(st)))
        rec = f.blips(0)
        c.ok(rec and all(x["outcome"] == "resumed" and x["tokens_replayed"] <= 1 for x in rec), "all recorded as resumed", rec)
        b.kill()
        f.w.wait_status(f.a, lambda s: not s["nodes"][1]["connected"], timeout=30, what="mac-b gone")
        end = time.time() + 5
        ev = []
        while time.time() < end and "dropped" not in ev:
            ev = [x.get("event") for x in history_of(f.a)[0] if x["kind"] == "node" and x["device"].startswith("mac-b")]
            time.sleep(0.2)
        c.ok(ev == ["online", "dropped"], "after all those reconnections the history still notes when it really goes", ev)
    finally:
        f.w.close()


@test()
def blip_when_only_the_coordinator_can_dial(c):
    """The first Mac accepts no connections, so only it can restore the link."""
    w = World(env={"GUMI_TEST_HOP_MS": "4"})
    try:
        a = w.found("mac-a", 8000)
        a.up()
        b = w.join(a, "mac-b", 9000)
        b.up()
        w.wait_status(a, serving(2, 2), what="serving")     # (so that the first Mac knows where to dial)
        b.stop()
        a.stop()
        a.firewall = "refuse"
        a.up()
        b.faults = True
        b.up()
        st = w.wait_status(a, serving(2, 2), what="serving")
        c.ok([n["via"] for n in st["nodes"] if n["name"] == "mac-b"] == ["dialled out to it"], "the first Mac did the dialling", st["nodes"])
        for what, act in (("half-open connections", b.half_open), ("5 s off the network", lambda: b.blip(5)), ("reset", b.end)):
            r = stream_and(a, 260, 40, act)
            c.ok(r["ids"] == reference_generate(r["prompt"], 260, MODEL) and r["rec"] == [] and a.status()["replans"] == 0,
                 "%s: resumed without a re-plan" % what, r["err"] or r["notes"])
            w.wait_status(a, lambda s: all((n.get("health") or {}).get("state") == "healthy" for n in s["nodes"]), what="healthy again")
        b.half_open()                                       # nothing is being answered: only the standing link can notice
        time.sleep(6)
        st = a.status()
        c.ok(st["replans"] == 0 and all(n["health"]["state"] == "healthy" for n in st["nodes"]), "half-open while idle: the link is restored within 6 s", st["events"])
    finally:
        w.close()


@test()
def outage_return_times(c):
    """How soon after the network is back does the first Mac hear the second again?  Only the second
    can dial (its firewall refuses): silent outages and ones that end every connection, 3 s and 10 s."""
    w = World(env={"GUMI_TEST_HOP_MS": "4"})
    try:
        a = w.found("mac-a", 8000)
        a.up()
        b = w.join(a, "mac-b", 9000, firewall="refuse")
        b.faults = True
        b.up()
        w.wait_status(a, serving(2, 2), what="serving")
        time.sleep(6)
        for sec in (3, 10):
            for what, act in (("silent", lambda: b.blip(sec, rto=5.0)), ("reset", lambda: b.end("reset", away=sec)),
                              ("reset, unreachable", lambda: b.end("reset", away=sec, down=True)), ("closed", lambda: b.end("close", away=sec))):
                t = time.time()
                act()
                time.sleep(sec)
                ev, end = [], time.time() + 14
                while not ev and time.time() < end:
                    ev = [e[0] for e in a.status()["events"] if "mac-b answers again" in e[1] and e[0] > t]
                    time.sleep(0.2)
                back = ev[0] - t - sec if ev else None
                print("    outage %2d s, %-20s back after %s s" % (sec, what + ":", None if back is None else "%.1f" % back), flush=True)
                c.ok(back is not None and back < 2.0 and a.status()["replans"] == 0, "%d s, %s: heard again within 2 s of the network's return" % (sec, what), back)
                time.sleep(2.5)
    finally:
        w.close()


@test()
def coordinator_sleeps(c):
    """Every process of the first Mac is stopped for 30 s (GUMI_TEST_FREEZE_S: another length),
    during an answer and while idle: on waking it lays nothing out again, the others are still there."""
    import signal
    nap = float(os.environ.get("GUMI_TEST_FREEZE_S") or 30)
    f = Faulty(2)
    try:
        st = f.wait(2, 2)
        ref, before = undisturbed(f), loads(st)
        f.a.chat("One.", "--temperature", 0, "--max-tokens", 20, "--session", "s1")

        def sleep():
            os.killpg(f.a.proc.pid, signal.SIGSTOP)
            time.sleep(nap)
            os.killpg(f.a.proc.pid, signal.SIGCONT)
        for busy in ((True, False) if nap < 100 else (True,)):
            if busy:
                r = dict(ids=None, err="no answer")
                fired = []

                def on_chunk(obj, n):
                    if n == 40 and not fired:
                        fired.append(1)
                        threading.Thread(target=sleep, daemon=True).start()
                code, chunks, raw = f.a.sse(dict(messages=[{"role": "user", "content": f.PROMPT}], temperature=0, max_tokens=260, gumi_return_ids=True),
                                            timeout=nap + 60, on_chunk=on_chunk)
                sw = next((x["gumi"] for x in chunks if isinstance(x, dict) and "gumi" in x), {})
                c.ok(sw.get("token_ids") == ref and sw.get("recoveries") == [], "asleep for %.0f s in the middle of an answer: it goes on, the same tokens" % nap, raw[-400:])
            else:
                sleep()
            time.sleep(8)
            st = f.wait(2, 2, lambda s: all((n.get("health") or {}).get("state") == "healthy" for n in s["nodes"]))
            c.ok(st["replans"] == 0 and loads(st) == before, "%s, 8 s after waking: nothing laid out or loaded again" % ("busy" if busy else "idle"), (st["replans"], st["events"]))
            c.ok(len(kept(f.a)) >= 1, "and the conversations are still there", kept(f.a))
    finally:
        f.w.close()


@test()
def engine_check_only_observes(c):
    """probe_observe: a hung engine is written down with what would have been done, and left alone."""
    f = Faulty(2, GUMI_HEALTH_PROBE_OBSERVE="1", GUMI_HEALTH_PROBE_S="1", GUMI_HEALTH_PROBE_TIMEOUT_S="1")
    try:
        f.wait(2, 2)
        b, log = f.macs[0], os.path.join(f.a.home, "run", "engine-check.log")
        text = lambda: open(log).read() if os.path.exists(log) else ""                     # noqa: E731
        time.sleep(3)
        c.ok("mac-b: ok, took" in text(), "every check is logged with how long it took", text())
        pids = b.pids()
        b.hang_engine()
        end = time.time() + 20
        while "would have restarted" not in text() and time.time() < end:
            time.sleep(0.3)
        c.ok("would have restarted this worker" in text(), "what it would have done is logged", text()[-600:])
        st = f.a.status()
        c.ok(b.pids() == pids and st["replans"] == 0 and st["nodes"][1]["health"]["state"] == "healthy", "and not done", st["events"])
        h = json.loads(f.a.run("health", "--json").stdout)
        row = next(n["health"] for n in h["nodes"] if n["name"] == "mac-b").get("engine_check") or {}
        c.ok(row.get("would_restart", 0) >= 1 and row.get("max_ms") is not None, "`health --json` has the numbers to paste back", row)
    finally:
        f.w.close()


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
