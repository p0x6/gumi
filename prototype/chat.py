#!/usr/bin/env python3
"""Real text through the chain, in one command.

    python3 chat.py --model <folder or org/name> "Why is the sky blue?"
    python3 chat.py --model <...> --kill-after 10 "..."     # kill -9 a worker after 10 tokens
    python3 chat.py --selftest                              # no MLX, no model needed
    python3 chat.py --diagnose --model <...>                # step-by-step first-run report (Mac)

What a normal run does:
  1. loads the model's tokenizer and chat template (no MLX), builds the prompt ids;
  2. starts one worker PROCESS per layer slice, plus standbys, through the same command
     line examples/cli_demo.sh uses (`$PYTHON -m swarmchain worker ...`, $PYTHON defaults
     to this interpreter);
  3. sends the prompt through the chain and streams the text; with --kill-after K it
     kill -9's the primary of one slice after K tokens;
  4. stops the workers, then runs the SAME prompt ids in ONE process with plain mlx-lm
     and reports: token ids identical or not, tokens/s for both, peak memory per worker,
     seconds to load each slice.

Privacy: by default nothing typed or generated is written to disk - the result file holds
counts, timings and memory numbers only.  --save-text adds the prompt, the answer and
the token ids to it.

STATUS: the MLX-facing parts were written on Linux and have only run against a numpy
stand-in for mlx (engines/fake_mlx).  Run `--diagnose` first on a Mac.
"""
import argparse
import gc
import glob
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAKE_MLX = os.path.join(HERE, "engines", "fake_mlx")
DEFAULT_PROMPT = "Explain in two sentences why the sky is blue."
DIAG_PROMPT = "Say hello in five words."

import numpy as np  # noqa: E402

from swarmchain import text as T  # noqa: E402


def results_dir():
    d = os.environ.get("SWARM_RESULTS_DIR") or os.path.expanduser("~/swarm-results")
    os.makedirs(d, exist_ok=True)
    return d


def stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def phys_ram():
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return 0


def gb(n):
    return "%.2f GB" % (n / 1e9) if n and n > 0 else "n/a"


def weights_bytes(model_dir):
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(str(model_dir), "model*.safetensors")))


def use_fake_mlx():
    """Put the numpy stand-in for mlx / mlx_lm first on the path (this process and children)."""
    if FAKE_MLX not in sys.path:
        sys.path.insert(0, FAKE_MLX)
    os.environ["PYTHONPATH"] = FAKE_MLX + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["SWARM_FAKE_MLX"] = "1"


# =========================================================================== layout
def model_layers(model, engine):
    if engine == "standin":
        from swarmchain.engine import _parse_spec
        return _parse_spec(model)["layers"]
    fam, mt, text = T.detect_family(model)
    n = text.get("num_hidden_layers")
    if not n:
        raise SystemExit("config.json in %s has no num_hidden_layers; pass --cuts" % model)
    return int(n)


def make_cuts(n_layers, slices, cuts=None):
    if cuts:
        c = [int(x) for x in cuts.split(",")]
        if c[0] != 0:
            c = [0] + c
        if c[-1] != n_layers:
            c.append(n_layers)
    else:
        slices = max(1, min(slices, n_layers))
        c = [round(i * n_layers / slices) for i in range(slices + 1)]
    if sorted(set(c)) != c:
        raise SystemExit("bad layer cuts %s for %d layers" % (c, n_layers))
    return list(zip(c[:-1], c[1:]))


# =========================================================================== workers
class Remote:
    """A worker already running on another machine (started there with
    `./swarm serve-slice`).  This side only knows its address."""
    standby = False

    def __init__(self, addr, layers, standby=False):
        self.addr, self.layers, self.standby = addr, layers, standby


def parse_remote(items, n_slices, what):
    """["1=192.168.1.10:7001", ...] -> {slice index: (host, port)}"""
    out = {}
    for item in items or []:
        try:
            idx, addr = item.split("=", 1)
            host, port = addr.rsplit(":", 1)
            idx, port = int(idx), int(port)
        except ValueError:
            raise SystemExit("%s wants SLICE=HOST:PORT, for example 1=192.168.1.10:7001 (got %r)" % (what, item))
        if not 0 <= idx < n_slices:
            raise SystemExit("%s: slice %d does not exist (slices are 0..%d)" % (what, idx, n_slices - 1))
        out[idx] = (host, port)
    return out


def check_reachable(addr, layers, timeout=5.0):
    import socket
    try:
        socket.create_connection(addr, timeout=timeout).close()
    except OSError as ex:
        raise SystemExit(
            "cannot reach the worker for layers %d:%d at %s:%d (%s).\n"
            "  Is `./swarm serve-slice` still running on that Mac, and does it show this address and port?\n"
            "  Does that Mac's firewall allow incoming connections (System Settings > Network > Firewall)?\n"
            "  Are both Macs on the same network, and does the network let devices talk to each other?"
            % (layers[0], layers[1], addr[0], addr[1], ex))


class Proc:
    def __init__(self, popen, layers, standby, log_path, t0):
        self.p, self.layers, self.standby, self.log_path, self.t0 = popen, layers, standby, log_path, t0
        self.port = None
        self.ready_s = None
        self.peak_rss = 0
        self.killed = False

    @property
    def addr(self):
        return ("127.0.0.1", self.port)

    def log_tail(self, n=25):
        try:
            with open(self.log_path, errors="replace") as f:
                return "".join(f.readlines()[-n:])
        except OSError:
            return ""


class Workers:
    """Starts `$PYTHON -m swarmchain worker ...` processes (the CLI of examples/cli_demo.sh)."""

    def __init__(self, engine, engine_module, model, tmp, extra_env=None):
        self.engine, self.engine_module, self.model, self.tmp = engine, engine_module, model, tmp
        self.python = os.environ.get("PYTHON") or sys.executable
        self.env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""),
                        PYTHONDONTWRITEBYTECODE="1", SWARM_ENGINE_STATS_DIR=tmp)
        if engine == "standin":
            self.env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.env.update(extra_env or {})
        self.procs = []
        self._stop = threading.Event()
        self._sampler = None

    def spawn(self, specs, timeout):
        """specs: [(layers, standby)].  Starts them together, waits for every READY line."""
        new = []
        for layers, standby in specs:
            cmd = [self.python, "-m", "swarmchain", "worker", "--host", "127.0.0.1", "--port", "0",
                   "--layers", "%d:%d" % layers]
            if standby:
                cmd.append("--standby")
            if self.engine != "standin":
                cmd += ["--engine", self.engine, "--engine-module", self.engine_module]
            if self.model:
                cmd += ["--model", str(self.model)]
            log_path = os.path.join(self.tmp, "worker-%d-%d%s-%d.log" % (layers[0], layers[1], "-standby" if standby else "", len(self.procs) + len(new)))
            with open(log_path, "w") as logf:
                p = subprocess.Popen(cmd, env=self.env, cwd=HERE, stdout=subprocess.PIPE, stderr=logf)
            new.append(Proc(p, layers, standby, log_path, time.time()))
        self.procs += new

        def wait_ready(w):
            line = w.p.stdout.readline().decode(errors="replace").split()
            if len(line) == 2 and line[0] == "READY":
                w.port, w.ready_s = int(line[1]), time.time() - w.t0
        ths = [threading.Thread(target=wait_ready, args=(w,), daemon=True) for w in new]
        [t.start() for t in ths]
        end = time.time() + timeout
        for t in ths:
            t.join(max(0.0, end - time.time()))
        bad = [w for w in new if w.port is None]
        if bad:
            w = bad[0]
            state = "exited with code %s" % w.p.poll() if w.p.poll() is not None else "not ready after %.0f s" % timeout
            raise RuntimeError("worker for layers %d:%d %s.  Last lines of its log:\n%s" % (
                w.layers[0], w.layers[1], state, w.log_tail()))
        if self._sampler is None:
            self._sampler = threading.Thread(target=self._sample, daemon=True)
            self._sampler.start()
        return new

    def _sample(self):
        """Peak resident memory per worker, from `ps` (works on macOS and Linux)."""
        while not self._stop.is_set():
            live = [w for w in self.procs if w.p.poll() is None]
            if live:
                try:
                    out = subprocess.run(["ps", "-o", "pid=,rss=", "-p", ",".join(str(w.p.pid) for w in live)],
                                         capture_output=True, text=True, timeout=5).stdout
                    rss = {int(a): int(b) * 1024 for a, b in (l.split() for l in out.splitlines() if len(l.split()) == 2)}
                    for w in live:
                        w.peak_rss = max(w.peak_rss, rss.get(w.p.pid, 0))
                except Exception:
                    pass
            self._stop.wait(0.25)

    def by_addr(self, addr):
        for w in self.procs:
            if tuple(w.addr) == tuple(addr):
                return w
        return None

    def kill(self, w):
        w.killed = True
        try:
            os.kill(w.p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def engine_stats(self):
        out = {}
        for f in glob.glob(os.path.join(self.tmp, "engine-*.json")):
            try:
                with open(f) as fh:
                    d = json.load(fh)
                out[d["pid"]] = d
            except Exception:
                pass
        return out

    def close(self):
        self._stop.set()
        for w in self.procs:
            if w.p.poll() is None:
                try:
                    os.kill(w.p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for w in self.procs:
            try:
                w.p.wait(timeout=10)
            except Exception:
                pass
            if w.p.stdout:
                w.p.stdout.close()


# =========================================================================== references
def standin_reference(prompt_ids, max_tokens, stop_ids, model, sample):
    """Single process, every layer, same sampler: the ground truth for the stand-in engine."""
    from swarmchain.engine import StandInEngine
    eng = StandInEngine(model, 0, None)
    s = eng.new_session()
    toks = list(prompt_ids)
    t0 = time.time()
    h = eng.forward(s, eng.embed(toks), 0)
    out, stamps = [], []
    for _ in range(max_tokens):
        t = T.pick_token(np.asarray(eng.unembed(h[-1:]))[0], *sample, position=len(toks))
        stamps.append(time.time() - t0)
        if t in stop_ids:
            break
        out.append(t)
        toks.append(t)
        h = eng.forward(s, eng.embed([t]), len(toks) - 1)
    return {"ids": out, "stamps": stamps}


def mlx_reference(model_dir, prompt_ids, max_tokens, stop_ids, mode, sample):
    """Runs INSIDE the reference subprocess.  Two single-process runs with plain mlx-lm:

    stock   mlx_lm.stream_generate(model, tokenizer, prompt_ids): the library's own greedy
            loop.  It feeds prompt[:-1] as one batch and the last prompt token on its own.
    manual  the same public model call, model(ids, cache=cache), driven here: whole prompt
            in one batch (exactly the chunking the chain uses), then one token at a time,
            tokens chosen by the same pick_token() the chain uses (so it also covers
            --temperature).
    """
    import mlx.core as mx
    import mlx_lm
    out = {"mlx_lm": getattr(mlx_lm, "__version__", "?"), "fake_mlx": bool(getattr(mx, "FAKE", False))}
    t = time.time()
    model, tokenizer = mlx_lm.load(str(model_dir))
    out["load_seconds"] = time.time() - t
    peak = getattr(mx, "get_peak_memory", lambda: -1)
    reset = getattr(mx, "reset_peak_memory", lambda: None)
    out["memory_after_load"] = int(getattr(mx, "get_active_memory", lambda: -1)())
    stop = set(stop_ids)
    greedy = not (sample[0] and sample[0] > 0)
    if mode in ("stock", "both") and greedy:
        try:
            reset()
            ids, tps, ptps, why = [], None, None, "max_tokens"
            t0 = time.time()
            stamps = []
            for r in mlx_lm.stream_generate(model, tokenizer, [int(i) for i in prompt_ids], max_tokens=max_tokens):
                stamps.append(time.time() - t0)
                tps, ptps = r.generation_tps, r.prompt_tps
                tok = int(r.token)
                if tok in stop or r.finish_reason == "stop":
                    why = "stop:%d" % tok
                    break
                ids.append(tok)
            out["stock"] = {"ids": ids, "stamps": stamps, "generation_tps": tps, "prompt_tps": ptps,
                            "stopped": why, "peak_memory": int(peak())}
        except Exception:
            out["stock"] = {"error": traceback.format_exc()}
    if mode in ("manual", "both") or not greedy:
        try:
            from mlx_lm.models.cache import make_prompt_cache
            reset()
            cache = make_prompt_cache(model)
            toks = [int(i) for i in prompt_ids]
            ids, stamps, why = [], [], "max_tokens"
            t0 = time.time()
            logits = model(mx.array(toks)[None], cache=cache)
            for _ in range(max_tokens):
                row = np.array(logits[0, -1].astype(mx.float32))
                tok = T.pick_token(row, *sample, position=len(toks))
                stamps.append(time.time() - t0)
                if tok in stop:
                    why = "stop:%d" % tok
                    break
                ids.append(tok)
                toks.append(tok)
                logits = model(mx.array([tok])[None], cache=cache)
            out["manual"] = {"ids": ids, "stamps": stamps, "stopped": why, "peak_memory": int(peak())}
        except Exception:
            out["manual"] = {"error": traceback.format_exc()}
    return out


def run_reference_subprocess(model_dir, prompt_ids, max_tokens, stop_ids, mode, sample, tmp, timeout):
    """A fresh process, so its memory is its own and the workers are gone before it loads."""
    job = os.path.join(tmp, "reference-job.json")          # token ids only, in a 0700 temp dir, deleted after
    res = os.path.join(tmp, "reference-result.json")
    with open(job, "w") as f:
        json.dump(dict(model=str(model_dir), prompt_ids=list(prompt_ids), max_tokens=max_tokens,
                       stop_ids=sorted(stop_ids), mode=mode, sample=list(sample)), f)
    python = os.environ.get("PYTHON") or sys.executable
    p = subprocess.run([python, os.path.abspath(__file__), "--_reference", job, res],
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True, timeout=timeout)
    try:
        with open(res) as f:
            return json.load(f)
    except Exception:
        return {"error": "reference process failed (exit %s):\n%s" % (p.returncode, (p.stderr or "")[-3000:])}
    finally:
        for f in (job, res):
            try:
                os.remove(f)
            except OSError:
                pass


def compare(a, b):
    """(identical, index of first difference or None, n compared)"""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return False, i, n
    return len(a) == len(b), (None if len(a) == len(b) else n), n


# =========================================================================== the chat run
def run_chat(a, out=None, say=None):
    """Returns (report dict, exit code).  `a` is the argparse namespace."""
    out = out or sys.stdout
    say = say or (lambda s: print(s, file=sys.stderr, flush=True))
    rep = {"kind": "chat", "time": stamp(), "engine": a.engine, "platform": platform.platform(),
           "python": platform.python_version()}
    engine = a.engine
    model = a.model if engine == "standin" else T.resolve_model_dir(a.model, allow_download=a.download)
    if engine != "standin":
        fam, mt, _ = T.detect_family(model)
        rep.update(model=os.path.basename(str(model).rstrip("/")), family=fam, model_type=mt)
        tok = T.load_tokenizer(model)
    else:
        from swarmchain.engine import _parse_spec
        vocab = _parse_spec(model)["vocab"]
        tdir = a.tokenizer and T.resolve_model_dir(a.tokenizer)
        tok = T.load_tokenizer(tdir, vocab)
        if tok.vocab_size > vocab:
            raise SystemExit("stand-in vocab %d is smaller than the tokenizer's %d" % (vocab, tok.vocab_size))
        rep.update(model="standin", family="standin")
    prompt_ids = tok.chat_ids(a.prompt, a.system, a.think)
    stop_ids = set(tok.eos_ids)
    sample = (a.temperature, a.top_p, a.seed)
    n_layers = model_layers(model, engine)
    slices = make_cuts(n_layers, a.slices, a.cuts)
    kill_slice = min(a.kill_slice if a.kill_slice is not None else len(slices) // 2, len(slices) - 1)

    # ---- how many standbys fit
    wbytes = weights_bytes(model) if engine != "standin" else 0
    ram = phys_ram()
    want = a.standbys
    if want == "auto":
        if wbytes and ram and 2.0 * wbytes > 0.7 * ram:
            want = str(kill_slice) if a.kill_after else "none"
            say("note: weights are %s and this machine has %s; a standby for every slice would need a second "
                "copy of the model, so standbys = %s (override with --standbys all)" % (gb(wbytes), gb(ram), want))
        else:
            want = "all"
    sb = list(range(len(slices))) if want == "all" else [] if want == "none" else [int(x) for x in want.split(",") if x]
    _rsb = parse_remote(getattr(a, "remote_standby", None), len(slices), "--remote-standby")
    if a.kill_after and kill_slice in parse_remote(getattr(a, "remote", None), len(slices), "--remote"):
        raise SystemExit("--kill-after can only kill a worker on this Mac, and slice %d is remote; "
                         "pick a local slice with --kill-slice" % kill_slice)
    if a.kill_after and kill_slice not in sb and kill_slice not in _rsb:
        raise SystemExit("--kill-after needs a standby for slice %d (use --standbys all or --standbys %d)" % (kill_slice, kill_slice))
    remote = parse_remote(getattr(a, "remote", None), len(slices), "--remote")
    remote_sb = parse_remote(getattr(a, "remote_standby", None), len(slices), "--remote-standby")
    sb = sorted(set(sb) - set(remote_sb))          # a remote standby replaces the local one for that slice
    local_layers = sum(b - s for i, (s, b) in enumerate(slices) if i not in remote) + \
        sum(slices[i][1] - slices[i][0] for i in sb)
    est = wbytes * local_layers / float(n_layers) if wbytes else 0
    if est and ram and est > 0.9 * ram and not a.force:
        raise SystemExit("the workers would hold about %s of weights on a %s machine; use fewer standbys or --force" % (gb(est), gb(ram)))
    rep.update(n_layers=n_layers, slices=slices, standby_slices=sb, weights_bytes=wbytes, ram_bytes=ram,
               n_prompt_tokens=len(prompt_ids), max_tokens=a.max_tokens, thinking=bool(a.think),
               sampling=dict(temperature=a.temperature, top_p=a.top_p, seed=a.seed),
               tokenizer=dict(kind=tok.name, vocab=tok.vocab_size, eos_ids=sorted(stop_ids),
                              has_template=getattr(tok, "has_template", False),
                              has_thinking_switch=getattr(tok, "has_thinking_switch", False)))

    tmp = tempfile.mkdtemp(prefix="swarm-chat-")
    ws = Workers(engine, a.engine_module, model, tmp)
    co = None
    code = 0
    try:
        for i, addr in sorted(remote.items()):
            check_reachable(addr, slices[i])
        for i, addr in sorted(remote_sb.items()):
            check_reachable(addr, slices[i])
        n_local = len(slices) - len(remote)
        say("starting %d worker process%s here (%s) + %d standby: layers %s" % (
            n_local, "es" if n_local != 1 else "", engine, len(sb),
            " ".join("%d:%d%s" % (s[0], s[1], "@%s:%d" % remote[i] if i in remote else "") for i, s in enumerate(slices))))
        local = iter(ws.spawn([(s, False) for i, s in enumerate(slices) if i not in remote], a.load_timeout))
        prim = [Remote(remote[i], s) if i in remote else next(local) for i, s in enumerate(slices)]
        stand = ws.spawn([(slices[i], True) for i in sb], a.load_timeout) if sb else []
        stand = list(stand) + [Remote(addr, slices[i], True) for i, addr in sorted(remote_sb.items())]
        for i, addr in sorted(remote.items()):
            say("  primary  layers %2d:%-2d  on %s:%d (another Mac)" % (slices[i][0], slices[i][1], addr[0], addr[1]))
        for i, addr in sorted(remote_sb.items()):
            say("  standby  layers %2d:%-2d  on %s:%d (another Mac)" % (slices[i][0], slices[i][1], addr[0], addr[1]))
        rep.update(remote_slices=sorted(remote), remote_standby_slices=sorted(remote_sb))
        est0 = ws.engine_stats()
        for w in ws.procs:
            e = est0.get(w.p.pid, {})
            say("  %-8s layers %2d:%-2d  pid %-6d ready in %6.2f s%s" % (
                "standby" if w.standby else "primary", w.layers[0], w.layers[1], w.p.pid, w.ready_s,
                "  (engine load %.2f s, weights %s)" % (e["load_seconds"], gb(e.get("weights_nbytes", 0))) if e else ""))

        from swarmchain.coordinator import Coordinator, Cfg
        kw = dict(shadow=bool(stand), hedge=bool(stand) and not a.no_hedge)
        if engine != "standin":
            kw.update(hang_s=a.hang_s, detect_ms=5000.0, hedge_ms=a.hedge_ms)
        spec = int(getattr(a, "spec", 0) or 0)
        if spec:
            # pipelined speculation (SPECULATION.md): off unless asked for
            hint = a.spec_draft if a.spec_draft in ("lens", "mtp") else None
            kw.update(spec=spec, spec_hint=hint, spec_adapt=not a.spec_no_adapt, spec_min_accept=a.spec_min_accept)
        kw = {k: v for k, v in kw.items() if hasattr(Cfg, k)}
        cls = T.make_sampling_coordinator(*sample) if a.temperature > 0 else Coordinator
        events = []
        co = cls([w.addr for w in prim], [w.addr for w in stand], [], Cfg(**kw),
                 log=(lambda s: events.append((time.time(), s))) if not a.verbose else say)
        if spec:
            from swarmchain.draft import NGramDraft
            caps = [(s.primary.info.get("draft") or {}) for s in co.slices]
            if a.spec_draft == "ngram":
                co.draft = NGramDraft()
            elif a.spec_draft == "lens+ngram":
                co.cfg.spec_hint, co.draft = "lens", NGramDraft()
            say("speculation    : depth %d, draft %s%s (first slice offers %s, last slice offers %s)" % (
                spec, a.spec_draft, "" if not a.spec_no_adapt else ", adaptive switch off",
                ",".join(k for k, v in caps[0].items() if v) or "nothing",
                ",".join(k for k, v in caps[-1].items() if v) or "nothing"))
            if a.spec_draft == "mtp" and not caps[-1].get("mtp"):
                say("speculation    : the last slice has no multi-token head (run draft_diagnose.py): no guesses will come")
        killed = {}

        def on_token(t, i, now):
            if a.kill_after and i + 1 == a.kill_after and not killed:
                target = None
                for idx, role, addr in co.layout():
                    if idx == kill_slice and role == "primary":
                        target = ws.by_addr(addr)
                if target is not None:
                    ws.kill(target)
                    killed.update(at_token=i + 1, time=now, pid=target.p.pid, layers=list(target.layers))
                    say("\n>>> kill -9 primary of slice %d (layers %d:%d, pid %d) after %d tokens" % (
                        kill_slice, target.layers[0], target.layers[1], target.p.pid, i + 1))

        def on_piece(p):
            out.write(p)
            out.flush()
        t_run = time.time()
        g = T.generate_text(co, tok, prompt_ids, a.max_tokens, on_piece=on_piece, on_token=on_token, stop_ids=stop_ids)
        out.write("\n")
        out.flush()
        first, tps = T.rates(g["stamps"])
        gaps = np.diff([0.0] + g["stamps"])
        chain = dict(n_tokens=len(g["ids"]), stopped=g["stopped"], first_token_s=first, tokens_per_s=tps,
                     total_s=time.time() - t_run, max_gap_ms=float(gaps[1:].max() * 1e3) if len(gaps) > 1 else None,
                     median_gap_ms=float(np.median(gaps[1:]) * 1e3) if len(gaps) > 1 else None)
        if killed:
            k = killed["at_token"]
            killed["pause_ms"] = float(gaps[k] * 1e3) if k < len(gaps) else None
            chain["kill"] = {x: killed[x] for x in ("at_token", "pid", "layers", "pause_ms")}
        try:
            chain["coordinator_stats"] = {k: v for k, v in co.stats.items() if v}
            chain["timing"] = co.timing()
            if spec:
                chain["speculation"] = dict(co.spec_numbers(), depth=spec, draft=a.spec_draft)
            chain["state"] = {addr: {k: v for k, v in st.items() if k in ("state_nbytes", "outbuf_nbytes", "len", "slice", "role", "rollbacks", "resets")}
                              for addr, st in co.worker_stats().items()}
        except Exception as ex:
            chain["stats_error"] = repr(ex)
        rep["chain"] = chain
        try:
            co.close()
        except Exception:
            pass
        co = None
        if spec and not killed and not a.kill_after and not getattr(a, "no_spec_compare", False):
            # the same prompt once more on the same workers WITHOUT speculation: the token ids
            # must be identical, and the difference in ms per token is what speculation bought
            try:
                co = cls([w.addr for w in prim], [w.addr for w in stand], [], Cfg(**dict(kw, spec=0, spec_hint=None)))
                g0 = T.generate_text(co, tok, prompt_ids, a.max_tokens, stop_ids=stop_ids)
                gaps0 = np.diff([0.0] + g0["stamps"])
                same, at, _ = compare(g["ids"], g0["ids"])
                chain["speculation"].update(
                    identical_to_no_speculation=same, first_difference=at,
                    median_gap_ms_without=float(np.median(gaps0[1:]) * 1e3) if len(gaps0) > 1 else None,
                    tokens_per_s_without=T.rates(g0["stamps"])[1], timing_without=co.timing())
                if not same:
                    code = 1
            except Exception as ex:
                chain["speculation"]["compare_error"] = repr(ex)
            finally:
                try:
                    co.close()
                except Exception:
                    pass
                co = None
        time.sleep(0.3)                    # one more ps sample
        est1 = ws.engine_stats()
        rep["workers"] = []
        for w in ws.procs:
            e = est1.get(w.p.pid, {})
            rep["workers"].append(dict(
                layers=list(w.layers), standby=w.standby, pid=w.p.pid, killed=w.killed, ready_s=w.ready_s,
                peak_rss_bytes=w.peak_rss, engine_load_s=e.get("load_seconds"),
                weights_bytes=e.get("weights_nbytes"), mlx_peak_bytes=(e.get("memory") or {}).get("peak"),
                mlx_active_bytes=(e.get("memory") or {}).get("active"), hidden_dtype=e.get("hidden_dtype")))
        ws.close()

        # ---- single-process reference
        ref = None
        if a.reference != "none":
            say("reference: same prompt ids, one process%s ..." % ("" if engine == "standin" else ", plain mlx-lm"))
            if engine == "standin":
                r = standin_reference(prompt_ids, a.max_tokens, stop_ids, model, sample)
                ref = {"manual": r}
            else:
                ref = run_reference_subprocess(model, prompt_ids, a.max_tokens, stop_ids, a.reference, sample, tmp, a.reference_timeout)
            rr = {k: v for k, v in ref.items() if k not in ("stock", "manual")}
            for name in ("manual", "stock"):
                r = ref.get(name)
                if not r:
                    continue
                if "error" in r:
                    rr[name] = {"error": r["error"]}
                    code = 1
                    continue
                same, at, n = compare(g["ids"], r["ids"])
                f, tp = T.rates(r["stamps"])
                rr[name] = dict(identical=same, first_difference=at, n_tokens=len(r["ids"]), first_token_s=f,
                                tokens_per_s=tp, library_generation_tps=r.get("generation_tps"),
                                peak_memory_bytes=r.get("peak_memory"))
                if not same and name == "manual":
                    code = 1
            if "error" in ref:
                code = 1
            rep["reference"] = rr
        if a.save_text:
            rep["text"] = dict(prompt=a.prompt, system=a.system, answer=g["text"], prompt_ids=list(prompt_ids),
                               answer_ids=g["ids"], reference_ids={k: v.get("ids") for k, v in (ref or {}).items() if isinstance(v, dict)})
        rep["_ids"] = g["ids"]             # for callers; removed before anything is written
        rep["_text"] = g["text"]
    except Exception:
        rep["error"] = traceback.format_exc()
        logs = {}
        for w in ws.procs:
            tail = w.log_tail(40)
            if tail.strip():
                logs["layers %d:%d%s pid %d" % (w.layers[0], w.layers[1], " standby" if w.standby else "", w.p.pid)] = tail
        rep["worker_logs"] = logs
        code = 2
    finally:
        if co is not None:
            try:
                co.close()
            except Exception:
                pass
        ws.close()
        shutil.rmtree(tmp, ignore_errors=True)
    return rep, code


def print_report(rep, say):
    if "error" in rep:
        say("\nFAILED:\n" + rep["error"])
        for k, v in rep.get("worker_logs", {}).items():
            say("---- worker %s (stderr tail)\n%s" % (k, v))
        return
    c = rep["chain"]
    say("")
    say("prompt %d tokens -> %d tokens generated (%s)" % (rep["n_prompt_tokens"], c["n_tokens"], c["stopped"]))
    say("chain          : first token %.2f s, then %s tok/s (median %s ms/token, worst %s ms)" % (
        c["first_token_s"] or 0, "%.1f" % c["tokens_per_s"] if c["tokens_per_s"] else "n/a",
        "%.1f" % c["median_gap_ms"] if c["median_gap_ms"] is not None else "n/a",
        "%.0f" % c["max_gap_ms"] if c["max_gap_ms"] is not None else "n/a"))
    for r in c.get("timing") or ():
        if "worker_ms" in r:
            say("  slice %d       : round trip %.2f ms = worker %.2f (model %.2f, unembed %.2f) + link and framing %.2f"
                "   [%d steps]" % (r["slice"], r["round_trip_ms"], r["worker_ms"], r["engine_ms"], r["unembed_ms"],
                                   r["link_and_framing_ms"], r["steps"]))
    sp = c.get("speculation")
    if sp:
        g = sp["hits"] + sp["misses"]
        say("speculation    : depth %d, draft %s: %d guesses checked, %s right; %d slice steps thrown away (%.2f per token); %s" % (
            sp["depth"], sp["draft"], g, "%.0f%%" % (100.0 * sp["hits"] / g) if g else "n/a", sp["wasted_steps"],
            sp["wasted_steps"] / float(max(1, c["n_tokens"])), "on at the end" if sp["on"] else "SWITCHED OFF by the adaptive switch"))
        if "identical_to_no_speculation" in sp:
            say("                 same prompt, same workers, speculation off: %s ms/token median (with: %s) -> token ids %s" % (
                "%.1f" % sp["median_gap_ms_without"] if sp.get("median_gap_ms_without") is not None else "n/a",
                "%.1f" % c["median_gap_ms"] if c["median_gap_ms"] is not None else "n/a",
                "IDENTICAL" if sp["identical_to_no_speculation"] else
                "DIFFERENT (first difference at generated token %s): THIS IS A BUG, send the file" % sp["first_difference"]))
        elif sp.get("compare_error"):
            say("                 comparison run without speculation failed: %s" % sp["compare_error"])
        if sp.get("T0_ms"):
            say("                 without speculation %.1f ms/token by the slices' round trips; all guesses right would be "
                "%.1f; break-even acceptance %.0f%%" % (sp["T0_ms"], sp["H_ms"], 100 * sp["break_even"]))
    if "kill" in c:
        k = c["kill"]
        say("kill           : primary of layers %d:%d killed after token %d; next token took %s ms" % (
            k["layers"][0], k["layers"][1], k["at_token"], "%.0f" % k["pause_ms"] if k["pause_ms"] is not None else "n/a"))
    for name, label in (("manual", "one process   "), ("stock", "mlx_lm stock  ")):
        r = (rep.get("reference") or {}).get(name)
        if not r:
            continue
        if "error" in r:
            say("%s : FAILED\n%s" % (label, r["error"]))
            continue
        verdict = "IDENTICAL token ids" if r["identical"] else "DIFFERENT (first difference at generated token %s)" % r["first_difference"]
        say("%s : first token %.2f s, then %s tok/s  -> %s" % (
            label, r["first_token_s"] or 0, "%.1f" % r["tokens_per_s"] if r["tokens_per_s"] else "n/a", verdict))
    if (rep.get("reference") or {}).get("error"):
        say("reference      : " + rep["reference"]["error"])
    say("workers        :")
    for w in rep["workers"]:
        say("  %-7s layers %2d:%-2d  ready %6.2f s  engine load %s  peak RSS %s  MLX peak %s%s" % (
            "standby" if w["standby"] else "primary", w["layers"][0], w["layers"][1], w["ready_s"],
            "%.2f s" % w["engine_load_s"] if w["engine_load_s"] is not None else "n/a",
            gb(w["peak_rss_bytes"]), gb(w["mlx_peak_bytes"] or 0), "  (killed)" if w["killed"] else ""))


def cmd_chat(a):
    if a.fake_mlx:
        use_fake_mlx()
    say = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    rep, code = run_chat(a, say=say)
    print_report(rep, say)
    rep.pop("_ids", None)
    rep.pop("_text", None)
    path = os.path.join(results_dir(), "chat-%s.json" % stamp())
    with open(path, "w") as f:
        json.dump(rep, f, indent=1)
    say("result file    : %s (%s)" % (path, "includes the text, as asked" if a.save_text else "numbers only, no text"))
    return code


# =========================================================================== --diagnose
class Diag:
    def __init__(self, path):
        self.path = path
        self.rep = {"kind": "chat-diagnose", "time": stamp(), "steps": []}
        self.write()

    def write(self):
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.rep, f, indent=1, default=str)
        os.replace(self.path + ".tmp", self.path)

    def step(self, name, fn):
        """Run one step in its own try/except; the file on disk is current after every step."""
        print("[..] %s" % name, flush=True)
        t = time.time()
        rec = {"step": name}
        self.rep["steps"].append(rec)
        self.write()                                  # so a hard crash still names the step
        try:
            detail = fn()
            rec.update(ok=True, seconds=round(time.time() - t, 3), detail=detail)
            print("[ok] %s  (%.2f s)  %s" % (name, time.time() - t, json.dumps(detail, default=str)[:300]), flush=True)
            res = detail
        except BaseException as ex:                   # noqa: B902  (KeyboardInterrupt is re-raised below)
            rec.update(ok=False, seconds=round(time.time() - t, 3), error=repr(ex), traceback=traceback.format_exc())
            print("[FAIL] %s  (%.2f s)\n%s" % (name, time.time() - t, traceback.format_exc()), flush=True)
            res = None
            if isinstance(ex, KeyboardInterrupt):
                self.write()
                raise
        self.write()
        return res


def _finite(x):
    x = np.asarray(x, dtype=np.float32)
    return bool(np.isfinite(x).all())


def cmd_diagnose(a):
    if a.fake_mlx:
        use_fake_mlx()
    path = os.path.join(results_dir(), "chat-diagnose-%s.json" % stamp())
    D = Diag(path)
    print("writing %s (complete after every step; paste this one file back)" % path)
    S = {}          # things later steps need

    def machine():
        return dict(platform=platform.platform(), machine=platform.machine(), python=sys.version.split()[0],
                    executable=sys.executable, ram=gb(phys_ram()), cwd_is_prototype=os.getcwd() == HERE,
                    env={k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_OFFLINE", "SWARM_MLX_THREAD", "SWARM_FAKE_MLX", "PYTHON") if os.environ.get(k)})
    D.step("machine", machine)

    def versions():
        v = {}
        for m in ("numpy", "mlx", "mlx.core", "mlx_lm", "tokenizers", "transformers", "jinja2", "huggingface_hub"):
            try:
                mod = __import__(m, fromlist=["x"])
                v[m] = getattr(mod, "__version__", "imported, no __version__")
            except Exception as ex:
                v[m] = "IMPORT FAILED: %r" % ex
        try:
            from importlib.metadata import version
            v["mlx (dist)"], v["mlx-lm (dist)"] = version("mlx"), version("mlx-lm")
        except Exception as ex:
            v["dist"] = repr(ex)
        import mlx.core as mx
        v["fake_mlx"] = bool(getattr(mx, "FAKE", False))
        v["metal"] = str(getattr(getattr(mx, "metal", None), "is_available", lambda: "n/a")())
        v["default_device"] = str(mx.default_device())
        return v
    D.step("versions of mlx / mlx_lm", versions)

    def find_model():
        S["dir"] = T.resolve_model_dir(a.model, allow_download=a.download)
        files = sorted(os.listdir(S["dir"]))
        return dict(asked=a.model, folder=S["dir"], weights=gb(weights_bytes(S["dir"])),
                    files={f: os.path.getsize(os.path.join(S["dir"], f)) for f in files if os.path.isfile(os.path.join(S["dir"], f))})
    if D.step("model folder", find_model) is None:
        print("cannot continue without a model folder; see %s" % path)
        return 2
    mdir = S["dir"]

    def config():
        fam, mt, text = T.detect_family(mdir)
        cfg = T.read_config(mdir)
        S.update(family=fam, n=int(text["num_hidden_layers"]))
        keys = ("hidden_size", "num_hidden_layers", "vocab_size", "tie_word_embeddings", "full_attention_interval",
                "num_attention_heads", "num_key_value_heads", "head_dim", "num_experts", "num_experts_per_tok",
                "linear_num_value_heads", "linear_num_key_heads", "linear_key_head_dim", "linear_value_head_dim",
                "linear_conv_kernel_dim", "torch_dtype", "dtype", "eos_token_id", "bos_token_id")
        q = cfg.get("quantization") or {}
        return dict(family_detected=fam, model_type=mt, raw_model_type=cfg.get("model_type"),
                    architectures=cfg.get("architectures"), has_text_config="text_config" in cfg,
                    top_level_keys=sorted(cfg.keys()), text={k: text.get(k) for k in keys if k in text},
                    top_tie_word_embeddings=cfg.get("tie_word_embeddings"), top_eos_token_id=cfg.get("eos_token_id"),
                    quantization={k: v for k, v in q.items() if not isinstance(v, dict)},
                    quantization_per_layer_overrides=sum(isinstance(v, dict) for v in q.values()))
    D.step("config.json: family, layers, hidden, vocab", config)

    def tokenizer():
        tok = T.ChatTokenizer(mdir)
        S["tok"] = tok
        ids = tok.chat_ids(DIAG_PROMPT, None, False)
        S["prompt_ids"] = ids
        ids_think = tok.chat_ids(DIAG_PROMPT, None, True)
        return dict(vocab=tok.vocab_size, eos_ids=sorted(tok.eos_ids), eos_tokens=[tok.decode([i], False) for i in sorted(tok.eos_ids)],
                    has_template=tok.has_template, has_thinking_switch=tok.has_thinking_switch,
                    template_source="chat_template.jinja" if os.path.isfile(os.path.join(mdir, "chat_template.jinja")) else "tokenizer_config.json",
                    prompt=DIAG_PROMPT, prompt_ids=ids, rendered=tok.render([{"role": "user", "content": DIAG_PROMPT}]),
                    tail_thinking_off=tok.decode(ids[-8:], False), tail_thinking_on=tok.decode(ids_think[-8:], False),
                    roundtrip_ok=tok.decode(tok.encode("héllo 🙂 世界")) == "héllo 🙂 世界")
    D.step("tokenizer + chat template (no MLX)", tokenizer)
    if "prompt_ids" not in S:
        S["prompt_ids"] = [1, 2, 3, 4, 5]

    def tokenizer_vs_mlx_lm():
        from mlx_lm.utils import load_tokenizer
        from pathlib import Path
        tw = load_tokenizer(Path(mdir))
        msgs = [{"role": "user", "content": DIAG_PROMPT}]
        out = {}
        for think in (False, True):
            ref = tw.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=think)
            ref = list(ref["input_ids"]) if hasattr(ref, "keys") else list(ref)
            mine = S["tok"].chat_ids(DIAG_PROMPT, None, think)
            out["same_ids_thinking_%s" % ("on" if think else "off")] = mine == ref
            if mine != ref:
                out["mine_%s" % think], out["mlx_lm_%s" % think] = mine, ref
        out["mlx_lm_eos_token_ids"] = sorted(getattr(tw, "eos_token_ids", []) or [])
        out["mine_eos_ids"] = sorted(S["tok"].eos_ids)
        return out
    D.step("tokenizer: same prompt ids as mlx_lm's own tokenizer", tokenizer_vs_mlx_lm)

    def api_probe():
        import importlib
        import inspect
        import mlx_lm.utils as U
        out = {"load_model_signature": str(inspect.signature(U.load_model)), "_get_classes": hasattr(U, "_get_classes")}
        for mod, names in (("mlx_lm.models.base", ("create_attention_mask", "create_ssm_mask")),
                           ("mlx_lm.layers.attention", ("create_attention_mask",)),
                           ("mlx_lm.layers.recurrent", ("create_ssm_mask",)),
                           ("mlx_lm.models.cache", ("KVCache", "ArraysCache", "make_prompt_cache"))):
            try:
                m = importlib.import_module(mod)
                out[mod] = {n: hasattr(m, n) for n in names}
            except Exception as ex:
                out[mod] = "import failed: %r" % ex
        from mlx_lm.models.cache import ArraysCache, KVCache
        out["KVCache"] = {n: hasattr(KVCache, n) for n in ("trim", "update_and_fetch", "make_mask", "state", "nbytes", "step")}
        out["KVCache_instance_attrs"] = sorted(vars(KVCache()).keys())
        out["ArraysCache"] = {n: hasattr(ArraysCache, n) for n in ("make_mask", "advance", "__getitem__", "__setitem__")}
        out["ArraysCache_instance_attrs"] = sorted(vars(ArraysCache(size=2)).keys())
        mt = T.detect_family(mdir)[1]
        try:
            m = importlib.import_module("mlx_lm.models." + mt)
            out["model_module"] = getattr(m, "__file__", "?").split("mlx_lm")[-1]
            out["model_module_classes"] = sorted(n for n, o in vars(m).items() if inspect.isclass(o) and o.__module__ == m.__name__)
        except Exception as ex:
            out["model_module"] = "import mlx_lm.models.%s failed: %r" % (mt, ex)
        import mlx.core as mx
        out["mx"] = {n: hasattr(mx, n) for n in ("get_active_memory", "get_peak_memory", "reset_peak_memory", "clear_cache", "set_wired_limit", "bfloat16")}
        return out
    D.step("mlx_lm API surface the engine relies on", api_probe)

    def lazy_structure():
        """Build the module tree WITHOUT reading weights (lazy=True, no eval) and report where
        the engine expects things to be."""
        from pathlib import Path
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.utils import load_model
        model, cfg = load_model(Path(mdir), lazy=True)
        out = {"Model": type(model).__name__, "Model_children": {k: type(v).__name__ for k, v in model.items()},
               "has_make_cache": hasattr(model, "make_cache")}

        def sub(name, obj):
            if obj is not None and hasattr(obj, "items"):
                out[name] = {k: (type(v).__name__ if not isinstance(v, list) else "list[%d] of %s" % (len(v), type(v[0]).__name__ if v else "?"))
                             for k, v in obj.items()}
        inner = getattr(model, "model", None)
        sub("model.model (%s)" % type(inner).__name__, inner)
        sub("model.language_model", getattr(model, "language_model", None))
        sub("model.model.language_model", getattr(inner, "language_model", None) if inner is not None else None)
        sub("model.language_model.model", getattr(getattr(model, "language_model", None), "model", None))
        from engines.mlx_engine import Engine
        lm = Engine._find_text_model(model)
        ho = Engine._find_head_owner(model)
        layers = lm.layers
        out["text_model"] = type(lm).__name__
        out["lm_head_owner"] = type(ho).__name__ if ho is not None else None
        out["tied_embeddings (no lm_head found)"] = ho is None
        out["n_layers"] = len(layers)
        out["layer0"] = {k: type(v).__name__ for k, v in layers[0].items()}
        out["layer_kinds"] = "".join("L" if getattr(l, "is_linear", False) else "A" for l in layers)
        out["layers_have_is_linear"] = hasattr(layers[0], "is_linear")
        params = tree_flatten(model.parameters())
        out["n_parameters_arrays"] = len(params)
        show = {}
        for k, v in params:
            if ("embed_tokens" in k or "lm_head" in k or k.endswith(".norm.weight")
                    or ".layers.0." in k or k.startswith("layers.0.")):
                show[k] = "%s %s" % (tuple(v.shape), v.dtype)
        out["shapes"] = dict(list(show.items())[:60])
        if hasattr(model, "make_cache"):
            out["make_cache_classes"] = [type(c).__name__ for c in model.make_cache()][:8]
        out["active_memory_after_lazy_build"] = int(getattr(mx, "get_active_memory", lambda: -1)())
        del model, layers, lm, ho, params
        gc.collect()
        getattr(mx, "clear_cache", lambda: None)()
        return out
    D.step("module tree (lazy build, no weights read): names and shapes", lazy_structure)

    n = S.get("n") or 2
    cut = max(1, n // 2)

    def load_slice0():
        from engines.mlx_engine import Engine
        S["e0"] = Engine(mdir, 0, cut)
        d = S["e0"].describe()
        d["memory"] = S["e0"].memory()
        return d
    D.step("load slice 0 only (layers 0:%d)" % cut, load_slice0)

    def embed1():
        h = S["e0"].embed(S["prompt_ids"][:1])
        S["h1"] = h
        return dict(shape=list(h.shape), dtype=str(h.dtype), finite=_finite(h), abs_max=float(np.abs(h.astype(np.float32)).max()))
    D.step("embed one token", embed1)

    def forward1():
        s = S["e0"].new_session()
        o = S["e0"].forward(s, S["h1"], 0)
        return dict(shape=list(o.shape), dtype=str(o.dtype), finite=_finite(o), abs_max=float(np.abs(o.astype(np.float32)).max()),
                    session_pos=s.pos, state_nbytes=S["e0"].state_nbytes(s), breakdown=S["e0"].state_breakdown(s))
    D.step("forward one token through slice 0", forward1)

    def forward_from_other_thread():
        box = {}

        def run():
            try:
                s = S["e0"].new_session()
                box["out"] = S["e0"].forward(s, S["h1"], 0)
            except BaseException:
                box["err"] = traceback.format_exc()
        th = threading.Thread(target=run)
        th.start()
        th.join()
        if "err" in box:
            raise RuntimeError(box["err"])
        s = S["e0"].new_session()
        return dict(same_as_this_thread=bool(np.array_equal(box["out"], S["e0"].forward(s, S["h1"], 0))),
                    engine_thread=S["e0"]._exec is not None)
    D.step("forward called from another Python thread (as the worker does)", forward_from_other_thread)

    def load_slice1():
        from engines.mlx_engine import Engine
        S["e1"] = Engine(mdir, cut, None)
        d = S["e1"].describe()
        d["memory"] = S["e1"].memory()
        return d
    D.step("load slice 1 (layers %d:%d)" % (cut, n), load_slice1)

    def unembed1():
        s0, s1 = S["e0"].new_session(), S["e1"].new_session()
        h = S["e1"].forward(s1, S["e0"].forward(s0, S["h1"], 0), 0)
        lg = S["e1"].unembed(h)
        return dict(shape=list(lg.shape), dtype=str(lg.dtype), finite=_finite(lg), argmax=int(np.argmax(lg[0])),
                    argmax_token=S["tok"].decode([int(np.argmax(lg[0]))], False) if "tok" in S else None)
    D.step("unembed (final norm + head) on the last slice", unembed1)

    NTOK = 8

    def two_slices():
        e0, e1 = S["e0"], S["e1"]
        s0, s1 = e0.new_session(), e1.new_session()
        toks, pos, ids, rows = list(S["prompt_ids"]), 0, [], []
        t0 = time.time()
        while len(ids) < NTOK:
            h = e1.forward(s1, e0.forward(s0, e0.embed(toks[pos:]), pos), pos)
            pos = len(toks)
            row = e1.unembed(h[-1:])[0]
            rows.append(row)
            ids.append(int(np.argmax(row)))
            toks.append(ids[-1])
        S.update(ids2=ids, rows2=rows, s0=s0, s1=s1, toks=toks)
        return dict(ids=ids, text=S["tok"].decode(ids, False) if "tok" in S else None, seconds=time.time() - t0,
                    state_nbytes=[e0.state_nbytes(s0), e1.state_nbytes(s1)])
    D.step("2 slices in this process: %d greedy tokens" % NTOK, two_slices)

    def rollback_check():
        """Roll both slices back 5 positions, feed the same tokens again: same outputs?  Then
        back to 0 and the whole thing again."""
        e0, e1, s0, s1, toks = S["e0"], S["e1"], S["s0"], S["s1"], S["toks"]
        P = len(S["prompt_ids"])
        out = {}
        # the sessions hold positions [0, P+NTOK-1): the last generated token was never fed
        back = P + 2
        e0.rollback(s0, back)
        e1.rollback(s1, back)
        out["after_rollback"] = dict(pos=[s0.pos, s1.pos], last_rollback=[s0.last_rollback, s1.last_rollback])
        ids, pos = [], back
        for t in range(back, P + NTOK - 1):
            h = e1.forward(s1, e0.forward(s0, e0.embed([toks[t]]), t), t)
            ids.append(int(np.argmax(e1.unembed(h[-1:])[0])))
        out["regenerated_same_tokens"] = ids == S["ids2"][3:]
        e0.rollback(s0, 0)
        e1.rollback(s1, 0)
        h = e1.forward(s1, e0.forward(s0, e0.embed(toks[:P]), 0), 0)
        row = e1.unembed(h[-1:])[0]
        out["after_rollback_to_0_first_token_same"] = int(np.argmax(row)) == S["ids2"][0]
        out["after_rollback_to_0_logits_bitwise_same"] = bool(np.array_equal(row, S["rows2"][0]))
        out["ok"] = out["regenerated_same_tokens"] and out["after_rollback_to_0_first_token_same"]
        if not out["ok"]:
            raise AssertionError(json.dumps(out, default=str))
        return out
    D.step("cache / rollback check on the 2 slices", rollback_check)

    def free_slices():
        import mlx.core as mx
        before = int(getattr(mx, "get_active_memory", lambda: -1)())
        for k in ("e0", "e1", "s0", "s1"):
            S.pop(k, None)
        gc.collect()
        getattr(mx, "clear_cache", lambda: None)()
        return dict(active_before=before, active_after=int(getattr(mx, "get_active_memory", lambda: -1)()))
    D.step("free the slices", free_slices)

    def full_model():
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.models.cache import make_prompt_cache
        t0 = time.time()
        model, _tok = mlx_lm.load(mdir)
        load_s = time.time() - t0
        cache = make_prompt_cache(model)
        toks, ids, rows = list(S["prompt_ids"]), [], []
        logits = model(mx.array(toks)[None], cache=cache)
        for _ in range(NTOK):
            row = np.array(logits[0, -1].astype(mx.float32))
            rows.append(row)
            ids.append(int(np.argmax(row)))
            logits = model(mx.array([ids[-1]])[None], cache=cache)
        out = dict(load_seconds=load_s, ids=ids, logits_dtype=str(logits.dtype), cache_classes=sorted({type(c).__name__ for c in cache}))
        if "ids2" in S:
            out["tokens_identical_to_2_slices"] = ids == S["ids2"]
            k = min(len(rows), len(S["rows2"]))
            diffs = [float(np.abs(rows[i] - S["rows2"][i]).max()) for i in range(k) if ids[:i] == S["ids2"][:i]]
            out["max_abs_logit_difference_per_step"] = diffs
            out["logits_bitwise_identical"] = bool(diffs) and all(d == 0.0 for d in diffs)
            # stock generation loop, for the record (different prompt chunking: T-1 then 1)
        try:
            stock = []
            for r in mlx_lm.stream_generate(model, _tok, [int(i) for i in S["prompt_ids"]], max_tokens=NTOK):
                stock.append(int(r.token))
            out["stream_generate_ids"] = stock
            out["stream_generate_identical"] = stock[:NTOK] == ids[:len(stock)]
        except Exception:
            out["stream_generate_error"] = traceback.format_exc()
        if "ids2" in S and ids != S["ids2"]:
            raise AssertionError("2 slices and the full model disagree: %s" % json.dumps(out, default=str))
        return out
    D.step("full model in one process: same %d tokens as the 2 slices?" % NTOK, full_model)

    def thread_probe():
        """In a separate process (it may crash): is MLX usable without the engine thread, i.e.
        model loaded on the main thread and called from another one?"""
        python = os.environ.get("PYTHON") or sys.executable
        p = subprocess.run([python, os.path.abspath(__file__), "--_thread-probe", mdir, str(cut)],
                           env=dict(os.environ, SWARM_MLX_THREAD="0", PYTHONDONTWRITEBYTECODE="1"),
                           capture_output=True, text=True, timeout=1800)
        return dict(exit_code=p.returncode, stdout=p.stdout[-1500:], stderr=p.stderr[-3000:])
    if not a.quick:
        D.step("probe: MLX called across threads WITHOUT the engine thread (informational)", thread_probe)

    steps = D.rep["steps"]
    failed = [s["step"] for s in steps if not s.get("ok")]
    crit = [f for f in failed if not f.startswith("probe") and "mlx_lm's own tokenizer" not in f]
    D.rep["summary"] = dict(steps=len(steps), failed=failed, verdict="OK" if not crit else "FAILED")
    D.write()
    print("\n%d steps, %d failed%s" % (len(steps), len(failed), ": " + "; ".join(failed) if failed else ""))
    print("report: %s" % path)
    return 0 if not crit else 1


def cmd_thread_probe(mdir, cut):
    from engines.mlx_engine import Engine
    e = Engine(mdir, 0, int(cut))           # SWARM_MLX_THREAD=0: built on the main thread
    assert e._exec is None
    h = e.embed([1])
    s = e.new_session()
    main = e.forward(s, h, 0)
    box = {}

    def run():
        try:
            s2 = e.new_session()
            box["out"] = e.forward(s2, h, 0)
            box["out2"] = e.forward(s, e.embed([2]), 1)      # session created on the main thread
        except BaseException:
            box["err"] = traceback.format_exc()
    th = threading.Thread(target=run)
    th.start()
    th.join()
    if "err" in box:
        print("cross-thread call FAILED:\n" + box["err"])
        return 1
    print("cross-thread call ok; same result as main thread: %s" % bool(np.array_equal(main, box["out"])))
    return 0


# =========================================================================== --selftest
def cmd_selftest(a):
    """No MLX, no model.  Part 1: tokenizer + stand-in engine through real worker processes.
    Part 2: the MLX code paths against the numpy stand-in for mlx (engines/fake_mlx)."""
    results = []
    tmp_results = tempfile.mkdtemp(prefix="swarm-selftest-")
    os.environ["SWARM_RESULTS_DIR"] = tmp_results
    quiet = lambda s: None  # noqa: E731

    def check(name, cond, extra=""):
        results.append(bool(cond))
        print("%s %-72s %s" % ("PASS" if cond else "FAIL", name, extra), flush=True)

    tdir = None
    for cand in (a.tokenizer, a.model, os.environ.get("SWARM_TOKENIZER_DIR"), os.environ.get("SMOKE_MODEL")):
        if cand:
            try:
                d = T.resolve_model_dir(cand)
                if os.path.isfile(os.path.join(d, "tokenizer.json")):
                    tdir = d
                    break
            except Exception:
                pass
    try:
        if tdir:
            tok = T.ChatTokenizer(tdir)
            print("tokenizer: real, from %s (vocab %d, template %s, thinking switch %s)" % (
                tdir, tok.vocab_size, tok.has_template, tok.has_thinking_switch))
        else:
            tok = T.ByteTokenizer(512)
            print("tokenizer: none found (pass --tokenizer DIR, or set SMOKE_MODEL to a downloaded model); "
                  "using the byte stand-in")
    except ImportError as ex:
        tok, tdir = T.ByteTokenizer(512), None
        print("tokenizer: `tokenizers` not installed (%s); using the byte stand-in" % ex)

    # ---- tokenizer checks
    if tdir:
        ids = tok.chat_ids("Hello 🙂 世界", "Be brief.", False)
        check("chat template renders and encodes", len(ids) > 5 and tok.decode(ids, False).count("Hello 🙂 世界") == 1, "%d tokens" % len(ids))
        check("generation prompt ends with the assistant turn", "assistant" in tok.decode(ids[-6:], False))
        if tok.has_thinking_switch:
            off, on = tok.chat_ids("hi", None, False), tok.chat_ids("hi", None, True)
            check("thinking switch changes the prompt", off != on, "off ends %r" % tok.decode(off[-4:], False))
        check("stop ids found", len(tok.eos_ids) >= 1, str(sorted(tok.eos_ids)))
    s = "naïve café 👩‍👩‍👧‍👦 日本語 العربية\n\tcode()"
    ids = tok.encode(s)
    dec = tok.stream_decoder()
    pieces = [dec.push(i) for i in ids] + [dec.finish()]
    check("streamed pieces join to the original text, no broken characters", "".join(pieces) == s and not any("\ufffd" in p for p in pieces),
          "%d tokens, %d held back" % (len(ids), pieces.count("")))
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(50):
        r = [int(x) for x in rng.integers(0, tok.vocab_size, int(rng.integers(1, 40)))]
        dec = tok.stream_decoder()
        bad += "".join([dec.push(i) for i in r] + [dec.finish()]) != tok.decode(r)
    check("streaming == decode(all) on 50 random id sequences", bad == 0)

    # ---- stand-in chain
    vocab = max(512, tok.vocab_size)
    spec = "standin:layers=12,d=32,heads=4,vocab=%d,mlp=64,seed=3" % vocab
    base = dict(engine="standin", engine_module=None, model=spec, tokenizer=tdir, prompt="Why is the sky blue? 🌍",
                system=None, think=False, max_tokens=40, slices=3, cuts=None, standbys="all", kill_after=0,
                kill_slice=None, temperature=0.0, top_p=1.0, seed=0, reference="both", save_text=False,
                no_hedge=False, hedge_ms=30.0, hang_s=30.0, load_timeout=120.0, reference_timeout=600.0,
                force=False, download=False, verbose=False, fake_mlx=False,
                spec=0, spec_draft="lens", spec_no_adapt=False, spec_min_accept=0.30)

    class Sink:
        def __init__(self):
            self.s = ""

        def write(self, x):
            self.s += x

        def flush(self):
            pass

    def run(label, **kw):
        ns = argparse.Namespace(**dict(base, **kw))
        sink = Sink()
        rep, code = run_chat(ns, out=sink, say=quiet)
        if "error" in rep:
            check(label, False, "\n" + rep["error"] + "".join("\n--- %s\n%s" % kv for kv in rep.get("worker_logs", {}).items()))
            return None, sink
        return rep, sink

    def judge(label, rep, sink, names=("manual",), kill=False):
        if rep is None:
            return
        c = rep["chain"]
        ok = c["n_tokens"] > 0 and all(rep["reference"].get(n, {}).get("identical") for n in names)
        extra = "%d tokens, %s tok/s" % (c["n_tokens"], "%.0f" % c["tokens_per_s"] if c["tokens_per_s"] else "n/a")
        if kill:
            ok = ok and "kill" in c and sum(w["killed"] for w in rep["workers"]) == 1
            extra += ", pause after kill %s ms" % ("%.0f" % c["kill"]["pause_ms"] if c.get("kill", {}).get("pause_ms") else "n/a")
        check(label, ok, extra)
        check("  streamed text == decode(ids)", sink.s.rstrip("\n") == rep["_text"] == tok_for(rep).decode(rep["_ids"]))

    def tok_for(rep):
        return tok

    print("-- stand-in engine (numpy), real worker processes over TCP")
    rep, sink = run("standin")
    judge("stand-in chain: 3 slices + 3 standbys == single process (greedy)", rep, sink)
    if rep:
        check("  every worker reported: ready time and peak memory", all(w["ready_s"] is not None and w["peak_rss_bytes"] > 0 for w in rep["workers"]),
              "peak RSS %s" % gb(max(w["peak_rss_bytes"] for w in rep["workers"])))
    rep, sink = run("standin kill", kill_after=8)
    judge("stand-in chain with kill -9 after 8 tokens == single process", rep, sink, kill=True)
    rep, sink = run("standin sampling", temperature=0.8, top_p=0.9, seed=11, kill_after=8)
    judge("sampling (T=0.8, top-p 0.9, seed 11) in the coordinator, with a kill == single process", rep, sink, kill=True)
    # pipelined speculation: the guesses of the stand-in drafts are mostly wrong, the tokens must not be
    for draft, extra in (("lens", {}), ("mtp", dict(temperature=0.8, top_p=0.9, seed=11)), ("ngram", {})):
        rep_s, sink_s = run("standin speculation " + draft, spec=2, spec_draft=draft, spec_no_adapt=True,
                            kill_after=8, **extra)
        judge("speculation (depth 2, draft %s%s) with a kill == single process" % (
            draft, ", sampling" if extra else ""), rep_s, sink_s, kill=True)
        if rep_s:
            sp = rep_s["chain"].get("speculation") or {}
            st = rep_s["chain"]["coordinator_stats"]
            check("  guesses were made and checked, wrong ones rolled back",
                  sp.get("guesses", 0) > 0 and (draft == "ngram" or st.get("spec_hints", 0) > 0),
                  "%d guesses, %d right, %d wrong, %d hints from workers" % (
                      sp.get("guesses", 0), sp.get("hits", 0), sp.get("misses", 0), st.get("spec_hints", 0)))
    rep_s, sink_s = run("standin speculation compare", spec=1, spec_draft="lens+ngram", standbys="none")
    judge("speculation (depth 1, lens+ngram, no standbys) == single process", rep_s, sink_s)
    if rep_s:
        sp = rep_s["chain"].get("speculation") or {}
        check("  and identical to the same chain without speculation (second run on the same workers)",
              sp.get("identical_to_no_speculation") is True and sp.get("median_gap_ms_without") is not None,
              "%.2f ms/token with, %.2f without (stand-in: no real model time)" % (
                  rep_s["chain"]["median_gap_ms"], sp.get("median_gap_ms_without") or 0))
    rep2, _ = run("standin sampling seed", temperature=0.8, top_p=0.9, seed=12)
    if rep and rep2:
        check("  a different seed gives a different answer", rep["_ids"] != rep2["_ids"])
    # privacy
    ns = argparse.Namespace(**dict(base, prompt="PRIVATE-MARKER-12345 tell me", max_tokens=5))
    code = None
    old = sys.stderr, sys.stdout
    try:
        sys.stderr = sys.stdout = open(os.devnull, "w")
        code = cmd_chat_ns(ns)
    finally:
        sys.stderr.close()
        sys.stderr, sys.stdout = old
    blob = "".join(open(f).read() for f in glob.glob(os.path.join(tmp_results, "*.json")))
    check("result file written, holds no prompt text and no token ids", code == 0 and blob and "PRIVATE-MARKER" not in blob
          and '"prompt_ids"' not in blob and '"_ids"' not in blob and '"answer' not in blob)

    # ---- the MLX code paths against the numpy stand-in for mlx
    print("-- MLX code paths against engines/fake_mlx (numpy stand-in for mlx / mlx_lm, NOT MLX)")
    have_real_mlx = False
    try:
        import mlx.core as _mx  # noqa: F401
        have_real_mlx = not getattr(_mx, "FAKE", False)
    except Exception:
        pass
    if have_real_mlx:
        print("   (real mlx is importable here; the fake is still used for this part, in subprocesses)")
    saved_path, saved_env = list(sys.path), dict(os.environ)
    fake_root = tempfile.mkdtemp(prefix="swarm-fake-models-")
    try:
        sys.path.insert(0, FAKE_MLX)
        from fake_model import make_fake_model
        sys.path.remove(FAKE_MLX)
        os.environ["PYTHONPATH"] = FAKE_MLX + os.pathsep + os.environ.get("PYTHONPATH", "")
        for family, layout in (("plain", None), ("hybrid", None), ("hybrid", "main")):
            if layout:
                os.environ["FAKE_MLX_LAYOUT"] = layout
            else:
                os.environ.pop("FAKE_MLX_LAYOUT", None)
            mdir = make_fake_model(os.path.join(fake_root, family), family, tokenizer_from=tdir)
            ftok = T.load_tokenizer(mdir)
            tag = "fake-mlx %s model%s" % (family, " (mlx-lm main layout)" if layout else " (mlx-lm 0.32.2 layout)")

            def tok_for(rep, ftok=ftok):          # noqa: F811
                return ftok
            kw = dict(engine="mlx", engine_module="engines.mlx_engine", model=mdir, tokenizer=None, max_tokens=24)
            rep, sink = run(tag, kill_after=6, **kw)
            judge("%s: 3 worker processes + kill == one process (manual and stock loops)" % tag, rep, sink, names=("manual", "stock"), kill=True)
            if rep:
                check("  engine stats came back from every worker (load time, weights)",
                      all(w["engine_load_s"] is not None and (w["weights_bytes"] or 0) > 0 for w in rep["workers"]),
                      "dtype on the wire %s" % rep["workers"][0]["hidden_dtype"])
            if family == "hybrid":
                # drafts of the MLX engine (early exit; multi-token head from a sidecar file)
                mdir2 = make_fake_model(os.path.join(fake_root, family + "-mtp"), family, tokenizer_from=tdir, mtp=True)
                for draft in ("lens", "mtp"):
                    rep_s, sink_s = run("%s speculation %s" % (tag, draft), spec=2, spec_draft=draft,
                                        spec_no_adapt=True, kill_after=6, **dict(kw, model=mdir2))
                    judge("%s: speculation with the engine's %s draft + kill == one process" % (tag, draft),
                          rep_s, sink_s, names=("manual", "stock"), kill=True)
                    if rep_s:
                        st = rep_s["chain"]["coordinator_stats"]
                        check("  the engine's %s draft produced hints" % draft, st.get("spec_hints", 0) > 5,
                              "%d hints, %d guesses checked" % (st.get("spec_hints", 0), st.get("spec_hits", 0) + st.get("spec_misses", 0)))
            if not layout:
                rep, sink = run(tag + " sampling", temperature=0.7, top_p=0.95, seed=5, **kw)
                judge("%s: sampling in the coordinator == one process" % tag, rep, sink)
                p = subprocess.run([sys.executable, os.path.abspath(__file__), "--diagnose", "--model", mdir],
                                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True)
                files = sorted(glob.glob(os.path.join(tmp_results, "chat-diagnose-*.json")))
                drep = json.load(open(files[-1])) if files else {}
                failed = (drep.get("summary") or {}).get("failed")
                if failed is not None and not tdir:      # no tokenizer files in the fake model
                    failed = [f for f in failed if "tokenizer" not in f]
                check("%s: --diagnose runs every step and writes its report" % tag,
                      failed == [] and len(drep.get("steps", [])) >= 15,
                      "%d steps" % len(drep.get("steps", [])) if failed == [] else "failed: %s\n%s" % (failed, p.stdout[-3000:] + p.stderr[-2000:]))
                for f in files:
                    os.remove(f)
                time.sleep(1.05)            # diagnose file names have 1 s resolution
    finally:
        sys.path[:] = saved_path
        os.environ.clear()
        os.environ.update(saved_env)
        shutil.rmtree(fake_root, ignore_errors=True)
        shutil.rmtree(tmp_results, ignore_errors=True)
    n_fail = results.count(False)
    print("\n%s  (%d checks%s)" % ("SELFTEST PASSED" if not n_fail else "SELFTEST FAILED: %d" % n_fail, len(results),
                                   "" if tdir else "; no real tokenizer was available, byte stand-in used"))
    print("This proves the text path, the worker plumbing and the engine bookkeeping. It does NOT prove anything "
          "about real MLX: run `--diagnose` on the Mac for that.")
    return 1 if n_fail else 0


def cmd_chat_ns(ns):
    return cmd_chat(ns)


# =========================================================================== main
def my_addresses():
    """Addresses other machines on the local network can use to reach this one."""
    import socket
    found = []
    for probe in ("192.0.2.1", "169.254.1.1"):       # no packet is sent: this only asks the routing table
        try:
            sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sk.connect((probe, 9))
            ip = sk.getsockname()[0]
            sk.close()
            if ip not in found and not ip.startswith("127."):
                found.append(ip)
        except OSError:
            pass
    return found


def cmd_serve_slice(a):
    """Run one slice here for a chat that is started on another Mac."""
    engine = a.engine
    model = a.model if engine == "standin" else T.resolve_model_dir(a.model, allow_download=a.download)
    slices = make_cuts(model_layers(model, engine), a.slices, a.cuts)
    if not 0 <= a.serve_slice < len(slices):
        raise SystemExit("slice %d does not exist: with --slices %d the slices are 0..%d"
                         % (a.serve_slice, len(slices), len(slices) - 1))
    layers = slices[a.serve_slice]
    cmd = [os.environ.get("PYTHON") or sys.executable, "-m", "swarmchain", "worker", "--host", "0.0.0.0",
           "--port", str(a.port), "--layers", "%d:%d" % layers]
    if a.standby:
        cmd.append("--standby")
    if engine != "standin":
        cmd += ["--engine", engine, "--engine-module", a.engine_module]
    if model:
        cmd += ["--model", str(model)]
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONDONTWRITEBYTECODE="1")
    role = "standby for slice" if a.standby else "slice"
    flag = "--remote-standby" if a.standby else "--remote"
    print("Serving %s %d of %d (layers %d:%d) on port %d." % (role, a.serve_slice, len(slices), layers[0], layers[1], a.port))
    print("Loading the weights for these layers; READY appears below when done.  Ctrl-C to stop.")
    print("")
    print("On the other Mac, run the chat with the SAME --slices%s and add:" % (" and --target" if a.target else ""))
    for ip in my_addresses() or ["<this Mac's address>"]:
        print("    %s %d=%s:%d" % (flag, a.serve_slice, ip, a.port))
    print("")
    print("This test link is NOT encrypted or authenticated: use it only on a network you trust.")
    print("macOS may ask to allow incoming connections: choose Allow.", flush=True)
    os.chdir(HERE)
    os.execve(cmd[0], cmd, env)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--_reference"]:
        with open(argv[1]) as f:
            job = json.load(f)
        res = mlx_reference(job["model"], job["prompt_ids"], job["max_tokens"], job["stop_ids"], job["mode"], tuple(job["sample"]))
        with open(argv[2], "w") as f:
            json.dump(res, f)
        return 0
    if argv[:1] == ["--_thread-probe"]:
        return cmd_thread_probe(argv[1], argv[2])

    ap = argparse.ArgumentParser(prog="chat.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt_words", nargs="*", help="the prompt (or use --prompt)")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--system", default=None, help="system message")
    ap.add_argument("--model", default=None, help="model folder or org/name (default: $SMOKE_MODEL; with --target: $TARGET_MODEL)")
    ap.add_argument("--target", action="store_true", help="use $TARGET_MODEL instead of $SMOKE_MODEL")
    ap.add_argument("--think", action="store_true", help="leave the model's thinking on (Qwen3.x templates); default off")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--slices", type=int, default=3, help="number of layer slices (worker processes)")
    ap.add_argument("--cuts", default=None, help="explicit layer boundaries, e.g. 8,16 (instead of --slices)")
    ap.add_argument("--standbys", default="auto", help="all | none | auto | comma list of slice indexes that get a standby")
    ap.add_argument("--remote", action="append", default=[], metavar="SLICE=HOST:PORT",
                    help="this slice's worker is already running on another Mac (./swarm serve-slice there); repeatable")
    ap.add_argument("--remote-standby", action="append", default=[], metavar="SLICE=HOST:PORT",
                    help="a standby for this slice is running on another Mac (./swarm serve-slice --standby there); repeatable")
    ap.add_argument("--serve-slice", type=int, default=None, metavar="INDEX",
                    help="do not chat: serve slice INDEX of --slices for a chat started on another Mac")
    ap.add_argument("--port", type=int, default=7001, help="--serve-slice: port to listen on")
    ap.add_argument("--standby", action="store_true", help="--serve-slice: serve as a standby for that slice")
    ap.add_argument("--kill-after", type=int, default=0, metavar="K", help="kill -9 a primary worker after K generated tokens")
    ap.add_argument("--kill-slice", type=int, default=None, help="which slice's primary to kill (default: the middle one)")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed, carried by the coordinator")
    ap.add_argument("--reference", choices=["both", "manual", "stock", "none"], default="both",
                    help="single-process run(s) to compare with (default both)")
    ap.add_argument("--save-text", action="store_true", help="also write the prompt, the answer and token ids to the result file")
    ap.add_argument("--engine", default="mlx", help="mlx (default) or standin")
    ap.add_argument("--engine-module", default="engines.mlx_engine")
    ap.add_argument("--tokenizer", default=None, help="tokenizer folder for --engine standin / --selftest")
    ap.add_argument("--spec", type=int, default=0, metavar="DEPTH",
                    help="pipelined speculation: guess this many tokens ahead (0 = off; see SPECULATION.md)")
    ap.add_argument("--spec-draft", default="lens", choices=["lens", "mtp", "ngram", "lens+ngram"],
                    help="--spec: where guesses come from: lens = the first slice's early exit, mtp = the last "
                         "slice's multi-token head, ngram = repeat table in the coordinator")
    ap.add_argument("--spec-no-adapt", action="store_true", help="--spec: never switch speculation off")
    ap.add_argument("--no-spec-compare", action="store_true",
                    help="--spec: skip the second run without speculation (same workers) that checks the tokens are identical")
    ap.add_argument("--spec-min-accept", type=float, default=0.30,
                    help="--spec: switch off below this acceptance rate (default 0.30)")
    ap.add_argument("--no-hedge", action="store_true")
    ap.add_argument("--hedge-ms", type=float, default=250.0)
    ap.add_argument("--hang-s", type=float, default=300.0)
    ap.add_argument("--load-timeout", type=float, default=1800.0, help="seconds to wait for workers to load their slices")
    ap.add_argument("--reference-timeout", type=float, default=3600.0)
    ap.add_argument("--force", action="store_true", help="start even if the weights look too big for this machine")
    ap.add_argument("--download", action="store_true", help="allow huggingface_hub to download a model that is not local")
    ap.add_argument("--verbose", action="store_true", help="print the coordinator's event log")
    ap.add_argument("--fake-mlx", action="store_true", help="TEST ONLY: use the numpy stand-in for mlx (engines/fake_mlx)")
    ap.add_argument("--selftest", action="store_true", help="no MLX, no model: check the text path and the plumbing")
    ap.add_argument("--diagnose", action="store_true", help="step-by-step first-run report into ~/swarm-results")
    ap.add_argument("--quick", action="store_true", help="--diagnose: skip the cross-thread probe")
    a = ap.parse_args(argv)
    if a.selftest:
        return cmd_selftest(a)
    if a.model is None:
        a.model = os.environ.get("TARGET_MODEL" if a.target else "SMOKE_MODEL") or None
    if a.engine == "standin" and a.model is None:
        a.model = "standin:layers=12,d=32,heads=4,vocab=512,mlp=64,seed=0"
    if a.model is None:
        ap.error("no model: pass --model, or set SMOKE_MODEL / TARGET_MODEL (./swarm does)")
    if a.diagnose:
        return cmd_diagnose(a)
    if a.serve_slice is not None:
        return cmd_serve_slice(a)
    a.prompt = a.prompt or " ".join(a.prompt_words) or DEFAULT_PROMPT
    return cmd_chat(a)


if __name__ == "__main__":
    sys.exit(main())
