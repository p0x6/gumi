#!/usr/bin/env python3
"""Move layers between two slices WHILE they generate, on a real Mac.  Run: ./gumi reslice-test

Both slices live in this one process (one copy of the model, plus the moved layers for a moment).
Two runs without moves come first, then one in which the cut moves by 1, 2 and 5 layers and back.

WHAT TOLERANCE APPLIES: none beyond what the Mac shows on its own.  A move changes where a layer
runs, not what it computes: state and hidden rows are handed over with exactly their bits, the
same kernels then see the same inputs in the same call shapes.  So tokens must be identical, and
the logits may differ from the unmoved run by no more than two unmoved runs differ from each
other, which is expected to be 0.  This holds for ONE Mac.  Between two Macs with different chips
or macOS versions the same layer can round differently, moved or not; then only the hand-over
is exact, and tokens can differ from a run in which the layer stayed where it was.
A rollback that has to replay several positions in one call has its own rounding (see
Engine.rollback); the rollback here restores a snapshot, so it must be exact as well.

This script was written without access to MLX and has so far only run on a numpy fake of it.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def tag_at(pos):
    """The state_tag of this test's one conversation; its tokens do not matter here, their number does."""
    return sys.modules["mlx_engine"]._reslice.state_tag("selftest", 1, [0] * pos)


RESULTS = []


def report(ok, name, detail=""):
    RESULTS.append((bool(ok), name))
    print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" -- {detail}" if detail else ""), flush=True)


def ms(s):
    return f"{s * 1e3:.1f} ms"


def mb(n):
    return f"{n / 1e6:,.1f} MB"


class Pair:
    def __init__(self, Engine, model, cut):
        self.a, self.b = Engine(model, 0, cut), Engine(model, cut, None)
        self.n = self.b.n_layers
        self.start()

    @property
    def cut(self):
        return self.a.layer_end

    def start(self):
        self.sa, self.sb, self.pos = self.a.new_session(), self.b.new_session(), 0
        self.sa.conversation = self.sb.conversation = "selftest"

    def step(self, toks):
        h = self.b.forward(self.sb, self.a.forward(self.sa, self.a.embed(toks), self.pos), self.pos)
        self.pos += len(toks)
        return self.b.unembed(h[-1:])[0]

    def rollback(self, pos):
        self.a.rollback(self.sa, pos), self.b.rollback(self.sb, pos)
        self.pos = pos

    def sides(self, k):
        """(receiver, its session, its new range, giver, its session, its new range, lo, hi)"""
        old, new = self.cut, self.cut + k
        A, B = (self.a, self.sa, (0, new)), (self.b, self.sb, (new, self.n))
        return (A + B if k > 0 else B + A) + (min(old, new), max(old, new))

    def switch(self, k, plan):
        """Export, stage, commit: the pause a conversation sees (without the network)."""
        rcv, rs, _, giv, gs, grange, lo, hi = self.sides(k)
        live = giv.export_layers(gs, lo, hi, self.pos, tag_at(self.pos), rollback_to=self.pos)     # for the check below
        t0 = time.perf_counter()
        gplan = giv.prepare_reslice(*grange)
        blob = giv.export_layers(gs, lo, hi, self.pos, tag_at(self.pos))
        t1 = time.perf_counter()
        rcv.stage_session(plan, rs, blob, tag_at(self.pos))
        giv.stage_session(gplan, gs, (), tag_at(self.pos))
        t2 = time.perf_counter()
        rep = rcv.commit_reslice(plan, 1)
        giv.commit_reslice(gplan, 1)
        t3 = time.perf_counter()
        again = rcv.export_layers(rs, lo, hi, self.pos, tag_at(self.pos), rollback_to=self.pos)
        return dict(rep, state_bytes=len(blob), live_bytes=len(live), export_s=t1 - t0, stage_s=t2 - t1, commit_s=t3 - t2,
                    pause_s=t3 - t0, roundtrip=again == live)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="Explain in a few paragraphs how a tide works.")
    ap.add_argument("--prompt-ids", help="comma-separated token ids instead of --prompt")
    ap.add_argument("--moves", default="1,-2,5,-5,2", help="layers the cut moves by, in turn")
    ap.add_argument("--every", type=int, default=30, help="tokens from the start of one move to the next")
    ap.add_argument("--cut", type=int, help="first cut (default: the middle)")
    ap.add_argument("--cold", action="store_true",
                    help="wait before each move so that you can run `sudo purge`: without it macOS may "
                         "still have the weight files in memory and loading looks faster than from disk")
    args = ap.parse_args()
    import mlx.core as mx
    from mlx_engine import Engine

    fake = bool(getattr(mx, "FAKE", False))
    if fake:
        print("NOTE: this is the numpy FAKE of MLX. Times and memory mean nothing.")
    if args.prompt_ids:
        ids = [int(x) for x in args.prompt_ids.split(",")]
    else:
        from mlx_lm.utils import load_tokenizer
        tok = load_tokenizer(Path(args.model))
        ids = tok.apply_chat_template([{"role": "user", "content": args.prompt}], add_generation_prompt=True,
                                      tokenize=True) if getattr(tok, "chat_template", None) else tok.encode(args.prompt)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        ids = [int(i) for i in ids]
    moves = [int(x) for x in args.moves.split(",")]
    total = args.every * (len(moves) + 1)

    def reset_peak():
        fn = getattr(mx, "reset_peak_memory", None) or getattr(getattr(mx, "metal", None), "reset_peak_memory", None)
        if fn:
            fn()

    t0 = time.perf_counter()
    n = json.load(open(Path(args.model) / "config.json"))
    n = int(n.get("text_config", n)["num_hidden_layers"])
    p = Pair(Engine, args.model, args.cut or n // 2)
    at = p.cut
    for k in moves:
        at += k
        if not 0 < at < p.n:
            ap.error(f"the moves take the cut to {at}, outside 1..{p.n - 1}")
    base_mem = p.a.memory()["active"]
    print(f"      {p.n} layers, cut at {p.cut}, prompt {len(ids)} tokens, {total} tokens generated; "
          f"full load of both slices {time.perf_counter() - t0:.1f} s, memory {mb(base_mem)}")

    def plain():
        p.start()
        lg, toks, times = p.step(ids), [], []
        logits = [lg]
        for _ in range(total):
            toks.append(int(np.argmax(logits[-1])))
            t = time.perf_counter()
            logits.append(p.step(toks[-1:]))
            times.append(time.perf_counter() - t)
        return toks, logits, times

    def worst(x, y):
        return max(float(np.max(np.abs(a.astype(np.float64) - b))) for a, b in zip(x, y))

    ref, ref_lg, times = plain()
    ref2, ref2_lg, _ = plain()
    own = worst(ref_lg, ref2_lg)
    normal = float(np.median(times))
    report(ref == ref2, "two runs without moves give the same tokens", f"largest logit difference {own:.3g}, step {ms(normal)}")

    # ---- the run with moves
    p.start()
    logits, toks, rows = [p.step(ids)], [], []

    def one():
        toks.append(int(np.argmax(logits[-1])))
        t = time.perf_counter()
        logits.append(p.step(toks[-1:]))
        return time.perf_counter() - t
    for i, k in enumerate(moves):
        while len(toks) < args.every * (i + 1) - args.every // 2:
            one()
        if args.cold:
            input(f"      about to load {abs(k)} layer(s): run `sudo purge` in another window, then press Enter ")
        reset_peak()
        rcv, _, rng = p.sides(k)[:3]
        box, err = [], []

        def load():
            try:
                box.append(rcv.prepare_reslice(*rng))
            except Exception as e:
                err.append(e)
        th = threading.Thread(target=load)
        th.start()
        during = []
        while th.is_alive() and len(toks) < args.every * (i + 1):
            during.append(one())
        th.join()
        if err:
            report(False, f"move by {k}", repr(err[0]))
            break
        r = p.switch(k, box[0])
        first = one()
        secs = [v for q, v in r["load_seconds"].items()]
        rows.append(dict(k=k, cut=p.cut, order=r["order"], bytes_loaded=r["bytes_loaded"], open_s=r["open_seconds"],
                         load_s=secs, prepare_s=r["prepare_seconds"], state_bytes=r["state_bytes"], live_bytes=r["live_bytes"], pos=p.pos - 1,
                         export_s=r["export_s"], stage_s=r["stage_s"], commit_s=r["commit_s"], pause_s=r["pause_s"],
                         first_step_s=first, steps_during=len(during), slowest_during_s=max(during, default=0.0),
                         peak=p.a.memory()["peak"], roundtrip=r["roundtrip"]))
        m = abs(k)
        print(f"      cut {p.cut - k} -> {p.cut} ({m} layer{'s' * (m > 1)}, {r['order']}): prepare {r['prepare_seconds']:.2f} s "
              f"(open {r['open_seconds']:.2f} s; load per layer {', '.join('%.3f' % s for s in secs)} s; "
              f"{mb(r['bytes_loaded'] / m)} each)")
        print(f"          state at {p.pos - 1} positions {mb(r['state_bytes'])} with rollback snapshots, "
              f"{mb(r['live_bytes'])} without ({mb(r['live_bytes'] / m)} per layer); "
              f"pause {ms(r['pause_s'])} = export {ms(r['export_s'])} + check and place {ms(r['stage_s'])} + "
              f"switch and free {ms(r['commit_s'])}; first step after it {ms(first)}")
        print(f"          {len(during)} steps ran while loading, slowest {ms(max(during, default=0.0))} (normal {ms(normal)}); "
              f"peak memory {mb(rows[-1]['peak'])}")
        report(r["roundtrip"], f"move by {k}: the receiver's state has exactly the giver's bits")
    while len(toks) < total:
        one()
    moved = worst(ref_lg, logits)
    first_bad = next((j for j, (x, y) in enumerate(zip(ref, toks)) if x != y), None)
    report(first_bad is None, f"tokens identical to the unmoved run across {len(rows)} moves",
           "" if first_bad is None else f"first difference at token {first_bad}")
    report(moved <= own, "logits differ no more than two unmoved runs do", f"{moved:.3g} against {own:.3g}")

    # ---- undo work done before the last move
    if len(rows) == len(moves):
        k = -moves[-1]
        rcv, _, rng = p.sides(k)[:3]
        p.switch(k, rcv.prepare_reslice(*rng))
        p.rollback(p.pos - 2)
        again = []
        lg = logits[-3]
        for _ in range(2):
            again.append(int(np.argmax(lg)))
            lg = p.step(again[-1:])
        d = float(np.max(np.abs(lg.astype(np.float64) - logits[-1])))
        report(again == toks[-2:] and d <= own, "roll back 2 tokens to before a move, regenerate: same", f"logit difference {d:.3g}")

    bad = sum(not ok for ok, _ in RESULTS)
    if not fake:
        out = Path.home() / "gumi-results"
        out.mkdir(exist_ok=True)
        f = out / time.strftime("reslice-%Y%m%d-%H%M%S.json")
        f.write_text(json.dumps(dict(layers=p.n, step_s=normal, own_diff=own, moved_diff=moved, base_memory=base_mem,
                                     cold=args.cold, moves=rows, failed=[nm for ok, nm in RESULTS if not ok]), indent=1))
        print(f"      numbers saved in {f}")
    print(f"{len(RESULTS) - bad} passed, {bad} failed" + (" (on the numpy fake: nothing about real MLX)" if fake else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
