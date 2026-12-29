"""CLI.

  python3 -m swarmchain worker --port 7001 --layers 0:4
  python3 -m swarmchain worker --port 7004 --layers 0:4 --standby
  python3 -m swarmchain worker --port 7009                      # floating spare: no layers until told
  python3 -m swarmchain supervised [--trace docked] -- --port 7001 --layers 0:4    # worker under the owner guard
  python3 -m swarmchain run --chain h1:7001,h2:7002,h3:7003 --standby h1:7004 --spare h3:7009 \
        --shadow --hedge --prompt "hello" --max-tokens 100
"""
import argparse
import sys
import time


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["supervised"]:          # one worker under the owner guard (own option parser)
        from .supervised import main as smain
        return smain(argv[1:])
    ap = argparse.ArgumentParser(prog="swarmchain")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def engine_args(p):
        p.add_argument("--engine", default="standin", help="standin | mlx (any name other than standin needs --engine-module)")
        p.add_argument("--engine-module", default=None, help="module[:Class] providing the Engine class")
        p.add_argument("--model", default=None, help="model path / spec handed to Engine(model_path, a, b)")

    def secure_args(p):
        p.add_argument("--secure", action="store_true",
                       help="mutual TLS: only devices enrolled in the swarmnet network may connect")
        p.add_argument("--net-home", default=None, help="swarmnet home folder (default ~/.swarmnet); implies --secure")
        p.add_argument("--network", default=None, help="swarmnet network name (default: the only one in the home)")
        p.add_argument("--crl-sync-s", type=float, default=60,
                       help="secure mode: every this many seconds fetch the revocation list and the role "
                            "list from the founder, and renew this device's certificate once half its "
                            "life is used (default 60; 0 = never)")

    w = sub.add_parser("worker", help="serve one slice of layers over TCP")
    w.add_argument("--port", type=int, required=True)
    w.add_argument("--host", default="0.0.0.0")
    w.add_argument("--layers", default=None, help="A:B (half-open).  Omit for a floating spare.")
    w.add_argument("--standby", action="store_true", help="label only: reported in hello")
    w.add_argument("--load-delay-ms", type=float, default=0, help="artificial weight-load time for a spare")
    w.add_argument("--grace-ms", type=float, default=3000, help="after SIGTERM, wait this long to be released")
    w.add_argument("--hop-delay-ms", type=float, default=0)
    w.add_argument("--hop-jitter-ms", type=float, default=0)
    w.add_argument("--stall-prob", type=float, default=0)
    w.add_argument("--stall-ms", type=float, default=0)
    w.add_argument("--net-seed", type=int, default=0)
    w.add_argument("--in-delay-ms", type=float, default=0,
                   help="artificial delay on what the coordinator sends this worker")
    w.add_argument("--coordinator-id", default=None,
                   help="secure mode: comma-separated device ids allowed to act as coordinator, on top of the "
                        "rule that a coordinator must hold the coordinator role in the founder's signed "
                        "role list (default: every device with that role)")
    w.add_argument("--ctl-stdin", action="store_true",
                   help="owner guard: take supervisor commands as JSON lines on stdin (see supervised.py); "
                        "the worker exits when stdin closes")
    w.add_argument("--start-unloaded", action="store_true", help="owner guard: do not load weights until told")
    w.add_argument("--slice-bytes", type=int, default=None,
                   help="owner guard: footprint to report for the loaded slice (default: measured)")
    secure_args(w)
    engine_args(w)

    def chain_args(r, need_chain):
        r.add_argument("--chain", required=need_chain, default="", help="host:port,host:port,... one worker per slice")
        r.add_argument("--standby", action="append", default=[], help="host:port[,host:port] (repeatable)")
        r.add_argument("--spare", action="append", default=[], help="host:port of a floating spare (repeatable)")
        r.add_argument("--shadow", action="store_true")
        r.add_argument("--hedge", action="store_true")
        r.add_argument("--no-goodbye", action="store_true")
        r.add_argument("--log", choices=["coord", "neighbour"], default="coord")
        r.add_argument("--hedge-ms", type=float, default=30)
        r.add_argument("--detect-ms", type=float, default=1000)
        r.add_argument("--ensure-ms", type=float, default=250)
        r.add_argument("--hello-s", type=float, default=5)
        r.add_argument("--rejoin-s", type=float, default=1)
        r.add_argument("--hang-s", type=float, default=20, help="give up when nothing has progressed for this long")
        r.add_argument("--output-rule", action="store_true",
                       help="release a token only after the standbys acknowledged receipt of its inputs")
        r.add_argument("--max-lag", type=int, default=0, help="backpressure when a standby is this many tokens behind (0 = off)")
        r.add_argument("--quiet", action="store_true")
        r.add_argument("--direct", action="store_true",
                       help="workers pass hidden states straight to the next slice (default: relayed through the coordinator)")
        r.add_argument("--holder", action="append", default=[],
                       help="host:port[,host:port] of checkpoint holders (any worker process; no weights needed)")
        r.add_argument("--checkpoint", type=int, default=0,
                       help="low-redundancy mode: primaries send a holder their inputs and, every N positions, "
                            "their state; a replacement restores from it (needs --holder; relayed path, --log coord)")
        r.add_argument("--suspect-ms", type=float, default=0,
                       help="start preparing a replacement when a step is overdue by this much (0 = wait for --detect-ms)")
        r.add_argument("--preload", action="store_true",
                       help="an idle floating spare pre-loads the weights of the slice ranked riskiest")
        r.add_argument("--trust-first-contact", action="store_true",
                       help="secure mode: accept worker addresses without a device id (dev-id@host:port) and "
                            "trust whichever enrolled device answers there first (default: refuse)")
        r.add_argument("--spot-check", type=int, default=0,
                       help="every N tokens compare a standby's output with the primary's for the same input (0 = off)")
        secure_args(r)
        engine_args(r)

    r = sub.add_parser("run", help="coordinator: build the chain and generate")
    chain_args(r, True)
    r.add_argument("--prompt", default="hello swarm")
    r.add_argument("--prompt-ids", default=None, help="comma-separated token ids instead of --prompt")
    r.add_argument("--max-tokens", type=int, default=50)
    r.add_argument("--check", action="store_true", help="also run the single-process reference and compare (stand-in engine)")

    c = sub.add_parser("coord", help="coordinator as a server that a backup coordinator can replace mid-answer "
                                     "(see swarmchain/ha.py)")
    c.add_argument("--port", type=int, required=True, help="clients connect here; on a backup, the primary too")
    c.add_argument("--host", default="127.0.0.1")
    c.add_argument("--backup-role", action="store_true", help="be the backup: wait, take over when the primary is lost")
    c.add_argument("--backup", default=None,
                   help="primary: [device-id@]host:port of the backup coordinator (it must hold the backup role)")
    c.add_argument("--primary-id", default=None,
                   help="backup, secure mode: device id of the primary coordinator; replication and heartbeats "
                        "from any other device are refused (default: the first device with the coordinator "
                        "role that replicates)")
    c.add_argument("--takeover-ms", type=float, default=1000,
                   help="backup: take over after this much silence (a closed connection counts at once)")
    c.add_argument("--repl-timeout-ms", type=float, default=3000, help="primary: how long to wait for the backup")
    c.add_argument("--on-backup-silence", choices=["stop", "continue"], default="stop",
                   help="primary: a silent backup may have taken over, so the safe choice is to stop")
    chain_args(c, False)

    m = sub.add_parser("mknet", help="make a throw-away swarmnet network on this machine (demo / tests): "
                                     "a founder and one enrolled device per name, each in DIR/<name>")
    m.add_argument("dir")
    m.add_argument("--names", required=True, help="comma-separated device names (a-z, 0-9, -)")
    m.add_argument("--network", default="swarmdemo")
    m.add_argument("--coordinators", default=None,
                   help="comma-separated names that get the coordinator, backup and client roles "
                        "(default: names starting with 'coord')")

    a = ap.parse_args(argv)
    if a.cmd == "mknet":
        from .secure import TestNet
        tn = TestNet(root=a.dir, name=a.network)
        try:
            coords = a.coordinators.split(",") if a.coordinators else None
            for name in a.names.split(","):
                roles = None if coords is None else (("coordinator", "backup", "client") if name in coords else ())
                home, dev = tn.new_device(name, home=name, roles=roles)
                print("%s %s %s" % (name, dev, home), flush=True)
        finally:
            tn.close()
        return 0
    if a.cmd == "worker":
        from .worker import main as wmain
        return wmain(a)

    from .coordinator import Coordinator, Cfg
    from .wire import parse_addr
    from .engine import load_engine_class, reference_generate
    split = lambda xs: [parse_addr(x) for item in xs for x in item.split(",") if x]
    tok = None
    if a.engine_module:
        import importlib
        mod = importlib.import_module(a.engine_module.partition(":")[0])
        if hasattr(mod, "Tokenizer"):
            tok = mod.Tokenizer(a.model)        # optional: encode(str)->list[int], decode(list[int])->str
    if a.cmd != "run":
        prompt = None
    elif a.prompt_ids:
        prompt = [int(x) for x in a.prompt_ids.split(",")]
    elif tok:
        prompt = list(tok.encode(a.prompt))
    else:
        prompt = None                           # stand-in "tokenizer": bytes modulo vocab, set below
    cfg = Cfg(shadow=a.shadow, hedge=a.hedge, goodbye=not a.no_goodbye, log=a.log, direct=a.direct,
              hedge_ms=a.hedge_ms, detect_ms=a.detect_ms, output_rule=a.output_rule, max_lag=a.max_lag,
              ensure_ms=a.ensure_ms, hello_s=a.hello_s, rejoin_s=a.rejoin_s, hang_s=a.hang_s,
              trust_first=a.trust_first_contact, spot_check=a.spot_check,
              checkpoint=a.checkpoint, suspect_ms=a.suspect_ms, preload=a.preload)
    sec = None
    if a.secure or a.net_home:
        from .secure import Sec
        sec = Sec(a.net_home, a.network)
        if a.crl_sync_s:
            sec.start_maintain(a.crl_sync_s)
    if a.cmd == "coord":
        from .ha import main as hamain
        return hamain(a, cfg, sec, split)
    t0 = time.time()
    say = (lambda s: None) if a.quiet else (lambda s: print("  [%8.3f] %s" % (time.time() - t0, s), file=sys.stderr))
    co = Coordinator(split([a.chain]), split(a.standby), split(a.spare), cfg, log=say, sec=sec,
                     holders=split(a.holder))
    if prompt is None:
        prompt = [b % co.vocab for b in a.prompt.encode()] or [0]
    co.start(prompt)
    last = [time.time()]

    def on_token(t, i, now):
        txt = tok.decode([t]) if tok else str(t)
        print("%4d  +%7.1f ms  %s" % (i, (now - last[0]) * 1e3, txt), flush=True)
        last[0] = now
    out = co.generate(a.max_tokens, on_token)
    dt = time.time() - t0
    print("%d tokens in %.2f s (%.1f tok/s incl. prompt); stats %s" % (len(out), dt, len(out) / dt, co.stats),
          file=sys.stderr)
    rc = 0
    if a.check:
        ref = reference_generate(prompt, a.max_tokens, a.model, load_engine_class(a.engine, a.engine_module))
        print("matches single-process reference:", ref == out, file=sys.stderr)
        rc = 0 if ref == out else 1
    co.close()
    time.sleep(0.05)
    return rc


if __name__ == "__main__":
    sys.exit(main())
