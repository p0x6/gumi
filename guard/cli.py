#!/usr/bin/env python3
"""Owner guard command line. Standard library only; no model needed.

    python3 guard/cli.py selftest            on a Mac: try every reading, run the guard for 20 s,
                                             save ~/gumi-results/guard-selftest-*.json
    python3 guard/cli.py selftest --sleep-test   also time the hold on a real sleep (you sleep the Mac)
    python3 guard/cli.py watch               live state and decisions until Ctrl-C;
                                             log in ~/gumi-results/guard-watch-<label>.jsonl
    python3 guard/cli.py watch --demo squeeze    replay a made-up trace (works anywhere)
    python3 guard/cli.py replay FILE         run the guard over a kit/signals_live.py log
    python3 guard/cli.py leads               warning lead time for each built-in departure trace
    python3 guard/cli.py gpu-watch           on a Mac: who uses the GPU, for a minute; saves numbers only
    python3 guard/cli.py gpu-watch --demo    what pacing costs, on a pretend GPU (works anywhere)
    python3 guard/cli.py thresholds          every default threshold

Owner's switches while it runs:  touch ~/.gumi/guard-pause   (remove to resume)
                                 kill -USR1 <pid>             (toggle pause)

Records hardware and power state only: never application names, window titles,
network names, host names, calendar, file names or anything typed.
"""
import argparse
import json
import os
import platform
import signal
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(_HERE))
    __package__ = "guard"

from guard import core, traces                                   # noqa: E402
from guard.config import GuardConfig, GiB                        # noqa: E402
from guard.core import Guard, STAGE_NAMES                        # noqa: E402
from guard.runner import GuardRunner, JsonLog, log_path, safe    # noqa: E402

VERSION = 1


def gb(n):
    return "  n/a" if n is None else "%5.1fG" % (n / GiB)


def b01(v):
    return "?" if v is None else ("1" if v else "0")


def clock_str(t):
    return time.strftime("%H:%M:%S", time.localtime(t)) if t > 1e8 else "%8.1f" % t


def status_line(g, s):
    st = g.status()
    idle = s.get("idle_s")
    return ("%s  stage %d %-9s %s  budget %s  risk %.2f %s | ac=%s batt=%s lid=%s dispoff=%s ext=%s lock=%s "
            "idle=%s net=%s mem=%s avail=%s%s" % (
                clock_str(s["t"]), g.stage, STAGE_NAMES[g.stage],
                "eligible" if st["eligible"] else "NOT eligible(" + ",".join(st["reasons"]) + ")",
                gb(st["budget"]), st["risk"] or 0.0, "safe" if st["safe_now"] else "at-risk",
                b01(s.get("ac")), "?" if s.get("batt_pct") is None else int(s["batt_pct"]), b01(s.get("lid_closed")),
                b01(s.get("display_asleep")), "?" if s.get("ext_displays") is None else s["ext_displays"],
                b01(s.get("locked")), "?" if idle is None else int(idle), b01(s.get("net_up")),
                "?" if s.get("mem") is None else s["mem"], gb(st["avail"]),
                "" if not st["causes"] else "  leaving:" + ",".join(
                    "%s(%.0fs,%.1f)" % (k, v["lead_s"], v["confidence"]) for k, v in st["causes"].items())))


def event_line(e):
    d = e.as_dict()
    t = d.pop("t")
    kind = d.pop("kind")
    if kind == "stage":
        txt = "stage -> %d %s %s" % (d["n"], STAGE_NAMES[d["n"]], ("(" + ",".join(d["why"]) + ")") if d["why"] else "")
    elif kind == "budget":
        txt = "budget %s" % gb(d["bytes"]).strip()
    elif kind == "leaving_soon":
        txt = "LEAVING SOON in ~%.0f s, confidence %.2f, cause %s" % (d["lead_s"], d["confidence"], d["cause"])
    elif kind == "ineligible":
        txt = "ineligible: " + ", ".join(d["reasons"])
    elif kind == "risk":
        txt = "risk %.2f (%s)%s" % (d["score"], ("low", "medium", "high")[d["level"]], "  safe now" if d["safe_now"] else "")
    elif kind == "wake":
        txt = "woke after a %.0f s hole" % d["gap_s"]
    else:
        txt = kind
    return "%s  >> %s" % (clock_str(t), txt)


def load_cfg(args):
    cfg = GuardConfig.load(args.config) if getattr(args, "config", None) else GuardConfig.load()
    return cfg


# ----------------------------------------------------------------- demo (any OS)

def run_demo(name, quiet=False):
    if name not in traces.DEMOS:
        sys.exit("Unknown demo. Choose one of: " + ", ".join(sorted(traces.DEMOS)))
    sc = traces.DEMOS[name]()
    r = traces.simulate(sc)
    print("Demo '%s': %s (made-up trace, pretend worker wanting %s on a %s Mac)" % (
        name, sc.note, gb(sc.want).strip(), gb(sc.total).strip()))
    by_t = {}
    for e in r.events:
        by_t.setdefault(e.t, []).append(e)
    last = None
    for k in r.ticks:
        evs = by_t.get(k["t"], [])
        if k["after_sleep"]:
            print("          ... asleep ...")
        for e in evs:
            print(event_line(e))
        key = (k["stage"], k["serving"], k["mem"])
        if key != last and not quiet:
            print("%8.1f  stage %d %-9s %s loaded %s budget %s pressure %s" % (
                k["t"], k["stage"], STAGE_NAMES[k["stage"]], "SERVING" if k["serving"] else "       ",
                gb(k["loaded"]), gb(k["budget"]), k["mem"]))
            last = key
    if sc.depart_t is not None:
        print("Departure at t=%.0f: warned %s s before, handed off %s s before." % (sc.depart_t, r.lead(), r.handoff_lead()))
    return r


def cmd_leads(_args):
    print("%-52s %10s %12s  %s" % ("trace", "warning", "handed off", "first confident cause"))
    for label, lead, hand, serving, cause in traces.lead_table():
        print("%-52s %8s s %10s s  %s%s" % (label, "none" if lead is None else "%.0f" % lead,
                                           "none" if hand is None else "%.0f" % hand, cause,
                                           "" if serving else "   (was not serving)"))


def cmd_thresholds(_args):
    for k, v in GuardConfig().as_dict().items():
        if isinstance(v, int) and not isinstance(v, bool) and v >= 1024 ** 2:
            v = "%d  (%.2f GiB)" % (v, v / GiB)
        print("%-32s %s" % (k, v))


def cmd_replay(args):
    with open(args.file) as f:
        lines = []
        for ln in f:
            try:
                lines.append(json.loads(ln))
            except ValueError:
                pass
    samples = traces.samples_from_kit_log(lines, total_bytes=int(args.total_gb * GiB) if args.total_gb else None)
    if not samples:
        sys.exit("No readings found in that file (expected a log written by kit/signals_live.py).")
    g = Guard(load_cfg(args))
    counts, last_t = {}, None
    departures, leads = 0, []
    recent = []
    for s in samples:
        if last_t is not None and s["t"] - last_t > g.cfg.wake_gap_s:
            departures += 1
            warn = [e for e in recent if e.kind == "leaving_soon" and e.data["confidence"] >= g.cfg.leave_stage1_conf
                    and last_t - e.t <= 900]
            leads.append((last_t, warn[0] if warn else None, g.stage))
            recent = []
        for e in g.step(s):
            counts[e.kind] = counts.get(e.kind, 0) + 1
            recent.append(e)
            if args.verbose:
                print(event_line(e))
        last_t = s["t"]
    print("%d readings over %.1f h; events: %s" % (len(samples), (samples[-1]["t"] - samples[0]["t"]) / 3600.0,
                                                  ", ".join("%s %d" % kv for kv in sorted(counts.items()))))
    print("%d holes (sleeps or missing data). For each: warning lead, and the guard's stage when the Mac went:" % departures)
    for t, lead, stage in leads:
        w = "none" if lead is None else "%.0f s before (%s, confidence %.1f)" % (
            t - lead.t, lead.data["cause"], lead.data["confidence"])
        print("  %s   warned %s   stage %d %s" % (clock_str(t), w, stage, STAGE_NAMES[stage]))
    if not args.total_gb:
        print("Note: that log has no memory counters; pass --total-gb N to let the fallback budget work.")


# ----------------------------------------------------------------- GPU use (Mac)

def gumi_pids():
    """Process ids of Gumi workers on this Mac (numbers only), so their GPU use is shown apart."""
    from signals_common import sh
    return {int(x) for x in sh(["pgrep", "-f", "guminode[.]worker"]).split() if x.isdigit()} | {os.getpid()}


def cmd_gpu_watch(args):
    from guard import gpu
    if args.demo:
        from guard import gpu_sim
        gpu_sim.print_table()
        return
    if platform.system() != "Darwin":
        print("gpu-watch reads macOS GPU counters and only runs on a Mac.")
        print("Here you can run:  ./gumi gpu-watch --demo   (what pacing costs, on a pretend GPU)")
        sys.exit(1)
    from signals_common import save_json, median
    reader, kind = gpu.make_reader(native=not args.no_native)
    print("Reading through: %s" % {"library": "direct library calls", "command": "the ioreg command"}.get(kind, kind))
    own = gumi_pids()
    s = gpu.GpuSampler(reader, lambda: own, period_s=args.every)
    print("Gumi workers running on this Mac: %d (their GPU use is shown as 'gumi')" % (len(own) - 1))
    print("Sources: clients = %s\n         device  = %s" % (gpu.SOURCES["clients"][0], gpu.SOURCES["device"][0]))
    print("%6s %10s %10s %10s %10s %10s %8s %8s" % ("s", "gumi %", "others %", "device %", "renderer %", "tiler %",
                                                    "programs", "read ms"))
    rows, t0, broken = [], time.monotonic(), 0
    pct = lambda v: "n/a" if v is None else "%.0f" % v                         # noqa: E731
    try:
        while time.monotonic() - t0 < args.seconds:
            t = time.monotonic()
            use, device, _ = s.sample()
            raw = s.raw
            row = dict(t=round(t - t0, 2), gumi_pct=None if use is None else round(100 * use.own, 1),
                       others_pct=None if use is None else round(100 * use.others, 1), device_pct=device,
                       renderer_pct=raw.renderer if raw else None, tiler_pct=raw.tiler if raw else None,
                       programs=len(raw.clients) if raw and raw.clients else 0, read_ms=round(1000 * s.cost_s, 2))
            broken += raw is None
            rows.append(row)
            print("%6.1f %10s %10s %10s %10s %10s %8d %8.1f" % (
                row["t"], pct(row["gumi_pct"]), pct(row["others_pct"]), pct(device), pct(row["renderer_pct"]),
                pct(row["tiler_pct"]), row["programs"], row["read_ms"]))
            if s.fails >= 3:
                print("Three readings in a row came back empty: stopping. Please report this output.")
                break
            time.sleep(max(0.0, max(args.every, s.next_t - t) - (time.monotonic() - t)))
    except KeyboardInterrupt:
        print()
    mid = {k: median([r[k] for r in rows if r[k] is not None])
           for k in ("gumi_pct", "others_pct", "device_pct", "read_ms")}
    print("Middle values: gumi %s%%, others %s%%, whole GPU %s%%, one reading %s ms" % tuple(
        pct(mid[k]) for k in ("gumi_pct", "others_pct", "device_pct", "read_ms")))
    found = {"clients": mid["others_pct"] is not None, "device": mid["device_pct"] is not None}
    for k, ok in found.items():
        print("  source %-8s %s" % (k, "found" if ok else "NOT FOUND"))
    if all(found.values()):
        gap = abs(mid["gumi_pct"] + mid["others_pct"] - mid["device_pct"])
        print("  the two differ by %.0f points: %s" % (gap, "they agree" if gap <= 20 else "they do NOT agree; see guard/GPU.md"))
    path = save_json({"version": VERSION, "macos_major": int((platform.mac_ver()[0] or "0").split(".")[0] or 0),
                      "library": kind == "library", "found_clients": found["clients"], "found_device": found["device"],
                      "empty_readings": broken, "gumi_workers": len(own) - 1, "middle": mid, "rows": rows},
                     args.out, "gpu-watch", args.label)
    print("Saved:", path)
    print("Run it twice, quiet and then with a GPU job running, and compare 'others' (guard/GPU.md says what to expect).")


# ----------------------------------------------------------------- live (Mac)

def need_mac(what):
    if platform.system() != "Darwin":
        print("%s reads macOS hardware state and only runs on a Mac." % what)
        print("Here you can run:  guard watch --demo NAME   (%s)   or   guard leads" % ", ".join(sorted(traces.DEMOS)))
        return False
    return True


def start_line(args, sampler, sleep_ok):
    return {"type": "start", "t": round(time.time(), 2), "version": VERSION, "interval": 1.0,
            "machine": platform.machine(), "macos_major": int((platform.mac_ver()[0] or "0").split(".")[0] or 0),
            "utc_offset_s": -time.timezone if not time.localtime().tm_isdst else -time.altzone,
            "sleep_watch": bool(sleep_ok)}


def make_live(args, cfg, log=None):
    from guard import macos
    sampler = macos.LiveSampler(cfg, native=not args.no_native, wifi="off" if args.no_wifi else "auto")
    sampler.slice_bytes = int(args.slice_gb * GiB)
    runner = GuardRunner(cfg, sampler, log=log)
    watcher = None
    if not args.no_native and not args.no_sleep_watch:
        ok, probe = macos.probe_in_child("--probe-sleep")
        if "sleep_watch" in ok:
            policy = macos.SleepPolicy(runner.on_will_sleep, runner.on_wake, cfg.handoff_window_s,
                                       on_cancelled=runner.on_sleep_cancelled)
            watcher = macos.SleepWatcher(policy).start()
        else:
            print("Sleep notifications not available (%s); relying on the display, lid and power signs only." % (
                probe.get("error") or (probe.get("sleep_watch") or {}).get("error") or "probe failed"))
    return sampler, runner, watcher


def cmd_watch(args):
    if args.demo:
        run_demo(args.demo)
        return
    if not need_mac("guard watch"):
        sys.exit(1)
    cfg = load_cfg(args)
    path = log_path(args.out, args.label)
    log = JsonLog(path)
    sampler, runner, watcher = make_live(args, cfg, log)
    log.write(start_line(args, sampler, watcher is not None))
    stopping = {"sig": None}

    def stop(signum, _frame):
        stopping["sig"] = signum

    def toggle(_signum, _frame):
        sampler.paused_by_signal = not sampler.paused_by_signal

    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, stop)
    signal.signal(signal.SIGUSR1, toggle)
    print("Guard watching (pid %d). Log: %s" % (os.getpid(), path))
    print("Pause: touch %s   or   kill -USR1 %d.   Stop: Ctrl-C." % (cfg.pause_file, os.getpid()))
    if args.slice_gb:
        print("Pretending the worker holds %.1f GiB (nothing is really allocated)." % args.slice_gb)
    t_end = time.monotonic() + args.seconds if args.seconds else None
    state = {"last": 0.0}

    def on_tick(r, evs):
        while True:
            try:
                e = r.events.get_nowait()
            except Exception:
                break
            print(event_line(e))
        if evs or time.monotonic() - state["last"] >= args.every:
            print(status_line(r.guard, r.last_sample))
            state["last"] = time.monotonic()

    t0 = os.times()
    m0 = time.monotonic()
    runner.run(lambda: stopping["sig"] is not None or (t_end is not None and time.monotonic() >= t_end), on_tick)
    t1 = os.times()
    cpu = (t1.user + t1.system + t1.children_user + t1.children_system) - (t0.user + t0.system + t0.children_user + t0.children_system)
    share = cpu / max(1e-9, time.monotonic() - m0)
    log.write({"type": "stop", "t": round(time.time(), 2), "ticks": runner.ticks, "cpu_share": round(share, 5)})
    if watcher:
        watcher.stop()
    print("Stopped after %d readings; guard used %.2f%% of one core. Log: %s" % (runner.ticks, 100 * share, path))


def cmd_selftest(args):
    if args.demo or platform.system() != "Darwin":
        if not args.demo:
            print("Not a Mac: running the built-in traces instead of live readings.\n")
        cmd_leads(args)
        print()
        run_demo("squeeze", quiet=True)
        return
    from guard import macos
    import signals_live
    from signals_common import save_json
    cfg = load_cfg(args)
    report = {"type": "start", "version": VERSION}
    print("== 1. Direct library calls (tried in a child process first)")
    kit_ok, kit_probe = signals_live.probe_in_child()
    ext_ok, ext_probe = macos.probe_in_child()
    slp_ok, slp_probe = macos.probe_in_child("--probe-sleep")
    print("   kit readings read directly:   ", ", ".join(sorted(kit_ok)) or "none")
    print("   guard readings read directly: ", ", ".join(sorted(ext_ok)) or "none")
    print("   sleep notifications:          ", "registered" if "sleep_watch" in slp_ok else "NOT available")
    for name, probe in (("kit", kit_probe), ("guard", ext_probe), ("sleep", slp_probe)):
        bad = {k: v for k, v in probe.items() if k == "error" or (isinstance(v, dict) and not v.get("ok"))}
        if bad:
            print("   %s probe problems: %s" % (name, json.dumps(bad)))

    print("== 2. The same readings two ways (they should agree)")
    nat = macos.Extras(native_ok=ext_ok)
    cmd = macos.Extras(native_ok=())
    rows = [("mem_total", nat.mem_total(), cmd.mem_total())]
    nm, cm = nat.memory(), cmd.memory()
    for k in ("mem_free", "mem_reclaimable", "mem_wired", "mem_compressed", "swapout_bytes"):
        rows.append((k, nm.get(k), cm.get(k)))
    rows.append(("swap_used", nat.swap_used(), cmd.swap_used()))
    rows.append(("thermal", nat.thermal(), cmd.thermal()))
    ps = cmd.power_settings()
    rows.append(("low_power", nat.low_power(), ps.get("low_power")))
    compare = {}
    for k, a, c in rows:
        print("   %-16s library %-16s command %s" % (k, a, c))
        compare[k] = [a, c]
    print("   pmset -g: sleep timer %s s, display timer %s s, sleep prevented %s, low power %s" % (
        ps["sleep_timer_s"], ps["display_sleep_timer_s"], ps["sleep_prevented"], ps["low_power"]))
    print("   seconds since wake or boot: %s" % nat.since_wake(time.time()))

    print("== 3. Guard running live for %d s" % args.seconds)
    args.no_sleep_watch = "sleep_watch" not in slp_ok
    sampler, runner, watcher = make_live(args, cfg)
    events, missing = [], set()
    t_end = time.monotonic() + args.seconds
    state = {"n": 0}

    def on_tick(r, evs):
        for e in evs:
            print("   " + event_line(e))
            events.append(e.as_dict())
        if state["n"] % 5 == 0:
            print("   " + status_line(r.guard, r.last_sample))
        state["n"] += 1
        missing.update(k for k in core.SAMPLE_KEYS if r.last_sample.get(k) is None and k not in ("woke",))

    runner.run(lambda: time.monotonic() >= t_end, on_tick)
    print("   Readings that came back empty:", ", ".join(sorted(missing)) or "none")

    held = None
    if args.sleep_test and watcher:
        print("== 4. Sleep test: put this Mac to sleep now (Apple menu > Sleep, or shut the lid), then wake it.")
        print("      Waiting up to 5 minutes ...")
        t_end = time.monotonic() + 300
        seen = {"woke_at": None}

        def finished():
            msgs = [m for m, _ in watcher.policy.log]
            if macos.MSG_SYSTEM_WILL_SLEEP in msgs and macos.MSG_SYSTEM_HAS_POWERED_ON in msgs and seen["woke_at"] is None:
                seen["woke_at"] = time.monotonic()
            return time.monotonic() >= t_end or (seen["woke_at"] is not None and time.monotonic() - seen["woke_at"] > 5)

        runner.run(finished, on_tick)
        held = [{"msg": m, "held_s": d} for m, d in watcher.policy.log]
        print("      Power messages seen (code, seconds the guard held it):", held or "none")
    if watcher:
        watcher.stop()
    report.update({"native": sorted(kit_ok | ext_ok), "sleep_watch": "sleep_watch" in slp_ok,
                   "s": runner.last_sample, "st": runner.guard.status(), "ev": events})
    out = safe(report)
    out["compare"] = {k: [x if isinstance(x, (int, float, bool)) or x is None else None for x in v] for k, v in compare.items()}
    out["native"] = sorted(kit_ok | ext_ok)          # fixed names of readings, not data
    out["missing"] = sorted(missing)
    out["power_messages"] = held
    path = save_json(out, args.out, "guard-selftest", args.label)
    print("Saved:", path)
    print("Next: compare section 2 by eye, then `guard watch` for a day and send the .jsonl back.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    def live_args(p, seconds):
        p.add_argument("--seconds", type=float, default=seconds, help="stop after this long (0 = until Ctrl-C)")
        p.add_argument("--label", default="", help="name for this Mac in the file name (the host name is never recorded)")
        p.add_argument("--out", default="~/gumi-results")
        p.add_argument("--config", default="", help="JSON file of threshold overrides (default ~/.gumi/guard.json)")
        p.add_argument("--no-native", action="store_true", help="command-line tools only (slower, no sleep notifications)")
        p.add_argument("--no-sleep-watch", action="store_true", help="do not register for sleep notifications")
        p.add_argument("--no-wifi", action="store_true", help="do not read Wi-Fi signal strength")
        p.add_argument("--slice-gb", type=float, default=0.0, help="pretend the worker holds this much")

    p = sub.add_parser("selftest", help="try every reading and run the guard briefly")
    live_args(p, 20)
    p.add_argument("--demo", action="store_true", help="built-in traces only (what runs off a Mac)")
    p.add_argument("--sleep-test", action="store_true", help="also time the hold on a real sleep")
    p.set_defaults(fn=cmd_selftest)
    p = sub.add_parser("watch", help="live state and decisions")
    live_args(p, 0)
    p.add_argument("--every", type=float, default=10.0, help="seconds between status lines when nothing happens")
    p.add_argument("--demo", default="", help="replay a made-up trace: " + ", ".join(sorted(traces.DEMOS)))
    p.set_defaults(fn=cmd_watch)
    p = sub.add_parser("gpu-watch", help="who uses the GPU: Gumi and everything else")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--every", type=float, default=1.0, help="seconds between readings")
    p.add_argument("--label", default="", help="added to the file name, for example quiet or training")
    p.add_argument("--out", default="~/gumi-results")
    p.add_argument("--no-native", action="store_true", help="use the ioreg command, not library calls")
    p.add_argument("--demo", action="store_true", help="what pacing costs, on a pretend GPU (any machine)")
    p.set_defaults(fn=cmd_gpu_watch)
    p = sub.add_parser("replay", help="run the guard over a kit/signals_live.py log")
    p.add_argument("file")
    p.add_argument("--total-gb", type=float, default=0.0, help="RAM of the Mac that made the log")
    p.add_argument("--config", default="")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(fn=cmd_replay)
    sub.add_parser("leads", help="warning lead times on the built-in traces").set_defaults(fn=cmd_leads)
    sub.add_parser("thresholds", help="print every default").set_defaults(fn=cmd_thresholds)
    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        return
    args.fn(args)


if __name__ == "__main__":
    main()
