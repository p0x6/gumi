"""gumi <command>: the beta commands (see BETA.md).

    init | invite | join | admit | up | chat | status | devices | revoke | role | awdl-helper
"""
import argparse
import json
import os
import sys
import time

from . import home
from .home import fmt_gb
from .terminal import clean, print

home.add_paths()


def _die(msg, code=1):
    print(msg, file=sys.stderr)
    return code


# --------------------------------------------------------------------------- init / invite / join / admit
def cmd_init(a):
    from . import enrol, model as M
    hm = home.Home()
    mname = a.model or M.default_model_name()
    if not mname:
        return _die("No model is set. Pass --model, or set GUMI_DEFAULT_MODEL.")
    try:
        node = enrol.init(hm, a.name, a.network, mname, a.port, a.enrol_port, a.cert_days)
        inv = enrol.new_invite(hm, a.ttl)
    except enrol.EnrolError as e:
        return _die(str(e))
    info = M.find(mname)
    print("Created the private network %s. This Mac (%s) is its coordinator." % (node["network"], node["name"]))
    print("Model: %s%s" % (info["id"], "" if info["complete"] else
                           "   <- NOT on this Mac yet (%s): run gumi get-model" % info["why"]))
    print("")
    print("1. Start this Mac's node and leave it running:")
    print("")
    print("       gumi up")
    print("")
    print("2. On each other Mac (after installing Gumi there), paste this one line (valid %d minutes, one Mac per invite;"
          % (a.ttl // 60))
    print("   `gumi invite` prints another):")
    print("")
    print("       gumi join %s" % inv)
    print("")
    return 0


def cmd_invite(a):
    from . import enrol
    try:
        inv = enrol.new_invite(home.Home(), a.ttl)
    except enrol.EnrolError as e:
        return _die(str(e))
    if a.bare:
        print(inv)
    else:
        print("On the other Mac (valid %d minutes, for one Mac):\n\n    gumi join %s\n" % (a.ttl // 60, inv))
        if home.Home().running() is None:
            print("Note: gumi up is not running on this Mac, so the other Mac cannot reach it to join. "
                  "Start it first.")
    return 0


def cmd_join(a):
    from . import enrol, model as M
    hm = home.Home()
    text = a.invite
    if text in (None, "-"):
        text = sys.stdin.readline()
    try:
        node = enrol.join(hm, text, a.name, a.model, a.port, a.listen, a.wait)
    except enrol.EnrolError as e:
        return _die(str(e))
    except KeyboardInterrupt:
        return _die("stopped; nothing was changed.", 130)
    info = M.find(node.get("model"))
    print("Joined network %s as %s." % (node["network"], node["name"]))
    if not info["complete"]:
        print("The model %s is not on this Mac yet (%s): run gumi get-model, or copy the models/ folder from "
              "the first Mac." % (info["id"], info["why"]))
    print("Now start this Mac's node and leave it running:\n\n    gumi up\n")
    return 0


def cmd_admit(a):
    from . import enrol
    try:
        dev = enrol.admit(home.Home(), a.address)
    except enrol.EnrolError as e:
        return _die(str(e))
    print("Enrolled %s. When it runs gumi up, this Mac will connect to it." % dev)
    return 0


# --------------------------------------------------------------------------- members
def _founder(hm):
    from guminet import founder, store, errors
    node = hm.node()
    if not node:
        raise RuntimeError("this Mac is not part of a group yet")
    try:
        return founder.Founder(store.open_network(node["network"], hm.net_home)), node
    except errors.GuminetError as e:
        raise RuntimeError("only the Mac that ran `gumi init` can do this (%s)" % e)


def _ago(t):
    if not t:
        return "never"
    d = time.time() - t
    if d < 90:
        return "just now" if d < 45 else "1 min ago"
    if d < 5400:
        return "%d min ago" % (d // 60)
    if d < 36 * 3600:
        return "%d h ago" % (d // 3600)
    return "%d days ago" % (d // 86400)


def cmd_devices(a):
    hm = home.Home()
    try:
        f, node = _founder(hm)
    except RuntimeError as e:
        return _die(str(e))
    devs, roles, peers = f.devices(), f.roles(), hm.peers()
    live = {}
    try:
        from . import client
        data, _ = client.status(hm)
        live = {n["device"]: n for n in data["nodes"] if n.get("connected")}
    except Exception:
        pass
    rows = []
    for dev, d in sorted(devs.items()):
        r = roles.get(dev, [])
        seen = "connected now" if dev in live else _ago((peers.get(dev) or {}).get("last_seen"))
        if dev == node.get("device"):
            seen = "this Mac" + (", running" if hm.running() is not None else ", not running")
        rows.append((dev, "REVOKED" if d.get("revoked") else ",".join(["worker"] + r), seen,
                     time.strftime("%Y-%m-%d", time.localtime(d.get("enrolled", 0)))))
    if a.json:
        print(json.dumps([dict(device=r[0], roles=r[1], last_seen=r[2], enrolled=r[3]) for r in rows]))
        return 0
    w = max(len(r[0]) for r in rows)
    print("%-*s  %-26s  %-22s  %s" % (w, "device", "roles", "last seen", "enrolled"))
    for r in rows:
        print("%-*s  %-26s  %-22s  %s" % (w, r[0], r[1], r[2], r[3]))
    return 0


def cmd_revoke(a):
    hm = home.Home()
    try:
        f, node = _founder(hm)
        if a.device in (node.get("device"), node.get("name")):
            return _die("that is this Mac, the coordinator: revoking it would end the network")
        dev = f.revoke(a.device)
    except Exception as e:
        return _die(str(e))
    peers = hm.peers()
    if dev in peers:
        peers[dev]["revoked"] = True
        hm.save_peers(peers)
    print("Revoked %s. A running coordinator drops it within a second or two; it cannot reconnect or renew." % dev)
    return 0


def cmd_role(a):
    hm = home.Home()
    want = [r for r in a.roles.replace("none", "").split(",") if r and r != "worker"]
    bad = [r for r in want if r not in ("client", "coordinator", "backup")]
    if bad:
        return _die("unknown role %s (roles: worker, client, coordinator, backup)" % ", ".join(bad))
    try:
        f, node = _founder(hm)
        dev = f.set_roles(a.device, want)
    except Exception as e:
        return _die(str(e))
    print("%s now has: %s. Running nodes learn this within a minute." % (dev, ", ".join(["worker"] + want)))
    return 0


# --------------------------------------------------------------------------- status
def _health_cell(h):
    if not h:
        return "-"
    return h["state"] + ("" if h["state"] == "healthy" else ", heard %.0f s ago" % h["last_heard_s"])


def render_status(d, age=None):
    out = []
    head = "Gumi %s · model %s (%s)" % (d.get("network"), d.get("model"), fmt_gb(d.get("model_bytes")))
    if not d.get("secure", True):
        head += " · INSECURE MODE"
    out.append(head)
    if age is not None:
        out.append("(the coordinator cannot be reached from this Mac; this is what it sent %.0f s ago)" % age)
    if d.get("serving"):
        cv = d.get("conversations") or {}
        act = cv.get("active") or 0
        out.append("Serving%s: %s" % ((" (answering %d at once, %.1f tokens/s together)" % (act, cv.get("aggregate_tok_s") or 0)
                                       if act > 1 else " (answering now)") if d.get("busy") else "", d.get("plan")))
        if cv:
            out.append("Conversations: %d active, %d waiting, %d kept (state about %s of %s allowed); at most %d at once" % (
                act, cv.get("waiting") or 0, cv.get("kept") or 0, fmt_gb(cv.get("state_bytes_est") or 0),
                fmt_gb(cv.get("state_budget_bytes") or 0), cv.get("max_active") or 1))
    else:
        out.append("NOT SERVING: %s" % (d.get("problem") or "starting"))
    last = d.get("last")
    if last and last.get("tok_s"):
        out.append("Last answer: %.1f tokens/s, %d tokens, first token after %.2f s%s" % (
            last["tok_s"], last.get("tokens") or 0, last.get("first_token_s") or 0,
            ", %d recovery" % last["recoveries"] if last.get("recoveries") else ""))
        if timing_line(last.get("timing")):
            out.append("  " + timing_line(last["timing"]))
    if d.get("api"):
        out.append("HTTP endpoint: http://%s/v1" % d["api"])
    out.append("")
    hdr = ("Mac", "role", "layers", "memory used / offered", "link", "AWDL", "guard", "health")
    rows = [hdr]
    for n in d.get("nodes", []):
        held = ", ".join("%d–%d%s" % (h["layers"][0], h["layers"][1],
                                      "" if h["role"] == "primary" else " (%s)" % h["role"]) for h in n.get("held", []))
        mem = "%s / %s" % (fmt_gb(n.get("mem_used") or 0), fmt_gb(n["mem_offered"])) if n.get("mem_offered") is not None else "-"
        rtt = "%.1f ms" % n["rtt_ms"] if n.get("rtt_ms") is not None else "-"
        if n.get("path") and n["path"].get("text"):            # the measured path the chain uses: "Thunderbolt 0.4 ms"
            rtt = n["path"]["text"] + ("" if n["path"].get("measured") or n["path"].get("kind") == "loopback" else " (not measured)")
        rows.append((n["name"], n["role"], held or "-", mem, rtt if n.get("connected") else "-",
                     n.get("awdl", "n/a") + (" (helper)" if n.get("awdl_helper") else ""), n.get("stage_name") or "-",
                     _health_cell(n.get("health"))))
    w = [max(len(str(r[i])) for r in rows) for i in range(len(hdr))]
    for r in rows:
        out.append("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip())
    warns = ["%s: %s" % (n["name"], x) for n in d.get("nodes", []) for x in n.get("warnings", [])]
    if warns:
        out.append("")
        out.append("Warnings:")
        out += ["  " + x for x in warns]
    ev = d.get("events") or []
    if ev:
        out.append("")
        out.append("Recent events:")
        for t, s in ev[-6:]:
            out.append("  %s  %s" % (time.strftime("%H:%M:%S", time.localtime(t)), s.replace("\n", "\n            ")))
    return "\n".join(out)


def render_health(d):
    """`gumi health`: how sure the coordinator is that each Mac is there."""
    if d.get("health") is None:
        return "This group runs with the old fixed time-outs (--old-timeouts): there is no staged health state."
    sec = lambda v: "-" if v is None else "%.1f s" % v      # noqa: E731
    rows = [("Mac", "state", "last heard", "jitter", "suspect after", "probably gone", "gone after", "why")]
    for n in d.get("nodes", []):
        h = n.get("health")
        if h is None:
            rows.append((n["name"], "not connected", "-", "-", "-", "-", "-", ""))
            continue
        rows.append((n["name"], h["state"], sec(h["last_heard_s"]),
                     "-" if h.get("jitter_ms") is None else "%.0f ms" % h["jitter_ms"], sec(h["suspect_after_s"]),
                     sec(h["probably_gone_after_s"]), sec(h["gone_after_s"]), h.get("why") or ""))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows]
    return "\n".join(out + ["", "Layouts rebuilt since start: %d" % (d.get("replans") or 0)])


def cmd_health(a):
    from . import client
    try:
        data, age = client.status(insecure=a.insecure)
    except client.ClientError as e:
        return _die(str(e))
    if a.json:
        print(json.dumps(dict(limits=data.get("health"), replans=data.get("replans"),
                              nodes=[dict(device=n["device"], name=n["name"], health=n.get("health")) for n in data["nodes"]])))
        return 0
    if age is not None:
        print("(the coordinator cannot be reached from this Mac; this is what it sent %.0f s ago)" % age)
    print(render_health(data))
    return 0


def cmd_status(a):
    from . import client
    try:
        data, age = client.status(insecure=a.insecure)
    except client.ClientError as e:
        return _die(str(e))
    print(json.dumps(data) if a.json else render_status(data, age))
    return 0


def cmd_open(a):
    hm = home.Home()
    c = hm.read(hm.control_json) if hm.running() is not None else None
    if not c:
        return _die("No node is running on this Mac (start it with gumi up), or it was started with --no-control.")
    # the token travels in the URL fragment, which browsers never send to any server
    url = "http://127.0.0.1:%d/#token=%s" % (c["port"], c["token"])
    if a.print_url:
        print(url)
        return 0
    import subprocess
    import webbrowser
    if sys.platform == "darwin":                           # macOS only, UNTESTED
        subprocess.call(["open", url])
    elif not webbrowser.open(url):
        print(url)
    return 0


# --------------------------------------------------------------------------- model files
def _model_name(a):
    from . import model as M
    node = home.Home().node() or {}
    return getattr(a, "model", None) or node.get("model") or M.default_model_name()


def _results_dir():
    return os.environ.get("GUMI_RESULTS_DIR") or os.path.expanduser("~/gumi-results")


def cmd_get_model(a):
    """Download the whole model, or only the weight files this Mac's layers are in.  Always says
    what it will fetch and asks first (--yes answers for you)."""
    from . import fetch, model as M
    name = _model_name(a)
    if not name:
        return _die("No model is set. Pass a name, or set GUMI_DEFAULT_MODEL.")
    if M.is_standin(name):
        return _die("%s is a built-in stand-in: there is nothing to download." % name)
    info = M.find(name)
    if info["complete"]:
        print("Already here, whole: %s" % info["path"])
        return 0
    repo = name
    if os.path.isdir(os.path.expanduser(name)) and not a.repo:
        return _die("%s is a folder on this Mac and it is not complete (%s). Pass the repository to fetch from: "
                    "gumi get-model --repo ORG/NAME ..." % (name, info["why"]))
    if a.repo:
        repo = a.repo
    dest = info["path"] or os.path.join(home.models_dir(), os.path.basename(repo.rstrip("/")))
    if a.repo and info["path"] is None and (os.sep in name or name.startswith(("~", "."))):
        dest = os.path.abspath(os.path.expanduser(name))    # the model was named by a folder that is still empty
    layers, coordinator = None, bool(a.coordinator)
    if a.for_layers:
        try:
            x, y = a.for_layers.replace("-", ":").split(":")
            layers = [int(x), int(y)]
        except ValueError:
            return _die("--for-layers wants A:B, for example 21:40 (layers 21 up to, not including, 40)")
    elif a.for_plan:
        from . import client
        try:
            data, age = client.status(insecure=a.insecure)
        except client.ClientError as e:
            return _die("--for-plan asks the running group what this Mac should hold, and it cannot be asked:\n%s\n"
                        "Start gumi up here first, or name the layers: gumi get-model --for-layers A:B" % e)
        me = (home.Home().node() or {}).get("device") or (home.Home().node() or {}).get("name")
        row = next((n for n in data.get("nodes", []) if n.get("device") == me or n.get("name") == (home.Home().node() or {}).get("name")), None)
        need = (row or {}).get("needs")
        if need is None and row is not None:
            held = [h for h in row.get("held", []) if h.get("role") == "primary"]
            if held:
                need = dict(layers=held[0]["layers"])
        if need is None:
            return _die("The coordinator has no plan that gives this Mac layers right now%s." % (
                ": " + str(data.get("problem")).split("\n")[0] if data.get("problem") else ""))
        layers = list(need["layers"])
        print("The plan gives this Mac layers %d–%d." % tuple(layers))
    if not sys.stdin.isatty() and not a.yes and not a.dry_run:
        ask = lambda q: (print(q + "(not asked: no terminal; pass --yes to download)") or False)    # noqa: E731
    elif a.yes:
        ask = None
    else:
        def ask(q):
            try:
                return input(q).strip().lower() in ("y", "yes")
            except (EOFError, KeyboardInterrupt):
                return False
    try:
        res = fetch.get(repo, dest, layers, coordinator, ask=ask, check_hash=not a.no_hash, dry_run=a.dry_run)
    except fetch.FetchError as e:
        return _die("Download failed: %s\nRun the same command again: it continues where it stopped." % e)
    except KeyboardInterrupt:
        return _die("\nStopped. Run the same command again: it continues where it stopped.", 130)
    return 0 if (res["done"] or a.dry_run) else 1


def name_patterns(names):
    """Tensor names with every number replaced by #: the structure of a checkpoint, nothing of
    its content.  -> [(pattern, tensors, bytes)] largest first."""
    import re
    by = {}
    for n, nb in names:
        k = re.sub(r"\d+", "#", n)
        c = by.setdefault(k, [0, 0])
        c[0] += 1
        c[1] += nb
    return sorted(((k, v[0], v[1]) for k, v in by.items()), key=lambda r: -r[2])


def cmd_model_layout(a):
    """From the files on this Mac: each weight file's layers and bytes, every layer's bytes,
    what no slice loads, and what cutting the model in two or three would cost in files.
    Numbers and file names only; saved in ~/gumi-results so it can be sent back."""
    from . import model as M
    name = _model_name(a)
    info = M.find(name) if name else None
    if not info or not info.get("path") or info["kind"] != "mlx":
        return _die("No model folder found on this Mac%s." % (" for " + name if name else ""))
    d = info["path"]
    man = M.local_manifest(d)
    out = dict(kind="gumi-model-layout", time=int(time.time()), model=info["id"], complete=info["complete"],
               index=M.index_files(d) is not None)
    names = []
    for p in M._shards(d):
        sizes, _ = M.read_safetensors_header(p)
        names += list((sizes or {}).items())
    out["name_patterns"] = [dict(pattern=k, tensors=n, bytes=b) for k, n, b in name_patterns(names)[:60]]
    others = []
    for root, _, fs in os.walk(d):
        for f in fs:
            if f.endswith(".safetensors") and os.path.abspath(root) != os.path.abspath(d) and ".cache" not in root:
                others.append(dict(file=os.path.relpath(os.path.join(root, f), d), size=os.path.getsize(os.path.join(root, f))))
    out["other_weight_files"] = others
    if man is None:
        print("The layout of %s cannot be told from its files (%s)." % (info["id"], info["why"] or "tensor names not recognised"))
        print("Tensor name patterns (numbers replaced by #), largest first:")
        for r in out["name_patterns"][:25]:
            print("  %12d bytes  %5d tensors  %s" % (r["bytes"], r["tensors"], r["pattern"]))
    else:
        lay = M.layout_of(man)
        here = M.present(d, man)
        whole = sum(e["size"] for e in man["shards"])
        print("%s: %d layers, %d weight files, %s (text prefix '%s', %s)" % (
            info["id"], man["n_layers"], len(man["shards"]), fmt_gb(whole), man["text_prefix"],
            "tied embeddings" if man.get("tied") else "separate head"))
        print("")
        print("%-40s %14s  %-9s %14s %12s %12s %12s  %s" % ("weight file", "bytes", "layers", "layer bytes", "embed", "head+norm", "not loaded", ""))
        for e in man["shards"]:
            ids = sorted(int(i) for i in e["layers"])
            rng = "%d–%d" % (ids[0], ids[-1] + 1) if ids else "-"
            if ids and ids != list(range(ids[0], ids[-1] + 1)):
                rng += "*"
            print("%-40s %14d  %-9s %14d %12d %12d %12d  %s" % (
                e["file"], e["size"], rng, sum(e["layers"].values()), e["embed"], e["head"] + e["norm"], e["not_loaded"],
                "" if e["file"] in here else "NOT HERE"))
        split = [i for i in range(man["n_layers"]) if sum(1 for e in man["shards"] if str(i) in e["layers"]) > 1]
        print("")
        print("bytes per layer: %s" % " ".join(str(x) for x in lay.layer_bytes))
        print("embedding %d · head and final norm %d%s" % (lay.embed, lay.head, " (includes the tied embedding)" if man.get("tied") else ""))
        if split:
            print("layers split over two files: %s" % " ".join(str(i) for i in split))
        if man.get("not_loaded"):
            print("not loaded by any slice: " + ", ".join("%s %d bytes" % kv for kv in sorted(man["not_loaded"].items())))
        for o in others:
            print("not loaded by any slice: file %s, %d bytes" % (o["file"], o["size"]))
        cuts = {}
        for k in (2, 3, 4):
            from .plan import _split
            c = _split(lay, [1 << 62] * k, 1.0)
            if c is None:
                continue
            rows = [M.slice_cost(man, x, y) for x, y in zip(c[:-1], c[1:])]
            cuts[str(k)] = [dict(layers=r["layers"], files=len(r["files"]), file_bytes=r["download_bytes"],
                                 needed_bytes=r["needed_bytes"], overhead_bytes=r["overhead_bytes"]) for r in rows]
            print("")
            print("cut in %d (equal shares): %s" % (k, " · ".join(
                "layers %d–%d: %d files, %s to keep for %s of layers (%.0f%% of the model; %s extra)" % (
                    r["layers"][0], r["layers"][1], len(r["files"]), fmt_gb(r["download_bytes"]), fmt_gb(r["needed_bytes"]),
                    100.0 * r["download_bytes"] / max(1, whole), fmt_gb(r["overhead_bytes"])) for r in rows)))
        out.update(n_layers=man["n_layers"], text_prefix=man["text_prefix"], tied=bool(man.get("tied")),
                   whole_bytes=whole, layer_bytes=lay.layer_bytes, embed=lay.embed, head=lay.head,
                   shards=[dict(e, here=e["file"] in here) for e in man["shards"]], not_loaded=man.get("not_loaded"),
                   layers_split_over_files=split, cuts=cuts)
    try:
        rd = _results_dir()
        os.makedirs(rd, exist_ok=True)
        path = os.path.join(rd, "gumi-model-layout-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print("")
        print("[numbers saved in %s (file names, tensor name patterns and sizes; nothing of the weights)]" % path)
    except OSError:
        pass
    return 0


# --------------------------------------------------------------------------- bench
BENCH_PROMPTS = ("Explain in three sentences why the sky is blue.",
                 "Write a short poem about the sea.",
                 "List five uses for a paperclip, one per line.",
                 "Summarise the plot of Romeo and Juliet in one paragraph.",
                 "Describe how a bicycle stays upright.",
                 "Give a recipe for pancakes, step by step.",
                 "What are the planets of the solar system, in order?",
                 "Explain what a hash table is to a beginner.")


def cmd_bench(a):
    """A fixed set of prompts through the running group, greedy, a fixed number of tokens: the same
    numbers every time, so one change can be compared with the next.  With --conversations 1,2,4
    the same again with that many at once.  Prints and saves numbers only."""
    import threading
    from . import client
    try:
        st, _ = client.status(insecure=a.insecure)
    except client.ClientError as e:
        return _die(str(e))
    if not st.get("serving"):
        return _die("The group is not serving: %s" % (st.get("problem") or "starting"))
    try:
        levels = [max(1, int(x)) for x in str(a.conversations).split(",") if x.strip()]
    except ValueError:
        return _die("--conversations wants numbers, for example 1,2,4")
    print("Gumi %s · model %s · %s" % (st.get("network"), st.get("model"), st.get("plan")))
    links = []
    for n in st.get("nodes", []):
        p = n.get("path") or {}
        held = next((h["layers"] for h in n.get("held", []) if h["role"] == "primary"), None)
        links.append(dict(name=n["name"], layers=held, link=p.get("kind"), link_ms=p.get("rtt_ms"), link_worst_ms=p.get("worst_ms"),
                          measured=p.get("measured"), awdl=n.get("awdl")))
        if held:
            print("  %s: layers %d–%d, link: %s" % (n["name"], held[0], held[1], p.get("text") or "-"))
    tag = "bench-%d-%d" % (os.getpid(), int(time.time()))
    opts = dict(max_tokens=a.tokens, temperature=0.0, top_p=1.0)
    rows = []
    for n in levels:
        for rep in range(a.runs):
            res = [None] * n

            def one(i):
                try:
                    for h in client.request(dict(opts, op="chat", session="%s-%d" % (tag, i),
                                                 messages=[{"role": "user", "content": BENCH_PROMPTS[(i + rep) % len(BENCH_PROMPTS)]}]),
                                            insecure=a.insecure, timeout=5.0):
                        if h.get("t") == "done":
                            res[i] = h
                        elif h.get("t") == "error":
                            res[i] = dict(error=h.get("message"))
                except client.ClientError as e:
                    res[i] = dict(error=str(e))
            ths = [threading.Thread(target=one, args=(i,)) for i in range(n)]
            t0 = time.time()
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            wall = time.time() - t0
            bad = [r for r in res if r is None or r.get("error")]
            if bad:
                return _die("A request failed: %s" % ((bad[0] or {}).get("error") or "no answer"))
            per = [r.get("tok_s") or 0.0 for r in res]
            firsts = sorted(r.get("first_token_s") or 0.0 for r in res)
            row = dict(conversations=n, run=rep, aggregate_tok_s=round(sum(per), 2), per_conversation_tok_s=round(sum(per) / n, 2),
                       slowest_tok_s=round(min(per), 2), first_token_s=round(firsts[len(firsts) // 2], 3),
                       tokens=sum(r.get("completion_tokens") or 0 for r in res), wall_s=round(wall, 2),
                       prompt_tokens=sum(r.get("prompt_tokens") or 0 for r in res), timing=res[0].get("timing"),
                       recoveries=sum(len(r.get("recoveries") or []) for r in res))
            rows.append(row)
            print("%d at once: %.1f tokens/s together, %.1f each (slowest %.1f); first token after %.2f s" % (
                n, row["aggregate_tok_s"], row["per_conversation_tok_s"], row["slowest_tok_s"], row["first_token_s"]))
            if n == levels[0] and rep == 0 and timing_line(row["timing"]):
                print("  " + timing_line(row["timing"]))
    for i in range(max(levels)):                             # leave no bench conversations behind
        try:
            list(client.request({"op": "reset", "session": "%s-%d" % (tag, i)}, insecure=a.insecure))
        except client.ClientError:
            pass
    try:
        rd = _results_dir()
        os.makedirs(rd, exist_ok=True)
        path = os.path.join(rd, "gumi-bench-%s-%d.json" % (time.strftime("%Y%m%d-%H%M%S"), os.getpid()))
        with open(path, "w") as f:
            json.dump(dict(kind="gumi-bench", time=int(time.time()), model=st.get("model"), n_layers=st.get("n_layers"),
                           plan=[dict(name=x["name"], layers=x["layers"], link=x["link"], link_ms=x["link_ms"],
                                      link_worst_ms=x["link_worst_ms"], awdl=x["awdl"]) for x in links],
                           link_ms_per_token=st.get("link_ms_per_token"), tokens_per_answer=a.tokens, rows=rows), f, indent=1)
        print("[numbers saved in %s (no text)]" % path)
    except OSError:
        pass
    return 0


# --------------------------------------------------------------------------- chat
def _ask(messages, opts, a, out):
    """One turn.  Streams the answer to `out`; returns (text, result) or raises ClientError."""
    from . import client
    text, res = [], None
    first = dict(opts, op="chat", messages=messages)
    if getattr(a, "session", None):
        first["session"] = a.session
    frames = client.request(first, insecure=a.insecure, timeout=5.0)
    smooth = not getattr(a, "no_smooth", False) and not getattr(a, "json", False) and hasattr(out, "isatty") and out.isatty()
    if smooth:
        frames = _smoothed(frames, out)
    for h in frames:
        t = h.get("t")
        if t == "piece":
            text.append(h["text"])
            if not smooth:
                out.write(clean(h["text"]))
                out.flush()
        elif t == "note":
            quiet = h["text"].startswith("reconnecting")    # in the line, not a paragraph of its own
            sys.stderr.write((" [%s] " if quiet else "\n[%s]\n") % clean(h["text"]))
            sys.stderr.flush()
        elif t == "error":
            raise client.ClientError(h.get("message") or "the coordinator reported an error")
        elif t == "done":
            res = h
    if res is None:
        raise client.ClientError("the coordinator went away in the middle of the answer")
    return "".join(text), res


def _smoothed(frames, out):
    """The same frames, but the text is written to `out` at a steady pace (smooth.py) by this
    generator; every frame is still handed on as it arrives, the final ones after the text."""
    import queue
    import threading
    from . import client
    from .smooth import Smoother
    q = queue.Queue()

    def pull():
        try:
            for h in frames:
                q.put(h)
        except client.ClientError as e:
            q.put(e)
        except Exception as e:
            q.put(client.ClientError(str(e)))
        q.put(None)
    threading.Thread(target=pull, daemon=True).start()
    sm = Smoother()
    held, ended = [], False
    while True:
        now = time.monotonic()
        for piece in sm.due(now):
            out.write(clean(piece))
            out.flush()
        if ended and sm.empty():
            break
        nxt = sm.next_time(now)
        try:
            h = q.get(timeout=max(0.001, min(0.25, (nxt - now) if nxt is not None else 0.25))) if not ended else None
            if ended:
                time.sleep(max(0.001, min(0.05, (nxt - now) if nxt is not None else 0.001)))
                continue
        except queue.Empty:
            continue
        if h is None or isinstance(h, Exception) or h.get("t") in ("done", "error"):
            ended = True
            sm.finish(time.monotonic())
            held.append(h)
            continue
        if h.get("t") == "piece":
            sm.push(h["text"], time.monotonic())
            yield h
        else:
            yield h
    for h in held:
        if isinstance(h, Exception):
            raise h
        if h is not None:
            yield h


def _stats(res):
    s = "[%d tokens" % res.get("completion_tokens", 0)
    if res.get("tok_s"):
        s += ", %.1f tokens/s" % res["tok_s"]
    if res.get("first_token_s") is not None:
        s += ", first after %.2f s" % res["first_token_s"]
    s += ", prompt %d tokens of which %d already in the chain" % (res.get("prompt_tokens", 0), res.get("reused_tokens", 0))
    if res.get("recoveries"):
        s += ", recovered %d time(s)" % len(res["recoveries"])
    if res.get("finish") == "length":
        s += ", stopped at the --max-tokens limit"
    return s + "]"


def timing_line(rows):
    """One line: where a token's time went, per slice (from Coordinator.timing's counters)."""
    if not rows:
        return None
    parts = []
    for r in rows:
        t = "%s (layers %d–%d): round trip %.1f ms" % (r.get("name") or r.get("device"), r["layers"][0], r["layers"][1],
                                                         r["round_trip_ms"])
        if "engine_ms" in r:
            t += " = model %.1f + link and framing %.1f + worker software %.1f" % (
                r["engine_ms"], r["link_and_framing_ms"], r["worker_ms"] - r["engine_ms"])
        parts.append(t)
    return "per token: " + " · ".join(parts)


def save_numbers(answers):
    """The numbers-only result file (like the earlier demo's): rates, counts, the timing split.
    Never text, never token ids.  -> path, or None if it could not be written."""
    keep = ("finish", "prompt_tokens", "completion_tokens", "reused_tokens", "fed_tokens", "first_token_s", "tok_s",
            "total_s", "recoveries", "timing")
    d = os.environ.get("GUMI_RESULTS_DIR") or os.path.expanduser("~/gumi-results")
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "gumi-chat-%s-%d.json" % (time.strftime("%Y%m%d-%H%M%S"), os.getpid()))
        with open(path, "w") as f:
            json.dump({"kind": "gumi-chat", "time": int(time.time()),
                       "answers": [{k: r.get(k) for k in keep} for r in answers]}, f, indent=1)
        return path
    except OSError:
        return None


def cmd_chat(a):
    from . import client
    opts = dict(max_tokens=a.max_tokens, temperature=a.temperature, top_p=a.top_p, thinking=True if a.think else None)
    if a.seed is not None:
        opts["seed"] = a.seed
    if a.stop:
        opts["stop"] = a.stop
    if a.json:
        opts["return_ids"] = True
    base = [{"role": "system", "content": a.system}] if a.system else []
    if a.prompt:                                            # one shot
        msgs = base + [{"role": "user", "content": " ".join(a.prompt)}]
        try:
            text, res = _ask(msgs, opts, a, open(os.devnull, "w") if a.json else sys.stdout)
        except client.ClientError as e:
            return _die("\n" + str(e))
        if a.json:
            print(json.dumps(dict(res, text=text)))
        else:
            print("")
            print(_stats(res), file=sys.stderr)
            if timing_line(res.get("timing")):
                print("[%s]" % timing_line(res["timing"]), file=sys.stderr)
            path = save_numbers([res])
            if path:
                print("[numbers saved in %s (no text)]" % path, file=sys.stderr)
        return 0
    try:
        data, _ = client.status(insecure=a.insecure)
    except client.ClientError as e:
        return _die(str(e))
    print("Chat with %s on gumi %s.  /reset starts over, /status shows the Macs, /quit leaves." % (
        data.get("model"), data.get("network")))
    if not data.get("serving"):
        print("Note: the group is not serving yet: %s" % (data.get("problem") or "starting"))
    msgs = list(base)
    answers = []
    if not a.session:                                       # this chat's own conversation on the gumi: someone
        import secrets                                      # else chatting at the same time never shares its state
        a.session = "chat-" + secrets.token_hex(6)

    def leave():
        if answers:
            path = save_numbers(answers)
            if path:
                print("[numbers saved in %s (no text)]" % path)
        return 0
    while True:
        try:
            line = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print("")
            return leave()
        cmd = line.strip()
        if not cmd:
            continue
        if cmd in ("/quit", "/exit", "/q"):
            return leave()
        if cmd == "/reset":
            msgs = list(base)
            try:
                list(client.request({"op": "reset", "session": a.session}, insecure=a.insecure))
            except client.ClientError:
                pass
            print("(conversation cleared)")
            continue
        if cmd == "/status":
            try:
                d, age = client.status(insecure=a.insecure)
                print(render_status(d, age))
            except client.ClientError as e:
                print(str(e))
            continue
        if cmd.startswith("/"):
            print("commands: /reset  /status  /quit")
            continue
        msgs.append({"role": "user", "content": line})
        try:
            text, res = _ask(msgs, opts, a, sys.stdout)
        except client.ClientError as e:
            print("\n" + str(e))
            msgs.pop()
            continue
        except KeyboardInterrupt:                           # Ctrl-C stops this answer, not the chat
            print("\n(stopped)")
            msgs.pop()
            continue
        print("")
        print(_stats(res))
        if timing_line(res.get("timing")):
            print("[%s]" % timing_line(res["timing"]))
        answers.append(res)
        msgs.append({"role": "assistant", "content": text})


def cmd_history(a):
    from . import history
    records = history.read(home.gumi_home())
    if not records:
        if a.json:
            print(json.dumps(history.summary([], a.days)))
        else:
            print("No history here. The first Mac records it (numbers only) while `gumi up` runs.")
        return 0
    s = history.summary(records, a.days)
    print(json.dumps(s) if a.json else history.render(s))
    return 0


# --------------------------------------------------------------------------- main
def up_options(s, name):
    s.add_argument("--no-guard", action="store_true", help="do not run the owner guard; offer a fixed memory budget")
    s.add_argument("--budget-gb", type=float, default=None, help="most memory this Mac may give to model weights")
    s.add_argument("--sandbox", action="store_true",
                   help="let macOS confine the process that runs the model (new; see the docs)")
    s.add_argument("--awdl", choices=["auto", "leave-on"], default="auto",
                   help="leave-on: never touch AWDL (AirDrop, AirPlay, Handoff) and do not mention it")
    s.add_argument("--model", help="override the model recorded at init / join")
    s.add_argument("--port", type=int, help="coordinator: listen on this port instead of the one chosen at init")
    s.add_argument("--coordinator", help="worker: HOST:PORT of the coordinator, if it has moved")
    s.add_argument("--api-host", default="127.0.0.1", help="coordinator: address the HTTP endpoint listens on (default loopback only)")
    s.add_argument("--api-port", type=int, default=None, help="coordinator: HTTP endpoint port (default %d)" % home.DEFAULT_API_PORT)
    s.add_argument("--api-key", default=None, help="coordinator: require this key on the HTTP endpoint (or set GUMI_API_KEY)")
    s.add_argument("--no-api", action="store_true", help="coordinator: do not start the HTTP endpoint")
    s.add_argument("--no-history", action="store_true", help="coordinator: do not record the numbers-only usage history")
    s.add_argument("--old-timeouts", action="store_true", help="coordinator: fixed time-outs instead of the staged failure detection (node/HEALTH.md)")
    s.add_argument("--redundancy", choices=["auto", "spare", "none"], default="auto",
                   help="what to do with memory left over: auto = one warm spare, then standbys (default)")
    s.add_argument("--top-k", type=int, default=64, help="sampling: the last slice sends this many candidates (0 = whole vocabulary)")
    s.add_argument("--max-conversations", type=int, default=None,
                   help="first Mac: answers generated at the same time (default 4; 1 = one at a time)")
    s.add_argument("--slots", type=int, default=2, help=argparse.SUPPRESS)
    s.add_argument("--grace-ms", type=float, default=3000, help=argparse.SUPPRESS)
    s.add_argument("--no-native", action="store_true", help="macOS guard: command-line readings only (if the guard crashes)")
    s.add_argument("--insecure", action="store_true", help="DEBUGGING ONLY: no encryption and no authentication")
    s.add_argument("--debug", action="store_true",
                   help="DEBUGGING ONLY: when a model process fails, show what it wrote (may hold addresses and file names)")
    s.add_argument("--name", help=argparse.SUPPRESS)
    s.add_argument("--control-port", type=int, default=None, help="local control server port (default 8377, or the next free one)")
    s.add_argument("--enrol-port", type=int, default=None, help=argparse.SUPPRESS)
    if name == "up":
        s.add_argument("--no-control", action="store_true", help="do not start the local control server (no dashboard)")
        s.set_defaults(fn=lambda a: __import__("guminode.control", fromlist=["run"]).run(a, "up"))
    else:
        s.add_argument("--foreground", action="store_true", help="exit when the parent process goes away (the app passes this)")
        s.add_argument("--no-start", action="store_true", help="do not start the node even if this Mac is set up")
        s.set_defaults(fn=lambda a: __import__("guminode.control", fromlist=["run"]).run(a, "app"))


def main(argv=None):
    from . import VERSION, selfcare
    home.prepare_env()
    for stream in (sys.stdout, sys.stderr):      # show each line at once, also when piped into a file or another program
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(prog="gumi", description="Run a model that is too big for one Mac on several together.",
                                 epilog="First Mac: gumi get-model, gumi init, gumi up.  Other Macs: gumi join, gumi up.  "
                                        "Then: gumi chat.  Options of a command: gumi COMMAND --help")
    ap.add_argument("--version", action="version", version="gumi " + VERSION)
    sub = ap.add_subparsers(dest="cmd", metavar="COMMAND")

    s = sub.add_parser("init", help="first Mac: create the private network and print an invite")
    s.add_argument("--name", help="this Mac's name in the group (default: its host name)")
    s.add_argument("--model", help="model to serve (default: Qwen3.6-35B-A3B)")
    s.add_argument("--network", help=argparse.SUPPRESS)
    s.add_argument("--port", type=int, help="port other Macs connect to (default %d, or the next free one)" % home.DEFAULT_NODE_PORT)
    s.add_argument("--ttl", type=int, default=1800, help="invite lifetime in seconds (default 1800)")
    s.add_argument("--cert-days", type=float, default=None, help=argparse.SUPPRESS)
    s.add_argument("--enrol-port", type=int, default=None, help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("invite", help="first Mac: print a fresh invite for one more Mac")
    s.add_argument("--ttl", type=int, default=1800)
    s.add_argument("--bare", action="store_true", help="print only the invite")
    s.set_defaults(fn=cmd_invite)

    s = sub.add_parser("join", help="other Macs: join with the invite from the first Mac")
    s.add_argument("invite", nargs="?", help="the invite line ('-' reads it from standard input)")
    s.add_argument("--name")
    s.add_argument("--model", help="override the model named in the invite (a local folder, for example)")
    s.add_argument("--port", type=int, help="this Mac's node port (default %d, or the next free one)" % home.DEFAULT_NODE_PORT)
    s.add_argument("--listen", action="store_true", help="do not try to reach the first Mac: wait for it to connect here "
                   "(it runs gumi admit <this Mac's address>)")
    s.add_argument("--wait", type=float, default=600.0, help="how long to wait in that case, seconds (default 600)")
    s.set_defaults(fn=cmd_join)

    s = sub.add_parser("admit", help="first Mac: connect to a Mac that is waiting in `gumi join` and enrol it")
    s.add_argument("address", help="the address that Mac printed, host:port")
    s.set_defaults(fn=cmd_admit)

    for name, hlp in (("up", "start this Mac's node (foreground; Ctrl-C stops it cleanly)"),
                      ("app-serve", "what the macOS app runs: the local control server (and the node, once this Mac "
                                    "is set up); prints CONTROL {\"port\",\"token\"} when ready")):
        s = sub.add_parser(name, help=hlp)
        up_options(s, name)

    s = sub.add_parser("bench", help="a fixed set of prompts through the running group: tokens/s, first token, where the time goes")
    s.add_argument("--tokens", type=int, default=128, help="tokens generated per answer (default 128)")
    s.add_argument("--conversations", default="1", help="how many at once, e.g. 1,2,4 (default 1)")
    s.add_argument("--runs", type=int, default=1)
    s.add_argument("--insecure", metavar="HOST:PORT", default=None, help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("get-model", help="download the model: all of it, or only the weight files this Mac's layers are in")
    s.add_argument("model", nargs="?", help="repository or folder (default: the group's model, else TARGET_MODEL in models.env)")
    s.add_argument("--repo", help="the repository to fetch from, when the model is named by a folder")
    s.add_argument("--for-layers", metavar="A:B", help="only the files holding layers A up to (not including) B")
    s.add_argument("--for-plan", action="store_true", help="only the files for the layers the running group's plan gives this Mac")
    s.add_argument("--coordinator", action="store_true", help="also the files holding the embedding and the head")
    s.add_argument("--yes", action="store_true", help="do not ask before downloading")
    s.add_argument("--dry-run", action="store_true", help="say what would be downloaded and stop")
    s.add_argument("--no-hash", action="store_true", help="check sizes only (skip the SHA-256 of each weight file)")
    s.add_argument("--insecure", metavar="HOST:PORT", default=None, help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_get_model)

    s = sub.add_parser("model-layout", help="print which weight file holds which layers, and every layer's size (numbers only)")
    s.add_argument("model", nargs="?")
    s.set_defaults(fn=cmd_model_layout)

    s = sub.add_parser("chat", help="talk to the model (no prompt: interactive; with a prompt: one answer)")
    s.add_argument("prompt", nargs="*")
    s.add_argument("--system", help="system prompt")
    s.add_argument("--think", action="store_true", help="let the model think first (off by default)")
    s.add_argument("--max-tokens", type=int, default=1024)
    s.add_argument("--temperature", type=float, default=0.7, help="0 = always the most likely token (default 0.7)")
    s.add_argument("--top-p", type=float, default=0.95)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--stop", action="append", help="stop when this text appears (repeatable)")
    s.add_argument("--no-smooth", action="store_true", help="show each piece of text the moment it arrives (default: at "
                                                            "a steady pace, so short network stalls are not seen)")
    s.add_argument("--session", default=None, help="name of the conversation on the group (its state is kept apart "
                                                   "from others'; interactive chat picks its own)")
    s.add_argument("--json", action="store_true", help="one-shot: print one JSON object (numbers, text, token ids)")
    s.add_argument("--insecure", metavar="HOST:PORT", default=None, help="DEBUGGING ONLY: talk to an --insecure coordinator")
    s.set_defaults(fn=cmd_chat)

    s = sub.add_parser("status", help="every Mac of the group: layers, memory, round trip, AWDL, guard, warnings")
    s.add_argument("--json", action="store_true")
    s.add_argument("--insecure", metavar="HOST:PORT", default=None)
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("health", help="every Mac: healthy, suspect, probably gone or gone; last heard; link jitter; limits")
    s.add_argument("--json", action="store_true")
    s.add_argument("--insecure", metavar="HOST:PORT", default=None)
    s.set_defaults(fn=cmd_health)

    s = sub.add_parser("history", help="first Mac: summary of the numbers-only usage history")
    s.add_argument("--days", type=float, default=None, help="only the last N days")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_history)

    s = sub.add_parser("devices", help="first Mac: list enrolled Macs with roles and last seen")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_devices)
    s = sub.add_parser("revoke", help="first Mac: remove a Mac from the network for good")
    s.add_argument("device")
    s.set_defaults(fn=cmd_revoke)
    s = sub.add_parser("role", help="first Mac: change what a Mac may do, e.g. `role mac-b worker,client`")
    s.add_argument("device")
    s.add_argument("roles", help="comma-separated: worker (always), client (may chat), coordinator, backup")
    s.set_defaults(fn=cmd_role)

    s = sub.add_parser("open", help="open the dashboard of this Mac's running node in the browser")
    s.add_argument("--print", action="store_true", dest="print_url", help="print the address instead of opening it")
    s.set_defaults(fn=cmd_open)

    s = sub.add_parser("awdl-helper", help="install / uninstall / status of the helper that turns AWDL off while serving")
    s.add_argument("action", choices=["install", "uninstall", "status"])
    s.add_argument("--yes", action="store_true", help="do not ask before running sudo")
    s.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    s.set_defaults(fn=lambda a: __import__("guminode.awdlcmd", fromlist=["main"]).main(a))

    s = sub.add_parser("info", help="this Mac's chip, memory and addresses, and where Gumi keeps things")
    s.set_defaults(fn=selfcare.info)
    s = sub.add_parser("update", help="get the newest version of Gumi")
    s.set_defaults(fn=selfcare.update)
    s = sub.add_parser("reset", help="leave the group: delete this Mac's identity and settings, keep the models")
    s.add_argument("--yes", action="store_true", help="do not ask")
    s.set_defaults(fn=selfcare.reset)

    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_help()
        return 0
    try:
        return a.fn(a) or 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
