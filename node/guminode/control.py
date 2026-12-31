"""The local control server: what the macOS app and the dashboard talk to.  See CONTROL_API.md.

One process per Mac (`gumi up`, or `gumi app-serve` which also runs before the Mac has
created or joined a network).  It owns the node (agent.Agent, started and stopped on request,
in this process) and serves, on 127.0.0.1 only:

    GET  /                  the dashboard (dashboard.html, one self-contained file)
    GET  /api/status        everything the dashboard shows, as JSON
    GET  /api/events        the same as server-sent events when it changes
    POST /api/...           init, invite, join, admit, start, stop, pause, resume, settings,
                            revoke, model/download, chat, chat/cancel

It is a real attack surface: any web page open in the owner's browser can send requests to
localhost.  So: loopback only; a random token required on every /api/ request (header
X-Gumi-Token; the page gets it in the URL fragment, which is never sent to a server); the
Host header must be this server's own address (DNS rebinding); a request with an Origin other
than this server's own is refused and no CORS header is ever sent; POST bodies must be
application/json (a cross-site form cannot send that without a preflight, which is refused);
GET never changes anything.

Nothing about chat requests is logged; the chat pane's text exists in the page and in the
coordinator's memory only.
"""
import hmac
import json
import os
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import home, model as M
from .agent import Agent, STAGE_WORDS

DEFAULT_PORT = 8377
VERSION = 1
SETTINGS = dict(max_memory_bytes=None, ac_only=True, awdl="off_while_serving", quiet_hours=None, api_enabled=True,
                api_port=home.DEFAULT_API_PORT, start_at_login=False, think=False, smooth=True)
LIVE = ("max_memory_bytes", "ac_only", "awdl", "quiet_hours", "think", "smooth")
RESTART = ("api_enabled", "api_port")
REASON_WORDS = dict(settling="it just woke up", lid_closed="the lid is closed", paused="you paused it",
                    quiet_hours="quiet hours", low_power_mode="Low Power Mode is on", thermal_critical="it is too hot",
                    memory="not enough free memory", power_unknown="the power state is unknown",
                    on_battery="it is on battery", battery_low="the battery is low", net_down="the network is down",
                    thermal="it is hot", quit="you asked it to quit")


def _link_row(path):
    """The path the chain uses to a Mac, for the app: {"kind","text","rtt_ms","worst_ms","measured"}."""
    if not path:
        return None
    return dict(kind=path.get("kind"), text=path.get("text"), rtt_ms=path.get("rtt_ms"), worst_ms=path.get("worst_ms"),
                measured=bool(path.get("measured")), via=path.get("via"),
                candidates=[dict(kind=x.get("kind"), rtt_ms=x.get("rtt_ms"), worst_ms=x.get("worst_ms"), ok=x.get("ok"),
                                 in_use=x.get("in_use")) for x in path.get("candidates") or []])


def _needs_row(n):
    """What a Mac would have to download for the plan that would work: numbers and file names."""
    if not n:
        return None
    return dict(layers=n.get("layers"), files=n.get("files"), bytes=n.get("bytes"), missing_files=n.get("missing_files"),
                missing_bytes=n.get("missing_bytes"), overhead_bytes=n.get("overhead_bytes"))


def _conv_row(cv):
    """Conversations, for the app: counts and sizes only."""
    if not cv:
        return None
    keep = ("active", "waiting", "kept", "max_active", "max_kept", "max_waiting", "state_bytes_est", "state_budget_bytes",
            "per_conversation_bytes", "per_token_bytes", "aggregate_tok_s", "answers", "tokens", "evicted")
    out = {k: cv.get(k) for k in keep}
    out["list"] = [dict(id=x["id"], active=x["active"], tokens=x["tokens"], state_bytes_est=x["state_bytes_est"],
                        state_bytes_measured=x.get("state_bytes_measured"), idle_s=x.get("idle_s"), tok_s=x.get("tok_s"))
                   for x in cv.get("list") or []]
    return out


class ApiError(Exception):
    def __init__(self, status, code, text, **extra):
        super().__init__(text)
        self.status, self.code, self.text, self.extra = status, code, text, extra


class _Log:
    """Where the node's lines go when no terminal is watching (app-serve): a file, kept short."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "a", buffering=1)

    def isatty(self):
        return False

    def write(self, s):
        try:
            if self.f.tell() > 2_000_000:
                self.f.close()
                self.f = open(self.path, "w", buffering=1)
            self.f.write(s)
        except (OSError, ValueError):
            pass

    def flush(self):
        pass


class Control:
    def __init__(self, a, mode):
        self.a, self.mode = a, mode
        self.home = home.Home()
        self.token = secrets.token_hex(24)
        self.port = None
        self.httpd = None
        self.agent = None
        self.thread = None
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.last_error = None
        self.join_pending = None            # {"admit_address", "error"} while waiting to be admitted
        self.download = dict(done_bytes=0, total_bytes=None, running=False, error=None)
        self.chat_job = None
        self.chat_jobs = {}             # session -> the Job being answered (for cancel)
        self.chat_lock = threading.Lock()
        self.out = sys.stdout if mode == "up" else None
        self.settings = dict(SETTINGS)
        self.settings.update({k: v for k, v in (self.home.read(self.home.settings_json) or {}).items() if k in SETTINGS})

    # ================================================================== the node
    def node(self):
        a = self.a
        node = self.home.node()
        if node is None and getattr(a, "insecure", False):
            node = dict(role="coordinator" if not a.coordinator else "worker", network="insecure",
                        name=a.name or home.default_name(), model=a.model or M.default_model_name(),
                        node_port=a.port or home.DEFAULT_NODE_PORT)
        if node is not None and getattr(a, "model", None):
            node = dict(node, model=a.model)
        return node

    def running(self):
        t = self.thread
        return t is not None and t.is_alive()

    def start_node(self):
        """Start serving.  Returns None, or words saying why it cannot."""
        with self.lock:
            if self.running():
                return None
            node = self.node()
            if node is None:
                return "This Mac is not part of a group yet."
            if not node.get("model"):
                return "No model is set. Pass --model, or set GUMI_DEFAULT_MODEL."
            self.home.ensure()
            if self.out is None:
                self.out = _Log(self.home.node_log)
            self.last_error = None
            ag = Agent(self.home, node, self.a, out=self.out, settings=self.settings)
            self.agent = ag

            def run():
                try:
                    ag.rc = ag.run()
                except Exception as e:
                    ag.rc = 1
                    ag.error = str(e)
                    ag.say("stopped because of an error: %s" % e)
                    ag.stop.set()
                    try:
                        ag.shutdown()
                    except Exception:
                        pass
                if ag.rc and not ag.error:
                    ag.error = ag.last_said or "the node stopped (exit %s)" % ag.rc
                if ag.rc:
                    self.last_error = ag.error
            self.thread = threading.Thread(target=run, daemon=True, name="node")
            self.thread.start()
            return None

    def stop_node(self, wait=20.0):
        with self.lock:
            ag, t = self.agent, self.thread
            if ag is None or t is None or not t.is_alive():
                return
            ag.stop.set()
        t.join(wait)

    # ================================================================== status
    def status(self):
        hm = self.home
        node = self.node()
        ag = self.agent if self.running() else None
        mach = home.machine_info()
        minfo = M.find(node.get("model")) if node and node.get("model") else None
        me = dict(device_id=node.get("device") if node else None, name=node.get("name") if node else home.default_name(),
                  role=("coordinator" if node.get("role") == "coordinator" else "worker") if node else None,
                  is_coordinator=bool(node and node.get("role") == "coordinator"), chip=mach["chip"],
                  ram_bytes=mach["mem_total"], offered_bytes=None, used_bytes=0, layers=None, guard_stage=None,
                  guard_reasons=[], awdl="unknown", awdl_helper="unknown", on_ac=None,
                  model_present=bool(minfo and minfo["complete"]))
        cs = None
        if ag is not None:
            me.update(offered_bytes=int(ag.node_budget), used_bytes=sum(s.bytes for s in ag.slots),
                      guard_stage=ag.stage, guard_reasons=list(ag.reasons))
            prim = next((s.layers for s in ag.slots if s.layers), None)
            me["layers"] = list(prim) if prim else None
            if ag.awdl_up is not None:
                me["awdl"] = "up" if ag.awdl_up else "down"
                me["awdl_helper"] = "installed" if ag.awdl_helper else "missing"
            smp = getattr(ag.runner, "last_sample", None) if ag.runner is not None else None
            if smp and ag.guard_kind == "live":
                me["on_ac"] = smp.get("ac")
            if ag.svc is not None:
                try:
                    cs = ag.svc.status()
                except Exception:
                    cs = None
            elif ag.status is not None and time.monotonic() - ag.status_at < 10:
                cs = ag.status
        nodes, plan, last, api, network = [], dict(text=None, missing_bytes=0), None, dict(openai_url=None), None
        warnings = []
        mine = None
        if node:
            network = dict(name=node.get("network"), id=node.get("network"), model=(minfo or {}).get("id"),
                           n_layers=None, members=None, online=None)
        if cs:
            for n in cs.get("nodes", []):
                prim = next((h["layers"] for h in n["held"] if h["role"] == "primary"), None)
                spare = next((h["layers"] for h in n["held"] if h["role"] in ("spare", "standby")), None)
                row = dict(device_id=n["device"], name=n["name"], online=bool(n["connected"]),
                           role="coordinator" if n["role"].startswith("coordinator") else "worker",
                           layers=prim, spare_for=spare, offered_bytes=n.get("mem_offered"), used_bytes=n.get("mem_used"),
                           rtt_ms=n.get("rtt_ms"), awdl={"up": "up", "down": "down"}.get(n.get("awdl"), "unknown"),
                           link=_link_row(n.get("path")), model_files=n.get("model_files"), needs=_needs_row(n.get("needs")),
                           warm=n.get("warm"), last_load=n.get("last_load"), memory=n.get("memory") or [],
                           guard_stage=n.get("stage"), chip=n.get("chip"), health=n.get("health"),
                           last_seen_s=(0 if n["connected"] else
                                        (int(time.time() - n["last_seen"]) if n.get("last_seen") else None)))
                nodes.append(row)
                if me["device_id"] and n["device"] == me["device_id"]:
                    mine = row
                for x in n.get("warnings", []):
                    if "AWDL" in x:
                        warnings.append(dict(code="awdl_up", text="%s: AWDL is up, which roughly halves the speed over "
                                             "Wi-Fi. Install the AWDL helper on that Mac (gumi awdl-helper install) "
                                             "or accept it in Settings." % n["name"]))
                    elif "model files" in x:
                        warnings.append(dict(code="model_missing", text="%s: %s" % (n["name"], x)))
            network.update(n_layers=cs.get("n_layers"), members=len(nodes), online=sum(1 for r in nodes if r["online"]))
            plan = dict(text=cs.get("plan") or cs.get("problem"), missing_bytes=int(cs.get("missing") or 0),
                        link_ms_per_token=cs.get("link_ms_per_token"))
            if plan["missing_bytes"]:
                warnings.append(dict(code="not_enough_memory", text="Not enough memory for the model: %s is missing. "
                                     "Add a Mac, or free memory on one (close large apps, plug it in)." %
                                     home.fmt_gb(plan["missing_bytes"])))
            ls = cs.get("last")
            if ls and ls.get("tokens"):
                last = dict(tokens_per_s=ls.get("tok_s"), n_tokens=ls.get("tokens"), first_token_s=ls.get("first_token_s"),
                            timing=[dict(layers=r["layers"], round_trip_ms=r.get("round_trip_ms"), engine_ms=r.get("engine_ms"),
                                         link_ms=r.get("link_and_framing_ms")) for r in (ls.get("timing") or [])])
            if cs.get("api"):
                api = dict(openai_url="http://%s/v1" % cs["api"])
            if cs.get("secure") is False:
                warnings.append(dict(code="insecure", text="INSECURE MODE: no encryption and no authentication."))
        if minfo and not minfo["complete"]:
            warnings.insert(0, dict(code="model_missing", text="The model %s is not on this Mac yet (%s). Download it "
                                    "(about 23 GB for the default model) or copy the models folder from another Mac."
                                    % (minfo["id"], minfo["why"])))
        if me["awdl"] == "up" and me["awdl_helper"] != "installed" and self.settings.get("awdl") != "leave_on":
            if not any(w["code"] == "awdl_up" and w["text"].startswith(str(me["name"])) for w in warnings):
                warnings.append(dict(code="awdl_up", text="AWDL is up on this Mac, which roughly halves the speed over "
                                     "Wi-Fi. Install the helper (gumi awdl-helper install) or choose to leave it on "
                                     "in Settings."))
        # ---- the state, in one word and one sentence
        busy = bool(cs and cs.get("busy"))
        if node is None:
            state, detail = "not_set_up", "This Mac is not part of a group yet."
            if self.join_pending:
                jp = self.join_pending
                detail = jp.get("error") or ("Waiting for the first Mac to connect here. On the first Mac: "
                                             "gumi admit %s (or Admit in its app)." % jp["admit_address"])
        elif ag is None:
            if self.last_error:
                state, detail = "error", self.last_error
            else:
                state, detail = "stopped", "This Mac's node is stopped."
        elif not ag.ready:
            state, detail = "starting", "Starting ..."
        elif os.path.exists(hm.pause_file):
            state, detail = "paused", "Paused by you: this Mac holds nothing until you resume."
        elif ag.stage >= 3:
            why = [REASON_WORDS.get(r, r) for r in ag.reasons] or ["its owner guard is waiting"]
            state, detail = "ineligible", "Not serving right now because %s." % " and ".join(why)
        elif cs is None:
            state, detail = "waiting_for_peers", "Not connected to the coordinator yet; still trying in both directions."
            if not me["is_coordinator"]:
                warnings.append(dict(code="not_connected", text="This Mac and the coordinator cannot reach each other "
                                     "yet. Is the coordinator's node running? If both Macs block incoming connections, "
                                     "allow them for Python on one."))
        elif cs.get("serving"):
            if mine and mine["layers"]:
                state, detail = "serving", "Serving: %s" % cs.get("plan")
            else:
                state = "standby"
                detail = ("Standing by with a spare copy of layers %d–%d." % tuple(mine["spare_for"])
                          if mine and mine["spare_for"] else "Connected. The current layout does not need this Mac.")
        elif cs.get("building"):
            state, detail = "loading", "Loading the model's layers ..."
        else:
            first = (cs.get("problem") or "starting").split("\n")[0]
            state, detail = "waiting_for_peers", ("Waiting for the other Macs." if first == "starting" else first)
        with self.lock:
            dl = dict(self.download)
        self._download_progress(dl, minfo)
        return dict(version=VERSION, state=state, state_detail=detail, me=me, network=network, nodes=nodes, plan=plan,
                    last_answer=last, api=api, warnings=warnings, busy=busy, model_download=dl,
                    conversations=_conv_row((cs or {}).get("conversations")),
                    replans=(cs or {}).get("replans"), health_limits=(cs or {}).get("health"),
                    proposal=(cs or {}).get("proposal"), shards=(cs or {}).get("shards"),
                    hints=[dict(code=h.get("kind"), text=h.get("text")) for h in (cs or {}).get("hints") or []],
                    join_pending=self.join_pending, settings=dict(self.settings))

    # ================================================================== actions
    def do_init(self, b):
        from . import enrol
        if self.home.node():
            raise ApiError(409, "already_set_up", "This Mac is already part of a gumi.")
        mname = b.get("model") or getattr(self.a, "model", None) or M.default_model_name()
        if not mname:
            raise ApiError(400, "no_model", "No model is set (TARGET_MODEL in models.env).")
        try:
            enrol.init(self.home, b.get("name"), None, mname, getattr(self.a, "port", None),
                       getattr(self.a, "enrol_port", None))
            inv = enrol.new_invite(self.home)
        except enrol.EnrolError as e:
            raise ApiError(400, "init_failed", str(e))
        err = self.start_node()
        end = time.monotonic() + 20.0           # the invite is usable once the enrolment service listens
        while err is None and self.running() and not self.agent.ready and time.monotonic() < end:
            time.sleep(0.05)
        return dict(invite=inv, expires_s=enrol.DEFAULT_TTL, started=err is None and self.running())

    def do_invite(self, b):
        from . import enrol
        try:
            return dict(invite=enrol.new_invite(self.home), expires_s=enrol.DEFAULT_TTL)
        except enrol.EnrolError as e:
            raise ApiError(403, "not_coordinator", str(e))

    def do_join(self, b):
        from . import enrol
        inv = b.get("invite")
        if not isinstance(inv, str) or not inv.strip():
            raise ApiError(400, "bad_request", "`invite` is missing.")
        if self.join_pending and not self.join_pending.get("error"):
            raise ApiError(409, "join_pending", "A join is already waiting to be admitted.",
                           admit_address=self.join_pending["admit_address"])
        port = getattr(self.a, "port", None)
        try:
            enrol.join(self.home, inv, b.get("name"), b.get("model"), port, fallback=False)
        except enrol.Unreachable as e:
            addr = "%s:%d" % (home.local_addresses()[0], e.node_port)
            self.join_pending = dict(admit_address=addr, error=None)

            def wait():
                try:
                    enrol.join(self.home, inv, b.get("name"), b.get("model"), e.node_port, listen=True,
                               wait_s=float(b.get("wait_s") or 600), say=lambda s: None)
                    self.join_pending = None
                    self.start_node()
                except Exception as x:
                    self.join_pending = dict(admit_address=addr, error=str(x))
            threading.Thread(target=wait, daemon=True).start()
            raise ApiError(503, "founder_unreachable",
                           "%s Its firewall may block incoming connections. This Mac is now waiting for the first Mac "
                           "to connect here instead: on the first Mac choose Admit (or run gumi admit %s). This "
                           "page continues by itself when that is done." % (e, addr), admit_address=addr)
        except enrol.EnrolError as e:
            raise ApiError(400, "join_failed", str(e))
        self.join_pending = None
        err = self.start_node()
        return dict(joined=True, started=err is None, network=self.home.node().get("network"))

    def do_admit(self, b):
        from . import enrol
        try:
            return dict(device_id=enrol.admit(self.home, str(b.get("address") or "")))
        except enrol.EnrolError as e:
            raise ApiError(400, "admit_failed", str(e))

    def do_start(self, b):
        err = self.start_node()
        if err:
            raise ApiError(409, "cannot_start", err)
        return dict(started=True)

    def do_stop(self, b):
        self.stop_node()
        self.last_error = None
        return dict(stopped=True)

    def do_pause(self, b):
        self.home.ensure()
        open(self.home.pause_file, "a").close()
        return dict(paused=True)

    def do_resume(self, b):
        try:
            os.unlink(self.home.pause_file)
        except OSError:
            pass
        return dict(paused=False)

    def do_settings(self, b):
        new = dict(self.settings)
        for k, v in b.items():
            if k not in SETTINGS:
                raise ApiError(400, "bad_setting", "unknown setting %r" % k)
            new[k] = v
        ok = (new["max_memory_bytes"] is None or (isinstance(new["max_memory_bytes"], (int, float)) and new["max_memory_bytes"] > 0)) \
            and new["awdl"] in ("off_while_serving", "leave_on") and isinstance(new["api_port"], int) and 0 < new["api_port"] < 65536 \
            and (new["quiet_hours"] is None or (isinstance(new["quiet_hours"], list) and len(new["quiet_hours"]) == 2
                                                 and all(isinstance(x, int) and 0 <= x <= 24 for x in new["quiet_hours"])))
        if not ok:
            raise ApiError(400, "bad_setting", "a setting has a value that is not allowed")
        for k in ("ac_only", "api_enabled", "start_at_login", "think", "smooth"):
            new[k] = bool(new[k])
        changed = [k for k in new if new[k] != self.settings.get(k)]
        self.settings = new
        self.home.write(self.home.settings_json, new)
        ag = self.agent if self.running() else None
        if ag is not None:
            ag.apply_settings(new)
        return dict(settings=new, changed=changed, applied_live=[k for k in changed if k in LIVE],
                    needs_restart=[k for k in changed if k in RESTART and ag is not None])

    def do_devices(self):
        from .cli import _founder, _ago
        try:
            f, node = _founder(self.home)
        except Exception as e:
            raise ApiError(403, "not_coordinator", str(e))
        devs, roles, peers = f.devices(), f.roles(), self.home.peers()
        st = self.status()
        on = {n["device_id"] for n in st["nodes"] if n["online"]}
        return dict(devices=[dict(device_id=d, name=v.get("name"), revoked=bool(v.get("revoked")),
                                  roles=["worker"] + roles.get(d, []), online=d in on, is_me=d == node.get("device"),
                                  enrolled=v.get("enrolled"), last_seen=(peers.get(d) or {}).get("last_seen"))
                             for d, v in sorted(devs.items())])

    def do_revoke(self, b):
        from .cli import _founder
        try:
            f, node = _founder(self.home)
        except Exception as e:
            raise ApiError(403, "not_coordinator", str(e))
        dev = str(b.get("device_id") or "")
        if dev in (node.get("device"), node.get("name")):
            raise ApiError(400, "is_coordinator", "That is this Mac, the coordinator: revoking it would end the network.")
        try:
            dev = f.revoke(dev)
        except Exception as e:
            raise ApiError(400, "revoke_failed", str(e))
        peers = self.home.peers()
        if dev in peers:
            peers[dev]["revoked"] = True
            self.home.save_peers(peers)
        return dict(revoked=dev)

    # ---- model download (only ever on an explicit request)
    def _download_progress(self, dl, minfo):
        d = dl.pop("dest", None)
        if d and os.path.isdir(d):
            n = 0
            for root, _, files in os.walk(d):
                for f in files:
                    try:
                        n += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            dl["done_bytes"] = n

    def do_download(self, b):
        node = self.node()
        name = (node or {}).get("model") or M.default_model_name()
        if not name or M.is_standin(name):
            raise ApiError(400, "nothing_to_download", "There is no model to download.")
        info = M.find(name)
        if info["complete"]:
            raise ApiError(409, "already_present", "The model is already on this Mac.")
        # what to fetch: everything (default), {"layers": [a, b]}, or {"for_plan": true} = the layers the
        # plan gives this Mac.  Asking this endpoint IS the owner's yes: nothing downloads without it.
        b = b or {}
        extra = []
        if b.get("layers") is not None:
            ly = b["layers"]
            if not (isinstance(ly, list) and len(ly) == 2 and all(isinstance(x, int) for x in ly) and 0 <= ly[0] < ly[1]):
                raise ApiError(400, "bad_request", "`layers` must be [first, end].")
            extra = ["--for-layers", "%d:%d" % (ly[0], ly[1])]
        elif b.get("for_plan"):
            extra = ["--for-plan"]
        with self.lock:
            if self.download["running"]:
                return dict(started=False, running=True)
            dest = os.path.join(home.models_dir(), os.path.basename(name.rstrip("/")))
            self.download = dict(done_bytes=0, total_bytes=None, running=True, error=None, dest=dest)

        def run():
            err = None
            try:
                p = subprocess.Popen([sys.executable, "-m", "guminode", "get-model", name, "--yes"] + extra,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     env=dict(home.child_env(), GUMI_FETCH_TOTAL="1"))
                self._dl_proc = p
                for line in p.stdout:
                    if line.startswith("TOTAL "):
                        with self.lock:
                            self.download["total_bytes"] = int(line.split()[1])
                rc = p.wait()
                if rc != 0:
                    tail = (p.stderr.read() or "").strip().splitlines()
                    err = tail[-1] if tail else "the download stopped (exit %d)" % rc
            except Exception as e:
                err = str(e)
            with self.lock:
                self.download.update(running=False, error=err)
        threading.Thread(target=run, daemon=True).start()
        return dict(started=True, running=True)

    # ---- chat for the built-in pane
    def chat_events(self, b):
        """Yields dicts for the SSE stream.  Uses the coordinator's generation path (and its
        prefix re-use) directly on the coordinator Mac, through the node port elsewhere."""
        msgs = b.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ApiError(400, "bad_request", "`messages` must be a non-empty list.")
        opts = {}
        for k, lo, hi in (("max_tokens", 1, 1 << 20), ("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0)):
            if b.get(k) is not None:
                if not isinstance(b[k], (int, float)) or not lo <= b[k] <= hi:
                    raise ApiError(400, "bad_request", "`%s` is out of range." % k)
                opts[k] = b[k]
        opts.setdefault("max_tokens", 1024)
        opts.setdefault("temperature", 0.7)
        opts.setdefault("top_p", 0.95)
        if b.get("think") is not None:
            opts["thinking"] = bool(b["think"])
        elif self.settings.get("think"):
            opts["thinking"] = True
        ag = self.agent if self.running() else None
        if ag is None:
            raise ApiError(503, "not_running", "This Mac's node is not running.")
        # the conversation: `session` in the body (any string; the page makes one per chat pane),
        # else one shared by everything that comes through this control server without naming one
        session = "pane:" + str(b.get("session") if b.get("session") not in (None, "") else "default")[:160]
        keep = ("finish", "prompt_tokens", "completion_tokens", "reused_tokens", "first_token_s", "tok_s", "recoveries", "timing")
        if ag.svc is not None:
            from .service import Busy
            try:
                job = ag.svc.chat(msgs, opts, session=session)
            except Busy as e:
                raise ApiError(429, "busy", str(e))
            except ValueError as e:
                raise ApiError(400, "bad_request", str(e))
            self.chat_job = job
            with self.chat_lock:
                self.chat_jobs[session] = job

            def gen():
                try:
                    for kind, data in job.events():
                        if kind == "text":
                            yield {"delta": data}
                        elif kind == "note":
                            yield {"note": data}
                        elif kind == "error":
                            yield {"error": {"code": "gumi_unavailable", "text": data}}
                        elif kind == "done":
                            yield {"done": True, "stats": {k: data.get(k) for k in keep}}
                finally:
                    job.cancel.set()
                    with self.chat_lock:
                        if self.chat_jobs.get(session) is job:
                            del self.chat_jobs[session]
            return gen()
        from . import client

        def gen2():
            try:
                for h in client.request(dict(opts, op="chat", messages=msgs, session=session), self.home, timeout=5.0):
                    t = h.get("t")
                    if t == "piece":
                        yield {"delta": h["text"]}
                    elif t == "note":
                        yield {"note": h["text"]}
                    elif t == "error":
                        yield {"error": {"code": "gumi_unavailable", "text": h.get("message")}}
                    elif t == "done":
                        yield {"done": True, "stats": {k: h.get(k) for k in keep}}
            except client.ClientError as e:
                yield {"error": {"code": "coordinator_unreachable", "text": str(e)}}
        return gen2()

    def do_chat_cancel(self, b):
        """With `session`: that conversation's answer.  Without: every answer started through
        this control server (what the single chat pane of the first beta did)."""
        b = b or {}
        with self.chat_lock:
            if b.get("session") is not None:
                jobs = [self.chat_jobs.get("pane:" + str(b["session"])[:160])]
            else:
                jobs = list(self.chat_jobs.values())
        jobs = [j for j in jobs if j is not None]
        for j in jobs:
            j.cancel.set()
        return dict(cancelled=bool(jobs))

    # ================================================================== HTTP
    def serve(self):
        ctl = self
        want = getattr(self.a, "control_port", None) or DEFAULT_PORT
        POSTS = {"/api/init": self.do_init, "/api/invite": self.do_invite, "/api/join": self.do_join,
                 "/api/admit": self.do_admit, "/api/start": self.do_start, "/api/stop": self.do_stop,
                 "/api/pause": self.do_pause, "/api/resume": self.do_resume, "/api/settings": self.do_settings,
                 "/api/revoke": self.do_revoke, "/api/model/download": self.do_download,
                 "/api/chat/cancel": self.do_chat_cancel}

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "gumi-control"

            def log_message(self, *a):
                pass

            def _send(self, status, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                if ctype.startswith("text/html"):
                    self.send_header("Content-Security-Policy",
                                     "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                     "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
                                     "frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(data)

            def _err(self, status, code, text, **extra):
                self._send(status, {"error": dict(extra, code=code, text=text)})

            def _guard(self, api):
                """Host, Origin and (for /api/) the token.  True if the request may go on."""
                port = ctl.port
                own = ("127.0.0.1:%d" % port, "localhost:%d" % port)
                if self.headers.get("Host", "") not in own:
                    self._err(403, "bad_host", "this server answers only as 127.0.0.1:%d or localhost:%d" % (port, port))
                    return False
                origin = self.headers.get("Origin")
                if origin is not None and origin not in tuple("http://" + h for h in own):
                    self._err(403, "cross_origin", "requests from other origins are refused")
                    return False
                if api:
                    got = self.headers.get("X-Gumi-Token", "")
                    if not hmac.compare_digest(got.encode(), ctl.token.encode()):
                        self._err(401, "bad_token", "missing or wrong X-Gumi-Token")
                        return False
                return True

            def do_OPTIONS(self):               # a preflight: never answered with CORS headers
                self._err(403, "cross_origin", "requests from other origins are refused")

            def do_GET(self):
                path = self.path.split("?")[0]
                api = path.startswith("/api/")
                if not self._guard(api):
                    return
                try:
                    if path in ("/", "/index.html"):
                        with open(os.path.join(home.HERE, "dashboard.html"), "rb") as f:
                            return self._send(200, f.read(), "text/html; charset=utf-8")
                    if path == "/api/status":
                        return self._send(200, ctl.status())
                    if path == "/api/settings":
                        return self._send(200, dict(settings=ctl.settings, live=list(LIVE), need_restart=list(RESTART)))
                    if path == "/api/devices":
                        return self._send(200, ctl.do_devices())
                    if path == "/api/events":
                        return self._events()
                    self._err(404, "not_found", "no such path")
                except ApiError as e:
                    self._err(e.status, e.code, e.text, **e.extra)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True

            def _sse_head(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            def _events(self):
                self._sse_head()
                last, beat = None, time.monotonic()
                try:
                    while not ctl.quit.is_set():
                        cur = json.dumps(ctl.status(), sort_keys=True)
                        if cur != last:
                            last = cur
                            self.wfile.write(b"event: status\ndata: " + cur.encode() + b"\n\n")
                            self.wfile.flush()
                            beat = time.monotonic()
                        elif time.monotonic() - beat >= 15.0:
                            self.wfile.write(b": still here\n\n")
                            self.wfile.flush()
                            beat = time.monotonic()
                        time.sleep(0.5)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_POST(self):
                path = self.path.split("?")[0]
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                raw = self.rfile.read(n) if 0 < n <= 8 * 1024 * 1024 else b""
                if not self._guard(True):
                    return
                if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                    return self._err(415, "json_only", "POST bodies must be JSON with Content-Type: application/json")
                try:
                    try:
                        body = json.loads(raw or b"{}")
                    except ValueError:
                        raise ApiError(400, "bad_json", "the body is not valid JSON")
                    if not isinstance(body, dict):
                        raise ApiError(400, "bad_json", "the body must be a JSON object")
                    if path == "/api/chat":
                        return self._chat(body)
                    fn = POSTS.get(path)
                    if fn is None:
                        raise ApiError(404, "not_found", "no such path")
                    self._send(200, fn(body))
                except ApiError as e:
                    self._err(e.status, e.code, e.text, **e.extra)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                except Exception as e:
                    self._err(500, "internal", str(e))

            def _chat(self, body):
                gen = ctl.chat_events(body)             # ApiError before any byte is sent
                self._sse_head()
                try:
                    for ev in gen:
                        self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    gen.close()                         # the page went away: stop generating for it

        class Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        for p in list(range(want, want + 50)) + [0]:
            try:
                self.httpd = Srv(("127.0.0.1", p), H)
                break
            except OSError:
                continue
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True, name="control").start()
        self.home.ensure()
        tmp = self.home.control_json + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(dict(port=self.port, token=self.token, pid=os.getpid(), version=VERSION), f)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.home.control_json)

    def close(self):
        try:
            os.unlink(self.home.control_json)
        except OSError:
            pass
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass


def _watch_parent(ctl):
    """app-serve --foreground: leave when the app that started us is gone.  The parent's pid
    changing is the sign everywhere; a closed stdin counts only when stdin is a pipe (the app
    may equally give us /dev/null, which reads as closed from the start)."""
    ppid = os.getppid()

    def pid_loop():
        while not ctl.quit.wait(1.0):
            if os.getppid() != ppid:
                ctl.quit.set()
    threading.Thread(target=pid_loop, daemon=True).start()
    try:
        if stat.S_ISFIFO(os.fstat(0).st_mode):
            def stdin_loop():
                try:
                    while os.read(0, 4096):
                        pass
                except OSError:
                    pass
                ctl.quit.set()
            threading.Thread(target=stdin_loop, daemon=True).start()
    except OSError:
        pass


def run(a, mode):
    """mode "up": the node in the foreground of a terminal (exits if the node cannot start).
    mode "app": the control server first, the node if this Mac is set up; stays up either way."""
    ctl = Control(a, mode)
    hm = ctl.home
    if mode == "up":
        node = ctl.node()
        if node is None:
            print("This Mac is not part of a group yet.\n  First Mac:   gumi init\n  Other Macs:  gumi join <invite>")
            return 2
        if not node.get("model"):
            print("No model is set. Pass --model, or set GUMI_DEFAULT_MODEL.")
            return 2
    pid = hm.lock()
    if pid is not None:
        print("A node is already running on this Mac%s (state folder %s).\nStop it with Ctrl-C in its Terminal "
              "window%s before starting another." % (" (pid %d)" % pid if pid else "", hm.dir,
                                                    ", or `kill %d`," % pid if pid else ""))
        return 5
    if hm.read(hm.up_json):                     # removed on every orderly stop
        print("Last time, Gumi stopped unexpectedly here. If it keeps happening, try:  gumi up --no-native\n"
              "(the owner guard then only uses command-line readings), or  gumi up --no-guard --budget-gb N\n"
              "Logs: %s" % hm.run)
        try:
            os.unlink(hm.up_json)
        except OSError:
            pass
    try:                                        # debugging aid: `kill -USR2 <pid>` writes every thread's stack
        import faulthandler
        ctl._stacks = open(os.path.join(hm.run, "stacks.log"), "w")
        faulthandler.register(signal.SIGUSR2, file=ctl._stacks, all_threads=True)
    except Exception:
        pass
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: ctl.quit.set())
    rc = 0
    try:
        if not getattr(a, "no_control", False):
            ctl.serve()
        if mode == "app":
            print("CONTROL " + json.dumps({"port": ctl.port, "token": ctl.token}), flush=True)
            if getattr(a, "foreground", False):
                _watch_parent(ctl)
            if not getattr(a, "no_start", False) and ctl.node() is not None:
                ctl.start_node()
            while not ctl.quit.wait(0.5):
                pass
        else:
            ctl.start_node()
            while not ctl.quit.wait(0.25):
                if not ctl.running():                    # the node ended by itself (it said why)
                    rc = ctl.agent.rc or 0
                    break
        ctl.stop_node()
    finally:
        ctl.close()
    return rc
