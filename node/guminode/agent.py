"""`gumi up`: this Mac's node, in the foreground.

    node agent (this process)
      owner guard          decides whether the Mac may serve and how much memory it offers
      slot 0, slot 1       two worker processes (guminode.worker), children of this process;
                           slot 0 holds this Mac's slice, slot 1 a spare/standby copy of
                           another Mac's slice when the planner finds memory left over
      coordinator service  only on the Mac that ran `gumi init` (guminode.service + the
                           enrolment service + the OpenAI-compatible endpoint)

Ctrl-C: the workers say goodbye to the coordinator (which moves their layers elsewhere if it
can), every child is stopped, nothing is left running.  If this process dies without that, the
children notice their stdin closing and exit by themselves.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time

from . import home, model as M, netio
from .terminal import clean
from .home import fmt_gb

home.add_paths()
from gumichain import supervised as SV                    # noqa: E402

STAGE_WORDS = ("serving", "no new work", "handing off", "unloaded", "stopped")


class FixedSampler:
    """The injectable "always eligible" source for the guard: mains power, awake, a fixed
    memory budget.  Used on machines that are not Macs, with --no-guard, and by the tests.
    The owner's pause and quit files are honoured, so back-off can still be exercised."""

    def __init__(self, budget_fn, headroom, pause_file, quit_file):
        self.budget_fn, self.headroom = budget_fn, headroom
        self.pause_file, self.quit_file = pause_file, quit_file
        self.slice_bytes = 0
        self.first = True

    def sample(self, wall, mono):
        b = int(self.budget_fn())
        s = dict(t=wall, ac=True, batt_pct=100.0, lid_closed=False, ext_displays=1, net_up=True, mem=1,
                 mem_total=max(4 * (b + self.headroom), 1 << 30), mem_free=max(0, b - self.slice_bytes) + self.headroom,
                 mem_reclaimable=0, slice_bytes=self.slice_bytes, route_wifi=False,
                 paused=os.path.exists(self.pause_file), quit=os.path.exists(self.quit_file))
        lt = time.localtime()
        s["local_min"] = lt.tm_hour * 60 + lt.tm_min
        if self.first:
            s["since_wake_s"] = 1e6
            self.first = False
        return s


def fixed_guard_config(GuardConfig, headroom, tick):
    return GuardConfig(settle_after_wake_s=0.0, owner_headroom_bytes=headroom, owner_headroom_frac=0.0,
                       max_slice_frac=1.0, budget_quantum_bytes=1, budget_shrink_deadband_bytes=0,
                       budget_grow_hold_s=0.0, budget_grow_min_bytes=1, budget_grow_frac=0.0, min_slice_bytes=1,
                       floor_clear_margin_frac=0.0, exit_after_unloaded_s=0.0,
                       dwell_s={"1": tick, "2": tick, "3": tick, "4": tick}, awdl="leave_on")


class Slot(SV.Supervisor):
    """One worker child under the shared guard (see gumichain.supervised.Supervisor)."""

    def __init__(self, agent, slot, worker_args, runner):
        super().__init__(worker_args, runner, log=None, python=sys.executable)
        self.agent, self.slot = agent, slot
        self.layers, self.bytes, self.load_s = None, 0, None
        self.link = (False, None, "starting")

    def start_child(self):
        cmd = [self.python, "-X", "faulthandler", "-m", "guminode.worker"] + self.args + ["--ctl-stdin", "--start-unloaded"]
        if self.port is not None:           # a restart keeps the port the coordinator knows
            i = cmd.index("--port")
            cmd[i + 1] = str(self.port)
        self.ready.clear()
        errlog = open(os.path.join(self.agent.home.run, "worker-%d.log" % self.slot), "ab", buffering=0)
        start = errlog.seek(0, os.SEEK_END)
        box = self.agent.sandbox
        if box:
            cmd = box.wrap(cmd)             # sandbox-exec becomes the worker: same process id
        self.child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errlog,
                                      env=home.child_env(box.env() if box else None),
                                      cwd=self.agent.home.run)
        # (no preexec_fn: this process has many threads, and code run between fork and exec can
        # deadlock on a lock another thread held.  The worker arranges its own death-with-parent.)
        errlog.close()
        threading.Thread(target=self._reader, args=(self.child,), daemon=True).start()
        end = time.time() + 60
        while not self.ready.wait(0.1) and time.time() < end:
            code = self.child.poll()
            if code is not None and not self.ready.wait(0.5):
                log = os.path.join(self.agent.home.run, "worker-%d.log" % self.slot)
                with open(log, "rb") as f:
                    f.seek(start)
                    said = f.read()[-4000:].decode(errors="replace").strip()
                # what it wrote can hold addresses and file names, and this message ends up in this Mac's log:
                # only the kind of error, unless the owner asked for more
                why = ", ".join(x for x in (home.how_it_ended(code), home.error_kind(said)) if x)
                if getattr(self.agent.a, "debug", False):
                    raise RuntimeError("the worker process stopped while starting: %s\n%s\n(from %s)" % (why, said[-1500:], log))
                raise RuntimeError("the worker process stopped while starting: %s (what it wrote is in %s; "
                                   "gumi up --debug shows it here)" % (why, log))
        if not self.ready.is_set():
            raise RuntimeError("the worker process did not start (see %s/worker-%d.log)" % (self.agent.home.run, self.slot))
        self.layers, self.bytes = None, 0
        self.send("pause_intake")           # nothing new until the guard says so
        self.agent.child_started(self)

    def _from_child(self, d):
        ev = d.get("ev")
        if ev == "slice_bytes":
            self.agent.set_slot_bytes(self, d.get("bytes") or 0)
            return
        if ev == "slice":
            self.layers, self.load_s = d.get("layers"), d.get("load_s")
            self.agent.set_slot_bytes(self, d.get("bytes") or 0)
            return
        if ev == "link":
            self.link = (bool(d.get("up")), d.get("dir"), d.get("why"))
            self.agent.link_changed(self)
            return
        if ev == "status":
            self.agent.got_status(d.get("data"))
            return
        if ev == "load_refused":
            return
        super()._from_child(d)

    def _report(self):
        self.send("report", stage=self.stage, budget=self.agent.slot_budget(self), risk=self.risk,
                  safe_now=self.safe_now, gpu_op_max_ms=self.gpu_op_max_ms)


class Agent:
    def __init__(self, hm, node, a, out=None, settings=None):
        self.home, self.node, self.a = hm, node, a
        self.settings = dict(settings or {})
        self.ready = False
        self.last_said = None
        self.rc = None
        self.error = None
        self.out = out or sys.stdout
        self.tty = self.out.isatty()
        self.plock = threading.Lock()
        self.stop = threading.Event()
        self.is_coord = node.get("role") == "coordinator"
        self.slots = []
        self.node_budget = 0
        self.stage = 3
        self.reasons = []
        self.guard_kind = "off"
        self.svc = None
        self.api = None
        self.founder_svc = None
        self.status = None
        self.status_at = -1e9
        self.awdl_up = None
        self.awdl_helper = False
        self.awdl_hint_done = False
        self.line = ""
        self.last_line = ""
        self.model = None
        self.runner = None
        self.sandbox = None
        self.info_lock = threading.Lock()
        self.ifaces = []
        self.look_ifaces()
        try:
            from . import links
            self.hw_ports = links.hardware_kinds()
        except Exception:
            self.hw_ports = []
        self._hints_said = set()

    # ---- printing: lines above, one status line that is rewritten
    def say(self, text):
        text = clean(text)
        self.last_said = text
        with self.plock:
            if self.tty and self.line:
                self.out.write("\r\033[K")
            self.out.write(time.strftime("%H:%M:%S ") + text.replace("\n", "\n         ") + "\n")
            if self.tty and self.line:
                self.out.write(self.line)
            self.out.flush()

    def show(self, line):
        line = clean(line)
        with self.plock:
            if self.tty:
                self.line = line[:max(20, (os.get_terminal_size().columns if self.tty else 200) - 1)]
                self.out.write("\r\033[K" + self.line)
                self.out.flush()
            elif line != self.last_line:
                self.last_line = line
                self.out.write("         status: " + line + "\n")
                self.out.flush()

    # ---- slots
    def slot_budget(self, slot):
        others = sum(s.bytes for s in self.slots if s is not slot)
        return max(0, int(self.node_budget) - others)

    def set_slot_bytes(self, slot, n):
        slot.bytes = int(n)
        self.runner.set_slice_bytes(sum(s.bytes for s in self.slots))
        for s in self.slots:
            if s is not slot:
                s._report()

    def child_started(self, slot):
        self.push_info(only=slot)
        slot._report()

    def link_changed(self, slot):
        if slot.slot != 0:
            return
        up, direction, why = slot.link
        if self.is_coord:
            return
        if up:
            self.say("connected to the coordinator (%s)" % (
                "this Mac dialled out" if direction == "out" else "the coordinator dialled in"))
        elif why and why != "starting":
            self.say("not connected to the coordinator: %s. Trying again; the coordinator is trying to reach "
                     "this Mac too." % why)

    def got_status(self, data):
        if not isinstance(data, dict):
            return
        self.status, self.status_at = data, time.monotonic()
        try:
            self.home.write(self.home.status_json, dict(data, received=time.time()))
        except OSError:
            pass

    def node_info(self):
        m = self.model
        ports = {str(s.slot): s.port for s in self.slots if s.port}
        return dict(name=self.node.get("name"), node_budget=int(self.node_budget), reasons=list(self.reasons),
                    has_model=bool(m["complete"] or m.get("usable")), model_complete=bool(m["complete"]),
                    model_have=None if m["complete"] else m.get("have"),
                    model_id=m["id"], model_fp=m["fp"], model_why=m["why"],
                    awdl_up=self.awdl_up, awdl_helper=self.awdl_helper, addrs=self.addrs(), ifaces=self.ifaces,
                    ports=ports, guard=self.guard_kind, version=1, hw_ports=self.hw_ports, **home.machine_info())

    def say_needs(self):
        """The coordinator worked out a plan that needs weight files this Mac does not have: say
        so once, with the size.  Nothing is downloaded until the owner says yes."""
        st = None
        if self.svc is not None:
            p = self.svc.proposal
            need = ((p or {}).get("needs") or {}).get(self.svc.local_device) if self.svc.chain is None else None
        else:
            st = self.status if time.monotonic() - self.status_at < 10 else None
            me = self.node.get("device")
            need = next((n.get("needs") for n in (st or {}).get("nodes", []) if n.get("device") == me), None)
        key = (tuple(need["layers"]), tuple(need["missing_files"])) if need and need.get("missing_files") else None
        if key == getattr(self, "_need_said", None):
            return
        self._need_said = key
        if key is None:
            return
        self.say("This Mac needs %d more weight file%s for layers %d–%d (%s): %s.\n"
                 "Download them with:  gumi get-model --for-plan   (in another Terminal window; it shows the size "
                 "again and asks before it starts)" % (
                     len(need["missing_files"]), "" if len(need["missing_files"]) == 1 else "s", need["layers"][0],
                     need["layers"][1], ", ".join(need["missing_files"]), fmt_gb(need["missing_bytes"])))

    def look_model(self):
        """Weight files may arrive while the node runs (gumi get-model in another window).
        More files of a model this Mac already had part of: tell the coordinator.  The first
        files of a model it had nothing of: the worker processes are started again, now with
        the model."""
        m = M.find(self.node.get("model"))
        old = self.model
        if (m["complete"], m.get("usable"), (m.get("have") or {}).get("present")) == (
                old["complete"], old.get("usable"), (old.get("have") or {}).get("present")):
            return
        self.model = m
        usable = m["complete"] or m.get("usable")
        if (m.get("path"), bool(usable)) != self._model_key and usable:
            self._model_key = (m.get("path"), True)
            layout = M.layout(m["path"])
            lf = os.path.join(self.home.run, "layout.json")
            self.home.write(lf, layout.as_dict())
            self.say("Model files arrived (%s). Starting this Mac's workers again with them." % (
                "the whole model" if m["complete"] else m["why"]))
            if self.sandbox and m["kind"] != "standin":
                self.sandbox.model = m["path"]               # the new process may read the new files
            for s in self.slots:
                drop = False
                args = []
                for x in s.args:                             # the old engine/layout options go, the new ones come
                    if x in ("--layout", "--engine", "--engine-module", "--model"):
                        drop = True
                        continue
                    if drop:
                        drop = False
                        continue
                    args.append(x)
                s.args = args + ["--layout", lf] + M.engine_args(m)
                s.quiet_restart = True
                try:
                    s.child.kill()
                except Exception:
                    pass
            return
        self.say("More model files are here now (%s)." % ("the whole model" if m["complete"] else m["why"]))
        self.push_info()

    def look_ifaces(self):
        """Every interface address with a guess at its kind (links.py).  -> True if it changed."""
        from . import links
        new = links.interfaces(self.home)
        if new != self.ifaces:
            self.ifaces = new
            return True
        return False

    def addrs(self):
        mine = [i["addr"] for i in self.ifaces if i.get("kind") != "loopback"]
        return mine or home.local_addresses()

    def push_info(self, only=None):
        with self.info_lock:
            info = self.node_info()
            for s in ([only] if only is not None else self.slots):
                s.send("node_info", **info)

    # ---- settings (from the control server; see control.py).  The guard reads its config on
    # every sample, so these take effect within a second.
    def apply_settings(self, s):
        self.settings = dict(s or {})
        r = self.runner
        if r is None:
            return
        cfg = r.cfg
        if self.guard_kind == "live":                       # macOS only, UNTESTED
            cap = s.get("max_memory_bytes")
            base = getattr(self, "_base_frac", cfg.max_slice_frac)
            cfg.max_slice_frac = min(1.0, cap / max(1, home.phys_ram())) if cap else base
            if s.get("ac_only") is not None:
                cfg.require_mains = bool(s["ac_only"])
            if s.get("awdl") in ("off_while_serving", "leave_on") and self.a.awdl != "leave-on":
                cfg.awdl = s["awdl"]
        q = s.get("quiet_hours")
        if q and len(q) == 2 and q[0] != q[1]:
            a, b = int(q[0]) * 60, int(q[1]) * 60
            cfg.quiet_hours = [[a, b]] if a < b else [[a, 1440], [0, b]]
        elif "quiet_hours" in s:
            cfg.quiet_hours = []
        if self.svc is not None and s.get("think") is not None:
            self.svc.think_default = bool(s["think"])

    # ---- guard events (subscribed before the slots, so the numbers are fresh when they report)
    def on_guard(self, e):
        k, d = e.kind, e.data
        changed = False
        if k == "budget":
            self.node_budget = d.get("bytes") or 0
            changed = True
        elif k == "stage":
            self.stage = d["n"]
        elif k == "ineligible":
            self.reasons = list(d.get("reasons") or [])
            changed = True
        elif k == "eligible":
            self.reasons = []
            changed = True
        if changed and self.slots:
            threading.Thread(target=self.push_info, daemon=True).start()

    # ---- AWDL (macOS only; on other systems awdl_is_up() is None and nothing is shown)
    def look_awdl(self):
        fake = os.environ.get("GUMI_TEST_AWDL")           # TEST ONLY: up | down
        if fake:
            up, helper = fake == "up", os.environ.get("GUMI_TEST_AWDL_HELPER") == "1"
        else:
            from guard import awdl
            up = awdl.awdl_is_up()
            helper = awdl.HelperClient(self.runner.cfg.awdl_helper_socket).available()
        if (up, helper) != (self.awdl_up, self.awdl_helper):
            self.awdl_up, self.awdl_helper = up, helper
            if self.slots:
                self.push_info()
        if up and not helper and not self.awdl_hint_done and self.a.awdl != "leave-on":
            self.awdl_hint_done = True
            self.say("AWDL (AirDrop/AirPlay radio) is up on this Mac: over Wi-Fi it roughly halves the group's "
                     "speed. Fix: `gumi awdl-helper install` (turns it off only while serving), or pass "
                     "`--awdl leave-on` to silence this.")

    # ---- the status line
    def status_text(self):
        parts = []
        g = "guard: %s" % STAGE_WORDS[min(self.stage, 4)]
        if self.stage > 0 and self.reasons:
            g += " (%s)" % ", ".join(self.reasons)
        if self.guard_kind != "live":
            g += " [%s]" % self.guard_kind
        parts.append(g)
        parts.append("offers %s" % fmt_gb(self.node_budget))
        held = [s for s in self.slots if s.layers]
        if held:
            parts.append("holds " + " + ".join("layers %d–%d (%s)" % (s.layers[0], s.layers[1], fmt_gb(s.bytes)) for s in held))
        else:
            parts.append("holds no layers" if self.model["complete"] else "NO MODEL FILES")
        if self.is_coord and self.svc is not None:
            st = self.svc
            n = len({d for (d, s), l in list(st.links.items()) if s == 0 and l.ready()})
            parts.append("%d Mac%s connected" % (n, "" if n == 1 else "s"))
            if st.chain is not None:
                n_act = st.n_active
                parts.append(("answering %d at once" % n_act if n_act > 1 else "busy") if n_act else "ready")
            else:
                parts.append("NOT SERVING")
            if st.last_stats and st.last_stats.get("tok_s"):
                parts.append("last answer %.1f tok/s" % st.last_stats["tok_s"])
        else:
            up, direction, why = self.slots[0].link if self.slots else (False, None, None)
            parts.append("coordinator: " + (("connected, %s" % ("dialled out" if direction == "out" else "it dialled in"))
                                            if up else "NOT CONNECTED"))
            st = self.status if time.monotonic() - self.status_at < 10 else None
            if st and st.get("last") and st["last"].get("tok_s"):
                parts.append("last answer %.1f tok/s" % st["last"]["tok_s"])
        if self.awdl_up is not None:
            parts.append("AWDL %s" % ("up" if self.awdl_up else "down"))
        return " · ".join(parts)

    # ---- run
    def run(self):
        a, node, hm = self.a, self.node, self.home
        from guard import GuardConfig
        from guard.runner import GuardRunner
        self.model = M.find(node.get("model"))
        m = self.model
        usable = m["complete"] or m.get("usable")
        if not m["complete"] and usable:
            self.say("Part of the model %s is on this Mac (%s). It can hold those layers; the coordinator plans "
                     "with that. `gumi get-model --for-plan` fetches what the plan needs here." % (m["id"], m["why"]))
        elif not usable:
            self.say("The model %s is not complete on this Mac (%s)." % (m["id"], m["why"]))
            self.say("Get it with:  gumi get-model   (about 23 GB for the default model; or copy the models/ "
                     "folder from another Mac), or only this Mac's share with gumi get-model --for-plan while "
                     "this node runs (it then says how much that is and asks).")
            if self.is_coord:
                self.say("Then run gumi up again.")
                return 3
            self.say("This Mac stays connected so the coordinator can see it, but it holds no layers until then.")
        layout = None
        layout_args = []
        if usable:
            layout = M.layout(m["path"])
            lf = os.path.join(hm.run, "layout.json")
            hm.write(lf, layout.as_dict())
            layout_args = ["--layout", lf]
        self._model_key = (m.get("path"), bool(usable))

        # ---- the guard
        test_budget = os.environ.get("GUMI_TEST_BUDGET")
        tick = 1.0
        if test_budget is not None or a.no_guard or sys.platform != "darwin":
            tick = float(os.environ.get("GUMI_TEST_TICK", "1.0"))
            if test_budget is not None:
                self.guard_kind = "test guard"
                bfile = os.path.join(hm.dir, "test-budget")     # TEST ONLY: a file here overrides the budget

                def budget():
                    try:
                        with open(bfile) as f:
                            b = int(float(f.read().strip()))
                    except (OSError, ValueError):
                        b = int(float(test_budget))
                    cap = self.settings.get("max_memory_bytes")
                    return min(b, int(cap)) if cap else b
                headroom = 1 << 20
            else:
                total = home.phys_ram()
                base = GuardConfig()
                static = int(a.budget_gb * 1e9) if a.budget_gb else int(min(base.max_slice_frac * total,
                                                                             total - base.headroom(total)))
                def budget():
                    cap = self.settings.get("max_memory_bytes")
                    return min(static, int(cap)) if cap else static
                headroom = int(base.headroom(total))
                self.guard_kind = "guard off" if a.no_guard else "no live guard on this system"
                self.say("Owner guard: %s. Offering a fixed %s%s." % (
                    "switched off (--no-guard)" if a.no_guard else "the live guard needs macOS",
                    fmt_gb(static), "" if a.budget_gb else " (change with --budget-gb)"))
            cfg = fixed_guard_config(GuardConfig, headroom, 0.0)
            cfg.pause_file, cfg.quit_file = hm.pause_file, hm.quit_file
            self.runner = GuardRunner(cfg, FixedSampler(budget, headroom, hm.pause_file, hm.quit_file), interval=tick)
        else:
            # macOS only, UNTESTED: the live guard, wired as gumichain.supervised does.
            from guard import macos, awdl
            cfg = GuardConfig.load(hm.guard_json)
            cfg.pause_file, cfg.quit_file = hm.pause_file, hm.quit_file
            if a.awdl == "leave-on":
                cfg.awdl = "leave_on"
            if a.budget_gb:
                cfg.max_slice_frac = min(1.0, a.budget_gb * 1e9 / max(1, home.phys_ram()))
            self.guard_kind = "live"
            ref = [None]
            self.runner = GuardRunner(cfg, SV.RouteSampler(macos.LiveSampler(cfg, native=not a.no_native), ref))
            self.runner.awdl_actuator = awdl.HelperClient(cfg.awdl_helper_socket)
            policy = macos.SleepPolicy(self.runner.on_will_sleep, self.runner.on_wake, cfg.handoff_window_s,
                                       on_cancelled=self.runner.on_sleep_cancelled)
            macos.SleepWatcher(policy).start()
            self.runner.worker_attached = True
            self._base_frac = cfg.max_slice_frac
            # You just typed `up`: do not make you wait the full two minutes the guard normally takes
            # to trust a Mac again after a wake.  The normal waits are restored once it serves.
            self._quick = dict(budget_grow_hold_s=cfg.budget_grow_hold_s, dwell_s=dict(cfg.dwell_s))
            cfg.budget_grow_hold_s = 3.0
            cfg.dwell_s = {k: 1.0 for k in cfg.dwell_s}
        self.runner.subscribe(self.on_guard)
        self.apply_settings(self.settings)

        if getattr(a, "sandbox", False):
            from .sandbox import Sandbox
            real = usable and m["kind"] != "standin"           # the stand-in is not a file
            box = Sandbox(hm, model=m["path"] if real else None, network=node.get("network") if not a.insecure else None)
            bad = box.check(gpu=real, debug=getattr(a, "debug", False))
            if bad:
                self.say("The sandbox does not work on this Mac, so nothing was started:\n%s\n"
                         "Leave out --sandbox to run without it." % "\n".join(bad))
                return 6
            self.sandbox = box
            self.say("The model runs in a sandbox: no other programs, none of your files.")

        # ---- the coordinator service (first Mac)
        secure = not a.insecure
        coord = node.get("coordinator") or {}
        coord_addrs = ["%s:%d" % (h, coord.get("port") or home.DEFAULT_NODE_PORT) for h in coord.get("addrs", [])]
        if a.coordinator:
            coord_addrs = [a.coordinator]
        up_info = dict(pid=os.getpid(), started=time.time(), role=node.get("role"))
        if self.is_coord:
            rc = self._start_service(m, layout, secure, up_info)
            if rc:
                return rc
            coord_addrs = ["127.0.0.1:%d" % self.svc.local_port]
        elif not coord_addrs:
            self.say("This Mac does not know where the coordinator is. Run gumi join <invite> first"
                     + (" (or pass --coordinator HOST:PORT)." if a.insecure else "."))
            return 2
        if getattr(a, "debug", False):
            self.say("DEBUGGING MODE: when a model process fails, what it wrote is shown and kept in this Mac's log. "
                     "That can include network addresses and file names. For debugging only.")
        if a.insecure:
            self.say("INSECURE MODE: no encryption, no authentication. Anyone on this network can read the "
                     "conversation and use these Macs. For debugging only.")

        # ---- the worker slots
        common = ["--name", node.get("name") or "mac", "--grace-ms", str(a.grace_ms)] + layout_args
        if usable:
            common += M.engine_args(m)
        if secure:
            common += ["--net-home", hm.net_home, "--network", node["network"], "--coord-device", coord.get("device") or ""]
        for c in coord_addrs:
            common += ["--coord", c]
        if os.environ.get("GUMI_TEST_LOAD_DELAY_MS"):
            common += ["--load-delay-ms", os.environ["GUMI_TEST_LOAD_DELAY_MS"]]
        n_slots = max(1, int(a.slots))
        for k in range(n_slots):
            if self.is_coord:
                wargs = ["--port", "0", "--host", "127.0.0.1", "--slot", str(k)] + common
            else:
                port = node.get("node_port", home.DEFAULT_NODE_PORT) if k == 0 else 0
                if port and not home.port_free(port):
                    self.say("Port %d is in use by another program; this Mac will use another one (the "
                             "coordinator is told automatically)." % port)
                    port = 0
                wargs = ["--port", str(port), "--slot", str(k)] + common
            self.slots.append(Slot(self, k, wargs, self.runner))
        if self.guard_kind == "live":
            ref[0] = self.slots[0]
        self.runner.worker_alive = lambda: any(s.alive() for s in self.slots)
        self.runner.worker_pid = lambda: next((s.child.pid for s in self.slots if s.alive()), None)
        for s in self.slots:
            s.start_child()
        up_info.update(ports={str(s.slot): s.port for s in self.slots}, children=[s.child.pid for s in self.slots])
        hm.write(hm.up_json, up_info)
        self.push_info()

        def guard_loop():
            try:
                self.runner.run(should_stop=self.stop.is_set)
            except Exception as e:
                self.say("the owner guard stopped with an error (%s); this node stops too" % e)
                self.stop.set()
        threading.Thread(target=guard_loop, daemon=True).start()

        self.ready = True
        self.say("Node %s is up%s. Press Ctrl-C to stop." % (
            node.get("name"), " (coordinator of network %s, model %s)" % (node.get("network"), m["id"])
            if self.is_coord else ", worker in network %s" % node.get("network")))
        t_awdl = t_if = t_model = t_need = 0.0
        model_every = float(os.environ.get("GUMI_MODEL_CHECK_S") or 5.0)
        if_every = float(os.environ.get("GUMI_IFACE_S") or 3.0)
        while not self.stop.is_set():
            now = time.monotonic()
            if now - t_if > if_every:                       # a cable plugged in or pulled, Wi-Fi changed
                t_if = now
                try:
                    if self.look_ifaces():
                        self.push_info()
                except Exception:
                    pass
            if now - t_awdl > 10.0:
                t_awdl = now
                try:
                    self.look_awdl()
                except Exception:
                    pass
            q = getattr(self, "_quick", None)
            if q and self.stage == 0:                           # macOS only: restore the guard's normal waits
                self.runner.cfg.budget_grow_hold_s, self.runner.cfg.dwell_s = q["budget_grow_hold_s"], q["dwell_s"]
                self._quick = None
            if not self.model["complete"] and now - t_model > model_every:
                t_model = now
                try:
                    self.look_model()
                except Exception as e:
                    self.say("could not look at the model files: %s" % e)
            if now - t_need > 2.0:
                t_need = now
                self.say_needs()
                if self.svc is not None:
                    for h in self.svc.hints():
                        if h["key"] not in self._hints_said:
                            self._hints_said.add(h["key"])
                            self.say("Hint: " + h["text"])
            for s in self.slots:
                if s.child is not None and s.child.poll() is not None and self.stage < 4 and not self.stop.is_set():
                    if getattr(s, "quiet_restart", False):
                        s.quiet_restart = False
                    else:
                        self.say("worker process %d stopped unexpectedly (see %s/worker-%d.log); starting it again"
                                 % (s.slot, hm.run, s.slot))
                    try:
                        s.start_child()
                        s.send("resume_intake" if self.stage == 0 else "pause_intake")
                    except Exception as e:
                        self.say("could not restart it: %s" % e)
            self.show(self.status_text())
            self.stop.wait(0.5 if self.tty else 0.25)
        return self.shutdown()

    def _history(self):
        """The coordinator's numbers-only log, unless switched off (--no-history, GUMI_HISTORY=0,
        or "history": false in settings.json)."""
        st = self.home.read(self.home.settings_json) or {}
        if getattr(self.a, "no_history", False) or os.environ.get("GUMI_HISTORY") == "0" or st.get("history") is False:
            return None
        from .history import History
        return History(self.home.dir)

    def _health(self):
        """The limits of health.py, or None for the fixed time-outs of before (--old-timeouts,
        GUMI_OLD_TIMEOUTS=1, or "old_timeouts": true in settings.json)."""
        st = self.home.read(self.home.settings_json) or {}
        if getattr(self.a, "old_timeouts", False) or os.environ.get("GUMI_OLD_TIMEOUTS") == "1" or st.get("old_timeouts") is True:
            self.say("Failure detection: the old fixed time-outs (--old-timeouts).")
            return None
        from .health import Config
        cfg = Config(st.get("health") if isinstance(st.get("health"), dict) else None)
        for x in cfg.ignored:
            self.say("Health setting not used, because it makes no sense: %s" % x)
        if cfg.probe_every():
            self.say("Engine check: %s (%s/engine-check.log)." % (
                "only observing" if cfg.probe_observe else "ON, and it may restart a worker", self.home.run))
        return cfg

    def _start_service(self, m, layout, secure, up_info):
        from .service import Service
        from . import api, enrol
        from gumichain import text as T
        node, hm, a = self.node, self.home, self.a
        sec = None
        if secure:
            from gumichain.secure import Sec
            sec = Sec(hm.net_home, node["network"])
            sec.start_maintain(60)
        net = netio.Net(sec, device=node.get("name") or "coordinator")
        if m["kind"] == "standin":
            tok = T.ByteTokenizer(M._standin_spec(m["path"])["vocab"])
        else:
            tok = T.load_tokenizer(m["path"])
        port = a.port or node.get("node_port") or home.DEFAULT_NODE_PORT
        if not home.port_free(port):
            self.say("Port %d is in use by another program, so the coordinator cannot listen where the other "
                     "Macs expect it.\nStop that program, or run `gumi up --port N` with a free port and then "
                     "start the other Macs with `gumi up --coordinator <this Mac's address>:N`." % port)
            return 4
        self.svc = Service(hm, node, net, m, layout, tok, say=self.say, port=port, redundancy=a.redundancy,
                           top_k=a.top_k, history=self._history(), health=self._health())
        if getattr(a, "max_conversations", None):
            self.svc.max_conv = max(1, int(a.max_conversations))
        self.svc.start()
        up_info.update(node_port=self.svc.port, local_port=self.svc.local_port)
        if secure:
            ep = node.get("enrol_port") or home.DEFAULT_ENROL_PORT
            if not home.port_free(ep):
                ep = home.pick_port(ep + 1, avoid=(port,))
                self.say("The enrolment port was in use; using %d (make new invites with gumi invite)." % ep)
            try:
                self.founder_svc = enrol.start_founder_service(sec.net, ep)
                up_info.update(enrol_port=ep)
            except OSError as e:
                self.say("Could not start the enrolment service on port %d (%s): other Macs cannot join until "
                         "this is fixed, but the Macs already joined work." % (ep, e))
        st = self.settings
        if not a.no_api and st.get("api_enabled", True):
            want = a.api_port or st.get("api_port") or node.get("api_port") or home.DEFAULT_API_PORT
            for p in [want] + ([] if (a.api_port or st.get("api_port")) else list(range(want + 1, want + 20))):
                try:
                    self.api = api.make_server(self.svc, a.api_host, p, a.api_key or os.environ.get("GUMI_API_KEY"))
                    break
                except OSError:
                    continue
            if self.api is None:
                self.say("Could not open the HTTP endpoint on %s:%d (port in use). Pass --api-port N." % (a.api_host, want))
            else:
                p = self.api.server_address[1]
                self.svc.api_addr = "%s:%d" % (a.api_host, p)
                up_info.update(api="http://%s:%d/v1" % (a.api_host, p))
                self.say("OpenAI-compatible endpoint: http://%s:%d/v1  (model name: %s%s)" % (
                    a.api_host, p, m["id"], "; API key required" if (a.api_key or os.environ.get("GUMI_API_KEY")) else ""))
                if a.api_host not in ("127.0.0.1", "localhost", "::1") and not (a.api_key or os.environ.get("GUMI_API_KEY")):
                    self.say("WARNING: the endpoint is reachable from other machines and has no API key (--api-key).")
        return 0

    def shutdown(self):
        self.show("stopping ...")
        if self.tty:
            with self.plock:
                self.out.write("\n")
                self.line = ""
        if self.svc is not None:
            self.svc.stop.set()                              # no more announcements: we are leaving on purpose
        ths = [threading.Thread(target=s.stop_child, args=(self.a.grace_ms / 1e3 + 1.5,), daemon=True) for s in self.slots]
        for t in ths:
            t.start()
        for t in ths:
            t.join(self.a.grace_ms / 1e3 + 4.0)
        for s in self.slots:
            c = s.child
            if c is not None and c.poll() is None:
                c.kill()
        if self.svc is not None:
            self.svc.close()
        if self.api is not None:
            try:
                self.api.shutdown()
                self.api.server_close()
            except Exception:
                pass
        fs = self.founder_svc
        if fs is not None:
            try:
                fs.close()
            except Exception:
                pass
        try:
            self.runner.awdl_release()                       # give AWDL back if the guard took it
        except Exception:
            pass
        for f in (self.home.up_json, self.home.status_json):
            try:
                os.unlink(f)
            except OSError:
                pass
        self.say("stopped; nothing is left running.")
        return 0


def up(a):
    from . import control
    return control.run(a, "up")
