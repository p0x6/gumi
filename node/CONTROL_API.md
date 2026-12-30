# The local control API

What the macOS app (and the dashboard page) talk to. Served by this Mac's node process on
**127.0.0.1 only**. Implemented in `node/swarmnode/control.py`; the page is
`node/swarmnode/dashboard.html`; tested by `control_api_first_run` and
`control_api_reverse_join_and_parent_death` in `node/tests/run_tests.py`.

**Tested on Linux only**, with virtual Macs and a stand-in model. The dashboard's script passes
`node --check` and a static check; **it has not been opened in Safari or a WKWebView.**

## Starting it

| command | what it does |
|---|---|
| `./swarm app-serve --foreground` | What the app launches as a child. Works before the Mac has created or joined a network. Starts the control server, prints one line on stdout, starts the node if the Mac is already set up. Never reads a prompt from stdin. |
| `./swarm app-serve` | The same without the parent watch. `--no-start`: do not start the node. |
| `./swarm up` | The terminal way: the node in the foreground plus the same control server (`--no-control` to leave it out). Exits if the node cannot start. |
| `./swarm open` | Opens the dashboard of the running node in the default browser. `--print` prints the address instead. |

The one line on stdout when ready (app-serve only; nothing else is printed there, the node's
own lines go to `$SWARM_HOME/run/node.log`, which never holds prompt text):

    CONTROL {"port": 8377, "token": "5f0c...48 hex characters"}

The same is written to `$SWARM_HOME/control.json` (default `~/.swarm/control.json`), mode 0600,
and removed on a clean exit:

    {"port": 8377, "token": "5f0c...", "pid": 4242, "version": 1}

- Port: 8377, or the next free one (up to 50 higher; then any). `--control-port N` asks for N first.
- One control process per `SWARM_HOME`. A second `up` / `app-serve` exits with status 5 and a
  message. `control.json` left by a crashed process is stale if its `pid` is not running.
- **Leaving** (`--foreground`): the process stops the node and exits when (a) it gets SIGTERM /
  SIGINT / SIGHUP, (b) its parent's pid changes (the app died; checked once a second), or
  (c) its stdin is a *pipe* and reaches end of file. If stdin is `/dev/null` or a terminal, (c)
  does not apply. So: give it a pipe you keep open, or rely on (b).
- Other options are those of `./swarm up` (`./swarm up --help`); the app needs none of them.

## Rules for every request

1. **Host** must be `127.0.0.1:<port>` or `localhost:<port>`. Otherwise `403 bad_host`.
2. **Origin**, when present, must be `http://127.0.0.1:<port>` or `http://localhost:<port>`.
   Otherwise `403 cross_origin`. No CORS header is ever sent; `OPTIONS` is always 403.
3. Every path under `/api/` needs the header **`X-Swarm-Token: <token>`**. Missing or wrong:
   `401 bad_token`. (`GET /` needs no token: the page holds no secret.)
4. **POST** needs `Content-Type: application/json` and a JSON object as body (`{}` when there
   is nothing to say). Otherwise `415 json_only` / `400 bad_json`.
5. **GET never changes anything.**

Errors are always `{"error": {"code": "...", "text": "a sentence for the person", ...}}` with a
4xx / 5xx status. Codes: `bad_host`, `cross_origin`, `bad_token`, `json_only`, `bad_json`,
`bad_request`, `not_found`, `already_set_up`, `no_model`, `init_failed`, `not_coordinator`,
`join_failed`, `join_pending`, `founder_unreachable`, `admit_failed`, `cannot_start`,
`bad_setting`, `is_coordinator`, `revoke_failed`, `nothing_to_download`, `already_present`,
`not_running`, `busy`, `internal`.

The dashboard gets the token in the URL fragment: `http://127.0.0.1:8377/#token=<token>`.
A fragment is never sent to a server. The page keeps the token in a variable (not
localStorage) and removes it from the address bar.

## GET /

The dashboard: one HTML file, inline CSS and script, no external resource, light and dark,
usable at 420 px. Tabs: Home, Network, Chat, Settings; a first-run screen while the Mac is not
set up. Sent with `Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline';
style-src 'unsafe-inline'; connect-src 'self'; ...`.

The page reads live status with a streamed `fetch` of `/api/events` (an `EventSource` cannot
send the token header) and falls back to polling `/api/status` when the stream drops.

## GET /api/status

    curl -s -H "X-Swarm-Token: $T" http://127.0.0.1:8377/api/status

```json
{"version": 1,
 "state": "serving",
 "state_detail": "Serving: mac-a: layers 0–21 (11.7 GB) · mac-b: layers 21–40 (10.4 GB)",
 "me": {"device_id": "mac-a-1a2b3c4d", "name": "mac-a", "role": "coordinator", "is_coordinator": true,
        "chip": "Apple M5 Pro", "ram_bytes": 51539607552, "offered_bytes": 19327352832, "used_bytes": 11700000000,
        "layers": [0, 21], "guard_stage": 0, "guard_reasons": [], "awdl": "down", "awdl_helper": "installed",
        "on_ac": true, "model_present": true},
 "network": {"name": "swarm-3fa2", "id": "swarm-3fa2", "model": "Qwen3.6-35B-A3B-OptiQ-4bit", "n_layers": 40,
             "members": 2, "online": 2},
 "nodes": [{"device_id": "mac-a-1a2b3c4d", "name": "mac-a", "online": true, "role": "coordinator", "layers": [0, 21],
            "spare_for": null, "offered_bytes": 19327352832, "used_bytes": 11700000000, "rtt_ms": 0.4, "awdl": "down",
            "guard_stage": 0, "chip": "Apple M5 Pro", "last_seen_s": 0},
           {"device_id": "mac-b-5e6f7a8b", "name": "mac-b", "online": true, "role": "worker", "layers": [21, 40],
            "spare_for": null, "offered_bytes": 14495514624, "used_bytes": 10400000000, "rtt_ms": 9.4, "awdl": "up",
            "guard_stage": 0, "chip": "Apple M4 Max", "last_seen_s": 0}],
 "plan": {"text": "mac-a: layers 0–21 (11.7 GB) · mac-b: layers 21–40 (10.4 GB)", "missing_bytes": 0},
 "last_answer": {"tokens_per_s": 28.9, "n_tokens": 120, "first_token_s": 0.35,
                 "timing": [{"layers": [0, 21], "round_trip_ms": 8.1, "engine_ms": 7.6, "link_ms": 0.3},
                            {"layers": [21, 40], "round_trip_ms": 24.0, "engine_ms": 8.3, "link_ms": 15.2}]},
 "api": {"openai_url": "http://127.0.0.1:8080/v1"},
 "warnings": [{"code": "awdl_up", "text": "mac-b: AWDL is up, which roughly halves the speed over Wi-Fi. ..."}],
 "busy": false,
 "model_download": {"done_bytes": 0, "total_bytes": null, "running": false, "error": null},
 "join_pending": null,
 "settings": {"max_memory_bytes": null, "ac_only": true, "awdl": "off_while_serving", "quiet_hours": null,
              "api_enabled": true, "api_port": 8080, "start_at_login": false, "think": false, "smooth": true}}
```

(The numbers above are made up for illustration.) Keys are never omitted; unknown values are
`null` (or `"unknown"` for the two AWDL fields).

`state`:

| value | meaning | `state_detail` example |
|---|---|---|
| `not_set_up` | no network created or joined on this Mac | "This Mac is not part of a swarm yet." (or the waiting-to-be-admitted sentence) |
| `stopped` | set up, node not running | "This Mac's node is stopped." |
| `starting` | node process is coming up | "Starting ..." |
| `waiting_for_peers` | running, but the swarm cannot serve yet, or the coordinator is not reachable | first line of the reason, e.g. "Not enough memory: ... 4.6 GB is missing." |
| `loading` | the coordinator is loading layers on the Macs | "Loading the model's layers ..." |
| `serving` | this Mac holds layers of the running model | "Serving: <plan>" |
| `standby` | the swarm serves; this Mac holds a spare copy, or nothing | "Standing by with a spare copy of layers 21–40." |
| `paused` | the owner's pause is on | "Paused by you: ..." |
| `ineligible` | the owner guard does not let this Mac serve | "Not serving right now because it is on battery." |
| `error` | the node stopped by itself | what it said last |

Notes:

- `me.role` and `nodes[].role` are `"coordinator"` or `"worker"`.
- `me.layers`: the layers this Mac holds (its own slice, or the spare copy if that is all it
  holds). `nodes[].layers` is the slice a Mac serves; `nodes[].spare_for` the slice it backs up.
- `guard_stage`: 0 serving, 1 no new work, 2 handing off, 3 unloaded, 4 stopped. `guard_reasons`
  are the guard's codes (`on_battery`, `lid_closed`, `settling`, `paused`, `memory`, ...).
- `me.on_ac`, `me.awdl`, `me.awdl_helper` come from the live guard on macOS; on other systems
  they are `null` / `"unknown"`.
- `network.id` equals `network.name` (the network has no other public id).
- `nodes`, `plan`, `last_answer`, `api` come from the coordinator. A non-coordinator Mac shows
  the copy the coordinator pushes it every 2 s; when not connected they are empty / null.
- `warnings[].code`: `model_missing`, `awdl_up`, `not_enough_memory`, `not_connected`, `insecure`.
- **Additions to the contract:** `model_download`, `join_pending` (`{"admit_address", "error"}`
  while a join is waiting to be admitted) and `settings` are extra top-level keys.

### Status fields added with the optimisations (not in the example above)

All come from the coordinator, like `nodes`; on a Mac that is not connected they are `null` / empty.

Top level:

| key | value |
|---|---|
| `conversations` | `{"active", "waiting", "kept", "max_active", "max_kept", "max_waiting", "state_bytes_est", "state_budget_bytes", "per_conversation_bytes", "per_token_bytes", "aggregate_tok_s", "answers", "tokens", "evicted", "list": [{"id", "active", "tokens", "state_bytes_est", "state_bytes_measured", "idle_s", "tok_s"}]}`. `active`: answers being generated now; `aggregate_tok_s`: tokens per second of all of them together over the last 3 s (0 when idle); `state_bytes_est` = `per_conversation_bytes` + `per_token_bytes` x tokens; `state_bytes_measured`: what the workers reported after that conversation's last answer (`null` before). `id` is the swarm's own short id (`c7`), never the session name a client chose. No text anywhere. |
| `plan.link_ms_per_token` | the measured network round trips a token costs with the plan in force, summed over the Macs of the chain (ms), or `null` |
| `proposal` | `null`, or `{"text": "<plan>"}` while the swarm is not serving only because weight files are missing on some Mac: the plan that would work once they are fetched (see `nodes[].needs`) |
| `shards` | `null` (stand-in model, or layout unknown), or `{"weight_files", "whole_model_bytes", "not_loaded": {"<tensor name prefix>": bytes}, "slices": [{"node", "layers", "files", "file_bytes", "needed_bytes", "overhead_bytes"}]}`: per slice of the plan in force, how many weight files it needs, their bytes, the bytes of the layers themselves, and the difference |
| `replans` | how many times the model has been laid out again since the coordinator started |
| `health_limits` | the limits of the failure detection in force (`HEALTH.md`, "Settings"), or `null` with `--old-timeouts` |
| `hints` | `[{"code": "cable", "text": "..."}]`: things that would make it faster and are known for sure (today: a Mac of the chain is reached over Wi-Fi although both Macs have Thunderbolt ports) |

Per entry of `nodes`:

| key | value |
|---|---|
| `link` | `{"kind", "text", "rtt_ms", "worst_ms", "measured", "via", "candidates": [{"kind", "rtt_ms", "worst_ms", "ok", "in_use"}]}`. `kind`: `loopback` (the coordinator's own Mac), `thunderbolt`, `link-local`, `ethernet`, `wifi`, `other`. `text` is ready to show: `"Thunderbolt 0.4 ms"`, `"Wi-Fi 9.3 ms"`, `"this Mac"`. `rtt_ms` / `worst_ms`: median and worst round trip of the last measurement of the path in use. `measured: false`: no path has been measured yet and `rtt_ms` is the standing connection's ping. `candidates`: every path that was tried. (`rtt_ms` at the top of the node entry is still the standing connection's ping, as before.) |
| `model_files` | `{"complete", "layers": [[a, b], ...], "files", "of_files", "bytes", "embed", "head"}`: which layers this Mac has the weight files for. `complete: true`: the whole model (the other counts are then `null`). |
| `needs` | `null`, or `{"layers", "files", "bytes", "missing_files", "missing_bytes", "overhead_bytes"}` while `proposal` is set: what this Mac would hold and what it would have to download for it |
| `health` | `null` (never connected since the coordinator started, or `--old-timeouts`), or `{"state", "why", "last_heard_s", "since_s", "jitter_ms", "suspect_after_s", "probably_gone_after_s", "gone_after_s", "engine_check"}`. `state`: `"healthy"`, `"suspect"`, `"probably gone"` or `"gone"` (the worst of the Mac's worker processes and of the conversations' own connections to it). `why`: `null` or a code: `silent`, `closed` (its end closed the connection), `refused` (nothing listens there any more), `stuck` (connected, engine does not answer), `announced` (said it was leaving, then went quiet), `goodbye`, `revoked`. `last_heard_s`: seconds since any valid message. `jitter_ms`: spread of the last 64 heartbeats (`null` until there are 8). The three `..._after_s`: how much silence leads to each state for this link right now. `engine_check`: `null` (off, the default) or `{"n", "bad", "last_ms", "max_ms", "would_restart", "acts"}`. See `HEALTH.md`. |
| `warm` | `null`, or `{"layers", "bytes", "total", "files", "done", "running", "seconds", "waited_s"}`: the background read of the slice's weight files into the OS file cache (`waited_s`: time it stood still because the owner guard said no) |
| `last_load` | `null`, or `{"seconds", "layers", "warmed_bytes", "file_bytes"}` |
| `memory` | one entry per worker process of the Mac: `{"slot", "now", "loaded", "before_load", "last_unload"}` where the first three are `{"rss", "mlx_active", "mlx_cache"}` (bytes; the MLX numbers are `null` without MLX, and `now` is `null` while an MLX engine is loaded, because MLX is only asked on its own thread at load and unload) and `last_unload` is `{"before", "after", "weights", "freed_rss", "hook", "at"}` (`hook`: the engine's cleanup method that was called, or `null`) |

`busy` is true while at least one answer is being generated.

## GET /api/events

Server-sent events. An `event: status` with the status JSON as `data:` whenever it changes
(checked twice a second) and a comment line (`: still here`) every 15 s. The first event
comes at once. The connection is closed by the server only when the process exits.

    curl -sN -H "X-Swarm-Token: $T" http://127.0.0.1:8377/api/events

## POST /api/init

Body `{"name"?: "mac-a", "model"?: "..."}`. Creates the network on this Mac, **starts the
node** (it must run for others to join) and returns when it is ready:

    {"invite": "swarm1:eyJ...", "expires_s": 1800, "started": true}

`409 already_set_up` if the Mac is already in a network. *Deviation from the contract: init
also starts the node; `/api/start` afterwards is harmless.*

## POST /api/invite

Coordinator only (`403 not_coordinator` elsewhere). `{"invite": "swarm1:...", "expires_s": 1800}`.
One Mac per invite.

## POST /api/join

Body `{"invite": "swarm1:...", "name"?: "mac-b"}`. Tries every address in the invite.

- Success: `{"joined": true, "started": true, "network": "swarm-3fa2"}`; the node is started.
- The first Mac cannot be reached (its firewall blocks incoming connections):
  `503 founder_unreachable`, and **this Mac keeps waiting in the background** (10 minutes) for
  the first Mac to connect to it:

      {"error": {"code": "founder_unreachable", "admit_address": "192.168.1.10:7700",
                 "text": "Could not reach the first Mac at ... on the first Mac choose Admit (or run ./swarm admit 192.168.1.10:7700). ..."}}

  Show the text and the address. Status then has `join_pending.admit_address`; when the first
  Mac admits it, `join_pending` becomes null, the node starts and `state` moves on by itself.
  If the wait ends without success `join_pending.error` holds the reason and join can be
  called again. A second join while one is waiting: `409 join_pending`.
- Anything else (bad, used or expired invite): `400 join_failed` with the reason.

## POST /api/admit

Coordinator only. Body `{"address": "192.168.1.10:7700"}` (what the other Mac showed).
`{"device_id": "mac-b-5e6f7a8b"}`, or `400 admit_failed` with the reason (it says when neither
Mac can reach the other).

## POST /api/start, /api/stop

Start / stop this Mac's node (workers, and on the coordinator the service and the OpenAI
endpoint) without ending the control server. `{"started": true}` / `{"stopped": true}`.
Stop says goodbye first, so the coordinator moves this Mac's layers if it can; it returns when
the node is down (up to about 5 s). `409 cannot_start` when the Mac is not set up.

## POST /api/pause, /api/resume

The owner's pause switch of the guard (`$SWARM_HOME/guard-pause`): the Mac drops its layers
within a second or two and holds nothing until resumed. `{"paused": true|false}`.

## GET /api/settings, POST /api/settings

    GET  -> {"settings": {...}, "live": ["max_memory_bytes","ac_only","awdl","quiet_hours","think","smooth"],
             "need_restart": ["api_enabled","api_port"]}
    POST {"max_memory_bytes": 16000000000, "think": true}
         -> {"settings": {...all...}, "changed": [...], "applied_live": [...], "needs_restart": [...]}

POST takes any subset. Stored in `$SWARM_HOME/settings.json`.

| setting | values | effect | when |
|---|---|---|---|
| `max_memory_bytes` | number or null | a ceiling on what this Mac offers, on top of the guard's own limit | live |
| `ac_only` | bool (default true) | false: also serve on battery above 50% | live (macOS guard only) |
| `awdl` | `"off_while_serving"` / `"leave_on"` | whether the guard turns AWDL off while serving over Wi-Fi (needs the helper) | live (macOS guard only) |
| `quiet_hours` | `[startHour, endHour]` (0–24) or null | the Mac serves nothing in those hours; may wrap midnight | live |
| `think` | bool | default for the Chat tab | live |
| `smooth` | bool | the Chat tab shows text at a steady pace (default true) | live |
| `api_enabled`, `api_port` | bool, port | the OpenAI-compatible endpoint (coordinator Mac) | after stop + start |
| `start_at_login` | bool | stored only; the app acts on it | n/a |

"Stop + start" means `/api/stop` then `/api/start`; the control server itself need not restart.
`needs_restart` lists a key only while the node is running.

## GET /api/devices, POST /api/revoke

Coordinator only (`403 not_coordinator`).

    GET  -> {"devices": [{"device_id", "name", "revoked", "roles": ["worker","coordinator","client"],
                          "online", "is_me", "enrolled": epoch, "last_seen": epoch|null}]}
    POST {"device_id": "mac-b-5e6f7a8b"} -> {"revoked": "mac-b-5e6f7a8b"}

A revoked Mac is dropped within a second or two and can never reconnect or renew.

## POST /api/model/download

Only on an explicit request. Starts downloading the network's model into `models/` in the
bundle folder (the same as `./swarm get-model`) in the background:
`{"started": true, "running": true}`. Body `{}` = the whole model; `{"for_plan": true}` = only the
weight files for the layers the plan (or `proposal`) gives this Mac (`nodes[].needs` says how
much that is: show it and ask before calling this); `{"layers": [a, b]}` = only the files for
those layers. Calling this endpoint is the owner's yes: nothing is downloaded without it.
Progress is in status:
`"model_download": {"done_bytes", "total_bytes" (null until known), "running", "error"}`;
`me.model_present` turns true when the last file has arrived. `409 already_present`,
`400 nothing_to_download`. **Untested with a real download** (it needs `huggingface_hub`, which
the Mac environment has; the tests run the same code against a stand-in hub on localhost).
A running node notices new files within about 5 s and uses them: no stop + start is needed.

## POST /api/chat, /api/chat/cancel

Body `{"messages": [{"role": "user", "content": "..."}], "max_tokens"?, "temperature"?, "top_p"?, "think"?, "session"?}`
(defaults 1024, 0.7, 0.95, the `think` setting). `session`: any string naming the conversation
(one per chat window, say). Requests with different `session` values are answered at the same
time (up to `conversations.max_active`; then they wait; then `429 busy`) and each keeps its
own state; requests with the same value are answered one after the other. Without `session`
everything from this control server shares one conversation, as before. The reply is a server-sent-event stream, one
JSON object per `data:` line:

    data: {"delta": "The sky "}
    data: {"delta": "is blue"}
    data: {"note": "A Mac left in the middle of the answer (...). Laying the model out again ..."}
    data: {"done": true, "stats": {"finish": "stop", "prompt_tokens": 18, "completion_tokens": 120,
           "reused_tokens": 0, "first_token_s": 0.35, "tok_s": 28.9, "recoveries": [], "timing": [...]}}

or, instead of `done`, `data: {"error": {"code": "swarm_unavailable", "text": "..."}}`. `note`
events are extra to the contract (plain words about a recovery in progress). A note starting with
`reconnecting to` means the answer is waiting for a Mac that went quiet; it comes once per
interruption and the deltas simply go on afterwards (show it small, or not at all). Errors known
before the first byte come as an ordinary JSON error (`429 busy`, `503 not_running`, `400`).

Send the whole conversation each time, with the previous answers unchanged: only the new part
is computed. Closing the connection stops the generation; so does `POST /api/chat/cancel`:
with `{"session": "..."}` that conversation's answer, with `{}` every answer started through
this API (`{"cancelled": true}` if there was one).

The built-in page shows the text at a steady pace (see `smooth.py`; the `smooth` setting, default
true, turns it off). The events on this endpoint are not delayed: an app that wants the same
effect applies it itself (the rule is 30 lines, `function Smoother` in `dashboard.html`).

On a Mac that is not the coordinator, chat is passed on to the coordinator and works only if
that Mac can reach it and has the client role; otherwise the stream is a single `error` event.

## What is not here

- The OpenAI-compatible endpoint is a separate server and port (`api.openai_url` in status),
  with its own optional API key; see `../BETA.md`.
- Installing the AWDL helper needs an administrator password and is not offered over this API.
  The app can run `./swarm awdl-helper install` in a terminal, or do the equivalent itself
  (`guard/README.md` lists the three commands).
- Roles (`./swarm role`) are not exposed.
