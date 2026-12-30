# Swarm beta: one large model on two or more Macs

Two or more Apple Silicon Macs on the same network pool their memory to run one open-weight
model that none of them could hold comfortably alone. The model's layers are split between
the Macs; you chat with it in the terminal or point any OpenAI-compatible program at it.

**What has actually run, and what has not.** The layer-split model itself ran on two real
Macs (M5 Pro 48 GB + M4 Max 36 GB, macOS 27, Qwen3.6-35B, 28.9 tokens/s over Wi-Fi) with the
older hand-driven commands. **The beta commands on this page have only been tested on Linux**,
with stand-in models and "virtual Macs" (separate processes, real encrypted connections).
Nothing on this page has been typed on a Mac yet. Expect rough edges and tell us what breaks;
"If something goes wrong" below lists what we think is most likely.

Only use this between Macs whose owners trust each other: see "What it does not protect".

## Quick start for two Macs

You need: two Apple Silicon Macs on the same Wi-Fi (or joined by a cable), this folder on
both, and about 23 GB of disk on each for the default model. Everything is typed in Terminal.

**0. Once per Mac: let macOS run the folder, and install.**

    cd path/to/swarm
    xattr -dr com.apple.quarantine .     # a downloaded folder is blocked by Gatekeeper until you do this
    ./setup.sh                           # makes a private Python environment inside this folder

**1. Once per Mac: get the model** (about 23 GB; resumes if interrupted). To avoid the second
download, copy the `models` folder from the first Mac instead (AirDrop, a disk, a cable).

    ./swarm get-model

**2. On the first Mac** (call it Mac A; it becomes the *coordinator*: the Mac you chat on):

    ./swarm init
    ./swarm up

`init` prints one long line starting with `./swarm join swarm1:...`. That is the invite.
Leave `up` running; it is this Mac's node.

**3. On the other Mac** (Mac B), paste the invite line, then start its node:

    ./swarm join swarm1:...
    ./swarm up

If `join` says it cannot reach the first Mac, do what it prints: it shows a line like
`./swarm admit 192.168.1.10:7700` to type on Mac A (in a second Terminal window there). That
happens when Mac A's firewall blocks incoming connections; it is expected and fine.

**4. Chat, on Mac A** (second Terminal window):

    ./swarm chat                     # interactive: /reset, /status, /quit
    ./swarm chat "Why is the sky blue?"

A few seconds after both nodes are up, Mac A prints the plan, for example
`plan: mac-a: layers 0–21 (11.7 GB) · mac-b: layers 21–40 (10.4 GB)`. The first answer needs
the weights loaded on both Macs.

A third Mac: `./swarm invite` on Mac A prints another invite; `join` and `up` on the new Mac.

## The dashboard and the Mac app

A running node also serves a small control page for this Mac only: state, the Macs and the
plan, a chat pane, pause, settings, invites. Open it with

    ./swarm open

The macOS app (`macapp/`, in progress) is a window around that same page and starts the node
for you; what it talks to is described in `node/CONTROL_API.md`. The page has been checked by
tests on Linux but **has not been opened in Safari yet**.

## Using it from other programs

While `./swarm up` runs on the coordinator Mac it serves the OpenAI chat API on that Mac only:

    http://127.0.0.1:8080/v1          model name: shown by `up`, and by GET /v1/models

    curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'

- `POST /v1/chat/completions` (with `"stream": true` or without), `GET /v1/models`, `GET /health`.
- Honoured: `messages`, `max_tokens`, `temperature` (default 0.7), `top_p` (default 0.95), `stop`,
  `seed`, `stream_options.include_usage`, and the extension `"enable_thinking": true`.
- Answered with a 400 that says so: `n` above 1, tools / function calling, `logprobs`,
  `response_format` other than text.
- One answer at a time. Requests that arrive meanwhile wait in line (up to 4); beyond that the
  reply is 429 with a message. If the swarm cannot serve, the reply is 503 and says what is
  missing.
- Other programs on the same Mac can reach it; other machines cannot. To change that:
  `./swarm up --api-host 0.0.0.0 --api-key SOMETHING` (then send `Authorization: Bearer SOMETHING`).
  The endpoint is plain HTTP: do not open it on a network you do not trust.
- A follow-up question re-uses what was already computed: only the new part of the
  conversation is sent through the Macs (the reply's `usage.prompt_tokens_details.cached_tokens`
  says how much was re-used). This works when the program sends the previous answer back
  unchanged, which chat programs do.

Chat and the endpoint are on the coordinator Mac. Another Mac of the swarm can run
`./swarm chat` too if the coordinator can be reached from it and you allow it:
`./swarm role mac-b worker,client` on Mac A.

## What `up` shows

`up` prints events as lines and keeps one status line current:

    guard: serving · offers 14.2 GB · holds layers 21–40 (10.4 GB) · coordinator: connected, dialled out · AWDL down

| part | meaning |
|---|---|
| `guard: serving` | The owner guard lets this Mac work. Otherwise it says why not: `unloaded (on_battery)`, `(lid_closed)`, `(settling)` just after waking, `(paused)`. |
| `offers 14.2 GB` | Memory the guard allows for model weights right now. It comes from what is free, minus a reserve for you, never from the Mac's total memory. |
| `holds layers 21–40` | What this Mac has loaded. `holds no layers` is normal until the coordinator has made a plan. `NO MODEL FILES`: run `./swarm get-model`. |
| `coordinator: connected, dialled out` | This Mac opened the connection. `it dialled in` means the coordinator did. Either is fine; both are tried all the time. `NOT CONNECTED` comes with a line saying why. |
| on Mac A: `2 Macs connected · ready` | `busy` while answering; `NOT SERVING` comes with a line saying what is missing. |
| `AWDL up` | See "Speed" below. |
| `last answer 28.9 tok/s` | Speed of the most recent answer. |

`./swarm status` on any Mac prints the whole swarm: who holds which layers, memory used and
offered, network round trip, AWDL, guard state, warnings, the last answer's speed and where
each token's time went (model, link, software), and recent events. After each answer
`./swarm chat` prints the same split in one line and saves the numbers (never text) in
`~/swarm-results/`.

Stop a node with Ctrl-C in its window. It says goodbye, stops its worker processes and
prints `stopped; nothing is left running.`

## The owner guard

Each Mac decides for itself whether it may serve: on mains power, lid open or an external
display attached, not short of memory, not in Low Power Mode. When you need the memory back
(pressure rises, you unplug, you close the lid) it hands its layers off or drops them, and
returns later by itself. `touch ~/.swarm/guard-pause` makes this Mac drop everything now;
remove the file to let it serve again. Thresholds: `guard/README.md`.

After a Mac wakes or `up` starts, the guard waits before trusting the Mac (normally a minute or
two; shortened to a few seconds right after you type `up`).

To run without it: `./swarm up --no-guard --budget-gb 16`.

## What happens when a Mac leaves

- **You press Ctrl-C on a worker Mac, or its guard backs off.** If another Mac holds a spare
  copy of its layers, that Mac takes over and the answer in progress continues. If not, the
  coordinator lays the model out again on the Macs that remain (their weights are reloaded:
  it tells you how long that took), replays the conversation and continues the answer. If the
  remaining Macs do not have room, the answer in progress stops with a message that says how
  much memory is missing.
- **A worker Mac disappears** (sleep, crash, cable pulled): the same, after a few seconds of
  silence.
- **It comes back:** it is taken in again by itself. The plan is improved at the next idle
  moment, never in the middle of an answer unless something broke.
- **The coordinator Mac stops:** the service stops. Start `./swarm up` there again; the other
  Macs reconnect by themselves. (A backup coordinator exists in the prototype but is not part
  of the beta.)
- **Spare copies.** When Macs have memory left over after the model is placed, the coordinator
  uses it: first one *warm spare* that pre-loads the layers of the Mac most likely to leave,
  then standbys. `./swarm up --redundancy none` on Mac A turns this off.

## Speed

Each token crosses the network once per Mac other than the coordinator, there and back. On the
two real Macs: about 16 ms of model time plus about 9 ms of Wi-Fi per token.

**AWDL.** macOS keeps a second Wi-Fi interface for AirDrop, AirPlay, Handoff and Universal
Control. While it is up on *any* Mac of the swarm, Wi-Fi stalls and speed roughly halves
(measured: 15.7 instead of 28.9 tokens/s). `up` tells you once when it is up. Two ways out:

    ./swarm awdl-helper install     # asks for your password; the node then turns AWDL off while it serves
    ./swarm up --awdl leave-on      # keep AWDL, accept the speed, no reminder

`awdl-helper install` prints exactly what it will run before it runs anything; `status` and
`uninstall` exist too. While AWDL is off, AirDrop, AirPlay, Handoff, Universal Clipboard,
Universal Control and Sidecar do not work on that Mac. A cable between the Macs (Thunderbolt
or Ethernet) avoids the problem altogether.

## Managing the network (on Mac A)

    ./swarm devices                    # who is enrolled, roles, last seen
    ./swarm revoke mac-b               # remove a Mac for good
    ./swarm role mac-b worker,client   # let a Mac chat too
    ./swarm invite                     # a fresh invite (30 minutes, one Mac)

## What it does not protect

Every connection between the Macs is encrypted and both ends prove they belong to your
network (mutual TLS; `join/THREAT_MODEL.md` has the full account). Someone on the same Wi-Fi
without an invite can neither read the traffic nor connect. But:

- **Every enrolled Mac that holds layers sees the conversation's intermediate values, and those
  can be turned back into the prompt.** The swarm does not hide your conversation from the
  other Macs in it, and a Mac in the chain could return wrong values without being noticed.
  Use it between Macs whose owners trust each other.
- An invite is a bearer token: whoever uses it first is in. Send it privately; it expires
  after 30 minutes and works once. `./swarm devices` shows who is enrolled.
- The first Mac holds the network's master key in `~/.swarm/net`. If that Mac is lost or the
  key is copied, make a new network (`rm -rf ~/.swarm` on every Mac, then `init` and `join`).
- The HTTP endpoint is plain HTTP for programs on the coordinator Mac itself.
- `--insecure` switches all of this off. It exists for debugging only and says so loudly.

Prompts, answers and token ids are never written to disk by the swarm. Logs and the files in
`~/swarm-results` hold numbers, names of Macs and layer ranges only.

## If something goes wrong

| what you see | what to do |
|---|---|
| macOS refuses to run `./setup.sh` or `./swarm` ("cannot be opened", "killed") | Gatekeeper: `xattr -dr com.apple.quarantine .` in the folder, once. Do not double-click the files; use Terminal. |
| `join`: "Could not reach the first Mac" | Expected when Mac A's firewall blocks incoming connections. Type the `./swarm admit ...` line it prints on Mac A. |
| `join` or `admit`: "Neither Mac could reach the other" | Both Macs block incoming connections, or they are on different networks. On ONE of them allow incoming connections for Python (System Settings > Network > Firewall > Options), or switch the firewall off while joining. Guest Wi-Fi often blocks Mac-to-Mac traffic altogether: use another network or a cable. |
| macOS asks "allow Python to accept incoming connections?" | Allow it on at least one of the two Macs. If you may not (managed Mac), it still works as long as the other Mac allows it. |
| `up`: "A node is already running on this Mac" | One node per Mac. Stop the other one with Ctrl-C in its window (or `kill` the pid it prints). |
| `up`: "Port ... is in use by another program" | On a worker Mac nothing needs doing: it picks another port. On Mac A: stop the other program, or `./swarm up --port N` and start the others with `./swarm up --coordinator <Mac A's address>:N`. |
| `NOT SERVING` / "Not enough memory: ... X GB is missing" | The message lists what each Mac offers and why a Mac cannot help. Close large apps on the Mac that offers little, plug it in, open its lid; add a Mac; or allow more with `./swarm up --budget-gb N` on a Mac (the guard still protects you from memory pressure). |
| "model files not complete" | `./swarm get-model` on that Mac (it resumes), or copy the `models` folder again. |
| "has different model files than the coordinator" | The two Macs hold different builds of the model. Copy the `models` folder from Mac A. |
| Half the expected speed | AWDL (see "Speed"). Also check `./swarm status`: the round trip per Mac should be a few ms on Wi-Fi. |
| `guard: unloaded (settling)` for a while after starting | Normal for up to about two minutes after the Mac woke. |
| The same question gives slightly different text than on a single Mac | Expected. Different chips (M4, M5) round numbers slightly differently, so after some tokens the text can diverge from what one Mac alone would write. Both are valid outputs of the model. With `--temperature 0` and the same Macs holding the same layers, the answer repeats. |
| "this Mac may not use the swarm for chat" | On Mac A: `./swarm role <that Mac> worker,client`. |
| A worker Mac shows `NOT CONNECTED` after Mac A's address changed (new Wi-Fi) | `./swarm up --coordinator <Mac A's new address>:7700` on the worker Mac. Addresses are in `./swarm info`. |
| The node crashes at start on a Mac | `./swarm up --no-native` (the guard uses command-line readings only), or `./swarm up --no-guard --budget-gb N`. Worker logs are in `~/.swarm/run/worker-0.log`. |
| Starting over | Ctrl-C the nodes, `rm -rf ~/.swarm` on each Mac, then `init` / `join` again. |

## Known limitations

- **Untested on Macs.** Everything above is tested end to end on Linux with stand-in models
  (`./swarm beta-test`, results in `node/README.md`). The live owner guard, the AWDL helper,
  mDNS, the Mac's firewall prompts and the real model through these commands have not run.
- The dashboard page (`./swarm open`) and the control API behind it are new and have only been
  driven by tests, never by a browser on a Mac.
- One coordinator. If Mac A stops, the service stops until `up` runs there again.
- One answer at a time, one conversation's state kept. A second program talking to the
  endpoint at the same time works but makes each wait and recompute the other's conversation.
- A re-plan in the middle of an answer replays the whole conversation through the Macs, after
  reloading weights. Long conversations make that pause longer. A warm spare avoids the
  reload but still replays its own share.
- A Mac that holds a spare copy holds its own layers and the spare's at once, so spares only
  appear when memory is plentiful. With two Macs and a 22 GB model there is usually none.
- Thinking is off unless you ask (`--think`, `"enable_thinking": true`). With some chat
  templates a follow-up re-computes the previous answer (the template writes history
  differently from how it was generated); correct, just slower.
- Sampling uses the 64 most likely tokens (`./swarm up --top-k N` on Mac A). `temperature 0`
  is exact.
- Macs find each other by the addresses known at `join` (and whatever each reports later), not
  by Bonjour. If the coordinator's address changes, see the table above.
- Certificates last 7 days and renew by themselves while the Macs are in contact. A Mac that
  was away longer than that must be invited again (`rm -rf ~/.swarm` there, `join`).
- The speed split shown after an answer is an average per token; the per-layer memory figures
  come from the model files' headers and are estimates of what a Mac really uses (5% is added
  for working room; long conversations use more).
- No tools / function calling, no images, no `n > 1`, no logprobs on the endpoint.
- Workers pass data through the coordinator (never straight to each other), which costs one
  network round trip per Mac per token.
