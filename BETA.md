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
both, and disk for the model: about 23 GB on the first Mac, and on the others either the same
or only the part they will hold (see "Only the files a Mac needs"). Everything is typed in Terminal.

**0. Once per Mac: let macOS run the folder, and install.**

    cd path/to/swarm
    xattr -dr com.apple.quarantine .     # a downloaded folder is blocked by Gatekeeper until you do this
    ./setup.sh                           # makes a private Python environment inside this folder

**1. On the first Mac: get the model** (about 23 GB; it says the size and asks before it
starts; run it again if it is interrupted). On the other Macs you can do the same, or copy the
`models` folder across (AirDrop, a disk, a cable), or wait until step 3 and fetch only that
Mac's share with `./swarm get-model --for-plan`.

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

To compare speeds before and after any change, with the same prompts every time:

    ./swarm bench                       # tokens/s, time to the first token, where each token's time goes, each Mac's link
    ./swarm bench --conversations 1,2,4 # the same with that many answers at once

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
- Up to 4 answers are generated at the same time (`./swarm up --max-conversations N` on Mac A; 1
  is the old one-at-a-time behaviour). Up to 4 more requests wait in line; beyond that the
  reply is 429 with a message. If the swarm cannot serve, the reply is 503 and says what is
  missing. See "Several conversations at once".
- To keep a conversation's state apart from other people's, name it: the header
  `X-Swarm-Session: anything`, or the OpenAI field `"user": "anything"`. Requests with the same
  name are answered one after the other and continue from that conversation's state. Without
  a name the swarm matches a request to a kept conversation by its content (a follow-up that
  returns the previous answer unchanged, or the longest common beginning).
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

## Several conversations at once

With one conversation each Mac's GPU is idle most of the time: while Mac B computes its
layers, Mac A waits, and both wait while a token is on the network. Measured on the two real
Macs: 32.5 ms per token, of which each Mac computes about 8 ms. So the swarm now interleaves
several conversations through the same Macs: while one conversation's token is on Mac B,
Mac A computes a token of another.

What to expect, from the stand-in model with the real Macs' timings injected (8 ms of
computing per Mac per token, 4.65 ms each way on the link; measured by
`python3 node/tests/bench_concurrency.py`, **not on real Macs**):

| answers at once | 2 Macs: tokens/s together | each | 3 Macs: together | each |
|---|---|---|---|---|
| 1 | 34 | 34 | 21 | 21 |
| 2 | 69 | 34 | 42 | 21 |
| 3 | 103 | 34 | 63 | 21 |
| 4 | 109 | 27 | 85 | 21 |
| 8 | 110 | 14 | 115 | 14 |

Each conversation keeps its own speed until one Mac's GPU is busy all the time (about 125
tokens/s at 8 ms per step); after that they share. On the Macs the real curve will differ:
several conversations on one GPU are run one step after the other here (not batched), and
MLX's memory use per conversation is added (below). Measure with
`./swarm bench --conversations 1,2,4`.

- Each conversation has its own state on every Mac: about 64 MB plus 20 kB per token of
  context, across the chain (measured on the real model). `./swarm status` shows how many are
  kept and the estimate. By default at most 8 conversations and 1 GB of such state are kept;
  the conversation that was idle longest is forgotten first (its next question is then
  computed from the start). Environment: `SWARM_MAX_KEPT_CONVERSATIONS`, `SWARM_CONV_STATE_MB`.
- One conversation's tokens never enter another's state: each has its own session on every
  Mac. (Tested: interleaved answers are identical to the same answers generated alone.)
- If a Mac leaves while several answers are being written, the model is laid out again once
  and every one of them is replayed and continues; if the remaining Macs cannot hold the model,
  every one of them stops with the reason.
- `./swarm chat` in two Terminal windows are two conversations. `/reset` forgets only its own.

## The fastest link is used automatically

Every Mac reports all its network addresses. The coordinator measures each way of reaching
each Mac (a few small exchanges over a real encrypted connection, every 30 s and whenever an
interface appears or disappears) and uses the fastest for the model's traffic. Plug a
Thunderbolt or Ethernet cable between two Macs and, within a few seconds and between two
answers, the traffic moves to it; pull it and the answer in progress continues over Wi-Fi.
`./swarm status` shows the link in use per Mac, for example `Thunderbolt 0.4 ms` or
`Wi-Fi 9.3 ms` (the median round trip of the last measurement). When a Mac of the chain is
reached over Wi-Fi although both Macs have Thunderbolt ports, `up` says once what a cable
would gain.

Not tested on Macs: the parsing of `ifconfig` and `networksetup -listallhardwareports` that
names the kind of link (a wrong guess only mislabels it; the choice is by measurement), and
how quickly macOS reports a pulled cable (until it does, the swarm notices by silence: about
5 s).

## Only the files a Mac needs

The model's weights are several files, and each Mac loads only its own layers. A Mac that is
not the first one can fetch just the files those layers are in:

    ./swarm get-model --for-plan          # while `./swarm up` runs here: what the plan gives this Mac
    ./swarm get-model --for-layers 21:40  # or name the layers yourself
    ./swarm get-model --dry-run ...       # only say what would be fetched

Each form says how many files and bytes it needs and asks before it starts (`--yes` answers for
you); nothing is ever downloaded by `up` itself. Files already fetched are never fetched
again; each is checked against the size, and the SHA-256, that the hub lists. A Mac with some
of the files is only ever given layers it has the files for; when the Macs have the memory
but not the files, `status` and `up` say which Mac needs which files and how much that is.

How much this saves depends on how the model's files are cut, which we could not look at from
here. A file may hold layers of two Macs, and then both need it. To see it for your model:

    ./swarm model-layout                  # each file's layers and bytes, every layer's size, the cost of cutting in 2/3/4

It prints numbers and file names only and saves them in `~/swarm-results/`; please send that
file back. Not tested: a real download from huggingface.co (the tests use a stand-in hub on
the same machine, with the real `huggingface_hub` library), and loading a model folder that
holds only some of the weight files with the real MLX engine.

## What `up` shows

`up` prints events as lines and keeps one status line current:

    guard: serving · offers 14.2 GB · holds layers 21–40 (10.4 GB) · coordinator: connected, dialled out · AWDL down

| part | meaning |
|---|---|
| `guard: serving` | The owner guard lets this Mac work. Otherwise it says why not: `unloaded (on_battery)`, `(lid_closed)`, `(settling)` just after waking, `(paused)`. |
| `offers 14.2 GB` | Memory the guard allows for model weights right now. It comes from what is free, minus a reserve for you, never from the Mac's total memory. |
| `holds layers 21–40` | What this Mac has loaded. `holds no layers` is normal until the coordinator has made a plan. `NO MODEL FILES`: run `./swarm get-model`. |
| `coordinator: connected, dialled out` | This Mac opened the connection. `it dialled in` means the coordinator did. Either is fine; both are tried all the time. `NOT CONNECTED` comes with a line saying why. |
| on Mac A: `2 Macs connected · ready` | `busy` while answering (`answering 3 at once`); `NOT SERVING` comes with a line saying what is missing. |
| `AWDL up` | See "Speed" below. |
| `last answer 28.9 tok/s` | Speed of the most recent answer. |

`./swarm status` on any Mac prints the whole swarm: who holds which layers, memory used and
offered, the link in use to each Mac and its round trip, how many conversations are active and
kept, AWDL, guard state, warnings, the last answer's speed and where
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
- **A worker Mac goes quiet** (Wi-Fi drops out, the lid is closed): the answer waits, `chat` says
  "reconnecting to mac-b ..." once, and goes on where it was if the Mac is back within about 15 s:
  nothing is loaded again. A Mac with a spare copy takes over after about 3 s. Only after that is
  the model laid out again as above. A crash is noticed at once. `./swarm health` shows how sure
  the coordinator is about each Mac; `./swarm up --old-timeouts` brings the simple rule back
  (gone after a few seconds of silence). Details: `node/HEALTH.md`.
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

## Usage history (numbers only)

While `up` runs, the first Mac records numbers in `~/.swarm/history/`: when each Mac was online or
left, the layer layout, and for each answer the model, which Mac asked (or the HTTP endpoint), token
counts and times. No prompt or answer text, no token ids, no addresses, and nothing is sent anywhere.
Device ids are recorded, and those include the Mac's name in the swarm. Summary: `./swarm history`
(`--days 7`, `--json`). Turn it off with `./swarm up --no-history` or `SWARM_HISTORY=0`; delete it
by deleting that folder. At most 12 monthly files are kept.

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
| "model files not complete" | `./swarm get-model` on that Mac (run it again after an interruption), or copy the `models` folder again. |
| "The Macs have the memory, but not all the model files where they are needed" | Do what the next lines say: `./swarm get-model --for-plan` on the Mac that is named. |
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
- Several conversations are interleaved, not batched: each Mac still computes one conversation's
  step at a time. Whether MLX could batch them (more throughput still) has not been tried.
- A re-plan in the middle of an answer replays every conversation in flight through the Macs,
  after reloading weights; idle conversations lose their kept state. Long conversations make
  that pause longer. A warm spare avoids the reload but still replays its own share.
- When a re-plan gives a Mac a layer range that overlaps what it already holds, it still
  unloads and loads the whole range (the engine cannot keep part of a slice yet).
- Text in `./swarm chat` and the chat pane is shown at a steady pace (about 0.12 s behind the
  model, never more than 0.15 s at the end of an answer) so short network stalls are not seen
  as stutter; `./swarm chat --no-smooth` or the `smooth` setting turns that off. Programs using
  the HTTP endpoint get every token the moment it exists.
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
- The speed split shown after an answer is an average per token (with several answers at once
  it includes waiting for the other conversations' turns); the per-layer memory figures
  come from the model files' headers and are estimates of what a Mac really uses (5% is added
  for working room; conversations use more: see above). Tensors no text slice loads (a vision
  tower, an extra head) are not counted; `./swarm model-layout` lists them.
- No tools / function calling, no images, no `n > 1`, no logprobs on the endpoint.
- Workers pass data through the coordinator (never straight to each other), which costs one
  network round trip per Mac per token.
