# Swarm: pool Macs to run one large model

**Start here: [BETA.md](BETA.md)**, the quick start for two Macs. In short:

    ./setup.sh && ./swarm get-model      # once on the first Mac (about 23 GB); the others can fetch only
                                         # their share later: ./swarm get-model --for-plan
    ./swarm init && ./swarm up           # first Mac; init prints an invite line
    ./swarm join swarm1:... && ./swarm up   # every other Mac (paste the invite)
    ./swarm chat                         # on the first Mac; or point an OpenAI client at http://127.0.0.1:8080/v1

Status, honestly: the layer-split model has run on two real Macs (M5 Pro + M4 Max, 28.9 tokens/s
over Wi-Fi) with the older hand-driven commands (`chat-demo`, `serve-slice`). The beta commands above are tested end to end on Linux with
stand-in models and virtual Macs (`./swarm beta-test`; `node/README.md`), and **have not yet been
run on a Mac**.

The rest of this folder is the research prototype the beta is built from, and its measurement
kit. `./swarm` with no arguments lists every command.

From Terminal (double-clicking downloaded scripts is blocked by macOS; if even Terminal refuses,
run `xattr -dr com.apple.quarantine .` in this folder once):

    ./setup.sh        # once: makes a private Python environment in .venv
    ./swarm           # lists every command
    ./swarm demo      # a chain of processes keeps answering correctly while one is killed

`./setup.sh` installs nothing outside this folder. Most `./swarm` commands run
it for you the first time. To remove everything, delete the folder (and `~/.swarm`).

## What is here

| Folder | What it is | Status |
|---|---|---|
| `node/` | **The beta**: `init`, `join`, `up`, `chat`, `status`, the OpenAI-compatible endpoint, automatic layout and recovery | Passes its end-to-end tests on Linux with virtual Macs; never run on a Mac |
| `kit/` | Measurements for real Macs: hop delay, departure signals, real-model slicing, replay cost, output fingerprint | Never run on a Mac |
| `prototype/` | The chain as separate processes over real sockets, with standbys, hedging, a floating spare and goodbyes | Passes on Linux with a stand-in model; one machine only |
| `prototype/engines/` | The adapter that runs a slice of a real model with MLX | Ran a 35B model as slices on two Macs (hand-driven commands) |
| `join/` | Invite-code enrolment and mutually authenticated, encrypted connections | Passes on Linux; discovery untested on macOS |

## Suggested order on a Mac

1. `./swarm info` and `./swarm signals-history`: no install, a few seconds.
2. `./swarm demo` and `./swarm test`: installs the environment, then shows the
   mechanisms working with a stand-in model.
3. `./swarm hop-listen` on one Mac and `./swarm hop --to <address>` on the other.
4. `./swarm smoke`, then `./swarm slice-test` (downloads about 23 GB).

Each part has its own README with details and a list of what is unverified.

## Real text, secure chain, owner guard (prototype checks)

`Run-chat-check.command` (from Terminal: `./Run-chat-check.command`). It uses the tiny test model, so it can
run while the large model is still downloading. It sends a real prompt through
three worker processes, kills one mid-answer, runs the same chain with every
process enrolled in a private network, and tries the owner guard's readings.

To watch the owner guard decide live (it loads nothing):
`./swarm guard-watch --slice-gb 16`

## Where the model goes

`./swarm get-model` downloads the model named in `models.env` into
`models/` inside this folder (about 23 GB; it says the size and asks first). To use it on a
second Mac, copy the `models` folder across (AirDrop, an external disk, or over a Thunderbolt
cable) into the same place there, or let that Mac fetch only the weight files its own layers
are in: `./swarm get-model --for-plan` while its node runs (BETA.md, "Only the files a Mac
needs"). `./swarm model-layout` prints which file holds which layers.

## Requirements

- `./setup.sh` needs Python 3.10 or newer, or `uv`. The Python that ships with
  macOS is older; the script offers to fetch `uv`, which downloads a private
  Python into this folder.
- The real-model commands need an Apple Silicon Mac.
