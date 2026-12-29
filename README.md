# Swarm: one folder, one installer, one command

On a Mac, the simplest way: double-click `Run-quick-check.command` in Finder.
It installs what is needed, runs every check that needs no large download and
saves the output in `results/`. `Run-model-tests.command` does the same for
the real-model tests (about 23 GB the first time).

From Terminal:

    ./setup.sh        # once: makes a private Python environment in .venv
    ./swarm           # lists every command
    ./swarm demo      # a chain of processes keeps answering correctly while one is killed

`./setup.sh` installs nothing outside this folder. Most `./swarm` commands run
it for you the first time. To remove everything, delete the folder.

## What is here

| Folder | What it is | Status |
|---|---|---|
| `kit/` | Measurements for real Macs: hop delay, departure signals, real-model slicing, replay cost, output fingerprint | Never run on a Mac |
| `prototype/` | The chain as separate processes over real sockets, with standbys, hedging, a floating spare and goodbyes | Passes on Linux with a stand-in model; one machine only |
| `prototype/engines/` | The adapter that runs a slice of a real model with MLX | Never run against MLX |
| `join/` | Invite-code enrolment and mutually authenticated, encrypted connections | Passes on Linux; discovery untested on macOS |

## Suggested order on a Mac

1. `./swarm info` and `./swarm signals-history`: no install, a few seconds.
2. `./swarm demo` and `./swarm test`: installs the environment, then shows the
   mechanisms working with a stand-in model.
3. `./swarm hop-listen` on one Mac and `./swarm hop --to <address>` on the other.
4. `./swarm smoke`, then `./swarm slice-test` (downloads about 23 GB).

Each part has its own README with details and a list of what is unverified.

## New: real text, secure chain, owner guard

Double-click `Run-chat-check.command`. It uses the tiny test model, so it can
run while the large model is still downloading. It sends a real prompt through
three worker processes, kills one mid-answer, runs the same chain with every
process enrolled in a private network, and tries the owner guard's readings.

To watch the owner guard decide live (it loads nothing):
`./swarm guard-watch --slice-gb 16`

## Where the model goes

`./swarm get-model` downloads the model named in `models.env` into
`models/` inside this folder (about 23 GB). To use it on a second Mac, copy
the `models` folder across (AirDrop, an external disk, or over a Thunderbolt
cable) into the same place there; no second download is needed.

## Requirements

- `./setup.sh` needs Python 3.10 or newer, or `uv`. The Python that ships with
  macOS is older; the script offers to fetch `uv`, which downloads a private
  Python into this folder.
- The real-model commands need an Apple Silicon Mac.
