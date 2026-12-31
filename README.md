# Gumi

**Run an open-weight model that is too big for one Mac, on the spare memory of several.**

The model's layers are split across Apple Silicon Macs on the same network. You chat with it in
the terminal, or point any OpenAI-compatible program at it. It works over ordinary Wi-Fi, without
the internet, and it is built for laptops: people close them, unplug them and need them back.

> [!WARNING]
> **Early beta.** It has run on two Macs. It has not been audited, and
> **every Mac that takes part could recover what you type.** Use it only among people who trust each
> other. See [what it does and does not protect](docs/privacy.mdx).

*Gumi* (組, said "GOO-mee") comes from the Japanese word for a crew: people who work together.

## Quick start

You need two Apple Silicon Macs on the same network and about 23 GB of disk on the first.

```bash
# on both Macs: installs the `gumi` command (needs access to this repository while it is private)
git clone git@github.com:p0x6/gumi.git && cd gumi
./install.sh

# on the first Mac
gumi get-model          # says the size and asks first
gumi init               # prints an invite
gumi up                 # leave it running

# on the other Mac: paste the invite that init printed
gumi join gumi1:...
gumi up

# back on the first Mac, in a second window
gumi chat
```

Update with `gumi update`. Full guide: [docs/quickstart.mdx](docs/quickstart.mdx).

## Is this for you?

| Your situation | Use this? |
|---|---|
| The model fits on one of your Macs | No. One Mac alone is faster. |
| It fits on none of them, but would fit on several together | Yes, that is the point. |
| You have a rack of machines that never leave | Look at [exo](https://github.com/exo-explore/exo) or MLX's own distributed mode first. |
| You need prompts hidden from the Macs doing the work | No. Nothing here can do that today. |

## What works today

| Part | State |
|---|---|
| Splitting a 35B model across two Macs | **Works on real Macs** (M5 Pro + M4 Max, over Wi-Fi) |
| Encrypted private network, invites, chat, OpenAI-compatible API | **Works on real Macs** |
| Several conversations at once | **Works on real Macs**: 500 benchmark runs, four at a time, no failures |
| Health checks and resuming after a dropout | Tested in simulation only |
| Handing over when a Mac leaves | Tested in simulation only |
| Stepping aside for the Mac's owner (memory, battery, lid) | Partly tried on real Macs |
| macOS app | Written, never compiled |
| More than two real Macs | Never tried |

Measured speeds, and how they were measured: [docs/performance.mdx](docs/performance.mdx).

## Find your way around

| Folder | What it is |
|---|---|
| [`node/`](node/README.md) | The product: network, planner, chat, API, health checks |
| [`prototype/`](prototype/README.md) | The chain protocol and engines that `node/` is built on, and the experiments |
| [`guard/`](guard/README.md) | Decides when a Mac may help and when it must stop |
| [`join/`](join/README.md) | Invites, certificates, encrypted connections |
| [`attest/`](attest/README.md) | Checking that a Mac runs unmodified code (not connected yet) |
| [`macapp/`](macapp/README.md) | The macOS app |
| [`kit/`](kit) | Measurements for real Macs |
| [`docs/`](docs) | The documentation site |

## Contributing

Reports from real Macs are the most useful thing you can send. Start with
[CONTRIBUTING.md](CONTRIBUTING.md); if you work with a coding agent, it should read
[AGENTS.md](AGENTS.md). Found a security problem? [SECURITY.md](SECURITY.md).

## License

[Apache 2.0](LICENSE): free to use, change and share, including at work and in commercial products. Everything in this
repository is covered. Separate paid features for large organisations may come later; what is here stays free.

Models are downloaded separately and have their own licenses.
