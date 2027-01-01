# Changelog

## Unreleased

- `gumi` is now an installed command: run `./install.sh` once, then `gumi` from any folder. New: `gumi update`, `gumi reset`,
  `gumi info`. The old `./gumi` in the project folder is gone; developer tools are in `scripts/dev`.
- Starting no longer waits for a name server, which could take half a minute offline.
- A model process that dies while starting is reported at once, with how it ended and the kind of error. What it wrote
  stays in its own log, because it can include network addresses; `gumi up --debug` shows it.
- Messages appear at once when the output goes to a file or another program.
- `gumi up --sandbox` lets macOS confine the process that runs the model. Not yet tried on a real Mac.
- Control codes in answers, names and messages are no longer passed to the Terminal.
- Models are kept in `~/.gumi/models`. Move an existing `models` folder there.

## 0.1-beta3

- The project is now called **Gumi**. The command is `./gumi` and settings are in `~/.gumi`. Networks from earlier versions are
  not carried over: run `init` and `join` again. Downloaded models can be kept.
- The `.command` files are replaced by `./gumi check`.

## 0.1-beta2 (30 December 2026)

- Health checks: a Mac that goes quiet is suspected, then probably gone, then gone, judged against that
  link's normal rhythm. A short dropout resumes without reloading. `./gumi health`; `up --old-timeouts`
  brings the old rule back. Tested in simulation only.
- Conversations waiting behind a long step are no longer mistaken for a dead Mac.
- Numbers-only usage history: `./gumi history`.
- The owner guard offers memory more realistically on Macs that use most of theirs for cache.

## 0.1-beta

- First version used on two real Macs: `init`, `join`, `up`, `chat`, `status`, `bench`, the dashboard and the
  OpenAI-compatible API.
