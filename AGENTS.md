# Instructions for coding agents

Read this before changing anything. People should read [CONTRIBUTING.md](CONTRIBUTING.md) too.

## What this is

One language model, split by layers across several Macs. Python, with a Swift macOS app.

## Commands

```bash
./setup.sh                                  # private Python environment in .venv
scripts/dev test                                # everything that runs without a Mac or a model
python3 node/tests/run_tests.py --fast      # the product, about 2.5 minutes
python3 node/tests/run_tests.py             # all of it, 15 minutes or more
python3 node/tests/run_tests.py --list      # names; run one with --only NAME
python3 guard/tests/run_tests.py            # the owner guard, seconds
scripts/test-install.sh                     # installs gumi like a user would and runs two "Macs"
cd docs && npx mint validate                # the documentation site
```

The full node suite needs `pip install huggingface_hub` for its download tests.
Tests use a stand-in model and "virtual Macs" (separate processes on one machine).

## Where things are

| To change | Look in |
|---|---|
| The `gumi` command | `node/guminode/cli.py`, `pyproject.toml`, `install.sh` |
| Developer commands | `scripts/dev` |
| Which Mac gets which layers | `node/guminode/plan.py` (pure functions) |
| Building, rebuilding, conversations | `node/guminode/service.py` |
| Is a Mac gone? | `node/guminode/health.py`, `chain.py`, `node/HEALTH.md` |
| OpenAI-compatible API | `node/guminode/api.py` |
| Dashboard and app API | `node/guminode/control.py`, `node/CONTROL_API.md` |
| Running layers with MLX | `kit/mlx_engine.py` |
| Wire format and chain protocol | `prototype/gumichain/` |
| Certificates and invites | `join/guminet/` |
| Machine checks | `scripts/check.sh` |

## Rules that must not be broken

1. **Never produce a wrong token.** An answer may pause or stop with an error. It must never
   continue from wrong, missing or repeated state. Any change to resend, resume, roll back or
   hand over needs a test that compares the tokens with an undisturbed run.
2. **Never record content.** No prompts, answers, token ids, app names, window titles, Wi-Fi names
   or network addresses in logs, history, benchmark files or test fixtures. Numbers and device ids only.
3. **The owner comes first.** Nothing may take memory beyond what the guard offers, or keep a Mac
   busy when its guard says stop.
4. **Do not weaken security to make a test pass.** Connections stay mutually authenticated.
   `--insecure` is for debugging and must keep saying so loudly.
5. **`kit/mlx_engine.py` and `prototype/engines/mlx_engine.py` stay byte-identical.** Change both.
6. **Raise `VERSION` in `prototype/gumichain/wire.py`** when old and new versions could no longer
   understand each other.

7. **Model output is never acted on.** Nothing may run, open, evaluate or write to a file what a model wrote, or use it to choose a
   command, address or path. No built-in tools for the model. Show it only through `terminal.clean()` in a Terminal and as plain text
   (`textContent`) in a page. The same goes for names and messages from other Macs.

## Say only what is true

- "Works on a Mac" means someone ran it on a Mac. Otherwise write "tested in simulation".
- Simulated or estimated numbers are labelled as such, next to the number.
- **Every participating Mac can recover the prompt.** Never write that prompts are hidden from
  members, or use "end-to-end encrypted", "zero-knowledge", "confidential computing" or "audited".
- Do not claim to be first. Petals, Parallax and exo came before us.
- If a test fails, say so and include the message. Do not loosen it to make it pass.

## Working style

- Never commit to `main`. Branch from it as `feat/...`, `fix/...`, `refactor/...`, `perf/...`, `docs/...`, `test/...` or
  `chore/...`, one piece of work each, and open a pull request.
- Commit messages are `kind(part): what it does`, at most 72 characters, for example `fix(guard): count free memory
  correctly`. Check with `scripts/check-commits.sh`. Use the git identity of the person you work for; never set one.
- Small, focused changes. Every bug fix comes with a test that fails without it.
- Python: standard library and numpy only in `node/`, `guard/` and `join/`. `mlx-lm` is loaded only by the
  engine. Ask before adding a dependency.
- Match the surrounding code. Comments explain why, not what.
- Update the documentation in the same change: the page in `docs/` for users, the README beside the
  code for developers.
- Never run `sudo`, install helpers, download models or change system settings without being asked.
- Do not commit `models/`, `.venv/`, results, keys, or anything from `~/.gumi`.
