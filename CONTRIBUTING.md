# Contributing

Thank you for considering it. This is an early project with two real Macs behind it, so a careful
report from yours is worth as much as code.

## Ways to help

- **Try it and tell us what happened.** Use the "Report from a real Mac" form. "It worked" counts.
- **Report a bug** with the bug form.
- **Fix something.** Small fixes: open a pull request. Anything larger: open an issue first, so nobody
  builds something that cannot be merged.
- **Improve the docs.** If you had to guess, the docs were wrong.

Security problems go through [SECURITY.md](SECURITY.md), not a public issue.

## Set up

You need Python 3.10 or newer, or [uv](https://docs.astral.sh/uv/). No Mac and no model are needed for
most work: the tests use a stand-in model and pretend Macs.

```bash
git clone <this repository>
cd <the folder>
./setup.sh
scripts/dev test
```

`scripts/dev` is for developers: `scripts/dev help` lists the tests, experiments and measurements, and any other command, such as
`scripts/dev up`, runs `gumi` with the code in your clone. `./install.sh --from .` installs your clone as the `gumi` command.

More: [docs/contributing/testing.mdx](docs/contributing/testing.mdx) and
[docs/contributing/architecture.mdx](docs/contributing/architecture.mdx).

## Branches

`main` always works and is what people run. Everything else is a short-lived branch from `main`, for one piece of work, merged
back with a pull request and then deleted. Name it by kind:

| Prefix | For | Example |
|---|---|---|
| `feat/` | Something new | `feat/update-command` |
| `fix/` | A bug | `fix/reconnect-after-sleep` |
| `refactor/` | Tidier code, same behaviour | `refactor/split-service` |
| `perf/` | Faster or lighter | `perf/batch-steps` |
| `docs/` | Documentation only | `docs/quickstart` |
| `test/` | Tests only | `test/three-macs` |
| `chore/` | Tooling, CI, dependencies | `chore/pin-actions` |

## Commit messages

Commits use the same kinds as branches, with an optional part of the project in brackets:

```text
feat(node): show each Mac's version in status
fix(guard): do not count cached memory as used
docs: explain how to add a third Mac
```

- One line of at most 72 characters that says what the commit does. Add a blank line and details below it if needed.
- Usual parts: `node`, `guard`, `join`, `attest`, `app`, `engine`, `protocol`, `kit`, `optimizer`.
- Add `!` when people have to do something after updating: `feat(node)!: new invite format`.
- Commit under your own name and an email address you are happy to make public.

`scripts/check-commits.sh` checks this, and so does every pull request.

## Pull requests

1. One change per pull request. Smaller is reviewed sooner.
2. A bug fix comes with a test that fails without the fix.
3. Run `scripts/dev test`, and say if anything failed.
4. Say what you ran it on. "Simulation only" is a fine answer; leaving it out is not.
5. Update the docs in the same pull request.
6. If an AI tool wrote a meaningful part, say so. You are responsible for every line either way.

Changes to these need extra care and a clear explanation: resuming and replaying conversations,
certificates and permissions, the owner guard, and anything that writes a log.

## What we will not merge

- Anything that can put prompts, answers or personal details into a log or a file.
- Claims the code does not support, especially about privacy.
- Tools for recovering other people's prompts from the data between Macs.
- Hidden or automatic installation on someone's Mac without their agreement.

## License of contributions

Contributions are accepted under the [Apache 2.0 license](LICENSE), like the rest of the project. Only
submit work you have the right to submit. If you wrote it on your employer's time or equipment, check
with them first.

## Behaviour

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
