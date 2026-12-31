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
./swarm test
```

More: [docs/contributing/testing.mdx](docs/contributing/testing.mdx) and
[docs/contributing/architecture.mdx](docs/contributing/architecture.mdx).

## Pull requests

1. One change per pull request. Smaller is reviewed sooner.
2. A bug fix comes with a test that fails without the fix.
3. Run `./swarm test`, and say if anything failed.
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
