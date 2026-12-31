# Changelog

## 0.1-beta2 (30 December 2026)

- Health checks: a Mac that goes quiet is suspected, then probably gone, then gone, judged against that
  link's normal rhythm. A short dropout resumes without reloading. `./swarm health`; `up --old-timeouts`
  brings the old rule back. Tested in simulation only.
- Conversations waiting behind a long step are no longer mistaken for a dead Mac.
- Numbers-only usage history: `./swarm history`.
- The owner guard offers memory more realistically on Macs that use most of theirs for cache.

## 0.1-beta

- First version used on two real Macs: `init`, `join`, `up`, `chat`, `status`, `bench`, the dashboard and the
  OpenAI-compatible API.
