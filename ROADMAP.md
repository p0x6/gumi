# Roadmap notes

Things decided or raised but not built. Newest first.

## Placement: which Mac holds which model's layers (raised 2026-12-30)

Today the planner places ONE model, once, by offered memory and link time. With several
models and many Macs this becomes a placement problem to optimise continuously.

Inputs worth using (most are already measured or logged, numbers only):
- reliability per Mac: share of working hours online, typical session length, how often it
  leaves without warning (signals-history, guard risk score, membership last-seen)
- capacity per Mac: memory it really offers over the day (guard budget), disk free, chip speed
- links: measured round trip and kind (Wi-Fi / Ethernet / Thunderbolt) between each pair
- demand: requests per model per hour, where requests come from (which Mac / which site),
  how many conversations run at once
- cost of moving: bytes to download, time to load, what is already on disk or in file cache

Ideas raised:
- several models stored across the fleet; the most-used model gets the most reliable Macs
  and the most copies; rarely used models live on disk only and load on demand
- co-locate layers near the users who ask (same site, same switch, same cable), and put
  the first slice on the requester's own Mac where possible
- priority between models and between users when memory is short

Likely shape: a scoring planner (expected availability x speed, minus move cost) with
hysteresis so it does not thrash, re-run between answers; borrow from cache placement and
replica placement in storage systems rather than inventing from scratch.

Cheap to do now so the data exists later: keep per-Mac uptime history, per-model request
counts and request origin (counts only, no content) in the coordinator's numbers-only log.

## Roles are discovered, not configured (raised 2026-12-30)

Goal: pooled spare capacity that behaves like a dedicated machine during business hours,
with no one assigning roles by hand. The system should notice what each Mac is like and
use it accordingly, and keep re-learning.

Signals -> what they suggest (all already readable, numbers only):
- no battery (Mac mini, Studio, iMac), always on mains, wired link, online for days
  -> anchor: coordinator or its backup, spares, the slices nobody else holds
- meeting-room or kiosk machine: on all day, idle except in short bursts -> anchor with a
  "busy now" back-off (camera/mic or display activity), ideal overnight and between meetings
- docked laptop: mains + external display + wired or strong Wi-Fi, sessions of hours
  -> backbone: primary slices of the busiest model
- laptop on Wi-Fi at a desk -> ordinary worker
- laptop on battery, just woken, weak signal, history of short sessions -> spare / overflow only
- time of day and weekday patterns per Mac -> pre-load before it usually arrives, hand off
  before it usually leaves

Automatic decisions to build on top:
- role score per Mac from history (uptime share, session length, unwarned drops, link kind,
  offered memory, chip speed), refreshed daily; hysteresis so roles do not flap
- sizing: how many Macs to keep loaded for the demand seen at this hour last week, plus a
  margin from measured availability; say so when the fleet is too small
- a cap on how hard each Mac's GPU is driven (duty cycle, thermal state), tighter for a
  laptop in use than for an idle desktop
- a router across many chains (least busy, conversation affinity, priorities, per-user limits)
- targets to steer by: available 99.5% of business hours, >= 20 tokens/s per stream,
  < 2 s queued, < 1 s pause when a Mac leaves

## Also open
- keep the GPU warm during an answer (burst-bench decides)
- give back part of a slice instead of all of it (needs Engine.reslice)
- several steps in flight per Mac (send-ahead beyond the first slice's time)
- attestation and send-ahead wired into the service and the app's window
- backup coordinator wired into the beta
- per-slice download tested against the real hub
- Rust port of the node core once the protocol stops moving
- fleet measurement (sampler via MDM) to learn how much memory a real fleet offers
- true batching: compute several conversations in one engine step. Today they take turns, so the
  busiest Mac limits the total (about 100 steps/s on the two Macs measured)
- balance layers by measured time, not only by memory (in the optimizer, not connected yet)
- Windows and Linux: native clients sharing the protocol and, later, a Rust core; each platform with its
  own engine. Chains of one platform first: numbers differ between engines
- `bench` adds up each conversation's own speed; it should also print tokens delivered per second
- `./swarm update`: signed releases, checked before use, back to the old version if the new one fails.
  The signing key never sits on the coordinator
