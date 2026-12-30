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

## Also open
- keep the GPU warm during an answer (burst-bench decides)
- give back part of a slice instead of all of it (needs Engine.reslice)
- several steps in flight per Mac (send-ahead beyond the first slice's time)
- attestation and send-ahead wired into the service and the app's window
- backup coordinator wired into the beta
- per-slice download tested against the real hub
- Rust port of the node core once the protocol stops moving
- fleet measurement (sampler via MDM) to learn how much memory a real fleet offers
