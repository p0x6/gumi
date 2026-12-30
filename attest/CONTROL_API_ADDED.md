# Control API additions for attestation (to merge into node/CONTROL_API.md)

These are the fields and endpoints the attestation layer adds. They are written here, NOT in
`node/`, for the node worker to merge; nothing in `node/` is edited by this layer. The data all
comes from `attest/membership.py` (`Membership.status()`, `.who_saw()`, `.can_route()`) and the
network's `attest/policy.py:NetworkPolicy`.

Honesty rule for every field below: a level/claim says what attestation ESTABLISHED about WHO runs
the code. No field asserts that data is secret from a machine. The `who_could_see` summary says so
in words, and the UI should show it.

## GET /api/status — additions

A new top-level `attestation` object:

```json
"attestation": {
  "policy": {"mode": "managed", "default_level": "managed", "per_node": {}, "backends": ["managed"]},
  "min_route_level": "managed",
  "insecure": false
}
```

- `policy.mode`: `open` | `app-attested` | `managed` | `mixed`.
- `min_route_level`: the user's "only route my conversations through nodes at level >= X" setting
  (`none` | `app-attested` | `managed`); `none` means no routing restriction.
- `insecure`: true when `mode` is `open` (shown loudly; the network admits unattested nodes).

Each entry of `nodes[]`, and `me`, gains an `attestation` object:

```json
"attestation": {
  "level": "managed",
  "admitted": true,
  "claims": ["channel_bound","genuine_apple_device","kext_policy","mdm_enrolled",
             "secure_boot_full","sip_enabled"],
  "claims_unestablished": ["hardware_isolation","owner_cannot_read_memory"],
  "app_id": null,
  "mdm": "acme-corp-mdm",
  "admin_posture": "managed device, MDM-enrolled (SIP on, full secure boot, kext policy set)",
  "posture_caveat": "the fleet's MDM is expected to keep ordinary users off administrator; an admin, root, a compromised MDM or a physical/DMA attack still defeats this",
  "age_s": 42.0,
  "expires_at": 1798580300,
  "reasons": []
}
```

- `level`: `none` | `app-attested` | `managed` — what the coordinator actually verified.
- `admitted`: whether this node currently meets the network policy. A node whose attestation
  expired or failed re-attestation shows `admitted:false` and (under `managed`/`app-attested`) is
  dropped from the layout.
- `claims` / `claims_unestablished`: the exact claim strings (vocabulary in `attest/attestor.py`).
  `claims_unestablished` always lists what the back end CANNOT prove, so the UI never overstates.
- `admin_posture` + `posture_caveat`: a short honest description derived from the claims. Show both.

New `warnings[].code` values: `attestation_failed`, `attestation_expired`,
`insecure_open_network` (mode is open), `cannot_meet_route_level` (see routing below).

## GET /api/attestation (new)

The full per-member attestation table and the policy, for a dedicated view:

```json
{"policy": {...as above...},
 "members": [ {"device_id","name", ...the attestation object above...}, ... ],
 "min_route_level": "managed"}
```

## Settings addition (GET/POST /api/settings)

| setting | values | effect | when |
|---|---|---|---|
| `min_route_level` | `none` / `app-attested` / `managed` | only route THIS user's conversations through Macs at attestation level >= X; the coordinator refuses or warns when the available Macs cannot meet it | live |

`min_route_level` is in the `live` list. Setting it to `managed` on a network that is only
`app-attested` will make new conversations refuse (see below); the UI should surface that.

## POST /api/chat — additions

Two things:

1. A pre-flight: if the current `min_route_level` cannot be met by the available Macs for the
   layout, the chat request fails BEFORE any token with a JSON error
   `{"error":{"code":"cannot_meet_route_level","text":"...", "needed":"managed","eligible":N}}`
   (HTTP 409). This is `Membership.can_route(min_level, slices_needed)` returning `refuse`.

2. The final `done` event's `stats` gains a `who_could_see` object — the per-conversation summary
   of which Macs handled this conversation's hidden states and how trusted each was:

```json
"who_could_see": {
  "handlers": [ {"name":"mac-studio","device_id":"...","attestation_level":"managed",
                 "admin_posture":"...", "claims_verified":[...]},
                {"name":"macbook","attestation_level":"app-attested", ...} ],
  "weakest_level": "app-attested",
  "note": "Each Mac listed received this conversation's hidden states in the clear; with public weights those can be turned back into the prompt. Attestation shows who ran the code and how trusted each machine is, not that the data was hidden from it. The conversation is only as protected as its weakest handler."
}
```

The UI should show `who_could_see` both BEFORE a prompt (a preview built from the planned layout
via `/api/attestation` + the current plan) and AFTER (from the `done` stats), so a user can see
exactly which machines will process / did process it, and at what trust level.

## Coordinator behaviour (what the node implements)

- On enrolment and on every reconnect, the coordinator runs the admission challenge-response
  (`attest/admission.py`) over the existing mutual-TLS link: it sends a fresh nonce, the worker
  returns evidence bound to the nonce AND its swarmnet TLS device key, and admission applies the
  network policy. The TLS device key is the one in the certificate of that connection.
- It records each member's result in a `Membership` and re-checks on a timer
  (`Membership.due_for_recheck`, default every 300 s) and on reconnect. A member that stops
  attesting, or whose attestation expires and is not renewed, is dropped (and, under
  `managed`/`app-attested`, removed from the layout — the planner already drops nodes that cannot
  serve).
- The layout/routing honours `min_route_level`: `Membership.route_filter` restricts the Macs the
  planner may use for a conversation; `can_route` decides route/refuse.

## Where the challenge rides

The admission nonce and evidence are small JSON messages. They can ride the standing link as two
new message types (e.g. `attest_challenge` / `attest_evidence`) alongside the existing `hello` /
`node` / `guard` messages in `node/swarmnode/service.py` and the worker side, or piggyback on the
enrolment reply. The channel binding uses the peer's TLS SubjectPublicKeyInfo, available from the
connection's certificate (swarmnet already exposes the peer device id from the same certificate).
