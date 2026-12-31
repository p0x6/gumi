# Attested, hardened workers

A defensive **admission-control and integrity** layer: a Mac only accepts work from, and only
sends work to, other Macs that can prove they are genuine, unmodified, security-enabled Macs
running the official unmodified app. On a managed company fleet this means an ordinary (non-admin)
user cannot quietly run a tampered worker that logs what passes through it.

**It is not secrecy of data from a participating machine, and it cannot be.** Every worker in the
chain receives the hidden states it computes on in the clear, and with public weights those invert
back to the prompt. This layer decides **who** runs the code and **how trusted** each machine is —
identity and integrity — not whether the data is hidden from that code. The strongest honest claim,
and only for a managed Mac whose user is not an administrator, is:

> *prompts are not accessible to the device's user through supported macOS mechanisms on an
> attested, unmodified Mac*

See `THREAT_MODEL_ADDED.md` for the full policy matrix and the exact allowed/forbidden claims.

## What it addresses, and what it does not

**Addresses:** a tampered or non-official worker; a non-Apple machine posing as a Mac; a Mac with
SIP off or secure boot reduced (managed); a device not in the fleet's MDM (managed); replay and
relay of attestation evidence (channel binding); attempts to downgrade or skip attestation.

**Does NOT address:** the machine's **owner / root / administrator** (on an unmanaged Mac the owner
is always admin; on a managed Mac the point is that ordinary users are not); a **physical / DMA
(Thunderbolt) attack**; a **compromised MDM**; a **malicious coordinator**; and, fundamentally,
**secrecy of the data from any machine that processes it**.

## The three policy levels

- **open** — today's behaviour. Attestation optional, network loudly labelled insecure. For owners
  who already trust each other.
- **app-attested** — every node must pass App Attest (macOS 27+). The path for an unmanaged network
  (e.g. friends), where there is no MDM and every owner is an administrator. *(See gap G1 in the
  threat model: the App Attest assertion format still needs bridging before this level is trustworthy.)*
- **managed** — every node must pass Managed Device Attestation with the fleet's MDM identity. The
  path for an MDM-enrolled company fleet, where ordinary users are not administrators. This is the
  path that round-trips end to end today.
- **mixed** — per-node requirements.

## Try the dev path here (no Mac, no model, no network)

Three commands, from the gumi folder:

    scripts/dev attest-test        # the test suite (57 checks) with fake Apple roots and fixtures
    scripts/dev attest-selftest    # an end-to-end demo: managed admit, relay refusal, routing, who-saw
    scripts/dev attest-status      # the attestation of each Mac from a running node (or how to try selftest)

All three need only Python's standard library and `openssl`. The fixtures build fake App Attest /
Managed Device Attestation roots so the protocol and policy logic run anywhere; the VERIFICATION
logic exercised is the same logic that runs against real evidence.

## Setup for a managed fleet (the strong path)

1. **MDM-enrol the Macs and keep users off admin.** This is the premise; without it, nothing below
   is more than admission control against software.
2. **Provision a Managed Device Attestation identity** on each Mac via ACME `device-attest-01`.
   Build it in your MDM console (Iru/Kandji/Jamf/Mosyle); `macos/mda.mobileconfig` is a documented
   skeleton of the ACME payload and the app-lock restrictions.
3. **Harden the app and worker:** sign with Hardened Runtime + library validation, notarise, no
   `get-task-allow`; run the worker as the non-login service account
   (`attest/install_worker.sh install`). See `macos/HARDENING.md` and `../macapp/SIGNING.md`.
4. **Control Thunderbolt/DMA** (require accessory authorisation or disallow new devices) — the one
   attack attestation cannot address. See `macos/HARDENING.md`.
5. **Set the network policy to `managed`** with the fleet's MDM identity and the MDA roots, and set
   each user's `min_route_level` to `managed` (see `CONTROL_API_ADDED.md`).

## Setup for a friends' network (the lighter path)

1. Everyone on **macOS 27+**; build and run the official signed app (`../macapp/build.sh`, then sign
   per `../macapp/SIGNING.md`).
2. Set the network policy to **app-attested** with the App Attest root and the app id.
3. Understand the limit: every owner is an administrator of their own Mac, so this proves the app
   and the hardware, not secrecy from the owner. For anything sensitive, that is not enough — use a
   managed fleet or do not put sensitive prompts through other people's machines.

## Launcher lines to add to `gumi`

Add these three cases next to the existing `guard-selftest` / `beta-test` cases (do not edit the
launcher as part of this layer — these are for whoever maintains it):

    attest-test)     exec "$(light_py)" "$ROOT/attest/tests/run_tests.py" "$@" ;;
    attest-selftest) exec "$(light_py)" "$ROOT/attest/cli.py" selftest "$@" ;;
    attest-status)   exec "$(light_py)" "$ROOT/attest/cli.py" status "$@" ;;

(`light_py` is the system `python3`; none of these needs MLX or a model.)

## Files

| File | What | Tested here |
|---|---|---|
| `cryptoutil.py` | openssl wrappers: P-256 keys, sign/verify, cert-chain verify, claim extension | via the suite |
| `attestor.py` | `Attestor` interface, `AttestationResult`, `Policy`, the three back ends, claim vocabulary | yes |
| `policy.py` | `NetworkPolicy` (open / app-attested / managed / mixed), level ordering | yes |
| `admission.py` | challenge-response, channel binding (nonce + TLS key), admit/refuse | yes |
| `membership.py` | per-member record, re-check, drop, routing filter, "who could see this" | yes |
| `fixtures.py` | fake Apple roots + fixture evidence helper (NO Apple contact) | — |
| `cli.py` | `test` / `selftest` / `status` | demo/selftest paths |
| `tests/run_tests.py` | 57 checks | — |
| `macos/attest-helper/` | Swift helper: App Attest + Managed Device Attestation evidence as JSON | **UNTESTED ON A MAC** |
| `macos/com.gumi.worker.plist`, `install_worker.sh` | hardened worker as a non-login service account | **UNTESTED ON A MAC** |
| `macos/mda.mobileconfig` | MDM profile skeleton (ACME device-attest-01 + app lock) | **UNTESTED** |
| `macos/HARDENING.md` | entitlements, notarisation, Thunderbolt/DMA | — |
| `CONTROL_API_ADDED.md` | status/settings/chat fields for the node to merge | — |
| `THREAT_MODEL_ADDED.md` | policy matrix, allowed/forbidden claims, for join/THREAT_MODEL.md | — |

## Status

The protocol and policy logic are tested on Linux with fakes (`scripts/dev attest-test`, 57 checks).
Everything macOS-specific — the Swift helper, the LaunchDaemon, the MDM profile, the real App
Attest / Managed Device Attestation calls — is UNTESTED ON A MAC and marked as such. Two open gaps
(G1 App Attest assertion format, G2 claim-OID mapping) are documented in the threat model and the
helper NOTES and must be closed before the `app-attested` level is relied on.
