# Attested, hardened workers — threat model addition

To merge into `join/THREAT_MODEL.md`. This builds the first item of that file's list, *"What it
would take to actually protect a conversation from the machines that run it → 1. Attested, hardened
workers"*. Read it as an extension of that list, not a replacement: everything that file says about
mutual TLS, roles, revocation and — crucially — about members seeing data in the clear still holds.

Tested on Linux by `attest/tests/run_tests.py` (57 checks) with fixtures (fake Apple roots and a
fixture evidence helper). The macOS pieces (`attest/macos/`) are UNTESTED ON A MAC.

## What this feature is, and is not

It is **admission control and integrity**: a Mac only accepts work from, and only sends work to,
other Macs that can prove — to the strength the chosen policy requires — that they are genuine,
unmodified, security-enabled Macs running the official unmodified app. The goal is that on a
managed company fleet an ordinary (non-admin) user cannot quietly run a tampered worker that logs
what passes through it. "Enrolled" stops meaning only "someone had an invite".

It is **not secrecy of data from a participating machine**. This is the same hard limit the base
threat model states, and it is unchanged: every worker in the chain receives hidden states in the
clear, and **hidden states remain invertible to the prompt with public weights**. Attestation
decides WHO runs the code and how trusted the machine is; it does nothing to hide the data from
that code. A pass is "these claims held", never "the owner cannot see the data".

## Policy matrix: level → what it resists → what still defeats it

| Policy level | What a node must prove to be admitted | What it RESISTS | What still DEFEATS it |
|---|---|---|---|
| **open** | nothing (attestation optional; loudly labelled insecure) | nothing beyond base mutual TLS: only "is an enrolled member". A copied device key, a tampered worker, a non-Apple machine — all admitted | everything in the rows below; this is today's behaviour, for mutually-trusting owners only |
| **app-attested** (unmanaged Macs, e.g. friends) | App Attest (macOS 27+): a hardware-rooted key in a genuine, Apple-signed copy of THIS app, on a real Apple device with SIP on and full security; a per-connection assertion channel-bound to the node's TLS key | a non-Apple machine; a modified / re-signed / non-official app; a worker with a copied swarmnet key but no attested app key; replay and relay of evidence (channel binding); a daemon pretending to be the app (App Attest refuses daemons) | the machine's **owner, who is an administrator** on an unmanaged Mac (can run under a debugger, read process memory with entitlements, or use a kernel path); a **physical / DMA (Thunderbolt) attack**; a bug in the app itself; see also open-gap G1 below |
| **managed** (MDM fleet) | Managed Device Attestation (ACME device-attest-01): device identity + SIP + secure boot (full) + kext policy + the enrolled-device identifier + the fleet's expected MDM identity; a per-connection assertion channel-bound to the node's TLS key | all of the app-attested row, plus: a device not enrolled in the fleet's MDM; a device with SIP off or secure boot not full; and — by fleet policy, not by this code — an **ordinary user**, who on a managed Mac is not an administrator and so cannot read the worker's memory or attach a debugger (worker runs as a non-login service account, Hardened Runtime, no `get-task-allow`) | **root / an administrator** on the Mac (defeats it by definition); a **physical / DMA attack** (out of scope for attestation per the research findings); a **compromised MDM** (can vouch for a machine it should not, or enrol an attacker's device); a **malicious coordinator** (see below) |
| **mixed** | per-node: a default level plus per-device overrides | each node resists what its own required level resists | each node is defeated by what its own level is defeated by; the conversation is only as strong as the **weakest** Mac it is routed through (the `who_could_see` summary surfaces this) |

### Attacks the protocol itself addresses (tested with fakes)

- **Tampered / unattested worker** under `managed`/`app-attested`: refused (no evidence, or
  evidence that does not verify).
- **Replay** of past evidence: refused (fresh per-connection nonce).
- **Relay / man-in-the-middle** presenting someone else's evidence over its own TLS session:
  refused (the assertion is bound to the responder's TLS device key; the verifier rebuilds the
  binding from the key of the live connection).
- **Downgrade**: a node claiming a weaker policy, or stripping the attestation step, cannot talk a
  `managed`/`app-attested` coordinator down — the required level is the coordinator's, read from
  its own `NetworkPolicy`, never from the node.
- **Expiry**: an attestation older than the policy max age triggers re-attestation; a node that
  stops attesting is dropped.

### Attacks and limits this does NOT address

- **The machine's owner / root / admin.** On an unmanaged Mac the owner is always admin, so
  `app-attested` is admission control against *other* users and software, not against the owner. On
  a managed Mac the guarantee is "no supported software path for a *non-admin* user"; an admin or
  root still wins. The honest sentence (from the research findings) is: *"prompts are not
  accessible to the device's user through supported macOS mechanisms on an attested, unmodified
  Mac"* — and only on a managed Mac whose user is not an administrator.
- **Physical / DMA attack.** A Thunderbolt/PCIe interposer with DMA reads memory directly and
  forges or sidesteps attestation; explicitly out of scope. `attest/macos/HARDENING.md` says how to
  reduce it (require accessory authorisation, or disallow new Thunderbolt devices) and when a
  sensitive fleet must require that.
- **A compromised MDM.** `managed` trusts the fleet's MDM/ACME to attest honestly and to keep users
  off admin. A compromised MDM can vouch for a bad machine. There is no second opinion here.
- **A malicious coordinator.** The coordinator holds the whole prompt and answer as token ids and
  decides the layout; attestation does not constrain it. On a managed fleet the coordinator should
  itself be a managed, attested Mac, but a dishonest coordinator defeats the point regardless. This
  is unchanged from the base threat model's "the coordinator and backup hold the whole prompt".
- **Secrecy of data from any participating machine.** Unchanged and fundamental: see top.
- **Metadata** (timing, length, which experts fire) — not addressed here; see the research findings.

### Open implementation gaps (must be closed before trusting a level)

- **G1 (App Attest):** the Python verifier currently checks a bare ECDSA assertion over the
  challenge; the real App Attest assertion is a CBOR object over a different digest. Until the
  verifier parses the real format (helper already emits it), **do not rely on policy
  `app-attested`**. The `managed` path uses a plain `SecKey` signature and does not have this gap.
  See `attest/macos/attest-helper/NOTES.md`.
- **G2 (claims from certs):** mapping Apple's certificate-extension OIDs to the normalised claim
  keys is not implemented; fixtures use a generic enterprise OID. The real leaf must carry the
  posture claims (ACME/MDM configuration) for `verify` to read them.

## Allowed and forbidden claims (copied from the research findings §7(a), §7(e))

These are the lines a product in this space MAY and MAY NOT say. They are the honesty bar for every
doc, UI string and marketing line about this feature.

**ALLOWED (honest):**
- "Prompts are not accessible to the device's user through supported macOS mechanisms on an
  attested, unmodified Mac." (Managed fleet, non-admin user; this is the strongest honest claim.)
- "A Mac will only accept work from, and only send work to, Macs that prove they are genuine,
  unmodified, security-enabled Macs running the official app."
- "On a managed fleet, an ordinary user cannot quietly run a tampered worker that logs what passes
  through it."
- "Attestation proves who runs the code and how the device is configured; it is identity and
  integrity, not secrecy."
- Statements that name the limits: owner/root, physical/DMA, compromised MDM, malicious coordinator.

**FORBIDDEN (false for anything running on a Mac):**
- "End-to-end encrypted" / "encrypted inference" — TLS between nodes is not that; every node
  computes on plaintext activations.
- "Nodes cannot see your prompt" / "nodes only see meaningless numbers." Hidden states invert at
  ≈100% with public weights.
- "Splitting the model means no single machine sees the whole prompt." Every slice sees enough to
  reconstruct all of it; depth does not help.
- "Zero-knowledge", "confidential computing", "enclave", "hardware-isolated" for the model on a
  Mac. The Secure Enclave holds keys; it does not run the model, and there is no third-party GPU TEE
  on macOS.
- "Like Apple's Private Cloud Compute." PCC rests on Apple-operated attested servers and GPU TEEs.
- "The device owner cannot access your data." At most: not through supported mechanisms on an
  attested configuration (managed, non-admin user).
- "Audited" or "proven" without a published third-party audit.
- Any security claim based on obfuscation, permutation/rotation, secret early-layer weights, or on
  ignoring timing / length / expert-routing metadata.
