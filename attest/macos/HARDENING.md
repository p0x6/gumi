# Hardening the app and the worker (macOS)

UNTESTED ON A MAC. This is the configuration that makes attestation mean something: without it, an
attested key can still live in a process that a user can read or modify. Cross-reference
`macapp/SIGNING.md` (the signing/notarisation commands) — this file adds the attestation- and
isolation-specific settings.

## 1. Hardened Runtime + library validation (so the attested binary is the binary)

Sign the app and the `attest-helper` with the Hardened Runtime and **library validation on**
(library validation is included by `--options runtime` unless you add the disable entitlement — so
simply do NOT add `com.apple.security.cgroup...` or `disable-library-validation`). Library
validation means the process can only load Apple-signed or same-team-signed code, so a user cannot
inject a dylib that logs hidden states.

Entitlements to AVOID on the worker (each one weakens the attestation story — do not add them):

- `com.apple.security.get-task-allow` — lets a debugger attach. MUST be absent in a release build.
  (It is present in debug builds; ship a release build.)
- `com.apple.security.cs.disable-library-validation` — allows loading foreign code.
- `com.apple.security.cs.allow-dyld-environment-variables` / `allow-unsigned-executable-memory` /
  `disable-executable-page-protection` — each one opens a way to run unsigned code in-process.

Entitlements the App Attest path REQUIRES (App Attest works only inside the signed app, not a bare
CLI tool):

- `com.apple.developer.devicecheck.appattest-environment` = `production` (or `development` while
  testing). Needs a provisioning profile and a Developer ID / Apple Developer Program membership.

Sign (release), from `macapp/SIGNING.md`'s step 2, with an entitlements file that includes the
App Attest environment and NONE of the weakening entitlements above:

    codesign --force --options runtime --timestamp \
      --entitlements macapp/Resources/Swarm.entitlements \
      --sign "Developer ID Application: YOUR NAME (TEAMID)" \
      macapp/build/Swarm.app

Then notarise and staple (SIGNING.md steps 3–5). Notarisation is what lets the app open on other
Macs without a Gatekeeper warning; a user who sees a tampered copy refused is the point.

Verify no debug entitlement slipped in:

    codesign -d --entitlements :- macapp/build/Swarm.app | grep -i get-task-allow   # expect: nothing

## 2. The attested key must live where only the app can assert it

App Attest and the Secure Enclave key are bound to the app's identity by the platform; the
Hardened Runtime + library validation + notarisation above are what make "this app" a meaningful
statement. On a managed Mac, also run the worker as the non-login service account
(`install_worker.sh`), so no ordinary user shares its process.

## 3. Thunderbolt / DMA (this is the one that defeats everything above)

A Thunderbolt or PCIe device with DMA can read the worker's memory directly, bypassing every OS
check and every attestation — the research findings list a physical/DMA interposer as explicitly
out of scope for attestation. On Apple Silicon, DMA is gated by the IOMMU and by macOS's
device-access policy; harden it:

- **Require the login/unlock before accessioning Thunderbolt devices.** macOS prompts to "Allow
  accessories to connect"; set it to **Ask Every Time** / **Always Ask** (System Settings >
  Privacy & Security). Via MDM, set the allowed-accessories policy to require authorisation.
- **For a fleet that serves sensitive work: disallow new Thunderbolt/USB accessories entirely**
  through the MDM restrictions payload, or physically lock the ports. This is the only way to keep
  the DMA attack out.
- **When to REQUIRE it:** a network running at policy `managed` for anything sensitive should treat
  DMA control as mandatory, because without it the attestation guarantee is only "no *software*
  path for a non-admin user" — a person with physical access and a Thunderbolt interposer still
  wins. State this to users (the threat model does).

Honest bottom line: items 1–2 raise the bar against software attacks by a non-admin user; item 3 is
about the physical attack that attestation cannot address. Attestation is about WHO runs the code;
none of it hides the data from a machine whose hardware the attacker controls.
