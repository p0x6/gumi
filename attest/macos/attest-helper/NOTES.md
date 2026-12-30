# attest-helper — notes for the first build

**This code was written on Linux and has never been compiled or run.** No Swift compiler was
available, so not even a syntax check was done. Treat the first build as a review. Below is every
Apple API the helper uses, with an uncertainty flag, ordered by how likely each is to be the thing
you have to fix — and, more important, two correctness gaps that must be closed before the
App Attest path can be called "verified".

## The two correctness gaps (read first)

**G1. App Attest assertion format (BLOCKING for the app-attest path).** The real App Attest
*assertion* is a CBOR object `{ signature, authenticatorData }` whose signature is over
`SHA256(authenticatorData || clientDataHash)` — not a bare ECDSA signature over the challenge. The
Python `AppAttestAttestor` currently verifies a bare ECDSA signature over the challenge by the
credCert's key. These do not match. The correct fix is in Python: parse the assertion CBOR and
recompute the App Attest digest, and parse the attestation object's `attStmt.x5c` to get the
credCert chain and the attested key. The helper already emits the raw objects
(`apple_attestation_cbor`, `apple_assertion_cbor`) for exactly this. **Until that is done, do not
run a network at policy `app-attested` and believe it** — the managed path does not have this
problem (it signs with a plain `SecKey`, which `dgst -sha256 -verify` checks directly), so an
MDM-enrolled fleet at policy `managed` is the path that works end to end.

**G2. Claim extraction from certificates.** On both paths the attested posture (SIP, secure boot,
kext policy, enrolled identifier, MDM identity) lives in Apple's own certificate extension OIDs on
the leaf. The Python verifier reads claims from the verified certificate, so the leaf must actually
carry them — which depends on the ACME/MDM configuration (see `../mda.mobileconfig`). Mapping
Apple's OIDs to the normalised claim keys (`sip`, `secure_boot`, `kext`, `mdm`, `udid`) is not
implemented; `attestor.py` reads a generic enterprise-OID extension today (what the fixtures use).
Fill in `SecCertificateCopyValues` + the real Apple OIDs, and have the provisioning emit them.

## Apple APIs used, with uncertainty flags

- **`DCAppAttestService.shared` / `.isSupported` / `.generateKey` / `.attestKey` / `.generateAssertion`**
  (DeviceCheck). UNCERTAIN: availability on macOS is new (findings: macOS 27 for full apps in a
  user context; NOT daemons/system extensions). Guarded with `#available(macOS 27, *)`. Needs the
  `com.apple.developer.devicecheck.appattest-environment` entitlement and a provisioning profile,
  so it works only inside the signed `Swarm.app`, never from a bare CLI build.
- **`CryptoKit.SHA256`**. Low risk (macOS 10.15+).
- **`SecItemCopyMatching` with `kSecClassIdentity`**. UNCERTAIN: the query needs the label the MDM
  gave the identity; set `kSecAttrLabel` to the profile's certificate name. Returns nil with no
  profile installed (that is how `capabilities` reports `managed_identity:false`).
- **`SecIdentityCopyPrivateKey`, `SecIdentityCopyCertificate`**. Low risk.
- **`SecKeyCreateSignature(.ecdsaSignatureMessageX962SHA256)`**. Low risk; produces a DER ECDSA
  signature that OpenSSL's `dgst -sha256 -verify` accepts. This is why the managed path round-trips.
- **`SecTrustCreateWithCertificates`, `SecTrustCopyCertificateChain`** (macOS 12+). UNCERTAIN: on
  older SDKs use `SecTrustGetCertificateAtIndex`. Only used to collect intermediates for the chain.
- **`SecCertificateCopyData`**. Low risk (DER of a cert).
- **`Bundle.main.bundleIdentifier` / Info.plist `SwarmTeamIdentifier`**. For the app id; override
  with `SWARM_APP_ID` in a bare build. Must equal `policy.expected_app_id` on the verifier.
- **`ProcessInfo`, `Host.current()`, `FileManager`**. Low risk.

## What is deliberately simple

- One JSON object on stdout, diagnostics on stderr, so the node parses stdout cleanly.
- The attested App Attest key id is cached in `~/.swarm/appattest-keyid`; delete it to re-attest
  from scratch.
- No CBOR library is vendored. G1/G2 need one (e.g. SwiftCBOR) or a hand-written decoder of the
  fixed App Attest layout.

## What to send back when it fails

- Build failure: `build-log.txt`, `swift --version`, `sw_vers`.
- `capabilities` output on the target Mac (shows macOS version, app_attest, managed_identity).
- For the managed path: whether `attest/macos/mda.mobileconfig` is installed and what label the
  identity has in Keychain Access.
