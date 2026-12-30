// attest-helper — produces local attestation evidence for the Python node, as JSON.
//
// UNTESTED ON A MAC. This was written on Linux with no Swift compiler and never ran. Treat the
// first build as a review. Every Apple API used is listed in NOTES.md with an uncertainty flag.
//
// The Python node cannot call Apple's attestation APIs, so it shells out to this helper. The
// helper prints ONE JSON object on stdout and nothing else there (diagnostics go to stderr), so
// the node can parse it. Subcommands:
//
//   attest-helper capabilities
//       { "macos": "27.1", "app_attest": true, "managed_identity": true, "team_id": "TEAMID",
//         "app_id": "TEAMID.io.swarm.worker" }
//
//   attest-helper app-attest --challenge <hex>   [--key-id <base64>]
//       App Attest (macOS 27+). First run attests a fresh Secure Enclave key and caches its
//       key id; later runs produce an assertion over the channel-bound challenge. Prints the
//       NORMALISED evidence the Python AppAttestAttestor expects (see below) plus the raw Apple
//       attestation object so a stricter verifier can be added later.
//
//   attest-helper managed --challenge <hex>
//       Reads the Managed Device Attestation identity placed in the keychain by the MDM's ACME
//       device-attest-01 flow, and signs the challenge with it. Prints the normalised managed
//       evidence (certificate chain + assertion + the attested claims read from the leaf).
//
// NORMALISED SHAPES (must match attest/attestor.py):
//   app-attest: {"backend":"app-attest","attestation":{"chain":[leafPEM,...],"app_id":...,
//                "key_id":...,"attested_at":epoch},"assertion":{"sig":b64DER,"counter":n},
//                "apple_attestation_cbor": b64 }   (the last is the raw object, for future use)
//   managed:    {"backend":"managed","chain":[leafPEM,interPEM,...],
//                "assertion":{"sig":b64DER},"device_id":...,"attested_at":epoch}
//
// The assertion is ECDSA-SHA256 over the exact challenge bytes the node passed (the node has
// already folded the peer's TLS key into that challenge: channel binding). The helper does NOT
// hash the challenge itself; it signs the bytes, and the Python side verifies with dgst -sha256.
//
// HONESTY: producing this evidence proves the key is in genuine Apple hardware and (App Attest)
// that the app is the official unmodified build. It does NOT make the data secret from this Mac.

import Foundation
#if canImport(DeviceCheck)
import DeviceCheck
#endif
import CryptoKit
import Security

// MARK: - small helpers

func die(_ msg: String) -> Never {
    FileHandle.standardError.write((msg + "\n").data(using: .utf8)!)
    exit(1)
}

func emit(_ obj: [String: Any]) {
    // One compact JSON object on stdout, nothing else.
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) else {
        die("attest-helper: could not serialise JSON")
    }
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
}

func arg(_ name: String) -> String? {
    let a = CommandLine.arguments
    if let i = a.firstIndex(of: name), i + 1 < a.count { return a[i + 1] }
    return nil
}

func hexToData(_ hex: String) -> Data? {
    var d = Data(); var i = hex.startIndex
    while i < hex.endIndex {
        guard let j = hex.index(i, offsetBy: 2, limitedBy: hex.endIndex) else { return nil }
        guard let b = UInt8(hex[i..<j], radix: 16) else { return nil }
        d.append(b); i = j
    }
    return d
}

// The app id this build attests as. CHANGE the team id / bundle id for your signing identity;
// it must equal policy.expected_app_id on the verifier. Read from Info.plist when embedded.
func appIdentifier() -> String {
    if let team = Bundle.main.object(forInfoDictionaryKey: "SwarmTeamIdentifier") as? String,
       let bundle = Bundle.main.bundleIdentifier {
        return "\(team).\(bundle)"
    }
    // Fallback for a bare command-line build: override with SWARM_APP_ID.
    return ProcessInfo.processInfo.environment["SWARM_APP_ID"] ?? "TEAMID.io.swarm.worker"
}

// Where the attested App Attest key id is cached between runs.
func keyIdCachePath() -> URL {
    let base = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".swarm")
    try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
    return base.appendingPathComponent("appattest-keyid")
}

func certToPEM(_ der: Data) -> String {
    let b64 = der.base64EncodedString(options: [.lineLength64Characters, .endLineWithLineFeed])
    return "-----BEGIN CERTIFICATE-----\n\(b64)\n-----END CERTIFICATE-----\n"
}

// MARK: - capabilities

func capabilities() {
    var appAttest = false
    if #available(macOS 27, *) {
        #if canImport(DeviceCheck)
        appAttest = DCAppAttestService.shared.isSupported
        #endif
    }
    emit([
        "macos": ProcessInfo.processInfo.operatingSystemVersionString,
        "app_attest": appAttest,
        "managed_identity": (loadManagedIdentity() != nil),
        "app_id": appIdentifier()
    ])
}

// MARK: - App Attest

func appAttest() {
    guard let challengeHex = arg("--challenge"), let challenge = hexToData(challengeHex) else {
        die("app-attest: --challenge <hex> is required (the channel-bound challenge from the node)")
    }
    guard #available(macOS 27, *) else {
        die("app-attest: App Attest needs macOS 27 or later (an Apple engineer confirmed macOS 27 " +
            "support for full apps in a user context; it cannot attest a daemon or system extension)")
    }
    #if canImport(DeviceCheck)
    let service = DCAppAttestService.shared
    guard service.isSupported else { die("app-attest: App Attest is not supported on this device") }

    // 1. A Secure Enclave key, attested once and cached by its key id.
    let cache = keyIdCachePath()
    let sem = DispatchSemaphore(value: 0)
    var keyId: String? = (try? String(contentsOf: cache, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
    var failure: Error?

    if keyId == nil || keyId!.isEmpty {
        service.generateKey { kid, err in
            if let kid = kid { keyId = kid } else { failure = err }
            sem.signal()
        }
        sem.wait()
        if let e = failure { die("app-attest: generateKey failed: \(e)") }
        try? keyId!.write(to: cache, atomically: true, encoding: .utf8)

        // Attest the key against the server challenge. Apple hashes the clientDataHash we give.
        let clientDataHash = Data(SHA256.hash(data: challenge))
        var attestation: Data?
        service.attestKey(keyId!, clientDataHash: clientDataHash) { obj, err in
            if let obj = obj { attestation = obj } else { failure = err }
            sem.signal()
        }
        sem.wait()
        if let e = failure { die("app-attest: attestKey failed: \(e)") }
        emitAppAttest(keyId: keyId!, attestationObject: attestation, challenge: challenge, service: service)
        return
    }

    // 2. Already attested: produce an assertion over the challenge.
    emitAppAttest(keyId: keyId!, attestationObject: nil, challenge: challenge, service: service)
    #else
    die("app-attest: DeviceCheck is not available in this SDK")
    #endif
}

#if canImport(DeviceCheck)
@available(macOS 27, *)
func emitAppAttest(keyId: String, attestationObject: Data?, challenge: Data, service: DCAppAttestService) {
    let sem = DispatchSemaphore(value: 0)
    var assertion: Data?
    var failure: Error?
    // The assertion signs SHA256 of the data we hand it; we hand it the challenge.
    service.generateAssertion(keyId, clientDataHash: Data(SHA256.hash(data: challenge))) { a, e in
        if let a = a { assertion = a } else { failure = e }
        sem.signal()
    }
    sem.wait()
    if let e = failure { die("app-attest: generateAssertion failed: \(e)") }

    // NOTE (UNCERTAIN): the real App Attest assertion is a CBOR object { signature, authenticatorData }
    // whose signature is over SHA256(authenticatorData || clientDataHash), NOT a bare ECDSA
    // signature over the challenge. The Python AppAttestAttestor currently verifies a bare ECDSA
    // signature over the challenge by the credCert key. BRIDGING these two is the remaining work:
    // either (a) have this helper RE-SIGN the challenge with a Secure-Enclave key whose public key
    // is the credCert key — not possible, the key is non-exportable and only assertable — or
    // (b) extend the Python verifier to parse the assertion CBOR and recompute the App Attest
    // digest. Option (b) is correct. Until then this field carries the raw assertion for the
    // verifier to consume once it understands the real format; the normalised "sig" below is a
    // placeholder of the same bytes. DO NOT ship the app-attest path as verified until this is
    // resolved (the managed path does not have this problem: it uses a plain SecKey signature).
    var out: [String: Any] = [
        "backend": "app-attest",
        "assertion": ["sig": assertion?.base64EncodedString() ?? "", "counter": 1],
        "apple_assertion_cbor": assertion?.base64EncodedString() ?? ""
    ]
    var attestation: [String: Any] = [
        "app_id": appIdentifier(),
        "key_id": keyId,
        "attested_at": Int(Date().timeIntervalSince1970)
    ]
    if let obj = attestationObject {
        attestation["apple_attestation_cbor"] = obj.base64EncodedString()
        // NOTE (UNCERTAIN): the attestation object's attStmt.x5c holds [credCert, intermediate];
        // credCert's public key is the attested key and its extension 1.2.840.113635.100.8.2
        // carries the nonce. Extracting x5c and mapping Apple's leaf policy to our claim keys
        // (sip, security) would go here. Pure-Swift CBOR decoding is omitted; add SwiftCBOR or
        // decode the fixed layout. Until then "chain" is left empty and the verifier cannot pass.
        attestation["chain"] = [String]()
    }
    out["attestation"] = attestation
    emit(out)
}
#endif

// MARK: - Managed Device Attestation

// Load the identity the MDM's ACME device-attest-01 flow stored in the keychain. The MDM profile
// (see ../mda.mobileconfig) requests a certificate whose chain roots in Apple's Managed Device
// Attestation roots and whose leaf carries the attested device posture.
func loadManagedIdentity() -> SecIdentity? {
    // NOTE (UNCERTAIN): the exact query depends on how the MDM labels the identity. A label match
    // is the usual way; adjust kSecAttrLabel to the profile's certificate name. Without the MDM
    // profile installed there is no such identity and this returns nil (capabilities shows false).
    let query: [String: Any] = [
        kSecClass as String: kSecClassIdentity,
        kSecReturnRef as String: true,
        kSecMatchLimit as String: kSecMatchLimitOne,
        // kSecAttrLabel as String: "Swarm Device Attestation",   // set to the profile's label
    ]
    var item: CFTypeRef?
    let status = SecItemCopyMatching(query as CFDictionary, &item)
    guard status == errSecSuccess, let ref = item else { return nil }
    return (ref as! SecIdentity)
}

func managed() {
    guard let challengeHex = arg("--challenge"), let challenge = hexToData(challengeHex) else {
        die("managed: --challenge <hex> is required")
    }
    guard let identity = loadManagedIdentity() else {
        die("managed: no Managed Device Attestation identity in the keychain. Install the MDM " +
            "profile (attest/macos/mda.mobileconfig) so the ACME device-attest-01 flow provisions one.")
    }

    // Private key for signing the challenge.
    var privKey: SecKey?
    let keyStatus = SecIdentityCopyPrivateKey(identity, &privKey)
    guard keyStatus == errSecSuccess, let key = privKey else {
        die("managed: could not read the identity's private key (status \(keyStatus))")
    }

    // Leaf certificate + the rest of the chain.
    var leafCert: SecCertificate?
    guard SecIdentityCopyCertificate(identity, &leafCert) == errSecSuccess, let leaf = leafCert else {
        die("managed: could not read the identity's certificate")
    }
    var chainPEM: [String] = [certToPEM(SecCertificateCopyData(leaf) as Data)]
    // Build the chain with a trust evaluation to pick up intermediates.
    // NOTE (UNCERTAIN): SecTrustCopyCertificateChain is macOS 12+; on older SDKs use
    // SecTrustGetCertificateAtIndex in a loop.
    var trust: SecTrust?
    let policy = SecPolicyCreateBasicX509()
    if SecTrustCreateWithCertificates(leaf, policy, &trust) == errSecSuccess, let t = trust {
        if #available(macOS 12, *) {
            if let certs = SecTrustCopyCertificateChain(t) as? [SecCertificate] {
                chainPEM = certs.map { certToPEM(SecCertificateCopyData($0) as Data) }
            }
        }
    }

    // Sign the exact challenge bytes (channel binding already folded in by the node).
    var error: Unmanaged<CFError>?
    guard let sig = SecKeyCreateSignature(key, .ecdsaSignatureMessageX962SHA256,
                                          challenge as CFData, &error) as Data? else {
        die("managed: SecKeyCreateSignature failed: \(String(describing: error?.takeRetainedValue()))")
    }

    // The attested claims live in Apple's certificate extensions on the leaf. Reading and mapping
    // those OIDs to our claim keys (sip, secure_boot, kext, mdm, udid) is the remaining work:
    //   NOTE (UNCERTAIN): use SecCertificateCopyValues(leaf, nil, &err) and map Apple's MDA OIDs.
    // Until that mapping is filled in, the leaf still carries the claims for the Python verifier to
    // read from the certificate itself (attestor.py reads them from the verified cert, not from
    // this JSON), so this helper does not need to pass them — but the leaf MUST actually contain
    // them, which depends on the MDM/ACME configuration (see mda.mobileconfig comments).
    emit([
        "backend": "managed",
        "chain": chainPEM,
        "assertion": ["sig": sig.base64EncodedString()],
        "device_id": deviceIdentifier(),
        "attested_at": Int(Date().timeIntervalSince1970)
    ])
}

// A stable per-machine identifier to carry alongside the attestation (the enrolled identifier in
// the leaf is authoritative; this is a convenience). NOTE (UNCERTAIN): IOPlatformUUID via
// IORegistry is the usual source; omitted here to avoid IOKit boilerplate. The node may pass its
// own swarmnet device id instead.
func deviceIdentifier() -> String {
    return ProcessInfo.processInfo.environment["SWARM_DEVICE_ID"] ?? Host.current().localizedName ?? "mac"
}

// MARK: - main

let cmd = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "capabilities"
switch cmd {
case "capabilities": capabilities()
case "app-attest":   appAttest()
case "managed":      managed()
default:
    die("usage: attest-helper {capabilities | app-attest --challenge HEX | managed --challenge HEX}")
}
