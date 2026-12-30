"""Small, self-contained OpenSSL wrappers for the attestation layer.

This module depends only on the Python standard library and the `openssl` command line
tool (as the rest of swarmnet's PKI does, see join/swarmnet/pki.py).  It is used for:

  * generating and using P-256 keys (the shape the Secure Enclave uses);
  * ECDSA-SHA256 sign/verify over a byte string (the per-challenge *assertion* that gives
    channel binding);
  * verifying an X.509 certificate chain to a set of trusted roots (the Managed Device
    Attestation path, and the App Attest attestation certificate);
  * reading a claim string carried in a certificate.

Nothing here talks to Apple.  The real App Attest / Managed Device Attestation evidence is
produced on a Mac by `macos/attest-helper` (UNTESTED-ON-A-MAC, see that folder) and by the
platform; this module verifies a *normalised* representation of it so that the protocol and
policy logic can be exercised end to end on any machine with openssl.  Where the normalised
form differs from Apple's wire format, that is called out in attestor.py and the helper NOTES.
"""
import os
import subprocess
import tempfile

# Domain tag mixed into every channel binding so an assertion made for this protocol can never
# be mistaken for a signature made for anything else.
BINDING_DOMAIN = b"swarm-attest-v1"

# A private-enterprise OID under which the normalised attested claims travel in a certificate.
# The REAL Apple extensions use Apple's own OIDs; the helper/verifier would map those.  Using a
# certificate extension (not a side-channel JSON field) keeps the claims cryptographically bound
# to the signed certificate, which is the property that matters.
CLAIM_OID = "1.3.6.1.4.1.59999.1"


class CryptoError(Exception):
    pass


def openssl(args, input=None, check=True):
    """Run `openssl <args>`; return (stdout_bytes, stderr_text)."""
    p = subprocess.run(["openssl"] + list(args), input=input,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err = p.stderr.decode(errors="replace")
    if check and p.returncode != 0:
        raise CryptoError("openssl %s failed: %s" % (" ".join(args[:2]), err.strip()))
    return p.stdout, err


def _with_temp(data, fn, suffix=""):
    """Write `data` to a private temp file, call fn(path), always delete it."""
    if isinstance(data, str):
        data = data.encode()
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        os.write(fd, data)
        os.close(fd)
        return fn(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ----------------------------------------------------------------- keys
def gen_ec_key():
    """A fresh P-256 private key, PEM."""
    out, _ = openssl(["ecparam", "-name", "prime256v1", "-genkey", "-noout"])
    return out


def pub_pem(key_pem):
    """The public key (PEM) of a private key PEM."""
    out, _ = openssl(["pkey", "-pubout"], input=key_pem if isinstance(key_pem, bytes) else key_pem.encode())
    return out


def spki_der(pub_or_key_pem):
    """SubjectPublicKeyInfo DER for a public-key PEM or a private-key PEM.  Two keys are the
    same identity iff their SPKI DER is equal."""
    data = pub_or_key_pem if isinstance(pub_or_key_pem, bytes) else pub_or_key_pem.encode()
    if b"PUBLIC KEY" in data:
        out, _ = openssl(["pkey", "-pubin", "-pubout", "-outform", "DER"], input=data)
    else:
        out, _ = openssl(["pkey", "-pubout", "-outform", "DER"], input=data)
    return out


def sign(key_pem, data):
    """ECDSA-SHA256 signature (DER) of `data` by a private-key PEM."""
    def run(keypath):
        out, _ = openssl(["dgst", "-sha256", "-sign", keypath], input=data)
        return out
    return _with_temp(key_pem, run)


def verify(pub_pem_bytes, data, sig):
    """True iff `sig` is a valid ECDSA-SHA256 signature of `data` by the public key."""
    def run(pubpath):
        def run2(sigpath):
            out, err = openssl(["dgst", "-sha256", "-verify", pubpath, "-signature", sigpath],
                               input=data, check=False)
            return "Verified OK" in (out.decode(errors="replace") + err)
        return _with_temp(sig, run2)
    return _with_temp(pub_pem_bytes, run)


# ----------------------------------------------------------------- certificates
def cert_pub_pem(cert_pem):
    """The public key (PEM) inside a certificate."""
    def run(path):
        out, _ = openssl(["x509", "-in", path, "-pubkey", "-noout"])
        return out
    return _with_temp(cert_pem, run)


def cert_subject_cn(cert_pem):
    """The Common Name of a certificate's subject, or None."""
    def run(path):
        out, _ = openssl(["x509", "-in", path, "-noout", "-subject", "-nameopt", "RFC2253"])
        return out
    text = _with_temp(cert_pem, run).decode(errors="replace")
    for part in text.replace("subject=", "", 1).strip().split(","):
        part = part.strip()
        if part.upper().startswith("CN="):
            return part[3:]
    return None


def verify_chain(roots_pem, chain_pem, purpose=None):
    """True iff chain_pem[0] (the leaf) verifies to one of the trusted `roots_pem`, using
    chain_pem[1:] as untrusted intermediates.

    roots_pem:  list of trusted root certificate PEMs (strings or bytes).
    chain_pem:  [leaf, intermediate..., (root)] PEMs; a root included here is ignored in favour
                of the trust anchor.
    purpose:    optional openssl -purpose value (not enforced on fixtures)."""
    if not chain_pem:
        return False
    roots = b"\n".join(r if isinstance(r, bytes) else r.encode() for r in roots_pem)
    leaf = chain_pem[0] if isinstance(chain_pem[0], bytes) else chain_pem[0].encode()
    inter = b"\n".join(c if isinstance(c, bytes) else c.encode() for c in chain_pem[1:])

    def with_roots(rootpath):
        def with_leaf(leafpath):
            def run(interpath):
                args = ["verify", "-CAfile", rootpath]
                if inter.strip():
                    args += ["-untrusted", interpath]
                if purpose:
                    args += ["-purpose", purpose]
                args += [leafpath]
                out, err = openssl(args, check=False)
                return (out.decode(errors="replace") + err).strip().endswith(": OK")
            return _with_temp(inter or b"", run)
        return _with_temp(leaf, with_leaf)
    return _with_temp(roots, with_roots)


def read_claim_ext(cert_pem, oid=CLAIM_OID):
    """Read the UTF8String carried in the certificate extension `oid`, or None.

    The value is DER UTF8String (tag 0x0C) inside the extension OCTET STRING.  We locate the
    OID in `openssl asn1parse` output and decode the OCTET STRING that follows it.  Claims are
    kept short so the UTF8String length is in short form (one length byte)."""
    def run(path):
        out, _ = openssl(["asn1parse", "-in", path], check=False)
        return out
    text = _with_temp(cert_pem, run).decode(errors="replace")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if ("OBJECT" in line and oid in line):
            for j in range(i + 1, min(i + 3, len(lines))):
                if "OCTET STRING" in lines[j] and "[HEX DUMP]:" in lines[j]:
                    hexs = lines[j].split("[HEX DUMP]:", 1)[1].strip()
                    try:
                        raw = bytes.fromhex(hexs)
                    except ValueError:
                        return None
                    return _decode_utf8string(raw)
    return None


def _decode_utf8string(raw):
    """Decode a DER UTF8String (tag 0x0C) to str, else None.  Handles short- and long-form
    length (base64url claim payloads can exceed 127 bytes)."""
    if len(raw) < 2 or raw[0] != 0x0C:
        return None
    first = raw[1]
    if first < 0x80:
        start, n = 2, first
    else:
        nbytes = first & 0x7F
        if nbytes == 0 or len(raw) < 2 + nbytes:
            return None
        n = int.from_bytes(raw[2:2 + nbytes], "big")
        start = 2 + nbytes
    if len(raw) < start + n:
        return None
    try:
        return raw[start:start + n].decode("utf-8")
    except UnicodeDecodeError:
        return None
