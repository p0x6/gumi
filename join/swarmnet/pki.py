"""Thin, careful wrappers around the `openssl` command-line tool.

Only options that exist in both OpenSSL (Linux, Homebrew) and LibreSSL (the
/usr/bin/openssl shipped with macOS) are used.  Where older tools are known to
return exit status 0 on a failed verification, the output text is checked too.
Set SWARMNET_OPENSSL to use a specific binary.
"""
import base64
import hashlib
import os
import re
import ssl
import subprocess
import tempfile
import time

from .errors import SwarmnetError

# SubjectPublicKeyInfo header for an uncompressed NIST P-256 public key.
P256_SPKI_PREFIX = bytes.fromhex("3059301306072a8648ce3d020106082a8648ce3d030107034200")
P256_SPKI_LEN = 91

# No "prompt=no": LibreSSL then rejects an empty [dn] section even with -subj.
REQ_CNF = "[req]\ndistinguished_name=dn\n[dn]\n"


class PKIError(SwarmnetError):
    pass


def openssl(args, input=None, cwd=None, check=True):
    """Run openssl; return (stdout, stderr) as bytes/str."""
    exe = os.environ.get("SWARMNET_OPENSSL", "openssl")
    try:
        p = subprocess.run([exe] + list(args), input=input, cwd=cwd,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    except FileNotFoundError:
        raise PKIError(f"the '{exe}' command-line tool was not found")
    err = p.stderr.decode(errors="replace")
    if check and p.returncode != 0:
        raise PKIError(f"openssl {args[0]} failed: {err.strip()[-400:]}")
    return p.stdout, err


def _with_temp(data, fn):
    """Call fn(path) with data in a private temporary file."""
    fd, path = tempfile.mkstemp(prefix="swarmnet-")   # mkstemp creates 0600
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode())
        return fn(path)
    finally:
        os.unlink(path)


def pem_body_der(pem, label):
    """DER bytes of the first PEM block with the given label."""
    if isinstance(pem, bytes):
        pem = pem.decode("ascii", errors="replace")
    m = re.search(rf"-----BEGIN {label}-----(.*?)-----END {label}-----", pem, re.S)
    if not m:
        raise PKIError(f"no PEM block {label!r} found")
    try:
        return base64.b64decode("".join(m.group(1).split()), validate=True)
    except Exception:
        raise PKIError(f"corrupt PEM block {label!r}")


def cert_der(cert_pem):
    return pem_body_der(cert_pem, "CERTIFICATE")


def fingerprint(cert_pem):
    """SHA-256 over the DER certificate (bytes)."""
    return hashlib.sha256(cert_der(cert_pem)).digest()


def _require_p256(spki):
    if len(spki) != P256_SPKI_LEN or not spki.startswith(P256_SPKI_PREFIX):
        raise PKIError("public key is not an EC P-256 key")
    return spki


def gen_key_pem():
    """A new EC P-256 private key, PEM, returned in memory (caller stores 0600)."""
    out, _ = openssl(["ecparam", "-name", "prime256v1", "-genkey", "-noout"])
    if b"PRIVATE KEY" not in out:
        raise PKIError("openssl did not produce a private key")
    return out


def key_spki_der(key_pem):
    out, _ = openssl(["pkey", "-pubout"], input=key_pem)
    return _require_p256(pem_body_der(out, "PUBLIC KEY"))


def make_csr(key_pem, common_name):
    """A PKCS#10 request signed by key_pem.  The key stays on this machine and
    is handed to openssl on stdin, so it is never written to a temporary file."""
    return _with_temp(REQ_CNF, lambda cnf: openssl(
        ["req", "-new", "-sha256", "-key", "/dev/stdin", "-config", cnf,
         "-subj", f"/CN={common_name}"], input=key_pem)[0]).decode()


# How openssl reports a signature check differs by version: most print
# "verify OK" on stderr, old LibreSSL exits 0 even on a bad signature, and the
# wording moves between releases. So success is accepted on the success text,
# or, when this openssl prints no such text, only after a control run proves
# that the same command visibly fails on a signature that is known to be bad.
_OK_TEXT = re.compile(r"verif\w*\s+ok", re.I)
_BAD_TEXT = re.compile(r"failure|verif\w*\s+fail|bad signature", re.I)


def _says(out, err):
    text = (out.decode(errors="replace") if isinstance(out, bytes) else out) + "\n" + err
    if _BAD_TEXT.search(text):
        return "bad"
    return "ok" if _OK_TEXT.search(text) else "silent"


def _run_check(args, input):
    """-> 'ok', 'bad' or 'silent' (exit 0, no verdict printed), plus stdout."""
    try:
        out, err = openssl(args, input=input)
    except PKIError:
        return "bad", b""
    return _says(out, err), out


def _damaged(pem, label):
    """The same PEM object with one bit of its signature flipped."""
    der = bytearray(pem_body_der(pem, label))
    der[-3] ^= 0x01
    body = base64.encodebytes(bytes(der)).decode()
    return f"-----BEGIN {label}-----\n{body}-----END {label}-----\n"


def csr_check(csr_pem):
    """Verify a CSR's self-signature (proof of possession of its key) and that
    the key is P-256.  Returns the SubjectPublicKeyInfo DER."""
    pem_body_der(csr_pem, "CERTIFICATE REQUEST")       # must be well-formed PEM
    args = ["req", "-verify", "-noout", "-pubkey"]
    verdict, out = _run_check(args, csr_pem.encode())
    if verdict == "silent":
        # No verdict printed: trust it only if a damaged copy is visibly refused.
        control, _ = _run_check(args, _damaged(csr_pem, "CERTIFICATE REQUEST").encode())
        verdict = "ok" if control == "bad" else "bad"
    if verdict != "ok":
        raise PKIError("certificate request is malformed or its signature is invalid")
    return _require_p256(pem_body_der(out, "PUBLIC KEY"))


def cert_spki_der(cert_pem):
    out, _ = openssl(["x509", "-noout", "-pubkey"], input=_b(cert_pem))
    return _require_p256(pem_body_der(out, "PUBLIC KEY"))


def _b(x):
    return x if isinstance(x, bytes) else x.encode()


def cert_info(cert_pem):
    """{'serial', 'not_after' (epoch seconds), 'cn', 'ou'} of a certificate."""
    out, _ = openssl(["x509", "-noout", "-serial", "-enddate", "-subject",
                      "-nameopt", "RFC2253"], input=_b(cert_pem))
    text = out.decode()
    serial = re.search(r"serial=([0-9A-Fa-f]+)", text)
    end = re.search(r"notAfter=(.+)", text)
    subj = re.search(r"subject=(.*)", text)
    if not (serial and end and subj):
        raise PKIError("could not read certificate")
    def rdn(key):
        m = re.search(rf"(?:^|[,/\s]){key}\s*=\s*([A-Za-z0-9 -]+)", subj.group(1))
        return m.group(1).strip() if m else None
    return {"serial": serial.group(1).upper(),
            "not_after": ssl.cert_time_to_seconds(end.group(1).strip()),
            "cn": rdn("CN"), "ou": rdn("OU")}


def verify_chain(ca_file, cert_pem):
    """True only if cert_pem is currently valid and signed by the CA in ca_file."""
    def run(path):
        exe_out, err = openssl(["verify", "-CAfile", ca_file, path], check=False)
        return exe_out.decode().strip().endswith(": OK") and "error" not in err.lower()
    return _with_temp(cert_pem, run)


def crl_check(ca_file, crl_pem):
    """Verify a CRL's signature against the CA.  Returns (crl_number, next_update)."""
    pem_body_der(crl_pem, "X509 CRL")
    args = ["crl", "-CAfile", ca_file, "-noout", "-crlnumber", "-nextupdate"]
    verdict, out = _run_check(args, _b(crl_pem))
    if verdict == "silent":
        control, _ = _run_check(args, _damaged(crl_pem, "X509 CRL").encode())
        verdict = "ok" if control == "bad" else "bad"
    text = out.decode(errors="replace")
    num = re.search(r"crlNumber=(?:0x)?([0-9A-Fa-f]+)", text)
    nxt = re.search(r"nextUpdate=(.+)", text)
    if verdict != "ok" or not num or not nxt:
        raise PKIError("revocation list is not signed by this network's CA")
    return int(num.group(1), 16), ssl.cert_time_to_seconds(nxt.group(1).strip())


def asn1_time(epoch):
    return time.strftime("%y%m%d%H%M%SZ", time.gmtime(epoch))
