# swarmnet: a private, mutually authenticated network for a few Macs

One Mac creates a network and gets an invite code. Other Macs join with a code.
After that, every connection between members is TLS 1.3 with a certificate
required and verified on **both** sides, and a signed revocation list checked on
every handshake. There is no central service and nothing needs the internet.

- Python 3.8+ standard library and the `openssl` command-line tool. No packages.
- About 1,900 lines in `swarmnet/`, 700 lines of tests in `tests/run_tests.py`.
- **Status: every test and the demo pass on Linux. Nothing here has been run on
  macOS.** See [Not tested on macOS](#not-tested-on-macos) and `RESULTS.md`.
- What it does and does not protect against: `THREAT_MODEL.md`.

```
cd /home/claude/swarm/join
python3 tests/run_tests.py      # 22 tests, about 25 s
python3 -m swarmnet demo        # 3 processes on localhost + 4 rejected cases
```

## Two-Mac walkthrough

Written from the code and documentation; **not yet run on a Mac**.
Run the commands from this folder (or put it on `PYTHONPATH`). Use a Python
whose `ssl` module has TLS 1.3 (python.org or Homebrew; see the macOS notes).

**Mac A (the founder)**

```
python3 -m swarmnet create --name studio
python3 -m swarmnet serve            # leave running
```

`create` makes the network CA and this Mac's own key and certificate under
`~/.swarmnet/swarm/`, and prints an invite: one line starting `swarmnet1:`.
It is good for one device for 15 minutes (`--ttl` seconds to change).
The invite contains the founder's address (by default this Mac's Bonjour name,
`<name>.local`, port 7443), the SHA-256 fingerprint of the CA certificate, and
a one-time secret. **Pass it privately** (AirDrop, read it across the desk): until
it is used or expires, whoever holds it can join.

**Mac B**

```
python3 -m swarmnet join 'swarmnet1:eyJ...'
python3 -m swarmnet status
```

`join -` reads the invite from stdin instead, which keeps it out of the process
list. For each further Mac, run `python3 -m swarmnet invite` on A.

**Check the link** (a small mutual-TLS echo service, not part of the real system):

```
B$ python3 -m swarmnet listen                     # port 7444, advertised over Bonjour
A$ python3 -m swarmnet ping                       # finds B with dns-sd
A$ python3 -m swarmnet ping --peer mac-b.local:7444    # or name it yourself
OK mac-b.local:7444 is macb-1a2b3c4d: macb-1a2b3c4d received from studio-9f8e7d6c: hello
```

**Remove a device** (on A): `python3 -m swarmnet devices`, then
`python3 -m swarmnet revoke macb-1a2b3c4d`. Other members refuse it as soon as
they have the new list: `python3 -m swarmnet sync`, or the hourly `maintain()`
below. Read "Revocation" before relying on this.

**Keep it alive.** Certificates last 7 days (`create --days N`). `python3 -m
swarmnet renew` gets a new key and certificate and works only while the old
certificate is still valid; after that the device needs a new invite
(`join --force`). The founder's `serve` must be reachable for `renew` and `sync`.

### Offline: two Macs and a Thunderbolt cable

Nothing in swarmnet contacts the internet. With a Thunderbolt cable between two
Macs, macOS creates a "Thunderbolt Bridge" interface and, with no DHCP server,
each end gives itself a link-local address (169.254.x.y, and an IPv6 fe80::
address). Bonjour names work on that link, so the walkthrough above should work
unchanged: the invite carries `studio.local`, and `ping` discovers the peer.

If the name does not resolve, use the address directly. Look it up on A with
`ifconfig bridge0` (or System Settings, Network, Thunderbolt Bridge), then:

```
B$ python3 -m swarmnet join 'swarmnet1:eyJ...' --peer 169.254.20.7:7443
B$ python3 -m swarmnet ping --peer 169.254.20.7:7444
B$ python3 -m swarmnet ping --peer '[fe80::1234%bridge0]:7444'     # IPv6 form
```

`--peer` on `join` is safe to use with any address: the address is never what
is trusted, the fingerprint and secret inside the invite are. For a fixed
setup, put addresses in `~/.swarmnet/swarm/peers.txt`, one `host:port` per line.

Two things go wrong more easily offline:
- **Clocks.** Certificates and the revocation list carry dates. Offline Macs
  drift. A Mac whose clock is wrong by more than 5 minutes will reject, or be
  rejected by, everyone. Set the clocks before blaming the network.
- **The founder must come back.** If the founder is unreachable for about
  3.5 days the members' revocation lists start to expire, and at 7 days their
  certificates do. Everything then stops (on purpose) until they can `sync` /
  `renew`, or re-join.

## Using it from the larger prototype

```python
import socket, swarmnet

# Worker side: accept only enrolled, unrevoked devices.
listener = swarmnet.wrap_listener(socket.create_server(("", 9000)),
                                  on_reject=lambda addr, why: print("rejected", addr, why))
conn, addr = listener.accept()              # blocks; returns an ssl.SSLSocket
who = swarmnet.peer_device_id(conn)         # e.g. "macb-1a2b3c4d", from its verified certificate
data = conn.recv(65536)                     # then use it like any socket

# Caller side.
conn = swarmnet.connect("mac-b.local", 9000, expect_device="macb-1a2b3c4d")
conn.sendall(payload)

# Finding candidates (UNTRUSTED addresses; trust starts when connect() returns).
for peer in swarmnet.find_peers(extra=["10.0.0.7:9000"]):
    try:
        conn = swarmnet.connect(peer.host, peer.port, expect_device=peer.claimed_id)
    except swarmnet.SwarmnetError:
        continue

# Once an hour in every long-running process: fetch the revocation list,
# renew the certificate when half its life is gone.
swarmnet.maintain()
```

Rules for the caller:

1. **Use `wrap_listener()` with `connect()`.** In TLS 1.3 a client's handshake
   completes *before* the server has checked the client's certificate, so a
   rejected client would otherwise only find out on its first read. The listener
   therefore sends one byte (0x06) after a successful handshake and `connect()`
   waits for it; `connect()` returning means both sides accepted each other.
   That byte is consumed by `connect()` and is not part of your data. If you use
   `server_context()` / `client_context()` directly there is no such byte: mix
   the two styles and the first byte of your stream will be wrong.
2. **Pass `expect_device=` when you mean a particular machine.** Without it,
   `connect()` accepts *any* member at that address. Every member is equally
   trusted by the TLS layer; which device may do what is the caller's decision,
   made on `peer_device_id()`.
3. **Call `maintain()` regularly** (or run `swarmnet sync` from cron/launchd).
   A member that never syncs does not learn about revocations.
4. **Reconnect now and then.** Revocation and expiry are checked when a
   connection is made. A connection that is already open stays open. Close
   long-lived connections at least as often as you call `maintain()`.
5. `server_context()` and `client_context()` return plain `ssl.SSLContext`
   objects that are snapshots of the files on disk. `wrap_listener()` and
   `connect()` rebuild theirs when the certificate or revocation list changes;
   if you hold a context yourself, make a new one after `renew`/`sync`.
6. `Listener.accept()` does handshakes one at a time (5 s timeout each). If one
   slow stranger must not delay everyone, call `listener.accept_tcp()` in your
   loop and `listener.handshake(conn, addr)` in a thread.
7. Networks are selected by `network="name"` / `home="path"` arguments, or
   `SWARMNET_NETWORK` / `SWARMNET_HOME`; with one network present none is needed.

For the code in `/home/claude/swarm/proto/swarmchain` as it stood when this was
written (read, not modified, and not run together with swarmnet):

- `worker.py`: wrap the listening socket once,
  `self.listener = swarmnet.wrap_listener(self.lsock)`, and in `serve()` replace
  `self.lsock.accept()` with `self.listener.accept_tcp()`, doing
  `sock = self.listener.handshake(sock, addr)` first thing inside the
  per-connection thread (it raises `swarmnet.Rejected`). Record
  `swarmnet.peer_device_id(sock)` on the connection.
- `wire.py`: in `connect(addr)` replace `socket.create_connection(...)` with
  `swarmnet.connect(host, port, timeout=timeout)`. `sendall`, `recv_into` and
  `setsockopt(TCP_NODELAY)` work unchanged on the returned socket (an 8 MB
  payload each way is in the tests).
- One thing to check there: an `ssl.SSLSocket` should not be read by one thread
  while another thread writes to it unless the writes are serialised and you
  have tested it; OpenSSL does not promise that this is safe. If beacons or
  replies are sent from a different thread than the reader, give each
  connection a send lock at least, and test under load.
- Encryption costs CPU per byte. It was not measured here; measure it on the
  real payload sizes before assuming it is negligible.

## How it works

**Identity.** The founder holds a network CA (EC P-256, self-signed, 10 years,
path length 0). Every device has its own P-256 key and a certificate from that
CA: subject `O=<network>, OU=<device name>, CN=<device id>`, usable for TLS
client and server authentication, valid 7 days and back-dated 5 minutes. The
device id is `<name>-<8 hex digits of the SHA-256 of the device's first public
key>`; it is assigned by the founder and survives renewals. The CA signs with
`openssl ca`; requests contribute only their public key (extensions in a
request are ignored, so a request for CA powers yields an ordinary certificate).

**Enrolment.** `join` makes two connections to the founder's `serve` port:

1. *Unverified TLS.* Read the founder's hello, which contains the CA
   certificate. Compare its SHA-256 with the fingerprint in the invite (constant
   time). Close. Nothing secret has been sent, and a wrong or intercepting
   server stops here.
2. *TLS verified against that CA.* The server sends a fresh 32-byte nonce. The
   joiner generates its key locally, builds a certificate request, and sends
   the request with
   `HMAC-SHA256(secret, "client" ‖ network ‖ invite id ‖ server nonce ‖ client
   nonce ‖ SHA-256(server TLS certificate) ‖ SHA-256(request) ‖ name)`.
   The secret itself is never sent. The founder checks the request's own
   signature, then, under a file lock, that the invite exists, is unused, is
   unexpired and has fewer than 5 failed attempts; compares the HMAC in constant
   time; marks the invite used; and only then signs. It answers with the
   certificate, the revocation list, and its own HMAC over the same transcript
   plus the new certificate, which the joiner checks before installing anything.

   The server nonce makes a captured request useless on any other connection.
   The server-certificate hash stops an existing member relaying a joiner's
   request to the founder. The request hash stops anyone swapping in their own
   key. Check-and-mark under the lock makes the invite single-use even when
   several requests race. The joiner installs the certificate only if it is for
   its own key, chains to the pinned CA and names the promised device id; a
   failed join leaves no files behind.

**Mutual TLS.** `swarmnet/tls.py`. TLS 1.3 only; the network CA is the only
trust anchor; `CERT_REQUIRED` on both sides; OpenSSL's own CRL check
(`VERIFY_CRL_CHECK_LEAF`) plus `VERIFY_X509_STRICT`; no session tickets, so
every connection is a full handshake with full checks; hostnames are not
checked because the device id in the certificate is the identity. A private key
file that other users can read is refused.

**Revocation.** `revoke` marks every certificate issued to the device as
revoked in the CA database and writes a new signed X.509 CRL with a higher CRL
number. Members get it from the founder (`sync`, `renew`, `maintain()`); the
transport does not matter because `install_crl()` verifies the CA signature and
refuses a list older than the one it has. Contexts fail closed: no CRL file, or
a CRL past its `nextUpdate` (7 days after issue; the founder reissues at half
that), and no handshake succeeds in either direction. A revoked device also
cannot renew, so even a member that never syncs stops accepting it within 7
days, when its last certificate expires. **Until a member has the new list it
still accepts the revoked device**; the test suite asserts this window so it
is not forgotten.

**Discovery is untrusted, by design.** `swarmnet/discovery.py` merges
`--peer` arguments, `peers.txt`, and (macOS) Bonjour via the built-in `dns-sd`
command: `dns-sd -R <device id> _swarmnet._tcp local <port> net=<tag>` to
advertise a listener, `dns-sd -B` and `dns-sd -L` to browse and resolve. (The
founder's `serve` port is not advertised; members remember its address.)
Anything on the same network can advertise anything. A discovered address is
only a place to try: nothing is sent to it until the mutual TLS handshake has
succeeded, and the peer's identity comes from its certificate, never from its
advert. Adverts are public: they reveal device ids (which contain the device
name), host names and a tag derived from the CA fingerprint.

## Files

```
~/.swarmnet/<network>/        0700
    ca.pem  crl.pem           public
    device.pem                this device's private key + certificate, 0600
    config.json  peers.txt
    ca/                       founder only, 0700
        ca.key                the CA private key, 0600
        invites.json          unused invite secrets, 0600
        devices.json, index.txt, newcerts/, ...   the CA's records
```

**Key storage.** Private keys are ordinary files protected only by Unix
permissions (0600 inside 0700 folders). Any process running as the same user,
and any backup of the home folder, can read them. On macOS the device key
should later move to the Keychain or, better, be generated inside the Secure
Enclave so it cannot be copied off the machine, and the CA key should not live
on a machine that also runs workloads. That is not a small change: Python's
`ssl` module can only load a key from a file, so it means doing TLS through
Apple's Security/Network frameworks (a small Swift helper) instead.

## Not tested on macOS

Everything was developed and run on Linux (Python 3.11 to 3.13, OpenSSL 3.0
CLI, plus a LibreSSL 3.9.2 CLI built for the purpose). On a Mac, expect to
check these first:

| Item | Why it may differ | State |
|---|---|---|
| `dns-sd` advertise / browse / resolve (`discovery.py`) | The command exists only on macOS. Written from the dns-sd(1) man page and the format strings in Apple's `dns-sd.c`. The parser tests use hand-written sample text, not captured output. | **Never run** |
| The `openssl` tool | macOS ships LibreSSL as `/usr/bin/openssl`. The suite passes with LibreSSL 3.9.2 on Linux (it found one real incompatibility, now fixed), but not with the exact build Apple ships. Set `SWARMNET_OPENSSL` to use another binary. | Tested with a different LibreSSL version only |
| Python's `ssl` module | To my knowledge Apple's own `/usr/bin/python3` is linked against an old LibreSSL without TLS 1.3. The code detects that and stops with a clear message; use python.org or Homebrew Python. | Unverified |
| Default invite address | `scutil --get LocalHostName` + `.local`. | Never run |
| Thunderbolt Bridge, link-local addresses, `.local` over the cable | Described from how macOS normally behaves. | Never run |
| Firewall and privacy prompts | macOS may ask to allow incoming connections for Python, and (macOS 15+) local network access for the terminal app; a refusal looks like a timeout. | Unknown |
| File locking, permissions, IPv4+IPv6 listening sockets | Standard POSIX calls, expected to behave the same. | Linux only |

Sources read for the `dns-sd` wrapper:
- dns-sd(1) man page (Apple mDNSResponder):
  https://android.googlesource.com/platform/external/mdnsresponder/+/79bf54e0160febe3d18ac294c46d9695c642d12f/mDNSShared/dns-sd.1
  and the same page as shipped by Oracle: https://docs.oracle.com/cd/E86824_01/html/E54764/dns-sd-1m.html
- Apple's source for the tool, for its exact output format:
  https://github.com/apple-oss-distributions/mDNSResponder/blob/main/Clients/dns-sd.c
