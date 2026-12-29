# Results

Everything below was run on **Linux** (x86-64 container) on 2026-12-29, on
localhost, with real TCP sockets and the real `openssl` tool.
**Nothing was run on macOS.** What that leaves open is listed at the end.

| Run | Result |
|---|---|
| `python3 tests/run_tests.py`, Python 3.13.18, OpenSSL 3.0.13 CLI | 22 passed, 0 failed |
| same, Python 3.11.18 and 3.12.3 | 22 passed, 0 failed (each) |
| same, with `SWARMNET_OPENSSL` pointing at a LibreSSL 3.9.2 CLI built from source | 22 passed, 0 failed |
| `python3 -m swarmnet demo` (OpenSSL CLI) | 7 passed, 0 failed, exit status 0 |
| `python3 -m swarmnet demo` (LibreSSL 3.9.2 CLI) | 7 passed, 0 failed, exit status 0 |

In every run Python's own `ssl` module was linked against OpenSSL 3.5; only the
command-line tool was swapped for LibreSSL. macOS ships a LibreSSL `openssl`
(a different version from the one tested), which is why this was tried.

The tests run the founder service and listeners as threads in one process; the
demo runs them as separate processes (founder `serve`, two `listen` processes,
and every command as its own process).

## Where each requested test is

| Requested | Test |
|---|---|
| enrolment happy path | `test_enrolment_happy_path` |
| expired invite | `test_expired_invite` (joiner notices; founder refuses a joiner that lies about the expiry) |
| reused invite | `test_reused_invite`, `test_invite_race_enrols_exactly_one` (6 simultaneous joins, exactly 1 succeeds) |
| wrong fingerprint | `test_wrong_fingerprint` (altered invite, and an impostor founder with its own CA) |
| wrong secret | `test_wrong_secret` (also the 5-attempt lock), `test_replayed_proof` |
| tampered CSR | `test_tampered_csr` (signature bit flipped; subject altered; CSR swapped after the proof; garbage), `test_csr_cannot_request_ca_powers` |
| expired certificate | `test_expired_certificate` (already expired, as client and as server; and one that expires during the test) |
| revoked certificate | `test_revoked_certificate`, `test_revocation_list_fails_closed` |
| renewal | `test_renewal` |
| private key file permissions | `test_private_key_file_permissions` |
| also | `test_tls13_and_context_settings`, `test_no_certificate_and_wrong_ca`, `test_expect_device`, `test_member_cannot_relay_enrolment`, `test_discovery_is_only_a_hint`, `test_dual_stack_listener_and_crl_refresh`, `test_large_binary_payload`, `test_founder_only_operations` |

## Do the tests notice a missing check?

Each line is a copy of the code with one check removed, and the number of the
named tests that then failed. (Run once, on the OpenSSL CLI, part-way through
development; not repeated after the last small changes.)

| Check removed | Tests run | Failed |
|---|---|---|
| CRL checking flag on TLS contexts | revoked | 1 of 1 |
| CA fingerprint comparison in `join` | wrong_fingerprint | 1 of 1 |
| marking an invite as used | reused, race | 2 of 2 |
| invite expiry check on the founder | expired_invite | 1 of 1 |
| refusal of group/world-readable key files | permissions | 1 of 1 |
| HMAC comparison on the founder | wrong_secret, replayed, tampered, relay | 4 of 4 |
| client certificate made optional on listeners | no_certificate | 1 of 1 |
| TLS 1.2 allowed | tls13 | 1 of 1 |

## Problems found while testing, and fixed

- **LibreSSL rejects `prompt = no` with an empty name section**, even when the
  subject is given on the command line. Found by running the suite against the
  LibreSSL CLI; it would have broken `create` and `join` on a stock Mac. Removed.
- **Certificate serial numbers** were written with an odd number of hex digits,
  which `openssl ca` refuses. Fixed (now 32 hex digits, 127 random bits).
- **Stopping a service by closing its socket from another thread** left a thread
  blocked in `accept()` on a descriptor number that the next listener then
  reused, so the old thread stole the new listener's connections (seen as
  intermittent "connection reset" in tests). The founder service now stops its
  own accept loop and closes its own socket.
- `peer_device_id()` could raise on a connection the peer had already closed.
  The id is now recorded at handshake time.
- A failed `join` used to leave a folder with the CA certificate behind, and
  `join --force` could overwrite a working identity before the new one was
  complete. Joins are now assembled in a staging folder and moved into place
  only on success.

## Not tested

- **Anything on macOS.** In particular the `dns-sd` wrapper has never been
  executed: its parser is tested only against hand-written text laid out
  according to Apple's `dns-sd.c` format strings.
- Apple's own LibreSSL build of `openssl`, and Python builds on macOS.
- Two physical machines, Wi-Fi, a Thunderbolt cable, link-local addresses,
  `.local` names, the macOS firewall and local-network permission prompts.
- Clock skew between machines (reasoned about in `THREAT_MODEL.md`, not tested).
- Load, many simultaneous connections, long-running operation over days
  (certificate half-life renewal is tested by issuing a part-used certificate,
  not by waiting).

## Test output (OpenSSL 3.0.13 CLI)

```
$ python3 tests/run_tests.py
python 3.13.18 | ssl: OpenSSL 3.5.9 29 Sep 2026 | cli: OpenSSL 3.0.13 30 Jan 2024 (Library: OpenSSL 3.0.13 30 Jan 2024) | linux
PASS  test_enrolment_happy_path  (0.9s)
PASS  test_tls13_and_context_settings  (0.3s)
PASS  test_private_key_file_permissions  (0.3s)
PASS  test_expired_invite  (2.3s)
PASS  test_reused_invite  (0.5s)
PASS  test_invite_race_enrols_exactly_one  (0.5s)
PASS  test_wrong_fingerprint  (0.5s)
PASS  test_wrong_secret  (0.9s)
PASS  test_replayed_proof  (0.2s)
PASS  test_tampered_csr  (0.2s)
PASS  test_csr_cannot_request_ca_powers  (0.1s)
PASS  test_member_cannot_relay_enrolment  (0.4s)
PASS  test_no_certificate_and_wrong_ca  (0.9s)
PASS  test_expect_device  (0.4s)
PASS  test_expired_certificate  (3.7s)
PASS  test_revoked_certificate  (1.2s)
PASS  test_revocation_list_fails_closed  (2.4s)
PASS  test_renewal  (2.5s)
PASS  test_discovery_is_only_a_hint  (0.2s)
PASS  test_dual_stack_listener_and_crl_refresh  (0.3s)
PASS  test_large_binary_payload  (0.5s)
PASS  test_founder_only_operations  (0.3s)

22 passed, 0 failed
```

## Test output (LibreSSL 3.9.2 CLI)

```
$ SWARMNET_OPENSSL=/tmp/libressl/inst/bin/openssl python3 tests/run_tests.py
python 3.13.18 | ssl: OpenSSL 3.5.9 29 Sep 2026 | cli: LibreSSL 3.9.2 | linux
PASS  test_enrolment_happy_path  (0.5s)
PASS  test_tls13_and_context_settings  (0.1s)
PASS  test_private_key_file_permissions  (0.2s)
PASS  test_expired_invite  (2.2s)
PASS  test_reused_invite  (0.2s)
PASS  test_invite_race_enrols_exactly_one  (0.2s)
PASS  test_wrong_fingerprint  (0.4s)
PASS  test_wrong_secret  (0.4s)
PASS  test_replayed_proof  (0.1s)
PASS  test_tampered_csr  (0.1s)
PASS  test_csr_cannot_request_ca_powers  (0.1s)
PASS  test_member_cannot_relay_enrolment  (0.3s)
PASS  test_no_certificate_and_wrong_ca  (0.7s)
PASS  test_expect_device  (0.2s)
PASS  test_expired_certificate  (3.4s)
PASS  test_revoked_certificate  (0.9s)
PASS  test_revocation_list_fails_closed  (2.3s)
PASS  test_renewal  (2.0s)
PASS  test_discovery_is_only_a_hint  (0.1s)
PASS  test_dual_stack_listener_and_crl_refresh  (0.2s)
PASS  test_large_binary_payload  (0.4s)
PASS  test_founder_only_operations  (0.1s)

22 passed, 0 failed
```

## Demo output (OpenSSL 3.0.13 CLI)

Long lines (invites) are shortened by the demo itself.

```
$ python3 -m swarmnet demo; echo "exit status $?"
== 1. Founder creates the network (state under /tmp/swarmnet-demo-fx42sbqy)
  [founder] $ swarmnet --network demo create --name founder --host 127.0.0.1 --port 50629
  [founder]   Created network 'demo' in /tmp/swarmnet-demo-fx42sbqy/founder/demo
  [founder]   This device: founder-7f707b60 (founder; holds the CA key)
  [founder]   Now run:  python3 -m swarmnet serve     (leave it running)
  [founder]   Invite (one device, valid 15 min) - give it to the other Mac privately:
  [founder]   swarmnet1:eyJleHAiOjE3OTg1Njg4MjYsImZwIjoiVGtxbkE0b21YMUowRF...
PASS  founder created network and started its service

== 2. Two devices join, each with its own one-time invite
  [bravo] $ swarmnet join swarmnet1:eyJleHAiOjE3OT... --name bravo
  [bravo]   Joined network 'demo' as bravo-280011ea
  [bravo]   Certificate valid until 2027-01-05 18:12:07 UTC (+7.0 days)
  [founder] $ swarmnet invite
  [founder]   swarmnet1:eyJleHAiOjE3OTg1Njg4MjcsImZwIjoiVGtxbkE0b21YMUowRF...
  [charlie] $ swarmnet join swarmnet1:eyJleHAiOjE3OT... --name charlie
  [charlie]   Joined network 'demo' as charlie-f57b63b3
  [charlie]   Certificate valid until 2027-01-05 18:12:07 UTC (+7.0 days)
PASS  bravo and charlie enrolled with invites

== 3. Messages over mutual TLS (three processes: founder, bravo, charlie)
  [founder] $ swarmnet ping --peer 127.0.0.1:39687 --message hello from founder
  [founder]   OK 127.0.0.1:39687 is bravo-280011ea: bravo-280011ea received from founder-7f707b60: hello from founder
  [bravo] $ swarmnet ping --peer 127.0.0.1:36023 --message hello from bravo
  [bravo]   OK 127.0.0.1:36023 is charlie-f57b63b3: charlie-f57b63b3 received from bravo-280011ea: hello from bravo
  [charlie] $ swarmnet ping --peer 127.0.0.1:39687 --message hello from charlie
  [charlie]   OK 127.0.0.1:39687 is bravo-280011ea: bravo-280011ea received from charlie-f57b63b3: hello from charlie
PASS  members exchanged messages; each side named the other from its certificate

== 4. Rejected: client with no certificate
  [attacker] client saw: SSLError: TLSV13_ALERT_CERTIFICATE_REQUIRED
  [bravo]   REJECTED 127.0.0.1: peer did not return a certificate
PASS  client with no certificate is rejected

== 5. Rejected: client with a certificate from a different CA
  [mallory] $ swarmnet --network demo create --name mallory --host 127.0.0.1 --port 42921
  [mallory]   Created network 'demo' in /tmp/swarmnet-demo-fx42sbqy/mallory/demo
  [mallory]   This device: mallory-23365a40 (founder; holds the CA key)
  [mallory]   Now run:  python3 -m swarmnet serve     (leave it running)
  [mallory]   Invite (one device, valid 15 min) - give it to the other Mac privately:
  [mallory]   swarmnet1:eyJleHAiOjE3OTg1Njg4MjgsImZwIjoiaEdNZm1INEhXMXVnVl...
  [attacker] client saw: SSLError: TLSV1_ALERT_UNKNOWN_CA
  [bravo]   REJECTED 127.0.0.1: certificate verification failed: unable to get local issuer certificate
PASS  client with a certificate from a different CA is rejected

== 6. Rejected: revoked device
  [founder] $ swarmnet revoke charlie
  [founder]   Revoked charlie-f57b63b3. Members reject it once they have t...
  [bravo] $ swarmnet sync
  [bravo]   Revocation list updated
  [charlie] $ swarmnet ping --peer 127.0.0.1:39687 --message still here?
  [charlie]   REJECTED 127.0.0.1:39687: sslv3 alert certificate revoked
  [bravo]   REJECTED 127.0.0.1: certificate verification failed: certificate revoked
  [charlie] $ swarmnet renew
  [charlie]   REJECTED: founder connection failed: sslv3 alert certificate revoked
  [founder] $ swarmnet ping --peer 127.0.0.1:39687 --message others still work
  [founder]   OK 127.0.0.1:39687 is bravo-280011ea: bravo-280011ea received from founder-7f707b60: others still work
PASS  revoked device is rejected by a member and cannot renew; others unaffected

== 7. Rejected: reused invite
  [delta] $ swarmnet join swarmnet1:eyJleHAiOjE3OT... --name delta
  [delta]   REJECTED: founder refused: invite has already been used
PASS  an invite that was already used cannot enrol a second device

== 7 passed, 0 failed
exit status 0
```
