# Threat model

What this prototype protects, against whom, and where it stops. Claims marked
(tested) are exercised by `tests/run_tests.py` or the demo on Linux; nothing
has been run on macOS.

**What is protected:** the data passed between members' processes (which can be
turned back into the user's prompt) while it crosses the network, and the
question of who is allowed to connect at all.

**Trust assumptions:** the founder's Mac is honest and not compromised; the
invite reaches the intended person and nobody else; every member's clock is
roughly right; OpenSSL, Python's `ssl` module and the `openssl` tool are correct.

## An attacker on the same Wi-Fi (or cable), with no invite

Cannot:
- **Read or alter traffic between members.** TLS 1.3, both ends authenticated.
  Recorded traffic stays unreadable even if device keys or the CA key leak
  later (TLS 1.3 key exchange is ephemeral).
- **Connect to a member.** No certificate, or one from another CA, fails the
  handshake before any application data is exchanged (tested). TLS 1.2 and
  below are refused (tested).
- **Join.** Enrolment needs the invite secret (tested: wrong secret, replayed
  proof, expired, reused).
- **Intercept a join.** The joiner checks the CA against the fingerprint in the
  invite before sending anything (tested with an impostor founder). The secret
  is never transmitted, only an HMAC bound to that one connection.
- **Guess an invite.** The secret is 160 random bits; an invite is void after 5
  wrong proofs (tested).
- **Feed members a false revocation list or roll one back.** Lists are signed
  by the CA and must not be older than the one held (tested).

Can:
- **See that the network exists and who is in it.** Bonjour adverts show device
  ids (which include device names), host names and ports. IP addresses, timing
  and message sizes are visible; message sizes and timing may reveal something
  about the workload (for example how long a generation ran). Anyone can fetch
  the CA certificate and the revocation list from the founder; both are public.
- **Deny service.** Jam or spoof the network, advertise fake `_swarmnet._tcp`
  services, redirect addresses (ARP/mDNS spoofing), or hold connections open:
  `Listener.accept()` handshakes one connection at a time with a 5 s timeout,
  and the founder's service starts a thread per connection with no limit. All of
  this causes failed or slow connections, not disclosure. No effort has been
  made to resist it.
- **Burn an invite's attempts** only if they know its id, which is inside the
  invite.

## A stolen invite

An invite is a bearer token: whoever presents it first is enrolled.

- **What it allows:** enrolling **one** device of the thief's choosing, with a
  device name the thief picks (it can imitate a colleague's). That device is
  then a full member (see next section).
- **For how long:** until the invite is used or expires, 15 minutes by default
  (`--ttl`). After that it is worthless (tested). The thief must also be able to
  reach the founder's port, so on the same network.
- **How you would notice:** the intended person's `join` fails with "invite has
  already been used"; `swarmnet devices` and the `serve` log on the founder show
  a device nobody expected. The cure is `revoke`. There is **no approval step**
  on the founder and no alert; noticing is up to a human.
- Stealing an invite does not expose a later, legitimate join: the joiner's
  private key never leaves its machine and the secret is never sent.
- The invite appears on the founder's screen and, if pasted as an argument, in
  the joiner's process list and shell history. `join -` reads it from stdin.

## A compromised member device

**A member can see the data it processes. This design does not prevent that
and does not try to.** A worker in the chain receives the values it computes
on in the clear; if those can be reversed into the prompt, a compromised (or
merely curious) member can recover it. Mutual TLS protects data between
machines, not from the machines.

A compromised member can also:
- Connect to every other member and be connected to. The TLS layer has one
  level of trust: member or not. Finer rights come from the founder's signed
  role list (`roles.py`, added later; see "Roles, renewal, pinning" below),
  which callers must check themselves; the chain prototype does.
- Have its key copied. The key is a file readable by any process running as
  that user. A copy works from any machine until the certificate expires
  (at most 7 days) or the device is revoked. It is not bound to the hardware.
- Lie in discovery, and refuse or delay work.

It cannot:
- Pretend to be a different device id (ids come from CA-signed certificates;
  callers that pass `expect_device=` are protected, tested).
- Enrol further devices, issue certificates, revoke others, or read the invite
  secrets (those are on the founder only).
- Read traffic between two other members.
- Renew after revocation (tested).

**Removing it:** `revoke` on the founder. Honest limits:
- The founder refuses it immediately. **Every other member keeps accepting it
  until that member fetches the new list** (tested, deliberately). With
  `maintain()` hourly and the founder reachable, that is up to an hour. A
  member that never syncs keeps accepting it until its last certificate
  expires: up to 7 days.
- Connections already open are not closed by revocation.
- Revocation does nothing about data the device has already seen.

## The founder's CA key is stolen

This is the worst case and there is no recovery inside this design.

- The thief can mint a certificate for any device id, including existing ones,
  and so join, impersonate any member to any other, and sit in the middle of new
  connections. Nothing distinguishes these certificates from real ones, so they
  cannot be revoked (the thief can sign revocation lists too, including ones
  that revoke everybody).
- Traffic recorded *before* the theft stays unreadable. Device private keys are
  not exposed by a CA theft.
- **Recovery is to abandon the network:** create a new one (new CA), re-invite
  every device, delete `~/.swarmnet/<old network>` everywhere.
- Exposure today: the CA key is a 0600 file on the founder's disk, unencrypted,
  on a machine that also runs a network-facing service and (in the larger
  prototype) workloads. It is included in that Mac's backups. Unused invite
  secrets sit next to it.
- The founder is also a single point of failure without any theft: if it is
  lost or stays offline, nobody can join or renew, revocation lists go stale
  after about 3.5 to 7 days and certificates expire at 7 days, at which point
  the whole network stops and must be re-created.

## What changes now that the chain prototype uses this layer (2026-12-29)

`prototype/` can run its workers, coordinators and clients over this layer (`--secure`; see
`prototype/README.md`, "Secure mode"). Tested on Linux by `prototype/tests/test_secure.py` and
one test in `prototype/tests/test_ha.py`; not on macOS, not across machines.

What the integration adds on top of "member or not":
- **Workers are bound to device ids.** The coordinator takes a worker's identity from its
  certificate, ties the address to it, and tells workers which device to expect at the next hop;
  pushes and pulls between workers use `expect_device`. An enrolled device cannot answer in
  another's place (tested), though without a pinned id (`dev-id@host:port`) the first device to
  answer at an address is the one trusted.
- **A session belongs to its coordinator.** Only the device that created a conversation on a
  worker, and backup coordinators it named, can control it; only devices it listed as workers can
  push hidden states into it or pull them out. So a compromised member that is *not* part of a
  conversation can no longer inject data into it, reset it, or read its hidden states from a
  worker (tested). This narrows "a compromised member can connect to every other member".
- **Revocation closes open connections** in the prototype: coordinator and workers watch the
  revocation list file and drop peers that appear on it (tested). The window until each device
  has *fetched* the list is unchanged; the prototype fetches only if started with `--crl-sync-s`.

What it does not change, and what is new exposure:
- **A member that is part of the conversation still sees and can falsify the data.** Every worker
  in the chain receives hidden states in the clear, and with the direct data path so does each
  standby. A worker can return wrong outputs; nothing checks them. The coordinator, and the backup
  coordinator, hold the whole prompt and answer as token ids.
- **More connections between more pairs.** With the direct path every worker accepts connections
  from other workers, not only from the coordinator. The per-session lists above are what stops a
  member outside the conversation; they are application checks, written for this prototype and
  tested only by its own tests.
- **Any member can be a coordinator** unless workers are started with `--coordinator-id`. A member
  can therefore start its own conversations on any worker (using its compute and memory), can
  send the harness messages (`net`, which adds artificial delay; `load`, which makes a spare load
  layers; `stats`), and can be a client of a coordinator server.
- **The backup coordinator trusts whoever replicates to it.** It accepts state from any member; an
  enrolled attacker who reaches it before or instead of the real primary could give it a false
  conversation, or keep it from taking over by sending heartbeats. The primary names the backup to
  the workers by the id in the backup's certificate, so a non-member cannot become the backup.
- **A stolen device key now also yields the workload.** A copied key (see above) lets the thief
  act as that worker until revoked or expired: receive hidden states for the slice, or, if it was
  the coordinator's key, take over conversations.
- **Denial of service is easier, not harder.** Each worker starts a thread per incoming
  connection and performs a handshake for it; nothing limits either.
- Certificates expire after 7 days and the prototype does not renew them.

*(The list above describes the first integration. The next section says which of these were
closed later the same day and which remain.)*

## Roles, renewal, pinning and pushed lists (2026-12-29, evening)

Built to close the gaps listed just above. Tested on Linux only
(`join/tests/run_tests.py` 23 tests, `prototype/tests/test_secure.py` 9, `test_ha.py` 7).

**What is now enforced**

- **Signed role list** (`swarmnet/roles.py`, `swarmnet role <device> coordinator,client`). The
  founder signs, with the CA key, a list of which device ids hold which roles. Members verify
  it against the pinned CA, never accept an older version, and receive it wherever they
  receive the revocation list (join, `sync`, renewal, or pushed by a peer). No list, a list
  that fails verification, or a device not on it: no roles (fail closed) (tested).
- **Only a `coordinator` (or `backup`) device can command a worker.** A worker refuses `hello`,
  every session-control message and the harness messages (`net`, `load`, `stats`) from a device
  without the role; `--coordinator-id` narrows it further. This is the default in secure mode:
  there is no "any member may coordinate" any more (tested: a worker-only device is refused
  each message, cannot forge a list, and is accepted only after the founder signs it in).
- **Only a `backup` device can be named as backup coordinator**, and the primary refuses to
  replicate to a device at the backup's address that lacks the role.
- **The backup listens only to its primary**: replication and heartbeats count only from a
  device with the `coordinator` role, and always the same one (`--primary-id`, else the first
  such device to replicate). Others are disconnected before their message is looked at, so they
  can neither plant a conversation nor hold off a take-over (tested with a worker-only device
  and with a second coordinator-role device, while the real primary is killed).
- **Only a `client` (or `coordinator`) device is answered by a coordinator server** (tested).
- **Workers are pinned by default.** In secure mode the coordinator refuses any worker address
  given without the device id expected there (`device-id@host:port`), at start and for late
  joiners. Trust-on-first-answer is now opt-in (`--trust-first-contact`) (tested).
- **Certificates renew themselves.** Every prototype process fetches both lists and renews
  its certificate (new key) at half-life, over mutual TLS to the founder, on a timer
  (`--crl-sync-s`, default 60 s). A revoked or expired device cannot renew. The founder's
  service now renews the founder's own certificate too; before, it would have expired after 7
  days and stopped all renewals. Connections that outlive the certificate they were opened
  with are closed at its expiry by either end and re-made (tested with 16-second
  certificates over two lifetimes; the revoked device ends with an expired certificate).
- **Revocation spreads without anyone running `sync`.** The fetch is on by default (60 s). A
  process whose list changed pushes it to the peers it is connected to (coordinator to every
  worker, worker to its coordinators); the receiver checks the signature and version, so the
  sender needs no trust (tested: founder revokes, nothing else is done by hand, the worker is
  dropped 1.9 s later with a 1 s fetch interval and the other workers refuse it).
- **Optional spot checks** (`--spot-check N`): every N tokens the coordinator compares a
  standby's output for the last position with the primary's (for the last slice: with the
  token the client was given). A primary returning slightly wrong numbers is flagged at its
  slice (tested, relayed and direct). See its limits below.

**What this does NOT change. Do not read the list above as more than it is.**

- **A worker in the chain still sees the hidden states it computes on, in the clear, and so
  does each standby.** With public weights these can be turned back into the prompt. Roles,
  pinning and TLS decide *which* devices are in that position; they do nothing to protect the
  data from those devices. A stolen worker key, until revoked or expired, is in that position.
- **A worker can still return wrong outputs and usually nobody notices.** Spot checks are
  off by default, sample one position in N, need a standby for the slice, and say only that
  primary and standby disagree, not which is wrong. In direct mode (and relayed with
  `--log neighbour`) hidden states are compared buffer against buffer, so a worker that
  stores the right value and sends a wrong one is caught only at the last slice. A primary
  and standby that collude, or one owner running both, defeat it. On a real engine a replica
  rebuilt by batched replay is not bit-identical to one fed token by token (measured: up to
  0.125 in logits), so exact comparison is skipped for it unless a tolerance is set; a
  tolerance wide enough for that is wide enough to hide a small deliberate change.
- **Honest replicas do not agree bit for bit on real hardware.** Measured the same evening
  on two Macs: a two-chip chain diverged from a one-chip run at token 113, and two runs on
  one chip with different prompt chunking at token 74. So an exact spot check between
  different chips is a false-alarm generator, a check with a tolerance is weaker still, and
  any mismatch is evidence, not proof. The spot check knows about batched replay
  (`replay_exact`) but not about chips; it is off by default and must be given a tolerance
  on a mixed fleet. The protocol itself never relies on replicas agreeing: old primaries
  are fenced by epoch and input id, not by comparing values.
- **The coordinator and the backup coordinator hold the whole prompt and answer.** The
  `coordinator` role is exactly as powerful as it sounds: such a device can start
  conversations on any worker, and one that is the designated primary can feed its backup
  anything. Whoever controls the founder decides who that is.
- **Taking a role away is slow.** The role list has no expiry. A member that cannot reach the
  founder, and is not pushed the list, keeps the old one for ever. Revoking the device is the
  dependable path (bounded by the revocation list's own expiry).
- **The 60 s default is still a window**, and the push only reaches devices connected to
  someone who has the new list. A worker with no coordinator connected learns on its own timer.
- **Renewal depends on the founder being reachable** during the second half of every
  certificate's life. If it is not, the device drops out at expiry. Nothing warns anyone.
- Connections are cut at certificate expiry even when the device has renewed: one reconnect
  per connection per lifetime (the conversation state survives; with standbys the client sees
  an ordinary fail-over, without them a pause of about the rejoin interval).
- The replication link between coordinators is not cut at expiry or on revocation.
- The role list is signed with the CA key through `openssl dgst`; the CA key therefore signs
  something other than certificates and CRLs. A CA-key thief can also write any role list
  (they could already mint any certificate).
- Denial of service is unchanged: nothing limits connections, handshakes or pushed lists
  (each pushed list costs the receiver a signature check).

- **Checkpoint holders (low-redundancy mode, added the same evening) are one more place the
  data sits.** A holder receives every input of the slices it holds and their full state, in
  the clear, and keeps them for the whole conversation. It is an ordinary enrolled device with
  no special role. It accepts writes and reads only from devices the conversation's coordinator
  listed (tested: an outside member's read and forged write are refused), but a device *inside*
  the conversation can overwrite a holder's record with garbage; the damage is a slower
  recovery, because a restoring replica uses only what matches the coordinator's input ids and
  otherwise replays from the coordinator. A holder that serves a wrong state with the right
  ids would be believed: nothing checks a restored state.

**What it would take to actually protect a conversation from the machines that run it** (none
of it built or designed here):

1. *Attested, hardened workers*: proof, checked before a device is given a slice, that the key
   lives in hardware on a managed Mac running an unmodified worker (Secure Enclave key plus
   device attestation through MDM), so that "enrolled" means more than "someone had an
   invite". Even then the owner of the machine with enough effort can read its memory.
2. *Redundant execution*: two or three independently owned devices compute every position and
   the coordinator compares all of them (not a sample), at two to three times the compute,
   with an engine whose outputs are bit-reproducible across those devices, which the measured
   batched-replay difference shows is not free.
3. *Keeping the two ends of the model on trusted machines*: the first layers (which see the
   token embeddings) and the last (which produce the answer) on the user's own or the
   company's attested devices reduces what an untrusted middle slice learns; how much is a
   research question, and hidden states from middle layers are still invertible in part.
4. Cryptographic approaches (homomorphic encryption, multi-party computation) are orders of
   magnitude too slow for a model of this size today.

## Other weaknesses worth knowing

- **Clock dependence.** A device with a wrong clock is locked out or locks
  others out. In particular each new revocation list is dated "now" by the
  founder's clock; a member whose clock is behind rejects all handshakes until
  its clock passes that moment. (The founder therefore reissues the list only on
  revocation or at half-life.) Not tested: clocks cannot be skewed in the tests.
- **Device names are self-chosen** and not confirmed by the founder.
- **The first connection of a join is unauthenticated** by design; it carries
  only the public CA certificate, which is then checked against the invite.
- The one-byte acknowledgement after the handshake is a convenience so that a
  rejected client finds out at once. Security does not depend on it.

## Deliberately out of scope for this prototype

- **Hardware attestation.** Nothing proves that a key lives on a particular
  Mac, or on a Mac at all.
- **Key storage in the Secure Enclave / Keychain.** Keys are files (see README).
- **Device posture checks.** No check of OS version, disk encryption, MDM
  enrolment, or whether the device is compromised, at join or afterwards.
- Protection of data **from members** (see above), from malware or other users
  on a member device, and from someone with physical access to an unlocked Mac.
- Authorisation finer than "is a member" plus the named roles of the signed role list.
- Denial of service, traffic analysis, hiding membership.
- A second founder, CA key backup or rotation, an offline CA.
- Audit logging beyond the `serve` process's console output.

## What the beta commands add (2026-12-30, `node/`)

Tested on Linux by `node/tests/run_tests.py`; not on macOS.

- **Enrolment with the connection opened by the founder** (`./swarm join` waiting, `./swarm admit`
  dialling). Only the direction of the TCP connection changes: the joiner is still the TLS
  client, checks the CA against the fingerprint in the invite and the founder's proof of the
  invite secret; the founder still consumes the invite. New exposure: while it waits, the
  joiner has an open port that anyone can connect to. A stranger's connection fails those
  checks and the joiner goes on waiting, so the cost is delay, not enrolment.
- **Renewal over an existing link.** A member whose ordinary renewal is overdue (it cannot
  dial the founder) sends its request over the mutually authenticated connection the
  coordinator holds to it; the coordinator, which is the founder, applies the same rule as
  the renewal service (an active, un-revoked device gets a certificate for its own id).
- **The invite also carries** the first Mac's addresses, ports and the model's name. None of
  that is secret; the bearer-token property of the invite is unchanged.
- **Roles are assigned automatically**: the Mac that ran `init` gets coordinator and client,
  every joiner is worker-only. `status` is answered to any enrolled device (names, memory
  figures, layer ranges, timings: no text); `chat` only to the client or coordinator role.
- **A local control server** on each Mac (`node/CONTROL_API.md`): loopback only, a random token
  on every API request, Host and Origin checked. Anything that can read `~/.swarm/control.json`
  (any process of the same user) can control the node and use the chat. The OpenAI-compatible
  endpoint is loopback-only plain HTTP with an optional key; any local process can use it.
- **Unchanged and still the main limit:** every enrolled Mac that holds layers, a spare copy or
  a standby sees hidden states in the clear, which can be turned back into the prompt, and can
  return wrong ones. The beta is for Macs whose owners trust each other.
