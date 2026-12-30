"""swarmnode: the beta product layer.  `./swarm init | join | up | chat | status ...`

Built on the pieces that already exist in this bundle and changes none of their behaviour:
  prototype/swarmchain   the chain (Coordinator, Worker, text path, owner-guard supervisor)
  join/swarmnet          identity: private CA, invites, mutual TLS, roles, revocation
  guard                  the owner guard (may this Mac serve, how much memory, is it leaving)

Everything in this package was developed and tested on Linux with stand-in engines.  Code that
only runs on macOS is marked "macOS only, UNTESTED" where it lives.
"""
VERSION = "0.1-beta2"
