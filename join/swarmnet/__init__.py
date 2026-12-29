"""swarmnet: a private, mutually authenticated network for a few Macs.

No central service, no internet.  One device founds a network (it holds the
network CA), others join with a one-time invite, and afterwards every
connection between members is TLS 1.3 with certificates required and verified
on both sides and a revocation list checked on every handshake.

Public helpers for the rest of the system (see README.md):

    from swarmnet import (server_context, client_context, wrap_listener,
                          connect, peer_device_id, maintain, find_peers)
"""
from .errors import SwarmnetError, Rejected
from .tls import (server_context, client_context, wrap_listener, connect,
                  peer_device_id, install_crl, Listener)
from .enroll import join, renew, sync, maintain
from .discovery import find_peers, advertise, Peer

__all__ = ["SwarmnetError", "Rejected", "server_context", "client_context",
           "wrap_listener", "connect", "peer_device_id", "install_crl",
           "Listener", "join", "renew", "sync", "maintain", "find_peers",
           "advertise", "Peer"]
