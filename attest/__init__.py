"""Attested, hardened worker layer for the swarm.

A DEFENSIVE admission-control and integrity feature: a Mac only accepts work from, and only
sends work to, other Macs that can prove they are genuine, unmodified, security-enabled Macs
running the official unmodified app.  It raises the bar as far as supported macOS mechanisms
allow; it does NOT, and cannot, stop a determined owner of a machine with full control.  See
attest/README.md and attest/THREAT_MODEL_ADDED.md.  Nothing here claims secrecy of data from a
participating machine; the feature is identity / integrity / admission only.
"""
