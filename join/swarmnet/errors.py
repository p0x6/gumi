class SwarmnetError(Exception):
    """Any failure reported by swarmnet."""


class Rejected(SwarmnetError):
    """A TLS handshake or enrolment request was refused."""
