class GuminetError(Exception):
    """Any failure reported by guminet."""


class Rejected(GuminetError):
    """A TLS handshake or enrolment request was refused."""
