"""Public-key-only CKKS aggregation server for federated Cox statistics."""

from __future__ import annotations

from crypto.ckks import CKKSPublicAggregationServer


class CKKSCoxAggregationServer(CKKSPublicAggregationServer):
    """Cox-specific name for the generic ciphertext addition service.

    The inherited implementation loads a public-only TenSEAL context, validates
    message layouts, adds serialized ciphertext vectors, and returns a
    serialized encrypted sum. It cannot decrypt any client or aggregate value.
    """

