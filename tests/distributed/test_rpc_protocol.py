from __future__ import annotations

import socket
import time

import numpy as np
import pytest

from crypto.ckks import (
    CKKSKeyAuthority,
    CKKSParameters,
    encrypt_vector,
    load_public_context,
)
from distributed.rpc_protocol import (
    ReplayWindow,
    encrypted_message_from_dict,
    encrypted_message_to_dict,
    new_envelope,
    recv_frame,
    send_frame,
    verify_envelope,
)


def test_hmac_authentication_detects_payload_tampering() -> None:
    envelope = new_envelope(
        sender_id="C1",
        round_id="round_1",
        message_kind="health_check",
        payload={"value": 1},
        secret="test-secret",
    )
    verify_envelope(envelope, "test-secret")
    envelope["payload"]["value"] = 2
    with pytest.raises(PermissionError, match="HMAC"):
        verify_envelope(envelope, "test-secret")


def test_replay_window_rejects_duplicate_and_stale_messages() -> None:
    window = ReplayWindow(clock_skew_seconds=10, max_entries=10)
    envelope = {
        "nonce": "one",
        "timestamp_unix": 100.0,
    }
    window.check_and_store(envelope, now=100.0)
    with pytest.raises(PermissionError, match="Replay"):
        window.check_and_store(envelope, now=100.0)
    with pytest.raises(PermissionError, match="clock skew"):
        window.check_and_store(
            {"nonce": "two", "timestamp_unix": 70.0}, now=100.0
        )


def test_length_prefixed_frame_round_trip() -> None:
    left, right = socket.socketpair()
    try:
        message = {"status": "PASS", "value": [1, 2, 3]}
        sent = send_frame(left, message)
        received, read_bytes = recv_frame(right)
        assert received == message
        assert sent == read_bytes
    finally:
        left.close()
        right.close()


def test_ciphertext_base64_serialization_round_trip() -> None:
    parameters = CKKSParameters(
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=(60, 40, 40, 60),
        global_scale_bits=40,
        chunk_size=4096,
        integer_rounding_tolerance=1e-3,
    )
    authority = CKKSKeyAuthority(parameters)
    encrypted = encrypt_vector(
        public_context=load_public_context(authority.public_context_bytes),
        values=np.asarray([1.25, -2.5, 3.75]),
        sender_id="C1",
        label="round_1",
        chunk_size=parameters.chunk_size,
    )
    rebuilt = encrypted_message_from_dict(encrypted_message_to_dict(encrypted))
    assert rebuilt.sender_id == encrypted.sender_id
    assert rebuilt.label == encrypted.label
    assert rebuilt.serialized_bytes == encrypted.serialized_bytes
    assert np.allclose(authority.decrypt_message(rebuilt), [1.25, -2.5, 3.75], atol=1e-6)
