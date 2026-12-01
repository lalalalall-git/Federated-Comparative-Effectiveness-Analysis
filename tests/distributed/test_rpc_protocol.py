"""Transport checks retained from the original backend-neutral RPC tests."""
import socket
import time

import pytest

from distributed.rpc_protocol import new_envelope, verify_envelope, ReplayWindow, send_frame, recv_frame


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


