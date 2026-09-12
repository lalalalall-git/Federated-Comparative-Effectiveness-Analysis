"""Length-prefixed JSON RPC, HMAC authentication and CKKS serialization."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import socket
import struct
import time
from collections import OrderedDict
from dataclasses import asdict
from typing import Any, Mapping

from crypto.ckks import EncryptedVectorMessage


MAX_FRAME_BYTES = 64 * 1024 * 1024


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sign_envelope(envelope: Mapping[str, Any], secret: str) -> dict[str, Any]:
    output = dict(envelope)
    output.pop("signature", None)
    signature = hmac.new(
        secret.encode("utf-8"), canonical_json(output), hashlib.sha256
    ).hexdigest()
    output["signature"] = signature
    return output


def verify_envelope(envelope: Mapping[str, Any], secret: str) -> None:
    provided = str(envelope.get("signature", ""))
    unsigned = dict(envelope)
    unsigned.pop("signature", None)
    expected = hmac.new(
        secret.encode("utf-8"), canonical_json(unsigned), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(provided, expected):
        raise PermissionError("Invalid HMAC signature.")


def new_envelope(
    *,
    sender_id: str,
    round_id: str,
    message_kind: str,
    payload: Mapping[str, Any],
    secret: str,
) -> dict[str, Any]:
    return sign_envelope(
        {
            "protocol_version": 1,
            "sender_id": sender_id,
            "round_id": round_id,
            "message_kind": message_kind,
            "nonce": secrets.token_hex(16),
            "timestamp_unix": time.time(),
            "payload": dict(payload),
        },
        secret,
    )


class ReplayWindow:
    """Bounded nonce cache with timestamp validation."""

    def __init__(self, *, clock_skew_seconds: float, max_entries: int) -> None:
        self.clock_skew_seconds = float(clock_skew_seconds)
        self.max_entries = int(max_entries)
        self._nonces: OrderedDict[str, float] = OrderedDict()

    def check_and_store(self, envelope: Mapping[str, Any], *, now: float | None = None) -> None:
        current = time.time() if now is None else float(now)
        timestamp = float(envelope["timestamp_unix"])
        if abs(current - timestamp) > self.clock_skew_seconds:
            raise PermissionError("Message timestamp is outside the allowed clock skew.")
        nonce = str(envelope["nonce"])
        if not nonce:
            raise PermissionError("Missing nonce.")
        if nonce in self._nonces:
            raise PermissionError("Replay detected.")
        self._nonces[nonce] = timestamp
        self._nonces.move_to_end(nonce)
        while len(self._nonces) > self.max_entries:
            self._nonces.popitem(last=False)


def encrypted_message_to_dict(message: EncryptedVectorMessage) -> dict[str, Any]:
    return {
        "sender_id": message.sender_id,
        "label": message.label,
        "vector_length": int(message.vector_length),
        "chunk_lengths": [int(value) for value in message.chunk_lengths],
        "ciphertext_chunks_b64": [
            base64.b64encode(chunk).decode("ascii")
            for chunk in message.ciphertext_chunks
        ],
        "encryption_seconds": float(message.encryption_seconds),
        "ciphertext_bytes": int(message.serialized_bytes),
    }


def encrypted_message_from_dict(payload: Mapping[str, Any]) -> EncryptedVectorMessage:
    chunks = tuple(
        base64.b64decode(value, validate=True)
        for value in payload["ciphertext_chunks_b64"]
    )
    message = EncryptedVectorMessage(
        sender_id=str(payload["sender_id"]),
        label=str(payload["label"]),
        vector_length=int(payload["vector_length"]),
        chunk_lengths=tuple(int(value) for value in payload["chunk_lengths"]),
        ciphertext_chunks=chunks,
        encryption_seconds=float(payload.get("encryption_seconds", 0.0)),
    )
    if len(message.chunk_lengths) != len(message.ciphertext_chunks):
        raise ValueError("Ciphertext chunk count does not match chunk-length metadata.")
    if sum(message.chunk_lengths) != message.vector_length:
        raise ValueError("Chunk lengths do not sum to vector length.")
    declared_bytes = payload.get("ciphertext_bytes")
    if declared_bytes is not None and int(declared_bytes) != message.serialized_bytes:
        raise ValueError("Declared ciphertext byte count is incorrect.")
    return message


def encode_frame(message: Mapping[str, Any]) -> bytes:
    body = canonical_json(message)
    if len(body) > MAX_FRAME_BYTES:
        raise ValueError("RPC frame exceeds maximum size.")
    return struct.pack("!Q", len(body)) + body


def _recv_exact(connection: socket.socket, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        block = connection.recv(length - len(chunks))
        if not block:
            raise ConnectionError("Connection closed before frame completed.")
        chunks.extend(block)
    return bytes(chunks)


def recv_frame(connection: socket.socket) -> tuple[dict[str, Any], int]:
    header = _recv_exact(connection, 8)
    (length,) = struct.unpack("!Q", header)
    if length <= 0 or length > MAX_FRAME_BYTES:
        raise ValueError("Invalid RPC frame length.")
    body = _recv_exact(connection, length)
    return json.loads(body.decode("utf-8")), 8 + length


def send_frame(connection: socket.socket, message: Mapping[str, Any]) -> int:
    frame = encode_frame(message)
    connection.sendall(frame)
    return len(frame)


def rpc_call(
    host: str,
    port: int,
    envelope: Mapping[str, Any],
    *,
    timeout_seconds: float,
) -> tuple[dict[str, Any], int, int]:
    with socket.create_connection((host, int(port)), timeout=timeout_seconds) as connection:
        connection.settimeout(timeout_seconds)
        sent = send_frame(connection, envelope)
        response, received = recv_frame(connection)
    return response, sent, received
