"""Small, role-separated CKKS wrapper built on TenSEAL/Microsoft SEAL.

Only additive homomorphic aggregation is needed for the Cox sufficient
statistics. Consequently, evaluation/rotation keys are intentionally omitted
from the public context to reduce its serialized size and attack surface.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np
import tenseal as ts


@dataclass(frozen=True)
class CKKSParameters:
    poly_modulus_degree: int
    coeff_mod_bit_sizes: tuple[int, ...]
    global_scale_bits: int
    chunk_size: int
    integer_rounding_tolerance: float

    @property
    def slot_count(self) -> int:
        return self.poly_modulus_degree // 2

    def validate(self) -> None:
        if self.poly_modulus_degree <= 0:
            raise ValueError("poly_modulus_degree must be positive.")
        if self.chunk_size <= 0 or self.chunk_size > self.slot_count:
            raise ValueError(
                "chunk_size must be positive and no larger than the CKKS slot count."
            )
        if self.global_scale_bits <= 0:
            raise ValueError("global_scale_bits must be positive.")
        if self.integer_rounding_tolerance <= 0:
            raise ValueError("integer_rounding_tolerance must be positive.")


@dataclass(frozen=True)
class EncryptedVectorMessage:
    """Serialized ciphertext chunks plus non-sensitive routing metadata."""

    sender_id: str
    label: str
    vector_length: int
    chunk_lengths: tuple[int, ...]
    ciphertext_chunks: tuple[bytes, ...]
    encryption_seconds: float

    @property
    def serialized_bytes(self) -> int:
        return sum(len(chunk) for chunk in self.ciphertext_chunks)


class CKKSKeyAuthority:
    """Own the secret key and release a public-only context.

    This object represents the trusted decryption authority. It must not be
    instantiated inside the aggregation server.
    """

    def __init__(self, parameters: CKKSParameters) -> None:
        parameters.validate()
        self.parameters = parameters
        private_context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=parameters.poly_modulus_degree,
            coeff_mod_bit_sizes=list(parameters.coeff_mod_bit_sizes),
        )
        private_context.global_scale = 2**parameters.global_scale_bits
        self._private_context = private_context
        self._public_context_bytes = private_context.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=False,
            save_relin_keys=False,
        )
        public_check = ts.context_from(self._public_context_bytes)
        if public_check.has_secret_key():
            raise RuntimeError("Serialized CKKS public context unexpectedly has a secret key.")

    @property
    def public_context_bytes(self) -> bytes:
        return self._public_context_bytes

    @property
    def public_context_serialized_bytes(self) -> int:
        return len(self._public_context_bytes)

    def decrypt_message(self, message: EncryptedVectorMessage) -> np.ndarray:
        values: list[float] = []
        for expected_length, serialized in zip(
            message.chunk_lengths, message.ciphertext_chunks, strict=True
        ):
            vector = ts.ckks_vector_from(self._private_context, serialized)
            decrypted = vector.decrypt()
            if len(decrypted) < expected_length:
                raise ValueError("Decrypted CKKS chunk is shorter than declared.")
            values.extend(float(value) for value in decrypted[:expected_length])
        if len(values) != message.vector_length:
            raise ValueError(
                f"Decrypted vector length {len(values)} does not match "
                f"declared length {message.vector_length}."
            )
        return np.asarray(values, dtype=float)


def load_public_context(public_context_bytes: bytes) -> ts.Context:
    context = ts.context_from(public_context_bytes)
    if context.has_secret_key():
        raise ValueError("A public CKKS role received a secret-bearing context.")
    return context


def encrypt_vector(
    *,
    public_context: ts.Context,
    sender_id: str,
    label: str,
    values: Sequence[float] | np.ndarray,
    chunk_size: int,
) -> EncryptedVectorMessage:
    if public_context.has_secret_key():
        raise ValueError("Client encryption must use a public-only CKKS context.")
    array = np.asarray(values, dtype=float).reshape(-1)
    started = time.perf_counter()
    chunks: list[bytes] = []
    chunk_lengths: list[int] = []
    for start in range(0, len(array), chunk_size):
        plain_chunk = array[start : start + chunk_size]
        encrypted = ts.ckks_vector(public_context, plain_chunk.tolist())
        chunks.append(encrypted.serialize())
        chunk_lengths.append(len(plain_chunk))
    if not chunks:
        raise ValueError("Cannot encrypt an empty vector.")
    return EncryptedVectorMessage(
        sender_id=sender_id,
        label=label,
        vector_length=len(array),
        chunk_lengths=tuple(chunk_lengths),
        ciphertext_chunks=tuple(chunks),
        encryption_seconds=time.perf_counter() - started,
    )


class CKKSPublicAggregationServer:
    """Add serialized CKKS ciphertexts without access to the secret key."""

    def __init__(self, public_context_bytes: bytes) -> None:
        self._public_context = load_public_context(public_context_bytes)

    @property
    def has_secret_key(self) -> bool:
        return bool(self._public_context.has_secret_key())

    def aggregate(
        self, messages: Sequence[EncryptedVectorMessage]
    ) -> tuple[EncryptedVectorMessage, float]:
        if not messages:
            raise ValueError("At least one encrypted client message is required.")
        first = messages[0]
        for message in messages[1:]:
            if message.label != first.label:
                raise ValueError("Encrypted message labels do not match.")
            if message.vector_length != first.vector_length:
                raise ValueError("Encrypted vector lengths do not match.")
            if message.chunk_lengths != first.chunk_lengths:
                raise ValueError("Encrypted chunk layouts do not match.")

        started = time.perf_counter()
        aggregated_chunks: list[bytes] = []
        for chunk_index in range(len(first.ciphertext_chunks)):
            accumulator = ts.ckks_vector_from(
                self._public_context, first.ciphertext_chunks[chunk_index]
            )
            for message in messages[1:]:
                operand = ts.ckks_vector_from(
                    self._public_context, message.ciphertext_chunks[chunk_index]
                )
                accumulator += operand
            aggregated_chunks.append(accumulator.serialize())
        aggregation_seconds = time.perf_counter() - started
        return (
            EncryptedVectorMessage(
                sender_id="SECURE_SUM",
                label=first.label,
                vector_length=first.vector_length,
                chunk_lengths=first.chunk_lengths,
                ciphertext_chunks=tuple(aggregated_chunks),
                encryption_seconds=0.0,
            ),
            aggregation_seconds,
        )

