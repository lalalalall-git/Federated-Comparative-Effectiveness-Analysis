"""MedFed encoding and envelope around pinned Fed-BioMed LOM and ECDH."""
from dataclasses import dataclass
import hashlib
import hmac
import importlib.util
import json
import math
from pathlib import Path
import secrets
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKOUT = ROOT.parents[1] / "vendor/fedbiomed"
COMMIT = "cfdcbf48be6d3095e8573aff251912479fbb7765"


def verify_vendored_source():
    record = json.loads((CHECKOUT / "PINNED_SOURCE.json").read_text())
    if (record["commit"], record["version"]) != (COMMIT, "v6.4.0"):
        raise ValueError("Unexpected Fed-BioMed pin")
    for name, digest in record["sha256"].items():
        with (CHECKOUT / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError("Vendored source checksum mismatch")
    return record

verify_vendored_source()
sys.path.insert(0, str(CHECKOUT))
from fedbiomed import __version__ as UPSTREAM_VERSION


def load_core(name):
    # Load intact leaf modules. The package initializer also eagerly imports
    # the unrelated Joye-Libert stack, which this adapter does not use.
    path = CHECKOUT / "fedbiomed/common/secagg" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"fedbiomed_pinned_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dh = load_core("_dh")
lom = load_core("_lom")
MEMBERS = ("C1", "C2", "C3", "C4")
NAME = "fedbiomed_lom"
PROTOCOL = "medfed-fbm-lom-q40-v1"
SCALE = 1 << 40
BIAS = 1 << 125
LIMIT = BIAS - 1
COUNT_LIMIT = 1 << 51
BITS = 42
RADIX = 1 << BITS
DIGITS = 3


def split(q):
    if not -LIMIT <= q <= LIMIT:
        raise OverflowError("Q40 integer exceeds the established local bound")
    biased = q + BIAS
    return [(biased >> (BITS * j)) & (RADIX - 1) for j in range(DIGITS)]


def encode(values, count_slots):
    counts = set(count_slots)
    encoded = []
    exact_q = []
    for j, value in enumerate(values):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError("Nonfinite sufficient statistic")
        if j in counts:
            q = int(x)
            if x != q or q < 0:
                raise ValueError("Expected a nonnegative exact count")
            if q > COUNT_LIMIT:
                raise OverflowError("Four-center count may exceed exact float64 integer range")
            encoded.append(q)
        else:
            scaled = x * SCALE
            if not math.isfinite(scaled):
                raise OverflowError("Q40 conversion exceeds finite range")
            q = round(scaled)
            encoded.extend(split(q))
        exact_q.append(q)
    return encoded, exact_q


def join_sum(values, size, count_slots):
    counts = set(count_slots)
    cursor = 0
    recovered = []
    for j in range(size):
        if j in counts:
            q = int(values[cursor])
            if not 0 <= q <= 4 * COUNT_LIMIT:
                raise OverflowError("Invalid aggregated count")
            cursor += 1
        else:
            digits = [int(x) for x in values[cursor:cursor + DIGITS]]
            if len(digits) != DIGITS or any(x < 0 or x > 4 * (RADIX - 1) for x in digits):
                raise OverflowError("Invalid aggregated digit")
            q = sum(x << (BITS * k) for k, x in enumerate(digits)) - 4 * BIAS
            if abs(q) > 4 * LIMIT:
                raise OverflowError("Aggregated Q40 integer exceeds four-center bound")
            cursor += DIGITS
        recovered.append(q)
    if cursor != len(values):
        raise ValueError("Aggregate has unexpected length")
    return recovered


def stage(label):
    if label.startswith("propensity"):
        return "PS"
    if label.startswith("secure_rank"):
        return "CDF"
    if label.startswith("cox"):
        return "Cox"
    if "meat" in label:
        return "Robust"
    if label == "weighted_balance":
        return "Balance"
    if label == "weighted_survival":
        return "Survival"
    return "Test"


def integer_slots(label, size, covariates=1):
    phase = stage(label)
    if phase == "CDF":
        return tuple(range(size))
    if phase == "PS":
        return (0, 1)
    if phase == "Survival":
        return tuple(range(4))
    if phase == "Cox":
        p = covariates
        m, remainder = divmod(size - 4, 5 + 4 * p + 2 * p * p)
        if remainder or m <= 0:
            raise ValueError("Cox vector does not fit the declared covariate count")
        start = 4 + (2 + 2 * p + p * p) * m
        return tuple(range(4)) + tuple(range(start, start + m))
    return ()


@dataclass
class Message:
    sender_id: str
    label: str
    vector_length: int
    payload: bytes
    metadata: bytes = b""
    signature: bytes = b""
    encryption_seconds: float = 0.

    @property
    def serialized_bytes(self):
        return len(self.payload)

    @property
    def envelope_bytes(self):
        return len(self.payload) + len(self.metadata) + len(self.signature)


class Backend:
    name = NAME
    has_secret_key = False
    

    def __init__(self, parameters, *, audit=False, covariates=1):
        self.parameters = parameters
        self.audit = audit
        self.covariates = covariates
        self.nonce = secrets.token_bytes(16)
        self.session = self.nonce.hex()
        keys = {center: dh.DHKey() for center in MEMBERS}
        publics = {center: key.export_public_key() for center, key in keys.items()}
        self.pairwise = {}
        for center in MEMBERS:
            agreement = dh.DHKeyAgreement(center, keys[center], self.nonce)
            self.pairwise[center] = {
                peer: agreement.agree(peer, publics[peer]) for peer in MEMBERS if peer != center
            }
        self.auth = {center: secrets.token_bytes(32) for center in MEMBERS}
        self.core = lom.LOM(nonce=self.nonce)
        self.setup_public_peer_bytes = 3 * sum(map(len, publics.values()))
        # Logical endpoint deliveries. No socket or setup wire format.
        self.setup_payload_bytes = self.setup_public_peer_bytes + 4 * len(self.nonce) + 8 * 32
        self.rows = {}
        self.sent = {}
        self.closed = set()
        self.started = {}
        self.tags = {}
        self.audit_vectors = {}
        self.audit_checks = []

    @property
    def public_context_bytes(self):
        return self

    def slots(self, label, size):
        return integer_slots(label, size, self.covariates)

    def row(self, label, size):
        if label not in self.rows:
            self.rows[label] = {
                "stage": stage(label), "label": label, "vector_length": size,
                "integer_slots": len(self.slots(label, size)), "rounds": 1,
                "client_upload_payload_bytes": 0, "client_upload_envelope_bytes": 0,
                "aggregate_serialized_bytes": 0, "aggregate_forward_network_bytes": 0,
                "protect_seconds": 0., "aggregate_seconds": 0., "decode_seconds": 0.,
            }
        return self.rows[label]

    def metadata(self, center, label, size):
        return json.dumps(
            [PROTOCOL, self.name, self.session, MEMBERS, center, label, self.tags[label],
             size, self.slots(label, size), BITS, DIGITS, self.covariates],
            separators=(",", ":"),
        ).encode()

    def protect(self, sender, label, values):
        if sender not in MEMBERS or label in self.closed:
            raise ValueError("Invalid participant or closed round")
        array = np.asarray(values, dtype=float).reshape(-1)
        seen = self.sent.setdefault(label, set())
        if sender in seen:
            raise ValueError("Duplicate submission in one session and round")
        self.started.setdefault(label, time.monotonic())
        tau = self.tags.setdefault(label, len(self.tags) + 1)
        seen.add(sender)
        size = len(array)
        begin = time.perf_counter()
        encoded, exact_q = encode(array, self.slots(label, size))
        masked = self.core.protect(
            node_id=sender, pairwise_secrets=self.pairwise[sender], tau=tau,
            x_u_tau=encoded, node_ids=list(MEMBERS),
        )
        payload = np.asarray(masked, dtype="<u8").tobytes()
        metadata = self.metadata(sender, label, size)
        signature = hmac.digest(self.auth[sender], metadata + payload, "sha256")
        elapsed = time.perf_counter() - begin
        message = Message(sender, label, size, payload, metadata, signature, elapsed)
        row = self.row(label, size)
        row["client_upload_payload_bytes"] += len(payload)
        row["client_upload_envelope_bytes"] += message.envelope_bytes
        row["protect_seconds"] += elapsed
        if self.audit:
            self.audit_vectors.setdefault(label, []).append(exact_q)
        return message

    def aggregate(self, messages):
        if not messages:
            raise ValueError("Missing round messages")
        label, size = messages[0].label, messages[0].vector_length
        if label in self.closed or label not in self.started:
            raise ValueError("Closed or unknown round")
        if time.monotonic() - self.started[label] > 30:
            self.closed.add(label)
            raise TimeoutError("Round deadline exceeded")
        if len(messages) != 4 or {m.sender_id for m in messages} != set(MEMBERS):
            self.closed.add(label)
            raise TimeoutError("Fixed roster incomplete")
        begin = time.perf_counter()
        length = DIGITS * size - (DIGITS - 1) * len(self.slots(label, size))
        for message in messages:
            if (message.label != label or message.vector_length != size
                or len(message.payload) != length * 8
                or message.metadata != self.metadata(message.sender_id, label, size)):
                raise ValueError("Message session, round, or layout mismatch")
            expected = hmac.digest(self.auth[message.sender_id], message.metadata + message.payload, "sha256")
            if not hmac.compare_digest(message.signature, expected):
                raise ValueError("Message authentication failed")
        vectors = [np.frombuffer(m.payload, dtype="<u8").tolist() for m in messages]
        total = self.core.aggregate(vectors)
        payload = np.asarray(total, dtype="<u8").tobytes()
        elapsed = time.perf_counter() - begin
        self.closed.add(label)
        row = self.row(label, size)
        row["aggregate_seconds"] += elapsed
        row["aggregate_serialized_bytes"] += len(payload)
        return Message("SECURE_SUM", label, size, payload), elapsed

    def decrypt_message(self, message):
        begin = time.perf_counter()
        slots = self.slots(message.label, message.vector_length)
        values = np.frombuffer(message.payload, dtype="<u8")
        q = join_sum(values, message.vector_length, slots)
        count_slots = set(slots)
        output = np.array([float(x) if j in count_slots else x / SCALE for j, x in enumerate(q)])
        self.row(message.label, message.vector_length)["decode_seconds"] += time.perf_counter() - begin
        if self.audit:
            expected = [sum(fields) for fields in zip(*self.audit_vectors.pop(message.label), strict=True)]
            if q != expected:
                raise AssertionError("Decoded integers differ from exact four-center sum")
            self.audit_checks.append({"label": message.label, "all_fixed_point_integers_exact": True,
                                      "integer_count_slots_exact": len(slots)})
        return output


@dataclass(frozen=True)
class LOMParameters:
    integer_rounding_tolerance: float = 1e-3


def load_lom_parameters(path):
    import yaml
    settings = yaml.safe_load(Path(path).read_text())
    if settings["backend"] != NAME:
        raise ValueError("Unexpected secure aggregation backend")
    return LOMParameters(float(settings["integer_rounding_tolerance"])), settings


def load_public_context(handle):
    """Accept a local protector for an in-process or client-owned session."""
    if not callable(getattr(handle, "protect", None)):
        raise TypeError("Expected a LOM protector")
    return handle


def protect_vector(*, public_context, sender_id, label, values):
    return public_context.protect(sender_id, label, np.asarray(values, dtype=float).reshape(-1))
