"""Independent holders for a synthetic, fixed-roster Fed-BioMed LOM loopback test."""
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import time

import numpy as np

from crypto import lom as u
from distributed import rpc_protocol as rpc

HOST = "127.0.0.1"
ENVELOPE_FIELDS = {"protocol_version", "sender_id", "round_id", "message_kind", "nonce",
                   "timestamp_unix", "payload", "signature"}
PAYLOAD_FIELDS = {"session", "label", "tau", "members", "slots", "size", "masked_b64"}


def reply(data):
    print(json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)


def decode_public(item):
    public = item["pem"].encode("ascii")
    if hashlib.sha256(public).hexdigest() != item["sha256"]:
        raise ValueError("Pinned public key mismatch")
    return public


class Client:
    def __init__(self, center):
        self.center = center
        self.last_envelope = None

    def generate(self, port, auth):
        self.port = port
        self.auth = auth
        self.key = u.dh.DHKey()
        self.secrets = {}
        self.used = set()
        public = self.key.export_public_key()
        self.public_fingerprint = hashlib.sha256(public).hexdigest()
        return {"public_pem": public.decode("ascii"), "held_key_generated_here": True}

    def provision(self, session, public_keys):
        if set(public_keys) != set(u.MEMBERS):
            raise ValueError("Public keys must cover the four-center roster")
        nonce = bytes.fromhex(session)
        if len(nonce) != 16:
            raise ValueError("LOM session identifier must represent 16 bytes")
        pins = {center: decode_public(public_keys[center]) for center in u.MEMBERS}
        if hashlib.sha256(pins[self.center]).hexdigest() != self.public_fingerprint:
            raise ValueError("Provisioned public key differs from the local public key")
        agreement = u.dh.DHKeyAgreement(self.center, self.key, nonce)
        self.secrets = {peer: agreement.agree(peer, public) for peer, public in pins.items()
                        if peer != self.center}
        self.core = u.lom.LOM(nonce=nonce)
        self.session = session
        return {"verified_peers": len(self.secrets), "key_and_secrets_held_inside_client": True}

    def submit(self, label, tau, size, variant):
        from distributed.synthetic_vectors import local_vector

        round_id = f"{label}:{tau}"
        if variant == "old_session":
            envelope = self.last_envelope
        elif variant in {"same_sender_new_envelope", "schema_extra"}:
            if self.last_envelope["round_id"] != round_id:
                raise ValueError("Previous contribution belongs to a different round")
            payload = dict(self.last_envelope["payload"])
            if variant == "schema_extra":
                payload["unexpected_field"] = True
            envelope = rpc.new_envelope(sender_id=self.center, round_id=round_id,
                                        message_kind="lom_masked_vector", payload=payload, secret=self.auth)
        else:
            if tau in self.used:
                raise ValueError("LOM round counter was already used in this session")
            self.used.add(tau)
            slots = u.integer_slots(label, size)
            values = local_vector(self.center, size, slots)
            integers, _ = u.encode(values, slots)
            masked = self.core.protect(node_id=self.center, pairwise_secrets=self.secrets, tau=tau,
                                       x_u_tau=integers, node_ids=list(u.MEMBERS))
            payload = {"session": self.session, "label": label, "tau": tau, "members": list(u.MEMBERS),
                       "slots": list(slots), "size": size,
                       "masked_b64": base64.b64encode(np.asarray(masked, dtype="<u8").tobytes()).decode("ascii")}
            envelope = rpc.new_envelope(sender_id=self.center, round_id=round_id,
                                        message_kind="lom_masked_vector", payload=payload, secret=self.auth)
            self.last_envelope = envelope
        answer, _, _ = rpc.rpc_call(HOST, self.port, envelope, timeout_seconds=6)
        if set(answer) != {"status"}:
            raise ValueError("Unexpected fields in the contribution acknowledgement")
        return {"status": answer["status"]}


class Coordinator:
    def __init__(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.bind((HOST, 0))
        self.socket.listen(8)
        self.replay = rpc.ReplayWindow(clock_skew_seconds=30., max_entries=512)
        self.closed = set()
        self.active_session = None
        self.last_tau = 0

    def ready(self):
        return {"port": self.socket.getsockname()[1], "uid": os.geteuid(),
                "input_schema": "explicit LOM envelope and typed payload",
                "private_key_loaded": False, "pairwise_secrets_loaded": False}

    def accept_submission(self, env, expected, auth, aggregate_inputs, seen, length):
        if set(env) != ENVELOPE_FIELDS or env["sender_id"] not in u.MEMBERS:
            return "schema_rejected"
        sender = env["sender_id"]
        try:
            rpc.verify_envelope(env, auth[sender])
        except PermissionError:
            return "authentication_rejected"
        payload = env["payload"]
        if not isinstance(payload, dict) or set(payload) != PAYLOAD_FIELDS:
            return "schema_rejected"
        if payload["session"] != expected["session"]:
            return "old_session_rejected"
        if (env["protocol_version"] != 1 or env["message_kind"] != "lom_masked_vector"
            or env["round_id"] != f'{expected["label"]}:{expected["tau"]}'
            or any(payload[key] != value for key, value in expected.items())):
            return "schema_rejected"
        if sender in seen:
            return "duplicate_sender_rejected"
        try:
            self.replay.check_and_store(env)
            raw = base64.b64decode(payload["masked_b64"], validate=True)
        except (PermissionError, ValueError, TypeError):
            return "schema_rejected"
        if len(raw) != length * 8:
            return "schema_rejected"
        aggregate_inputs[sender] = np.frombuffer(raw, dtype="<u8").tolist()
        seen.add(sender)
        return "accepted"

    def aggregate_round(self, session, label, tau, size, auth, timeout):
        if set(auth) != set(u.MEMBERS):
            raise ValueError("Authentication keys must cover the four-center roster")
        if session != self.active_session:
            if self.active_session is not None:
                self.closed.add(self.active_session)
            if session in self.closed:
                raise ValueError("Cannot reopen a closed LOM session")
            self.active_session, self.last_tau = session, 0
        if not tau > self.last_tau:
            raise ValueError("LOM round counter must increase within a session")
        self.last_tau = tau
        slots = u.integer_slots(label, size)
        expected = {"session": session, "label": label, "tau": tau, "members": list(u.MEMBERS),
                    "slots": list(slots), "size": size}
        length = u.DIGITS * size - (u.DIGITS - 1) * len(slots)
        core = u.lom.LOM(nonce=bytes.fromhex(session))
        vectors, seen = {}, set()
        accepted, rejected = 0, {}
        deadline = time.monotonic() + timeout
        reply({"status": "round_ready"})
        while len(vectors) < len(u.MEMBERS):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self.socket.settimeout(remaining)
            try:
                connection, _ = self.socket.accept()
            except TimeoutError:
                break
            with connection:
                connection.settimeout(min(1., max(.01, deadline - time.monotonic())))
                env, _ = rpc.recv_frame(connection)
                status = self.accept_submission(env, expected, auth, vectors, seen, length)
                if status == "accepted":
                    accepted += 1
                else:
                    rejected[status] = rejected.get(status, 0) + 1
                rpc.send_frame(connection, {"status": status})
        if len(vectors) != len(u.MEMBERS):
            self.closed.add(session)
            self.active_session = None
            return {"status": "timeout_aborted", "accepted": accepted, "rejected": rejected,
                    "sum_released": False}
        encoded_sum = core.aggregate([vectors[c] for c in u.MEMBERS])
        total = u.join_sum(encoded_sum, size, slots)
        return {"status": "complete", "accepted": accepted, "rejected": rejected,
                "sum_released": True, "sum_integer": total, "count_slots": list(slots)}


def worker(role):
    if role == "coordinator":
        actor = Coordinator()
        handlers = {"aggregate_round": actor.aggregate_round}
        reply(actor.ready())
    else:
        if role not in u.MEMBERS:
            raise ValueError("Unknown clinic role")
        actor = Client(role)
        handlers = {"generate": actor.generate, "provision": actor.provision, "submit": actor.submit}
        reply({"uid": os.geteuid(), "role": role})
    for command in sys.stdin:
        request = json.loads(command)
        op = request.pop("operation")
        if op == "stop":
            return
        try:
            result = handlers[op](**request)
            reply(result)
        except Exception as error:
            # Keep child errors typed; never emit inputs, key blobs or envelopes.
            reply({"error_type": type(error).__name__})


if __name__ == "__main__":
    worker(sys.argv[1])
