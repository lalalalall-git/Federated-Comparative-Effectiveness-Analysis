"""Public-key-only CKKS aggregation process for the minimal RPC prototype."""

from __future__ import annotations

import argparse
import json
import os
import re
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from crypto.ckks import CKKSPublicAggregationServer
from distributed.rpc_protocol import (
    ReplayWindow,
    encrypted_message_from_dict,
    encrypted_message_to_dict,
    new_envelope,
    recv_frame,
    rpc_call,
    send_frame,
    verify_envelope,
)


SAFE_ROUND = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


class AggregatorState:
    def __init__(
        self,
        *,
        session_dir: Path,
        public_context_path: Path,
        expected_centers: list[str],
        coordinator_host: str,
        coordinator_port: int,
        rpc_timeout_seconds: float,
        round_timeout_seconds: float,
        clock_skew_seconds: float,
        replay_cache_entries: int,
    ) -> None:
        self.session_dir = session_dir
        self.expected_centers = tuple(expected_centers)
        self.center_secrets = {
            center: os.environ[f"FEDCOX_HMAC_{center}"]
            for center in self.expected_centers
        }
        self.aggregator_secret = os.environ["FEDCOX_HMAC_AGGREGATOR"]
        self.admin_secret = os.environ["FEDCOX_HMAC_ADMIN"]
        self.coordinator_host = coordinator_host
        self.coordinator_port = coordinator_port
        self.rpc_timeout_seconds = rpc_timeout_seconds
        self.round_timeout_seconds = round_timeout_seconds
        self.replay = ReplayWindow(
            clock_skew_seconds=clock_skew_seconds,
            max_entries=replay_cache_entries,
        )
        self.server = CKKSPublicAggregationServer(
            public_context_path.read_bytes()
        )
        if self.server.has_secret_key:
            raise RuntimeError("Aggregator loaded a secret-bearing CKKS context.")
        self.lock = threading.Lock()
        self.rounds: dict[str, dict[str, Any]] = {}

    def _verify(self, envelope: Mapping[str, Any]) -> None:
        sender = str(envelope.get("sender_id", ""))
        if sender == "ORCHESTRATOR":
            secret = self.admin_secret
        else:
            if sender not in self.center_secrets:
                raise PermissionError("Unknown center ID.")
            secret = self.center_secrets[sender]
        verify_envelope(envelope, secret)
        with self.lock:
            self.replay.check_and_store(envelope)

    def process(self, envelope: Mapping[str, Any], request_bytes: int) -> dict[str, Any]:
        self._verify(envelope)
        kind = str(envelope["message_kind"])
        if kind == "shutdown":
            return {"status": "SHUTTING_DOWN"}
        if kind == "health_check":
            return {
                "status": "HEALTHY",
                "aggregator_has_secret_key": self.server.has_secret_key,
            }
        if kind not in {
            "cox_statistics",
            "robust_meat",
            "balance_statistics",
            "weighted_survival",
        }:
            raise ValueError("Unsupported aggregator message kind.")
        center = str(envelope["sender_id"])
        round_id = str(envelope["round_id"])
        if not SAFE_ROUND.fullmatch(round_id):
            raise ValueError("Unsafe round ID.")
        encrypted = encrypted_message_from_dict(
            envelope["payload"]["encrypted_message"]
        )
        if encrypted.sender_id != center:
            raise PermissionError("Encrypted sender metadata does not match HMAC sender.")
        if encrypted.label != round_id:
            raise ValueError("Encrypted label does not match round ID.")

        should_process = False
        with self.lock:
            state = self.rounds.setdefault(
                round_id,
                {
                    "created": time.time(),
                    "kind": kind,
                    "metadata": {
                        key: envelope["payload"].get(key)
                        for key in (
                            "beta",
                            "information",
                            "covariates",
                            "layout_metadata",
                        )
                    },
                    "messages": {},
                    "request_bytes": {},
                    "processing": False,
                },
            )
            if time.time() - state["created"] > self.round_timeout_seconds:
                raise TimeoutError("Aggregation round expired before all centers arrived.")
            if state["kind"] != kind:
                raise ValueError("Round message kind changed.")
            current_metadata = {
                key: envelope["payload"].get(key)
                for key in (
                    "beta",
                    "information",
                    "covariates",
                    "layout_metadata",
                )
            }
            if current_metadata != state["metadata"]:
                raise ValueError("Round metadata differs across centers.")
            if center in state["messages"]:
                raise PermissionError("Duplicate center submission for the same round.")
            state["messages"][center] = encrypted
            state["request_bytes"][center] = int(request_bytes)
            if (
                set(state["messages"]) == set(self.expected_centers)
                and not state["processing"]
            ):
                state["processing"] = True
                should_process = True

        if not should_process:
            return {
                "status": "ACCEPTED",
                "round_id": round_id,
                "received_center": center,
            }

        with self.lock:
            state = self.rounds[round_id]
            messages = [state["messages"][center] for center in self.expected_centers]
            metadata = dict(state["metadata"])
            center_request_bytes = dict(state["request_bytes"])
            created = float(state["created"])
        aggregate, aggregation_seconds = self.server.aggregate(messages)
        forward = new_envelope(
            sender_id="AGGREGATOR",
            round_id=round_id,
            message_kind=kind,
            payload={
                **metadata,
                "encrypted_message": encrypted_message_to_dict(aggregate),
            },
            secret=self.aggregator_secret,
        )
        coordinator_response, forward_bytes, response_bytes = rpc_call(
            self.coordinator_host,
            self.coordinator_port,
            forward,
            timeout_seconds=self.rpc_timeout_seconds,
        )
        if coordinator_response.get("status") != "PASS":
            raise RuntimeError(
                f"Coordinator rejected aggregate: {coordinator_response}"
            )
        telemetry = {
            "status": "PASS",
            "round_id": round_id,
            "message_kind": kind,
            "centers": list(self.expected_centers),
            "aggregation_seconds": aggregation_seconds,
            "round_wall_seconds": time.time() - created,
            "client_request_bytes": center_request_bytes,
            "client_request_bytes_total": int(sum(center_request_bytes.values())),
            "aggregate_ciphertext_bytes": int(aggregate.serialized_bytes),
            "aggregator_to_coordinator_bytes": int(forward_bytes),
            "coordinator_response_bytes": int(response_bytes),
            "aggregator_has_secret_key": self.server.has_secret_key,
        }
        _write_json(
            self.session_dir / f"aggregator_{round_id}.json", telemetry
        )
        with self.lock:
            self.rounds.pop(round_id, None)
        return {
            "status": "AGGREGATED",
            "round_id": round_id,
            "coordinator_status": coordinator_response["status"],
        }


class AggregatorHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        try:
            envelope, request_bytes = recv_frame(self.request)
            response = self.server.state.process(envelope, request_bytes)  # type: ignore[attr-defined]
            if envelope.get("message_kind") == "shutdown":
                threading.Thread(
                    target=self.server.shutdown, daemon=True  # type: ignore[attr-defined]
                ).start()
        except Exception as exc:
            response = {
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        send_frame(self.request, response)


class AggregatorServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-dir", required=True)
    parser.add_argument("--public-context", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--coordinator-host", required=True)
    parser.add_argument("--coordinator-port", type=int, required=True)
    parser.add_argument("--centers", nargs="+", required=True)
    parser.add_argument("--rpc-timeout", type=float, required=True)
    parser.add_argument("--round-timeout", type=float, required=True)
    parser.add_argument("--clock-skew", type=float, required=True)
    parser.add_argument("--replay-cache", type=int, required=True)
    args = parser.parse_args()
    session_dir = Path(args.session_dir).resolve()
    state = AggregatorState(
        session_dir=session_dir,
        public_context_path=Path(args.public_context).resolve(),
        expected_centers=args.centers,
        coordinator_host=args.coordinator_host,
        coordinator_port=args.coordinator_port,
        rpc_timeout_seconds=args.rpc_timeout,
        round_timeout_seconds=args.round_timeout,
        clock_skew_seconds=args.clock_skew,
        replay_cache_entries=args.replay_cache,
    )
    with AggregatorServer((args.host, args.port), AggregatorHandler) as server:
        server.state = state  # type: ignore[attr-defined]
        _write_json(
            session_dir / "aggregator_ready.json",
            {
                "status": "READY",
                "pid": os.getpid(),
                "host": args.host,
                "port": args.port,
                "has_secret_key": state.server.has_secret_key,
                "patient_paths_received": 0,
            },
        )
        server.serve_forever(poll_interval=0.1)


if __name__ == "__main__":
    main()
