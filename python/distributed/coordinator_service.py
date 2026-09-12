"""Trusted coordinator process for the minimal distributed CKKS prototype."""

from __future__ import annotations

import argparse
import json
import os
import re
import socketserver
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from scipy.stats import norm

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from client.ckks_client import (
    BalanceStatisticsLayout,
    CoxStatisticsLayout,
    WeightedSurvivalStatisticsLayout,
)
from crypto.ckks import CKKSKeyAuthority, CKKSParameters
from distributed.rpc_protocol import (
    ReplayWindow,
    encrypted_message_from_dict,
    recv_frame,
    send_frame,
    verify_envelope,
)
from evaluation.metrics import (
    aggregate_balance_statistics,
    aggregate_weighted_survival_statistics,
)
from server.federated_server import (
    aggregate_statistics,
    build_tie_aware_robust_broadcast,
    efron_score_information,
)


SAFE_ROUND = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _load_parameters(path: Path) -> CKKSParameters:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return CKKSParameters(
        poly_modulus_degree=int(config["poly_modulus_degree"]),
        coeff_mod_bit_sizes=tuple(int(v) for v in config["coeff_mod_bit_sizes"]),
        global_scale_bits=int(config["global_scale_bits"]),
        chunk_size=int(config["chunk_size"]),
        integer_rounding_tolerance=float(config["integer_rounding_tolerance"]),
    )


class CoordinatorState:
    def __init__(
        self,
        *,
        session_dir: Path,
        event_times: list[float],
        parameters: CKKSParameters,
        clock_skew_seconds: float,
        replay_cache_entries: int,
    ) -> None:
        self.session_dir = session_dir
        self.event_times = event_times
        self.parameters = parameters
        self.authority = CKKSKeyAuthority(parameters)
        self.aggregator_secret = os.environ["FEDCOX_HMAC_AGGREGATOR"]
        self.admin_secret = os.environ["FEDCOX_HMAC_ADMIN"]
        self.replay = ReplayWindow(
            clock_skew_seconds=clock_skew_seconds,
            max_entries=replay_cache_entries,
        )
        self.lock = threading.Lock()
        (session_dir / "public_context.bin").write_bytes(
            self.authority.public_context_bytes
        )

    def verify_request(self, envelope: Mapping[str, Any]) -> None:
        sender = str(envelope.get("sender_id", ""))
        secret = (
            self.aggregator_secret
            if sender == "AGGREGATOR"
            else self.admin_secret
            if sender == "ORCHESTRATOR"
            else None
        )
        if secret is None:
            raise PermissionError("Coordinator accepts only aggregator/admin senders.")
        verify_envelope(envelope, secret)
        with self.lock:
            self.replay.check_and_store(envelope)

    def process(self, envelope: Mapping[str, Any], request_bytes: int) -> dict[str, Any]:
        self.verify_request(envelope)
        kind = str(envelope["message_kind"])
        if kind == "shutdown":
            return {"status": "SHUTTING_DOWN"}
        if kind not in {
            "cox_statistics",
            "robust_meat",
            "balance_statistics",
            "weighted_survival",
        }:
            raise ValueError(f"Unsupported coordinator message kind: {kind}.")
        round_id = str(envelope["round_id"])
        if not SAFE_ROUND.fullmatch(round_id):
            raise ValueError("Unsafe round ID.")
        payload = envelope["payload"]
        encrypted = encrypted_message_from_dict(payload["encrypted_message"])
        started = time.perf_counter()
        decrypted = self.authority.decrypt_message(encrypted)
        decryption_seconds = time.perf_counter() - started

        if kind == "cox_statistics":
            beta = np.asarray(payload["beta"], dtype=float)
            covariates = [str(value) for value in payload["covariates"]]
            layout = CoxStatisticsLayout(
                event_time_count=len(self.event_times),
                covariate_count=len(covariates),
                integer_rounding_tolerance=self.parameters.integer_rounding_tolerance,
            )
            local_sum = layout.unpack_local(
                decrypted,
                center_id="SECURE_SUM",
                beta=beta,
                covariates=covariates,
                event_times=self.event_times,
            )
            aggregated = aggregate_statistics([local_sum])
            score, information, log_likelihood = efron_score_information(aggregated)
            delta = np.linalg.solve(information, score)
            beta_new = beta + delta
            broadcast = build_tie_aware_robust_broadcast(aggregated)
            result = {
                "status": "PASS",
                "message_kind": kind,
                "round_id": round_id,
                "beta_current": beta.tolist(),
                "beta_new": beta_new.tolist(),
                "delta": delta.tolist(),
                "max_abs_delta": float(np.max(np.abs(delta))),
                "score": score.tolist(),
                "information": information.tolist(),
                "log_likelihood": float(log_likelihood),
                "sample_size": int(aggregated.sample_size),
                "event_count": int(aggregated.event_count),
                "treatment_counts": dict(aggregated.treatment_counts),
                "tie_aware_broadcast": asdict(broadcast),
                "decryption_seconds": decryption_seconds,
                "decrypted_vector_length": int(len(decrypted)),
                "request_bytes": int(request_bytes),
                "secret_key_resident_only_in_this_process": True,
            }
        elif kind == "robust_meat":
            beta = np.asarray(payload["beta"], dtype=float)
            information = np.asarray(payload["information"], dtype=float)
            p = len(beta)
            if decrypted.shape != (p * p,):
                raise ValueError("Robust-meat vector shape mismatch.")
            meat = decrypted.reshape((p, p))
            bread = np.linalg.inv(information)
            covariance = bread @ meat @ bread
            standard_errors = np.sqrt(np.diag(covariance))
            z_values = beta / standard_errors
            result = {
                "status": "PASS",
                "message_kind": kind,
                "round_id": round_id,
                "beta": beta.tolist(),
                "HR": np.exp(beta).tolist(),
                "robust_SE": standard_errors.tolist(),
                "CI_lower": np.exp(beta - 1.959963984540054 * standard_errors).tolist(),
                "CI_upper": np.exp(beta + 1.959963984540054 * standard_errors).tolist(),
                "P_value": (2.0 * norm.sf(np.abs(z_values))).tolist(),
                "information": information.tolist(),
                "meat": meat.tolist(),
                "covariance": covariance.tolist(),
                "decryption_seconds": decryption_seconds,
                "decrypted_vector_length": int(len(decrypted)),
                "request_bytes": int(request_bytes),
                "secret_key_resident_only_in_this_process": True,
            }
        elif kind == "balance_statistics":
            metadata = payload["layout_metadata"]
            layout = BalanceStatisticsLayout(
                continuous_names=tuple(metadata["continuous_names"]),
                binary_names=tuple(metadata["binary_names"]),
                multicategory_levels={
                    str(name): tuple(str(level) for level in levels)
                    for name, levels in metadata["multicategory_levels"].items()
                },
            )
            aggregate = layout.unpack_aggregate(decrypted)
            smd = aggregate_balance_statistics([aggregate])
            result = {
                "status": "PASS",
                "message_kind": kind,
                "round_id": round_id,
                "smd_after_iptw": smd.to_dict(orient="records"),
                "max_smd_after_iptw": float(smd["SMD_after_IPTW"].max()),
                "decryption_seconds": decryption_seconds,
                "decrypted_vector_length": int(len(decrypted)),
                "request_bytes": int(request_bytes),
                "secret_key_resident_only_in_this_process": True,
            }
        else:
            metadata = payload["layout_metadata"]
            layout = WeightedSurvivalStatisticsLayout(
                event_time_count=int(metadata["event_time_count"]),
                integer_rounding_tolerance=self.parameters.integer_rounding_tolerance,
            )
            aggregate = layout.unpack_aggregate(
                decrypted, event_times=self.event_times
            )
            rows: list[dict[str, Any]] = []
            for tau in (12.0, 18.0, 24.0):
                table = aggregate_weighted_survival_statistics(
                    [aggregate], tau=tau, numerical_tolerance=1.0e-6
                )
                rows.extend(table.to_dict(orient="records"))
            result = {
                "status": "PASS",
                "message_kind": kind,
                "round_id": round_id,
                "weighted_rmst_12_18_24": rows,
                "decryption_seconds": decryption_seconds,
                "decrypted_vector_length": int(len(decrypted)),
                "request_bytes": int(request_bytes),
                "secret_key_resident_only_in_this_process": True,
            }
        _write_json(self.session_dir / f"coordinator_{round_id}.json", result)
        return result


class CoordinatorHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        response: dict[str, Any]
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


class CoordinatorServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-dir", required=True)
    parser.add_argument("--event-grid", required=True)
    parser.add_argument("--ckks-config", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--clock-skew", type=float, required=True)
    parser.add_argument("--replay-cache", type=int, required=True)
    args = parser.parse_args()
    session_dir = Path(args.session_dir).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    event_times = json.loads(Path(args.event_grid).read_text(encoding="utf-8"))[
        "event_times"
    ]
    parameters = _load_parameters(Path(args.ckks_config))
    state = CoordinatorState(
        session_dir=session_dir,
        event_times=[float(value) for value in event_times],
        parameters=parameters,
        clock_skew_seconds=args.clock_skew,
        replay_cache_entries=args.replay_cache,
    )
    with CoordinatorServer((args.host, args.port), CoordinatorHandler) as server:
        server.state = state  # type: ignore[attr-defined]
        _write_json(
            session_dir / "coordinator_ready.json",
            {
                "status": "READY",
                "pid": os.getpid(),
                "host": args.host,
                "port": args.port,
                "public_context_bytes": state.authority.public_context_serialized_bytes,
                "has_secret_key": True,
            },
        )
        server.serve_forever(poll_interval=0.1)


if __name__ == "__main__":
    main()
