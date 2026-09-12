"""One center-local process for the minimal distributed CKKS-RPC prototype."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from client.ckks_client import (
    BalanceStatisticsLayout,
    CKKSFederatedCoxClient,
    CoxStatisticsLayout,
    WeightedSurvivalStatisticsLayout,
)
from client.cox_statistics import (
    TieAwareRobustVarianceBroadcast,
    create_client_from_csv,
)
from crypto.ckks import CKKSParameters
from distributed.rpc_protocol import (
    encrypted_message_to_dict,
    new_envelope,
    rpc_call,
)


def _load_parameters(path: Path) -> CKKSParameters:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return CKKSParameters(
        poly_modulus_degree=int(config["poly_modulus_degree"]),
        coeff_mod_bit_sizes=tuple(int(v) for v in config["coeff_mod_bit_sizes"]),
        global_scale_bits=int(config["global_scale_bits"]),
        chunk_size=int(config["chunk_size"]),
        integer_rounding_tolerance=float(config["integer_rounding_tolerance"]),
    )


def _assert_local_path(data_path: Path, allowed_root: Path) -> None:
    resolved_data = data_path.resolve()
    resolved_root = allowed_root.resolve()
    if not resolved_data.is_relative_to(resolved_root):
        raise PermissionError(
            f"Client data path {resolved_data} is outside allowed root {resolved_root}."
        )
    if not resolved_data.is_file():
        raise FileNotFoundError(resolved_data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--center-id", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--allowed-root", required=True)
    parser.add_argument("--experiment-config", required=True)
    parser.add_argument("--ckks-config", required=True)
    parser.add_argument("--event-grid", required=True)
    parser.add_argument("--public-context", required=True)
    parser.add_argument("--aggregator-host", required=True)
    parser.add_argument("--aggregator-port", type=int, required=True)
    parser.add_argument("--rpc-timeout", type=float, required=True)
    parser.add_argument("--round-id", required=True)
    parser.add_argument(
        "--kind",
        choices=[
            "cox_statistics",
            "robust_meat",
            "balance_statistics",
            "weighted_survival",
        ],
        required=True,
    )
    parser.add_argument("--beta-json", required=True)
    parser.add_argument("--information-json")
    parser.add_argument("--broadcast-json")
    parser.add_argument("--log", required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    data_path = Path(args.data)
    allowed_root = Path(args.allowed_root)
    _assert_local_path(data_path, allowed_root)
    experiment = yaml.safe_load(
        Path(args.experiment_config).read_text(encoding="utf-8")
    )
    parameters = _load_parameters(Path(args.ckks_config))
    event_times = [
        float(value)
        for value in json.loads(Path(args.event_grid).read_text(encoding="utf-8"))[
            "event_times"
        ]
    ]
    plain = create_client_from_csv(
        args.center_id,
        data_path,
        columns=experiment["columns"],
        treatment_coding=experiment["treatment_coding"],
        covariates=experiment["cox"]["covariates"],
        balance_config=experiment["balance"],
    )
    encrypted_client = CKKSFederatedCoxClient(
        plain,
        public_context_bytes=Path(args.public_context).read_bytes(),
        parameters=parameters,
    )
    beta = json.loads(args.beta_json)
    layout_metadata: dict[str, Any] | None = None
    if args.kind == "cox_statistics":
        layout = CoxStatisticsLayout(
            event_time_count=len(event_times),
            covariate_count=len(experiment["cox"]["covariates"]),
            integer_rounding_tolerance=parameters.integer_rounding_tolerance,
        )
        encrypted = encrypted_client.compute_encrypted_statistics(
            beta,
            event_times,
            layout,
            label=args.round_id,
        )
    elif args.kind == "robust_meat":
        if not args.broadcast_json or not args.information_json:
            raise ValueError("Robust round requires broadcast and information.")
        broadcast = TieAwareRobustVarianceBroadcast(
            **json.loads(Path(args.broadcast_json).read_text(encoding="utf-8"))
        )
        encrypted = encrypted_client.compute_encrypted_tie_aware_robust_meat(
            beta,
            broadcast,
            label=args.round_id,
        )
    elif args.kind == "balance_statistics":
        multicategory_levels = {
            str(name): tuple(str(level) for level in levels)
            for name, levels in experiment["balance_multicategory_levels"].items()
        }
        layout = BalanceStatisticsLayout(
            continuous_names=tuple(experiment["balance"]["continuous"]),
            binary_names=tuple(experiment["balance"]["binary"]),
            multicategory_levels=multicategory_levels,
        )
        encrypted = encrypted_client.compute_encrypted_balance_statistics(
            layout, label=args.round_id
        )
        layout_metadata = {
            "continuous_names": list(layout.continuous_names),
            "binary_names": list(layout.binary_names),
            "multicategory_levels": {
                name: list(levels)
                for name, levels in layout.multicategory_levels.items()
            },
        }
    else:
        layout = WeightedSurvivalStatisticsLayout(
            event_time_count=len(event_times),
            integer_rounding_tolerance=parameters.integer_rounding_tolerance,
        )
        encrypted = encrypted_client.compute_encrypted_weighted_survival_statistics(
            event_times, layout, label=args.round_id
        )
        layout_metadata = {"event_time_count": len(event_times)}

    payload: dict[str, Any] = {
        "beta": beta,
        "covariates": list(experiment["cox"]["covariates"]),
        "information": (
            json.loads(args.information_json)
            if args.information_json is not None
            else None
        ),
        "layout_metadata": layout_metadata,
        "encrypted_message": encrypted_message_to_dict(encrypted),
    }
    secret = os.environ[f"FEDCOX_HMAC_{args.center_id}"]
    envelope = new_envelope(
        sender_id=args.center_id,
        round_id=args.round_id,
        message_kind=args.kind,
        payload=payload,
        secret=secret,
    )
    response, request_bytes, response_bytes = rpc_call(
        args.aggregator_host,
        args.aggregator_port,
        envelope,
        timeout_seconds=args.rpc_timeout,
    )
    local_summary = plain.summary()
    accepted = response.get("status") in {"ACCEPTED", "AGGREGATED"}
    log = {
        "status": "PASS" if accepted else "EXPECTED_OR_UNEXPECTED_REJECTION",
        "center_id": args.center_id,
        "pid": os.getpid(),
        "round_id": args.round_id,
        "message_kind": args.kind,
        "allowed_root": str(allowed_root.resolve()),
        "data_file_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "local_n": local_summary["n"],
        "local_events": local_summary["events"],
        "vector_length": encrypted.vector_length,
        "ciphertext_chunks": len(encrypted.ciphertext_chunks),
        "ciphertext_bytes": encrypted.serialized_bytes,
        "encryption_seconds": encrypted.encryption_seconds,
        "request_bytes": request_bytes,
        "response_bytes": response_bytes,
        "wall_seconds": time.perf_counter() - started,
        "aggregator_response_status": response.get("status", "ERROR"),
        "aggregator_response_error_type": response.get("error_type"),
    }
    Path(args.log).write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(log, ensure_ascii=False))
    if not accepted:
        raise RuntimeError(f"Aggregator rejected client message: {response}")


if __name__ == "__main__":
    main()
