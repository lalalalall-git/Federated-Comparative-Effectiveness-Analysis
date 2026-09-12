"""Benchmark additive CKKS sufficient-statistic transport and document scope."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from client.ckks_client import CoxStatisticsLayout  # noqa: E402
from crypto.ckks import (  # noqa: E402
    CKKSKeyAuthority,
    encrypt_vector,
    load_public_context,
)
from evaluation.ckks_validation import load_ckks_parameters  # noqa: E402
from server.ckks_server import CKKSCoxAggregationServer  # noqa: E402


def _median(rows: list[dict[str, Any]], key: str) -> float:
    return float(statistics.median(float(row[key]) for row in rows))


def run(
    ckks_path: str | Path = "config/ckks.yaml",
    performance_path: str | Path = "config/performance.yaml",
) -> dict[str, Any]:
    parameters, ckks_config = load_ckks_parameters(ckks_path)
    performance_config = yaml.safe_load(
        Path(performance_path).read_text(encoding="utf-8")
    )
    repeats = int(performance_config["repeats"])
    if repeats <= 0:
        raise ValueError("Performance repeats must be positive.")

    key_started = time.perf_counter()
    authority = CKKSKeyAuthority(parameters)
    key_setup_seconds = time.perf_counter() - key_started
    server = CKKSCoxAggregationServer(authority.public_context_bytes)
    if server.has_secret_key:
        raise AssertionError("Aggregation server unexpectedly has a secret key.")

    raw_rows: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(performance_config["scenarios"]):
        clients = int(scenario["clients"])
        event_times = int(scenario["event_times"])
        covariates = int(scenario["covariates"])
        layout = CoxStatisticsLayout(
            event_time_count=event_times,
            covariate_count=covariates,
            integer_rounding_tolerance=parameters.integer_rounding_tolerance,
        )
        for repeat in range(1, repeats + 1):
            rng = np.random.default_rng(
                20260719 + scenario_index * 10_000 + repeat
            )
            plaintext_vectors = [
                rng.normal(
                    loc=1.0 + client_index / 10.0,
                    scale=0.25,
                    size=layout.vector_length,
                )
                for client_index in range(clients)
            ]
            encryption_started = time.perf_counter()
            messages = []
            for client_index, vector in enumerate(plaintext_vectors):
                public_context = load_public_context(
                    authority.public_context_bytes
                )
                messages.append(
                    encrypt_vector(
                        public_context=public_context,
                        sender_id=f"C{client_index + 1}",
                        label=f"performance_{scenario['name']}",
                        values=vector,
                        chunk_size=parameters.chunk_size,
                    )
                )
            wall_encryption_seconds = time.perf_counter() - encryption_started
            encrypted_sum, aggregation_seconds = server.aggregate(messages)
            decryption_started = time.perf_counter()
            decrypted_sum = authority.decrypt_message(encrypted_sum)
            decryption_seconds = time.perf_counter() - decryption_started
            expected_sum = np.sum(plaintext_vectors, axis=0)
            absolute_error = np.abs(decrypted_sum - expected_sum)
            denominator = np.maximum(np.abs(expected_sum), 1e-12)
            raw_rows.append(
                {
                    "scenario": str(scenario["name"]),
                    "repeat": repeat,
                    "clients": clients,
                    "event_times": event_times,
                    "covariates": covariates,
                    "vector_length": layout.vector_length,
                    "ciphertext_chunks_per_message": len(
                        messages[0].ciphertext_chunks
                    ),
                    "slot_utilization_last_chunk": (
                        messages[0].chunk_lengths[-1] / parameters.slot_count
                    ),
                    "wall_encryption_seconds": wall_encryption_seconds,
                    "sum_client_encryption_seconds": float(
                        sum(message.encryption_seconds for message in messages)
                    ),
                    "aggregation_seconds": aggregation_seconds,
                    "decryption_seconds": decryption_seconds,
                    "total_operation_seconds": (
                        wall_encryption_seconds
                        + aggregation_seconds
                        + decryption_seconds
                    ),
                    "uplink_bytes": int(
                        sum(message.serialized_bytes for message in messages)
                    ),
                    "aggregate_downlink_bytes": int(
                        encrypted_sum.serialized_bytes
                    ),
                    "maximum_absolute_error": float(absolute_error.max()),
                    "mean_absolute_error": float(absolute_error.mean()),
                    "maximum_relative_error": float(
                        (absolute_error / denominator).max()
                    ),
                    "numerical_check_pass": bool(
                        absolute_error.max()
                        <= float(ckks_config["plain_comparison_abs_tolerance"])
                    ),
                }
            )

    summaries: list[dict[str, Any]] = []
    for scenario in performance_config["scenarios"]:
        rows = [
            row
            for row in raw_rows
            if row["scenario"] == str(scenario["name"])
        ]
        summaries.append(
            {
                "scenario": str(scenario["name"]),
                "clients": int(scenario["clients"]),
                "event_times": int(scenario["event_times"]),
                "covariates": int(scenario["covariates"]),
                "vector_length": int(rows[0]["vector_length"]),
                "ciphertext_chunks_per_message": int(
                    rows[0]["ciphertext_chunks_per_message"]
                ),
                "median_wall_encryption_seconds": _median(
                    rows, "wall_encryption_seconds"
                ),
                "median_aggregation_seconds": _median(
                    rows, "aggregation_seconds"
                ),
                "median_decryption_seconds": _median(
                    rows, "decryption_seconds"
                ),
                "median_total_operation_seconds": _median(
                    rows, "total_operation_seconds"
                ),
                "median_uplink_bytes": int(
                    statistics.median(row["uplink_bytes"] for row in rows)
                ),
                "median_aggregate_downlink_bytes": int(
                    statistics.median(
                        row["aggregate_downlink_bytes"] for row in rows
                    )
                ),
                "maximum_absolute_error_across_repeats": float(
                    max(row["maximum_absolute_error"] for row in rows)
                ),
                "all_numerical_checks_pass": all(
                    row["numerical_check_pass"] for row in rows
                ),
            }
        )

    return {
        "analysis": "CKKS additive sufficient-statistic scalability benchmark",
        "backend": "TenSEAL / Microsoft SEAL",
        "ckks_parameters": {
            "poly_modulus_degree": parameters.poly_modulus_degree,
            "coefficient_modulus_bits": list(parameters.coeff_mod_bit_sizes),
            "global_scale_bits": parameters.global_scale_bits,
            "slot_count": parameters.slot_count,
            "chunk_size": parameters.chunk_size,
            "public_context_bytes": authority.public_context_serialized_bytes,
        },
        "key_setup_seconds": key_setup_seconds,
        "repeats": repeats,
        "scenario_summaries": summaries,
        "raw_repeats": raw_rows,
        "all_numerical_checks_pass": all(
            row["numerical_check_pass"] for row in raw_rows
        ),
        "server_has_secret_key": server.has_secret_key,
        "security_scope": {
            "protected": [
                "Individual-center additive sufficient-statistic values in transit",
                "Individual-center additive sufficient-statistic values at the aggregation server",
            ],
            "visible_metadata": [
                "Participation and center routing identifiers",
                "Vector lengths, ciphertext counts, and round timing",
                "Exact global event-time grid in the current Cox protocol",
                "Decrypted global sums and final global estimates at the trusted coordinator",
            ],
            "not_protected": [
                "Correctness or truthfulness of client-local input data",
                "A compromised trusted coordinator holding the single secret key",
                "Traffic-analysis leakage",
                "Availability and denial-of-service",
                "Collusion involving the trusted coordinator",
            ],
        },
        "threat_model": (
            "Honest-but-curious public aggregation server; non-colluding trusted "
            "single-key coordinator; clients follow the cryptographic protocol. "
            "Data-integrity errors are evaluated statistically, not prevented cryptographically."
        ),
        "interpretation": performance_config.get("interpretation", []),
        "limitations": [
            "Single-process workstation benchmark; no real network latency.",
            "Client encryptions are executed serially although independent clients could run concurrently.",
            "Synthetic vectors benchmark transport scaling, not clinical estimator scaling or validity.",
            "No threshold decryption, remote attestation, secure hardware, or malicious-client proof.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckks", default="config/ckks.yaml")
    parser.add_argument("--performance", default="config/performance.yaml")
    parser.add_argument(
        "--output", default="results/performance/performance_security.json"
    )
    args = parser.parse_args()
    payload = run(args.ckks, args.performance)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Performance/security results written to: {output.resolve()}")
    print(f"All numerical checks pass: {payload['all_numerical_checks_pass']}")


if __name__ == "__main__":
    main()
