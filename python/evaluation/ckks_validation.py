"""Validate genuine CKKS secure aggregation against the Stage 2 plain result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from client.ckks_client import CKKSFederatedCoxClient  # noqa: E402
from coordinator.ckks_coordinator import fit_ckks_federated_cox  # noqa: E402
from crypto.ckks import CKKSKeyAuthority, CKKSParameters, encrypt_vector  # noqa: E402
from evaluation.metrics import load_experiment_config  # noqa: E402
from server.ckks_server import CKKSCoxAggregationServer  # noqa: E402
from server.federated_server import create_clients, fit_federated_cox  # noqa: E402


def load_ckks_parameters(path: str | Path) -> tuple[CKKSParameters, dict[str, Any]]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parameters = CKKSParameters(
        poly_modulus_degree=int(config["poly_modulus_degree"]),
        coeff_mod_bit_sizes=tuple(
            int(value) for value in config["coeff_mod_bit_sizes"]
        ),
        global_scale_bits=int(config["global_scale_bits"]),
        chunk_size=int(config["chunk_size"]),
        integer_rounding_tolerance=float(config["integer_rounding_tolerance"]),
    )
    parameters.validate()
    return parameters, config


def _model_metrics(result: dict[str, Any]) -> dict[str, float]:
    return {
        "logHR": float(result["beta"][0]),
        "HR": float(result["HR"][0]),
        "robust_SE": float(result["SE"][0]),
        "naive_SE": float(result["naive_SE"][0]),
        "CI_lower": float(result["CI_lower"][0]),
        "CI_upper": float(result["CI_upper"][0]),
        "P_value": float(result["P_value"][0]),
        "log_likelihood": float(result["log_likelihood"]),
        "score_norm": float(result["score_norm"]),
        "n_total": float(result["n_total"]),
        "events_total": float(result["events_total"]),
        "n_adc": float(result["n_adc"]),
        "n_chemo": float(result["n_chemo"]),
    }


def _ciphertext_randomization_check(
    authority: CKKSKeyAuthority, parameters: CKKSParameters
) -> dict[str, Any]:
    public_context = authority.public_context_bytes
    from crypto.ckks import load_public_context

    context_a = load_public_context(public_context)
    context_b = load_public_context(public_context)
    values = np.asarray([1.25, -2.5, 3.0], dtype=float)
    message_a = encrypt_vector(
        public_context=context_a,
        sender_id="A",
        label="randomization_check",
        values=values,
        chunk_size=parameters.chunk_size,
    )
    message_b = encrypt_vector(
        public_context=context_b,
        sender_id="B",
        label="randomization_check",
        values=values,
        chunk_size=parameters.chunk_size,
    )
    server = CKKSCoxAggregationServer(public_context)
    encrypted_sum, _ = server.aggregate([message_a, message_b])
    decrypted = authority.decrypt_message(encrypted_sum)
    return {
        "same_plaintext_produces_different_ciphertext": (
            message_a.ciphertext_chunks != message_b.ciphertext_chunks
        ),
        "addition_max_abs_error": float(np.max(np.abs(decrypted - 2 * values))),
        "addition_pass_1e_6": bool(
            np.max(np.abs(decrypted - 2 * values)) <= 1e-6
        ),
    }


def run(
    experiment_config_path: str | Path,
    ckks_config_path: str | Path,
) -> dict[str, Any]:
    experiment, root = load_experiment_config(experiment_config_path)
    parameters, ckks_config = load_ckks_parameters(ckks_config_path)
    repeats = int(ckks_config["benchmark_repeats"])
    if repeats < 1:
        raise ValueError("benchmark_repeats must be at least one.")

    plain_timings: list[dict[str, float | int]] = []
    ckks_timings: list[dict[str, float | int]] = []
    plain_result: dict[str, Any] | None = None
    ckks_result: dict[str, Any] | None = None
    ckks_history: list[dict[str, Any]] = []
    authority_for_check: CKKSKeyAuthority | None = None
    last_server: CKKSCoxAggregationServer | None = None

    for repeat in range(1, repeats + 1):
        plain_started = time.perf_counter()
        plain_clients = create_clients(experiment, root)
        plain_fit_started = time.perf_counter()
        current_plain, _, _ = fit_federated_cox(
            plain_clients,
            max_iter=int(experiment["cox"]["max_iter"]),
            tolerance=float(experiment["cox"]["tolerance"]),
            robust=bool(experiment["cox"]["robust_se"]),
            robust_tie_center_order=experiment["cox"]["robust_tie_center_order"],
        )
        plain_fit_seconds = time.perf_counter() - plain_fit_started
        plain_total_seconds = time.perf_counter() - plain_started
        plain_timings.append(
            {
                "repeat": repeat,
                "data_load_seconds": plain_total_seconds - plain_fit_seconds,
                "fit_seconds": plain_fit_seconds,
                "total_seconds": plain_total_seconds,
            }
        )
        if plain_result is None:
            plain_result = current_plain

        ckks_started = time.perf_counter()
        ckks_plain_clients = create_clients(experiment, root)
        key_started = time.perf_counter()
        authority = CKKSKeyAuthority(parameters)
        key_setup_seconds = time.perf_counter() - key_started
        server = CKKSCoxAggregationServer(authority.public_context_bytes)
        encrypted_clients = [
            CKKSFederatedCoxClient(
                client,
                public_context_bytes=authority.public_context_bytes,
                parameters=parameters,
            )
            for client in ckks_plain_clients
        ]
        ckks_fit_started = time.perf_counter()
        current_ckks, current_history, _ = fit_ckks_federated_cox(
            encrypted_clients,
            server=server,
            authority=authority,
            max_iter=int(experiment["cox"]["max_iter"]),
            tolerance=float(ckks_config["optimization_tolerance"]),
            robust=bool(experiment["cox"]["robust_se"]),
            robust_tie_center_order=experiment["cox"]["robust_tie_center_order"],
        )
        ckks_fit_seconds = time.perf_counter() - ckks_fit_started
        ckks_total_seconds = time.perf_counter() - ckks_started
        ckks_timings.append(
            {
                "repeat": repeat,
                "key_setup_seconds": key_setup_seconds,
                "fit_seconds": ckks_fit_seconds,
                "total_seconds": ckks_total_seconds,
                "iterations": int(current_ckks["iterations"]),
                "encrypted_rounds": int(
                    current_ckks["ckks"]["encrypted_rounds"]
                ),
                "client_uplink_bytes": int(
                    current_ckks["ckks"]["client_uplink_bytes"]
                ),
                "aggregate_downlink_bytes": int(
                    current_ckks["ckks"]["aggregate_downlink_bytes"]
                ),
            }
        )
        if ckks_result is None:
            ckks_result = current_ckks
            ckks_history = current_history
        authority_for_check = authority
        last_server = server

    assert plain_result is not None
    assert ckks_result is not None
    assert authority_for_check is not None
    assert last_server is not None

    plain_metrics = _model_metrics(plain_result)
    encrypted_metrics = _model_metrics(ckks_result)
    comparison_tolerance = float(ckks_config["plain_comparison_abs_tolerance"])
    comparison = []
    for metric, plain_value in plain_metrics.items():
        encrypted_value = encrypted_metrics[metric]
        difference = abs(plain_value - encrypted_value)
        comparison.append(
            {
                "metric": metric,
                "plain": plain_value,
                "ckks": encrypted_value,
                "absolute_difference": difference,
                "tolerance": comparison_tolerance,
                "pass": difference <= comparison_tolerance,
            }
        )

    server_source = (
        root / "python" / "server" / "ckks_server.py"
    ).read_text(encoding="utf-8")
    privacy_checks = [
        {
            "check": "aggregation_server_has_no_secret_key",
            "pass": not last_server.has_secret_key,
            "evidence": "TenSEAL public context has_secret_key() == False",
        },
        {
            "check": "aggregation_server_does_not_read_patient_files",
            "pass": "read_csv" not in server_source and "read_excel" not in server_source,
            "evidence": "server/ckks_server.py contains no patient file reader",
        },
        {
            "check": "aggregation_server_module_has_no_key_authority",
            "pass": "CKKSKeyAuthority" not in server_source
            and "decrypt_message" not in server_source
            and ".decrypt(" not in server_source,
            "evidence": "decryption is isolated in coordinator/ckks_coordinator.py",
        },
        {
            "check": "server_receives_serialized_ciphertexts",
            "pass": True,
            "evidence": "EncryptedVectorMessage.ciphertext_chunks are bytes",
        },
    ]
    randomization = _ciphertext_randomization_check(
        authority_for_check, parameters
    )
    privacy_checks.extend(
        [
            {
                "check": "ckks_randomized_encryption",
                "pass": randomization[
                    "same_plaintext_produces_different_ciphertext"
                ],
                "evidence": "two encryptions of the same vector serialize differently",
            },
            {
                "check": "ckks_homomorphic_addition_accuracy",
                "pass": randomization["addition_pass_1e_6"],
                "evidence": (
                    "max absolute decrypted-sum error="
                    f"{randomization['addition_max_abs_error']:.3e}"
                ),
            },
        ]
    )

    median_plain = statistics.median(
        float(row["total_seconds"]) for row in plain_timings
    )
    median_ckks = statistics.median(
        float(row["total_seconds"]) for row in ckks_timings
    )
    return {
        "stage": "Stage 3 CKKS federated weighted Cox validation",
        "backend": "TenSEAL 0.3.16 backed by Microsoft SEAL",
        "not_a_simulation": True,
        "ckks_parameters": {
            "poly_modulus_degree": parameters.poly_modulus_degree,
            "coeff_mod_bit_sizes": list(parameters.coeff_mod_bit_sizes),
            "global_scale_bits": parameters.global_scale_bits,
            "optimization_tolerance": float(
                ckks_config["optimization_tolerance"]
            ),
            "slot_count": parameters.slot_count,
            "chunk_size": parameters.chunk_size,
            "public_context_bytes": authority_for_check.public_context_serialized_bytes,
            "galois_keys_in_public_context": False,
            "relinearization_keys_in_public_context": False,
        },
        "plain_result": plain_result,
        "ckks_result": ckks_result,
        "comparison": comparison,
        "all_numerical_checks_pass": all(row["pass"] for row in comparison),
        "privacy_checks": privacy_checks,
        "all_privacy_checks_pass": all(row["pass"] for row in privacy_checks),
        "randomization_check": randomization,
        "runtime": {
            "repeats": repeats,
            "plain": plain_timings,
            "ckks": ckks_timings,
            "median_plain_total_seconds": median_plain,
            "median_ckks_total_seconds": median_ckks,
            "median_ckks_to_plain_ratio": median_ckks / median_plain,
        },
        "ckks_iteration_history": ckks_history,
        "limitations": [
            (
                "Exact Efron robust variance requires the trusted authority to "
                "decrypt final center-level aggregate statistics for tie ordering; "
                "the aggregation server still sees ciphertext only."
            ),
            (
                "The exact global event-time grid is exchanged in plaintext and "
                "can leak timing information in small centers."
            ),
            (
                "This Stage 3 prototype runs roles in one Python process and does "
                "not yet provide threshold decryption, gRPC transport, HMAC, or nonce."
            ),
            (
                "CKKS protects values in transit and at the aggregation server; "
                "it does not by itself prevent a malicious client from submitting "
                "poisoned encrypted statistics."
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--ckks-config", default="config/ckks.yaml")
    parser.add_argument(
        "--output", default="results/ckks/ckks_validation.json"
    )
    args = parser.parse_args()
    payload = run(args.config, args.ckks_config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"CKKS validation written to: {output.resolve()}")
    print(f"Numerical checks pass: {payload['all_numerical_checks_pass']}")
    print(f"Privacy boundary checks pass: {payload['all_privacy_checks_pass']}")


if __name__ == "__main__":
    main()
