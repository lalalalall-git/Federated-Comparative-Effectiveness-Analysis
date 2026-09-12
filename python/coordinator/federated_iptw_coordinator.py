"""Trusted orchestration for encrypted federated propensity-score training."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np

from client.federated_iptw import CKKSFederatedIPTWClient
from crypto.ckks import CKKSKeyAuthority, EncryptedVectorMessage
from server.ckks_server import CKKSCoxAggregationServer


@dataclass
class PropensityTelemetry:
    encryption_seconds: float = 0.0
    aggregation_seconds: float = 0.0
    decryption_seconds: float = 0.0
    uplink_bytes: int = 0
    downlink_bytes: int = 0
    encrypted_rounds: int = 0
    fit_rounds: int = 0
    secure_rank_rounds: int = 0

    def record_client_messages(
        self, messages: Sequence[EncryptedVectorMessage]
    ) -> None:
        self.encryption_seconds += sum(
            message.encryption_seconds for message in messages
        )
        self.uplink_bytes += sum(message.serialized_bytes for message in messages)

    def record_aggregate(
        self, message: EncryptedVectorMessage, seconds: float
    ) -> None:
        self.aggregation_seconds += seconds
        self.downlink_bytes += message.serialized_bytes
        self.encrypted_rounds += 1


def _secure_sum(
    messages: Sequence[EncryptedVectorMessage],
    *,
    server: CKKSCoxAggregationServer,
    authority: CKKSKeyAuthority,
    telemetry: PropensityTelemetry,
) -> np.ndarray:
    telemetry.record_client_messages(messages)
    aggregate, seconds = server.aggregate(messages)
    telemetry.record_aggregate(aggregate, seconds)
    started = time.perf_counter()
    values = authority.decrypt_message(aggregate)
    telemetry.decryption_seconds += time.perf_counter() - started
    return values


def fit_encrypted_federated_propensity(
    clients: Sequence[CKKSFederatedIPTWClient],
    *,
    server: CKKSCoxAggregationServer,
    authority: CKKSKeyAuthority,
    max_iterations: int,
    tolerance: float,
) -> tuple[dict[str, Any], PropensityTelemetry]:
    if not clients:
        raise ValueError("At least one propensity client is required.")
    p = clients[0].parameter_count
    if any(client.parameter_count != p for client in clients):
        raise ValueError("Propensity design dimensions do not match.")
    parameter_names = list(clients[0].parameter_names)
    if any(list(client.parameter_names) != parameter_names for client in clients):
        raise ValueError("Propensity parameter names or order do not match.")
    theta = np.zeros(p)
    history: list[dict[str, Any]] = []
    converged = False
    telemetry = PropensityTelemetry()
    total_n = 0
    total_treated = 0

    for iteration in range(1, max_iterations + 1):
        messages = [
            client.compute_encrypted_fit_statistics(
                theta, label=f"propensity_iteration_{iteration}"
            )
            for client in clients
        ]
        values = _secure_sum(
            messages, server=server, authority=authority, telemetry=telemetry
        )
        telemetry.fit_rounds += 1
        expected_length = 3 + p + p * p
        if len(values) != expected_length:
            raise ValueError("Decrypted propensity vector length mismatch.")
        header_raw = values[:2]
        header = np.rint(header_raw).astype(int)
        if np.max(np.abs(header_raw - header)) > authority.parameters.integer_rounding_tolerance:
            raise ValueError("Encrypted propensity count rounding error is too large.")
        total_n, total_treated = map(int, header)
        log_likelihood = float(values[2])
        gradient = values[3 : 3 + p]
        information = values[3 + p :].reshape((p, p))
        information = (information + information.T) / 2.0
        delta = np.linalg.solve(information, gradient)
        theta_new = theta + delta
        history.append(
            {
                "iteration": iteration,
                "log_likelihood": log_likelihood,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "delta_norm": float(np.linalg.norm(delta)),
                "max_abs_delta": float(np.max(np.abs(delta))),
            }
        )
        theta = theta_new
        if np.max(np.abs(delta)) <= tolerance:
            converged = True
            break

    if not converged:
        raise RuntimeError("Encrypted federated propensity model did not converge.")
    prevalence = total_treated / total_n
    for client in clients:
        client.initialize_raw_weights(
            theta, global_treated_prevalence=prevalence
        )
    return (
        {
            "converged": converged,
            "iterations": len(history),
            "parameter_names": parameter_names,
            "parameters": theta.tolist(),
            "n_total": total_n,
            "n_treated": total_treated,
            "treated_prevalence": prevalence,
            "history": history,
        },
        telemetry,
    )


def _secure_order_statistics(
    clients: Sequence[CKKSFederatedIPTWClient],
    *,
    order_indices: Sequence[int],
    sample_size: int,
    search_min: float,
    search_max: float,
    search_iterations: int,
    server: CKKSCoxAggregationServer,
    authority: CKKSKeyAuthority,
    telemetry: PropensityTelemetry,
) -> np.ndarray:
    orders = np.asarray(order_indices, dtype=int)
    if np.any((orders < 0) | (orders >= sample_size)):
        raise ValueError("Secure order-statistic index is outside the sample.")
    if not float(search_min) < float(search_max):
        raise ValueError("Secure order-statistic search bounds must be increasing.")
    bracket_messages = [
        client.compute_encrypted_cdf_counts(
            [search_min, search_max],
            search_min=search_min,
            search_max=search_max,
            label="secure_rank_bracket_check",
        )
        for client in clients
    ]
    bracket_raw = _secure_sum(
        bracket_messages, server=server, authority=authority, telemetry=telemetry
    )
    telemetry.secure_rank_rounds += 1
    bracket_counts = np.rint(bracket_raw).astype(int)
    if (
        np.max(np.abs(bracket_raw - bracket_counts))
        > authority.parameters.integer_rounding_tolerance
    ):
        raise ValueError("Encrypted endpoint CDF count rounding error is too large.")
    lower_count, upper_count = (int(value) for value in bracket_counts)
    if np.any(orders < lower_count) or np.any(orders >= upper_count):
        raise ValueError(
            "Target secure order statistic is not bracketed by the public search "
            f"interval [{search_min}, {search_max}]: lower cumulative count="
            f"{lower_count}, upper cumulative count={upper_count}, "
            f"target orders={orders.tolist()}."
        )
    lower = np.full(len(orders), float(search_min))
    upper = np.full(len(orders), float(search_max))
    for iteration in range(1, search_iterations + 1):
        candidates = (lower + upper) / 2.0
        messages = [
            client.compute_encrypted_cdf_counts(
                candidates,
                search_min=search_min,
                search_max=search_max,
                label=f"secure_rank_iteration_{iteration}",
            )
            for client in clients
        ]
        counts_raw = _secure_sum(
            messages, server=server, authority=authority, telemetry=telemetry
        )
        telemetry.secure_rank_rounds += 1
        counts = np.rint(counts_raw).astype(int)
        if (
            np.max(np.abs(counts_raw - counts))
            > authority.parameters.integer_rounding_tolerance
        ):
            raise ValueError("Encrypted CDF count rounding error is too large.")
        move_lower = counts <= orders
        lower = np.where(move_lower, candidates, lower)
        upper = np.where(move_lower, upper, candidates)
    return upper


def secure_linear_quantiles(
    clients: Sequence[CKKSFederatedIPTWClient],
    *,
    quantiles: Sequence[float],
    sample_size: int,
    search_min: float,
    search_max: float,
    search_iterations: int,
    server: CKKSCoxAggregationServer,
    authority: CKKSKeyAuthority,
    telemetry: PropensityTelemetry,
) -> dict[float, float]:
    quantile_array = np.asarray(quantiles, dtype=float)
    if np.any((quantile_array < 0.0) | (quantile_array > 1.0)):
        raise ValueError("Quantiles must lie in [0, 1].")
    positions = (sample_size - 1) * quantile_array
    lower_orders = np.floor(positions).astype(int)
    upper_orders = np.ceil(positions).astype(int)
    all_orders = np.concatenate([lower_orders, upper_orders])
    order_values = _secure_order_statistics(
        clients,
        order_indices=all_orders,
        sample_size=sample_size,
        search_min=search_min,
        search_max=search_max,
        search_iterations=search_iterations,
        server=server,
        authority=authority,
        telemetry=telemetry,
    )
    lower_values = order_values[: len(quantile_array)]
    upper_values = order_values[len(quantile_array) :]
    fractions = positions - lower_orders
    values = lower_values + fractions * (upper_values - lower_values)
    return {
        float(quantile): float(value)
        for quantile, value in zip(quantile_array, values, strict=True)
    }
