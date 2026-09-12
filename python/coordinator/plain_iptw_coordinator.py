"""Plain aggregate-only orchestration for federated propensity scores.

This module is the high-throughput counterpart of the encrypted coordinator.
It is used for Monte Carlo data-integrity sensitivity analyses. Clients return
only additive propensity sufficient statistics and aggregate CDF counts; the
coordinator never receives patient rows, individual propensity scores, or
individual IPTW values.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from client.federated_iptw import CKKSFederatedIPTWClient


def fit_plain_federated_propensity(
    clients: Sequence[CKKSFederatedIPTWClient],
    *,
    max_iterations: int,
    tolerance: float,
) -> dict[str, Any]:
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
    total_n = 0
    total_treated = 0

    for iteration in range(1, max_iterations + 1):
        values = np.sum(
            [client.compute_fit_statistics(theta) for client in clients],
            axis=0,
        )
        expected_length = 3 + p + p * p
        if len(values) != expected_length:
            raise ValueError("Propensity vector length mismatch.")
        total_n = int(round(float(values[0])))
        total_treated = int(round(float(values[1])))
        log_likelihood = float(values[2])
        gradient = values[3 : 3 + p]
        information = values[3 + p :].reshape((p, p))
        information = (information + information.T) / 2.0
        delta = np.linalg.solve(information, gradient)
        theta = theta + delta
        history.append(
            {
                "iteration": iteration,
                "log_likelihood": log_likelihood,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "delta_norm": float(np.linalg.norm(delta)),
                "max_abs_delta": float(np.max(np.abs(delta))),
            }
        )
        if np.max(np.abs(delta)) <= tolerance:
            converged = True
            break

    if not converged:
        raise RuntimeError("Plain federated propensity model did not converge.")
    if not 0 < total_treated < total_n:
        raise ValueError("Federated treatment prevalence is degenerate.")
    prevalence = total_treated / total_n
    for client in clients:
        client.initialize_raw_weights(
            theta, global_treated_prevalence=prevalence
        )
    return {
        "converged": True,
        "iterations": len(history),
        "parameter_names": parameter_names,
        "parameters": theta.tolist(),
        "n_total": total_n,
        "n_treated": total_treated,
        "treated_prevalence": prevalence,
        "history": history,
    }


def _aggregate_order_statistics(
    clients: Sequence[CKKSFederatedIPTWClient],
    *,
    order_indices: Sequence[int],
    sample_size: int,
    search_min: float,
    search_max: float,
    search_iterations: int,
) -> np.ndarray:
    orders = np.asarray(order_indices, dtype=int)
    if np.any((orders < 0) | (orders >= sample_size)):
        raise ValueError("Order-statistic index is outside the sample.")
    if not float(search_min) < float(search_max):
        raise ValueError("Order-statistic search bounds must be increasing.")
    endpoint_counts = np.sum(
        [
            client.compute_cdf_counts(
                [search_min, search_max],
                search_min=search_min,
                search_max=search_max,
            )
            for client in clients
        ],
        axis=0,
    ).astype(int)
    lower_count, upper_count = (int(value) for value in endpoint_counts)
    if np.any(orders < lower_count) or np.any(orders >= upper_count):
        raise ValueError(
            "Target order statistic is not bracketed by the public search "
            f"interval [{search_min}, {search_max}]: lower cumulative count="
            f"{lower_count}, upper cumulative count={upper_count}, "
            f"target orders={orders.tolist()}."
        )
    lower = np.full(len(orders), float(search_min))
    upper = np.full(len(orders), float(search_max))
    for _ in range(search_iterations):
        candidates = (lower + upper) / 2.0
        counts = np.sum(
            [
                client.compute_cdf_counts(
                    candidates,
                    search_min=search_min,
                    search_max=search_max,
                )
                for client in clients
            ],
            axis=0,
        ).astype(int)
        move_lower = counts <= orders
        lower = np.where(move_lower, candidates, lower)
        upper = np.where(move_lower, upper, candidates)
    return upper


def aggregate_linear_quantiles(
    clients: Sequence[CKKSFederatedIPTWClient],
    *,
    quantiles: Sequence[float],
    sample_size: int,
    search_min: float,
    search_max: float,
    search_iterations: int,
) -> dict[float, float]:
    quantile_array = np.asarray(quantiles, dtype=float)
    if np.any((quantile_array < 0.0) | (quantile_array > 1.0)):
        raise ValueError("Quantiles must lie in [0, 1].")
    positions = (sample_size - 1) * quantile_array
    lower_orders = np.floor(positions).astype(int)
    upper_orders = np.ceil(positions).astype(int)
    order_values = _aggregate_order_statistics(
        clients,
        order_indices=np.concatenate([lower_orders, upper_orders]),
        sample_size=sample_size,
        search_min=search_min,
        search_max=search_max,
        search_iterations=search_iterations,
    )
    lower_values = order_values[: len(quantile_array)]
    upper_values = order_values[len(quantile_array) :]
    fractions = positions - lower_orders
    values = lower_values + fractions * (upper_values - lower_values)
    return {
        float(quantile): float(value)
        for quantile, value in zip(quantile_array, values, strict=True)
    }
