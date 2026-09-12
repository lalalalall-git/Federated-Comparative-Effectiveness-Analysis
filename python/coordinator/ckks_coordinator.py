"""Trusted CKKS coordinator for IPTW-weighted federated Cox regression.

The separate aggregation server receives only serialized ciphertexts and owns
no secret key. This coordinator owns the trusted key authority and decrypts
secure sums. For exact
lifelines-compatible robust variance under Efron ties, that authority also
decrypts the final center aggregates to construct the tie-order broadcast; this
explicit prototype limitation is reported in the result metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np
from scipy import stats

from client.ckks_client import CKKSFederatedCoxClient, CoxStatisticsLayout
from client.cox_statistics import LocalCoxStatistics
from crypto.ckks import (
    CKKSKeyAuthority,
    EncryptedVectorMessage,
)
from server.ckks_server import CKKSCoxAggregationServer
from server.federated_server import (
    AggregatedCoxStatistics,
    aggregate_statistics,
    build_robust_broadcast,
    build_tie_aware_robust_broadcast,
    efron_score_information,
)


@dataclass
class CKKSRunTelemetry:
    client_encryption_seconds: float = 0.0
    server_aggregation_seconds: float = 0.0
    authority_decryption_seconds: float = 0.0
    client_uplink_bytes: int = 0
    aggregate_downlink_bytes: int = 0
    encrypted_rounds: int = 0

    def record_encryption(self, messages: Sequence[EncryptedVectorMessage]) -> None:
        self.client_encryption_seconds += sum(
            message.encryption_seconds for message in messages
        )
        self.client_uplink_bytes += sum(
            message.serialized_bytes for message in messages
        )

    def record_aggregate(
        self, message: EncryptedVectorMessage, seconds: float
    ) -> None:
        self.server_aggregation_seconds += seconds
        self.aggregate_downlink_bytes += message.serialized_bytes
        self.encrypted_rounds += 1


def _decrypt_timed(
    authority: CKKSKeyAuthority,
    message: EncryptedVectorMessage,
    telemetry: CKKSRunTelemetry,
) -> np.ndarray:
    started = time.perf_counter()
    values = authority.decrypt_message(message)
    telemetry.authority_decryption_seconds += time.perf_counter() - started
    return values


def _encrypted_statistics_round(
    clients: Sequence[CKKSFederatedCoxClient],
    *,
    beta: np.ndarray,
    event_times: Sequence[float],
    layout: CoxStatisticsLayout,
    label: str,
    server: CKKSCoxAggregationServer,
    authority: CKKSKeyAuthority,
    telemetry: CKKSRunTelemetry,
) -> tuple[
    AggregatedCoxStatistics,
    list[EncryptedVectorMessage],
    EncryptedVectorMessage,
]:
    client_messages = [
        client.compute_encrypted_statistics(
            beta, event_times, layout, label=label
        )
        for client in clients
    ]
    telemetry.record_encryption(client_messages)
    aggregate_message, aggregate_seconds = server.aggregate(client_messages)
    telemetry.record_aggregate(aggregate_message, aggregate_seconds)
    aggregate_vector = _decrypt_timed(authority, aggregate_message, telemetry)
    decrypted_sum = layout.unpack_local(
        aggregate_vector,
        center_id="SECURE_SUM",
        beta=beta,
        covariates=clients[0].covariates,
        event_times=event_times,
    )
    return aggregate_statistics([decrypted_sum]), client_messages, aggregate_message


def _result_from_covariance(
    *,
    beta: np.ndarray,
    covariance: np.ndarray,
    naive_covariance: np.ndarray,
    aggregated: AggregatedCoxStatistics,
    converged: bool,
    history: list[dict[str, Any]],
    log_likelihood: float,
    score: np.ndarray,
    robust: bool,
    robust_method: str,
    telemetry: CKKSRunTelemetry,
    authority: CKKSKeyAuthority,
    robust_broadcast_mode: str,
    layout: CoxStatisticsLayout,
) -> dict[str, Any]:
    information = np.linalg.inv(naive_covariance)
    meat = information @ covariance @ information if robust else None
    standard_error = np.sqrt(np.diag(covariance))
    z_value = beta / standard_error
    p_value = 2.0 * stats.norm.sf(np.abs(z_value))
    z_critical = stats.norm.ppf(0.975)
    ci_log_lower = beta - z_critical * standard_error
    ci_log_upper = beta + z_critical * standard_error
    return {
        "converged": converged,
        "iterations": len(history),
        "tie_method": "efron",
        "robust_se": robust,
        "robust_method": robust_method if robust else "model_based",
        "log_likelihood": float(log_likelihood),
        "score_norm": float(np.linalg.norm(score)),
        "beta": beta.tolist(),
        "HR": np.exp(beta).tolist(),
        "SE": standard_error.tolist(),
        "CI_lower": np.exp(ci_log_lower).tolist(),
        "CI_upper": np.exp(ci_log_upper).tolist(),
        "P_value": p_value.tolist(),
        "naive_SE": np.sqrt(np.diag(naive_covariance)).tolist(),
        "information": information.tolist(),
        "sandwich_meat": None if meat is None else meat.tolist(),
        "robust_covariance": covariance.tolist(),
        "covariates": list(aggregated.covariates),
        "n_total": aggregated.sample_size,
        "events_total": aggregated.event_count,
        "n_adc": aggregated.treatment_counts["1"],
        "n_chemo": aggregated.treatment_counts["0"],
        "ckks": {
            "backend": "TenSEAL 0.3.16 / Microsoft SEAL",
            "server_has_secret_key": False,
            "server_receives_plain_local_statistics": False,
            "public_context_bytes": authority.public_context_serialized_bytes,
            "client_encryption_seconds": telemetry.client_encryption_seconds,
            "server_aggregation_seconds": telemetry.server_aggregation_seconds,
            "authority_decryption_seconds": telemetry.authority_decryption_seconds,
            "client_uplink_bytes": telemetry.client_uplink_bytes,
            "aggregate_downlink_bytes": telemetry.aggregate_downlink_bytes,
            "encrypted_rounds": telemetry.encrypted_rounds,
            "statistics_vector_length": layout.vector_length,
            "statistics_ciphertext_chunks": int(
                np.ceil(layout.vector_length / authority.parameters.chunk_size)
            ),
            "statistics_slot_utilization": (
                layout.vector_length / authority.parameters.slot_count
            ),
            "robust_broadcast_mode": robust_broadcast_mode,
        },
    }


def fit_ckks_federated_cox(
    clients: Sequence[CKKSFederatedCoxClient],
    *,
    server: CKKSCoxAggregationServer,
    authority: CKKSKeyAuthority,
    max_iter: int,
    tolerance: float,
    robust: bool,
    robust_tie_center_order: Sequence[str],
    robust_method: str = "lifelines_compatible",
) -> tuple[dict[str, Any], list[dict[str, Any]], AggregatedCoxStatistics]:
    if not clients:
        raise ValueError("At least one CKKS client is required.")
    if server.has_secret_key:
        raise RuntimeError("CKKS aggregation server must not have the secret key.")
    event_times = sorted(
        {
            event_time
            for client in clients
            for event_time in client.event_times()
        }
    )
    if not event_times:
        raise ValueError("No events were reported by the clients.")
    p = len(clients[0].covariates)
    layout = CoxStatisticsLayout(
        event_time_count=len(event_times),
        covariate_count=p,
        integer_rounding_tolerance=authority.parameters.integer_rounding_tolerance,
    )
    beta = np.zeros(p)
    history: list[dict[str, Any]] = []
    telemetry = CKKSRunTelemetry()
    converged = False

    for iteration in range(1, max_iter + 1):
        aggregated, _, _ = _encrypted_statistics_round(
            clients,
            beta=beta,
            event_times=event_times,
            layout=layout,
            label=f"cox_iteration_{iteration}",
            server=server,
            authority=authority,
            telemetry=telemetry,
        )
        score, information, log_likelihood = efron_score_information(aggregated)
        delta = np.linalg.solve(information, score)
        beta_new = beta + delta
        row: dict[str, Any] = {
            "iteration": iteration,
            "log_likelihood": log_likelihood,
            "score_norm": float(np.linalg.norm(score)),
            "delta_norm": float(np.linalg.norm(delta)),
            "cumulative_uplink_bytes": telemetry.client_uplink_bytes,
        }
        for index, covariate in enumerate(aggregated.covariates):
            row[f"beta_{covariate}"] = float(beta_new[index])
            row[f"score_{covariate}"] = float(score[index])
            row[f"delta_{covariate}"] = float(delta[index])
        history.append(row)
        beta = beta_new
        if np.max(np.abs(delta)) <= tolerance:
            converged = True
            break

    final_aggregated, final_client_messages, _ = _encrypted_statistics_round(
        clients,
        beta=beta,
        event_times=event_times,
        layout=layout,
        label="cox_final",
        server=server,
        authority=authority,
        telemetry=telemetry,
    )
    final_score, final_information, final_log_likelihood = efron_score_information(
        final_aggregated
    )
    naive_covariance = np.linalg.inv(final_information)

    if robust and robust_method == "lifelines_compatible":
        # Exact lifelines Efron sandwich residuals depend on the center order of
        # tied deaths. The trusted authority, not the aggregation server,
        # decrypts the final center aggregates solely to build this broadcast.
        trusted_local: list[LocalCoxStatistics] = []
        for client, message in zip(clients, final_client_messages, strict=True):
            local_vector = _decrypt_timed(authority, message, telemetry)
            trusted_local.append(
                layout.unpack_local(
                    local_vector,
                    center_id=client.center_id,
                    beta=beta,
                    covariates=client.covariates,
                    event_times=event_times,
                )
            )
        broadcast = build_robust_broadcast(
            trusted_local, final_aggregated, robust_tie_center_order
        )
        robust_messages = [
            client.compute_encrypted_robust_meat(
                beta, broadcast, label="robust_meat"
            )
            for client in clients
        ]
        telemetry.record_encryption(robust_messages)
        robust_sum, robust_aggregate_seconds = server.aggregate(robust_messages)
        telemetry.record_aggregate(robust_sum, robust_aggregate_seconds)
        meat_values = _decrypt_timed(authority, robust_sum, telemetry)
        meat = meat_values.reshape((p, p))
        covariance = naive_covariance @ meat @ naive_covariance
        robust_broadcast_mode = (
            "trusted authority decrypts final center aggregates for exact "
            "lifelines-compatible Efron tie ordering"
        )
    elif robust and robust_method == "efron_tie_aware":
        tie_aware_broadcast = build_tie_aware_robust_broadcast(
            final_aggregated
        )
        robust_messages = [
            client.compute_encrypted_tie_aware_robust_meat(
                beta,
                tie_aware_broadcast,
                label="tie_aware_robust_meat",
            )
            for client in clients
        ]
        telemetry.record_encryption(robust_messages)
        robust_sum, robust_aggregate_seconds = server.aggregate(robust_messages)
        telemetry.record_aggregate(robust_sum, robust_aggregate_seconds)
        meat_values = _decrypt_timed(authority, robust_sum, telemetry)
        meat = meat_values.reshape((p, p))
        covariance = naive_covariance @ meat @ naive_covariance
        robust_broadcast_mode = (
            "symmetric Efron tie-aware broadcast uses only decrypted global "
            "sums; local robust meat remains encrypted until secure aggregation"
        )
    elif robust:
        raise ValueError(f"Unsupported robust method: {robust_method}.")
    else:
        covariance = naive_covariance
        robust_broadcast_mode = "not applicable"

    result = _result_from_covariance(
        beta=beta,
        covariance=covariance,
        naive_covariance=naive_covariance,
        aggregated=final_aggregated,
        converged=converged,
        history=history,
        log_likelihood=final_log_likelihood,
        score=final_score,
        robust=robust,
        robust_method=robust_method,
        telemetry=telemetry,
        authority=authority,
        robust_broadcast_mode=robust_broadcast_mode,
        layout=layout,
    )
    return result, history, final_aggregated
