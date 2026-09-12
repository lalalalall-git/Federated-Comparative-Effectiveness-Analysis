"""CKKS secure aggregation for balance and adjusted KM/RMST summaries."""

from __future__ import annotations

import time
from typing import Any, Sequence

from client.ckks_client import (
    BalanceStatisticsLayout,
    CKKSFederatedCoxClient,
    WeightedSurvivalStatisticsLayout,
)
from client.cox_statistics import LocalWeightedSurvivalStatistics
from crypto.ckks import CKKSKeyAuthority
from server.ckks_server import CKKSCoxAggregationServer


def _telemetry(messages, aggregate, aggregation_seconds, elapsed_seconds):
    return {
        "encrypted_rounds": 1,
        "client_uplink_bytes": int(sum(m.serialized_bytes for m in messages)),
        "aggregate_downlink_bytes": int(aggregate.serialized_bytes),
        "client_encryption_seconds": float(
            sum(m.encryption_seconds for m in messages)
        ),
        "server_aggregation_seconds": float(aggregation_seconds),
        "total_seconds": float(elapsed_seconds),
    }


def secure_aggregate_balance(
    clients: Sequence[CKKSFederatedCoxClient],
    *,
    layout: BalanceStatisticsLayout,
    server: CKKSCoxAggregationServer,
    authority: CKKSKeyAuthority,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not clients:
        raise ValueError("At least one CKKS balance client is required.")
    started = time.perf_counter()
    messages = [
        client.compute_encrypted_balance_statistics(
            layout, label="weighted_balance"
        )
        for client in clients
    ]
    aggregate, aggregation_seconds = server.aggregate(messages)
    vector = authority.decrypt_message(aggregate)
    summary = layout.unpack_aggregate(vector)
    return summary, _telemetry(
        messages,
        aggregate,
        aggregation_seconds,
        time.perf_counter() - started,
    )


def secure_aggregate_weighted_survival(
    clients: Sequence[CKKSFederatedCoxClient],
    *,
    event_times: Sequence[float],
    layout: WeightedSurvivalStatisticsLayout,
    server: CKKSCoxAggregationServer,
    authority: CKKSKeyAuthority,
) -> tuple[LocalWeightedSurvivalStatistics, dict[str, Any]]:
    if not clients:
        raise ValueError("At least one CKKS survival client is required.")
    started = time.perf_counter()
    messages = [
        client.compute_encrypted_weighted_survival_statistics(
            event_times, layout, label="weighted_survival"
        )
        for client in clients
    ]
    aggregate, aggregation_seconds = server.aggregate(messages)
    vector = authority.decrypt_message(aggregate)
    summary = layout.unpack_aggregate(vector, event_times=event_times)
    return summary, _telemetry(
        messages,
        aggregate,
        aggregation_seconds,
        time.perf_counter() - started,
    )
