from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from client.cox_statistics import PlainFederatedCoxClient
from client.time_protocol import (
    TIME_TICKS_PER_MONTH,
    canonicalize_months,
    months_to_ticks,
)
from evaluation.metrics import aggregate_balance_statistics, load_experiment_config
from server.federated_server import create_clients


ROOT = Path(__file__).resolve().parents[1]


def _categorical_summary(
    proportions_0: dict[str, float],
    proportions_1: dict[str, float],
) -> dict:
    return {
        "center_id": "synthetic",
        "continuous": {},
        "binary": {},
        "multicategory": {
            "category": {
                "0": {level: 100.0 * value for level, value in proportions_0.items()},
                "1": {level: 100.0 * value for level, value in proportions_1.items()},
            }
        },
    }


def _independent_gsmd(p0: np.ndarray, p1: np.ndarray) -> float:
    difference = p1 - p0
    covariance_0 = np.diag(p0) - np.outer(p0, p0)
    covariance_1 = np.diag(p1) - np.outer(p1, p1)
    pooled = (covariance_1 + covariance_0) / 2.0
    return float(np.sqrt(difference @ np.linalg.pinv(pooled) @ difference))


def test_time_protocol_uses_integer_hundredths_of_a_month() -> None:
    months = np.array([0.004, 0.7, 1.234, 1.236, 60.57])
    assert TIME_TICKS_PER_MONTH == 100
    assert months_to_ticks(months).tolist() == [0, 70, 123, 124, 6057]
    assert canonicalize_months(months).tolist() == [0.0, 0.7, 1.23, 1.24, 60.57]


def test_tick_protocol_determines_risk_sets_and_ties() -> None:
    frame = pd.DataFrame(
        {
            "patient_id": ["p1", "p2", "p3"],
            "center_id": ["C1"] * 3,
            "bi_efs_time": [1.2300000001, 1.2299999999, 1.244],
            "bi_efs_event": [1, 1, 0],
            "trt_adc": [1, 0, 0],
            "iptw": [1.0, 1.0, 1.0],
        }
    )
    client = PlainFederatedCoxClient(
        "C1",
        frame,
        columns={
            "patient_id": "patient_id",
            "center_id": "center_id",
            "time": "bi_efs_time",
            "event": "bi_efs_event",
            "treatment_numeric": "trt_adc",
            "weight": "iptw",
        },
        covariates=["trt_adc"],
        balance_config={},
    )
    assert client.event_times() == [1.23]
    statistics = client.compute_statistics([0.0], [1.23])
    assert statistics.death_counts == [2]
    assert statistics.s0 == pytest.approx([3.0])


def test_frozen_source_time_resolution_and_tick_identity() -> None:
    raw_values: list[str] = []
    event_values: list[str] = []
    for path in sorted((ROOT / "reference").glob("center_C*.csv")):
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        raw_values.extend(frame["bi_efs_time"].tolist())
        event_values.extend(
            frame.loc[frame["bi_efs_event"].eq("1"), "bi_efs_time"].tolist()
        )
    decimal_digits = Counter(
        len(value.split(".", maxsplit=1)[1]) if "." in value else 0
        for value in raw_values
    )
    assert decimal_digits == {1: 68, 2: 155}
    numeric = np.asarray(raw_values, dtype=float)
    assert np.array_equal(canonicalize_months(numeric), numeric)
    assert len(np.unique(months_to_ticks(np.asarray(event_values, dtype=float)))) == 75


def test_gsmd_is_invariant_to_category_order() -> None:
    first = _categorical_summary(
        {"a": 0.2, "b": 0.3, "c": 0.5},
        {"a": 0.4, "b": 0.35, "c": 0.25},
    )
    permuted = _categorical_summary(
        {"c": 0.5, "a": 0.2, "b": 0.3},
        {"b": 0.35, "c": 0.25, "a": 0.4},
    )
    value_1 = aggregate_balance_statistics([first]).iloc[0]["SMD_after_IPTW"]
    value_2 = aggregate_balance_statistics([permuted]).iloc[0]["SMD_after_IPTW"]
    assert value_1 == pytest.approx(value_2, abs=1e-12)


def test_gsmd_is_invariant_to_treatment_label_swap() -> None:
    first = _categorical_summary(
        {"a": 0.2, "b": 0.3, "c": 0.5},
        {"a": 0.4, "b": 0.35, "c": 0.25},
    )
    swapped = _categorical_summary(
        {"a": 0.4, "b": 0.35, "c": 0.25},
        {"a": 0.2, "b": 0.3, "c": 0.5},
    )
    value_1 = aggregate_balance_statistics([first]).iloc[0]["SMD_after_IPTW"]
    value_2 = aggregate_balance_statistics([swapped]).iloc[0]["SMD_after_IPTW"]
    assert value_1 == pytest.approx(value_2, abs=1e-12)


def test_gsmd_is_zero_for_identical_proportions() -> None:
    summary = _categorical_summary(
        {"a": 0.2, "b": 0.3, "c": 0.5},
        {"a": 0.2, "b": 0.3, "c": 0.5},
    )
    value = aggregate_balance_statistics([summary]).iloc[0]["SMD_after_IPTW"]
    assert value == pytest.approx(0.0, abs=1e-12)


def test_full_k_pseudoinverse_matches_any_k_minus_one_representation() -> None:
    p0 = np.array([0.15, 0.30, 0.20, 0.35])
    p1 = np.array([0.25, 0.20, 0.30, 0.25])
    full = _independent_gsmd(p0, p1)
    for dropped in range(len(p0)):
        keep = np.arange(len(p0)) != dropped
        difference = (p1 - p0)[keep]
        covariance_0 = (np.diag(p0) - np.outer(p0, p0))[np.ix_(keep, keep)]
        covariance_1 = (np.diag(p1) - np.outer(p1, p1))[np.ix_(keep, keep)]
        reduced = float(
            np.sqrt(
                difference
                @ np.linalg.inv((covariance_1 + covariance_0) / 2.0)
                @ difference
            )
        )
        assert full == pytest.approx(reduced, abs=1e-12)


def test_actual_multicategory_gsmd_matches_independent_implementation() -> None:
    config, root = load_experiment_config(ROOT / "config" / "experiment.yaml")
    clients = create_clients(config, root)
    observed = aggregate_balance_statistics(
        [client.balance_statistics() for client in clients]
    ).set_index("variable")["SMD_after_IPTW"]
    pooled = pd.concat(
        [
            pd.read_csv(root / relative_path, encoding="utf-8-sig")
            for relative_path in config["paths"]["center_files"].values()
        ],
        ignore_index=True,
    )
    treatment = pooled[config["columns"]["treatment_numeric"]].to_numpy(dtype=int)
    weights = pooled[config["columns"]["weight"]].to_numpy(dtype=float)
    for display_name, column in config["balance"]["multicategory"].items():
        values = pooled[column].astype(str).to_numpy()
        levels = sorted(np.unique(values))
        proportions = []
        for group in (0, 1):
            mask = treatment == group
            denominator = float(weights[mask].sum())
            proportions.append(
                np.asarray(
                    [
                        weights[mask & (values == level)].sum() / denominator
                        for level in levels
                    ],
                    dtype=float,
                )
            )
        expected = _independent_gsmd(proportions[0], proportions[1])
        assert observed.loc[display_name] == pytest.approx(expected, abs=1e-12)
