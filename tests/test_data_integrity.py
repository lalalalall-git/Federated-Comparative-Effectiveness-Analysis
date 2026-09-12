from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from client.data_integrity import (
    DataIntegrityScenario,
    apply_data_integrity_error,
)
from client.data_quality import (
    keyed_dataset_commitment,
    local_data_quality_report,
)
from evaluation.bootstrap_integrity_audit import (
    METRIC_NAMES,
    score_against_reference,
)
from evaluation.metrics import load_experiment_config, resolve_project_path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_PATH = ROOT / "config" / "experiment.yaml"


def _center_data(center_id: str = "C1") -> tuple[dict, pd.DataFrame]:
    config, root = load_experiment_config(EXPERIMENT_PATH)
    data = pd.read_csv(
        resolve_project_path(root, config["paths"]["center_files"][center_id]),
        encoding="utf-8-sig",
    )
    return config, data


def test_false_negative_event_is_local_reproducible_and_aggregate_audited() -> None:
    config, data = _center_data()
    scenario = DataIntegrityScenario(
        center_id="C1",
        error_type="false_negative_event",
        rate=0.20,
        mechanism="adc_only",
        seed=17,
    )
    first, first_manifest = apply_data_integrity_error(
        data,
        scenario,
        columns=config["columns"],
        treatment_coding=config["treatment_coding"],
    )
    second, second_manifest = apply_data_integrity_error(
        data,
        scenario,
        columns=config["columns"],
        treatment_coding=config["treatment_coding"],
    )
    assert first.equals(second)
    assert first_manifest == second_manifest
    assert first_manifest["patient_identifiers_disclosed"] is False
    assert first_manifest["selected_n"] == first_manifest["actually_changed_n"]
    assert (
        first_manifest["event_count_before"] - first_manifest["event_count_after"]
        == first_manifest["selected_n"]
    )
    changed = first[config["columns"]["event"]].ne(data[config["columns"]["event"]])
    assert data.loc[changed, config["columns"]["treatment_numeric"]].eq(1).all()


def test_treatment_swap_updates_both_treatment_columns() -> None:
    config, data = _center_data()
    scenario = DataIntegrityScenario(
        center_id="C1",
        error_type="treatment_swap",
        rate=0.10,
        mechanism="nondifferential",
        seed=23,
    )
    perturbed, manifest = apply_data_integrity_error(
        data,
        scenario,
        columns=config["columns"],
        treatment_coding=config["treatment_coding"],
    )
    numeric_col = config["columns"]["treatment_numeric"]
    label_col = config["columns"]["treatment"]
    changed = perturbed[numeric_col].ne(data[numeric_col])
    expected_label = perturbed[numeric_col].map(
        {value: key for key, value in config["treatment_coding"].items()}
    )
    assert changed.sum() == manifest["selected_n"]
    assert np.array_equal(perturbed[label_col].to_numpy(), expected_label.to_numpy())
    assert (perturbed.loc[changed, numeric_col] == 1 - data.loc[changed, numeric_col]).all()


def test_time_shift_preserves_positive_observed_times() -> None:
    config, data = _center_data()
    scenario = DataIntegrityScenario(
        center_id="C1",
        error_type="time_earlier",
        rate=1.0,
        time_shift_months=1000.0,
    )
    perturbed, manifest = apply_data_integrity_error(
        data,
        scenario,
        columns=config["columns"],
        treatment_coding=config["treatment_coding"],
    )
    assert manifest["actually_changed_n"] == len(data)
    assert (perturbed[config["columns"]["time"]] > 0).all()


def test_protocol_time_scaling_uses_exact_multipliers() -> None:
    config, data = _center_data()
    time_col = config["columns"]["time"]
    for error_type, multiplier in (
        ("time_scale_0_7", 0.7),
        ("time_scale_1_3", 1.3),
    ):
        scenario = DataIntegrityScenario(
            center_id="C1",
            error_type=error_type,
            rate=0.10,
            mechanism="nondifferential",
            seed=31,
        )
        perturbed, manifest = apply_data_integrity_error(
            data,
            scenario,
            columns=config["columns"],
            treatment_coding=config["treatment_coding"],
        )
        changed = ~np.isclose(
            perturbed[time_col].to_numpy(dtype=float),
            data[time_col].to_numpy(dtype=float),
            atol=0.0,
            rtol=0.0,
        )
        assert changed.sum() == manifest["selected_n"]
        assert np.allclose(
            perturbed.loc[changed, time_col],
            data.loc[changed, time_col] * multiplier,
            atol=1e-12,
            rtol=0,
        )


def test_center_quality_features_return_aggregates_without_identifiers() -> None:
    config, center_one = _center_data("C1")
    _, center_two = _center_data("C2")
    import pytest
    legacy = pytest.importorskip("evaluation.anomaly_mitigation", reason="Historical non-publication module not archived")
    features = legacy.center_quality_features(
        {"C1": center_one, "C2": center_two}, config["columns"]
    )
    assert features["C1"]["n"] == 70
    assert features["C2"]["n"] == 74
    assert features["C1"]["event_n"] == 23
    assert features["C1"]["patient_identifiers_disclosed"] is False
    assert "patient_id" not in features["C1"]


def test_empirical_fragility_profile_reports_grid_limited_tipping_rate() -> None:
    rows = []
    for rate, flips, changed in (
        (0.05, (False, False), 1),
        (0.10, (True, False), 2),
        (0.20, (True, True), 4),
    ):
        for flip in flips:
            rows.append(
                {
                    "center_id": "C1",
                    "error_type": "false_positive_event",
                    "mechanism": "nondifferential",
                    "rate": rate,
                    "primary_conclusion_flipped": flip,
                    "age_adjusted_conclusion_flipped": flip,
                    "manifest_actually_changed_n": changed,
                }
            )
    import pytest
    legacy = pytest.importorskip("evaluation.summarize_data_integrity", reason="Historical non-publication module not archived")
    summary = legacy._fragility_summary(pd.DataFrame(rows), global_n=223).iloc[0]
    assert summary["minimum_tested_rate_with_any_primary_flip"] == 0.10
    assert (
        summary["minimum_tested_rate_with_primary_flip_rate_at_least_0_50"]
        == 0.10
    )
    assert summary["minimum_modified_n_with_observed_primary_flip"] == 2
    assert np.isclose(
        summary["minimum_global_fraction_with_observed_primary_flip"], 2 / 223
    )


def test_local_quality_commitment_detects_change_but_not_row_order() -> None:
    config, data = _center_data("C1")
    analysis_columns = [
        config["columns"]["patient_id"],
        config["columns"]["treatment"],
        config["columns"]["treatment_numeric"],
        config["columns"]["time"],
        config["columns"]["event"],
        "age",
    ]
    key = b"unit-test-only-secret"
    baseline = keyed_dataset_commitment(
        data,
        center_id="C1",
        analysis_columns=analysis_columns,
        secret_key=key,
        analysis_version="stage2-final",
    )
    shuffled = keyed_dataset_commitment(
        data.sample(frac=1.0, random_state=7),
        center_id="C1",
        analysis_columns=analysis_columns,
        secret_key=key,
        analysis_version="stage2-final",
    )
    changed = data.copy()
    changed.loc[changed.index[0], config["columns"]["event"]] = (
        1 - changed.loc[changed.index[0], config["columns"]["event"]]
    )
    changed_commitment = keyed_dataset_commitment(
        changed,
        center_id="C1",
        analysis_columns=analysis_columns,
        secret_key=key,
        analysis_version="stage2-final",
    )
    report = local_data_quality_report(
        data,
        center_id="C1",
        columns=config["columns"],
        treatment_coding=config["treatment_coding"],
        required_analysis_columns=analysis_columns,
        commitment_secret_key=key,
        analysis_version="stage2-final",
    )
    assert baseline == shuffled
    assert baseline != changed_commitment
    assert report["hard_quality_gate_pass"] is True
    assert report["patient_identifiers_disclosed"] is False
    assert report["dataset_commitment_algorithm"] == "HMAC-SHA256"


def test_center_specific_audit_trigger_uses_multiple_dimensions() -> None:
    rng = np.random.default_rng(11)
    reference = pd.DataFrame(
        {
            metric: rng.normal(0.0, 1.0, size=500)
            for metric in METRIC_NAMES
        }
    )
    observation = {
        metric: float(reference[metric].median()) for metric in METRIC_NAMES
    }
    quiet = score_against_reference(observation, reference)
    assert quiet["audit_trigger"] is False
    observation["LOCO_delta_logHR"] = 10.0
    observation["event_rate"] = 10.0
    triggered = score_against_reference(observation, reference)
    assert triggered["audit_trigger"] is True
    assert triggered["moderate_dimension_trigger_count"] >= 2
