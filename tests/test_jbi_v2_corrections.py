from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from centralized.symmetric_reference import (
    _centralized_symmetric,
    _load_frames,
    _plain_federated_symmetric,
    run as run_symmetric_reference,
)
from evaluation.fixed_seed_bootstrap import run as run_fixed_bootstrap
from evaluation.metrics import load_experiment_config
from evaluation.round_accounting import run as run_round_accounting
from simulation.dgp import generate_multicenter_data, load_pilot_configuration
from simulation.methods import compare_m4_to_m1, fit_m1_centralized, fit_m4_plain_federated


ROOT = Path(__file__).resolve().parents[1]


def _propensity_config() -> dict:
    with (ROOT / "config" / "ckks.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["federated_propensity"]


def test_centralized_symmetric_is_primary_and_lifelines_is_secondary() -> None:
    result = run_symmetric_reference(
        ROOT / "config" / "experiment.yaml",
        ROOT / "config" / "ckks.yaml",
    )
    assert result["centralized_vs_plain_all_pass"] is True
    assert result["propensity_coefficient_max_abs_difference"] < 1e-10
    assert result["individual_weight_max_abs_difference"] < 1e-8
    assert result["lifelines_external"]["role"] == (
        "secondary external-software check only"
    )
    robust_row = next(
        row
        for row in result["lifelines_vs_symmetric"]
        if row["metric"] == "robust_SE"
    )
    assert robust_row["absolute_difference"] > 0.0


def test_symmetric_reference_is_row_and_center_order_invariant() -> None:
    experiment, root = load_experiment_config(ROOT / "config" / "experiment.yaml")
    propensity = _propensity_config()
    frames = _load_frames(experiment, root)
    central, _ = _centralized_symmetric(frames, experiment, propensity)
    shuffled = OrderedDict(
        (
            center_id,
            frame.sample(frac=1.0, random_state=867 + index).reset_index(drop=True),
        )
        for index, (center_id, frame) in enumerate(frames.items())
    )
    central_shuffled, _ = _centralized_symmetric(
        shuffled, experiment, propensity
    )
    assert central_shuffled["cox"]["logHR"] == pytest.approx(
        central["cox"]["logHR"], abs=1e-12
    )
    assert central_shuffled["cox"]["robust_SE"] == pytest.approx(
        central["cox"]["robust_SE"], abs=1e-12
    )

    federated, _ = _plain_federated_symmetric(frames, experiment, propensity)
    reversed_frames = OrderedDict(reversed(list(frames.items())))
    federated_reversed, _ = _plain_federated_symmetric(
        reversed_frames, experiment, propensity
    )
    assert federated_reversed["cox"]["logHR"] == pytest.approx(
        federated["cox"]["logHR"], abs=1e-12
    )
    assert federated_reversed["cox"]["robust_SE"] == pytest.approx(
        federated["cox"]["robust_SE"], abs=1e-12
    )


def test_synthetic_m1_and_m4_use_the_same_symmetric_convention() -> None:
    scenario = deepcopy(
        load_pilot_configuration(
            ROOT / "config" / "simulation" / "pilot_scenarios.yaml"
        )["scenarios"]["P1"]
    )
    scenario["scenario_id"] = "EQUIV_TEST"
    scenario["n"] = 600
    data, _ = generate_multicenter_data(scenario, replication_id=1, seed=992)
    m1 = fit_m1_centralized(data, scenario)
    m4 = fit_m4_plain_federated(data, scenario)
    difference = compare_m4_to_m1(m1, m4)
    assert m1["method"] == "M1_centralized_symmetric_global_PS"
    assert "external_lifelines_weighted_cox" in m1
    assert difference["robust_se_absolute_difference"] < 2e-5


def test_fixed_seed_bootstrap_does_not_replace_attempts() -> None:
    result = run_fixed_bootstrap(
        ROOT / "config" / "experiment.yaml",
        ROOT / "config" / "ckks.yaml",
        replicates=2,
        base_seed=20260720,
    )
    assert result["fixed_seed_attempts"] == 2
    assert result["fixed_seed_first"] == 20260721
    assert result["fixed_seed_last"] == 20260722
    assert result["primary_success_count"] + result["primary_failure_count"] == 2


def test_encrypted_round_accounting_excludes_timeout_probe() -> None:
    result = run_round_accounting(
        ROOT / "tests" / "fixtures" / "in_process_rounds.json",
        ROOT / "tests" / "fixtures" / "six_process_rounds.json",
    )
    assert result["in_process"]["total_encrypted_analytical_rounds"] == 56
    assert result["in_process"]["accounting_matches_telemetry"] is True
    assert result["six_process"]["total_encrypted_analytical_rounds"] == 7
    assert result["six_process"]["timeout_probe_counted_as_analytical_round"] is False
