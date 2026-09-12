from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulation.dgp import (
    LATENT_CORRELATION,
    build_analysis_design,
    build_scenario_state,
    deterministic_replication_seed,
    generate_multicenter_data,
    generate_potential_event_times,
    load_pilot_configuration,
    load_simulation_configuration,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "simulation" / "pilot_scenarios.yaml"
FORMAL_CONFIG = ROOT / "config" / "simulation" / "formal_scenarios.yaml"


def test_pilot_dgp_schema_calibration_and_reproducibility() -> None:
    scenarios = load_pilot_configuration(CONFIG)["scenarios"]
    scenario = scenarios["P1"]
    first, diagnostics = generate_multicenter_data(
        scenario, replication_id=1, seed=12345
    )
    second, second_diagnostics = generate_multicenter_data(
        scenario, replication_id=1, seed=12345
    )
    pd.testing.assert_frame_equal(first, second)
    assert diagnostics == second_diagnostics
    required = {
        "patient_id",
        "center_id",
        "treatment",
        "event_time_true",
        "censoring_time",
        "observed_time",
        "event",
        "true_propensity_score",
        "scenario_id",
        "replication_id",
        *{f"X{index}" for index in range(1, 9)},
    }
    assert required.issubset(first.columns)
    assert len(first) == scenario["n"]
    assert first["patient_id"].is_unique
    assert set(first["event"].unique()).issubset({0, 1})
    assert set(first["treatment"].unique()).issubset({0, 1})
    assert np.all(first["observed_time"] <= first["event_time_true"] + 1e-12)
    assert np.all(first["observed_time"] <= scenario["administrative_cutoff"])
    assert (
        abs(
            diagnostics["treatment_prevalence"]
            - scenario["target_treatment_prevalence"]
        )
        <= 0.05
    )
    assert (
        abs(diagnostics["censoring_rate"] - scenario["censoring_rate"])
        <= 0.02
    )
    assert build_analysis_design(first).shape == (scenario["n"], 10)


def test_unbalanced_centers_respect_minimum_size() -> None:
    scenario = load_pilot_configuration(CONFIG)["scenarios"]["P2"]
    data, diagnostics = generate_multicenter_data(
        scenario, replication_id=1, seed=54321
    )
    minimum_map = scenario["minimum_center_size"]
    minimum = minimum_map.get(
        scenario["centers"], minimum_map.get(str(scenario["centers"]))
    )
    assert data["center_id"].nunique() == scenario["centers"]
    assert min(diagnostics["center_sizes"].values()) >= minimum
    assert len(set(diagnostics["center_sizes"].values())) > 1


def test_weibull_parameterization_has_expected_treatment_direction() -> None:
    scenario = load_pilot_configuration(CONFIG)["scenarios"]["P1"]
    state = build_scenario_state(scenario)
    design = np.tile(np.array([[1.0] + [0.0] * 9]), (100, 1))
    center_index = np.zeros(100, dtype=int)
    uniforms = np.linspace(0.01, 0.99, 100)
    t0 = generate_potential_event_times(
        design,
        center_index,
        state,
        treatment=np.zeros(100),
        event_uniform=uniforms,
        weibull_shape=scenario["weibull_shape"],
        weibull_scale=scenario["weibull_scale"],
    )
    t1 = generate_potential_event_times(
        design,
        center_index,
        state,
        treatment=np.ones(100),
        event_uniform=uniforms,
        weibull_shape=scenario["weibull_shape"],
        weibull_scale=scenario["weibull_scale"],
    )
    expected_ratio = scenario["conditional_hr"] ** (
        -1.0 / scenario["weibull_shape"]
    )
    assert np.all(t1 > t0)
    assert np.allclose(t1 / t0, expected_ratio)
    assert np.linalg.eigvalsh(LATENT_CORRELATION).min() > 0


def test_formal_seed_is_stable_and_scenario_specific() -> None:
    assert deterministic_replication_seed(2026, "S1", 1) == 1_002_027
    assert deterministic_replication_seed(2026, "S2", 1) == 2_002_027
    assert deterministic_replication_seed(2026, "S1", 20) == 1_002_046
    with pytest.raises(ValueError):
        deterministic_replication_seed(2026, "scenario-one", 1)


def test_formal_configuration_has_four_frozen_scenarios() -> None:
    loaded = load_simulation_configuration(FORMAL_CONFIG)
    assert list(loaded["scenarios"]) == ["S1", "S2", "S3", "S4"]
    assert all(
        scenario["prescreen_replications"] == 20
        for scenario in loaded["scenarios"].values()
    )
    assert loaded["scenarios"]["S4"]["conditional_hr"] == 1.0
