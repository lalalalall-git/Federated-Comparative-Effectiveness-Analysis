from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from simulation.dgp import generate_multicenter_data, load_pilot_configuration
from simulation.methods import compare_m4_to_m1, fit_m1_centralized, fit_m4_plain_federated


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "simulation" / "pilot_scenarios.yaml"


def test_generic_plain_federated_matches_centralized() -> None:
    scenario = deepcopy(
        load_pilot_configuration(CONFIG)["scenarios"]["P1"]
    )
    scenario["scenario_id"] = "EQUIV_TEST"
    scenario["n"] = 600
    data, _ = generate_multicenter_data(
        scenario, replication_id=1, seed=991
    )
    centralized = fit_m1_centralized(data, scenario)
    federated = fit_m4_plain_federated(data, scenario)
    differences = compare_m4_to_m1(centralized, federated)
    assert differences["ps_coefficient_max_abs_difference"] < 1e-7
    assert differences["individual_weight_max_abs_difference"] < 1e-6
    assert differences["loghr_absolute_difference"] < 1e-6
    assert differences["hr_absolute_difference"] < 1e-6
    assert differences["robust_se_absolute_difference"] < 2e-5
    assert differences["max_smd_absolute_difference"] < 1e-6
    assert differences["rmst_difference_absolute_difference"] < 1e-6
