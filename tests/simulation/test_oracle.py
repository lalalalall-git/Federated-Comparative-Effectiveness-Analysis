from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from simulation.dgp import load_pilot_configuration
from simulation.oracle import estimate_oracle_targets


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "simulation" / "pilot_scenarios.yaml"


def test_oracle_beneficial_effect_direction_and_reproducibility() -> None:
    scenario = load_pilot_configuration(CONFIG)["scenarios"]["P1"]
    first = estimate_oracle_targets(
        scenario, batches=2, batch_size=5000, seed=777
    )
    second = estimate_oracle_targets(
        scenario, batches=2, batch_size=5000, seed=777
    )
    assert first == second
    assert first["conditional_generating_HR"] == scenario["conditional_hr"]
    assert first["oracle_marginal_HR"] < 1.0
    assert first["oracle_RMST_difference_A1_minus_A0"] > 0.0
    assert first["Monte_Carlo_size"] == 10000


def test_oracle_null_effect_is_near_null() -> None:
    scenario = deepcopy(
        load_pilot_configuration(CONFIG)["scenarios"]["P1"]
    )
    scenario["scenario_id"] = "NULL_TEST"
    scenario["conditional_hr"] = 1.0
    target = estimate_oracle_targets(
        scenario, batches=2, batch_size=10000, seed=778
    )
    assert abs(target["oracle_marginal_logHR"]) < 0.05
    assert abs(target["oracle_RMST_difference_A1_minus_A0"]) < 1e-12
