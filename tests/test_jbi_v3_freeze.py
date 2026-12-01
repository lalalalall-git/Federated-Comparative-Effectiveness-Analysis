from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from centralized.independent_direct_reference import run as run_independent
from centralized.symmetric_reference import run as run_shared
from coordinator.plain_iptw_coordinator import aggregate_linear_quantiles


ROOT = Path(__file__).resolve().parents[1]


class _CDFClient:
    def __init__(self, values: list[float]) -> None:
        self.values = np.asarray(values, dtype=float)

    def compute_cdf_counts(
        self,
        candidates: list[float] | np.ndarray,
        *,
        search_min: float,
        search_max: float,
    ) -> np.ndarray:
        candidate_array = np.asarray(candidates, dtype=float)
        assert np.all(candidate_array >= search_min)
        assert np.all(candidate_array <= search_max)
        return np.asarray(
            [np.sum(self.values <= candidate) for candidate in candidate_array],
            dtype=float,
        )


def test_independent_direct_reference_has_no_federated_engine_dependency() -> None:
    import centralized.independent_direct_reference as module

    source = inspect.getsource(module)
    imported_modules = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    assert not any(
        name.startswith(("client", "coordinator", "server"))
        for name in imported_modules
    )
    for banned in (
        "PlainFederatedCoxClient",
        "fit_federated_cox",
        "aggregate_statistics",
        "build_tie_aware_robust_broadcast",
    ):
        assert banned not in source


def test_independent_direct_reference_matches_shared_symmetric() -> None:
    independent = run_independent(
        ROOT / "config" / "experiment.yaml", ROOT / "config" / "lom.yaml"
    )
    shared = run_shared(
        ROOT / "config" / "experiment.yaml", ROOT / "config" / "lom.yaml"
    )["centralized_symmetric"]
    assert independent["propensity"]["max_abs_individual_ps_vs_governed_reference"] < 1e-12
    assert independent["propensity"]["max_abs_raw_weight_vs_governed_reference"] < 1e-12
    assert independent["propensity"]["max_abs_truncated_weight_vs_governed_reference"] < 1e-12
    assert independent["propensity"]["parameters"] == pytest.approx(
        shared["propensity_parameters"], abs=1e-12
    )
    assert independent["cox"]["beta"][0] == pytest.approx(
        shared["cox"]["logHR"], abs=1e-12
    )
    assert independent["cox"]["robust_SE"][0] == pytest.approx(
        shared["cox"]["robust_SE"], abs=1e-12
    )
    assert np.asarray(independent["cox"]["sandwich_meat"]) == pytest.approx(
        np.asarray(shared["cox"]["sandwich_meat"]), abs=1e-10
    )
    independent_smd = {
        row["variable"]: row["SMD_after_IPTW"]
        for row in independent["balance_profile"]
    }
    shared_smd = {
        row["variable"]: row["SMD_after_IPTW"] for row in shared["SMD_rows"]
    }
    assert independent_smd == pytest.approx(shared_smd, abs=1e-12)
    for tau in ("12", "18", "24"):
        assert independent["weighted_RMST"][tau][
            "difference_ADC_minus_Chemo"
        ] == pytest.approx(
            shared["weighted_RMST"][tau]["difference_ADC_minus_Chemo"],
            abs=1e-12,
        )


def test_aggregate_cdf_bracket_normal_and_failures() -> None:
    clients = [_CDFClient([1.0, 2.0]), _CDFClient([3.0, 4.0])]
    result = aggregate_linear_quantiles(
        clients,
        quantiles=[0.25, 0.75],
        sample_size=4,
        search_min=0.0,
        search_max=5.0,
        search_iterations=42,
    )
    assert result[0.25] == pytest.approx(1.75, abs=2e-12)
    assert result[0.75] == pytest.approx(3.25, abs=2e-12)

    with pytest.raises(ValueError, match="not bracketed"):
        aggregate_linear_quantiles(
            clients,
            quantiles=[0.99],
            sample_size=4,
            search_min=0.0,
            search_max=3.5,
            search_iterations=42,
        )
    with pytest.raises(ValueError, match="not bracketed"):
        aggregate_linear_quantiles(
            clients,
            quantiles=[0.01],
            sample_size=4,
            search_min=1.5,
            search_max=5.0,
            search_iterations=42,
        )


def test_benchmark_quantiles_unchanged_after_bracket_check() -> None:
    independent = run_independent(
        ROOT / "config" / "experiment.yaml", ROOT / "config" / "lom.yaml"
    )
    shared_result = run_shared(
        ROOT / "config" / "experiment.yaml", ROOT / "config" / "lom.yaml"
    )
    central = shared_result["centralized_symmetric"]
    plain = shared_result["plain_federated_symmetric"]
    assert independent["propensity"]["q01_type7"] == pytest.approx(
        central["truncation_lower"], abs=1e-12
    )
    assert independent["propensity"]["q99_type7"] == pytest.approx(
        central["truncation_upper"], abs=1e-12
    )
    assert plain["truncation_lower"] == pytest.approx(
        central["truncation_lower"], abs=1e-8
    )
    assert plain["truncation_upper"] == pytest.approx(
        central["truncation_upper"], abs=1e-8
    )
