"""Parameterized data-generating process for multicenter survival studies.

The DGP is deliberately independent of the MIBC column names. It produces
eight baseline variables, a calibrated observational treatment assignment,
Weibull proportional-hazards potential event times and independent censoring.
Scenario-level center effects are fixed by ``dgp_seed``; patient draws vary by
replication seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq
from scipy.special import expit


PS_DESIGN_COLUMNS = [
    "Intercept",
    "X1_z",
    "X2",
    "X3_z",
    "X4",
    "X5_z",
    "X6",
    "X7_1",
    "X7_2",
    "X8",
]
OUTCOME_DESIGN_COLUMNS = PS_DESIGN_COLUMNS[1:]

LATENT_CORRELATION = np.eye(8)
for _i, _j, _rho in (
    (0, 4, 0.45),
    (0, 5, 0.30),
    (2, 5, 0.35),
    (3, 6, 0.35),
):
    LATENT_CORRELATION[_i, _j] = _rho
    LATENT_CORRELATION[_j, _i] = _rho


@dataclass(frozen=True)
class ScenarioState:
    scenario_id: str
    center_ids: tuple[str, ...]
    center_sizes: tuple[int, ...]
    center_probabilities: np.ndarray
    covariate_shifts: np.ndarray
    treatment_center_offsets: np.ndarray
    outcome_center_offsets: np.ndarray
    treatment_coefficients: np.ndarray
    outcome_coefficients: np.ndarray
    conditional_log_hr: float


def load_simulation_configuration(path: str | Path) -> dict[str, Any]:
    """Load defaults and return fully merged simulation scenario dictionaries."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    defaults = dict(raw["defaults"])
    scenarios: dict[str, dict[str, Any]] = {}
    for scenario_id, values in raw["scenarios"].items():
        merged = dict(defaults)
        merged.update(values)
        merged["scenario_id"] = scenario_id
        scenarios[scenario_id] = merged
    return {
        "version": raw.get("version", 1),
        "purpose": raw.get("purpose", ""),
        "acceptance": raw["acceptance"],
        "scenarios": scenarios,
    }


def load_pilot_configuration(path: str | Path) -> dict[str, Any]:
    """Backward-compatible alias for the retained five-replication pilot."""
    return load_simulation_configuration(path)


def deterministic_replication_seed(
    base_seed: int, scenario_id: str, replication_id: int
) -> int:
    """Derive a stable seed without Python's process-randomized ``hash``."""
    identifier = str(scenario_id)
    if len(identifier) < 2 or not identifier[1:].isdigit():
        raise ValueError("scenario_id must end in a positive integer, e.g. S1.")
    scenario_number = int(identifier[1:])
    if scenario_number <= 0 or int(replication_id) <= 0:
        raise ValueError("Scenario and replication numbers must be positive.")
    return int(base_seed) + scenario_number * 1_000_000 + int(replication_id)


def _validate_scenario(scenario: Mapping[str, Any]) -> None:
    n = int(scenario["n"])
    centers = int(scenario["centers"])
    if n <= 0 or centers <= 0:
        raise ValueError("Sample size and center count must be positive.")
    minimum_map = scenario["minimum_center_size"]
    minimum = int(minimum_map.get(centers, minimum_map.get(str(centers), 1)))
    if n < centers * minimum:
        raise ValueError(
            f"{scenario['scenario_id']}: n={n} cannot support {centers} "
            f"centers with minimum size {minimum}."
        )
    if not 0.0 < float(scenario["conditional_hr"]):
        raise ValueError("Conditional HR must be positive.")
    if not 0.0 <= float(scenario["censoring_rate"]) < 1.0:
        raise ValueError("Censoring rate must lie in [0,1).")
    eigenvalues = np.linalg.eigvalsh(LATENT_CORRELATION)
    if float(eigenvalues.min()) <= 0.0:
        raise AssertionError("Latent correlation matrix is not positive definite.")


def _allocate_center_sizes(
    scenario: Mapping[str, Any], rng: np.random.Generator
) -> np.ndarray:
    n = int(scenario["n"])
    centers = int(scenario["centers"])
    minimum_map = scenario["minimum_center_size"]
    minimum = int(minimum_map.get(centers, minimum_map.get(str(centers), 1)))
    remaining = n - centers * minimum
    if scenario["center_size"] == "balanced":
        probabilities = np.full(centers, 1.0 / centers)
    elif scenario["center_size"] == "unbalanced":
        concentration = float(scenario.get("dirichlet_concentration", 1.0))
        probabilities = rng.dirichlet(np.full(centers, concentration))
    else:
        raise ValueError("center_size must be balanced or unbalanced.")
    fractional = probabilities * remaining
    allocation = np.floor(fractional).astype(int)
    for index in np.argsort(-(fractional - allocation))[: remaining - allocation.sum()]:
        allocation[index] += 1
    sizes = allocation + minimum
    if int(sizes.sum()) != n or int(sizes.min()) < minimum:
        raise AssertionError("Invalid center-size allocation.")
    return sizes


def build_scenario_state(scenario: Mapping[str, Any]) -> ScenarioState:
    """Build fixed scenario-level center proportions and heterogeneity."""
    _validate_scenario(scenario)
    rng = np.random.default_rng(int(scenario["dgp_seed"]))
    center_sizes = _allocate_center_sizes(scenario, rng)
    centers = int(scenario["centers"])
    level = scenario["heterogeneity_parameters"][scenario["heterogeneity"]]
    shift_sd = float(level["covariate_shift_sd"])
    treatment_sd = float(level["treatment_intercept_sd"])
    outcome_sd = float(level["outcome_log_hazard_sd"])

    center_scalar = rng.normal(0.0, shift_sd, size=centers)
    center_scalar -= center_scalar.mean()
    loadings = np.array([0.85, 0.25, 0.55, 0.35, -0.65, 0.45, 0.30, -0.25])
    idiosyncratic = rng.normal(0.0, shift_sd * 0.20, size=(centers, 8))
    covariate_shifts = center_scalar[:, None] * loadings + idiosyncratic
    covariate_shifts -= covariate_shifts.mean(axis=0, keepdims=True)

    treatment_offsets = rng.normal(0.0, treatment_sd, size=centers)
    treatment_offsets -= treatment_offsets.mean()
    outcome_offsets = rng.normal(0.0, outcome_sd, size=centers)
    outcome_offsets -= outcome_offsets.mean()

    overlap_scale = float(scenario["overlap_scale"][scenario["overlap"]])
    treatment_coefficients = overlap_scale * np.array(
        [
            float(scenario["treatment_coefficients"][name])
            for name in OUTCOME_DESIGN_COLUMNS
        ]
    )
    outcome_coefficients = np.array(
        [
            float(scenario["outcome_coefficients"][name])
            for name in OUTCOME_DESIGN_COLUMNS
        ]
    )
    return ScenarioState(
        scenario_id=str(scenario["scenario_id"]),
        center_ids=tuple(f"C{index + 1}" for index in range(centers)),
        center_sizes=tuple(int(value) for value in center_sizes),
        center_probabilities=center_sizes.astype(float) / center_sizes.sum(),
        covariate_shifts=covariate_shifts,
        treatment_center_offsets=treatment_offsets,
        outcome_center_offsets=outcome_offsets,
        treatment_coefficients=treatment_coefficients,
        outcome_coefficients=outcome_coefficients,
        conditional_log_hr=float(np.log(float(scenario["conditional_hr"]))),
    )


def generate_covariates(
    scenario: Mapping[str, Any],
    state: ScenarioState,
    *,
    rng: np.random.Generator,
    n: int | None = None,
) -> pd.DataFrame:
    """Generate correlated covariates under the fixed center distribution."""
    if n is None:
        center_index = np.concatenate(
            [
                np.full(size, index, dtype=int)
                for index, size in enumerate(state.center_sizes)
            ]
        )
    else:
        center_index = rng.choice(
            len(state.center_ids), size=int(n), p=state.center_probabilities
        )
    latent = rng.multivariate_normal(
        mean=np.zeros(8),
        cov=LATENT_CORRELATION,
        size=len(center_index),
    )
    shifted = latent + state.covariate_shifts[center_index]
    x7 = np.digitize(shifted[:, 6], bins=[-0.43, 0.43]).astype(int)
    frame = pd.DataFrame(
        {
            "center_id": [state.center_ids[index] for index in center_index],
            "center_index": center_index,
            "X1": shifted[:, 0],
            "X2": (shifted[:, 1] > 0.0).astype(int),
            "X3": 25.0 + 3.0 * shifted[:, 2],
            "X4": (shifted[:, 3] > 0.15).astype(int),
            "X5": 80.0 + 15.0 * shifted[:, 4],
            "X6": (shifted[:, 5] > 0.25).astype(int),
            "X7": x7,
            "X8": (shifted[:, 7] > -0.10).astype(int),
        }
    )
    return frame


def build_analysis_design(data: pd.DataFrame) -> np.ndarray:
    """Return the common, correctly specified PS/outcome analysis design."""
    required = [f"X{index}" for index in range(1, 9)]
    missing = [name for name in required if name not in data.columns]
    if missing:
        raise ValueError(f"Missing simulation covariates: {missing}.")
    x7 = pd.to_numeric(data["X7"], errors="raise").to_numpy(dtype=int)
    if not set(np.unique(x7)).issubset({0, 1, 2}):
        raise ValueError("X7 must use common levels 0, 1 and 2.")
    matrix = np.column_stack(
        [
            np.ones(len(data)),
            pd.to_numeric(data["X1"], errors="raise").to_numpy(dtype=float),
            pd.to_numeric(data["X2"], errors="raise").to_numpy(dtype=float),
            (
                pd.to_numeric(data["X3"], errors="raise").to_numpy(dtype=float)
                - 25.0
            )
            / 3.0,
            pd.to_numeric(data["X4"], errors="raise").to_numpy(dtype=float),
            (
                pd.to_numeric(data["X5"], errors="raise").to_numpy(dtype=float)
                - 80.0
            )
            / 15.0,
            pd.to_numeric(data["X6"], errors="raise").to_numpy(dtype=float),
            (x7 == 1).astype(float),
            (x7 == 2).astype(float),
            pd.to_numeric(data["X8"], errors="raise").to_numpy(dtype=float),
        ]
    )
    if matrix.shape != (len(data), len(PS_DESIGN_COLUMNS)):
        raise AssertionError("Unexpected simulation design shape.")
    if not np.isfinite(matrix).all():
        raise ValueError("Simulation design contains non-finite values.")
    return matrix


def _calibrate_treatment_intercept(
    linear_without_intercept: np.ndarray, target: float
) -> float:
    if not 0.0 < target < 1.0:
        raise ValueError("Target treatment prevalence must lie in (0,1).")
    objective = lambda intercept: float(
        expit(intercept + linear_without_intercept).mean() - target
    )
    return float(brentq(objective, -20.0, 20.0))


def _calibrate_empirical_censoring_rate(
    event_time: np.ndarray,
    censor_uniform: np.ndarray,
    *,
    target_censoring: float,
    administrative_cutoff: float,
) -> tuple[float, np.ndarray]:
    negative_log_u = -np.log(np.clip(censor_uniform, np.finfo(float).tiny, 1.0))

    def draw(rate: float) -> np.ndarray:
        if rate <= 0.0:
            return np.full_like(event_time, np.inf)
        return negative_log_u / rate

    def censoring(rate: float) -> float:
        censor_time = draw(rate)
        observed_event = (
            (event_time <= censor_time) & (event_time <= administrative_cutoff)
        )
        return float(1.0 - observed_event.mean())

    minimum_censoring = censoring(0.0)
    if target_censoring + 1.0 / len(event_time) < minimum_censoring:
        raise ValueError(
            "Administrative censoring already exceeds the requested target; "
            "increase the cutoff or reduce the event-time scale."
        )
    if abs(minimum_censoring - target_censoring) <= 1.0 / len(event_time):
        return 0.0, draw(0.0)
    upper = 0.01
    while censoring(upper) < target_censoring and upper < 100.0:
        upper *= 2.0
    lower = 0.0
    best_rate = upper
    best_error = abs(censoring(upper) - target_censoring)
    for _ in range(80):
        midpoint = (lower + upper) / 2.0
        current = censoring(midpoint)
        error = abs(current - target_censoring)
        if error < best_error:
            best_rate, best_error = midpoint, error
        if current < target_censoring:
            lower = midpoint
        else:
            upper = midpoint
    return float(best_rate), draw(best_rate)


def generate_potential_event_times(
    design: np.ndarray,
    center_index: np.ndarray,
    state: ScenarioState,
    *,
    treatment: np.ndarray,
    event_uniform: np.ndarray,
    weibull_shape: float,
    weibull_scale: float,
) -> np.ndarray:
    """Generate Weibull PH event times by inverse transformation."""
    treatment_array = np.asarray(treatment, dtype=float)
    linear_predictor = (
        state.conditional_log_hr * treatment_array
        + design[:, 1:] @ state.outcome_coefficients
        + state.outcome_center_offsets[np.asarray(center_index, dtype=int)]
    )
    cumulative_hazard_draw = -np.log(
        np.clip(event_uniform, np.finfo(float).tiny, 1.0)
    )
    return float(weibull_scale) * (
        cumulative_hazard_draw / np.exp(linear_predictor)
    ) ** (1.0 / float(weibull_shape))


def dgp_diagnostics(data: pd.DataFrame) -> dict[str, Any]:
    ps = data["true_propensity_score"].to_numpy(dtype=float)
    center_treatment = (
        data.groupby("center_id", sort=True)["treatment"].mean().to_dict()
    )
    center_sizes = data.groupby("center_id", sort=True).size().to_dict()
    quantiles = np.quantile(ps, [0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99])
    return {
        "n": int(len(data)),
        "events": int(data["event"].sum()),
        "event_rate": float(data["event"].mean()),
        "censoring_rate": float(1.0 - data["event"].mean()),
        "treatment_prevalence": float(data["treatment"].mean()),
        "true_ps_min": float(ps.min()),
        "true_ps_max": float(ps.max()),
        "true_ps_q01": float(quantiles[0]),
        "true_ps_q05": float(quantiles[1]),
        "true_ps_q10": float(quantiles[2]),
        "true_ps_q50": float(quantiles[3]),
        "true_ps_q90": float(quantiles[4]),
        "true_ps_q95": float(quantiles[5]),
        "true_ps_q99": float(quantiles[6]),
        "true_ps_below_0_05": float(np.mean(ps < 0.05)),
        "true_ps_above_0_95": float(np.mean(ps > 0.95)),
        "center_treatment_prevalence": {
            str(key): float(value) for key, value in center_treatment.items()
        },
        "center_sizes": {str(key): int(value) for key, value in center_sizes.items()},
    }


def generate_multicenter_data(
    scenario: Mapping[str, Any],
    *,
    replication_id: int,
    seed: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate one reproducible multicenter observational survival dataset."""
    _validate_scenario(scenario)
    state = build_scenario_state(scenario)
    replication_seed = (
        int(seed)
        if seed is not None
        else deterministic_replication_seed(
            int(scenario["base_seed"]),
            str(scenario["scenario_id"]),
            int(replication_id),
        )
    )
    rng = np.random.default_rng(replication_seed)
    data = generate_covariates(scenario, state, rng=rng)
    design = build_analysis_design(data)
    center_index = data["center_index"].to_numpy(dtype=int)

    linear_treatment = (
        design[:, 1:] @ state.treatment_coefficients
        + state.treatment_center_offsets[center_index]
    )
    intercept = _calibrate_treatment_intercept(
        linear_treatment, float(scenario["target_treatment_prevalence"])
    )
    propensity = expit(intercept + linear_treatment)
    treatment = (rng.random(len(data)) < propensity).astype(int)

    event_uniform = rng.random(len(data))
    event_time = generate_potential_event_times(
        design,
        center_index,
        state,
        treatment=treatment,
        event_uniform=event_uniform,
        weibull_shape=float(scenario["weibull_shape"]),
        weibull_scale=float(scenario["weibull_scale"]),
    )
    censoring_rate_parameter, censor_time = _calibrate_empirical_censoring_rate(
        event_time,
        rng.random(len(data)),
        target_censoring=float(scenario["censoring_rate"]),
        administrative_cutoff=float(scenario["administrative_cutoff"]),
    )
    cutoff = float(scenario["administrative_cutoff"])
    observed_time = np.minimum(np.minimum(event_time, censor_time), cutoff)
    event = ((event_time <= censor_time) & (event_time <= cutoff)).astype(int)

    data.insert(
        0,
        "patient_id",
        [
            f"{scenario['scenario_id']}_R{replication_id:03d}_{index + 1:06d}"
            for index in range(len(data))
        ],
    )
    data["treatment"] = treatment
    data["event_time_true"] = event_time
    data["censoring_time"] = censor_time
    data["observed_time"] = observed_time
    data["event"] = event
    data["true_propensity_score"] = propensity
    data["scenario_id"] = str(scenario["scenario_id"])
    data["replication_id"] = int(replication_id)
    data.drop(columns=["center_index"], inplace=True)
    diagnostics = dgp_diagnostics(data)
    diagnostics.update(
        {
            "scenario_id": str(scenario["scenario_id"]),
            "replication_id": int(replication_id),
            "seed": int(replication_seed),
            "target_treatment_prevalence": float(
                scenario["target_treatment_prevalence"]
            ),
            "target_censoring_rate": float(scenario["censoring_rate"]),
            "treatment_intercept": float(intercept),
            "censoring_rate_parameter": float(censoring_rate_parameter),
            "conditional_generating_HR": float(scenario["conditional_hr"]),
        }
    )
    return data, diagnostics
