"""Centralized, federated and direct-comparator methods for simulation."""

from __future__ import annotations

import math
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter
from scipy.stats import norm

from client.cox_statistics import PlainFederatedCoxClient
from client.federated_iptw import PlainFederatedIPTWClient
from client.time_protocol import canonicalize_months
from coordinator.plain_iptw_coordinator import (
    aggregate_linear_quantiles,
    fit_plain_federated_propensity,
)
from evaluation.metrics import (
    aggregate_balance_statistics,
    aggregate_weighted_survival_statistics,
)
from server.federated_server import fit_federated_cox
from simulation.dgp import PS_DESIGN_COLUMNS, build_analysis_design


SIMULATION_COLUMNS = {
    "patient_id": "patient_id",
    "center_id": "center_id",
    "treatment": "treatment",
    "treatment_numeric": "treatment",
    "time": "observed_time",
    "event": "event",
    "weight": "iptw",
}

SIMULATION_BALANCE = {
    "continuous": {"X1": "X1", "X3": "X3", "X5": "X5"},
    "binary": {
        "X2": {"column": "X2", "positive": 1},
        "X4": {"column": "X4", "positive": 1},
        "X6": {"column": "X6", "positive": 1},
        "X8": {"column": "X8", "positive": 1},
    },
    "multicategory": {"X7": "X7"},
}


def _fit_logistic(
    design: np.ndarray, treatment: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.Logit(treatment, design).fit(
            method="newton", maxiter=100, tol=1.0e-10, disp=False
        )
    converged = bool(fit.mle_retvals.get("converged", False))
    if not converged or not np.isfinite(fit.params).all():
        raise RuntimeError("Central/local propensity model did not converge.")
    return np.asarray(fit.params, dtype=float), {
        "iterations": int(fit.mle_retvals.get("iterations", 0)),
        "log_likelihood": float(fit.llf),
    }


def _stabilized_weights(
    design: np.ndarray,
    treatment: np.ndarray,
    theta: np.ndarray,
    *,
    prevalence: float,
    quantiles: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    probability = 1.0 / (1.0 + np.exp(-(design @ theta)))
    if np.any((probability <= 0.0) | (probability >= 1.0)):
        raise FloatingPointError("Invalid propensity score.")
    raw = np.where(
        treatment == 1,
        prevalence / probability,
        (1.0 - prevalence) / (1.0 - probability),
    )
    lower, upper = np.quantile(raw, quantiles, method="linear")
    return probability, np.clip(raw, lower, upper), (float(lower), float(upper))


def _fit_lifelines_weighted_cox(data: pd.DataFrame) -> dict[str, float]:
    frame = data[["observed_time", "event", "treatment", "iptw"]].copy()
    frame["observed_time"] = canonicalize_months(
        frame["observed_time"].to_numpy(dtype=float)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = CoxPHFitter()
        fitter.fit(
            frame,
            duration_col="observed_time",
            event_col="event",
            weights_col="iptw",
            robust=True,
            formula="treatment",
            show_progress=False,
            fit_options={
                "precision": 1.0e-12,
                "r_precision": 1.0e-14,
                "max_steps": 100,
            },
        )
    beta = float(fitter.params_.loc["treatment"])
    se = float(fitter.standard_errors_.loc["treatment"])
    p_value = float(fitter.summary.loc["treatment", "p"])
    return {
        "logHR": beta,
        "HR": float(np.exp(beta)),
        "robust_SE": se,
        "CI_lower": float(np.exp(beta - 1.959963984540054 * se)),
        "CI_upper": float(np.exp(beta + 1.959963984540054 * se)),
        "P_value": p_value,
    }


def _fit_central_symmetric_weighted_cox(
    data: pd.DataFrame,
    scenario: Mapping[str, Any],
) -> dict[str, float]:
    """Fit the frozen symmetric Efron estimator on pooled patient rows.

    This is the centralized M1 comparator.  It intentionally reuses the same
    row-order-invariant patient score-residual definition as M4; lifelines is
    retained only as an external-software check.
    """
    pooled = PlainFederatedCoxClient(
        "POOLED",
        data,
        columns=SIMULATION_COLUMNS,
        covariates=["treatment"],
        balance_config=SIMULATION_BALANCE,
    )
    fit, _, _ = fit_federated_cox(
        [pooled],
        max_iter=int(scenario["cox_max_iterations"]),
        tolerance=float(scenario["cox_tolerance"]),
        robust=True,
        robust_tie_center_order=["POOLED"],
        robust_method="efron_tie_aware",
    )
    return {
        "logHR": float(fit["beta"][0]),
        "HR": float(fit["HR"][0]),
        "robust_SE": float(fit["SE"][0]),
        "CI_lower": float(fit["CI_lower"][0]),
        "CI_upper": float(fit["CI_upper"][0]),
        "P_value": float(fit["P_value"][0]),
    }


def _pooled_balance_rmst(
    weighted: pd.DataFrame, *, tau: float, weight_column: str
) -> tuple[float, float, list[dict[str, Any]]]:
    columns = dict(SIMULATION_COLUMNS)
    columns["weight"] = weight_column
    client = PlainFederatedCoxClient(
        "Pooled",
        weighted,
        columns=columns,
        covariates=["treatment"],
        balance_config=SIMULATION_BALANCE,
    )
    balance = aggregate_balance_statistics([client.balance_statistics()])
    grid = client.event_times()
    rmst = aggregate_weighted_survival_statistics(
        [client.compute_weighted_survival_statistics(grid)], tau=tau
    )
    rmst_difference = float(
        rmst["weighted_RMST_difference_ADC_minus_Chemo"].iloc[0]
    )
    return (
        float(balance["SMD_after_IPTW"].max()),
        rmst_difference,
        balance.to_dict(orient="records"),
    )


def fit_m1_centralized(
    data: pd.DataFrame, scenario: Mapping[str, Any]
) -> dict[str, Any]:
    """Centralized pooled global PS + IPTW weighted Cox."""
    design = build_analysis_design(data)
    treatment = data["treatment"].to_numpy(dtype=int)
    theta, ps_diagnostics = _fit_logistic(design, treatment)
    probability, weights, thresholds = _stabilized_weights(
        design,
        treatment,
        theta,
        prevalence=float(treatment.mean()),
        quantiles=scenario["ps_truncation_quantiles"],
    )
    weighted = data.copy()
    weighted["propensity_score"] = probability
    weighted["iptw"] = weights
    cox = _fit_central_symmetric_weighted_cox(weighted, scenario)
    lifelines_external = _fit_lifelines_weighted_cox(weighted)
    max_smd, rmst_difference, smd_rows = _pooled_balance_rmst(
        weighted, tau=float(scenario["rmst_tau"]), weight_column="iptw"
    )
    return {
        "method": "M1_centralized_symmetric_global_PS",
        "status": "PASS",
        "ps_parameters": theta.tolist(),
        "ps_parameter_names": list(PS_DESIGN_COLUMNS),
        "ps_diagnostics": ps_diagnostics,
        "truncation_lower": thresholds[0],
        "truncation_upper": thresholds[1],
        "weights_by_patient": dict(
            zip(weighted["patient_id"].astype(str), weights, strict=True)
        ),
        "max_weight": float(weights.max()),
        "q99_weight": float(np.quantile(weights, 0.99, method="linear")),
        "effective_sample_size": float(weights.sum() ** 2 / np.square(weights).sum()),
        "max_SMD": max_smd,
        "SMD_rows": smd_rows,
        "weighted_RMST_difference": rmst_difference,
        "external_lifelines_weighted_cox": lifelines_external,
        **cox,
    }


def _build_federated_clients(
    data: pd.DataFrame,
) -> list[PlainFederatedIPTWClient]:
    clients = []
    for center_id, center_data in data.groupby("center_id", sort=True):
        frame = center_data.copy()
        clients.append(
            PlainFederatedIPTWClient(
                str(center_id),
                frame,
                columns=SIMULATION_COLUMNS,
                covariates=["treatment"],
                balance_config=SIMULATION_BALANCE,
                design_matrix=build_analysis_design(frame),
                parameter_names=PS_DESIGN_COLUMNS,
            )
        )
    return clients


def fit_m4_plain_federated(
    data: pd.DataFrame, scenario: Mapping[str, Any]
) -> dict[str, Any]:
    """Plain federated global PS + local IPTW + pooled-equivalent Cox."""
    clients = _build_federated_clients(data)
    ps_fit = fit_plain_federated_propensity(
        clients,
        max_iterations=int(scenario["ps_max_iterations"]),
        tolerance=float(scenario["ps_tolerance"]),
    )
    lower, upper = scenario["quantile_search_interval"]
    quantiles = aggregate_linear_quantiles(
        clients,
        quantiles=scenario["ps_truncation_quantiles"],
        sample_size=int(ps_fit["n_total"]),
        search_min=float(lower),
        search_max=float(upper),
        search_iterations=int(scenario["quantile_search_rounds"]),
    )
    lower_threshold = quantiles[float(scenario["ps_truncation_quantiles"][0])]
    upper_threshold = quantiles[float(scenario["ps_truncation_quantiles"][1])]
    cox_clients = [
        client.finalize_plain_cox_client(
            lower_threshold=lower_threshold,
            upper_threshold=upper_threshold,
            cox_covariates=["treatment"],
        )
        for client in clients
    ]
    center_order = [client.center_id for client in cox_clients]
    cox_fit, _, _ = fit_federated_cox(
        cox_clients,
        max_iter=int(scenario["cox_max_iterations"]),
        tolerance=float(scenario["cox_tolerance"]),
        robust=True,
        robust_tie_center_order=center_order,
        robust_method="efron_tie_aware",
    )
    balance = aggregate_balance_statistics(
        [client.balance_statistics() for client in cox_clients]
    )
    event_grid = sorted(
        {
            event_time
            for client in cox_clients
            for event_time in client.event_times()
        }
    )
    rmst = aggregate_weighted_survival_statistics(
        [
            client.compute_weighted_survival_statistics(event_grid)
            for client in cox_clients
        ],
        tau=float(scenario["rmst_tau"]),
    )
    local_weight_rows = []
    for client in cox_clients:
        local_weight_rows.append(
            client._data[["patient_id", "iptw_federated"]].copy()  # noqa: SLF001
        )
    combined_weights = pd.concat(local_weight_rows, ignore_index=True)
    weights_by_patient = dict(
        zip(
            combined_weights["patient_id"].astype(str),
            combined_weights["iptw_federated"].astype(float),
            strict=True,
        )
    )
    beta = float(cox_fit["beta"][0])
    se = float(cox_fit["SE"][0])
    return {
        "method": "M4_plain_federated_global_PS",
        "status": "PASS",
        "ps_parameters": list(ps_fit["parameters"]),
        "ps_parameter_names": list(ps_fit["parameter_names"]),
        "ps_iterations": int(ps_fit["iterations"]),
        "truncation_lower": float(lower_threshold),
        "truncation_upper": float(upper_threshold),
        "weights_by_patient": weights_by_patient,
        "max_weight": float(max(weights_by_patient.values())),
        "effective_sample_size": float(
            np.square(sum(weights_by_patient.values()))
            / sum(value * value for value in weights_by_patient.values())
        ),
        "logHR": beta,
        "HR": float(cox_fit["HR"][0]),
        "robust_SE": se,
        "CI_lower": float(cox_fit["CI_lower"][0]),
        "CI_upper": float(cox_fit["CI_upper"][0]),
        "P_value": float(cox_fit["P_value"][0]),
        "max_SMD": float(balance["SMD_after_IPTW"].max()),
        "SMD_rows": balance.to_dict(orient="records"),
        "weighted_RMST_difference": float(
            rmst["weighted_RMST_difference_ADC_minus_Chemo"].iloc[0]
        ),
    }


def compare_m4_to_m1(
    m1: Mapping[str, Any], m4: Mapping[str, Any]
) -> dict[str, float]:
    patient_ids = sorted(set(m1["weights_by_patient"]) | set(m4["weights_by_patient"]))
    if len(patient_ids) != len(m1["weights_by_patient"]) or len(patient_ids) != len(
        m4["weights_by_patient"]
    ):
        raise ValueError("M1/M4 patient-weight identifiers do not match.")
    return {
        "ps_coefficient_max_abs_difference": float(
            np.max(
                np.abs(
                    np.asarray(m1["ps_parameters"])
                    - np.asarray(m4["ps_parameters"])
                )
            )
        ),
        "individual_weight_max_abs_difference": float(
            max(
                abs(
                    float(m1["weights_by_patient"][patient_id])
                    - float(m4["weights_by_patient"][patient_id])
                )
                for patient_id in patient_ids
            )
        ),
        "loghr_absolute_difference": abs(float(m1["logHR"]) - float(m4["logHR"])),
        "hr_absolute_difference": abs(float(m1["HR"]) - float(m4["HR"])),
        "robust_se_absolute_difference": abs(
            float(m1["robust_SE"]) - float(m4["robust_SE"])
        ),
        "ci_lower_absolute_difference": abs(
            float(m1["CI_lower"]) - float(m4["CI_lower"])
        ),
        "ci_upper_absolute_difference": abs(
            float(m1["CI_upper"]) - float(m4["CI_upper"])
        ),
        "p_value_absolute_difference": abs(
            float(m1["P_value"]) - float(m4["P_value"])
        ),
        "max_smd_absolute_difference": abs(
            float(m1["max_SMD"]) - float(m4["max_SMD"])
        ),
        "rmst_difference_absolute_difference": abs(
            float(m1["weighted_RMST_difference"])
            - float(m4["weighted_RMST_difference"])
        ),
    }


def _fit_local_ps_frames(
    data: pd.DataFrame, scenario: Mapping[str, Any]
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    frames: dict[str, pd.DataFrame] = {}
    diagnostics: list[dict[str, Any]] = []
    for center_id, center_data in data.groupby("center_id", sort=True):
        frame = center_data.copy()
        try:
            treatment = frame["treatment"].to_numpy(dtype=int)
            if len(np.unique(treatment)) != 2:
                raise ValueError("Only one treatment group is present.")
            theta, fit_diagnostics = _fit_logistic(
                build_analysis_design(frame), treatment
            )
            probability, weights, thresholds = _stabilized_weights(
                build_analysis_design(frame),
                treatment,
                theta,
                prevalence=float(treatment.mean()),
                quantiles=scenario["ps_truncation_quantiles"],
            )
            frame["propensity_score_local"] = probability
            frame["iptw_local"] = weights
            frames[str(center_id)] = frame
            diagnostics.append(
                {
                    "center_id": str(center_id),
                    "status": "PASS",
                    "n": int(len(frame)),
                    "events": int(frame["event"].sum()),
                    "treated": int(treatment.sum()),
                    "max_weight": float(weights.max()),
                    "truncation_lower": thresholds[0],
                    "truncation_upper": thresholds[1],
                    **fit_diagnostics,
                }
            )
        except Exception as exc:
            diagnostics.append(
                {
                    "center_id": str(center_id),
                    "status": "FAIL",
                    "n": int(len(frame)),
                    "events": int(frame["event"].sum()),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    if len(frames) != data["center_id"].nunique():
        failed = [row["center_id"] for row in diagnostics if row["status"] == "FAIL"]
        raise RuntimeError(f"Local PS failed in centers {failed}.")
    return frames, diagnostics


def fit_m2_local_ps_federated_cox(
    data: pd.DataFrame, scenario: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Center-specific PS followed by pooled-risk-set federated Cox."""
    frames, diagnostics = _fit_local_ps_frames(data, scenario)
    clients = []
    columns = dict(SIMULATION_COLUMNS)
    columns["weight"] = "iptw_local"
    for center_id, frame in frames.items():
        clients.append(
            PlainFederatedCoxClient(
                center_id,
                frame,
                columns=columns,
                covariates=["treatment"],
                balance_config=SIMULATION_BALANCE,
            )
        )
    cox_fit, _, _ = fit_federated_cox(
        clients,
        max_iter=int(scenario["cox_max_iterations"]),
        tolerance=float(scenario["cox_tolerance"]),
        robust=True,
        robust_tie_center_order=[client.center_id for client in clients],
        robust_method="efron_tie_aware",
    )
    balance = aggregate_balance_statistics(
        [client.balance_statistics() for client in clients]
    )
    event_grid = sorted(
        {time for client in clients for time in client.event_times()}
    )
    rmst = aggregate_weighted_survival_statistics(
        [
            client.compute_weighted_survival_statistics(event_grid)
            for client in clients
        ],
        tau=float(scenario["rmst_tau"]),
    )
    return (
        {
            "method": "M2_local_PS_federated_Cox",
            "status": "PASS",
            "logHR": float(cox_fit["beta"][0]),
            "HR": float(cox_fit["HR"][0]),
            "robust_SE": float(cox_fit["SE"][0]),
            "CI_lower": float(cox_fit["CI_lower"][0]),
            "CI_upper": float(cox_fit["CI_upper"][0]),
            "P_value": float(cox_fit["P_value"][0]),
            "max_SMD": float(balance["SMD_after_IPTW"].max()),
            "weighted_RMST_difference": float(
                rmst["weighted_RMST_difference_ADC_minus_Chemo"].iloc[0]
            ),
            "local_diagnostics": diagnostics,
        },
        frames,
    )


def fit_m3_local_meta(
    local_frames: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    """Center-specific weighted Cox followed by fixed/random-effect meta-analysis."""
    estimates: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for center_id, frame in sorted(local_frames.items()):
        try:
            local = frame[["observed_time", "event", "treatment", "iptw_local"]].copy()
            local["observed_time"] = canonicalize_months(
                local["observed_time"].to_numpy(dtype=float)
            )
            local.rename(columns={"iptw_local": "iptw"}, inplace=True)
            result = _fit_central_weighted_cox(local)
            if result["robust_SE"] <= 0.0 or not np.isfinite(result["robust_SE"]):
                raise FloatingPointError("Invalid local robust SE.")
            estimates.append({"center_id": center_id, **result})
        except Exception as exc:
            failures.append(
                {
                    "center_id": center_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    if failures or len(estimates) != len(local_frames):
        return {
            "method": "M3_local_weighted_Cox_meta",
            "status": "FAIL",
            "failed_centers": failures,
            "center_estimates": estimates,
        }

    beta = np.asarray([row["logHR"] for row in estimates])
    variance = np.square([row["robust_SE"] for row in estimates])
    fixed_weights = 1.0 / variance
    fixed_beta = float(np.sum(fixed_weights * beta) / np.sum(fixed_weights))
    fixed_se = float(np.sqrt(1.0 / np.sum(fixed_weights)))
    q = float(np.sum(fixed_weights * np.square(beta - fixed_beta)))
    df = len(beta) - 1
    c_value = float(
        np.sum(fixed_weights)
        - np.sum(np.square(fixed_weights)) / np.sum(fixed_weights)
    )
    tau2 = max((q - df) / c_value, 0.0) if c_value > 0 else 0.0
    random_weights = 1.0 / (variance + tau2)
    random_beta = float(np.sum(random_weights * beta) / np.sum(random_weights))
    random_se = float(np.sqrt(1.0 / np.sum(random_weights)))
    return {
        "method": "M3_local_weighted_Cox_meta",
        "status": "PASS",
        "logHR": fixed_beta,
        "HR": float(np.exp(fixed_beta)),
        "robust_SE": fixed_se,
        "CI_lower": float(np.exp(fixed_beta - 1.959963984540054 * fixed_se)),
        "CI_upper": float(np.exp(fixed_beta + 1.959963984540054 * fixed_se)),
        "P_value": float(2.0 * norm.sf(abs(fixed_beta / fixed_se))),
        "Q": q,
        "Q_df": df,
        "tau2_DL": tau2,
        "random_logHR": random_beta,
        "random_HR": float(np.exp(random_beta)),
        "random_SE": random_se,
        "center_estimates": estimates,
    }


def run_all_pilot_methods(
    data: pd.DataFrame, scenario: Mapping[str, Any]
) -> dict[str, Any]:
    """Run M1/M4 and the two requested direct comparators with explicit failures."""
    output: dict[str, Any] = {}
    try:
        output["M1"] = fit_m1_centralized(data, scenario)
    except Exception as exc:
        output["M1"] = {
            "method": "M1_centralized_global_PS",
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
        }
        return output
    try:
        output["M4"] = fit_m4_plain_federated(data, scenario)
        output["M4_vs_M1"] = compare_m4_to_m1(output["M1"], output["M4"])
    except Exception as exc:
        output["M4"] = {
            "method": "M4_plain_federated_global_PS",
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        m2, local_frames = fit_m2_local_ps_federated_cox(data, scenario)
        output["M2"] = m2
        output["M3"] = fit_m3_local_meta(local_frames)
    except Exception as exc:
        output["M2"] = {
            "method": "M2_local_PS_federated_Cox",
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
        }
        output["M3"] = {
            "method": "M3_local_weighted_Cox_meta",
            "status": "NOT_RUN",
            "error": "M2 local PS weights were unavailable.",
        }
    return output
