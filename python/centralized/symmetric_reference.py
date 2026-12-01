"""Centralized pooled reference using the frozen symmetric Efron estimator.

The module reads the governed four-center benchmark, pools patient rows inside
the coordinating process, and applies exactly the same propensity, truncation,
tie, robust-sandwich, balance, and weighted-survival definitions as the plain
federated path.  lifelines is evaluated separately as an external-software
check and is never used as the primary numerical-equivalence reference.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from lifelines import CoxPHFitter
from scipy.special import expit

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from client.cox_statistics import PlainFederatedCoxClient  # noqa: E402
from client.federated_iptw import (  # noqa: E402
    PS_DESIGN_COLUMNS,
    PlainFederatedIPTWClient,
    build_reference_ps_design,
)
from client.time_protocol import canonicalize_months  # noqa: E402
from coordinator.plain_iptw_coordinator import (  # noqa: E402
    aggregate_linear_quantiles,
    fit_plain_federated_propensity,
)
from evaluation.metrics import (  # noqa: E402
    aggregate_balance_statistics,
    aggregate_weighted_survival_statistics,
    load_experiment_config,
    resolve_project_path,
)
from server.federated_server import fit_federated_cox  # noqa: E402


Z_975 = 1.959963984540054


def _load_frames(
    experiment: Mapping[str, Any], root: Path
) -> dict[str, pd.DataFrame]:
    return {
        center_id: pd.read_csv(
            resolve_project_path(root, relative_path), encoding="utf-8-sig"
        )
        for center_id, relative_path in experiment["paths"]["center_files"].items()
    }


def _fit_direct_propensity(
    design: np.ndarray,
    treatment: np.ndarray,
    *,
    max_iterations: int,
    tolerance: float,
) -> dict[str, Any]:
    theta = np.zeros(design.shape[1], dtype=float)
    history: list[dict[str, float | int]] = []
    for iteration in range(1, max_iterations + 1):
        probability = expit(design @ theta)
        gradient = design.T @ (treatment - probability)
        variance = probability * (1.0 - probability)
        information = design.T @ (variance[:, None] * design)
        information = (information + information.T) / 2.0
        delta = np.linalg.solve(information, gradient)
        theta = theta + delta
        history.append(
            {
                "iteration": iteration,
                "max_abs_delta": float(np.max(np.abs(delta))),
                "gradient_norm": float(np.linalg.norm(gradient)),
            }
        )
        if np.max(np.abs(delta)) <= tolerance:
            break
    else:
        raise RuntimeError("Centralized symmetric propensity model did not converge.")
    return {
        "parameters": theta,
        "iterations": len(history),
        "history": history,
    }


def _cox_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "converged": bool(result["converged"]),
        "iterations": int(result["iterations"]),
        "logHR": float(result["beta"][0]),
        "HR": float(result["HR"][0]),
        "robust_SE": float(result["SE"][0]),
        "CI_lower": float(result["CI_lower"][0]),
        "CI_upper": float(result["CI_upper"][0]),
        "P_value": float(result["P_value"][0]),
        "information": result["information"],
        "sandwich_meat": result["sandwich_meat"],
        "robust_covariance": result["robust_covariance"],
        "n_total": int(result["n_total"]),
        "events_total": int(result["events_total"]),
    }


def _fit_symmetric_cox(
    clients: Sequence[PlainFederatedCoxClient],
    experiment: Mapping[str, Any],
) -> dict[str, Any]:
    result, _, aggregated = fit_federated_cox(
        clients,
        max_iter=int(experiment["cox"]["max_iter"]),
        tolerance=float(experiment["cox"]["tolerance"]),
        robust=bool(experiment["cox"]["robust_se"]),
        robust_tie_center_order=[client.center_id for client in clients],
        robust_method="efron_tie_aware",
    )
    return {
        "cox": _cox_summary(result),
        "event_grid": aggregated.event_times.tolist(),
    }


def _balance_and_rmst(
    clients: Sequence[PlainFederatedCoxClient],
    event_grid: Sequence[float],
) -> dict[str, Any]:
    balance = aggregate_balance_statistics(
        [client.balance_statistics() for client in clients]
    )
    rmst: dict[str, Any] = {}
    statistics = [
        client.compute_weighted_survival_statistics(event_grid)
        for client in clients
    ]
    for tau in (12.0, 18.0, 24.0):
        table = aggregate_weighted_survival_statistics(statistics, tau=tau)
        rmst[str(int(tau))] = {
            "ADC": float(
                table.loc[table["group"].eq("ADC-Immuno"), "weighted_RMST"].iloc[0]
            ),
            "Chemo": float(
                table.loc[
                    table["group"].eq("Chemo-Immuno"), "weighted_RMST"
                ].iloc[0]
            ),
            "difference_ADC_minus_Chemo": float(
                table["weighted_RMST_difference_ADC_minus_Chemo"].iloc[0]
            ),
        }
    return {
        "SMD_rows": balance.to_dict(orient="records"),
        "max_SMD": float(balance["SMD_after_IPTW"].max()),
        "weighted_RMST": rmst,
    }


def _centralized_symmetric(
    frames: Mapping[str, pd.DataFrame],
    experiment: Mapping[str, Any],
    propensity_config: Mapping[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    pooled = pd.concat(list(frames.values()), ignore_index=True).copy()
    design = build_reference_ps_design(pooled)
    treatment = pd.to_numeric(
        pooled[experiment["columns"]["treatment_numeric"]], errors="raise"
    ).to_numpy(dtype=int)
    ps = _fit_direct_propensity(
        design,
        treatment,
        max_iterations=int(propensity_config["max_iterations"]),
        tolerance=float(propensity_config["optimization_tolerance"]),
    )
    probability = expit(design @ ps["parameters"])
    prevalence = float(treatment.mean())
    raw = np.where(
        treatment == 1,
        prevalence / probability,
        (1.0 - prevalence) / (1.0 - probability),
    )
    q_lower = float(propensity_config["quantile_lower"])
    q_upper = float(propensity_config["quantile_upper"])
    thresholds = np.quantile(raw, [q_lower, q_upper], method="linear")
    weights = np.clip(raw, thresholds[0], thresholds[1])
    pooled["propensity_score_symmetric"] = probability
    pooled["iptw_symmetric"] = weights
    columns = dict(experiment["columns"])
    columns["weight"] = "iptw_symmetric"
    client = PlainFederatedCoxClient(
        "POOLED",
        pooled,
        columns=columns,
        covariates=experiment["cox"]["covariates"],
        balance_config=experiment["balance"],
    )
    fitted = _fit_symmetric_cox([client], experiment)
    diagnostics = _balance_and_rmst([client], fitted["event_grid"])
    result = {
        "estimator": "centralized pooled symmetric Efron",
        "propensity_parameters": np.asarray(ps["parameters"]).tolist(),
        "propensity_parameter_names": list(PS_DESIGN_COLUMNS),
        "propensity_iterations": int(ps["iterations"]),
        "global_treatment_prevalence": prevalence,
        "truncation_lower": float(thresholds[0]),
        "truncation_upper": float(thresholds[1]),
        "maximum_weight": float(weights.max()),
        "effective_sample_size": float(weights.sum() ** 2 / np.square(weights).sum()),
        **fitted,
        **diagnostics,
    }
    return result, pooled


def _plain_federated_symmetric(
    frames: Mapping[str, pd.DataFrame],
    experiment: Mapping[str, Any],
    propensity_config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, float]]:
    ps_clients = [
        PlainFederatedIPTWClient(
            center_id,
            frame,
            columns=experiment["columns"],
            covariates=experiment["cox"]["covariates"],
            balance_config=experiment["balance"],
        )
        for center_id, frame in frames.items()
    ]
    ps = fit_plain_federated_propensity(
        ps_clients,
        max_iterations=int(propensity_config["max_iterations"]),
        tolerance=float(propensity_config["optimization_tolerance"]),
    )
    q_lower = float(propensity_config["quantile_lower"])
    q_upper = float(propensity_config["quantile_upper"])
    quantiles = aggregate_linear_quantiles(
        ps_clients,
        quantiles=[q_lower, q_upper],
        sample_size=int(ps["n_total"]),
        search_min=float(propensity_config["secure_rank_search_min"]),
        search_max=float(propensity_config["secure_rank_search_max"]),
        search_iterations=int(propensity_config["secure_rank_search_iterations"]),
    )
    cox_clients = [
        client.finalize_plain_cox_client(
            lower_threshold=quantiles[q_lower],
            upper_threshold=quantiles[q_upper],
            cox_covariates=experiment["cox"]["covariates"],
        )
        for client in ps_clients
    ]
    weights_by_patient: dict[str, float] = {}
    for client in cox_clients:
        for patient_id, weight in zip(
            client._data[experiment["columns"]["patient_id"]].astype(str),  # noqa: SLF001
            client._data["iptw_federated"].astype(float),  # noqa: SLF001
            strict=True,
        ):
            weights_by_patient[patient_id] = float(weight)
    fitted = _fit_symmetric_cox(cox_clients, experiment)
    diagnostics = _balance_and_rmst(cox_clients, fitted["event_grid"])
    result = {
        "estimator": "plain federated symmetric Efron",
        "propensity_parameters": list(ps["parameters"]),
        "propensity_parameter_names": list(ps["parameter_names"]),
        "propensity_iterations": int(ps["iterations"]),
        "global_treatment_prevalence": float(ps["treated_prevalence"]),
        "truncation_lower": float(quantiles[q_lower]),
        "truncation_upper": float(quantiles[q_upper]),
        **fitted,
        **diagnostics,
    }
    return result, weights_by_patient


def _lifelines_external(pooled: pd.DataFrame, experiment: Mapping[str, Any]) -> dict[str, Any]:
    frame = pooled[
        [
            experiment["columns"]["time"],
            experiment["columns"]["event"],
            experiment["columns"]["treatment_numeric"],
            "iptw_symmetric",
        ]
    ].copy()
    time_column = experiment["columns"]["time"]
    treatment_column = experiment["columns"]["treatment_numeric"]
    frame[time_column] = canonicalize_months(frame[time_column].to_numpy(dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = CoxPHFitter()
        fitter.fit(
            frame,
            duration_col=time_column,
            event_col=experiment["columns"]["event"],
            weights_col="iptw_symmetric",
            robust=True,
            formula=treatment_column,
            fit_options={
                "precision": 1.0e-12,
                "r_precision": 1.0e-14,
                "max_steps": 100,
            },
        )
    beta = float(fitter.params_.loc[treatment_column])
    se = float(fitter.standard_errors_.loc[treatment_column])
    return {
        "software": "lifelines 0.30.3",
        "logHR": beta,
        "HR": float(math.exp(beta)),
        "robust_SE": se,
        "CI_lower": float(math.exp(beta - Z_975 * se)),
        "CI_upper": float(math.exp(beta + Z_975 * se)),
        "P_value": float(fitter.summary.loc[treatment_column, "p"]),
        "role": "secondary external-software check only",
    }


def _numeric_comparison(
    centralized: Mapping[str, Any], federated: Mapping[str, Any]
) -> list[dict[str, Any]]:
    tolerances = {
        "logHR": 1.0e-8,
        "HR": 1.0e-8,
        "robust_SE": 1.0e-8,
        "CI_lower": 1.0e-8,
        "CI_upper": 1.0e-8,
        "P_value": 1.0e-8,
    }
    rows = []
    for metric, tolerance in tolerances.items():
        difference = abs(
            float(centralized["cox"][metric]) - float(federated["cox"][metric])
        )
        rows.append(
            {
                "metric": metric,
                "centralized_symmetric": float(centralized["cox"][metric]),
                "plain_federated_symmetric": float(federated["cox"][metric]),
                "absolute_difference": difference,
                "tolerance": tolerance,
                "pass": difference <= tolerance,
            }
        )
    for metric, central_value, federal_value, tolerance in (
        (
            "max_SMD",
            centralized["max_SMD"],
            federated["max_SMD"],
            1.0e-8,
        ),
        (
            "weighted_RMST_difference_24",
            centralized["weighted_RMST"]["24"]["difference_ADC_minus_Chemo"],
            federated["weighted_RMST"]["24"]["difference_ADC_minus_Chemo"],
            1.0e-8,
        ),
    ):
        difference = abs(float(central_value) - float(federal_value))
        rows.append(
            {
                "metric": metric,
                "centralized_symmetric": float(central_value),
                "plain_federated_symmetric": float(federal_value),
                "absolute_difference": difference,
                "tolerance": tolerance,
                "pass": difference <= tolerance,
            }
        )
    return rows


def run(
    experiment_path: str | Path = "config/experiment.yaml",
    lom_config_path: str | Path = "config/lom.yaml",
) -> dict[str, Any]:
    experiment, root = load_experiment_config(experiment_path)
    with Path(lom_config_path).resolve().open("r", encoding="utf-8") as handle:
        propensity_config = yaml.safe_load(handle)["federated_propensity"]
    frames = _load_frames(experiment, root)
    centralized, pooled = _centralized_symmetric(
        frames, experiment, propensity_config
    )
    federated, federal_weights = _plain_federated_symmetric(
        frames, experiment, propensity_config
    )
    patient_column = experiment["columns"]["patient_id"]
    central_weights = dict(
        zip(
            pooled[patient_column].astype(str),
            pooled["iptw_symmetric"].astype(float),
            strict=True,
        )
    )
    weight_difference = max(
        abs(central_weights[key] - federal_weights[key]) for key in central_weights
    )
    ps_difference = float(
        np.max(
            np.abs(
                np.asarray(centralized["propensity_parameters"], dtype=float)
                - np.asarray(federated["propensity_parameters"], dtype=float)
            )
        )
    )
    comparison = _numeric_comparison(centralized, federated)
    external = _lifelines_external(pooled, experiment)
    external_comparison = []
    for metric in ("logHR", "HR", "robust_SE", "CI_lower", "CI_upper", "P_value"):
        external_comparison.append(
            {
                "metric": metric,
                "centralized_symmetric": float(centralized["cox"][metric]),
                "lifelines": float(external[metric]),
                "absolute_difference": abs(
                    float(centralized["cox"][metric]) - float(external[metric])
                ),
            }
        )
    return {
        "analysis": "centralized symmetric reference and external-software check",
        "centralized_symmetric": centralized,
        "plain_federated_symmetric": federated,
        "propensity_coefficient_max_abs_difference": ps_difference,
        "individual_weight_max_abs_difference": float(weight_difference),
        "centralized_vs_plain_comparison": comparison,
        "centralized_vs_plain_all_pass": all(row["pass"] for row in comparison),
        "lifelines_external": external,
        "lifelines_vs_symmetric": external_comparison,
        "convention_note": (
            "The frozen primary estimator uses a symmetric, row-order-invariant "
            "Efron patient score-residual convention. lifelines 0.30.3 is retained "
            "only as a secondary external-software check because its tied-death "
            "score-residual convention depends on row order."
        ),
        "patient_identifiers_written": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="config/experiment.yaml")
    parser.add_argument("--lom-config", default="config/lom.yaml")
    parser.add_argument(
        "--output", default="results/jbi_v2/centralized_symmetric_reference.json"
    )
    args = parser.parse_args()
    payload = run(args.experiment, args.lom_config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Centralized symmetric reference written to: {output.resolve()}")
    print(f"All centralized/plain gates pass: {payload['centralized_vs_plain_all_pass']}")


if __name__ == "__main__":
    main()
