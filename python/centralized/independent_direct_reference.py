"""Independent patient-level pooled validation of the frozen primary estimator.

This module intentionally does not import any federated client, coordinator,
server, risk-set aggregation, or robust-broadcast implementation.  It reads
and pools the four governed center CSV files and evaluates the prespecified
estimators directly from patient rows with NumPy/SciPy formulas.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.special import expit


PS_DESIGN_COLUMNS = [
    "Intercept",
    "C(sex)[T.Male]",
    "C(tumor_grade)[T.Low]",
    "C(t_stage)[T.T3]",
    "C(n_stage)[T.N1]",
    "C(ecog_ps)[T.1]",
    "C(ecog_ps)[T.2]",
    "C(cci_group)[T.CCI_ge2]",
    "C(multi_tumor)[T.Yes]",
    "C(her2_group)[T.IHC1]",
    "C(her2_group)[T.IHC2_3]",
    "C(pdl1_group)[T.CPS_lt1]",
    "age",
    "bmi",
    "egfr",
]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _build_ps_design(data: pd.DataFrame) -> np.ndarray:
    """Reproduce the frozen 15-column PS design without shared code."""
    categorical = {
        "sex": {"Female", "Male"},
        "tumor_grade": {"High", "Low"},
        "t_stage": {"T2", "T3"},
        "n_stage": {"N0", "N1"},
        "ecog_ps": {"0", "1", "2"},
        "cci_group": {"CCI_0_1", "CCI_ge2"},
        "multi_tumor": {"No", "Yes"},
        "her2_group": {"IHC0", "IHC1", "IHC2_3"},
        "pdl1_group": {"CPS_ge1", "CPS_lt1"},
    }
    strings = {name: data[name].astype(str) for name in categorical}
    for name, allowed in categorical.items():
        unexpected = set(strings[name].unique()) - allowed
        if unexpected:
            raise ValueError(f"{name}: unexpected levels {sorted(unexpected)}")
    matrix = np.column_stack(
        [
            np.ones(len(data)),
            strings["sex"].eq("Male"),
            strings["tumor_grade"].eq("Low"),
            strings["t_stage"].eq("T3"),
            strings["n_stage"].eq("N1"),
            strings["ecog_ps"].eq("1"),
            strings["ecog_ps"].eq("2"),
            strings["cci_group"].eq("CCI_ge2"),
            strings["multi_tumor"].eq("Yes"),
            strings["her2_group"].eq("IHC1"),
            strings["her2_group"].eq("IHC2_3"),
            strings["pdl1_group"].eq("CPS_lt1"),
            pd.to_numeric(data["age"], errors="raise"),
            pd.to_numeric(data["bmi"], errors="raise"),
            pd.to_numeric(data["egfr"], errors="raise"),
        ]
    ).astype(float)
    if matrix.shape != (len(data), len(PS_DESIGN_COLUMNS)):
        raise AssertionError("Independent PS design has the wrong shape.")
    if not np.isfinite(matrix).all():
        raise ValueError("Independent PS design contains non-finite values.")
    return matrix


def _fit_logistic(
    design: np.ndarray,
    treatment: np.ndarray,
    *,
    max_iterations: int,
    tolerance: float,
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    theta = np.zeros(design.shape[1], dtype=float)
    history: list[dict[str, float | int]] = []
    for iteration in range(1, max_iterations + 1):
        probability = expit(design @ theta)
        gradient = design.T @ (treatment - probability)
        information = design.T @ (
            (probability * (1.0 - probability))[:, None] * design
        )
        information = (information + information.T) / 2.0
        delta = np.linalg.solve(information, gradient)
        theta += delta
        history.append(
            {
                "iteration": iteration,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "max_abs_delta": float(np.max(np.abs(delta))),
            }
        )
        if np.max(np.abs(delta)) <= tolerance:
            return theta, history
    raise RuntimeError("Independent direct logistic PS did not converge.")


def _cox_components(
    beta: np.ndarray,
    x: np.ndarray,
    time_ticks: np.ndarray,
    event: np.ndarray,
    weight: np.ndarray,
    event_ticks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, np.ndarray]]:
    p = x.shape[1]
    eta = x @ beta
    partial_hazard = np.exp(eta)
    score = np.zeros(p)
    information = np.zeros((p, p))
    log_likelihood = 0.0
    death_counts = np.zeros(len(event_ticks), dtype=int)
    s0 = np.zeros(len(event_ticks))
    s1 = np.zeros((len(event_ticks), p))
    s2 = np.zeros((len(event_ticks), p, p))
    tie_s0 = np.zeros(len(event_ticks))
    tie_s1 = np.zeros((len(event_ticks), p))
    tie_s2 = np.zeros((len(event_ticks), p, p))
    e0 = np.zeros(len(event_ticks))
    e1 = np.zeros((len(event_ticks), p))

    for index, tick in enumerate(event_ticks):
        risk = time_ticks >= tick
        deaths = (time_ticks == tick) & (event == 1)
        death_counts[index] = int(deaths.sum())
        risk_factor = weight[risk] * partial_hazard[risk]
        death_factor = weight[deaths] * partial_hazard[deaths]
        s0[index] = risk_factor.sum()
        s1[index] = (risk_factor[:, None] * x[risk]).sum(axis=0)
        s2[index] = np.einsum("i,ij,ik->jk", risk_factor, x[risk], x[risk])
        tie_s0[index] = death_factor.sum()
        tie_s1[index] = (death_factor[:, None] * x[deaths]).sum(axis=0)
        tie_s2[index] = np.einsum(
            "i,ij,ik->jk", death_factor, x[deaths], x[deaths]
        )
        e0[index] = weight[deaths].sum()
        e1[index] = (weight[deaths, None] * x[deaths]).sum(axis=0)

        death_count = death_counts[index]
        average_weight = e0[index] / death_count
        score += e1[index]
        log_likelihood += float(e1[index] @ beta)
        for subevent in range(death_count):
            fraction = subevent / death_count
            denominator = s0[index] - fraction * tie_s0[index]
            numerator = s1[index] - fraction * tie_s1[index]
            second = s2[index] - fraction * tie_s2[index]
            if denominator <= 0:
                raise FloatingPointError("Non-positive direct Cox denominator.")
            mean = numerator / denominator
            score -= average_weight * mean
            information += average_weight * (
                second / denominator - np.outer(mean, mean)
            )
            log_likelihood -= average_weight * math.log(denominator)
    arrays = {
        "death_counts": death_counts,
        "s0": s0,
        "s1": s1,
        "s2": s2,
        "tie_s0": tie_s0,
        "tie_s1": tie_s1,
        "tie_s2": tie_s2,
        "e0": e0,
        "e1": e1,
    }
    return score, information, float(log_likelihood), arrays


def _symmetric_meat(
    beta: np.ndarray,
    x: np.ndarray,
    time_ticks: np.ndarray,
    event: np.ndarray,
    weight: np.ndarray,
    event_ticks: np.ndarray,
    arrays: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    p = x.shape[1]
    full_h0 = np.zeros(len(event_ticks))
    full_h1 = np.zeros((len(event_ticks), p))
    death_h0 = np.zeros(len(event_ticks))
    death_h1 = np.zeros((len(event_ticks), p))
    event_mean = np.zeros((len(event_ticks), p))

    for index, death_count_value in enumerate(arrays["death_counts"]):
        death_count = int(death_count_value)
        average_weight = arrays["e0"][index] / death_count
        for subevent in range(death_count):
            fraction = subevent / death_count
            denominator = arrays["s0"][index] - fraction * arrays["tie_s0"][index]
            numerator = arrays["s1"][index] - fraction * arrays["tie_s1"][index]
            mean = numerator / denominator
            h0 = average_weight / denominator
            h1 = h0 * mean
            full_h0[index] += h0
            full_h1[index] += h1
            death_h0[index] += (1.0 - fraction) * h0
            death_h1[index] += (1.0 - fraction) * h1
            event_mean[index] += mean / death_count

    cumulative_h0 = np.cumsum(full_h0)
    cumulative_h1 = np.cumsum(full_h1, axis=0)
    residuals = np.zeros((len(x), p))
    for row, (xi, tick, status, wi) in enumerate(
        zip(x, time_ticks, event, weight, strict=True)
    ):
        last = int(np.searchsorted(event_ticks, tick, side="right") - 1)
        h0 = 0.0 if last < 0 else float(cumulative_h0[last])
        h1 = np.zeros(p) if last < 0 else cumulative_h1[last].copy()
        mean = np.zeros(p)
        if status:
            death_index = int(np.searchsorted(event_ticks, tick, side="left"))
            h0 += death_h0[death_index] - full_h0[death_index]
            h1 += death_h1[death_index] - full_h1[death_index]
            mean = event_mean[death_index]
        residuals[row] = wi * (
            -math.exp(float(xi @ beta)) * (xi * h0 - h1)
            + status * (xi - mean)
        )
    return residuals.T @ residuals, residuals


def _fit_cox(
    x: np.ndarray,
    time_ticks: np.ndarray,
    event: np.ndarray,
    weight: np.ndarray,
    *,
    max_iterations: int,
    tolerance: float,
) -> dict[str, Any]:
    event_ticks = np.unique(time_ticks[event == 1])
    beta = np.zeros(x.shape[1])
    history: list[dict[str, float | int]] = []
    converged = False
    for iteration in range(1, max_iterations + 1):
        score, information, log_likelihood, _ = _cox_components(
            beta, x, time_ticks, event, weight, event_ticks
        )
        delta = np.linalg.solve(information, score)
        beta += delta
        history.append(
            {
                "iteration": iteration,
                "log_likelihood": log_likelihood,
                "score_norm": float(np.linalg.norm(score)),
                "max_abs_delta": float(np.max(np.abs(delta))),
            }
        )
        if np.max(np.abs(delta)) <= tolerance:
            converged = True
            break
    score, information, log_likelihood, arrays = _cox_components(
        beta, x, time_ticks, event, weight, event_ticks
    )
    meat, residuals = _symmetric_meat(
        beta, x, time_ticks, event, weight, event_ticks, arrays
    )
    naive_covariance = np.linalg.inv(information)
    covariance = naive_covariance @ meat @ naive_covariance
    se = np.sqrt(np.diag(covariance))
    z = beta / se
    critical = stats.norm.ppf(0.975)
    return {
        "converged": converged,
        "iterations": len(history),
        "beta": beta.tolist(),
        "HR": np.exp(beta).tolist(),
        "robust_SE": se.tolist(),
        "CI_lower": np.exp(beta - critical * se).tolist(),
        "CI_upper": np.exp(beta + critical * se).tolist(),
        "P_value": (2.0 * stats.norm.sf(np.abs(z))).tolist(),
        "naive_SE": np.sqrt(np.diag(naive_covariance)).tolist(),
        "score": score.tolist(),
        "information": information.tolist(),
        "sandwich_meat": meat.tolist(),
        "robust_covariance": covariance.tolist(),
        "log_likelihood": log_likelihood,
        "event_grid_months": (event_ticks.astype(float) / 100.0).tolist(),
        "patient_score_residual_sum": residuals.sum(axis=0).tolist(),
        "history": history,
    }


def _weighted_mean_variance(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    mean = float(np.sum(weights * values) / np.sum(weights))
    variance = float(max(np.sum(weights * np.square(values)) / np.sum(weights) - mean**2, 0.0))
    return mean, variance


def _balance(
    data: pd.DataFrame,
    treatment: np.ndarray,
    weight: np.ndarray,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, column in config["continuous"].items():
        values = pd.to_numeric(data[column], errors="raise").to_numpy(float)
        mean0, var0 = _weighted_mean_variance(values[treatment == 0], weight[treatment == 0])
        mean1, var1 = _weighted_mean_variance(values[treatment == 1], weight[treatment == 1])
        denominator = math.sqrt((var1 + var0) / 2.0)
        smd = 0.0 if denominator == 0 else abs((mean1 - mean0) / denominator)
        rows.append({"variable": label, "type": "continuous", "SMD_after_IPTW": smd})
    for label, definition in config["binary"].items():
        positive = data[definition["column"]].astype(str).eq(str(definition["positive"])).to_numpy(float)
        p0, _ = _weighted_mean_variance(positive[treatment == 0], weight[treatment == 0])
        p1, _ = _weighted_mean_variance(positive[treatment == 1], weight[treatment == 1])
        pooled = (p1 * (1.0 - p1) + p0 * (1.0 - p0)) / 2.0
        smd = 0.0 if pooled <= 0 else abs((p1 - p0) / math.sqrt(pooled))
        rows.append({"variable": label, "type": "binary", "SMD_after_IPTW": smd})
    for label, column in config["multicategory"].items():
        values = data[column].astype(str)
        levels = sorted(values.unique())
        proportions: dict[int, np.ndarray] = {}
        for group in (0, 1):
            mask = treatment == group
            total = weight[mask].sum()
            proportions[group] = np.asarray(
                [weight[mask & values.eq(level).to_numpy()].sum() / total for level in levels]
            )
        difference = proportions[1] - proportions[0]
        covariance1 = np.diag(proportions[1]) - np.outer(proportions[1], proportions[1])
        covariance0 = np.diag(proportions[0]) - np.outer(proportions[0], proportions[0])
        pooled = (covariance1 + covariance0) / 2.0
        smd = float(np.sqrt(difference @ np.linalg.pinv(pooled) @ difference))
        rows.append(
            {
                "variable": label,
                "type": "multicategory_gSMD",
                "levels": levels,
                "SMD_after_IPTW": smd,
            }
        )
    return rows


def _weighted_survival(
    treatment: np.ndarray,
    time_ticks: np.ndarray,
    event: np.ndarray,
    weight: np.ndarray,
    event_ticks: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    profile: list[dict[str, Any]] = []
    group_arrays: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for group in (1, 0):
        mask = treatment == group
        risk = np.asarray([weight[mask & (time_ticks >= tick)].sum() for tick in event_ticks])
        risk_sq = np.asarray([np.square(weight[mask & (time_ticks >= tick)]).sum() for tick in event_ticks])
        deaths = np.asarray([weight[mask & (time_ticks == tick) & (event == 1)].sum() for tick in event_ticks])
        group_arrays[group] = (risk, risk_sq, deaths)
        survival = 1.0
        for tick, at_risk, at_risk_sq, death_weight in zip(event_ticks, risk, risk_sq, deaths, strict=True):
            if at_risk > 0:
                survival *= 1.0 - death_weight / at_risk
            profile.append(
                {
                    "group": "ADC-Immuno" if group == 1 else "Chemo-Immuno",
                    "time_months": float(tick / 100.0),
                    "weighted_at_risk": float(at_risk),
                    "weighted_at_risk_squared": float(at_risk_sq),
                    "weighted_events": float(death_weight),
                    "survival": float(survival),
                }
            )

    rmst: dict[str, Any] = {}
    for tau in (12.0, 18.0, 24.0):
        values: dict[int, float] = {}
        survival_at_tau: dict[int, float] = {}
        for group in (1, 0):
            risk, _, deaths = group_arrays[group]
            survival = 1.0
            last = 0.0
            area = 0.0
            for tick, at_risk, death_weight in zip(event_ticks, risk, deaths, strict=True):
                time = float(tick / 100.0)
                if time > tau:
                    break
                area += survival * (time - last)
                if at_risk > 0:
                    survival *= 1.0 - death_weight / at_risk
                last = time
            area += survival * max(tau - last, 0.0)
            values[group] = float(area)
            survival_at_tau[group] = float(survival)
        rmst[str(int(tau))] = {
            "ADC": values[1],
            "Chemo": values[0],
            "difference_ADC_minus_Chemo": values[1] - values[0],
            "survival_ADC": survival_at_tau[1],
            "survival_Chemo": survival_at_tau[0],
        }
    return profile, rmst


def run(
    experiment_path: str | Path = "config/experiment.yaml",
    lom_config_path: str | Path = "config/lom.yaml",
) -> dict[str, Any]:
    experiment_file = Path(experiment_path).resolve()
    root = experiment_file.parent.parent
    experiment = _load_yaml(experiment_file)
    propensity_config = _load_yaml(Path(lom_config_path).resolve())["federated_propensity"]
    frames = [
        pd.read_csv(_resolve(root, relative), encoding="utf-8-sig")
        for relative in experiment["paths"]["center_files"].values()
    ]
    data = pd.concat(frames, ignore_index=True).copy()
    treatment = pd.to_numeric(data[experiment["columns"]["treatment_numeric"]], errors="raise").to_numpy(int)
    design = _build_ps_design(data)
    theta, ps_history = _fit_logistic(
        design,
        treatment,
        max_iterations=int(propensity_config["max_iterations"]),
        tolerance=float(propensity_config["optimization_tolerance"]),
    )
    propensity = expit(design @ theta)
    prevalence = float(treatment.mean())
    raw_weight = np.where(
        treatment == 1,
        prevalence / propensity,
        (1.0 - prevalence) / (1.0 - propensity),
    )
    q01, q99 = np.quantile(raw_weight, [0.01, 0.99], method="linear")
    weight = np.clip(raw_weight, q01, q99)
    time_ticks = np.rint(
        pd.to_numeric(data[experiment["columns"]["time"]], errors="raise").to_numpy(float) * 100.0
    ).astype(np.int64)
    event = pd.to_numeric(data[experiment["columns"]["event"]], errors="raise").to_numpy(int)
    cox_x = data[experiment["cox"]["covariates"]].to_numpy(float)
    cox = _fit_cox(
        cox_x,
        time_ticks,
        event,
        weight,
        max_iterations=int(experiment["cox"]["max_iter"]),
        tolerance=float(experiment["cox"]["tolerance"]),
    )
    balance = _balance(data, treatment, weight, experiment["balance"])
    event_ticks = np.asarray(np.rint(np.asarray(cox["event_grid_months"]) * 100.0), dtype=np.int64)
    survival, rmst = _weighted_survival(treatment, time_ticks, event, weight, event_ticks)

    reference_ps = pd.to_numeric(data["propensity_score"], errors="raise").to_numpy(float)
    reference_raw = pd.to_numeric(data["iptw_stabilized_raw"], errors="raise").to_numpy(float)
    reference_weight = pd.to_numeric(data["iptw"], errors="raise").to_numpy(float)
    return {
        "analysis": "independent direct patient-level pooled reference",
        "independence_boundary": {
            "imports_federated_client": False,
            "imports_federated_server": False,
            "imports_federated_coordinator": False,
            "uses_patient_level_direct_formulas": True,
        },
        "n_total": int(len(data)),
        "events_total": int(event.sum()),
        "n_adc": int(treatment.sum()),
        "n_chemo": int((treatment == 0).sum()),
        "propensity": {
            "parameter_names": PS_DESIGN_COLUMNS,
            "parameters": theta.tolist(),
            "iterations": len(ps_history),
            "history": ps_history,
            "treated_prevalence": prevalence,
            "individual_ps_min": float(propensity.min()),
            "individual_ps_max": float(propensity.max()),
            "raw_weight_min": float(raw_weight.min()),
            "raw_weight_max": float(raw_weight.max()),
            "truncated_weight_min": float(weight.min()),
            "truncated_weight_max": float(weight.max()),
            "q01_type7": float(q01),
            "q99_type7": float(q99),
            "max_abs_individual_ps_vs_governed_reference": float(np.max(np.abs(propensity - reference_ps))),
            "max_abs_raw_weight_vs_governed_reference": float(np.max(np.abs(raw_weight - reference_raw))),
            "max_abs_truncated_weight_vs_governed_reference": float(np.max(np.abs(weight - reference_weight))),
        },
        "canonical_time": {
            "unit_months": 0.01,
            "rule": "numpy.rint(months * 100) to int64 ticks",
            "minimum_tick": int(time_ticks.min()),
            "maximum_tick": int(time_ticks.max()),
        },
        "cox": cox,
        "balance_profile": balance,
        "max_SMD": float(max(row["SMD_after_IPTW"] for row in balance)),
        "weighted_survival_profile": survival,
        "weighted_RMST": rmst,
        "patient_identifiers_written": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="config/experiment.yaml")
    parser.add_argument("--lom-config", default="config/lom.yaml")
    parser.add_argument("--output", default="results/jbi_v3/independent_direct_reference.json")
    args = parser.parse_args()
    payload = run(args.experiment, args.lom_config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Independent direct pooled reference written to: {output.resolve()}")


if __name__ == "__main__":
    main()
