"""Recompute the manuscript clinical sensitivity models in Supplementary Table S3C."""
import math
import json

import numpy as np
import pandas as pd
from scipy.special import expit


CENTERS = ("C1", "C2", "C3", "C4")
PRIMARY = "Primary IPTW"
CENTER_IPTW = "Center-adjusted IPTW"
OVERLAP = "Center-adjusted overlap weights"
QUANTILES = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1]
QUANTILE_NAMES = ["min", "p10", "p25", "median", "p75", "p90", "max"]


def read_study(freeze_root):
    from centralized import independent_direct_reference
    from paper_reference import frames_from, verify_bundle
    from paper_settings import CONFIG, PS

    verify_bundle(freeze_root)
    centers = freeze_root / "03_private_input_data/governed_center_partitions"
    data = pd.concat(list(frames_from(centers).values()), ignore_index=True)
    reference = independent_direct_reference
    config, ps_config = CONFIG, PS
    locked = json.loads((freeze_root /
        "04_frozen_results/primary_analysis/independent_direct_reference.json").read_text(encoding="utf-8"))
    expected = config["validation"]["expected"]
    observed = (len(data), int(data.bi_efs_event.sum()), int(data.trt_adc.sum()))
    if observed != (expected["n_total"], expected["events_total"], expected["n_adc"]):
        raise ValueError(f"Frozen cohort counts do not match: {observed}.")
    if data.patient_id.duplicated().any() or data[["trt_adc", "bi_efs_time", "bi_efs_event"]].isna().any().any():
        raise ValueError("Duplicate patient or missing analysis outcome/exposure.")
    if set(data.trt_adc) != {0, 1} or set(data.bi_efs_event) != {0, 1}:
        raise ValueError("Expected binary treatment and event indicators.")
    return reference, data, config, ps_config, locked


def fit_ps(reference, design, treatment, config):
    coefficients, history = reference._fit_logistic(
        design, treatment, max_iterations=config["max_iterations"], tolerance=config["optimization_tolerance"]
    )
    propensity = expit(design @ coefficients)
    if not np.all((propensity > 0) & (propensity < 1)):
        raise ValueError("Invalid propensity score or complete separation.")
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Propensity design is rank deficient.")
    return propensity, len(history)


def make_weights(treatment, ps, method, ps_config):
    if method == OVERLAP:
        weights = np.where(treatment == 1, 1 - ps, ps)
        return weights, weights, (None, None)
    prevalence = np.mean(treatment)
    raw = np.where(treatment == 1, prevalence / ps, (1 - prevalence) / (1 - ps))
    lower, upper = np.quantile(raw, [ps_config["quantile_lower"], ps_config["quantile_upper"]], method="linear")
    return np.clip(raw, lower, upper), raw, (float(lower), float(upper))


def ess(weights):
    return float(np.sum(weights) ** 2 / np.sum(weights ** 2))


def summarise_weighting(method, reference, config, data, treatment, ticks, event, ps, ps_iterations, weights, cutoffs):
    cox_cfg = config["cox"]
    cox = reference._fit_cox(
        data[cox_cfg["covariates"]].to_numpy(float), ticks, event, weights,
        max_iterations=cox_cfg["max_iter"], tolerance=cox_cfg["tolerance"]
    )
    if not cox["converged"]:
        raise RuntimeError(f"Cox model did not converge for {method}.")
    _, rmst = reference._weighted_survival(treatment, ticks, event, weights, np.unique(ticks[event == 1]))
    bal_cfg = {**config["balance"], "multicategory": {**config["balance"]["multicategory"], "Center": "center_id"}}
    balance = reference._balance(data, treatment, weights, bal_cfg)
    diagnostics = [{"analysis": method, "variable": row["variable"], "statistic": row["type"],
                    "absolute_smd": row["SMD_after_IPTW"]} for row in balance]
    clinical_rows = [r for r in diagnostics if r["variable"] != "Center"]
    center_row = next(r for r in diagnostics if r["variable"] == "Center")
    summary = {
        "analysis": method, "n": len(data), "events": int(event.sum()), "ps_iterations": ps_iterations,
        "cox_iterations": cox["iterations"], "log_hr": cox["beta"][0], "hr": cox["HR"][0],
        "robust_se_log_hr": cox["robust_SE"][0], "hr_lower_95": cox["CI_lower"][0],
        "hr_upper_95": cox["CI_upper"][0], "p_value": cox["P_value"][0],
        "rmst24_adc_months": rmst["24"]["ADC"], "rmst24_chemo_months": rmst["24"]["Chemo"],
        "rmst24_adc_minus_chemo_months": rmst["24"]["difference_ADC_minus_Chemo"],
        "ess": ess(weights), "ess_adc": ess(weights[treatment == 1]), "ess_chemo": ess(weights[treatment == 0]),
        "max_clinical_smd": max(r["absolute_smd"] for r in clinical_rows), "center_gsmd": center_row["absolute_smd"],
        "iptw_lower_cutoff": cutoffs[0], "iptw_upper_cutoff": cutoffs[1],
        "min_final_weight": float(min(weights)), "max_final_weight": float(max(weights))
    }
    if not all(np.isfinite(x) for x in summary.values() if isinstance(x, (float, int))):
        raise ValueError(f"Non-finite summary for {method}.")
    supports = []
    for center in ("Overall", *CENTERS):
        site = np.ones(len(data), dtype=bool) if center == "Overall" else data.center_id.eq(center).to_numpy()
        for arm, label in [(1, "ADC"), (0, "Chemo")]:
            mask = site & (treatment == arm)
            at_risk = mask & (ticks >= 2400)
            supports.append({
                "analysis": method, "center": center, "treatment": label, "n": int(mask.sum()),
                "events": int(event[mask].sum()), "sum_weight": float(weights[mask].sum()), "ess": ess(weights[mask]),
                "n_at_risk_24": int(at_risk.sum()),
                "ess_at_risk_24": ess(weights[at_risk]) if at_risk.any() else 0.0,
                **dict(zip(("ps_" + s for s in QUANTILE_NAMES), np.quantile(ps[mask], QUANTILES), strict=True)),
                **dict(zip(("final_weight_" + s for s in QUANTILE_NAMES), np.quantile(weights[mask], QUANTILES), strict=True)),
            })
    return summary, diagnostics, supports


def validate_primary(data, summary, ps, raw, weight, locked, tolerance):
    cox = locked["cox"]
    comparisons = {
        "individual_ps_max_abs_difference": np.max(np.abs(ps - data.propensity_score.to_numpy())),
        "individual_raw_weight_max_abs_difference": np.max(np.abs(raw - data.iptw_stabilized_raw.to_numpy())),
        "individual_final_weight_max_abs_difference": np.max(np.abs(weight - data.iptw.to_numpy())),
        "log_hr_abs_difference": abs(summary["log_hr"] - cox["beta"][0]),
        "hr_abs_difference": abs(summary["hr"] - cox["HR"][0]),
        "se_abs_difference": abs(summary["robust_se_log_hr"] - cox["robust_SE"][0]),
        "lower_ci_abs_difference": abs(summary["hr_lower_95"] - cox["CI_lower"][0]),
        "upper_ci_abs_difference": abs(summary["hr_upper_95"] - cox["CI_upper"][0]),
        "p_abs_difference": abs(summary["p_value"] - cox["P_value"][0]),
        "rmst24_adc_abs_difference": abs(summary["rmst24_adc_months"] - locked["weighted_RMST"]["24"]["ADC"]),
        "rmst24_chemo_abs_difference": abs(summary["rmst24_chemo_months"] - locked["weighted_RMST"]["24"]["Chemo"]),
        "rmst24_difference_abs_difference": abs(summary["rmst24_adc_minus_chemo_months"] - locked["weighted_RMST"]["24"]["difference_ADC_minus_Chemo"]),
        "max_clinical_smd_abs_difference": abs(summary["max_clinical_smd"] - locked["max_SMD"]),
    }
    if not all(np.isfinite(v) and v < tolerance for v in comparisons.values()):
        raise ValueError(f"Primary reproduction gate failed: {comparisons}")
    return {"strict_absolute_tolerance": tolerance, "passed": True, **comparisons}


def run(study, output):
    ref, data, config, ps_config, locked = study
    design = ref._build_ps_design(data)
    treatment = data.trt_adc.to_numpy(int)
    ticks = np.rint(data.bi_efs_time.to_numpy(float) * 100).astype(np.int64)
    event = data.bi_efs_event.to_numpy(int)
    ps, iterations = fit_ps(ref, design, treatment, ps_config)
    weight, raw, cutoffs = make_weights(treatment, ps, PRIMARY, ps_config)
    summary, balance, support = summarise_weighting(PRIMARY, ref, config, data, treatment, ticks, event, ps, iterations, weight, cutoffs)
    gate = validate_primary(data, summary, ps, raw, weight, locked, config["validation"]["strict_abs_diff"])
    primary_weights = weight
    rows = [summary]
    center_columns = [data.center_id.eq(c).to_numpy(float) for c in CENTERS[1:]]
    center_design = np.column_stack([design, *center_columns])
    ps_center, n_iter = fit_ps(ref, center_design, treatment, ps_config)
    for method in (CENTER_IPTW, OVERLAP):
        weight, _, cutoffs = make_weights(treatment, ps_center, method, ps_config)
        summary, more_balance, more_support = summarise_weighting(
            method, ref, config, data, treatment, ticks, event, ps_center, n_iter, weight, cutoffs
        )
        rows.append(summary)
        balance.extend(more_balance)
        support.extend(more_support)
    output.mkdir(parents=True, exist_ok=True)
    (output / "primary_validation.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(balance).to_csv(output / "balance.csv", index=False)
    pd.DataFrame(support).to_csv(output / "overlap_and_followup.csv", index=False)
    age_fit = ref._fit_cox(
        data[["trt_adc", "age"]].to_numpy(float), ticks, event,
        primary_weights,
        max_iterations=config["cox"]["max_iter"], tolerance=config["cox"]["tolerance"],
    )
    if not age_fit["converged"]:
        raise RuntimeError("Age-adjusted Cox model did not converge")
    age_evalues = {
        "age_adjusted_treatment_hr": float(age_fit["HR"][0]),
        "age_adjusted_robust_ci": [float(age_fit[k][0]) for k in ("CI_lower", "CI_upper")],
        "primary_hr_E_value_common_outcome": evalue_common_outcome(rows[0]["hr"]),
        "primary_upper_HR_limit_E_value_common_outcome": evalue_common_outcome(rows[0]["hr_upper_95"]),
    }
    (output / "age_evalues.json").write_text(json.dumps(age_evalues, indent=2) + "\n", encoding="utf-8")
    return rows, age_evalues


def evalue_common_outcome(hr):
    # HR-to-RR approximation for a nonrare outcome; use the inverse for a protective HR.
    hr = max(hr, 1 / hr)
    rr = (1 - 0.5 ** math.sqrt(hr)) / (1 - 0.5 ** math.sqrt(1 / hr))
    return rr + math.sqrt(rr * (rr - 1))

