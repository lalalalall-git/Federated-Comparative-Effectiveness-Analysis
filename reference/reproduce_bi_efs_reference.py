# -*- coding: utf-8 -*-
"""
Reproduce centralized BI-EFS reference results for the MIBC federated-analysis project.

Input:
  An Excel workbook with a sheet named "主要分析队列" containing the de-identified
  223-patient primary comparative cohort.

Required columns:
  patient_id, center_id, treatment_group, age, sex, bmi, tumor_grade, t_stage, n_stage,
  egfr, ecog_ps, cci_group, multi_tumor, her2_group, pdl1_group,
  bi_efs_time, bi_efs_event, bi_efs_event_type

Outputs:
  1) bi_efs_reference_outputs_python.xlsx
  2) center_C1.csv ... center_C4.csv for simulated cross-silo/federated experiments
  3) Console summary with rounded manuscript-style values and high-precision values.

Dependencies:
  pip install pandas numpy scipy statsmodels lifelines openpyxl

Notes:
  - Chemo-Immuno is coded as the reference group; ADC-Immuno is coded as 1.
  - Cox models are fitted using Efron ties via lifelines.CoxPHFitter.
  - IPTW propensity scores use all baseline variables listed in Table 1.
  - Stabilized weights are truncated at the 1st and 99th percentiles.
  - Weighted Cox models use robust standard errors.
  - RMST variance uses the Greenwood-based plug-in estimator for Kaplan-Meier RMST.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, KaplanMeierFitter

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EXPECTED = {
    "n_total": 223,
    "n_adc": 140,
    "n_chemo": 83,
    "events_total": 79,
    "events_adc": 40,
    "events_chemo": 39,
    "unadjusted_hr": 0.566,
    "multivariable_hr": 0.520,
    "iptw_hr": 0.556,
    "iptw_age_hr": 0.557,
    "rmst_diff_24": 3.65,
}

# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def require_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize data types and create model-ready indicator variables."""
    df = df.copy()

    # Remove accidental leading/trailing spaces in strings.
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()

    # Treatment coding: 1 = ADC-Immuno, 0 = Chemo-Immuno.
    df["trt_adc"] = (df["treatment_group"] == "ADC-Immuno").astype(int)

    # Model covariates matching the manuscript multivariable Cox model.
    df["pdl1_ge1"] = (df["pdl1_group"] == "CPS_ge1").astype(int)
    df["her2_ihc1"] = (df["her2_group"] == "IHC1").astype(int)
    df["her2_ihc2_3"] = (df["her2_group"] == "IHC2_3").astype(int)
    df["t3"] = (df["t_stage"] == "T3").astype(int)
    df["n1"] = (df["n_stage"] == "N1").astype(int)

    # Ensure numeric columns are numeric.
    numeric_cols = ["age", "bmi", "egfr", "ecog_ps", "bi_efs_time", "bi_efs_event"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="raise")

    return df


def cox_fit(df: pd.DataFrame, covariates: list[str], weights_col: str | None = None,
            robust: bool = False, label: str = "") -> tuple[pd.DataFrame, CoxPHFitter]:
    """Fit Cox PH model and return a tidy table."""
    use_cols = ["bi_efs_time", "bi_efs_event"] + covariates
    if weights_col is not None:
        use_cols.append(weights_col)

    d = df[use_cols].copy()
    cph = CoxPHFitter()
    cph.fit(
        d,
        duration_col="bi_efs_time",
        event_col="bi_efs_event",
        weights_col=weights_col,
        robust=robust,
        formula=" + ".join(covariates),
    )

    s = cph.summary.reset_index().rename(columns={"covariate": "variable"})
    out = pd.DataFrame({
        "analysis": label,
        "variable": s["variable"],
        "logHR": s["coef"],
        "SE": s["se(coef)"],
        "HR": s["exp(coef)"],
        "CI_lower": s["exp(coef) lower 95%"],
        "CI_upper": s["exp(coef) upper 95%"],
        "p_value": s["p"],
    })
    return out, cph


def estimate_iptw(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Estimate propensity scores and stabilized IPTW weights."""
    df = df.copy()
    ps_formula = (
        "trt_adc ~ age + bmi + egfr + C(sex) + C(tumor_grade) + C(t_stage) + "
        "C(n_stage) + C(ecog_ps) + C(cci_group) + C(multi_tumor) + "
        "C(her2_group) + C(pdl1_group)"
    )
    ps_model = smf.glm(ps_formula, data=df, family=sm.families.Binomial()).fit()
    df["propensity_score"] = ps_model.predict(df)

    p_treated = df["trt_adc"].mean()
    df["iptw_stabilized_raw"] = np.where(
        df["trt_adc"] == 1,
        p_treated / df["propensity_score"],
        (1.0 - p_treated) / (1.0 - df["propensity_score"]),
    )
    q01, q99 = np.quantile(df["iptw_stabilized_raw"], [0.01, 0.99])
    df["iptw"] = df["iptw_stabilized_raw"].clip(q01, q99)

    info = {
        "p_treated": p_treated,
        "weight_q01": q01,
        "weight_q99": q99,
        "raw_weight_min": df["iptw_stabilized_raw"].min(),
        "raw_weight_max": df["iptw_stabilized_raw"].max(),
        "truncated_weight_min": df["iptw"].min(),
        "truncated_weight_max": df["iptw"].max(),
        "raw_weight_mean": df["iptw_stabilized_raw"].mean(),
        "truncated_weight_mean": df["iptw"].mean(),
    }
    return df, info


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * x) / np.sum(w))


def weighted_var(x: np.ndarray, w: np.ndarray) -> float:
    m = weighted_mean(x, w)
    return float(np.sum(w * (x - m) ** 2) / np.sum(w))


def smd_continuous(x: np.ndarray, t: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        w = np.ones_like(x, dtype=float)
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=int)
    w = np.asarray(w, dtype=float)
    m1 = weighted_mean(x[t == 1], w[t == 1])
    m0 = weighted_mean(x[t == 0], w[t == 0])
    v1 = weighted_var(x[t == 1], w[t == 1])
    v0 = weighted_var(x[t == 0], w[t == 0])
    return abs((m1 - m0) / np.sqrt((v1 + v0) / 2.0))


def smd_binary(x: np.ndarray, t: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        w = np.ones_like(x, dtype=float)
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=int)
    w = np.asarray(w, dtype=float)
    p1 = weighted_mean(x[t == 1], w[t == 1])
    p0 = weighted_mean(x[t == 0], w[t == 0])
    pooled = (p1 * (1 - p1) + p0 * (1 - p0)) / 2.0
    if pooled <= 0:
        return 0.0
    return abs((p1 - p0) / np.sqrt(pooled))


def smd_multicategory(values: np.ndarray, t: np.ndarray, w: np.ndarray | None = None,
                      categories: list | None = None) -> float:
    """Generalized SMD for a multi-level categorical variable.

    This matches the common TableOne-style Mahalanobis/generalized SMD:
    sqrt((p1-p0)' * S_pooled^{-1} * (p1-p0)), where S_pooled is the
    average multinomial covariance matrix.
    """
    values = np.asarray(values)
    t = np.asarray(t, dtype=int)
    if w is None:
        w = np.ones(len(values), dtype=float)
    else:
        w = np.asarray(w, dtype=float)
    if categories is None:
        categories = sorted(pd.unique(values).tolist())

    def props(v, ww):
        return np.array([ww[v == cat].sum() / ww.sum() for cat in categories], dtype=float)

    p1 = props(values[t == 1], w[t == 1])
    p0 = props(values[t == 0], w[t == 0])
    d = p1 - p0
    cov1 = np.diag(p1) - np.outer(p1, p1)
    cov0 = np.diag(p0) - np.outer(p0, p0)
    pooled = (cov1 + cov0) / 2.0
    return float(np.sqrt(d @ np.linalg.pinv(pooled) @ d))


def compute_smd_table(df: pd.DataFrame) -> pd.DataFrame:
    t = df["trt_adc"].to_numpy()
    w = df["iptw"].to_numpy()
    rows = []

    continuous = [
        ("Age", "age"),
        ("BMI", "bmi"),
        ("eGFR", "egfr"),
    ]
    binary = [
        ("Sex", "sex", "Male"),
        ("Tumor grade", "tumor_grade", "High"),
        ("T stage", "t_stage", "T3"),
        ("N stage", "n_stage", "N1"),
        ("CCI", "cci_group", "CCI_ge2"),
        ("Multifocal tumor", "multi_tumor", "Yes"),
        ("PD-L1 status", "pdl1_group", "CPS_ge1"),
    ]
    multicat = [
        ("ECOG PS", "ecog_ps"),
        ("HER2 status", "her2_group"),
    ]

    for name, col in continuous:
        rows.append({
            "variable": name,
            "SMD_before_IPTW": smd_continuous(df[col].to_numpy(), t),
            "SMD_after_IPTW": smd_continuous(df[col].to_numpy(), t, w),
        })
    for name, col, level in binary:
        x = (df[col] == level).astype(int).to_numpy()
        rows.append({
            "variable": name,
            "SMD_before_IPTW": smd_binary(x, t),
            "SMD_after_IPTW": smd_binary(x, t, w),
        })
    for name, col in multicat:
        rows.append({
            "variable": name,
            "SMD_before_IPTW": smd_multicategory(df[col].to_numpy(), t),
            "SMD_after_IPTW": smd_multicategory(df[col].to_numpy(), t, w),
        })

    # Match the order in the manuscript Supplementary Table S3.
    order = [
        "Age", "BMI", "eGFR", "Sex", "Tumor grade", "T stage", "N stage",
        "ECOG PS", "CCI", "Multifocal tumor", "HER2 status", "PD-L1 status"
    ]
    smd = pd.DataFrame(rows)
    smd["order"] = smd["variable"].map({v: i for i, v in enumerate(order)})
    smd = smd.sort_values("order").drop(columns="order").reset_index(drop=True)
    return smd


def km_rate(time: np.ndarray, event: np.ndarray, months: float) -> float:
    kmf = KaplanMeierFitter().fit(time, event)
    return float(kmf.predict(months))


def km_summary(df: pd.DataFrame, time_points=(12, 24)) -> pd.DataFrame:
    rows = []
    for group in ["ADC-Immuno", "Chemo-Immuno"]:
        d = df[df["treatment_group"] == group]
        row = {
            "group": group,
            "n": len(d),
            "events": int(d["bi_efs_event"].sum()),
        }
        for m in time_points:
            row[f"BI_EFS_rate_{m}mo"] = km_rate(d["bi_efs_time"], d["bi_efs_event"], m)
        rows.append(row)
    return pd.DataFrame(rows)


def km_rmst(time: np.ndarray, event: np.ndarray, tau: float = 24.0) -> tuple[float, float]:
    """Kaplan-Meier RMST and Greenwood variance up to tau."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    event_times = np.sort(np.unique(time[(event == 1) & (time <= tau)]))

    surv = 1.0
    last = 0.0
    rmst = 0.0
    times = []
    surv_after = []
    y_list = []
    d_list = []

    for tt in event_times:
        rmst += surv * (tt - last)
        y = np.sum(time >= tt)
        d = np.sum((time == tt) & (event == 1))
        if y > 0:
            surv *= (1.0 - d / y)
        times.append(tt)
        surv_after.append(surv)
        y_list.append(y)
        d_list.append(d)
        last = tt
    rmst += surv * (tau - last)

    times = np.asarray(times, dtype=float)
    surv_after = np.asarray(surv_after, dtype=float)
    y_arr = np.asarray(y_list, dtype=float)
    d_arr = np.asarray(d_list, dtype=float)

    # A_j = integral from event time t_j to tau of KM survival after t_j.
    tail_areas = []
    for j in range(len(times)):
        area = 0.0
        for k in range(j, len(times) - 1):
            area += surv_after[k] * (times[k + 1] - times[k])
        if len(times) > 0:
            area += surv_after[-1] * (tau - times[-1])
        tail_areas.append(area)
    tail_areas = np.asarray(tail_areas, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(
            (y_arr - d_arr) > 0,
            (tail_areas ** 2) * d_arr / (y_arr * (y_arr - d_arr)),
            0.0,
        )
    variance = float(np.nansum(terms))
    return float(rmst), variance


def rmst_difference(df: pd.DataFrame, tau: float = 24.0) -> pd.DataFrame:
    adc = df[df["treatment_group"] == "ADC-Immuno"]
    chemo = df[df["treatment_group"] == "Chemo-Immuno"]
    rmst_adc, var_adc = km_rmst(adc["bi_efs_time"], adc["bi_efs_event"], tau)
    rmst_chemo, var_chemo = km_rmst(chemo["bi_efs_time"], chemo["bi_efs_event"], tau)
    diff = rmst_adc - rmst_chemo
    se = np.sqrt(var_adc + var_chemo)
    ci_lower = diff - 1.96 * se
    ci_upper = diff + 1.96 * se
    p = 2 * stats.norm.sf(abs(diff / se))
    return pd.DataFrame([{
        "tau_months": tau,
        "RMST_ADC": rmst_adc,
        "RMST_Chemo": rmst_chemo,
        "RMST_difference_ADC_minus_Chemo": diff,
        "SE_difference": se,
        "CI_lower": ci_lower,
        "CI_upper": ci_upper,
        "p_value": p,
    }])


def e_value(hr: float, ci_upper: float) -> dict:
    """E-value for a protective HR (<1), using the reciprocal scale."""
    def ev(x):
        rr = 1.0 / x if x < 1.0 else x
        return rr + np.sqrt(rr * (rr - 1.0))
    return {
        "HR": hr,
        "CI_upper": ci_upper,
        "E_value_estimate": ev(hr),
        "E_value_CI_limit": ev(ci_upper),
    }


def subgroup_analysis(df: pd.DataFrame) -> pd.DataFrame:
    definitions = []
    definitions.append(("All patients", "All", np.ones(len(df), dtype=bool)))
    for level in ["IHC0", "IHC1", "IHC2_3"]:
        definitions.append(("HER2", level, df["her2_group"].eq(level).to_numpy()))
    for level in ["CPS_lt1", "CPS_ge1"]:
        definitions.append(("PD-L1", level, df["pdl1_group"].eq(level).to_numpy()))
    for level in ["T2", "T3"]:
        definitions.append(("T stage", level, df["t_stage"].eq(level).to_numpy()))

    rows = []
    for subgroup, level, mask in definitions:
        d = df.loc[mask].copy()
        if d["treatment_group"].nunique() < 2 or d["bi_efs_event"].sum() == 0:
            continue
        try:
            res, _ = cox_fit(d, ["trt_adc"], label=f"{subgroup}: {level}")
            r = res.iloc[0]
            rows.append({
                "subgroup": subgroup,
                "level": level,
                "n": len(d),
                "events": int(d["bi_efs_event"].sum()),
                "HR": r["HR"],
                "CI_lower": r["CI_lower"],
                "CI_upper": r["CI_upper"],
                "p_value": r["p_value"],
                "logHR": r["logHR"],
                "SE": r["SE"],
            })
        except Exception as exc:
            rows.append({
                "subgroup": subgroup,
                "level": level,
                "n": len(d),
                "events": int(d["bi_efs_event"].sum()),
                "error": str(exc),
            })
    return pd.DataFrame(rows)


def manuscript_round(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def validate_against_expected(outputs: dict) -> pd.DataFrame:
    checks = []

    def add(name, actual, expected, tolerance):
        checks.append({
            "item": name,
            "actual": actual,
            "expected": expected,
            "absolute_difference": abs(actual - expected),
            "tolerance": tolerance,
            "pass": abs(actual - expected) <= tolerance,
        })

    desc = outputs["descriptive"]
    add("n_total", float(desc.loc[desc["metric"] == "n_total", "value"].iloc[0]), EXPECTED["n_total"], 0)
    add("n_adc", float(desc.loc[desc["metric"] == "n_ADC_Immuno", "value"].iloc[0]), EXPECTED["n_adc"], 0)
    add("n_chemo", float(desc.loc[desc["metric"] == "n_Chemo_Immuno", "value"].iloc[0]), EXPECTED["n_chemo"], 0)
    add("events_total", float(desc.loc[desc["metric"] == "BI_EFS_events_total", "value"].iloc[0]), EXPECTED["events_total"], 0)

    cox = outputs["cox_results"]
    add("unadjusted_HR", float(cox[(cox["analysis"] == "Unadjusted Cox") & (cox["variable"] == "trt_adc")]["HR"].iloc[0]), EXPECTED["unadjusted_hr"], 0.0005)
    add("multivariable_HR", float(cox[(cox["analysis"] == "Multivariable Cox") & (cox["variable"] == "trt_adc")]["HR"].iloc[0]), EXPECTED["multivariable_hr"], 0.0005)
    add("IPTW_weighted_HR", float(cox[(cox["analysis"] == "IPTW-weighted Cox") & (cox["variable"] == "trt_adc")]["HR"].iloc[0]), EXPECTED["iptw_hr"], 0.0005)
    add("IPTW_age_adjusted_HR", float(cox[(cox["analysis"] == "IPTW-weighted Cox + age") & (cox["variable"] == "trt_adc")]["HR"].iloc[0]), EXPECTED["iptw_age_hr"], 0.0005)

    rmst = outputs["rmst_24"]
    add("RMST_difference_24", float(rmst["RMST_difference_ADC_minus_Chemo"].iloc[0]), EXPECTED["rmst_diff_24"], 0.005)
    return pd.DataFrame(checks)


# -----------------------------------------------------------------------------
# Main script
# -----------------------------------------------------------------------------

def run_analysis(input_path: Path, output_dir: Path, sheet_name: str = "主要分析队列") -> dict:
    required_cols = [
        "patient_id", "center_id", "treatment_group", "age", "sex", "bmi",
        "tumor_grade", "t_stage", "n_stage", "egfr", "ecog_ps", "cci_group",
        "multi_tumor", "her2_group", "pdl1_group", "bi_efs_time",
        "bi_efs_event", "bi_efs_event_type",
    ]
    df = pd.read_excel(input_path, sheet_name=sheet_name)
    require_columns(df, required_cols)
    df = prepare_data(df)

    # Basic QC.
    descriptive = pd.DataFrame([
        {"metric": "n_total", "value": len(df)},
        {"metric": "n_ADC_Immuno", "value": int((df["treatment_group"] == "ADC-Immuno").sum())},
        {"metric": "n_Chemo_Immuno", "value": int((df["treatment_group"] == "Chemo-Immuno").sum())},
        {"metric": "BI_EFS_events_total", "value": int(df["bi_efs_event"].sum())},
        {"metric": "BI_EFS_events_ADC_Immuno", "value": int(df.loc[df["treatment_group"] == "ADC-Immuno", "bi_efs_event"].sum())},
        {"metric": "BI_EFS_events_Chemo_Immuno", "value": int(df.loc[df["treatment_group"] == "Chemo-Immuno", "bi_efs_event"].sum())},
        {"metric": "censored_total", "value": int((df["bi_efs_event"] == 0).sum())},
    ])
    event_type_counts = df["bi_efs_event_type"].value_counts(dropna=False).sort_index().reset_index()
    event_type_counts.columns = ["bi_efs_event_type", "count"]

    # Cox analyses.
    unadj, _ = cox_fit(df, ["trt_adc"], label="Unadjusted Cox")
    multivars = ["trt_adc", "age", "pdl1_ge1", "egfr", "her2_ihc1", "her2_ihc2_3", "t3", "n1"]
    multiv, _ = cox_fit(df, multivars, label="Multivariable Cox")

    # IPTW.
    df_w, weight_info = estimate_iptw(df)
    w_info = pd.DataFrame([weight_info])
    iptw, _ = cox_fit(df_w, ["trt_adc"], weights_col="iptw", robust=True, label="IPTW-weighted Cox")
    iptw_age, _ = cox_fit(df_w, ["trt_adc", "age"], weights_col="iptw", robust=True, label="IPTW-weighted Cox + age")
    cox_results = pd.concat([unadj, multiv, iptw, iptw_age], ignore_index=True)

    # SMD, KM, RMST, E-value, subgroups.
    smd = compute_smd_table(df_w)
    km = km_summary(df_w, time_points=(12, 24))
    rmst_24 = rmst_difference(df_w, tau=24.0)
    trt_row = multiv[multiv["variable"] == "trt_adc"].iloc[0]
    evalue_df = pd.DataFrame([e_value(trt_row["HR"], trt_row["CI_upper"])])
    subgroups = subgroup_analysis(df_w)

    outputs = {
        "analysis_dataset_with_weights": df_w,
        "descriptive": descriptive,
        "event_type_counts": event_type_counts,
        "cox_results": cox_results,
        "iptw_weight_info": w_info,
        "smd_before_after_iptw": smd,
        "km_12_24_month_rates": km,
        "rmst_24": rmst_24,
        "e_value": evalue_df,
        "subgroup_unadjusted_cox": subgroups,
    }
    validation = validate_against_expected(outputs)
    outputs["validation_vs_manuscript"] = validation

    # Write outputs.
    output_dir.mkdir(parents=True, exist_ok=True)
    output_xlsx = output_dir / "bi_efs_reference_outputs_python.xlsx"
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        for name, table in outputs.items():
            sheet = name[:31]
            table.to_excel(writer, sheet_name=sheet, index=False)

    # Split by center for simulated federated nodes.
    for center, d_center in df_w.groupby("center_id"):
        out_csv = output_dir / f"center_{center}.csv"
        # Export original clean columns plus PS/weight, useful for debugging.
        d_center.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Console output.
    print("\n=== Manuscript-style verification ===")
    print(validation.to_string(index=False))
    print("\n=== Key manuscript values from Python ===")
    key = cox_results[cox_results["variable"].eq("trt_adc")][["analysis", "HR", "CI_lower", "CI_upper", "p_value", "logHR", "SE"]]
    print(key.to_string(index=False, float_format=lambda x: f"{x:.9f}"))
    print("\nRMST 24 months:")
    print(rmst_24.to_string(index=False, float_format=lambda x: f"{x:.9f}"))
    print("\nKM rates:")
    print(km.to_string(index=False, float_format=lambda x: f"{x:.9f}"))
    print(f"\nOutput written to: {output_xlsx}")
    print(f"Center CSV files written to: {output_dir}")

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce BI-EFS centralized reference analyses.")
    parser.add_argument(
        "--input",
        default="reference/分析的数据.xlsx",
        help="Input Excel path; the runner resolves it from the repository root.",
    )
    parser.add_argument(
        "--output-dir",
        default="reference",
        help="Output directory for Excel reference tables and center CSV files.",
    )
    parser.add_argument(
        "--sheet",
        default="主要分析队列",
        help="Input sheet name.",
    )
    args = parser.parse_args()

    run_analysis(Path(args.input), Path(args.output_dir), sheet_name=args.sheet)


if __name__ == "__main__":
    main()
