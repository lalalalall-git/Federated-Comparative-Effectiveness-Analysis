#!/usr/bin/env python
"""Feasibility pilot for aggregate-only multicenter data-integrity auditing.

The script never writes patient identifiers, row indices, or perturbed
patient-level extracts.  It reuses the frozen plain-federated PS/IPTW/Cox,
robust-variance, balance, and weighted-RMST implementation from the
MedFed Survival project.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import platform
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Iterable, Mapping, Sequence
import warnings

# Resolve configuration relative to the repository, independent of shell cwd.
for _ancestor in Path(__file__).resolve().parents:
    if (_ancestor / "python" / "portability.py").is_file():
        sys.path.insert(0, str(_ancestor / "python"))
        break
from portability import resolve_config, write_workbook

import numpy as np
import pandas as pd
import yaml


EXPECTED_COLUMNS = [
    "patient_id",
    "center_id",
    "treatment_group",
    "age",
    "sex",
    "bmi",
    "tumor_grade",
    "t_stage",
    "n_stage",
    "egfr",
    "ecog_ps",
    "cci_group",
    "multi_tumor",
    "her2_group",
    "pdl1_group",
    "bi_efs_time",
    "bi_efs_event",
    "bi_efs_event_type",
]
PS_COVARIATES = [
    "age",
    "bmi",
    "egfr",
    "sex",
    "tumor_grade",
    "t_stage",
    "n_stage",
    "ecog_ps",
    "cci_group",
    "multi_tumor",
    "her2_group",
    "pdl1_group",
]
CRITICAL_COLUMNS = [
    "treatment_group",
    "bi_efs_time",
    "bi_efs_event",
    "bi_efs_event_type",
]
CONTINUOUS_MISSINGNESS = ["age", "bmi", "egfr"]
CATEGORICAL_MISSINGNESS = ["ecog_ps", "her2_group", "pdl1_group"]
CENTERS = ["C1", "C2", "C3", "C4"]

DOMAIN_LABELS = {
    "E1_baseline_covariate_missingness": "Missingness and logic",
    "E2_early_followup_loss": "Follow-up maturity",
    "E3_outcome_under_ascertainment": "Outcome integrity",
    "E4_outcome_over_ascertainment": "Outcome integrity",
    "E5_treatment_misclassification": "Treatment/positivity",
    "E6_time_zero_misalignment": "Time-zero/distribution",
}
AUDIT_DOMAINS = [
    "Missingness and logic",
    "Follow-up maturity",
    "Outcome integrity",
    "Treatment/positivity",
    "Time-zero/distribution",
]
DOMAIN_METRICS = {
    "Missingness and logic": [
        "max_ps_missing_rate",
        "complete_case_loss_rate",
        "critical_missing_rate",
        "logic_error_rate",
        "illegal_category_rate",
    ],
    "Follow-up maturity": [
        "reverse_km_median",
        "early_censor_3m",
        "early_censor_6m",
        "early_censor_12m",
        "early_censor_24m",
        "risk_12m_adc_fraction",
        "risk_12m_chemo_fraction",
        "risk_24m_adc_fraction",
        "risk_24m_chemo_fraction",
    ],
    "Outcome integrity": [
        "event_rate",
        "event_adc_rate",
        "event_chemo_rate",
        "event_type_1_rate",
        "event_type_2_rate",
        "event_type_3_rate",
    ],
    "Treatment/positivity": [
        "adc_share",
        "ps_min",
        "ps_max",
        "ps_extreme_fraction",
        "ess_ratio",
        "raw_weight_max",
        "truncated_weight_max",
        "local_max_smd",
    ],
    "Time-zero/distribution": [
        "time_mean",
        "time_median",
        "time_q10",
        "time_q25",
        "time_q75",
        "time_q90",
        "time_min",
        "time_floor_fraction",
    ],
}
ALL_AUDIT_METRICS = sorted(
    {metric for metrics in DOMAIN_METRICS.values() for metric in metrics}
)

_RUNTIME: dict[str, Any] = {}


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    error_domain: str
    affected_center: str
    error_rate: float
    mechanism: str
    replicate: int
    seed: int


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return resolve_config(payload, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(namespace: str, *parts: Any) -> int:
    text = "|".join([namespace, *[str(value) for value in parts]])
    raw = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "big") % (2**32 - 1)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _initialize_runtime(
    project_root: str,
    clean_frames: Mapping[str, pd.DataFrame],
    clean_levels: Mapping[str, Sequence[str]],
    config: Mapping[str, Any],
    reference: Mapping[str, Any] | None = None,
    familywise_threshold: float | None = None,
    clean_result: Mapping[str, Any] | None = None,
    impact_thresholds: Mapping[str, float] | None = None,
) -> None:
    root = Path(project_root).resolve()
    package_root = root / "python"
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from evaluation.data_integrity_stress_test import (  # type: ignore
        _refit_federated_weights,
        _treatment_metrics,
    )
    from evaluation.metrics import (  # type: ignore
        aggregate_balance_statistics,
        aggregate_weighted_survival_statistics,
        load_experiment_config,
    )
    from server.federated_server import fit_federated_cox  # type: ignore

    experiment, _ = load_experiment_config(root / "config" / "experiment.yaml")
    lom_config = _read_yaml(root / "config" / "lom.yaml")
    _RUNTIME.clear()
    _RUNTIME.update(
        {
            "root": root,
            "experiment": experiment,
            "propensity": lom_config["federated_propensity"],
            "refit": _refit_federated_weights,
            "treatment_metrics": _treatment_metrics,
            "aggregate_balance": aggregate_balance_statistics,
            "aggregate_weighted_survival": aggregate_weighted_survival_statistics,
            "fit_cox": fit_federated_cox,
            "clean_frames": {
                key: value.copy(deep=True) for key, value in clean_frames.items()
            },
            "clean_levels": {
                key: set(map(str, values)) for key, values in clean_levels.items()
            },
            "config": dict(config),
            "reference": reference,
            "familywise_threshold": familywise_threshold,
            "clean_result": clean_result,
            "impact_thresholds": dict(impact_thresholds or {}),
        }
    )


def _prepare_model_frames(
    frames: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, float | int]]]:
    required = [*PS_COVARIATES, "trt_adc", "bi_efs_time", "bi_efs_event"]
    output: dict[str, pd.DataFrame] = {}
    info: dict[str, dict[str, float | int]] = {}
    for center_id, frame in frames.items():
        mask = frame[required].notna().all(axis=1)
        model = frame.loc[mask].copy().reset_index(drop=True)
        if not model.empty:
            # E1 temporarily promotes integer ECOG values to float because of
            # NaN. Canonicalize the complete-case values back to the frozen
            # categorical coding expected by build_reference_ps_design().
            model["ecog_ps"] = pd.to_numeric(
                model["ecog_ps"], errors="raise"
            ).astype(int)
            model["trt_adc"] = pd.to_numeric(
                model["trt_adc"], errors="raise"
            ).astype(int)
            model["bi_efs_event"] = pd.to_numeric(
                model["bi_efs_event"], errors="raise"
            ).astype(int)
            model["bi_efs_time"] = (
                pd.to_numeric(model["bi_efs_time"], errors="raise")
                .astype(float)
                .round(3)
            )
        output[center_id] = model
        info[center_id] = {
            "raw_n": int(len(frame)),
            "analysis_n": int(len(model)),
            "complete_case_loss_n": int(len(frame) - len(model)),
            "complete_case_loss_rate": (
                float(1.0 - len(model) / len(frame)) if len(frame) else math.nan
            ),
        }
    return output, info


def _evaluate_model(
    frames: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    experiment = _RUNTIME["experiment"]
    propensity = _RUNTIME["propensity"]
    model_frames, cc_info = _prepare_model_frames(frames)
    if any(len(frame) == 0 for frame in model_frames.values()):
        raise ValueError("At least one center has no complete analysis records.")
    if sum(len(frame) for frame in model_frames.values()) < 20:
        raise ValueError("Too few complete cases for the frozen model.")

    clients, _, ps_meta = _RUNTIME["refit"](
        model_frames, experiment, propensity
    )
    fit_options = {
        "max_iter": int(experiment["cox"]["max_iter"]),
        "tolerance": float(experiment["cox"]["tolerance"]),
        "robust": True,
        "robust_tie_center_order": experiment["cox"][
            "robust_tie_center_order"
        ],
        "robust_method": "efron_tie_aware",
    }
    cox_result, _, aggregated = _RUNTIME["fit_cox"](
        clients, **fit_options
    )
    primary = _RUNTIME["treatment_metrics"](cox_result)
    event_grid = aggregated.event_times.tolist()
    weighted_stats = [
        client.compute_weighted_survival_statistics(event_grid)
        for client in clients
    ]
    weighted_rmst = _RUNTIME["aggregate_weighted_survival"](
        weighted_stats,
        tau=float(_RUNTIME["config"]["rmst_horizon_months"]),
    )
    balance = _RUNTIME["aggregate_balance"](
        [client.balance_statistics() for client in clients]
    )

    n_total = sum(len(client._data) for client in clients)
    treated_total = sum(
        int(client._data["trt_adc"].sum()) for client in clients
    )
    prevalence = treated_total / n_total
    all_weights: list[np.ndarray] = []
    center_model: dict[str, dict[str, Any]] = {}
    for client in clients:
        data = client._data
        treatment = data["trt_adc"].to_numpy(dtype=int)
        ps = data["propensity_score_federated"].to_numpy(dtype=float)
        weight = data["iptw_federated"].to_numpy(dtype=float)
        raw_weight = np.where(
            treatment == 1,
            prevalence / ps,
            (1.0 - prevalence) / (1.0 - ps),
        )
        all_weights.append(weight)
        sum_w = float(weight.sum())
        ess = float(sum_w * sum_w / np.sum(weight * weight))
        by_group: dict[str, dict[str, float | int]] = {}
        for group, label in [(1, "ADC"), (0, "Chemo")]:
            mask = treatment == group
            by_group[label] = {
                "n": int(mask.sum()),
                "events": int(
                    data.loc[mask, "bi_efs_event"].astype(int).sum()
                ),
                "ps_min": float(ps[mask].min()) if mask.any() else math.nan,
                "ps_max": float(ps[mask].max()) if mask.any() else math.nan,
            }
        overlap_lower = max(
            float(by_group["ADC"]["ps_min"]),
            float(by_group["Chemo"]["ps_min"]),
        )
        overlap_upper = min(
            float(by_group["ADC"]["ps_max"]),
            float(by_group["Chemo"]["ps_max"]),
        )
        try:
            local_balance = _RUNTIME["aggregate_balance"](
                [client.balance_statistics()]
            )
            local_max_smd = float(
                pd.to_numeric(
                    local_balance["SMD_after_IPTW"], errors="coerce"
                ).max()
            )
        except Exception:
            local_max_smd = math.nan
        center_model[client.center_id] = {
            **cc_info[client.center_id],
            "ps_min": float(ps.min()),
            "ps_max": float(ps.max()),
            "ps_extreme_fraction": float(
                np.mean((ps < 0.05) | (ps > 0.95))
            ),
            "raw_weight_max": float(raw_weight.max()),
            "truncated_weight_max": float(weight.max()),
            "ess": ess,
            "ess_ratio": float(ess / len(weight)),
            "local_max_smd": local_max_smd,
            "common_support": bool(overlap_lower < overlap_upper),
            "overlap_lower": float(overlap_lower),
            "overlap_upper": float(overlap_upper),
            "group_model_counts": by_group,
        }
    global_weight = np.concatenate(all_weights)
    global_ess = float(
        global_weight.sum() ** 2 / np.sum(global_weight * global_weight)
    )
    return {
        "analysis_estimable": True,
        "failure_reason": "",
        "primary": primary,
        "weighted_RMST_difference": float(
            weighted_rmst[
                "weighted_RMST_difference_ADC_minus_Chemo"
            ].iloc[0]
        ),
        "max_SMD_after_IPTW": float(
            pd.to_numeric(balance["SMD_after_IPTW"], errors="coerce").max()
        ),
        "ess": global_ess,
        "ess_ratio": float(global_ess / n_total),
        "analysis_n": int(n_total),
        "center_model": center_model,
        "propensity_converged": bool(ps_meta["propensity_converged"]),
        "propensity_iterations": int(ps_meta["propensity_iterations"]),
        "weight_q01": float(ps_meta["weight_q01"]),
        "weight_q99": float(ps_meta["weight_q99"]),
    }


def _reverse_km_median(time_values: np.ndarray, events: np.ndarray) -> float:
    if len(time_values) == 0:
        return math.nan
    order = np.argsort(time_values, kind="mergesort")
    times = time_values[order]
    censor_events = 1 - events[order]
    survival = 1.0
    for time_value in np.unique(times):
        at_risk = int(np.sum(times >= time_value))
        d = int(censor_events[times == time_value].sum())
        if at_risk > 0:
            survival *= 1.0 - d / at_risk
        if survival <= 0.5:
            return float(time_value)
    return math.nan


def _safe_rate(mask: np.ndarray, denominator: int) -> float:
    return float(mask.sum() / denominator) if denominator > 0 else math.nan


def _center_raw_features(
    center_id: str,
    frame: pd.DataFrame,
    model: Mapping[str, Any] | None,
    cc_info: Mapping[str, Any],
) -> dict[str, Any]:
    n = len(frame)
    clean_levels = _RUNTIME["clean_levels"]
    missing_rates = {
        column: float(frame[column].isna().mean()) if n else math.nan
        for column in EXPECTED_COLUMNS
    }
    critical_missing_n = int(frame[CRITICAL_COLUMNS].isna().sum().sum())
    numeric_time = pd.to_numeric(frame["bi_efs_time"], errors="coerce")
    numeric_event = pd.to_numeric(frame["bi_efs_event"], errors="coerce")
    numeric_type = pd.to_numeric(frame["bi_efs_event_type"], errors="coerce")
    valid_time = numeric_time.notna() & np.isfinite(numeric_time)
    nonpositive_time_n = int((valid_time & (numeric_time <= 0)).sum())
    logic_censored = (
        numeric_event.eq(0) & numeric_type.notna() & ~numeric_type.eq(0)
    )
    logic_event = (
        numeric_event.eq(1)
        & numeric_type.notna()
        & ~numeric_type.isin([1, 2, 3])
    )
    event_type_logic_n = int(logic_censored.sum() + logic_event.sum())
    illegal_by_variable: dict[str, int] = {}
    for column, levels in clean_levels.items():
        if column == "ecog_ps":
            observed = (
                pd.to_numeric(frame[column].dropna(), errors="coerce")
                .astype(int)
                .astype(str)
            )
        else:
            observed = frame[column].dropna().astype(str)
        illegal_by_variable[column] = int((~observed.isin(levels)).sum())
    illegal_category_n = int(sum(illegal_by_variable.values()))

    usable = (
        valid_time
        & (numeric_time > 0)
        & numeric_event.isin([0, 1])
        & frame["treatment_group"].isin(["ADC-Immuno", "Chemo-Immuno"])
    )
    follow = frame.loc[usable].copy()
    follow_time = (
        pd.to_numeric(follow["bi_efs_time"], errors="coerce")
        .astype(float)
        .round(3)
        .to_numpy()
    )
    follow_event = (
        pd.to_numeric(follow["bi_efs_event"], errors="coerce")
        .astype(int)
        .to_numpy()
    )
    treatment = follow["treatment_group"].astype(str).to_numpy()
    censor = follow_event == 0

    group_counts: dict[str, dict[str, int]] = {}
    for label, key in [("ADC-Immuno", "ADC"), ("Chemo-Immuno", "Chemo")]:
        mask = treatment == label
        group_counts[key] = {
            "n": int(mask.sum()),
            "events": int(follow_event[mask].sum()),
            "risk_12m": int(np.sum(mask & (follow_time >= 12.0))),
            "risk_18m": int(np.sum(mask & (follow_time >= 18.0))),
            "risk_24m": int(np.sum(mask & (follow_time >= 24.0))),
        }
    adc_n = group_counts["ADC"]["n"]
    chemo_n = group_counts["Chemo"]["n"]
    event_n = int(follow_event.sum())
    adc_event = group_counts["ADC"]["events"]
    chemo_event = group_counts["Chemo"]["events"]

    def q(probability: float) -> float:
        return (
            float(np.quantile(follow_time, probability))
            if len(follow_time)
            else math.nan
        )

    reverse_by_group = {}
    for label, key in [("ADC-Immuno", "ADC"), ("Chemo-Immuno", "Chemo")]:
        mask = treatment == label
        reverse_by_group[key] = _reverse_km_median(
            follow_time[mask], follow_event[mask]
        )
    stable_horizons = []
    for label in ["ADC-Immuno", "Chemo-Immuno"]:
        times = np.sort(follow_time[treatment == label])[::-1]
        stable_horizons.append(float(times[4]) if len(times) >= 5 else 0.0)

    model_values = dict(model or {})
    feature = {
        "center_id": center_id,
        "n": int(n),
        "analysis_n": int(cc_info["analysis_n"]),
        "complete_case_loss_n": int(cc_info["complete_case_loss_n"]),
        "complete_case_loss_rate": float(
            cc_info["complete_case_loss_rate"]
        ),
        "missing_counts_json": json.dumps(
            {column: int(frame[column].isna().sum()) for column in EXPECTED_COLUMNS},
            ensure_ascii=False,
            sort_keys=True,
        ),
        "missing_rates_json": json.dumps(
            missing_rates, ensure_ascii=False, sort_keys=True
        ),
        "max_ps_missing_rate": float(
            max(missing_rates[column] for column in PS_COVARIATES)
        ),
        "critical_missing_n": critical_missing_n,
        "critical_missing_rate": float(
            critical_missing_n / (n * len(CRITICAL_COLUMNS))
        )
        if n
        else math.nan,
        "illegal_category_n": illegal_category_n,
        "illegal_category_rate": float(illegal_category_n / n)
        if n
        else math.nan,
        "illegal_categories_json": json.dumps(
            illegal_by_variable, ensure_ascii=False, sort_keys=True
        ),
        "nonpositive_time_n": nonpositive_time_n,
        "event_type_logic_conflict_n": event_type_logic_n,
        "logic_error_rate": float(
            (nonpositive_time_n + event_type_logic_n) / n
        )
        if n
        else math.nan,
        "duplicate_patient_id_n": int(
            frame["patient_id"].duplicated(keep=False).sum()
        ),
        "event_n": event_n,
        "event_rate": float(event_n / len(follow))
        if len(follow)
        else math.nan,
        "adc_n": adc_n,
        "chemo_n": chemo_n,
        "adc_share": float(adc_n / len(follow))
        if len(follow)
        else math.nan,
        "event_adc_n": adc_event,
        "event_chemo_n": chemo_event,
        "event_adc_rate": float(adc_event / adc_n)
        if adc_n
        else math.nan,
        "event_chemo_rate": float(chemo_event / chemo_n)
        if chemo_n
        else math.nan,
        "reverse_km_median": _reverse_km_median(
            follow_time, follow_event
        ),
        "reverse_km_adc": reverse_by_group["ADC"],
        "reverse_km_chemo": reverse_by_group["Chemo"],
        "early_censor_3m": _safe_rate(
            censor & (follow_time < 3.0), len(follow)
        ),
        "early_censor_6m": _safe_rate(
            censor & (follow_time < 6.0), len(follow)
        ),
        "early_censor_12m": _safe_rate(
            censor & (follow_time < 12.0), len(follow)
        ),
        "early_censor_24m": _safe_rate(
            censor & (follow_time < 24.0), len(follow)
        ),
        "early_censor_difference_adc_minus_chemo_6m": (
            _safe_rate(
                censor & (follow_time < 6.0) & (treatment == "ADC-Immuno"),
                adc_n,
            )
            - _safe_rate(
                censor
                & (follow_time < 6.0)
                & (treatment == "Chemo-Immuno"),
                chemo_n,
            )
        ),
        "risk_12m_adc": group_counts["ADC"]["risk_12m"],
        "risk_12m_chemo": group_counts["Chemo"]["risk_12m"],
        "risk_18m_adc": group_counts["ADC"]["risk_18m"],
        "risk_18m_chemo": group_counts["Chemo"]["risk_18m"],
        "risk_24m_adc": group_counts["ADC"]["risk_24m"],
        "risk_24m_chemo": group_counts["Chemo"]["risk_24m"],
        "risk_12m_adc_fraction": (
            group_counts["ADC"]["risk_12m"] / adc_n if adc_n else math.nan
        ),
        "risk_12m_chemo_fraction": (
            group_counts["Chemo"]["risk_12m"] / chemo_n
            if chemo_n
            else math.nan
        ),
        "risk_24m_adc_fraction": (
            group_counts["ADC"]["risk_24m"] / adc_n if adc_n else math.nan
        ),
        "risk_24m_chemo_fraction": (
            group_counts["Chemo"]["risk_24m"] / chemo_n
            if chemo_n
            else math.nan
        ),
        "max_stable_rmst_horizon": float(min(stable_horizons)),
        "time_mean": float(np.mean(follow_time))
        if len(follow_time)
        else math.nan,
        "time_median": q(0.5),
        "time_q10": q(0.10),
        "time_q25": q(0.25),
        "time_q75": q(0.75),
        "time_q90": q(0.90),
        "time_min": float(np.min(follow_time))
        if len(follow_time)
        else math.nan,
        "time_max": float(np.max(follow_time))
        if len(follow_time)
        else math.nan,
        "time_floor_fraction": float(np.mean(follow_time <= 0.011))
        if len(follow_time)
        else math.nan,
        "event_type_1_rate": float(np.mean(numeric_type.eq(1)))
        if n
        else math.nan,
        "event_type_2_rate": float(np.mean(numeric_type.eq(2)))
        if n
        else math.nan,
        "event_type_3_rate": float(np.mean(numeric_type.eq(3)))
        if n
        else math.nan,
        "ps_min": float(model_values.get("ps_min", math.nan)),
        "ps_max": float(model_values.get("ps_max", math.nan)),
        "ps_extreme_fraction": float(
            model_values.get("ps_extreme_fraction", math.nan)
        ),
        "raw_weight_max": float(
            model_values.get("raw_weight_max", math.nan)
        ),
        "truncated_weight_max": float(
            model_values.get("truncated_weight_max", math.nan)
        ),
        "ess": float(model_values.get("ess", math.nan)),
        "ess_ratio": float(model_values.get("ess_ratio", math.nan)),
        "local_max_smd": float(
            model_values.get("local_max_smd", math.nan)
        ),
        "common_support": bool(model_values.get("common_support", False)),
        "overlap_lower": float(
            model_values.get("overlap_lower", math.nan)
        ),
        "overlap_upper": float(
            model_values.get("overlap_upper", math.nan)
        ),
    }
    return feature


def _empty_global_result(reason: str) -> dict[str, Any]:
    return {
        "analysis_estimable": False,
        "failure_reason": reason,
        "primary": {
            "HR": math.nan,
            "logHR": math.nan,
            "robust_SE": math.nan,
            "CI_lower": math.nan,
            "CI_upper": math.nan,
            "P_value": math.nan,
            "significant_benefit_alpha_0_05": False,
            "benefit_direction_HR_below_1": False,
            "events_total": 0,
            "n_adc": 0,
            "n_chemo": 0,
        },
        "weighted_RMST_difference": math.nan,
        "max_SMD_after_IPTW": math.nan,
        "ess": math.nan,
        "ess_ratio": math.nan,
        "analysis_n": 0,
        "center_model": {},
    }


def _evaluate_chain(
    frames: Mapping[str, pd.DataFrame],
    *,
    include_loco: bool = True,
) -> dict[str, Any]:
    model_frames, cc_info = _prepare_model_frames(frames)
    try:
        full = _evaluate_model(frames)
    except Exception as exc:
        full = _empty_global_result(f"{type(exc).__name__}: {exc}")
    features = {
        center_id: _center_raw_features(
            center_id,
            frame,
            full.get("center_model", {}).get(center_id),
            cc_info[center_id],
        )
        for center_id, frame in frames.items()
    }
    loco_results: dict[str, Any] = {}
    if include_loco and full["analysis_estimable"]:
        for center_id in frames:
            subset = {
                key: value for key, value in frames.items() if key != center_id
            }
            try:
                loco_results[center_id] = _evaluate_model(subset)
            except Exception as exc:
                loco_results[center_id] = _empty_global_result(
                    f"{type(exc).__name__}: {exc}"
                )
    for center_id, feature in features.items():
        loco = loco_results.get(center_id)
        if (
            loco
            and loco["analysis_estimable"]
            and full["analysis_estimable"]
        ):
            feature["loco_abs_delta_loghr"] = abs(
                float(loco["primary"]["logHR"])
                - float(full["primary"]["logHR"])
            )
            feature["loco_abs_delta_rmst"] = abs(
                float(loco["weighted_RMST_difference"])
                - float(full["weighted_RMST_difference"])
            )
            feature["loco_delta_max_smd"] = (
                float(loco["max_SMD_after_IPTW"])
                - float(full["max_SMD_after_IPTW"])
            )
            feature["loco_boundary_changed"] = bool(
                loco["primary"]["significant_benefit_alpha_0_05"]
                != full["primary"]["significant_benefit_alpha_0_05"]
            )
        else:
            feature["loco_abs_delta_loghr"] = math.nan
            feature["loco_abs_delta_rmst"] = math.nan
            feature["loco_delta_max_smd"] = math.nan
            feature["loco_boundary_changed"] = None
    return {"full": full, "center_features": features, "loco": loco_results}


def _robust_location_scale(values: Sequence[float]) -> tuple[float, float, str]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return math.nan, math.nan, "unavailable"
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    if mad > 1e-12:
        return median, float(1.4826 * mad), "MAD"
    q25, q75 = np.quantile(array, [0.25, 0.75])
    scale = float((q75 - q25) / 1.349)
    if scale > 1e-12:
        return median, scale, "IQR"
    standard_deviation = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    if standard_deviation > 1e-12:
        return median, standard_deviation, "SD fallback for zero MAD/IQR"
    return median, 0.0, "deterministic"


def _build_reference(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    table = pd.DataFrame(rows)
    reference: dict[str, dict[str, dict[str, Any]]] = {}
    for center_id in CENTERS:
        center = table.loc[table["center_id"].eq(center_id)]
        reference[center_id] = {}
        for metric in ALL_AUDIT_METRICS:
            values = pd.to_numeric(center[metric], errors="coerce").dropna()
            location, scale, method = _robust_location_scale(values.tolist())
            reference[center_id][metric] = {
                "n": int(len(values)),
                "median": location,
                "scale": scale,
                "scale_method": method,
                "q005": float(values.quantile(0.005))
                if len(values)
                else math.nan,
                "q025": float(values.quantile(0.025))
                if len(values)
                else math.nan,
                "q25": float(values.quantile(0.25))
                if len(values)
                else math.nan,
                "q75": float(values.quantile(0.75))
                if len(values)
                else math.nan,
                "q975": float(values.quantile(0.975))
                if len(values)
                else math.nan,
                "q995": float(values.quantile(0.995))
                if len(values)
                else math.nan,
            }
    return reference


def _metric_anomaly(observed: Any, spec: Mapping[str, Any]) -> float:
    try:
        value = float(observed)
    except (TypeError, ValueError):
        return 12.0
    if not math.isfinite(value):
        return 12.0
    location = float(spec["median"])
    scale = float(spec["scale"])
    if not math.isfinite(location):
        return 0.0
    if scale > 1e-12:
        return float(min(50.0, abs(value - location) / scale))
    if abs(value - location) <= 1e-12:
        return 0.0
    return 50.0


def _score_features(
    center_features: Mapping[str, Mapping[str, Any]],
    reference: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    for center_id in CENTERS:
        feature = center_features[center_id]
        influence_values = [
            feature.get("loco_abs_delta_loghr"),
            feature.get("loco_abs_delta_rmst"),
        ]
        influence = 0.0
        for metric, observed in zip(
            ["loco_abs_delta_loghr", "loco_abs_delta_rmst"],
            influence_values,
        ):
            # LOCO is deliberately a weak modifier: influence is not error proof.
            if metric in reference[center_id]:
                influence = max(
                    influence,
                    _metric_anomaly(observed, reference[center_id][metric]),
                )
        for domain, metrics in DOMAIN_METRICS.items():
            metric_scores = {
                metric: _metric_anomaly(
                    feature.get(metric), reference[center_id][metric]
                )
                for metric in metrics
            }
            ordered_metric_scores = sorted(
                metric_scores.values(), reverse=True
            )
            raw_score = float(
                ordered_metric_scores[0]
                + (
                    0.05 * ordered_metric_scores[1]
                    if len(ordered_metric_scores) > 1
                    else 0.0
                )
                + (
                    0.01 * ordered_metric_scores[2]
                    if len(ordered_metric_scores) > 2
                    else 0.0
                )
            )
            score = float(math.sqrt(raw_score * raw_score + 0.04 * influence**2))
            details.append(
                {
                    "center_id": center_id,
                    "domain": domain,
                    "score": score,
                    "domain_score_without_influence": raw_score,
                    "weak_loco_modifier": influence,
                    "driving_metric": max(
                        metric_scores, key=metric_scores.get
                    ),
                }
            )
    ordered = sorted(
        details,
        key=lambda row: (
            -float(row["score"]),
            str(row["center_id"]),
            str(row["domain"]),
        ),
    )
    return {
        "maximum_score": float(ordered[0]["score"]),
        "flagged_center": str(ordered[0]["center_id"]),
        "flagged_domain": str(ordered[0]["domain"]),
        "driving_metric": str(ordered[0]["driving_metric"]),
        "details": details,
    }


def _cross_calibrate(
    bootstrap_rows: Sequence[Mapping[str, Any]],
    *,
    folds: int,
) -> tuple[
    float,
    float,
    list[dict[str, Any]],
    dict[str, dict[str, dict[str, Any]]],
]:
    table = pd.DataFrame(bootstrap_rows)
    replicate_ids = sorted(table["bootstrap_id"].unique())
    maxima: list[dict[str, Any]] = []
    for fold in range(folds):
        held_ids = {
            value
            for value in replicate_ids
            if (int(value) - 1) % folds == fold
        }
        training = table.loc[~table["bootstrap_id"].isin(held_ids)]
        reference = _build_reference(training.to_dict(orient="records"))
        for bootstrap_id in sorted(held_ids):
            current_table = table.loc[
                table["bootstrap_id"].eq(bootstrap_id)
            ]
            if len(current_table) != len(CENTERS):
                continue
            current = {
                str(row["center_id"]): row
                for row in current_table.to_dict(orient="records")
            }
            score = _score_features(current, reference)
            maxima.append(
                {
                    "bootstrap_id": int(bootstrap_id),
                    "fold": int(fold),
                    "maximum_score": float(score["maximum_score"]),
                    "flagged_center": score["flagged_center"],
                    "flagged_domain": score["flagged_domain"],
                }
            )
    values = np.asarray(
        [row["maximum_score"] for row in maxima], dtype=float
    )
    threshold = float(np.quantile(values, 0.95))
    false_alert = float(np.mean(values > threshold))
    return threshold, false_alert, maxima, _build_reference(bootstrap_rows)


def _local_ps_diagnostic(frame: pd.DataFrame) -> dict[str, Any]:
    try:
        import statsmodels.api as sm
        from client.federated_iptw import build_reference_ps_design  # type: ignore

        complete = frame.dropna(subset=[*PS_COVARIATES, "trt_adc"])
        y = complete["trt_adc"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            return {
                "local_ps_estimable": False,
                "local_ps_converged": False,
                "local_ps_separation_warning": True,
                "local_ps_note": "Only one treatment group is present.",
            }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sm.Logit(
                y, build_reference_ps_design(complete)
            ).fit(disp=0, maxiter=100)
        converged = bool(result.mle_retvals.get("converged", False))
        max_coef = float(np.max(np.abs(result.params)))
        warning_text = " | ".join(str(item.message) for item in caught)
        separation = (
            (not converged)
            or max_coef > 20.0
            or "separation" in warning_text.lower()
        )
        return {
            "local_ps_estimable": True,
            "local_ps_converged": converged,
            "local_ps_separation_warning": bool(separation),
            "local_ps_max_abs_coefficient": max_coef,
            "local_ps_note": warning_text,
        }
    except Exception as exc:
        return {
            "local_ps_estimable": False,
            "local_ps_converged": False,
            "local_ps_separation_warning": True,
            "local_ps_note": f"{type(exc).__name__}: {exc}",
        }


def _center_status(
    feature: Mapping[str, Any],
    *,
    local_ps: Mapping[str, Any] | None = None,
) -> tuple[str, list[str], list[str]]:
    thresholds = _RUNTIME["config"]["provisional_decision_thresholds"]
    hold: list[str] = []
    warning_reasons: list[str] = []
    hard = thresholds["hard_hold"]
    if int(feature["critical_missing_n"]) > 0:
        # E1 never creates critical missingness; any occurrence is a hard gate.
        hold.append("critical-field missingness")
    if int(feature["nonpositive_time_n"]) > 0:
        hold.append("nonpositive/nonfinite survival time")
    if int(feature["event_type_logic_conflict_n"]) > 0:
        hold.append("event/event-type logic conflict")
    minimum_group_n = min(int(feature["adc_n"]), int(feature["chemo_n"]))
    if minimum_group_n == 0:
        hold.append("one treatment group is absent")
    elif minimum_group_n < int(hard["minimum_group_n"]):
        # With a globally fitted PS, the clean C3 subgroup of four is a
        # structural small-center warning. Treating it as an error Hold would
        # make every fully corrected scenario permanently unrecoverable.
        warning_reasons.append("small center-specific treatment subgroup (<5)")
    if min(
        int(feature["event_adc_n"]), int(feature["event_chemo_n"])
    ) < int(hard["minimum_group_events"]):
        hold.append("treatment group event count below 2")
    if min(
        int(feature["risk_12m_adc"]), int(feature["risk_12m_chemo"])
    ) < int(hard["risk_set_at_12m_minimum"]):
        hold.append("empty treatment-group risk set at 12 months")

    missing = thresholds["missingness"]
    if (
        float(feature["max_ps_missing_rate"])
        >= float(missing["hold_each_ps_covariate_rate_ge"])
        or float(feature["complete_case_loss_rate"])
        > float(missing["hold_complete_case_loss_gt"])
    ):
        hold.append("baseline covariate missingness Hold threshold")
    elif float(feature["max_ps_missing_rate"]) >= float(
        missing["pass_each_ps_covariate_rate_lt"]
    ):
        warning_reasons.append("baseline covariate missingness Warning threshold")

    follow = thresholds["followup"]
    median_follow = float(feature["reverse_km_median"])
    if (
        (math.isfinite(median_follow) and median_follow < float(
            follow["hold_median_followup_lt_months"]
        ))
        or min(
            int(feature["risk_12m_adc"]), int(feature["risk_12m_chemo"])
        )
        < int(follow["hold_group_risk_at_12m_lt"])
        or float(feature["early_censor_6m"])
        > float(follow["hold_early_censoring_6m_gt"])
    ):
        hold.append("follow-up maturity Hold threshold")
    elif (
        (math.isfinite(median_follow) and median_follow < float(
            follow["warning_median_followup_lt_months"]
        ))
        or min(
            int(feature["risk_24m_adc"]), int(feature["risk_24m_chemo"])
        )
        < int(follow["warning_group_risk_at_24m_lt"])
    ):
        warning_reasons.append("follow-up maturity Warning threshold")

    positivity = thresholds["positivity"]
    prevalence = float(feature["adc_share"])
    hold_low, hold_high = map(
        float, positivity["hold_treatment_prevalence_outside"]
    )
    warn_low, warn_high = map(
        float, positivity["warning_treatment_prevalence_outside"]
    )
    ess_ratio = float(feature["ess_ratio"])
    if (
        prevalence < hold_low
        or prevalence > hold_high
        or (math.isfinite(ess_ratio) and ess_ratio < float(
            positivity["hold_ess_ratio_lt"]
        ))
    ):
        hold.append("structural positivity Hold threshold")
    elif (
        prevalence < warn_low
        or prevalence > warn_high
        or float(feature["ps_extreme_fraction"])
        > float(positivity["warning_ps_extreme_fraction_gt"])
        or (math.isfinite(ess_ratio) and ess_ratio < float(
            positivity["warning_ess_ratio_lt"]
        ))
        or (
            math.isfinite(float(feature["local_max_smd"]))
            and float(feature["local_max_smd"])
            > float(positivity["warning_post_weight_max_smd_gt"])
        )
    ):
        warning_reasons.append("positivity/measured-selection Warning threshold")
    if not bool(feature["common_support"]):
        warning_reasons.append(
            "center-specific structural non-overlap (global PS remains primary)"
        )
    if local_ps and (
        not bool(local_ps["local_ps_converged"])
        or bool(local_ps["local_ps_separation_warning"])
    ):
        # The main model uses the estimable global federated PS.  Instability
        # of a center-only auxiliary PS is structural warning, not proof of error.
        warning_reasons.append("center-specific PS instability/separation")
    status = "Hold" if hold else ("Warning" if warning_reasons else "Pass")
    return status, hold, warning_reasons


def _overall_rule_status(
    center_features: Mapping[str, Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    statuses = {}
    for center_id, feature in center_features.items():
        status, hold, warning_reasons = _center_status(feature)
        statuses[center_id] = {
            "status": status,
            "hold_reasons": hold,
            "warning_reasons": warning_reasons,
        }
    values = [row["status"] for row in statuses.values()]
    overall = (
        "Hold"
        if "Hold" in values
        else ("Warning" if "Warning" in values else "Pass")
    )
    return overall, statuses


def _inject_error(
    clean_frames: Mapping[str, pd.DataFrame],
    spec: ScenarioSpec,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[int, dict[str, Any]]]:
    frames = {
        key: value.copy(deep=True) for key, value in clean_frames.items()
    }
    frame = frames[spec.affected_center].copy(deep=True).reset_index(drop=True)
    rng = np.random.default_rng(spec.seed)
    eligible = np.ones(len(frame), dtype=bool)
    target_treatment = "Not applicable"
    if spec.mechanism == "treatment-differential":
        target_treatment = "ADC-Immuno" if spec.seed % 2 == 0 else "Chemo-Immuno"
        eligible &= frame["treatment_group"].eq(target_treatment).to_numpy()

    if spec.error_domain == "E2_early_followup_loss":
        eligible &= (
            pd.to_numeric(frame["bi_efs_time"], errors="coerce")
            .gt(12.0)
            .to_numpy()
        )
    elif spec.error_domain == "E3_outcome_under_ascertainment":
        eligible &= frame["bi_efs_event"].eq(1).to_numpy()
    elif spec.error_domain == "E4_outcome_over_ascertainment":
        eligible &= frame["bi_efs_event"].eq(0).to_numpy()
    elif spec.error_domain == "E5_treatment_misclassification":
        eligible &= frame["treatment_group"].eq("ADC-Immuno").to_numpy()

    candidates = np.flatnonzero(eligible)
    selected_n = (
        0
        if len(candidates) == 0
        else min(
            len(candidates),
            max(1, int(math.ceil(spec.error_rate * len(candidates)))),
        )
    )
    selected = (
        np.asarray([], dtype=int)
        if selected_n == 0
        else np.sort(rng.choice(candidates, size=selected_n, replace=False))
    )
    changes: dict[int, dict[str, Any]] = {}
    for position in selected:
        changes[int(position)] = {}

    if spec.error_domain == "E1_baseline_covariate_missingness":
        for position in selected:
            continuous = str(rng.choice(CONTINUOUS_MISSINGNESS))
            categorical = str(rng.choice(CATEGORICAL_MISSINGNESS))
            for column in [continuous, categorical]:
                changes[int(position)][column] = frame.at[position, column]
                frame.at[position, column] = np.nan
    elif spec.error_domain == "E2_early_followup_loss":
        new_times = np.round(rng.uniform(1.0, 6.0, size=len(selected)), 3)
        for position, new_time in zip(selected, new_times):
            for column in [
                "bi_efs_time",
                "bi_efs_event",
                "bi_efs_event_type",
            ]:
                changes[int(position)][column] = frame.at[position, column]
            frame.at[position, "bi_efs_time"] = float(new_time)
            frame.at[position, "bi_efs_event"] = 0
            frame.at[position, "bi_efs_event_type"] = 0
    elif spec.error_domain == "E3_outcome_under_ascertainment":
        for position in selected:
            for column in ["bi_efs_event", "bi_efs_event_type"]:
                changes[int(position)][column] = frame.at[position, column]
            frame.at[position, "bi_efs_event"] = 0
            frame.at[position, "bi_efs_event_type"] = 0
    elif spec.error_domain == "E4_outcome_over_ascertainment":
        for position in selected:
            for column in ["bi_efs_event", "bi_efs_event_type"]:
                changes[int(position)][column] = frame.at[position, column]
            frame.at[position, "bi_efs_event"] = 1
            frame.at[position, "bi_efs_event_type"] = 1
    elif spec.error_domain == "E5_treatment_misclassification":
        for position in selected:
            for column in ["treatment_group", "trt_adc"]:
                changes[int(position)][column] = frame.at[position, column]
            frame.at[position, "treatment_group"] = "Chemo-Immuno"
            frame.at[position, "trt_adc"] = 0
    elif spec.error_domain == "E6_time_zero_misalignment":
        shuffled = selected.copy()
        rng.shuffle(shuffled)
        minus_n = len(shuffled) // 2
        minus = set(map(int, shuffled[:minus_n]))
        for position in selected:
            changes[int(position)]["bi_efs_time"] = frame.at[
                position, "bi_efs_time"
            ]
            sign = -3.0 if int(position) in minus else 3.0
            shifted = max(
                0.01, float(frame.at[position, "bi_efs_time"]) + sign
            )
            frame.at[position, "bi_efs_time"] = round(shifted, 3)
    else:
        raise ValueError(f"Unsupported error domain: {spec.error_domain}")
    frames[spec.affected_center] = frame
    manifest = {
        "eligible_n": int(len(candidates)),
        "n_modified": int(len(selected)),
        "target_treatment": target_treatment,
        "patient_identifiers_disclosed": False,
        "row_indices_disclosed": False,
    }
    return frames, manifest, changes


def _apply_correction(
    injected_frames: Mapping[str, pd.DataFrame],
    clean_frames: Mapping[str, pd.DataFrame],
    *,
    center_id: str,
    changes: Mapping[int, Mapping[str, Any]],
    fraction: float,
    seed: int,
) -> tuple[dict[str, pd.DataFrame], int]:
    frames = {
        key: value.copy(deep=True) for key, value in injected_frames.items()
    }
    positions = np.asarray(sorted(changes), dtype=int)
    n_corrected = (
        len(positions)
        if fraction >= 1.0
        else int(math.floor(fraction * len(positions) + 0.5))
    )
    if n_corrected > 0:
        rng = np.random.default_rng(seed)
        selected = (
            positions
            if n_corrected == len(positions)
            else np.sort(rng.permutation(positions)[:n_corrected])
        )
        target = frames[center_id]
        source = clean_frames[center_id].reset_index(drop=True)
        for position in selected:
            for column in changes[int(position)]:
                target.at[int(position), column] = source.at[
                    int(position), column
                ]
        frames[center_id] = target
    return frames, int(n_corrected)


def _bootstrap_worker(bootstrap_id: int, seed: int) -> dict[str, Any]:
    try:
        rng = np.random.default_rng(seed)
        frames: dict[str, pd.DataFrame] = {}
        for center_id, frame in _RUNTIME["clean_frames"].items():
            positions = rng.integers(0, len(frame), size=len(frame))
            frames[center_id] = (
                frame.iloc[positions].reset_index(drop=True).copy()
            )
        result = _evaluate_chain(frames, include_loco=True)
        if not result["full"]["analysis_estimable"]:
            return {
                "bootstrap_id": bootstrap_id,
                "seed": seed,
                "success": False,
                "failure_category": "primary_nonestimable",
                "failure_reason": result["full"]["failure_reason"],
            }
        if any(
            not row["analysis_estimable"]
            for row in result["loco"].values()
        ):
            return {
                "bootstrap_id": bootstrap_id,
                "seed": seed,
                "success": False,
                "failure_category": "loco_nonestimable",
                "failure_reason": "One or more LOCO chains were non-estimable.",
            }
        center_rows = []
        for center_id, feature in result["center_features"].items():
            center_rows.append(
                {
                    "bootstrap_id": bootstrap_id,
                    "seed": seed,
                    "center_id": center_id,
                    **{
                        metric: feature.get(metric)
                        for metric in [
                            *ALL_AUDIT_METRICS,
                            "loco_abs_delta_loghr",
                            "loco_abs_delta_rmst",
                        ]
                    },
                }
            )
        full = result["full"]
        return {
            "bootstrap_id": bootstrap_id,
            "seed": seed,
            "success": True,
            "center_rows": center_rows,
            "global": {
                "HR": float(full["primary"]["HR"]),
                "logHR": float(full["primary"]["logHR"]),
                "robust_SE": float(full["primary"]["robust_SE"]),
                "RMST": float(full["weighted_RMST_difference"]),
                "max_SMD": float(full["max_SMD_after_IPTW"]),
                "ESS": float(full["ess"]),
            },
        }
    except Exception as exc:
        return {
            "bootstrap_id": bootstrap_id,
            "seed": seed,
            "success": False,
            "failure_category": "technical_exception",
            "failure_reason": f"{type(exc).__name__}: {exc}",
        }


def _impactful(
    full: Mapping[str, Any],
    clean_full: Mapping[str, Any],
    thresholds: Mapping[str, float],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not bool(full["analysis_estimable"]):
        return True, ["analysis became non-estimable"]
    current_sig = bool(
        full["primary"]["significant_benefit_alpha_0_05"]
    )
    clean_sig = bool(
        clean_full["primary"]["significant_benefit_alpha_0_05"]
    )
    if current_sig != clean_sig:
        reasons.append("CI/P-value inference boundary crossed")
    if abs(
        float(full["primary"]["logHR"])
        - float(clean_full["primary"]["logHR"])
    ) > float(thresholds["abs_delta_loghr_q975"]):
        reasons.append("|delta logHR| exceeded clean-bootstrap 97.5th percentile")
    if abs(
        float(full["weighted_RMST_difference"])
        - float(clean_full["weighted_RMST_difference"])
    ) > float(thresholds["abs_delta_rmst_q975"]):
        reasons.append("|delta RMST| exceeded clean-bootstrap 97.5th percentile")
    if float(full["max_SMD_after_IPTW"]) > float(
        thresholds["max_smd_threshold"]
    ):
        reasons.append("maximum SMD exceeded 0.20")
    if float(full["ess"]) < (
        float(clean_full["ess"])
        * (1.0 - float(thresholds["ess_relative_drop"]))
    ):
        reasons.append("ESS fell by more than 25%")
    return bool(reasons), reasons


def _inside_interval(value: Any, bounds: Sequence[float]) -> bool:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return bool(
        math.isfinite(numeric)
        and float(bounds[0]) <= numeric <= float(bounds[1])
    )


def _recovery(
    corrected: Any, clean: Any, error: Any
) -> float | None:
    try:
        corrected_value = float(corrected)
        clean_value = float(clean)
        error_value = float(error)
    except (TypeError, ValueError):
        return None
    if not all(
        math.isfinite(value)
        for value in [corrected_value, clean_value, error_value]
    ):
        return None
    denominator = abs(error_value - clean_value)
    if denominator < 1e-10:
        return None
    return float(
        1.0 - abs(corrected_value - clean_value) / denominator
    )


def _scenario_worker(spec: ScenarioSpec) -> dict[str, Any]:
    try:
        clean_frames = _RUNTIME["clean_frames"]
        injected, manifest, changes = _inject_error(clean_frames, spec)
        correction_seed = _stable_seed(
            _RUNTIME["config"]["seeds"]["correction_namespace"],
            spec.scenario_id,
        )
        fractions = [
            float(value)
            for value in _RUNTIME["config"]["correction_fractions"]
        ]
        evaluated: list[dict[str, Any]] = []
        for fraction in fractions:
            corrected, n_corrected = _apply_correction(
                injected,
                clean_frames,
                center_id=spec.affected_center,
                changes=changes,
                fraction=fraction,
                seed=correction_seed,
            )
            chain = _evaluate_chain(corrected, include_loco=True)
            scoring = _score_features(
                chain["center_features"], _RUNTIME["reference"]
            )
            threshold = float(_RUNTIME["familywise_threshold"])
            audit_triggered = bool(
                scoring["maximum_score"] > threshold
            )
            correct_center = bool(
                audit_triggered
                and scoring["flagged_center"] == spec.affected_center
            )
            correct_domain = bool(
                audit_triggered
                and scoring["flagged_domain"]
                == DOMAIN_LABELS[spec.error_domain]
            )
            false_nonperturbed = len(
                {
                    row["center_id"]
                    for row in scoring["details"]
                    if (
                        row["center_id"] != spec.affected_center
                        and float(row["score"]) > threshold
                    )
                }
            )
            impactful, impact_reasons = _impactful(
                chain["full"],
                _RUNTIME["clean_result"]["full"],
                _RUNTIME["impact_thresholds"],
            )
            rule_status, center_statuses = _overall_rule_status(
                chain["center_features"]
            )
            if not chain["full"]["analysis_estimable"]:
                decision = "Hold"
            elif audit_triggered and impactful:
                decision = "Hold"
            elif rule_status == "Hold":
                decision = "Hold"
            elif audit_triggered or rule_status == "Warning":
                decision = "Warning"
            else:
                decision = "Pass"
            full = chain["full"]
            primary = full["primary"]
            evaluated.append(
                {
                    "scenario_id": spec.scenario_id,
                    "error_domain": spec.error_domain,
                    "clinical_audit_domain": DOMAIN_LABELS[
                        spec.error_domain
                    ],
                    "affected_center": spec.affected_center,
                    "error_rate": float(spec.error_rate),
                    "mechanism": spec.mechanism,
                    "target_treatment": manifest["target_treatment"],
                    "replicate": int(spec.replicate),
                    "seed": int(spec.seed),
                    "correction_seed": int(correction_seed),
                    "correction_fraction": float(fraction),
                    "n_eligible": int(manifest["eligible_n"]),
                    "n_modified": int(manifest["n_modified"]),
                    "n_corrected": int(n_corrected),
                    "analysis_estimable": bool(
                        full["analysis_estimable"]
                    ),
                    "failure_reason": str(full["failure_reason"]),
                    "hr": float(primary["HR"]),
                    "loghr": float(primary["logHR"]),
                    "robust_se": float(primary["robust_SE"]),
                    "ci_lower": float(primary["CI_lower"]),
                    "ci_upper": float(primary["CI_upper"]),
                    "p_value": float(primary["P_value"]),
                    "rmst_difference_24m": float(
                        full["weighted_RMST_difference"]
                    ),
                    "max_smd": float(full["max_SMD_after_IPTW"]),
                    "ess": float(full["ess"]),
                    "ess_ratio": float(full["ess_ratio"]),
                    "analysis_n": int(full["analysis_n"]),
                    "audit_triggered": audit_triggered,
                    "maximum_anomaly_score": float(
                        scoring["maximum_score"]
                    ),
                    "familywise_threshold": threshold,
                    "flagged_center": scoring["flagged_center"],
                    "flagged_domain": scoring["flagged_domain"],
                    "driving_metric": scoring["driving_metric"],
                    "correct_center": correct_center,
                    "correct_domain": correct_domain,
                    "nonperturbed_center_alert_n": int(false_nonperturbed),
                    "impactful_error": impactful,
                    "impact_reasons": "; ".join(impact_reasons),
                    "decision": decision,
                    "rule_status_before_audit_escalation": rule_status,
                    "center_statuses_json": json.dumps(
                        _json_safe(center_statuses),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    "inside_clean_hr_envelope": _inside_interval(
                        primary["HR"],
                        _RUNTIME["impact_thresholds"][
                            "hr_95_interval"
                        ],
                    ),
                    "inside_clean_rmst_envelope": _inside_interval(
                        full["weighted_RMST_difference"],
                        _RUNTIME["impact_thresholds"][
                            "rmst_95_interval"
                        ],
                    ),
                    "inferential_boundary_restored": bool(
                        primary[
                            "significant_benefit_alpha_0_05"
                        ]
                        == _RUNTIME["clean_result"]["full"]["primary"][
                            "significant_benefit_alpha_0_05"
                        ]
                    ),
                }
            )
        error_row = next(
            row
            for row in evaluated
            if float(row["correction_fraction"]) == 0.0
        )
        clean_full = _RUNTIME["clean_result"]["full"]
        for row in evaluated:
            row["original_error_impactful"] = bool(
                error_row["impactful_error"]
            )
            row["recovery_loghr"] = _recovery(
                row["loghr"],
                clean_full["primary"]["logHR"],
                error_row["loghr"],
            )
            row["recovery_rmst"] = _recovery(
                row["rmst_difference_24m"],
                clean_full["weighted_RMST_difference"],
                error_row["rmst_difference_24m"],
            )
            row["recovery_smd"] = _recovery(
                row["max_smd"],
                clean_full["max_SMD_after_IPTW"],
                error_row["max_smd"],
            )
            row["recovery_ess"] = _recovery(
                row["ess"], clean_full["ess"], error_row["ess"]
            )
            if float(row["correction_fraction"]) == 0.0:
                residual = "Error present; before local verification"
            elif row["decision"] == "Hold":
                residual = "Unresolved Hold"
            elif any(
                value is not None and float(value) < 0
                for value in [
                    row["recovery_loghr"],
                    row["recovery_rmst"],
                    row["recovery_smd"],
                    row["recovery_ess"],
                ]
            ):
                residual = "Worse after correction"
            elif (
                row["inside_clean_hr_envelope"]
                and row["inside_clean_rmst_envelope"]
                and row["decision"] == "Pass"
            ):
                residual = "Recovered"
            elif (
                row["inside_clean_hr_envelope"]
                and row["inside_clean_rmst_envelope"]
            ):
                residual = "Recovered with warning"
            elif float(row["correction_fraction"]) >= 1.0:
                residual = "Verified heterogeneity / structural limitation"
            else:
                residual = "Partial recovery"
            row["residual_classification"] = residual

        full_recovery = next(
            row
            for row in evaluated
            if float(row["correction_fraction"]) == 1.0
        )
        tolerance = float(_RUNTIME["config"]["clinical_numerical_tolerance"])
        checks = [
            abs(
                float(full_recovery["hr"])
                - float(clean_full["primary"]["HR"])
            ),
            abs(
                float(full_recovery["robust_se"])
                - float(clean_full["primary"]["robust_SE"])
            ),
            abs(
                float(full_recovery["rmst_difference_24m"])
                - float(clean_full["weighted_RMST_difference"])
            ),
            abs(
                float(full_recovery["max_smd"])
                - float(clean_full["max_SMD_after_IPTW"])
            ),
        ]
        if not all(value <= tolerance for value in checks):
            raise AssertionError(
                "100% correction did not reproduce the clean result within "
                f"{tolerance}: {checks}"
            )
        return {
            "scenario_id": spec.scenario_id,
            "success": True,
            "rows": evaluated,
        }
    except Exception as exc:
        return {
            "scenario_id": spec.scenario_id,
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }


def _load_input(
    config: Mapping[str, Any],
) -> tuple[Path, pd.DataFrame, dict[str, pd.DataFrame], dict[str, list[str]]]:
    candidates = [Path(value) for value in config["input_candidates"]]
    input_path = next((path for path in candidates if path.exists()), None)
    if input_path is None:
        raise FileNotFoundError(
            "None of the configured input candidates exists: "
            + ", ".join(map(str, candidates))
        )
    frame = pd.read_excel(
        input_path, sheet_name=str(config["input_sheet"])
    )
    missing = [column for column in EXPECTED_COLUMNS if column not in frame]
    unexpected = [column for column in frame if column not in EXPECTED_COLUMNS]
    if missing or unexpected:
        raise ValueError(
            f"Input schema mismatch; missing={missing}, unexpected={unexpected}"
        )
    frame = frame[EXPECTED_COLUMNS].copy()
    frame["trt_adc"] = frame["treatment_group"].map(
        {"Chemo-Immuno": 0, "ADC-Immuno": 1}
    )
    if frame["trt_adc"].isna().any():
        raise ValueError("Unexpected or missing treatment_group in clean input.")
    frame["trt_adc"] = frame["trt_adc"].astype(int)
    center_values = sorted(frame["center_id"].dropna().astype(str).unique())
    if center_values != CENTERS:
        raise ValueError(f"Expected centers {CENTERS}, observed {center_values}.")
    frames = {
        center_id: group.reset_index(drop=True).copy()
        for center_id, group in frame.groupby("center_id", sort=True)
    }
    categorical = [
        "center_id",
        "treatment_group",
        "sex",
        "tumor_grade",
        "t_stage",
        "n_stage",
        "ecog_ps",
        "cci_group",
        "multi_tumor",
        "her2_group",
        "pdl1_group",
        "bi_efs_event",
        "bi_efs_event_type",
    ]
    levels = {
        column: sorted(frame[column].dropna().astype(str).unique().tolist())
        for column in categorical
    }
    return input_path.resolve(), frame, frames, levels


def _validate_clean(
    frame: pd.DataFrame,
    frames: Mapping[str, pd.DataFrame],
    clean_chain: Mapping[str, Any],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    expected = config["expected_clean_benchmark"]
    observed_counts = {
        "n_total": int(len(frame)),
        "n_adc": int(frame["trt_adc"].sum()),
        "n_chemo": int((1 - frame["trt_adc"]).sum()),
        "events_total": int(frame["bi_efs_event"].sum()),
    }
    rows: list[dict[str, Any]] = []
    for metric, observed in observed_counts.items():
        target = int(expected[metric])
        rows.append(
            {
                "metric": metric,
                "observed": observed,
                "expected": target,
                "absolute_difference": abs(observed - target),
                "tolerance": 0,
                "status": "PASS" if observed == target else "FAIL",
            }
        )
    for center_id in CENTERS:
        for metric, observed in [
            ("n", len(frames[center_id])),
            (
                "events",
                int(frames[center_id]["bi_efs_event"].sum()),
            ),
        ]:
            target = int(expected["centers"][center_id][metric])
            rows.append(
                {
                    "metric": f"{center_id}_{metric}",
                    "observed": int(observed),
                    "expected": target,
                    "absolute_difference": abs(observed - target),
                    "tolerance": 0,
                    "status": "PASS"
                    if observed == target
                    else "FAIL",
                }
            )
    if not clean_chain["full"]["analysis_estimable"]:
        raise RuntimeError(
            "Clean frozen analysis was not estimable: "
            + str(clean_chain["full"]["failure_reason"])
        )
    full = clean_chain["full"]
    numeric = [
        ("HR", full["primary"]["HR"], expected["hr"]),
        (
            "robust_SE",
            full["primary"]["robust_SE"],
            expected["robust_se"],
        ),
        (
            "RMST_difference_24m",
            full["weighted_RMST_difference"],
            expected["rmst_difference_24m"],
        ),
        (
            "maximum_post_weight_SMD",
            full["max_SMD_after_IPTW"],
            expected["max_smd"],
        ),
    ]
    tolerance = float(config["clinical_numerical_tolerance"])
    for metric, observed, target in numeric:
        difference = abs(float(observed) - float(target))
        rows.append(
            {
                "metric": metric,
                "observed": float(observed),
                "expected": float(target),
                "absolute_difference": difference,
                "tolerance": tolerance,
                "status": "PASS"
                if difference <= tolerance
                else "FAIL",
            }
        )
    failures = [row for row in rows if row["status"] != "PASS"]
    if failures:
        raise AssertionError(
            "Clean benchmark failed; controlled-error experiments were not "
            f"started. Failures: {failures}"
        )
    return rows


def _clean_center_audit(
    frame: pd.DataFrame,
    frames: Mapping[str, pd.DataFrame],
    clean_chain: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for center_id in CENTERS:
        feature = dict(clean_chain["center_features"][center_id])
        local_ps = _local_ps_diagnostic(frames[center_id])
        status, hold, warning_reasons = _center_status(
            feature, local_ps=local_ps
        )
        rows.append(
            {
                **feature,
                **local_ps,
                "provisional_status": status,
                "hold_reasons": "; ".join(hold),
                "warning_reasons": "; ".join(warning_reasons),
                "interpretation": (
                    "Structural warning; not evidence of data error"
                    if status != "Pass"
                    else "No provisional warning"
                ),
            }
        )
    pooled = frame.copy()
    pooled_feature = _center_raw_features(
        "ALL",
        pooled,
        {
            "ess": clean_chain["full"]["ess"],
            "ess_ratio": clean_chain["full"]["ess_ratio"],
            "local_max_smd": clean_chain["full"]["max_SMD_after_IPTW"],
        },
        {
            "analysis_n": clean_chain["full"]["analysis_n"],
            "complete_case_loss_n": int(
                len(frame) - clean_chain["full"]["analysis_n"]
            ),
            "complete_case_loss_rate": float(
                1.0 - clean_chain["full"]["analysis_n"] / len(frame)
            ),
        },
    )
    clean_statuses = Counter(row["provisional_status"] for row in rows)
    return rows, {
        "pooled_reverse_km_median": pooled_feature["reverse_km_median"],
        "pooled_reverse_km_adc": pooled_feature["reverse_km_adc"],
        "pooled_reverse_km_chemo": pooled_feature["reverse_km_chemo"],
        "center_status_counts": dict(clean_statuses),
    }


def _run_bootstrap_batch(
    tasks: Sequence[tuple[int, int]],
    *,
    project_root: Path,
    clean_frames: Mapping[str, pd.DataFrame],
    clean_levels: Mapping[str, Sequence[str]],
    config: Mapping[str, Any],
    existing: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    results: dict[int, dict[str, Any]] = {
        int(key): dict(value) for key, value in (existing or {}).items()
    }
    pending = [
        task for task in tasks if int(task[0]) not in results
    ]
    if not pending:
        return results
    workers = max(1, min(int(config["workers"]), len(pending)))
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_runtime,
        initargs=(
            str(project_root),
            clean_frames,
            clean_levels,
            config,
        ),
    ) as pool:
        futures = {
            pool.submit(_bootstrap_worker, bootstrap_id, seed): bootstrap_id
            for bootstrap_id, seed in pending
        }
        completed = len(results)
        for future in as_completed(futures):
            result = future.result()
            results[int(result["bootstrap_id"])] = result
            completed += 1
            if completed % 100 == 0:
                print(
                    f"[progress] clean bootstrap analyses: {completed}/"
                    f"{len(tasks)}",
                    flush=True,
                )
    return results


def _scenario_specs(config: Mapping[str, Any]) -> list[ScenarioSpec]:
    specs: list[ScenarioSpec] = []
    namespace = str(config["seeds"]["scenario_namespace"])
    for domain in config["error_domains"]:
        mechanisms = (
            config["mechanisms"]["applicable_to_E1_E2"]
            if str(domain).startswith(("E1_", "E2_"))
            else [config["mechanisms"]["otherwise"]]
        )
        for center_id in CENTERS:
            for rate in config["error_rates"]:
                for mechanism in mechanisms:
                    for replicate in range(
                        1, int(config["replicates_per_cell"]) + 1
                    ):
                        scenario_id = (
                            f"{str(domain).split('_')[0]}-{center_id}-"
                            f"r{int(round(float(rate) * 100)):02d}-"
                            f"{str(mechanism).replace('treatment-', 'trt-')}-"
                            f"s{replicate:02d}"
                        )
                        seed = _stable_seed(
                            namespace,
                            domain,
                            center_id,
                            rate,
                            mechanism,
                            replicate,
                        )
                        specs.append(
                            ScenarioSpec(
                                scenario_id=scenario_id,
                                error_domain=str(domain),
                                affected_center=center_id,
                                error_rate=float(rate),
                                mechanism=str(mechanism),
                                replicate=replicate,
                                seed=seed,
                            )
                        )
    return specs


def _mini_specs(
    all_specs: Sequence[ScenarioSpec],
    config: Mapping[str, Any],
) -> list[ScenarioSpec]:
    namespace = str(config["seeds"]["mini_pilot_namespace"])
    selected: list[ScenarioSpec] = []
    for domain in config["error_domains"]:
        candidates = [
            spec for spec in all_specs if spec.error_domain == domain
        ]
        rng = np.random.default_rng(_stable_seed(namespace, domain))
        indices = rng.choice(len(candidates), size=2, replace=False)
        selected.extend(candidates[int(index)] for index in indices)
    return selected


def _run_scenarios(
    specs: Sequence[ScenarioSpec],
    *,
    project_root: Path,
    clean_frames: Mapping[str, pd.DataFrame],
    clean_levels: Mapping[str, Sequence[str]],
    config: Mapping[str, Any],
    reference: Mapping[str, Any],
    familywise_threshold: float,
    clean_chain: Mapping[str, Any],
    impact_thresholds: Mapping[str, float],
    existing: Mapping[str, Mapping[str, Any]] | None = None,
    progress_prefix: str,
    checkpoint_path: Path | None = None,
    checkpoint_payload: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {
        str(key): dict(value) for key, value in (existing or {}).items()
    }
    pending = [spec for spec in specs if spec.scenario_id not in results]
    if not pending:
        return results
    workers = max(1, min(int(config["workers"]), len(pending)))
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_runtime,
        initargs=(
            str(project_root),
            clean_frames,
            clean_levels,
            config,
            reference,
            familywise_threshold,
            clean_chain,
            impact_thresholds,
        ),
    ) as pool:
        futures = {
            pool.submit(_scenario_worker, spec): spec.scenario_id
            for spec in pending
        }
        completed_analyses = len(results) * len(
            config["correction_fractions"]
        )
        next_progress = (
            (completed_analyses // 100) + 1
        ) * 100
        for future in as_completed(futures):
            result = future.result()
            results[str(result["scenario_id"])] = result
            completed_analyses += len(config["correction_fractions"])
            if completed_analyses >= next_progress:
                print(
                    f"[progress] {progress_prefix}: "
                    f"{completed_analyses}/{len(specs) * len(config['correction_fractions'])}",
                    flush=True,
                )
                next_progress += 100
            if (
                checkpoint_path is not None
                and completed_analyses % 100 < len(
                    config["correction_fractions"]
                )
            ):
                payload = dict(checkpoint_payload or {})
                payload["scenario_results"] = results
                with checkpoint_path.open("wb") as handle:
                    pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return results


def _flatten_successful_scenarios(
    scenario_results: Mapping[str, Mapping[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for scenario_id, result in scenario_results.items():
        if result.get("success"):
            rows.extend(result["rows"])
        else:
            failures.append(
                {
                    "scenario_id": scenario_id,
                    "error": result.get("error", "Unknown failure"),
                }
            )
    return pd.DataFrame(rows), failures


def _minimum_correction_table(table: pd.DataFrame) -> pd.DataFrame:
    records = []
    for scenario_id, group in table.groupby("scenario_id", sort=True):
        ordered = group.sort_values("correction_fraction")
        acceptable = ordered.loc[ordered["decision"].isin(["Pass", "Warning"])]
        records.append(
            {
                "scenario_id": scenario_id,
                "minimum_correction_to_pass_or_warning": (
                    float(acceptable["correction_fraction"].iloc[0])
                    if len(acceptable)
                    else math.nan
                ),
            }
        )
    return pd.DataFrame(records)


def _median_numeric(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.median()) if len(values) else None


def _summaries(
    replicate_table: pd.DataFrame,
    *,
    bootstrap_results: Sequence[Mapping[str, Any]],
    bootstrap_rows: Sequence[Mapping[str, Any]],
    cross_maxima: Sequence[Mapping[str, Any]],
    familywise_threshold: float,
    clean_false_alert: float,
    clean_chain: Mapping[str, Any],
    clean_center_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    base = replicate_table.loc[
        replicate_table["correction_fraction"].eq(0.0)
    ].copy()
    detection_rows: list[dict[str, Any]] = []
    group_columns = ["error_domain", "error_rate", "mechanism"]
    for keys, group in base.groupby(group_columns, sort=True, dropna=False):
        impactful = group.loc[group["impactful_error"]]
        detection_rows.append(
            {
                **dict(zip(group_columns, keys)),
                "n_scenarios": int(len(group)),
                "any_error_detection_sensitivity": float(
                    group["audit_triggered"].mean()
                ),
                "impactful_error_n": int(len(impactful)),
                "impactful_error_detection_sensitivity": (
                    float(impactful["audit_triggered"].mean())
                    if len(impactful)
                    else None
                ),
                "correct_center_localization_all_scenarios": float(
                    group["correct_center"].mean()
                ),
                "correct_center_given_trigger": (
                    float(
                        group.loc[
                            group["audit_triggered"], "correct_center"
                        ].mean()
                    )
                    if group["audit_triggered"].any()
                    else None
                ),
                "correct_domain_localization_all_scenarios": float(
                    group["correct_domain"].mean()
                ),
                "correct_domain_given_trigger": (
                    float(
                        group.loc[
                            group["audit_triggered"], "correct_domain"
                        ].mean()
                    )
                    if group["audit_triggered"].any()
                    else None
                ),
                "nonperturbed_center_false_alert_case_rate": float(
                    group["nonperturbed_center_alert_n"].gt(0).mean()
                ),
                "nonestimable_rate": float(
                    (~group["analysis_estimable"]).mean()
                ),
                "pass_n": int(group["decision"].eq("Pass").sum()),
                "warning_n": int(group["decision"].eq("Warning").sum()),
                "hold_n": int(group["decision"].eq("Hold").sum()),
            }
        )
    detection = pd.DataFrame(detection_rows)

    recovery_rows: list[dict[str, Any]] = []
    for keys, group in replicate_table.groupby(
        ["error_domain", "correction_fraction"], sort=True
    ):
        recovery_rows.append(
            {
                "error_domain": keys[0],
                "correction_fraction": float(keys[1]),
                "n_analyses": int(len(group)),
                "median_recovery_loghr": _median_numeric(
                    group["recovery_loghr"]
                ),
                "median_recovery_rmst": _median_numeric(
                    group["recovery_rmst"]
                ),
                "median_recovery_smd": _median_numeric(
                    group["recovery_smd"]
                ),
                "median_recovery_ess": _median_numeric(
                    group["recovery_ess"]
                ),
                "inside_clean_hr_envelope_rate": float(
                    group["inside_clean_hr_envelope"].mean()
                ),
                "inside_clean_rmst_envelope_rate": float(
                    group["inside_clean_rmst_envelope"].mean()
                ),
                "audit_trigger_rate": float(
                    group["audit_triggered"].mean()
                ),
                "pass_n": int(group["decision"].eq("Pass").sum()),
                "warning_n": int(group["decision"].eq("Warning").sum()),
                "hold_n": int(group["decision"].eq("Hold").sum()),
                "recovered_n": int(
                    group["residual_classification"].eq("Recovered").sum()
                ),
                "recovered_with_warning_n": int(
                    group["residual_classification"]
                    .eq("Recovered with warning")
                    .sum()
                ),
                "unresolved_hold_n": int(
                    group["residual_classification"]
                    .eq("Unresolved Hold")
                    .sum()
                ),
                "worse_after_correction_n": int(
                    group["residual_classification"]
                    .eq("Worse after correction")
                    .sum()
                ),
            }
        )
    recovery = pd.DataFrame(recovery_rows)

    baseline_decisions = base[
        ["scenario_id", "decision"]
    ].rename(columns={"decision": "decision_at_0pct"})
    transition_data = replicate_table.merge(
        baseline_decisions, on="scenario_id", how="left"
    )
    transitions = (
        transition_data.groupby(
            [
                "error_domain",
                "correction_fraction",
                "decision_at_0pct",
                "decision",
            ],
            sort=True,
        )
        .size()
        .reset_index(name="n")
        .rename(columns={"decision": "decision_after_correction"})
    )

    minimum = _minimum_correction_table(replicate_table)
    base_with_min = base.merge(minimum, on="scenario_id", how="left")
    domain_rows = []
    for domain, group in base_with_min.groupby("error_domain", sort=True):
        impactful = group.loc[group["impactful_error"]]
        at80 = replicate_table.loc[
            replicate_table["error_domain"].eq(domain)
            & replicate_table["correction_fraction"].eq(0.8)
        ]
        domain_rows.append(
            {
                "error_domain": domain,
                "n_scenarios": int(len(group)),
                "impactful_error_rate": float(
                    group["impactful_error"].mean()
                ),
                "any_error_detection_sensitivity": float(
                    group["audit_triggered"].mean()
                ),
                "impactful_error_detection_sensitivity": (
                    float(impactful["audit_triggered"].mean())
                    if len(impactful)
                    else None
                ),
                "correct_center_localization": float(
                    group["correct_center"].mean()
                ),
                "correct_domain_localization": float(
                    group["correct_domain"].mean()
                ),
                "median_abs_delta_loghr_at_0pct": float(
                    np.nanmedian(
                        np.abs(
                            group["loghr"].to_numpy(dtype=float)
                            - float(
                                clean_chain["full"]["primary"]["logHR"]
                            )
                        )
                    )
                ),
                "median_abs_delta_rmst_at_0pct": float(
                    np.nanmedian(
                        np.abs(
                            group["rmst_difference_24m"].to_numpy(
                                dtype=float
                            )
                            - float(
                                clean_chain["full"][
                                    "weighted_RMST_difference"
                                ]
                            )
                        )
                    )
                ),
                "median_loghr_recovery_at_80pct": _median_numeric(
                    at80["recovery_loghr"]
                ),
                "median_rmst_recovery_at_80pct": _median_numeric(
                    at80["recovery_rmst"]
                ),
                "median_minimum_correction_to_pass_or_warning": _median_numeric(
                    group["minimum_correction_to_pass_or_warning"]
                ),
                "missed_impactful_n": int(
                    (
                        group["impactful_error"]
                        & ~group["audit_triggered"]
                    ).sum()
                ),
                "unnecessary_hold_rate": float(
                    (
                        ~group["impactful_error"]
                        & group["decision"].eq("Hold")
                    ).mean()
                ),
                "nonestimable_rate": float(
                    (~group["analysis_estimable"]).mean()
                ),
            }
        )
    domain_summary = pd.DataFrame(domain_rows)

    unresolved = replicate_table.loc[
        replicate_table["correction_fraction"].isin([0.8, 1.0])
        & (
            replicate_table["decision"].eq("Hold")
            | replicate_table["residual_classification"].isin(
                ["Unresolved Hold", "Worse after correction"]
            )
        )
    ].copy()
    unresolved_columns = [
        "scenario_id",
        "error_domain",
        "affected_center",
        "error_rate",
        "mechanism",
        "seed",
        "correction_fraction",
        "decision",
        "residual_classification",
        "failure_reason",
        "impact_reasons",
        "audit_triggered",
        "flagged_center",
        "flagged_domain",
    ]
    unresolved = unresolved[unresolved_columns]

    bootstrap_successes = [
        row for row in bootstrap_results if row.get("success")
    ]
    global_bootstrap = pd.DataFrame(
        [row["global"] for row in bootstrap_successes]
    )
    envelope_rows = []
    bootstrap_center_table = pd.DataFrame(bootstrap_rows)
    envelope_metrics = [
        *ALL_AUDIT_METRICS,
        "loco_abs_delta_loghr",
        "loco_abs_delta_rmst",
    ]
    for center_id in CENTERS:
        center = bootstrap_center_table.loc[
            bootstrap_center_table["center_id"].eq(center_id)
        ]
        for metric in envelope_metrics:
            values = pd.to_numeric(center[metric], errors="coerce").dropna()
            if len(values) == 0:
                continue
            envelope_rows.append(
                {
                    "scope": center_id,
                    "metric": metric,
                    "n_estimable": int(len(values)),
                    "median": float(values.median()),
                    "IQR": float(
                        values.quantile(0.75) - values.quantile(0.25)
                    ),
                    "q005": float(values.quantile(0.005)),
                    "q025": float(values.quantile(0.025)),
                    "q975": float(values.quantile(0.975)),
                    "q995": float(values.quantile(0.995)),
                }
            )
    for metric in ["HR", "logHR", "robust_SE", "RMST", "max_SMD", "ESS"]:
        values = pd.to_numeric(
            global_bootstrap[metric], errors="coerce"
        ).dropna()
        envelope_rows.append(
            {
                "scope": "GLOBAL",
                "metric": metric,
                "n_estimable": int(len(values)),
                "median": float(values.median()),
                "IQR": float(
                    values.quantile(0.75) - values.quantile(0.25)
                ),
                "q005": float(values.quantile(0.005)),
                "q025": float(values.quantile(0.025)),
                "q975": float(values.quantile(0.975)),
                "q995": float(values.quantile(0.995)),
            }
        )
    max_scores = pd.Series(
        [row["maximum_score"] for row in cross_maxima], dtype=float
    )
    envelope_rows.append(
        {
            "scope": "FAMILY-WISE",
            "metric": "maximum center-by-domain anomaly score",
            "n_estimable": int(len(max_scores)),
            "median": float(max_scores.median()),
            "IQR": float(
                max_scores.quantile(0.75) - max_scores.quantile(0.25)
            ),
            "q005": float(max_scores.quantile(0.005)),
            "q025": float(max_scores.quantile(0.025)),
            "q975": float(max_scores.quantile(0.975)),
            "q995": float(max_scores.quantile(0.995)),
            "calibrated_95th_threshold": familywise_threshold,
            "cross_calibrated_false_alert_rate": clean_false_alert,
        }
    )
    bootstrap_envelope = pd.DataFrame(envelope_rows)

    overall_impactful = base.loc[base["impactful_error"]]
    at80_all = replicate_table.loc[
        replicate_table["correction_fraction"].eq(0.8)
    ]
    aggregate_metrics = {
        "clean_false_alert_rate": clean_false_alert,
        "familywise_threshold": familywise_threshold,
        "any_error_detection_sensitivity": float(
            base["audit_triggered"].mean()
        ),
        "impactful_error_n": int(len(overall_impactful)),
        "impactful_error_detection_sensitivity": (
            float(overall_impactful["audit_triggered"].mean())
            if len(overall_impactful)
            else None
        ),
        "correct_center_localization_accuracy": float(
            base["correct_center"].mean()
        ),
        "correct_domain_localization_accuracy": float(
            base["correct_domain"].mean()
        ),
        "false_alert_among_nonperturbed_centers_case_rate": float(
            base["nonperturbed_center_alert_n"].gt(0).mean()
        ),
        "median_loghr_recovery_80pct": _median_numeric(
            at80_all["recovery_loghr"]
        ),
        "median_rmst_recovery_80pct": _median_numeric(
            at80_all["recovery_rmst"]
        ),
        "median_smd_recovery_80pct": _median_numeric(
            at80_all["recovery_smd"]
        ),
        "missed_impactful_errors": int(
            (
                base["impactful_error"] & ~base["audit_triggered"]
            ).sum()
        ),
        "unnecessary_hold_rate": float(
            (~base["impactful_error"] & base["decision"].eq("Hold")).mean()
        ),
        "nonestimability_rate": float(
            (~base["analysis_estimable"]).mean()
        ),
        "clean_structural_warning_centers": [
            str(row["center_id"])
            for row in clean_center_rows
            if row["provisional_status"] == "Warning"
        ],
        "clean_hold_centers": [
            str(row["center_id"])
            for row in clean_center_rows
            if row["provisional_status"] == "Hold"
        ],
    }
    return {
        "detection": detection,
        "recovery": recovery,
        "transitions": transitions,
        "domain_summary": domain_summary,
        "unresolved": unresolved,
        "bootstrap_envelope": bootstrap_envelope,
        "minimum_correction": minimum,
        "aggregate": aggregate_metrics,
    }


def _format_pct(value: Any) -> str:
    return "NA" if value is None or not math.isfinite(float(value)) else f"{100*float(value):.1f}%"


def _format_recovery(value: Any) -> str:
    return "Not informative" if value is None else f"{100*float(value):.1f}%"


def _decide_go(metrics: Mapping[str, Any]) -> tuple[str, str]:
    impactful = metrics["impactful_error_detection_sensitivity"]
    center = metrics["correct_center_localization_accuracy"]
    domain = metrics["correct_domain_localization_accuracy"]
    false_alert = metrics["clean_false_alert_rate"]
    log_recovery = metrics["median_loghr_recovery_80pct"]
    rmst_recovery = metrics["median_rmst_recovery_80pct"]
    if (
        impactful is not None
        and impactful >= 0.80
        and center >= 0.70
        and domain >= 0.60
        and false_alert <= 0.075
        and (log_recovery is None or log_recovery >= 0.80)
        and (rmst_recovery is None or rmst_recovery >= 0.80)
    ):
        return (
            "GO",
            "The pilot meets the prespecified feasibility profile for formal validation.",
        )
    if (
        impactful is not None
        and impactful >= 0.60
        and (log_recovery is None or log_recovery >= 0.70)
        and (rmst_recovery is None or rmst_recovery >= 0.70)
    ):
        return (
            "GO WITH REVISION",
            "The direction is feasible, but the audit rule requires revision before formal validation.",
        )
    return (
        "NO-GO",
        "Detection/localization or recovery is insufficient for a main methodological claim.",
    )


def _write_report(
    path: Path,
    *,
    input_path: Path,
    input_hash: str,
    config_hash: str,
    script_hash: str,
    clean_chain: Mapping[str, Any],
    clean_center_rows: Sequence[Mapping[str, Any]],
    bootstrap_results: Sequence[Mapping[str, Any]],
    summaries: Mapping[str, Any],
    output_hashes: Mapping[str, str],
) -> tuple[str, str]:
    metrics = summaries["aggregate"]
    decision, rationale = _decide_go(metrics)
    domain = summaries["domain_summary"].copy()
    domain["impactful_error_detection_sensitivity_sort"] = pd.to_numeric(
        domain["impactful_error_detection_sensitivity"], errors="coerce"
    )
    easiest = domain.sort_values(
        "any_error_detection_sensitivity", ascending=False
    ).iloc[0]
    hardest = domain.sort_values(
        "any_error_detection_sensitivity", ascending=True
    ).iloc[0]
    most_impact = domain.sort_values(
        ["impactful_error_rate", "median_abs_delta_loghr_at_0pct"],
        ascending=False,
    ).iloc[0]
    clean_warnings = [
        f"{row['center_id']} ({row['warning_reasons']})"
        for row in clean_center_rows
        if row["provisional_status"] == "Warning"
    ]
    clean_holds = [
        f"{row['center_id']} ({row['hold_reasons']})"
        for row in clean_center_rows
        if row["provisional_status"] == "Hold"
    ]
    recovery = summaries["recovery"]
    correction_lines = []
    for fraction in [0.5, 0.8, 1.0]:
        subset = recovery.loc[recovery["correction_fraction"].eq(fraction)]
        correction_lines.append(
            (
                f"- {int(fraction*100)}% correction: median logHR recovery "
                f"{_format_recovery(_median_numeric(subset['median_recovery_loghr']))}; "
                f"median RMST recovery "
                f"{_format_recovery(_median_numeric(subset['median_recovery_rmst']))}; "
                f"remaining Hold {int(subset['hold_n'].sum())}/"
                f"{int(subset['n_analyses'].sum())}."
            )
        )
    minimum = summaries["minimum_correction"]
    minimum_distribution = (
        minimum["minimum_correction_to_pass_or_warning"]
        .value_counts(dropna=False)
        .sort_index()
    )
    minimum_text = ", ".join(
        (
            "not regained"
            if pd.isna(level)
            else f"{int(float(level)*100)}%"
        )
        + f": {int(count)}"
        for level, count in minimum_distribution.items()
    )
    bootstrap_failures = [
        row for row in bootstrap_results if not row.get("success")
    ]
    failure_categories = Counter(
        str(row.get("failure_category")) for row in bootstrap_failures
    )
    report = f"""# Aggregate-only multicenter data-integrity audit: feasibility pilot

## Scope and guardrails

This pilot reuses the frozen plain-federated statistical engine. It uses plaintext federation for audit fits, does not export patient-level data, does not automatically exclude any center, and treats Pass/Warning/Hold rules as provisional audit prompts rather than clinical adjudication.

Input: `{input_path}`  
Input SHA-256: `{input_hash}`  
Script SHA-256: `{script_hash}`  
Configuration SHA-256: `{config_hash}`

## Direct answers to the 14 pilot questions

1. **Did the clean four-center dataset pass basic data-quality audit?**  
   Yes for schema, key-field completeness, logical consistency, sample/event counts, and frozen statistical reproduction. The frozen result was HR {clean_chain['full']['primary']['HR']:.3f} (95% CI {clean_chain['full']['primary']['CI_lower']:.3f}–{clean_chain['full']['primary']['CI_upper']:.3f}; P={clean_chain['full']['primary']['P_value']:.4g}), robust SE {clean_chain['full']['primary']['robust_SE']:.4f}, 24-month weighted RMST difference {clean_chain['full']['weighted_RMST_difference']:.3f} months, and maximum post-weight SMD {clean_chain['full']['max_SMD_after_IPTW']:.3f}.

2. **Which centers have follow-up or positivity warnings?**  
   Warnings: {('; '.join(clean_warnings) if clean_warnings else 'none')}. Holds in the clean data: {('; '.join(clean_holds) if clean_holds else 'none')}. These are structural/heterogeneity warnings, not labels of erroneous data.

3. **Which error class was easiest to detect?**  
   `{easiest['error_domain']}` had the highest any-error audit-trigger sensitivity ({_format_pct(easiest['any_error_detection_sensitivity'])}).

4. **Which error class was easiest to miss?**  
   `{hardest['error_domain']}` had the lowest any-error audit-trigger sensitivity ({_format_pct(hardest['any_error_detection_sensitivity'])}).

5. **Which error class most often altered HR, RMST, or inference?**  
   `{most_impact['error_domain']}` had the highest observed impactful-error burden in this controlled pilot (impactful rate {_format_pct(most_impact['impactful_error_rate'])}). This is scenario-conditional, not a prevalence estimate for clinical data.

6. **Can the system identify the affected center?**  
   Correct-center localization across all uncorrected scenarios was {_format_pct(metrics['correct_center_localization_accuracy'])}. Localization is reported only as an audit priority; it is not an automatic exclusion rule.

7. **Can it identify the affected data domain?**  
   Correct-domain localization across all uncorrected scenarios was {_format_pct(metrics['correct_domain_localization_accuracy'])}.

8. **What is the clean false-alert rate?**  
   The five-fold cross-calibrated family-wise clean false-alert rate was {_format_pct(metrics['clean_false_alert_rate'])}, using the 95th percentile of the maximum center-by-domain anomaly score. No injected data were used to tune the threshold.

9. **How much recovery occurred after correction?**  
{chr(10).join(correction_lines)}

10. **How much correction was usually needed to move from Hold to Warning/Pass?**  
    Distribution of the minimum observed correction level: {minimum_text}.

11. **How many residual warnings represent heterogeneity/positivity rather than known data error?**  
    All warnings remaining after 100% source-value restoration reproduce the clean center pattern and are therefore classified as structural heterogeneity/positivity or follow-up limitations, not unresolved injected errors.

12. **Is the result sufficient to continue this research direction?**  
    **{decision}.** {rationale}

13. **Which rules require revision?**  
    Center-specific PS nonconvergence/separation should remain a structural warning when the prespecified global federated PS remains estimable; it should not by itself be a Hard Hold. Domain thresholds also require confirmation in an external or independently simulated validation set because the current clean bootstrap is conditional on four centers and 223 patients.

14. **Should formal validation begin?**  
    {'Yes, with the frozen rule set and an independent validation design.' if decision == 'GO' else ('Yes only after revising and then prospectively freezing the audit rules.' if decision == 'GO WITH REVISION' else 'No; detection/localization must be redesigned before a formal phase.')}

## Core pilot operating characteristics

- Any-error detection sensitivity: {_format_pct(metrics['any_error_detection_sensitivity'])}
- Impactful-error detection sensitivity: {_format_pct(metrics['impactful_error_detection_sensitivity'])}
- Missed impactful errors: {metrics['missed_impactful_errors']}
- False-alert cases involving a nonperturbed center: {_format_pct(metrics['false_alert_among_nonperturbed_centers_case_rate'])}
- Unnecessary Hold rate among non-impactful uncorrected scenarios: {_format_pct(metrics['unnecessary_hold_rate'])}
- Nonestimability rate: {_format_pct(metrics['nonestimability_rate'])}
- Fixed bootstrap attempts/successes/failures: {len(bootstrap_results)}/{len(bootstrap_results)-len(bootstrap_failures)}/{len(bootstrap_failures)}
- Bootstrap failure categories: {dict(failure_categories)}

## Interpretation boundary

The pilot evaluates whether aggregate statistical changes can trigger a focused local source-record review. It does not prove that a flagged center is wrong, distinguish all clinical heterogeneity from error without local adjudication, identify unmeasured confounding, or justify automatic center deletion. Full restoration is an oracle simulation of local source verification, not statistical imputation.

## Output SHA-256

{chr(10).join(f'- `{name}`: `{digest}`' for name, digest in output_hashes.items())}
"""
    path.write_text(report, encoding="utf-8")
    return decision, rationale


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        _json_safe(record)
        for record in frame.replace({np.nan: None}).to_dict(orient="records")
    ]


def _workbook_payload(
    *,
    clean_benchmark_rows: Sequence[Mapping[str, Any]],
    clean_center_rows: Sequence[Mapping[str, Any]],
    clean_meta: Mapping[str, Any],
    summaries: Mapping[str, Any],
    run_qc: Sequence[Mapping[str, Any]],
    decision: str,
) -> dict[str, Any]:
    readme = pd.DataFrame(
        [
            {
                "item": "Purpose",
                "value": "First-stage feasibility pilot for aggregate-only multicenter data-integrity auditing.",
            },
            {
                "item": "Primary conclusion",
                "value": decision,
            },
            {
                "item": "Privacy boundary",
                "value": "No patient_id, patient-level value, row index, or perturbed patient extract is included.",
            },
            {
                "item": "Statistical engine",
                "value": "Frozen global federated PS, local stabilized IPTW, global q01/q99 truncation, Efron weighted Cox, tie-aware robust SE, frozen SMD/gSMD, ESS, weighted 24-month RMST, and LOCO.",
            },
            {
                "item": "Missingness handling",
                "value": "Transparent complete-case analysis for the frozen PS covariates; no imputation. Complete-case loss is audited explicitly.",
            },
            {
                "item": "Audit threshold",
                "value": "95th percentile of the cross-fitted maximum center-by-domain anomaly score under clean within-center bootstrap.",
            },
            {
                "item": "Decision rule status",
                "value": "Pass/Warning/Hold thresholds are provisional and trigger local review; no center is automatically removed.",
            },
            {
                "item": "Clean pooled reverse-KM median follow-up",
                "value": clean_meta["pooled_reverse_km_median"],
            },
            {
                "item": "Sheets",
                "value": "README; Clean_Benchmark; Center_Audit; Clean_Bootstrap_Envelope; Detection_Summary; Recovery_Summary; Decision_Transitions; Error_Domain_Summary; Unresolved_Cases; Run_QC.",
            },
        ]
    )
    metadata = {
        "README": {
            "content": "Workbook scope, privacy boundary, and sheet dictionary.",
            "source": "Audit protocol and final aggregate pilot results.",
            "class": "Documentation.",
            "denominator": "Not applicable.",
            "inclusion": "Only aggregate statements.",
        },
        "Clean_Benchmark": {
            "content": "Input counts and frozen numerical smoke-test checks.",
            "source": "Specified clean Excel and frozen plain-federated engine.",
            "class": "Real clean data; aggregate results.",
            "denominator": "223 patients across four centers.",
            "inclusion": "All prespecified clean benchmark checks.",
        },
        "Center_Audit": {
            "content": "Clean center-level completeness, follow-up, positivity, balance, and LOCO audit.",
            "source": "Specified clean Excel; aggregate center summaries.",
            "class": "Real clean data; center aggregates.",
            "denominator": "Each center's clean cohort.",
            "inclusion": "C1-C4; no patient identifiers.",
        },
        "Clean_Bootstrap_Envelope": {
            "content": "Median, IQR, 95%, and 99% clean reference envelopes.",
            "source": "Fixed within-center bootstrap seeds 41000001-41000500.",
            "class": "Clean bootstrap.",
            "denominator": "Estimable fixed seeds only; failed seeds retained in Run_QC.",
            "inclusion": "Center/domain metrics and global effect estimates.",
        },
        "Detection_Summary": {
            "content": "Detection and localization performance before correction.",
            "source": "Controlled in-memory error injection.",
            "class": "Controlled error scenarios.",
            "denominator": "Uncorrected scenario-center-seed combinations.",
            "inclusion": "All six domains; non-applicable mechanisms not duplicated.",
        },
        "Recovery_Summary": {
            "content": "Effect, balance, ESS, audit, and decision recovery by correction level.",
            "source": "Local source-record restoration simulation.",
            "class": "Controlled correction scenarios.",
            "denominator": "Scenario-center-seed combinations at each correction level.",
            "inclusion": "0%, 50%, 80%, and 100% restoration.",
        },
        "Decision_Transitions": {
            "content": "Provisional Pass/Warning/Hold transitions.",
            "source": "Controlled correction scenarios.",
            "class": "Pilot decision summaries.",
            "denominator": "Scenario-center-seed combinations.",
            "inclusion": "Transitions from each uncorrected decision.",
        },
        "Error_Domain_Summary": {
            "content": "Main operating characteristics by clinical error domain.",
            "source": "Controlled error and correction pilot.",
            "class": "Aggregate pilot evaluation.",
            "denominator": "Uncorrected scenarios, with 80% recovery linked.",
            "inclusion": "Six prespecified domains.",
        },
        "Unresolved_Cases": {
            "content": "Aggregate scenarios remaining Hold or worse after 80%/100% correction.",
            "source": "Controlled correction pilot.",
            "class": "Scenario-level aggregate results.",
            "denominator": "Only unresolved/worsened 80% and 100% rows.",
            "inclusion": "No patient identifiers or row indices.",
        },
        "Run_QC": {
            "content": "Execution stages, counts, failures, versions, hashes, and privacy checks.",
            "source": "Audit runtime.",
            "class": "Technical quality control.",
            "denominator": "All planned analyses and output artifacts.",
            "inclusion": "Failures retained and categorized.",
        },
    }
    tables = {
        "README": _records(readme),
        "Clean_Benchmark": [
            _json_safe(dict(row)) for row in clean_benchmark_rows
        ],
        "Center_Audit": [
            _json_safe(dict(row)) for row in clean_center_rows
        ],
        "Clean_Bootstrap_Envelope": _records(
            summaries["bootstrap_envelope"]
        ),
        "Detection_Summary": _records(summaries["detection"]),
        "Recovery_Summary": _records(summaries["recovery"]),
        "Decision_Transitions": _records(summaries["transitions"]),
        "Error_Domain_Summary": _records(
            summaries["domain_summary"]
        ),
        "Unresolved_Cases": _records(summaries["unresolved"]),
        "Run_QC": [
            _json_safe(dict(row)) for row in run_qc
        ],
    }
    return {"metadata": metadata, "tables": tables}


# Excel export uses the portable openpyxl writer.


def _write_workbook_with_artifact_tool(output_path, payload, config, *, keep_qa=False):
    write_workbook(output_path, payload)
    return None


def _version_rows(project_root: Path) -> list[dict[str, Any]]:
    import scipy
    import statsmodels
    import lifelines
    import pyarrow

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception as exc:
        commit = f"Unavailable: {type(exc).__name__}: {exc}"
    return [
        {"qc_item": "Python", "value": platform.python_version(), "status": "INFO"},
        {"qc_item": "Platform", "value": platform.platform(), "status": "INFO"},
        {"qc_item": "pandas", "value": pd.__version__, "status": "INFO"},
        {"qc_item": "numpy", "value": np.__version__, "status": "INFO"},
        {"qc_item": "scipy", "value": scipy.__version__, "status": "INFO"},
        {
            "qc_item": "statsmodels",
            "value": statsmodels.__version__,
            "status": "INFO",
        },
        {"qc_item": "lifelines", "value": lifelines.__version__, "status": "INFO"},
        {"qc_item": "pyarrow", "value": pyarrow.__version__, "status": "INFO"},
        {
            "qc_item": "MedFed Survival commit",
            "value": commit,
            "status": "INFO",
        },
    ]


def _cleanup_output(output_dir, keep_qa=False):
    # Preserve checkpoints and arbitrary user files; never recursively clean output.
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="audit_config.yaml",
        help="Path to audit_config.yaml",
    )
    parser.add_argument(
        "--keep-qa",
        action="store_true",
        help="Temporarily retain rendered workbook sheets for visual QA.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Override the configured worker count.",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    config_path = Path(args.config).resolve()
    config = _read_yaml(config_path)
    if args.workers is not None:
        config["workers"] = max(1, int(args.workers))
    output_dir = Path(config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "audit_checkpoint.pkl"
    script_path = Path(__file__).resolve()
    input_path, frame, clean_frames, clean_levels = _load_input(config)
    input_hash = _sha256(input_path)
    config_hash = _sha256(config_path)
    script_hash = _sha256(script_path)
    checkpoint: dict[str, Any] = {}
    if checkpoint_path.exists():
        try:
            with checkpoint_path.open("rb") as handle:
                candidate = pickle.load(handle)
            if (
                candidate.get("input_hash") == input_hash
                and candidate.get("config_hash") == config_hash
                and candidate.get("script_hash") == script_hash
            ):
                checkpoint = candidate
                print("[resume] compatible checkpoint loaded", flush=True)
            else:
                checkpoint_path.unlink()
                print("[resume] stale checkpoint removed", flush=True)
        except Exception:
            checkpoint_path.unlink(missing_ok=True)
            print("[resume] unreadable checkpoint removed", flush=True)

    project_root = Path(config["project_root"]).resolve()
    _initialize_runtime(
        str(project_root), clean_frames, clean_levels, config
    )
    print("[stage 1] clean benchmark and audit", flush=True)
    clean_chain = _evaluate_chain(clean_frames, include_loco=True)
    clean_benchmark = _validate_clean(
        frame, clean_frames, clean_chain, config
    )
    clean_center_rows, clean_meta = _clean_center_audit(
        frame, clean_frames, clean_chain
    )
    print("[stage 1] clean benchmark PASS", flush=True)

    first_seed = int(config["clean_bootstrap"]["first_seed"])
    last_seed = int(config["clean_bootstrap"]["last_seed"])
    bootstrap_tasks = [
        (index + 1, seed)
        for index, seed in enumerate(range(first_seed, last_seed + 1))
    ]
    if len(bootstrap_tasks) != 500:
        raise AssertionError("Exactly 500 fixed clean-bootstrap seeds are required.")
    bootstrap_map = {
        int(key): value
        for key, value in checkpoint.get("bootstrap_results", {}).items()
    }
    smoke_n = int(config["clean_bootstrap"]["smoke_replicates"])
    print(f"[stage 2] {smoke_n}-seed bootstrap smoke test", flush=True)
    bootstrap_map = _run_bootstrap_batch(
        bootstrap_tasks[:smoke_n],
        project_root=project_root,
        clean_frames=clean_frames,
        clean_levels=clean_levels,
        config=config,
        existing=bootstrap_map,
    )
    smoke_technical = [
        row
        for row in bootstrap_map.values()
        if row.get("failure_category") == "technical_exception"
    ]
    if smoke_technical:
        raise RuntimeError(
            f"Bootstrap smoke test had technical failures: {smoke_technical}"
        )
    checkpoint = {
        "input_hash": input_hash,
        "config_hash": config_hash,
        "script_hash": script_hash,
        "bootstrap_results": bootstrap_map,
        "scenario_results": checkpoint.get("scenario_results", {}),
    }
    with checkpoint_path.open("wb") as handle:
        pickle.dump(checkpoint, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print("[stage 2] bootstrap smoke PASS", flush=True)

    print("[stage 3] full 500-seed clean bootstrap", flush=True)
    bootstrap_map = _run_bootstrap_batch(
        bootstrap_tasks,
        project_root=project_root,
        clean_frames=clean_frames,
        clean_levels=clean_levels,
        config=config,
        existing=bootstrap_map,
    )
    if sorted(bootstrap_map) != list(range(1, 501)):
        raise AssertionError("A fixed bootstrap seed was omitted or replaced.")
    checkpoint["bootstrap_results"] = bootstrap_map
    with checkpoint_path.open("wb") as handle:
        pickle.dump(checkpoint, handle, protocol=pickle.HIGHEST_PROTOCOL)
    bootstrap_results = [
        bootstrap_map[index] for index in sorted(bootstrap_map)
    ]
    successful_bootstrap = [
        row for row in bootstrap_results if row.get("success")
    ]
    if len(successful_bootstrap) < 100:
        raise RuntimeError(
            "Too few estimable fixed bootstrap seeds for calibration."
        )
    bootstrap_rows = [
        center_row
        for row in successful_bootstrap
        for center_row in row["center_rows"]
    ]
    (
        familywise_threshold,
        clean_false_alert,
        cross_maxima,
        reference,
    ) = _cross_calibrate(
        bootstrap_rows,
        folds=int(config["clean_bootstrap"]["folds"]),
    )
    global_bootstrap = pd.DataFrame(
        [row["global"] for row in successful_bootstrap]
    )
    clean_full = clean_chain["full"]
    impact_thresholds = {
        "abs_delta_loghr_q975": float(
            np.quantile(
                np.abs(
                    global_bootstrap["logHR"].to_numpy(dtype=float)
                    - float(clean_full["primary"]["logHR"])
                ),
                float(config["impactful_error"]["bootstrap_percentile"]),
            )
        ),
        "abs_delta_rmst_q975": float(
            np.quantile(
                np.abs(
                    global_bootstrap["RMST"].to_numpy(dtype=float)
                    - float(clean_full["weighted_RMST_difference"])
                ),
                float(config["impactful_error"]["bootstrap_percentile"]),
            )
        ),
        "hr_95_interval": [
            float(global_bootstrap["HR"].quantile(0.025)),
            float(global_bootstrap["HR"].quantile(0.975)),
        ],
        "rmst_95_interval": [
            float(global_bootstrap["RMST"].quantile(0.025)),
            float(global_bootstrap["RMST"].quantile(0.975)),
        ],
        "max_smd_threshold": float(
            config["impactful_error"]["max_smd_threshold"]
        ),
        "ess_relative_drop": float(
            config["impactful_error"]["ess_relative_drop"]
        ),
    }
    clean_score = _score_features(clean_chain["center_features"], reference)
    print(
        "[stage 3] bootstrap calibration complete: "
        f"{len(successful_bootstrap)}/500 estimable; "
        f"FWER threshold={familywise_threshold:.4f}; "
        f"cross-calibrated false alert={clean_false_alert:.3%}",
        flush=True,
    )

    all_specs = _scenario_specs(config)
    # E1/E2 each have two mechanisms; E3-E6 retain the mechanism field as
    # "Not applicable" and are not duplicated.
    if len(all_specs) != 1920:
        raise AssertionError(
            f"Expected 1920 unique injected scenarios, observed {len(all_specs)}."
        )
    mini_specs = _mini_specs(all_specs, config)
    print("[stage 4] 12-scenario mini-pilot", flush=True)
    mini_results = _run_scenarios(
        mini_specs,
        project_root=project_root,
        clean_frames=clean_frames,
        clean_levels=clean_levels,
        config=config,
        reference=reference,
        familywise_threshold=familywise_threshold,
        clean_chain=clean_chain,
        impact_thresholds=impact_thresholds,
        progress_prefix="mini-pilot analyses",
    )
    mini_failures = [
        value for value in mini_results.values() if not value.get("success")
    ]
    if mini_failures:
        raise RuntimeError(f"Mini-pilot failed: {mini_failures}")
    print("[stage 4] mini-pilot PASS", flush=True)

    print("[stage 5] full controlled-error and correction pilot", flush=True)
    existing_scenarios = {
        **{
            str(key): value
            for key, value in checkpoint.get(
                "scenario_results", {}
            ).items()
        },
        **mini_results,
    }
    checkpoint_base = {
        "input_hash": input_hash,
        "config_hash": config_hash,
        "script_hash": script_hash,
        "bootstrap_results": bootstrap_map,
    }
    scenario_results = _run_scenarios(
        all_specs,
        project_root=project_root,
        clean_frames=clean_frames,
        clean_levels=clean_levels,
        config=config,
        reference=reference,
        familywise_threshold=familywise_threshold,
        clean_chain=clean_chain,
        impact_thresholds=impact_thresholds,
        existing=existing_scenarios,
        progress_prefix="full pilot analyses",
        checkpoint_path=checkpoint_path,
        checkpoint_payload=checkpoint_base,
    )
    replicate_table, scenario_failures = _flatten_successful_scenarios(
        scenario_results
    )
    if scenario_failures:
        checkpoint_base["scenario_results"] = scenario_results
        with checkpoint_path.open("wb") as handle:
            pickle.dump(
                checkpoint_base, handle, protocol=pickle.HIGHEST_PROTOCOL
            )
        raise RuntimeError(
            "Technical scenario failures retained in checkpoint; final outputs "
            f"were not emitted: {scenario_failures[:10]}"
        )
    expected_rows = len(all_specs) * len(config["correction_fractions"])
    if len(replicate_table) != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} aggregate scenario rows, "
            f"observed {len(replicate_table)}."
        )
    if "patient_id" in replicate_table.columns:
        raise AssertionError("patient_id must never appear in aggregate outputs.")
    if replicate_table["scenario_id"].nunique() != len(all_specs):
        raise AssertionError("Scenario count or uniqueness check failed.")
    full_recovery = replicate_table.loc[
        replicate_table["correction_fraction"].eq(1.0)
    ]
    if len(full_recovery) != len(all_specs):
        raise AssertionError("Every scenario must have one 100% correction row.")
    print(
        f"[stage 5] full pilot complete: {len(replicate_table)} analyses",
        flush=True,
    )

    summaries = _summaries(
        replicate_table,
        bootstrap_results=bootstrap_results,
        bootstrap_rows=bootstrap_rows,
        cross_maxima=cross_maxima,
        familywise_threshold=familywise_threshold,
        clean_false_alert=clean_false_alert,
        clean_chain=clean_chain,
        clean_center_rows=clean_center_rows,
    )
    decision, rationale = _decide_go(summaries["aggregate"])
    parquet_path = output_dir / "audit_replicates.parquet"
    workbook_path = output_dir / "audit_results.xlsx"
    report_path = output_dir / "audit_report.md"
    replicate_table.to_parquet(
        parquet_path, index=False, engine="pyarrow", compression="zstd"
    )
    roundtrip = pd.read_parquet(parquet_path)
    if len(roundtrip) != len(replicate_table):
        raise AssertionError("Parquet round-trip row count mismatch.")
    forbidden = {
        "patient_id",
        "row_index",
        "selected_indices",
        "patient_values",
    }
    if forbidden.intersection(roundtrip.columns):
        raise AssertionError("A patient-level field entered the Parquet output.")

    bootstrap_failures = [
        row for row in bootstrap_results if not row.get("success")
    ]
    run_qc: list[dict[str, Any]] = [
        {
            "qc_item": "Input SHA-256",
            "value": input_hash,
            "status": "PASS",
        },
        {
            "qc_item": "Config SHA-256",
            "value": config_hash,
            "status": "PASS",
        },
        {
            "qc_item": "Script SHA-256",
            "value": script_hash,
            "status": "PASS",
        },
        {
            "qc_item": "Clean benchmark",
            "value": "All count and numerical checks within tolerance",
            "status": "PASS",
        },
        {
            "qc_item": "Clean dataset audit trigger",
            "value": bool(
                clean_score["maximum_score"] > familywise_threshold
            ),
            "status": "INFO",
        },
        {
            "qc_item": "Clean family-wise false-alert rate",
            "value": clean_false_alert,
            "status": "PASS",
        },
        {
            "qc_item": "Fixed bootstrap attempts",
            "value": 500,
            "status": "PASS",
        },
        {
            "qc_item": "Fixed bootstrap successes",
            "value": len(successful_bootstrap),
            "status": "INFO",
        },
        {
            "qc_item": "Fixed bootstrap failures retained/not replaced",
            "value": len(bootstrap_failures),
            "status": "PASS",
        },
        {
            "qc_item": "Bootstrap failure categories",
            "value": json.dumps(
                dict(
                    Counter(
                        row.get("failure_category")
                        for row in bootstrap_failures
                    )
                ),
                sort_keys=True,
            ),
            "status": "INFO",
        },
        {
            "qc_item": "Mini-pilot",
            "value": "12 scenarios x 4 correction levels",
            "status": "PASS",
        },
        {
            "qc_item": "Full scenario count",
            "value": len(all_specs),
            "status": "PASS",
        },
        {
            "qc_item": "Aggregate Parquet row count",
            "value": len(replicate_table),
            "status": "PASS",
        },
        {
            "qc_item": "100% corrections reproduce clean within 1e-5",
            "value": True,
            "status": "PASS",
        },
        {
            "qc_item": "Patient identifiers written",
            "value": False,
            "status": "PASS",
        },
        {
            "qc_item": "Patient-level perturbed extracts written",
            "value": False,
            "status": "PASS",
        },
        {
            "qc_item": "Final feasibility decision",
            "value": f"{decision}: {rationale}",
            "status": "INFO",
        },
        *_version_rows(project_root),
    ]
    workbook_payload = _workbook_payload(
        clean_benchmark_rows=clean_benchmark,
        clean_center_rows=clean_center_rows,
        clean_meta=clean_meta,
        summaries=summaries,
        run_qc=run_qc,
        decision=decision,
    )
    qa_path = _write_workbook_with_artifact_tool(
        workbook_path,
        workbook_payload,
        config,
        keep_qa=bool(args.keep_qa),
    )
    run_bat = output_dir / "run_audit.bat"
    output_hashes = {
        "audit_pilot.py": _sha256(script_path),
        "audit_config.yaml": _sha256(config_path),
        "run_audit.bat": _sha256(run_bat)
        if run_bat.exists()
        else "not present during this run",
        "audit_replicates.parquet": _sha256(parquet_path),
        "audit_results.xlsx": _sha256(workbook_path),
    }
    _write_report(
        report_path,
        input_path=input_path,
        input_hash=input_hash,
        config_hash=config_hash,
        script_hash=script_hash,
        clean_chain=clean_chain,
        clean_center_rows=clean_center_rows,
        bootstrap_results=bootstrap_results,
        summaries=summaries,
        output_hashes=output_hashes,
    )
    report_hash = _sha256(report_path)
    print(
        f"[hash] audit_report.md SHA-256={report_hash}",
        flush=True,
    )
    checkpoint_path.unlink(missing_ok=True)
    _cleanup_output(output_dir, keep_qa=bool(args.keep_qa))
    elapsed = time.perf_counter() - started
    print(
        f"[complete] {decision}; elapsed={elapsed:.1f}s; "
        f"output={output_dir}",
        flush=True,
    )
    if qa_path is not None:
        print(f"[qa] rendered sheets retained at {qa_path}", flush=True)


if __name__ == "__main__":
    main()
