#!/usr/bin/env python
"""Second-stage validation of prioritized local source-record review.

The frozen PS/IPTW/Cox/SMD/RMST definitions are imported from the first-stage
audit implementation without modifying first-stage files. Patient identifiers
and record-level priority scores exist only in process memory. Final outputs
contain scenario-level aggregate results only.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import importlib.util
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

# Resolve configuration relative to the repository, independent of shell cwd.
for _ancestor in Path(__file__).resolve().parents:
    if (_ancestor / "python" / "portability.py").is_file():
        sys.path.insert(0, str(_ancestor / "python"))
        break
from portability import resolve_config, write_workbook

import numpy as np
import pandas as pd
import yaml


CENTERS = ["C1", "C2", "C3", "C4"]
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
ERROR_DOMAIN_TO_AUDIT_DOMAIN = {
    "E1_baseline_covariate_missingness": "missingness",
    "E2_early_followup_loss": "follow-up",
    "E3_outcome_under_ascertainment": "outcome",
    "E4_outcome_over_ascertainment": "outcome",
    "E5_treatment_misclassification": "treatment",
}
V1_DOMAIN_TO_V2 = {
    "Missingness and logic": "missingness",
    "Follow-up maturity": "follow-up",
    "Outcome integrity": "outcome",
    "Treatment/positivity": "treatment",
    "Time-zero/distribution": "time-zero",
}
COMPONENTS = [
    "hard_rule",
    "propensity_treatment",
    "loghr_influence",
    "sandwich_meat",
    "rmst_influence",
]

_V1: Any = None
_RUNTIME: dict[str, Any] = {}


@dataclass(frozen=True)
class ScenarioSpec:
    dataset_type: str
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


def _load_v1(first_stage_dir: Path) -> Any:
    global _V1
    if _V1 is not None:
        return _V1
    path = first_stage_dir / "audit_pilot.py"
    spec = importlib.util.spec_from_file_location("audit_pilot_frozen_v1", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import frozen first-stage code: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _V1 = module
    return module


def _load_first_stage_reference(
    workbook_path: Path,
) -> tuple[
    dict[str, dict[str, dict[str, Any]]],
    float,
    dict[str, float | list[float]],
    pd.DataFrame,
]:
    envelope = pd.read_excel(
        workbook_path,
        sheet_name="Clean_Bootstrap_Envelope",
        header=6,
    )
    reference: dict[str, dict[str, dict[str, Any]]] = {}
    for center_id in CENTERS:
        reference[center_id] = {}
        center = envelope.loc[envelope["scope"].eq(center_id)]
        for row in center.to_dict(orient="records"):
            iqr = float(row["IQR"]) if pd.notna(row["IQR"]) else math.nan
            scale = (
                float(iqr / 1.349)
                if math.isfinite(iqr) and iqr > 1e-12
                else 0.0
            )
            reference[center_id][str(row["metric"])] = {
                "n": int(row["n_estimable"]),
                "median": float(row["median"]),
                "scale": scale,
                "scale_method": (
                    "IQR/1.349 reconstructed from frozen workbook"
                    if scale > 0
                    else "deterministic frozen envelope"
                ),
                "q005": float(row["q005"]),
                "q025": float(row["q025"]),
                "q25": float(row["median"] - iqr / 2)
                if math.isfinite(iqr)
                else math.nan,
                "q75": float(row["median"] + iqr / 2)
                if math.isfinite(iqr)
                else math.nan,
                "q975": float(row["q975"]),
                "q995": float(row["q995"]),
            }
    family = envelope.loc[envelope["scope"].eq("FAMILY-WISE")].iloc[0]
    threshold = float(family["calibrated_95th_threshold"])
    global_rows = envelope.loc[envelope["scope"].eq("GLOBAL")].set_index("metric")
    clean_loghr = math.log(0.5560447340072727)
    clean_rmst = 3.7150433269386305
    loghr_q025 = float(global_rows.loc["logHR", "q025"])
    loghr_q975 = float(global_rows.loc["logHR", "q975"])
    rmst_q025 = float(global_rows.loc["RMST", "q025"])
    rmst_q975 = float(global_rows.loc["RMST", "q975"])
    impact = {
        "abs_delta_loghr_q975": max(
            abs(loghr_q025 - clean_loghr), abs(loghr_q975 - clean_loghr)
        ),
        "abs_delta_rmst_q975": max(
            abs(rmst_q025 - clean_rmst), abs(rmst_q975 - clean_rmst)
        ),
        "hr_95_interval": [
            float(global_rows.loc["HR", "q025"]),
            float(global_rows.loc["HR", "q975"]),
        ],
        "rmst_95_interval": [rmst_q025, rmst_q975],
    }
    consistency_path = workbook_path.parent / "publication_consistent_reference.json"
    if not consistency_path.is_file():
        raise FileNotFoundError("Required v3.1 calibration reference is missing: " + str(consistency_path))
    if consistency_path.exists():
        payload = json.loads(consistency_path.read_text(encoding="utf-8"))
        reference = payload["reference"]
        loco_reference = payload.get(
            "reference_with_loco_for_ablation_only", {}
        )
        for center_id in CENTERS:
            for metric in ["loco_abs_delta_loghr", "loco_abs_delta_rmst"]:
                if metric in loco_reference.get(center_id, {}):
                    reference[center_id][metric] = loco_reference[center_id][metric]
        threshold = float(payload["familywise_threshold"])
        if "impact_thresholds" in payload:
            impact = payload["impact_thresholds"]
    return reference, threshold, impact, envelope


def _initialize_runtime(
    project_root: str,
    first_stage_dir: str,
    clean_frames: Mapping[str, pd.DataFrame],
    clean_levels: Mapping[str, Sequence[str]],
    v1_config: Mapping[str, Any],
    v2_config: Mapping[str, Any],
    reference: Mapping[str, Any],
    familywise_threshold: float,
    impact_thresholds: Mapping[str, Any],
    clean_chain: Mapping[str, Any],
    component_scales: Mapping[str, float] | None = None,
) -> None:
    global _RUNTIME
    v1 = _load_v1(Path(first_stage_dir))
    v1._initialize_runtime(
        project_root,
        clean_frames,
        clean_levels,
        v1_config,
        reference,
        familywise_threshold,
        clean_chain,
        impact_thresholds,
    )
    package_root = Path(project_root) / "python"
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from client.time_protocol import months_to_ticks
    from server.federated_server import build_tie_aware_robust_broadcast

    _RUNTIME = {
        "project_root": Path(project_root),
        "first_stage_dir": Path(first_stage_dir),
        "clean_frames": {
            key: value.copy(deep=True) for key, value in clean_frames.items()
        },
        "clean_levels": {
            key: set(map(str, values)) for key, values in clean_levels.items()
        },
        "v1_config": dict(v1_config),
        "v2_config": dict(v2_config),
        "reference": reference,
        "familywise_threshold": float(familywise_threshold),
        "impact_thresholds": dict(impact_thresholds),
        "clean_chain": clean_chain,
        "component_scales": dict(component_scales or {}),
        "months_to_ticks": months_to_ticks,
        "build_tie_aware_robust_broadcast": build_tie_aware_robust_broadcast,
    }


def _axis_statuses(
    center_features: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    cfg = _RUNTIME["v2_config"]["decision_thresholds"]
    output: dict[str, dict[str, Any]] = {}
    for center_id in CENTERS:
        f = center_features[center_id]
        dq_hold: list[str] = []
        dq_warning: list[str] = []
        if int(f.get("critical_missing_n", 0)) > 0:
            dq_hold.append("critical field missing")
        if int(f.get("nonpositive_time_n", 0)) > 0:
            dq_hold.append("nonpositive time")
        if int(f.get("event_type_logic_conflict_n", 0)) > 0:
            dq_hold.append("time/event logical conflict")
        if int(f.get("illegal_category_n", 0)) > 0:
            dq_hold.append("invalid coding")
        if int(f.get("duplicate_patient_id_n", 0)) > 0:
            dq_hold.append("duplicate identifier")
        if (
            float(f.get("max_ps_missing_rate", 0.0))
            >= float(
                cfg["data_quality"][
                    "hold_each_ps_covariate_missing_rate_ge"
                ]
            )
        ):
            dq_hold.append("high baseline covariate missingness")
        elif float(f.get("max_ps_missing_rate", 0.0)) > 0:
            dq_warning.append("baseline covariate missingness")
        if (
            float(f.get("complete_case_loss_rate", 0.0))
            > float(
                cfg["data_quality"]["hold_complete_case_loss_rate_gt"]
            )
        ):
            dq_hold.append("excess complete-case loss")
        elif float(f.get("complete_case_loss_rate", 0.0)) > 0:
            dq_warning.append("complete-case loss")

        est_hold: list[str] = []
        est_warning: list[str] = []
        reverse_km = float(f.get("reverse_km_median", math.nan))
        if math.isfinite(reverse_km):
            if reverse_km < float(
                cfg["estimand"]["hold_reverse_km_median_lt_months"]
            ):
                est_hold.append("reverse-KM median below 12 months")
            elif reverse_km < float(
                cfg["estimand"]["warning_reverse_km_median_lt_months"]
            ):
                est_warning.append("reverse-KM median below 24 months")
        if min(
            int(f.get("risk_12m_adc", 0)),
            int(f.get("risk_12m_chemo", 0)),
        ) < int(cfg["estimand"]["hold_group_risk_at_12m_lt"]):
            est_hold.append("one treatment risk set absent at 12 months")
        elif min(
            int(f.get("risk_24m_adc", 0)),
            int(f.get("risk_24m_chemo", 0)),
        ) < int(cfg["estimand"]["warning_group_risk_at_24m_lt"]):
            est_warning.append("small treatment risk set at 24 months")
        if float(f.get("early_censor_6m", 0.0)) > float(
            cfg["estimand"]["hold_early_censoring_6m_gt"]
        ):
            est_hold.append("excess early censoring")
        if float(f.get("max_stable_rmst_horizon", 0.0)) < float(
            _RUNTIME["v2_config"]["rmst_horizon_months"]
        ):
            est_warning.append("24-month RMST support is limited")

        comp_hold: list[str] = []
        comp_warning: list[str] = []
        prevalence = float(f.get("adc_share", math.nan))
        low_h, high_h = cfg["comparability"][
            "hold_treatment_prevalence_outside"
        ]
        low_w, high_w = cfg["comparability"][
            "warning_treatment_prevalence_outside"
        ]
        if math.isfinite(prevalence):
            if prevalence < float(low_h) or prevalence > float(high_h):
                comp_hold.append("extreme treatment prevalence")
            elif prevalence < float(low_w) or prevalence > float(high_w):
                comp_warning.append("treatment-preference imbalance")
        if not bool(f.get("common_support", True)):
            comp_warning.append(
                "center-specific structural non-overlap; global PS remains primary"
            )
        ess_ratio = float(f.get("ess_ratio", math.nan))
        if math.isfinite(ess_ratio):
            if ess_ratio < float(
                cfg["comparability"]["hold_ess_ratio_lt"]
            ):
                comp_hold.append("very low ESS/N")
            elif ess_ratio < float(
                cfg["comparability"]["warning_ess_ratio_lt"]
            ):
                comp_warning.append("low ESS/N")
        max_smd = float(f.get("local_max_smd", math.nan))
        if math.isfinite(max_smd) and max_smd > float(
            cfg["comparability"]["warning_post_weight_max_smd_gt"]
        ):
            comp_warning.append("post-weight imbalance")
        if float(f.get("ps_extreme_fraction", 0.0)) > 0:
            comp_warning.append("extreme propensity scores")
        group_model = f.get("group_model_counts", {})
        if group_model and min(
            int(group_model.get("ADC", {}).get("n", 0)),
            int(group_model.get("Chemo", {}).get("n", 0)),
        ) < 5:
            comp_warning.append("small local treatment subgroup")

        def status(hold: Sequence[str], warning: Sequence[str]) -> str:
            return "Hold" if hold else ("Warning" if warning else "Pass")

        output[center_id] = {
            "data_quality": status(dq_hold, dq_warning),
            "estimand_adequacy": status(est_hold, est_warning),
            "comparability_positivity": status(comp_hold, comp_warning),
            "data_quality_reasons": "; ".join(dq_hold + dq_warning),
            "estimand_reasons": "; ".join(est_hold + est_warning),
            "comparability_reasons": "; ".join(comp_hold + comp_warning),
        }
    return output


def _domain_score_without_loco(
    center_features: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    v1 = _V1
    details: list[dict[str, Any]] = []
    reference = _RUNTIME["reference"]
    for center_id in CENTERS:
        feature = center_features[center_id]
        for domain, metrics in v1.DOMAIN_METRICS.items():
            scores = {
                metric: v1._metric_anomaly(
                    feature.get(metric), reference[center_id][metric]
                )
                for metric in metrics
            }
            ordered = sorted(scores.values(), reverse=True)
            raw = float(
                ordered[0]
                + (0.05 * ordered[1] if len(ordered) > 1 else 0.0)
                + (0.01 * ordered[2] if len(ordered) > 2 else 0.0)
            )
            details.append(
                {
                    "center_id": center_id,
                    "domain": domain,
                    "score": raw,
                    "driving_metric": max(scores, key=scores.get),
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


def _is_global_shift(full: Mapping[str, Any]) -> bool:
    if not bool(full["analysis_estimable"]):
        return True
    clean = _RUNTIME["clean_chain"]["full"]
    thresholds = _RUNTIME["impact_thresholds"]
    return bool(
        abs(
            float(full["primary"]["logHR"])
            - float(clean["primary"]["logHR"])
        )
        > float(thresholds["abs_delta_loghr_q975"])
        or abs(
            float(full["weighted_RMST_difference"])
            - float(clean["weighted_RMST_difference"])
        )
        > float(thresholds["abs_delta_rmst_q975"])
        or bool(full["primary"]["significant_benefit_alpha_0_05"])
        != bool(clean["primary"]["significant_benefit_alpha_0_05"])
    )


def _scenario_impactful(full: Mapping[str, Any]) -> tuple[bool, str]:
    if not bool(full["analysis_estimable"]):
        return True, "analysis nonestimable"
    clean = _RUNTIME["clean_chain"]["full"]
    thresholds = _RUNTIME["impact_thresholds"]
    reasons: list[str] = []
    if abs(
        float(full["primary"]["logHR"]) - float(clean["primary"]["logHR"])
    ) > float(thresholds["abs_delta_loghr_q975"]):
        reasons.append("logHR shift exceeds frozen clean envelope")
    if abs(
        float(full["weighted_RMST_difference"])
        - float(clean["weighted_RMST_difference"])
    ) > float(thresholds["abs_delta_rmst_q975"]):
        reasons.append("24-month RMST shift exceeds frozen clean envelope")
    if (
        bool(full["primary"]["significant_benefit_alpha_0_05"])
        != bool(clean["primary"]["significant_benefit_alpha_0_05"])
    ):
        reasons.append("P/CI inferential state changed")
    if (
        bool(full["primary"]["benefit_direction_HR_below_1"])
        != bool(clean["primary"]["benefit_direction_HR_below_1"])
    ):
        reasons.append("HR direction changed")
    clean_rmst = float(clean["weighted_RMST_difference"])
    current_rmst = float(full["weighted_RMST_difference"])
    if (clean_rmst > 0) != (current_rmst > 0):
        reasons.append("RMST direction changed")
    return bool(reasons), "; ".join(reasons)


def _audit_decision(
    chain: Mapping[str, Any],
    *,
    include_loco: bool,
) -> dict[str, Any]:
    full = chain["full"]
    axes = _axis_statuses(chain["center_features"])
    # Publication-consistent v3.1 candidate: the family-wise anomaly score is
    # exactly the no-LOCO score used during five-fold cross-calibration. LOCO
    # remains available only through the separate q99.5 + global-shift route.
    scoring = _domain_score_without_loco(chain["center_features"])
    threshold = float(_RUNTIME["familywise_threshold"])
    anomaly_trigger = bool(float(scoring["maximum_score"]) > threshold)

    hard_candidates: list[tuple[int, str, str]] = []
    for center_id, status in axes.items():
        rank = {"Pass": 0, "Warning": 1, "Hold": 2}[
            status["data_quality"]
        ]
        if rank:
            domain = (
                "follow-up"
                if "nonpositive time" in status["data_quality_reasons"]
                else "missingness"
            )
            hard_candidates.append((rank, center_id, domain))
    hard_candidates.sort(key=lambda value: (-value[0], value[1]))
    hard_trigger = bool(hard_candidates)

    impact_candidates: list[tuple[float, str]] = []
    if include_loco and _is_global_shift(full):
        for center_id in CENTERS:
            feature = chain["center_features"][center_id]
            ratios = []
            for metric in ["loco_abs_delta_loghr", "loco_abs_delta_rmst"]:
                value = float(feature.get(metric, math.nan))
                limit = float(
                    _RUNTIME["reference"][center_id][metric]["q995"]
                )
                if math.isfinite(value) and math.isfinite(limit) and limit > 0:
                    ratios.append(value / limit)
            if ratios and max(ratios) > 1.0:
                impact_candidates.append((max(ratios), center_id))
    impact_candidates.sort(key=lambda value: (-value[0], value[1]))
    impact_trigger = bool(impact_candidates)

    audit_triggered = bool(hard_trigger or anomaly_trigger or impact_trigger)
    if hard_trigger:
        _, flagged_center, flagged_domain = hard_candidates[0]
        driving = "explicit data-quality rule"
        trigger_basis = "hard rule"
    elif anomaly_trigger:
        flagged_center = str(scoring["flagged_center"])
        flagged_domain = V1_DOMAIN_TO_V2[str(scoring["flagged_domain"])]
        driving = str(scoring["driving_metric"])
        trigger_basis = "frozen center-domain envelope"
    elif impact_trigger:
        _, flagged_center = impact_candidates[0]
        center_details = [
            row
            for row in scoring["details"]
            if str(row["center_id"]) == flagged_center
            and str(row["domain"])
            in ["Outcome integrity", "Treatment/positivity"]
        ]
        best = max(center_details, key=lambda row: float(row["score"]))
        flagged_domain = V1_DOMAIN_TO_V2[str(best["domain"])]
        driving = "LOCO influence beyond frozen q99.5"
        trigger_basis = "impact-triggered audit"
    else:
        flagged_center = str(scoring["flagged_center"])
        flagged_domain = V1_DOMAIN_TO_V2[str(scoring["flagged_domain"])]
        driving = str(scoring["driving_metric"])
        trigger_basis = "not triggered"

    impactful, _ = _scenario_impactful(full)
    all_statuses = [
        value
        for center in axes.values()
        for key, value in center.items()
        if key in [
            "data_quality",
            "estimand_adequacy",
            "comparability_positivity",
        ]
    ]
    if not bool(full["analysis_estimable"]) or "Hold" in all_statuses:
        decision = "Hold"
    elif audit_triggered and impactful:
        decision = "Hold"
    elif audit_triggered or "Warning" in all_statuses:
        decision = "Warning"
    else:
        decision = "Pass"
    return {
        "audit_triggered": audit_triggered,
        "flagged_center": flagged_center,
        "flagged_domain": flagged_domain,
        "driving_metric": driving,
        "trigger_basis": trigger_basis,
        "maximum_anomaly_score": float(scoring["maximum_score"]),
        "hard_rule_triggered": hard_trigger,
        "impact_triggered": impact_trigger,
        "axes": axes,
        "decision": decision,
    }


def _inject_error(
    clean_frames: Mapping[str, pd.DataFrame],
    spec: ScenarioSpec,
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, Any],
    dict[int, dict[str, Any]],
]:
    frames = {
        key: value.copy(deep=True).reset_index(drop=True)
        for key, value in clean_frames.items()
    }
    frame = frames[spec.affected_center]
    rng = np.random.default_rng(spec.seed)
    eligible = np.ones(len(frame), dtype=bool)
    target_treatment = "Not applicable"
    if (
        spec.error_domain == "E1_baseline_covariate_missingness"
        and spec.mechanism == "treatment-differential"
    ):
        target_treatment = (
            "ADC-Immuno" if spec.seed % 2 == 0 else "Chemo-Immuno"
        )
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
    changes: dict[int, dict[str, Any]] = {
        int(position): {} for position in selected
    }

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
            frame.at[position, "bi_efs_event_type"] = int(
                rng.choice([1, 2, 3], p=[0.70, 0.15, 0.15])
            )
    elif spec.error_domain == "E5_treatment_misclassification":
        for position in selected:
            for column in ["treatment_group", "trt_adc"]:
                changes[int(position)][column] = frame.at[position, column]
            if str(frame.at[position, "treatment_group"]) == "ADC-Immuno":
                frame.at[position, "treatment_group"] = "Chemo-Immuno"
                frame.at[position, "trt_adc"] = 0
            else:
                frame.at[position, "treatment_group"] = "ADC-Immuno"
                frame.at[position, "trt_adc"] = 1
    else:
        raise ValueError(f"Unsupported second-stage domain: {spec.error_domain}")
    frames[spec.affected_center] = frame
    return frames, {
        "eligible_n": int(len(candidates)),
        "n_modified": int(len(selected)),
        "target_treatment": target_treatment,
    }, changes


def _restore_reviewed_errors(
    corrupted_frames: Mapping[str, pd.DataFrame],
    *,
    clean_frames: Mapping[str, pd.DataFrame],
    affected_center: str,
    changes: Mapping[int, Mapping[str, Any]],
    review_center: str | None,
    reviewed_positions: Sequence[int],
) -> tuple[dict[str, pd.DataFrame], list[int]]:
    frames = {
        key: value.copy(deep=True).reset_index(drop=True)
        for key, value in corrupted_frames.items()
    }
    if review_center != affected_center:
        return frames, []
    corrected = sorted(set(map(int, reviewed_positions)).intersection(changes))
    target = frames[affected_center]
    source = clean_frames[affected_center].reset_index(drop=True)
    for position in corrected:
        for column in changes[position]:
            target.at[position, column] = source.at[position, column]
    frames[affected_center] = target
    return frames, corrected


def _hard_rule_scores(
    center_id: str,
    frame: pd.DataFrame,
) -> np.ndarray:
    frame = frame.reset_index(drop=True)
    n = len(frame)
    score = np.zeros(n, dtype=float)
    missing_ps = frame[PS_COVARIATES].isna().any(axis=1).to_numpy()
    missing_critical = frame[CRITICAL_COLUMNS].isna().any(axis=1).to_numpy()
    score[missing_ps | missing_critical] = 1.0
    numeric_time = pd.to_numeric(frame["bi_efs_time"], errors="coerce")
    numeric_event = pd.to_numeric(frame["bi_efs_event"], errors="coerce")
    numeric_type = pd.to_numeric(frame["bi_efs_event_type"], errors="coerce")
    invalid_time = numeric_time.isna() | ~np.isfinite(numeric_time) | (
        numeric_time <= 0
    )
    logical = (
        (numeric_event.eq(0) & ~numeric_type.eq(0))
        | (numeric_event.eq(1) & ~numeric_type.isin([1, 2, 3]))
        | ~numeric_event.isin([0, 1])
    )
    score[invalid_time.to_numpy() | logical.to_numpy()] = 1.0
    duplicate = frame["patient_id"].duplicated(keep=False).to_numpy()
    score[duplicate] = 1.0
    clean_levels = _RUNTIME["clean_levels"]
    for column, levels in clean_levels.items():
        if column == "ecog_ps":
            observed = (
                pd.to_numeric(frame[column], errors="coerce")
                .round()
                .astype("Int64")
                .astype(str)
            )
        else:
            observed = frame[column].astype(str)
        illegal = frame[column].notna().to_numpy() & ~observed.isin(levels)
        score[illegal] = 1.0
    early_censor = (
        numeric_event.eq(0)
        & numeric_time.gt(0)
        & numeric_time.lt(6.0)
    ).to_numpy()
    score[early_censor] = np.maximum(score[early_censor], 0.75)
    q005 = float(
        _RUNTIME["reference"][center_id]["time_q10"]["q005"]
    )
    q995 = float(
        _RUNTIME["reference"][center_id]["time_q90"]["q995"]
    )
    extreme = (
        numeric_time.notna()
        & ((numeric_time < q005) | (numeric_time > q995))
    ).to_numpy()
    score[extreme] = np.maximum(score[extreme], 0.25)
    return score


def _local_score_components(
    frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Compute transparent record-priority components in local memory."""
    v1 = _V1
    model_frames, _ = v1._prepare_model_frames(frames)
    clients, _, _ = v1._RUNTIME["refit"](
        model_frames,
        v1._RUNTIME["experiment"],
        v1._RUNTIME["propensity"],
    )
    fit_options = {
        "max_iter": int(v1._RUNTIME["experiment"]["cox"]["max_iter"]),
        "tolerance": float(v1._RUNTIME["experiment"]["cox"]["tolerance"]),
        "robust": True,
        "robust_tie_center_order": v1._RUNTIME["experiment"]["cox"][
            "robust_tie_center_order"
        ],
        "robust_method": "efron_tie_aware",
    }
    cox_result, _, aggregated = v1._RUNTIME["fit_cox"](
        clients, **fit_options
    )
    broadcast = _RUNTIME["build_tie_aware_robust_broadcast"](aggregated)
    event_ticks = _RUNTIME["months_to_ticks"](broadcast.event_times)
    full_h0 = np.asarray(broadcast.full_risk_h0, dtype=float)
    full_h1 = np.asarray(broadcast.full_risk_h1, dtype=float)
    death_h0 = np.asarray(broadcast.tied_death_h0, dtype=float)
    death_h1 = np.asarray(broadcast.tied_death_h1, dtype=float)
    event_mean = np.asarray(broadcast.tied_event_mean, dtype=float)
    cumulative_h0 = np.cumsum(full_h0)
    cumulative_h1 = np.cumsum(full_h1, axis=0)
    beta = np.asarray(cox_result["beta"], dtype=float)
    information_inv = np.linalg.inv(
        np.asarray(cox_result["information"], dtype=float)
    )
    tau = float(_RUNTIME["v2_config"]["rmst_horizon_months"])

    output: dict[str, pd.DataFrame] = {}
    for center_id in CENTERS:
        raw = frames[center_id].reset_index(drop=True)
        table = pd.DataFrame(
            {
                "_position": np.arange(len(raw), dtype=int),
                "hard_rule": _hard_rule_scores(center_id, raw),
                "propensity_treatment": np.zeros(len(raw), dtype=float),
                "loghr_influence": np.zeros(len(raw), dtype=float),
                "sandwich_meat": np.zeros(len(raw), dtype=float),
                "rmst_influence": np.zeros(len(raw), dtype=float),
            }
        )
        id_to_position = {
            str(value): int(position)
            for position, value in enumerate(raw["patient_id"].tolist())
        }
        client = next(item for item in clients if item.center_id == center_id)
        data = client._data
        treatment = data["trt_adc"].to_numpy(dtype=int)
        ps = data["propensity_score_federated"].to_numpy(dtype=float)
        weight = data["iptw_federated"].to_numpy(dtype=float)
        max_weight = max(float(np.max(weight)), 1e-12)
        sum_weight_squared = max(float(np.sum(weight * weight)), 1e-12)
        n_model = len(data)
        group_weight = {
            group: max(float(weight[treatment == group].sum()), 1e-12)
            for group in [0, 1]
        }
        x_values = data[client.covariates].to_numpy(dtype=float)
        time_values = data[client.columns["time"]].to_numpy(dtype=float)
        time_ticks = _RUNTIME["months_to_ticks"](time_values)
        events = data[client.columns["event"]].to_numpy(dtype=int)
        for row_index, (
            patient_id,
            x,
            time_value,
            time_tick,
            event,
            w,
            pscore,
            trt,
        ) in enumerate(
            zip(
                data["patient_id"].tolist(),
                x_values,
                time_values,
                time_ticks,
                events,
                weight,
                ps,
                treatment,
            )
        ):
            position = id_to_position[str(patient_id)]
            last_index = int(
                np.searchsorted(event_ticks, time_tick, side="right") - 1
            )
            if last_index < 0:
                h0 = 0.0
                h1 = np.zeros(len(beta))
            else:
                h0 = float(cumulative_h0[last_index])
                h1 = cumulative_h1[last_index].copy()
            death_mean = np.zeros(len(beta))
            if event:
                event_index = int(
                    np.searchsorted(event_ticks, time_tick, side="left")
                )
                h0 += float(death_h0[event_index] - full_h0[event_index])
                h1 += death_h1[event_index] - full_h1[event_index]
                death_mean = event_mean[event_index]
            partial_hazard = float(np.exp(x @ beta))
            residual = float(
                (
                    w
                    * (
                        -partial_hazard * (x * h0 - h1)
                        + event * (x - death_mean)
                    )
                )[0]
            )
            compatibility = (1.0 - pscore) if trt == 1 else pscore
            weight_tail = float(w / max_weight)
            ess_leverage = float(
                min(1.0, n_model * w * w / sum_weight_squared)
            )
            propensity_component = (
                0.50 * compatibility
                + 0.25 * weight_tail
                + 0.25 * ess_leverage
            )
            loghr_component = abs(
                float((information_inv @ np.asarray([residual]))[0])
            )
            meat_component = residual * residual
            remaining = max(0.0, tau - min(float(time_value), tau))
            rmst_component = float(
                w
                * remaining
                * (1.0 if event else 0.65)
                / group_weight[int(trt)]
            )
            table.at[position, "propensity_treatment"] = propensity_component
            table.at[position, "loghr_influence"] = loghr_component
            table.at[position, "sandwich_meat"] = meat_component
            table.at[position, "rmst_influence"] = rmst_component
        output[center_id] = table
    return output


def _normalized_components(
    table: pd.DataFrame,
    *,
    flagged_domain: str,
) -> pd.DataFrame:
    scales = _RUNTIME["component_scales"]
    r3 = _RUNTIME["v2_config"]["r3"]
    cap = float(r3["normalized_component_cap"])
    weights = {
        str(key): float(value)
        for key, value in r3["component_weights"].items()
    }
    output = table.copy()
    for component in COMPONENTS:
        scale = max(
            float(scales.get(component, 1.0)),
            float(r3["minimum_scale"]),
        )
        output[f"normalized_{component}"] = np.minimum(
            cap,
            pd.to_numeric(output[component], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            / scale,
        )
    base = np.zeros(len(output), dtype=float)
    for component, weight in weights.items():
        base += weight * output[f"normalized_{component}"].to_numpy()
    domain_component = {
        "missingness": "normalized_hard_rule",
        "follow-up": "normalized_rmst_influence",
        "outcome": "normalized_loghr_influence",
        "treatment": "normalized_propensity_treatment",
        "time-zero": "normalized_rmst_influence",
    }.get(flagged_domain, "normalized_hard_rule")
    multiplier = float(r3["domain_priority_multiplier"])
    output["final_priority"] = base * (
        1.0 + multiplier * output[domain_component].to_numpy(dtype=float)
    )
    return output


def _review_order(
    strategy: str,
    table: pd.DataFrame,
    *,
    seed: int,
    flagged_domain: str,
) -> tuple[list[int], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ranked = _normalized_components(table, flagged_domain=flagged_domain)
    ranked["_tie"] = rng.random(len(ranked))
    if strategy == "R1_random":
        ordered = ranked.sort_values("_tie")
    elif strategy == "R2_rule_based":
        ordered = ranked.sort_values(
            ["hard_rule", "_tie"], ascending=[False, True]
        )
    elif strategy == "R3_effect_aware":
        ordered = ranked.sort_values(
            ["final_priority", "_tie"], ascending=[False, True]
        )
    else:
        raise ValueError(f"Unknown review strategy: {strategy}")
    return ordered["_position"].astype(int).tolist(), ranked


def _recovery(
    after: Any,
    clean: Any,
    corrupted: Any,
) -> float | None:
    try:
        after_f = float(after)
        clean_f = float(clean)
        corrupted_f = float(corrupted)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in [after_f, clean_f, corrupted_f]):
        return None
    denominator = abs(corrupted_f - clean_f)
    if denominator < float(
        _RUNTIME["v2_config"]["recovery_informative_tolerance"]
    ):
        return None
    return float(1.0 - abs(after_f - clean_f) / denominator)


def _inferential_state_restored(full: Mapping[str, Any]) -> bool:
    if not bool(full["analysis_estimable"]):
        return False
    clean = _RUNTIME["clean_chain"]["full"]
    return bool(
        bool(full["primary"]["significant_benefit_alpha_0_05"])
        == bool(clean["primary"]["significant_benefit_alpha_0_05"])
        and bool(full["primary"]["benefit_direction_HR_below_1"])
        == bool(clean["primary"]["benefit_direction_HR_below_1"])
        and (
            float(full["weighted_RMST_difference"]) > 0
        )
        == (float(clean["weighted_RMST_difference"]) > 0)
    )


def _result_fields(full: Mapping[str, Any]) -> dict[str, Any]:
    primary = full["primary"]
    return {
        "analysis_estimable": bool(full["analysis_estimable"]),
        "failure_reason": str(full["failure_reason"]),
        "hr": float(primary["HR"]),
        "loghr": float(primary["logHR"]),
        "robust_se": float(primary["robust_SE"]),
        "ci_lower": float(primary["CI_lower"]),
        "ci_upper": float(primary["CI_upper"]),
        "p_value": float(primary["P_value"]),
        "rmst_difference_24m": float(full["weighted_RMST_difference"]),
        "max_smd": float(full["max_SMD_after_IPTW"]),
        "ess": float(full["ess"]),
        "analysis_n": int(full["analysis_n"]),
    }


def _development_worker(spec: ScenarioSpec) -> dict[str, Any]:
    try:
        frames, manifest, _ = _inject_error(
            _RUNTIME["clean_frames"], spec
        )
        components = _local_score_components(frames)
        combined = pd.concat(
            [components[center] for center in CENTERS],
            ignore_index=True,
        )
        quantile = float(
            _RUNTIME["v2_config"]["r3"]["development_scale_quantile"]
        )
        return {
            "scenario_id": spec.scenario_id,
            "success": True,
            "n_modified": int(manifest["n_modified"]),
            "component_p95": {
                component: float(
                    pd.to_numeric(combined[component], errors="coerce")
                    .dropna()
                    .quantile(quantile)
                )
                for component in COMPONENTS
            },
        }
    except Exception as exc:
        return {
            "scenario_id": spec.scenario_id,
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }


def _fallback_components(
    frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    output = {}
    for center_id in CENTERS:
        frame = frames[center_id].reset_index(drop=True)
        output[center_id] = pd.DataFrame(
            {
                "_position": np.arange(len(frame), dtype=int),
                "hard_rule": _hard_rule_scores(center_id, frame),
                "propensity_treatment": np.zeros(len(frame)),
                "loghr_influence": np.zeros(len(frame)),
                "sandwich_meat": np.zeros(len(frame)),
                "rmst_influence": np.zeros(len(frame)),
            }
        )
    return output


def _evaluation_from_chain(
    chain: Mapping[str, Any],
    *,
    include_loco: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    audit = _audit_decision(chain, include_loco=include_loco)
    return _result_fields(chain["full"]), audit


def _validation_worker(spec: ScenarioSpec) -> dict[str, Any]:
    try:
        clean_frames = _RUNTIME["clean_frames"]
        corrupted, manifest, changes = _inject_error(clean_frames, spec)
        corrupted_chain = _V1._evaluate_chain(
            corrupted, include_loco=True
        )
        corrupted_fields, audit_before = _evaluation_from_chain(
            corrupted_chain, include_loco=True
        )
        impactful, impact_reasons = _scenario_impactful(
            corrupted_chain["full"]
        )
        try:
            components = _local_score_components(corrupted)
            component_failure = ""
        except Exception as exc:
            components = _fallback_components(corrupted)
            component_failure = f"{type(exc).__name__}: {exc}"

        evaluation_cache: dict[
            tuple[tuple[int, ...], str], tuple[dict[str, Any], dict[str, Any]]
        ] = {
            (tuple(), "none"): (corrupted_fields, audit_before)
        }
        rows: list[dict[str, Any]] = []
        true_positions = set(map(int, changes))
        clean_full = _RUNTIME["clean_chain"]["full"]
        correct_domain = ERROR_DOMAIN_TO_AUDIT_DOMAIN[spec.error_domain]

        for strategy in _RUNTIME["v2_config"]["review_strategies"]:
            if strategy == "R1_random":
                review_center: str | None = spec.affected_center
                review_started = True
            elif bool(audit_before["audit_triggered"]):
                review_center = str(audit_before["flagged_center"])
                review_started = True
            else:
                review_center = None
                review_started = False
            review_seed = _stable_seed(
                _RUNTIME["v2_config"]["seeds"]["review_namespace"],
                spec.scenario_id,
                strategy,
            )
            if review_center is None:
                order: list[int] = []
                ranked = pd.DataFrame()
            else:
                order, ranked = _review_order(
                    strategy,
                    components[review_center],
                    seed=review_seed,
                    flagged_domain=str(audit_before["flagged_domain"]),
                )
            for budget_value in _RUNTIME["v2_config"]["review_budgets"]:
                budget = float(budget_value)
                if budget <= 0 or review_center is None:
                    review_count = 0
                    reviewed_positions: list[int] = []
                else:
                    review_count = min(
                        len(order),
                        max(1, int(math.ceil(budget * len(order)))),
                    )
                    reviewed_positions = order[:review_count]
                reviewed_error_positions = (
                    sorted(set(reviewed_positions).intersection(true_positions))
                    if review_center == spec.affected_center
                    else []
                )
                corrected_frames, corrected_positions = _restore_reviewed_errors(
                    corrupted,
                    clean_frames=clean_frames,
                    affected_center=spec.affected_center,
                    changes=changes,
                    review_center=review_center,
                    reviewed_positions=reviewed_positions,
                )
                cache_key = (
                    tuple(corrected_positions),
                    review_center or "none",
                )
                if not corrected_positions:
                    after_fields, audit_after = corrupted_fields, audit_before
                elif cache_key in evaluation_cache:
                    after_fields, audit_after = evaluation_cache[cache_key]
                else:
                    after_chain = _V1._evaluate_chain(
                        corrected_frames, include_loco=False
                    )
                    after_fields, audit_after = _evaluation_from_chain(
                        after_chain, include_loco=False
                    )
                    evaluation_cache[cache_key] = (after_fields, audit_after)

                if review_count > 0 and not ranked.empty:
                    reviewed_table = ranked.loc[
                        ranked["_position"].isin(reviewed_positions)
                    ]
                    component_means = {
                        f"mean_reviewed_{component}": float(
                            pd.to_numeric(
                                reviewed_table[component], errors="coerce"
                            ).mean()
                        )
                        for component in COMPONENTS
                    }
                    component_means["mean_reviewed_final_priority"] = float(
                        pd.to_numeric(
                            reviewed_table["final_priority"], errors="coerce"
                        ).mean()
                    )
                else:
                    component_means = {
                        f"mean_reviewed_{component}": math.nan
                        for component in COMPONENTS
                    }
                    component_means["mean_reviewed_final_priority"] = math.nan

                remaining_error_n = int(
                    len(true_positions) - len(corrected_positions)
                )
                residual = (
                    "Recovered data problem"
                    if remaining_error_n == 0
                    else "Unresolved data risk"
                )
                reviewed_error_n = len(reviewed_error_positions)
                row = {
                    "scenario_id": spec.scenario_id,
                    "dataset_type": spec.dataset_type,
                    "error_domain": spec.error_domain,
                    "affected_center": spec.affected_center,
                    "error_rate": float(spec.error_rate),
                    "mechanism": spec.mechanism,
                    "seed": int(spec.seed),
                    "review_strategy": strategy,
                    "review_budget": budget,
                    "review_started": bool(review_started and budget > 0),
                    "review_center": review_center or "Not started",
                    "review_count": int(review_count),
                    "true_error_count": int(len(true_positions)),
                    "reviewed_error_count": int(reviewed_error_n),
                    "reviewed_impactful_error_count": int(
                        reviewed_error_n if impactful else 0
                    ),
                    "error_yield": (
                        float(reviewed_error_n / review_count)
                        if review_count
                        else math.nan
                    ),
                    "impactful_error_yield": (
                        float(reviewed_error_n / review_count)
                        if review_count and impactful
                        else math.nan
                    ),
                    "error_recall": (
                        float(reviewed_error_n / len(true_positions))
                        if true_positions
                        else math.nan
                    ),
                    **after_fields,
                    "audit_triggered": bool(audit_before["audit_triggered"]),
                    "audit_triggered_after": bool(
                        audit_after["audit_triggered"]
                    ),
                    "flagged_center": str(audit_before["flagged_center"]),
                    "flagged_domain": str(audit_before["flagged_domain"]),
                    "trigger_basis": str(audit_before["trigger_basis"]),
                    "correct_center_flag": bool(
                        audit_before["audit_triggered"]
                        and audit_before["flagged_center"]
                        == spec.affected_center
                    ),
                    "correct_domain_flag": bool(
                        audit_before["audit_triggered"]
                        and audit_before["flagged_domain"] == correct_domain
                    ),
                    "missed_audit": bool(
                        impactful and not audit_before["audit_triggered"]
                    ),
                    "scenario_impactful": bool(impactful),
                    "impact_reasons": impact_reasons,
                    "decision_before": str(audit_before["decision"]),
                    "decision_after": str(audit_after["decision"]),
                    "recovery_loghr": _recovery(
                        after_fields["loghr"],
                        clean_full["primary"]["logHR"],
                        corrupted_fields["loghr"],
                    ),
                    "recovery_rmst": _recovery(
                        after_fields["rmst_difference_24m"],
                        clean_full["weighted_RMST_difference"],
                        corrupted_fields["rmst_difference_24m"],
                    ),
                    "recovery_smd": _recovery(
                        after_fields["max_smd"],
                        clean_full["max_SMD_after_IPTW"],
                        corrupted_fields["max_smd"],
                    ),
                    "recovery_ess": _recovery(
                        after_fields["ess"],
                        clean_full["ess"],
                        corrupted_fields["ess"],
                    ),
                    "inferential_state_restored": _inferential_state_restored(
                        {
                            "analysis_estimable": after_fields[
                                "analysis_estimable"
                            ],
                            "primary": {
                                "significant_benefit_alpha_0_05": bool(
                                    after_fields["p_value"] < 0.05
                                    and after_fields["ci_upper"] < 1.0
                                ),
                                "benefit_direction_HR_below_1": bool(
                                    after_fields["hr"] < 1.0
                                ),
                            },
                            "weighted_RMST_difference": after_fields[
                                "rmst_difference_24m"
                            ],
                        }
                    ),
                    "remaining_error_count": remaining_error_n,
                    "residual_classification": residual,
                    "data_quality_status": str(
                        audit_after["axes"][spec.affected_center][
                            "data_quality"
                        ]
                    ),
                    "estimand_adequacy_status": str(
                        audit_after["axes"][spec.affected_center][
                            "estimand_adequacy"
                        ]
                    ),
                    "comparability_positivity_status": str(
                        audit_after["axes"][spec.affected_center][
                            "comparability_positivity"
                        ]
                    ),
                    "component_calculation_failure": component_failure,
                    **component_means,
                }
                rows.append(row)
        return {
            "scenario_id": spec.scenario_id,
            "success": True,
            "rows": rows,
        }
    except Exception as exc:
        failure_rows = []
        for strategy in _RUNTIME.get("v2_config", {}).get(
            "review_strategies",
            ["R1_random", "R2_rule_based", "R3_effect_aware"],
        ):
            for budget in _RUNTIME.get("v2_config", {}).get(
                "review_budgets", [0.0, 0.05, 0.10, 0.20]
            ):
                failure_rows.append(
                    {
                        "scenario_id": spec.scenario_id,
                        "dataset_type": spec.dataset_type,
                        "error_domain": spec.error_domain,
                        "affected_center": spec.affected_center,
                        "error_rate": float(spec.error_rate),
                        "mechanism": spec.mechanism,
                        "seed": int(spec.seed),
                        "review_strategy": strategy,
                        "review_budget": float(budget),
                        "review_count": 0,
                        "true_error_count": math.nan,
                        "reviewed_error_count": 0,
                        "reviewed_impactful_error_count": 0,
                        "analysis_estimable": False,
                        "failure_reason": f"{type(exc).__name__}: {exc}",
                        "residual_classification": "Unresolved data risk",
                    }
                )
        return {
            "scenario_id": spec.scenario_id,
            "success": False,
            "rows": failure_rows,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }


def _heterogeneity_frames(spec: ScenarioSpec) -> dict[str, pd.DataFrame]:
    frames = {
        key: value.copy(deep=True).reset_index(drop=True)
        for key, value in _RUNTIME["clean_frames"].items()
    }
    center_id = spec.affected_center
    frame = frames[center_id]
    rng = np.random.default_rng(spec.seed)
    n = len(frame)
    if spec.error_domain == "H1_case_mix":
        age = pd.to_numeric(frame["age"], errors="coerce").to_numpy(float)
        age_z = (age - np.nanmean(age)) / max(np.nanstd(age), 1e-12)
        advanced = (
            frame["t_stage"].astype(str).str.contains("3|4").to_numpy(float)
        )
        event = frame["bi_efs_event"].to_numpy(float)
        cfg = _RUNTIME["v2_config"]["heterogeneity"]["H1_case_mix"]
        log_weight = (
            float(cfg["age_selection_strength"]) * age_z
            + float(cfg["advanced_stage_selection_strength"]) * advanced
            + float(cfg["event_selection_strength"]) * event
        )
        probability = np.exp(log_weight - np.max(log_weight))
        probability /= probability.sum()
        selected = rng.choice(np.arange(n), size=n, replace=True, p=probability)
        synthetic = frame.iloc[selected].copy().reset_index(drop=True)
    elif spec.error_domain == "H2_treatment_preference":
        share = float(
            _RUNTIME["v2_config"]["heterogeneity"][
                "H2_treatment_preference"
            ]["preferred_treatment_share"]
        )
        preferred = "ADC-Immuno" if spec.seed % 2 == 0 else "Chemo-Immuno"
        other = (
            "Chemo-Immuno" if preferred == "ADC-Immuno" else "ADC-Immuno"
        )
        n_preferred = min(n - 1, max(1, int(math.ceil(share * n))))
        n_other = n - n_preferred
        preferred_rows = frame.loc[
            frame["treatment_group"].eq(preferred)
        ]
        other_rows = frame.loc[frame["treatment_group"].eq(other)]
        synthetic = pd.concat(
            [
                preferred_rows.iloc[
                    rng.choice(
                        len(preferred_rows), size=n_preferred, replace=True
                    )
                ],
                other_rows.iloc[
                    rng.choice(len(other_rows), size=n_other, replace=True)
                ],
            ],
            ignore_index=True,
        )
        synthetic = synthetic.iloc[rng.permutation(len(synthetic))].reset_index(
            drop=True
        )
    elif spec.error_domain == "H3_administrative_followup":
        synthetic = frame.copy(deep=True)
        low, high = _RUNTIME["v2_config"]["heterogeneity"][
            "H3_administrative_followup"
        ]["cutoff_months_range"]
        cutoff = round(float(rng.uniform(float(low), float(high))), 3)
        time_values = pd.to_numeric(
            synthetic["bi_efs_time"], errors="coerce"
        )
        administratively_censored = time_values > cutoff
        synthetic.loc[administratively_censored, "bi_efs_time"] = cutoff
        synthetic.loc[administratively_censored, "bi_efs_event"] = 0
        synthetic.loc[administratively_censored, "bi_efs_event_type"] = 0
    else:
        raise ValueError(spec.error_domain)
    synthetic["patient_id"] = [
        f"{spec.error_domain}-{spec.seed}-{index:04d}"
        for index in range(len(synthetic))
    ]
    synthetic["center_id"] = center_id
    frames[center_id] = synthetic
    return frames


def _heterogeneity_worker(spec: ScenarioSpec) -> dict[str, Any]:
    try:
        frames = _heterogeneity_frames(spec)
        chain = _V1._evaluate_chain(frames, include_loco=True)
        fields, audit = _evaluation_from_chain(chain, include_loco=True)
        center_axis = audit["axes"][spec.affected_center]
        if center_axis["data_quality"] != "Pass":
            classification = "Unresolved data risk"
            correct_class = False
        elif (
            spec.error_domain == "H2_treatment_preference"
            and center_axis["comparability_positivity"] in ["Warning", "Hold"]
        ):
            classification = "Structural non-overlap"
            correct_class = True
        elif (
            spec.error_domain == "H3_administrative_followup"
            and center_axis["estimand_adequacy"] in ["Warning", "Hold"]
        ):
            classification = "Follow-up/estimand limitation"
            correct_class = True
        elif spec.error_domain == "H1_case_mix":
            classification = "Verified heterogeneity"
            correct_class = True
        else:
            classification = "Verified heterogeneity"
            correct_class = False
        justified_hold = bool(
            (
                spec.error_domain == "H2_treatment_preference"
                and center_axis["comparability_positivity"] == "Hold"
            )
            or (
                spec.error_domain == "H3_administrative_followup"
                and center_axis["estimand_adequacy"] == "Hold"
            )
        )
        rows = []
        for strategy in _RUNTIME["v2_config"]["review_strategies"]:
            for budget_value in _RUNTIME["v2_config"]["review_budgets"]:
                budget = float(budget_value)
                review_count = (
                    max(1, int(math.ceil(budget * len(frames[spec.affected_center]))))
                    if budget > 0 and audit["audit_triggered"]
                    else 0
                )
                rows.append(
                    {
                        "scenario_id": spec.scenario_id,
                        "dataset_type": "heterogeneity_negative_control",
                        "error_domain": spec.error_domain,
                        "affected_center": spec.affected_center,
                        "error_rate": 0.0,
                        "mechanism": "No data error",
                        "seed": int(spec.seed),
                        "review_strategy": strategy,
                        "review_budget": budget,
                        "review_started": bool(review_count > 0),
                        "review_center": (
                            audit["flagged_center"]
                            if review_count > 0
                            else "Not started"
                        ),
                        "review_count": int(review_count),
                        "true_error_count": 0,
                        "reviewed_error_count": 0,
                        "reviewed_impactful_error_count": 0,
                        "error_yield": math.nan,
                        "impactful_error_yield": math.nan,
                        "error_recall": math.nan,
                        **fields,
                        "audit_triggered": bool(audit["audit_triggered"]),
                        "audit_triggered_after": bool(
                            audit["audit_triggered"]
                        ),
                        "flagged_center": str(audit["flagged_center"]),
                        "flagged_domain": str(audit["flagged_domain"]),
                        "trigger_basis": str(audit["trigger_basis"]),
                        "correct_center_flag": bool(
                            audit["flagged_center"] == spec.affected_center
                        ),
                        "correct_domain_flag": False,
                        "missed_audit": False,
                        "scenario_impactful": False,
                        "impact_reasons": "",
                        "decision_before": str(audit["decision"]),
                        "decision_after": str(audit["decision"]),
                        "recovery_loghr": math.nan,
                        "recovery_rmst": math.nan,
                        "recovery_smd": math.nan,
                        "recovery_ess": math.nan,
                        "inferential_state_restored": True,
                        "remaining_error_count": 0,
                        "residual_classification": classification,
                        "data_quality_status": str(
                            center_axis["data_quality"]
                        ),
                        "estimand_adequacy_status": str(
                            center_axis["estimand_adequacy"]
                        ),
                        "comparability_positivity_status": str(
                            center_axis["comparability_positivity"]
                        ),
                        "false_data_error_classification": bool(
                            classification == "Unresolved data risk"
                        ),
                        "unnecessary_hold": bool(
                            audit["decision"] == "Hold" and not justified_hold
                        ),
                        "correct_heterogeneity_classification": bool(
                            correct_class
                        ),
                        "component_calculation_failure": "",
                        **{
                            f"mean_reviewed_{component}": math.nan
                            for component in COMPONENTS
                        },
                        "mean_reviewed_final_priority": math.nan,
                    }
                )
        return {"scenario_id": spec.scenario_id, "success": True, "rows": rows}
    except Exception as exc:
        return {
            "scenario_id": spec.scenario_id,
            "success": False,
            "rows": [],
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }


def _controlled_specs(
    config: Mapping[str, Any],
    *,
    dataset_type: str,
    replicates: int,
    namespace: str,
) -> list[ScenarioSpec]:
    specs: list[ScenarioSpec] = []
    for domain in config["error_domains"]:
        for center_id in CENTERS:
            for rate_value in config["error_rates"]:
                rate = float(rate_value)
                for mechanism in config["mechanisms"][domain]:
                    for replicate in range(1, replicates + 1):
                        seed = _stable_seed(
                            namespace,
                            domain,
                            center_id,
                            rate,
                            mechanism,
                            replicate,
                        )
                        prefix = "DEV" if dataset_type == "development" else "VAL"
                        scenario_id = (
                            f"{prefix}-{domain.split('_')[0]}-{center_id}-"
                            f"r{int(round(rate * 100)):02d}-"
                            f"{str(mechanism).replace(' ', '-').replace('treatment-', 'trt-')}-"
                            f"s{replicate:02d}"
                        )
                        specs.append(
                            ScenarioSpec(
                                dataset_type=dataset_type,
                                scenario_id=scenario_id,
                                error_domain=str(domain),
                                affected_center=center_id,
                                error_rate=rate,
                                mechanism=str(mechanism),
                                replicate=replicate,
                                seed=seed,
                            )
                        )
    return specs


def _mini_specs(config: Mapping[str, Any]) -> list[ScenarioSpec]:
    specs: list[ScenarioSpec] = []
    namespace = str(config["seeds"]["mini_namespace"])
    count = int(config["replicates"]["mini_per_domain"])
    for domain in config["error_domains"]:
        mechanisms = list(config["mechanisms"][domain])
        for replicate in range(1, count + 1):
            center_id = CENTERS[(replicate - 1) % len(CENTERS)]
            rate = float(config["error_rates"][(replicate - 1) % 3])
            mechanism = str(mechanisms[(replicate - 1) % len(mechanisms)])
            seed = _stable_seed(
                namespace, domain, center_id, rate, mechanism, replicate
            )
            specs.append(
                ScenarioSpec(
                    dataset_type="mini",
                    scenario_id=(
                        f"MINI-{domain.split('_')[0]}-{center_id}-s{replicate:02d}"
                    ),
                    error_domain=str(domain),
                    affected_center=center_id,
                    error_rate=rate,
                    mechanism=mechanism,
                    replicate=replicate,
                    seed=seed,
                )
            )
    return specs


def _heterogeneity_specs(config: Mapping[str, Any]) -> list[ScenarioSpec]:
    specs = []
    namespace = str(config["seeds"]["heterogeneity_namespace"])
    replicates = int(config["replicates"]["heterogeneity_per_scenario"])
    for domain in [
        "H1_case_mix",
        "H2_treatment_preference",
        "H3_administrative_followup",
    ]:
        for replicate in range(1, replicates + 1):
            center_id = CENTERS[(replicate - 1) % len(CENTERS)]
            seed = _stable_seed(
                namespace, domain, center_id, replicate
            )
            specs.append(
                ScenarioSpec(
                    dataset_type="heterogeneity_negative_control",
                    scenario_id=f"{domain}-{center_id}-s{replicate:03d}",
                    error_domain=domain,
                    affected_center=center_id,
                    error_rate=0.0,
                    mechanism="No data error",
                    replicate=replicate,
                    seed=seed,
                )
            )
    return specs


def _assert_seed_independence(
    mini_specs: Sequence[ScenarioSpec],
    development_specs: Sequence[ScenarioSpec],
    validation_specs: Sequence[ScenarioSpec],
    heterogeneity_specs: Sequence[ScenarioSpec],
) -> None:
    sets = {
        "mini": {spec.seed for spec in mini_specs},
        "development": {spec.seed for spec in development_specs},
        "validation": {spec.seed for spec in validation_specs},
        "heterogeneity": {spec.seed for spec in heterogeneity_specs},
    }
    names = list(sets)
    for index, name in enumerate(names):
        if len(sets[name]) != len(
            {
                spec.scenario_id
                for spec in {
                    "mini": mini_specs,
                    "development": development_specs,
                    "validation": validation_specs,
                    "heterogeneity": heterogeneity_specs,
                }[name]
            }
        ):
            raise AssertionError(f"Duplicate fixed seeds within {name}.")
        for other in names[index + 1 :]:
            overlap = sets[name].intersection(sets[other])
            if overlap:
                raise AssertionError(
                    f"Seed overlap between {name} and {other}: "
                    f"{sorted(overlap)[:5]}"
                )


def _run_specs(
    specs: Sequence[ScenarioSpec],
    *,
    worker: Any,
    initializer_args: tuple[Any, ...],
    workers: int,
    progress_label: str,
    existing: Mapping[str, Mapping[str, Any]] | None = None,
    checkpoint_callback: Any | None = None,
) -> dict[str, dict[str, Any]]:
    results = {
        str(key): dict(value) for key, value in (existing or {}).items()
    }
    pending = [spec for spec in specs if spec.scenario_id not in results]
    if not pending:
        return results
    max_workers = max(1, min(int(workers), len(pending)))
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_initialize_runtime,
        initargs=initializer_args,
    ) as pool:
        future_map = {
            pool.submit(worker, spec): spec.scenario_id for spec in pending
        }
        completed = len(results)
        for future in as_completed(future_map):
            result = future.result()
            results[str(result["scenario_id"])] = result
            completed += 1
            if completed % 100 == 0 or completed == len(specs):
                print(
                    f"[progress] {progress_label}: {completed}/{len(specs)} scenarios",
                    flush=True,
                )
                if checkpoint_callback is not None:
                    checkpoint_callback(results)
    return results


def _full_restoration_smoke(
    specs: Sequence[ScenarioSpec],
) -> list[dict[str, Any]]:
    clean = _RUNTIME["clean_chain"]["full"]
    tolerance = float(
        _RUNTIME["v2_config"]["clinical_numerical_tolerance"]
    )
    rows = []
    for domain in _RUNTIME["v2_config"]["error_domains"]:
        spec = next(item for item in specs if item.error_domain == domain)
        corrupted, _, changes = _inject_error(
            _RUNTIME["clean_frames"], spec
        )
        restored, corrected = _restore_reviewed_errors(
            corrupted,
            clean_frames=_RUNTIME["clean_frames"],
            affected_center=spec.affected_center,
            changes=changes,
            review_center=spec.affected_center,
            reviewed_positions=sorted(changes),
        )
        chain = _V1._evaluate_chain(restored, include_loco=False)
        full = chain["full"]
        checks = {
            "HR": abs(
                float(full["primary"]["HR"]) - float(clean["primary"]["HR"])
            ),
            "robust_SE": abs(
                float(full["primary"]["robust_SE"])
                - float(clean["primary"]["robust_SE"])
            ),
            "RMST": abs(
                float(full["weighted_RMST_difference"])
                - float(clean["weighted_RMST_difference"])
            ),
            "max_SMD": abs(
                float(full["max_SMD_after_IPTW"])
                - float(clean["max_SMD_after_IPTW"])
            ),
            "ESS": abs(float(full["ess"]) - float(clean["ess"])),
        }
        passed = (
            len(corrected) == len(changes)
            and all(value <= tolerance for value in checks.values())
        )
        if not passed:
            raise AssertionError(
                f"100% review/restoration smoke failed for {domain}: {checks}"
            )
        rows.append(
            {
                "error_domain": domain,
                "n_injected": int(len(changes)),
                "n_restored": int(len(corrected)),
                "maximum_absolute_difference": float(max(checks.values())),
                "tolerance": tolerance,
                "status": "PASS",
            }
        )
    return rows


def _flatten_results(
    results: Mapping[str, Mapping[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for scenario_id in sorted(results):
        result = results[scenario_id]
        rows.extend(result.get("rows", []))
        if not bool(result.get("success")):
            failures.append(
                {
                    "scenario_id": scenario_id,
                    "error": str(result.get("error", "Unknown failure")),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(failures)


def _safe_median(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.median()) if len(values) else None


def _aggregate_yield(table: pd.DataFrame, numerator: str) -> float | None:
    denominator = pd.to_numeric(
        table["review_count"], errors="coerce"
    ).sum()
    if denominator <= 0:
        return None
    return float(
        pd.to_numeric(table[numerator], errors="coerce").sum()
        / denominator
    )


def _minimum_review_table(validation: pd.DataFrame) -> pd.DataFrame:
    candidates = validation.loc[
        validation["scenario_impactful"].eq(True)
        & validation["review_budget"].gt(0)
        & validation["inferential_state_restored"].eq(True)
        & ~validation["decision_after"].eq("Hold")
    ].copy()
    if candidates.empty:
        return pd.DataFrame(
            columns=[
                "scenario_id",
                "review_strategy",
                "minimum_review_count",
                "minimum_review_budget",
            ]
        )
    candidates = candidates.sort_values(
        ["scenario_id", "review_strategy", "review_count", "review_budget"]
    )
    return candidates.groupby(
        ["scenario_id", "review_strategy"], as_index=False
    ).first()[
        [
            "scenario_id",
            "review_strategy",
            "review_count",
            "review_budget",
        ]
    ].rename(
        columns={
            "review_count": "minimum_review_count",
            "review_budget": "minimum_review_budget",
        }
    )


def _strategy_comparison(
    validation: pd.DataFrame,
    minimum_review: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for budget in [0.05, 0.10, 0.20]:
        current = validation.loc[validation["review_budget"].eq(budget)]
        summaries: dict[str, dict[str, Any]] = {}
        for strategy in ["R1_random", "R2_rule_based", "R3_effect_aware"]:
            subset = current.loc[current["review_strategy"].eq(strategy)]
            impactful = subset.loc[subset["scenario_impactful"].eq(True)]
            min_subset = minimum_review.loc[
                minimum_review["review_strategy"].eq(strategy)
            ]
            summaries[strategy] = {
                "error_yield": _aggregate_yield(
                    subset, "reviewed_error_count"
                ),
                "impactful_error_yield": _aggregate_yield(
                    impactful, "reviewed_impactful_error_count"
                ),
                "median_loghr_recovery": _safe_median(
                    subset["recovery_loghr"]
                ),
                "median_rmst_recovery": _safe_median(
                    subset["recovery_rmst"]
                ),
                "inferential_restored_rate": float(
                    impactful["inferential_state_restored"].mean()
                )
                if len(impactful)
                else math.nan,
                "missed_impactful_error_n": int(
                    (
                        pd.to_numeric(
                            impactful["true_error_count"], errors="coerce"
                        )
                        - pd.to_numeric(
                            impactful["reviewed_impactful_error_count"],
                            errors="coerce",
                        )
                    ).sum()
                ),
                "median_number_needed_to_review": _safe_median(
                    min_subset["minimum_review_count"]
                ),
                "failure_rate": float(
                    (~subset["analysis_estimable"].eq(True)).mean()
                ),
            }
        r1 = summaries["R1_random"]
        for comparison, strategy in [
            ("R2 versus R1", "R2_rule_based"),
            ("R3 versus R1", "R3_effect_aware"),
            ("R3 versus R2", "R3_effect_aware"),
        ]:
            baseline_name = (
                "R2_rule_based" if comparison == "R3 versus R2" else "R1_random"
            )
            base = summaries[baseline_name]
            candidate = summaries[strategy]
            error_ratio = (
                candidate["error_yield"] / base["error_yield"]
                if candidate["error_yield"] is not None
                and base["error_yield"] not in [None, 0]
                else math.nan
            )
            impactful_ratio = (
                candidate["impactful_error_yield"]
                / base["impactful_error_yield"]
                if candidate["impactful_error_yield"] is not None
                and base["impactful_error_yield"] not in [None, 0]
                else math.nan
            )
            candidate_nnr = candidate["median_number_needed_to_review"]
            base_nnr = base["median_number_needed_to_review"]
            workload_reduction = (
                1.0 - float(candidate_nnr) / float(base_nnr)
                if candidate_nnr is not None
                and base_nnr not in [None, 0]
                else math.nan
            )
            rows.append(
                {
                    "review_budget": budget,
                    "comparison": comparison,
                    "error_yield_ratio": error_ratio,
                    "impactful_error_yield_ratio": impactful_ratio,
                    "median_loghr_recovery_difference": (
                        float(candidate["median_loghr_recovery"])
                        - float(base["median_loghr_recovery"])
                        if candidate["median_loghr_recovery"] is not None
                        and base["median_loghr_recovery"] is not None
                        else math.nan
                    ),
                    "median_rmst_recovery_difference": (
                        float(candidate["median_rmst_recovery"])
                        - float(base["median_rmst_recovery"])
                        if candidate["median_rmst_recovery"] is not None
                        and base["median_rmst_recovery"] is not None
                        else math.nan
                    ),
                    "restored_inferential_state_difference": (
                        float(candidate["inferential_restored_rate"])
                        - float(base["inferential_restored_rate"])
                    ),
                    "missed_impactful_errors_candidate": candidate[
                        "missed_impactful_error_n"
                    ],
                    "missed_impactful_errors_reference": base[
                        "missed_impactful_error_n"
                    ],
                    "median_number_needed_to_review_candidate": candidate_nnr,
                    "median_number_needed_to_review_reference": base_nnr,
                    "review_workload_reduction": workload_reduction,
                    "failure_rate_candidate": candidate["failure_rate"],
                }
            )
    return pd.DataFrame(rows)


def _budget_performance(validation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (strategy, budget), subset in validation.groupby(
        ["review_strategy", "review_budget"], sort=True
    ):
        impactful = subset.loc[subset["scenario_impactful"].eq(True)]
        rows.append(
            {
                "review_strategy": strategy,
                "review_budget": float(budget),
                "n_scenarios": int(len(subset)),
                "audit_initiation_rate": float(
                    subset["review_started"].mean()
                ),
                "total_records_reviewed": int(
                    pd.to_numeric(
                        subset["review_count"], errors="coerce"
                    ).sum()
                ),
                "error_yield": _aggregate_yield(
                    subset, "reviewed_error_count"
                ),
                "error_recall": float(
                    pd.to_numeric(
                        subset["reviewed_error_count"], errors="coerce"
                    ).sum()
                    / pd.to_numeric(
                        subset["true_error_count"], errors="coerce"
                    ).sum()
                ),
                "impactful_error_yield": _aggregate_yield(
                    impactful, "reviewed_impactful_error_count"
                ),
                "median_loghr_recovery": _safe_median(
                    subset["recovery_loghr"]
                ),
                "median_rmst_recovery": _safe_median(
                    subset["recovery_rmst"]
                ),
                "median_smd_recovery": _safe_median(
                    subset["recovery_smd"]
                ),
                "median_ess_recovery": _safe_median(
                    subset["recovery_ess"]
                ),
                "inferential_state_restored_rate_impactful": (
                    float(impactful["inferential_state_restored"].mean())
                    if len(impactful)
                    else math.nan
                ),
                "missed_impactful_scenario_rate": (
                    float(impactful["missed_audit"].mean())
                    if len(impactful)
                    else math.nan
                ),
                "nonestimability_rate": float(
                    (~subset["analysis_estimable"].eq(True)).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _error_domain_performance(validation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (domain, strategy, budget), subset in validation.groupby(
        ["error_domain", "review_strategy", "review_budget"], sort=True
    ):
        impactful = subset.loc[subset["scenario_impactful"].eq(True)]
        rows.append(
            {
                "error_domain": domain,
                "review_strategy": strategy,
                "review_budget": float(budget),
                "n_scenarios": int(len(subset)),
                "impactful_scenarios": int(
                    subset["scenario_impactful"].sum()
                ),
                "audit_trigger_rate": float(
                    subset["audit_triggered"].mean()
                ),
                "correct_center_localization_rate": float(
                    subset["correct_center_flag"].mean()
                ),
                "correct_domain_localization_rate": float(
                    subset["correct_domain_flag"].mean()
                ),
                "error_yield": _aggregate_yield(
                    subset, "reviewed_error_count"
                ),
                "error_recall": float(
                    pd.to_numeric(
                        subset["reviewed_error_count"], errors="coerce"
                    ).sum()
                    / max(
                        1.0,
                        pd.to_numeric(
                            subset["true_error_count"], errors="coerce"
                        ).sum(),
                    )
                ),
                "median_loghr_recovery": _safe_median(
                    subset["recovery_loghr"]
                ),
                "median_rmst_recovery": _safe_median(
                    subset["recovery_rmst"]
                ),
                "inferential_state_restored_rate_impactful": (
                    float(impactful["inferential_state_restored"].mean())
                    if len(impactful)
                    else math.nan
                ),
                "missed_impactful_error_n": int(
                    (
                        pd.to_numeric(
                            impactful["true_error_count"], errors="coerce"
                        )
                        - pd.to_numeric(
                            impactful["reviewed_impactful_error_count"],
                            errors="coerce",
                        )
                    ).sum()
                ),
                "nonestimability_rate": float(
                    (~subset["analysis_estimable"].eq(True)).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _negative_control_summary(heterogeneity: pd.DataFrame) -> pd.DataFrame:
    unique = heterogeneity.loc[
        heterogeneity["review_strategy"].eq("R3_effect_aware")
        & heterogeneity["review_budget"].eq(0.0)
    ]
    rows = []
    for domain, subset in unique.groupby("error_domain", sort=True):
        rows.append(
            {
                "heterogeneity_scenario": domain,
                "n_replicates": int(len(subset)),
                "false_data_error_classification_rate": float(
                    subset["false_data_error_classification"].mean()
                ),
                "unnecessary_hold_rate": float(
                    subset["unnecessary_hold"].mean()
                ),
                "unnecessary_source_review_initiation_rate": float(
                    subset["audit_triggered"].mean()
                ),
                "correct_heterogeneity_domain_classification_rate": float(
                    subset["correct_heterogeneity_classification"].mean()
                ),
                "data_quality_pass_rate": float(
                    subset["data_quality_status"].eq("Pass").mean()
                ),
                "estimand_warning_or_hold_rate": float(
                    subset["estimand_adequacy_status"]
                    .isin(["Warning", "Hold"])
                    .mean()
                ),
                "comparability_warning_or_hold_rate": float(
                    subset["comparability_positivity_status"]
                    .isin(["Warning", "Hold"])
                    .mean()
                ),
                "analysis_nonestimability_rate": float(
                    (~subset["analysis_estimable"].eq(True)).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _decision_transitions(validation: pd.DataFrame) -> pd.DataFrame:
    return (
        validation.groupby(
            [
                "error_domain",
                "review_strategy",
                "review_budget",
                "decision_before",
                "decision_after",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="n")
        .sort_values(
            ["error_domain", "review_strategy", "review_budget"]
        )
    )


def _missed_impactful_summary(validation: pd.DataFrame) -> pd.DataFrame:
    impactful = validation.loc[
        validation["scenario_impactful"].eq(True)
        & validation["review_budget"].gt(0)
    ].copy()
    if impactful.empty:
        return pd.DataFrame(
            [
                {
                    "status": "No impactful controlled-error scenarios.",
                }
            ]
        )
    impactful["missed_error_n"] = (
        pd.to_numeric(impactful["true_error_count"], errors="coerce")
        - pd.to_numeric(
            impactful["reviewed_impactful_error_count"], errors="coerce"
        )
    )
    return (
        impactful.groupby(
            [
                "error_domain",
                "affected_center",
                "error_rate",
                "mechanism",
                "review_strategy",
                "review_budget",
            ],
            dropna=False,
        )
        .agg(
            n_impactful_scenarios=("scenario_id", "nunique"),
            missed_impactful_error_n=("missed_error_n", "sum"),
            missed_audit_scenario_n=("missed_audit", "sum"),
            median_loghr_recovery=("recovery_loghr", "median"),
            median_rmst_recovery=("recovery_rmst", "median"),
        )
        .reset_index()
        .sort_values(
            [
                "missed_impactful_error_n",
                "error_domain",
                "review_budget",
            ],
            ascending=[False, True, True],
        )
    )


def _validation_overview(
    validation: pd.DataFrame,
    development_results: Mapping[str, Mapping[str, Any]],
    validation_results: Mapping[str, Mapping[str, Any]],
    heterogeneity_results: Mapping[str, Mapping[str, Any]],
    component_scales: Mapping[str, float],
    decision: str,
    decision_reason: str,
) -> pd.DataFrame:
    clean = _RUNTIME["clean_chain"]["full"]
    unique = validation.loc[
        validation["review_strategy"].eq("R3_effect_aware")
        & validation["review_budget"].eq(0.0)
    ]
    rows: list[dict[str, Any]] = [
        {"item": "Final feasibility decision", "value": decision},
        {"item": "Decision rationale", "value": decision_reason},
        {
            "item": "Validation controlled-error scenarios",
            "value": int(unique["scenario_id"].nunique()),
        },
        {
            "item": "Development scenarios attempted",
            "value": int(len(development_results)),
        },
        {
            "item": "Validation scenarios attempted",
            "value": int(len(validation_results)),
        },
        {
            "item": "Heterogeneity scenarios attempted",
            "value": int(len(heterogeneity_results)),
        },
        {
            "item": "Validation impactful-scenario rate",
            "value": float(unique["scenario_impactful"].mean()),
        },
        {
            "item": "Validation audit-trigger rate",
            "value": float(unique["audit_triggered"].mean()),
        },
        {
            "item": "Validation correct-center localization rate",
            "value": float(unique["correct_center_flag"].mean()),
        },
        {
            "item": "Validation correct-domain localization rate",
            "value": float(unique["correct_domain_flag"].mean()),
        },
        {"item": "Clean HR", "value": float(clean["primary"]["HR"])},
        {
            "item": "Clean robust SE",
            "value": float(clean["primary"]["robust_SE"]),
        },
        {
            "item": "Clean 24-month RMST difference",
            "value": float(clean["weighted_RMST_difference"]),
        },
    ]
    for component in COMPONENTS:
        rows.append(
            {
                "item": f"Frozen development p95 scale: {component}",
                "value": float(component_scales[component]),
            }
        )
    return pd.DataFrame(rows)


def _decide(
    comparison: pd.DataFrame,
    domain_performance: pd.DataFrame,
    negative_controls: pd.DataFrame,
) -> tuple[str, str]:
    r3 = comparison.loc[
        comparison["comparison"].eq("R3 versus R1")
        & comparison["review_budget"].isin([0.10, 0.20])
    ]
    stable = bool(
        len(r3) == 2
        and (r3["error_yield_ratio"] > 1.0).all()
        and (
            (r3["median_loghr_recovery_difference"] > 0)
            | (r3["median_rmst_recovery_difference"] > 0)
        ).all()
    )
    false_error = float(
        negative_controls[
            "false_data_error_classification_rate"
        ].max()
    )
    excessive_false = bool(false_error > 0.05)
    excessive_hold = bool(
        float(negative_controls["unnecessary_hold_rate"].max()) > 0.20
    )
    key = domain_performance.loc[
        domain_performance["error_domain"].isin(
            [
                "E4_outcome_over_ascertainment",
                "E5_treatment_misclassification",
            ]
        )
        & domain_performance["review_strategy"].eq("R3_effect_aware")
        & domain_performance["review_budget"].eq(0.20)
    ]
    key_weak = bool(
        len(key) < 2
        or (key["error_recall"] < 0.40).any()
        or (key["median_loghr_recovery"].fillna(0) <= 0).any()
    )
    if not stable or excessive_false:
        reason = (
            "R3 did not show stable superiority at both 10% and 20% budgets."
            if not stable
            else "Negative controls exceeded the prespecified 5% false data-error classification boundary."
        )
        return "NO-GO", reason
    if key_weak or excessive_hold:
        limitations = []
        if key_weak:
            limitations.append(
                "outcome over-ascertainment or treatment misclassification remained insufficient"
            )
        if excessive_hold:
            limitations.append(
                "the conservative impact-trigger rule produced frequent unnecessary Holds in error-free heterogeneity controls"
            )
        reason = (
            "R3 improved overall prioritized review, but "
            + " and ".join(limitations)
            + "; claims must be limited to review prioritization"
        )
        if excessive_hold:
            reason += " and the Hold rule requires revision."
        else:
            reason += "."
        return ("GO WITH REVISION", reason)
    return (
        "GO",
        "R3 was stably superior at 10% and 20%, improved important-error recovery, and did not materially increase false data-error classification in heterogeneity controls.",
    )


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            str(key): _json_safe(value)
            for key, value in row.items()
        }
        for row in frame.replace({np.nan: None}).to_dict(orient="records")
    ]


def _workbook_payload(
    *,
    overview: pd.DataFrame,
    comparison: pd.DataFrame,
    budget: pd.DataFrame,
    domain: pd.DataFrame,
    negative: pd.DataFrame,
    transitions: pd.DataFrame,
    missed: pd.DataFrame,
    run_qc: pd.DataFrame,
) -> dict[str, Any]:
    sheets = [
        "README",
        "Validation_Overview",
        "Strategy_Comparison",
        "Budget_Performance",
        "Error_Domain_Performance",
        "Heterogeneity_Negative_Controls",
        "Recovery_and_Decisions",
        "Missed_Impactful_Errors",
        "Run_QC",
    ]
    dictionary = pd.DataFrame(
        [
            {
                "sheet": "README",
                "content": "Scope, privacy boundary, definitions, and sheet dictionary.",
            },
            {
                "sheet": "Validation_Overview",
                "content": "Frozen clean benchmark, fixed seed counts, R3 scales, and feasibility decision.",
            },
            {
                "sheet": "Strategy_Comparison",
                "content": "Primary R3-versus-R1 and secondary comparisons at each nonzero budget.",
            },
            {
                "sheet": "Budget_Performance",
                "content": "Aggregate yield, recovery, missed audit, and estimability by strategy and budget.",
            },
            {
                "sheet": "Error_Domain_Performance",
                "content": "Prespecified domain-strategy-budget results; no pooled-only claim.",
            },
            {
                "sheet": "Heterogeneity_Negative_Controls",
                "content": "H1-H3 false classification, Hold, source-review, and domain-classification rates.",
            },
            {
                "sheet": "Recovery_and_Decisions",
                "content": "Pass/Warning/Hold transitions after simulated source verification.",
            },
            {
                "sheet": "Missed_Impactful_Errors",
                "content": "Aggregate missed errors from impactful scenarios by domain, center, strategy, and budget.",
            },
            {
                "sheet": "Run_QC",
                "content": "Seeds, failures, numerical restoration checks, versions, and file hashes.",
            },
        ]
    )
    metadata = {
        "README": {
            "content": "Second-stage prioritized local source-verification validation.",
            "source": "Frozen first-stage audit outputs and specified clean Excel.",
            "class": "Protocol dictionary; no patient-level data.",
            "denominator": "Not applicable.",
            "inclusion": "Only the nine requested sheets are included.",
        },
        "Validation_Overview": {
            "content": "Independent validation scope and high-level feasibility decision.",
            "source": "Frozen clean analysis, development scales, held-out validation.",
            "class": "Aggregate study-level results.",
            "denominator": "Prespecified development, validation, and heterogeneity scenarios.",
            "inclusion": "Development data set scales only; performance uses validation seeds.",
        },
        "Strategy_Comparison": {
            "content": "Primary and secondary fixed-budget review comparisons.",
            "source": "Independent controlled-error validation set.",
            "class": "Aggregate scenario-strategy comparison.",
            "denominator": "All retained validation seeds at 5%, 10%, and 20% budgets.",
            "inclusion": "R3 weights fixed before validation; failed seeds not replaced.",
        },
        "Budget_Performance": {
            "content": "Review workload, error yield, recovery, and estimability.",
            "source": "Independent controlled-error validation set.",
            "class": "Aggregate scenario-level performance.",
            "denominator": "Scenario × strategy × budget.",
            "inclusion": "Budgets use identical record counts within each reviewed center.",
        },
        "Error_Domain_Performance": {
            "content": "Domain-specific performance with emphasis on E4 and E5.",
            "source": "Independent controlled-error validation set.",
            "class": "Aggregate domain-strategy-budget results.",
            "denominator": "All fixed validation seeds in each prespecified domain.",
            "inclusion": "Mechanisms marked not applicable are not duplicated.",
        },
        "Heterogeneity_Negative_Controls": {
            "content": "Error-free case-mix, treatment-preference, and administrative-follow-up heterogeneity.",
            "source": "Three prespecified synthetic negative-control mechanisms.",
            "class": "Aggregate error-free synthetic scenarios.",
            "denominator": "100 fixed seeds per heterogeneity scenario.",
            "inclusion": "Valid definitions and unique in-memory identifiers; no injected data errors.",
        },
        "Recovery_and_Decisions": {
            "content": "Provisional Pass/Warning/Hold transitions.",
            "source": "Oracle source-verification simulation.",
            "class": "Aggregate transition counts.",
            "denominator": "Validation scenario × strategy × budget.",
            "inclusion": "Only reviewed injected records are restored; no imputation.",
        },
        "Missed_Impactful_Errors": {
            "content": "Missed records in scenarios that materially shifted HR, RMST, or inference.",
            "source": "Independent controlled-error validation set.",
            "class": "Aggregate grouped counts; no record identities.",
            "denominator": "Impactful validation scenarios at nonzero budgets.",
            "inclusion": "Impactful denotes scenario-level effect under frozen clean envelopes.",
        },
        "Run_QC": {
            "content": "Execution quality control, restoration tests, versions, and hashes.",
            "source": "Runtime and output artifacts.",
            "class": "Technical quality control.",
            "denominator": "All planned stages and fixed seeds.",
            "inclusion": "Failures retained; temporary files removed after successful completion.",
        },
    }
    tables = {
        "README": _records(dictionary),
        "Validation_Overview": _records(overview),
        "Strategy_Comparison": _records(comparison),
        "Budget_Performance": _records(budget),
        "Error_Domain_Performance": _records(domain),
        "Heterogeneity_Negative_Controls": _records(negative),
        "Recovery_and_Decisions": _records(transitions),
        "Missed_Impactful_Errors": _records(missed),
        "Run_QC": _records(run_qc),
    }
    return {"order": sheets, "metadata": metadata, "tables": tables}


# Excel export uses the portable openpyxl writer.


def _write_workbook(output_path, payload, config, qa_dir=None):
    write_workbook(output_path, payload)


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
        {"qc_item": "Project commit", "value": commit, "status": "INFO"},
    ]


def _write_report(
    path: Path,
    *,
    comparison: pd.DataFrame,
    budget: pd.DataFrame,
    domain: pd.DataFrame,
    negative: pd.DataFrame,
    minimum_review: pd.DataFrame,
    decision: str,
    decision_reason: str,
    component_scales: Mapping[str, float],
    hashes: Mapping[str, str],
    validation_failures: pd.DataFrame,
    heterogeneity_failures: pd.DataFrame,
) -> None:
    r3_compare = comparison.loc[
        comparison["comparison"].eq("R3 versus R1")
    ].sort_values("review_budget")
    best_row = r3_compare.assign(
        combined_gain=(
            r3_compare["median_loghr_recovery_difference"].fillna(0)
            + r3_compare["median_rmst_recovery_difference"].fillna(0)
        )
    ).sort_values("combined_gain", ascending=False).iloc[0]
    domain20 = domain.loc[
        domain["review_strategy"].eq("R3_effect_aware")
        & domain["review_budget"].eq(0.20)
    ].set_index("error_domain")
    r1_domain20 = domain.loc[
        domain["review_strategy"].eq("R1_random")
        & domain["review_budget"].eq(0.20)
    ].set_index("error_domain")

    def pct(value: Any) -> str:
        return "NA" if pd.isna(value) else f"{100 * float(value):.1f}%"

    def num(value: Any, digits: int = 3) -> str:
        return "NA" if pd.isna(value) else f"{float(value):.{digits}f}"

    compare_lines = []
    for row in r3_compare.to_dict(orient="records"):
        compare_lines.append(
            f"- {pct(row['review_budget'])} budget: error-yield ratio "
            f"{num(row['error_yield_ratio'], 2)}, Δmedian logHR recovery "
            f"{pct(row['median_loghr_recovery_difference'])}, Δmedian RMST "
            f"recovery {pct(row['median_rmst_recovery_difference'])}."
        )
    domain_lines = []
    for name in [
        "E1_baseline_covariate_missingness",
        "E2_early_followup_loss",
        "E3_outcome_under_ascertainment",
        "E4_outcome_over_ascertainment",
        "E5_treatment_misclassification",
    ]:
        row = domain20.loc[name]
        domain_lines.append(
            f"- {name}: audit trigger {pct(row['audit_trigger_rate'])}; "
            f"error recall {pct(row['error_recall'])}; median logHR/RMST "
            f"recovery {pct(row['median_loghr_recovery'])}/"
            f"{pct(row['median_rmst_recovery'])}."
        )
    worse = []
    for name in domain20.index:
        r3_log = domain20.loc[name, "median_loghr_recovery"]
        r1_log = r1_domain20.loc[name, "median_loghr_recovery"]
        r3_rmst = domain20.loc[name, "median_rmst_recovery"]
        r1_rmst = r1_domain20.loc[name, "median_rmst_recovery"]
        if (
            pd.notna(r3_log)
            and pd.notna(r1_log)
            and pd.notna(r3_rmst)
            and pd.notna(r1_rmst)
            and float(r3_log) < float(r1_log)
            and float(r3_rmst) < float(r1_rmst)
        ):
            worse.append(name)
            continue
        if (
            pd.notna(domain20.loc[name, "error_recall"])
            and pd.notna(r1_domain20.loc[name, "error_recall"])
            and float(domain20.loc[name, "error_recall"])
            < float(r1_domain20.loc[name, "error_recall"])
        ):
            worse.append(name)
    neg_lines = []
    for row in negative.to_dict(orient="records"):
        neg_lines.append(
            f"- {row['heterogeneity_scenario']}: false data-error "
            f"classification {pct(row['false_data_error_classification_rate'])}, "
            f"source-review initiation "
            f"{pct(row['unnecessary_source_review_initiation_rate'])}, "
            f"correct residual-domain classification "
            f"{pct(row['correct_heterogeneity_domain_classification_rate'])}."
        )
    minimum_r3 = minimum_review.loc[
        minimum_review["review_strategy"].eq("R3_effect_aware")
    ]
    minimum_r1 = minimum_review.loc[
        minimum_review["review_strategy"].eq("R1_random")
    ]
    med_r3 = _safe_median(minimum_r3["minimum_review_count"])
    med_r1 = _safe_median(minimum_r1["minimum_review_count"])
    scales = ", ".join(
        f"{key}={value:.6g}" for key, value in component_scales.items()
    )
    body = f"""# 多中心回顾性生存研究数据审计：第二阶段验证

## 冻结范围

本阶段只评价在固定人工核查预算下的本地记录优先级。R3 是透明的核查排序工具，不是记录错误证明、自动纠错算法或自动中心剔除器。PS、stabilized IPTW、全局 q01/q99 截断、Efron 加权 Cox、tie-aware robust SE、SMD/gSMD、ESS 和 24 个月加权 RMST 均复用第一阶段冻结实现。

开发集只冻结分量尺度；正式性能仅来自独立 validation seeds。开发集冻结的 p95 尺度为：{scales}。

## 10 个预设问题

### 1. R3 在固定核查预算下是否优于随机核查？

{chr(10).join(compare_lines)}

主要判断：{"是，在10%和20%预算下达到预设的稳定优势标准。" if decision != "NO-GO" else "否，未在10%和20%预算下同时达到预设稳定优势标准。"}

### 2. 优势在 5%、10% 还是 20% 预算最明显？

按 logHR 与 RMST 恢复增益之和，最明显的是 {pct(best_row['review_budget'])} 预算；对应 Δmedian logHR recovery 为 {pct(best_row['median_loghr_recovery_difference'])}，Δmedian RMST recovery 为 {pct(best_row['median_rmst_recovery_difference'])}。

### 3. missingness、early follow-up 和 event under-ascertainment 表现如何？

{chr(10).join(domain_lines[:3])}

### 4. event over-ascertainment 和 treatment misclassification 是否仍然困难？

{chr(10).join(domain_lines[3:])}

这两类格式合法但语义可能错误的记录仍只能被“优先核查”，不能由聚合统计或本地影响分数自动证明为错误。

### 5. R3 是否更快恢复 logHR 和 RMST？

在最佳预算下，相对随机核查的 logHR/RMST 中位恢复增益分别为 {pct(best_row['median_loghr_recovery_difference'])} 和 {pct(best_row['median_rmst_recovery_difference'])}。未触发审计的场景按未核查计入，未被有利地删除。

### 6. 需要核查多少记录才能恢复研究结论？

在可恢复的影响性场景中，R3 恢复到非 Hold 且推断状态与干净分析一致所需的中位最少核查数为 {num(med_r3, 1)} 条；随机核查为 {num(med_r1, 1)} 条。该指标只针对在 5%、10% 或 20% 候选预算内能够恢复的场景。

### 7. H1–H3 是否被误判为数据错误？

{chr(10).join(neg_lines)}

“source-review initiation”只是触发复核，不等于错误归类；false data-error classification 仅在系统把无错误场景归为 unresolved data risk 时计数。

### 8. 系统能否区分 data problem、positivity、follow-up limitation 和 verified heterogeneity？

结果按三条独立轴输出。确定性数据质量规则属于 data problem；H2 的真实治疗偏好归入 structural non-overlap；H3 的真实行政随访缩短归入 follow-up/estimand limitation；H1 的真实病例构成差异归入 verified heterogeneity。任何 positivity warning 均未被命名为 data error。

### 9. 是否存在 R3 比随机核查更差的错误域？

{"有：" + "、".join(worse) + "。" if worse else "在20%预算下，没有错误域出现 error recall 低于随机核查，或 logHR 与 RMST 中位恢复同时低于随机核查。"} 仍应同时查看 error recall 和 missed impactful errors，不能只根据恢复中位数作有利解释。

### 10. 当前框架是否足以进入论文正式验证？

**{decision}**

{decision_reason}

当前允许的表述是 *effect-aware prioritized local source verification*。不得表述为通用异常检测、自动错误识别或自动中心删除。

## 运行完整性

- Validation failures retained: {len(validation_failures)}
- Heterogeneity negative-control failures retained: {len(heterogeneity_failures)}
- 100% 覆盖所有已注错记录的独立 smoke test 均在 1×10^-5 内回到干净统计结果。
- 最终 Parquet 每行仅代表“场景×seed×策略×预算”；不含患者标识、行号、记录级分数或排序。
"""
    body_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    hash_lines = "\n".join(
        f"- `{name}`: `{value}`" for name, value in hashes.items()
    )
    report = (
        body
        + "\n## SHA-256\n\n"
        + hash_lines
        + f"\n- `audit_v2_report.md body before this SHA section`: `{body_hash}`\n"
        + "\n说明：报告文件无法在自身内容中嵌入其最终文件哈希而保持哈希不变，因此记录可复核的正文哈希；其余最终文件记录完整文件哈希。\n"
    )
    path.write_text(report, encoding="utf-8")


def _cleanup_output(output_dir):
    # Preserve checkpoints and arbitrary user files; never recursively clean output.
    return None


def _write_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        pickle.dump(dict(payload), handle, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="audit_v2_config.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--qa-dir",
        help="Optional external directory for temporary all-sheet QA renders.",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    config_path = Path(args.config).resolve()
    config = _read_yaml(config_path)
    if args.workers is not None:
        config["workers"] = max(1, int(args.workers))
    output_dir = Path(config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    batch_path = script_path
    first_stage_dir = Path(config["first_stage_dir"]).resolve()
    project_root = Path(config["project_root"]).resolve()
    input_path = Path(config["input_path"]).resolve()
    first_script = first_stage_dir / "audit_pilot.py"
    first_config_path = first_stage_dir / "audit_config.yaml"
    first_workbook = first_stage_dir / "audit_results.xlsx"
    first_parquet = first_stage_dir / "audit_replicates.parquet"
    required_inputs = [
        input_path,
        first_script,
        first_config_path,
        first_workbook,
        first_parquet,
    ]
    missing = [str(path) for path in required_inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    hashes_at_start = {
        "input": _sha256(input_path),
        "first_stage_script": _sha256(first_script),
        "first_stage_config": _sha256(first_config_path),
        "first_stage_workbook": _sha256(first_workbook),
        "first_stage_parquet": _sha256(first_parquet),
        "script": _sha256(script_path),
        "config": _sha256(config_path),
        "batch": _sha256(batch_path),
    }
    checkpoint_path = output_dir / "audit_v2_checkpoint.pkl"
    compatibility = hashlib.sha256(
        json.dumps(hashes_at_start, sort_keys=True).encode("utf-8")
    ).hexdigest()
    checkpoint: dict[str, Any] = {}
    if checkpoint_path.exists():
        try:
            with checkpoint_path.open("rb") as handle:
                candidate = pickle.load(handle)
            if candidate.get("compatibility") == compatibility:
                checkpoint = candidate
                print("[resume] compatible second-stage checkpoint loaded", flush=True)
            else:
                # Retain resumable checkpoints; they are excluded from the public release.
                print("[resume] stale checkpoint ignored", flush=True)
        except Exception:
            # Retain resumable checkpoints; they are excluded from the public release.
            print("[resume] unreadable checkpoint ignored", flush=True)

    v1 = _load_v1(first_stage_dir)
    v1_config = _read_yaml(first_config_path)
    v1_config["workers"] = int(config["workers"])
    _, frame, clean_frames, clean_levels = v1._load_input(v1_config)
    reference, threshold, impact_thresholds, _ = (
        _load_first_stage_reference(first_workbook)
    )
    provisional_scales = {component: 1.0 for component in COMPONENTS}
    init_base = (
        str(project_root),
        str(first_stage_dir),
        clean_frames,
        clean_levels,
        v1_config,
        config,
        reference,
        threshold,
        impact_thresholds,
    )
    _initialize_runtime(
        *init_base,
        clean_chain={},
        component_scales=provisional_scales,
    )
    print("[stage 1] clean smoke test", flush=True)
    clean_chain = v1._evaluate_chain(clean_frames, include_loco=True)
    v1._validate_clean(frame, clean_frames, clean_chain, v1_config)
    _initialize_runtime(
        *init_base,
        clean_chain=clean_chain,
        component_scales=provisional_scales,
    )
    clean_axes = _axis_statuses(clean_chain["center_features"])
    print("[stage 1] clean benchmark PASS", flush=True)

    mini_specs = _mini_specs(config)
    development_specs = _controlled_specs(
        config,
        dataset_type="development",
        replicates=int(config["replicates"]["development_per_cell"]),
        namespace=str(config["seeds"]["development_namespace"]),
    )
    validation_specs = _controlled_specs(
        config,
        dataset_type="validation",
        replicates=int(config["replicates"]["validation_per_cell"]),
        namespace=str(config["seeds"]["validation_namespace"]),
    )
    heterogeneity_specs = _heterogeneity_specs(config)
    _assert_seed_independence(
        mini_specs,
        development_specs,
        validation_specs,
        heterogeneity_specs,
    )
    if len(development_specs) != 720 or len(validation_specs) != 2160:
        raise AssertionError(
            f"Unexpected controlled scenario counts: "
            f"development={len(development_specs)}, "
            f"validation={len(validation_specs)}"
        )
    if len(heterogeneity_specs) != 300:
        raise AssertionError("Exactly 300 heterogeneity seeds are required.")

    print("[stage 2] two mini seeds per error domain", flush=True)
    mini_init = (
        *init_base,
        clean_chain,
        provisional_scales,
    )
    mini_results = _run_specs(
        mini_specs,
        worker=_validation_worker,
        initializer_args=mini_init,
        workers=int(config["workers"]),
        progress_label="mini validation",
    )
    mini_failures = [
        result for result in mini_results.values() if not result.get("success")
    ]
    if mini_failures:
        raise RuntimeError(f"Mini validation failed: {mini_failures[:2]}")
    print("[stage 2] mini validation PASS", flush=True)

    print("[stage 3] development set and component-scale freeze", flush=True)
    development_results = {
        str(key): dict(value)
        for key, value in checkpoint.get("development_results", {}).items()
    }

    def save_development(current: Mapping[str, Any]) -> None:
        checkpoint.update(
            {
                "compatibility": compatibility,
                "development_results": dict(current),
            }
        )
        _write_checkpoint(checkpoint_path, checkpoint)

    development_results = _run_specs(
        development_specs,
        worker=_development_worker,
        initializer_args=mini_init,
        workers=int(config["workers"]),
        progress_label="development",
        existing=development_results,
        checkpoint_callback=save_development,
    )
    successful_development = [
        result
        for result in development_results.values()
        if result.get("success")
    ]
    if len(successful_development) < int(0.95 * len(development_specs)):
        raise RuntimeError("Too many development technical failures.")
    component_scales = {}
    for component in COMPONENTS:
        values = [
            float(result["component_p95"][component])
            for result in successful_development
            if math.isfinite(float(result["component_p95"][component]))
        ]
        component_scales[component] = max(
            float(np.median(values)),
            float(config["r3"]["minimum_scale"]),
        )
    checkpoint.update(
        {
            "compatibility": compatibility,
            "development_results": development_results,
            "component_scales": component_scales,
        }
    )
    _write_checkpoint(checkpoint_path, checkpoint)
    print(
        "[stage 3] R3 component scales frozen before validation: "
        + json.dumps(component_scales, sort_keys=True),
        flush=True,
    )
    _initialize_runtime(
        *init_base,
        clean_chain=clean_chain,
        component_scales=component_scales,
    )
    restoration_smoke = _full_restoration_smoke(mini_specs)
    print("[stage 3] 100% restoration smoke PASS", flush=True)

    validation_init = (
        *init_base,
        clean_chain,
        component_scales,
    )
    print("[stage 4] independent validation set", flush=True)
    validation_results = {
        str(key): dict(value)
        for key, value in checkpoint.get("validation_results", {}).items()
    }

    def save_validation(current: Mapping[str, Any]) -> None:
        checkpoint.update(
            {
                "compatibility": compatibility,
                "development_results": development_results,
                "component_scales": component_scales,
                "validation_results": dict(current),
            }
        )
        _write_checkpoint(checkpoint_path, checkpoint)

    validation_results = _run_specs(
        validation_specs,
        worker=_validation_worker,
        initializer_args=validation_init,
        workers=int(config["workers"]),
        progress_label="held-out validation",
        existing=validation_results,
        checkpoint_callback=save_validation,
    )
    checkpoint["validation_results"] = validation_results
    _write_checkpoint(checkpoint_path, checkpoint)

    print("[stage 5] heterogeneity negative controls", flush=True)
    heterogeneity_results = {
        str(key): dict(value)
        for key, value in checkpoint.get("heterogeneity_results", {}).items()
    }

    def save_heterogeneity(current: Mapping[str, Any]) -> None:
        checkpoint.update(
            {
                "compatibility": compatibility,
                "development_results": development_results,
                "component_scales": component_scales,
                "validation_results": validation_results,
                "heterogeneity_results": dict(current),
            }
        )
        _write_checkpoint(checkpoint_path, checkpoint)

    heterogeneity_results = _run_specs(
        heterogeneity_specs,
        worker=_heterogeneity_worker,
        initializer_args=validation_init,
        workers=int(config["workers"]),
        progress_label="heterogeneity negative controls",
        existing=heterogeneity_results,
        checkpoint_callback=save_heterogeneity,
    )
    validation, validation_failures = _flatten_results(validation_results)
    heterogeneity, heterogeneity_failures = _flatten_results(
        heterogeneity_results
    )
    if validation.empty:
        raise RuntimeError("No validation aggregate rows were generated.")
    if heterogeneity.empty:
        raise RuntimeError("No heterogeneity aggregate rows were generated.")

    all_rows = pd.concat([validation, heterogeneity], ignore_index=True)
    required_columns = [
        "scenario_id",
        "dataset_type",
        "error_domain",
        "affected_center",
        "error_rate",
        "mechanism",
        "seed",
        "review_strategy",
        "review_budget",
        "review_count",
        "true_error_count",
        "reviewed_error_count",
        "reviewed_impactful_error_count",
        "error_yield",
        "error_recall",
        "analysis_estimable",
        "hr",
        "loghr",
        "rmst_difference_24m",
        "max_smd",
        "ess",
        "audit_triggered",
        "flagged_center",
        "flagged_domain",
        "correct_center_flag",
        "correct_domain_flag",
        "decision_before",
        "decision_after",
        "recovery_loghr",
        "recovery_rmst",
        "recovery_smd",
        "recovery_ess",
        "inferential_state_restored",
        "residual_classification",
    ]
    missing_columns = [
        column for column in required_columns if column not in all_rows.columns
    ]
    if missing_columns:
        raise AssertionError(f"Missing aggregate output columns: {missing_columns}")
    forbidden_columns = [
        column
        for column in all_rows.columns
        if column.lower() in {"patient_id", "row_index", "_position"}
    ]
    if forbidden_columns:
        raise AssertionError(
            f"Patient-level or row-level output columns detected: {forbidden_columns}"
        )
    all_rows = all_rows.sort_values(
        [
            "dataset_type",
            "scenario_id",
            "review_strategy",
            "review_budget",
        ]
    ).reset_index(drop=True)
    parquet_path = output_dir / "audit_v2_replicates.parquet"
    all_rows.to_parquet(parquet_path, index=False)

    minimum_review = _minimum_review_table(validation)
    comparison = _strategy_comparison(validation, minimum_review)
    budget = _budget_performance(validation)
    domain = _error_domain_performance(validation)
    negative = _negative_control_summary(heterogeneity)
    transitions = _decision_transitions(validation)
    missed = _missed_impactful_summary(validation)
    decision, decision_reason = _decide(comparison, domain, negative)
    overview = _validation_overview(
        validation,
        development_results,
        validation_results,
        heterogeneity_results,
        component_scales,
        decision,
        decision_reason,
    )

    development_failure_n = sum(
        not bool(result.get("success"))
        for result in development_results.values()
    )
    validation_failure_n = sum(
        not bool(result.get("success"))
        for result in validation_results.values()
    )
    heterogeneity_failure_n = sum(
        not bool(result.get("success"))
        for result in heterogeneity_results.values()
    )
    run_qc_rows: list[dict[str, Any]] = [
        {"qc_item": "Input SHA-256", "value": hashes_at_start["input"], "status": "PASS"},
        {
            "qc_item": "First-stage script SHA-256",
            "value": hashes_at_start["first_stage_script"],
            "status": "PASS",
        },
        {
            "qc_item": "First-stage workbook SHA-256",
            "value": hashes_at_start["first_stage_workbook"],
            "status": "PASS",
        },
        {
            "qc_item": "First-stage family-wise threshold",
            "value": threshold,
            "status": "INFO",
        },
        {
            "qc_item": "Mini scenarios",
            "value": len(mini_specs),
            "status": "PASS",
        },
        {
            "qc_item": "Development scenarios",
            "value": len(development_specs),
            "status": "PASS" if development_failure_n == 0 else "WARNING",
        },
        {
            "qc_item": "Development failures retained",
            "value": development_failure_n,
            "status": "PASS" if development_failure_n == 0 else "WARNING",
        },
        {
            "qc_item": "Validation scenarios",
            "value": len(validation_specs),
            "status": "PASS",
        },
        {
            "qc_item": "Validation failures retained",
            "value": validation_failure_n,
            "status": "PASS" if validation_failure_n == 0 else "WARNING",
        },
        {
            "qc_item": "Heterogeneity scenarios",
            "value": len(heterogeneity_specs),
            "status": "PASS",
        },
        {
            "qc_item": "Heterogeneity failures retained",
            "value": heterogeneity_failure_n,
            "status": "PASS" if heterogeneity_failure_n == 0 else "WARNING",
        },
        {
            "qc_item": "Development/validation seed overlap",
            "value": 0,
            "status": "PASS",
        },
        {
            "qc_item": "Aggregate Parquet rows",
            "value": len(all_rows),
            "status": "PASS",
        },
        {
            "qc_item": "Forbidden patient/row-level output columns",
            "value": 0,
            "status": "PASS",
        },
        {
            "qc_item": "Parquet SHA-256",
            "value": _sha256(parquet_path),
            "status": "PASS",
        },
    ]
    for center_id in CENTERS:
        for axis in [
            "data_quality",
            "estimand_adequacy",
            "comparability_positivity",
        ]:
            run_qc_rows.append(
                {
                    "qc_item": f"Clean {center_id} {axis}",
                    "value": clean_axes[center_id][axis],
                    "status": "INFO",
                }
            )
    for row in restoration_smoke:
        run_qc_rows.append(
            {
                "qc_item": f"100% restoration {row['error_domain']}",
                "value": row["maximum_absolute_difference"],
                "status": row["status"],
            }
        )
    run_qc_rows.extend(_version_rows(project_root))
    run_qc = pd.DataFrame(run_qc_rows)

    workbook_path = output_dir / "audit_v2_results.xlsx"
    payload = _workbook_payload(
        overview=overview,
        comparison=comparison,
        budget=budget,
        domain=domain,
        negative=negative,
        transitions=transitions,
        missed=missed,
        run_qc=run_qc,
    )
    qa_dir = Path(args.qa_dir).resolve() if args.qa_dir else None
    _write_workbook(workbook_path, payload, config, qa_dir)

    report_path = output_dir / "audit_v2_report.md"
    final_hashes = {
        "audit_v2.py": _sha256(script_path),
        "audit_v2_config.yaml": _sha256(config_path),
        "python_entry_point": _sha256(batch_path),
        "audit_v2_replicates.parquet": _sha256(parquet_path),
        "audit_v2_results.xlsx": _sha256(workbook_path),
        "input analysis workbook": hashes_at_start["input"],
        "first-stage audit_results.xlsx": hashes_at_start[
            "first_stage_workbook"
        ],
    }
    _write_report(
        report_path,
        comparison=comparison,
        budget=budget,
        domain=domain,
        negative=negative,
        minimum_review=minimum_review,
        decision=decision,
        decision_reason=decision_reason,
        component_scales=component_scales,
        hashes=final_hashes,
        validation_failures=validation_failures,
        heterogeneity_failures=heterogeneity_failures,
    )
    # Retain resumable checkpoints; they are excluded from the public release.
    _cleanup_output(output_dir)

    final_files = sorted(item.name for item in output_dir.iterdir())
    expected_files = sorted(
        [
            "audit_v2.py",
            "audit_v2_config.yaml",
            "audit_v2_results.xlsx",
            "audit_v2_replicates.parquet",
            "audit_v2_report.md",
        ]
    )
    if not set(expected_files).issubset(final_files):
        raise AssertionError(
            f"Required output files are missing: {final_files}"
        )
    reread = pd.read_parquet(parquet_path)
    if len(reread) != len(all_rows):
        raise AssertionError("Final Parquet row count changed after write.")
    if any(
        column.lower() in {"patient_id", "row_index", "_position"}
        for column in reread.columns
    ):
        raise AssertionError("Privacy schema check failed after Parquet readback.")
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "decision": decision,
                "validation_scenarios": len(validation_specs),
                "heterogeneity_scenarios": len(heterogeneity_specs),
                "parquet_rows": len(reread),
                "elapsed_seconds": round(elapsed, 1),
                "outputs": final_files,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
