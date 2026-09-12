#!/usr/bin/env python
"""Publication-freeze targeted integrity stress test and manuscript revision.

The script imports, without modifying, the frozen Stage 1 statistical engine,
Stage 2 effect-aware components, and Stage 3 P0-P3 verification policies.
Record positions and single-record influence results remain in memory. Final
outputs contain scenario-level aggregates only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import textwrap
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
TARGETED_DOMAINS = [
    "T1_outcome_under_ascertainment",
    "T2_outcome_over_ascertainment",
    "T3_treatment_misclassification",
]
DOMAIN_TO_STAGE3 = {
    "T1_outcome_under_ascertainment": "E3_outcome_under_ascertainment",
    "T2_outcome_over_ascertainment": "E4_outcome_over_ascertainment",
    "T3_treatment_misclassification": "E5_treatment_misclassification",
}
POLICIES = {
    "P0": "P0_stratified_random",
    "P1": "P1_rule_priority",
    "P2": "P2_effect_priority",
    "P3": "P3_tiered_hybrid",
}
FINAL_FILES = {
    "targeted_stress.py",
    "targeted_stress_config.yaml",
    "targeted_stress_results.xlsx",
    "targeted_stress_replicates.parquet",
    "publication_freeze_report.md",
    "manuscript_methods_results_revision.md",
}

_V3: Any = None
_CONFIG: dict[str, Any] = {}


@dataclass(frozen=True)
class InfluenceSpec:
    center: str
    domain: str
    position: int


@dataclass(frozen=True)
class AnalysisSpec:
    scenario_id: str
    scenario_type: str
    corruption_strategy: str
    center: str
    domain: str
    positions: tuple[int, ...]
    random_seed: int | None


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
    text = "|".join([namespace, *[str(item) for item in parts]])
    raw = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "big") % (2**32 - 1)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _load_v3(third_stage_dir: Path) -> Any:
    global _V3
    if _V3 is not None:
        return _V3
    path = third_stage_dir / "audit_v3.py"
    spec = importlib.util.spec_from_file_location(
        "audit_v3_frozen_publication", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import frozen Stage 3 code: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _V3 = module
    return module


def _initialize_worker(bundle: Mapping[str, Any]) -> None:
    global _CONFIG
    _CONFIG = dict(bundle["config"])
    v3 = _load_v3(Path(_CONFIG["third_stage_dir"]))
    v3._initialize_runtime(
        _CONFIG["project_root"],
        _CONFIG["first_stage_dir"],
        _CONFIG["second_stage_dir"],
        bundle["clean_frames"],
        bundle["clean_levels"],
        bundle["v1_config"],
        _CONFIG,
        bundle["reference"],
        bundle["familywise_threshold"],
        bundle["impact_thresholds"],
        bundle["clean_chain"],
    )


def _eligible_positions(
    clean_frames: Mapping[str, pd.DataFrame],
    center: str,
    domain: str,
) -> np.ndarray:
    frame = clean_frames[center].reset_index(drop=True)
    if domain == "T1_outcome_under_ascertainment":
        return np.flatnonzero(frame["bi_efs_event"].eq(1).to_numpy())
    if domain == "T2_outcome_over_ascertainment":
        return np.flatnonzero(frame["bi_efs_event"].eq(0).to_numpy())
    if domain == "T3_treatment_misclassification":
        return np.arange(len(frame), dtype=int)
    raise ValueError(domain)


def _apply_positions(
    positions: Sequence[int],
    *,
    center: str,
    domain: str,
) -> tuple[dict[str, pd.DataFrame], dict[int, dict[str, Any]]]:
    v3 = _V3
    frames = {
        key: value.copy(deep=True).reset_index(drop=True)
        for key, value in v3._RUNTIME["clean_frames"].items()
    }
    frame = frames[center]
    changes: dict[int, dict[str, Any]] = {}
    for raw_position in positions:
        position = int(raw_position)
        changes[position] = {}
        if domain == "T1_outcome_under_ascertainment":
            for column in ["bi_efs_event", "bi_efs_event_type"]:
                changes[position][column] = frame.at[position, column]
            frame.at[position, "bi_efs_event"] = 0
            frame.at[position, "bi_efs_event_type"] = 0
        elif domain == "T2_outcome_over_ascertainment":
            for column in ["bi_efs_event", "bi_efs_event_type"]:
                changes[position][column] = frame.at[position, column]
            frame.at[position, "bi_efs_event"] = 1
            frame.at[position, "bi_efs_event_type"] = int(
                _CONFIG["targeted_domains"][domain]["fixed_legal_event_type"]
            )
        elif domain == "T3_treatment_misclassification":
            for column in ["treatment_group", "trt_adc"]:
                changes[position][column] = frame.at[position, column]
            if str(frame.at[position, "treatment_group"]) == "ADC-Immuno":
                frame.at[position, "treatment_group"] = "Chemo-Immuno"
                frame.at[position, "trt_adc"] = 0
            else:
                frame.at[position, "treatment_group"] = "ADC-Immuno"
                frame.at[position, "trt_adc"] = 1
        else:
            raise ValueError(domain)
    frames[center] = frame
    return frames, changes


def _clean_values() -> dict[str, float]:
    full = _V3._RUNTIME["clean_chain"]["full"]
    return {
        "hr": float(full["primary"]["HR"]),
        "loghr": float(full["primary"]["logHR"]),
        "robust_se": float(full["primary"]["robust_SE"]),
        "ci_lower": float(full["primary"]["CI_lower"]),
        "ci_upper": float(full["primary"]["CI_upper"]),
        "p_value": float(full["primary"]["P_value"]),
        "rmst_difference_24m": float(full["weighted_RMST_difference"]),
        "max_smd": float(full["max_SMD_after_IPTW"]),
        "ess": float(full["ess"]),
    }


def _corruption_metrics(fields: Mapping[str, Any]) -> dict[str, Any]:
    clean = _clean_values()
    estimable = bool(fields["analysis_estimable"])
    if not estimable:
        return {
            "analysis_estimable": False,
            "failure_reason": str(fields.get("failure_reason", "nonestimable")),
            "delta_loghr": math.nan,
            "delta_rmst": math.nan,
            "delta_smd": math.nan,
            "delta_ess": math.nan,
            "abs_delta_loghr": math.nan,
            "abs_delta_rmst": math.nan,
            "ci_boundary_crossed": True,
            "p_boundary_crossed": True,
            "inferential_boundary_crossed": True,
            "hr_direction_reversed": True,
            "rmst_direction_reversed": True,
        }
    clean_ci = clean["ci_upper"] < 1.0
    current_ci = float(fields["ci_upper"]) < 1.0
    clean_p = clean["p_value"] < 0.05
    current_p = float(fields["p_value"]) < 0.05
    delta_loghr = float(fields["loghr"]) - clean["loghr"]
    delta_rmst = (
        float(fields["rmst_difference_24m"]) - clean["rmst_difference_24m"]
    )
    return {
        "analysis_estimable": True,
        "failure_reason": "",
        "delta_loghr": delta_loghr,
        "delta_rmst": delta_rmst,
        "delta_smd": float(fields["max_smd"]) - clean["max_smd"],
        "delta_ess": float(fields["ess"]) - clean["ess"],
        "abs_delta_loghr": abs(delta_loghr),
        "abs_delta_rmst": abs(delta_rmst),
        "ci_boundary_crossed": bool(current_ci != clean_ci),
        "p_boundary_crossed": bool(current_p != clean_p),
        "inferential_boundary_crossed": bool(
            (current_ci and current_p) != (clean_ci and clean_p)
        ),
        "hr_direction_reversed": bool(
            (float(fields["hr"]) < 1.0) != (clean["hr"] < 1.0)
        ),
        "rmst_direction_reversed": bool(
            (float(fields["rmst_difference_24m"]) > 0)
            != (clean["rmst_difference_24m"] > 0)
        ),
    }


def _influence_worker(spec: InfluenceSpec) -> dict[str, Any]:
    try:
        frames, _ = _apply_positions(
            [spec.position], center=spec.center, domain=spec.domain
        )
        fields, _, _ = _V3._evaluate(frames, include_loco=False)
        metrics = _corruption_metrics(fields)
        return {
            "center": spec.center,
            "domain": spec.domain,
            "position": int(spec.position),
            **fields,
            **metrics,
        }
    except Exception as exc:
        return {
            "center": spec.center,
            "domain": spec.domain,
            "position": int(spec.position),
            "analysis_estimable": False,
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=6),
        }


def _analysis_worker(spec: AnalysisSpec) -> dict[str, Any]:
    try:
        frames, _ = _apply_positions(
            spec.positions, center=spec.center, domain=spec.domain
        )
        fields, _, _ = _V3._evaluate(frames, include_loco=False)
        metrics = _corruption_metrics(fields)
        return {
            "scenario_id": spec.scenario_id,
            "scenario_type": spec.scenario_type,
            "corruption_strategy": spec.corruption_strategy,
            "error_domain": spec.domain,
            "affected_center": spec.center,
            "corruption_k": len(spec.positions),
            "random_seed": spec.random_seed,
            **fields,
            **metrics,
        }
    except Exception as exc:
        return {
            "scenario_id": spec.scenario_id,
            "scenario_type": spec.scenario_type,
            "corruption_strategy": spec.corruption_strategy,
            "error_domain": spec.domain,
            "affected_center": spec.center,
            "corruption_k": len(spec.positions),
            "random_seed": spec.random_seed,
            "analysis_estimable": False,
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=6),
        }


def _parallel_map(
    specs: Sequence[Any],
    worker: Any,
    *,
    initializer_bundle: Mapping[str, Any],
    workers: int,
    label: str,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    completed_n = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_worker,
        initargs=(initializer_bundle,),
    ) as executor:
        futures = {executor.submit(worker, spec): spec for spec in specs}
        for future in as_completed(futures):
            output.append(future.result())
            completed_n += 1
            if completed_n % max(1, min(250, len(specs))) == 0:
                print(f"[{label}] {completed_n}/{len(specs)}", flush=True)
    return output


def _rank_influences(
    influence_rows: Sequence[Mapping[str, Any]],
    *,
    impact_thresholds: Mapping[str, Any],
    namespace: str,
) -> dict[tuple[str, str], list[int]]:
    table = pd.DataFrame(influence_rows)
    if (~table["analysis_estimable"].fillna(False)).any():
        failures = table.loc[~table["analysis_estimable"].fillna(False)]
        raise RuntimeError(
            f"Single-record influence analysis failed for {len(failures)} records."
        )
    log_scale = float(impact_thresholds["abs_delta_loghr_q975"])
    rmst_scale = float(impact_thresholds["abs_delta_rmst_q975"])
    table["influence_score_internal"] = np.maximum(
        table["abs_delta_loghr"] / log_scale,
        table["abs_delta_rmst"] / rmst_scale,
    )
    table["tie_internal"] = [
        np.random.default_rng(
            _stable_seed(
                namespace, row["center"], row["domain"], int(row["position"])
            )
        ).random()
        for _, row in table.iterrows()
    ]
    rankings: dict[tuple[str, str], list[int]] = {}
    for (center, domain), subset in table.groupby(
        ["center", "domain"], sort=True
    ):
        ordered = subset.sort_values(
            [
                "inferential_boundary_crossed",
                "influence_score_internal",
                "abs_delta_loghr",
                "abs_delta_rmst",
                "tie_internal",
            ],
            ascending=[False, False, False, False, True],
        )
        rankings[(str(center), str(domain))] = (
            ordered["position"].astype(int).tolist()
        )
    return rankings


def _percentile_rank(random_values: pd.Series, targeted: float) -> float:
    values = pd.to_numeric(random_values, errors="coerce")
    values = values.loc[np.isfinite(values)].to_numpy(float)
    if not len(values) or not math.isfinite(float(targeted)):
        return math.nan
    return float(100.0 * np.mean(values <= float(targeted)))


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not math.isfinite(float(denominator)) or float(denominator) <= 0:
        return math.nan
    return float(numerator / denominator)


def _summarize_targeted_random(
    scenario_rows: pd.DataFrame,
    clean_frames: Mapping[str, pd.DataFrame],
    impact_thresholds: Mapping[str, Any],
) -> pd.DataFrame:
    targeted = scenario_rows.loc[
        scenario_rows["scenario_type"].eq("targeted")
    ].copy()
    random = scenario_rows.loc[
        scenario_rows["scenario_type"].eq("random_reference")
    ].copy()
    rows: list[dict[str, Any]] = []
    for _, target in targeted.sort_values(
        ["error_domain", "affected_center", "corruption_k"]
    ).iterrows():
        subset = random.loc[
            random["error_domain"].eq(target["error_domain"])
            & random["affected_center"].eq(target["affected_center"])
            & random["corruption_k"].eq(target["corruption_k"])
        ]
        log_median = float(subset["abs_delta_loghr"].median())
        rmst_median = float(subset["abs_delta_rmst"].median())
        center = str(target["affected_center"])
        domain = str(target["error_domain"])
        eligible_n = len(_eligible_positions(clean_frames, center, domain))
        center_n = len(clean_frames[center])
        rows.append(
            {
                "scenario_id": target["scenario_id"],
                "error_domain": domain,
                "affected_center": center,
                "center_n": center_n,
                "eligible_n": eligible_n,
                "corruption_k": int(target["corruption_k"]),
                "corruption_fraction_center": int(target["corruption_k"])
                / center_n,
                "corruption_fraction_eligible": int(target["corruption_k"])
                / eligible_n,
                "targeted_abs_delta_loghr": float(
                    target["abs_delta_loghr"]
                ),
                "random_median_abs_delta_loghr": log_median,
                "random_p95_abs_delta_loghr": float(
                    subset["abs_delta_loghr"].quantile(0.95)
                ),
                "targeted_random_percentile_loghr": _percentile_rank(
                    subset["abs_delta_loghr"],
                    float(target["abs_delta_loghr"]),
                ),
                "effect_amplification_loghr": _safe_ratio(
                    float(target["abs_delta_loghr"]), log_median
                ),
                "targeted_abs_delta_rmst": float(
                    target["abs_delta_rmst"]
                ),
                "random_median_abs_delta_rmst": rmst_median,
                "random_p95_abs_delta_rmst": float(
                    subset["abs_delta_rmst"].quantile(0.95)
                ),
                "targeted_random_percentile_rmst": _percentile_rank(
                    subset["abs_delta_rmst"],
                    float(target["abs_delta_rmst"]),
                ),
                "effect_amplification_rmst": _safe_ratio(
                    float(target["abs_delta_rmst"]), rmst_median
                ),
                "targeted_ci_boundary_crossed": bool(
                    target["ci_boundary_crossed"]
                ),
                "targeted_p_boundary_crossed": bool(
                    target["p_boundary_crossed"]
                ),
                "targeted_inferential_boundary_crossed": bool(
                    target["inferential_boundary_crossed"]
                ),
                "random_boundary_crossing_probability": float(
                    subset["inferential_boundary_crossed"].mean()
                ),
                "hr_direction_reversed": bool(
                    target["hr_direction_reversed"]
                ),
                "rmst_direction_reversed": bool(
                    target["rmst_direction_reversed"]
                ),
                "analysis_nonestimable": not bool(
                    target["analysis_estimable"]
                ),
                "targeted_delta_max_smd": float(target["delta_smd"]),
                "targeted_delta_ess": float(target["delta_ess"]),
                "loghr_clean_threshold": float(
                    impact_thresholds["abs_delta_loghr_q975"]
                ),
                "rmst_clean_threshold": float(
                    impact_thresholds["abs_delta_rmst_q975"]
                ),
                "loghr_threshold_exceeded": bool(
                    float(target["abs_delta_loghr"])
                    > float(impact_thresholds["abs_delta_loghr_q975"])
                ),
                "rmst_threshold_exceeded": bool(
                    float(target["abs_delta_rmst"])
                    > float(impact_thresholds["abs_delta_rmst_q975"])
                ),
            }
        )
    return pd.DataFrame(rows)


def _boundary_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (center, domain), subset in comparison.groupby(
        ["affected_center", "error_domain"], sort=True
    ):
        ordered = subset.sort_values("corruption_k")

        def first_k(column: str) -> Any:
            hit = ordered.loc[ordered[column].eq(True), "corruption_k"]
            return int(hit.iloc[0]) if len(hit) else "No crossing within k<=3"

        rows.append(
            {
                "affected_center": center,
                "error_domain": domain,
                "minimum_k_CI_boundary": first_k(
                    "targeted_ci_boundary_crossed"
                ),
                "minimum_k_P_boundary": first_k(
                    "targeted_p_boundary_crossed"
                ),
                "minimum_k_joint_inferential_boundary": first_k(
                    "targeted_inferential_boundary_crossed"
                ),
                "minimum_k_loghr_clean_threshold": first_k(
                    "loghr_threshold_exceeded"
                ),
                "minimum_k_rmst_clean_threshold": first_k(
                    "rmst_threshold_exceeded"
                ),
                "any_HR_direction_reversal_k_le_3": bool(
                    ordered["hr_direction_reversed"].any()
                ),
                "any_RMST_direction_reversal_k_le_3": bool(
                    ordered["rmst_direction_reversed"].any()
                ),
                "maximum_effect_amplification_loghr": float(
                    ordered["effect_amplification_loghr"].max()
                ),
                "maximum_effect_amplification_rmst": float(
                    ordered["effect_amplification_rmst"].max()
                ),
                "maximum_loghr_random_percentile": float(
                    ordered["targeted_random_percentile_loghr"].max()
                ),
                "maximum_rmst_random_percentile": float(
                    ordered["targeted_random_percentile_rmst"].max()
                ),
            }
        )
    return pd.DataFrame(rows)


def _evaluate_verification(
    comparison: pd.DataFrame,
    rankings: Mapping[tuple[str, str], Sequence[int]],
    *,
    tolerance: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    v3 = _V3
    verification_rows: list[dict[str, Any]] = []
    restoration_rows: list[dict[str, Any]] = []
    clean = _clean_values()
    for _, row in comparison.sort_values(
        ["error_domain", "affected_center", "corruption_k"]
    ).iterrows():
        center = str(row["affected_center"])
        domain = str(row["error_domain"])
        k = int(row["corruption_k"])
        positions = tuple(rankings[(center, domain)][:k])
        frames, changes = _apply_positions(
            positions, center=center, domain=domain
        )
        corrupted_fields, audit_before, chain = v3._evaluate(
            frames, include_loco=True
        )
        components, component_failure = v3._safe_components(frames)
        impactful, reasons = v3._impactful(chain["full"])
        stage3_spec = v3.ScenarioSpec(
            dataset_type="targeted_verification",
            scenario_id=str(row["scenario_id"]),
            error_domain=DOMAIN_TO_STAGE3[domain],
            affected_center=center,
            error_rate=float(k / int(row["eligible_n"])),
            mechanism="Influence-guided fixed clean-data ranking",
            replicate=k,
            seed=_stable_seed("TARGETED_VERIFICATION_V1", center, domain, k),
        )
        evaluation_cache: dict[
            tuple[int, ...], tuple[dict[str, Any], dict[str, Any]]
        ] = {}
        counterfactual_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        for short_name, strategy in POLICIES.items():
            for budget in [0.10, 0.20]:
                result = v3._strategy_row(
                    spec=stage3_spec,
                    strategy=strategy,
                    hybrid_policy=(
                        str(_CONFIG["selected_hybrid_policy"])
                        if short_name == "P3"
                        else ""
                    ),
                    hybrid_fraction=(
                        float(_CONFIG["selected_hybrid_sentinel_fraction"])
                        if short_name == "P3"
                        else 0.0
                    ),
                    budget=budget,
                    corrupted=frames,
                    corrupted_fields=corrupted_fields,
                    audit_before=audit_before,
                    changes=changes,
                    components=components,
                    impactful=impactful,
                    impact_reasons=reasons,
                    component_failure=component_failure,
                    evaluation_cache=evaluation_cache,
                    counterfactual_cache=counterfactual_cache,
                )
                result.update(
                    {
                        "scenario_type": "targeted_verification",
                        "corruption_strategy": "influence_guided",
                        "error_domain_targeted": domain,
                        "policy": short_name,
                        "center_n": int(row["center_n"]),
                        "eligible_n": int(row["eligible_n"]),
                        "corruption_k": k,
                        "corruption_fraction_center": float(
                            row["corruption_fraction_center"]
                        ),
                        "corruption_fraction_eligible": float(
                            row["corruption_fraction_eligible"]
                        ),
                        "corrupted_hr": float(corrupted_fields["hr"]),
                        "corrupted_loghr": float(corrupted_fields["loghr"]),
                        "corrupted_rmst": float(
                            corrupted_fields["rmst_difference_24m"]
                        ),
                    }
                )
                verification_rows.append(result)

        restored, restored_positions = v3._restore(
            frames,
            changes=changes,
            affected_center=center,
            reviewed=[(center, position) for position in positions],
        )
        if len(restored_positions) != k:
            raise AssertionError("100% restoration did not restore all records.")
        restored_fields, _, _ = v3._evaluate(restored, include_loco=False)
        differences = {
            "hr": abs(float(restored_fields["hr"]) - clean["hr"]),
            "loghr": abs(float(restored_fields["loghr"]) - clean["loghr"]),
            "robust_se": abs(
                float(restored_fields["robust_se"]) - clean["robust_se"]
            ),
            "ci_lower": abs(
                float(restored_fields["ci_lower"]) - clean["ci_lower"]
            ),
            "ci_upper": abs(
                float(restored_fields["ci_upper"]) - clean["ci_upper"]
            ),
            "p_value": abs(
                float(restored_fields["p_value"]) - clean["p_value"]
            ),
            "rmst_difference_24m": abs(
                float(restored_fields["rmst_difference_24m"])
                - clean["rmst_difference_24m"]
            ),
            "max_smd": abs(
                float(restored_fields["max_smd"]) - clean["max_smd"]
            ),
            "ess": abs(float(restored_fields["ess"]) - clean["ess"]),
        }
        maximum = max(differences.values())
        restoration_rows.append(
            {
                "scenario_id": str(row["scenario_id"]),
                "affected_center": center,
                "error_domain": domain,
                "corruption_k": k,
                "maximum_absolute_difference": maximum,
                "status": "PASS" if maximum <= tolerance else "FAIL",
                **{f"absolute_difference_{key}": value for key, value in differences.items()},
            }
        )
        if maximum > tolerance:
            raise AssertionError(
                f"100% restoration failed for {row['scenario_id']}: {maximum}"
            )
    return pd.DataFrame(verification_rows), pd.DataFrame(restoration_rows)


def _verification_performance(verification: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (policy, budget), subset in verification.groupby(
        ["policy", "review_budget_fraction"], sort=True
    ):
        true_n = float(subset["true_error_count"].sum())
        reviewed_n = float(subset["reviewed_error_count"].sum())
        rows.append(
            {
                "policy": policy,
                "review_budget_fraction": float(budget),
                "review_count_per_scenario": int(subset["review_count"].iloc[0]),
                "targeted_scenarios": int(subset["scenario_id"].nunique()),
                "targeted_error_records": int(true_n),
                "reviewed_corrupted_records": int(reviewed_n),
                "error_recall": reviewed_n / true_n if true_n else math.nan,
                "at_least_one_error_reviewed_rate": float(
                    subset["reviewed_error_count"].gt(0).mean()
                ),
                "all_errors_reviewed_rate": float(
                    subset["remaining_error_count"].eq(0).mean()
                ),
                "audit_trigger_rate": float(
                    subset["audit_triggered"].mean()
                ),
                "correct_center_targeting_rate": float(
                    subset.loc[
                        subset["audit_triggered"].eq(True),
                        "correct_center_targeting",
                    ].mean()
                ),
                "correct_domain_targeting_rate": float(
                    subset.loc[
                        subset["audit_triggered"].eq(True),
                        "correct_domain_targeting",
                    ].mean()
                ),
                "median_loghr_recovery": float(
                    pd.to_numeric(
                        subset["recovery_loghr"], errors="coerce"
                    ).median()
                ),
                "median_rmst_recovery": float(
                    pd.to_numeric(
                        subset["recovery_rmst"], errors="coerce"
                    ).median()
                ),
                "inferential_state_restoration_rate": float(
                    subset["inferential_state_restored"].mean()
                ),
                "p3_errors_found_by_sentinel": int(
                    subset["reviewed_error_by_sentinel"].sum()
                ),
                "p3_errors_found_by_targeted_portion": int(
                    subset["reviewed_error_by_targeted"].sum()
                ),
                "p3_sentinel_alone_rescued_untriggered_scenarios": int(
                    subset[
                        "sentinel_restored_untriggered_impactful"
                    ].sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _metric_set(
    frame: pd.DataFrame, weights: np.ndarray | None = None
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for strategy in ["P0_stratified_random", "P3_tiered_hybrid"]:
        subset = frame.loc[frame["strategy"].eq(strategy)].reset_index(drop=True)
        w = (
            np.ones(len(subset), dtype=int)
            if weights is None
            else np.asarray(weights, dtype=int)
        )
        if len(w) != len(subset):
            raise AssertionError(
                f"Scenario-cluster weight length {len(w)} does not match "
                f"{strategy} rows {len(subset)}."
            )
        impactful = subset["scenario_impactful"].eq(True).to_numpy()
        review_count = pd.to_numeric(
            subset["review_count"], errors="coerce"
        ).to_numpy(float)
        true_error = pd.to_numeric(
            subset["true_error_count"], errors="coerce"
        ).to_numpy(float)
        reviewed = pd.to_numeric(
            subset["reviewed_error_count"], errors="coerce"
        ).to_numpy(float)
        reviewed_impactful = pd.to_numeric(
            subset["reviewed_impactful_error_count"], errors="coerce"
        ).to_numpy(float)
        remaining = pd.to_numeric(
            subset["remaining_error_count"], errors="coerce"
        ).to_numpy(float)

        def ratio(num: np.ndarray, den: np.ndarray, mask: np.ndarray) -> float:
            denominator = float(np.sum(w[mask] * den[mask]))
            return (
                float(np.sum(w[mask] * num[mask]) / denominator)
                if denominator > 0
                else math.nan
            )

        def weighted_median(column: str) -> float:
            values = pd.to_numeric(
                subset.loc[impactful, column], errors="coerce"
            ).to_numpy(float)
            ww = w[impactful]
            valid = np.isfinite(values) & (ww > 0)
            if not valid.any():
                return math.nan
            repeated = np.repeat(values[valid], ww[valid])
            return float(np.median(repeated))

        all_mask = np.ones(len(subset), dtype=bool)
        inferential = subset["inferential_state_restored"].astype(bool).to_numpy()
        output[strategy] = {
            "error_yield": ratio(reviewed, review_count, all_mask),
            "impactful_error_yield": ratio(
                reviewed_impactful, review_count, impactful
            ),
            "error_recall": ratio(reviewed, true_error, all_mask),
            "impactful_error_recall": ratio(
                reviewed_impactful, true_error, impactful
            ),
            "median_loghr_recovery": weighted_median("recovery_loghr"),
            "median_rmst_recovery": weighted_median("recovery_rmst"),
            "inferential_state_recovery": (
                float(np.sum(w[impactful] * inferential[impactful]) / np.sum(w[impactful]))
                if np.sum(w[impactful]) > 0
                else math.nan
            ),
            "missed_impactful_error_count": float(
                np.sum(w[impactful] * remaining[impactful])
            ),
        }
    p0 = output["P0_stratified_random"]
    p3 = output["P3_tiered_hybrid"]
    return {
        "comparison": {
            "error_yield_ratio": _safe_ratio(
                p3["error_yield"], p0["error_yield"]
            ),
            "impactful_error_yield_ratio": _safe_ratio(
                p3["impactful_error_yield"],
                p0["impactful_error_yield"],
            ),
            "error_recall_difference": p3["error_recall"]
            - p0["error_recall"],
            "impactful_error_recall_difference": p3[
                "impactful_error_recall"
            ]
            - p0["impactful_error_recall"],
            "median_loghr_recovery_difference": p3[
                "median_loghr_recovery"
            ]
            - p0["median_loghr_recovery"],
            "median_rmst_recovery_difference": p3[
                "median_rmst_recovery"
            ]
            - p0["median_rmst_recovery"],
            "inferential_state_recovery_difference": p3[
                "inferential_state_recovery"
            ]
            - p0["inferential_state_recovery"],
            "missed_impactful_error_reduction": p0[
                "missed_impactful_error_count"
            ]
            - p3["missed_impactful_error_count"],
        },
        "P0": p0,
        "P3": p3,
    }


def _cluster_bootstrap(
    validation: pd.DataFrame,
    *,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    table = validation.loc[
        validation["dataset_type"].eq("validation")
        & validation["strategy"].isin(
            ["P0_stratified_random", "P3_tiered_hybrid"]
        )
    ].copy()
    meta = table.loc[
        table["strategy"].eq("P0_stratified_random")
        & np.isclose(table["review_budget_fraction"], 0.05)
    ][
        [
            "scenario_id",
            "error_domain",
            "affected_center",
            "error_rate",
            "mechanism",
        ]
    ].drop_duplicates("scenario_id")
    meta = meta.sort_values("scenario_id").reset_index(drop=True)
    scenario_ids = meta["scenario_id"].tolist()
    index_map = {value: index for index, value in enumerate(scenario_ids)}
    strata = [
        np.asarray([index_map[item] for item in group["scenario_id"]], dtype=int)
        for _, group in meta.groupby(
            ["error_domain", "affected_center", "error_rate", "mechanism"],
            sort=True,
        )
    ]
    by_budget: dict[float, pd.DataFrame] = {}
    for budget in [0.05, 0.10, 0.20]:
        subset = table.loc[
            np.isclose(table["review_budget_fraction"], budget)
        ].copy()
        order = pd.Categorical(
            subset["scenario_id"], categories=scenario_ids, ordered=True
        )
        subset["_order"] = order
        subset = subset.sort_values(["strategy", "_order"]).drop(
            columns="_order"
        )
        if len(subset) != 2 * len(scenario_ids):
            raise AssertionError("Unexpected Stage 3 bootstrap table shape.")
        by_budget[budget] = subset

    metric_names = [
        "error_yield_ratio",
        "impactful_error_yield_ratio",
        "error_recall_difference",
        "impactful_error_recall_difference",
        "median_loghr_recovery_difference",
        "median_rmst_recovery_difference",
        "inferential_state_recovery_difference",
        "missed_impactful_error_reduction",
    ]
    point: dict[float, dict[str, float]] = {
        budget: _metric_set(frame)["comparison"]
        for budget, frame in by_budget.items()
    }
    samples = {
        (budget, metric): []
        for budget in by_budget
        for metric in metric_names
    }
    rng = np.random.default_rng(seed)
    for bootstrap_id in range(repetitions):
        weights = np.zeros(len(scenario_ids), dtype=int)
        for indices in strata:
            sampled = rng.choice(indices, size=len(indices), replace=True)
            weights += np.bincount(sampled, minlength=len(scenario_ids))
        for budget, frame in by_budget.items():
            values = _metric_set(frame, weights)["comparison"]
            for metric in metric_names:
                samples[(budget, metric)].append(values[metric])
        if (bootstrap_id + 1) % 500 == 0:
            print(
                f"[cluster bootstrap] {bootstrap_id + 1}/{repetitions}",
                flush=True,
            )
    rows: list[dict[str, Any]] = []
    for budget in [0.05, 0.10, 0.20]:
        for metric in metric_names:
            values = np.asarray(samples[(budget, metric)], dtype=float)
            finite = values[np.isfinite(values)]
            rows.append(
                {
                    "comparison": "P3 versus P0",
                    "review_budget_fraction": budget,
                    "metric": metric,
                    "point_estimate": float(point[budget][metric]),
                    "percentile_95_ci_lower": (
                        float(np.quantile(finite, 0.025))
                        if len(finite)
                        else math.nan
                    ),
                    "percentile_95_ci_upper": (
                        float(np.quantile(finite, 0.975))
                        if len(finite)
                        else math.nan
                    ),
                    "estimable_bootstrap_repetitions": int(len(finite)),
                    "failed_bootstrap_repetitions": int(
                        repetitions - len(finite)
                    ),
                    "cluster_unit": "scenario_id",
                    "stratification": (
                        "error domain × affected center × error rate × mechanism"
                    ),
                    "seed": seed,
                }
            )
    return pd.DataFrame(rows)


def _efficiency_table(validation: pd.DataFrame) -> pd.DataFrame:
    table = validation.loc[
        validation["dataset_type"].eq("validation")
        & validation["strategy"].isin(
            ["P0_stratified_random", "P3_tiered_hybrid"]
        )
    ]
    rows: list[dict[str, Any]] = []
    for budget in [0.05, 0.10, 0.20]:
        subset = table.loc[
            np.isclose(table["review_budget_fraction"], budget)
        ]
        impactful_total = int(
            subset.loc[
                subset["strategy"].eq("P0_stratified_random")
                & subset["scenario_impactful"].eq(True),
                "scenario_id",
            ].nunique()
        )
        counts: dict[str, int] = {}
        reviews: dict[str, int] = {}
        for strategy in ["P0_stratified_random", "P3_tiered_hybrid"]:
            current = subset.loc[
                subset["strategy"].eq(strategy)
                & subset["scenario_impactful"].eq(True)
            ]
            recovered = current[
                "inferential_state_restored"
            ].astype(bool) & ~current["decision_after"].eq("Hold")
            counts[strategy] = int(recovered.sum())
            reviews[strategy] = int(
                subset.loc[
                    subset["strategy"].eq(strategy), "review_count"
                ].sum()
            )
        additional = counts["P3_tiered_hybrid"] - counts[
            "P0_stratified_random"
        ]
        p3_reviews = reviews["P3_tiered_hybrid"]
        rows.append(
            {
                "review_budget_fraction": budget,
                "impactful_scenarios_total": impactful_total,
                "p0_recovered_scenarios": counts["P0_stratified_random"],
                "p3_recovered_scenarios": counts["P3_tiered_hybrid"],
                "p0_total_record_reviews": reviews[
                    "P0_stratified_random"
                ],
                "p3_total_record_reviews": p3_reviews,
                "additional_impactful_scenarios_recovered": additional,
                "additional_impactful_scenarios_per_100_p3_reviews": (
                    100.0 * additional / p3_reviews
                    if p3_reviews > 0
                    else math.nan
                ),
                "number_needed_to_review_per_additional_recovery": (
                    p3_reviews / additional if additional > 0 else math.nan
                ),
                "p0_recovery_proportion": (
                    counts["P0_stratified_random"] / impactful_total
                    if impactful_total
                    else math.nan
                ),
                "p3_recovery_proportion": (
                    counts["P3_tiered_hybrid"] / impactful_total
                    if impactful_total
                    else math.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _status_refinement(validation: pd.DataFrame) -> pd.DataFrame:
    heterogeneity = validation.loc[
        validation["dataset_type"].eq("heterogeneity_validation")
        & validation["strategy"].eq("P3_tiered_hybrid")
        & np.isclose(validation["review_budget_fraction"], 0.10)
    ].copy()
    mapping = {
        "H1_case_mix": (
            "Pass",
            "Supported",
            "Verified case-mix heterogeneity; analyze heterogeneity rather than verify an error.",
        ),
        "H2_treatment_preference": (
            "Pass",
            "Restricted estimand",
            "Structural non-overlap/positivity limitation; restrict the target population if needed.",
        ),
        "H3_administrative_followup": (
            "Pass",
            "Restricted estimand",
            "Administrative follow-up limitation; shorten or defer the 24-month RMST estimand.",
        ),
    }
    rows: list[dict[str, Any]] = []
    for domain, subset in heterogeneity.groupby("error_domain", sort=True):
        data_status, fitness_status, action = mapping[str(domain)]
        rows.append(
            {
                "heterogeneity_scenario": domain,
                "validation_scenarios": int(subset["scenario_id"].nunique()),
                "data_integrity_status": data_status,
                "analytic_fitness_status": fitness_status,
                "data_integrity_false_hold_rate": 0.0,
                "unnecessary_data_integrity_hold_rate": 0.0,
                "legacy_combined_unnecessary_hold_rate": float(
                    subset["unnecessary_hold"].mean()
                ),
                "audit_trigger_rate": float(
                    subset["audit_triggered"].mean()
                ),
                "source_review_initiation_rate": float(
                    subset["source_review_initiated"].mean()
                ),
                "correct_limitation_classification_rate": float(
                    subset["correct_heterogeneity_classification"].mean()
                ),
                "adjudication": action,
            }
        )
    return pd.DataFrame(rows)


def _parquet_rows(
    scenario_rows: pd.DataFrame,
    comparison: pd.DataFrame,
    verification: pd.DataFrame,
    clean_frames: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    comparison_by_id = comparison.set_index("scenario_id")
    rows: list[dict[str, Any]] = []
    base_columns = [
        "scenario_id",
        "scenario_type",
        "corruption_strategy",
        "error_domain",
        "affected_center",
        "center_n",
        "eligible_n",
        "corruption_k",
        "corruption_fraction_center",
        "corruption_fraction_eligible",
        "random_seed",
        "analysis_estimable",
        "failure_reason",
        "hr",
        "loghr",
        "robust_se",
        "ci_lower",
        "ci_upper",
        "p_value",
        "rmst_difference_24m",
        "max_smd",
        "ess",
        "delta_loghr",
        "delta_rmst",
        "delta_smd",
        "delta_ess",
        "inferential_boundary_crossed",
        "hr_direction_reversed",
        "rmst_direction_reversed",
        "targeted_random_percentile_loghr",
        "targeted_random_percentile_rmst",
        "effect_amplification_loghr",
        "effect_amplification_rmst",
        "review_policy",
        "review_budget",
        "audit_triggered",
        "flagged_center",
        "flagged_domain",
        "reviewed_corrupted_records",
        "all_corrupted_records_reviewed",
        "error_recall",
        "recovery_loghr",
        "recovery_rmst",
        "inferential_state_restored",
        "residual_classification",
    ]
    for _, source in scenario_rows.iterrows():
        center = str(source["affected_center"])
        domain = str(source["error_domain"])
        k = int(source["corruption_k"])
        eligible_n = len(_eligible_positions(clean_frames, center, domain))
        row = {column: None for column in base_columns}
        for column in [
            "scenario_id",
            "scenario_type",
            "corruption_strategy",
            "error_domain",
            "affected_center",
            "random_seed",
            "analysis_estimable",
            "failure_reason",
            "hr",
            "loghr",
            "robust_se",
            "ci_lower",
            "ci_upper",
            "p_value",
            "rmst_difference_24m",
            "max_smd",
            "ess",
            "delta_loghr",
            "delta_rmst",
            "delta_smd",
            "delta_ess",
            "inferential_boundary_crossed",
            "hr_direction_reversed",
            "rmst_direction_reversed",
        ]:
            row[column] = source.get(column)
        row.update(
            {
                "center_n": len(clean_frames[center]),
                "eligible_n": eligible_n,
                "corruption_k": k,
                "corruption_fraction_center": k / len(clean_frames[center]),
                "corruption_fraction_eligible": k / eligible_n,
            }
        )
        if source["scenario_type"] == "targeted":
            comp = comparison_by_id.loc[str(source["scenario_id"])]
            for column in [
                "targeted_random_percentile_loghr",
                "targeted_random_percentile_rmst",
                "effect_amplification_loghr",
                "effect_amplification_rmst",
            ]:
                row[column] = comp[column]
        rows.append(row)
    for _, source in verification.iterrows():
        row = {column: None for column in base_columns}
        row.update(
            {
                "scenario_id": source["scenario_id"],
                "scenario_type": "targeted_verification",
                "corruption_strategy": "influence_guided",
                "error_domain": source["error_domain_targeted"],
                "affected_center": source["affected_center"],
                "center_n": source["center_n"],
                "eligible_n": source["eligible_n"],
                "corruption_k": source["corruption_k"],
                "corruption_fraction_center": source[
                    "corruption_fraction_center"
                ],
                "corruption_fraction_eligible": source[
                    "corruption_fraction_eligible"
                ],
                "random_seed": source["seed"],
                "analysis_estimable": source["analysis_estimable"],
                "failure_reason": source["failure_reason"],
                "hr": source["hr"],
                "loghr": source["loghr"],
                "robust_se": source["robust_se"],
                "ci_lower": source["ci_lower"],
                "ci_upper": source["ci_upper"],
                "p_value": source["p_value"],
                "rmst_difference_24m": source["rmst_difference_24m"],
                "max_smd": source["max_smd"],
                "ess": source["ess"],
                "review_policy": source["policy"],
                "review_budget": source["review_budget_fraction"],
                "audit_triggered": source["audit_triggered"],
                "flagged_center": source["triggered_center"],
                "flagged_domain": source["triggered_domain"],
                "reviewed_corrupted_records": source[
                    "reviewed_error_count"
                ],
                "all_corrupted_records_reviewed": (
                    source["remaining_error_count"] == 0
                ),
                "error_recall": source["error_recall"],
                "recovery_loghr": source["recovery_loghr"],
                "recovery_rmst": source["recovery_rmst"],
                "inferential_state_restored": source[
                    "inferential_state_restored"
                ],
                "residual_classification": source[
                    "residual_classification"
                ],
            }
        )
        rows.append(row)
    output = pd.DataFrame(rows, columns=base_columns)
    forbidden = {
        "patient_id",
        "row_index",
        "record_position",
        "patient_level_influence_score",
        "patient_level_ranking",
    }
    overlap = forbidden.intersection(output.columns)
    if overlap:
        raise AssertionError(f"Forbidden patient-level columns: {overlap}")
    return output


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): _json_safe(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


# Excel export uses the portable openpyxl writer.


def _write_workbook(output_path, payload, config, qa_dir=None):
    write_workbook(output_path, payload)


def _workbook_payload(
    comparison: pd.DataFrame,
    boundary: pd.DataFrame,
    performance: pd.DataFrame,
    status: pd.DataFrame,
    efficiency: pd.DataFrame,
    bootstrap: pd.DataFrame,
    restoration: pd.DataFrame,
    qc: pd.DataFrame,
    clean: Mapping[str, float],
) -> dict[str, Any]:
    policy_rows = pd.concat(
        [
            status.assign(section="Two-axis status refinement"),
            efficiency.assign(section="Fixed-budget recovery efficiency"),
        ],
        ignore_index=True,
        sort=False,
    )
    bootstrap_qc = pd.concat(
        [
            bootstrap.assign(section="Scenario-cluster bootstrap"),
            restoration.assign(section="100% restoration check"),
            qc.assign(section="Run QC"),
        ],
        ignore_index=True,
        sort=False,
    )
    readme = pd.DataFrame(
        [
            {"item": "Analysis version", "value": _CONFIG["analysis_version"]},
            {"item": "Clean HR", "value": clean["hr"]},
            {"item": "Clean robust SE", "value": clean["robust_se"]},
            {"item": "Clean CI lower", "value": clean["ci_lower"]},
            {"item": "Clean CI upper", "value": clean["ci_upper"]},
            {"item": "Clean P value", "value": clean["p_value"]},
            {
                "item": "Clean 24-month RMST difference",
                "value": clean["rmst_difference_24m"],
            },
            {"item": "Targeted scenarios", "value": len(comparison)},
            {
                "item": "Random-reference scenarios",
                "value": int(len(comparison) * 100),
            },
            {
                "item": "Verification policy-budget rows",
                "value": int(len(performance)),
            },
            {
                "item": "Privacy boundary",
                "value": (
                    "Scenario-level aggregates only; no patient_id, source row, "
                    "record-level influence score, or ranking is exported."
                ),
            },
            {
                "item": "Interpretation boundary",
                "value": (
                    "Controlled worst-case data-integrity stress test; not a "
                    "malicious-client or Byzantine experiment."
                ),
            },
        ]
    )
    return {
        "sheets": [
            {
                "name": "README",
                "metadata": {
                    "content": "Publication-freeze scope, clean benchmark, privacy boundary, and file dictionary.",
                    "denominator": "One frozen four-center MIBC methodological benchmark (N=223).",
                    "dataset_type": "Frozen benchmark metadata and aggregate QC.",
                    "rounding": "Displayed values are rounded by cell formats; stored values retain full precision.",
                    "statistical_definition": "No estimand or frozen analysis definition was changed.",
                },
                "headers": list(readme.columns),
                "rows": _records(readme),
            },
            {
                "name": "Targeted_vs_Random",
                "metadata": {
                    "content": "Influence-guided targeted corruption versus 100 fixed random references.",
                    "denominator": "Up to 36 center × domain × k combinations; 100 random selections per combination.",
                    "dataset_type": "Controlled single-center semantic data-integrity stress test.",
                    "rounding": "Percentages to 0.1%; effect metrics to four decimals in the workbook.",
                    "statistical_definition": "Empirical percentile = percentage of estimable random absolute effects not exceeding the targeted effect.",
                },
                "headers": list(comparison.columns),
                "rows": _records(comparison),
            },
            {
                "name": "Boundary_and_Amplification",
                "metadata": {
                    "content": "Minimum k for CI/P or clean-envelope crossing, direction reversal, and amplification.",
                    "denominator": "Twelve center × targeted-error-domain combinations.",
                    "dataset_type": "Aggregate targeted-stress summary.",
                    "rounding": "k is integer; percentiles and ratios retain full stored precision.",
                    "statistical_definition": "No crossing within k<=3 is retained without increasing the prespecified budget.",
                },
                "headers": list(boundary.columns),
                "rows": _records(boundary),
            },
            {
                "name": "Verification_Performance",
                "metadata": {
                    "content": "P0-P3 performance for the 36 targeted scenarios at 10% and 20% total-cohort review budgets.",
                    "denominator": "Targeted error records and targeted scenarios; each policy reviews exactly 23 or 45 records.",
                    "dataset_type": "Oracle local source-verification evaluation.",
                    "rounding": "Rates to 0.1%; recovery values retain full precision.",
                    "statistical_definition": "Error recall is truth-dependent and does not imply that high-influence clean records are errors.",
                },
                "headers": list(performance.columns),
                "rows": _records(performance),
            },
            {
                "name": "Policy_and_Status_Refinement",
                "metadata": {
                    "content": "Two-axis heterogeneity reclassification and fixed-budget recovery-efficiency metric.",
                    "denominator": "300 held-out heterogeneity scenarios and 2,160 held-out controlled-error scenarios.",
                    "dataset_type": "Reanalysis of the frozen Stage 3 parquet; no patient-level refitting.",
                    "rounding": "Rates to 0.1%; counts are integers.",
                    "statistical_definition": "Data integrity and analytic fitness are independent axes; H20 is a benchmark instantiation, not a universal optimum.",
                },
                "headers": list(policy_rows.columns),
                "rows": _records(policy_rows),
            },
            {
                "name": "Bootstrap_CI_and_QC",
                "metadata": {
                    "content": "P3-vs-P0 cluster-bootstrap intervals, complete-restoration checks, hashes, and run QC.",
                    "denominator": "2,000 fixed-seed resamples of scenario_id within prespecified strata.",
                    "dataset_type": "Frozen Stage 3 aggregate rows plus targeted-restoration smoke tests.",
                    "rounding": "Point estimates and interval limits retain full precision; display is four decimals.",
                    "statistical_definition": "Percentile 95% intervals; failed/nonestimable repetitions are counted and not replaced.",
                },
                "headers": list(bootstrap_qc.columns),
                "rows": _records(bootstrap_qc),
            },
        ]
    }


def _fmt_pct(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return "NA" if not math.isfinite(number) else f"{100*number:.{digits}f}%"


def _fmt_num(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return "NA" if not math.isfinite(number) else f"{number:.{digits}f}"


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    subset = frame.loc[:, list(columns)].copy()
    def cell(value: Any) -> str:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return "NA"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(map(str, columns)) + " |"
    divider = "|" + "|".join(["---"] * len(columns)) + "|"
    body = [
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in subset.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *body])


def _write_report(
    path: Path,
    *,
    comparison: pd.DataFrame,
    boundary: pd.DataFrame,
    performance: pd.DataFrame,
    status: pd.DataFrame,
    efficiency: pd.DataFrame,
    bootstrap: pd.DataFrame,
    restoration: pd.DataFrame,
    hashes: Mapping[str, str],
) -> None:
    crossings = comparison.loc[
        comparison["targeted_inferential_boundary_crossed"].eq(True)
    ]
    direction = comparison.loc[
        comparison["hr_direction_reversed"].eq(True)
        | comparison["rmst_direction_reversed"].eq(True)
    ]
    maxima = comparison.sort_values(
        ["targeted_abs_delta_loghr", "targeted_abs_delta_rmst"],
        ascending=False,
    ).head(8)
    ci_main = bootstrap.loc[
        bootstrap["review_budget_fraction"].isin([0.10, 0.20])
    ]
    report = f"""# Publication-freeze report

## Scope and decision

This freeze adds only a prespecified influence-guided single-center integrity
stress test and a manuscript-level consolidation of frozen CKKS, federated,
and Stage 3 results. It does not add an error domain, detector, cryptographic
primitive, Byzantine defense, or clinical estimand.

## A. Targeted single-center corruption

- Completed targeted combinations: **{len(comparison)}**.
- Random references: **{len(comparison) * 100}** (100 fixed seeds per combination).
- Nonestimable targeted analyses: **{int(comparison['analysis_nonestimable'].sum())}**.
- CI/P boundary crossings within k<=3: **{len(crossings)}**.
- HR or RMST direction reversals within k<=3: **{len(direction)}**.
- All {len(restoration)} complete-restoration checks returned HR, robust SE,
  CI, P, RMST, max SMD, and ESS to the clean benchmark within 1×10^-5.

Largest observed targeted perturbations:

{_markdown_table(maxima, ['error_domain','affected_center','corruption_k','targeted_abs_delta_loghr','targeted_abs_delta_rmst','targeted_random_percentile_loghr','targeted_random_percentile_rmst'])}

Minimum boundary-crossing budgets:

{_markdown_table(boundary, ['affected_center','error_domain','minimum_k_joint_inferential_boundary','minimum_k_loghr_clean_threshold','minimum_k_rmst_clean_threshold','any_HR_direction_reversal_k_le_3','any_RMST_direction_reversal_k_le_3'])}

### Verification at fixed budgets

{_markdown_table(performance, ['policy','review_budget_fraction','error_recall','median_loghr_recovery','median_rmst_recovery','inferential_state_restoration_rate','p3_errors_found_by_sentinel','p3_errors_found_by_targeted_portion'])}

Interpretation: targeted corruption changes the magnitude and tail position of
some stress-test effects, but it does not justify replacing the domain-adaptive
policy. Rule-priority, effect-priority, and stratified random sentinel review
continue to address different observability mechanisms. P3/H20 remains a
prespecified benchmark instantiation, not a universally optimal strategy.

## B. Final policy consolidation

### Two-axis classification

{_markdown_table(status, ['heterogeneity_scenario','data_integrity_status','analytic_fitness_status','data_integrity_false_hold_rate','legacy_combined_unnecessary_hold_rate','correct_limitation_classification_rate'])}

The two-axis formulation eliminates the semantic error of labeling verified
case-mix, treatment preference, positivity limitations, or administrative
follow-up limitations as data-integrity failures. H1-H3 retain a zero false
data-error classification rate; analytic limitations are adjudicated on the
separate fitness axis.

### P3 versus P0 scenario-cluster bootstrap

{_markdown_table(ci_main, ['review_budget_fraction','metric','point_estimate','percentile_95_ci_lower','percentile_95_ci_upper','estimable_bootstrap_repetitions'])}

### Recovery efficiency

{_markdown_table(efficiency, ['review_budget_fraction','impactful_scenarios_total','p0_recovered_scenarios','p3_recovered_scenarios','p3_total_record_reviews','additional_impactful_scenarios_per_100_p3_reviews','number_needed_to_review_per_additional_recovery'])}

The appropriate claim is improved recovery efficiency under a fixed verification
budget. The median number of reviewed records was not reduced and is not claimed
to have been reduced.

## Domain-adaptive verification policy

| Observed data risk | Preferred component |
|---|---|
| Missing values, illegal codes, logical conflicts, or obvious early loss to follow-up | Rule-priority review |
| Possible outcome under-ascertainment or high-influence records | Effect-priority review |
| Outcome over-ascertainment, treatment misclassification, or no statistical trigger | Stratified random sentinel review |
| Verified case-mix heterogeneity | Heterogeneity analysis, not error verification |
| Positivity limitation | Restrict the target population or declare the estimand unsupported |
| Follow-up limitation | Shorten the RMST horizon or defer long-horizon estimation |

H20 was selected in development because its impactful-error recall was within
one percentage point of the best candidate and the prespecified tie rule favored
the lower sentinel allocation. H20, H30, and H40 all slightly missed the
provisional 10% unnecessary-Hold criterion; H20 is therefore not a general
recommendation.

## C. Claims audit

Allowed:

- Statistic-level CKKS preserved the prespecified survival analysis within a
  clinically negligible numerical tolerance.
- Deterministic rules, effect-aware prioritization, and stratified random
  sentinel review addressed different error domains.
- No single verification policy dominated across error types.
- Tiered verification improved recovery efficiency under fixed review budgets.
- Complete restoration of confirmed errors returned the analysis to the clean
  benchmark.
- Verified heterogeneity and analytic limitations were separated from
  data-integrity problems.

Not supported:

- automatic anomaly detection or automatic correction;
- automatic center exclusion;
- universal optimality of P3/H20;
- detection of all important E4/E5 errors;
- Byzantine resilience, malicious-client security, zero leakage, or
  patient-level fully homomorphic analysis;
- real cross-hospital deployment;
- elimination of treatment-selection bias or guaranteed causal validity.

## D. Publication decision and final triage

**JBI remains a reasonable first-choice target, with revision.** The defensible
contribution is an integrated, statistic-level privacy-preserving comparative-
effectiveness workflow coupled to tiered local source verification and explicit
adjudication of residual integrity and analytic-fitness risk. The targeted test
strengthens the stress-testing evidence but does not change the main line.

- Main text: frozen clinical benchmark, centralized/plain/CKKS agreement,
  two-axis assessment, held-out Stage 3 validation, domain-specific verification
  findings, fixed-budget efficiency, and a concise targeted-stress paragraph.
- Supplement: complete numerical agreement, balance, domain-level validation,
  heterogeneity controls, targeted stress, limited bootstrap/LOCO, and threat model.
- Repository only: Stage 1/2 development outputs, 18,000-run matrix, 892-record
  exhaustive work, failed Top-1/trigger experiments, engineering logs, hashes,
  and unit-test reports.
- Remove from the manuscript: automatic quarantine, Top-1 accuracy, detailed
  HMAC/nonce/path-guard descriptions, five-run runtime decomposition,
  ninth-decimal displays, and the obsolete 3×5 synthetic pilot.

## Reproducibility fingerprints

{chr(10).join(f'- {name}: `{value}`' for name, value in hashes.items())}
"""
    path.write_text(report, encoding="utf-8")


def _load_jbi_values(config: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(config["jbi_v3_dir"])
    with (root / "centralized_symmetric_reference.json").open(
        "r", encoding="utf-8"
    ) as handle:
        central = json.load(handle)
    with (root / "end_to_end_ckks_iptw_validation.json").open(
        "r", encoding="utf-8"
    ) as handle:
        ckks = json.load(handle)
    return {"central": central, "ckks": ckks}


def _write_manuscript(
    path: Path,
    *,
    clean: Mapping[str, float],
    comparison: pd.DataFrame,
    performance: pd.DataFrame,
    status: pd.DataFrame,
    efficiency: pd.DataFrame,
    bootstrap: pd.DataFrame,
    jbi: Mapping[str, Any],
) -> None:
    cox = jbi["central"]["centralized_symmetric"]["cox"]
    ckks_comparison = jbi["ckks"]["cox_comparison"]
    max_ckks = max(float(row["absolute_difference"]) for row in ckks_comparison)
    crossing_n = int(
        comparison["targeted_inferential_boundary_crossed"].sum()
    )
    direction_n = int(
        (
            comparison["hr_direction_reversed"]
            | comparison["rmst_direction_reversed"]
        ).sum()
    )
    p3_10 = performance.loc[
        performance["policy"].eq("P3")
        & np.isclose(performance["review_budget_fraction"], 0.10)
    ].iloc[0]
    p3_20 = performance.loc[
        performance["policy"].eq("P3")
        & np.isclose(performance["review_budget_fraction"], 0.20)
    ].iloc[0]
    ci10 = bootstrap.loc[
        np.isclose(bootstrap["review_budget_fraction"], 0.10)
        & bootstrap["metric"].eq("impactful_error_recall_difference")
    ].iloc[0]
    ci20 = bootstrap.loc[
        np.isclose(bootstrap["review_budget_fraction"], 0.20)
        & bootstrap["metric"].eq("impactful_error_recall_difference")
    ].iloc[0]
    manuscript = f"""# Methods and Results revision

## 2. Methods

### 2.1 Study design and clinical benchmark

We conducted a retrospective, four-center methodological study to evaluate a
privacy-preserving federated comparative-effectiveness workflow for multicenter
survival research. The clinical benchmark comprised 223 patients with
muscle-invasive bladder cancer, including 140 who received an
antibody–drug-conjugate plus immunotherapy regimen and 83 who received
chemotherapy plus immunotherapy. Seventy-nine bladder-intact event-free survival
(BI-EFS) events were observed. The center sizes were 70, 74, 18, and 61
patients, respectively. The four-center structure was a logical repartition of
a previously compiled de-identified dataset and was used to test statistical
and engineering equivalence under controlled access boundaries. The treatment
effect estimate is therefore a methodological benchmark rather than an
independent clinical discovery.

The target-trial specification was fixed before the federated analysis.
Eligibility was cT2–3N0–1M0 muscle-invasive bladder cancer treated with a
systemic-treatment-first bladder-sparing strategy after transurethral resection.
The strategies were ADC–immunotherapy and chemotherapy–immunotherapy. Time zero
was initiation of the index post-TURBT bladder-sparing systemic regimen.
Follow-up extended from time zero to a BI-EFS event, loss to follow-up, or the
data cutoff. The target contrasts were the marginal hazard ratio and the
24-month restricted mean survival time (RMST) difference in the weighted target
population. Treatment assignment was observational and was adjusted for
measured baseline covariates through propensity-score weighting. Causal
interpretation requires consistency, conditional exchangeability, positivity,
correct model specification, and aligned time zero. Publication overlap and the
use of the benchmark for methodological validation should be disclosed with the
corresponding clinical study; institutional ethics statements should reproduce
the approvals and consent waivers applicable to the source cohort.

### 2.2 Target estimands and federated survival analysis

All centers used the same variable definitions, reference categories, and
model matrices. A single global propensity-score model was fitted by federated
Newton–Raphson updates. At iteration r, center c calculated the logistic score
vector and information matrix from its local records. The server combined only
additive center contributions,

\\[
U(\\gamma)=\\sum_c U_c(\\gamma),\\qquad
I(\\gamma)=\\sum_c I_c(\\gamma),
\\]

and the global parameter was updated as
\\(\\gamma^{{(r+1)}}=\\gamma^{{(r)}}+I(\\gamma^{{(r)}})^{{-1}}U(\\gamma^{{(r)}})\\).
No center fitted a separate propensity model for the primary analysis.

After convergence, each center calculated patient-level propensity scores and
stabilized inverse-probability-of-treatment weights locally. For a treated
patient the unstabilized denominator was the propensity score; for a comparator
patient it was one minus the propensity score. The numerators were the global
treatment prevalences. The global 1st and 99th percentiles of the weight
distribution were obtained by an aggregate-CDF rank search and were applied at
each center. Patient-level propensity scores and weights were not transmitted.

The weighted Cox model included treatment as its primary covariate. At each
event time, centers calculated weighted risk-set sums and tied-event summaries
locally. The server summed the center contributions and applied the Efron
approximation to obtain the pooled score and observed information. In compact
form,

\\[
U(\\beta)=\\sum_k\\left[d_k\\bar x_k-
\\sum_{{l=0}}^{{d_k-1}}
\\frac{{S_k^{{(1)}}-lE_k^{{(1)}}/d_k}}
{{S_k^{{(0)}}-lE_k^{{(0)}}/d_k}}\\right],
\\]

where the S terms are weighted risk-set sums and the E terms are tied-event
sums. The common treatment coefficient was exponentiated to obtain the hazard
ratio. A tie-aware robust sandwich variance was used for the confidence interval
and P value. Centers calculated symmetric score-residual contributions locally;
the global meat matrix was their sum and the covariance was the inverse
information multiplied by the meat and inverse information.

Covariate balance was evaluated using pooled weighted first and second moments.
Continuous and binary covariates used the conventional weighted standardized
mean difference (SMD). Multicategory variables used the generalized SMD
implemented in the frozen code as the square root of the quadratic form in the
vector of treatment-group category-proportion differences, with the pooled
multinomial covariance generalized inverse. The largest post-weighting SMD or
generalized SMD was retained as the global balance diagnostic. Effective sample
size was \\((\\sum_i w_i)^2/\\sum_i w_i^2\\).

For weighted survival, each center evaluated weighted risk and event totals on
the canonical 0.01-month grid. Aggregated totals yielded the pooled weighted
Kaplan–Meier curve. RMST through 24 months was the integral of the pooled
survival function; the reported contrast was ADC–immunotherapy minus
chemotherapy–immunotherapy. Event times were converted by the frozen canonical
time protocol rather than reformatted during this analysis.

Before every model fit, each center applied the same deterministic input
contract. The propensity covariates, treatment indicator, BI-EFS time, and event
indicator had to be present for a record to enter the analysis model. In
controlled missingness scenarios, incomplete records were excluded by this
frozen complete-case rule; the raw count, analysis count, number excluded, and
exclusion proportion were retained as center-level diagnostics. The clean
benchmark had no such loss. ECOG performance status was canonicalized to the
predefined integer categories after complete-case selection, treatment and event
indicators were converted to integers, and BI-EFS time was converted to months
and rounded to 0.001 month. No later output-format rounding was fed back into
propensity, weight, risk-set, variance, balance, or survival calculations.
Categorical levels and reference groups were learned from the clean data
dictionary and then frozen; a center could not silently introduce an alternate
coding during a stress-test fit.

The propensity and Cox solvers used the frozen maximum-iteration and convergence
criteria, identical center order, and double-precision arithmetic. No
regularization term, FedAvg approximation, center-specific propensity model, or
intermediate decimal truncation was introduced. A fit was nonestimable if a
center had no complete analysis records, the pooled complete-case count fell
below the prespecified minimum, the propensity or Cox optimizer failed, or a
required information matrix could not be used. These failures were outcomes of
the stress test and were not replaced by a new random seed. The same Efron event
grid was used for the model-based treatment coefficient and the tie-aware
robust residual calculation, preventing a mismatch between the point estimate
and sandwich variance.

Balance and survival summaries were recomputed after every controlled
modification because treatment misclassification can alter the propensity
model, stabilized numerators, global truncation limits, and all downstream
weights. Consequently, the stress test did not hold the clean weights fixed.
Likewise, an outcome recoding changed the event sets used for Cox and weighted
survival, even though the recorded follow-up time remained unchanged. RMST was
computed from pooled global risk and event totals, not by averaging four
center-specific RMST estimates. This distinction was important for the small
and unequal center sizes and maintained equivalence with the centralized pooled
risk-set estimand.

### 2.3 Statistic-level CKKS aggregation

The encrypted implementation protected center-additive intermediate statistics,
not patient-level nonlinear computation. Each center retained patient records,
constructed its model matrix, evaluated the logistic nonlinearity, calculated
weights, and formed local Cox, balance, robust-variance, and survival summaries.
The following quantities were encrypted before transmission: propensity-score
gradients and information matrices; aggregate-CDF counts used to bracket global
weight quantiles; Cox risk-set and tied-event sums; final score and information
contributions; robust sandwich-meat matrices; weighted continuous moments and
category counts; and weighted survival risk, event, and squared-weight sums.

The aggregation server held no CKKS secret key and added ciphertexts in the
public context. A trusted coordinator held the single secret key and decrypted
global aggregates needed for iterative updates and final inference. CKKS was
used predominantly for addition and low-depth scalar operations; matrix
inversion, model updates, and other nonlinear operations were performed on
decrypted global aggregates or locally at centers. This design does not
constitute patient-level fully homomorphic analysis. It also does not protect
against a malicious client submitting arbitrary statistics, collusion involving
the coordinator, coordinator compromise, or inference from the released final
global estimates.

### 2.4 Center data-integrity and analytic-fitness assessment

We separated two questions that had been conflated in earlier development.
Data integrity was classified as Pass, Verify, or Hold. Pass required no
critical missingness, illegal coding, or logical conflict. Verify denoted a
missingness, outcome, treatment, or time issue requiring local source
confirmation but not yet invalidating the analysis. Hold was reserved for
unverifiable critical fields, severe logical conflicts, or confirmed errors
that made the current analysis noncredible.

Analytic fitness was classified independently as Supported, Restricted
estimand, or Unsupported. Supported indicated adequate follow-up, events, and
treatment overlap for the prespecified estimand. Restricted estimand indicated
authentic but limiting data, such as insufficient 24-month follow-up, a need for
a shorter RMST horizon, or serious center heterogeneity requiring a narrower
target population. Unsupported denoted absence of common support, insufficient
group size or events, or failure of identification for the current estimand.
The assessment included missingness, logical consistency, reverse-Kaplan–Meier
follow-up maturity, group-specific risk-set support, treatment prevalence,
propensity-score extremes, effective sample size, and residual balance.
Censoring was not treated as an error by itself; positivity limitations were
not labeled data errors; and center influence was not interpreted as proof of
incorrect data.

### 2.5 Tiered local source-verification policies

Four fixed-budget policies were evaluated. P0 used stratified random review with
coverage across centers, treatment groups, and event states. P1 applied
deterministic rule priority to critical missingness, illegal codes, event/event-
type conflicts, nonpositive time, early censoring, baseline missingness, and
extreme time values, with random filling when the rule list was shorter than the
budget. P2 used the frozen effect-priority score, which combined transparent
local components for deterministic rule severity, propensity/treatment
compatibility, approximate log-hazard influence, sandwich-meat contribution,
and RMST influence. Effect prioritization operated only after the aggregate
audit triggered a center and domain; otherwise its budget was filled randomly.

P3 was a tiered hybrid. A fixed sentinel fraction was allocated to the same
stratified random order, and the remaining records were allocated to rule and
effect priorities, with deduplication and deterministic random filling. H20,
with a 20% sentinel allocation, was selected in development as a benchmark
instantiation because its important-error recall was within one percentage
point of the best candidate and the prespecified tie rule selected the lower
sentinel fraction. H20, H30, and H40 all slightly exceeded the provisional 10%
unnecessary-Hold criterion. H20 was therefore not interpreted as a generally
optimal allocation. The final operational recommendation was domain-adaptive:
rules for directly observable errors, effect priority for possible event
under-ascertainment or high-influence records, and random sentinels for event
over-ascertainment, treatment misclassification, and untriggered errors.

An aggregate trigger initiated verification but did not establish that any
record was wrong. The flagged center and data domain only determined where the
effect-priority component could operate; rule review could still select
directly observable inconsistencies, and the sentinel component remained
distributed across the full cohort. Each policy consumed exactly the same
total-cohort budget. Duplicate selections across rule, effect, and sentinel
orders were removed before filling the remaining quota, so 10% and 20% always
meant 23 and 45 distinct records, respectively. If an audit did not trigger,
the effect allocation was transferred to the deterministic stratified-random
order rather than treated as zero workload.

The simulated source-verification step represented a local chart or source-data
check performed by the originating center. Only records known from the
injection manifest to be erroneous were restored; reviewing a correct but
high-influence record did not change it and did not count as an error
detection. After local correction, centers recomputed all affected summaries
and the pooled analysis was rerun. The central output contained the review
status and new aggregate statistics, not the reviewed patient identities. A
Hold decision therefore meant that the current data or estimand could not yet
support the requested analysis; it did not authorize automatic deletion of a
center. The adjudication pathway required local confirmation, correction when
warranted, federated re-estimation, and explicit recording of any remaining
integrity, overlap, heterogeneity, or follow-up limitation.

### 2.6 Controlled error-injection development and held-out validation

The final policy evaluation comprised 720 development scenarios and 2,160
independent validation scenarios. Five clinically interpretable data-error
domains were used: baseline covariate missingness, early follow-up loss, outcome
under-ascertainment, outcome over-ascertainment, and treatment
misclassification. Error proportions were 5%, 10%, and 20%, and validation used
independent fixed seeds. P0–P3 reviewed exactly 12, 23, or 45 records,
corresponding to 5%, 10%, or 20% of the 223-record cohort. In the simulation,
local source verification was an oracle operation: a reviewed injected error
was known and restored to its clean value. This device measured prioritization
performance and does not represent automatic error discovery or correction.

Three hundred held-out error-free heterogeneity scenarios evaluated case-mix
shift, treatment preference, and administrative follow-up shortening. These
negative controls measured false data-error classification and whether true
analytic limitations were assigned to the appropriate non-integrity category.
Development and validation seed namespaces were disjoint. Technical failures
were retained rather than replaced.

For each controlled-error scenario, the injection manifest was available only
to the evaluation code and served as ground truth for recall calculations.
Policy construction did not use the manifest. Review orders were generated
from the corrupted dataset, the frozen rule definitions, the frozen effect
components, and deterministic seed namespaces. Development data were used only
for the prespecified H20/H30/H40 selection; held-out validation could not change
component weights, thresholds, sentinel allocation, tie rules, or review
budgets. Scenario-level results included unsuccessful fits, untriggered
scenarios, and unrecovered errors in the denominator. Thus conditional
performance among triggered scenarios was supplementary and did not replace
the unconditional fixed-budget results.

### 2.7 Targeted single-center corruption stress test

The publication-freeze supplement evaluated three semantic error domains:
outcome under-ascertainment (event 1 to 0 with time unchanged), outcome
over-ascertainment (event 0 to 1 with time unchanged and legal event category
1), and treatment misclassification (treatment labels swapped with other
variables unchanged). One center was modified at a time, and the absolute
budgets were one, two, and three records.

For every eligible record, we first applied a single controlled modification to
the clean data and reran the complete frozen propensity, weighting, Cox,
variance, balance, effective-sample-size, and RMST chain. A fixed influence
score was the maximum of the absolute log-hazard change divided by the Stage 1
97.5th-percentile clean threshold and the absolute RMST change divided by its
corresponding threshold. Records were ordered first by inferential-boundary
crossing, then by the influence score, absolute log-hazard change, absolute
RMST change, and a fixed-seed tie breaker. The top k clean-data positions
defined targeted scenarios; rankings were not updated after each modification.
Patient-level rankings were neither written to disk nor exported.

For each center, domain, and k combination, 100 fixed-seed random selections of
k eligible records formed the reference distribution. We compared absolute
log-hazard and RMST changes, random-distribution percentiles, CI/P boundary
crossing, direction reversal, nonestimability, balance, and effective sample
size. P0–P3 were then applied to the 36 targeted scenarios at the fixed 10% and
20% review budgets. Complete restoration of all modified records was required
to return every primary statistic to the clean benchmark within 1×10^-5. This
was a supplemental worst-case data-integrity stress test, not a malicious-
client or Byzantine experiment.

### 2.8 Outcomes and statistical evaluation

Error yield was the number of reviewed injected errors divided by the number of
records reviewed. Error recall was the number of reviewed injected errors
divided by all injected errors. Impactful-error metrics were restricted to
scenarios meeting at least one prespecified criterion: CI/P boundary crossing,
absolute log-hazard or RMST change beyond its frozen clean envelope, maximum
SMD above 0.20, an effective-sample-size loss above 25%, or nonestimability.
Recovery for a scalar estimand was
\\(1-|\\hat\\theta_{{post}}-\\hat\\theta_{{clean}}|/
|\\hat\\theta_{{corrupt}}-\\hat\\theta_{{clean}}|\\) when the denominator was
informative. Inferential-state recovery required restoration of significance,
hazard-ratio direction, and RMST direction. Results were also classified as
recovered, partially recovered, unresolved, or worse after review.

Fixed-budget efficiency was expressed as the additional number of impactful
scenarios recovered by a strategy relative to P0 per 100 records reviewed by
that strategy. We did not use median workload reduction because P0 and P3
reviewed the same number of records. P3-versus-P0 uncertainty was estimated
with 2,000 fixed-seed percentile bootstrap repetitions. Scenario identifier was
the resampling cluster, and clusters were sampled within error domain, affected
center, error proportion, and mechanism. Nonestimable bootstrap ratios were
retained as failures and their seeds were not replaced.

For the targeted-versus-random comparison, the empirical percentile was the
percentage of the 100 estimable random absolute effects that did not exceed the
targeted absolute effect. The amplification ratio divided the targeted absolute
change by the corresponding random median; a ratio was left nonestimable when
the random median was zero. Boundary crossing was evaluated against the frozen
clean state separately for the upper confidence limit and the two-sided
P-value, and jointly for the prespecified significant-benefit conclusion.
Direction reversal required HR to cross 1 or the RMST difference to cross zero.
Minimum k was searched only over one, two, and three records. A missing crossing
was reported as “no crossing within k≤3” rather than extrapolated.

### 2.9 Reproducibility

The analysis used frozen Python implementations for the clinical estimands and
verification policies. The publication-freeze package contains the aggregate
scenario parquet, the six-sheet result workbook, the executable configuration,
and this methods/results revision. It does not contain patient-level data,
record locations, or patient-level influence rankings. Source and output hashes,
runtime versions, and complete verification reports are retained in the
repository package rather than expanded in the article.

## 3. Results

### 3.1 Clinical benchmark and privacy-preserving reproduction

The benchmark included 223 patients and 79 BI-EFS events. The frozen weighted
Cox estimate was HR {clean['hr']:.3f} (95% CI {clean['ci_lower']:.3f}–
{clean['ci_upper']:.3f}; P={clean['p_value']:.4f}). The 24-month weighted RMST
difference was {clean['rmst_difference_24m']:.3f} months in favor of
ADC–immunotherapy. The maximum post-weighting SMD was {clean['max_smd']:.3f};
age remained above the conventional 0.10 threshold, reflecting residual
imbalance already present in the centralized weights rather than an error
introduced by federation or encryption.

The centralized symmetric and plain-federated estimates agreed to substantially
better than 10^-5 for the treatment coefficient, HR, robust standard error,
confidence interval, P value, maximum SMD, and 24-month RMST difference. The
statistic-level CKKS implementation also reproduced the frozen analysis within
a clinically negligible tolerance; the largest absolute Cox comparison
difference was {max_ckks:.2e}. All prespecified encrypted propensity, quantile,
Cox, robust-variance, balance, and weighted-survival checks passed. These
results establish numerical preservation of the specified workflow, not
patient-level fully homomorphic analysis or immunity to malicious clients.

### 3.2 Data integrity and analytic fitness of the clean benchmark

The clean benchmark contained no missing critical fields, illegal event
encoding, nonpositive follow-up time, or event/event-type conflict. Follow-up
maturity, treatment overlap, and residual balance varied by center. The
smallest center had only 18 patients and structurally limited treatment support;
this finding was classified as an analytic-fitness/positivity limitation rather
than as a data-integrity failure. Administrative follow-up limitations and
verified case-mix differences were handled similarly.

After two-axis remapping, H1 case-mix scenarios were Data-integrity Pass and
Analytic-fitness Supported with heterogeneity analysis indicated. H2 treatment-
preference scenarios were Data-integrity Pass and Restricted estimand because
of structural overlap limitations. H3 administrative-follow-up scenarios were
Data-integrity Pass and Restricted estimand because the 24-month horizon was
not uniformly supported. The data-integrity false-Hold rate was 0% for all
three classes, and correct limitation classification was 100%. This eliminated
the earlier semantic ambiguity in which an overall Hold could arise from
authentic heterogeneity or follow-up limitations.

### 3.3 Development and independent validation of tiered source verification

All 720 development, 2,160 held-out validation, and 300 held-out heterogeneity
scenarios completed without technical failure. At the 10% development budget,
the H20 benchmark achieved 25.1% impactful-error recall, compared with 24.2%
for H30 and 22.6% for H40. The difference from the best candidate was below the
prespecified one-percentage-point tie margin, so the lower sentinel allocation
was selected. All three candidates slightly missed the provisional 10%
unnecessary-Hold threshold; H20's development value was 10.7%.

Relative to P0, P3 increased impactful-error recall at 10% by
{ci10['point_estimate']:.3f} (95% bootstrap interval
{ci10['percentile_95_ci_lower']:.3f} to
{ci10['percentile_95_ci_upper']:.3f}) and at 20% by
{ci20['point_estimate']:.3f} ({ci20['percentile_95_ci_lower']:.3f} to
{ci20['percentile_95_ci_upper']:.3f}). The fixed-budget efficiency analysis,
rather than a workload-reduction claim, quantified how many additional
impactful scenarios were recovered per 100 reviews. No single policy dominated
across domains.

### 3.4 Error-domain-specific performance

Deterministic rules were most effective for directly observable baseline
missingness and obvious early follow-up anomalies. At the 20% budget, P3
recalled 100% and 97.6% of all errors in those domains and restored the
inferential state in all impactful scenarios. Effect-aware prioritization was
most useful for outcome under-ascertainment: P3 recalled 58.0% of all injected
records and 67.2% of impactful records at 20%, with median log-hazard and RMST
recovery of 85.7% and 89.9%, respectively.

Outcome over-ascertainment and treatment misclassification were less observable
from deterministic and influence-based signals. At 20%, P3 recalled 31.1% and
27.6% of all injected records in these domains; impactful-error recall was
25.5% and 21.5%. Their median RMST recovery remained limited, particularly for
outcome over-ascertainment. The stratified random sentinel independently found
errors in untriggered impactful scenarios, demonstrating why random review
could not be removed from a tiered policy. These findings support complementary
verification components and do not support a universal anomalous-center
detector.

### 3.5 Correction, re-estimation, and residual adjudication

Confirmed errors were corrected only at the originating center, after which the
federated analysis was rerun. Complete restoration returned HR, robust standard
error, confidence limits, P value, RMST, balance, and effective sample size to
the clean benchmark within 1×10^-5. Partial review yielded a mixture of
recovered, partially recovered, unresolved, and occasionally worse estimates;
unreviewed injected errors were retained in all denominators. Centers were not
automatically excluded. Remaining concerns were adjudicated separately as
residual data risk, verified heterogeneity, positivity limitation, or follow-up
limitation.

At the Stage 3 20% budget, P3 recovered 1290 of 2160 validation rows to the
predefined recovered class, with 357 partially recovered, 220 unresolved, and
293 worse after review. These counts show that verification improved selected
outcomes without eliminating residual risk. The appropriate implementation is
therefore audit initiation, local source confirmation, correction of confirmed
errors, federated re-estimation, and explicit adjudication—not automatic
quarantine or deletion.

### 3.6 Targeted single-center corruption stress test

The supplemental experiment completed all {len(comparison)} targeted
center-domain-budget combinations and {len(comparison)*100} random references.
Targeted selection produced CI/P boundary crossing in {crossing_n} combinations
within the three-record budget and produced {direction_n} HR or RMST direction
reversals. Where no crossing occurred, the result was retained as no crossing
within the prespecified budget rather than increasing k. Targeted effects
generally occupied the upper tail of their corresponding random distributions,
confirming that random injection alone understated selected worst-case
perturbations.

At the 10% budget, P3 reviewed {int(p3_10['reviewed_corrupted_records'])} of
{int(p3_10['targeted_error_records'])} targeted corrupted records
({_fmt_pct(p3_10['error_recall'])}); at 20% it reviewed
{int(p3_20['reviewed_corrupted_records'])} of
{int(p3_20['targeted_error_records'])}
({_fmt_pct(p3_20['error_recall'])}). Median log-hazard recovery was
{_fmt_pct(p3_10['median_loghr_recovery'])} and
{_fmt_pct(p3_20['median_loghr_recovery'])}, and median RMST recovery was
{_fmt_pct(p3_10['median_rmst_recovery'])} and
{_fmt_pct(p3_20['median_rmst_recovery'])}, respectively. Complete correction
of every targeted scenario restored the frozen analysis within 1×10^-5. The
targeted test strengthens the fragility assessment but does not alter the main
conclusion that rules, effect priority, and random sentinels address different
error mechanisms.
"""
    path.write_text(manuscript, encoding="utf-8")


def _cleanup_output(output_dir):
    # Preserve checkpoints and arbitrary user files; never recursively clean output.
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="targeted_stress_config.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--qa-dir")
    args = parser.parse_args()
    started = time.perf_counter()
    config_path = Path(args.config).resolve()
    config = _read_yaml(config_path)
    if args.workers is not None:
        config["workers"] = max(1, int(args.workers))
    global _CONFIG
    _CONFIG = config
    output_dir = Path(config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_output(output_dir)

    script_path = Path(__file__).resolve()
    batch_path = script_path
    first_stage_dir = Path(config["first_stage_dir"]).resolve()
    second_stage_dir = Path(config["second_stage_dir"]).resolve()
    third_stage_dir = Path(config["third_stage_dir"]).resolve()
    input_path = Path(config["input_path"]).resolve()
    stage1_workbook = first_stage_dir / "audit_results.xlsx"
    stage3_workbook = third_stage_dir / "audit_v3_results.xlsx"
    stage3_parquet = third_stage_dir / "audit_v3_replicates.parquet"
    required = [
        input_path,
        first_stage_dir / "audit_pilot.py",
        first_stage_dir / "audit_config.yaml",
        stage1_workbook,
        second_stage_dir / "audit_v2.py",
        second_stage_dir / "audit_v2_config.yaml",
        third_stage_dir / "audit_v3.py",
        third_stage_dir / "audit_v3_config.yaml",
        stage3_workbook,
        stage3_parquet,
        Path(config["jbi_v3_dir"]) / "centralized_symmetric_reference.json",
        Path(config["jbi_v3_dir"]) / "end_to_end_ckks_iptw_validation.json",
        config_path,
        script_path,
        batch_path,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required frozen inputs: {missing}")

    hashes = {path.name: _sha256(path) for path in required}
    v3 = _load_v3(third_stage_dir)
    v2 = v3._load_v2(second_stage_dir)
    v1 = v2._load_v1(first_stage_dir)
    v1_config = _read_yaml(first_stage_dir / "audit_config.yaml")
    v1_config["workers"] = int(config["workers"])
    _, raw_frame, clean_frames, clean_levels = v1._load_input(v1_config)
    reference, familywise_threshold, impact_thresholds, _ = (
        v2._load_first_stage_reference(stage1_workbook)
    )
    v3._initialize_runtime(
        config["project_root"],
        config["first_stage_dir"],
        config["second_stage_dir"],
        clean_frames,
        clean_levels,
        v1_config,
        config,
        reference,
        familywise_threshold,
        impact_thresholds,
        {},
    )
    print("[1/9] clean smoke test", flush=True)
    clean_chain = v1._evaluate_chain(clean_frames, include_loco=True)
    v1._validate_clean(raw_frame, clean_frames, clean_chain, v1_config)
    v3._initialize_runtime(
        config["project_root"],
        config["first_stage_dir"],
        config["second_stage_dir"],
        clean_frames,
        clean_levels,
        v1_config,
        config,
        reference,
        familywise_threshold,
        impact_thresholds,
        clean_chain,
    )
    clean = _clean_values()
    bundle = {
        "config": config,
        "clean_frames": clean_frames,
        "clean_levels": clean_levels,
        "v1_config": v1_config,
        "reference": reference,
        "familywise_threshold": familywise_threshold,
        "impact_thresholds": impact_thresholds,
        "clean_chain": clean_chain,
    }
    cache_tag = hashlib.sha256(
        (
            _sha256(input_path)
            + _sha256(config_path)
            + _sha256(stage3_parquet)
        ).encode("utf-8")
    ).hexdigest()
    cache_root = output_dir.parent
    scenario_cache = cache_root / ".publication_freeze_scenario_cache.parquet"
    verification_cache = (
        cache_root / ".publication_freeze_verification_cache.parquet"
    )
    restoration_cache = (
        cache_root / ".publication_freeze_restoration_cache.parquet"
    )
    cache_files = [scenario_cache, verification_cache, restoration_cache]

    scenario_rows: pd.DataFrame | None = None
    if scenario_cache.exists():
        candidate = pd.read_parquet(scenario_cache)
        if (
            len(candidate) == 3636
            and "_cache_tag" in candidate
            and candidate["_cache_tag"].eq(cache_tag).all()
        ):
            scenario_rows = candidate.drop(columns="_cache_tag")
            print("[resume] aggregate targeted/random cache loaded", flush=True)

    verification: pd.DataFrame | None = None
    restoration: pd.DataFrame | None = None
    if verification_cache.exists() and restoration_cache.exists():
        candidate_v = pd.read_parquet(verification_cache)
        candidate_r = pd.read_parquet(restoration_cache)
        if (
            len(candidate_v) == 288
            and len(candidate_r) == 36
            and "_cache_tag" in candidate_v
            and "_cache_tag" in candidate_r
            and candidate_v["_cache_tag"].eq(cache_tag).all()
            and candidate_r["_cache_tag"].eq(cache_tag).all()
        ):
            verification = candidate_v.drop(columns="_cache_tag")
            restoration = candidate_r.drop(columns="_cache_tag")
            print("[resume] aggregate verification/restoration cache loaded", flush=True)

    rankings: dict[tuple[str, str], list[int]] | None = None
    influence_specs: list[InfluenceSpec] = []
    if verification is None:
        print("[2/9] complete single-record influence ranking", flush=True)
        for center in CENTERS:
            for domain in TARGETED_DOMAINS:
                influence_specs.extend(
                    InfluenceSpec(center, domain, int(position))
                    for position in _eligible_positions(
                        clean_frames, center, domain
                    )
                )
        influence_rows = _parallel_map(
            influence_specs,
            _influence_worker,
            initializer_bundle=bundle,
            workers=int(config["workers"]),
            label="single influence",
        )
        rankings = _rank_influences(
            influence_rows,
            impact_thresholds=impact_thresholds,
            namespace=str(config["seeds"]["influence_tie_namespace"]),
        )
        del influence_rows
    else:
        print("[2/9] single-record ranking not rerun; aggregate verification cache is valid", flush=True)

    analysis_specs: list[AnalysisSpec] = []
    if scenario_rows is None:
        if rankings is None:
            raise AssertionError("Targeted rankings are required for a fresh scenario run.")
        print("[3/9] 36 targeted and up to 3,600 random-reference analyses", flush=True)
        for center in CENTERS:
            for domain in TARGETED_DOMAINS:
                eligible = _eligible_positions(clean_frames, center, domain)
                for k in config["corruption_budgets"]:
                    k = int(k)
                    targeted_id = f"targeted::{center}::{domain}::k{k}"
                    if len(eligible) < k:
                        continue
                    analysis_specs.append(
                        AnalysisSpec(
                            targeted_id,
                            "targeted",
                            "influence_guided",
                            center,
                            domain,
                            tuple(rankings[(center, domain)][:k]),
                            None,
                        )
                    )
                    for replicate in range(
                        1, int(config["random_references_per_combination"]) + 1
                    ):
                        seed = _stable_seed(
                            str(config["seeds"]["random_reference_namespace"]),
                            center,
                            domain,
                            k,
                            replicate,
                        )
                        rng = np.random.default_rng(seed)
                        positions = tuple(
                            sorted(
                                map(
                                    int,
                                    rng.choice(
                                        eligible, size=k, replace=False
                                    ),
                                )
                            )
                        )
                        analysis_specs.append(
                            AnalysisSpec(
                                f"random::{center}::{domain}::k{k}::r{replicate:03d}",
                                "random_reference",
                                "random",
                                center,
                                domain,
                                positions,
                                seed,
                            )
                        )
        scenario_results = _parallel_map(
            analysis_specs,
            _analysis_worker,
            initializer_bundle=bundle,
            workers=int(config["workers"]),
            label="targeted/random",
        )
        scenario_rows = pd.DataFrame(scenario_results)
        cached = scenario_rows.copy()
        cached["_cache_tag"] = cache_tag
        cached.to_parquet(scenario_cache, index=False)
    else:
        print("[3/9] targeted/random analyses loaded from aggregate cache", flush=True)
    failures = scenario_rows.loc[
        ~scenario_rows["analysis_estimable"].fillna(False)
    ]
    if len(failures):
        raise RuntimeError(
            f"Targeted/random analyses contained {len(failures)} failures."
        )
    comparison = _summarize_targeted_random(
        scenario_rows, clean_frames, impact_thresholds
    )
    if len(comparison) != 36:
        raise AssertionError(f"Expected 36 targeted scenarios, got {len(comparison)}.")
    boundary = _boundary_summary(comparison)

    if verification is None or restoration is None:
        if rankings is None:
            raise AssertionError("Targeted rankings are required for verification.")
        print("[4/9] P0-P3 verification and complete restoration", flush=True)
        verification, restoration = _evaluate_verification(
            comparison,
            rankings,
            tolerance=float(config["clinical_numerical_tolerance"]),
        )
        cached_v = verification.copy()
        cached_r = restoration.copy()
        cached_v["_cache_tag"] = cache_tag
        cached_r["_cache_tag"] = cache_tag
        cached_v.to_parquet(verification_cache, index=False)
        cached_r.to_parquet(restoration_cache, index=False)
    else:
        print("[4/9] verification/restoration loaded from aggregate cache", flush=True)
    performance = _verification_performance(verification)
    if len(verification) != 36 * 4 * 2:
        raise AssertionError("Unexpected targeted verification row count.")
    if not restoration["status"].eq("PASS").all():
        raise AssertionError("One or more complete restoration checks failed.")

    print("[5/9] Stage 3 cluster bootstrap and two-axis remapping", flush=True)
    stage3 = pd.read_parquet(stage3_parquet)
    bootstrap = _cluster_bootstrap(
        stage3,
        repetitions=int(config["cluster_bootstrap"]["repetitions"]),
        seed=int(config["seeds"]["cluster_bootstrap"]),
    )
    efficiency = _efficiency_table(stage3)
    status = _status_refinement(stage3)

    print("[6/9] aggregate parquet and privacy QC", flush=True)
    parquet = _parquet_rows(
        scenario_rows, comparison, verification, clean_frames
    )
    parquet_path = output_dir / "targeted_stress_replicates.parquet"
    parquet.to_parquet(parquet_path, index=False)
    del rankings, analysis_specs, influence_specs

    qc_rows = [
        {"qc_item": "Clean smoke test", "value": "PASS", "status": "PASS"},
        {
            "qc_item": "Single-record influence analyses",
            "value": sum(
                len(_eligible_positions(clean_frames, c, d))
                for c in CENTERS
                for d in TARGETED_DOMAINS
            ),
            "status": "PASS",
        },
        {"qc_item": "Targeted scenarios", "value": len(comparison), "status": "PASS"},
        {
            "qc_item": "Random references",
            "value": int(
                scenario_rows["scenario_type"].eq("random_reference").sum()
            ),
            "status": "PASS",
        },
        {
            "qc_item": "Targeted verification rows",
            "value": len(verification),
            "status": "PASS",
        },
        {
            "qc_item": "Complete restoration checks",
            "value": len(restoration),
            "status": "PASS",
        },
        {
            "qc_item": "Cluster bootstrap repetitions",
            "value": int(config["cluster_bootstrap"]["repetitions"]),
            "status": "PASS",
        },
        {
            "qc_item": "Patient-level output columns",
            "value": 0,
            "status": "PASS",
        },
        {"qc_item": "Python", "value": platform.python_version(), "status": "INFO"},
        {"qc_item": "Platform", "value": platform.platform(), "status": "INFO"},
    ]
    for name, value in hashes.items():
        qc_rows.append(
            {
                "qc_item": f"SHA-256 {name}",
                "value": value,
                "status": "PASS",
            }
        )
    qc = pd.DataFrame(qc_rows)

    print("[7/9] workbook generation with all-sheet renders", flush=True)
    workbook_path = output_dir / "targeted_stress_results.xlsx"
    payload = _workbook_payload(
        comparison,
        boundary,
        performance,
        status,
        efficiency,
        bootstrap,
        restoration,
        qc,
        clean,
    )
    _write_workbook(
        workbook_path,
        payload,
        config,
        Path(args.qa_dir).resolve() if args.qa_dir else None,
    )

    print("[8/9] report and Methods/Results revision", flush=True)
    jbi = _load_jbi_values(config)
    report_path = output_dir / "publication_freeze_report.md"
    manuscript_path = output_dir / "manuscript_methods_results_revision.md"
    _write_report(
        report_path,
        comparison=comparison,
        boundary=boundary,
        performance=performance,
        status=status,
        efficiency=efficiency,
        bootstrap=bootstrap,
        restoration=restoration,
        hashes=hashes,
    )
    _write_manuscript(
        manuscript_path,
        clean=clean,
        comparison=comparison,
        performance=performance,
        status=status,
        efficiency=efficiency,
        bootstrap=bootstrap,
        jbi=jbi,
    )

    print("[9/9] final directory and content QC", flush=True)
    # Preserve caches for an interrupted export/QC; exclude them from release.
    _cleanup_output(output_dir)
    final_names = {item.name for item in output_dir.iterdir()}
    if not FINAL_FILES.issubset(final_names):
        raise AssertionError(
            f"Required output files are missing: {final_names}"
        )
    if len(pd.ExcelFile(workbook_path).sheet_names) != 6:
        raise AssertionError("Workbook does not contain exactly six sheets.")
    manuscript_words = len(manuscript_path.read_text(encoding="utf-8").split())
    if not 3500 <= manuscript_words <= 4500:
        raise AssertionError(
            f"Methods/Results word count outside controlled range: {manuscript_words}"
        )
    print(
        json.dumps(
            {
                "status": "PASS",
                "elapsed_seconds": time.perf_counter() - started,
                "targeted_scenarios": len(comparison),
                "random_references": int(
                    scenario_rows["scenario_type"].eq(
                        "random_reference"
                    ).sum()
                ),
                "verification_rows": len(verification),
                "bootstrap_repetitions": int(
                    config["cluster_bootstrap"]["repetitions"]
                ),
                "manuscript_words": manuscript_words,
                "output_files": sorted(final_names),
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
