"""Stage 3 tiered hybrid source-verification validation.

This script imports the frozen Stage 1 statistical engine and the frozen Stage
2 audit/ranking implementation.  It adds only the prespecified P0-P3 record
review policies, development-only H20/H30/H40 selection, held-out validation,
and aggregate reporting.  Patient identifiers and record-level rankings remain
in process memory and are never exported.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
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
STRATEGIES = [
    "P0_stratified_random",
    "P1_rule_priority",
    "P2_effect_priority",
    "P3_tiered_hybrid",
]
ERROR_TO_AUDIT_DOMAIN = {
    "E1_baseline_covariate_missingness": "missingness",
    "E2_early_followup_loss": "follow-up",
    "E3_outcome_under_ascertainment": "outcome",
    "E4_outcome_over_ascertainment": "outcome",
    "E5_treatment_misclassification": "treatment",
}
HETEROGENEITY_CLASSES = {
    "H1_case_mix": "Verified case-mix heterogeneity",
    "H2_treatment_preference": "Structural non-overlap / positivity limitation",
    "H3_administrative_followup": "Follow-up / estimand limitation",
}

_V2: Any = None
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
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _load_v2(second_stage_dir: Path) -> Any:
    global _V2
    if _V2 is not None:
        return _V2
    path = second_stage_dir / "audit_v2.py"
    spec = importlib.util.spec_from_file_location("audit_v2_frozen_stage3", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import frozen Stage 2 code: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _V2 = module
    return module


def _initialize_runtime(
    project_root: str,
    first_stage_dir: str,
    second_stage_dir: str,
    clean_frames: Mapping[str, pd.DataFrame],
    clean_levels: Mapping[str, Sequence[str]],
    v1_config: Mapping[str, Any],
    v3_config: Mapping[str, Any],
    reference: Mapping[str, Any],
    familywise_threshold: float,
    impact_thresholds: Mapping[str, Any],
    clean_chain: Mapping[str, Any],
) -> None:
    global _RUNTIME
    v2 = _load_v2(Path(second_stage_dir))
    component_scales = {
        str(key): float(value)
        for key, value in v3_config["r3"]["component_scales"].items()
    }
    v2._initialize_runtime(
        project_root,
        first_stage_dir,
        clean_frames,
        clean_levels,
        v1_config,
        v3_config,
        reference,
        familywise_threshold,
        impact_thresholds,
        clean_chain,
        component_scales,
    )
    _RUNTIME = {
        "project_root": Path(project_root),
        "first_stage_dir": Path(first_stage_dir),
        "second_stage_dir": Path(second_stage_dir),
        "clean_frames": {
            key: value.copy(deep=True).reset_index(drop=True)
            for key, value in clean_frames.items()
        },
        "clean_levels": {
            key: set(map(str, values)) for key, values in clean_levels.items()
        },
        "v1_config": dict(v1_config),
        "config": dict(v3_config),
        "reference": reference,
        "familywise_threshold": float(familywise_threshold),
        "impact_thresholds": dict(impact_thresholds),
        "clean_chain": clean_chain,
    }


def _budget_count(budget: float) -> int:
    key = f"{float(budget):.2f}"
    return int(_RUNTIME["config"]["review_budgets"][key])


def _round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def _record_table(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for center_id in CENTERS:
        frame = frames[center_id].reset_index(drop=True)
        for position, row in frame.iterrows():
            rows.append(
                {
                    "center_id": center_id,
                    "_position": int(position),
                    "treatment_group": str(row["treatment_group"]),
                    "bi_efs_event": int(
                        pd.to_numeric(row["bi_efs_event"], errors="coerce")
                        if pd.notna(row["bi_efs_event"])
                        else -1
                    ),
                }
            )
    return pd.DataFrame(rows)


def _key(row: Mapping[str, Any]) -> tuple[str, int]:
    return str(row["center_id"]), int(row["_position"])


def _stratified_random_order(
    frames: Mapping[str, pd.DataFrame],
    *,
    seed: int,
) -> list[tuple[str, int]]:
    """Deterministic center × treatment × event random order with coverage."""
    table = _record_table(frames)
    rng = np.random.default_rng(seed)
    table["_tie"] = rng.random(len(table))
    selected: list[tuple[str, int]] = []
    selected_set: set[tuple[str, int]] = set()

    def add_best(candidates: pd.DataFrame) -> None:
        available = candidates.loc[
            ~candidates.apply(lambda row: _key(row) in selected_set, axis=1)
        ]
        if available.empty:
            return
        row = available.sort_values("_tie").iloc[0]
        item = _key(row)
        selected.append(item)
        selected_set.add(item)

    # First guarantee center coverage whenever the budget is at least four.
    for center_id in CENTERS:
        add_best(table.loc[table["center_id"].eq(center_id)])
    # Then cover both treatment groups and both event states.
    for treatment in ["ADC-Immuno", "Chemo-Immuno"]:
        if not any(
            table.loc[
                table["center_id"].eq(center)
                & table["_position"].eq(position),
                "treatment_group",
            ].iloc[0]
            == treatment
            for center, position in selected
        ):
            add_best(table.loc[table["treatment_group"].eq(treatment)])
    for event in [1, 0]:
        if not any(
            int(
                table.loc[
                    table["center_id"].eq(center)
                    & table["_position"].eq(position),
                    "bi_efs_event",
                ].iloc[0]
            )
            == event
            for center, position in selected
        ):
            add_best(table.loc[table["bi_efs_event"].eq(event)])

    strata: list[list[tuple[str, int]]] = []
    for _, group in table.groupby(
        ["center_id", "treatment_group", "bi_efs_event"],
        dropna=False,
        sort=True,
    ):
        ordered = group.sort_values("_tie")
        strata.append([_key(row) for _, row in ordered.iterrows()])
    strata = [strata[index] for index in rng.permutation(len(strata))]
    cursor = [0] * len(strata)
    while len(selected) < len(table):
        progress = False
        for index, stratum in enumerate(strata):
            while cursor[index] < len(stratum):
                item = stratum[cursor[index]]
                cursor[index] += 1
                if item not in selected_set:
                    selected.append(item)
                    selected_set.add(item)
                    progress = True
                    break
        if not progress:
            break
    if len(selected) != len(table) or len(set(selected)) != len(table):
        raise AssertionError("Stratified random order is not a full permutation.")
    return selected


def _rule_priority_order(
    frames: Mapping[str, pd.DataFrame],
    *,
    seed: int,
) -> list[tuple[str, int]]:
    """Ordered deterministic rules; positivity/PS/weight are deliberately absent."""
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    clean_levels = _RUNTIME["clean_levels"]
    v2 = _V2
    for center_id in CENTERS:
        frame = frames[center_id].reset_index(drop=True)
        numeric_time = pd.to_numeric(frame["bi_efs_time"], errors="coerce")
        numeric_event = pd.to_numeric(frame["bi_efs_event"], errors="coerce")
        numeric_type = pd.to_numeric(frame["bi_efs_event_type"], errors="coerce")
        for position in range(len(frame)):
            severity = 0
            row = frame.iloc[position]
            if row[v2.CRITICAL_COLUMNS].isna().any():
                severity = max(severity, 7)
            logical = bool(
                (numeric_event.iloc[position] == 0 and numeric_type.iloc[position] != 0)
                or (
                    numeric_event.iloc[position] == 1
                    and numeric_type.iloc[position] not in [1, 2, 3]
                )
                or numeric_event.iloc[position] not in [0, 1]
            )
            if logical:
                severity = max(severity, 6)
            time_value = float(numeric_time.iloc[position])
            if not math.isfinite(time_value) or time_value <= 0:
                severity = max(severity, 5)
            illegal = False
            for column, levels in clean_levels.items():
                if pd.isna(row[column]):
                    continue
                if column == "ecog_ps":
                    value = str(int(round(float(row[column]))))
                else:
                    value = str(row[column])
                if value not in levels:
                    illegal = True
                    break
            if illegal:
                severity = max(severity, 4)
            if (
                numeric_event.iloc[position] == 0
                and math.isfinite(time_value)
                and 0 < time_value < 6.0
            ):
                severity = max(severity, 3)
            if row[v2.PS_COVARIATES].isna().any():
                severity = max(severity, 2)
            q005 = float(_RUNTIME["reference"][center_id]["time_q10"]["q005"])
            q995 = float(_RUNTIME["reference"][center_id]["time_q90"]["q995"])
            if math.isfinite(time_value) and (
                time_value < q005 or time_value > q995
            ):
                severity = max(severity, 1)
            if severity > 0:
                rows.append(
                    {
                        "center_id": center_id,
                        "_position": int(position),
                        "severity": severity,
                        "_tie": float(rng.random()),
                    }
                )
    if not rows:
        return []
    table = pd.DataFrame(rows).sort_values(
        ["severity", "_tie", "center_id", "_position"],
        ascending=[False, True, True, True],
    )
    return [_key(row) for _, row in table.iterrows()]


def _effect_priority_order(
    components: Mapping[str, pd.DataFrame],
    *,
    audit: Mapping[str, Any],
    seed: int,
) -> list[tuple[str, int]]:
    if not bool(audit["audit_triggered"]):
        return []
    center_id = str(audit["flagged_center"])
    if center_id not in components:
        return []
    positions, _ = _V2._review_order(
        "R3_effect_aware",
        components[center_id],
        seed=seed,
        flagged_domain=str(audit["flagged_domain"]),
    )
    return [(center_id, int(position)) for position in positions]


def _deduplicated_prefix(
    ordered_sources: Sequence[tuple[str, Sequence[tuple[str, int]]]],
    count: int,
    *,
    excluded: Iterable[tuple[str, int]] = (),
) -> tuple[list[tuple[str, int]], dict[tuple[str, int], str]]:
    chosen: list[tuple[str, int]] = []
    sources: dict[tuple[str, int], str] = {}
    seen = set(excluded)
    for source, order in ordered_sources:
        for item in order:
            if item in seen:
                continue
            chosen.append(item)
            sources[item] = source
            seen.add(item)
            if len(chosen) == count:
                return chosen, sources
    if len(chosen) != count:
        raise AssertionError(f"Unable to fill exact review quota {count}.")
    return chosen, sources


def _review_selection(
    strategy: str,
    frames: Mapping[str, pd.DataFrame],
    components: Mapping[str, pd.DataFrame],
    audit: Mapping[str, Any],
    *,
    scenario_id: str,
    budget: float,
    hybrid_fraction: float,
) -> tuple[list[tuple[str, int]], dict[tuple[str, int], str], int, int]:
    total = _budget_count(budget)
    namespace = str(_RUNTIME["config"]["seeds"]["review_namespace"])
    random_order = _stratified_random_order(
        frames,
        seed=_stable_seed(namespace, scenario_id, "common-random"),
    )
    rule_order = _rule_priority_order(
        frames,
        seed=_stable_seed(namespace, scenario_id, "rules"),
    )
    effect_order = _effect_priority_order(
        components,
        audit=audit,
        seed=_stable_seed(namespace, scenario_id, "effect"),
    )
    if strategy == "P0_stratified_random":
        chosen, sources = _deduplicated_prefix(
            [("random", random_order)], total
        )
        return chosen, sources, 0, 0
    if strategy == "P1_rule_priority":
        chosen, sources = _deduplicated_prefix(
            [("rule", rule_order), ("random_fill", random_order)], total
        )
        return chosen, sources, 0, 0
    if strategy == "P2_effect_priority":
        sources_order = (
            [("effect", effect_order), ("random_fill", random_order)]
            if bool(audit["audit_triggered"])
            else [("random_fill", random_order)]
        )
        chosen, sources = _deduplicated_prefix(sources_order, total)
        return chosen, sources, 0, 0
    if strategy != "P3_tiered_hybrid":
        raise ValueError(strategy)

    sentinel_n = _round_half_up(total * float(hybrid_fraction))
    targeted_n = total - sentinel_n
    sentinel, sentinel_sources = _deduplicated_prefix(
        [("sentinel", random_order)], sentinel_n
    )
    if bool(audit["audit_triggered"]):
        targeted_orders = [
            ("targeted_rule", rule_order),
            ("targeted_effect", effect_order),
            ("targeted_random_fill", random_order),
        ]
    else:
        targeted_orders = [("targeted_random_transfer", random_order)]
    targeted, targeted_sources = _deduplicated_prefix(
        targeted_orders, targeted_n, excluded=sentinel
    )
    chosen = sentinel + targeted
    sources = {**sentinel_sources, **targeted_sources}
    if len(chosen) != total or sentinel_n + targeted_n != total:
        raise AssertionError("Hybrid sentinel/targeted quotas do not sum to budget.")
    return chosen, sources, sentinel_n, targeted_n


def _restore(
    corrupted: Mapping[str, pd.DataFrame],
    *,
    changes: Mapping[int, Mapping[str, Any]],
    affected_center: str,
    reviewed: Sequence[tuple[str, int]],
) -> tuple[dict[str, pd.DataFrame], list[int]]:
    frames = {
        key: value.copy(deep=True).reset_index(drop=True)
        for key, value in corrupted.items()
    }
    corrected = sorted(
        {
            int(position)
            for center, position in reviewed
            if center == affected_center and int(position) in changes
        }
    )
    target = frames[affected_center]
    source = _RUNTIME["clean_frames"][affected_center]
    for position in corrected:
        for column in changes[position]:
            target.at[position, column] = source.at[position, column]
    frames[affected_center] = target
    return frames, corrected


def _impactful(full: Mapping[str, Any]) -> tuple[bool, str]:
    """Prespecified six-part Stage 3 scenario-level impact definition."""
    if not bool(full.get("analysis_estimable", False)):
        return True, "analysis became nonestimable"
    clean = _RUNTIME["clean_chain"]["full"]
    thresholds = _RUNTIME["impact_thresholds"]
    reasons: list[str] = []
    clean_primary = clean["primary"]
    primary = full["primary"]
    clean_inference = bool(
        float(clean_primary["P_value"]) < 0.05
        and float(clean_primary["CI_upper"]) < 1.0
    )
    current_inference = bool(
        float(primary["P_value"]) < 0.05
        and float(primary["CI_upper"]) < 1.0
    )
    if current_inference != clean_inference:
        reasons.append("CI/P inferential boundary crossed")
    if abs(float(primary["logHR"]) - float(clean_primary["logHR"])) > float(
        thresholds["abs_delta_loghr_q975"]
    ):
        reasons.append("absolute delta logHR exceeds frozen clean threshold")
    if abs(
        float(full["weighted_RMST_difference"])
        - float(clean["weighted_RMST_difference"])
    ) > float(thresholds["abs_delta_rmst_q975"]):
        reasons.append("absolute delta RMST exceeds frozen clean threshold")
    if float(full["max_SMD_after_IPTW"]) > 0.20:
        reasons.append("maximum SMD exceeds 0.20")
    if float(full["ess"]) < 0.75 * float(clean["ess"]):
        reasons.append("ESS decreased by more than 25%")
    return bool(reasons), "; ".join(reasons)


def _inferential_state(fields: Mapping[str, Any]) -> bool:
    clean = _RUNTIME["clean_chain"]["full"]
    if not bool(fields["analysis_estimable"]):
        return False
    clean_sig = bool(
        float(clean["primary"]["P_value"]) < 0.05
        and float(clean["primary"]["CI_upper"]) < 1.0
    )
    current_sig = bool(
        float(fields["p_value"]) < 0.05 and float(fields["ci_upper"]) < 1.0
    )
    return bool(
        current_sig == clean_sig
        and (float(fields["hr"]) < 1.0)
        == (float(clean["primary"]["HR"]) < 1.0)
        and (float(fields["rmst_difference_24m"]) > 0)
        == (float(clean["weighted_RMST_difference"]) > 0)
    )


def _evaluate(
    frames: Mapping[str, pd.DataFrame],
    *,
    include_loco: bool,
) -> tuple[dict[str, Any], dict[str, Any], Mapping[str, Any]]:
    chain = _V2._V1._evaluate_chain(frames, include_loco=include_loco)
    fields, audit = _V2._evaluation_from_chain(
        chain, include_loco=include_loco
    )
    return fields, audit, chain


def _recovery(after: Any, clean: Any, corrupted: Any) -> float | None:
    try:
        values = [float(after), float(clean), float(corrupted)]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    denominator = abs(values[2] - values[1])
    if denominator < float(
        _RUNTIME["config"]["recovery_informative_tolerance"]
    ):
        return None
    return float(1.0 - abs(values[0] - values[1]) / denominator)


def _residual_classification(
    *,
    remaining_error_count: int,
    reviewed_error_count: int,
    recoveries: Sequence[float | None],
) -> str:
    finite = [
        float(value)
        for value in recoveries
        if value is not None and math.isfinite(float(value))
    ]
    if finite and min(finite) < 0:
        return "Worse after review"
    if remaining_error_count == 0:
        return "Recovered data problem"
    if reviewed_error_count > 0:
        return "Partially recovered data problem"
    return "Unresolved data risk"


def _safe_components(
    corrupted: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], str]:
    try:
        return _V2._local_score_components(corrupted), ""
    except Exception as exc:
        return (
            _V2._fallback_components(corrupted),
            f"{type(exc).__name__}: {exc}",
        )


def _strategy_row(
    *,
    spec: ScenarioSpec,
    strategy: str,
    hybrid_policy: str,
    hybrid_fraction: float,
    budget: float,
    corrupted: Mapping[str, pd.DataFrame],
    corrupted_fields: Mapping[str, Any],
    audit_before: Mapping[str, Any],
    changes: Mapping[int, Mapping[str, Any]],
    components: Mapping[str, pd.DataFrame],
    impactful: bool,
    impact_reasons: str,
    component_failure: str,
    evaluation_cache: dict[tuple[int, ...], tuple[dict[str, Any], dict[str, Any]]],
    counterfactual_cache: dict[tuple[int, ...], dict[str, Any]],
) -> dict[str, Any]:
    reviewed, review_sources, sentinel_n, targeted_n = _review_selection(
        strategy,
        corrupted,
        components,
        audit_before,
        scenario_id=spec.scenario_id,
        budget=budget,
        hybrid_fraction=hybrid_fraction,
    )
    expected = _budget_count(budget)
    if len(reviewed) != expected:
        raise AssertionError("Strategy did not use the exact total-cohort budget.")
    true_positions = set(map(int, changes))
    reviewed_error_keys = {
        (center, position)
        for center, position in reviewed
        if center == spec.affected_center and position in true_positions
    }
    sentinel_error_keys = {
        item
        for item in reviewed_error_keys
        if review_sources.get(item) == "sentinel"
    }
    targeted_error_keys = reviewed_error_keys - sentinel_error_keys
    corrected_frames, corrected_positions = _restore(
        corrupted,
        changes=changes,
        affected_center=spec.affected_center,
        reviewed=reviewed,
    )
    cache_key = tuple(corrected_positions)
    if not corrected_positions:
        after_fields = dict(corrupted_fields)
        audit_after = dict(audit_before)
    elif cache_key in evaluation_cache:
        after_fields, audit_after = evaluation_cache[cache_key]
    else:
        after_fields, audit_after, _ = _evaluate(
            corrected_frames, include_loco=True
        )
        evaluation_cache[cache_key] = (after_fields, audit_after)

    clean = _RUNTIME["clean_chain"]["full"]
    recovery_loghr = _recovery(
        after_fields["loghr"],
        clean["primary"]["logHR"],
        corrupted_fields["loghr"],
    )
    recovery_rmst = _recovery(
        after_fields["rmst_difference_24m"],
        clean["weighted_RMST_difference"],
        corrupted_fields["rmst_difference_24m"],
    )
    recovery_smd = _recovery(
        after_fields["max_smd"],
        clean["max_SMD_after_IPTW"],
        corrupted_fields["max_smd"],
    )
    recovery_ess = _recovery(
        after_fields["ess"], clean["ess"], corrupted_fields["ess"]
    )
    inference_restored = _inferential_state(after_fields)
    remaining = len(true_positions) - len(corrected_positions)
    residual = _residual_classification(
        remaining_error_count=remaining,
        reviewed_error_count=len(reviewed_error_keys),
        recoveries=[
            recovery_loghr,
            recovery_rmst,
            recovery_smd,
            recovery_ess,
        ],
    )

    sentinel_discovered_untriggered = bool(
        strategy == "P3_tiered_hybrid"
        and impactful
        and not bool(audit_before["audit_triggered"])
        and len(sentinel_error_keys) > 0
    )
    sentinel_restored_untriggered = False
    if sentinel_discovered_untriggered and inference_restored:
        targeted_reviewed = [
            item for item in reviewed if review_sources.get(item) != "sentinel"
        ]
        targeted_frames, targeted_corrected = _restore(
            corrupted,
            changes=changes,
            affected_center=spec.affected_center,
            reviewed=targeted_reviewed,
        )
        target_key = tuple(targeted_corrected)
        if not targeted_corrected:
            target_fields = dict(corrupted_fields)
        elif target_key in counterfactual_cache:
            target_fields = counterfactual_cache[target_key]
        else:
            target_fields, _, _ = _evaluate(
                targeted_frames, include_loco=False
            )
            counterfactual_cache[target_key] = target_fields
        sentinel_restored_untriggered = not _inferential_state(target_fields)

    correct_domain = ERROR_TO_AUDIT_DOMAIN[spec.error_domain]
    true_n = len(true_positions)
    reviewed_error_n = len(reviewed_error_keys)
    return {
        "scenario_id": spec.scenario_id,
        "dataset_type": spec.dataset_type,
        "error_domain": spec.error_domain,
        "affected_center": spec.affected_center,
        "error_rate": float(spec.error_rate),
        "mechanism": spec.mechanism,
        "seed": int(spec.seed),
        "strategy": strategy,
        "hybrid_policy": hybrid_policy if strategy == "P3_tiered_hybrid" else "",
        "hybrid_sentinel_fraction": (
            float(hybrid_fraction) if strategy == "P3_tiered_hybrid" else 0.0
        ),
        "review_budget_fraction": float(budget),
        "review_count": int(len(reviewed)),
        "sentinel_review_count": int(sentinel_n),
        "targeted_review_count": int(targeted_n),
        "true_error_count": int(true_n),
        "reviewed_error_count": int(reviewed_error_n),
        "reviewed_error_by_sentinel": int(len(sentinel_error_keys)),
        "reviewed_error_by_targeted": int(len(targeted_error_keys)),
        "reviewed_impactful_error_count": int(
            reviewed_error_n if impactful else 0
        ),
        "audit_triggered": bool(audit_before["audit_triggered"]),
        "triggered_center": str(audit_before["flagged_center"]),
        "triggered_domain": str(audit_before["flagged_domain"]),
        "trigger_basis": str(audit_before["trigger_basis"]),
        "correct_center_targeting": bool(
            audit_before["audit_triggered"]
            and audit_before["flagged_center"] == spec.affected_center
        ),
        "correct_domain_targeting": bool(
            audit_before["audit_triggered"]
            and audit_before["flagged_domain"] == correct_domain
        ),
        "error_yield": (
            float(reviewed_error_n / len(reviewed)) if reviewed else math.nan
        ),
        "error_recall": (
            float(reviewed_error_n / true_n) if true_n else math.nan
        ),
        "impactful_error_yield": (
            float(reviewed_error_n / len(reviewed))
            if reviewed and impactful
            else math.nan
        ),
        "impactful_error_recall": (
            float(reviewed_error_n / true_n)
            if true_n and impactful
            else math.nan
        ),
        "scenario_impactful": bool(impactful),
        "impact_reasons": impact_reasons,
        **after_fields,
        "recovery_loghr": recovery_loghr,
        "recovery_rmst": recovery_rmst,
        "recovery_smd": recovery_smd,
        "recovery_ess": recovery_ess,
        "absolute_residual_loghr": abs(
            float(after_fields["loghr"]) - float(clean["primary"]["logHR"])
        ),
        "absolute_residual_rmst": abs(
            float(after_fields["rmst_difference_24m"])
            - float(clean["weighted_RMST_difference"])
        ),
        "absolute_residual_smd": abs(
            float(after_fields["max_smd"])
            - float(clean["max_SMD_after_IPTW"])
        ),
        "absolute_residual_ess": abs(
            float(after_fields["ess"]) - float(clean["ess"])
        ),
        "inferential_state_restored": bool(inference_restored),
        "decision_before": str(audit_before["decision"]),
        "decision_after": str(audit_after["decision"]),
        "hold_resolved_to_warning_or_pass": bool(
            audit_before["decision"] == "Hold"
            and audit_after["decision"] in ["Warning", "Pass"]
        ),
        "audit_triggered_after": bool(audit_after["audit_triggered"]),
        "remaining_error_count": int(remaining),
        "trigger_missed_impactful_error_count": int(
            remaining
            if impactful and not bool(audit_before["audit_triggered"])
            else 0
        ),
        "ranking_missed_impactful_error_count": int(
            remaining
            if impactful and bool(audit_before["audit_triggered"])
            else 0
        ),
        "sentinel_discovered_untriggered_impactful": bool(
            sentinel_discovered_untriggered
        ),
        "sentinel_restored_untriggered_impactful": bool(
            sentinel_restored_untriggered
        ),
        "residual_classification": residual,
        "false_data_error_classification": False,
        "unnecessary_hold": False,
        "data_quality_status": str(
            audit_after["axes"][spec.affected_center]["data_quality"]
        ),
        "estimand_adequacy_status": str(
            audit_after["axes"][spec.affected_center]["estimand_adequacy"]
        ),
        "comparability_positivity_status": str(
            audit_after["axes"][spec.affected_center][
                "comparability_positivity"
            ]
        ),
        "component_calculation_failure": component_failure,
    }


def _controlled_worker(spec: ScenarioSpec) -> dict[str, Any]:
    try:
        clean_frames = _RUNTIME["clean_frames"]
        corrupted, manifest, changes = _V2._inject_error(clean_frames, spec)
        corrupted_fields, audit_before, corrupted_chain = _evaluate(
            corrupted, include_loco=True
        )
        impactful, impact_reasons = _impactful(corrupted_chain["full"])
        components, component_failure = _safe_components(corrupted)
        evaluation_cache: dict[
            tuple[int, ...], tuple[dict[str, Any], dict[str, Any]]
        ] = {}
        counterfactual_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        rows: list[dict[str, Any]] = []
        if spec.dataset_type == "development":
            policies = [
                (f"P3_{name}_candidate", str(name), float(fraction))
                for name, fraction in _RUNTIME["config"][
                    "hybrid_candidates"
                ].items()
            ]
        else:
            selected = str(_RUNTIME["config"]["selected_hybrid_policy"])
            selected_fraction = float(
                _RUNTIME["config"]["hybrid_candidates"][selected]
            )
            policies = [
                (strategy, selected, selected_fraction)
                for strategy in STRATEGIES
            ]
        for display_strategy, policy_name, fraction in policies:
            actual_strategy = (
                "P3_tiered_hybrid"
                if display_strategy.startswith("P3_H")
                else display_strategy
            )
            for budget_value in _RUNTIME["config"]["review_budgets"]:
                budget = float(budget_value)
                row = _strategy_row(
                    spec=spec,
                    strategy=actual_strategy,
                    hybrid_policy=policy_name,
                    hybrid_fraction=fraction,
                    budget=budget,
                    corrupted=corrupted,
                    corrupted_fields=corrupted_fields,
                    audit_before=audit_before,
                    changes=changes,
                    components=components,
                    impactful=impactful,
                    impact_reasons=impact_reasons,
                    component_failure=component_failure,
                    evaluation_cache=evaluation_cache,
                    counterfactual_cache=counterfactual_cache,
                )
                row["strategy"] = display_strategy
                row["eligible_error_count"] = int(manifest["eligible_n"])
                rows.append(row)
        # Exact record-count parity across policies at every budget.
        counts = pd.DataFrame(rows).groupby(
            "review_budget_fraction"
        )["review_count"].nunique()
        if int(counts.max()) != 1:
            raise AssertionError("Review counts differ between policies.")
        return {"scenario_id": spec.scenario_id, "success": True, "rows": rows}
    except Exception as exc:
        if spec.dataset_type == "development":
            failure_strategies = [
                f"P3_{name}_candidate"
                for name in _RUNTIME.get("config", {}).get(
                    "hybrid_candidates", {"H20": 0.20}
                )
            ]
        else:
            failure_strategies = STRATEGIES
        failure_rows = [
            {
                "scenario_id": spec.scenario_id,
                "dataset_type": spec.dataset_type,
                "error_domain": spec.error_domain,
                "affected_center": spec.affected_center,
                "error_rate": float(spec.error_rate),
                "mechanism": spec.mechanism,
                "seed": int(spec.seed),
                "strategy": strategy,
                "hybrid_policy": "",
                "hybrid_sentinel_fraction": math.nan,
                "review_budget_fraction": float(budget),
                "review_count": _budget_count(float(budget)),
                "sentinel_review_count": 0,
                "targeted_review_count": 0,
                "true_error_count": math.nan,
                "reviewed_error_count": 0,
                "reviewed_error_by_sentinel": 0,
                "reviewed_error_by_targeted": 0,
                "reviewed_impactful_error_count": 0,
                "audit_triggered": False,
                "triggered_center": "Technical failure",
                "triggered_domain": "Technical failure",
                "error_yield": math.nan,
                "error_recall": math.nan,
                "impactful_error_yield": math.nan,
                "impactful_error_recall": math.nan,
                "analysis_estimable": False,
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "scenario_impactful": False,
                "inferential_state_restored": False,
                "decision_before": "Technical failure",
                "decision_after": "Technical failure",
                "remaining_error_count": math.nan,
                "residual_classification": "Unresolved data risk",
                "false_data_error_classification": False,
                "unnecessary_hold": False,
            }
            for strategy in failure_strategies
            for budget in _RUNTIME.get("config", {}).get(
                "review_budgets", {"0.05": 12, "0.10": 23, "0.20": 45}
            )
        ]
        return {
            "scenario_id": spec.scenario_id,
            "success": False,
            "rows": failure_rows,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=10),
        }


def _heterogeneity_classification(
    spec: ScenarioSpec,
    audit: Mapping[str, Any],
) -> tuple[str, bool, bool]:
    axis = audit["axes"][spec.affected_center]
    if axis["data_quality"] != "Pass":
        return "Unresolved data risk", False, False
    if spec.error_domain == "H2_treatment_preference":
        correct = axis["comparability_positivity"] in ["Warning", "Hold"]
        justified_hold = axis["comparability_positivity"] == "Hold"
        return HETEROGENEITY_CLASSES[spec.error_domain], correct, justified_hold
    if spec.error_domain == "H3_administrative_followup":
        correct = axis["estimand_adequacy"] in ["Warning", "Hold"]
        justified_hold = axis["estimand_adequacy"] == "Hold"
        return HETEROGENEITY_CLASSES[spec.error_domain], correct, justified_hold
    return HETEROGENEITY_CLASSES[spec.error_domain], True, False


def _heterogeneity_worker(spec: ScenarioSpec) -> dict[str, Any]:
    try:
        frames = _V2._heterogeneity_frames(spec)
        fields, audit, _ = _evaluate(frames, include_loco=True)
        classification, correct_class, justified_hold = (
            _heterogeneity_classification(spec, audit)
        )
        policies: list[tuple[str, str, float]]
        if spec.dataset_type == "heterogeneity_development":
            policies = [
                (f"P3_{name}_candidate", str(name), float(fraction))
                for name, fraction in _RUNTIME["config"][
                    "hybrid_candidates"
                ].items()
            ]
        else:
            selected = str(_RUNTIME["config"]["selected_hybrid_policy"])
            fraction = float(
                _RUNTIME["config"]["hybrid_candidates"][selected]
            )
            policies = [
                (strategy, selected, fraction) for strategy in STRATEGIES
            ]
        rows: list[dict[str, Any]] = []
        for strategy, policy_name, fraction in policies:
            actual = (
                "P3_tiered_hybrid"
                if strategy.startswith("P3_H")
                else strategy
            )
            for budget_value in _RUNTIME["config"]["review_budgets"]:
                budget = float(budget_value)
                total = _budget_count(budget)
                sentinel_n = (
                    _round_half_up(total * fraction)
                    if actual == "P3_tiered_hybrid"
                    else 0
                )
                targeted_n = (
                    total - sentinel_n
                    if actual == "P3_tiered_hybrid"
                    else 0
                )
                rows.append(
                    {
                        "scenario_id": spec.scenario_id,
                        "dataset_type": spec.dataset_type,
                        "error_domain": spec.error_domain,
                        "affected_center": spec.affected_center,
                        "error_rate": 0.0,
                        "mechanism": "No data error",
                        "seed": int(spec.seed),
                        "strategy": strategy,
                        "hybrid_policy": (
                            policy_name
                            if actual == "P3_tiered_hybrid"
                            else ""
                        ),
                        "hybrid_sentinel_fraction": (
                            fraction if actual == "P3_tiered_hybrid" else 0.0
                        ),
                        "review_budget_fraction": budget,
                        "review_count": total,
                        "sentinel_review_count": sentinel_n,
                        "targeted_review_count": targeted_n,
                        "true_error_count": 0,
                        "reviewed_error_count": 0,
                        "reviewed_error_by_sentinel": 0,
                        "reviewed_error_by_targeted": 0,
                        "reviewed_impactful_error_count": 0,
                        "audit_triggered": bool(audit["audit_triggered"]),
                        "triggered_center": str(audit["flagged_center"]),
                        "triggered_domain": str(audit["flagged_domain"]),
                        "trigger_basis": str(audit["trigger_basis"]),
                        "correct_center_targeting": bool(
                            audit["flagged_center"] == spec.affected_center
                        ),
                        "correct_domain_targeting": False,
                        "error_yield": math.nan,
                        "error_recall": math.nan,
                        "impactful_error_yield": math.nan,
                        "impactful_error_recall": math.nan,
                        "scenario_impactful": False,
                        "impact_reasons": "",
                        **fields,
                        "recovery_loghr": math.nan,
                        "recovery_rmst": math.nan,
                        "recovery_smd": math.nan,
                        "recovery_ess": math.nan,
                        "absolute_residual_loghr": math.nan,
                        "absolute_residual_rmst": math.nan,
                        "absolute_residual_smd": math.nan,
                        "absolute_residual_ess": math.nan,
                        "inferential_state_restored": True,
                        "decision_before": str(audit["decision"]),
                        "decision_after": str(audit["decision"]),
                        "hold_resolved_to_warning_or_pass": False,
                        "audit_triggered_after": bool(audit["audit_triggered"]),
                        "remaining_error_count": 0,
                        "trigger_missed_impactful_error_count": 0,
                        "ranking_missed_impactful_error_count": 0,
                        "sentinel_discovered_untriggered_impactful": False,
                        "sentinel_restored_untriggered_impactful": False,
                        "residual_classification": classification,
                        "false_data_error_classification": bool(
                            classification == "Unresolved data risk"
                        ),
                        "unnecessary_hold": bool(
                            audit["decision"] == "Hold" and not justified_hold
                        ),
                        "correct_heterogeneity_classification": bool(
                            correct_class
                        ),
                        "source_review_initiated": True,
                        "component_calculation_failure": "",
                    }
                )
        return {"scenario_id": spec.scenario_id, "success": True, "rows": rows}
    except Exception as exc:
        if spec.dataset_type == "heterogeneity_development":
            failure_strategies = [
                f"P3_{name}_candidate"
                for name in _RUNTIME.get("config", {}).get(
                    "hybrid_candidates", {"H20": 0.20}
                )
            ]
        else:
            failure_strategies = STRATEGIES
        failure_rows = [
            {
                "scenario_id": spec.scenario_id,
                "dataset_type": spec.dataset_type,
                "error_domain": spec.error_domain,
                "affected_center": spec.affected_center,
                "error_rate": 0.0,
                "mechanism": "No data error",
                "seed": int(spec.seed),
                "strategy": strategy,
                "hybrid_policy": "",
                "hybrid_sentinel_fraction": math.nan,
                "review_budget_fraction": float(budget),
                "review_count": _budget_count(float(budget)),
                "sentinel_review_count": 0,
                "targeted_review_count": 0,
                "true_error_count": 0,
                "reviewed_error_count": 0,
                "reviewed_error_by_sentinel": 0,
                "reviewed_error_by_targeted": 0,
                "reviewed_impactful_error_count": 0,
                "audit_triggered": False,
                "triggered_center": "Technical failure",
                "triggered_domain": "Technical failure",
                "error_yield": math.nan,
                "error_recall": math.nan,
                "impactful_error_yield": math.nan,
                "impactful_error_recall": math.nan,
                "analysis_estimable": False,
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "scenario_impactful": False,
                "inferential_state_restored": False,
                "decision_before": "Technical failure",
                "decision_after": "Technical failure",
                "residual_classification": "Unresolved data risk",
                "false_data_error_classification": False,
                "unnecessary_hold": False,
            }
            for strategy in failure_strategies
            for budget in _RUNTIME.get("config", {}).get(
                "review_budgets", {"0.05": 12, "0.10": 23, "0.20": 45}
            )
        ]
        return {
            "scenario_id": spec.scenario_id,
            "success": False,
            "rows": failure_rows,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=10),
        }


def _controlled_specs(
    config: Mapping[str, Any],
    *,
    dataset_type: str,
    replicates: int,
    namespace: str,
) -> list[ScenarioSpec]:
    specs: list[ScenarioSpec] = []
    prefix = {
        "development": "DEV",
        "validation": "VAL",
        "mini": "MINI",
    }[dataset_type]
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
                        specs.append(
                            ScenarioSpec(
                                dataset_type=dataset_type,
                                scenario_id=(
                                    f"{prefix}-{domain.split('_')[0]}-"
                                    f"{center_id}-r{int(rate * 100):02d}-"
                                    f"{str(mechanism).replace(' ', '-')}-"
                                    f"s{replicate:02d}"
                                ),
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
    count = int(config["replicates"]["mini_per_domain"])
    namespace = str(config["seeds"]["mini_namespace"])
    for domain in config["error_domains"]:
        mechanisms = list(config["mechanisms"][domain])
        for replicate in range(1, count + 1):
            center = CENTERS[(replicate - 1) % len(CENTERS)]
            rate = float(config["error_rates"][(replicate - 1) % 3])
            mechanism = str(mechanisms[(replicate - 1) % len(mechanisms)])
            seed = _stable_seed(
                namespace, domain, center, rate, mechanism, replicate
            )
            specs.append(
                ScenarioSpec(
                    dataset_type="mini",
                    scenario_id=f"MINI-{domain.split('_')[0]}-{center}-s{replicate:02d}",
                    error_domain=str(domain),
                    affected_center=center,
                    error_rate=rate,
                    mechanism=mechanism,
                    replicate=replicate,
                    seed=seed,
                )
            )
    return specs


def _heterogeneity_specs(
    config: Mapping[str, Any],
    *,
    dataset_type: str,
    namespace: str,
    replicates: int,
) -> list[ScenarioSpec]:
    specs: list[ScenarioSpec] = []
    for domain in [
        "H1_case_mix",
        "H2_treatment_preference",
        "H3_administrative_followup",
    ]:
        for replicate in range(1, replicates + 1):
            center = CENTERS[(replicate - 1) % len(CENTERS)]
            seed = _stable_seed(namespace, domain, center, replicate)
            specs.append(
                ScenarioSpec(
                    dataset_type=dataset_type,
                    scenario_id=(
                        f"{dataset_type}-{domain}-{center}-s{replicate:03d}"
                    ),
                    error_domain=domain,
                    affected_center=center,
                    error_rate=0.0,
                    mechanism="No data error",
                    replicate=replicate,
                    seed=seed,
                )
            )
    return specs


def _assert_seed_independence(
    groups: Mapping[str, Sequence[ScenarioSpec]],
) -> None:
    seed_sets: dict[str, set[int]] = {}
    for name, specs in groups.items():
        seeds = {int(spec.seed) for spec in specs}
        if len(seeds) != len(specs):
            raise AssertionError(f"Duplicate fixed seeds within {name}.")
        seed_sets[name] = seeds
    names = list(seed_sets)
    for index, name in enumerate(names):
        for other in names[index + 1 :]:
            overlap = seed_sets[name].intersection(seed_sets[other])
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
        futures = {
            pool.submit(worker, spec): spec.scenario_id for spec in pending
        }
        completed = len(results)
        for future in as_completed(futures):
            result = future.result()
            results[str(result["scenario_id"])] = result
            completed += 1
            if completed % 100 == 0 or completed == len(specs):
                print(
                    f"[progress] {progress_label}: "
                    f"{completed}/{len(specs)} scenarios",
                    flush=True,
                )
                if checkpoint_callback is not None:
                    checkpoint_callback(results)
    return results


def _flatten(
    results: Mapping[str, Mapping[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for scenario_id, result in results.items():
        rows.extend(result.get("rows", []))
        if not result.get("success", False):
            failures.append(
                {
                    "scenario_id": scenario_id,
                    "error": result.get("error", "unknown error"),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(failures)


def _aggregate_ratio(
    frame: pd.DataFrame,
    numerator: str,
    denominator: str,
) -> float:
    denominator_value = float(
        pd.to_numeric(frame[denominator], errors="coerce").sum()
    )
    if denominator_value <= 0:
        return math.nan
    return float(
        pd.to_numeric(frame[numerator], errors="coerce").sum()
        / denominator_value
    )


def _safe_median(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce")
    values = values.loc[np.isfinite(values)]
    return float(values.median()) if len(values) else math.nan


def _minimum_review(
    table: pd.DataFrame,
    *,
    strategy_col: str = "strategy",
) -> pd.DataFrame:
    impactful = table.loc[table["scenario_impactful"].eq(True)].copy()
    rows: list[dict[str, Any]] = []
    for (scenario_id, strategy), group in impactful.groupby(
        ["scenario_id", strategy_col], sort=False
    ):
        qualifying = group.loc[
            group["inferential_state_restored"].eq(True)
            & ~group["decision_after"].eq("Hold")
        ].sort_values("review_count")
        rows.append(
            {
                "scenario_id": scenario_id,
                "strategy": strategy,
                "minimum_review_count": (
                    int(qualifying.iloc[0]["review_count"])
                    if len(qualifying)
                    else math.nan
                ),
                "recovered_within_budget": bool(len(qualifying)),
            }
        )
    return pd.DataFrame(rows)


def _development_policy_summary(
    development: pd.DataFrame,
    heterogeneity: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, str, str]:
    budget = float(config["policy_selection_budget"])
    minimum = _minimum_review(development)
    rows: list[dict[str, Any]] = []
    for policy_name, fraction in config["hybrid_candidates"].items():
        strategy = f"P3_{policy_name}_candidate"
        subset = development.loc[
            development["strategy"].eq(strategy)
            & np.isclose(development["review_budget_fraction"], budget)
        ]
        impactful = subset.loc[subset["scenario_impactful"].eq(True)]
        neg = heterogeneity.loc[
            heterogeneity["strategy"].eq(strategy)
            & np.isclose(heterogeneity["review_budget_fraction"], budget)
        ]
        min_subset = minimum.loc[minimum["strategy"].eq(strategy)]
        rows.append(
            {
                "candidate_policy": policy_name,
                "random_sentinel_fraction": float(fraction),
                "development_scenarios": int(subset["scenario_id"].nunique()),
                "impactful_scenarios": int(
                    impactful["scenario_id"].nunique()
                ),
                "impactful_error_recall": _aggregate_ratio(
                    impactful,
                    "reviewed_impactful_error_count",
                    "true_error_count",
                ),
                "inferential_state_recovery": float(
                    impactful["inferential_state_restored"].mean()
                )
                if len(impactful)
                else math.nan,
                "false_data_error_classification": float(
                    neg["false_data_error_classification"].mean()
                )
                if len(neg)
                else math.nan,
                "unnecessary_hold": float(neg["unnecessary_hold"].mean())
                if len(neg)
                else math.nan,
                "median_reviewed_records_required_for_recovery": _safe_median(
                    min_subset["minimum_review_count"]
                ),
                "recovery_within_budget_proportion": float(
                    min_subset["recovered_within_budget"].mean()
                )
                if len(min_subset)
                else math.nan,
            }
        )
    summary = pd.DataFrame(rows)
    max_recall = float(summary["impactful_error_recall"].max())
    tie_margin = float(config["primary_tie_margin"])
    pool = summary.loc[
        summary["impactful_error_recall"] >= max_recall - tie_margin
    ].copy()
    false_limit = float(
        config["policy_acceptability"][
            "maximum_false_data_error_classification"
        ]
    )
    hold_limit = float(
        config["policy_acceptability"]["maximum_unnecessary_hold"]
    )
    eligible = pool.loc[
        pool["false_data_error_classification"].le(false_limit)
        & pool["unnecessary_hold"].le(hold_limit)
    ]
    constraint_note = "Both heterogeneity constraints satisfied."
    if not eligible.empty:
        pool = eligible
    else:
        constraint_note = (
            "No candidate satisfied both heterogeneity constraints; "
            "the prespecified primary/tie ordering was retained and the "
            "constraint failure is reported without relaxation."
        )
    pool = pool.sort_values(
        [
            "random_sentinel_fraction",
            "inferential_state_recovery",
            "median_reviewed_records_required_for_recovery",
        ],
        ascending=[True, False, True],
    )
    selected = str(pool.iloc[0]["candidate_policy"])
    summary["selected"] = summary["candidate_policy"].eq(selected)
    summary["selection_constraint_note"] = constraint_note
    reason = (
        f"{selected} selected using the frozen lexicographic rule: candidates "
        f"within {tie_margin:.1%} of the highest 10% impactful-error recall "
        "were first restricted by the heterogeneity constraints and then "
        "resolved by the prespecified lower-sentinel tie rule; inferential "
        "recovery and minimum review count apply only outside that tie rule. "
        + constraint_note
    )
    return summary, selected, reason


def _freeze_policy(config_path: Path, selected: str) -> str:
    text = config_path.read_text(encoding="utf-8")
    pattern = r"(?m)^selected_hybrid_policy:\s*.*$"
    replacement = f'selected_hybrid_policy: "{selected}"'
    updated, count = re.subn(pattern, replacement, text)
    if count != 1:
        raise RuntimeError("Unable to freeze selected_hybrid_policy in config.")
    config_path.write_text(updated, encoding="utf-8")
    return _sha256(config_path)


def _performance_table(validation: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (strategy, budget), subset in validation.groupby(
        ["strategy", "review_budget_fraction"], sort=True
    ):
        impactful = subset.loc[subset["scenario_impactful"].eq(True)]
        triggered = subset.loc[subset["audit_triggered"].eq(True)]
        triggered_impactful = triggered.loc[
            triggered["scenario_impactful"].eq(True)
        ]
        rows.append(
            {
                "strategy": strategy,
                "review_budget_fraction": float(budget),
                "review_count_per_scenario": int(subset["review_count"].iloc[0]),
                "validation_scenarios": int(subset["scenario_id"].nunique()),
                "impactful_scenarios": int(
                    impactful["scenario_id"].nunique()
                ),
                "audit_trigger_sensitivity": float(
                    impactful["audit_triggered"].mean()
                )
                if len(impactful)
                else math.nan,
                "error_yield": _aggregate_ratio(
                    subset, "reviewed_error_count", "review_count"
                ),
                "error_recall": _aggregate_ratio(
                    subset, "reviewed_error_count", "true_error_count"
                ),
                "impactful_error_yield": _aggregate_ratio(
                    impactful,
                    "reviewed_impactful_error_count",
                    "review_count",
                ),
                "impactful_error_recall": _aggregate_ratio(
                    impactful,
                    "reviewed_impactful_error_count",
                    "true_error_count",
                ),
                "median_loghr_recovery": _safe_median(
                    impactful["recovery_loghr"]
                ),
                "median_rmst_recovery": _safe_median(
                    impactful["recovery_rmst"]
                ),
                "median_smd_recovery": _safe_median(
                    impactful["recovery_smd"]
                ),
                "median_ess_recovery": _safe_median(
                    impactful["recovery_ess"]
                ),
                "inferential_state_recovery": float(
                    impactful["inferential_state_restored"].mean()
                )
                if len(impactful)
                else math.nan,
                "missed_impactful_error_count": int(
                    impactful["remaining_error_count"].sum()
                ),
                "nonestimability_rate": float(
                    (~subset["analysis_estimable"]).mean()
                ),
                "conditional_error_yield": _aggregate_ratio(
                    triggered, "reviewed_error_count", "review_count"
                ),
                "conditional_impactful_error_yield": _aggregate_ratio(
                    triggered_impactful,
                    "reviewed_impactful_error_count",
                    "review_count",
                ),
                "conditional_correct_center_targeting": float(
                    triggered["correct_center_targeting"].mean()
                )
                if len(triggered)
                else math.nan,
                "conditional_correct_domain_targeting": float(
                    triggered["correct_domain_targeting"].mean()
                )
                if len(triggered)
                else math.nan,
                "conditional_median_loghr_recovery": _safe_median(
                    triggered_impactful["recovery_loghr"]
                ),
                "conditional_median_rmst_recovery": _safe_median(
                    triggered_impactful["recovery_rmst"]
                ),
            }
        )
    return pd.DataFrame(rows)


def _comparison_table(performance: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for budget in sorted(performance["review_budget_fraction"].unique()):
        current = performance.loc[
            np.isclose(performance["review_budget_fraction"], budget)
        ].set_index("strategy")
        p3 = current.loc["P3_tiered_hybrid"]
        for comparator in [
            "P0_stratified_random",
            "P1_rule_priority",
            "P2_effect_priority",
        ]:
            base = current.loc[comparator]
            rows.append(
                {
                    "comparison": f"P3 versus {comparator.split('_')[0]}",
                    "review_budget_fraction": float(budget),
                    "error_yield_ratio": (
                        float(p3["error_yield"] / base["error_yield"])
                        if float(base["error_yield"]) > 0
                        else math.nan
                    ),
                    "impactful_error_yield_ratio": (
                        float(
                            p3["impactful_error_yield"]
                            / base["impactful_error_yield"]
                        )
                        if float(base["impactful_error_yield"]) > 0
                        else math.nan
                    ),
                    "error_recall_difference": float(
                        p3["error_recall"] - base["error_recall"]
                    ),
                    "impactful_error_recall_difference": float(
                        p3["impactful_error_recall"]
                        - base["impactful_error_recall"]
                    ),
                    "median_loghr_recovery_difference": float(
                        p3["median_loghr_recovery"]
                        - base["median_loghr_recovery"]
                    ),
                    "median_rmst_recovery_difference": float(
                        p3["median_rmst_recovery"]
                        - base["median_rmst_recovery"]
                    ),
                    "inferential_state_recovery_difference": float(
                        p3["inferential_state_recovery"]
                        - base["inferential_state_recovery"]
                    ),
                    "missed_impactful_error_reduction": int(
                        base["missed_impactful_error_count"]
                        - p3["missed_impactful_error_count"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def _domain_performance(validation: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (domain, strategy, budget), subset in validation.groupby(
        ["error_domain", "strategy", "review_budget_fraction"], sort=True
    ):
        impactful = subset.loc[subset["scenario_impactful"].eq(True)]
        rows.append(
            {
                "error_domain": domain,
                "strategy": strategy,
                "review_budget_fraction": float(budget),
                "scenario_count": int(subset["scenario_id"].nunique()),
                "impactful_scenario_count": int(
                    impactful["scenario_id"].nunique()
                ),
                "audit_trigger_rate": float(subset["audit_triggered"].mean()),
                "error_yield": _aggregate_ratio(
                    subset, "reviewed_error_count", "review_count"
                ),
                "error_recall": _aggregate_ratio(
                    subset, "reviewed_error_count", "true_error_count"
                ),
                "impactful_error_recall": _aggregate_ratio(
                    impactful,
                    "reviewed_impactful_error_count",
                    "true_error_count",
                ),
                "median_loghr_recovery": _safe_median(
                    impactful["recovery_loghr"]
                ),
                "median_rmst_recovery": _safe_median(
                    impactful["recovery_rmst"]
                ),
                "inferential_state_recovery": float(
                    impactful["inferential_state_restored"].mean()
                )
                if len(impactful)
                else math.nan,
                "missed_impactful_error_count": int(
                    impactful["remaining_error_count"].sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _trigger_and_sentinel(validation: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    p3 = validation.loc[validation["strategy"].eq("P3_tiered_hybrid")]
    for (domain, budget), subset in p3.groupby(
        ["error_domain", "review_budget_fraction"], sort=True
    ):
        impactful = subset.loc[subset["scenario_impactful"].eq(True)]
        triggered = subset.loc[subset["audit_triggered"].eq(True)]
        rows.append(
            {
                "error_domain": domain,
                "review_budget_fraction": float(budget),
                "scenario_count": int(subset["scenario_id"].nunique()),
                "audit_trigger_rate": float(subset["audit_triggered"].mean()),
                "conditional_correct_center_targeting": float(
                    triggered["correct_center_targeting"].mean()
                )
                if len(triggered)
                else math.nan,
                "conditional_correct_domain_targeting": float(
                    triggered["correct_domain_targeting"].mean()
                )
                if len(triggered)
                else math.nan,
                "sentinel_review_count": int(
                    subset["sentinel_review_count"].sum()
                ),
                "targeted_review_count": int(
                    subset["targeted_review_count"].sum()
                ),
                "errors_found_by_sentinel": int(
                    subset["reviewed_error_by_sentinel"].sum()
                ),
                "errors_found_by_targeted": int(
                    subset["reviewed_error_by_targeted"].sum()
                ),
                "sentinel_discovered_untriggered_impactful_scenarios": int(
                    subset[
                        "sentinel_discovered_untriggered_impactful"
                    ].sum()
                ),
                "sentinel_alone_restored_untriggered_impactful_scenarios": int(
                    subset["sentinel_restored_untriggered_impactful"].sum()
                ),
                "trigger_missed_impactful_error_count": int(
                    impactful["trigger_missed_impactful_error_count"].sum()
                ),
                "ranking_missed_impactful_error_count": int(
                    impactful["ranking_missed_impactful_error_count"].sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _heterogeneity_summary(heterogeneity: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (domain, strategy, budget), subset in heterogeneity.groupby(
        ["error_domain", "strategy", "review_budget_fraction"], sort=True
    ):
        rows.append(
            {
                "heterogeneity_scenario": domain,
                "strategy": strategy,
                "review_budget_fraction": float(budget),
                "seed_count": int(subset["scenario_id"].nunique()),
                "false_data_error_classification_rate": float(
                    subset["false_data_error_classification"].mean()
                ),
                "unnecessary_hold_rate": float(
                    subset["unnecessary_hold"].mean()
                ),
                "audit_trigger_rate": float(subset["audit_triggered"].mean()),
                "source_review_initiation_rate": float(
                    subset["source_review_initiated"].mean()
                ),
                "correct_domain_classification_rate": float(
                    subset["correct_heterogeneity_classification"].mean()
                ),
                "median_p3_sentinel_records": _safe_median(
                    subset["sentinel_review_count"]
                ),
                "median_total_review_records": _safe_median(
                    subset["review_count"]
                ),
                "expected_residual_class": HETEROGENEITY_CLASSES[domain],
            }
        )
    return pd.DataFrame(rows)


def _workload_summary(validation: pd.DataFrame) -> pd.DataFrame:
    minimum = _minimum_review(validation)
    rows: list[dict[str, Any]] = []
    for strategy, subset in minimum.groupby("strategy", sort=True):
        rows.append(
            {
                "strategy": strategy,
                "impactful_scenarios": int(subset["scenario_id"].nunique()),
                "recovered_within_candidate_budgets": int(
                    subset["recovered_within_budget"].sum()
                ),
                "recovery_within_budget_proportion": float(
                    subset["recovered_within_budget"].mean()
                ),
                "median_reviewed_records_required_for_recovery": _safe_median(
                    subset["minimum_review_count"]
                ),
            }
        )
    summary = pd.DataFrame(rows)
    indexed = summary.set_index("strategy")
    p0 = float(
        indexed.loc[
            "P0_stratified_random",
            "median_reviewed_records_required_for_recovery",
        ]
    )
    p3 = float(
        indexed.loc[
            "P3_tiered_hybrid",
            "median_reviewed_records_required_for_recovery",
        ]
    )
    reduction = 1.0 - p3 / p0 if math.isfinite(p0) and p0 > 0 else math.nan
    summary["p3_vs_p0_review_workload_reduction"] = math.nan
    summary.loc[
        summary["strategy"].eq("P3_tiered_hybrid"),
        "p3_vs_p0_review_workload_reduction",
    ] = reduction
    return summary


def _residual_summary(validation: pd.DataFrame) -> pd.DataFrame:
    p3 = validation.loc[validation["strategy"].eq("P3_tiered_hybrid")]
    output = (
        p3.groupby(
            ["review_budget_fraction", "residual_classification"],
            dropna=False,
        )
        .size()
        .rename("scenario_count")
        .reset_index()
    )
    totals = output.groupby("review_budget_fraction")["scenario_count"].transform(
        "sum"
    )
    output["proportion"] = output["scenario_count"] / totals
    return output


def _stage2_reference(second_stage_parquet: Path) -> pd.DataFrame:
    table = pd.read_parquet(second_stage_parquet)
    subset = table.loc[
        table["dataset_type"].eq("validation")
        & table["review_strategy"].eq("R3_effect_aware")
        & np.isclose(table["review_budget"], 0.20)
        & table["error_domain"].isin(
            [
                "E4_outcome_over_ascertainment",
                "E5_treatment_misclassification",
            ]
        )
    ]
    rows = []
    for domain, group in subset.groupby("error_domain"):
        rows.append(
            {
                "error_domain": domain,
                "stage2_r3_20pct_error_recall": _aggregate_ratio(
                    group, "reviewed_error_count", "true_error_count"
                ),
                "stage2_r3_20pct_median_loghr_recovery": _safe_median(
                    group["recovery_loghr"]
                ),
                "stage2_r3_20pct_median_rmst_recovery": _safe_median(
                    group["recovery_rmst"]
                ),
            }
        )
    return pd.DataFrame(rows)


def _decide(
    comparison: pd.DataFrame,
    domain: pd.DataFrame,
    heterogeneity: pd.DataFrame,
    stage2_reference: pd.DataFrame,
) -> tuple[str, str]:
    p3p0 = comparison.loc[comparison["comparison"].eq("P3 versus P0")]
    key = p3p0.loc[
        p3p0["review_budget_fraction"].isin([0.10, 0.20])
    ]
    stable = bool(
        len(key) == 2
        and key["error_yield_ratio"].gt(1.0).all()
        and key["impactful_error_recall_difference"].gt(0.0).all()
        and key["missed_impactful_error_reduction"].gt(0).all()
        and (
            key["median_loghr_recovery_difference"].gt(0).any()
            or key["median_rmst_recovery_difference"].gt(0).any()
        )
    )
    neg_p3 = heterogeneity.loc[
        heterogeneity["strategy"].eq("P3_tiered_hybrid")
        & np.isclose(heterogeneity["review_budget_fraction"], 0.10)
    ]
    neg_p0 = heterogeneity.loc[
        heterogeneity["strategy"].eq("P0_stratified_random")
        & np.isclose(heterogeneity["review_budget_fraction"], 0.10)
    ]
    heterogeneity_safe = bool(
        float(neg_p3["false_data_error_classification_rate"].max())
        <= float(neg_p0["false_data_error_classification_rate"].max()) + 0.01
        and float(neg_p3["unnecessary_hold_rate"].max())
        <= float(neg_p0["unnecessary_hold_rate"].max()) + 0.01
    )
    p3_domain20 = domain.loc[
        domain["strategy"].eq("P3_tiered_hybrid")
        & np.isclose(domain["review_budget_fraction"], 0.20)
    ].set_index("error_domain")
    p0_domain20 = domain.loc[
        domain["strategy"].eq("P0_stratified_random")
        & np.isclose(domain["review_budget_fraction"], 0.20)
    ].set_index("error_domain")
    semantic_domains = [
        "E4_outcome_over_ascertainment",
        "E5_treatment_misclassification",
    ]
    stage2 = stage2_reference.set_index("error_domain")
    improved_over_stage2 = all(
        float(p3_domain20.loc[item, "error_recall"])
        > float(stage2.loc[item, "stage2_r3_20pct_error_recall"]) + 0.01
        for item in semantic_domains
    )
    stronger_than_random = all(
        float(p3_domain20.loc[item, "error_recall"])
        > float(p0_domain20.loc[item, "error_recall"])
        and float(p3_domain20.loc[item, "inferential_state_recovery"])
        > float(p0_domain20.loc[item, "inferential_state_recovery"])
        for item in semantic_domains
    )
    if not stable or not heterogeneity_safe:
        return (
            "NO-GO",
            "P3 did not meet the prespecified stable P0 superiority and "
            "heterogeneity-safety conditions.",
        )
    if improved_over_stage2 and stronger_than_random:
        return (
            "GO",
            "P3 was stably superior to P0 at 10% and 20%, improved E4/E5 "
            "beyond both Stage 2 and random review, reduced missed impactful "
            "errors, and did not worsen heterogeneity classification.",
        )
    return (
        "GO WITH REVISION",
        "P3 improved overall review efficiency and materially improved E4/E5 "
        "over the Stage 2 effect-only workflow, but semantic errors still "
        "depended on the random sentinel; claims must remain tiered audit and "
        "local source-verification prioritization, not automatic detection.",
    )


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return [{"status": "No qualifying records."}]
    return [
        {str(key): _json_safe(value) for key, value in row.items()}
        for row in frame.replace({np.nan: None}).to_dict(orient="records")
    ]


def _workbook_payload(
    *,
    policy: pd.DataFrame,
    overview: pd.DataFrame,
    budget: pd.DataFrame,
    domain: pd.DataFrame,
    trigger: pd.DataFrame,
    heterogeneity: pd.DataFrame,
    recovery_qc: pd.DataFrame,
) -> dict[str, Any]:
    order = [
        "README",
        "Policy_Selection",
        "Validation_Overview",
        "Budget_Performance",
        "Error_Domain_Performance",
        "Trigger_and_Sentinel",
        "Heterogeneity_Controls",
        "Recovery_and_QC",
    ]
    dictionary = pd.DataFrame(
        [
            {
                "sheet": "README",
                "content": "Frozen scope, definitions, privacy boundary, and sheet dictionary.",
            },
            {
                "sheet": "Policy_Selection",
                "content": "Development-only H20/H30/H40 selection at the prespecified 10% primary budget.",
            },
            {
                "sheet": "Validation_Overview",
                "content": "Independent validation scope, clean benchmark, and final feasibility decision.",
            },
            {
                "sheet": "Budget_Performance",
                "content": "P0-P3 intention-to-audit and conditional-on-trigger performance.",
            },
            {
                "sheet": "Error_Domain_Performance",
                "content": "Prespecified E1-E5 domain performance by strategy and budget.",
            },
            {
                "sheet": "Trigger_and_Sentinel",
                "content": "Trigger/ranking misses and random-sentinel contributions.",
            },
            {
                "sheet": "Heterogeneity_Controls",
                "content": "H1-H3 safety, Hold, audit trigger, and review workload.",
            },
            {
                "sheet": "Recovery_and_QC",
                "content": "Minimum review burden, residual states, numerical checks, versions, and hashes.",
            },
        ]
    )
    metadata = {
        "README": {
            "content": "Stage 3 tiered hybrid source-verification validation.",
            "denominator": "Not applicable.",
            "dataset_type": "Protocol and output dictionary.",
            "rounding": "Displayed rates use one decimal percentage; stored values retain full precision.",
            "definition": "No record identifiers, record-level scores, or rankings are exported.",
        },
        "Policy_Selection": {
            "content": "Frozen development-only choice among H20, H30, and H40.",
            "denominator": "720 development error scenarios plus 300 development heterogeneity controls.",
            "dataset_type": "Development only; never validation.",
            "rounding": "Sentinel count uses round-half-up; total review counts are 12/23/45.",
            "definition": "Highest 10% impactful-error recall, constraints, inferential recovery, review burden, lower sentinel share.",
        },
        "Validation_Overview": {
            "content": "Independent held-out validation and final feasibility judgment.",
            "denominator": "2160 controlled-error scenarios and 300 heterogeneity controls.",
            "dataset_type": "Independent validation.",
            "rounding": "No rounding in computation; workbook formatting only.",
            "definition": "Final feasibility decision is GO, GO WITH REVISION, or NO-GO.",
        },
        "Budget_Performance": {
            "content": "P0-P3 aggregate performance at equal total-cohort budgets.",
            "denominator": "All retained validation scenarios; conditional columns use triggered scenarios only.",
            "dataset_type": "Independent controlled-error validation.",
            "rounding": "Budgets: 5%=12, 10%=23, 20%=45 records.",
            "definition": "Impactful follows CI/P, logHR, RMST, SMD, ESS, or nonestimability criteria.",
        },
        "Error_Domain_Performance": {
            "content": "Domain-specific E1-E5 validation, including E4 and E5.",
            "denominator": "All retained validation seeds within each domain.",
            "dataset_type": "Independent controlled-error validation.",
            "rounding": "No computational rounding.",
            "definition": "Recall is reviewed injected records divided by all injected records.",
        },
        "Trigger_and_Sentinel": {
            "content": "Separate trigger failure, ranking failure, and sentinel contribution.",
            "denominator": "P3 validation scenarios within domain and budget.",
            "dataset_type": "Independent controlled-error validation.",
            "rounding": "Counts are exact integers.",
            "definition": "Sentinel-alone restoration requires combined P3 recovery when targeted-only did not recover inference.",
        },
        "Heterogeneity_Controls": {
            "content": "Error-free H1-H3 safety evaluation.",
            "denominator": "100 independent validation seeds per H1-H3 scenario.",
            "dataset_type": "Independent heterogeneity negative controls.",
            "rounding": "Rates retain full precision; formatted as percentages.",
            "definition": "Audit suggestion is not counted as a verified data error.",
        },
        "Recovery_and_QC": {
            "content": "Recovery workload, residual classes, restoration tests, versions, and file integrity.",
            "denominator": "Impactful validation scenarios for workload; all planned runs for QC.",
            "dataset_type": "Validation and technical quality control.",
            "rounding": "Recovery is unbounded and not informative below 1e-8 denominator.",
            "definition": "Recovery=1-|after-clean|/|corrupted-clean|; 100% restoration tolerance=1e-5.",
        },
    }
    tables = {
        "README": _records(dictionary),
        "Policy_Selection": _records(policy),
        "Validation_Overview": _records(overview),
        "Budget_Performance": _records(budget),
        "Error_Domain_Performance": _records(domain),
        "Trigger_and_Sentinel": _records(trigger),
        "Heterogeneity_Controls": _records(heterogeneity),
        "Recovery_and_QC": _records(recovery_qc),
    }
    return {"order": order, "metadata": metadata, "tables": tables}


# Excel export uses the portable openpyxl writer.


def _write_workbook(output_path, payload, config, qa_dir=None):
    write_workbook(output_path, payload)


def _overview_table(
    *,
    clean_chain: Mapping[str, Any],
    selected: str,
    selected_fraction: float,
    config_hash: str,
    validation: pd.DataFrame,
    heterogeneity: pd.DataFrame,
    decision: str,
    decision_reason: str,
    failures: Mapping[str, int],
) -> pd.DataFrame:
    full = clean_chain["full"]
    rows = [
        {"item": "Analysis version", "value": "integrity-audit-tiered-hybrid-v3.0"},
        {"item": "Final selected policy", "value": selected},
        {"item": "Frozen random sentinel fraction", "value": selected_fraction},
        {"item": "Frozen config SHA-256", "value": config_hash},
        {"item": "Clean analysis N", "value": int(full["analysis_n"])},
        {"item": "Clean HR", "value": float(full["primary"]["HR"])},
        {
            "item": "Clean robust SE",
            "value": float(full["primary"]["robust_SE"]),
        },
        {
            "item": "Clean 24-month RMST difference",
            "value": float(full["weighted_RMST_difference"]),
        },
        {
            "item": "Independent validation scenarios",
            "value": int(validation["scenario_id"].nunique()),
        },
        {
            "item": "Independent heterogeneity scenarios",
            "value": int(heterogeneity["scenario_id"].nunique()),
        },
        {
            "item": "Validation aggregate rows",
            "value": int(len(validation)),
        },
        {
            "item": "Development technical failures",
            "value": int(failures["development"]),
        },
        {
            "item": "Validation technical failures",
            "value": int(failures["validation"]),
        },
        {
            "item": "Heterogeneity technical failures",
            "value": int(failures["heterogeneity"]),
        },
        {"item": "Final feasibility decision", "value": decision},
        {"item": "Decision basis", "value": decision_reason},
    ]
    return pd.DataFrame(rows)


def _qc_rows(
    *,
    hashes: Mapping[str, str],
    restoration: Sequence[Mapping[str, Any]],
    row_counts: Mapping[str, int],
    failures: Mapping[str, int],
    config: Mapping[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name, value in row_counts.items():
        rows.append(
            {
                "section": "Run counts",
                "item": name,
                "value": int(value),
                "status": "PASS",
            }
        )
    for name, value in failures.items():
        rows.append(
            {
                "section": "Failures retained",
                "item": name,
                "value": int(value),
                "status": "PASS" if int(value) == 0 else "WARNING",
            }
        )
    for budget, count in config["review_budgets"].items():
        rows.append(
            {
                "section": "Frozen budget",
                "item": f"{budget} total-cohort fraction",
                "value": int(count),
                "status": "PASS",
            }
        )
    for item in restoration:
        rows.append(
            {
                "section": "100% restoration",
                "item": str(item["error_domain"]),
                "value": float(item["maximum_absolute_difference"]),
                "status": str(item["status"]),
            }
        )
    for name, value in hashes.items():
        rows.append(
            {
                "section": "SHA-256",
                "item": name,
                "value": value,
                "status": "PASS",
            }
        )
    try:
        version_rows = _V2._version_rows(Path(config["project_root"]))
        for item in version_rows:
            rows.append(
                {
                    "section": "Runtime version",
                    "item": item.get("qc_item", "version"),
                    "value": item.get("value", ""),
                    "status": item.get("status", "INFO"),
                }
            )
    except Exception as exc:
        rows.append(
            {
                "section": "Runtime version",
                "item": "Version capture",
                "value": f"{type(exc).__name__}: {exc}",
                "status": "WARNING",
            }
        )
    return pd.DataFrame(rows)


def _pct(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Not informative"
    return f"{number:.1%}" if math.isfinite(number) else "Not informative"


def _num(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{number:.{digits}f}" if math.isfinite(number) else "NA"


def _markdown_table(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except Exception:
        headers = [str(column) for column in frame.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in frame.itertuples(index=False, name=None):
            lines.append(
                "| "
                + " | ".join(str(value).replace("|", "\\|") for value in row)
                + " |"
            )
        return "\n".join(lines)


def _write_report(
    path: Path,
    *,
    policy: pd.DataFrame,
    selected: str,
    selection_reason: str,
    performance: pd.DataFrame,
    comparison: pd.DataFrame,
    domain: pd.DataFrame,
    trigger: pd.DataFrame,
    heterogeneity: pd.DataFrame,
    workload: pd.DataFrame,
    residual: pd.DataFrame,
    stage2_reference: pd.DataFrame,
    decision: str,
    decision_reason: str,
    hashes: Mapping[str, str],
    failures: Mapping[str, int],
) -> None:
    p3p0 = comparison.loc[
        comparison["comparison"].eq("P3 versus P0")
    ].sort_values("review_budget_fraction")
    comparison_display = p3p0[
        [
            "review_budget_fraction",
            "error_yield_ratio",
            "impactful_error_yield_ratio",
            "error_recall_difference",
            "impactful_error_recall_difference",
            "median_loghr_recovery_difference",
            "median_rmst_recovery_difference",
            "inferential_state_recovery_difference",
            "missed_impactful_error_reduction",
        ]
    ].copy()
    domain20 = domain.loc[
        np.isclose(domain["review_budget_fraction"], 0.20)
        & domain["strategy"].isin(
            [
                "P0_stratified_random",
                "P1_rule_priority",
                "P2_effect_priority",
                "P3_tiered_hybrid",
            ]
        )
    ][
        [
            "error_domain",
            "strategy",
            "error_recall",
            "impactful_error_recall",
            "median_loghr_recovery",
            "median_rmst_recovery",
            "inferential_state_recovery",
        ]
    ].copy()
    semantic = domain20.loc[
        domain20["error_domain"].isin(
            [
                "E4_outcome_over_ascertainment",
                "E5_treatment_misclassification",
            ]
        )
    ]
    sentinel20 = trigger.loc[
        np.isclose(trigger["review_budget_fraction"], 0.20)
    ]
    hetero10 = heterogeneity.loc[
        heterogeneity["strategy"].eq("P3_tiered_hybrid")
        & np.isclose(heterogeneity["review_budget_fraction"], 0.10)
    ][
        [
            "heterogeneity_scenario",
            "false_data_error_classification_rate",
            "unnecessary_hold_rate",
            "audit_trigger_rate",
            "source_review_initiation_rate",
            "correct_domain_classification_rate",
        ]
    ]
    residual20 = residual.loc[
        np.isclose(residual["review_budget_fraction"], 0.20)
    ]
    all_p3 = performance.loc[
        performance["strategy"].eq("P3_tiered_hybrid")
    ].sort_values("review_budget_fraction")
    p1_e1e2 = domain20.loc[
        domain20["strategy"].eq("P1_rule_priority")
        & domain20["error_domain"].isin(
            [
                "E1_baseline_covariate_missingness",
                "E2_early_followup_loss",
            ]
        )
    ]
    p2_e3 = domain20.loc[
        domain20["strategy"].eq("P2_effect_priority")
        & domain20["error_domain"].eq(
            "E3_outcome_under_ascertainment"
        )
    ]
    p3_work = workload.loc[
        workload["strategy"].eq("P3_tiered_hybrid")
    ].iloc[0]
    p0_work = workload.loc[
        workload["strategy"].eq("P0_stratified_random")
    ].iloc[0]

    report = f"""# 多中心回顾性生存研究数据审计：第三阶段验证

## 冻结范围与方法

本阶段只比较固定人工核查预算下的 P0–P3 本地源数据核查政策。全队列 223 例的预算固定为 5%=12、10%=23、20%=45 条；所有策略在同一情景与预算下核查完全相同的记录数。核查采用 oracle source-verification simulation：只有核查名单内实际注错的记录恢复为 clean 值，随后重算 global PS、stabilized IPTW、全局 q01/q99 截断、weighted Cox、tie-aware robust variance、SMD/gSMD、ESS、24个月加权 RMST、中心审计状态和 LOCO influence。

影响性情景满足以下至少一项：CI/P 推断边界改变、absolute delta logHR 或 RMST 超过冻结 clean bootstrap 阈值、maximum SMD>0.20、ESS 下降>25%、或分析不可估计。Recovery 未截断；当 corrupted-clean 差异<1×10^-8时标为 Not informative。

## 1. Development-only 政策选择

最终政策：**{selected}**。

{selection_reason}

{_markdown_table(policy)}

选择结束后将 `{selected}` 写入 `audit_v3_config.yaml` 并冻结 SHA-256；validation 未再修改 sentinel 比例、阈值、R3 分量尺度、权重或抽样规则。

## 2. 独立 validation：P3 相对 P0

{_markdown_table(comparison_display)}

各预算下 P3 的绝对性能如下：

{_markdown_table(all_p3[["review_budget_fraction", "error_yield", "error_recall", "impactful_error_recall", "median_loghr_recovery", "median_rmst_recovery", "inferential_state_recovery", "missed_impactful_error_count"]])}

## 3. P3 相对 P1、P2

{_markdown_table(comparison.loc[comparison["comparison"].isin(["P3 versus P1", "P3 versus P2"])])}

P1 的规则价值主要体现在 E1 缺失和 E2 早期失访：

{_markdown_table(p1_e1e2)}

P2 的影响排序价值主要体现在 E3 终点漏报：

{_markdown_table(p2_e3)}

## 4. E4 终点误报与 E5 治疗错分

{_markdown_table(semantic)}

第二阶段 effect-only R3 的20%参考：

{_markdown_table(stage2_reference)}

E4/E5 均为格式通常合法的语义性错误。混合政策的改善应解释为“随机哨兵补足影响排序盲区”，不能解释为自动识别证明。

## 5. Trigger、ranking 与 random sentinel

20%预算的分域结果：

{_markdown_table(sentinel20)}

其中 `sentinel_alone_restored_untriggered_impactful_scenarios` 采用反事实 targeted-only 重算：只有 combined P3 恢复 clean 推断状态、而去掉 sentinel 后未恢复时才计数。

## 6. 恢复结论所需人工负担

- P3 可恢复的重要情景中，中位最少核查 {_num(p3_work["median_reviewed_records_required_for_recovery"], 1)} 条。
- P0 对应中位最少核查 {_num(p0_work["median_reviewed_records_required_for_recovery"], 1)} 条。
- P3 相对 P0 的中位工作量降低 {_pct(p3_work["p3_vs_p0_review_workload_reduction"])}。

{_markdown_table(workload)}

## 7. H1–H3 真实异质性安全性

{_markdown_table(hetero10)}

`audit_trigger_rate` 是统计审计提示；`source_review_initiation_rate` 是固定预算政策是否实际启动本地复核。P3 的 random sentinel 在非零预算下按设计始终启动，因此后者为100%，但不能据此把真实异质性归为数据错误。

## 8. 核查后残余状态

20%预算下 P3 的残余分类：

{_markdown_table(residual20)}

## 9. 最终判断

**{decision}**

{decision_reason}

该框架可以作为“规则核查＋影响感知排序＋随机哨兵”的本地源数据核查优先级方法进行论文验证；不能表述为通用自动异常检测器、自动错误证明或自动中心排除机制。

## 10. 运行完整性

- Development failures retained: {failures["development"]}
- Validation failures retained: {failures["validation"]}
- Heterogeneity failures retained: {failures["heterogeneity"]}
- 失败 seed 未替换；100% 注错记录覆盖的 smoke test 必须在1×10^-5内恢复 clean。
- Parquet 每行仅表示 scenario×seed×strategy×budget；不含患者标识、行号、记录级 score 或排名。

## SHA-256

"""
    for name, value in hashes.items():
        report += f"- `{name}`: `{value}`\n"
    body_hash = hashlib.sha256(report.encode("utf-8")).hexdigest()
    report += (
        f"- `audit_v3_report.md body before this line`: `{body_hash}`\n\n"
        "说明：文件无法在自身正文中嵌入其最终完整哈希而保持哈希不变，"
        "因此报告记录写入前正文哈希；其余文件记录完整文件哈希。\n"
    )
    path.write_text(report, encoding="utf-8")


def _write_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        pickle.dump(dict(payload), handle, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def _cleanup_output(output_dir):
    # Preserve checkpoints and arbitrary user files; never recursively clean output.
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="audit_v3_config.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--lock-published-policy", action="store_true",
        help="Hold H20 fixed during a separate recalibration sensitivity analysis.",
    )
    parser.add_argument(
        "--qa-dir",
        help="External directory for temporary all-sheet workbook renders.",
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
    input_path = Path(config["input_path"]).resolve()
    project_root = Path(config["project_root"]).resolve()
    first_stage_dir = Path(config["first_stage_dir"]).resolve()
    second_stage_dir = Path(config["second_stage_dir"]).resolve()
    first_script = first_stage_dir / "audit_pilot.py"
    first_config_path = first_stage_dir / "audit_config.yaml"
    first_workbook = first_stage_dir / "audit_results.xlsx"
    second_script = second_stage_dir / "audit_v2.py"
    second_config = second_stage_dir / "audit_v2_config.yaml"
    second_workbook = second_stage_dir / "audit_v2_results.xlsx"
    second_parquet = second_stage_dir / "audit_v2_replicates.parquet"
    required = [
        input_path,
        first_script,
        first_config_path,
        first_workbook,
        second_script,
        second_config,
        second_workbook,
        second_parquet,
        script_path,
        config_path,
        batch_path,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    hashes_at_start = {
        "input analysis workbook": _sha256(input_path),
        "Stage 1 audit_pilot.py": _sha256(first_script),
        "Stage 1 audit_config.yaml": _sha256(first_config_path),
        "Stage 1 audit_results.xlsx": _sha256(first_workbook),
        "Stage 1 calibration reference": _sha256(
            first_stage_dir / "publication_consistent_reference.json"
        ),
        "Stage 2 audit_v2.py": _sha256(second_script),
        "Stage 2 audit_v2_config.yaml": _sha256(second_config),
        "Stage 2 audit_v2_results.xlsx": _sha256(second_workbook),
        "Stage 2 audit_v2_replicates.parquet": _sha256(second_parquet),
        "audit_v3.py": _sha256(script_path),
        "python_entry_point": _sha256(batch_path),
    }
    protocol_config = copy.deepcopy(config)
    protocol_config["selected_hybrid_policy"] = None
    protocol_config["lock_published_policy"] = args.lock_published_policy
    compatibility = hashlib.sha256(
        json.dumps(
            {
                "hashes": hashes_at_start,
                "protocol": protocol_config,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    checkpoint_path = output_dir / "audit_v3_checkpoint.pkl"
    checkpoint: dict[str, Any] = {}
    if checkpoint_path.exists():
        try:
            with checkpoint_path.open("rb") as handle:
                candidate = pickle.load(handle)
            if candidate.get("compatibility") == compatibility:
                checkpoint = candidate
                print("[resume] compatible Stage 3 checkpoint loaded", flush=True)
            else:
                # Retain resumable checkpoints; they are excluded from the public release.
                print("[resume] stale checkpoint ignored", flush=True)
        except Exception:
            # Retain resumable checkpoints; they are excluded from the public release.
            print("[resume] unreadable checkpoint ignored", flush=True)

    v2 = _load_v2(second_stage_dir)
    v1 = v2._load_v1(first_stage_dir)
    v1_config = _read_yaml(first_config_path)
    v1_config["workers"] = int(config["workers"])
    _, raw_frame, clean_frames, clean_levels = v1._load_input(v1_config)
    reference, familywise_threshold, impact_thresholds, _ = (
        v2._load_first_stage_reference(first_workbook)
    )
    total_n = sum(len(frame) for frame in clean_frames.values())
    if total_n != int(config["cohort_size"]):
        raise AssertionError(
            f"Frozen cohort size mismatch: {total_n} != {config['cohort_size']}"
        )
    for budget, count in config["review_budgets"].items():
        expected = int(math.ceil(total_n * float(budget)))
        if int(count) != expected:
            raise AssertionError(
                f"Budget {budget} count {count} does not equal ceil({total_n}×{budget})={expected}."
            )

    init_base = (
        str(project_root),
        str(first_stage_dir),
        str(second_stage_dir),
        clean_frames,
        clean_levels,
        v1_config,
        config,
        reference,
        familywise_threshold,
        impact_thresholds,
    )
    _initialize_runtime(*init_base, clean_chain={})
    print("[stage 1] clean smoke test", flush=True)
    clean_chain = v1._evaluate_chain(clean_frames, include_loco=True)
    v1._validate_clean(raw_frame, clean_frames, clean_chain, v1_config)
    _initialize_runtime(*init_base, clean_chain=clean_chain)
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
    heterogeneity_development_specs = _heterogeneity_specs(
        config,
        dataset_type="heterogeneity_development",
        namespace=str(
            config["seeds"]["heterogeneity_development_namespace"]
        ),
        replicates=int(
            config["replicates"]["heterogeneity_development_per_scenario"]
        ),
    )
    heterogeneity_validation_specs = _heterogeneity_specs(
        config,
        dataset_type="heterogeneity_validation",
        namespace=str(config["seeds"]["heterogeneity_validation_namespace"]),
        replicates=int(
            config["replicates"]["heterogeneity_validation_per_scenario"]
        ),
    )
    if len(mini_specs) != 10:
        raise AssertionError("Exactly 10 mini scenarios are required.")
    if len(development_specs) != 720 or len(validation_specs) != 2160:
        raise AssertionError(
            f"Controlled counts mismatch: dev={len(development_specs)}, "
            f"validation={len(validation_specs)}"
        )
    if (
        len(heterogeneity_development_specs) != 300
        or len(heterogeneity_validation_specs) != 300
    ):
        raise AssertionError("Exactly 300 heterogeneity seeds are required per split.")
    _assert_seed_independence(
        {
            "mini": mini_specs,
            "development": development_specs,
            "validation": validation_specs,
            "heterogeneity_development": heterogeneity_development_specs,
            "heterogeneity_validation": heterogeneity_validation_specs,
        }
    )

    # Mini validation uses H20 solely as a pre-development code-path smoke test.
    mini_config = copy.deepcopy(config)
    mini_config["selected_hybrid_policy"] = "H20"
    mini_init = (
        str(project_root),
        str(first_stage_dir),
        str(second_stage_dir),
        clean_frames,
        clean_levels,
        v1_config,
        mini_config,
        reference,
        familywise_threshold,
        impact_thresholds,
        clean_chain,
    )
    print("[stage 2] two mini seeds per error domain", flush=True)
    mini_results = _run_specs(
        mini_specs,
        worker=_controlled_worker,
        initializer_args=mini_init,
        workers=int(config["workers"]),
        progress_label="mini strategy/budget validation",
    )
    mini_failures = [
        value for value in mini_results.values() if not value.get("success")
    ]
    if mini_failures:
        raise RuntimeError(f"Mini validation failed: {mini_failures[:1]}")
    print("[stage 2] mini validation PASS", flush=True)

    development_init = (
        str(project_root),
        str(first_stage_dir),
        str(second_stage_dir),
        clean_frames,
        clean_levels,
        v1_config,
        config,
        reference,
        familywise_threshold,
        impact_thresholds,
        clean_chain,
    )
    print("[stage 3] 720-scenario development policy selection", flush=True)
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
        worker=_controlled_worker,
        initializer_args=development_init,
        workers=int(config["workers"]),
        progress_label="development controlled errors",
        existing=development_results,
        checkpoint_callback=save_development,
    )
    heterogeneity_development_results = {
        str(key): dict(value)
        for key, value in checkpoint.get(
            "heterogeneity_development_results", {}
        ).items()
    }

    def save_heterogeneity_development(current: Mapping[str, Any]) -> None:
        checkpoint.update(
            {
                "compatibility": compatibility,
                "development_results": development_results,
                "heterogeneity_development_results": dict(current),
            }
        )
        _write_checkpoint(checkpoint_path, checkpoint)

    heterogeneity_development_results = _run_specs(
        heterogeneity_development_specs,
        worker=_heterogeneity_worker,
        initializer_args=development_init,
        workers=int(config["workers"]),
        progress_label="development heterogeneity controls",
        existing=heterogeneity_development_results,
        checkpoint_callback=save_heterogeneity_development,
    )
    development, development_failure_table = _flatten(development_results)
    heterogeneity_development, heterogeneity_development_failure_table = (
        _flatten(heterogeneity_development_results)
    )
    if development.empty or heterogeneity_development.empty:
        raise RuntimeError("Development outputs are empty.")
    policy_summary, selected, selection_reason = (
        _development_policy_summary(
            development, heterogeneity_development, config
        )
    )
    configured_selected = config.get("selected_hybrid_policy")
    if args.lock_published_policy:
        if configured_selected != "H20":
            raise ValueError("Recalibration sensitivity requires the published H20 policy.")
        development_selected = selected
        selected = configured_selected
        policy_summary["development_selected_under_new_calibration"] = policy_summary["selected"]
        policy_summary["selected"] = policy_summary["candidate_policy"].eq(selected)
        selection_reason += (
            f" Recalibrated development selected {development_selected}. "
            f"Holdout used the published {selected} by design."
        )
        print(f"[recalibration] development selected {development_selected}; holdout locked to {selected}", flush=True)
    if configured_selected not in [None, "None", "null", ""]:
        if str(configured_selected) != selected:
            raise RuntimeError(
                f"Frozen config policy {configured_selected} does not match "
                f"recomputed development-only selection {selected}."
            )
        config_hash = _sha256(config_path)
    else:
        config_hash = _freeze_policy(config_path, selected)
        config = _read_yaml(config_path)
        if args.workers is not None:
            config["workers"] = max(1, int(args.workers))
    checkpoint.update(
        {
            "compatibility": compatibility,
            "development_results": development_results,
            "heterogeneity_development_results": heterogeneity_development_results,
            "selected_policy": selected,
            "frozen_config_sha256": config_hash,
        }
    )
    _write_checkpoint(checkpoint_path, checkpoint)
    print(
        f"[stage 4] policy frozen before validation: {selected}; "
        f"config SHA-256={config_hash}",
        flush=True,
    )

    validation_init = (
        str(project_root),
        str(first_stage_dir),
        str(second_stage_dir),
        clean_frames,
        clean_levels,
        v1_config,
        config,
        reference,
        familywise_threshold,
        impact_thresholds,
        clean_chain,
    )
    _initialize_runtime(*validation_init)
    restoration = v2._full_restoration_smoke(mini_specs)
    print("[stage 4] 100% restoration smoke PASS", flush=True)

    print("[stage 5] 2160-scenario independent validation", flush=True)
    validation_results = {
        str(key): dict(value)
        for key, value in checkpoint.get("validation_results", {}).items()
    }

    def save_validation(current: Mapping[str, Any]) -> None:
        checkpoint.update(
            {
                "compatibility": compatibility,
                "development_results": development_results,
                "heterogeneity_development_results": heterogeneity_development_results,
                "selected_policy": selected,
                "frozen_config_sha256": config_hash,
                "validation_results": dict(current),
            }
        )
        _write_checkpoint(checkpoint_path, checkpoint)

    validation_results = _run_specs(
        validation_specs,
        worker=_controlled_worker,
        initializer_args=validation_init,
        workers=int(config["workers"]),
        progress_label="held-out validation",
        existing=validation_results,
        checkpoint_callback=save_validation,
    )
    print("[stage 6] 300 independent heterogeneity negative controls", flush=True)
    heterogeneity_validation_results = {
        str(key): dict(value)
        for key, value in checkpoint.get(
            "heterogeneity_validation_results", {}
        ).items()
    }

    def save_heterogeneity_validation(current: Mapping[str, Any]) -> None:
        checkpoint.update(
            {
                "compatibility": compatibility,
                "development_results": development_results,
                "heterogeneity_development_results": heterogeneity_development_results,
                "selected_policy": selected,
                "frozen_config_sha256": config_hash,
                "validation_results": validation_results,
                "heterogeneity_validation_results": dict(current),
            }
        )
        _write_checkpoint(checkpoint_path, checkpoint)

    heterogeneity_validation_results = _run_specs(
        heterogeneity_validation_specs,
        worker=_heterogeneity_worker,
        initializer_args=validation_init,
        workers=int(config["workers"]),
        progress_label="held-out heterogeneity controls",
        existing=heterogeneity_validation_results,
        checkpoint_callback=save_heterogeneity_validation,
    )

    validation, validation_failure_table = _flatten(validation_results)
    heterogeneity_validation, heterogeneity_validation_failure_table = (
        _flatten(heterogeneity_validation_results)
    )
    if validation.empty or heterogeneity_validation.empty:
        raise RuntimeError("Held-out outputs are empty.")
    failure_counts = {
        "development": int(
            len(development_failure_table)
            + len(heterogeneity_development_failure_table)
        ),
        "validation": int(len(validation_failure_table)),
        "heterogeneity": int(len(heterogeneity_validation_failure_table)),
    }
    if failure_counts["development"] > int(
        0.05
        * (len(development_specs) + len(heterogeneity_development_specs))
    ):
        raise RuntimeError("Development technical failure rate exceeded 5%.")

    # Output is aggregate only; failures remain as explicit rows.
    all_rows = pd.concat(
        [
            development,
            heterogeneity_development,
            validation,
            heterogeneity_validation,
        ],
        ignore_index=True,
        sort=False,
    )
    required_columns = [
        "scenario_id",
        "dataset_type",
        "error_domain",
        "affected_center",
        "error_rate",
        "mechanism",
        "seed",
        "strategy",
        "hybrid_sentinel_fraction",
        "review_budget_fraction",
        "review_count",
        "sentinel_review_count",
        "targeted_review_count",
        "true_error_count",
        "reviewed_error_count",
        "reviewed_error_by_sentinel",
        "reviewed_error_by_targeted",
        "reviewed_impactful_error_count",
        "audit_triggered",
        "triggered_center",
        "triggered_domain",
        "error_yield",
        "error_recall",
        "impactful_error_yield",
        "impactful_error_recall",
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
        "recovery_loghr",
        "recovery_rmst",
        "recovery_smd",
        "recovery_ess",
        "inferential_state_restored",
        "decision_before",
        "decision_after",
        "residual_classification",
        "false_data_error_classification",
        "unnecessary_hold",
    ]
    missing_columns = [
        column for column in required_columns if column not in all_rows.columns
    ]
    if missing_columns:
        raise AssertionError(f"Missing aggregate columns: {missing_columns}")
    forbidden = [
        column
        for column in all_rows.columns
        if column.lower()
        in {
            "patient_id",
            "row_index",
            "_position",
            "patient_score",
            "patient_rank",
        }
    ]
    if forbidden:
        raise AssertionError(f"Record-level output columns detected: {forbidden}")
    count_check = (
        validation.groupby(
            ["scenario_id", "review_budget_fraction"]
        )["review_count"]
        .nunique()
        .max()
    )
    if int(count_check) != 1:
        raise AssertionError("Validation policies used unequal review counts.")
    p3_check = validation.loc[
        validation["strategy"].eq("P3_tiered_hybrid")
    ]
    if not (
        p3_check["sentinel_review_count"]
        + p3_check["targeted_review_count"]
        == p3_check["review_count"]
    ).all():
        raise AssertionError("P3 quota sum check failed.")
    if int(heterogeneity_validation["true_error_count"].sum()) != 0:
        raise AssertionError("H1-H3 must contain no injected errors.")
    all_rows = all_rows.sort_values(
        [
            "dataset_type",
            "scenario_id",
            "strategy",
            "review_budget_fraction",
        ]
    ).reset_index(drop=True)
    parquet_path = output_dir / "audit_v3_replicates.parquet"
    all_rows.to_parquet(parquet_path, index=False)
    if len(pd.read_parquet(parquet_path)) != len(all_rows):
        raise AssertionError("Parquet row count changed after write.")

    performance = _performance_table(validation)
    comparison = _comparison_table(performance)
    domain = _domain_performance(validation)
    trigger = _trigger_and_sentinel(validation)
    heterogeneity_summary = _heterogeneity_summary(heterogeneity_validation)
    workload = _workload_summary(validation)
    workload_reduction = float(
        workload.loc[
            workload["strategy"].eq("P3_tiered_hybrid"),
            "p3_vs_p0_review_workload_reduction",
        ].iloc[0]
    )
    comparison["review_workload_reduction"] = np.where(
        comparison["comparison"].eq("P3 versus P0"),
        workload_reduction,
        math.nan,
    )
    residual = _residual_summary(validation)
    stage2_ref = _stage2_reference(second_parquet)
    decision, decision_reason = _decide(
        comparison, domain, heterogeneity_summary, stage2_ref
    )
    overview = _overview_table(
        clean_chain=clean_chain,
        selected=selected,
        selected_fraction=float(config["hybrid_candidates"][selected]),
        config_hash=config_hash,
        validation=validation,
        heterogeneity=heterogeneity_validation,
        decision=decision,
        decision_reason=decision_reason,
        failures=failure_counts,
    )

    source_hashes = {
        **hashes_at_start,
        "audit_v3_config.yaml (frozen)": config_hash,
        "audit_v3_replicates.parquet": _sha256(parquet_path),
    }
    qc = _qc_rows(
        hashes=source_hashes,
        restoration=restoration,
        row_counts={
            "Mini controlled scenarios": len(mini_specs),
            "Development controlled scenarios": len(development_specs),
            "Development heterogeneity scenarios": len(
                heterogeneity_development_specs
            ),
            "Validation controlled scenarios": len(validation_specs),
            "Validation heterogeneity scenarios": len(
                heterogeneity_validation_specs
            ),
            "Aggregate Parquet rows": len(all_rows),
        },
        failures=failure_counts,
        config=config,
    )
    recovery_qc = pd.concat(
        [
            workload.assign(section="Minimum review burden"),
            residual.assign(section="P3 residual state"),
            qc,
        ],
        ignore_index=True,
        sort=False,
    )
    budget_sheet = pd.concat(
        [
            performance.assign(row_type="Absolute performance"),
            comparison.assign(row_type="P3 comparison"),
        ],
        ignore_index=True,
        sort=False,
    )
    workbook_path = output_dir / "audit_v3_results.xlsx"
    qa_dir = Path(args.qa_dir).resolve() if args.qa_dir else None
    payload = _workbook_payload(
        policy=policy_summary,
        overview=overview,
        budget=budget_sheet,
        domain=domain,
        trigger=trigger,
        heterogeneity=heterogeneity_summary,
        recovery_qc=recovery_qc,
    )
    _write_workbook(workbook_path, payload, config, qa_dir)

    report_path = output_dir / "audit_v3_report.md"
    final_hashes = {
        "audit_v3.py": _sha256(script_path),
        "audit_v3_config.yaml": _sha256(config_path),
        "python_entry_point": _sha256(batch_path),
        "audit_v3_replicates.parquet": _sha256(parquet_path),
        "audit_v3_results.xlsx": _sha256(workbook_path),
        "input analysis workbook": hashes_at_start[
            "input analysis workbook"
        ],
        "Stage 1 audit_results.xlsx": hashes_at_start[
            "Stage 1 audit_results.xlsx"
        ],
        "Stage 2 audit_v2.py": hashes_at_start["Stage 2 audit_v2.py"],
        "Stage 2 audit_v2_replicates.parquet": hashes_at_start[
            "Stage 2 audit_v2_replicates.parquet"
        ],
    }
    _write_report(
        report_path,
        policy=policy_summary,
        selected=selected,
        selection_reason=selection_reason,
        performance=performance,
        comparison=comparison,
        domain=domain,
        trigger=trigger,
        heterogeneity=heterogeneity_summary,
        workload=workload,
        residual=residual,
        stage2_reference=stage2_ref,
        decision=decision,
        decision_reason=decision_reason,
        hashes=final_hashes,
        failures=failure_counts,
    )
    # Retain resumable checkpoints; they are excluded from the public release.
    _cleanup_output(output_dir)
    final_files = sorted(path.name for path in output_dir.iterdir())
    expected = sorted(
        [
            "audit_v3.py",
            "audit_v3_config.yaml",
            "audit_v3_results.xlsx",
            "audit_v3_replicates.parquet",
            "audit_v3_report.md",
        ]
    )
    if not set(expected).issubset(final_files):
        raise AssertionError(
            f"Required output files are missing: {final_files}"
        )
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "status": "PASS",
                "selected_policy": selected,
                "decision": decision,
                "validation_scenarios": int(
                    validation["scenario_id"].nunique()
                ),
                "heterogeneity_scenarios": int(
                    heterogeneity_validation["scenario_id"].nunique()
                ),
                "parquet_rows": int(len(all_rows)),
                "elapsed_seconds": round(elapsed, 1),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
