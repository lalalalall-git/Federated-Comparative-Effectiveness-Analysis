"""Build center-specific bootstrap influence envelopes for integrity auditing."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from client.data_quality import center_quality_features  # noqa: E402
from evaluation.data_integrity_stress_test import (  # noqa: E402
    _load_center_frames,
    evaluate_center_frames,
)
from evaluation.metrics import load_experiment_config  # noqa: E402


METRIC_DIMENSIONS = {
    "cox_influence": ["LOCO_delta_logHR"],
    "rmst_influence": ["LOCO_delta_weighted_RMST"],
    "event": ["event_rate", "event_adc_rate", "event_chemo_rate"],
    "treatment": ["adc_share"],
    "followup": ["followup_mean_months", "followup_median_months"],
    "weight": ["local_weight_q99", "local_weight_max"],
    "balance": ["LOCO_delta_max_SMD_after_IPTW"],
}
METRIC_NAMES = [
    metric for metrics in METRIC_DIMENSIONS.values() for metric in metrics
]


def _resample_centers(
    clean_frames: Mapping[str, pd.DataFrame],
    *,
    seed: int,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    output = {}
    for center_id, frame in clean_frames.items():
        indices = rng.integers(0, len(frame), size=len(frame))
        output[center_id] = frame.iloc[indices].reset_index(drop=True).copy()
    return output


def _center_metric_rows(
    frames: Mapping[str, pd.DataFrame],
    full_result: Mapping[str, Any],
    loco_results: Mapping[str, Mapping[str, Any]],
    columns: Mapping[str, str],
    *,
    bootstrap_id: int,
    seed: int,
) -> list[dict[str, Any]]:
    features = center_quality_features(frames, columns)
    weight_summaries = full_result["center_weight_summaries"]
    rows = []
    for center_id in sorted(frames):
        feature = features[center_id]
        weight = weight_summaries[center_id]
        rows.append(
            {
                "bootstrap_id": bootstrap_id,
                "seed": seed,
                "center_id": center_id,
                "LOCO_delta_logHR": (
                    float(loco_results[center_id]["primary"]["logHR"])
                    - float(full_result["primary"]["logHR"])
                ),
                "LOCO_delta_weighted_RMST": (
                    float(
                        loco_results[center_id][
                            "weighted_RMST_difference"
                        ]
                    )
                    - float(full_result["weighted_RMST_difference"])
                ),
                "event_rate": float(feature["event_rate"]),
                "event_adc_rate": float(feature["event_adc_rate"]),
                "event_chemo_rate": float(feature["event_chemo_rate"]),
                "adc_share": float(feature["adc_share"]),
                "followup_mean_months": float(
                    feature["followup_mean_months"]
                ),
                "followup_median_months": float(
                    feature["followup_median_months"]
                ),
                "local_weight_q99": float(weight["weight_q99"]),
                "local_weight_max": float(weight["weight_max"]),
                "LOCO_delta_max_SMD_after_IPTW": (
                    float(loco_results[center_id]["max_SMD_after_IPTW"])
                    - float(full_result["max_SMD_after_IPTW"])
                ),
                "full_primary_logHR": float(full_result["primary"]["logHR"]),
                "full_primary_P_value": float(
                    full_result["primary"]["P_value"]
                ),
                "full_primary_significant_benefit": bool(
                    full_result["primary"][
                        "significant_benefit_alpha_0_05"
                    ]
                ),
                "full_weighted_RMST_difference": float(
                    full_result["weighted_RMST_difference"]
                ),
                "technical_status": "PASS",
                "technical_error": "",
            }
        )
    return rows


def _robust_location_scale(values: pd.Series) -> tuple[float, float, str]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy(
        dtype=float
    )
    if len(numeric) == 0:
        return math.nan, math.nan, "unavailable"
    median = float(np.median(numeric))
    mad = float(np.median(np.abs(numeric - median)))
    scale = 1.4826 * mad
    if scale > 1e-15:
        return median, scale, "MAD"
    q25, q75 = np.quantile(numeric, [0.25, 0.75])
    scale = float((q75 - q25) / 1.349)
    if scale > 1e-15:
        return median, scale, "IQR"
    return median, 0.0, "deterministic"


def score_against_reference(
    observation: Mapping[str, Any],
    reference: pd.DataFrame,
) -> dict[str, Any]:
    metric_scores: dict[str, dict[str, Any]] = {}
    for metric in METRIC_NAMES:
        location, scale, scale_method = _robust_location_scale(
            reference[metric]
        )
        observed = float(observation[metric])
        if scale > 0:
            robust_z = (observed - location) / scale
        elif abs(observed - location) <= 1e-15:
            robust_z = 0.0
        else:
            robust_z = math.copysign(math.inf, observed - location)
        reference_deviation = np.abs(
            pd.to_numeric(reference[metric], errors="coerce").to_numpy(
                dtype=float
            )
            - location
        )
        observed_deviation = abs(observed - location)
        empirical_p = (
            1.0 + float(np.sum(reference_deviation >= observed_deviation))
        ) / (len(reference_deviation) + 1.0)
        metric_scores[metric] = {
            "observed": observed,
            "reference_median": location,
            "reference_scale": scale,
            "scale_method": scale_method,
            "robust_z": robust_z,
            "empirical_two_sided_p": empirical_p,
        }

    dimension_scores: dict[str, dict[str, Any]] = {}
    for dimension, metrics in METRIC_DIMENSIONS.items():
        rows = [metric_scores[metric] for metric in metrics]
        dimension_scores[dimension] = {
            "maximum_absolute_robust_z": float(
                max(abs(float(row["robust_z"])) for row in rows)
            ),
            "minimum_empirical_p": float(
                min(float(row["empirical_two_sided_p"]) for row in rows)
            ),
        }
    hard_dimension = any(
        row["maximum_absolute_robust_z"] > 4.0
        and row["minimum_empirical_p"] <= 0.01
        for row in dimension_scores.values()
    )
    moderate_dimensions = sum(
        row["maximum_absolute_robust_z"] > 2.5
        and row["minimum_empirical_p"] <= 0.025
        for row in dimension_scores.values()
    )
    return {
        "metric_scores": metric_scores,
        "dimension_scores": dimension_scores,
        "hard_dimension_trigger": bool(hard_dimension),
        "moderate_dimension_trigger_count": int(moderate_dimensions),
        "audit_trigger": bool(hard_dimension or moderate_dimensions >= 2),
    }


def _cross_calibrated_false_trigger(
    passing: pd.DataFrame,
    *,
    folds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scored_rows: list[dict[str, Any]] = []
    for center_id, center_table in passing.groupby("center_id", sort=True):
        for fold in range(folds):
            evaluation = center_table.loc[
                center_table["bootstrap_id"].mod(folds).eq(fold)
            ]
            reference = center_table.loc[
                ~center_table["bootstrap_id"].mod(folds).eq(fold)
            ]
            for _, row in evaluation.iterrows():
                score = score_against_reference(row, reference)
                scored_rows.append(
                    {
                        "center_id": center_id,
                        "bootstrap_id": int(row["bootstrap_id"]),
                        "fold": fold,
                        "audit_trigger": score["audit_trigger"],
                        "hard_dimension_trigger": score[
                            "hard_dimension_trigger"
                        ],
                        "moderate_dimension_trigger_count": score[
                            "moderate_dimension_trigger_count"
                        ],
                    }
                )
    scored = pd.DataFrame(scored_rows)
    summaries = [
        {
            "center_id": str(center_id),
            "n_null_evaluations": int(len(group)),
            "false_trigger_n": int(group["audit_trigger"].sum()),
            "false_trigger_rate": float(group["audit_trigger"].mean()),
        }
        for center_id, group in scored.groupby("center_id", sort=True)
    ]
    summaries.append(
        {
            "center_id": "ALL",
            "n_null_evaluations": int(len(scored)),
            "false_trigger_n": int(scored["audit_trigger"].sum()),
            "false_trigger_rate": float(scored["audit_trigger"].mean()),
        }
    )
    return scored_rows, summaries


def _calibration_summary(passing: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for center_id, group in passing.groupby("center_id", sort=True):
        for metric in METRIC_NAMES:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            location, scale, scale_method = _robust_location_scale(values)
            rows.append(
                {
                    "center_id": str(center_id),
                    "metric": metric,
                    "n": int(len(values)),
                    "median": location,
                    "robust_scale": scale,
                    "scale_method": scale_method,
                    "q005": float(values.quantile(0.005)),
                    "q025": float(values.quantile(0.025)),
                    "q975": float(values.quantile(0.975)),
                    "q995": float(values.quantile(0.995)),
                }
            )
    return rows


def run(
    experiment_path: str | Path = "config/experiment.yaml",
    lom_config_path: str | Path = "config/lom.yaml",
    *,
    bootstrap_replicates: int = 500,
    base_seed: int = 20260720,
    folds: int = 5,
) -> dict[str, Any]:
    if bootstrap_replicates < folds or folds < 2:
        raise ValueError("Bootstrap replicates must be at least the fold count.")
    started = time.perf_counter()
    experiment, root = load_experiment_config(experiment_path)
    with Path(lom_config_path).resolve().open("r", encoding="utf-8") as handle:
        propensity_config = yaml.safe_load(handle)["federated_propensity"]
    clean_frames = _load_center_frames(experiment, root)
    records: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    technical_failures: list[dict[str, Any]] = []
    successful_replicates = 0
    attempts = 0
    maximum_attempts = bootstrap_replicates * 5
    while successful_replicates < bootstrap_replicates:
        attempts += 1
        if attempts > maximum_attempts:
            raise RuntimeError(
                "Could not obtain the requested number of estimable bootstrap "
                f"replicates within {maximum_attempts} attempts."
            )
        seed = base_seed + attempts
        frames = _resample_centers(clean_frames, seed=seed)
        try:
            full_result = evaluate_center_frames(
                frames, experiment, propensity_config, tau=24.0
            )
            loco_results = {
                center_id: evaluate_center_frames(
                    {
                        key: frame
                        for key, frame in frames.items()
                        if key != center_id
                    },
                    experiment,
                    propensity_config,
                    tau=24.0,
                )
                for center_id in frames
            }
            successful_replicates += 1
            records.extend(
                _center_metric_rows(
                    frames,
                    full_result,
                    loco_results,
                    experiment["columns"],
                    bootstrap_id=successful_replicates,
                    seed=seed,
                )
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            expected_nonestimable = (
                isinstance(exc, np.linalg.LinAlgError)
                or (
                    isinstance(exc, RuntimeError)
                    and "did not converge" in str(exc)
                )
            )
            row = {
                "attempt": attempts,
                "seed": seed,
                "reason": error_text,
                "patient_identifier_or_row_index_disclosed": False,
            }
            if expected_nonestimable:
                rejections.append(row)
                continue
            technical_failures.append(row)
            raise
    passing = pd.DataFrame(records)
    cross_scored, false_trigger_summary = _cross_calibrated_false_trigger(
        passing, folds=folds
    )
    return {
        "analysis": "Center-specific bootstrap influence envelopes",
        "bootstrap_design": (
            "Within-center patient resampling with original center sizes; each "
            "replicate reruns full and four LOCO PS/IPTW/Cox/SMD/RMST chains."
        ),
        "bootstrap_replicates_requested": bootstrap_replicates,
        "bootstrap_replicates_passed": int(
            passing["bootstrap_id"].nunique()
        ),
        "bootstrap_attempts": attempts,
        "nonestimable_resample_rejection_count": len(rejections),
        "nonestimable_resample_rejection_rate": len(rejections) / attempts,
        "nonestimable_resample_rejections": rejections,
        "technical_failure_count": len(technical_failures),
        "all_technical_checks_pass": len(technical_failures) == 0,
        "technical_failures": technical_failures,
        "base_seed": base_seed,
        "cross_calibration_folds": folds,
        "trigger_rule": (
            "Any dimension |robust Z|>4 with empirical p<=0.01, or at least "
            "two dimensions |robust Z|>2.5 with empirical p<=0.025. Thresholds "
            "were selected using clean cross-calibration to target <=5% false triggers."
        ),
        "metric_dimensions": METRIC_DIMENSIONS,
        "calibration_summary": _calibration_summary(passing),
        "cross_calibrated_null_scores": cross_scored,
        "false_trigger_summary": false_trigger_summary,
        "bootstrap_center_metrics": passing.where(
            pd.notna(passing), None
        ).to_dict(orient="records"),
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "The envelope is conditional on the approved four-center extract.",
            "Bootstrap distributions may be irregular for the 18-patient center.",
            "Non-estimable resamples are rejected and replaced; the reported envelope is conditional on an estimable prespecified PS model.",
            "A version change outside the envelope triggers audit but does not prove error.",
            "Plain aggregate-only fitting is used for high-throughput calibration; representative LOM scenarios are validated separately.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="config/experiment.yaml")
    parser.add_argument("--lom-config", default="config/lom.yaml")
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--base-seed", type=int, default=20260720)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--output",
        default="results/data_integrity/bootstrap_integrity_audit.json",
    )
    args = parser.parse_args()
    payload = run(
        args.experiment,
        args.lom_config,
        bootstrap_replicates=args.replicates,
        base_seed=args.base_seed,
        folds=args.folds,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Bootstrap audit written to: {output.resolve()}")
    print(f"Technical failures: {payload['technical_failure_count']}")
    print(f"Elapsed seconds: {payload['elapsed_seconds']:.3f}")


if __name__ == "__main__":
    main()
