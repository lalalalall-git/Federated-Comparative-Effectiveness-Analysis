"""Run the frozen fixed-seed within-center bootstrap without replacement.

Exactly ``replicates`` seeds are attempted.  Non-estimable repetitions remain
failures and are never replaced.  The same resamples are also used to assess
whether the primary analysis and all four leave-one-center-out chains are
simultaneously estimable.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from evaluation.bootstrap_integrity_audit import _resample_centers  # noqa: E402
from evaluation.data_integrity_stress_test import (  # noqa: E402
    _load_center_frames,
    evaluate_center_frames,
)
from evaluation.metrics import load_experiment_config  # noqa: E402


def _failure_category(exc: Exception) -> str:
    message = str(exc).lower()
    if isinstance(exc, np.linalg.LinAlgError):
        return "singular_linear_system"
    if "propensity" in message and "did not converge" in message:
        return "propensity_nonconvergence"
    if "cox" in message and "did not converge" in message:
        return "cox_nonconvergence"
    if "no events" in message:
        return "no_events"
    if "degenerate" in message:
        return "degenerate_treatment_or_event_structure"
    return f"other_{type(exc).__name__}"


def _percentile(values: list[float]) -> list[float]:
    if not values:
        return [float("nan"), float("nan")]
    lower, upper = np.quantile(np.asarray(values, dtype=float), [0.025, 0.975])
    return [float(lower), float(upper)]


def run(
    experiment_path: str | Path = "config/experiment.yaml",
    lom_config_path: str | Path = "config/lom.yaml",
    *,
    replicates: int = 500,
    base_seed: int = 20260720,
) -> dict[str, Any]:
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    started = time.perf_counter()
    experiment, root = load_experiment_config(experiment_path)
    with Path(lom_config_path).resolve().open("r", encoding="utf-8") as handle:
        propensity_config = yaml.safe_load(handle)["federated_propensity"]
    clean_frames = _load_center_frames(experiment, root)

    primary_successes: list[dict[str, Any]] = []
    primary_failures: list[dict[str, Any]] = []
    loco_complete_successes: list[dict[str, Any]] = []
    loco_failures: list[dict[str, Any]] = []

    for bootstrap_id in range(1, replicates + 1):
        seed = base_seed + bootstrap_id
        frames = _resample_centers(clean_frames, seed=seed)
        try:
            full = evaluate_center_frames(
                frames,
                experiment,
                propensity_config,
                tau=24.0,
                rmst_horizons=(12.0, 18.0, 24.0),
            )
        except Exception as exc:  # retained as a prespecified failure
            primary_failures.append(
                {
                    "bootstrap_id": bootstrap_id,
                    "seed": seed,
                    "category": _failure_category(exc),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        primary_successes.append(
            {
                "bootstrap_id": bootstrap_id,
                "seed": seed,
                "HR": float(full["primary"]["HR"]),
                "logHR": float(full["primary"]["logHR"]),
                "robust_SE": float(full["primary"]["robust_SE"]),
                "CI_lower": float(full["primary"]["CI_lower"]),
                "CI_upper": float(full["primary"]["CI_upper"]),
                "P_value": float(full["primary"]["P_value"]),
                "max_SMD_after_IPTW": float(full["max_SMD_after_IPTW"]),
                "weighted_RMST_12_difference": float(
                    full["weighted_RMST_by_tau"]["12.0"][
                        "difference_ADC_minus_Chemo"
                    ]
                ),
                "weighted_RMST_18_difference": float(
                    full["weighted_RMST_by_tau"]["18.0"][
                        "difference_ADC_minus_Chemo"
                    ]
                ),
                "weighted_RMST_24_difference": float(
                    full["weighted_RMST_by_tau"]["24.0"][
                        "difference_ADC_minus_Chemo"
                    ]
                ),
            }
        )

        seed_loco_failures: list[dict[str, Any]] = []
        seed_loco_results: dict[str, Any] = {}
        for omitted_center in sorted(frames):
            try:
                loco = evaluate_center_frames(
                    {
                        center_id: frame
                        for center_id, frame in frames.items()
                        if center_id != omitted_center
                    },
                    experiment,
                    propensity_config,
                    tau=24.0,
                )
                seed_loco_results[omitted_center] = {
                    "HR": float(loco["primary"]["HR"]),
                    "P_value": float(loco["primary"]["P_value"]),
                    "weighted_RMST_24_difference": float(
                        loco["weighted_RMST_difference"]
                    ),
                }
            except Exception as exc:  # retained; other LOCO fits still attempted
                failure = {
                    "bootstrap_id": bootstrap_id,
                    "seed": seed,
                    "omitted_center": omitted_center,
                    "category": _failure_category(exc),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
                seed_loco_failures.append(failure)
                loco_failures.append(failure)
        if not seed_loco_failures:
            loco_complete_successes.append(
                {
                    "bootstrap_id": bootstrap_id,
                    "seed": seed,
                    "LOCO": seed_loco_results,
                }
            )

    hr_values = [row["HR"] for row in primary_successes]
    rmst_values = [row["weighted_RMST_24_difference"] for row in primary_successes]
    primary_categories = Counter(row["category"] for row in primary_failures)
    loco_categories = Counter(row["category"] for row in loco_failures)
    return {
        "analysis": "fixed-seed primary and complete-LOCO within-center bootstrap",
        "design": (
            "Seeds base_seed+1 through base_seed+replicates were attempted once; "
            "non-estimable repetitions were retained and never replaced."
        ),
        "base_seed": base_seed,
        "fixed_seed_first": base_seed + 1,
        "fixed_seed_last": base_seed + replicates,
        "fixed_seed_attempts": replicates,
        "primary_success_count": len(primary_successes),
        "primary_failure_count": len(primary_failures),
        "primary_failure_categories": dict(sorted(primary_categories.items())),
        "primary_HR_percentile_95_interval_among_estimable_fixed_seeds": _percentile(
            hr_values
        ),
        "weighted_RMST_24_difference_percentile_95_interval_among_estimable_fixed_seeds": _percentile(
            rmst_values
        ),
        "primary_successes": primary_successes,
        "primary_failures": primary_failures,
        "primary_and_all_four_LOCO_success_count": len(loco_complete_successes),
        "primary_success_but_one_or_more_LOCO_failure_count": (
            len(primary_successes) - len(loco_complete_successes)
        ),
        "LOCO_failure_event_count": len(loco_failures),
        "LOCO_failure_categories": dict(sorted(loco_categories.items())),
        "complete_LOCO_successes": loco_complete_successes,
        "LOCO_failures": loco_failures,
        "technical_failure_count": sum(
            row["category"].startswith("other_") for row in primary_failures
        )
        + sum(row["category"].startswith("other_") for row in loco_failures),
        "patient_identifiers_written": False,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="config/experiment.yaml")
    parser.add_argument("--lom-config", default="config/lom.yaml")
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--base-seed", type=int, default=20260720)
    parser.add_argument(
        "--output", default="results/jbi_v2/fixed_seed_bootstrap.json"
    )
    args = parser.parse_args()
    payload = run(
        args.experiment,
        args.lom_config,
        replicates=args.replicates,
        base_seed=args.base_seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Fixed-seed bootstrap written to: {output.resolve()}")
    print(
        f"Primary successes/failures: {payload['primary_success_count']}/"
        f"{payload['primary_failure_count']}"
    )
    print(
        "Primary plus all LOCO successes: "
        f"{payload['primary_and_all_four_LOCO_success_count']}"
    )


if __name__ == "__main__":
    main()
