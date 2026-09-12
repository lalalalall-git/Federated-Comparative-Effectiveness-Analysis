"""Audit the frozen [0, 100] aggregate-CDF search bracket without rerunning stress tests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from centralized.independent_direct_reference import (  # noqa: E402
    _build_ps_design,
    _fit_logistic,
)


def _resample_centers(
    clean_frames: Mapping[str, pd.DataFrame], *, seed: int
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    return {
        center_id: frame.iloc[
            rng.integers(0, len(frame), size=len(frame))
        ].reset_index(drop=True).copy()
        for center_id, frame in clean_frames.items()
    }


def _raw_weights(
    data: pd.DataFrame,
    *,
    treatment_column: str,
    max_iterations: int,
    tolerance: float,
) -> np.ndarray:
    design = _build_ps_design(data)
    treatment = pd.to_numeric(data[treatment_column], errors="raise").to_numpy(int)
    theta, _ = _fit_logistic(
        design,
        treatment,
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
    probability = expit(design @ theta)
    prevalence = float(treatment.mean())
    return np.where(
        treatment == 1,
        prevalence / probability,
        (1.0 - prevalence) / (1.0 - probability),
    )


def _rank_bracketed(raw: np.ndarray, lower: float, upper: float) -> bool:
    positions = (len(raw) - 1) * np.asarray([0.01, 0.99])
    orders = np.concatenate([np.floor(positions), np.ceil(positions)]).astype(int)
    lower_count = int(np.sum(raw <= lower))
    upper_count = int(np.sum(raw <= upper))
    return bool(np.all(orders >= lower_count) and np.all(orders < upper_count))


def _summary(
    q01: list[float], q99: list[float], bracketed: list[bool], *, expected: int
) -> dict[str, Any]:
    if len(q01) != expected or len(q99) != expected or len(bracketed) != expected:
        raise AssertionError("Quantile-audit repetition count does not match expectation.")
    return {
        "repetitions": expected,
        "minimum_q01": float(min(q01)),
        "maximum_q99": float(max(q99)),
        "unbracketed_target_rank_count": int(sum(not value for value in bracketed)),
        "all_target_ranks_bracketed_by_0_100": all(bracketed),
    }


def run(root: str | Path = ".") -> dict[str, Any]:
    root_path = Path(root).resolve()
    experiment = yaml.safe_load(
        (root_path / "config" / "experiment.yaml").read_text(encoding="utf-8")
    )
    propensity_config = yaml.safe_load(
        (root_path / "config" / "ckks.yaml").read_text(encoding="utf-8")
    )["federated_propensity"]
    search_min = float(propensity_config["secure_rank_search_min"])
    search_max = float(propensity_config["secure_rank_search_max"])
    clean_frames = {
        center: pd.read_csv(root_path / relative, encoding="utf-8-sig")
        for center, relative in experiment["paths"]["center_files"].items()
    }

    primary_data = pd.concat(list(clean_frames.values()), ignore_index=True)
    primary_raw = _raw_weights(
        primary_data,
        treatment_column=experiment["columns"]["treatment_numeric"],
        max_iterations=int(propensity_config["max_iterations"]),
        tolerance=float(propensity_config["optimization_tolerance"]),
    )
    primary_q01, primary_q99 = np.quantile(
        primary_raw, [0.01, 0.99], method="linear"
    )
    primary = _summary(
        [float(primary_q01)],
        [float(primary_q99)],
        [_rank_bracketed(primary_raw, search_min, search_max)],
        expected=1,
    )

    fixed_payload = json.loads(
        (root_path / "results" / "jbi_v2" / "fixed_seed_bootstrap.json").read_text(
            encoding="utf-8"
        )
    )
    success_seeds = [int(row["seed"]) for row in fixed_payload["primary_successes"]]
    fixed_q01: list[float] = []
    fixed_q99: list[float] = []
    fixed_bracketed: list[bool] = []
    for seed in success_seeds:
        sampled = pd.concat(
            list(_resample_centers(clean_frames, seed=seed).values()),
            ignore_index=True,
        )
        raw = _raw_weights(
            sampled,
            treatment_column=experiment["columns"]["treatment_numeric"],
            max_iterations=int(propensity_config["max_iterations"]),
            tolerance=float(propensity_config["optimization_tolerance"]),
        )
        q01, q99 = np.quantile(raw, [0.01, 0.99], method="linear")
        fixed_q01.append(float(q01))
        fixed_q99.append(float(q99))
        fixed_bracketed.append(_rank_bracketed(raw, search_min, search_max))
    fixed = _summary(
        fixed_q01,
        fixed_q99,
        fixed_bracketed,
        expected=int(fixed_payload["primary_success_count"]),
    )
    fixed["source"] = "The 499 estimable fixed seeds frozen in fixed_seed_bootstrap.json; PS/weight quantiles only were recomputed."

    pilot = json.loads(
        (
            root_path
            / "results"
            / "jbi_v2"
            / "synthetic_pilot"
            / "pilot_results.json"
        ).read_text(encoding="utf-8")
    )
    pilot_q01 = [float(row["methods"]["M1"]["truncation_lower"]) for row in pilot["replications"]]
    pilot_q99 = [float(row["methods"]["M1"]["truncation_upper"]) for row in pilot["replications"]]
    pilot_bracketed = [
        q01 > search_min and q99 < search_max
        for q01, q99 in zip(pilot_q01, pilot_q99, strict=True)
    ]
    synthetic = _summary(pilot_q01, pilot_q99, pilot_bracketed, expected=15)
    synthetic["source"] = "Frozen M1 direct pooled type-7 truncation limits from 15 synthetic pilot repetitions."

    stress = json.loads(
        (
            root_path / "results" / "jbi_freeze" / "data_integrity_18000.json"
        ).read_text(encoding="utf-8")
    )
    stress_q01 = [float(row["weight_q01"]) for row in stress["results"]]
    stress_q99 = [float(row["weight_q99"]) for row in stress["results"]]
    stress_bracketed = [
        q01 > search_min and q99 < search_max
        for q01, q99 in zip(stress_q01, stress_q99, strict=True)
    ]
    stress_summary = _summary(
        stress_q01, stress_q99, stress_bracketed, expected=18_000
    )
    stress_summary["source"] = "Read-only audit of frozen stress-test outputs; no stress scenario was rerun."

    sections = {
        "primary_benchmark": primary,
        "fixed_seed_estimable_bootstrap": fixed,
        "synthetic_pilot": synthetic,
        "frozen_integrity_stress_test": stress_summary,
    }
    return {
        "analysis": "aggregate-CDF public search-bracket audit",
        "search_interval": [search_min, search_max],
        "target_quantiles": [0.01, 0.99],
        "sections": sections,
        "overall_unbracketed_target_rank_count": int(
            sum(section["unbracketed_target_rank_count"] for section in sections.values())
        ),
        "overall_pass": all(
            section["all_target_ranks_bracketed_by_0_100"]
            for section in sections.values()
        ),
        "interpretation": (
            "For fixed/primary patient-level recomputations, endpoint cumulative "
            "counts were checked directly. For frozen synthetic/stress outputs, "
            "strictly interior type-7 q01/q99 values establish that both target "
            "ranks were enclosed by [0, 100]."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="results/jbi_v3/quantile_bracketing_audit.json")
    args = parser.parse_args()
    payload = run(args.root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Quantile bracketing audit written to: {output.resolve()}")
    print(f"Overall pass: {payload['overall_pass']}")


if __name__ == "__main__":
    main()
