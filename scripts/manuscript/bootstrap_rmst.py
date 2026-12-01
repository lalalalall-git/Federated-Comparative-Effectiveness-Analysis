"""Within-center fixed-seed RMST bootstrap for the three published weight models."""
from collections import Counter
import csv
import json

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import expit


POLICIES = ("primary_iptw", "center_iptw", "center_overlap")


def load_inputs(study, freeze_root):
    reference, frame, experiment, config, _ = study
    frozen = json.loads((freeze_root /
        "04_frozen_results/comparators/fixed_seed_bootstrap.json").read_text(encoding="utf-8"))
    centers = list(experiment["paths"]["center_files"])
    sizes = [int(frame.center_id.eq(center).sum()) for center in centers]
    if frame.center_id.tolist() != [center for center, size in zip(centers, sizes, strict=True) for _ in range(size)]:
        raise ValueError("Center names and row order disagree with the frozen bootstrap")
    design = reference._build_ps_design(frame)
    extended = np.column_stack([design] + [frame["center_id"].eq(center).to_numpy() for center in centers[1:]])
    return (
        reference, config, frozen, centers, sizes, design, extended,
        frame.trt_adc.to_numpy(dtype=int), np.rint(frame.bi_efs_time.to_numpy()*100).astype(np.int64),
        frame.bi_efs_event.to_numpy(dtype=int),
    )


def separation_detected(design, treatment):
    """Test for complete or quasi-separation with a bounded linear program.

    The intercept is preserved when scaling columns. At least one strict
    inequality and no negative signed margin imply that the finite MLE does
    not exist. The zero vector is always feasible as a baseline.
    """
    normalized = design / np.maximum(1.0, np.amax(np.abs(design), axis=0))
    signed = (2 * treatment[:, None] - 1) * normalized
    result = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(len(signed)),
                     bounds=(-1.0, 1.0), method="highs")
    if not result.success:
        raise RuntimeError("Unexpected failure of the separation diagnostic")
    return -result.fun > 1e-6


def estimate(reference, design, treatment, ticks, events, config, modes):
    if any(np.max(ticks[treatment == a], initial=-1) < 2400 for a in (0, 1)):
        return {}, "no_24_month_support_in_one_or_both_groups"
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return {}, "rank_deficient_ps_design"
    if separation_detected(design, treatment):
        return {}, "separation_in_unpenalized_ps"
    try:
        beta, _ = reference._fit_logistic(
            design, treatment, max_iterations=config["max_iterations"],
            tolerance=config["optimization_tolerance"],
        )
    except np.linalg.LinAlgError:
        return {}, "singular_ps_information"
    except RuntimeError:
        return {}, "ps_nonconvergence"
    ps = expit(design @ beta)
    if np.any(~np.isfinite(ps)) or np.any(ps <= 0.0) or np.any(ps >= 1.0):
        return {}, "invalid_ps"
    prevalence = treatment.mean()
    event_grid = np.unique(ticks[events == 1])
    estimates = {}
    for mode in modes:
        if mode == "center_overlap":
            weights = np.where(treatment == 1, 1.0 - ps, ps)
        else:
            raw = np.where(treatment == 1, prevalence / ps, (1.0 - prevalence) / (1.0 - ps))
            limits = np.quantile(raw, [config["quantile_lower"], config["quantile_upper"]], method="linear")
            weights = np.clip(raw, *limits)
        _, areas = reference._weighted_survival(treatment, ticks, events, weights, event_grid)
        estimates[mode] = areas["24"]["difference_ADC_minus_Chemo"]
    return estimates, ""


def run(study, freeze_root, output):
    reference, config, frozen, centers, sizes, original, extended, treatment, ticks, events = load_inputs(study, freeze_root)
    start = frozen["base_seed"]
    attempts = frozen["fixed_seed_attempts"]
    blocks = [(original, ("primary_iptw",)), (extended, ("center_iptw", "center_overlap"))]
    policies = [mode for _, modes in blocks for mode in modes]
    counts = {mode: Counter() for mode in policies}
    vetted = {row["seed"]: row["weighted_RMST_24_difference"] for row in frozen.get("primary_successes", [])}
    values = {mode: {} for mode in policies}
    rows = []
    for seed in range(start + 1, start + attempts + 1):
        # Same center order and integer draws, with replacement, as _resample_centers.
        rng = np.random.default_rng(seed)
        offset = 0
        parts = []
        for size in sizes:
            parts.append(offset + rng.integers(0, size, size=size))
            offset += size
        sampled = np.concatenate(parts)
        row = {"seed": seed}
        for design, modes in blocks:
            estimates, failure = estimate(reference, design[sampled], treatment[sampled],
                                          ticks[sampled], events[sampled], config, modes)
            for mode in modes:
                row[mode] = estimates.get(mode)
                row[mode + "_status"] = failure or "estimable"
                counts[mode][failure or "estimable"] += 1
                if not failure:
                    values[mode][seed] = estimates[mode]
        rows.append(row)
    primary = values["primary_iptw"]
    common = sorted(set(primary) & set(vetted))
    errors = [abs(primary[seed] - vetted[seed]) for seed in common]
    check = {
        "original_estimable": len(vetted) if vetted else None,
        "recomputed_estimable": len(primary),
        "jointly_estimable": len(common),
        "newly_missing_seeds": sorted(set(vetted) - set(primary)) if vetted else None,
        "newly_estimable_seeds": sorted(set(primary) - set(vetted)) if vetted else None,
        "max_abs_difference_months_on_joint_seeds": max(errors) if errors else None,
        "per_seed_reference_available": bool(vetted),
        "frozen_primary_percentile_interval": frozen["weighted_RMST_24_difference_percentile_95_interval_among_estimable_fixed_seeds"],
    }
    summary = {
        "outcome": "24-month weighted RMST difference, ADC-Immuno minus Chemo-Immuno (months)",
        "method": "With-replacement sampling of patients within each original center, preserving its size; 500 fixed seeds used once, as in the submitted fixed_seed_bootstrap.py. Unpenalized logistic model, weights and weighted Kaplan-Meier RMST refitted per draw. Percentile intervals conditional on estimable draws, using linear interpolation. Both arms must have observed follow-up extending through 24 months. PS design must have full rank and a finite unpenalized maximum-likelihood estimate. No patient-level data exported.",
        "seed_range": [start + 1, start + attempts],
        "strata_in_original_order": centers,
        "stratum_sizes": sizes,
        "number_of_attempts": attempts,
        "validation_against_frozen_primary": check,
        "by_analysis": {
            mode: {
                "counts": dict(counts[mode]),
                "estimable_draws": len(values[mode]),
                "percentile_95_interval_months": np.quantile(list(values[mode].values()), [0.025, 0.975]).tolist()
            }
            for mode in policies
        }
    }
    output.mkdir(parents=True, exist_ok=True)
    label = "rmst_bootstrap"
    (output / (label + "_summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output / (label + "_replicates.csv")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if vetted and (not errors or max(errors) > 1e-6 or check["newly_missing_seeds"] or check["newly_estimable_seeds"]):
        raise RuntimeError("Disagreement with frozen RMST bootstrap; inspect validation details before use")

    return summary
