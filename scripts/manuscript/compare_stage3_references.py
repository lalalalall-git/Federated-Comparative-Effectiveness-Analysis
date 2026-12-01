"""Compare published-reference and recalibrated Stage 3 runs without exporting scenario rows."""
import argparse
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript.build_policy_contrasts import estimates


KEYS = ["dataset_type", "scenario_id", "seed", "error_domain", "affected_center",
        "error_rate", "mechanism", "strategy", "review_budget_fraction"]
METRICS = {
    "scenarios": lambda frame: len(frame),
    "estimable_analyses": lambda frame: frame.analysis_estimable.sum(),
    "initial_alerts": lambda frame: frame.audit_triggered.sum(),
    "impactful_scenarios": lambda frame: frame.scenario_impactful.sum(),
    "unnecessary_holds": lambda frame: frame.unnecessary_hold.sum(),
    "false_data_error_classifications": lambda frame: frame.false_data_error_classification.sum(),
    "confirmed_errors_found": lambda frame: frame.reviewed_error_count.sum(),
    "impactful_inferential_states_restored": lambda frame: frame.loc[
        frame.scenario_impactful, "inferential_state_restored"].sum(),
    "post_review_holds": lambda frame: frame.decision_after.eq("Hold").sum(),
}


def summarize(frozen, recalibrated, output):
    old, new = (pd.read_parquet(path).set_index(KEYS, verify_integrity=True).sort_index().reset_index()
                for path in (frozen, recalibrated))
    pd.testing.assert_frame_equal(old[KEYS], new[KEYS], check_exact=True)
    expected_counts = {"development": 720, "heterogeneity_development": 300,
                       "validation": 2160, "heterogeneity_validation": 300}
    for frame in (old, new):
        if frame.groupby("dataset_type").scenario_id.nunique().to_dict() != expected_counts:
            raise ValueError("Incomplete development or holdout")
        if frame.failure_reason.fillna("").ne("").any() or frame.decision_before.eq("Technical failure").any():
            raise ValueError("A Stage 3 run contains failed fits")
        holdout_p3 = frame.loc[frame.dataset_type.isin(["validation", "heterogeneity_validation"]) &
                               frame.strategy.eq("P3_tiered_hybrid"), "hybrid_policy"]
        if holdout_p3.empty or not holdout_p3.eq("H20").all():
            raise ValueError("Both holdouts must use the published H20 policy")

    rows = []
    group_keys = ["dataset_type", "strategy", "review_budget_fraction"]
    for (keys, a), (other_keys, b) in zip(old.groupby(group_keys), new.groupby(group_keys), strict=True):
        if keys != other_keys:
            raise ValueError("Scenario grouping differs")
        for metric, fn in METRICS.items():
            x, y = int(fn(a)), int(fn(b))
            rows.append((*keys, "ALL", metric, x, y, y - x))
        if keys[0].startswith("heterogeneity") or keys[0] == "validation":
            for domain, subgroup in a.groupby("error_domain"):
                yrows = b.loc[b.error_domain.eq(domain)]
                for metric in ("scenarios", "initial_alerts", "impactful_scenarios", "unnecessary_holds"):
                    x, y = int(METRICS[metric](subgroup)), int(METRICS[metric](yrows))
                    rows.append((*keys, domain, metric, x, y, y - x))
    sharp = estimates(frozen).merge(estimates(recalibrated),
        on=["review_budget_fraction", "metric"], suffixes=("_frozen", "_recalibrated"), validate="one_to_one")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=[*group_keys, "error_domain", "metric", "frozen", "recalibrated", "difference"]).to_csv(
        output / "calibration_sensitivity.csv", index=False)
    for field in ("point_estimate", "percentile_95_ci_lower", "percentile_95_ci_upper"):
        sharp[f"{field}_difference"] = sharp[f"{field}_recalibrated"] - sharp[f"{field}_frozen"]
    sharp.to_csv(output / "table4_calibration_comparison.csv", index=False)
    print(f"Compared {len(old):,} paired Stage 3 rows and {len(sharp)} Table 4 bootstrap estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--recalibrated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.frozen, args.recalibrated, args.output)
