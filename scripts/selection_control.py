"""Exercise policy selection with directed errors in synthetic data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from demo import generate_frames
from extended_synthetic import checked_rows, targeted
from synthetic_audit import run_audit, v3

ROOT = Path(__file__).resolve().parents[1]


def run_control(out):
    out = Path(out)
    config = v3._RUNTIME["config"]
    frames = v3._RUNTIME["clean_frames"]
    targeted._V3 = v3
    targeted._CONFIG = targeted._read_yaml(ROOT / "audit/targeted/targeted_stress_config.yaml")

    domain = "T3_treatment_misclassification"
    center = "C1"
    influence = [
        targeted._influence_worker(targeted.InfluenceSpec(center, domain, int(position)))
        for position in targeted._eligible_positions(frames, center, domain)
    ]
    rankings = targeted._rank_influences(
        influence,
        impact_thresholds=v3._RUNTIME["impact_thresholds"],
        namespace="selection-control-rank-v1",
    )
    # Focus the positive control on records whose label change raises the synthetic log HR.
    positive = {row["position"] for row in influence if row["delta_loghr"] > 0}
    pool = [position for position in rankings[(center, domain)] if position in positive][:30]
    if len(pool) < 20:
        raise AssertionError("Directional control has fewer than 20 eligible records")

    specifications = []
    for kind in ("development", "validation"):
        for rate in (0.05, 0.10, 0.20):
            for replicate in range(1, 4):
                seed = v3._stable_seed("directional-synthetic-control-v1", kind, rate, replicate)
                specifications.append(v3.ScenarioSpec(
                    dataset_type=kind,
                    scenario_id=f"CONTROL-{kind}-r{int(rate * 100)}-{replicate}",
                    error_domain="E5_treatment_misclassification",
                    affected_center=center,
                    error_rate=rate,
                    mechanism="Directional high-influence synthetic positive control",
                    replicate=replicate,
                    seed=seed,
                ))
    if len({spec.seed for spec in specifications}) != len(specifications):
        raise AssertionError("Overlapping seeds")

    def worker(spec):
        count = int(np.ceil(len(frames[center]) * spec.error_rate))
        sampled = np.random.default_rng(spec.seed).choice(pool, count, replace=False)
        positions = tuple(map(int, sampled))
        corrupted, changes = targeted._apply_positions(positions, center=center, domain=domain)
        before, audit, chain = v3._evaluate(corrupted, include_loco=True)
        components, failure = v3._safe_components(corrupted)
        if failure:
            raise AssertionError(failure)
        impactful, reasons = v3._impactful(chain["full"])
        if spec.dataset_type == "development":
            policies = [
                (f"P3_{policy}_candidate", "P3_tiered_hybrid", policy, fraction)
                for policy, fraction in config["hybrid_candidates"].items()
            ]
        else:
            policy = config["selected_hybrid_policy"]
            fraction = config["hybrid_candidates"][policy]
            policies = [(strategy, strategy, policy, fraction) for strategy in v3.STRATEGIES]

        rows = []
        evaluation_cache = {}
        counterfactual_cache = {}
        for display, strategy, policy, fraction in policies:
            for budget in (0.05, 0.10, 0.20):
                row = v3._strategy_row(
                    spec=spec,
                    strategy=strategy,
                    hybrid_policy=policy,
                    hybrid_fraction=fraction,
                    budget=budget,
                    corrupted=corrupted,
                    corrupted_fields=before,
                    audit_before=audit,
                    changes=changes,
                    components=components,
                    impactful=impactful,
                    impact_reasons=reasons,
                    component_failure=failure,
                    evaluation_cache=evaluation_cache,
                    counterfactual_cache=counterfactual_cache,
                )
                row["strategy"] = display
                rows.append(row)
        return {"success": True, "rows": rows}

    print("[selection control] evaluating development candidates", flush=True)
    development = checked_rows(
        [spec for spec in specifications if spec.dataset_type == "development"], worker
    )
    development_controls = checked_rows(
        v3._heterogeneity_specs(
            config,
            dataset_type="heterogeneity_development",
            namespace="selection-control-hetero-dev-v1",
            replicates=2,
        ),
        v3._heterogeneity_worker,
    )
    development.to_csv(out / "development.csv", index=False)
    development_controls.to_csv(out / "heterogeneity_development.csv", index=False)

    important = int(development.loc[development.scenario_impactful].scenario_id.nunique())
    if not important:
        raise AssertionError("Directional control produced no impactful development scenarios")
    selection, selected, reason = v3._development_policy_summary(
        development, development_controls, config
    )
    config["selected_hybrid_policy"] = selected
    selection.to_csv(out / "policy_selection.csv", index=False)

    validation = checked_rows(
        [spec for spec in specifications if spec.dataset_type == "validation"], worker
    )
    validation_controls = checked_rows(
        v3._heterogeneity_specs(
            config, dataset_type="heterogeneity", namespace="selection-control-hetero-val-v1", replicates=2
        ),
        v3._heterogeneity_worker,
    )
    if config["selected_hybrid_policy"] != selected:
        raise AssertionError("Policy changed during validation")
    for name, table in (
        ("validation", validation),
        ("heterogeneity_validation", validation_controls),
        ("policy_performance", v3._performance_table(validation)),
        ("heterogeneity_summary", v3._heterogeneity_summary(validation_controls)),
    ):
        table.to_csv(out / f"{name}.csv", index=False)
    bootstrap = targeted._cluster_bootstrap(validation, repetitions=200, seed=86000002)
    bootstrap.to_csv(out / "cluster_bootstrap.csv", index=False)

    report = {
        "scope": "Directional synthetic positive control, not random-error policy performance or clinical reproduction",
        "generator_seed": 991,
        "control_namespace": "directional-synthetic-control-v1",
        "eligible_directional_pool": len(pool),
        "injection_rates": [0.05, 0.10, 0.20],
        "development_scenarios": 9,
        "impactful_development_scenarios": important,
        "validation_scenarios": 9,
        "impactful_validation_scenarios": int(
            validation.loc[validation.scenario_impactful].scenario_id.nunique()
        ),
        "selected_policy": selected,
        "selection_reason": reason,
        "validation_rows": len(validation),
        "bootstrap_repetitions": 200,
        "nonestimable_bootstrap_metric_repetitions": int(bootstrap.failed_bootstrap_repetitions.sum()),
        "selection_process_verified": True,
        "clinical_policy_performance_reproduced": False,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    (out / "REPORT.md").write_text(
        "# Synthetic policy selection\n\n"
        f"The development scenarios selected {selected}. {reason}\n\n"
        f"{important} of 9 development scenarios met the prespecified impact criteria. "
        "See `policy_selection.csv`, `validation.csv` and `cluster_bootstrap.csv`.\n\n"
        "The example injects treatment-label errors into high-influence synthetic records. "
        "It illustrates selection on development data and evaluation on separate held-out data.\n"
    )
    print(json.dumps(report, indent=2), flush=True)


def main(output=None):
    out = Path(output) if output else ROOT / "results/selection_control"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "REPORT.md"):
        (out / name).unlink(missing_ok=True)
    run_audit(generate_frames(), output_dir=out, selection_control=True)


if __name__ == "__main__":
    main()
