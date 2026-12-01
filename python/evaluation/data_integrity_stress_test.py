"""Federated medical data-integrity stress tests for weighted Cox analysis.

The high-throughput analysis uses plaintext aggregate-only messages. Every
perturbed dataset reruns the complete federated propensity-score, local IPTW,
weighted Cox, robust-variance, balance, and weighted-survival chain. This
deliberately conservative design prevents stale weights from obscuring an
implementation error and makes all scenarios follow one reproducible pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from client.cox_statistics import PlainFederatedCoxClient  # noqa: E402
from client.data_integrity import (  # noqa: E402
    DataIntegrityScenario,
    apply_data_integrity_error,
)
from client.federated_iptw import PlainFederatedIPTWClient  # noqa: E402
from coordinator.plain_iptw_coordinator import (  # noqa: E402
    aggregate_linear_quantiles,
    fit_plain_federated_propensity,
)
from evaluation.metrics import (  # noqa: E402
    aggregate_balance_statistics,
    aggregate_survival_statistics,
    aggregate_weighted_survival_statistics,
    load_experiment_config,
    resolve_project_path,
)
from server.federated_server import fit_federated_cox  # noqa: E402


def _read_integrity_config(path: str | Path) -> dict[str, Any]:
    with Path(path).resolve().open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _load_center_frames(
    experiment: Mapping[str, Any], root: Path
) -> dict[str, pd.DataFrame]:
    return {
        center_id: pd.read_csv(
            resolve_project_path(root, relative_path), encoding="utf-8-sig"
        )
        for center_id, relative_path in experiment["paths"]["center_files"].items()
    }


def _make_precomputed_weight_clients(
    frames: Mapping[str, pd.DataFrame],
    experiment: Mapping[str, Any],
    *,
    covariates: Sequence[str],
) -> list[PlainFederatedCoxClient]:
    return [
        PlainFederatedCoxClient(
            center_id,
            frame,
            columns=experiment["columns"],
            covariates=covariates,
            balance_config=experiment["balance"],
        )
        for center_id, frame in frames.items()
    ]


def _refit_federated_weights(
    frames: Mapping[str, pd.DataFrame],
    experiment: Mapping[str, Any],
    propensity_config: Mapping[str, Any],
) -> tuple[
    list[PlainFederatedCoxClient],
    list[PlainFederatedCoxClient],
    dict[str, Any],
]:
    propensity_clients = [
        PlainFederatedIPTWClient(
            center_id,
            frame,
            columns=experiment["columns"],
            covariates=experiment["cox"]["covariates"],
            balance_config=experiment["balance"],
        )
        for center_id, frame in frames.items()
    ]
    fit = fit_plain_federated_propensity(
        propensity_clients,
        max_iterations=int(propensity_config["max_iterations"]),
        tolerance=float(propensity_config["optimization_tolerance"]),
    )
    q_lower = float(propensity_config["quantile_lower"])
    q_upper = float(propensity_config["quantile_upper"])
    quantiles = aggregate_linear_quantiles(
        propensity_clients,
        quantiles=[q_lower, q_upper],
        sample_size=int(fit["n_total"]),
        search_min=float(propensity_config["secure_rank_search_min"]),
        search_max=float(propensity_config["secure_rank_search_max"]),
        search_iterations=int(propensity_config["secure_rank_search_iterations"]),
    )
    primary_clients = [
        client.finalize_plain_cox_client(
            lower_threshold=quantiles[q_lower],
            upper_threshold=quantiles[q_upper],
            cox_covariates=["trt_adc"],
        )
        for client in propensity_clients
    ]
    age_clients = [
        client.finalize_plain_cox_client(
            lower_threshold=quantiles[q_lower],
            upper_threshold=quantiles[q_upper],
            cox_covariates=["trt_adc", "age"],
        )
        for client in propensity_clients
    ]
    weight_summaries = [client.weight_summary() for client in primary_clients]
    return primary_clients, age_clients, {
        "propensity_iterations": int(fit["iterations"]),
        "propensity_converged": bool(fit["converged"]),
        "weight_q01": float(quantiles[q_lower]),
        "weight_q99": float(quantiles[q_upper]),
        "maximum_final_weight": float(
            max(row["weight_max"] for row in weight_summaries)
        ),
        "center_weight_summaries": {
            str(row["center_id"]): row for row in weight_summaries
        },
    }


def _treatment_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    index = list(result["covariates"]).index("trt_adc")
    hr = float(result["HR"][index])
    p_value = float(result["P_value"][index])
    ci_lower = float(result["CI_lower"][index])
    ci_upper = float(result["CI_upper"][index])
    return {
        "converged": bool(result["converged"]),
        "logHR": float(result["beta"][index]),
        "HR": hr,
        "robust_SE": float(result["SE"][index]),
        "naive_SE": float(result["naive_SE"][index]),
        "CI_lower": ci_lower,
        "CI_upper": ci_upper,
        "P_value": p_value,
        "benefit_direction_HR_below_1": hr < 1.0,
        "significant_benefit_alpha_0_05": p_value < 0.05 and ci_upper < 1.0,
        "events_total": int(result["events_total"]),
        "n_adc": int(result["n_adc"]),
        "n_chemo": int(result["n_chemo"]),
    }


def evaluate_center_frames(
    frames: Mapping[str, pd.DataFrame],
    experiment: Mapping[str, Any],
    propensity_config: Mapping[str, Any],
    *,
    tau: float,
    rmst_horizons: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Run both prespecified treatment-only and IPTW-plus-age analyses."""
    primary_clients, age_clients, ps_meta = _refit_federated_weights(
        frames,
        experiment,
        propensity_config,
    )
    weight_source = "refitted_plain_federated_propensity_complete_chain"

    fit_options = {
        "max_iter": int(experiment["cox"]["max_iter"]),
        "tolerance": float(experiment["cox"]["tolerance"]),
        "robust": bool(experiment["cox"]["robust_se"]),
        "robust_tie_center_order": experiment["cox"]["robust_tie_center_order"],
        "robust_method": "efron_tie_aware",
    }
    primary_result, _, primary_aggregated = fit_federated_cox(
        primary_clients, **fit_options
    )
    age_result, _, _ = fit_federated_cox(age_clients, **fit_options)
    event_grid = primary_aggregated.event_times.tolist()
    unweighted_rmst = aggregate_survival_statistics(
        [
            client.compute_survival_statistics(event_grid)
            for client in primary_clients
        ],
        tau=tau,
    )
    weighted_statistics = [
        client.compute_weighted_survival_statistics(event_grid)
        for client in primary_clients
    ]
    weighted_rmst = aggregate_weighted_survival_statistics(
        weighted_statistics, tau=tau
    )
    balance = aggregate_balance_statistics(
        [client.balance_statistics() for client in primary_clients]
    )
    output = {
        "primary": _treatment_metrics(primary_result),
        "age_adjusted": _treatment_metrics(age_result),
        "unweighted_RMST_difference": float(
            unweighted_rmst["RMST_difference_ADC_minus_Chemo"].iloc[0]
        ),
        "weighted_RMST_difference": float(
            weighted_rmst[
                "weighted_RMST_difference_ADC_minus_Chemo"
            ].iloc[0]
        ),
        "weighted_RMST_ADC": float(
            weighted_rmst.loc[
                weighted_rmst["group"].eq("ADC-Immuno"), "weighted_RMST"
            ].iloc[0]
        ),
        "weighted_RMST_Chemo": float(
            weighted_rmst.loc[
                weighted_rmst["group"].eq("Chemo-Immuno"), "weighted_RMST"
            ].iloc[0]
        ),
        "max_SMD_after_IPTW": float(balance["SMD_after_IPTW"].max()),
        "mean_SMD_after_IPTW": float(balance["SMD_after_IPTW"].mean()),
        "worst_balance_variable": str(
            balance.sort_values("SMD_after_IPTW", ascending=False)
            .iloc[0]["variable"]
        ),
        "weight_source": weight_source,
        **ps_meta,
    }
    if rmst_horizons is not None:
        horizons = sorted({float(value) for value in rmst_horizons})
        output["weighted_RMST_by_tau"] = {}
        for horizon in horizons:
            table = aggregate_weighted_survival_statistics(
                weighted_statistics, tau=horizon
            )
            output["weighted_RMST_by_tau"][str(horizon)] = {
                "ADC": float(
                    table.loc[
                        table["group"].eq("ADC-Immuno"), "weighted_RMST"
                    ].iloc[0]
                ),
                "Chemo": float(
                    table.loc[
                        table["group"].eq("Chemo-Immuno"), "weighted_RMST"
                    ].iloc[0]
                ),
                "difference_ADC_minus_Chemo": float(
                    table[
                        "weighted_RMST_difference_ADC_minus_Chemo"
                    ].iloc[0]
                ),
            }
    return output


def _flatten_result(
    scenario: DataIntegrityScenario,
    replicate: int,
    manifest: Mapping[str, Any],
    result: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "center_id": scenario.center_id,
        "error_type": scenario.error_type,
        "mechanism": scenario.mechanism,
        "rate": float(scenario.rate),
        "replicate": int(replicate),
        "seed": int(scenario.seed),
        **{
            f"manifest_{key}": value
            for key, value in manifest.items()
            if key
            not in {
                "center_id",
                "error_type",
                "mechanism",
                "rate",
                "seed",
            }
        },
    }
    for model_name in ("primary", "age_adjusted"):
        for key, value in result[model_name].items():
            row[f"{model_name}_{key}"] = value
        row[f"{model_name}_delta_logHR"] = (
            float(result[model_name]["logHR"])
            - float(baseline[model_name]["logHR"])
        )
        row[f"{model_name}_delta_HR"] = (
            float(result[model_name]["HR"]) - float(baseline[model_name]["HR"])
        )
        row[f"{model_name}_conclusion_flipped"] = (
            bool(result[model_name]["significant_benefit_alpha_0_05"])
            != bool(baseline[model_name]["significant_benefit_alpha_0_05"])
        )
    for key in (
        "unweighted_RMST_difference",
        "weighted_RMST_difference",
        "weighted_RMST_ADC",
        "weighted_RMST_Chemo",
        "max_SMD_after_IPTW",
        "mean_SMD_after_IPTW",
        "worst_balance_variable",
        "weight_source",
        "propensity_iterations",
        "propensity_converged",
        "weight_q01",
        "weight_q99",
        "maximum_final_weight",
    ):
        row[key] = result[key]
    row["delta_weighted_RMST_difference"] = (
        float(result["weighted_RMST_difference"])
        - float(baseline["weighted_RMST_difference"])
    )
    row["technical_status"] = "PASS"
    row["technical_error"] = ""
    return row


def run(
    experiment_path: str | Path,
    lom_config_path: str | Path,
    integrity_path: str | Path,
    *,
    replicates: int | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    experiment, root = load_experiment_config(experiment_path)
    with Path(lom_config_path).resolve().open("r", encoding="utf-8") as handle:
        propensity_config = yaml.safe_load(handle)["federated_propensity"]
    integrity = _read_integrity_config(integrity_path)
    if replicates is None:
        replicates = int(integrity["final_replicates"])
    if replicates <= 0:
        raise ValueError("Replicate count must be positive.")

    clean_frames = _load_center_frames(experiment, root)
    baseline = evaluate_center_frames(
        clean_frames,
        experiment,
        propensity_config,
        tau=float(integrity["rmst_tau_months"]),
    )
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    scenario_number = 0
    for center_id in clean_frames:
        for error_type in integrity["error_types"]:
            for mechanism in integrity["mechanisms"]:
                for rate in integrity["rates"]:
                    scenario_number += 1
                    for replicate in range(1, replicates + 1):
                        scenario = DataIntegrityScenario(
                            center_id=center_id,
                            error_type=str(error_type),
                            rate=float(rate),
                            mechanism=str(mechanism),
                            seed=(
                                int(integrity["base_seed"])
                                + scenario_number * 100_000
                                + replicate
                            ),
                        )
                        perturbed_frames = {
                            key: value.copy(deep=True)
                            for key, value in clean_frames.items()
                        }
                        try:
                            perturbed, manifest = apply_data_integrity_error(
                                perturbed_frames[center_id],
                                scenario,
                                columns=experiment["columns"],
                                treatment_coding=experiment["treatment_coding"],
                            )
                            perturbed_frames[center_id] = perturbed
                            evaluated = evaluate_center_frames(
                                perturbed_frames,
                                experiment,
                                propensity_config,
                                tau=float(integrity["rmst_tau_months"]),
                            )
                            rows.append(
                                _flatten_result(
                                    scenario,
                                    replicate,
                                    manifest,
                                    evaluated,
                                    baseline,
                                )
                            )
                        except Exception as exc:  # audit every technical failure
                            failure = {
                                "center_id": center_id,
                                "error_type": str(error_type),
                                "mechanism": str(mechanism),
                                "rate": float(rate),
                                "replicate": replicate,
                                "seed": scenario.seed,
                                "technical_status": "FAIL",
                                "technical_error": f"{type(exc).__name__}: {exc}",
                            }
                            failures.append(failure)
                            rows.append(failure)
    table = pd.DataFrame(rows)
    return {
        "analysis": "Federated BI-EFS data-integrity stress test",
        "replicates_per_scenario": int(replicates),
        "baseline": baseline,
        "technical_failures": failures,
        "technical_failure_count": len(failures),
        "all_technical_checks_pass": len(failures) == 0,
        "result_columns": table.columns.tolist(),
        "results": table.where(pd.notna(table), None).to_dict(orient="records"),
        "elapsed_seconds": time.perf_counter() - started,
        "privacy_scope": (
            "Clients retain patient rows. The fitting coordinator receives only "
            "additive propensity, quantile-count, Cox risk-set, robust-meat, "
            "balance, and weighted-survival aggregates."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="config/experiment.yaml")
    parser.add_argument("--lom-config", default="config/lom.yaml")
    parser.add_argument("--integrity", default="config/data_integrity.yaml")
    parser.add_argument("--replicates", type=int)
    parser.add_argument(
        "--output", default="results/data_integrity/pilot_results.json"
    )
    args = parser.parse_args()
    payload = run(
        args.experiment,
        args.lom_config,
        args.integrity,
        replicates=args.replicates,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Data-integrity results written to: {output.resolve()}")
    print(f"Technical failures: {payload['technical_failure_count']}")
    print(f"Elapsed seconds: {payload['elapsed_seconds']:.3f}")


if __name__ == "__main__":
    main()
