"""Plain federated IPTW-weighted Cox server.

The server aggregates client messages only. CSV parsing and patient DataFrames
remain encapsulated in ``PlainFederatedCoxClient`` instances.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import stats

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from centralized.reference_runner import (  # noqa: E402
    load_reference_metrics,
    metrics_to_table,
)
from client.cox_statistics import (  # noqa: E402
    LocalCoxStatistics,
    PlainFederatedCoxClient,
    RobustVarianceBroadcast,
    TieAwareRobustVarianceBroadcast,
    create_client_from_csv,
)
from evaluation.compare_results import (  # noqa: E402
    build_comparison_table,
    write_comparison_workbook,
)
from evaluation.metrics import (  # noqa: E402
    aggregate_balance_statistics,
    aggregate_survival_statistics,
    aggregate_weight_summaries,
    load_experiment_config,
    resolve_project_path,
    write_tables_workbook,
)


@dataclass(frozen=True)
class AggregatedCoxStatistics:
    beta: np.ndarray
    covariates: list[str]
    event_times: np.ndarray
    sample_size: int
    event_count: int
    treatment_counts: dict[str, int]
    s0: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    e0: np.ndarray
    e1: np.ndarray
    death_counts: np.ndarray
    tie_s0: np.ndarray
    tie_s1: np.ndarray
    tie_s2: np.ndarray
    censor_s0: np.ndarray
    censor_s1: np.ndarray


def aggregate_statistics(
    local_statistics: Sequence[LocalCoxStatistics],
) -> AggregatedCoxStatistics:
    if not local_statistics:
        raise ValueError("At least one client statistics message is required.")
    first = local_statistics[0]
    beta = np.asarray(first.beta, dtype=float)
    event_times = np.asarray(first.event_times, dtype=float)
    covariates = list(first.covariates)

    for message in local_statistics[1:]:
        if message.covariates != covariates:
            raise ValueError("Client covariate order mismatch.")
        if not np.array_equal(np.asarray(message.event_times, dtype=float), event_times):
            raise ValueError("Client event-time grids do not match.")
        if not np.allclose(np.asarray(message.beta, dtype=float), beta, atol=0, rtol=0):
            raise ValueError("Client beta values do not match the server broadcast.")

    def sum_array(name: str, dtype: Any = float) -> np.ndarray:
        return np.sum(
            [np.asarray(getattr(message, name), dtype=dtype) for message in local_statistics],
            axis=0,
        )

    return AggregatedCoxStatistics(
        beta=beta,
        covariates=covariates,
        event_times=event_times,
        sample_size=sum(message.sample_size for message in local_statistics),
        event_count=sum(message.event_count for message in local_statistics),
        treatment_counts={
            group: sum(message.treatment_counts[group] for message in local_statistics)
            for group in ("0", "1")
        },
        s0=sum_array("s0"),
        s1=sum_array("s1"),
        s2=sum_array("s2"),
        e0=sum_array("e0"),
        e1=sum_array("e1"),
        death_counts=sum_array("death_counts", int),
        tie_s0=sum_array("tie_s0"),
        tie_s1=sum_array("tie_s1"),
        tie_s2=sum_array("tie_s2"),
        censor_s0=sum_array("censor_s0"),
        censor_s1=sum_array("censor_s1"),
    )


def efron_score_information(
    statistics_message: AggregatedCoxStatistics,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return score, positive information matrix, and partial log-likelihood."""
    p = len(statistics_message.covariates)
    score = np.zeros(p)
    information = np.zeros((p, p))
    log_likelihood = 0.0

    for index, death_count_value in enumerate(statistics_message.death_counts):
        death_count = int(death_count_value)
        if death_count <= 0:
            continue
        average_weight = statistics_message.e0[index] / death_count
        score += statistics_message.e1[index]
        log_likelihood += float(statistics_message.e1[index] @ statistics_message.beta)

        for fraction in np.arange(death_count, dtype=float) / death_count:
            denominator = (
                statistics_message.s0[index]
                - fraction * statistics_message.tie_s0[index]
            )
            if denominator <= 0:
                raise FloatingPointError("Non-positive Cox risk-set denominator.")
            numerator = (
                statistics_message.s1[index]
                - fraction * statistics_message.tie_s1[index]
            )
            second_moment = (
                statistics_message.s2[index]
                - fraction * statistics_message.tie_s2[index]
            )
            mean = numerator / denominator
            score -= average_weight * mean
            information += average_weight * (
                second_moment / denominator - np.outer(mean, mean)
            )
            log_likelihood -= average_weight * np.log(denominator)
    return score, information, float(log_likelihood)


def build_robust_broadcast(
    local_statistics: Sequence[LocalCoxStatistics],
    aggregated: AggregatedCoxStatistics,
    center_order: Sequence[str],
) -> RobustVarianceBroadcast:
    """Build lifelines-compatible score-residual state from aggregate messages."""
    messages = {message.center_id: message for message in local_statistics}
    if set(messages) != set(center_order):
        raise ValueError("Robust tie center order must contain every client exactly once.")
    p = len(aggregated.covariates)
    n_times = len(aggregated.event_times)

    before_a0 = np.zeros(n_times)
    before_a1 = np.zeros((n_times, p))
    final_a0 = np.zeros(n_times)
    final_a1 = np.zeros((n_times, p))
    after_by_center = {
        center: {"a0": np.zeros(n_times), "a1": np.zeros((n_times, p))}
        for center in center_order
    }
    mean_by_center: dict[str, list[list[float] | None]] = {
        center: [None] * n_times for center in center_order
    }

    cumulative_a0 = 0.0
    cumulative_a1 = np.zeros(p)
    for time_index in range(n_times):
        before_a0[time_index] = cumulative_a0
        before_a1[time_index] = cumulative_a1

        # lifelines sorts censored rows before event rows at an equal duration.
        risk_s0 = aggregated.s0[time_index] - aggregated.censor_s0[time_index]
        risk_s1 = aggregated.s1[time_index] - aggregated.censor_s1[time_index]

        for center in center_order:
            message = messages[center]
            local_deaths = int(message.death_counts[time_index])
            if local_deaths > 1:
                raise ValueError(
                    "Exact lifelines robust-SE reproduction requires at most one "
                    f"death per center at a tied event time; {center} has "
                    f"{local_deaths} at {aggregated.event_times[time_index]}."
                )
            if local_deaths == 1:
                if risk_s0 <= 0:
                    raise FloatingPointError("Non-positive robust risk denominator.")
                risk_mean = risk_s1 / risk_s0
                mean_by_center[center][time_index] = risk_mean.tolist()
                event_weight = float(message.e0[time_index])
                cumulative_a0 += event_weight / risk_s0
                cumulative_a1 += event_weight * risk_s1 / (risk_s0 * risk_s0)
                risk_s0 -= float(message.tie_s0[time_index])
                risk_s1 -= np.asarray(message.tie_s1[time_index], dtype=float)

            after_by_center[center]["a0"][time_index] = cumulative_a0
            after_by_center[center]["a1"][time_index] = cumulative_a1

        final_a0[time_index] = cumulative_a0
        final_a1[time_index] = cumulative_a1

    return RobustVarianceBroadcast(
        event_times=aggregated.event_times.tolist(),
        covariates=list(aggregated.covariates),
        cumulative_before_a0=before_a0.tolist(),
        cumulative_before_a1=before_a1.tolist(),
        cumulative_final_a0=final_a0.tolist(),
        cumulative_final_a1=final_a1.tolist(),
        cumulative_after_by_center={
            center: {
                "a0": values["a0"].tolist(),
                "a1": values["a1"].tolist(),
            }
            for center, values in after_by_center.items()
        },
        event_mean_by_center=mean_by_center,
    )


def build_tie_aware_robust_broadcast(
    aggregated: AggregatedCoxStatistics,
) -> TieAwareRobustVarianceBroadcast:
    """Build symmetric Efron score-residual coefficients from global sums."""
    p = len(aggregated.covariates)
    n_times = len(aggregated.event_times)
    full_h0 = np.zeros(n_times)
    full_h1 = np.zeros((n_times, p))
    death_h0 = np.zeros(n_times)
    death_h1 = np.zeros((n_times, p))
    event_mean = np.zeros((n_times, p))

    for time_index, death_count_value in enumerate(aggregated.death_counts):
        death_count = int(death_count_value)
        if death_count <= 0:
            continue
        average_weight = aggregated.e0[time_index] / death_count
        for subevent in range(death_count):
            fraction = subevent / death_count
            denominator = (
                aggregated.s0[time_index]
                - fraction * aggregated.tie_s0[time_index]
            )
            numerator = (
                aggregated.s1[time_index]
                - fraction * aggregated.tie_s1[time_index]
            )
            if denominator <= 0:
                raise FloatingPointError(
                    "Non-positive tie-aware robust risk denominator."
                )
            mean = numerator / denominator
            h0 = average_weight / denominator
            h1 = h0 * mean
            full_h0[time_index] += h0
            full_h1[time_index] += h1
            symmetric_death_fraction = 1.0 - fraction
            death_h0[time_index] += symmetric_death_fraction * h0
            death_h1[time_index] += symmetric_death_fraction * h1
            event_mean[time_index] += mean / death_count

    return TieAwareRobustVarianceBroadcast(
        event_times=aggregated.event_times.tolist(),
        covariates=list(aggregated.covariates),
        full_risk_h0=full_h0.tolist(),
        full_risk_h1=full_h1.tolist(),
        tied_death_h0=death_h0.tolist(),
        tied_death_h1=death_h1.tolist(),
        tied_event_mean=event_mean.tolist(),
    )


def fit_federated_cox(
    clients: Sequence[PlainFederatedCoxClient],
    *,
    max_iter: int,
    tolerance: float,
    robust: bool,
    robust_tie_center_order: Sequence[str],
    robust_method: str = "lifelines_compatible",
) -> tuple[dict[str, Any], list[dict[str, Any]], AggregatedCoxStatistics]:
    event_times = sorted(
        {
            event_time
            for client in clients
            for event_time in client.event_times()
        }
    )
    if not event_times:
        raise ValueError("No events were reported by the clients.")
    p = len(clients[0].covariates)
    beta = np.zeros(p)
    history: list[dict[str, Any]] = []
    converged = False

    for iteration in range(1, max_iter + 1):
        local = [client.compute_statistics(beta, event_times) for client in clients]
        aggregated = aggregate_statistics(local)
        score, information, log_likelihood = efron_score_information(aggregated)
        delta = np.linalg.solve(information, score)
        beta_new = beta + delta
        row: dict[str, Any] = {
            "iteration": iteration,
            "log_likelihood": log_likelihood,
            "score_norm": float(np.linalg.norm(score)),
            "delta_norm": float(np.linalg.norm(delta)),
        }
        for index, covariate in enumerate(aggregated.covariates):
            row[f"beta_{covariate}"] = float(beta_new[index])
            row[f"score_{covariate}"] = float(score[index])
            row[f"delta_{covariate}"] = float(delta[index])
        history.append(row)
        beta = beta_new
        if np.max(np.abs(delta)) <= tolerance:
            converged = True
            break

    final_local = [client.compute_statistics(beta, event_times) for client in clients]
    final_aggregated = aggregate_statistics(final_local)
    final_score, final_information, final_log_likelihood = efron_score_information(
        final_aggregated
    )
    naive_covariance = np.linalg.inv(final_information)

    if robust:
        if robust_method == "lifelines_compatible":
            broadcast = build_robust_broadcast(
                final_local, final_aggregated, robust_tie_center_order
            )
            local_robust = [
                client.compute_robust_statistics(beta, broadcast)
                for client in clients
            ]
        elif robust_method == "efron_tie_aware":
            tie_aware_broadcast = build_tie_aware_robust_broadcast(
                final_aggregated
            )
            local_robust = [
                client.compute_tie_aware_robust_statistics(
                    beta, tie_aware_broadcast
                )
                for client in clients
            ]
        else:
            raise ValueError(f"Unsupported robust method: {robust_method}.")
        meat = np.sum(
            [np.asarray(message.meat_matrix, dtype=float) for message in local_robust],
            axis=0,
        )
        covariance = naive_covariance @ meat @ naive_covariance
    else:
        meat = None
        covariance = naive_covariance

    standard_error = np.sqrt(np.diag(covariance))
    z_value = beta / standard_error
    p_value = 2.0 * stats.norm.sf(np.abs(z_value))
    z_critical = stats.norm.ppf(0.975)
    ci_log_lower = beta - z_critical * standard_error
    ci_log_upper = beta + z_critical * standard_error

    result = {
        "converged": converged,
        "iterations": len(history),
        "tie_method": "efron",
        "robust_se": robust,
        "robust_method": robust_method if robust else "model_based",
        "log_likelihood": final_log_likelihood,
        "score_norm": float(np.linalg.norm(final_score)),
        "beta": beta.tolist(),
        "HR": np.exp(beta).tolist(),
        "SE": standard_error.tolist(),
        "CI_lower": np.exp(ci_log_lower).tolist(),
        "CI_upper": np.exp(ci_log_upper).tolist(),
        "P_value": p_value.tolist(),
        "naive_SE": np.sqrt(np.diag(naive_covariance)).tolist(),
        "information": final_information.tolist(),
        "sandwich_meat": None if meat is None else meat.tolist(),
        "robust_covariance": covariance.tolist(),
        "covariates": list(final_aggregated.covariates),
        "n_total": final_aggregated.sample_size,
        "events_total": final_aggregated.event_count,
        "n_adc": final_aggregated.treatment_counts["1"],
        "n_chemo": final_aggregated.treatment_counts["0"],
    }
    return result, history, final_aggregated


def model_result_table(result: dict[str, Any]) -> Any:
    import pandas as pd

    rows = []
    for index, covariate in enumerate(result["covariates"]):
        rows.append(
            {
                "model": "IPTW-weighted Cox",
                "covariate": covariate,
                "tie_method": result["tie_method"],
                "robust_se": result["robust_se"],
                "converged": result["converged"],
                "iterations": result["iterations"],
                "log_likelihood": result["log_likelihood"],
                "score_norm": result["score_norm"],
                "logHR": result["beta"][index],
                "HR": result["HR"][index],
                "SE": result["SE"][index],
                "naive_SE": result["naive_SE"][index],
                "CI_lower": result["CI_lower"][index],
                "CI_upper": result["CI_upper"][index],
                "P_value": result["P_value"][index],
                "n_total": result["n_total"],
                "events_total": result["events_total"],
                "n_adc": result["n_adc"],
                "n_chemo": result["n_chemo"],
            }
        )
    return pd.DataFrame(rows)


def create_clients(config: dict[str, Any], root: Path) -> list[PlainFederatedCoxClient]:
    """Start isolated client objects from configured local files."""
    return [
        create_client_from_csv(
            center_id,
            resolve_project_path(root, path),
            columns=config["columns"],
            treatment_coding=config["treatment_coding"],
            covariates=config["cox"]["covariates"],
            balance_config=config["balance"],
        )
        for center_id, path in config["paths"]["center_files"].items()
    ]


def validate_client_summaries(
    summaries: Sequence[dict[str, Any]], config: dict[str, Any]
) -> None:
    expected = config["validation"]["expected"]
    totals = {
        "n_total": sum(int(row["n"]) for row in summaries),
        "events_total": sum(int(row["events"]) for row in summaries),
        "n_adc": sum(int(row["n_adc"]) for row in summaries),
        "n_chemo": sum(int(row["n_chemo"]) for row in summaries),
    }
    failures = [
        f"{name}: actual={actual}, expected={expected[name]}"
        for name, actual in totals.items()
        if actual != int(expected[name])
    ]
    if failures:
        raise ValueError("Center validation failed: " + "; ".join(failures))


def run(config_path: str | Path) -> dict[str, Path]:
    import pandas as pd

    started = time.perf_counter()
    config, root = load_experiment_config(config_path)
    output_dir = resolve_project_path(root, config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    clients = create_clients(config, root)
    center_summaries = [client.summary() for client in clients]
    validate_client_summaries(center_summaries, config)

    fit_started = time.perf_counter()
    result, history, final_aggregated = fit_federated_cox(
        clients,
        max_iter=int(config["cox"]["max_iter"]),
        tolerance=float(config["cox"]["tolerance"]),
        robust=bool(config["cox"]["robust_se"]),
        robust_tie_center_order=config["cox"]["robust_tie_center_order"],
    )
    fit_seconds = time.perf_counter() - fit_started

    event_grid = final_aggregated.event_times.tolist()
    survival = aggregate_survival_statistics(
        [client.compute_survival_statistics(event_grid) for client in clients],
        tau=24.0,
    )
    smd = aggregate_balance_statistics(
        [client.balance_statistics() for client in clients]
    )
    weights = aggregate_weight_summaries(
        [client.weight_summary() for client in clients]
    )
    model_table = model_result_table(result)
    history_table = pd.DataFrame(history)
    center_table = pd.DataFrame(center_summaries)

    results_path = output_dir / "federated_cox_results.xlsx"
    write_tables_workbook(
        results_path,
        {
            "Model_Result": model_table,
            "Iteration_History": history_table,
            "Center_Summary": center_table,
            "RMST_24": survival,
            "SMD_After_IPTW": smd,
            "Weight_Summary": weights,
        },
    )

    reference_metrics = load_reference_metrics(
        resolve_project_path(root, config["paths"]["reference_output"]),
        analysis_name=config["cox"]["target_model"],
        variable=config["cox"]["covariates"][0],
    )
    federated_metrics = {
        "logHR": float(model_table["logHR"].iloc[0]),
        "HR": float(model_table["HR"].iloc[0]),
        "SE": float(model_table["SE"].iloc[0]),
        "CI_lower": float(model_table["CI_lower"].iloc[0]),
        "CI_upper": float(model_table["CI_upper"].iloc[0]),
        "P_value": float(model_table["P_value"].iloc[0]),
        "n_total": float(result["n_total"]),
        "events_total": float(result["events_total"]),
        "n_adc": float(result["n_adc"]),
        "n_chemo": float(result["n_chemo"]),
        "RMST_difference_24": float(
            survival["RMST_difference_ADC_minus_Chemo"].iloc[0]
        ),
        "max_SMD_after_IPTW": float(smd["SMD_after_IPTW"].max()),
    }
    comparison = build_comparison_table(
        reference_metrics,
        federated_metrics,
        tolerance=float(config["validation"]["strict_abs_diff"]),
    )
    comparison_path = output_dir / "centralized_vs_federated.xlsx"
    metadata = pd.DataFrame(
        [
            {
                "stage": "Stage 2A Plain Federated Weighted Cox",
                "server_reads_patient_csv": False,
                "client_messages_only": True,
                "tie_method": config["cox"]["tie_method"],
                "robust_se": config["cox"]["robust_se"],
                "all_metrics_pass": bool(comparison["Pass"].all()),
            }
        ]
    )
    write_comparison_workbook(comparison_path, comparison, metadata)

    reference_used_path = output_dir / "centralized_reference_used.xlsx"
    write_tables_workbook(
        reference_used_path,
        {"Reference_Metrics": metrics_to_table(reference_metrics)},
    )

    total_seconds = time.perf_counter() - started
    runtime_path = output_dir / "federated_runtime.txt"
    runtime_payload = {
        "stage": "Stage 2A Plain Federated Weighted Cox",
        "client_count": len(clients),
        "event_time_count": len(event_grid),
        "iterations": result["iterations"],
        "converged": result["converged"],
        "fit_seconds": fit_seconds,
        "total_seconds": total_seconds,
        "server_reads_patient_csv": False,
        "all_comparison_metrics_pass": bool(comparison["Pass"].all()),
    }
    runtime_path.write_text(
        "\n".join(f"{key}: {value}" for key, value in runtime_payload.items()) + "\n",
        encoding="utf-8",
    )
    (output_dir / "federated_result.json").write_text(
        json.dumps(
            {
                "model": result,
                "federated_metrics": federated_metrics,
                "comparison_all_pass": bool(comparison["Pass"].all()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if not result["converged"]:
        raise RuntimeError("Federated Newton-Raphson did not converge.")
    if not bool(comparison["Pass"].all()):
        mismatch_path = output_dir / "mismatch_report.md"
        failed = comparison.loc[~comparison["Pass"]]
        lines = [
            "# Stage 2 mismatch report",
            "",
            "The following metrics exceeded their configured tolerances:",
            "",
        ]
        for row in failed.itertuples(index=False):
            lines.append(
                f"- {row.Metric}: centralized={getattr(row, '_1')}, "
                f"federated={getattr(row, '_2')}, "
                f"absolute_difference={getattr(row, '_3')}."
            )
        lines.extend(
            [
                "",
                "Check treatment coding, precomputed IPTW, Efron ties, and robust SE.",
            ]
        )
        mismatch_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "results": results_path,
        "comparison": comparison_path,
        "reference_used": reference_used_path,
        "runtime": runtime_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment.yaml")
    args = parser.parse_args()
    outputs = run(args.config)
    print("Plain federated weighted Cox completed.")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
