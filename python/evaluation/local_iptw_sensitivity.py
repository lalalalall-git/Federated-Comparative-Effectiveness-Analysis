"""Run the Stage 2B local-IPTW sensitivity analysis.

This path fits one propensity-score model per center. It is not a strict
replacement for the Stage 2A centralized/precomputed-weight reproduction.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from lifelines import CoxPHFitter

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from centralized.reference_runner import load_reference_metrics  # noqa: E402
from client.cox_statistics import PlainFederatedCoxClient  # noqa: E402
from client.data_loader import load_center_data  # noqa: E402
from client.iptw import estimate_local_iptw  # noqa: E402
from client.time_protocol import canonicalize_months  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    aggregate_balance_statistics,
    aggregate_survival_statistics,
    load_experiment_config,
    resolve_project_path,
)
from server.federated_server import fit_federated_cox, model_result_table  # noqa: E402


def _required_columns(config: dict[str, Any]) -> list[str]:
    columns = config["columns"]
    required = [
        columns["patient_id"],
        columns["center_id"],
        columns["treatment"],
        columns["time"],
        columns["event"],
        columns["weight"],
        *config["cox"]["covariates"],
        *config["balance"].get("continuous", {}).values(),
        *(spec["column"] for spec in config["balance"].get("binary", {}).values()),
        *config["balance"].get("multicategory", {}).values(),
    ]
    return list(dict.fromkeys(required))


def build_local_iptw_clients(
    config: dict[str, Any], root: Path
) -> tuple[list[PlainFederatedCoxClient], list[pd.DataFrame], list[dict[str, Any]]]:
    columns = config["columns"]
    local_columns = dict(columns)
    local_columns["weight"] = "iptw_local"
    clients = []
    weighted_frames = []
    diagnostics = []
    for center_id, relative_path in config["paths"]["center_files"].items():
        frame = load_center_data(
            center_id,
            resolve_project_path(root, relative_path),
            _required_columns(config),
            column_map=columns,
            treatment_coding=config["treatment_coding"],
        )
        weighted, info = estimate_local_iptw(
            frame,
            treatment_col=columns["treatment_numeric"],
            output_col=local_columns["weight"],
        )
        info = {"center_id": center_id, **info}
        diagnostics.append(info)
        weighted_frames.append(weighted)
        clients.append(
            PlainFederatedCoxClient(
                center_id,
                weighted,
                columns=local_columns,
                covariates=config["cox"]["covariates"],
                balance_config=config["balance"],
            )
        )
    return clients, weighted_frames, diagnostics


def run(config_path: str | Path) -> dict[str, Any]:
    started = time.perf_counter()
    config, root = load_experiment_config(config_path)
    clients, weighted_frames, diagnostics = build_local_iptw_clients(config, root)
    result, history, aggregated = fit_federated_cox(
        clients,
        max_iter=int(config["cox"]["max_iter"]),
        tolerance=float(config["cox"]["tolerance"]),
        robust=bool(config["cox"]["robust_se"]),
        robust_tie_center_order=config["cox"]["robust_tie_center_order"],
    )
    model = model_result_table(result).iloc[0]
    event_grid = aggregated.event_times.tolist()
    survival = aggregate_survival_statistics(
        [client.compute_survival_statistics(event_grid) for client in clients],
        tau=24.0,
    )
    smd = aggregate_balance_statistics(
        [client.balance_statistics() for client in clients]
    )

    pooled = pd.concat(weighted_frames, ignore_index=True)
    pooled["bi_efs_time"] = canonicalize_months(
        pooled["bi_efs_time"].to_numpy(dtype=float)
    )
    cph = CoxPHFitter()
    cph.fit(
        pooled[["bi_efs_time", "bi_efs_event", "trt_adc", "iptw_local"]],
        duration_col="bi_efs_time",
        event_col="bi_efs_event",
        weights_col="iptw_local",
        robust=True,
        formula="trt_adc",
    )
    pooled_row = cph.summary.loc["trt_adc"]
    pooled_metrics = {
        "logHR": float(pooled_row["coef"]),
        "HR": float(pooled_row["exp(coef)"]),
        "SE": float(pooled_row["se(coef)"]),
        "CI_lower": float(pooled_row["exp(coef) lower 95%"]),
        "CI_upper": float(pooled_row["exp(coef) upper 95%"]),
        "P_value": float(pooled_row["p"]),
    }
    local_federated_metrics = {
        "logHR": float(model["logHR"]),
        "HR": float(model["HR"]),
        "SE": float(model["SE"]),
        "CI_lower": float(model["CI_lower"]),
        "CI_upper": float(model["CI_upper"]),
        "P_value": float(model["P_value"]),
        "RMST_difference_24": float(
            survival["RMST_difference_ADC_minus_Chemo"].iloc[0]
        ),
        "max_SMD_after_IPTW": float(smd["SMD_after_IPTW"].max()),
    }
    centralized = load_reference_metrics(
        resolve_project_path(root, config["paths"]["reference_output"]),
        analysis_name=config["cox"]["target_model"],
        variable=config["cox"]["covariates"][0],
    )
    pooled_comparison = [
        {
            "metric": metric,
            "pooled_local_weight_result": pooled_metrics[metric],
            "federated_local_weight_result": local_federated_metrics[metric],
            "absolute_difference": abs(
                pooled_metrics[metric] - local_federated_metrics[metric]
            ),
            "pass_1e_6": abs(
                pooled_metrics[metric] - local_federated_metrics[metric]
            )
            <= 1e-6,
        }
        for metric in pooled_metrics
    ]
    central_sensitivity = [
        {
            "metric": metric,
            "centralized_precomputed_iptw": float(centralized[metric]),
            "local_iptw_federated": float(local_federated_metrics[metric]),
            "difference_local_minus_centralized": float(
                local_federated_metrics[metric] - centralized[metric]
            ),
            "absolute_difference": abs(
                local_federated_metrics[metric] - centralized[metric]
            ),
            "interpretation": "sensitivity only; strict 1e-6 is not applicable",
        }
        for metric in (
            "logHR",
            "HR",
            "SE",
            "CI_lower",
            "CI_upper",
            "P_value",
            "RMST_difference_24",
            "max_SMD_after_IPTW",
        )
    ]
    return {
        "stage": "Stage 2B Local IPTW sensitivity",
        "seed": int(config["seed"]),
        "weight_scope": "one PS model and local 1%/99% truncation per center",
        "strict_reference_claim": False,
        "result": result,
        "iteration_history": history,
        "diagnostics": diagnostics,
        "pooled_local_iptw_metrics": pooled_metrics,
        "local_federated_metrics": local_federated_metrics,
        "pooled_vs_federated": pooled_comparison,
        "centralized_vs_local_sensitivity": central_sensitivity,
        "rmst": survival.to_dict(orient="records"),
        "smd": smd.to_dict(orient="records"),
        "runtime_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument(
        "--output",
        default="results/federated/local_iptw_sensitivity.json",
    )
    args = parser.parse_args()
    payload = run(args.config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Local IPTW sensitivity written to: {output.resolve()}")
    print(
        "Strict pooled-local-IPTW reproduction: "
        f"{all(row['pass_1e_6'] for row in payload['pooled_vs_federated'])}"
    )
    print(
        "Centers with separation risk: "
        + ", ".join(
            row["center_id"]
            for row in payload["diagnostics"]
            if row["separation_risk"]
        )
    )


if __name__ == "__main__":
    main()
