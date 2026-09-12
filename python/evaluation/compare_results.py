"""Compare centralized and federated metrics with explicit tolerances."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Mapping

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from centralized.reference_runner import load_reference_metrics  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    load_experiment_config,
    resolve_project_path,
    write_tables_workbook,
)


DEFAULT_METRIC_ORDER = [
    "logHR",
    "HR",
    "SE",
    "CI_lower",
    "CI_upper",
    "P_value",
    "n_total",
    "events_total",
    "n_adc",
    "n_chemo",
    "RMST_difference_24",
    "max_SMD_after_IPTW",
]


def build_comparison_table(
    centralized: Mapping[str, float],
    federated: Mapping[str, float],
    *,
    tolerance: float,
) -> pd.DataFrame:
    rows = []
    for metric in DEFAULT_METRIC_ORDER:
        if metric not in centralized or metric not in federated:
            continue
        allowed = 0.0 if metric in {"n_total", "events_total", "n_adc", "n_chemo"} else tolerance
        difference = abs(float(centralized[metric]) - float(federated[metric]))
        rows.append(
            {
                "Metric": metric,
                "Centralized Reference": float(centralized[metric]),
                "Federated Output": float(federated[metric]),
                "Absolute Difference": difference,
                "Allowed Difference": allowed,
                "Pass": bool(difference <= allowed),
            }
        )
    return pd.DataFrame(rows)


def write_comparison_workbook(
    output_path: str | Path,
    comparison: pd.DataFrame,
    metadata: pd.DataFrame,
) -> Path:
    return write_tables_workbook(
        output_path,
        {"Comparison": comparison, "Run_Metadata": metadata},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument(
        "--federated-results",
        default=None,
        help="Defaults to results/federated/federated_cox_results.xlsx.",
    )
    args = parser.parse_args()

    config, root = load_experiment_config(args.config)
    reference = load_reference_metrics(
        resolve_project_path(root, config["paths"]["reference_output"]),
        analysis_name=config["cox"]["target_model"],
        variable=config["cox"]["covariates"][0],
    )
    result_path = (
        Path(args.federated_results)
        if args.federated_results
        else resolve_project_path(root, config["paths"]["output_dir"])
        / "federated_cox_results.xlsx"
    )
    model = pd.read_excel(result_path, sheet_name="Model_Result").iloc[0]
    rmst = pd.read_excel(result_path, sheet_name="RMST_24")
    smd = pd.read_excel(result_path, sheet_name="SMD_After_IPTW")
    federated = {
        key: float(model[key])
        for key in (
            "logHR",
            "HR",
            "SE",
            "CI_lower",
            "CI_upper",
            "P_value",
            "n_total",
            "events_total",
            "n_adc",
            "n_chemo",
        )
    }
    federated["RMST_difference_24"] = float(
        rmst["RMST_difference_ADC_minus_Chemo"].iloc[0]
    )
    federated["max_SMD_after_IPTW"] = float(smd["SMD_after_IPTW"].max())
    comparison = build_comparison_table(
        reference,
        federated,
        tolerance=float(config["validation"]["strict_abs_diff"]),
    )
    output = resolve_project_path(root, config["paths"]["output_dir"]) / (
        "centralized_vs_federated.xlsx"
    )
    write_comparison_workbook(
        output,
        comparison,
        pd.DataFrame([{"source": str(result_path), "all_pass": bool(comparison["Pass"].all())}]),
    )
    print(f"Comparison written to: {output}")


if __name__ == "__main__":
    main()

