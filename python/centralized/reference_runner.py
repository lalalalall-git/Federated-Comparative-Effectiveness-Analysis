"""Read the existing centralized output without modifying reference files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from evaluation.metrics import (  # noqa: E402
    load_experiment_config,
    resolve_project_path,
    write_tables_workbook,
)


def load_reference_metrics(
    reference_output: str | Path,
    *,
    analysis_name: str = "IPTW-weighted Cox",
    variable: str = "trt_adc",
) -> dict[str, float]:
    path = Path(reference_output)
    cox = pd.read_excel(path, sheet_name="cox_results")
    match = cox.loc[
        cox["analysis"].eq(analysis_name) & cox["variable"].eq(variable)
    ]
    if len(match) != 1:
        raise ValueError(
            f"Expected exactly one {analysis_name!r}/{variable!r} row in {path}."
        )
    model = match.iloc[0]

    descriptive = pd.read_excel(path, sheet_name="descriptive").set_index("metric")["value"]
    rmst = pd.read_excel(path, sheet_name="rmst_24").iloc[0]
    smd = pd.read_excel(path, sheet_name="smd_before_after_iptw")
    weight_info = pd.read_excel(path, sheet_name="iptw_weight_info").iloc[0]

    return {
        "logHR": float(model["logHR"]),
        "HR": float(model["HR"]),
        "SE": float(model["SE"]),
        "CI_lower": float(model["CI_lower"]),
        "CI_upper": float(model["CI_upper"]),
        "P_value": float(model["p_value"]),
        "n_total": float(descriptive["n_total"]),
        "events_total": float(descriptive["BI_EFS_events_total"]),
        "n_adc": float(descriptive["n_ADC_Immuno"]),
        "n_chemo": float(descriptive["n_Chemo_Immuno"]),
        "RMST_difference_24": float(
            rmst["RMST_difference_ADC_minus_Chemo"]
        ),
        "max_SMD_after_IPTW": float(smd["SMD_after_IPTW"].max()),
        "weight_mean": float(weight_info["truncated_weight_mean"]),
        "weight_min": float(weight_info["truncated_weight_min"]),
        "weight_max": float(weight_info["truncated_weight_max"]),
    }


def metrics_to_table(metrics: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Metric": key, "Centralized Reference": value} for key, value in metrics.items()]
    )


def run(config_path: str | Path) -> Path:
    config, root = load_experiment_config(config_path)
    reference_output = resolve_project_path(root, config["paths"]["reference_output"])
    output_dir = resolve_project_path(root, config["paths"]["output_dir"])
    metrics = load_reference_metrics(
        reference_output,
        analysis_name=config["cox"]["target_model"],
        variable=config["cox"]["covariates"][0],
    )
    return write_tables_workbook(
        output_dir / "centralized_reference_used.xlsx",
        {"Reference_Metrics": metrics_to_table(metrics)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment.yaml")
    args = parser.parse_args()
    output = run(args.config)
    print(f"Centralized reference summary written to: {output}")


if __name__ == "__main__":
    main()

