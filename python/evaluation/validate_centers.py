"""Validate the four center CSV files before federated fitting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from client.cox_statistics import create_client_from_csv  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    load_experiment_config,
    resolve_project_path,
    write_tables_workbook,
)


def validate(config_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    config, root = load_experiment_config(config_path)
    columns = config["columns"]
    clients = []
    for center_id, relative_path in config["paths"]["center_files"].items():
        clients.append(
            create_client_from_csv(
                center_id,
                resolve_project_path(root, relative_path),
                columns=columns,
                treatment_coding=config["treatment_coding"],
                covariates=config["cox"]["covariates"],
                balance_config=config["balance"],
            )
        )

    summaries = pd.DataFrame([client.summary() for client in clients])
    expected_centers = config["validation"]["expected_centers"]
    checks = []
    for row in summaries.itertuples(index=False):
        expected = expected_centers[row.center_id]
        checks.extend(
            [
                {
                    "Check": f"{row.center_id} sample size",
                    "Actual": row.n,
                    "Expected": expected["n"],
                    "Pass": row.n == expected["n"],
                },
                {
                    "Check": f"{row.center_id} event count",
                    "Actual": row.events,
                    "Expected": expected["events"],
                    "Pass": row.events == expected["events"],
                },
                {
                    "Check": f"{row.center_id} patient IDs unique",
                    "Actual": row.unique_patient_ids,
                    "Expected": row.n,
                    "Pass": row.unique_patient_ids == row.n,
                },
            ]
        )

    expected = config["validation"]["expected"]
    totals = {
        "n_total": int(summaries["n"].sum()),
        "events_total": int(summaries["events"].sum()),
        "n_adc": int(summaries["n_adc"].sum()),
        "n_chemo": int(summaries["n_chemo"].sum()),
    }
    for name, actual in totals.items():
        checks.append(
            {
                "Check": name,
                "Actual": actual,
                "Expected": int(expected[name]),
                "Pass": actual == int(expected[name]),
            }
        )
    check_table = pd.DataFrame(checks)
    return summaries, check_table, bool(check_table["Pass"].all())


def run(config_path: str | Path) -> Path:
    config, root = load_experiment_config(config_path)
    summaries, checks, all_pass = validate(config_path)
    output = resolve_project_path(root, config["paths"]["output_dir"]) / (
        "data_validation_report.xlsx"
    )
    write_tables_workbook(
        output,
        {
            "Center_Summary": summaries,
            "Validation_Checks": checks,
            "Status": pd.DataFrame([{"all_checks_pass": all_pass}]),
        },
    )
    if not all_pass:
        raise SystemExit("Center data validation failed; federated fitting was not started.")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment.yaml")
    args = parser.parse_args()
    output = run(args.config)
    print(f"Center validation passed. Report written to: {output}")


if __name__ == "__main__":
    main()

