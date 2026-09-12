"""Shared configuration, workbook, RMST, and SMD helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yaml
from openpyxl import load_workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side


HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
SECTION_FILL = PatternFill("solid", fgColor="D9EAF7")
PASS_FILL = PatternFill("solid", fgColor="E2F0D9")
FAIL_FILL = PatternFill("solid", fgColor="FCE4D6")
HEADER_FONT = Font(color="FFFFFF", bold=True)
THIN_GRAY = Side(style="thin", color="D9E2F3")


def load_experiment_config(config_path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    project_root = path.parent.parent
    return config, project_root


def resolve_project_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def write_tables_workbook(
    output_path: str | Path,
    tables: Mapping[str, pd.DataFrame],
    *,
    number_precision: int = 9,
) -> Path:
    """Write compact, styled report tables without altering source data."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, table in tables.items():
            table.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    workbook = load_workbook(path)
    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.sheet_view.showGridLines = False
        if worksheet.max_row >= 1 and worksheet.max_column >= 1:
            for cell in worksheet[1]:
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
                cell.alignment = Alignment(horizontal="center", vertical="center")
            worksheet.auto_filter.ref = worksheet.dimensions

        for row in worksheet.iter_rows(min_row=2):
            for cell in row:
                cell.border = Border(bottom=THIN_GRAY)
                cell.alignment = Alignment(
                    horizontal="right" if isinstance(cell.value, (int, float)) else "left",
                    vertical="center",
                )
                if isinstance(cell.value, float):
                    cell.number_format = "0." + ("0" * number_precision)

        for column_cells in worksheet.columns:
            values = [str(cell.value) if cell.value is not None else "" for cell in column_cells]
            width = min(max(max((len(value) for value in values), default=0) + 2, 10), 36)
            worksheet.column_dimensions[column_cells[0].column_letter].width = width

        header_names = {cell.value: cell.column for cell in worksheet[1]}
        for pass_name in ("Pass", "pass"):
            if pass_name in header_names and worksheet.max_row >= 2:
                column = worksheet.cell(1, header_names[pass_name]).column_letter
                data_range = f"{column}2:{column}{worksheet.max_row}"
                worksheet.conditional_formatting.add(
                    data_range,
                    CellIsRule(operator="equal", formula=["TRUE"], fill=PASS_FILL),
                )
                worksheet.conditional_formatting.add(
                    data_range,
                    CellIsRule(operator="equal", formula=["FALSE"], fill=FAIL_FILL),
                )
    workbook.save(path)
    return path


def aggregate_weight_summaries(
    summaries: Iterable[Mapping[str, float | int | str]]
) -> pd.DataFrame:
    rows = [dict(summary) for summary in summaries]
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    total_n = float(table["n"].sum())
    global_row = {
        "center_id": "Global",
        "n": int(total_n),
        "weight_sum": float(table["weight_sum"].sum()),
        "weight_mean": float(table["weight_sum"].sum() / total_n),
        "weight_min": float(table["weight_min"].min()),
        "weight_max": float(table["weight_max"].max()),
    }
    return pd.concat([table, pd.DataFrame([global_row])], ignore_index=True)


def aggregate_balance_statistics(
    local_summaries: Iterable[Mapping[str, Any]]
) -> pd.DataFrame:
    summaries = list(local_summaries)
    if not summaries:
        return pd.DataFrame(columns=["variable", "SMD_after_IPTW"])

    rows: list[dict[str, float | str]] = []

    for variable in summaries[0]["continuous"]:
        moments = {
            group: {"sum_w": 0.0, "sum_wx": 0.0, "sum_wx2": 0.0}
            for group in ("0", "1")
        }
        for summary in summaries:
            for group in ("0", "1"):
                for key in moments[group]:
                    moments[group][key] += summary["continuous"][variable][group][key]

        mean = {
            group: moments[group]["sum_wx"] / moments[group]["sum_w"]
            for group in ("0", "1")
        }
        variance = {
            group: max(
                moments[group]["sum_wx2"] / moments[group]["sum_w"]
                - mean[group] ** 2,
                0.0,
            )
            for group in ("0", "1")
        }
        denominator = np.sqrt((variance["1"] + variance["0"]) / 2.0)
        smd = 0.0 if denominator == 0 else abs((mean["1"] - mean["0"]) / denominator)
        rows.append({"variable": variable, "SMD_after_IPTW": float(smd)})

    for variable in summaries[0]["binary"]:
        totals = {
            group: {"sum_w": 0.0, "sum_w_positive": 0.0}
            for group in ("0", "1")
        }
        for summary in summaries:
            for group in ("0", "1"):
                for key in totals[group]:
                    totals[group][key] += summary["binary"][variable][group][key]
        proportions = {
            group: totals[group]["sum_w_positive"] / totals[group]["sum_w"]
            for group in ("0", "1")
        }
        pooled = (
            proportions["1"] * (1.0 - proportions["1"])
            + proportions["0"] * (1.0 - proportions["0"])
        ) / 2.0
        smd = (
            0.0
            if pooled <= 0
            else abs((proportions["1"] - proportions["0"]) / np.sqrt(pooled))
        )
        rows.append({"variable": variable, "SMD_after_IPTW": float(smd)})

    for variable in summaries[0]["multicategory"]:
        levels = sorted(
            {
                level
                for summary in summaries
                for group in ("0", "1")
                for level in summary["multicategory"][variable][group]
            }
        )
        weighted_counts = {
            group: {level: 0.0 for level in levels} for group in ("0", "1")
        }
        for summary in summaries:
            for group in ("0", "1"):
                for level, value in summary["multicategory"][variable][group].items():
                    weighted_counts[group][level] += value
        proportions = {}
        for group in ("0", "1"):
            total = sum(weighted_counts[group].values())
            proportions[group] = np.array(
                [weighted_counts[group][level] / total for level in levels], dtype=float
            )
        difference = proportions["1"] - proportions["0"]
        covariance_1 = np.diag(proportions["1"]) - np.outer(
            proportions["1"], proportions["1"]
        )
        covariance_0 = np.diag(proportions["0"]) - np.outer(
            proportions["0"], proportions["0"]
        )
        pooled = (covariance_1 + covariance_0) / 2.0
        smd = float(np.sqrt(difference @ np.linalg.pinv(pooled) @ difference))
        rows.append({"variable": variable, "SMD_after_IPTW": smd})
    return pd.DataFrame(rows)


def aggregate_survival_statistics(
    local_summaries: Iterable[Any],
    *,
    tau: float = 24.0,
) -> pd.DataFrame:
    summaries = list(local_summaries)
    if not summaries:
        raise ValueError("At least one local survival summary is required.")
    event_times = np.asarray(summaries[0].event_times, dtype=float)
    rows = []
    rmst_by_group: dict[str, float] = {}

    for group, label in (("1", "ADC-Immuno"), ("0", "Chemo-Immuno")):
        at_risk = np.sum(
            [np.asarray(summary.group_at_risk[group], dtype=float) for summary in summaries],
            axis=0,
        )
        events = np.sum(
            [np.asarray(summary.group_events[group], dtype=float) for summary in summaries],
            axis=0,
        )
        survival = 1.0
        last_time = 0.0
        rmst = 0.0
        for time, risk_count, event_count in zip(event_times, at_risk, events):
            if time > tau:
                break
            rmst += survival * (time - last_time)
            if risk_count > 0:
                survival *= 1.0 - event_count / risk_count
            last_time = time
        rmst += survival * (tau - last_time)
        rmst_by_group[group] = float(rmst)
        rows.append(
            {
                "group": label,
                "n": int(sum(s.group_sample_size[group] for s in summaries)),
                "events": int(sum(s.group_event_count[group] for s in summaries)),
                "tau_months": tau,
                "RMST": float(rmst),
            }
        )

    difference = rmst_by_group["1"] - rmst_by_group["0"]
    for row in rows:
        row["RMST_difference_ADC_minus_Chemo"] = float(difference)
    return pd.DataFrame(rows)


def aggregate_weighted_survival_statistics(
    local_summaries: Iterable[Any],
    *,
    tau: float = 24.0,
    numerical_tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Aggregate IPTW KM/RMST point estimates from center-level risk-set sums.

    The effective risk-set size is a diagnostic only. No standard error is
    reported because a fixed-weight Greenwood approximation would omit
    propensity-score estimation and between-arm covariance.
    """
    summaries = list(local_summaries)
    if not summaries:
        raise ValueError("At least one local weighted survival summary is required.")
    event_times = np.asarray(summaries[0].event_times, dtype=float)
    if tau <= 0:
        raise ValueError("RMST truncation time must be positive.")
    if numerical_tolerance < 0:
        raise ValueError("Numerical tolerance must be non-negative.")
    if any(
        not np.array_equal(
            np.asarray(summary.event_times, dtype=float), event_times
        )
        for summary in summaries[1:]
    ):
        raise ValueError("Local weighted survival event-time grids do not match.")

    rows: list[dict[str, float | int | str]] = []
    rmst_by_group: dict[str, float] = {}
    for group, label in (("1", "ADC-Immuno"), ("0", "Chemo-Immuno")):
        weighted_at_risk = np.sum(
            [
                np.asarray(summary.group_weighted_at_risk[group], dtype=float)
                for summary in summaries
            ],
            axis=0,
        )
        weighted_at_risk_squared = np.sum(
            [
                np.asarray(
                    summary.group_weighted_at_risk_squared[group], dtype=float
                )
                for summary in summaries
            ],
            axis=0,
        )
        weighted_events = np.sum(
            [
                np.asarray(summary.group_weighted_events[group], dtype=float)
                for summary in summaries
            ],
            axis=0,
        )

        survival = 1.0
        last_time = 0.0
        rmst = 0.0
        minimum_effective_risk_set = np.inf
        for time, risk_weight, risk_weight_sq, event_weight in zip(
            event_times,
            weighted_at_risk,
            weighted_at_risk_squared,
            weighted_events,
        ):
            if time > tau:
                break
            rmst += survival * (time - last_time)
            if risk_weight < -numerical_tolerance:
                raise ValueError("Negative weighted risk-set sum.")
            if event_weight < -numerical_tolerance:
                raise ValueError("Negative weighted event sum.")
            risk_weight = max(float(risk_weight), 0.0)
            event_weight = max(float(event_weight), 0.0)
            if risk_weight > 0:
                hazard_increment = float(event_weight / risk_weight)
                if hazard_increment > 1.0 + numerical_tolerance:
                    raise ValueError("Invalid weighted KM hazard increment.")
                survival *= 1.0 - min(max(hazard_increment, 0.0), 1.0)
                if risk_weight_sq > 0:
                    minimum_effective_risk_set = min(
                        minimum_effective_risk_set,
                        float(risk_weight**2 / risk_weight_sq),
                    )
            last_time = float(time)
        rmst += survival * max(tau - last_time, 0.0)
        rmst_by_group[group] = float(rmst)
        rows.append(
            {
                "group": label,
                "n": int(sum(s.group_sample_size[group] for s in summaries)),
                "events": int(sum(s.group_event_count[group] for s in summaries)),
                "tau_months": float(tau),
                "weighted_RMST": float(rmst),
                "weighted_survival_at_tau": float(survival),
                "minimum_effective_risk_set_through_tau": (
                    float(minimum_effective_risk_set)
                    if np.isfinite(minimum_effective_risk_set)
                    else np.nan
                ),
            }
        )

    difference = rmst_by_group["1"] - rmst_by_group["0"]
    for row in rows:
        row["weighted_RMST_difference_ADC_minus_Chemo"] = float(difference)
        row["uncertainty_note"] = (
            "Point estimate only; no fixed-weight Greenwood SE is reported."
        )
    return pd.DataFrame(rows)
