"""Run phase B1: 20 deterministic prescreen replications per formal scenario.

This phase validates the DGP, oracle stability, implementation equivalence,
failure recording, runtime, and output size. It intentionally does not report
bias, RMSE, coverage, type-I error, power, or generalizability.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping

import numpy as np

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from simulation.dgp import (
    deterministic_replication_seed,
    generate_multicenter_data,
    load_simulation_configuration,
)
from simulation.methods import run_all_pilot_methods
from simulation.oracle import estimate_oracle_targets


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _compact_method(result: Mapping[str, Any]) -> dict[str, Any]:
    keep = {
        "method",
        "status",
        "error",
        "ps_parameters",
        "ps_parameter_names",
        "ps_diagnostics",
        "ps_iterations",
        "truncation_lower",
        "truncation_upper",
        "max_weight",
        "q99_weight",
        "effective_sample_size",
        "truncated_weight_fraction",
        "max_SMD",
        "smd_above_0_10_count",
        "weighted_RMST_difference",
        "logHR",
        "HR",
        "robust_SE",
        "CI_lower",
        "CI_upper",
        "P_value",
        "local_diagnostics",
        "failed_centers",
        "Q",
        "Q_df",
        "tau2_DL",
        "random_logHR",
        "random_HR",
        "random_SE",
    }
    return {key: _jsonable(value) for key, value in result.items() if key in keep}


def _evaluate_replication(
    scenario: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    methods: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> list[str]:
    failures: list[str] = []
    treatment_error = abs(
        float(diagnostics["treatment_prevalence"])
        - float(scenario["target_treatment_prevalence"])
    )
    if treatment_error > float(
        acceptance["treatment_prevalence_replication_absolute_error"]
    ):
        failures.append("realized treatment prevalence outside prescreen tolerance")
    censoring_error = abs(
        float(diagnostics["censoring_rate"])
        - float(scenario["censoring_rate"])
    )
    if censoring_error > float(acceptance["censoring_rate_absolute_error"]):
        failures.append("realized censoring outside ±3 percentage points")
    if methods.get("M1", {}).get("status") != "PASS":
        failures.append("M1 failed")
    if methods.get("M4", {}).get("status") != "PASS":
        failures.append("M4 failed")
    comparison = methods.get("M4_vs_M1")
    if comparison is None:
        failures.append("M4/M1 comparison unavailable")
    else:
        for metric, tolerance in acceptance["m4_vs_m1"].items():
            if float(comparison[metric]) > float(tolerance):
                failures.append(
                    f"{metric}={float(comparison[metric]):.4g} "
                    f"exceeded {float(tolerance):.4g}"
                )
    return failures


def _run_replication(task: Mapping[str, Any]) -> dict[str, Any]:
    scenario = dict(task["scenario"])
    replication_id = int(task["replication_id"])
    seed = int(task["seed"])
    acceptance = dict(task["acceptance"])
    started = time.perf_counter()
    try:
        data, diagnostics = generate_multicenter_data(
            scenario,
            replication_id=replication_id,
            seed=seed,
        )
        methods = run_all_pilot_methods(data, scenario)
        gate_failures = _evaluate_replication(
            scenario, diagnostics, methods, acceptance
        )
        compact_methods = {
            name: (
                _jsonable(result)
                if name == "M4_vs_M1"
                else _compact_method(result)
            )
            for name, result in methods.items()
        }
        return {
            "scenario_id": scenario["scenario_id"],
            "replication_id": replication_id,
            "seed": seed,
            "status": "PASS" if not gate_failures else "FAIL",
            "runtime_seconds": time.perf_counter() - started,
            "diagnostics": _jsonable(diagnostics),
            "methods": compact_methods,
            "gate_failures": gate_failures,
        }
    except Exception as exc:  # retained as a full failed replication
        return {
            "scenario_id": scenario["scenario_id"],
            "replication_id": replication_id,
            "seed": seed,
            "status": "FAIL",
            "runtime_seconds": time.perf_counter() - started,
            "diagnostics": {},
            "methods": {},
            "gate_failures": [f"unhandled replication error: {type(exc).__name__}: {exc}"],
        }


def _percentile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q, method="linear"))


def _method_success(rows: list[dict[str, Any]], method: str) -> int:
    return sum(
        row["methods"].get(method, {}).get("status") == "PASS" for row in rows
    )


def _scenario_summary(
    scenario: Mapping[str, Any],
    rows: list[dict[str, Any]],
    oracle: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> dict[str, Any]:
    usable = [row for row in rows if row["diagnostics"]]
    if not usable:
        return {
            "scenario_id": scenario["scenario_id"],
            "gate": "FAIL",
            "reason": "No replication produced DGP diagnostics.",
        }
    diagnostics = [row["diagnostics"] for row in usable]
    comparisons = [
        row["methods"]["M4_vs_M1"]
        for row in usable
        if "M4_vs_M1" in row["methods"]
    ]
    equivalence_maxima = {
        metric: (
            max(float(item[metric]) for item in comparisons)
            if comparisons
            else float("inf")
        )
        for metric in acceptance["m4_vs_m1"]
    }
    treatment_values = [
        float(item["treatment_prevalence"]) for item in diagnostics
    ]
    censoring_values = [float(item["censoring_rate"]) for item in diagnostics]
    tail_values = [
        float(item["true_ps_below_0_05"]) + float(item["true_ps_above_0_95"])
        for item in diagnostics
    ]
    runtimes = [float(row["runtime_seconds"]) for row in rows]
    mean_treatment_gate = (
        abs(
            statistics.mean(treatment_values)
            - float(scenario["target_treatment_prevalence"])
        )
        <= float(acceptance["treatment_prevalence_mean_absolute_error"])
    )
    oracle_gate = (
        float(oracle["oracle_marginal_logHR_MCSE"])
        <= float(acceptance["oracle_loghr_mcse_max"])
        and float(oracle["oracle_RMST_difference_MCSE"])
        <= float(acceptance["oracle_rmst_difference_mcse_max"])
    )
    primary_gate = (
        all(row["status"] == "PASS" for row in rows)
        and mean_treatment_gate
        and oracle_gate
    )
    return {
        "scenario_id": scenario["scenario_id"],
        "n": int(scenario["n"]),
        "centers": int(scenario["centers"]),
        "center_size_design": scenario["center_size"],
        "heterogeneity": scenario["heterogeneity"],
        "overlap_label": scenario["overlap"],
        "conditional_HR": float(scenario["conditional_hr"]),
        "replications_planned": len(rows),
        "replications_with_diagnostics": len(usable),
        "primary_replication_gate_successes": sum(
            row["status"] == "PASS" for row in rows
        ),
        "treatment_prevalence_mean": statistics.mean(treatment_values),
        "treatment_prevalence_min": min(treatment_values),
        "treatment_prevalence_max": max(treatment_values),
        "target_censoring_rate": float(scenario["censoring_rate"]),
        "censoring_rate_mean": statistics.mean(censoring_values),
        "censoring_rate_min": min(censoring_values),
        "censoring_rate_max": max(censoring_values),
        "median_true_ps_q01": statistics.median(
            float(item["true_ps_q01"]) for item in diagnostics
        ),
        "median_true_ps_q05": statistics.median(
            float(item["true_ps_q05"]) for item in diagnostics
        ),
        "median_true_ps_q95": statistics.median(
            float(item["true_ps_q95"]) for item in diagnostics
        ),
        "median_true_ps_q99": statistics.median(
            float(item["true_ps_q99"]) for item in diagnostics
        ),
        "median_true_ps_tail_fraction": statistics.median(tail_values),
        "minimum_realized_center_size": min(
            min(int(value) for value in item["center_sizes"].values())
            for item in diagnostics
        ),
        "maximum_realized_center_size": max(
            max(int(value) for value in item["center_sizes"].values())
            for item in diagnostics
        ),
        "M1_successes": _method_success(rows, "M1"),
        "M2_successes": _method_success(rows, "M2"),
        "M3_successes": _method_success(rows, "M3"),
        "M4_successes": _method_success(rows, "M4"),
        "M4_vs_M1_maxima": equivalence_maxima,
        "oracle_marginal_logHR": float(oracle["oracle_marginal_logHR"]),
        "oracle_marginal_HR": float(oracle["oracle_marginal_HR"]),
        "oracle_logHR_MCSE": float(oracle["oracle_marginal_logHR_MCSE"]),
        "oracle_RMST_A0": float(oracle["oracle_RMST_A0"]),
        "oracle_RMST_A1": float(oracle["oracle_RMST_A1"]),
        "oracle_RMST_difference": float(
            oracle["oracle_RMST_difference_A1_minus_A0"]
        ),
        "oracle_RMST_difference_MCSE": float(
            oracle["oracle_RMST_difference_MCSE"]
        ),
        "oracle_gate": "PASS" if oracle_gate else "FAIL",
        "treatment_mean_gate": "PASS" if mean_treatment_gate else "FAIL",
        "runtime_mean_seconds": statistics.mean(runtimes),
        "runtime_p95_seconds": _percentile(runtimes, 0.95),
        "gate": "PASS" if primary_gate else "FAIL",
    }


def _overlap_direction_assessment(
    summaries: Mapping[str, Mapping[str, Any]],
) -> tuple[str, list[str]]:
    notes: list[str] = []
    s1 = summaries["S1"]
    good_gate = (
        float(s1["median_true_ps_q05"]) >= 0.05
        and float(s1["median_true_ps_q95"]) <= 0.95
        and float(s1["median_true_ps_tail_fraction"]) <= 0.03
    )
    if not good_gate:
        notes.append("S1 did not meet the prespecified good-overlap envelope.")
    s2 = summaries["S2"]
    s2_worse = (
        float(s2["median_true_ps_q01"]) < float(s1["median_true_ps_q01"])
        and float(s2["median_true_ps_q99"]) > float(s1["median_true_ps_q99"])
        and float(s2["median_true_ps_tail_fraction"])
        > float(s1["median_true_ps_tail_fraction"])
    )
    if not s2_worse:
        notes.append("S2 was not empirically worse-overlap than S1 in all three diagnostics.")
    for scenario_id in ("S3", "S4"):
        current = summaries[scenario_id]
        moderate_gate = (
            float(current["median_true_ps_q01"]) >= 0.001
            and float(current["median_true_ps_q99"]) <= 0.999
            and float(current["median_true_ps_tail_fraction"]) <= 0.20
        )
        if not moderate_gate:
            notes.append(
                f"{scenario_id} fell outside the broad moderate-overlap safety envelope."
            )
    return ("PASS" if not notes else "FAIL", notes)


def _build_report(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Formal Monte Carlo Phase B1 Prescreen Report",
        "",
        f"**Phase gate: {payload['overall_status']}**",
        "",
        "This report covers 20 deterministic replications per frozen scenario. "
        "It is a DGP/oracle/equivalence/runtime prescreen, not a bias, coverage, "
        "type-I error, power, or generalizability analysis.",
        "",
        "## 1. Frozen scope",
        "",
        "- Formal scenarios: S1–S4",
        "- Replications: 20 per scenario; 80 total",
        "- Base seed: 2026",
        "- Deterministic seed: 2026 + scenario_number×1,000,000 + replication_id",
        "- Main methods: M1–M4; all M2/M3 failures retained",
        "- CKKS: not run in this phase",
        "- Real MIBC data and prior 3×5 pilot: unchanged",
        "",
        "## 2. Scenario diagnostics and method execution",
        "",
        "|Scenario|N; centers|Treatment prevalence mean [range]|Censoring mean [range]|"
        "Median true PS q01–q99; tails|Center size min–max|M1|M2|M3|M4|Gate|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for scenario_id, summary in payload["scenario_summaries"].items():
        lines.append(
            "|{sid}|{n}; {centers}|{tm:.3f} [{tmin:.3f}, {tmax:.3f}]|"
            "{cm:.3f} [{cmin:.3f}, {cmax:.3f}]|{q01:.3f}–{q99:.3f}; {tail:.3f}|"
            "{csmin}–{csmax}|{m1}/20|{m2}/20|{m3}/20|{m4}/20|{gate}|".format(
                sid=scenario_id,
                n=summary["n"],
                centers=summary["centers"],
                tm=summary["treatment_prevalence_mean"],
                tmin=summary["treatment_prevalence_min"],
                tmax=summary["treatment_prevalence_max"],
                cm=summary["censoring_rate_mean"],
                cmin=summary["censoring_rate_min"],
                cmax=summary["censoring_rate_max"],
                q01=summary["median_true_ps_q01"],
                q99=summary["median_true_ps_q99"],
                tail=summary["median_true_ps_tail_fraction"],
                csmin=summary["minimum_realized_center_size"],
                csmax=summary["maximum_realized_center_size"],
                m1=summary["M1_successes"],
                m2=summary["M2_successes"],
                m3=summary["M3_successes"],
                m4=summary["M4_successes"],
                gate=summary["gate"],
            )
        )
    lines.extend(
        [
            "",
            f"Overlap-direction gate: **{payload['overlap_direction_gate']}**.",
        ]
    )
    if payload["overlap_direction_notes"]:
        lines.extend([f"- {note}" for note in payload["overlap_direction_notes"]])
    else:
        lines.append("- S1 showed good overlap; S2 was worse than S1; S3/S4 remained within the broad moderate-overlap envelope.")
    lines.extend(
        [
            "",
            "## 3. Oracle targets (500,000 pseudo-trial subjects per scenario)",
            "",
            "|Scenario|Conditional HR|Oracle marginal HR|logHR MCSE|RMST A0|RMST A1|"
            "Difference A1–A0|Difference MCSE|Gate|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for scenario_id, summary in payload["scenario_summaries"].items():
        lines.append(
            "|{sid}|{conditional:.3f}|{marginal:.4f}|{log_mcse:.4f}|"
            "{a0:.3f}|{a1:.3f}|{diff:.3f}|{diff_mcse:.4f}|{gate}|".format(
                sid=scenario_id,
                conditional=summary["conditional_HR"],
                marginal=summary["oracle_marginal_HR"],
                log_mcse=summary["oracle_logHR_MCSE"],
                a0=summary["oracle_RMST_A0"],
                a1=summary["oracle_RMST_A1"],
                diff=summary["oracle_RMST_difference"],
                diff_mcse=summary["oracle_RMST_difference_MCSE"],
                gate=summary["oracle_gate"],
            )
        )
    lines.extend(
        [
            "",
            "The marginal oracle, not the conditional generating HR, is the future "
            "bias/coverage target.",
            "",
            "## 4. M4 versus M1 numerical equivalence",
            "",
            "|Scenario|max ΔPS coef|max Δweight|max ΔlogHR|max ΔHR|max ΔSE|max ΔCI|max ΔP|max ΔSMD|max ΔRMST|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scenario_id, summary in payload["scenario_summaries"].items():
        maximum = summary["M4_vs_M1_maxima"]
        max_ci = max(
            maximum["ci_lower_absolute_difference"],
            maximum["ci_upper_absolute_difference"],
        )
        lines.append(
            "|{sid}|{ps:.3g}|{w:.3g}|{loghr:.3g}|{hr:.3g}|{se:.3g}|"
            "{ci:.3g}|{p:.3g}|{smd:.3g}|{rmst:.3g}|".format(
                sid=scenario_id,
                ps=maximum["ps_coefficient_max_abs_difference"],
                w=maximum["individual_weight_max_abs_difference"],
                loghr=maximum["loghr_absolute_difference"],
                hr=maximum["hr_absolute_difference"],
                se=maximum["robust_se_absolute_difference"],
                ci=max_ci,
                p=maximum["p_value_absolute_difference"],
                smd=maximum["max_smd_absolute_difference"],
                rmst=maximum["rmst_difference_absolute_difference"],
            )
        )
    lines.extend(
        [
            "",
            "## 5. Recorded comparator failures",
            "",
        ]
    )
    if payload["comparator_failures"]:
        lines.extend([f"- {item}" for item in payload["comparator_failures"]])
    else:
        lines.append("- No M2/M3 failure occurred in the 80 prescreen replications.")
    lines.extend(
        [
            "",
            "Failures are evidence, not missing data. No failed center or replication "
            "was dropped, repaired, or replaced.",
            "",
            "## 6. Runtime and storage",
            "",
            f"- Wall time: {payload['wall_seconds']:.1f} s with {payload['workers']} worker processes.",
            f"- Mean replication CPU/wall task time: {payload['mean_replication_seconds']:.2f} s.",
            f"- P95 replication time: {payload['p95_replication_seconds']:.2f} s.",
            f"- Serial projection for 1,600 replications: {payload['estimated_1600_serial_hours']:.2f} h.",
            f"- Compact prescreen JSONL: {payload['prescreen_jsonl_megabytes']:.3f} MB.",
            f"- Lower-bound compact projection for 1,600 replications: {payload['estimated_1600_jsonl_megabytes']:.1f} MB.",
            "",
            "The storage estimate excludes Parquet, Excel summaries, CKKS subsets, "
            "figures, logs, and checkpoints.",
            "",
            "## 7. Phase decision",
            "",
            payload["decision"],
            "",
        ]
    )
    return "\n".join(lines)


def run_prescreen(
    config_path: Path,
    output_dir: Path,
    *,
    replications: int | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    loaded = load_simulation_configuration(config_path)
    scenarios = loaded["scenarios"]
    acceptance = loaded["acceptance"]
    requested = int(
        replications
        or next(iter(scenarios.values()))["prescreen_replications"]
    )
    if requested != 20:
        raise ValueError("Phase B1 is frozen at exactly 20 replications per scenario.")
    output_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir = output_dir.parent / "oracle"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    max_workers = int(workers or min(4, os.cpu_count() or 1))
    if max_workers < 1:
        raise ValueError("workers must be positive.")

    oracles: dict[str, Any] = {}
    for scenario_id, scenario in scenarios.items():
        oracle_seed = deterministic_replication_seed(
            int(scenario["base_seed"]),
            scenario_id,
            900000,
        )
        oracles[scenario_id] = estimate_oracle_targets(
            scenario,
            seed=oracle_seed,
        )
    (oracle_dir / "oracle_targets.json").write_text(
        json.dumps(_jsonable(oracles), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tasks: list[dict[str, Any]] = []
    for scenario_id, scenario in scenarios.items():
        for replication_id in range(1, requested + 1):
            tasks.append(
                {
                    "scenario": scenario,
                    "replication_id": replication_id,
                    "seed": deterministic_replication_seed(
                        int(scenario["base_seed"]),
                        scenario_id,
                        replication_id,
                    ),
                    "acceptance": acceptance,
                }
            )
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_run_replication, task): (
                task["scenario"]["scenario_id"],
                task["replication_id"],
            )
            for task in tasks
        }
        for future in as_completed(future_map):
            rows.append(future.result())
    rows.sort(key=lambda row: (row["scenario_id"], row["replication_id"]))
    wall_seconds = time.perf_counter() - started

    jsonl_path = output_dir / "prescreen_replication_results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
    manifest_path = output_dir / "prescreen_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario_id",
                "replication_id",
                "seed",
                "status",
                "runtime_seconds",
                "gate_failure_count",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "scenario_id": row["scenario_id"],
                    "replication_id": row["replication_id"],
                    "seed": row["seed"],
                    "status": row["status"],
                    "runtime_seconds": f"{row['runtime_seconds']:.9f}",
                    "gate_failure_count": len(row["gate_failures"]),
                }
            )

    summaries: dict[str, Any] = {}
    for scenario_id, scenario in scenarios.items():
        scenario_rows = [row for row in rows if row["scenario_id"] == scenario_id]
        summaries[scenario_id] = _scenario_summary(
            scenario,
            scenario_rows,
            oracles[scenario_id],
            acceptance,
        )
    overlap_gate, overlap_notes = _overlap_direction_assessment(summaries)
    comparator_failures: list[str] = []
    for row in rows:
        for method in ("M2", "M3"):
            result = row["methods"].get(method, {})
            if result.get("status") not in {"PASS", None}:
                comparator_failures.append(
                    f"{row['scenario_id']} replication {row['replication_id']} "
                    f"{method}: {result.get('status')} — "
                    f"{result.get('error', result.get('failed_centers', 'recorded failure'))}"
                )
    replication_failures = [
        f"{row['scenario_id']} replication {row['replication_id']}: "
        + "; ".join(row["gate_failures"])
        for row in rows
        if row["gate_failures"]
    ]
    formal_gate = (
        all(summary.get("gate") == "PASS" for summary in summaries.values())
        and overlap_gate == "PASS"
    )
    runtime_values = [float(row["runtime_seconds"]) for row in rows]
    jsonl_mb = jsonl_path.stat().st_size / (1024.0 * 1024.0)
    payload: dict[str, Any] = {
        "analysis": "formal_monte_carlo_phase_B1_prescreen",
        "overall_status": "PASS" if formal_gate else "FAIL",
        "config_path": str(config_path),
        "base_seed": 2026,
        "replications_per_scenario": requested,
        "total_replications": len(rows),
        "workers": max_workers,
        "python": sys.version,
        "platform": platform.platform(),
        "scenario_summaries": summaries,
        "overlap_direction_gate": overlap_gate,
        "overlap_direction_notes": overlap_notes,
        "replication_gate_failures": replication_failures,
        "comparator_failures": comparator_failures,
        "wall_seconds": wall_seconds,
        "mean_replication_seconds": statistics.mean(runtime_values),
        "p95_replication_seconds": _percentile(runtime_values, 0.95),
        "estimated_1600_serial_hours": (
            statistics.mean(runtime_values) * 1600.0 / 3600.0
        ),
        "prescreen_jsonl_megabytes": jsonl_mb,
        "estimated_1600_jsonl_megabytes": jsonl_mb * 1600.0 / len(rows),
        "decision": (
            "Phase B1 passed. After clinical-definition review, the same frozen "
            "configuration may proceed to the separately reviewed 100-replication "
            "interim phase. No 400-replication run was started."
            if formal_gate
            else "Phase B1 did not pass. The 100- and 400-replication phases remain "
            "blocked until the DGP/oracle/equivalence issues in this report are "
            "explained and the prescreen is rerun."
        ),
    }
    (output_dir / "prescreen_summary.json").write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "prescreen_report.md").write_text(
        _build_report(payload),
        encoding="utf-8",
    )
    (output_dir / "prescreen_environment.txt").write_text(
        "\n".join(
            [
                f"python={sys.version}",
                f"platform={platform.platform()}",
                f"workers={max_workers}",
                "OMP_NUM_THREADS=" + os.environ.get("OMP_NUM_THREADS", ""),
                "OPENBLAS_NUM_THREADS=" + os.environ.get("OPENBLAS_NUM_THREADS", ""),
                "MKL_NUM_THREADS=" + os.environ.get("MKL_NUM_THREADS", ""),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="config/simulation/formal_scenarios.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="results/simulation/formal",
    )
    parser.add_argument("--replications", type=int, default=20)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    result = run_prescreen(
        Path(args.config).resolve(),
        Path(args.output_dir).resolve(),
        replications=args.replications,
        workers=args.workers,
    )
    print(
        json.dumps(
            {
                "overall_status": result["overall_status"],
                "total_replications": result["total_replications"],
                "wall_seconds": result["wall_seconds"],
                "replication_gate_failure_count": len(
                    result["replication_gate_failures"]
                ),
                "comparator_failure_count": len(result["comparator_failures"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
