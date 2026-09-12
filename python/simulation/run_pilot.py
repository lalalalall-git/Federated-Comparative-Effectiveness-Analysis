"""Run the prespecified P1-P3 five-replication, no-CKKS pilot."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from simulation.dgp import (
    build_scenario_state,
    generate_multicenter_data,
    load_pilot_configuration,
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


def _compact_methods(methods: Mapping[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for name, result in methods.items():
        if name == "M4_vs_M1":
            compact[name] = dict(result)
            continue
        compact[name] = {
            key: value
            for key, value in result.items()
            if key not in {"weights_by_patient", "SMD_rows"}
        }
    return compact


def _overlap_assessment(label: str, diagnostics: Mapping[str, Any]) -> tuple[bool, str]:
    tail = float(diagnostics["true_ps_below_0_05"]) + float(
        diagnostics["true_ps_above_0_95"]
    )
    if label == "good":
        passed = (
            diagnostics["true_ps_q05"] >= 0.05
            and diagnostics["true_ps_q95"] <= 0.95
            and tail <= 0.02
        )
    elif label == "moderate":
        passed = (
            diagnostics["true_ps_q01"] >= 0.005
            and diagnostics["true_ps_q99"] <= 0.995
            and tail <= 0.15
        )
    else:
        passed = True
    detail = (
        f"q01={diagnostics['true_ps_q01']:.3f}, "
        f"q99={diagnostics['true_ps_q99']:.3f}, tails(<.05 or >.95)={tail:.3f}"
    )
    return passed, detail


def _evaluate_replication(
    scenario: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    methods: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> list[str]:
    failures: list[str] = []
    if (
        abs(
            float(diagnostics["treatment_prevalence"])
            - float(scenario["target_treatment_prevalence"])
        )
        > float(acceptance["treatment_prevalence_absolute_error"])
    ):
        failures.append("realized treatment prevalence outside tolerance")
    if (
        abs(
            float(diagnostics["censoring_rate"])
            - float(scenario["censoring_rate"])
        )
        > float(acceptance["censoring_rate_absolute_error"])
    ):
        failures.append("censoring rate outside tolerance")
    overlap_pass, _ = _overlap_assessment(str(scenario["overlap"]), diagnostics)
    if not overlap_pass:
        failures.append("empirical overlap did not meet label-specific gate")
    if methods.get("M1", {}).get("status") != "PASS":
        failures.append("M1 failed")
    if methods.get("M4", {}).get("status") != "PASS":
        failures.append("M4 failed")
    if "M4_vs_M1" in methods:
        for metric, tolerance in acceptance["m4_vs_m1"].items():
            if float(methods["M4_vs_M1"][metric]) > float(tolerance):
                failures.append(
                    f"{metric}={methods['M4_vs_M1'][metric]:.3g} "
                    f"exceeded {float(tolerance):.3g}"
                )
    return failures


def _format_float(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def _build_report(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Synthetic Multicenter Pilot Validation Report",
        "",
        f"**Overall gate: {payload['overall_status']}**",
        "",
        "This is a five-replication engineering/estimand pilot. It does not estimate "
        "bias, RMSE, coverage, type-I error or power.",
        "",
        "## 1. Scope",
        "",
        "- Scenarios: P1, P2, P3",
        "- Replications: 5 per scenario",
        "- CKKS: not run",
        "- Methods: symmetric centralized M1, M2, M3 and symmetric federated M4; lifelines is an external check",
        "- Clinical MIBC inputs/results: untouched",
        "",
        "## 2. DGP calibration and method gates",
        "",
        "| Scenario | Total N | Centers | Fixed per-center allocation | Treatment prevalence, range | Censoring, range | "
        "PS q01–q99, median | M1 success | M4 success | M2 success | M3 success | Gate |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for scenario_id, summary in payload["scenario_summaries"].items():
        lines.append(
            "| {scenario} | {n} | {centers} | {allocation} | {trt_min:.3f}–{trt_max:.3f} | "
            "{cens_min:.3f}–{cens_max:.3f} | {q01:.3f}–{q99:.3f} | "
            "{m1}/5 | {m4}/5 | {m2}/5 | {m3}/5 | {gate} |".format(
                scenario=scenario_id,
                n=summary["n"],
                centers=summary["centers"],
                allocation=", ".join(
                    str(value) for value in summary["center_size_allocation"]
                ),
                trt_min=summary["treatment_prevalence_min"],
                trt_max=summary["treatment_prevalence_max"],
                cens_min=summary["censoring_rate_min"],
                cens_max=summary["censoring_rate_max"],
                q01=summary["median_true_ps_q01"],
                q99=summary["median_true_ps_q99"],
                m1=summary["M1_successes"],
                m4=summary["M4_successes"],
                m2=summary["M2_successes"],
                m3=summary["M3_successes"],
                gate=summary["gate"],
            )
        )

    lines.extend(
        [
            "",
            "Treatment prevalence is the realized Bernoulli proportion; the mean true "
            "PS is calibrated to 0.60. Censoring uses replication-specific scalar-rate "
            "calibration and must remain within two percentage points.",
            "",
            "## 3. Oracle targets",
            "",
            "| Scenario | Conditional HR | Oracle marginal HR | logHR MCSE | "
            "RMST A0 | RMST A1 | Difference A1–A0 | Difference MCSE | Gate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for scenario_id, oracle in payload["oracles"].items():
        gate = payload["oracle_gates"][scenario_id]
        lines.append(
            "| {scenario} | {conditional:.3f} | {marginal:.4f} | {log_mcse:.4f} | "
            "{a0:.3f} | {a1:.3f} | {diff:.3f} | {diff_mcse:.4f} | {gate} |".format(
                scenario=scenario_id,
                conditional=oracle["conditional_generating_HR"],
                marginal=oracle["oracle_marginal_HR"],
                log_mcse=oracle["oracle_marginal_logHR_MCSE"],
                a0=oracle["oracle_RMST_A0"],
                a1=oracle["oracle_RMST_A1"],
                diff=oracle["oracle_RMST_difference_A1_minus_A0"],
                diff_mcse=oracle["oracle_RMST_difference_MCSE"],
                gate=gate,
            )
        )

    lines.extend(
        [
            "",
            "The conditional generating HR is intentionally different from the "
            "marginal treatment-only Cox target. Bias calculations in a future core "
            "simulation must use the oracle marginal logHR.",
            "",
            "## 4. M4 versus M1 numerical equivalence",
            "",
            "| Scenario | max ΔPS coefficient | max Δweight | max ΔlogHR | "
            "max ΔHR | max Δrobust SE | max ΔP | max ΔSMD | max ΔRMST |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scenario_id, summary in payload["scenario_summaries"].items():
        maxima = summary["M4_vs_M1_maxima"]
        lines.append(
            "| {scenario} | {ps:.3g} | {weight:.3g} | {loghr:.3g} | "
            "{hr:.3g} | {se:.3g} | {p:.3g} | {smd:.3g} | {rmst:.3g} |".format(
                scenario=scenario_id,
                ps=maxima["ps_coefficient_max_abs_difference"],
                weight=maxima["individual_weight_max_abs_difference"],
                loghr=maxima["loghr_absolute_difference"],
                hr=maxima["hr_absolute_difference"],
                se=maxima["robust_se_absolute_difference"],
                p=maxima["p_value_absolute_difference"],
                smd=maxima["max_smd_absolute_difference"],
                rmst=maxima["rmst_difference_absolute_difference"],
            )
        )

    lines.extend(
        [
            "",
            "## 5. Direct comparator interpretation",
            "",
        ]
    )
    for scenario_id, summary in payload["scenario_summaries"].items():
        lines.append(
            f"- **{scenario_id}:** M2 succeeded in {summary['M2_successes']}/5 and "
            f"M3 in {summary['M3_successes']}/5 replications. "
            f"Mean M2–M1 logHR difference={summary['mean_M2_minus_M1_logHR']}; "
            f"mean M3–M1 logHR difference={summary['mean_M3_minus_M1_logHR']}."
        )
    comparator_failures = []
    for row in payload["replications"]:
        for method in ("M2", "M3"):
            result = row["methods"].get(method, {})
            if result.get("status") not in {"PASS", None}:
                comparator_failures.append(
                    f"{row['scenario_id']} replication {row['replication_id']} "
                    f"{method}: {result.get('status')} — "
                    f"{result.get('error', 'see structured result')}"
                )
    if comparator_failures:
        lines.extend(["", "Recorded comparator failures:"])
        lines.extend([f"- {item}" for item in comparator_failures])
    else:
        lines.extend(["", "- No M2/M3 comparator failure in the pilot."])
    lines.extend(
        [
            "",
            "These five-replication differences are diagnostic only. A local-PS or "
            "meta-analysis failure is retained rather than repaired by dropping a center.",
            "",
            "## 6. Failures",
            "",
        ]
    )
    if payload["gate_failures"]:
        lines.extend([f"- {item}" for item in payload["gate_failures"]])
    else:
        lines.append("- No primary DGP/oracle/M1/M4 gate failure.")

    lines.extend(
        [
            "",
            "## 7. Runtime and disk projection",
            "",
            f"- Pilot wall time: {_format_float(payload['pilot_wall_seconds'], 2)} s.",
            f"- Mean plain replication time: {_format_float(payload['mean_replication_seconds'], 2)} s.",
            f"- Rough 1,200-replication serial projection: "
            f"{_format_float(payload['estimated_1200_replication_hours'], 2)} h.",
            f"- Pilot raw JSON size: {_format_float(payload['pilot_json_megabytes'], 3)} MB.",
            f"- Rough 1,200-replication JSON projection: "
            f"{_format_float(payload['estimated_1200_replication_json_megabytes'], 1)} MB.",
            "",
            "The projection excludes CKKS, figures, retry overhead and parallelization. "
            "A core run must be scheduled only after its replication counts and output "
            "retention policy are frozen.",
            "",
            "## 8. Decision",
            "",
            payload["decision"],
            "",
        ]
    )
    return "\n".join(lines)


def run_pilot(config_path: Path, output_dir: Path) -> dict[str, Any]:
    loaded = load_pilot_configuration(config_path)
    acceptance = loaded["acceptance"]
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    oracles: dict[str, Any] = {}
    oracle_gates: dict[str, str] = {}
    replications: list[dict[str, Any]] = []
    gate_failures: list[str] = []

    for scenario_id, scenario in loaded["scenarios"].items():
        oracle = estimate_oracle_targets(scenario)
        oracles[scenario_id] = oracle
        oracle_pass = (
            oracle["oracle_marginal_logHR_MCSE"]
            <= acceptance["oracle_loghr_mcse_max"]
            and oracle["oracle_RMST_difference_MCSE"]
            <= acceptance["oracle_rmst_difference_mcse_max"]
        )
        oracle_gates[scenario_id] = "PASS" if oracle_pass else "FAIL"
        if not oracle_pass:
            gate_failures.append(f"{scenario_id}: oracle MCSE gate failed")

        for replication_id in range(1, int(scenario["pilot_replications"]) + 1):
            rep_start = time.perf_counter()
            data, diagnostics = generate_multicenter_data(
                scenario, replication_id=replication_id
            )
            methods = run_all_pilot_methods(data, scenario)
            failures = _evaluate_replication(
                scenario, diagnostics, methods, acceptance
            )
            for failure in failures:
                gate_failures.append(
                    f"{scenario_id} replication {replication_id}: {failure}"
                )
            replications.append(
                {
                    "scenario_id": scenario_id,
                    "replication_id": replication_id,
                    "runtime_seconds": time.perf_counter() - rep_start,
                    "diagnostics": diagnostics,
                    "methods": _compact_methods(methods),
                    "gate_failures": failures,
                }
            )

    scenario_summaries: dict[str, Any] = {}
    for scenario_id, scenario in loaded["scenarios"].items():
        rows = [
            row for row in replications if row["scenario_id"] == scenario_id
        ]
        diagnostics = [row["diagnostics"] for row in rows]
        comparisons = [
            row["methods"]["M4_vs_M1"]
            for row in rows
            if "M4_vs_M1" in row["methods"]
        ]
        metric_names = list(acceptance["m4_vs_m1"])
        maxima = {
            metric: max(float(row[metric]) for row in comparisons)
            if comparisons
            else float("inf")
            for metric in metric_names
        }

        def success(method: str) -> int:
            return sum(
                row["methods"].get(method, {}).get("status") == "PASS"
                for row in rows
            )

        def mean_difference(method: str) -> str:
            values = [
                float(row["methods"][method]["logHR"])
                - float(row["methods"]["M1"]["logHR"])
                for row in rows
                if row["methods"].get(method, {}).get("status") == "PASS"
                and row["methods"].get("M1", {}).get("status") == "PASS"
            ]
            return "NA" if not values else f"{float(np.mean(values)):.4f}"

        scenario_failures = [
            failure
            for row in rows
            for failure in row["gate_failures"]
        ]
        scenario_summaries[scenario_id] = {
            "n": int(scenario["n"]),
            "centers": int(scenario["centers"]),
            "center_size_allocation": list(
                build_scenario_state(scenario).center_sizes
            ),
            "center_size_rule": str(scenario["center_size"]),
            "treatment_prevalence_min": min(
                row["treatment_prevalence"] for row in diagnostics
            ),
            "treatment_prevalence_max": max(
                row["treatment_prevalence"] for row in diagnostics
            ),
            "censoring_rate_min": min(
                row["censoring_rate"] for row in diagnostics
            ),
            "censoring_rate_max": max(
                row["censoring_rate"] for row in diagnostics
            ),
            "median_true_ps_q01": float(
                np.median([row["true_ps_q01"] for row in diagnostics])
            ),
            "median_true_ps_q99": float(
                np.median([row["true_ps_q99"] for row in diagnostics])
            ),
            "M1_successes": success("M1"),
            "M4_successes": success("M4"),
            "M2_successes": success("M2"),
            "M3_successes": success("M3"),
            "M4_vs_M1_maxima": maxima,
            "mean_M2_minus_M1_logHR": mean_difference("M2"),
            "mean_M3_minus_M1_logHR": mean_difference("M3"),
            "gate": "PASS"
            if not scenario_failures and oracle_gates[scenario_id] == "PASS"
            else "FAIL",
        }

    wall_seconds = time.perf_counter() - start
    mean_replication = float(
        np.mean([row["runtime_seconds"] for row in replications])
    )
    payload: dict[str, Any] = {
        "analysis": "synthetic_multicenter_pilot",
        "overall_status": "PASS" if not gate_failures else "FAIL",
        "config_path": str(config_path),
        "python": sys.version,
        "platform": platform.platform(),
        "oracles": oracles,
        "oracle_gates": oracle_gates,
        "replications": replications,
        "scenario_summaries": scenario_summaries,
        "gate_failures": gate_failures,
        "pilot_wall_seconds": wall_seconds,
        "mean_replication_seconds": mean_replication,
        "estimated_1200_replication_hours": mean_replication * 1200.0 / 3600.0,
        "decision": (
            "The engineering pilot passed. The framework is not tied to the MIBC "
            "column schema, and M4 reproduced M1 within tolerance. This supports "
            "proceeding to a separately approved core Monte Carlo design; it does "
            "not yet support coverage or generalizability claims."
            if not gate_failures
            else "The pilot did not pass. Core simulation, CKKS simulation and "
            "manuscript claims must remain paused until the listed failures are fixed."
        ),
    }
    raw_json = json.dumps(_jsonable(payload), ensure_ascii=False, indent=2)
    raw_path = output_dir / "pilot_results.json"
    raw_path.write_text(raw_json, encoding="utf-8")
    payload["pilot_json_megabytes"] = raw_path.stat().st_size / (1024.0 * 1024.0)
    payload["estimated_1200_replication_json_megabytes"] = (
        payload["pilot_json_megabytes"] * 1200.0 / len(replications)
    )
    raw_path.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "pilot_validation_report.md").write_text(
        _build_report(payload), encoding="utf-8"
    )
    (output_dir / "oracle_targets.json").write_text(
        json.dumps(_jsonable(oracles), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="config/simulation/pilot_scenarios.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="results/simulation/pilot",
    )
    args = parser.parse_args()
    payload = run_pilot(Path(args.config).resolve(), Path(args.output_dir).resolve())
    print(
        json.dumps(
            {
                "overall_status": payload["overall_status"],
                "pilot_wall_seconds": payload["pilot_wall_seconds"],
                "gate_failure_count": len(payload["gate_failures"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
