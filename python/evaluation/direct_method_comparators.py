"""Direct comparators for the global-PS, pooled-risk-set federated method."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import chi2, norm

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from evaluation.local_iptw_sensitivity import build_local_iptw_clients
from evaluation.metrics import (
    aggregate_balance_statistics,
    aggregate_weighted_survival_statistics,
    load_experiment_config,
)
from server.federated_server import fit_federated_cox


def inverse_variance_meta(
    estimates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fixed-effect and DerSimonian-Laird random-effects meta-analysis."""
    if len(estimates) < 2:
        raise ValueError("At least two estimable centers are required.")
    beta = np.asarray([row["logHR"] for row in estimates], dtype=float)
    se = np.asarray([row["SE"] for row in estimates], dtype=float)
    if not np.isfinite(beta).all() or not np.isfinite(se).all() or np.any(se <= 0):
        raise ValueError("Meta-analysis requires finite estimates and positive SEs.")
    variance = np.square(se)
    fixed_weights = 1.0 / variance
    fixed_beta = float(np.sum(fixed_weights * beta) / np.sum(fixed_weights))
    fixed_se = float(np.sqrt(1.0 / np.sum(fixed_weights)))
    q = float(np.sum(fixed_weights * np.square(beta - fixed_beta)))
    df = len(beta) - 1
    c_value = float(
        np.sum(fixed_weights)
        - np.sum(np.square(fixed_weights)) / np.sum(fixed_weights)
    )
    tau2 = max((q - df) / c_value, 0.0) if c_value > 0.0 else 0.0
    random_weights = 1.0 / (variance + tau2)
    random_beta = float(np.sum(random_weights * beta) / np.sum(random_weights))
    random_se = float(np.sqrt(1.0 / np.sum(random_weights)))
    i2 = max((q - df) / q, 0.0) * 100.0 if q > 0.0 else 0.0

    def inference(coefficient: float, standard_error: float) -> dict[str, float]:
        return {
            "logHR": coefficient,
            "HR": float(np.exp(coefficient)),
            "SE": standard_error,
            "CI_lower": float(
                np.exp(coefficient - 1.959963984540054 * standard_error)
            ),
            "CI_upper": float(
                np.exp(coefficient + 1.959963984540054 * standard_error)
            ),
            "P_value": float(
                2.0 * norm.sf(abs(coefficient / standard_error))
            ),
        }

    return {
        "fixed_effect": inference(fixed_beta, fixed_se),
        "random_effect_DL": inference(random_beta, random_se),
        "heterogeneity": {
            "Q": q,
            "df": df,
            "Q_P_value": float(chi2.sf(q, df)),
            "I2_percent": i2,
            "tau2_DL": tau2,
        },
    }


def _summarize_weight_ess(frames: Sequence[Any], weight_column: str) -> dict[str, Any]:
    rows = []
    all_weights = []
    for frame in frames:
        center = str(frame["center_id"].iloc[0])
        weights = frame[weight_column].to_numpy(dtype=float)
        all_weights.append(weights)
        rows.append(
            {
                "center_id": center,
                "n": int(len(weights)),
                "weight_min": float(weights.min()),
                "weight_max": float(weights.max()),
                "effective_sample_size": float(
                    np.square(weights.sum()) / np.square(weights).sum()
                ),
            }
        )
    combined = np.concatenate(all_weights)
    return {
        "overall_effective_sample_size": float(
            np.square(combined.sum()) / np.square(combined).sum()
        ),
        "by_center": rows,
    }


def _fit_centerwise_meta(
    clients: Sequence[Any],
) -> dict[str, Any]:
    estimates: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for client in clients:
        try:
            result, _, _ = fit_federated_cox(
                [client],
                max_iter=100,
                tolerance=1e-9,
                robust=True,
                robust_tie_center_order=[client.center_id],
                robust_method="efron_tie_aware",
            )
            estimates.append(
                {
                    "center_id": client.center_id,
                    "n": int(result["n_total"]),
                    "events": int(result["events_total"]),
                    "n_adc": int(result["n_adc"]),
                    "n_chemo": int(result["n_chemo"]),
                    "logHR": float(result["beta"][0]),
                    "HR": float(result["HR"][0]),
                    "SE": float(result["SE"][0]),
                    "CI_lower": float(result["CI_lower"][0]),
                    "CI_upper": float(result["CI_upper"][0]),
                    "P_value": float(result["P_value"][0]),
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "center_id": client.center_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    primary_estimable = not failures and len(estimates) == len(clients)
    pooled = inverse_variance_meta(estimates) if len(estimates) >= 2 else None
    return {
        "method": (
            "center-specific weighted Efron Cox with common global-IPTW "
            "weights, followed by inverse-variance meta-analysis"
        ),
        "status": "PASS" if primary_estimable else "PARTIAL_FAILURE",
        "prespecified_all_center_meta_estimable": primary_estimable,
        "center_estimates": estimates,
        "failed_centers": failures,
        "meta_analysis": pooled,
        "estimand_warning": (
            "Center-specific Cox fits use separate risk sets and their "
            "inverse-variance combination is not algebraically equivalent to "
            "one pooled global risk set."
        ),
    }


def _find_rmst_difference(rows: Sequence[Mapping[str, Any]], tau: float) -> float:
    matching = [
        row
        for row in rows
        if math.isclose(float(row["tau_months"]), tau, abs_tol=1e-12)
    ]
    if not matching:
        raise ValueError(f"No weighted RMST row at tau={tau}.")
    return float(matching[0]["weighted_RMST_difference_ADC_minus_Chemo"])


def _main_method_from_validation(
    validation: Mapping[str, Any],
) -> dict[str, Any]:
    result = validation["end_to_end_lom_result"]
    return {
        "method": (
            "global federated PS + center-local stabilized/truncated IPTW + "
            "pooled-risk-set LOM-protected federated Cox"
        ),
        "status": "PASS",
        "logHR": float(result["beta"][0]),
        "HR": float(result["HR"][0]),
        "SE": float(result["SE"][0]),
        "CI_lower": float(result["CI_lower"][0]),
        "CI_upper": float(result["CI_upper"][0]),
        "P_value": float(result["P_value"][0]),
        "max_SMD": float(validation["max_smd_after_iptw"]),
        "weighted_RMST_difference_24": _find_rmst_difference(
            validation["weighted_rmst_12_18_24"], 24.0
        ),
        "technical_equivalence_supported_by": {
            "global_PS_parameter_max_difference": max(
                float(row["absolute_difference"])
                for row in validation["propensity_parameter_comparison"]
            ),
            "individual_weight_max_difference": float(
                validation["max_abs_final_weight_difference"]
            ),
            "LOM_all_checks_pass": bool(validation["all_checks_pass"]),
        },
    }


def _report(payload: Mapping[str, Any]) -> str:
    main = payload["main_method"]
    local = payload["comparator_local_PS_federated_Cox"]
    meta = payload["comparator_centerwise_meta"]
    rows = [
        (
            "Global federated PS + pooled-risk-set Cox",
            main["HR"],
            main["SE"],
            main["CI_lower"],
            main["CI_upper"],
            main["P_value"],
            main["max_SMD"],
        ),
        (
            "Center-local PS + pooled-risk-set federated Cox",
            local["HR"],
            local["SE"],
            local["CI_lower"],
            local["CI_upper"],
            local["P_value"],
            local["max_SMD"],
        ),
    ]
    if meta["meta_analysis"] is not None:
        fixed = meta["meta_analysis"]["fixed_effect"]
        rows.append(
            (
                "Center-wise weighted Cox + fixed-effect meta",
                fixed["HR"],
                fixed["SE"],
                fixed["CI_lower"],
                fixed["CI_upper"],
                fixed["P_value"],
                float("nan"),
            )
        )
        random = meta["meta_analysis"]["random_effect_DL"]
        rows.append(
            (
                "Center-wise weighted Cox + DL random-effects meta",
                random["HR"],
                random["SE"],
                random["CI_lower"],
                random["CI_upper"],
                random["P_value"],
                float("nan"),
            )
        )
    lines = [
        "# Direct method comparator audit",
        "",
        f"**Evidence gate:** {'PASS' if payload['evidence_gate']['pass'] else 'FAIL'}",
        "",
        "## Results",
        "",
        "| Method | HR | Robust/meta SE | 95% CI | P value | max weighted SMD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, hr, se, lower, upper, p_value, max_smd in rows:
        smd = "—" if np.isnan(max_smd) else f"{max_smd:.3f}"
        lines.append(
            f"| {name} | {hr:.3f} | {se:.3f} | "
            f"{lower:.3f}–{upper:.3f} | {p_value:.4g} | {smd} |"
        )
    lines.extend(
        [
            "",
            "## Why the comparisons are informative",
            "",
            f"- Local PS changed the HR by "
            f"{payload['comparisons']['local_PS_vs_main']['HR_absolute_difference']:.3f} "
            f"and increased the maximum SMD from {main['max_SMD']:.3f} to "
            f"{local['max_SMD']:.3f}.",
            f"- {len(local['separation_risk_centers'])} of four local PS fits "
            f"showed numerical separation risk: "
            f"{', '.join(local['separation_risk_centers']) or 'none'}.",
            f"- The all-center center-wise meta-analysis was "
            f"{'estimable' if meta['prespecified_all_center_meta_estimable'] else 'not estimable'}; "
            "it uses separate center-specific risk sets and therefore is not "
            "expected to reproduce the pooled-risk-set coefficient.",
            "",
            "## Interpretation boundary",
            "",
            "These comparisons explain why the proposed chain is not a simple "
            "concatenation of ordinary local analyses: global federated PS borrows "
            "information across all 223 patients while keeping rows local, and the "
            "federated Cox reconstructs one pooled risk set. They do not prove "
            "universal superiority from one small clinical cohort. The synthetic "
            "pilot supplies only an engineering feasibility check; a larger "
            "Monte Carlo study would be required for bias and coverage claims.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(config_path: str | Path, *, validation_path: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    config, root = load_experiment_config(config_path)
    validation_path = validation_path or (
        root / "results" / "lom" / "end_to_end_lom_iptw_validation.json"
    )
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    main_method = _main_method_from_validation(validation)

    global_clients = []
    from server.federated_server import create_clients

    global_clients = create_clients(config, root)
    meta = _fit_centerwise_meta(global_clients)

    local_clients, local_frames, diagnostics = build_local_iptw_clients(
        config, root
    )
    local_result, _, _ = fit_federated_cox(
        local_clients,
        max_iter=int(config["cox"]["max_iter"]),
        tolerance=float(config["cox"]["tolerance"]),
        robust=True,
        robust_tie_center_order=config["cox"]["robust_tie_center_order"],
        robust_method="efron_tie_aware",
    )
    balance = aggregate_balance_statistics(
        [client.balance_statistics() for client in local_clients]
    )
    event_grid = sorted(
        {
            event_time
            for client in local_clients
            for event_time in client.event_times()
        }
    )
    rmst = aggregate_weighted_survival_statistics(
        [
            client.compute_weighted_survival_statistics(event_grid)
            for client in local_clients
        ],
        tau=24.0,
    )
    beta = float(local_result["beta"][0])
    se = float(local_result["SE"][0])
    local_method = {
        "method": (
            "one center-specific PS model per center + center-local IPTW + "
            "pooled-risk-set federated Cox"
        ),
        "status": (
            "ESTIMATED_WITH_SEPARATION_RISK"
            if any(row["separation_risk"] for row in diagnostics)
            else "PASS"
        ),
        "logHR": beta,
        "HR": float(local_result["HR"][0]),
        "SE": se,
        "CI_lower": float(local_result["CI_lower"][0]),
        "CI_upper": float(local_result["CI_upper"][0]),
        "P_value": float(local_result["P_value"][0]),
        "max_SMD": float(balance["SMD_after_IPTW"].max()),
        "weighted_RMST_difference_24": float(
            rmst["weighted_RMST_difference_ADC_minus_Chemo"].iloc[0]
        ),
        "diagnostics": diagnostics,
        "separation_risk_centers": [
            row["center_id"] for row in diagnostics if row["separation_risk"]
        ],
        "weight_diagnostics": _summarize_weight_ess(
            local_frames, "iptw_local"
        ),
    }

    meta_fixed = (
        meta["meta_analysis"]["fixed_effect"]
        if meta["meta_analysis"] is not None
        else None
    )
    comparisons = {
        "local_PS_vs_main": {
            metric: float(local_method[metric] - main_method[metric])
            for metric in ("logHR", "HR", "SE", "P_value", "max_SMD")
        },
        "centerwise_meta_vs_main": (
            {
                metric: float(meta_fixed[metric] - main_method[metric])
                for metric in ("logHR", "HR", "SE", "P_value")
            }
            if meta_fixed is not None
            else None
        ),
    }
    comparisons["local_PS_vs_main"]["HR_absolute_difference"] = abs(
        comparisons["local_PS_vs_main"]["HR"]
    )
    meaningful = (
        len(local_method["separation_risk_centers"]) >= 1
        and local_method["max_SMD"] > main_method["max_SMD"]
        and meta["meta_analysis"] is not None
    )
    payload = {
        "stage": "Direct method comparator audit",
        "main_method": main_method,
        "comparator_centerwise_meta": meta,
        "comparator_local_PS_federated_Cox": local_method,
        "local_PS_balance_by_variable": balance.to_dict(orient="records"),
        "comparisons": comparisons,
        "evidence_gate": {
            "pass": bool(meaningful),
            "criteria": {
                "local_PS_numerical_risk_observed": len(
                    local_method["separation_risk_centers"]
                )
                >= 1,
                "local_PS_balance_worse_than_global_PS": local_method["max_SMD"]
                > main_method["max_SMD"],
                "at_least_two_centerwise_Cox_estimates_available": meta[
                    "meta_analysis"
                ]
                is not None,
            },
            "claim_boundary": (
                "Supports inclusion as an explanatory direct comparator; "
                "does not establish universal superiority."
            ),
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument(
        "--output",
        default="results/method_comparators/direct_method_comparison.json",
    )
    args = parser.parse_args()
    payload = run(args.config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = output.with_suffix(".md")
    report.write_text(_report(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "evidence_gate_pass": payload["evidence_gate"]["pass"],
                "output": str(output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
