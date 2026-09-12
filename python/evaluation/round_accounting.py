"""Audit encrypted analytical round counts from frozen execution payloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


def account_in_process(payload: Mapping[str, Any]) -> dict[str, Any]:
    propensity = payload["propensity_telemetry"]
    cox = payload["cox_telemetry"]
    cox_iterations = len(payload["ckks_iteration_history"])
    robust_rounds = 1 if payload["end_to_end_ckks_result"]["robust_se"] else 0
    final_cox_rounds = int(cox["encrypted_rounds"]) - cox_iterations - robust_rounds
    if final_cox_rounds < 0:
        raise ValueError("Invalid Cox round accounting.")
    rows = {
        "propensity_Newton_rounds": int(propensity["fit_rounds"]),
        "aggregate_CDF_quantile_search_rounds": int(
            propensity["secure_rank_rounds"]
        ),
        "cox_Newton_rounds": cox_iterations,
        "final_Cox_statistics_at_converged_beta_rounds": final_cox_rounds,
        "robust_sandwich_meat_rounds": robust_rounds,
        "balance_rounds": int(payload["balance_telemetry"]["encrypted_rounds"]),
        "weighted_survival_RMST_rounds": int(
            payload["weighted_survival_telemetry"]["encrypted_rounds"]
        ),
    }
    total = sum(rows.values())
    telemetry_total = (
        int(propensity["encrypted_rounds"])
        + int(cox["encrypted_rounds"])
        + int(payload["balance_telemetry"]["encrypted_rounds"])
        + int(payload["weighted_survival_telemetry"]["encrypted_rounds"])
    )
    return {
        "stage": "in-process complete encrypted analytical chain",
        **rows,
        "total_encrypted_analytical_rounds": total,
        "telemetry_total": telemetry_total,
        "accounting_matches_telemetry": total == telemetry_total,
        "additional_round_explanation": (
            "After the four converged Newton updates, one additional encrypted "
            "Cox risk-set/tied-event statistics round evaluates information and "
            "the robust broadcast at the final beta."
        ),
    }


def account_six_process(payload: Mapping[str, Any]) -> dict[str, Any]:
    completed = int(payload["performance"]["completed_secure_aggregation_rounds"])
    cox_rounds = int(payload["performance"]["cox_iterations"])
    rows = {
        "cox_Newton_rounds": cox_rounds,
        "separate_final_Cox_statistics_rounds": 0,
        "robust_sandwich_meat_rounds": 1,
        "balance_rounds": 1,
        "weighted_survival_RMST_rounds": 1,
    }
    total = sum(rows.values())
    return {
        "stage": "six-process post-weight loopback prototype",
        **rows,
        "total_encrypted_analytical_rounds": total,
        "recorded_completed_secure_aggregation_rounds": completed,
        "accounting_matches_record": total == completed,
        "timeout_probe_counted_as_analytical_round": False,
        "security_health_tamper_replay_checks_counted_as_analytical_rounds": False,
        "scope_note": (
            "The prototype consumes frozen local weights and does not run global "
            "propensity fitting or global truncation through separate-process RPC."
        ),
    }


def run(
    in_process_path: str | Path,
    six_process_path: str | Path,
) -> dict[str, Any]:
    in_process = json.loads(Path(in_process_path).read_text(encoding="utf-8"))
    six_process = json.loads(Path(six_process_path).read_text(encoding="utf-8"))
    return {
        "analysis": "encrypted analytical round accounting",
        "in_process": account_in_process(in_process),
        "six_process": account_six_process(six_process),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in-process", default="results/jbi_freeze/end_to_end_ckks_run1.json"
    )
    parser.add_argument(
        "--six-process", default="results/jbi_freeze/six_process_extended_run1.json"
    )
    parser.add_argument(
        "--output", default="results/jbi_v2/encrypted_round_accounting.json"
    )
    args = parser.parse_args()
    payload = run(args.in_process, args.six_process)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Round accounting written to: {output.resolve()}")


if __name__ == "__main__":
    main()
