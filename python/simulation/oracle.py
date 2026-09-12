"""Oracle marginal estimands for the synthetic multicenter DGP."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from simulation.dgp import (
    build_analysis_design,
    build_scenario_state,
    generate_covariates,
    generate_potential_event_times,
)


def _treatment_only_cox_all_events(
    time: np.ndarray, treatment: np.ndarray
) -> float:
    """Fit a one-covariate Cox model when every pseudo-trial subject has an event."""
    order = np.argsort(np.asarray(time, dtype=float), kind="mergesort")
    a = np.asarray(treatment, dtype=float)[order]
    beta = 0.0
    for _ in range(100):
        exp_eta = np.exp(beta * a)
        risk_s0 = np.cumsum(exp_eta[::-1])[::-1]
        risk_s1 = np.cumsum((exp_eta * a)[::-1])[::-1]
        mean = risk_s1 / risk_s0
        score = float(np.sum(a - mean))
        information = float(np.sum(mean * (1.0 - mean)))
        if information <= 0.0 or not np.isfinite(information):
            raise FloatingPointError("Oracle Cox information is non-positive.")
        delta = score / information
        beta += delta
        if abs(delta) <= 1.0e-10:
            return float(beta)
    raise RuntimeError("Oracle marginal Cox solver did not converge.")


def estimate_oracle_targets(
    scenario: Mapping[str, Any],
    *,
    batches: int | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Estimate the marginal Cox and RMST targets by randomized pseudo-trials."""
    state = build_scenario_state(scenario)
    n_batches = int(batches or scenario["oracle_batches"])
    n_per_batch = int(batch_size or scenario["oracle_batch_size"])
    if n_batches < 2 or n_per_batch < 1000:
        raise ValueError("Oracle requires at least two batches of at least 1000.")
    rng = np.random.default_rng(
        int(seed) if seed is not None else int(scenario["dgp_seed"]) + 900000
    )
    tau = float(scenario["rmst_tau"])
    rows: list[dict[str, float | int]] = []

    for batch in range(1, n_batches + 1):
        covariates = generate_covariates(
            scenario, state, rng=rng, n=n_per_batch
        )
        center_index = covariates["center_index"].to_numpy(dtype=int)
        design = build_analysis_design(covariates)
        event_uniform = rng.random(n_per_batch)
        time_a0 = generate_potential_event_times(
            design,
            center_index,
            state,
            treatment=np.zeros(n_per_batch),
            event_uniform=event_uniform,
            weibull_shape=float(scenario["weibull_shape"]),
            weibull_scale=float(scenario["weibull_scale"]),
        )
        time_a1 = generate_potential_event_times(
            design,
            center_index,
            state,
            treatment=np.ones(n_per_batch),
            event_uniform=event_uniform,
            weibull_shape=float(scenario["weibull_shape"]),
            weibull_scale=float(scenario["weibull_scale"]),
        )
        randomized = rng.integers(0, 2, size=n_per_batch)
        realized_time = np.where(randomized == 1, time_a1, time_a0)
        log_hr = _treatment_only_cox_all_events(realized_time, randomized)
        rmst_a0 = float(np.minimum(time_a0, tau).mean())
        rmst_a1 = float(np.minimum(time_a1, tau).mean())
        rows.append(
            {
                "batch": batch,
                "n": n_per_batch,
                "marginal_logHR": log_hr,
                "marginal_HR": float(np.exp(log_hr)),
                "RMST_A0": rmst_a0,
                "RMST_A1": rmst_a1,
                "RMST_difference_A1_minus_A0": rmst_a1 - rmst_a0,
            }
        )

    def summarize(key: str) -> tuple[float, float]:
        values = np.asarray([float(row[key]) for row in rows])
        return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))

    log_hr, log_hr_mcse = summarize("marginal_logHR")
    rmst_a0, rmst_a0_mcse = summarize("RMST_A0")
    rmst_a1, rmst_a1_mcse = summarize("RMST_A1")
    rmst_diff, rmst_diff_mcse = summarize("RMST_difference_A1_minus_A0")
    return {
        "scenario_id": str(scenario["scenario_id"]),
        "conditional_generating_logHR": float(state.conditional_log_hr),
        "conditional_generating_HR": float(np.exp(state.conditional_log_hr)),
        "oracle_marginal_logHR": log_hr,
        "oracle_marginal_logHR_MCSE": log_hr_mcse,
        "oracle_marginal_HR": float(np.exp(log_hr)),
        "oracle_RMST_A0": rmst_a0,
        "oracle_RMST_A0_MCSE": rmst_a0_mcse,
        "oracle_RMST_A1": rmst_a1,
        "oracle_RMST_A1_MCSE": rmst_a1_mcse,
        "oracle_RMST_difference_A1_minus_A0": rmst_diff,
        "oracle_RMST_difference_MCSE": rmst_diff_mcse,
        "Monte_Carlo_size": n_batches * n_per_batch,
        "Monte_Carlo_batches": n_batches,
        "batch_estimates": rows,
    }
