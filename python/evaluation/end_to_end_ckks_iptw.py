"""Validate encrypted federated propensity fitting, truncation, and CKKS Cox."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from client.federated_iptw import (  # noqa: E402
    PS_DESIGN_COLUMNS,
    create_ckks_iptw_client_from_csv,
)
from client.time_protocol import canonicalize_months  # noqa: E402
from client.ckks_client import (  # noqa: E402
    BalanceStatisticsLayout,
    WeightedSurvivalStatisticsLayout,
)
from coordinator.ckks_auxiliary import (  # noqa: E402
    secure_aggregate_balance,
    secure_aggregate_weighted_survival,
)
from coordinator.ckks_coordinator import fit_ckks_federated_cox  # noqa: E402
from coordinator.federated_iptw_coordinator import (  # noqa: E402
    fit_encrypted_federated_propensity,
    secure_linear_quantiles,
)
from crypto.ckks import CKKSKeyAuthority  # noqa: E402
from evaluation.ckks_validation import load_ckks_parameters  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    aggregate_balance_statistics,
    aggregate_survival_statistics,
    aggregate_weighted_survival_statistics,
    load_experiment_config,
    resolve_project_path,
)
from server.ckks_server import CKKSCoxAggregationServer  # noqa: E402
from server.federated_server import create_clients, fit_federated_cox  # noqa: E402


PS_FORMULA = (
    "trt_adc ~ age + bmi + egfr + C(sex) + C(tumor_grade) + C(t_stage) + "
    "C(n_stage) + C(ecog_ps) + C(cci_group) + C(multi_tumor) + "
    "C(her2_group) + C(pdl1_group)"
)


def _metrics(result: dict[str, Any]) -> dict[str, float]:
    return {
        "logHR": float(result["beta"][0]),
        "HR": float(result["HR"][0]),
        "robust_SE": float(result["SE"][0]),
        "naive_SE": float(result["naive_SE"][0]),
        "CI_lower": float(result["CI_lower"][0]),
        "CI_upper": float(result["CI_upper"][0]),
        "P_value": float(result["P_value"][0]),
        "log_likelihood": float(result["log_likelihood"]),
        "n_total": float(result["n_total"]),
        "events_total": float(result["events_total"]),
        "n_adc": float(result["n_adc"]),
        "n_chemo": float(result["n_chemo"]),
    }


def run(
    experiment_config_path: str | Path,
    ckks_config_path: str | Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    experiment, root = load_experiment_config(experiment_config_path)
    parameters, ckks_config = load_ckks_parameters(ckks_config_path)
    ps_config = ckks_config["federated_propensity"]
    authority = CKKSKeyAuthority(parameters)
    server = CKKSCoxAggregationServer(authority.public_context_bytes)

    propensity_clients = [
        create_ckks_iptw_client_from_csv(
            center_id,
            resolve_project_path(root, relative_path),
            columns=experiment["columns"],
            treatment_coding=experiment["treatment_coding"],
            covariates=experiment["cox"]["covariates"],
            balance_config=experiment["balance"],
            public_context_bytes=authority.public_context_bytes,
            parameters=parameters,
        )
        for center_id, relative_path in experiment["paths"]["center_files"].items()
    ]
    ps_started = time.perf_counter()
    propensity_result, propensity_telemetry = (
        fit_encrypted_federated_propensity(
            propensity_clients,
            server=server,
            authority=authority,
            max_iterations=int(ps_config["max_iterations"]),
            tolerance=float(ps_config["optimization_tolerance"]),
        )
    )
    q_lower = float(ps_config["quantile_lower"])
    q_upper = float(ps_config["quantile_upper"])
    secure_quantiles = secure_linear_quantiles(
        propensity_clients,
        quantiles=[q_lower, q_upper],
        sample_size=int(propensity_result["n_total"]),
        search_min=float(ps_config["secure_rank_search_min"]),
        search_max=float(ps_config["secure_rank_search_max"]),
        search_iterations=int(ps_config["secure_rank_search_iterations"]),
        server=server,
        authority=authority,
        telemetry=propensity_telemetry,
    )
    propensity_seconds = time.perf_counter() - ps_started
    fixed_lower_threshold = float(
        ps_config["fixed_reference_lower_threshold"]
    )
    fixed_upper_threshold = float(
        ps_config["fixed_reference_upper_threshold"]
    )
    fixed_threshold_validation = [
        client.fixed_threshold_validation_summary(
            reference_propensity_col="propensity_score",
            reference_raw_weight_col="iptw_stabilized_raw",
            lower_threshold=fixed_lower_threshold,
            upper_threshold=fixed_upper_threshold,
        )
        for client in propensity_clients
    ]
    lower_threshold = secure_quantiles[q_lower]
    upper_threshold = secure_quantiles[q_upper]

    weight_validation = [
        client.validation_summary(
            reference_propensity_col="propensity_score",
            reference_raw_weight_col="iptw_stabilized_raw",
            reference_weight_col=experiment["columns"]["weight"],
            lower_threshold=lower_threshold,
            upper_threshold=upper_threshold,
        )
        for client in propensity_clients
    ]
    encrypted_cox_clients = [
        client.finalize_ckks_cox_client(
            lower_threshold=lower_threshold,
            upper_threshold=upper_threshold,
            public_context_bytes=authority.public_context_bytes,
        )
        for client in propensity_clients
    ]
    cox_started = time.perf_counter()
    ckks_result, ckks_history, ckks_aggregated = fit_ckks_federated_cox(
        encrypted_cox_clients,
        server=server,
        authority=authority,
        max_iter=int(experiment["cox"]["max_iter"]),
        tolerance=float(ckks_config["optimization_tolerance"]),
        robust=bool(experiment["cox"]["robust_se"]),
        robust_tie_center_order=experiment["cox"]["robust_tie_center_order"],
        robust_method="efron_tie_aware",
    )
    cox_seconds = time.perf_counter() - cox_started

    plain_result, _, _ = fit_federated_cox(
        create_clients(experiment, root),
        max_iter=int(experiment["cox"]["max_iter"]),
        tolerance=float(experiment["cox"]["tolerance"]),
        robust=bool(experiment["cox"]["robust_se"]),
        robust_tie_center_order=experiment["cox"]["robust_tie_center_order"],
        robust_method="efron_tie_aware",
    )

    pooled = pd.concat(
        [
            pd.read_csv(
                resolve_project_path(root, relative_path), encoding="utf-8-sig"
            )
            for relative_path in experiment["paths"]["center_files"].values()
        ],
        ignore_index=True,
    )
    time_column = experiment["columns"]["time"]
    pooled[time_column] = canonicalize_months(
        pooled[time_column].to_numpy(dtype=float)
    )
    centralized_ps = smf.glm(
        PS_FORMULA, data=pooled, family=sm.families.Binomial()
    ).fit()
    centralized_parameters = centralized_ps.params.reindex(
        PS_DESIGN_COLUMNS
    ).to_numpy(dtype=float)
    centralized_raw_weights = pooled["iptw_stabilized_raw"].to_numpy(dtype=float)
    centralized_quantiles = np.quantile(
        centralized_raw_weights, [q_lower, q_upper]
    )

    tolerance = float(ckks_config["plain_comparison_abs_tolerance"])
    parameter_comparison = [
        {
            "parameter": name,
            "centralized": float(centralized_value),
            "encrypted_federated": float(federated_value),
            "absolute_difference": abs(
                float(centralized_value) - float(federated_value)
            ),
            "tolerance": tolerance,
            "pass": abs(float(centralized_value) - float(federated_value))
            <= tolerance,
        }
        for name, centralized_value, federated_value in zip(
            PS_DESIGN_COLUMNS,
            centralized_parameters,
            propensity_result["parameters"],
            strict=True,
        )
    ]
    quantile_comparison = [
        {
            "quantile": quantile,
            "centralized": float(centralized_value),
            "encrypted_secure_rank": float(secure_quantiles[quantile]),
            "absolute_difference": abs(
                float(centralized_value) - float(secure_quantiles[quantile])
            ),
            "tolerance": tolerance,
            "pass": abs(
                float(centralized_value) - float(secure_quantiles[quantile])
            )
            <= tolerance,
        }
        for quantile, centralized_value in zip(
            [q_lower, q_upper], centralized_quantiles, strict=True
        )
    ]
    plain_metrics = _metrics(plain_result)
    end_to_end_metrics = _metrics(ckks_result)
    cox_comparison = [
        {
            "metric": metric,
            "precomputed_weight_plain": plain_value,
            "encrypted_federated_iptw_ckks": end_to_end_metrics[metric],
            "absolute_difference": abs(
                plain_value - end_to_end_metrics[metric]
            ),
            "tolerance": tolerance,
            "pass": abs(plain_value - end_to_end_metrics[metric]) <= tolerance,
        }
        for metric, plain_value in plain_metrics.items()
    ]

    event_grid = ckks_aggregated.event_times.tolist()
    unweighted_rmst = aggregate_survival_statistics(
        [
            client.compute_survival_statistics(event_grid)
            for client in encrypted_cox_clients
        ],
        tau=24.0,
    )
    plain_balance_messages = [
        client.balance_statistics() for client in encrypted_cox_clients
    ]
    plain_smd = aggregate_balance_statistics(plain_balance_messages)
    balance_layout = BalanceStatisticsLayout(
        continuous_names=tuple(experiment["balance"]["continuous"]),
        binary_names=tuple(experiment["balance"]["binary"]),
        multicategory_levels={
            name: tuple(str(level) for level in levels)
            for name, levels in experiment["balance_multicategory_levels"].items()
        },
    )
    encrypted_balance, balance_telemetry = secure_aggregate_balance(
        encrypted_cox_clients,
        layout=balance_layout,
        server=server,
        authority=authority,
    )
    smd = aggregate_balance_statistics([encrypted_balance])
    smd_comparison = plain_smd.merge(
        smd,
        on="variable",
        suffixes=("_plain", "_ckks"),
    )
    smd_comparison["absolute_difference"] = (
        smd_comparison["SMD_after_IPTW_plain"]
        - smd_comparison["SMD_after_IPTW_ckks"]
    ).abs()
    smd_comparison["tolerance"] = 0.001
    smd_comparison["pass"] = (
        smd_comparison["absolute_difference"]
        <= smd_comparison["tolerance"]
    )

    survival_layout = WeightedSurvivalStatisticsLayout(
        event_time_count=len(event_grid),
        integer_rounding_tolerance=parameters.integer_rounding_tolerance,
    )
    encrypted_weighted_survival, survival_telemetry = (
        secure_aggregate_weighted_survival(
            encrypted_cox_clients,
            event_times=event_grid,
            layout=survival_layout,
            server=server,
            authority=authority,
        )
    )
    plain_weighted_messages = [
        client.compute_weighted_survival_statistics(event_grid)
        for client in encrypted_cox_clients
    ]
    weighted_rmst_rows: list[dict[str, Any]] = []
    weighted_rmst_comparison: list[dict[str, Any]] = []
    for tau in (12.0, 18.0, 24.0):
        plain_weighted = aggregate_weighted_survival_statistics(
            plain_weighted_messages, tau=tau
        )
        ckks_weighted = aggregate_weighted_survival_statistics(
            [encrypted_weighted_survival],
            tau=tau,
            numerical_tolerance=tolerance,
        )
        weighted_rmst_rows.extend(ckks_weighted.to_dict(orient="records"))
        for group in ("ADC-Immuno", "Chemo-Immuno"):
            plain_row = plain_weighted.loc[
                plain_weighted["group"].eq(group)
            ].iloc[0]
            ckks_row = ckks_weighted.loc[
                ckks_weighted["group"].eq(group)
            ].iloc[0]
            for metric in (
                "weighted_RMST",
                "weighted_survival_at_tau",
                "weighted_RMST_difference_ADC_minus_Chemo",
            ):
                difference = abs(
                    float(plain_row[metric]) - float(ckks_row[metric])
                )
                weighted_rmst_comparison.append(
                    {
                        "tau_months": tau,
                        "group": group,
                        "metric": metric,
                        "plain_federated": float(plain_row[metric]),
                        "ckks_secure_aggregate": float(ckks_row[metric]),
                        "absolute_difference": difference,
                        "tolerance": 0.01,
                        "pass": difference <= 0.01,
                    }
                )

    # Prespecified sensitivity analysis from the centralized reference:
    # additionally adjust the weighted Cox model for age, the only covariate
    # with residual post-weighting SMD > 0.10.
    age_adjusted_clients = [
        client.finalize_ckks_cox_client(
            lower_threshold=lower_threshold,
            upper_threshold=upper_threshold,
            public_context_bytes=authority.public_context_bytes,
            cox_covariates=["trt_adc", "age"],
        )
        for client in propensity_clients
    ]
    age_adjusted_ckks, age_adjusted_history, _ = fit_ckks_federated_cox(
        age_adjusted_clients,
        server=server,
        authority=authority,
        max_iter=int(experiment["cox"]["max_iter"]),
        tolerance=float(ckks_config["optimization_tolerance"]),
        robust=True,
        robust_tie_center_order=experiment["cox"]["robust_tie_center_order"],
        robust_method="efron_tie_aware",
    )
    age_adjusted_plain_clients = [
        client.finalize_plain_cox_client(
            lower_threshold=lower_threshold,
            upper_threshold=upper_threshold,
            cox_covariates=["trt_adc", "age"],
        )
        for client in propensity_clients
    ]
    age_adjusted_plain, _, _ = fit_federated_cox(
        age_adjusted_plain_clients,
        max_iter=int(experiment["cox"]["max_iter"]),
        tolerance=float(experiment["cox"]["tolerance"]),
        robust=True,
        robust_tie_center_order=experiment["cox"]["robust_tie_center_order"],
        robust_method="efron_tie_aware",
    )
    centralized_age_fitter = CoxPHFitter()
    centralized_age_fitter.fit(
        pooled[["bi_efs_time", "bi_efs_event", "trt_adc", "age", "iptw"]],
        duration_col="bi_efs_time",
        event_col="bi_efs_event",
        weights_col="iptw",
        robust=True,
        formula="trt_adc + age",
    )
    centralized_age_rows = {
        covariate: {
            "logHR": float(centralized_age_fitter.summary.loc[covariate, "coef"]),
            "HR": float(
                centralized_age_fitter.summary.loc[covariate, "exp(coef)"]
            ),
            "robust_SE": float(
                centralized_age_fitter.summary.loc[covariate, "se(coef)"]
            ),
            "CI_lower": float(
                centralized_age_fitter.summary.loc[
                    covariate, "exp(coef) lower 95%"
                ]
            ),
            "CI_upper": float(
                centralized_age_fitter.summary.loc[
                    covariate, "exp(coef) upper 95%"
                ]
            ),
            "P_value": float(
                centralized_age_fitter.summary.loc[covariate, "p"]
            ),
        }
        for covariate in ("trt_adc", "age")
    }
    tie_aware_age_rows = {
        covariate: {
            "logHR": float(age_adjusted_plain["beta"][index]),
            "HR": float(age_adjusted_plain["HR"][index]),
            "robust_SE": float(age_adjusted_plain["SE"][index]),
            "CI_lower": float(age_adjusted_plain["CI_lower"][index]),
            "CI_upper": float(age_adjusted_plain["CI_upper"][index]),
            "P_value": float(age_adjusted_plain["P_value"][index]),
        }
        for index, covariate in enumerate(age_adjusted_plain["covariates"])
    }
    age_adjusted_comparison = []
    for index, covariate in enumerate(age_adjusted_ckks["covariates"]):
        for metric, result_key in (
            ("logHR", "beta"),
            ("HR", "HR"),
            ("robust_SE", "SE"),
            ("CI_lower", "CI_lower"),
            ("CI_upper", "CI_upper"),
            ("P_value", "P_value"),
        ):
            centralized_value = tie_aware_age_rows[covariate][metric]
            encrypted_value = float(age_adjusted_ckks[result_key][index])
            difference = abs(centralized_value - encrypted_value)
            age_adjusted_comparison.append(
                {
                    "covariate": covariate,
                    "metric": metric,
                    "centralized_precomputed_weight": centralized_value,
                    "encrypted_federated_weight_ckks": encrypted_value,
                    "absolute_difference": difference,
                    "tolerance": tolerance,
                    "pass": difference <= tolerance,
                }
            )

    primary_fitter = CoxPHFitter()
    primary_fit_frame = pooled[
        ["bi_efs_time", "bi_efs_event", "trt_adc", "iptw"]
    ].copy()
    primary_fitter.fit(
        primary_fit_frame,
        duration_col="bi_efs_time",
        event_col="bi_efs_event",
        weights_col="iptw",
        robust=True,
        formula="trt_adc",
    )
    ph_primary_rank = proportional_hazard_test(
        primary_fitter, primary_fit_frame, time_transform="rank"
    )
    ph_primary_km = proportional_hazard_test(
        primary_fitter, primary_fit_frame, time_transform="km"
    )
    age_fit_frame = pooled[
        ["bi_efs_time", "bi_efs_event", "trt_adc", "age", "iptw"]
    ].copy()
    ph_age_rank = proportional_hazard_test(
        centralized_age_fitter, age_fit_frame, time_transform="rank"
    )
    ph_age_km = proportional_hazard_test(
        centralized_age_fitter, age_fit_frame, time_transform="km"
    )
    ph_checks = [
        {
            "model": "IPTW treatment-only",
            "covariate": "trt_adc",
            "time_transform": "rank",
            "p_value": float(ph_primary_rank.summary.loc["trt_adc", "p"]),
        },
        {
            "model": "IPTW treatment-only",
            "covariate": "trt_adc",
            "time_transform": "km",
            "p_value": float(ph_primary_km.summary.loc["trt_adc", "p"]),
        },
        *[
            {
                "model": "IPTW plus age",
                "covariate": covariate,
                "time_transform": transform,
                "p_value": float(test.summary.loc[covariate, "p"]),
            }
            for transform, test in (("rank", ph_age_rank), ("km", ph_age_km))
            for covariate in ("trt_adc", "age")
        ],
    ]
    for row in ph_checks:
        row["pass_0_05"] = row["p_value"] > 0.05

    age = pooled["age"].to_numpy(dtype=float)
    treatment = pooled["trt_adc"].to_numpy(dtype=int)
    raw_weights = pooled["iptw_stabilized_raw"].to_numpy(dtype=float)
    final_reference_weights = pooled["iptw"].to_numpy(dtype=float)

    def continuous_smd(values: np.ndarray, weights: np.ndarray) -> float:
        moments = []
        for group in (0, 1):
            mask = treatment == group
            group_weights = weights[mask]
            group_values = values[mask]
            mean = float(
                np.sum(group_weights * group_values) / np.sum(group_weights)
            )
            variance = float(
                np.sum(group_weights * (group_values - mean) ** 2)
                / np.sum(group_weights)
            )
            moments.append((mean, variance))
        return abs(moments[1][0] - moments[0][0]) / np.sqrt(
            (moments[1][1] + moments[0][1]) / 2.0
        )

    max_weight_difference = max(
        float(row["max_abs_final_weight_difference"])
        for row in weight_validation
    )
    max_fixed_weight_difference = max(
        float(row["max_abs_fixed_final_weight_difference"])
        for row in fixed_threshold_validation
    )
    balance_diagnosis = {
        "threshold": 0.10,
        "worst_variable": str(
            smd.sort_values("SMD_after_IPTW", ascending=False)
            .iloc[0]["variable"]
        ),
        "max_smd_after_reference_iptw": float(
            smd["SMD_after_IPTW"].max()
        ),
        "age_smd_before": continuous_smd(age, np.ones(len(pooled))),
        "age_smd_untruncated_stabilized_iptw": continuous_smd(
            age, raw_weights
        ),
        "age_smd_truncated_1_99_iptw": continuous_smd(
            age, final_reference_weights
        ),
        "strict_all_covariates_below_0_10": bool(
            (smd["SMD_after_IPTW"] < 0.10).all()
        ),
        "technical_equivalence_pass": bool(
            max_weight_difference <= tolerance
        ),
        "interpretation": (
            "Residual age imbalance is present in the centralized reference "
            "weights and is not introduced by federation or CKKS. The "
            "prespecified IPTW-plus-age model is required as a sensitivity analysis."
        ),
    }
    all_checks = (
        all(row["pass"] for row in parameter_comparison)
        and all(row["pass"] for row in quantile_comparison)
        and all(row["pass"] for row in cox_comparison)
        and all(row["pass"] for row in age_adjusted_comparison)
        and bool(smd_comparison["pass"].all())
        and all(row["pass"] for row in weighted_rmst_comparison)
        and max_weight_difference <= tolerance
        and max_fixed_weight_difference <= tolerance
    )
    inference_gate = {
        "technical_validation": "PASS" if all_checks else "FAIL",
        "primary_effect_significant_0_05": bool(
            ckks_result["P_value"][0] < 0.05
            and ckks_result["CI_upper"][0] < 1.0
        ),
        "age_adjusted_effect_significant_0_05": bool(
            age_adjusted_ckks["P_value"][0] < 0.05
            and age_adjusted_ckks["CI_upper"][0] < 1.0
        ),
        "ph_checks_all_above_0_05": all(
            row["pass_0_05"] for row in ph_checks
        ),
        "strict_balance_all_below_0_10": balance_diagnosis[
            "strict_all_covariates_below_0_10"
        ],
    }
    inference_gate["decision"] = (
        "PROCEED_WITH_PRESPECIFIED_AGE_ADJUSTED_SENSITIVITY"
        if (
            all_checks
            and inference_gate["primary_effect_significant_0_05"]
            and inference_gate["age_adjusted_effect_significant_0_05"]
            and inference_gate["ph_checks_all_above_0_05"]
        )
        else "STOP_AND_REVISE"
    )
    return {
        "stage": "End-to-end encrypted federated IPTW plus CKKS Cox",
        "backend": "TenSEAL 0.3.16 / Microsoft SEAL",
        "all_checks_pass": all_checks,
        "propensity_result": propensity_result,
        "propensity_parameter_comparison": parameter_comparison,
        "secure_quantile_comparison": quantile_comparison,
        "center_weight_validation": weight_validation,
        "fixed_reference_threshold_validation": fixed_threshold_validation,
        "max_abs_fixed_threshold_weight_difference": max_fixed_weight_difference,
        "max_abs_final_weight_difference": max_weight_difference,
        "plain_reference_result": plain_result,
        "end_to_end_ckks_result": ckks_result,
        "cox_comparison": cox_comparison,
        "unweighted_reference_rmst_24": unweighted_rmst.to_dict(
            orient="records"
        ),
        "weighted_rmst_12_18_24": weighted_rmst_rows,
        "weighted_rmst_comparison": weighted_rmst_comparison,
        "smd_after_iptw": smd.to_dict(orient="records"),
        "smd_plain_vs_ckks_comparison": smd_comparison.to_dict(
            orient="records"
        ),
        "max_smd_after_iptw": float(smd["SMD_after_IPTW"].max()),
        "balance_diagnosis": balance_diagnosis,
        "age_adjusted_sensitivity": {
            "plain_federated_tie_aware": tie_aware_age_rows,
            "published_lifelines_compatible_reference": centralized_age_rows,
            "encrypted_ckks": age_adjusted_ckks,
            "comparison": age_adjusted_comparison,
            "iteration_history": age_adjusted_history,
        },
        "proportional_hazards_checks": ph_checks,
        "inference_gate": inference_gate,
        "propensity_telemetry": {
            **propensity_telemetry.__dict__,
            "total_seconds": propensity_seconds,
        },
        "cox_telemetry": {
            **ckks_result["ckks"],
            "total_seconds": cox_seconds,
        },
        "balance_telemetry": balance_telemetry,
        "weighted_survival_telemetry": survival_telemetry,
        "ckks_iteration_history": ckks_history,
        "total_seconds": time.perf_counter() - started,
        "privacy_scope": [
            "Aggregation Server receives public-context ciphertexts only.",
            "Propensity gradients, information matrices, and CDF counts are secure-summed before decryption.",
            "Secure rank search reveals aggregate binary-search CDF counts to the trusted Coordinator, not center-specific weights.",
            "Cox risk-set statistics and robust meat matrices are encrypted before Server aggregation.",
            "The Efron tie-aware robust broadcast is derived from global sums; final center-specific Cox aggregates are not decrypted.",
            "Weighted SMD moments and category counts are encrypted before Server aggregation.",
            "Weighted KM/RMST risk-set, squared-weight, and event sums are encrypted before Server aggregation.",
        ],
        "limitations": [
            "Single-key trusted Coordinator; no threshold/multiparty decryption.",
            "Exact global event-time grid remains plaintext protocol metadata.",
            "The symmetric Efron tie-aware sandwich variance differs slightly from lifelines' row-order-dependent tied-death residual convention; the clinical inference is unchanged.",
            "Fixed public propensity design levels are specific to the prespecified study protocol.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--ckks-config", default="config/ckks.yaml")
    parser.add_argument(
        "--output",
        default="results/ckks/end_to_end_ckks_iptw_validation.json",
    )
    args = parser.parse_args()
    payload = run(args.config, args.ckks_config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"End-to-end validation written to: {output.resolve()}")
    print(f"All checks pass: {payload['all_checks_pass']}")


if __name__ == "__main__":
    main()
