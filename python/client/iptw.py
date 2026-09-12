"""Stage 2A helpers for precomputed centralized IPTW weights.

Local propensity-score fitting is deliberately not used in the strict
centralized-vs-federated reproduction path.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


LOCAL_PS_FORMULA = (
    "trt_adc ~ age + bmi + egfr + C(sex) + C(tumor_grade) + C(t_stage) + "
    "C(n_stage) + C(ecog_ps) + C(cci_group) + C(multi_tumor) + "
    "C(her2_group) + C(pdl1_group)"
)


def estimate_local_iptw(
    df: pd.DataFrame,
    *,
    treatment_col: str = "trt_adc",
    output_col: str = "iptw_local",
    ps_formula: str = LOCAL_PS_FORMULA,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit one center's PS model and return local stabilized/truncated IPTW.

    This is a Stage 2B sensitivity path. Its weights are intentionally not
    expected to equal the all-cohort centralized propensity-score weights.
    """
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("IPTW truncation quantiles must satisfy 0 <= lower < upper <= 1.")
    data = df.copy()
    treatment = pd.to_numeric(data[treatment_col], errors="raise").astype(int)
    if set(treatment.unique()) != {0, 1}:
        raise ValueError("A local IPTW fit requires both treatment groups.")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = smf.glm(
            ps_formula,
            data=data,
            family=sm.families.Binomial(),
        ).fit()
    propensity_score = np.asarray(model.predict(data), dtype=float)
    if not np.isfinite(propensity_score).all():
        raise FloatingPointError("Local propensity-score predictions are non-finite.")
    if (propensity_score < 0).any() or (propensity_score > 1).any():
        raise FloatingPointError("Local propensity scores must lie in [0, 1].")

    p_treated = float(treatment.mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_weight = np.where(
            treatment.to_numpy() == 1,
            p_treated / propensity_score,
            (1.0 - p_treated) / (1.0 - propensity_score),
        )
    if not np.isfinite(raw_weight).all() or (raw_weight <= 0).any():
        raise FloatingPointError(
            "Local IPTW contains non-finite/non-positive values; "
            "the local propensity model is too unstable."
        )

    q_low, q_high = np.quantile(
        raw_weight, [lower_quantile, upper_quantile]
    )
    truncated = np.clip(raw_weight, q_low, q_high)
    data["propensity_score_local"] = propensity_score
    data["iptw_local_raw"] = raw_weight
    data[output_col] = truncated

    warning_messages = sorted({str(item.message) for item in caught})
    separation_flag = bool(
        propensity_score.min() < 1e-6 or propensity_score.max() > 1.0 - 1e-6
    )
    diagnostics: dict[str, Any] = {
        "n": int(len(data)),
        "n_parameters": int(len(model.params)),
        "converged": bool(model.converged),
        "p_treated_local": p_treated,
        "ps_min": float(propensity_score.min()),
        "ps_max": float(propensity_score.max()),
        "raw_weight_min": float(raw_weight.min()),
        "raw_weight_max": float(raw_weight.max()),
        "weight_q01": float(q_low),
        "weight_q99": float(q_high),
        "truncated_weight_min": float(truncated.min()),
        "truncated_weight_max": float(truncated.max()),
        "truncated_weight_mean": float(truncated.mean()),
        "warning_count": len(warning_messages),
        "warnings": " | ".join(warning_messages),
        "separation_risk": separation_flag,
        "ps_formula": ps_formula,
        "weight_scope": "center-local",
    }
    return data, diagnostics


def validate_precomputed_iptw(df: pd.DataFrame, weight_col: str) -> pd.Series:
    """Return a numeric, finite, strictly positive precomputed weight series."""
    if weight_col not in df.columns:
        raise ValueError(
            f"Missing {weight_col!r}. Run the centralized reference and create "
            "derived center files with precomputed weights first."
        )
    weights = pd.to_numeric(df[weight_col], errors="raise").astype(float)
    if not np.isfinite(weights.to_numpy()).all() or (weights <= 0).any():
        raise ValueError(f"{weight_col!r} must contain finite, positive values.")
    return weights


def summarize_precomputed_iptw(
    center_id: str, df: pd.DataFrame, weight_col: str
) -> dict[str, float | int | str]:
    weights = validate_precomputed_iptw(df, weight_col)
    return {
        "center_id": center_id,
        "n": int(len(weights)),
        "weight_sum": float(weights.sum()),
        "weight_mean": float(weights.mean()),
        "weight_min": float(weights.min()),
        "weight_q01": float(weights.quantile(0.01)),
        "weight_q99": float(weights.quantile(0.99)),
        "weight_max": float(weights.max()),
    }


def compute_local_balance_statistics(
    center_id: str,
    df: pd.DataFrame,
    *,
    treatment_col: str,
    weight_col: str,
    balance_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Create center-level weighted moments used for federated SMDs."""
    weights = validate_precomputed_iptw(df, weight_col).to_numpy(dtype=float)
    treatment = pd.to_numeric(df[treatment_col], errors="raise").to_numpy(dtype=int)
    if not set(np.unique(treatment)).issubset({0, 1}):
        raise ValueError("Treatment must be coded as 0/1 for balance summaries.")

    output: dict[str, Any] = {
        "center_id": center_id,
        "continuous": {},
        "binary": {},
        "multicategory": {},
    }

    for display_name, column in balance_config.get("continuous", {}).items():
        values = pd.to_numeric(df[column], errors="raise").to_numpy(dtype=float)
        output["continuous"][display_name] = {}
        for group in (0, 1):
            mask = treatment == group
            w = weights[mask]
            x = values[mask]
            output["continuous"][display_name][str(group)] = {
                "sum_w": float(w.sum()),
                "sum_wx": float(np.sum(w * x)),
                "sum_wx2": float(np.sum(w * x * x)),
            }

    for display_name, spec in balance_config.get("binary", {}).items():
        values = (
            df[spec["column"]].astype(str) == str(spec["positive"])
        ).to_numpy(dtype=float)
        output["binary"][display_name] = {}
        for group in (0, 1):
            mask = treatment == group
            w = weights[mask]
            output["binary"][display_name][str(group)] = {
                "sum_w": float(w.sum()),
                "sum_w_positive": float(np.sum(w * values[mask])),
            }

    for display_name, column in balance_config.get("multicategory", {}).items():
        values = df[column].astype(str).to_numpy()
        output["multicategory"][display_name] = {}
        for group in (0, 1):
            mask = treatment == group
            levels: dict[str, float] = {}
            for level in sorted(np.unique(values)):
                levels[str(level)] = float(weights[mask & (values == level)].sum())
            output["multicategory"][display_name][str(group)] = levels
    return output
