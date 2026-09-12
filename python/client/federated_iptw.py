"""Client-side encrypted federated propensity-score and IPTW operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit

from client.ckks_client import CKKSFederatedCoxClient
from client.cox_statistics import PlainFederatedCoxClient
from client.data_loader import load_center_data
from crypto.ckks import (
    CKKSParameters,
    EncryptedVectorMessage,
    encrypt_vector,
    load_public_context,
)


# This column order matches patsy's treatment coding for LOCAL_PS_FORMULA in
# client/iptw.py and the centralized reference script.
PS_DESIGN_COLUMNS = [
    "Intercept",
    "C(sex)[T.Male]",
    "C(tumor_grade)[T.Low]",
    "C(t_stage)[T.T3]",
    "C(n_stage)[T.N1]",
    "C(ecog_ps)[T.1]",
    "C(ecog_ps)[T.2]",
    "C(cci_group)[T.CCI_ge2]",
    "C(multi_tumor)[T.Yes]",
    "C(her2_group)[T.IHC1]",
    "C(her2_group)[T.IHC2_3]",
    "C(pdl1_group)[T.CPS_lt1]",
    "age",
    "bmi",
    "egfr",
]


def build_reference_ps_design(data: pd.DataFrame) -> np.ndarray:
    """Build the exact centralized-reference logistic design matrix."""

    required = [
        "sex",
        "tumor_grade",
        "t_stage",
        "n_stage",
        "ecog_ps",
        "cci_group",
        "multi_tumor",
        "her2_group",
        "pdl1_group",
        "age",
        "bmi",
        "egfr",
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing propensity-score columns: {missing}.")
    n = len(data)
    categorical = {
        "sex": {"Female", "Male"},
        "tumor_grade": {"High", "Low"},
        "t_stage": {"T2", "T3"},
        "n_stage": {"N0", "N1"},
        "ecog_ps": {"0", "1", "2"},
        "cci_group": {"CCI_0_1", "CCI_ge2"},
        "multi_tumor": {"No", "Yes"},
        "her2_group": {"IHC0", "IHC1", "IHC2_3"},
        "pdl1_group": {"CPS_ge1", "CPS_lt1"},
    }
    strings = {column: data[column].astype(str) for column in categorical}
    for column, allowed in categorical.items():
        unexpected = set(strings[column].unique()) - allowed
        if unexpected:
            raise ValueError(f"{column}: unexpected levels {sorted(unexpected)}.")
    matrix = np.column_stack(
        [
            np.ones(n),
            strings["sex"].eq("Male").to_numpy(dtype=float),
            strings["tumor_grade"].eq("Low").to_numpy(dtype=float),
            strings["t_stage"].eq("T3").to_numpy(dtype=float),
            strings["n_stage"].eq("N1").to_numpy(dtype=float),
            strings["ecog_ps"].eq("1").to_numpy(dtype=float),
            strings["ecog_ps"].eq("2").to_numpy(dtype=float),
            strings["cci_group"].eq("CCI_ge2").to_numpy(dtype=float),
            strings["multi_tumor"].eq("Yes").to_numpy(dtype=float),
            strings["her2_group"].eq("IHC1").to_numpy(dtype=float),
            strings["her2_group"].eq("IHC2_3").to_numpy(dtype=float),
            strings["pdl1_group"].eq("CPS_lt1").to_numpy(dtype=float),
            pd.to_numeric(data["age"], errors="raise").to_numpy(dtype=float),
            pd.to_numeric(data["bmi"], errors="raise").to_numpy(dtype=float),
            pd.to_numeric(data["egfr"], errors="raise").to_numpy(dtype=float),
        ]
    )
    if matrix.shape != (n, len(PS_DESIGN_COLUMNS)):
        raise AssertionError("Unexpected propensity-score design shape.")
    if not np.isfinite(matrix).all():
        raise ValueError("Propensity-score design contains non-finite values.")
    return matrix


class CKKSFederatedIPTWClient:
    """Keep propensity rows local and emit encrypted additive messages."""

    def __init__(
        self,
        center_id: str,
        data: pd.DataFrame,
        *,
        columns: Mapping[str, str],
        covariates: Sequence[str],
        balance_config: Mapping[str, Any],
        public_context_bytes: bytes | None,
        parameters: CKKSParameters | None,
        design_matrix: np.ndarray | None = None,
        parameter_names: Sequence[str] | None = None,
    ) -> None:
        self.center_id = center_id
        self._data = data.copy()
        self.columns = dict(columns)
        self.covariates = list(covariates)
        self.balance_config = dict(balance_config)
        if (public_context_bytes is None) != (parameters is None):
            raise ValueError(
                "CKKS public context and parameters must be supplied together."
            )
        self.parameters = parameters
        self._public_context = (
            None
            if public_context_bytes is None
            else load_public_context(public_context_bytes)
        )
        if design_matrix is None:
            if parameter_names is not None:
                raise ValueError(
                    "Custom parameter names require a custom design matrix."
                )
            self._x = build_reference_ps_design(self._data)
            self.parameter_names = list(PS_DESIGN_COLUMNS)
        else:
            if parameter_names is None:
                raise ValueError(
                    "A custom design matrix requires explicit parameter names."
                )
            self._x = np.asarray(design_matrix, dtype=float).copy()
            self.parameter_names = list(parameter_names)
            if self._x.ndim != 2 or self._x.shape[0] != len(self._data):
                raise ValueError(
                    "Custom propensity design must be a 2D matrix with one row "
                    "per local patient."
                )
            if self._x.shape[1] != len(self.parameter_names):
                raise ValueError(
                    "Custom propensity design width does not match parameter names."
                )
            if len(set(self.parameter_names)) != len(self.parameter_names):
                raise ValueError("Custom propensity parameter names must be unique.")
            if not np.isfinite(self._x).all():
                raise ValueError("Custom propensity design contains non-finite values.")
        self._y = pd.to_numeric(
            self._data[self.columns["treatment_numeric"]], errors="raise"
        ).to_numpy(dtype=int)
        if not set(np.unique(self._y)).issubset({0, 1}):
            raise ValueError(f"{center_id}: treatment must be binary.")
        self._raw_weights: np.ndarray | None = None
        self._propensity_scores: np.ndarray | None = None

    @property
    def parameter_count(self) -> int:
        return self._x.shape[1]

    def compute_fit_statistics(self, theta: Sequence[float]) -> np.ndarray:
        """Return additive propensity sufficient statistics.

        This plaintext message is used by the high-throughput sensitivity
        harness. It contains only center aggregates; no patient row,
        propensity score, or individual weight leaves the Client.
        """
        theta_array = np.asarray(theta, dtype=float)
        if theta_array.shape != (self.parameter_count,):
            raise ValueError("Propensity theta dimension mismatch.")
        mu = expit(self._x @ theta_array)
        variance = mu * (1.0 - mu)
        gradient = self._x.T @ (self._y - mu)
        information = self._x.T @ (variance[:, None] * self._x)
        tiny = np.finfo(float).tiny
        log_likelihood = float(
            np.sum(
                self._y * np.log(np.clip(mu, tiny, 1.0))
                + (1 - self._y) * np.log(np.clip(1.0 - mu, tiny, 1.0))
            )
        )
        return np.concatenate(
            [
                np.asarray(
                    [len(self._y), int(self._y.sum()), log_likelihood],
                    dtype=float,
                ),
                gradient,
                information.reshape(-1),
            ]
        )

    def compute_encrypted_fit_statistics(
        self, theta: Sequence[float], *, label: str
    ) -> EncryptedVectorMessage:
        if self._public_context is None or self.parameters is None:
            raise RuntimeError("This propensity client has no CKKS public context.")
        vector = self.compute_fit_statistics(theta)
        return encrypt_vector(
            public_context=self._public_context,
            sender_id=self.center_id,
            label=label,
            values=vector,
            chunk_size=self.parameters.chunk_size,
        )

    def initialize_raw_weights(
        self, theta: Sequence[float], *, global_treated_prevalence: float
    ) -> None:
        if not 0.0 < global_treated_prevalence < 1.0:
            raise ValueError("Global treated prevalence must lie in (0, 1).")
        theta_array = np.asarray(theta, dtype=float)
        propensity = expit(self._x @ theta_array)
        if not np.isfinite(propensity).all() or np.any(
            (propensity <= 0.0) | (propensity >= 1.0)
        ):
            raise FloatingPointError("Federated propensity scores are invalid.")
        raw = np.where(
            self._y == 1,
            global_treated_prevalence / propensity,
            (1.0 - global_treated_prevalence) / (1.0 - propensity),
        )
        if not np.isfinite(raw).all() or np.any(raw <= 0.0):
            raise FloatingPointError("Federated raw IPTW values are invalid.")
        self._propensity_scores = propensity
        self._raw_weights = raw

    def compute_cdf_counts(
        self,
        candidates: Sequence[float],
        *,
        search_min: float,
        search_max: float,
    ) -> np.ndarray:
        """Return aggregate local counts for secure/order-statistic search."""
        if self._raw_weights is None:
            raise RuntimeError("Raw IPTW values have not been initialized.")
        candidate_array = np.asarray(candidates, dtype=float)
        if not np.isfinite(candidate_array).all():
            raise ValueError("CDF candidates must be finite.")
        if not float(search_min) < float(search_max):
            raise ValueError("Secure-rank search bounds must be increasing.")
        if np.any(
            (candidate_array < float(search_min))
            | (candidate_array > float(search_max))
        ):
            raise ValueError("CDF candidate is outside the public search bracket.")
        return np.asarray(
            [
                int(np.sum(self._raw_weights <= candidate))
                for candidate in candidate_array
            ],
            dtype=float,
        )

    def compute_encrypted_cdf_counts(
        self,
        candidates: Sequence[float],
        *,
        search_min: float,
        search_max: float,
        label: str,
    ) -> EncryptedVectorMessage:
        if self._public_context is None or self.parameters is None:
            raise RuntimeError("This propensity client has no CKKS public context.")
        counts = self.compute_cdf_counts(
            candidates,
            search_min=search_min,
            search_max=search_max,
        )
        return encrypt_vector(
            public_context=self._public_context,
            sender_id=self.center_id,
            label=label,
            values=counts,
            chunk_size=self.parameters.chunk_size,
        )

    def finalize_plain_cox_client(
        self,
        *,
        lower_threshold: float,
        upper_threshold: float,
        cox_covariates: Sequence[str] | None = None,
    ) -> PlainFederatedCoxClient:
        if self._raw_weights is None or self._propensity_scores is None:
            raise RuntimeError("Raw IPTW values have not been initialized.")
        if lower_threshold > upper_threshold:
            raise ValueError("IPTW truncation thresholds are reversed.")
        weighted = self._data.copy()
        weighted["propensity_score_federated"] = self._propensity_scores
        weighted["iptw_federated"] = np.clip(
            self._raw_weights, lower_threshold, upper_threshold
        )
        weighted_columns = dict(self.columns)
        weighted_columns["weight"] = "iptw_federated"
        return PlainFederatedCoxClient(
            self.center_id,
            weighted,
            columns=weighted_columns,
            covariates=(
                list(cox_covariates)
                if cox_covariates is not None
                else self.covariates
            ),
            balance_config=self.balance_config,
        )

    def finalize_ckks_cox_client(
        self,
        *,
        lower_threshold: float,
        upper_threshold: float,
        public_context_bytes: bytes,
        cox_covariates: Sequence[str] | None = None,
    ) -> CKKSFederatedCoxClient:
        if self.parameters is None:
            raise RuntimeError("This propensity client has no CKKS parameters.")
        plain = self.finalize_plain_cox_client(
            lower_threshold=lower_threshold,
            upper_threshold=upper_threshold,
            cox_covariates=cox_covariates,
        )
        return CKKSFederatedCoxClient(
            plain,
            public_context_bytes=public_context_bytes,
            parameters=self.parameters,
        )

    def validation_summary(
        self,
        *,
        reference_propensity_col: str,
        reference_raw_weight_col: str,
        reference_weight_col: str,
        lower_threshold: float,
        upper_threshold: float,
    ) -> dict[str, float | str]:
        """Aggregate-only audit against a precomputed local reference column."""
        if self._raw_weights is None or self._propensity_scores is None:
            raise RuntimeError("Raw IPTW values have not been initialized.")
        reference_propensity = pd.to_numeric(
            self._data[reference_propensity_col], errors="raise"
        ).to_numpy(dtype=float)
        reference_raw = pd.to_numeric(
            self._data[reference_raw_weight_col], errors="raise"
        ).to_numpy(dtype=float)
        reference_final = pd.to_numeric(
            self._data[reference_weight_col], errors="raise"
        ).to_numpy(dtype=float)
        final_weights = np.clip(
            self._raw_weights, lower_threshold, upper_threshold
        )
        return {
            "center_id": self.center_id,
            "ps_min": float(self._propensity_scores.min()),
            "ps_max": float(self._propensity_scores.max()),
            "raw_weight_min": float(self._raw_weights.min()),
            "raw_weight_max": float(self._raw_weights.max()),
            "max_abs_ps_difference": float(
                np.max(np.abs(self._propensity_scores - reference_propensity))
            ),
            "max_abs_raw_weight_difference": float(
                np.max(np.abs(self._raw_weights - reference_raw))
            ),
            "max_abs_final_weight_difference": float(
                np.max(np.abs(final_weights - reference_final))
            ),
        }

    def fixed_threshold_validation_summary(
        self,
        *,
        reference_propensity_col: str,
        reference_raw_weight_col: str,
        lower_threshold: float,
        upper_threshold: float,
    ) -> dict[str, float | str]:
        """Validate a fixed-threshold path without exporting patient weights."""
        if self._raw_weights is None or self._propensity_scores is None:
            raise RuntimeError("Raw IPTW values have not been initialized.")
        reference_propensity = pd.to_numeric(
            self._data[reference_propensity_col], errors="raise"
        ).to_numpy(dtype=float)
        reference_raw = pd.to_numeric(
            self._data[reference_raw_weight_col], errors="raise"
        ).to_numpy(dtype=float)
        expected_final = np.clip(
            reference_raw, lower_threshold, upper_threshold
        )
        actual_final = np.clip(
            self._raw_weights, lower_threshold, upper_threshold
        )
        return {
            "center_id": self.center_id,
            "fixed_lower_threshold": float(lower_threshold),
            "fixed_upper_threshold": float(upper_threshold),
            "max_abs_ps_difference": float(
                np.max(np.abs(self._propensity_scores - reference_propensity))
            ),
            "max_abs_raw_weight_difference": float(
                np.max(np.abs(self._raw_weights - reference_raw))
            ),
            "max_abs_fixed_final_weight_difference": float(
                np.max(np.abs(actual_final - expected_final))
            ),
        }


class PlainFederatedIPTWClient(CKKSFederatedIPTWClient):
    """Aggregate-only propensity client for repeated plaintext stress tests."""

    def __init__(
        self,
        center_id: str,
        data: pd.DataFrame,
        *,
        columns: Mapping[str, str],
        covariates: Sequence[str],
        balance_config: Mapping[str, Any],
        design_matrix: np.ndarray | None = None,
        parameter_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            center_id,
            data,
            columns=columns,
            covariates=covariates,
            balance_config=balance_config,
            public_context_bytes=None,
            parameters=None,
            design_matrix=design_matrix,
            parameter_names=parameter_names,
        )


def create_ckks_iptw_client_from_csv(
    center_id: str,
    path: str | Path,
    *,
    columns: Mapping[str, str],
    treatment_coding: Mapping[str, int],
    covariates: Sequence[str],
    balance_config: Mapping[str, Any],
    public_context_bytes: bytes,
    parameters: CKKSParameters,
) -> CKKSFederatedIPTWClient:
    required = [
        columns["patient_id"],
        columns["center_id"],
        columns["treatment"],
        columns["time"],
        columns["event"],
        columns["weight"],
        *covariates,
        *(
            ["age", "bmi", "egfr", "sex", "tumor_grade", "t_stage", "n_stage"]
        ),
        "ecog_ps",
        "cci_group",
        "multi_tumor",
        "her2_group",
        "pdl1_group",
    ]
    data = load_center_data(
        center_id,
        path,
        list(dict.fromkeys(required)),
        column_map=columns,
        treatment_coding=treatment_coding,
    )
    return CKKSFederatedIPTWClient(
        center_id,
        data,
        columns=columns,
        covariates=covariates,
        balance_config=balance_config,
        public_context_bytes=public_context_bytes,
        parameters=parameters,
    )
