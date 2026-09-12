"""Client-local data-quality report and keyed dataset commitment.

The report exposes only aggregate counts and distribution summaries. The
optional HMAC commitment is computed over the entire canonicalized analysis
extract, not over individual rows, so patient identifiers are never released.
It detects accidental or unauthorized dataset-version changes during a
federated analysis but does not prove that the committed clinical values are
correct.
"""

from __future__ import annotations

import hashlib
import hmac
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


def center_quality_features(
    frames: Mapping[str, pd.DataFrame],
    columns: Mapping[str, str],
) -> dict[str, dict[str, float | int | str]]:
    """Return aggregate data-quality features without patient identifiers."""
    output: dict[str, dict[str, float | int | str]] = {}
    event_col = columns["event"]
    treatment_col = columns["treatment_numeric"]
    time_col = columns["time"]
    for center_id, frame in frames.items():
        event = pd.to_numeric(frame[event_col], errors="raise").to_numpy(dtype=int)
        treatment = pd.to_numeric(
            frame[treatment_col], errors="raise"
        ).to_numpy(dtype=int)
        observed_time = pd.to_numeric(
            frame[time_col], errors="raise"
        ).to_numpy(dtype=float)
        if not set(np.unique(event)).issubset({0, 1}):
            raise ValueError(f"{center_id}: event must be binary.")
        if not set(np.unique(treatment)).issubset({0, 1}):
            raise ValueError(f"{center_id}: treatment must be binary.")
        if np.any(observed_time <= 0) or not np.isfinite(observed_time).all():
            raise ValueError(f"{center_id}: survival time must be finite and positive.")
        adc = treatment == 1
        chemo = treatment == 0
        output[center_id] = {
            "center_id": center_id,
            "n": int(len(frame)),
            "event_n": int(event.sum()),
            "event_rate": float(event.mean()),
            "adc_n": int(adc.sum()),
            "adc_share": float(adc.mean()),
            "event_adc_n": int(event[adc].sum()),
            "event_adc_rate": float(event[adc].mean()) if adc.any() else math.nan,
            "event_chemo_n": int(event[chemo].sum()),
            "event_chemo_rate": (
                float(event[chemo].mean()) if chemo.any() else math.nan
            ),
            "followup_sum_months": float(observed_time.sum()),
            "followup_mean_months": float(observed_time.mean()),
            "followup_median_months": float(np.median(observed_time)),
            "minimum_time_months": float(observed_time.min()),
            "maximum_time_months": float(observed_time.max()),
            "patient_identifiers_disclosed": False,
        }
    return output


def _canonical_value(value: Any) -> str:
    if pd.isna(value):
        return "<NA>"
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return str(numeric)
        return format(numeric, ".17g")
    if isinstance(value, (int, np.integer, bool, np.bool_)):
        return str(int(value))
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def keyed_dataset_commitment(
    data: pd.DataFrame,
    *,
    center_id: str,
    analysis_columns: Sequence[str],
    secret_key: bytes,
    analysis_version: str,
) -> str:
    """Return an order-invariant HMAC-SHA256 commitment for one local extract."""
    if not secret_key:
        raise ValueError("Dataset commitment requires a non-empty secret key.")
    missing = [column for column in analysis_columns if column not in data]
    if missing:
        raise ValueError(f"Cannot commit missing columns: {missing}.")
    header = "\x1f".join(
        [analysis_version, center_id, *map(str, analysis_columns)]
    ).encode("utf-8")
    row_payloads: list[bytes] = []
    for values in data[list(analysis_columns)].itertuples(
        index=False, name=None
    ):
        encoded_values = [_canonical_value(value) for value in values]
        length_prefixed = "".join(
            f"{len(value.encode('utf-8'))}:{value}" for value in encoded_values
        )
        row_payloads.append(length_prefixed.encode("utf-8"))
    row_payloads.sort()
    digest = hmac.new(secret_key, digestmod=hashlib.sha256)
    digest.update(header)
    digest.update(f"\x1e{len(row_payloads)}\x1e".encode("utf-8"))
    for payload in row_payloads:
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def local_data_quality_report(
    data: pd.DataFrame,
    *,
    center_id: str,
    columns: Mapping[str, str],
    treatment_coding: Mapping[str, int],
    required_analysis_columns: Sequence[str],
    commitment_secret_key: bytes | None = None,
    analysis_version: str = "unspecified",
) -> dict[str, Any]:
    """Compute an aggregate, study-specific quality profile inside one client."""
    required_mapping = {
        "center_id",
        "patient_id",
        "treatment",
        "treatment_numeric",
        "time",
        "event",
    }
    missing_mapping = required_mapping - set(columns)
    if missing_mapping:
        raise ValueError(
            f"Column mapping is missing keys: {sorted(missing_mapping)}."
        )
    required_columns = list(dict.fromkeys(required_analysis_columns))
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(
            f"Local analysis extract is missing columns: {missing_columns}."
        )

    patient_col = columns["patient_id"]
    center_col = columns["center_id"]
    treatment_label_col = columns["treatment"]
    treatment_numeric_col = columns["treatment_numeric"]
    time_col = columns["time"]
    event_col = columns["event"]
    center_values = set(data[center_col].dropna().astype(str).unique())
    center_mismatch_n = int(
        (~data[center_col].astype(str).eq(str(center_id))).sum()
    )
    patient_ids = data[patient_col]
    event_numeric = pd.to_numeric(data[event_col], errors="coerce")
    treatment_numeric = pd.to_numeric(
        data[treatment_numeric_col], errors="coerce"
    )
    observed_time = pd.to_numeric(data[time_col], errors="coerce")
    inverse_treatment = {
        int(value): str(label) for label, value in treatment_coding.items()
    }
    expected_label = treatment_numeric.map(inverse_treatment)
    valid_numeric_treatment = treatment_numeric.isin([0, 1])
    label_mismatch = (
        valid_numeric_treatment
        & expected_label.notna()
        & ~data[treatment_label_col].astype(str).eq(expected_label.astype(str))
    )
    event_valid = event_numeric.isin([0, 1])
    treatment_valid = valid_numeric_treatment
    time_valid = observed_time.notna() & np.isfinite(observed_time) & (
        observed_time > 0
    )
    valid_event_values = event_numeric.loc[event_valid].astype(int)
    valid_treatment_values = treatment_numeric.loc[treatment_valid].astype(int)
    valid_times = observed_time.loc[time_valid].astype(float)

    report: dict[str, Any] = {
        "center_id": center_id,
        "analysis_version": analysis_version,
        "n": int(len(data)),
        "center_values_observed": sorted(center_values),
        "center_mismatch_n": center_mismatch_n,
        "unique_patient_id_n": int(patient_ids.nunique(dropna=True)),
        "missing_patient_id_n": int(patient_ids.isna().sum()),
        "duplicate_patient_id_n": int(
            patient_ids.duplicated(keep=False).sum()
        ),
        "missing_counts": {
            column: int(data[column].isna().sum())
            for column in required_columns
        },
        "invalid_event_n": int((~event_valid).sum()),
        "invalid_treatment_numeric_n": int((~treatment_valid).sum()),
        "treatment_label_numeric_mismatch_n": int(label_mismatch.sum()),
        "nonpositive_or_nonfinite_time_n": int((~time_valid).sum()),
        "event_n": int(valid_event_values.sum()),
        "adc_n": int(valid_treatment_values.sum()),
        "followup_min_months": (
            float(valid_times.min()) if not valid_times.empty else None
        ),
        "followup_q25_months": (
            float(valid_times.quantile(0.25))
            if not valid_times.empty
            else None
        ),
        "followup_median_months": (
            float(valid_times.median()) if not valid_times.empty else None
        ),
        "followup_q75_months": (
            float(valid_times.quantile(0.75))
            if not valid_times.empty
            else None
        ),
        "followup_max_months": (
            float(valid_times.max()) if not valid_times.empty else None
        ),
        "patient_identifiers_disclosed": False,
        "patient_rows_disclosed": False,
        "dataset_commitment": None,
        "dataset_commitment_algorithm": None,
        "commitment_scope_warning": (
            "A stable commitment proves version consistency only; it does not "
            "prove that source clinical values are correct."
        ),
    }
    report["hard_quality_gate_pass"] = bool(
        report["center_mismatch_n"] == 0
        and report["missing_patient_id_n"] == 0
        and report["duplicate_patient_id_n"] == 0
        and report["invalid_event_n"] == 0
        and report["invalid_treatment_numeric_n"] == 0
        and report["treatment_label_numeric_mismatch_n"] == 0
        and report["nonpositive_or_nonfinite_time_n"] == 0
    )
    if commitment_secret_key is not None:
        report["dataset_commitment"] = keyed_dataset_commitment(
            data,
            center_id=center_id,
            analysis_columns=required_columns,
            secret_key=commitment_secret_key,
            analysis_version=analysis_version,
        )
        report["dataset_commitment_algorithm"] = "HMAC-SHA256"
    return report
