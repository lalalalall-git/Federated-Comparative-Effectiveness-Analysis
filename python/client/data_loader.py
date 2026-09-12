"""Load and validate one center's patient table.

This module is the only Stage 2 component that reads center CSV files. A server
receives ``PlainFederatedCoxClient`` objects and their aggregate messages, never
the DataFrames held by those clients.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from client.time_protocol import canonicalize_months


class CenterDataError(ValueError):
    """Raised when a local center file violates the Stage 2 schema."""


def load_center_data(
    center_id: str,
    path: str | Path,
    required_columns: Sequence[str],
    *,
    column_map: Mapping[str, str],
    treatment_coding: Mapping[str, int],
) -> pd.DataFrame:
    """Load exactly one center CSV and return a validated local DataFrame."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise CenterDataError(f"{center_id}: center file does not exist: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise CenterDataError(
            f"{center_id}: missing required columns {missing}. "
            "Stage 2A requires the precomputed IPTW column."
        )
    if df.empty:
        raise CenterDataError(f"{center_id}: center file is empty.")
    missing_values = [
        column for column in required_columns if df[column].isna().any()
    ]
    if missing_values:
        raise CenterDataError(
            f"{center_id}: required columns contain missing values {missing_values}."
        )

    patient_col = column_map["patient_id"]
    center_col = column_map["center_id"]
    treatment_col = column_map["treatment"]
    treatment_numeric_col = column_map["treatment_numeric"]
    time_col = column_map["time"]
    event_col = column_map["event"]
    weight_col = column_map["weight"]

    if df[patient_col].isna().any() or df[patient_col].astype(str).duplicated().any():
        raise CenterDataError(f"{center_id}: patient_id must be present and unique locally.")

    observed_centers = set(df[center_col].astype(str).str.strip().unique())
    if observed_centers != {center_id}:
        raise CenterDataError(
            f"{center_id}: center_id column contains unexpected values {sorted(observed_centers)}."
        )

    for column in (time_col, event_col, weight_col):
        try:
            df[column] = pd.to_numeric(df[column], errors="raise")
        except Exception as exc:  # pragma: no cover - pandas exception type varies
            raise CenterDataError(f"{center_id}: {column} must be numeric.") from exc

    if not np.isfinite(df[[time_col, event_col, weight_col]].to_numpy(dtype=float)).all():
        raise CenterDataError(f"{center_id}: time, event, and weight must be finite.")
    if (df[time_col] <= 0).any():
        raise CenterDataError(f"{center_id}: survival time must be strictly positive.")
    canonical_time = canonicalize_months(df[time_col].to_numpy(dtype=float))
    df[time_col] = canonical_time
    if not set(df[event_col].unique()).issubset({0, 1}):
        raise CenterDataError(f"{center_id}: event must be coded as 0/1.")
    if (df[weight_col] <= 0).any():
        raise CenterDataError(f"{center_id}: IPTW weights must be strictly positive.")

    treatment = df[treatment_col].astype(str).str.strip()
    unknown = sorted(set(treatment.unique()) - set(treatment_coding))
    if unknown:
        raise CenterDataError(f"{center_id}: unknown treatment labels {unknown}.")
    encoded = treatment.map(treatment_coding).astype(int)

    if treatment_numeric_col in df.columns:
        existing = pd.to_numeric(df[treatment_numeric_col], errors="raise").astype(int)
        if not existing.equals(encoded):
            raise CenterDataError(
                f"{center_id}: {treatment_numeric_col} conflicts with {treatment_col}."
            )
    df[treatment_col] = treatment
    df[treatment_numeric_col] = encoded
    df[event_col] = df[event_col].astype(int)
    df[patient_col] = df[patient_col].astype(str)
    df[center_col] = df[center_col].astype(str)
    return df.reset_index(drop=True)
