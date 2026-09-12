"""Client-local simulation of clinically plausible data-integrity errors.

Only an aggregate manifest is returned with the perturbed local DataFrame.
Patient identifiers and selected row indices remain inside the Client.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd


SUPPORTED_ERROR_TYPES = {
    "false_negative_event",
    "false_positive_event",
    "time_earlier",
    "time_later",
    "time_scale_0_7",
    "time_scale_1_3",
    "treatment_swap",
}
SUPPORTED_MECHANISMS = {"nondifferential", "adc_only", "chemo_only"}


@dataclass(frozen=True)
class DataIntegrityScenario:
    """A prespecified center-specific data-quality perturbation."""

    center_id: str
    error_type: str
    rate: float
    mechanism: str = "nondifferential"
    seed: int = 2026
    time_shift_months: float = 3.0

    def validate(self) -> None:
        if self.error_type not in SUPPORTED_ERROR_TYPES:
            raise ValueError(f"Unsupported data-integrity error: {self.error_type}.")
        if self.mechanism not in SUPPORTED_MECHANISMS:
            raise ValueError(f"Unsupported error mechanism: {self.mechanism}.")
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError("Error rate must lie in [0, 1].")
        if self.error_type in {"time_earlier", "time_later"} and self.time_shift_months <= 0:
            raise ValueError("Time-recording shift must be positive.")


def _treatment_mask(
    data: pd.DataFrame,
    *,
    mechanism: str,
    treatment_numeric_col: str,
) -> np.ndarray:
    treatment = pd.to_numeric(data[treatment_numeric_col], errors="raise").to_numpy(
        dtype=int
    )
    if not set(np.unique(treatment)).issubset({0, 1}):
        raise ValueError("Treatment coding must be binary.")
    if mechanism == "adc_only":
        return treatment == 1
    if mechanism == "chemo_only":
        return treatment == 0
    return np.ones(len(data), dtype=bool)


def apply_data_integrity_error(
    data: pd.DataFrame,
    scenario: DataIntegrityScenario,
    *,
    columns: Mapping[str, str],
    treatment_coding: Mapping[str, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply one error locally and return only an aggregate audit manifest."""
    scenario.validate()
    required_keys = {
        "center_id",
        "patient_id",
        "treatment",
        "treatment_numeric",
        "time",
        "event",
    }
    missing_keys = required_keys - set(columns)
    if missing_keys:
        raise ValueError(f"Column mapping is missing keys: {sorted(missing_keys)}.")
    required_columns = [columns[key] for key in required_keys]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Local data is missing columns: {sorted(missing_columns)}.")
    center_values = set(data[columns["center_id"]].astype(str).unique())
    if center_values != {scenario.center_id}:
        raise ValueError(
            f"Scenario center {scenario.center_id} does not match local data "
            f"{sorted(center_values)}."
        )
    inverse_treatment = {int(value): key for key, value in treatment_coding.items()}
    if set(inverse_treatment) != {0, 1}:
        raise ValueError("Treatment coding must map exactly one label to 0 and one to 1.")

    perturbed = data.copy(deep=True)
    event_col = columns["event"]
    time_col = columns["time"]
    numeric_treatment_col = columns["treatment_numeric"]
    treatment_col = columns["treatment"]
    events_before = pd.to_numeric(perturbed[event_col], errors="raise").to_numpy(
        dtype=int
    ).copy()
    times_before = pd.to_numeric(perturbed[time_col], errors="raise").to_numpy(
        dtype=float
    ).copy()
    treatment_before = pd.to_numeric(
        perturbed[numeric_treatment_col], errors="raise"
    ).to_numpy(dtype=int).copy()
    if not set(np.unique(events_before)).issubset({0, 1}):
        raise ValueError("Event coding must be binary.")
    if not np.isfinite(times_before).all() or np.any(times_before <= 0):
        raise ValueError("Observed survival times must be finite and positive.")

    eligible = _treatment_mask(
        perturbed,
        mechanism=scenario.mechanism,
        treatment_numeric_col=numeric_treatment_col,
    )
    if scenario.error_type == "false_negative_event":
        eligible &= events_before == 1
    elif scenario.error_type == "false_positive_event":
        eligible &= events_before == 0

    eligible_indices = np.flatnonzero(eligible)
    selected_n = (
        0
        if scenario.rate == 0.0 or len(eligible_indices) == 0
        else min(
            len(eligible_indices),
            int(np.ceil(scenario.rate * len(eligible_indices))),
        )
    )
    rng = np.random.default_rng(scenario.seed)
    selected = (
        np.asarray([], dtype=int)
        if selected_n == 0
        else np.sort(rng.choice(eligible_indices, size=selected_n, replace=False))
    )

    if scenario.error_type == "false_negative_event":
        perturbed.loc[perturbed.index[selected], event_col] = 0
    elif scenario.error_type == "false_positive_event":
        perturbed.loc[perturbed.index[selected], event_col] = 1
    elif scenario.error_type in {"time_earlier", "time_later"}:
        sign = -1.0 if scenario.error_type == "time_earlier" else 1.0
        shifted = times_before[selected] + sign * scenario.time_shift_months
        perturbed.loc[perturbed.index[selected], time_col] = np.maximum(
            shifted, 1.0 / 30.4375
        )
    elif scenario.error_type in {"time_scale_0_7", "time_scale_1_3"}:
        multiplier = 0.7 if scenario.error_type == "time_scale_0_7" else 1.3
        perturbed.loc[perturbed.index[selected], time_col] = (
            times_before[selected] * multiplier
        )
    elif scenario.error_type == "treatment_swap":
        swapped = 1 - treatment_before[selected]
        perturbed.loc[perturbed.index[selected], numeric_treatment_col] = swapped
        perturbed.loc[perturbed.index[selected], treatment_col] = [
            inverse_treatment[int(value)] for value in swapped
        ]

    events_after = pd.to_numeric(perturbed[event_col], errors="raise").to_numpy(
        dtype=int
    )
    times_after = pd.to_numeric(perturbed[time_col], errors="raise").to_numpy(
        dtype=float
    )
    treatment_after = pd.to_numeric(
        perturbed[numeric_treatment_col], errors="raise"
    ).to_numpy(dtype=int)
    changed = (
        (events_after != events_before)
        | ~np.isclose(times_after, times_before, atol=0.0, rtol=0.0)
        | (treatment_after != treatment_before)
    )
    manifest: dict[str, Any] = {
        **asdict(scenario),
        "local_n": int(len(perturbed)),
        "eligible_n": int(len(eligible_indices)),
        "selected_n": int(selected_n),
        "actually_changed_n": int(changed.sum()),
        "event_count_before": int(events_before.sum()),
        "event_count_after": int(events_after.sum()),
        "adc_count_before": int(treatment_before.sum()),
        "adc_count_after": int(treatment_after.sum()),
        "minimum_time_before": float(times_before.min()),
        "minimum_time_after": float(times_after.min()),
        "patient_identifiers_disclosed": False,
    }
    if manifest["actually_changed_n"] != selected_n:
        raise AssertionError("Selected and actually changed row counts differ.")
    return perturbed, manifest
