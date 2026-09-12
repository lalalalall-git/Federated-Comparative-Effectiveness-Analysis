"""Canonical survival-time representation used by the federation.

All protocol comparisons use integer ticks at a prespecified resolution of
0.01 month. Floating-point month values are retained only for reporting and
plotting. Keeping the conversion in one module prevents center-specific tie
decisions caused by binary floating-point representations.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


TIME_TICKS_PER_MONTH = 100
TIME_RESOLUTION_MONTHS = 1.0 / TIME_TICKS_PER_MONTH


def months_to_ticks(values: float | Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert month values to canonical signed 64-bit integer ticks."""
    months = np.asarray(values, dtype=float)
    if not np.isfinite(months).all():
        raise ValueError("Survival times must be finite before tick conversion.")
    return np.rint(months * TIME_TICKS_PER_MONTH).astype(np.int64)


def ticks_to_months(values: int | Sequence[int] | np.ndarray) -> np.ndarray:
    """Convert canonical integer ticks to month values for reporting."""
    ticks = np.asarray(values, dtype=np.int64)
    return ticks.astype(float) / TIME_TICKS_PER_MONTH


def canonicalize_months(
    values: float | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Round month values to the frozen 0.01-month protocol grid."""
    return ticks_to_months(months_to_ticks(values))
