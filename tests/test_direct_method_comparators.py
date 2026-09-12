from __future__ import annotations

import numpy as np

from evaluation.direct_method_comparators import inverse_variance_meta


def test_inverse_variance_meta_matches_manual_fixed_effect_calculation() -> None:
    estimates = [
        {"logHR": -0.4, "SE": 0.2},
        {"logHR": -0.2, "SE": 0.4},
        {"logHR": -0.5, "SE": 0.25},
    ]
    result = inverse_variance_meta(estimates)
    beta = np.asarray([-0.4, -0.2, -0.5])
    variance = np.square([0.2, 0.4, 0.25])
    weights = 1.0 / variance
    expected_beta = float(np.sum(weights * beta) / np.sum(weights))
    expected_se = float(np.sqrt(1.0 / np.sum(weights)))
    assert np.isclose(result["fixed_effect"]["logHR"], expected_beta)
    assert np.isclose(result["fixed_effect"]["SE"], expected_se)
    assert result["heterogeneity"]["I2_percent"] >= 0.0


def test_inverse_variance_meta_rejects_nonpositive_standard_error() -> None:
    try:
        inverse_variance_meta(
            [{"logHR": -0.4, "SE": 0.2}, {"logHR": -0.2, "SE": 0.0}]
        )
    except ValueError as exc:
        assert "positive SE" in str(exc)
    else:
        raise AssertionError("Expected a ValueError.")
