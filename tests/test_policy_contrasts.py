"""Analytical controls for paired summary calculations; no clinical records."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from recompute_policy_contrasts import recompute


def artificial_rows():
    return pd.DataFrame([
        dict(scenario_id=f'S{i}', stratum_id='G', strategy=policy,
             review_budget_fraction=budget, review_count=10, true_error_count=4,
             reviewed_error_count=2, reviewed_impactful_error_count=2,
             scenario_impactful=True, inferential_state_restored=bool(i % 2))
        for i in range(4) for budget in [.05, .1, .2]
        for policy in ['P0_stratified_random', 'P3_tiered_hybrid']])


def test_identical_policies_have_exact_null_contrasts():
    result = recompute(artificial_rows(), repetitions=30)
    for row in result.itertuples():
        expected = 1 if row.metric == 'error_yield_ratio' else 0
        assert row.point_estimate == expected
        assert row.percentile_95_ci_lower == expected
        assert row.percentile_95_ci_upper == expected
        assert row.failed_bootstrap_repetitions == 0


def test_missing_pair_and_inconsistent_stratum_rejected():
    frame = artificial_rows()
    with pytest.raises(ValueError):
        recompute(frame.iloc[1:], repetitions=2)
    frame.loc[0, 'stratum_id'] = 'different'
    with pytest.raises(ValueError):
        recompute(frame, repetitions=2)


def test_no_impactful_scenarios_preserves_nonestimability():
    frame = artificial_rows()
    frame['scenario_impactful'] = False
    result = recompute(frame, repetitions=12)
    undefined = result.loc[result.metric.ne('error_yield_ratio')]
    assert undefined.point_estimate.isna().all()
    assert undefined.percentile_95_ci_lower.isna().all()
    assert undefined.failed_bootstrap_repetitions.eq(12).all()
