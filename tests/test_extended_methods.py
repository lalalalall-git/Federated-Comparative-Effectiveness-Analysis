"""Checks for the publication workers used by the extended synthetic entry point."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from extended_synthetic import v3, targeted


def test_policy_constraint_failure_is_reported_without_relaxation():
    config=v3._read_yaml(ROOT/'audit/stage3/audit_v3_config.yaml')
    rows=[]
    for policy in config['hybrid_candidates']:
        rows.append(dict(scenario_id='artificial-rule-test',strategy=f'P3_{policy}_candidate',
            review_budget_fraction=.1,review_count=10,scenario_impactful=True,
            inferential_state_restored=True,decision_after='Pass',
            reviewed_impactful_error_count=1,true_error_count=2,
            false_data_error_classification=True,unnecessary_hold=True))
    table=pd.DataFrame(rows)
    summary,selected,reason=v3._development_policy_summary(table,table,config)
    assert selected=='H20'
    assert 'No candidate satisfied' in reason
    assert summary.unnecessary_hold.eq(1).all()
    assert config['policy_acceptability']['maximum_unnecessary_hold']==.1


def paired_rows():
    return pd.DataFrame([dict(dataset_type='validation',scenario_id=f'S{i}',error_domain='E',
        affected_center='C1',error_rate=.2,mechanism='M',strategy=policy,
        review_budget_fraction=budget,review_count=10,true_error_count=4,
        reviewed_error_count=i+1,reviewed_impactful_error_count=i+1,
        remaining_error_count=3-i,scenario_impactful=True,inferential_state_restored=i>0,
        recovery_loghr=.1*i,recovery_rmst=.2*i)
        for i in range(3) for budget in [.05,.1,.2]
        for policy in ['P0_stratified_random','P3_tiered_hybrid']])


def test_identical_paired_policies_have_zero_difference_intervals():
    result=targeted._cluster_bootstrap(paired_rows(),repetitions=20,seed=117)
    values=result[['point_estimate','percentile_95_ci_lower','percentile_95_ci_upper']]
    ratio=result.metric.str.endswith('_ratio')
    np.testing.assert_allclose(values.loc[ratio],1.,atol=1e-15)
    np.testing.assert_allclose(values.loc[~ratio],0.,atol=1e-15)
    assert result.estimable_bootstrap_repetitions.eq(20).all()


def test_missing_paired_policy_row_is_rejected():
    with pytest.raises(AssertionError,match='shape'):
        targeted._cluster_bootstrap(paired_rows().iloc[1:],repetitions=2,seed=117)
