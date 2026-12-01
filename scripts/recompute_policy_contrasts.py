"""Recompute revised Table 4 contrasts from paired scenario summaries.

No clinical inputs are distributed with this calculator. See docs/RUNNING.md.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

METRICS = ['error_yield_ratio', 'impactful_error_recall_difference',
           'inferential_state_recovery_difference']
COLUMNS = ['scenario_id', 'stratum_id', 'strategy', 'review_budget_fraction',
           'review_count', 'true_error_count', 'reviewed_error_count',
           'reviewed_impactful_error_count', 'scenario_impactful',
           'inferential_state_restored']


def validate(frame):
    if set(frame.columns) != set(COLUMNS):
        raise ValueError('Input must contain exactly the documented ten fields')
    if frame.empty or frame.isna().any().any():
        raise ValueError('Input must be nonempty and contain no missing values')
    x = frame.copy()
    for column in ['scenario_id', 'stratum_id', 'strategy']:
        x[column] = x[column].astype(str)
    if set(x.strategy) != {'P0_stratified_random', 'P3_tiered_hybrid'}:
        raise ValueError('Both P0 and P3 are required')
    if set(x.review_budget_fraction) != {.05, .1, .2}:
        raise ValueError('Expected budgets 0.05, 0.10 and 0.20')
    if x.duplicated(['scenario_id', 'strategy', 'review_budget_fraction']).any():
        raise ValueError('Duplicate paired scenario rows')
    for column in ['scenario_impactful', 'inferential_state_restored']:
        if not x[column].isin([True, False, 0, 1]).all():
            raise ValueError(f'{column} must contain booleans or 0/1')
        x[column] = x[column].astype(bool)
    for column in ['review_count', 'true_error_count', 'reviewed_error_count',
                   'reviewed_impactful_error_count']:
        a = x[column].to_numpy(float)
        if not (np.isfinite(a) & (a >= 0) & (a == np.floor(a))).all():
            raise ValueError(f'{column} must contain nonnegative integer counts')
        x[column] = a
    if ((x.reviewed_error_count > x.review_count) |
        (x.reviewed_error_count > x.true_error_count) |
        (x.reviewed_impactful_error_count > x.reviewed_error_count)).any():
        raise ValueError('Inconsistent review/error counts')
    grouped = x.groupby('scenario_id')
    if not grouped.size().eq(6).all():
        raise ValueError('Each scenario requires both policies at all three budgets')
    for column in ['stratum_id', 'true_error_count', 'scenario_impactful']:
        if not grouped[column].nunique().eq(1).all():
            raise ValueError(f'{column} must agree across paired scenario rows')
    return x


def recompute(x, repetitions=2000, seed=65000001):
    if repetitions < 1:
        raise ValueError('repetitions must be positive')
    x = validate(x)
    meta=x.loc[x.strategy.eq('P0_stratified_random') & np.isclose(x.review_budget_fraction,.05),['scenario_id','stratum_id']].sort_values('scenario_id').reset_index(drop=True)
    n=len(meta);strata=[g.index.to_numpy() for _,g in meta.groupby('stratum_id',sort=True)]
    arrays={}
    for budget in [.05,.1,.2]:
        for policy in ['P0_stratified_random','P3_tiered_hybrid']:
            a=x.loc[np.isclose(x.review_budget_fraction,budget)&x.strategy.eq(policy)].sort_values('scenario_id')
            if a.scenario_id.tolist()!=meta.scenario_id.tolist():raise AssertionError('Broken policy pairing')
            arrays[(budget,policy)]=a
    def metric(budget,w):
        vals=[]
        for policy in ['P0_stratified_random','P3_tiered_hybrid']:
            a=arrays[(budget,policy)];m=a.scenario_impactful.to_numpy(bool)
            reviewed=a.reviewed_error_count.to_numpy(float); review=a.review_count.to_numpy(float)
            impact=a.reviewed_impactful_error_count.to_numpy(float);true=a.true_error_count.to_numpy(float)
            restored=a.inferential_state_restored.to_numpy(bool)
            def ratio(u,v):return float(u/v) if v>0 else np.nan
            vals.append([ratio(np.sum(w*reviewed),np.sum(w*review)),
                ratio(np.sum(w[m]*impact[m]),np.sum(w[m]*true[m])),
                ratio(np.sum(w[m]*restored[m]),np.sum(w[m]))])
        a,b=vals
        return [b[0]/a[0] if a[0]>0 else np.nan,b[1]-a[1],b[2]-a[2]]
    point={b:metric(b,np.ones(n,dtype=int)) for b in [.05,.1,.2]}
    samples={b:[] for b in point};rng=np.random.default_rng(seed)
    for _ in range(repetitions):
        weights=np.zeros(n,dtype=int)
        for indices in strata:
            weights+=np.bincount(rng.choice(indices,size=len(indices),replace=True),minlength=n)
        for b in point:samples[b].append(metric(b,weights))
    rows=[]
    for b in point:
        a=np.asarray(samples[b])
        for i,name in enumerate(METRICS):
            finite=a[:,i][np.isfinite(a[:,i])]
            rows.append({'review_budget_fraction':b,'metric':name,'point_estimate':point[b][i],
                'percentile_95_ci_lower':np.quantile(finite,.025) if len(finite) else np.nan,
                'percentile_95_ci_upper':np.quantile(finite,.975) if len(finite) else np.nan,
                'estimable_bootstrap_repetitions':len(finite),'failed_bootstrap_repetitions':repetitions-len(finite)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=65000001)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Output must not overwrite input')
    if args.input.suffix == '.parquet':
        frame = pd.read_parquet(args.input)
    elif args.input.suffix == '.csv':
        frame = pd.read_csv(args.input, dtype={'scenario_id': str, 'stratum_id': str})
    else:
        parser.error('Input must be CSV or Parquet')
    result = recompute(frame, args.repetitions, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Computed {len(result)} metric/budget rows; inspect estimable and failed counts.')


if __name__ == '__main__':
    main()
