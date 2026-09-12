"""Small synthetic audit/verification closed loop using the publication workers."""
from pathlib import Path
import sys
import json
import copy
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'python'), str(ROOT / 'audit/stage3')]
import audit_v3 as v3


def attach_loco_reference(reference, center_rows):
    """Supply the separate LOCO route without changing family-wise calibration."""
    result = copy.deepcopy(reference)
    table = pd.DataFrame(center_rows)
    for cid in result:
        for metric in ['loco_abs_delta_loghr', 'loco_abs_delta_rmst']:
            values = pd.to_numeric(table.loc[table.center_id.eq(cid), metric], errors='raise').dropna()
            if values.empty or not np.isfinite(values).all():
                raise AssertionError('Missing finite synthetic LOCO calibration')
            result[cid][metric] = {'n': len(values), 'q995': float(values.quantile(.995))}
    return result


def run_audit(frames, *, output_dir=None, verify_cases=False, extended=False, selection_control=False):
    v2 = v3._load_v2(ROOT / 'audit/stage2')
    v1 = v2._load_v1(ROOT / 'audit/stage1')
    c1 = v1._read_yaml(ROOT / 'audit/stage1/audit_config.yaml')
    config = v3._read_yaml(ROOT / 'audit/stage3/audit_v3_config.yaml')
    n = sum(map(len, frames.values()))
    config['cohort_size'] = n
    config['r3']['development_scale_quantile'] = .95
    config['review_budgets'] = {f'{q:.2f}': int(np.ceil(n * q)) for q in [.05, .1, .2]}
    config['selected_hybrid_policy'] = 'H20'  # Demonstrate the prespecified policy; no optimality claim.
    config['seeds']['mini_namespace'] = 'public-synthetic-validation-2026'
    config['r3']['component_scales'] = {c: 1.0 for c in v2.COMPONENTS}
    pooled = pd.concat(frames.values(), ignore_index=True)
    levels = {c: list(map(str, pooled[c].unique())) for c in pooled if c not in ['age', 'bmi', 'egfr', 'bi_efs_time', 'patient_id', 'iptw']}
    v1._initialize_runtime(str(ROOT), frames, levels, c1)
    clean = v1._evaluate_chain(frames, include_loco=True)
    if not clean['full']['analysis_estimable']: raise AssertionError(clean['full']['failure_reason'])
    print('40 fixed synthetic calibration bootstrap attempts', flush=True)
    attempts = [v1._bootstrap_worker(i + 1, 81000001 + i) for i in range(40)]
    successful = [r for r in attempts if r.get('success')]
    if len(successful) < 30: raise AssertionError('Too few synthetic calibration successes')
    if any(r.get('failure_category') == 'technical_exception' for r in attempts): raise AssertionError('Synthetic calibration technical failure')
    threshold, false_alert, _, reference = v1._cross_calibrate([c for r in successful for c in r['center_rows']], folds=5)
    reference = attach_loco_reference(reference, [c for r in successful for c in r['center_rows']])
    boot = pd.DataFrame([r['global'] for r in successful])
    impact = {'abs_delta_loghr_q975': float(abs(boot.logHR - clean['full']['primary']['logHR']).quantile(.975)),
              'abs_delta_rmst_q975': float(abs(boot.RMST - clean['full']['weighted_RMST_difference']).quantile(.975)),
              'hr_95_interval': boot.HR.quantile([.025, .975]).tolist(),
              'rmst_95_interval': boot.RMST.quantile([.025, .975]).tolist()}
    def initialize():
        v3._initialize_runtime(str(ROOT), str(ROOT / 'audit/stage1'), str(ROOT / 'audit/stage2'),
                               frames, levels, c1, config, reference, threshold, impact, clean)
    initialize()
    # Development and validation use disjoint deterministic namespaces.
    development = dict(config)
    development['seeds'] = {**config['seeds'], 'mini_namespace': 'public-synthetic-development-2026'}
    development_specs = v3._mini_specs(development)
    normalization = [v2._development_worker(s) for s in development_specs]
    if not all(r['success'] for r in normalization): raise AssertionError(normalization)
    config['r3']['component_scales'] = {c: max(float(np.median([r['component_p95'][c] for r in normalization])), 1e-10) for c in v2.COMPONENTS}
    initialize()
    specs = v3._mini_specs(config)
    if set(s.seed for s in specs) & set(s.seed for s in development_specs): raise AssertionError('Seed overlap')
    print('E1-E5, P0-P3 review, correction and reanalysis', flush=True)
    results = [v3._controlled_worker(s) for s in specs]
    if not all(r['success'] for r in results): raise AssertionError(results)
    rows = pd.DataFrame([row for r in results for row in r['rows']])
    if rows.component_calculation_failure.any(): raise AssertionError('Priority component fallback encountered')
    if not rows.analysis_estimable.all(): raise AssertionError('Nonestimable synthetic scenario')
    restored = pd.DataFrame(v2._full_restoration_smoke(specs))
    out = Path(output_dir) if output_dir is not None else ROOT / 'results/demo'
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / 'synthetic_policy_results.csv', index=False)
    restored.to_csv(out / 'synthetic_restoration_checks.csv', index=False)
    summary = {'data': 'Synthetic only', 'scope': 'Small functional closed-loop demo, not the clinical validation experiment',
               'calibration_attempts': 40, 'calibration_successes': len(successful),
               'calibration_threshold': threshold, 'cross_fitted_false_alert_rate': false_alert,
               'normalization_development_scenarios': len(development_specs),
               'validation_scenarios': len(specs), 'policy_budget_rows': len(rows),
               'policies': sorted(rows.strategy.unique().tolist()),
               'reviewed_errors_total_across_policy_budget_runs': int(rows.reviewed_error_count.sum()),
               'full_restoration_checks': len(restored), 'all_checks_pass': True}
    expected = json.loads((ROOT / 'expected_outputs/synthetic_summary.json').read_text())['audit_expected_counts']
    if any(summary[k] != v for k, v in expected.items()):
        raise AssertionError('Synthetic audit counts differ from the fixed reference')
    if verify_cases:
        from reviewer_validation import validate_cases
        validate_cases(frames, specs, rows, out)
    if extended:
        from extended_synthetic import run_extended
        run_extended(out)
    if selection_control:
        from selection_control import run_control
        run_control(out)
    (out / 'audit_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary
