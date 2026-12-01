"""Reviewer-facing synthetic verification. No clinical data or replay inputs."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from demo import generate_frames, run
from synthetic_audit import run_audit, v3

ROOT = Path(__file__).resolve().parents[1]


def require_close(actual, expected, tolerance=1e-8):
    if not np.isfinite([actual, expected]).all() or abs(actual - expected) > tolerance:
        raise AssertionError(f'Numerical mismatch: {actual} versus {expected}; tolerance={tolerance}')


def validate_cases(frames, specs, policy_rows, out):
    """Recreate actual P3 selections, then refit the corrected input three ways."""
    v2, v1 = v3._V2, v3._V2._V1
    cases = []
    clean = v3._RUNTIME['clean_chain']['full']
    for domain in v3._RUNTIME['config']['error_domains']:
        spec = next(s for s in specs if s.error_domain == domain)
        corrupted, _, changes = v2._inject_error(frames, spec)
        before, audit, _ = v3._evaluate(corrupted, include_loco=True)
        components, failure = v3._safe_components(corrupted)
        if failure: raise AssertionError(failure)
        reviewed, _, _, _ = v3._review_selection(
            'P3_tiered_hybrid', corrupted, components, audit,
            scenario_id=spec.scenario_id, budget=.1, hybrid_fraction=.2)
        corrected, positions = v3._restore(corrupted, changes=changes,
            affected_center=spec.affected_center, reviewed=reviewed)
        # Empty review must not repair data; full review must restore every cell.
        untouched, none = v3._restore(corrupted, changes=changes,
            affected_center=spec.affected_center, reviewed=[])
        restored, all_positions = v3._restore(corrupted, changes=changes,
            affected_center=spec.affected_center,
            reviewed=[(spec.affected_center, int(i)) for i in changes])
        if none or len(all_positions) != len(changes): raise AssertionError('Restoration counts')
        for cid in frames:
            pd.testing.assert_frame_equal(untouched[cid], corrupted[cid])
            pd.testing.assert_frame_equal(restored[cid], frames[cid], check_dtype=False)
        matched = policy_rows[(policy_rows.scenario_id == spec.scenario_id) &
                              (policy_rows.strategy == 'P3_tiered_hybrid') &
                              np.isclose(policy_rows.review_budget_fraction, .1)]
        if len(matched) != 1: raise AssertionError('Missing unique policy result')
        row = matched.iloc[0]
        if len(positions) != row.reviewed_error_count or len(reviewed) != row.review_count:
            raise AssertionError('Review selection differs from audit worker')
        model_frames, _ = v1._prepare_model_frames(corrected)
        print(f'[verify] corrected {domain}: three separately executed analysis paths', flush=True)
        result = run(model_frames, seed=991, output_dir=out / 'corrected' / spec.scenario_id,
                     check_reference=False, verbose=False)
        require_close(result['plain_federated']['HR'], row.hr)
        require_close(result['rmst_24']['plain_federated'], row.rmst_difference_24m)
        cases.append({'scenario': spec.scenario_id, 'error_domain': domain,
                      'clean_HR': clean['primary']['HR'], 'corrupted_HR': before['hr'],
                      'centralized_corrected_HR': result['centralized']['HR'],
                      'plain_corrected_HR': result['plain_federated']['HR'],
                      'lom_corrected_HR': result['lom_federated']['HR'],
                      'clean_RMST': clean['weighted_RMST_difference'],
                      'corrupted_RMST': before['rmst_difference_24m'],
                      'corrected_RMST': result['rmst_24']['plain_federated'],
                      'injected_errors': len(changes), 'reviewed_records': len(reviewed),
                      'corrected_errors': len(positions), 'remaining_errors': len(changes)-len(positions),
                      'decision_before': row.decision_before, 'decision_after': row.decision_after,
                      'zero_review_unchanged': True, 'full_review_restores_input': True,
                      'all_checks_pass': result['all_checks_pass']})
    pd.DataFrame(cases).to_csv(out / 'correction_comparison.csv', index=False)
    # Add clean/corrupted baselines to all 120 policy/budget outputs.
    baselines = []
    for spec in specs:
        corrupted, _, _ = v2._inject_error(frames, spec)
        before, _, _ = v3._evaluate(corrupted, include_loco=False)
        baselines.append({'scenario_id': spec.scenario_id,
                          'clean_hr': clean['primary']['HR'], 'corrupted_hr': before['hr'],
                          'clean_rmst': clean['weighted_RMST_difference'],
                          'corrupted_rmst': before['rmst_difference_24m']})
    policy_rows.merge(pd.DataFrame(baselines), on='scenario_id', validate='many_to_one').to_csv(
        out / 'policy_before_after.csv', index=False)


def main(output=None):
    out = Path(output) if output else ROOT / 'results/verification'
    out.mkdir(parents=True, exist_ok=True)
    # Remove the previous success marker before attempting any new calculations.
    (out / 'summary.json').unlink(missing_ok=True)
    (out / 'REPORT.md').unlink(missing_ok=True)
    seed_runs = []
    for seed in (991, 992, 993):
        result = run(seed=seed, output_dir=out / f'seed_{seed}',
                     check_reference=(seed == 991), verbose=False)
        seed_runs.append({'seed': seed, 'HR': result['centralized']['HR'],
                          'checks': len(result['checks']), 'pass': result['all_checks_pass']})
    if len({round(r['HR'], 8) for r in seed_runs}) != 3:
        raise AssertionError('Different generated cohorts unexpectedly give identical HRs')
    run_audit(generate_frames(), output_dir=out, verify_cases=True)
    cases = pd.read_csv(out / 'correction_comparison.csv')
    summary = {'scope': 'Synthetic functional verification; not clinical result reproduction',
               'seed_runs': seed_runs, 'corrected_three_method_scenarios': len(cases),
               'audit_seed': 991, 'audit_policy_budget_rows': 120,
               'all_checks_pass': bool(cases.all_checks_pass.all() and len(cases) == 5)}
    if not summary['all_checks_pass']: raise AssertionError(summary)
    report = ['# Synthetic functional verification', '',
              'PASS. Generated from synthetic inputs in this run; clinical replay is not used.', '',
              '## Three analysis methods', '',
              '| Seed | Centralized HR | Numerical checks passed |', '|---|---:|---:|']
    report += [f"| {r['seed']} | {r['HR']:.9f} | {r['checks']} |" for r in seed_runs]
    report += ['', 'Checks compare PS, weights, Cox inference, balance and RMST with plain federation and actual LOM aggregation.', '',
               '## P3 correction at a 10% review budget', '',
               '| Scenario | Injected / corrected | Clean HR | Corrupted HR | Corrected plain HR | Corrected LOM HR |',
               '|---|---:|---:|---:|---:|---:|']
    report += [f'| {r.scenario} | {r.injected_errors} / {r.corrected_errors} | {r.clean_HR:.6f} | {r.corrupted_HR:.6f} | {r.plain_corrected_HR:.6f} | {r.lom_corrected_HR:.6f} |' for r in cases.itertuples()]
    report += ['', 'See correction_comparison.csv for centralized results and RMST; policy_before_after.csv shows all 120 P0–P3/budget runs with clean and corrupted baselines.', '',
               'Empty review leaves input unchanged; full review restores input and the five-domain restoration checks refit the clean result. Partial review need not improve every estimate, and P3 is not required to outperform every other strategy.', '',
               '## Scope and limits', '',
               '- Local logical clients, not a hospital network or deployment/security certification.',
               '- Audit calibration and P0–P3 experiments use seed 991; seeds 992/993 test the three analysis implementations only.',
               '- Five corrected P3 scenarios receive three-method verification; other policy rows use plain-federated reanalysis.',
               '- H20 is fixed for this small functional exercise; full policy selection, heterogeneity controls, targeted stress and bootstrap performance studies are not rerun here.',
               '- Synthetic source review uses known generated truth. Clinical results and Table 4 require authorized data.',
               '- Numerical agreement does not by itself prove statistical validity or validate clinical source records.', '']
    (out / 'REPORT.md').write_text('\n'.join(report))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'[verify] See {out / "REPORT.md"}', flush=True)


if __name__ == '__main__':
    main()
