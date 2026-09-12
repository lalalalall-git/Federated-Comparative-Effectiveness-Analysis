"""Small synthetic selection, heterogeneity, targeted stress and bootstrap study."""
from pathlib import Path
import copy
import json
import sys
import numpy as np
import pandas as pd
from demo import generate_frames
from synthetic_audit import run_audit, v3
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'audit/targeted'))
import targeted_stress as targeted


def checked_rows(specs, worker):
    results = []
    for i, spec in enumerate(specs, 1):
        result = worker(spec)
        if not result['success']: raise AssertionError(result)
        results.extend(result['rows'])
        if i % 5 == 0: print(f'[methods] {spec.dataset_type}: {i}/{len(specs)}', flush=True)
    rows = pd.DataFrame(results)
    if rows.component_calculation_failure.fillna('').ne('').any():
        raise AssertionError('Priority calculation fallback')
    if not rows.analysis_estimable.all(): raise AssertionError('Nonestimable functional scenario')
    return rows


def experiment_specs(config, kind):
    # Three paired resampling units in each stratum, unlike the tiny demo.
    return [v3.ScenarioSpec(dataset_type=kind,
        scenario_id=f'{kind}-{domain}-C1-r{int(rate*100)}-{rep}', error_domain=domain,
        affected_center='C1', error_rate=rate, mechanism=config['mechanisms'][domain][0],
        replicate=rep, seed=v3._stable_seed('synthetic-methods-v1', kind, domain, rate, rep))
        for domain in config['error_domains'] for rate in (.05,.1,.2) for rep in range(1, 4)]


def run_extended(out):
    out = Path(out)
    config = v3._RUNTIME['config']
    development_specs = experiment_specs(config, 'development')
    validation_specs = experiment_specs(config, 'validation')
    hetero_dev = v3._heterogeneity_specs(config, dataset_type='heterogeneity_development',
        namespace='synthetic-methods-hetero-dev-v1', replicates=2)
    hetero_val = v3._heterogeneity_specs(config, dataset_type='heterogeneity',
        namespace='synthetic-methods-hetero-val-v1', replicates=2)
    groups = [development_specs, validation_specs, hetero_dev, hetero_val]
    seeds = [s.seed for group in groups for s in group]
    if len(seeds) != len(set(seeds)): raise AssertionError('Overlapping experiment seeds')
    print('[methods] candidate policies and error-free development controls', flush=True)
    dev = checked_rows(development_specs, v3._controlled_worker)
    hd = checked_rows(hetero_dev, v3._heterogeneity_worker)
    informative = bool(dev.scenario_impactful.any())
    if informative:
        selection, selected, reason = v3._development_policy_summary(dev, hd, config)
        empirical_selection = selected
        forced = hd.copy(); forced['unnecessary_hold'] = True; forced['false_data_error_classification'] = True
        _, _, fallback_reason = v3._development_policy_summary(dev, forced, config)
        if 'No candidate satisfied' not in fallback_reason: raise AssertionError('Fallback not reported')
        fallback_check = True
    else:
        # No optimization is possible. Retain the declared H20 reference solely
        # so downstream functions remain demonstrable; never label it selected.
        selected = 'H20'
        empirical_selection = None
        reason = 'Not estimable: no impactful development scenarios. H20 is a fixed reference, not a synthetic selection result.'
        fallback_check = None
        selection = pd.DataFrame([{'candidate_policy': p, 'selected': False,
            'status': 'not_estimable_no_impactful_scenarios'} for p in config['hybrid_candidates']])
    selection.to_csv(out / 'policy_selection.csv', index=False)
    config['selected_hybrid_policy'] = selected
    print('[methods] held-out validation with explicitly reported policy provenance', flush=True)
    val = checked_rows(validation_specs, v3._controlled_worker)
    hv = checked_rows(hetero_val, v3._heterogeneity_worker)
    for rows in [hd, hv]:
        if rows.true_error_count.ne(0).any() or rows.reviewed_error_count.ne(0).any():
            raise AssertionError('Error-free controls acquired source errors')
    if not np.array_equal(val.reviewed_error_count, val.reviewed_error_by_sentinel + val.reviewed_error_by_targeted):
        raise AssertionError('Sentinel/targeted error accounting')
    for name, rows in [('development',dev),('validation',val),('heterogeneity_development',hd),('heterogeneity_validation',hv)]:
        rows.to_csv(out / f'{name}.csv', index=False)
    for name, table in [('policy_performance',v3._performance_table(val)),
                        ('error_domain_performance',v3._domain_performance(val)),
                        ('trigger_sentinel',v3._trigger_and_sentinel(val)),
                        ('heterogeneity_summary',v3._heterogeneity_summary(hv))]:
        table.to_csv(out / f'{name}.csv', index=False)
    print('[methods] 200 paired, stratified scenario-cluster bootstrap repetitions', flush=True)
    bootstrap = targeted._cluster_bootstrap(val, repetitions=200, seed=86000001)
    bootstrap.to_csv(out / 'cluster_bootstrap.csv', index=False)
    if len(bootstrap) != 24: raise AssertionError('Incomplete bootstrap output')
    if not (bootstrap.estimable_bootstrap_repetitions + bootstrap.failed_bootstrap_repetitions).eq(200).all():
        raise AssertionError('Lost bootstrap attempts')
    # Full eligible ranking in one prespecified center; three domains and k=1,2,3.
    targeted._V3 = v3
    targeted._CONFIG = targeted._read_yaml(ROOT / 'audit/targeted/targeted_stress_config.yaml')
    targeted._CONFIG['selected_hybrid_policy'] = selected
    targeted._CONFIG['selected_hybrid_sentinel_fraction'] = config['hybrid_candidates'][selected]
    frames = v3._RUNTIME['clean_frames']
    impact = v3._RUNTIME['impact_thresholds']
    influence = []
    for domain in targeted.TARGETED_DOMAINS:
        positions = targeted._eligible_positions(frames, 'C1', domain)
        print(f'[methods] full synthetic C1 ranking: {domain}, {len(positions)} eligible', flush=True)
        influence.extend(targeted._influence_worker(targeted.InfluenceSpec('C1',domain,int(p))) for p in positions)
    rankings = targeted._rank_influences(influence, impact_thresholds=impact, namespace='synthetic-rank-v1')
    analyses = []
    for domain in targeted.TARGETED_DOMAINS:
        eligible = targeted._eligible_positions(frames, 'C1', domain)
        for k in (1,2,3):
            sid = f'SYNTH-{domain}-k{k}'
            analyses.append(targeted.AnalysisSpec(sid,'targeted','influence_guided','C1',domain,tuple(rankings[('C1',domain)][:k]),None))
            for rep in range(10):
                seed = targeted._stable_seed('synthetic-random-v1',domain,k,rep)
                positions = tuple(map(int,np.random.default_rng(seed).choice(eligible,k,replace=False)))
                analyses.append(targeted.AnalysisSpec(f'{sid}-r{rep}','random_reference','random','C1',domain,positions,seed))
    raw = pd.DataFrame([targeted._analysis_worker(s) for s in analyses])
    if not raw.analysis_estimable.all(): raise AssertionError('Nonestimable targeted/random scenario')
    raw.to_csv(out / 'targeted_random_runs.csv',index=False)
    comparison = targeted._summarize_targeted_random(raw,frames,impact)
    verification, restoration = targeted._evaluate_verification(comparison,rankings,tolerance=1e-5)
    if verification.component_calculation_failure.fillna('').ne('').any(): raise AssertionError('Targeted priority fallback')
    if not verification.analysis_estimable.all(): raise AssertionError('Targeted reanalysis failed')
    comparison.to_csv(out / 'targeted_comparison.csv',index=False)
    verification.to_csv(out / 'targeted_verification.csv',index=False)
    restoration.to_csv(out / 'targeted_restoration.csv',index=False)
    summary = {'scope':'Synthetic method exercise, not clinical performance reproduction',
        'development_scenarios':len(development_specs),'validation_scenarios':len(validation_specs),
        'heterogeneity_development_scenarios':len(hetero_dev),'heterogeneity_validation_scenarios':len(hetero_val),
        'selected_policy':empirical_selection,'applied_policy':selected,'selection_reason':reason,'forced_fallback_check':fallback_check,
        'validation_policy_budget_rows':len(val),'bootstrap_repetitions':200,
        'nonestimable_bootstrap_metric_repetitions':int(bootstrap.failed_bootstrap_repetitions.sum()),
        'targeted_scenarios':len(comparison),'matched_random_scenarios':90,
        'single_record_fits':len(influence),'targeted_review_rows':len(verification),
        'complete_restorations':len(restoration),'execution_checks_pass':True,
        'policy_selection_verified':empirical_selection is not None,
        'status':'COMPLETED' if empirical_selection is not None else 'INCOMPLETE_POLICY_SELECTION',
        'complete_manuscript_coverage':False}
    (out / 'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['# Extended synthetic methods', '', 'Execution checks passed. Full manuscript coverage is not established; see the selection status below.', '',
        f'Applied policy: {selected}. {reason}', '',
        '45 development and 45 held-out error scenarios; 6 development and 6 held-out error-free controls. Error scenarios use C1, 5%, 10% and 20% injection rates and the first prespecified mechanism per domain; this is not the full factorial clinical experiment.', '',
        'Outputs: policy_selection.csv; policy_performance.csv; error_domain_performance.csv; trigger_sentinel.csv; heterogeneity_summary.csv; cluster_bootstrap.csv.', '',
        'Bootstrap uses 200 repetitions, paired scenario clusters and three independent replicates per error-domain/rate stratum. Nonestimable repetitions are counted, not replaced. Precision is not comparable to the manuscript study.', '',
        'Targeted stress ranks all eligible records in synthetic C1 for T1–T3, evaluates k=1,2,3 and 10 matched random draws per case: targeted_comparison.csv, targeted_verification.csv, targeted_restoration.csv.', '',
        'Unfavorable performance and heterogeneity classifications remain in outputs. If no impactful development scenarios exist, selection is reported as not estimable and H20 is retained only as a fixed reference. Tests separately exercise selection/fallback rules with artificial inputs. No clinical inputs, clinical rankings or clinical calibration distributions are used.', '',
        'Independent pooled/comparator and six-process synthetic coverage and original publication artwork are not supplied by this command. Use verify for the encrypted analysis checks.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2),flush=True)


def main():
    out=ROOT/'results/synthetic_methods';out.mkdir(parents=True,exist_ok=True)
    for name in ['summary.json','REPORT.md']:(out/name).unlink(missing_ok=True)
    run_audit(generate_frames(),output_dir=out,extended=True)

if __name__=='__main__': main()
