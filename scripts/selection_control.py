"""Directional synthetic error control: executes selection without claiming random-error performance."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from demo import generate_frames
from synthetic_audit import run_audit,v3
from extended_synthetic import targeted,checked_rows
ROOT=Path(__file__).resolve().parents[1]


def run_control(out):
    out=Path(out);config=v3._RUNTIME['config'];frames=v3._RUNTIME['clean_frames']
    targeted._V3=v3
    targeted._CONFIG=targeted._read_yaml(ROOT/'audit/targeted/targeted_stress_config.yaml')
    domain='T3_treatment_misclassification';center='C1'
    influence=[targeted._influence_worker(targeted.InfluenceSpec(center,domain,int(i)))
               for i in targeted._eligible_positions(frames,center,domain)]
    ranking=targeted._rank_influences(influence,impact_thresholds=v3._RUNTIME['impact_thresholds'],namespace='selection-control-rank-v1')[(center,domain)]
    # An explicit positive control: concentrate treatment-label errors among
    # records whose individual alteration shifts the synthetic logHR upward.
    positive={r['position'] for r in influence if r['delta_loghr']>0}
    pool=[i for i in ranking if i in positive][:30]
    if len(pool)<20:raise AssertionError('Directional control has fewer than 20 eligible records')
    specifications=[]
    for kind in ['development','validation']:
        for rate in [.05,.1,.2]:
            for rep in range(1,4):
                seed=v3._stable_seed('directional-synthetic-control-v1',kind,rate,rep)
                spec=v3.ScenarioSpec(dataset_type=kind,scenario_id=f'CONTROL-{kind}-r{int(rate*100)}-{rep}',
                    error_domain='E5_treatment_misclassification',affected_center=center,error_rate=rate,
                    mechanism='Directional high-influence synthetic positive control',replicate=rep,seed=seed)
                specifications.append(spec)
    if len({s.seed for s in specifications})!=len(specifications):raise AssertionError('Overlapping seeds')
    def worker(spec):
        k=int(np.ceil(len(frames[center])*spec.error_rate))
        positions=tuple(map(int,np.random.default_rng(spec.seed).choice(pool,k,replace=False)))
        corrupted,changes=targeted._apply_positions(positions,center=center,domain=domain)
        before,audit,chain=v3._evaluate(corrupted,include_loco=True)
        components,failure=v3._safe_components(corrupted)
        if failure:raise AssertionError(failure)
        impactful,reasons=v3._impactful(chain['full'])
        if spec.dataset_type=='development':
            policies=[(f'P3_{p}_candidate','P3_tiered_hybrid',p,f) for p,f in config['hybrid_candidates'].items()]
        else:
            p=config['selected_hybrid_policy'];f=config['hybrid_candidates'][p]
            policies=[(p0,p0,p,f) for p0 in v3.STRATEGIES]
        rows=[];cache={};counter={}
        for display,strategy,policy,fraction in policies:
            for budget in [.05,.1,.2]:
                row=v3._strategy_row(spec=spec,strategy=strategy,hybrid_policy=policy,
                    hybrid_fraction=fraction,budget=budget,corrupted=corrupted,
                    corrupted_fields=before,audit_before=audit,changes=changes,components=components,
                    impactful=impactful,impact_reasons=reasons,component_failure=failure,
                    evaluation_cache=cache,counterfactual_cache=counter)
                row['strategy']=display;rows.append(row)
        return {'success':True,'rows':rows}
    print('[selection control] development candidates from actual injected synthetic data',flush=True)
    dev=checked_rows([s for s in specifications if s.dataset_type=='development'],worker)
    hd_specs=v3._heterogeneity_specs(config,dataset_type='heterogeneity_development',namespace='selection-control-hetero-dev-v1',replicates=2)
    hd=checked_rows(hd_specs,v3._heterogeneity_worker)
    dev.to_csv(out/'development.csv',index=False);hd.to_csv(out/'heterogeneity_development.csv',index=False)
    important=int(dev.loc[dev.scenario_impactful].scenario_id.nunique())
    if not important:raise AssertionError('Directional control produced no impactful development scenarios; do not claim selection verified')
    selection,selected,reason=v3._development_policy_summary(dev,hd,config)
    config['selected_hybrid_policy']=selected
    selection.to_csv(out/'policy_selection.csv',index=False)
    val=checked_rows([s for s in specifications if s.dataset_type=='validation'],worker)
    hv=checked_rows(v3._heterogeneity_specs(config,dataset_type='heterogeneity',namespace='selection-control-hetero-val-v1',replicates=2),v3._heterogeneity_worker)
    if config['selected_hybrid_policy']!=selected:raise AssertionError('Policy changed during validation')
    for name,table in [('validation',val),('heterogeneity_validation',hv),('policy_performance',v3._performance_table(val)),('heterogeneity_summary',v3._heterogeneity_summary(hv))]:
        table.to_csv(out/f'{name}.csv',index=False)
    bootstrap=targeted._cluster_bootstrap(val,repetitions=200,seed=86000002)
    bootstrap.to_csv(out/'cluster_bootstrap.csv',index=False)
    report={'scope':'Directional synthetic positive control, not random-error policy performance or clinical reproduction',
        'generator_seed':991,'control_namespace':'directional-synthetic-control-v1',
        'eligible_directional_pool':len(pool),'injection_rates':[.05,.1,.2],
        'development_scenarios':9,'impactful_development_scenarios':important,
        'validation_scenarios':9,'impactful_validation_scenarios':int(val.loc[val.scenario_impactful].scenario_id.nunique()),
        'selected_policy':selected,'selection_reason':reason,'validation_rows':len(val),
        'bootstrap_repetitions':200,'nonestimable_bootstrap_metric_repetitions':int(bootstrap.failed_bootstrap_repetitions.sum()),
        'selection_process_verified':True,'clinical_policy_performance_reproduced':False}
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    (out/'REPORT.md').write_text('# Synthetic selection positive control\n\n'+
        f'Selection executed from injected synthetic records: {selected}. {reason}\n\n'+
        f'{important}/9 development scenarios met the unchanged impact definition. See policy_selection.csv, validation.csv and cluster_bootstrap.csv.\n\n'+
        'This additional directional mechanism samples 5%, 10% or 20% of C1 records from the top 30 positive-logHR-change records under the existing single-record influence ranking. It intentionally creates influential errors to exercise selection. It does not replace the random injection mechanism in verify-methods or the manuscript. No seeds, scenarios or unfavorable strategy outcomes are discarded. The ranking pool is fixed from the clean synthetic cohort; development and validation have distinct seeds.\n\n'+
        'The original random-error toy cohort still has no estimable policy-selection criterion. This positive control validates execution of selection and policy freezing, not generalization, H20 superiority or clinical performance. Clinical configurations and thresholds were not modified; calibration here is synthetic.\n')
    print(json.dumps(report,indent=2),flush=True)


def main():
    out=ROOT/'results/selection_control';out.mkdir(parents=True,exist_ok=True)
    for p in ['summary.json','REPORT.md']:(out/p).unlink(missing_ok=True)
    run_audit(generate_frames(),output_dir=out,selection_control=True)

if __name__=='__main__':main()
