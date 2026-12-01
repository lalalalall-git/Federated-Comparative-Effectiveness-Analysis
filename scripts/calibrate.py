"""Recompute the 500-seed v3.1 MAD-first audit reference from authorized data.

Does not run dormant Stage 1 E6 scenarios. LOCO is a separate reference and is
excluded from the family-wise score, as specified in the submitted manuscript.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import sys
import time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from portability import write_workbook


def load_stage1():
    sys.path.insert(0, str(ROOT/'audit/stage1'))
    import audit_pilot
    return audit_pilot


# Register the dynamic module also when multiprocessing spawn imports this file.
v1 = load_stage1()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output',default='results/audit/stage1')
    parser.add_argument('--workbook', type=Path)
    args=parser.parse_args();start=time.perf_counter()
    output=ROOT/args.output;output.mkdir(parents=True,exist_ok=True)
    config=v1._read_yaml(ROOT/'audit/stage1/audit_config.yaml');config['workers']=args.workers
    if args.workbook is not None:
        config['input_candidates'] = [str(args.workbook.resolve(strict=True))]
    _,raw,frames,levels=v1._load_input(config)
    v1._initialize_runtime(str(ROOT),frames,levels,config)
    clean=v1._evaluate_chain(frames,include_loco=True)
    v1._validate_clean(raw,frames,clean,config)
    tasks=[(i+1,41000001+i) for i in range(500)]
    results=v1._run_bootstrap_batch(tasks,project_root=ROOT,clean_frames=frames,clean_levels=levels,config=config,existing={})
    rows=[results[i] for i in sorted(results)]
    (output/'calibration_attempts.json').write_text(json.dumps(v1._json_safe(rows),indent=2))
    successful=[r for r in rows if r.get('success')]
    if any(r.get('failure_category')=='technical_exception' for r in rows):raise RuntimeError('Calibration has technical failures; see attempt log')
    centers=pd.DataFrame([c for r in successful for c in r['center_rows']])
    centers.to_parquet(output/'bootstrap_center_features.parquet',index=False)
    # _build_reference iterates domain metrics only, so original scoring receives
    # no LOCO keys and its weak-LOCO modifier is exactly zero.
    threshold,false_alert,maxima,reference=v1._cross_calibrate(centers.to_dict('records'),folds=5)
    with_loco=json.loads(json.dumps(v1._json_safe(reference)))
    for cid in v1.CENTERS:
        for metric in ['loco_abs_delta_loghr','loco_abs_delta_rmst']:
            values=centers.loc[centers.center_id.eq(cid),metric].dropna()
            median,scale,method=v1._robust_location_scale(values.tolist())
            item={'n':len(values),'median':median,'scale':scale,'scale_method':method}
            for key,q in [('q005',.005),('q025',.025),('q25',.25),('q75',.75),('q975',.975),('q995',.995)]:item[key]=float(values.quantile(q))
            with_loco[cid][metric]=item
    payload={'analysis_version':'publication-familywise-score-v3.1-portable','bootstrap_first_seed':41000001,'bootstrap_last_seed':41000500,'cross_calibrated_false_alert_rate':false_alert,'familywise_threshold':threshold,'folds':5,'n_successful':len(successful),'reference':reference,'reference_with_loco_for_ablation_only':with_loco,'score_definition':'max center-domain R; LOCO excluded from family-wise score'}
    (output/'publication_consistent_reference.json').write_text(json.dumps(v1._json_safe(payload),indent=2))
    pd.DataFrame(maxima).to_csv(output/'heldout_maximum_scores.csv',index=False)
    envelope=[]
    for cid,metrics in with_loco.items():
        for metric,item in metrics.items():
            envelope.append({'scope':cid,'metric':metric,'n_estimable':item['n'],'median':item['median'],'IQR':item['q75']-item['q25'],**{q:item[q] for q in ['q005','q025','q975','q995']}})
    global_table=pd.DataFrame([r['global'] for r in successful])
    for metric in global_table:
        values=global_table[metric]
        envelope.append({'scope':'GLOBAL','metric':metric,'n_estimable':len(values),'median':values.median(),'IQR':values.quantile(.75)-values.quantile(.25),**{key:values.quantile(q) for key,q in [('q005',.005),('q025',.025),('q975',.975),('q995',.995)]}})
    envelope.append({'scope':'FAMILY-WISE','metric':'maximum_score','calibrated_95th_threshold':threshold})
    write_workbook(output/'audit_results.xlsx',{'tables':{'Clean_Bootstrap_Envelope':envelope},'metadata':{'Clean_Bootstrap_Envelope':{'content':'Recomputed v3.1 audit calibration','definition':'500 fixed within-center bootstrap attempts; complete primary+LOCO estimability'}}})
    # Upstream provenance file needed by legacy Stage 2 hash checks. Clearly
    # identify these rows as calibration, not historical controlled-error runs.
    centers.assign(dataset_type='clean_bootstrap_calibration').to_parquet(output/'audit_replicates.parquet',index=False)
    print(json.dumps({'successes':len(successful),'attempts':len(rows),'threshold':threshold,'elapsed_seconds':time.perf_counter()-start}),flush=True)

if __name__=='__main__':main()
