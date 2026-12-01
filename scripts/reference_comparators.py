"""Synthetic independent pooled reference and manuscript analytical comparators."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from demo import generate_frames, _centralized_symmetric, load_experiment_config, load_lom_parameters, ROOT
from centralized import independent_direct_reference as independent
from client.cox_statistics import PlainFederatedCoxClient
from client.iptw import estimate_local_iptw
from server.federated_server import fit_federated_cox
from evaluation.direct_method_comparators import _fit_centerwise_meta


def direct_cox(data, weights, experiment):
    return independent._fit_cox(data[experiment['cox']['covariates']].to_numpy(float),
        np.rint(data.bi_efs_time.to_numpy(float)*100).astype(np.int64),
        data.bi_efs_event.to_numpy(int),np.asarray(weights,float),max_iterations=100,tolerance=1e-9)


def run(output=None):
    out=Path(output) if output else ROOT/'results/reference_comparators';out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').unlink(missing_ok=True)
    experiment,_=load_experiment_config(ROOT/'config/experiment.yaml')
    _,cfg=load_lom_parameters(ROOT/'config/lom.yaml');ps=cfg['federated_propensity']
    frames=generate_frames();data=pd.concat(frames.values(),ignore_index=True)
    central,pooled=_centralized_symmetric(frames,experiment,ps)
    design=independent._build_ps_design(data);trt=data.trt_adc.to_numpy(int)
    theta,_=independent._fit_logistic(design,trt,max_iterations=ps['max_iterations'],tolerance=ps['optimization_tolerance'])
    propensity=expit(design@theta);prev=trt.mean()
    raw=np.where(trt==1,prev/propensity,(1-prev)/(1-propensity))
    lo,hi=np.quantile(raw,[.01,.99],method='linear');weights=np.clip(raw,lo,hi)
    fitted=direct_cox(data,weights,experiment)
    checks=[]
    def check(name,a,b):
        a=np.asarray(a,float);b=np.asarray(b,float);d=float(np.max(np.abs(a-b)))
        checks.append({'check':name,'max_abs_difference':d,'tolerance':1e-8,'pass':bool(np.isfinite(a).all() and np.isfinite(b).all() and d<=1e-8)})
    check('independent_PS',theta,central['propensity_parameters'])
    check('independent_weights',weights,pooled.iptw_symmetric)
    for metric in ['HR','robust_SE','CI_lower','CI_upper','P_value']:
        check(f'independent_{metric}',fitted[metric][0],central['cox'][metric])
    check('independent_logHR',fitted['beta'][0],central['cox']['logHR'])
    ticks=np.rint(data.bi_efs_time.to_numpy(float)*100).astype(np.int64)
    profile,rmst=independent._weighted_survival(trt,ticks,data.bi_efs_event.to_numpy(int),weights,np.unique(ticks[data.bi_efs_event.eq(1)]))
    for tau in ['12','18','24']:check(f'independent_RMST_{tau}',rmst[tau]['difference_ADC_minus_Chemo'],central['weighted_RMST'][tau]['difference_ADC_minus_Chemo'])
    def client(cid,frame):return PlainFederatedCoxClient(cid,frame,columns=experiment['columns'],covariates=experiment['cox']['covariates'],balance_config=experiment['balance'])
    weighted=data.copy();weighted['iptw']=weights
    meta=_fit_centerwise_meta([client(cid,g.copy()) for cid,g in weighted.groupby('center_id')])
    local_frames=[];diagnostics=[]
    for cid,g in frames.items():
        local,info=estimate_local_iptw(g,treatment_col='trt_adc',output_col='iptw')
        local_frames.append(local);diagnostics.append({'center_id':cid,**info})
    local_clients=[client(str(g.center_id.iloc[0]),g) for g in local_frames]
    local_fit,_,_=fit_federated_cox(local_clients,max_iter=100,tolerance=1e-9,robust=True,robust_tie_center_order=list(frames),robust_method='efron_tie_aware')
    local_data=pd.concat(local_frames,ignore_index=True);local_direct=direct_cox(local_data,local_data.iptw,experiment)
    for a,b in [('beta','beta'),('HR','HR'),('robust_SE','SE'),('CI_lower','CI_lower'),('CI_upper','CI_upper'),('P_value','P_value')]:
        check(f'local_PS_independent_{a}',local_direct[a],local_fit[b])
    passed=bool(all(c['pass'] for c in checks) and fitted['converged'] and local_fit['converged'] and meta['prespecified_all_center_meta_estimable'])
    summary={'scope':'Synthetic independent-reference and comparator execution; no clinical inputs',
        'global_PS_pooled_HR':central['cox']['HR'],'independent_pooled_HR':fitted['HR'][0],
        'local_PS_pooled_HR':local_fit['HR'][0],'centerwise_meta':meta,'local_PS_diagnostics':diagnostics,
        'checks':checks,'all_checks_pass':passed,
        'claim_boundary':'Comparator estimates need not equal the primary estimate or perform worse. No clinical comparator superiority claim is tested.'}
    pd.DataFrame(profile).to_csv(out/'synthetic_survival.csv',index=False)
    pd.DataFrame(independent._balance(data,trt,weights,experiment['balance'])).to_csv(out/'synthetic_balance.csv',index=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    print(json.dumps({'all_checks_pass':passed,'numerical_checks':len(checks),'global_HR':central['cox']['HR'],'local_PS_HR':float(local_fit['HR'][0])},indent=2))
    if not passed:raise AssertionError('See results/reference_comparators/summary.json')

if __name__=='__main__':run()
