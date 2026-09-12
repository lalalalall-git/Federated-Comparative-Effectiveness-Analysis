"""Repository-root CLI; safe to invoke from any working directory."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'1')
sys.path.insert(0,str(ROOT/'python'))


def command(*args):
    print('[run]',*args,flush=True)
    subprocess.run([sys.executable,*map(str,args)],check=True,cwd=ROOT)


def stage_files(stage):
    source=ROOT/'audit'/stage
    target=ROOT/'results/audit'/stage
    target.mkdir(parents=True,exist_ok=True)
    for p in source.iterdir():
        if p.suffix in {'.py','.yaml'}:
            destination=target/p.name
            if not destination.exists() or p.suffix=='.py': shutil.copy2(p,destination)
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['demo','verify','verify-methods','verify-selection','verify-reference','clinical','core','tests','stage1','stage2','stage3','targeted','bootstrap','rpc','synthetic','replay'])
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.task=='demo': command('scripts/demo.py')
    elif args.task=='verify-reference': command('scripts/reference_comparators.py')
    elif args.task=='verify-selection': command('scripts/selection_control.py')
    elif args.task=='verify-methods': command('scripts/extended_synthetic.py')
    elif args.task=='verify': command('scripts/reviewer_validation.py')
    elif args.task=='replay': command('scripts/replay_summary.py')
    elif args.task=='clinical':
        command('reference/reproduce_bi_efs_reference.py','--input','reference/分析的数据.xlsx','--sheet','主要分析队列','--output-dir','reference')
    elif args.task=='core':
        out=Path('results/jbi_v3');out.mkdir(parents=True,exist_ok=True)
        command('python/centralized/independent_direct_reference.py','--output',out/'independent_direct_reference.json')
        command('python/centralized/symmetric_reference.py','--output',out/'centralized_symmetric_reference.json')
        command('python/evaluation/end_to_end_ckks_iptw.py','--config','config/experiment.yaml','--ckks-config','config/ckks.yaml','--output',out/'end_to_end_ckks_iptw_validation.json')
        Path('results/ckks').mkdir(parents=True,exist_ok=True)
        shutil.copy2(out/'end_to_end_ckks_iptw_validation.json','results/ckks/end_to_end_ckks_iptw_validation.json')
        command('python/evaluation/direct_method_comparators.py','--output','results/method_comparators/direct_method_comparison.json')
    elif args.task=='stage1':
        stage_files('stage1')
        command('scripts/calibrate.py','--workers',args.workers)
        # Held-out validation uses the prespecified reference, never a newly tuned one.
        target=ROOT/'results/audit/stage1'
        shutil.copy2(target/'publication_consistent_reference.json',target/'recomputed_reference.json')
        shutil.copy2(ROOT/'config/frozen_audit_reference.json',target/'publication_consistent_reference.json')
    elif args.task in ['stage2','stage3','targeted']:
        names={'stage1':('audit_pilot.py','audit_config.yaml'),'stage2':('audit_v2.py','audit_v2_config.yaml'),'stage3':('audit_v3.py','audit_v3_config.yaml'),'targeted':('targeted_stress.py','targeted_stress_config.yaml')}
        target=stage_files(args.task)
        script,config=names[args.task]
        command(target/script,'--config',target/config,'--workers',args.workers)
    elif args.task=='tests': command('-m','pytest','-q')
    elif args.task=='bootstrap': command('python/evaluation/fixed_seed_bootstrap.py','--replicates','500','--base-seed','20260720','--output','results/jbi_v2/fixed_seed_bootstrap.json')
    elif args.task=='rpc':
        command('scripts/prepare_event_grid.py')
        command('python/distributed/run_minimal_prototype.py','--config','config/distributed/minimal_prototype.yaml')
    elif args.task=='synthetic': command('python/simulation/run_pilot.py','--config','config/simulation/pilot_scenarios.yaml','--output-dir','results/synthetic_pilot')

if __name__=='__main__': main()
