"""Published MedFed command line; the protected backend is Fed-BioMed LOM."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT/"python"),str(ROOT/"scripts")])
for var in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[var] = "1"


def stage_command(name, args, output):
    import yaml
    paths = {"stage1":("audit_pilot.py","audit_config.yaml"),"stage2":("audit_v2.py","audit_v2_config.yaml"),
             "stage3":("audit_v3.py","audit_v3_config.yaml"),"targeted":("targeted_stress.py","targeted_stress_config.yaml")}
    if args.workbook is None:
        raise ValueError("Clinical audit stages require --workbook")
    script, config = paths[name]
    output_stage = output/name
    output_stage.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/"audit"/name/script,output_stage/script)
    settings = yaml.safe_load((ROOT/"audit"/name/config).read_text())
    settings.update(project_root=str(ROOT), input_path=str(args.workbook.resolve(strict=True)),
                    input_candidates=[str(args.workbook.resolve(strict=True))], output_dir=str(output_stage),
                    first_stage_dir=str(output/"stage1"), second_stage_dir=str(output/"stage2"),
                    third_stage_dir=str(output/"stage3"), jbi_v3_dir=str(args.core_output.resolve() if args.core_output else output/"core"))
    conf = output_stage/config
    conf.write_text(yaml.safe_dump(settings,sort_keys=False,allow_unicode=True))
    if name == "stage1":
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts/calibrate.py"),"--output",str(output_stage),
                        "--workbook",str(args.workbook.resolve(strict=True)),"--workers",str(args.workers)],
                       check=True,cwd=ROOT)
        reference = output_stage/"publication_consistent_reference.json"
        shutil.copyfile(reference,output_stage/"recomputed_reference.json")
        shutil.copyfile(ROOT/"config/frozen_audit_reference.json",reference)
    else:
        subprocess.run([sys.executable,"-B",str(output_stage/script),"--config",str(conf),"--workers",str(args.workers)],
                       check=True,cwd=ROOT)


def center_source(args):
    if args.center_dir:
        return args.center_dir.resolve(strict=True)
    if args.freeze_root:
        return args.freeze_root.resolve(strict=True)/"03_private_input_data/governed_center_partitions"
    raise ValueError("Supply --synthetic, --center-dir, or --freeze-root")


def freeze_root_path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("set --freeze-root to the authorized study bundle root")
    return Path(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["core","reference","verify","audit-correction","audit-replay","roles","rpc","cost","tests",
                                   "prepare","clinical-sensitivity","audit-recalibration","stage1","stage2","stage3","targeted","bootstrap","loco","local-sensitivity",
                                   "verify-methods","verify-selection","replay","synthetic","check-release"])
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--center-dir",type=Path)
    p.add_argument("--freeze-root",type=freeze_root_path)
    p.add_argument("--output",type=Path)
    p.add_argument("--core-output",type=Path)
    p.add_argument("--workbook",type=Path)
    p.add_argument("--audit-dir",type=Path,help="Completed frozen-reference stages for audit-recalibration.")
    p.add_argument("--reference-workbook",type=Path)
    p.add_argument("--sheet",default="主要分析队列")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--replicates",type=int,default=500)
    args = p.parse_args()
    if args.task=="tests":
        raise SystemExit(subprocess.call([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider"],cwd=ROOT))
    if args.output is None:
        p.error("--output is required")
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    cache=output/"cache"
    scratch=output/"tmp"
    cache.mkdir(exist_ok=True);scratch.mkdir(exist_ok=True)
    os.environ.update(TMPDIR=str(scratch),XDG_CACHE_HOME=str(cache),MPLCONFIGDIR=str(cache/"mpl"),
                      PYTHONDONTWRITEBYTECODE="1",PYTHONPYCACHEPREFIX=str(cache/"pycache"))
    sys.dont_write_bytecode=True
    if args.task=="core":
        if args.synthetic:
            from demo import run
            run(output_dir=output,check_reference=False)
        else:
            if args.freeze_root is None:
                p.error("clinical core requires --freeze-root")
            from paper_workflows import clinical_core
            clinical_core(center_source(args),args.freeze_root.resolve(strict=True),output)
    elif args.task=="reference":
        if args.synthetic:
            from reference_comparators import run
            run(output)
        else:
            from paper_workflows import experiment_config, reference_files
            reference_files(experiment_config(center_source(args),output),output)
    elif args.task in {"verify","audit-correction"}:
        from reviewer_validation import main as verify
        verify(output)
    elif args.task=="audit-replay":
        if args.freeze_root is None:p.error("audit-replay requires --freeze-root")
        from frozen_correction import scenarios
        scenarios(center_source(args),args.freeze_root.resolve(strict=True),output)
    elif args.task=="roles":
        from distributed.role_test import main as roles
        roles(output)
    elif args.task in {"rpc","cost"}:
        from distributed.lom_cost import cost
        n = 1 if args.task=="rpc" else args.repeats
        if n<1:p.error("--repeats must be positive")
        cost(output=output,center_dir=None if args.synthetic else center_source(args),
             frozen_bundle=None if args.synthetic else args.freeze_root,repeats=n)
    elif args.task == "clinical-sensitivity":
        if args.freeze_root is None:
            p.error("clinical-sensitivity requires --freeze-root")
        from manuscript.verify_clinical_sensitivity import run
        run(args.freeze_root.resolve(strict=True), output)
    elif args.task == "audit-recalibration":
        if args.freeze_root is None or args.audit_dir is None or args.workers < 1:
            p.error("audit-recalibration requires --freeze-root, --audit-dir, and positive --workers")
        from manuscript.audit_recalibration import run
        run(freeze_root=args.freeze_root.resolve(strict=True), audit_dir=args.audit_dir.resolve(strict=True),
            output=output, workers=args.workers)
    elif args.task in {"stage1","stage2","stage3","targeted"}:
        stage_command(args.task,args,output)
    elif args.task=="prepare":
        if args.workbook is None:p.error("--workbook is required")
        subprocess.run([sys.executable,"-B",str(ROOT/"reference/reproduce_bi_efs_reference.py"),"--input",
                        str(args.workbook.resolve(strict=True)),"--sheet",args.sheet,"--output-dir",str(output)],check=True)
    elif args.task in {"bootstrap","loco","local-sensitivity"}:
        from paper_workflows import experiment_config
        if args.task=="local-sensitivity" and args.reference_workbook is None:
            p.error("local-sensitivity requires --reference-workbook from prepare")
        config=experiment_config(center_source(args),output,args.reference_workbook)
        filename={"bootstrap":"fixed_seed_bootstrap","loco":"bootstrap_integrity_audit","local-sensitivity":"local_iptw_sensitivity"}[args.task]
        flag="--config" if args.task=="local-sensitivity" else "--experiment"
        cmd=[sys.executable,"-B",str(ROOT/f"python/evaluation/{filename}.py"),flag,str(config),"--output",str(output/(filename+".json"))]
        if flag=="--experiment":
            cmd+=["--lom-config",str(ROOT/"config/lom.yaml"),"--replicates",str(args.replicates)]
        subprocess.run(cmd,cwd=ROOT,check=True)
    elif args.task == "replay":
        from replay_summary import main as replay
        replay(output)
    elif args.task == "synthetic":
        subprocess.run([sys.executable, "-B", str(ROOT / "python/simulation/run_pilot.py"),
                        "--config", str(ROOT / "config/simulation/pilot_scenarios.yaml"),
                        "--output-dir", str(output)], check=True, cwd=ROOT)
    elif args.task == "check-release":
        from check_release import main as check_release
        check_release(output)
    elif args.task=="verify-methods":
        from extended_synthetic import main as methods
        methods(output)
    elif args.task=="verify-selection":
        from selection_control import main as selection
        selection(output)


if __name__ == "__main__":
    main()
