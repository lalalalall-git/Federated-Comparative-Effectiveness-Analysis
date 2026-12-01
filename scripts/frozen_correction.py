"""Reproduce two prespecified Stage 3 review scenarios using the LOM main chain."""
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd

from demo import run as fit
from paper_reference import frames_from, validate_frozen_partitions, inference
from paper_settings import ROOT, RMST
from paper_workflows import write

SCENARIOS = ("VAL-E3-C1-r10-Not-applicable-s22", "VAL-E3-C1-r05-Not-applicable-s07")
FIELDS = {"logHR":"loghr","HR":"hr","robust_SE":"robust_se","CI_lower":"ci_lower",
          "CI_upper":"ci_upper","P_value":"p_value",RMST:"rmst_difference_24m"}


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def scenarios(center_dir, frozen, output):
    frames = frames_from(center_dir)
    validate_frozen_partitions(frames, frozen)
    table = pd.read_parquet(Path(frozen)/"04_frozen_results/audit_stage3/audit_v3_replicates.parquet")
    v2 = module("paper_audit_v2", ROOT/"audit/stage2/audit_v2.py")
    v3 = module("paper_audit_v3", ROOT/"audit/stage3/audit_v3.py")
    cfg = v3._read_yaml(ROOT/"audit/stage3/audit_v3_config.yaml")
    restore_tolerance = float(cfg["clinical_numerical_tolerance"])
    ct = table[table.scenario_id.isin(SCENARIOS) & table.strategy.eq("P0_stratified_random") &
               table.review_budget_fraction.eq(.1)]
    if len(ct) != len(SCENARIOS) or set(ct.scenario_id) != set(SCENARIOS):
        raise ValueError("Expected one frozen Stage 3 result for each correction scenario")
    jobs = []
    for row in ct.to_dict("records"):
        spec = v2.ScenarioSpec(dataset_type="validation", scenario_id=row["scenario_id"],
                              error_domain=row["error_domain"], affected_center=row["affected_center"],
                              error_rate=row["error_rate"], mechanism=row["mechanism"],
                              replicate=0, seed=row["seed"])
        changed, _, changes = v2._inject_error(frames, spec)
        v3._RUNTIME = {"config":cfg,"clean_frames":frames}
        seed = v3._stable_seed(cfg["seeds"]["review_namespace"],spec.scenario_id,"common-random")
        reviewed = v3._stratified_random_order(changed,seed=seed)[:row["review_count"]]
        corrected, positions = v3._restore(changed,changes=changes,affected_center=spec.affected_center,reviewed=reviewed)
        restored, all_positions = v3._restore(changed,changes=changes,affected_center=spec.affected_center,
                                              reviewed=[(spec.affected_center,k) for k in changes])
        if not len(changes) == len(all_positions) == row["true_error_count"]:
            raise ValueError(f"Injected or fully restored error count differs for {spec.scenario_id}")
        if len(positions) != row["reviewed_error_count"] or len(changes) - len(positions) != row["remaining_error_count"]:
            raise ValueError(f"Confirmed or remaining error count differs for {spec.scenario_id}")
        if not all(frames[c].equals(restored[c]) for c in frames):
            raise ValueError(f"Full restoration differs from the frozen input for {spec.scenario_id}")
        initial = table[table.scenario_id.eq(spec.scenario_id)&table.reviewed_error_count.eq(0)]
        if len(initial[list(FIELDS.values())].drop_duplicates()) != 1:
            raise ValueError(f"Expected one distinct precorrection estimate for {spec.scenario_id}")
        jobs.append((spec.scenario_id, changed, corrected, restored, initial.iloc[0].to_dict(), row))
    write(output/"locked.json", [{"scenario":x[0],"review_count":x[5]["review_count"],
                                   "seed":x[5]["seed"],"confirmed":x[5]["reviewed_error_count"]} for x in jobs])
    pooled=json.loads((Path(frozen)/"04_frozen_results/primary_analysis/independent_direct_reference.json").read_text())
    clean = {k:pooled["cox"]["beta" if k=="logHR" else k][0] for k in FIELDS if k!=RMST}
    clean[RMST]=pooled["weighted_RMST"]["24"]["difference_ADC_minus_Chemo"]
    results=[]
    for scenario, changed, corrected, restored, before, after in jobs:
        for label, data, target in [("corrupted",changed,before),("confirmed_corrected",corrected,after),
                                    ("fully_restored",restored,None)]:
            out=fit(data, output_dir=output/scenario/label, check_reference=False, verbose=False,
                    input_label="Authorized frozen scenario; known-truth simulated review")
            expected=clean if target is None else {k:target[field] for k,field in FIELDS.items()}
            states=[]
            for backend in ["centralized","plain_federated","lom_federated"]:
                metrics={k:out[backend][k] for k in FIELDS if k!=RMST}
                metrics[RMST]=out["rmst_24"][backend]
                differences = {key: abs(metrics[key] - expected[key]) for key in FIELDS}
                if not all(diff <= restore_tolerance for diff in differences.values()):
                    raise RuntimeError(f"Frozen numerical tolerance exceeded for {scenario}, {label}, {backend}")
                delta = max(differences.values())
                decision=inference(metrics)
                states.append(decision)
                results.append({"scenario":scenario,"state":label,"backend":backend,
                                **metrics,**decision,"max_abs_error_vs_historical":delta,
                                "restoration_tolerance":restore_tolerance})
            if not all(state == inference(expected) for state in states):
                raise RuntimeError(f"Inference differs from the frozen reference for {scenario}, {label}")
            pd.DataFrame(results).to_csv(output/"scenario_reestimates.csv",index=False)
    print("Two frozen scenarios, three states each; protected and reference re-estimates passed.")
