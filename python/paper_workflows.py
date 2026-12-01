"""Aggregate outputs for the published LOM clinical workflow."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml

from centralized import independent_direct_reference, symmetric_reference
from evaluation.end_to_end_lom_iptw import run as run_lom
from evaluation.direct_method_comparators import run as run_comparators, _report
from paper_reference import frames_from, validate_frozen_partitions, independent_s4, compare, inference, offered_weights
from paper_settings import ROOT, COX_FIELDS, RMST
from crypto.lom import COMMIT, UPSTREAM_VERSION

LOM_CONFIG = ROOT / "config/lom.yaml"


def safe_json(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=safe_json)+"\n")


def experiment_config(center_dir, output, reference_workbook=None):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "experiment.runtime.yaml"
    config = yaml.safe_load((ROOT/"config/experiment.yaml").read_text())
    config["paths"]["center_files"] = {c:str(Path(center_dir).resolve(strict=True)/f"center_{c}.csv")
                                       for c in ["C1","C2","C3","C4"]}
    config["paths"]["output_dir"] = str(output)
    if reference_workbook is not None:
        config["paths"]["reference_output"] = str(Path(reference_workbook).resolve(strict=True))
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def reference_files(experiment, output):
    pooled = independent_direct_reference.run(experiment, LOM_CONFIG)
    symmetric = symmetric_reference.run(experiment, LOM_CONFIG)
    write(output/"independent_direct_reference.json", pooled)
    write(output/"centralized_symmetric_reference.json", symmetric)
    return pooled, symmetric


def clinical_core(center_dir, frozen_bundle, output):
    frames = frames_from(center_dir)
    validate_frozen_partitions(frames, frozen_bundle)
    cfg = experiment_config(center_dir, output)
    pooled, symmetric = reference_files(cfg, output)
    result = run_lom(cfg, LOM_CONFIG)
    path = output / "end_to_end_lom_iptw_validation.json"
    write(path, result)
    metrics = {label: result["end_to_end_lom_result"][key][0] for label,key in COX_FIELDS.items()}
    theta = result["propensity_result"]["parameters"]
    thresholds = [row["encrypted_secure_rank"] for row in result["secure_quantile_comparison"]]
    metrics.update(PS_parameters=theta, weights=offered_weights(frames, theta, thresholds),
                   max_SMD_gSMD=result["max_smd_after_iptw"])
    metrics[RMST] = next(float(x["weighted_RMST_difference_ADC_minus_Chemo"])
                        for x in result["weighted_rmst_12_18_24"] if x["tau_months"] == 24)
    original = json.loads((Path(frozen_bundle)/"04_frozen_results/primary_analysis/independent_direct_reference.json").read_text())
    frozen_values, frozen_q = independent_s4(frames, original)
    recomputed_values, _ = independent_s4(frames, pooled)
    comparisons = compare(metrics, frozen_values)
    pooled_reproduction = compare(recomputed_values, frozen_values)
    q_error = max(abs(a-b) for a,b in zip(thresholds,frozen_q,strict=True))
    passed = (result["all_checks_pass"] and all(x["pass"] for x in comparisons.values()) and
              all(x["pass"] for x in pooled_reproduction.values()) and symmetric["centralized_vs_plain_all_pass"] and
              inference(metrics) == inference(frozen_values) and q_error <= 1e-6 and
              result["primary_statistical_sum_rounds"] == 56 and result["propensity_telemetry"]["secure_rank_rounds"] == 43)
    cohort = {k:int(original[k]) for k in ["n_total","events_total","n_adc","n_chemo"]}
    summary = {"passed":passed,"upstream_version":UPSTREAM_VERSION,"upstream_commit":COMMIT,
               "layout_checks":all(x["all_fixed_point_integers_exact"] for x in result["integer_round_checks"]),
               "cohort":cohort,"S4":comparisons,"independent_pooled_reproduction":pooled_reproduction,
               "max_cutoff_error":q_error,"inference":inference(metrics),
               "clinical":{k:v for k,v in metrics.items() if k not in {"weights","PS_parameters"}},
               "rounds":result["primary_statistical_sum_rounds"],"cdf_rounds":result["propensity_telemetry"]["secure_rank_rounds"]}
    summary["passed"] &= summary["layout_checks"]
    write(output/"clinical_acceptance.json",summary)
    table = []
    for key, info in comparisons.items():
        row = {"metric":key, **info}
        if np.ndim(metrics[key]) == 0:
            row["lom_value"], row["frozen_pooled_value"] = metrics[key], frozen_values[key]
        table.append(row)
    pd.DataFrame(table).to_csv(output/"S4_lom.csv",index=False)
    if not summary["passed"]:
        raise RuntimeError("Clinical acceptance failed. See clinical_acceptance.json and S4_lom.csv.")
    comparator = run_comparators(cfg, validation_path=path)
    write(output/"direct_method_comparison.json",comparator)
    (output/"direct_method_comparison.md").write_text(_report(comparator))
    print("Clinical LOM S4 10/10; pooled and plaintext references; Cox sensitivity and direct comparators complete.")
