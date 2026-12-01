"""Independent pooled S4 reference and aggregate-only local checks."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from centralized import independent_direct_reference as direct
from client.federated_iptw import build_reference_ps_design
from paper_settings import CONFIG, PS, COX_FIELDS, RMST

TOLERANCES = {key: 1e-6 for key in ["PS_parameters", "weights", *COX_FIELDS]}
TOLERANCES.update(max_SMD_gSMD=1e-3, **{RMST:.01})


def frames_from(center_dir):
    frames = {c: pd.read_csv(Path(center_dir) / f"center_{c}.csv") for c in ["C1", "C2", "C3", "C4"]}
    for center, frame in frames.items():
        if not frame.center_id.eq(center).all():
            raise ValueError("Input center identifier does not match its partition")
    data = pd.concat(frames.values(), ignore_index=True)
    if data.duplicated(["center_id", "patient_id"]).any():
        raise ValueError("Duplicate within-center input key")
    return frames


def verify_bundle(root):
    root = Path(root).resolve(strict=True)
    manifest_path = root / "07_reproducibility_manifests/bundle_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen bundle manifest missing at {manifest_path}. Set --freeze-root to the study bundle root."
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("publication_release") != "publication-freeze-v3.1":
        raise ValueError("Expected study bundle publication-freeze-v3.1")
    entries = manifest.get("files")
    if not isinstance(entries, list) or len(entries) != 174:
        raise ValueError("Frozen bundle manifest must list 174 files")
    for entry in entries:
        relative = entry["relative_path"]
        with (root / relative).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"Frozen bundle SHA-256 mismatch: {relative}")
    return len(entries)


def validate_frozen_partitions(frames, root):
    verify_bundle(root)
    frozen = frames_from(Path(root)/"03_private_input_data/governed_center_partitions")
    precalculated = ["propensity_score", "iptw_stabilized_raw", "iptw"]
    if set(frames) != set(frozen):
        raise ValueError("Analysis inputs must contain the four frozen center partitions")
    for c in frames:
        if not frames[c].drop(columns=precalculated).equals(frozen[c].drop(columns=precalculated)):
            raise ValueError(f"Analysis input for {c} differs from its frozen partition")
    data = pd.concat(frames.values(), ignore_index=True)
    if not data.treatment_group.map(CONFIG["treatment_coding"]).equals(data.trt_adc):
        raise ValueError("Frozen treatment labels and numeric coding disagree")
    if not data.bi_efs_event.isin([0, 1]).all():
        raise ValueError("Frozen BI-EFS event indicator must be binary")
    counts = (len(data), int(data.bi_efs_event.sum()), int(data.trt_adc.sum()))
    if counts != (223, 79, 140):
        raise ValueError(f"Unexpected frozen cohort counts {counts} (patients, events, ADC). Expected (223, 79, 140).")


def calculate_weights(design, treated, theta, thresholds):
    ps = expit(design @ theta)
    prev = treated.mean()
    raw = np.where(treated == 1, prev/ps, (1-prev)/(1-ps))
    return raw if thresholds is None else np.clip(raw, *thresholds)


def independent_s4(frames, frozen=None):
    data = pd.concat(frames.values(), ignore_index=True)
    design = direct._build_ps_design(data)
    y = data.trt_adc.to_numpy(int)
    if frozen is None:
        theta, _ = direct._fit_logistic(design, y, max_iterations=PS["max_iterations"],
                                        tolerance=PS["optimization_tolerance"])
        raw = calculate_weights(design, y, theta, None)
        thresholds = np.quantile(raw, [.01,.99], method="linear")
        weights = np.clip(raw, *thresholds)
        ticks = np.rint(data.bi_efs_time.to_numpy(float)*100).astype(np.int64)
        events = data.bi_efs_event.to_numpy(int)
        cox = direct._fit_cox(data[["trt_adc"]].to_numpy(float), ticks, events, weights,
                              max_iterations=CONFIG["cox"]["max_iter"], tolerance=CONFIG["cox"]["tolerance"])
        _, rmst = direct._weighted_survival(y, ticks, events, weights, np.unique(ticks[events==1]))
        balance = direct._balance(data, y, weights, CONFIG["balance"])
        max_smd = max(abs(row["SMD_after_IPTW"]) for row in balance)
    else:
        theta = np.array(frozen["propensity"]["parameters"])
        if frozen["propensity"]["parameter_names"] != list(direct.PS_DESIGN_COLUMNS):
            raise ValueError("Frozen propensity parameters do not match the model column order")
        thresholds = [frozen["propensity"][key] for key in ["q01_type7","q99_type7"]]
        weights = calculate_weights(design, y, theta, thresholds)
        cox, rmst = frozen["cox"], frozen["weighted_RMST"]
        max_smd = float(frozen["max_SMD"])
    values = {name:cox["robust_SE" if key=="SE" else key][0] for name,key in COX_FIELDS.items()}
    values.update(PS_parameters=theta, weights=weights, max_SMD_gSMD=max_smd,
                  **{RMST:rmst["24"]["difference_ADC_minus_Chemo"]})
    return values, list(map(float, thresholds))


def offered_weights(frames, theta, thresholds):
    data = pd.concat(frames.values(), ignore_index=True)
    prev = data.trt_adc.mean()
    result = []
    for f in frames.values():
        scores = expit(build_reference_ps_design(f) @ np.asarray(theta))
        y = f.trt_adc.to_numpy(int)
        result.extend(np.where(y == 1, prev/scores, (1-prev)/(1-scores)))
    return np.asarray(result) if thresholds is None else np.clip(result, *thresholds)


def compare(actual, expected):
    result = {}
    for key, cutoff in TOLERANCES.items():
        a, b = np.asarray(actual[key]), np.asarray(expected[key])
        if a.shape != b.shape:
            raise ValueError(f"S4 {key}: result and reference shapes differ")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"S4 {key}: result or reference contains nonfinite values")
        diff = float(np.max(np.abs(a-b)))
        result[key] = {"abs_difference":diff, "tolerance":cutoff, "pass":diff<=cutoff}
    return result


def inference(metrics):
    return {"HR_below_1":metrics["HR"]<1, "weighted_RMST_positive":metrics[RMST]>0,
            "significant_benefit":metrics["P_value"]<.05 and metrics["CI_upper"]<1}
