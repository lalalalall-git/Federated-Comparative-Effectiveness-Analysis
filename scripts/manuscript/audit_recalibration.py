"""Re-estimate Stage 3 policies on the same scenarios under an alternative calibration."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from manuscript.compare_stage3_references import summarize
from paper_reference import verify_bundle


ROOT = Path(__file__).resolve().parents[2]
STAGE_LAYOUT = {
    "stage1": ("audit_pilot.py", "audit_config.yaml"),
    "stage2": ("audit_v2.py", "audit_v2_config.yaml"),
    "stage3": ("audit_v3.py", "audit_v3_config.yaml"),
}
STAGE2_COMPARATORS = ("audit_v2_results.xlsx", "audit_v2_replicates.parquet")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(*, freeze_root, audit_dir, output, workers):
    if (output.is_relative_to(audit_dir) or audit_dir.is_relative_to(output)
            or output.is_relative_to(freeze_root)):
        raise ValueError("Use a separate output directory outside the frozen inputs and completed audit")
    verify_bundle(freeze_root)
    workbook = freeze_root / "03_private_input_data/分析的数据.xlsx"
    original = ROOT / "config/frozen_audit_reference.json"
    stage1 = audit_dir / "stage1"
    baseline_stage3 = audit_dir / "stage3/audit_v3_replicates.parquet"
    inputs = {
        "stage1/audit_results.xlsx": stage1 / "audit_results.xlsx",
        "stage1/publication_consistent_reference.json": stage1 / "recomputed_reference.json",
        **{f"stage2/{name}": audit_dir / "stage2" / name for name in STAGE2_COMPARATORS},
    }
    for path in (workbook, baseline_stage3, *inputs.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    if digest(stage1 / "publication_consistent_reference.json") != digest(original):
        raise ValueError("The comparison audit must use the public release's frozen calibration")
    for stage, (script, config) in STAGE_LAYOUT.items():
        target = output / stage
        source = ROOT / "audit" / stage
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / script, target / script)
        settings = yaml.safe_load((source / config).read_text(encoding="utf-8"))
        settings.update(project_root=str(ROOT), input_path=str(workbook), input_candidates=[str(workbook)],
                        output_dir=str(target), first_stage_dir=str(output / "stage1"),
                        second_stage_dir=str(output / "stage2"), third_stage_dir=str(output / "stage3"))
        (target / config).write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for name, path in inputs.items():
        shutil.copyfile(path, output / name)

    provenance = {
        "mode": "new_calibration_reference_with_published_H20_locked_for_holdout",
        "frozen_calibration_sha256": digest(original),
        "cohort_workbook_sha256": digest(workbook),
        "baseline_stage3_sha256": digest(baseline_stage3),
        "supplied_file_sha256": {name: digest(output / name) for name in inputs},
    }
    (output / "calibration_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    script, conf = STAGE_LAYOUT["stage3"]
    subprocess.run([sys.executable, "-B", str(output / "stage3" / script),
                    "--config", str(output / "stage3" / conf), "--workers", str(workers),
                    "--lock-published-policy"], cwd=ROOT, check=True)
    summarize(baseline_stage3, output / "stage3/audit_v3_replicates.parquet", output)
