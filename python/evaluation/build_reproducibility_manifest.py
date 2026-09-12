"""Create a compact, non-secret reproducibility manifest for final analyses."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _tree_digest(paths: Iterable[Path], root: Path) -> tuple[str, list[dict[str, Any]]]:
    records = [
        _relative_file_record(path, root)
        for path in sorted(paths, key=lambda item: item.as_posix().lower())
    ]
    canonical = json.dumps(
        records, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), records


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_manifest(root: Path = PACKAGE_ROOT) -> dict[str, Any]:
    source_paths: list[Path] = []
    for directory in ("python", "tests"):
        source_paths.extend(
            path
            for path in (root / directory).rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix in {".py", ".yaml", ".yml", ".md"}
        )
    source_digest, source_records = _tree_digest(source_paths, root)

    configuration_paths = sorted(
        [
            *list((root / "config").rglob("*.yaml")),
            *list((root / "config").rglob("*.yml")),
        ],
        key=lambda path: path.as_posix().lower(),
    )
    configuration_digest, configuration_records = _tree_digest(
        configuration_paths, root
    )

    center_paths = sorted((root / "reference").glob("center_C*.csv"))
    center_digest, _ = _tree_digest(center_paths, root)
    center_records = []
    for path in center_paths:
        frame = pd.read_csv(path, encoding="utf-8-sig")
        center_records.append(
            {
                **_relative_file_record(path, root),
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
            }
        )

    selected_outputs = [
        root
        / "results"
        / "jbi_freeze"
        / "centralized_reference"
        / "bi_efs_reference_outputs_python.xlsx",
        root / "results" / "jbi_v2" / "centralized_symmetric_reference.json",
        root / "results" / "jbi_v2" / "end_to_end_ckks_iptw_validation.json",
        root / "results" / "jbi_v2" / "fixed_seed_bootstrap.json",
        root / "results" / "jbi_v2" / "encrypted_round_accounting.json",
        root / "results" / "jbi_freeze" / "bootstrap_integrity_audit_final.json",
        root / "results" / "data_integrity" / "bootstrap_effect_uncertainty.json",
        root / "results" / "jbi_freeze" / "data_integrity_18000.json",
        root / "results" / "jbi_freeze" / "data_integrity_summary.json",
        root / "results" / "jbi_freeze" / "single_record_fragility.json",
        root / "results" / "jbi_freeze" / "anomaly_mitigation.json",
        root
        / "results"
        / "jbi_freeze"
        / "direct_method_comparison.json",
        root / "results" / "jbi_v2" / "synthetic_pilot" / "pilot_results.json",
        *[
            root
            / "results"
            / "jbi_freeze"
            / f"six_process_extended_run{repeat}.json"
            for repeat in range(1, 6)
        ],
        root / "results" / "jbi_v2" / "pytest_final.xml",
    ]
    existing_outputs = [path for path in selected_outputs if path.exists()]
    output_digest, output_records = _tree_digest(existing_outputs, root)

    return {
        "manifest_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Reproducibility fingerprint. It is not a clinical truth guarantee "
            "and does not replace the center-secret HMAC data commitment."
        ),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: _package_version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scipy",
                    "statsmodels",
                    "lifelines",
                    "tenseal",
                    "PyYAML",
                    "pytest",
                )
            },
        },
        "configuration_files": configuration_records,
        "configuration_tree_sha256": configuration_digest,
        "approved_center_inputs": center_records,
        "approved_center_inputs_sha256": center_digest,
        "source_tree_sha256": source_digest,
        "source_file_count": len(source_records),
        "source_files": source_records,
        "selected_analysis_outputs": output_records,
        "selected_analysis_outputs_sha256": output_digest,
        "security_note": (
            "No HMAC secret, patient identifier, row index, propensity score, "
            "or patient-level IPTW value is written to this manifest."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="results/reproducibility_manifest.json",
    )
    args = parser.parse_args()
    payload = build_manifest()
    output = Path(args.output)
    if not output.is_absolute():
        output = PACKAGE_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Reproducibility manifest written to: {output.resolve()}")


if __name__ == "__main__":
    main()
