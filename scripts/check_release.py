"""Inspect public source files and record their SHA-256 fingerprints."""
from pathlib import Path
import argparse
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT = {
    ".gitignore", "CITATION.cff", "LICENSE",
    "README.md", "pyproject.toml", "requirements-lock.txt", "run.py",
}
ALLOWED_DIRS = {"audit", "config", "expected_outputs", "python", "reference", "scripts", "tests"}
ALLOWED_SUFFIXES = {".py", ".md", ".yaml", ".json"}
DOC_FILES = {
    "docs/MANUSCRIPT_COVERAGE.md", "docs/PRIVACY_RELEASE.md", "docs/RUNNING.md",
}
PUBLIC_MANIFEST = "PUBLIC_MANIFEST.json"
JSON_ALLOWED = {
    "config/frozen_audit_reference.json",
    "expected_outputs/clinical_summary.json",
    "expected_outputs/synthetic_summary.json",
    "expected_outputs/lom_table3.json",
}
VENDORED_FILES = {
    "vendor/fedbiomed/LICENSE.md",
    "vendor/fedbiomed/PINNED_SOURCE.json",
    "vendor/fedbiomed/fedbiomed/__init__.py",
    "vendor/fedbiomed/fedbiomed/common/constants.py",
    "vendor/fedbiomed/fedbiomed/common/exceptions.py",
    "vendor/fedbiomed/fedbiomed/common/secagg/_dh.py",
    "vendor/fedbiomed/fedbiomed/common/secagg/_lom.py",
}
REFERENCE_FILES = {"reference/README.md", "reference/reproduce_bi_efs_reference.py"}


def reviewed_path(relative):
    if "/" not in relative:
        return relative in ALLOWED_ROOT
    if relative.startswith("docs/"):
        return relative in DOC_FILES
    if relative.startswith("vendor/"):
        return relative in VENDORED_FILES
    if relative.startswith("reference/"):
        return relative in REFERENCE_FILES
    suffix = Path(relative).suffix
    return (
        relative.split("/", 1)[0] in ALLOWED_DIRS
        and suffix in ALLOWED_SUFFIXES
        and (suffix != ".json" or relative in JSON_ALLOWED)
    )


def build_manifest(root, *, verify_manifest=True):
    failures = []
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if relative.split("/", 1)[0] == ".git" and not (relative == ".git" and path.is_symlink()):
            continue
        if relative == PUBLIC_MANIFEST and not path.is_symlink():
            continue
        if path.is_symlink():
            failures.append(f"{relative}: symbolic link")
            continue
        if not path.is_file():
            continue
        if not reviewed_path(relative):
            failures.append(f"{relative}: outside the public source allowlist")
            continue
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            failures.append(f"{relative}: binary payload")
            continue
        if re.search(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", text):
            failures.append(f"{relative}: private key marker")
        if Path(relative).name != "check_release.py" and re.search(
            r"(?:[A-Z]:[/\\](?:Users|桌面)|/home/[A-Za-z0-9_-]+/)", text
        ):
            failures.append(f"{relative}: machine-specific author path")
        files.append({"path": relative, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    must_have = ALLOWED_ROOT | VENDORED_FILES | REFERENCE_FILES | JSON_ALLOWED | DOC_FILES
    for relative in sorted(must_have - {file["path"] for file in files}):
        failures.append(f"{relative}: required source absent")
    result = {"pass": not failures, "file_count": len(files), "failures": failures, "files": files}
    if verify_manifest:
        manifest = root / PUBLIC_MANIFEST
        try:
            if json.loads(manifest.read_text(encoding="utf-8")) != result:
                failures.append(f"{PUBLIC_MANIFEST}: contents or source fingerprint mismatch")
        except (OSError, UnicodeError, ValueError):
            failures.append(f"{PUBLIC_MANIFEST}: missing or invalid")
    result["pass"] = not failures
    return result


def main(output_dir):
    result = build_manifest(ROOT)
    (output_dir / "release_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    if args.write_manifest:
        result = build_manifest(ROOT, verify_manifest=False)
        if not result["pass"]:
            raise SystemExit("\n".join(result["failures"]))
        (ROOT / PUBLIC_MANIFEST).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote manifest for {result['file_count']} reviewed files.")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        main(args.output)
