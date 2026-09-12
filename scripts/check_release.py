"""Fail closed if a public code release contains runtime/private file types.

This complements (does not replace) author review of code and documentation.
Use --write-manifest only after checking the reported file inventory.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
ALLOWED_ROOT={'README.md','requirements.txt','pyproject.toml','.gitignore','run.py','PUBLIC_MANIFEST.json','LICENSE','CITATION.cff'}
ALLOWED_DIRS={'python','audit','config','scripts','tests','docs','reference','expected_outputs'}
SUFFIXES={'.py','.md','.yaml','.toml','.txt','.json'}
JSON_ALLOWED={'expected_outputs/clinical_summary.json','expected_outputs/synthetic_summary.json','config/frozen_audit_reference.json','tests/fixtures/in_process_rounds.json','tests/fixtures/six_process_rounds.json'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-manifest',action='store_true')
    args=parser.parse_args()
    failures=[];files=[]
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() and not path.is_symlink():continue
        relative=path.relative_to(ROOT).as_posix()
        if path.is_symlink():failures.append(relative+': symlink');continue
        if '/' not in relative:
            if relative not in ALLOWED_ROOT:failures.append(relative+': unexpected root file')
        else:
            if relative.split('/')[0] not in ALLOWED_DIRS or path.suffix not in SUFFIXES:
                failures.append(relative+': excluded file type/directory')
        if path.suffix=='.json' and relative not in JSON_ALLOWED and relative!='PUBLIC_MANIFEST.json':
            failures.append(relative+': JSON not on reviewed allowlist')
        if relative.startswith('reference/') and path.suffix not in {'.py','.md'}:
            failures.append(relative+': clinical input or derived data')
        raw=path.read_bytes()
        try:text=raw.decode('utf-8')
        except UnicodeDecodeError:failures.append(relative+': binary payload');continue
        if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',text):
            failures.append(relative+': private key material')
        if re.search(r'(?:[A-Z]:[/\\](?:Users|桌面)|/home/[A-Za-z0-9_-]+/)',text):
            failures.append(relative+': author-local path')
        if relative!='PUBLIC_MANIFEST.json':
            files.append({'path':relative,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
    result={'pass':not failures,'file_count':len(files),'failures':failures,'files':files}
    if args.write_manifest and not failures:
        (ROOT/'PUBLIC_MANIFEST.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
    if failures:sys.exit(1)

if __name__=='__main__':main()
