"""Portable configuration paths and data-only Excel export.

These utilities change file handling, not statistical computation. Workbook
headers stay on row 7 to preserve downstream pandas read_excel(header=6).
"""
from pathlib import Path
import json
import math
import sys
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment


def repository_root(start):
    start = Path(start).resolve()
    for parent in (start, *start.parents):
        if (parent / 'pyproject.toml').is_file() and (parent / 'python/portability.py').is_file():
            return parent
    raise FileNotFoundError('Cannot locate repository root from ' + str(start))


def resolve_config(config, config_path):
    declared = Path(config.get("project_root", "."))
    root = repository_root(declared if declared.is_absolute() else config_path)
    result = dict(config)
    for key in ('project_root','input_path','output_dir','first_stage_dir','second_stage_dir','third_stage_dir','jbi_v3_dir'):
        if key in result:
            value = Path(result[key])
            result[key] = str(value if value.is_absolute() else (root / value).resolve())
    if 'input_candidates' in result:
        result['input_candidates'] = [str(Path(p) if Path(p).is_absolute() else (root / p).resolve()) for p in result['input_candidates']]
    if 'python_executable' in result:
        result['python_executable'] = sys.executable
    return result


def _cell(value):
    if value is None:
        return None
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def write_workbook(output_path, payload):
    """Preserve sheet names, metadata rows, headers and numeric cell values."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if 'sheets' in payload:
        specs = payload['sheets']
    else:
        specs = [{'name': name, 'metadata': payload['metadata'][name], 'rows': payload['tables'].get(name, [])} for name in payload.get('order', list(payload['tables']))]
    book = Workbook()
    book.remove(book.active)
    counts = {}
    for spec in specs:
        sheet = book.create_sheet(spec['name'])
        meta = spec.get('metadata', {})
        values = [('Content',meta.get('content')),('Denominator',meta.get('denominator')),('Dataset type',meta.get('dataset_type')),('Rounding rule',meta.get('rounding')),('Statistical definition',meta.get('definition',meta.get('statistical_definition')))]
        for row, pair in enumerate(values,1):
            for col, value in enumerate(pair,1): sheet.cell(row,col,_cell(value))
        records = spec.get('rows', spec.get('data', []))
        headers = spec.get('headers') or list(dict.fromkeys(key for record in records for key in record)) or ['status']
        for col, header in enumerate(headers,1): sheet.cell(7,col,header)
        for row, record in enumerate(records,8):
            for col, header in enumerate(headers,1):
                value = _cell(record.get(header))
                cell = sheet.cell(row,col,value)
                if isinstance(value,str) and value.startswith('='): cell.data_type='s'
        for cell in sheet[7]:
            cell.font=Font(bold=True,color='FFFFFF')
            cell.fill=PatternFill('solid',fgColor='17365D')
            cell.alignment=Alignment(wrap_text=True)
        sheet.freeze_panes='A8'
        sheet.sheet_view.showGridLines=False
        counts[spec['name']]=len(records)
    book.save(output_path)
    reread=load_workbook(output_path,read_only=True,data_only=True)
    if reread.sheetnames != list(counts): raise AssertionError('Workbook sheet order changed')
    for name,count in counts.items():
        if reread[name].max_row != max(7,7+count): raise AssertionError('Workbook row count changed')
    reread.close()
    print('[workbook] exported and verified with openpyxl: '+str(output_path),flush=True)
