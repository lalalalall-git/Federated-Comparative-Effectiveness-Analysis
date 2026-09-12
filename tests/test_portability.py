from pathlib import Path
import json
import pandas as pd
from openpyxl import load_workbook
from portability import resolve_config, write_workbook


def test_paths_resolve_from_config_repository_not_cwd(tmp_path, monkeypatch):
    repo=tmp_path/'relocated repository'
    (repo/'python').mkdir(parents=True)
    (repo/'python/portability.py').write_text('')
    (repo/'pyproject.toml').write_text('')
    config_path=repo/'audit/stage1/config.yaml'
    config_path.parent.mkdir(parents=True)
    config_path.write_text('')
    monkeypatch.chdir(tmp_path)
    result=resolve_config({'project_root':'.','input_candidates':['reference/private.xlsx'],'output_dir':'results/audit'},config_path)
    assert result['project_root']==str(repo)
    assert result['input_candidates']==[str(repo/'reference/private.xlsx')]
    assert result['output_dir']==str(repo/'results/audit')


def test_excel_export_preserves_numeric_values_and_row7_headers(tmp_path):
    rows=[{'count':7,'estimate':.556044734,'note':'=not_a_formula','nested':[1,2]}]
    path=tmp_path/'audit.xlsx'
    write_workbook(path,{'tables':{'Check':rows},'metadata':{'Check':{'content':'example'}}})
    frame=pd.read_excel(path,sheet_name='Check',header=6)
    assert frame.loc[0,'count']==7
    assert abs(frame.loc[0,'estimate']-.556044734)<1e-15
    assert frame.loc[0,'note']=='=not_a_formula'
    assert json.loads(frame.loc[0,'nested'])==[1,2]
    book=load_workbook(path,data_only=False)
    assert book['Check']['C8'].data_type=='s'
    book.close()


def test_targeted_excel_payload_preserves_declared_empty_headers(tmp_path):
    path=tmp_path/'targeted.xlsx'
    write_workbook(path,{'sheets':[{'name':'Empty','headers':['scenario','value'],'rows':[],'metadata':{}}]})
    assert list(pd.read_excel(path,sheet_name='Empty',header=6))==['scenario','value']


def test_frozen_calibration_and_impact_are_consumed_without_reconstruction(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import pytest
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('test_portable_stage2',root/'audit/stage2/audit_v2.py')
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    # Deliberately incompatible synthetic workbook values must not override the
    # pre-validation JSON calibration or impact envelope.
    fake=pd.DataFrame([
        {'scope':'GLOBAL','metric':m,'q025':-99.,'q975':99.,'calibrated_95th_threshold':999.}
        for m in ['logHR','HR','RMST']
    ]+[{'scope':'FAMILY-WISE','metric':'maximum','calibrated_95th_threshold':999.}])
    monkeypatch.setattr(module.pd,'read_excel',lambda *a,**k:fake)
    workbook=tmp_path/'audit_results.xlsx'
    with pytest.raises(FileNotFoundError,match='v3.1 calibration'):
        module._load_first_stage_reference(workbook)
    payload=json.loads((root/'config/frozen_audit_reference.json').read_text())
    (tmp_path/'publication_consistent_reference.json').write_text(json.dumps(payload))
    reference,threshold,impact,_=module._load_first_stage_reference(workbook)
    assert threshold==payload['familywise_threshold']
    assert impact==payload['impact_thresholds']
    assert reference['C1']['adc_share']==payload['reference']['C1']['adc_share']
