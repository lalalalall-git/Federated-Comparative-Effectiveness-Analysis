from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from demo import generate_frames
from replay_summary import reconstruct


def test_synthetic_input_is_deterministic_and_has_tied_events():
    a, b = generate_frames(), generate_frames()
    assert set(a) == {'C1', 'C2', 'C3', 'C4'}
    for cid in a:
        pd.testing.assert_frame_equal(a[cid], b[cid])
        assert a[cid].patient_id.str.startswith('SYNTHETIC_').all()
        assert a[cid].trt_adc.nunique() == 2
    events = pd.concat(a.values()).query('bi_efs_event == 1').bi_efs_time
    assert events.duplicated().any()


def test_global_summary_replay_matches_clinical_reference():
    data = json.loads((ROOT / 'expected_outputs/clinical_summary.json').read_text())
    result = reconstruct(**data['cox_summary_replay_inputs'])
    for k, v in result.items():
        assert v == pytest.approx(data['cox'][k], abs=1e-12)


@pytest.mark.parametrize('information,meat', [(0, 1), (1, -1), (float('nan'), 1)])
def test_invalid_global_summary_is_rejected(information, meat):
    with pytest.raises(ValueError):
        reconstruct(-.5, information, meat)


def test_three_method_gate_rejects_biased_federated_estimate(tmp_path, monkeypatch):
    """A deliberately wrong estimator must fail even without expected outputs."""
    import demo
    original = demo._plain_federated_symmetric
    def biased(*args, **kwargs):
        result, weights = original(*args, **kwargs)
        result['cox']['HR'] += .01
        return result, weights
    monkeypatch.setattr(demo, '_plain_federated_symmetric', biased)
    with pytest.raises(AssertionError, match='summary.json'):
        demo.run(seed=992, output_dir=tmp_path, check_reference=False, verbose=False)
    report = json.loads((tmp_path / 'summary.json').read_text())
    assert not report['all_checks_pass']
    assert any(c['check'] == 'plain/HR' and not c['pass'] for c in report['checks'])
    assert not any(c['check'].startswith('fixed_synthetic/') for c in report['checks'])


def test_separate_loco_reference_does_not_modify_familywise_reference():
    from synthetic_audit import attach_loco_reference
    source={'C1':{'balance':{'q995':1.0}}}
    rows=[{'center_id':'C1','loco_abs_delta_loghr':x,'loco_abs_delta_rmst':2*x} for x in [1.,2.,3.]]
    supplied=attach_loco_reference(source,rows)
    assert source=={'C1':{'balance':{'q995':1.0}}}
    assert supplied['C1']['balance']==source['C1']['balance']
    assert supplied['C1']['loco_abs_delta_loghr']['q995']==pytest.approx(2.99)
    assert supplied['C1']['loco_abs_delta_rmst']['q995']==pytest.approx(5.98)
