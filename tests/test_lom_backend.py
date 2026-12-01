from pathlib import Path

import numpy as np
import pytest

from crypto import lom


def params():
    root=Path(__file__).resolve().parents[1]
    return lom.load_lom_parameters(root/"config/lom.yaml")[0]


def test_pinned_vendor_and_signed_integer_sum():
    assert lom.verify_vendored_source()["commit"] == "cfdcbf48be6d3095e8573aff251912479fbb7765"
    backend=lom.Backend(params(),audit=True)
    for i, first in enumerate(lom.MEMBERS):
        for second in lom.MEMBERS[i+1:]:
            assert backend.pairwise[first][second] == backend.pairwise[second][first]
    messages=[backend.protect(c,"propensity_test",[1,k,(-1)**k*.125,k/32])
              for k,c in enumerate(lom.MEMBERS)]
    total,_=backend.aggregate(messages)
    assert np.array_equal(backend.decrypt_message(total),np.array([4,6,0,.1875]))
    assert backend.audit_checks[0]["all_fixed_point_integers_exact"]


@pytest.mark.parametrize("value",[lom.LIMIT,-lom.LIMIT])
def test_4_party_full_q40_range_survives_upstream_aggregate(value):
    backend=lom.Backend(params())
    masked=[backend.core.protect(c,backend.pairwise[c],1,lom.split(value),list(lom.MEMBERS))
            for c in lom.MEMBERS]
    assert lom.join_sum(backend.core.aggregate(masked),1,()) == [4*value]


def test_reject_overflow_and_fractional_integer_slots():
    with pytest.raises(OverflowError):
        lom.split(lom.LIMIT+1)
    with pytest.raises(OverflowError):
        lom.split(-lom.LIMIT-1)
    with pytest.raises(ValueError):
        lom.encode([.5],(0,))


def test_fixed_roster_abort_and_fresh_retry():
    backend=lom.Backend(params())
    label="secure_rank_test"
    msgs=[backend.protect(c,label,[k]) for k,c in enumerate(lom.MEMBERS)]
    with pytest.raises(TimeoutError):
        backend.aggregate(msgs[:3])
    with pytest.raises(ValueError):
        backend.aggregate(msgs)
    fresh=lom.Backend(params())
    assert fresh.nonce != backend.nonce
    new=[fresh.protect(c,label,[k]) for k,c in enumerate(lom.MEMBERS)]
    with pytest.raises(ValueError):
        fresh.aggregate(msgs)
    assert fresh.decrypt_message(fresh.aggregate(new)[0]).tolist()==[6.0]
