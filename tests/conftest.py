from __future__ import annotations

import sys
from pathlib import Path


PYTHON_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))



def pytest_collection_modifyitems(config, items):
    """Clinical-data tests remain visible as skips in the public distribution."""
    import pytest
    root = Path(__file__).resolve().parents[1]
    if (root / 'reference/center_C1.csv').is_file():
        return
    files = {'test_stage2_plain_federated.py', 'test_stage3_ckks.py'}
    names = {
        'test_false_negative_event_is_local_reproducible_and_aggregate_audited',
        'test_treatment_swap_updates_both_treatment_columns',
        'test_time_shift_preserves_positive_observed_times',
        'test_protocol_time_scaling_uses_exact_multipliers',
        'test_center_quality_features_return_aggregates_without_identifiers',
        'test_local_quality_commitment_detects_change_but_not_row_order',
        'test_centralized_symmetric_is_primary_and_lifelines_is_secondary',
        'test_symmetric_reference_is_row_and_center_order_invariant',
        'test_fixed_seed_bootstrap_does_not_replace_attempts',
        'test_independent_direct_reference_has_no_federated_engine_dependency',
        'test_independent_direct_reference_matches_shared_symmetric',
        'test_benchmark_quantiles_unchanged_after_bracket_check',
        'test_frozen_source_time_resolution_and_tick_identity',
        'test_actual_multicategory_gsmd_matches_independent_implementation',
    }
    for item in items:
        if Path(item.path).name in files or item.name in names:
            item.add_marker(pytest.mark.skip(reason='Restricted clinical inputs absent; see README for authorized reproduction'))
