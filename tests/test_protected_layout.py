from pathlib import Path
import numpy as np

from client.protected_client import CoxStatisticsLayout
from client.federated_iptw import PlainFederatedIPTWClient
from coordinator.plain_iptw_coordinator import fit_plain_federated_propensity
from evaluation.metrics import load_experiment_config, aggregate_weighted_survival_statistics
from server.federated_server import create_clients

EXPERIMENT_PATH=Path(__file__).resolve().parents[1]/"config/experiment.yaml"


def test_cox_layout_round_trip_preserves_shapes_and_integer_fields() -> None:
    config, root = load_experiment_config(EXPERIMENT_PATH)
    client = create_clients(config, root)[0]
    event_times = client.event_times()
    local = client.compute_statistics([0.0], event_times)
    layout = CoxStatisticsLayout(
        event_time_count=len(event_times),
        covariate_count=1,
        integer_rounding_tolerance=1e-3,
    )
    unpacked = layout.unpack_local(
        layout.pack(local),
        center_id=local.center_id,
        beta=local.beta,
        covariates=local.covariates,
        event_times=local.event_times,
    )
    assert unpacked.sample_size == local.sample_size
    assert unpacked.event_count == local.event_count
    assert unpacked.treatment_counts == local.treatment_counts
    assert np.asarray(unpacked.s0).shape == np.asarray(local.s0).shape
    assert np.allclose(unpacked.s2, local.s2, atol=0, rtol=0)


def test_weighted_survival_statistics_aggregate_without_patient_rows() -> None:
    config, root = load_experiment_config(EXPERIMENT_PATH)
    clients = create_clients(config, root)
    event_times = sorted({time for client in clients for time in client.event_times()})
    summaries = [
        client.compute_weighted_survival_statistics(event_times) for client in clients
    ]
    table = aggregate_weighted_survival_statistics(summaries, tau=24.0)

    assert list(table["group"]) == ["ADC-Immuno", "Chemo-Immuno"]
    assert np.isfinite(table["weighted_RMST"]).all()
    assert np.isfinite(table["weighted_survival_at_tau"]).all()
    assert (table["weighted_RMST"] >= 0).all()
    assert (table["weighted_RMST"] <= 24.0).all()
    assert table["weighted_RMST_difference_ADC_minus_Chemo"].nunique() == 1

    for group in ("0", "1"):
        first_time = event_times[0]
        summed_risk_weight = sum(
            summary.group_weighted_at_risk[group][0] for summary in summaries
        )
        manual_risk_weight = sum(
            float(
                client._data.loc[
                    client._data[client.columns["treatment_numeric"]].eq(int(group))
                    & client._data[client.columns["time"]].ge(first_time),
                    client.columns["weight"],
                ].sum()
            )
            for client in clients
        )
        assert np.isclose(summed_risk_weight, manual_risk_weight, atol=1e-12)


def test_plain_federated_ps_with_fixed_reference_thresholds_matches_weights() -> None:
    config, root = load_experiment_config(EXPERIMENT_PATH)
    source_clients = create_clients(config, root)
    clients = [
        PlainFederatedIPTWClient(
            client.center_id,
            client._data,
            columns=config["columns"],
            covariates=config["cox"]["covariates"],
            balance_config=config["balance"],
        )
        for client in source_clients
    ]
    result = fit_plain_federated_propensity(
        clients,
        max_iterations=100,
        tolerance=1e-7,
    )
    summaries = [
        client.fixed_threshold_validation_summary(
            reference_propensity_col="propensity_score",
            reference_raw_weight_col="iptw_stabilized_raw",
            lower_threshold=0.425937472,
            upper_threshold=2.566762790,
        )
        for client in clients
    ]
    assert result["converged"]
    assert result["n_total"] == 223
    assert max(
        row["max_abs_fixed_final_weight_difference"] for row in summaries
    ) <= 1e-6


