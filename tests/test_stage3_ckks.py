from __future__ import annotations

from pathlib import Path

import numpy as np

from client.ckks_client import (
    BalanceStatisticsLayout,
    CKKSFederatedCoxClient,
    CoxStatisticsLayout,
    WeightedSurvivalStatisticsLayout,
)
from client.federated_iptw import PlainFederatedIPTWClient
from coordinator.plain_iptw_coordinator import fit_plain_federated_propensity
from coordinator.ckks_auxiliary import (
    secure_aggregate_balance,
    secure_aggregate_weighted_survival,
)
from coordinator.ckks_coordinator import fit_ckks_federated_cox
from crypto.ckks import (
    CKKSKeyAuthority,
    CKKSParameters,
    encrypt_vector,
    load_public_context,
)
from evaluation.ckks_validation import load_ckks_parameters
from evaluation.end_to_end_ckks_iptw import run as run_end_to_end
from evaluation.metrics import (
    aggregate_balance_statistics,
    aggregate_weighted_survival_statistics,
    load_experiment_config,
)
from server.ckks_server import CKKSCoxAggregationServer
from server.federated_server import create_clients, fit_federated_cox


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_PATH = ROOT / "config" / "experiment.yaml"
CKKS_PATH = ROOT / "config" / "ckks.yaml"


def test_public_server_has_no_secret_and_homomorphic_sum_is_accurate() -> None:
    parameters, _ = load_ckks_parameters(CKKS_PATH)
    authority = CKKSKeyAuthority(parameters)
    server = CKKSCoxAggregationServer(authority.public_context_bytes)
    public_a = load_public_context(authority.public_context_bytes)
    public_b = load_public_context(authority.public_context_bytes)
    values_a = np.asarray([1.25, -2.5, 3.0])
    values_b = np.asarray([0.75, 4.5, -1.0])
    message_a = encrypt_vector(
        public_context=public_a,
        sender_id="A",
        label="sum_test",
        values=values_a,
        chunk_size=parameters.chunk_size,
    )
    message_b = encrypt_vector(
        public_context=public_b,
        sender_id="B",
        label="sum_test",
        values=values_b,
        chunk_size=parameters.chunk_size,
    )
    encrypted_sum, _ = server.aggregate([message_a, message_b])
    decrypted = authority.decrypt_message(encrypted_sum)
    assert not server.has_secret_key
    assert message_a.ciphertext_chunks != message_b.ciphertext_chunks
    assert np.allclose(decrypted, values_a + values_b, atol=1e-6, rtol=0)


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


def test_real_ckks_cox_matches_plain_with_public_only_server() -> None:
    config, root = load_experiment_config(EXPERIMENT_PATH)
    parameters, ckks_config = load_ckks_parameters(CKKS_PATH)
    plain_clients = create_clients(config, root)
    plain_result, _, _ = fit_federated_cox(
        plain_clients,
        max_iter=int(config["cox"]["max_iter"]),
        tolerance=float(config["cox"]["tolerance"]),
        robust=bool(config["cox"]["robust_se"]),
        robust_tie_center_order=config["cox"]["robust_tie_center_order"],
    )
    authority = CKKSKeyAuthority(parameters)
    server = CKKSCoxAggregationServer(authority.public_context_bytes)
    clients = [
        CKKSFederatedCoxClient(
            client,
            public_context_bytes=authority.public_context_bytes,
            parameters=parameters,
        )
        for client in plain_clients
    ]
    ckks_result, _, _ = fit_ckks_federated_cox(
        clients,
        server=server,
        authority=authority,
        max_iter=int(config["cox"]["max_iter"]),
        tolerance=float(ckks_config["optimization_tolerance"]),
        robust=bool(config["cox"]["robust_se"]),
        robust_tie_center_order=config["cox"]["robust_tie_center_order"],
    )
    tolerance = float(ckks_config["plain_comparison_abs_tolerance"])
    for key in ("beta", "HR", "SE", "naive_SE", "CI_lower", "CI_upper", "P_value"):
        assert np.allclose(
            ckks_result[key], plain_result[key], atol=tolerance, rtol=0
        )
    assert not server.has_secret_key
    assert ckks_result["n_total"] == 223
    assert ckks_result["events_total"] == 79


def test_ckks_server_source_has_no_patient_reader_or_decryption_authority() -> None:
    source = (ROOT / "python" / "server" / "ckks_server.py").read_text(
        encoding="utf-8"
    )
    assert "read_csv" not in source
    assert "read_excel" not in source
    assert "CKKSKeyAuthority" not in source
    assert "decrypt_message" not in source
    assert ".decrypt(" not in source


def test_end_to_end_encrypted_federated_iptw_and_ckks_cox() -> None:
    payload = run_end_to_end(EXPERIMENT_PATH, CKKS_PATH)
    assert payload["all_checks_pass"]
    assert payload["max_abs_final_weight_difference"] <= 1e-6
    assert max(
        row["absolute_difference"]
        for row in payload["propensity_parameter_comparison"]
    ) <= 1e-6
    assert max(
        row["absolute_difference"] for row in payload["cox_comparison"]
    ) <= 1e-6
    assert payload["end_to_end_ckks_result"]["n_total"] == 223
    assert payload["end_to_end_ckks_result"]["events_total"] == 79
    assert payload["balance_diagnosis"]["technical_equivalence_pass"]
    assert not payload["balance_diagnosis"]["strict_all_covariates_below_0_10"]
    assert payload["inference_gate"]["decision"] == (
        "PROCEED_WITH_PRESPECIFIED_AGE_ADJUSTED_SENSITIVITY"
    )
    assert all(
        row["pass"]
        for row in payload["age_adjusted_sensitivity"]["comparison"]
    )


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


def test_ckks_secure_balance_and_weighted_rmst_match_plain_aggregates() -> None:
    config, root = load_experiment_config(EXPERIMENT_PATH)
    parameters, _ = load_ckks_parameters(CKKS_PATH)
    authority = CKKSKeyAuthority(parameters)
    server = CKKSCoxAggregationServer(authority.public_context_bytes)
    plain_clients = create_clients(config, root)
    clients = [
        CKKSFederatedCoxClient(
            client,
            public_context_bytes=authority.public_context_bytes,
            parameters=parameters,
        )
        for client in plain_clients
    ]

    plain_balance_messages = [client.balance_statistics() for client in plain_clients]
    multicategory_levels = {
        name: tuple(
            sorted(
                {
                    level
                    for message in plain_balance_messages
                    for group in ("0", "1")
                    for level in message["multicategory"][name][group]
                }
            )
        )
        for name in config["balance"]["multicategory"]
    }
    balance_layout = BalanceStatisticsLayout(
        continuous_names=tuple(config["balance"]["continuous"]),
        binary_names=tuple(config["balance"]["binary"]),
        multicategory_levels=multicategory_levels,
    )
    encrypted_balance, balance_telemetry = secure_aggregate_balance(
        clients,
        layout=balance_layout,
        server=server,
        authority=authority,
    )
    plain_smd = aggregate_balance_statistics(plain_balance_messages).sort_values(
        "variable"
    )
    encrypted_smd = aggregate_balance_statistics([encrypted_balance]).sort_values(
        "variable"
    )
    assert np.allclose(
        plain_smd["SMD_after_IPTW"],
        encrypted_smd["SMD_after_IPTW"],
        atol=1e-6,
        rtol=0,
    )
    assert balance_telemetry["encrypted_rounds"] == 1

    event_times = sorted({time for client in clients for time in client.event_times()})
    survival_layout = WeightedSurvivalStatisticsLayout(
        event_time_count=len(event_times),
        integer_rounding_tolerance=parameters.integer_rounding_tolerance,
    )
    encrypted_survival, survival_telemetry = secure_aggregate_weighted_survival(
        clients,
        event_times=event_times,
        layout=survival_layout,
        server=server,
        authority=authority,
    )
    for tau in (12.0, 18.0, 24.0):
        plain_rmst = aggregate_weighted_survival_statistics(
            [
                client.compute_weighted_survival_statistics(event_times)
                for client in plain_clients
            ],
            tau=tau,
        )
        encrypted_rmst = aggregate_weighted_survival_statistics(
            [encrypted_survival], tau=tau, numerical_tolerance=1e-6
        )
        assert np.allclose(
            plain_rmst["weighted_RMST"],
            encrypted_rmst["weighted_RMST"],
            atol=1e-6,
            rtol=0,
        )
    assert survival_telemetry["encrypted_rounds"] == 1
    assert not server.has_secret_key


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


def test_ckks_tie_aware_robust_meat_matches_plain_federated() -> None:
    config, root = load_experiment_config(EXPERIMENT_PATH)
    parameters, _ = load_ckks_parameters(CKKS_PATH)
    authority = CKKSKeyAuthority(parameters)
    server = CKKSCoxAggregationServer(authority.public_context_bytes)
    plain_clients = create_clients(config, root)
    encrypted_clients = [
        CKKSFederatedCoxClient(
            client,
            public_context_bytes=authority.public_context_bytes,
            parameters=parameters,
        )
        for client in plain_clients
    ]
    plain, _, _ = fit_federated_cox(
        plain_clients,
        max_iter=config["cox"]["max_iter"],
        tolerance=config["cox"]["tolerance"],
        robust=True,
        robust_tie_center_order=config["cox"]["robust_tie_center_order"],
        robust_method="efron_tie_aware",
    )
    encrypted, _, _ = fit_ckks_federated_cox(
        encrypted_clients,
        server=server,
        authority=authority,
        max_iter=config["cox"]["max_iter"],
        tolerance=1e-7,
        robust=True,
        robust_tie_center_order=config["cox"]["robust_tie_center_order"],
        robust_method="efron_tie_aware",
    )
    for key in ("beta", "HR", "SE", "CI_lower", "CI_upper", "P_value"):
        assert np.allclose(plain[key], encrypted[key], atol=1e-6, rtol=0)
    assert (
        encrypted["ckks"]["robust_broadcast_mode"]
        == "symmetric Efron tie-aware broadcast uses only decrypted global "
        "sums; local robust meat remains encrypted until secure aggregation"
    )
