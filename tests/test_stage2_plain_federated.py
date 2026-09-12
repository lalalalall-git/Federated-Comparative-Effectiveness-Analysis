from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter

from client.cox_statistics import PlainFederatedCoxClient
from client.data_loader import CenterDataError, load_center_data
from client.iptw import estimate_local_iptw
from centralized.reference_runner import load_reference_metrics
from evaluation.compare_results import build_comparison_table
from evaluation.metrics import (
    aggregate_balance_statistics,
    aggregate_survival_statistics,
    load_experiment_config,
    resolve_project_path,
)
from server.federated_server import (
    aggregate_statistics,
    create_clients,
    efron_score_information,
    fit_federated_cox,
    model_result_table,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "experiment.yaml"


def test_center_counts_match_stage1_reference() -> None:
    config, root = load_experiment_config(CONFIG_PATH)
    clients = create_clients(config, root)
    summaries = [client.summary() for client in clients]
    assert sum(int(row["n"]) for row in summaries) == 223
    assert sum(int(row["events"]) for row in summaries) == 79
    assert sum(int(row["n_adc"]) for row in summaries) == 140
    assert sum(int(row["n_chemo"]) for row in summaries) == 83


def test_plain_federated_cox_matches_centralized_reference() -> None:
    config, root = load_experiment_config(CONFIG_PATH)
    clients = create_clients(config, root)
    result, _, aggregated = fit_federated_cox(
        clients,
        max_iter=int(config["cox"]["max_iter"]),
        tolerance=float(config["cox"]["tolerance"]),
        robust=bool(config["cox"]["robust_se"]),
        robust_tie_center_order=config["cox"]["robust_tie_center_order"],
    )
    model = model_result_table(result).iloc[0]
    survival = aggregate_survival_statistics(
        [
            client.compute_survival_statistics(aggregated.event_times.tolist())
            for client in clients
        ],
        tau=24.0,
    )
    smd = aggregate_balance_statistics(
        [client.balance_statistics() for client in clients]
    )
    federated = {
        "logHR": float(model["logHR"]),
        "HR": float(model["HR"]),
        "SE": float(model["SE"]),
        "CI_lower": float(model["CI_lower"]),
        "CI_upper": float(model["CI_upper"]),
        "P_value": float(model["P_value"]),
        "n_total": float(model["n_total"]),
        "events_total": float(model["events_total"]),
        "n_adc": float(model["n_adc"]),
        "n_chemo": float(model["n_chemo"]),
        "RMST_difference_24": float(
            survival["RMST_difference_ADC_minus_Chemo"].iloc[0]
        ),
        "max_SMD_after_IPTW": float(smd["SMD_after_IPTW"].max()),
    }
    reference = load_reference_metrics(
        resolve_project_path(root, config["paths"]["reference_output"]),
        analysis_name=config["cox"]["target_model"],
        variable=config["cox"]["covariates"][0],
    )
    comparison = build_comparison_table(
        reference,
        federated,
        tolerance=float(config["validation"]["strict_abs_diff"]),
    )
    assert result["converged"]
    assert bool(comparison["Pass"].all())
    assert np.isclose(federated["HR"], 0.556044734, atol=1e-9)


def test_server_source_does_not_read_patient_csv_or_client_dataframe() -> None:
    source = (ROOT / "python" / "server" / "federated_server.py").read_text(
        encoding="utf-8"
    )
    assert "read_csv" not in source
    assert "read_excel" not in source
    assert "._data" not in source


def test_client_statistics_shapes_s0_and_information() -> None:
    config, root = load_experiment_config(CONFIG_PATH)
    clients = create_clients(config, root)
    event_times = sorted(
        {
            event_time
            for client in clients
            for event_time in client.event_times()
        }
    )
    local = [client.compute_statistics([0.0], event_times) for client in clients]
    assert all(np.asarray(message.s0).shape == (len(event_times),) for message in local)
    assert all(np.asarray(message.s1).shape == (len(event_times), 1) for message in local)
    assert all(
        np.asarray(message.s2).shape == (len(event_times), 1, 1)
        for message in local
    )
    aggregated = aggregate_statistics(local)
    _, information, _ = efron_score_information(aggregated)
    assert np.all(aggregated.s0 > 0)
    assert information.shape == (1, 1)
    assert np.allclose(information, information.T, atol=1e-12, rtol=0)


def _synthetic_client(center_id: str, rows: list[dict]) -> PlainFederatedCoxClient:
    data = pd.DataFrame(rows)
    return PlainFederatedCoxClient(
        center_id,
        data,
        columns={
            "patient_id": "patient_id",
            "center_id": "center_id",
            "treatment": "treatment_group",
            "treatment_numeric": "trt_adc",
            "time": "bi_efs_time",
            "event": "bi_efs_event",
            "weight": "iptw",
        },
        covariates=["trt_adc"],
        balance_config={},
    )


def _pooled_beta(clients: list[PlainFederatedCoxClient]) -> float:
    pooled = pd.concat([client._data for client in clients], ignore_index=True)
    fitter = CoxPHFitter()
    fitter.fit(
        pooled[["bi_efs_time", "bi_efs_event", "trt_adc", "iptw"]],
        duration_col="bi_efs_time",
        event_col="bi_efs_event",
        weights_col="iptw",
        robust=False,
        formula="trt_adc",
        fit_options={"precision": 1e-13, "r_precision": 1e-13, "max_steps": 1000},
    )
    return float(fitter.params_.loc["trt_adc"])


def _synthetic_clients() -> list[PlainFederatedCoxClient]:
    return [
        _synthetic_client(
            "A",
            [
                {
                    "patient_id": "A1",
                    "center_id": "A",
                    "treatment_group": "Chemo-Immuno",
                    "trt_adc": 0,
                    "bi_efs_time": 2.0,
                    "bi_efs_event": 1,
                    "iptw": 1.0,
                },
                {
                    "patient_id": "A2",
                    "center_id": "A",
                    "treatment_group": "ADC-Immuno",
                    "trt_adc": 1,
                    "bi_efs_time": 7.0,
                    "bi_efs_event": 1,
                    "iptw": 1.0,
                },
                {
                    "patient_id": "A3",
                    "center_id": "A",
                    "treatment_group": "ADC-Immuno",
                    "trt_adc": 1,
                    "bi_efs_time": 11.0,
                    "bi_efs_event": 0,
                    "iptw": 1.0,
                },
            ],
        ),
        _synthetic_client(
            "B",
            [
                {
                    "patient_id": "B1",
                    "center_id": "B",
                    "treatment_group": "Chemo-Immuno",
                    "trt_adc": 0,
                    "bi_efs_time": 3.0,
                    "bi_efs_event": 1,
                    "iptw": 1.0,
                },
                {
                    "patient_id": "B2",
                    "center_id": "B",
                    "treatment_group": "ADC-Immuno",
                    "trt_adc": 1,
                    "bi_efs_time": 8.0,
                    "bi_efs_event": 1,
                    "iptw": 1.0,
                },
                {
                    "patient_id": "B3",
                    "center_id": "B",
                    "treatment_group": "Chemo-Immuno",
                    "trt_adc": 0,
                    "bi_efs_time": 12.0,
                    "bi_efs_event": 0,
                    "iptw": 1.0,
                },
            ],
        ),
    ]


def test_synthetic_federated_beta_matches_pooled_centralized() -> None:
    clients = _synthetic_clients()
    result, _, _ = fit_federated_cox(
        clients,
        max_iter=100,
        tolerance=1e-10,
        robust=False,
        robust_tie_center_order=["A", "B"],
    )
    assert result["converged"]
    assert np.isclose(result["beta"][0], _pooled_beta(clients), atol=1e-7, rtol=0)


def test_single_center_federated_beta_matches_centralized() -> None:
    client = _synthetic_client(
        "S",
        [
            {
                "patient_id": "S1",
                "center_id": "S",
                "treatment_group": "Chemo-Immuno",
                "trt_adc": 0,
                "bi_efs_time": 1.0,
                "bi_efs_event": 1,
                "iptw": 1.0,
            },
            {
                "patient_id": "S2",
                "center_id": "S",
                "treatment_group": "ADC-Immuno",
                "trt_adc": 1,
                "bi_efs_time": 4.0,
                "bi_efs_event": 1,
                "iptw": 1.0,
            },
            {
                "patient_id": "S3",
                "center_id": "S",
                "treatment_group": "Chemo-Immuno",
                "trt_adc": 0,
                "bi_efs_time": 5.0,
                "bi_efs_event": 0,
                "iptw": 1.0,
            },
            {
                "patient_id": "S4",
                "center_id": "S",
                "treatment_group": "ADC-Immuno",
                "trt_adc": 1,
                "bi_efs_time": 7.0,
                "bi_efs_event": 0,
                "iptw": 1.0,
            },
        ],
    )
    result, _, _ = fit_federated_cox(
        [client],
        max_iter=100,
        tolerance=1e-10,
        robust=False,
        robust_tie_center_order=["S"],
    )
    assert result["converged"]
    assert np.isclose(result["beta"][0], _pooled_beta([client]), atol=1e-7, rtol=0)


def test_center_order_permutation_does_not_change_result() -> None:
    config, root = load_experiment_config(CONFIG_PATH)
    clients = create_clients(config, root)
    kwargs = {
        "max_iter": int(config["cox"]["max_iter"]),
        "tolerance": float(config["cox"]["tolerance"]),
        "robust": bool(config["cox"]["robust_se"]),
        "robust_tie_center_order": config["cox"]["robust_tie_center_order"],
    }
    forward, _, _ = fit_federated_cox(clients, **kwargs)
    reverse, _, _ = fit_federated_cox(list(reversed(clients)), **kwargs)
    for key in ("beta", "HR", "SE", "CI_lower", "CI_upper", "P_value"):
        assert np.allclose(forward[key], reverse[key], atol=1e-12, rtol=0)


def test_tie_aware_robust_variance_handles_multiple_local_tied_deaths() -> None:
    clients = [
        _synthetic_client(
            "A",
            [
                {
                    "patient_id": "A1",
                    "center_id": "A",
                    "treatment_group": "Chemo-Immuno",
                    "trt_adc": 0,
                    "bi_efs_time": 2.0,
                    "bi_efs_event": 1,
                    "iptw": 0.9,
                },
                {
                    "patient_id": "A2",
                    "center_id": "A",
                    "treatment_group": "ADC-Immuno",
                    "trt_adc": 1,
                    "bi_efs_time": 2.0,
                    "bi_efs_event": 1,
                    "iptw": 1.2,
                },
                {
                    "patient_id": "A3",
                    "center_id": "A",
                    "treatment_group": "ADC-Immuno",
                    "trt_adc": 1,
                    "bi_efs_time": 8.0,
                    "bi_efs_event": 0,
                    "iptw": 1.1,
                },
            ],
        ),
        _synthetic_client(
            "B",
            [
                {
                    "patient_id": "B1",
                    "center_id": "B",
                    "treatment_group": "Chemo-Immuno",
                    "trt_adc": 0,
                    "bi_efs_time": 2.0,
                    "bi_efs_event": 0,
                    "iptw": 1.0,
                },
                {
                    "patient_id": "B2",
                    "center_id": "B",
                    "treatment_group": "Chemo-Immuno",
                    "trt_adc": 0,
                    "bi_efs_time": 5.0,
                    "bi_efs_event": 1,
                    "iptw": 1.3,
                },
                {
                    "patient_id": "B3",
                    "center_id": "B",
                    "treatment_group": "ADC-Immuno",
                    "trt_adc": 1,
                    "bi_efs_time": 9.0,
                    "bi_efs_event": 0,
                    "iptw": 0.8,
                },
            ],
        ),
    ]
    kwargs = {
        "max_iter": 100,
        "tolerance": 1e-10,
        "robust": True,
        "robust_tie_center_order": ["A", "B"],
        "robust_method": "efron_tie_aware",
    }
    split, _, _ = fit_federated_cox(clients, **kwargs)

    pooled_frame = pd.concat(
        [client._data for client in clients], ignore_index=True
    ).assign(center_id="P")
    pooled_client = PlainFederatedCoxClient(
        "P",
        pooled_frame,
        columns=clients[0].columns,
        covariates=["trt_adc"],
        balance_config={},
    )
    pooled, _, _ = fit_federated_cox(
        [pooled_client],
        max_iter=100,
        tolerance=1e-10,
        robust=True,
        robust_tie_center_order=["P"],
        robust_method="efron_tie_aware",
    )
    for key in ("beta", "HR", "SE", "CI_lower", "CI_upper", "P_value"):
        assert np.allclose(split[key], pooled[key], atol=1e-12, rtol=0)
    assert split["robust_method"] == "efron_tie_aware"

    with pytest.raises(ValueError, match="at most one death per center"):
        fit_federated_cox(
            clients,
            max_iter=100,
            tolerance=1e-10,
            robust=True,
            robust_tie_center_order=["A", "B"],
            robust_method="lifelines_compatible",
        )


def test_tie_aware_baseline_preserves_reference_inference() -> None:
    config, root = load_experiment_config(CONFIG_PATH)
    clients = create_clients(config, root)
    kwargs = {
        "max_iter": int(config["cox"]["max_iter"]),
        "tolerance": float(config["cox"]["tolerance"]),
        "robust": True,
        "robust_tie_center_order": config["cox"]["robust_tie_center_order"],
    }
    reference_compatible, _, _ = fit_federated_cox(clients, **kwargs)
    tie_aware, _, _ = fit_federated_cox(
        clients, robust_method="efron_tie_aware", **kwargs
    )
    assert np.isclose(
        tie_aware["SE"][0], reference_compatible["SE"][0], atol=2e-6, rtol=0
    )
    assert np.isclose(
        tie_aware["P_value"][0],
        reference_compatible["P_value"][0],
        atol=1e-6,
        rtol=0,
    )
    assert tie_aware["CI_upper"][0] < 1.0
    assert tie_aware["P_value"][0] < 0.05


def test_tie_aware_patient_row_order_does_not_change_result() -> None:
    config, root = load_experiment_config(CONFIG_PATH)
    original_clients = create_clients(config, root)
    shuffled_clients = [
        PlainFederatedCoxClient(
            client.center_id,
            client._data.sample(frac=1.0, random_state=700 + index).reset_index(
                drop=True
            ),
            columns=client.columns,
            covariates=client.covariates,
            balance_config=client.balance_config,
        )
        for index, client in enumerate(original_clients)
    ]
    kwargs = {
        "max_iter": int(config["cox"]["max_iter"]),
        "tolerance": float(config["cox"]["tolerance"]),
        "robust": True,
        "robust_tie_center_order": config["cox"]["robust_tie_center_order"],
        "robust_method": "efron_tie_aware",
    }
    original, _, _ = fit_federated_cox(original_clients, **kwargs)
    shuffled, _, _ = fit_federated_cox(shuffled_clients, **kwargs)
    for key in ("beta", "HR", "SE", "CI_lower", "CI_upper", "P_value"):
        assert np.allclose(original[key], shuffled[key], atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("time_value", "event_value"),
    [(0.0, 1), (1.0, 0.5)],
)
def test_loader_rejects_nonpositive_time_and_nonbinary_event(
    tmp_path: Path, time_value: float, event_value: float
) -> None:
    path = tmp_path / "center_X.csv"
    pd.DataFrame(
        [
            {
                "patient_id": "X1",
                "center_id": "X",
                "treatment_group": "ADC-Immuno",
                "bi_efs_time": time_value,
                "bi_efs_event": event_value,
                "iptw": 1.0,
            }
        ]
    ).to_csv(path, index=False)
    with pytest.raises(CenterDataError):
        load_center_data(
            "X",
            path,
            [
                "patient_id",
                "center_id",
                "treatment_group",
                "bi_efs_time",
                "bi_efs_event",
                "iptw",
            ],
            column_map={
                "patient_id": "patient_id",
                "center_id": "center_id",
                "treatment": "treatment_group",
                "treatment_numeric": "trt_adc",
                "time": "bi_efs_time",
                "event": "bi_efs_event",
                "weight": "iptw",
            },
            treatment_coding={"Chemo-Immuno": 0, "ADC-Immuno": 1},
        )


def test_local_iptw_is_positive_truncated_and_does_not_mutate_input() -> None:
    config, root = load_experiment_config(CONFIG_PATH)
    path = resolve_project_path(root, config["paths"]["center_files"]["C1"])
    original = pd.read_csv(path, encoding="utf-8-sig")
    before_columns = original.columns.tolist()
    weighted, diagnostics = estimate_local_iptw(original)
    assert original.columns.tolist() == before_columns
    assert "iptw_local" not in original
    assert np.isfinite(weighted["iptw_local"]).all()
    assert (weighted["iptw_local"] > 0).all()
    assert weighted["iptw_local"].min() >= diagnostics["weight_q01"]
    assert weighted["iptw_local"].max() <= diagnostics["weight_q99"]
    assert diagnostics["weight_scope"] == "center-local"
