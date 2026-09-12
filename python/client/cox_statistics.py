"""Local sufficient statistics for plain federated weighted Cox."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from client.data_loader import load_center_data
from client.iptw import (
    compute_local_balance_statistics,
    summarize_precomputed_iptw,
)
from client.time_protocol import canonicalize_months, months_to_ticks, ticks_to_months


@dataclass(frozen=True)
class LocalCoxStatistics:
    center_id: str
    beta: list[float]
    covariates: list[str]
    event_times: list[float]
    sample_size: int
    event_count: int
    treatment_counts: dict[str, int]
    s0: list[float]
    s1: list[list[float]]
    s2: list[list[list[float]]]
    e0: list[float]
    e1: list[list[float]]
    death_counts: list[int]
    tie_s0: list[float]
    tie_s1: list[list[float]]
    tie_s2: list[list[list[float]]]
    censor_s0: list[float]
    censor_s1: list[list[float]]


@dataclass(frozen=True)
class LocalRobustStatistics:
    center_id: str
    sample_size: int
    meat_matrix: list[list[float]]


@dataclass(frozen=True)
class LocalSurvivalStatistics:
    center_id: str
    event_times: list[float]
    group_at_risk: dict[str, list[int]]
    group_events: dict[str, list[int]]
    group_sample_size: dict[str, int]
    group_event_count: dict[str, int]


@dataclass(frozen=True)
class LocalWeightedSurvivalStatistics:
    """Aggregate-only weighted risk-set statistics for adjusted KM/RMST."""

    center_id: str
    event_times: list[float]
    group_weighted_at_risk: dict[str, list[float]]
    group_weighted_at_risk_squared: dict[str, list[float]]
    group_weighted_events: dict[str, list[float]]
    group_sample_size: dict[str, int]
    group_event_count: dict[str, int]


@dataclass(frozen=True)
class RobustVarianceBroadcast:
    event_times: list[float]
    covariates: list[str]
    cumulative_before_a0: list[float]
    cumulative_before_a1: list[list[float]]
    cumulative_final_a0: list[float]
    cumulative_final_a1: list[list[float]]
    cumulative_after_by_center: dict[str, dict[str, list]]
    event_mean_by_center: dict[str, list[list[float] | None]]


@dataclass(frozen=True)
class TieAwareRobustVarianceBroadcast:
    """Center-invariant Efron score-residual coefficients for tied events."""

    event_times: list[float]
    covariates: list[str]
    full_risk_h0: list[float]
    full_risk_h1: list[list[float]]
    tied_death_h0: list[float]
    tied_death_h1: list[list[float]]
    tied_event_mean: list[list[float]]


class PlainFederatedCoxClient:
    """A local client that owns one center DataFrame.

    Public methods return aggregate message objects only. The server does not
    receive or inspect ``_data``.
    """

    def __init__(
        self,
        center_id: str,
        data: pd.DataFrame,
        *,
        columns: Mapping[str, str],
        covariates: Sequence[str],
        balance_config: Mapping[str, Any],
    ) -> None:
        self.center_id = center_id
        self._data = data.copy()
        self.columns = dict(columns)
        self.covariates = list(covariates)
        self.balance_config = dict(balance_config)

        time_col = self.columns["time"]
        canonical_time = canonicalize_months(
            pd.to_numeric(self._data[time_col], errors="raise").to_numpy(dtype=float)
        )
        self._data[time_col] = canonical_time

        missing_covariates = [c for c in self.covariates if c not in self._data.columns]
        if missing_covariates:
            raise ValueError(f"{center_id}: missing Cox covariates {missing_covariates}.")

    def event_times(self) -> list[float]:
        time_col = self.columns["time"]
        event_col = self.columns["event"]
        times = self._data.loc[self._data[event_col].eq(1), time_col]
        event_ticks = np.unique(
            months_to_ticks(pd.to_numeric(times, errors="raise").to_numpy(dtype=float))
        )
        return ticks_to_months(event_ticks).tolist()

    def summary(self) -> dict[str, int | str]:
        event_col = self.columns["event"]
        treatment_col = self.columns["treatment_numeric"]
        patient_col = self.columns["patient_id"]
        return {
            "center_id": self.center_id,
            "n": int(len(self._data)),
            "events": int(self._data[event_col].sum()),
            "n_adc": int(self._data[treatment_col].eq(1).sum()),
            "n_chemo": int(self._data[treatment_col].eq(0).sum()),
            "unique_patient_ids": int(self._data[patient_col].nunique()),
        }

    def weight_summary(self) -> dict[str, float | int | str]:
        return summarize_precomputed_iptw(
            self.center_id, self._data, self.columns["weight"]
        )

    def balance_statistics(self) -> dict[str, Any]:
        return compute_local_balance_statistics(
            self.center_id,
            self._data,
            treatment_col=self.columns["treatment_numeric"],
            weight_col=self.columns["weight"],
            balance_config=self.balance_config,
        )

    def compute_statistics(
        self, beta: Sequence[float], event_time_grid: Sequence[float]
    ) -> LocalCoxStatistics:
        beta_array = np.asarray(beta, dtype=float)
        event_ticks = months_to_ticks(event_time_grid)
        event_times = ticks_to_months(event_ticks)
        if beta_array.shape != (len(self.covariates),):
            raise ValueError(
                f"{self.center_id}: beta shape {beta_array.shape} does not match "
                f"{len(self.covariates)} covariates."
            )

        data = self._data
        x = data[self.covariates].to_numpy(dtype=float)
        time_ticks = months_to_ticks(
            data[self.columns["time"]].to_numpy(dtype=float)
        )
        event = data[self.columns["event"]].to_numpy(dtype=int)
        weights = data[self.columns["weight"]].to_numpy(dtype=float)
        score = weights * np.exp(x @ beta_array)
        p = x.shape[1]
        n_times = len(event_times)

        s0 = np.zeros(n_times)
        s1 = np.zeros((n_times, p))
        s2 = np.zeros((n_times, p, p))
        e0 = np.zeros(n_times)
        e1 = np.zeros((n_times, p))
        death_counts = np.zeros(n_times, dtype=int)
        tie_s0 = np.zeros(n_times)
        tie_s1 = np.zeros((n_times, p))
        tie_s2 = np.zeros((n_times, p, p))
        censor_s0 = np.zeros(n_times)
        censor_s1 = np.zeros((n_times, p))

        for index, event_tick in enumerate(event_ticks):
            risk = time_ticks >= event_tick
            deaths = (time_ticks == event_tick) & (event == 1)
            censored = (time_ticks == event_tick) & (event == 0)

            risk_score = score[risk]
            risk_x = x[risk]
            s0[index] = risk_score.sum()
            s1[index] = np.einsum("i,ij->j", risk_score, risk_x)
            s2[index] = np.einsum("i,ij,ik->jk", risk_score, risk_x, risk_x)

            death_weights = weights[deaths]
            death_x = x[deaths]
            e0[index] = death_weights.sum()
            if death_weights.size:
                e1[index] = np.einsum("i,ij->j", death_weights, death_x)
            death_counts[index] = int(deaths.sum())

            death_score = score[deaths]
            tie_s0[index] = death_score.sum()
            if death_score.size:
                tie_s1[index] = np.einsum("i,ij->j", death_score, death_x)
                tie_s2[index] = np.einsum(
                    "i,ij,ik->jk", death_score, death_x, death_x
                )

            censored_score = score[censored]
            censored_x = x[censored]
            censor_s0[index] = censored_score.sum()
            if censored_score.size:
                censor_s1[index] = np.einsum(
                    "i,ij->j", censored_score, censored_x
                )

        treatment = data[self.columns["treatment_numeric"]].astype(int)
        return LocalCoxStatistics(
            center_id=self.center_id,
            beta=beta_array.tolist(),
            covariates=list(self.covariates),
            event_times=event_times.tolist(),
            sample_size=int(len(data)),
            event_count=int(event.sum()),
            treatment_counts={
                "0": int(treatment.eq(0).sum()),
                "1": int(treatment.eq(1).sum()),
            },
            s0=s0.tolist(),
            s1=s1.tolist(),
            s2=s2.tolist(),
            e0=e0.tolist(),
            e1=e1.tolist(),
            death_counts=death_counts.tolist(),
            tie_s0=tie_s0.tolist(),
            tie_s1=tie_s1.tolist(),
            tie_s2=tie_s2.tolist(),
            censor_s0=censor_s0.tolist(),
            censor_s1=censor_s1.tolist(),
        )

    def compute_robust_statistics(
        self, beta: Sequence[float], broadcast: RobustVarianceBroadcast
    ) -> LocalRobustStatistics:
        """Return the center-level sandwich "meat" matrix.

        This matches lifelines 0.30.3's score-residual implementation while
        keeping row-level residuals local. Exact lifelines tie ordering requires
        at most one death per center at any tied event time; the server checks
        that condition before creating the broadcast.
        """
        beta_array = np.asarray(beta, dtype=float)
        event_ticks = months_to_ticks(broadcast.event_times)
        p = len(self.covariates)
        if beta_array.shape != (p,):
            raise ValueError("Robust beta dimension mismatch.")

        before_a0 = np.asarray(broadcast.cumulative_before_a0, dtype=float)
        before_a1 = np.asarray(broadcast.cumulative_before_a1, dtype=float)
        final_a0 = np.asarray(broadcast.cumulative_final_a0, dtype=float)
        final_a1 = np.asarray(broadcast.cumulative_final_a1, dtype=float)
        center_after = broadcast.cumulative_after_by_center[self.center_id]
        after_a0 = np.asarray(center_after["a0"], dtype=float)
        after_a1 = np.asarray(center_after["a1"], dtype=float)
        event_means_raw = broadcast.event_mean_by_center[self.center_id]

        x_values = self._data[self.covariates].to_numpy(dtype=float)
        time_ticks = months_to_ticks(
            self._data[self.columns["time"]].to_numpy(dtype=float)
        )
        events = self._data[self.columns["event"]].to_numpy(dtype=int)
        weights = self._data[self.columns["weight"]].to_numpy(dtype=float)
        meat = np.zeros((p, p))

        for x, time_tick, event, weight in zip(
            x_values, time_ticks, events, weights
        ):
            if event:
                event_index = int(np.searchsorted(event_ticks, time_tick, side="left"))
                if (
                    event_index >= len(event_ticks)
                    or event_ticks[event_index] != time_tick
                    or event_means_raw[event_index] is None
                ):
                    raise ValueError(
                        f"{self.center_id}: missing robust broadcast for event tick {time_tick}."
                    )
                a0 = after_a0[event_index]
                a1 = after_a1[event_index]
                event_mean = np.asarray(event_means_raw[event_index], dtype=float)
            else:
                previous_index = int(
                    np.searchsorted(event_ticks, time_tick, side="left") - 1
                )
                if previous_index < 0:
                    a0 = 0.0
                    a1 = np.zeros(p)
                else:
                    a0 = final_a0[previous_index]
                    a1 = final_a1[previous_index]
                event_mean = np.zeros(p)

            partial_hazard = float(np.exp(x @ beta_array))
            score_residual = weight * (
                -partial_hazard * (x * a0 - a1)
                + event * (x - event_mean)
            )
            meat += np.outer(score_residual, score_residual)

        return LocalRobustStatistics(
            center_id=self.center_id,
            sample_size=int(len(self._data)),
            meat_matrix=meat.tolist(),
        )

    def compute_tie_aware_robust_statistics(
        self,
        beta: Sequence[float],
        broadcast: TieAwareRobustVarianceBroadcast,
    ) -> LocalRobustStatistics:
        """Return a symmetric Efron tie-aware Lin-Wei/Binder meat matrix.

        Unlike lifelines 0.30.3's row-order score residual approximation, this
        representation treats every member of an Efron tied-death set
        symmetrically and requires global aggregate risk-set moments only.
        """
        beta_array = np.asarray(beta, dtype=float)
        event_ticks = months_to_ticks(broadcast.event_times)
        p = len(self.covariates)
        if beta_array.shape != (p,):
            raise ValueError("Tie-aware robust beta dimension mismatch.")
        if list(broadcast.covariates) != self.covariates:
            raise ValueError("Tie-aware robust covariate order mismatch.")

        full_h0 = np.asarray(broadcast.full_risk_h0, dtype=float)
        full_h1 = np.asarray(broadcast.full_risk_h1, dtype=float)
        death_h0 = np.asarray(broadcast.tied_death_h0, dtype=float)
        death_h1 = np.asarray(broadcast.tied_death_h1, dtype=float)
        event_mean = np.asarray(broadcast.tied_event_mean, dtype=float)
        if full_h0.shape != (len(event_ticks),):
            raise ValueError("Tie-aware robust h0 shape mismatch.")
        if full_h1.shape != (len(event_ticks), p):
            raise ValueError("Tie-aware robust h1 shape mismatch.")
        cumulative_h0 = np.cumsum(full_h0)
        cumulative_h1 = np.cumsum(full_h1, axis=0)

        x_values = self._data[self.covariates].to_numpy(dtype=float)
        time_ticks = months_to_ticks(
            self._data[self.columns["time"]].to_numpy(dtype=float)
        )
        events = self._data[self.columns["event"]].to_numpy(dtype=int)
        weights = self._data[self.columns["weight"]].to_numpy(dtype=float)
        meat = np.zeros((p, p))

        for x, time_tick, event, weight in zip(
            x_values, time_ticks, events, weights
        ):
            last_index = int(
                np.searchsorted(event_ticks, time_tick, side="right") - 1
            )
            if last_index < 0:
                h0 = 0.0
                h1 = np.zeros(p)
            else:
                h0 = float(cumulative_h0[last_index])
                h1 = cumulative_h1[last_index].copy()

            death_mean = np.zeros(p)
            if event:
                event_index = int(np.searchsorted(event_ticks, time_tick, side="left"))
                if (
                    event_index >= len(event_ticks)
                    or event_ticks[event_index] != time_tick
                ):
                    raise ValueError(
                        f"{self.center_id}: missing tied event tick {time_tick}."
                    )
                h0 += float(death_h0[event_index] - full_h0[event_index])
                h1 += death_h1[event_index] - full_h1[event_index]
                death_mean = event_mean[event_index]

            partial_hazard = float(np.exp(x @ beta_array))
            score_residual = weight * (
                -partial_hazard * (x * h0 - h1)
                + event * (x - death_mean)
            )
            meat += np.outer(score_residual, score_residual)

        return LocalRobustStatistics(
            center_id=self.center_id,
            sample_size=int(len(self._data)),
            meat_matrix=meat.tolist(),
        )

    def compute_survival_statistics(
        self, event_time_grid: Sequence[float]
    ) -> LocalSurvivalStatistics:
        event_ticks = months_to_ticks(event_time_grid)
        event_times = ticks_to_months(event_ticks)
        time_ticks = months_to_ticks(
            self._data[self.columns["time"]].to_numpy(dtype=float)
        )
        event = self._data[self.columns["event"]].to_numpy(dtype=int)
        treatment = self._data[self.columns["treatment_numeric"]].to_numpy(dtype=int)

        at_risk: dict[str, list[int]] = {}
        events: dict[str, list[int]] = {}
        sample_size: dict[str, int] = {}
        event_count: dict[str, int] = {}
        for group in (0, 1):
            group_mask = treatment == group
            at_risk[str(group)] = [
                int(np.sum(group_mask & (time_ticks >= tick)))
                for tick in event_ticks
            ]
            events[str(group)] = [
                int(np.sum(group_mask & (time_ticks == tick) & (event == 1)))
                for tick in event_ticks
            ]
            sample_size[str(group)] = int(group_mask.sum())
            event_count[str(group)] = int(np.sum(group_mask & (event == 1)))

        return LocalSurvivalStatistics(
            center_id=self.center_id,
            event_times=event_times.tolist(),
            group_at_risk=at_risk,
            group_events=events,
            group_sample_size=sample_size,
            group_event_count=event_count,
        )

    def compute_weighted_survival_statistics(
        self, event_time_grid: Sequence[float]
    ) -> LocalWeightedSurvivalStatistics:
        """Return treatment-specific IPTW risk-set sums without patient rows."""
        event_ticks = months_to_ticks(event_time_grid)
        event_times = ticks_to_months(event_ticks)
        time_ticks = months_to_ticks(
            self._data[self.columns["time"]].to_numpy(dtype=float)
        )
        event = self._data[self.columns["event"]].to_numpy(dtype=int)
        treatment = self._data[self.columns["treatment_numeric"]].to_numpy(dtype=int)
        weights = self._data[self.columns["weight"]].to_numpy(dtype=float)

        weighted_at_risk: dict[str, list[float]] = {}
        weighted_at_risk_squared: dict[str, list[float]] = {}
        weighted_events: dict[str, list[float]] = {}
        sample_size: dict[str, int] = {}
        event_count: dict[str, int] = {}
        for group in (0, 1):
            group_mask = treatment == group
            weighted_at_risk[str(group)] = [
                float(weights[group_mask & (time_ticks >= tick)].sum())
                for tick in event_ticks
            ]
            weighted_at_risk_squared[str(group)] = [
                float(np.square(weights[group_mask & (time_ticks >= tick)]).sum())
                for tick in event_ticks
            ]
            weighted_events[str(group)] = [
                float(
                    weights[
                        group_mask & (time_ticks == tick) & (event == 1)
                    ].sum()
                )
                for tick in event_ticks
            ]
            sample_size[str(group)] = int(group_mask.sum())
            event_count[str(group)] = int(np.sum(group_mask & (event == 1)))

        return LocalWeightedSurvivalStatistics(
            center_id=self.center_id,
            event_times=event_times.tolist(),
            group_weighted_at_risk=weighted_at_risk,
            group_weighted_at_risk_squared=weighted_at_risk_squared,
            group_weighted_events=weighted_events,
            group_sample_size=sample_size,
            group_event_count=event_count,
        )


def create_client_from_csv(
    center_id: str,
    path: str | Path,
    *,
    columns: Mapping[str, str],
    treatment_coding: Mapping[str, int],
    covariates: Sequence[str],
    balance_config: Mapping[str, Any],
) -> PlainFederatedCoxClient:
    required = [
        columns["patient_id"],
        columns["center_id"],
        columns["treatment"],
        columns["time"],
        columns["event"],
        columns["weight"],
        *covariates,
        *balance_config.get("continuous", {}).values(),
        *(
            spec["column"]
            for spec in balance_config.get("binary", {}).values()
        ),
        *balance_config.get("multicategory", {}).values(),
    ]
    required = list(dict.fromkeys(required))
    data = load_center_data(
        center_id,
        path,
        required,
        column_map=columns,
        treatment_coding=treatment_coding,
    )
    return PlainFederatedCoxClient(
        center_id,
        data,
        columns=columns,
        covariates=covariates,
        balance_config=balance_config,
    )
