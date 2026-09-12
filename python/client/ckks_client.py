"""CKKS client adapter for federated weighted Cox sufficient statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from client.cox_statistics import (
    LocalCoxStatistics,
    LocalWeightedSurvivalStatistics,
    PlainFederatedCoxClient,
    RobustVarianceBroadcast,
    TieAwareRobustVarianceBroadcast,
)
from crypto.ckks import (
    CKKSParameters,
    EncryptedVectorMessage,
    encrypt_vector,
    load_public_context,
)


@dataclass(frozen=True)
class CoxStatisticsLayout:
    """Deterministic dense packing for one local Cox statistics message."""

    event_time_count: int
    covariate_count: int
    integer_rounding_tolerance: float

    @property
    def vector_length(self) -> int:
        m = self.event_time_count
        p = self.covariate_count
        return 4 + 5 * m + 4 * m * p + 2 * m * p * p

    def pack(self, message: LocalCoxStatistics) -> np.ndarray:
        m = self.event_time_count
        p = self.covariate_count
        expected_shapes = {
            "s0": (m,),
            "s1": (m, p),
            "s2": (m, p, p),
            "e0": (m,),
            "e1": (m, p),
            "death_counts": (m,),
            "tie_s0": (m,),
            "tie_s1": (m, p),
            "tie_s2": (m, p, p),
            "censor_s0": (m,),
            "censor_s1": (m, p),
        }
        arrays: dict[str, np.ndarray] = {}
        for name, shape in expected_shapes.items():
            value = np.asarray(getattr(message, name), dtype=float)
            if value.shape != shape:
                raise ValueError(
                    f"{message.center_id}: {name} shape {value.shape} != {shape}."
                )
            arrays[name] = value
        vector = np.concatenate(
            [
                np.asarray(
                    [
                        message.sample_size,
                        message.event_count,
                        message.treatment_counts["0"],
                        message.treatment_counts["1"],
                    ],
                    dtype=float,
                ),
                *(arrays[name].reshape(-1) for name in expected_shapes),
            ]
        )
        if len(vector) != self.vector_length:
            raise AssertionError("Internal Cox statistics packing length mismatch.")
        return vector

    def unpack_local(
        self,
        vector: Sequence[float] | np.ndarray,
        *,
        center_id: str,
        beta: Sequence[float],
        covariates: Sequence[str],
        event_times: Sequence[float],
    ) -> LocalCoxStatistics:
        values = np.asarray(vector, dtype=float).reshape(-1)
        if len(values) != self.vector_length:
            raise ValueError(
                f"Packed Cox vector length {len(values)} != {self.vector_length}."
            )
        m = self.event_time_count
        p = self.covariate_count
        offset = 0

        def take(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal offset
            size = int(np.prod(shape))
            result = values[offset : offset + size].reshape(shape)
            offset += size
            return result

        integer_header_raw = take((4,))
        integer_header = np.rint(integer_header_raw).astype(int)
        header_error = float(np.max(np.abs(integer_header_raw - integer_header)))
        if header_error > self.integer_rounding_tolerance:
            raise ValueError(
                f"CKKS integer header error {header_error:.3e} exceeds tolerance."
            )
        s0 = take((m,))
        s1 = take((m, p))
        s2 = take((m, p, p))
        e0 = take((m,))
        e1 = take((m, p))
        death_counts_raw = take((m,))
        death_counts = np.rint(death_counts_raw).astype(int)
        death_error = float(np.max(np.abs(death_counts_raw - death_counts)))
        if death_error > self.integer_rounding_tolerance:
            raise ValueError(
                f"CKKS death-count error {death_error:.3e} exceeds tolerance."
            )
        tie_s0 = take((m,))
        tie_s1 = take((m, p))
        tie_s2 = take((m, p, p))
        censor_s0 = take((m,))
        censor_s1 = take((m, p))
        if offset != len(values):
            raise AssertionError("Internal Cox statistics unpacking length mismatch.")
        if integer_header[1] != int(death_counts.sum()):
            raise ValueError("Decrypted event count does not equal summed death counts.")
        return LocalCoxStatistics(
            center_id=center_id,
            beta=list(map(float, beta)),
            covariates=list(covariates),
            event_times=list(map(float, event_times)),
            sample_size=int(integer_header[0]),
            event_count=int(integer_header[1]),
            treatment_counts={
                "0": int(integer_header[2]),
                "1": int(integer_header[3]),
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


@dataclass(frozen=True)
class BalanceStatisticsLayout:
    """Deterministic packing for weighted SMD moments and category counts."""

    continuous_names: tuple[str, ...]
    binary_names: tuple[str, ...]
    multicategory_levels: Mapping[str, tuple[str, ...]]

    @property
    def vector_length(self) -> int:
        continuous = len(self.continuous_names) * 2 * 3
        binary = len(self.binary_names) * 2 * 2
        multicategory = (
            sum(len(levels) for levels in self.multicategory_levels.values()) * 2
        )
        return continuous + binary + multicategory

    def pack(self, summary: Mapping[str, Any]) -> np.ndarray:
        values: list[float] = []
        for name in self.continuous_names:
            for group in ("0", "1"):
                moments = summary["continuous"][name][group]
                values.extend(
                    float(moments[key]) for key in ("sum_w", "sum_wx", "sum_wx2")
                )
        for name in self.binary_names:
            for group in ("0", "1"):
                moments = summary["binary"][name][group]
                values.extend(
                    float(moments[key]) for key in ("sum_w", "sum_w_positive")
                )
        for name, levels in self.multicategory_levels.items():
            for group in ("0", "1"):
                counts = summary["multicategory"][name][group]
                values.extend(float(counts.get(level, 0.0)) for level in levels)
        vector = np.asarray(values, dtype=float)
        if len(vector) != self.vector_length:
            raise AssertionError("Internal balance-statistics packing mismatch.")
        return vector

    def unpack_aggregate(
        self, vector: Sequence[float] | np.ndarray
    ) -> dict[str, Any]:
        values = np.asarray(vector, dtype=float).reshape(-1)
        if len(values) != self.vector_length:
            raise ValueError("Packed balance vector length mismatch.")
        offset = 0
        output: dict[str, Any] = {
            "center_id": "SECURE_SUM",
            "continuous": {},
            "binary": {},
            "multicategory": {},
        }

        def take() -> float:
            nonlocal offset
            result = float(values[offset])
            offset += 1
            return result

        for name in self.continuous_names:
            output["continuous"][name] = {}
            for group in ("0", "1"):
                output["continuous"][name][group] = {
                    key: take() for key in ("sum_w", "sum_wx", "sum_wx2")
                }
        for name in self.binary_names:
            output["binary"][name] = {}
            for group in ("0", "1"):
                output["binary"][name][group] = {
                    key: take() for key in ("sum_w", "sum_w_positive")
                }
        for name, levels in self.multicategory_levels.items():
            output["multicategory"][name] = {}
            for group in ("0", "1"):
                output["multicategory"][name][group] = {
                    level: take() for level in levels
                }
        if offset != len(values):
            raise AssertionError("Internal balance-statistics unpacking mismatch.")
        return output


@dataclass(frozen=True)
class WeightedSurvivalStatisticsLayout:
    """Packing for adjusted KM/RMST risk-set sums."""

    event_time_count: int
    integer_rounding_tolerance: float

    @property
    def vector_length(self) -> int:
        return 4 + 6 * self.event_time_count

    def pack(self, summary: LocalWeightedSurvivalStatistics) -> np.ndarray:
        fields: list[np.ndarray] = [
            np.asarray(
                [
                    summary.group_sample_size["0"],
                    summary.group_event_count["0"],
                    summary.group_sample_size["1"],
                    summary.group_event_count["1"],
                ],
                dtype=float,
            )
        ]
        for group in ("0", "1"):
            fields.extend(
                [
                    np.asarray(summary.group_weighted_at_risk[group], dtype=float),
                    np.asarray(
                        summary.group_weighted_at_risk_squared[group], dtype=float
                    ),
                    np.asarray(summary.group_weighted_events[group], dtype=float),
                ]
            )
        if any(
            field.shape != (self.event_time_count,)
            for field in fields[1:]
        ):
            raise ValueError("Weighted survival field shape mismatch.")
        vector = np.concatenate(fields)
        if len(vector) != self.vector_length:
            raise AssertionError("Internal weighted-survival packing mismatch.")
        return vector

    def unpack_aggregate(
        self,
        vector: Sequence[float] | np.ndarray,
        *,
        event_times: Sequence[float],
    ) -> LocalWeightedSurvivalStatistics:
        values = np.asarray(vector, dtype=float).reshape(-1)
        if len(values) != self.vector_length:
            raise ValueError("Packed weighted-survival vector length mismatch.")
        if len(event_times) != self.event_time_count:
            raise ValueError("Weighted-survival event-time count mismatch.")
        header_raw = values[:4]
        header = np.rint(header_raw).astype(int)
        if float(np.max(np.abs(header_raw - header))) > self.integer_rounding_tolerance:
            raise ValueError("CKKS weighted-survival integer header exceeds tolerance.")
        offset = 4
        risk: dict[str, list[float]] = {}
        risk_sq: dict[str, list[float]] = {}
        events: dict[str, list[float]] = {}
        for group in ("0", "1"):
            risk[group] = values[
                offset : offset + self.event_time_count
            ].tolist()
            offset += self.event_time_count
            risk_sq[group] = values[
                offset : offset + self.event_time_count
            ].tolist()
            offset += self.event_time_count
            events[group] = values[
                offset : offset + self.event_time_count
            ].tolist()
            offset += self.event_time_count
        return LocalWeightedSurvivalStatistics(
            center_id="SECURE_SUM",
            event_times=list(map(float, event_times)),
            group_weighted_at_risk=risk,
            group_weighted_at_risk_squared=risk_sq,
            group_weighted_events=events,
            group_sample_size={"0": int(header[0]), "1": int(header[2])},
            group_event_count={"0": int(header[1]), "1": int(header[3])},
        )


class CKKSFederatedCoxClient:
    """Keep patient rows local and emit serialized CKKS ciphertexts only."""

    def __init__(
        self,
        plain_client: PlainFederatedCoxClient,
        *,
        public_context_bytes: bytes,
        parameters: CKKSParameters,
    ) -> None:
        self._plain_client = plain_client
        self._public_context = load_public_context(public_context_bytes)
        self.parameters = parameters
        self.center_id = plain_client.center_id
        self.covariates = list(plain_client.covariates)

    def event_times(self) -> list[float]:
        return self._plain_client.event_times()

    def summary(self) -> dict[str, int | str]:
        return self._plain_client.summary()

    def weight_summary(self) -> dict[str, float | int | str]:
        return self._plain_client.weight_summary()

    def balance_statistics(self) -> dict:
        return self._plain_client.balance_statistics()

    def compute_survival_statistics(self, event_time_grid: Sequence[float]):
        return self._plain_client.compute_survival_statistics(event_time_grid)

    def compute_weighted_survival_statistics(
        self, event_time_grid: Sequence[float]
    ):
        return self._plain_client.compute_weighted_survival_statistics(event_time_grid)

    def compute_encrypted_balance_statistics(
        self,
        layout: BalanceStatisticsLayout,
        *,
        label: str,
    ) -> EncryptedVectorMessage:
        packed = layout.pack(self._plain_client.balance_statistics())
        return encrypt_vector(
            public_context=self._public_context,
            sender_id=self.center_id,
            label=label,
            values=packed,
            chunk_size=self.parameters.chunk_size,
        )

    def compute_encrypted_weighted_survival_statistics(
        self,
        event_time_grid: Sequence[float],
        layout: WeightedSurvivalStatisticsLayout,
        *,
        label: str,
    ) -> EncryptedVectorMessage:
        local = self._plain_client.compute_weighted_survival_statistics(
            event_time_grid
        )
        packed = layout.pack(local)
        return encrypt_vector(
            public_context=self._public_context,
            sender_id=self.center_id,
            label=label,
            values=packed,
            chunk_size=self.parameters.chunk_size,
        )

    def compute_encrypted_statistics(
        self,
        beta: Sequence[float],
        event_time_grid: Sequence[float],
        layout: CoxStatisticsLayout,
        *,
        label: str,
    ) -> EncryptedVectorMessage:
        local = self._plain_client.compute_statistics(beta, event_time_grid)
        packed = layout.pack(local)
        return encrypt_vector(
            public_context=self._public_context,
            sender_id=self.center_id,
            label=label,
            values=packed,
            chunk_size=self.parameters.chunk_size,
        )

    def compute_encrypted_robust_meat(
        self,
        beta: Sequence[float],
        broadcast: RobustVarianceBroadcast,
        *,
        label: str,
    ) -> EncryptedVectorMessage:
        local = self._plain_client.compute_robust_statistics(beta, broadcast)
        return encrypt_vector(
            public_context=self._public_context,
            sender_id=self.center_id,
            label=label,
            values=np.asarray(local.meat_matrix, dtype=float).reshape(-1),
            chunk_size=self.parameters.chunk_size,
        )

    def compute_encrypted_tie_aware_robust_meat(
        self,
        beta: Sequence[float],
        broadcast: TieAwareRobustVarianceBroadcast,
        *,
        label: str,
    ) -> EncryptedVectorMessage:
        """Encrypt the local symmetric Efron robust meat matrix."""
        local = self._plain_client.compute_tie_aware_robust_statistics(
            beta, broadcast
        )
        return encrypt_vector(
            public_context=self._public_context,
            sender_id=self.center_id,
            label=label,
            values=np.asarray(local.meat_matrix, dtype=float).reshape(-1),
            chunk_size=self.parameters.chunk_size,
        )
