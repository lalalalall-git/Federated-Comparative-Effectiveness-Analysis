"""Fixed synthetic vectors. No clinical inputs are loaded by the RPC test."""
import numpy as np

LAYOUTS = {
    "propensity_iteration_1": 243,
    "secure_rank_iteration_1": 4,
    "cox_iteration_1": 37,       # 3 synthetic risk ticks, one covariate
    "tie_aware_robust_meat": 1,
    "weighted_balance": 58,
    "weighted_survival": 22,     # 3 synthetic risk ticks
}


def local_vector(center, size, count_slots):
    index = int(center[1:])
    vector = np.array([((-1) ** (j + index)) * (j + index * 3.0) / 32 for j in range(size)])
    for j in count_slots:
        vector[j] = (j + 1) * index
    return vector
