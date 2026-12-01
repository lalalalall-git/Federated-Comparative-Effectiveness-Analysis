"""Rebuild the revised manuscript Table 4 contrasts from Stage 3 results."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recompute_policy_contrasts import COLUMNS, recompute


def estimates(parquet):
    frame = pd.read_parquet(parquet)
    selected = frame.loc[frame.dataset_type.eq("validation") &
                         frame.strategy.isin(["P0_stratified_random", "P3_tiered_hybrid"])].copy()
    if selected.scenario_id.nunique() != 2160 or len(selected) != 2160 * 2 * 3:
        raise ValueError("Expected all 2,160 paired held-out scenarios at each of the three budgets")
    strata = ["error_domain", "affected_center", "error_rate", "mechanism"]
    # Fixed-width labels preserve the lexical stratum order in the published bootstrap.
    selected["stratum_id"] = selected.groupby(strata, sort=True).ngroup().map(lambda n: f"{n:03d}")
    return recompute(selected[COLUMNS], repetitions=2000, seed=65000001)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = estimates(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        result.to_csv(stream, index=False)
    print(f"Computed {len(result)} Table 4 estimates and intervals.")
