"""Check LOM benchmark runs and rebuild the cost measures used in Table 3."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
STAGES = ("PS", "CDF", "Cox", "Robust", "Balance", "Survival")
INIT = "Initialization"
DIRECTIONS = ("clinic_to_coordinator", "coordinator_to_clinic")
RUN_METRICS = ("process_launch_and_input_ready_seconds", "setup_seconds", "online_wall_seconds",
               "init_messages", "init_frame_bytes", "online_messages", "online_frame_bytes",
               "clinic_upload_protected_bytes", "statistical_sum_rounds", "cdf_rounds",
               "cdf_online_wall_fraction", "cdf_online_frame_fraction",
               *(f"{period}_{direction}_{quantity}"
                 for period in ("init", "online") for direction in DIRECTIONS
                 for quantity in ("messages", "frame_bytes", "protected_bytes")))
STAGE_METRICS = ("rounds", "wall_seconds", "messages", "frame_bytes", "protected_bytes",
                 "client_protect_seconds_sum", "aggregation_seconds", "decode_seconds",
                 *(f"{direction}_{quantity}" for direction in DIRECTIONS
                   for quantity in ("messages", "frame_bytes", "protected_bytes")))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def describe(values):
    q1, median, q3 = values.quantile([.25, .5, .75])
    return dict(median=float(median), q1=float(q1), q3=float(q3),
                minimum=float(values.min()), maximum=float(values.max()))


def checked_runs(folder, repeats):
    runs = pd.read_csv(folder / "lom_runs.csv").set_index("run", verify_integrity=True)
    audits = json.loads((folder / "lom_acceptance.json").read_text(encoding="utf-8"))
    require(list(runs.index) == list(range(1, repeats + 1)) and
            [row["run"] for row in audits] == list(runs.index), "Incomplete or unordered runs")
    flags = ["all_S4_passed", "integers_exact", "critical_discrete_decisions_passed",
             "numeric_acceptance_passed", "tcp_send_receive_equal"]
    require(runs.backend.eq("fedbiomed_lom").all() and
            runs[flags].eq(True).all().all() and all(row["passed"] for row in audits),
            "Every run must pass the LOM numerical and transport checks")
    return runs


def summarize(measured, output, warmup=None, repeats=10, paper_cohort=False):
    runs = checked_runs(measured, repeats)
    if warmup is not None:
        require(warmup.resolve() != measured.resolve(), "Warm-up and measured directories must be separate")
        checked_runs(warmup, 1)
    paper = json.loads((ROOT / "expected_outputs/lom_table3.json").read_text(encoding="utf-8"))
    if paper_cohort:
        require(repeats == paper["recorded_runs"] and warmup is not None, "Table 3 uses a separate warm-up and ten runs")
        for column, target in (("n_total", 223), ("events_total", 79), ("n_adc", 140), ("n_chemo", 83),
                               ("online_messages", paper["online_application_frames"]),
                               ("clinic_upload_protected_bytes", paper["masked_upload_bytes"]),
                               ("statistical_sum_rounds", paper["online_rounds"]),
                               ("cdf_rounds", paper["cdf_rounds"])):
            require(runs[column].eq(target).all(), f"Table 3 invariant differs for {column}")

    stages = pd.read_csv(measured / "lom_stage_costs.csv").set_index(["run", "stage"], verify_integrity=True)
    ledger = pd.read_csv(measured / "lom_tcp_accounting.csv")
    require(set(stages.index) == {(r, stage) for r in runs.index for stage in (INIT, *STAGES)},
            "Missing or unexpected stage rows")
    require(set(ledger.run) == set(runs.index) and set(ledger.stage) == {INIT, *STAGES}
            and set(ledger.direction) == set(DIRECTIONS), "Unexpected ledger runs, stages or directions")
    counters = ("messages", "frame_bytes", "protected_bytes")
    per_stage = ledger.groupby(["run", "stage"])[list(counters)].sum()
    by_direction = ledger.groupby(["run", "stage", "direction"])[list(counters)].sum()
    for run_id, row in runs.iterrows():
        measured_stages = stages.loc[run_id]
        online = measured_stages.drop(index=INIT)
        require(np.isclose(online.wall_seconds.sum(), row.online_wall_seconds, atol=1e-9, rtol=0),
                f"Stage times did not reconcile on run {run_id}")
        for stage, stage_row in measured_stages.iterrows():
            for metric in counters:
                require(stage_row[metric] == per_stage.at[(run_id, stage), metric],
                        f"Stage ledger mismatch on run {run_id}, {stage}, {metric}")
                for direction in DIRECTIONS:
                    require(stage_row[f"{direction}_{metric}"] ==
                            by_direction.loc[(run_id, stage, direction), metric],
                            f"Stage direction mismatch on run {run_id}, {stage}, {direction}, {metric}")
        for period, data in (("init", measured_stages.loc[[INIT]]), ("online", online)):
            for field in (*counters, *(f"{d}_{m}" for d in DIRECTIONS for m in counters)):
                require(data[field].sum() == row[f"{period}_{field}"], f"Run ledger mismatch for {period}_{field}")
        require(online.rounds.sum() == row.statistical_sum_rounds and online.at["CDF", "rounds"] == row.cdf_rounds
                and online.clinic_to_coordinator_protected_bytes.sum() == row.clinic_upload_protected_bytes,
                f"Run aggregation counts did not reconcile on {run_id}")

    stage_rows = []
    for stage in STAGES:
        subset = stages.xs(stage, level="stage")
        layouts = set()
        for row in subset.itertuples():
            values = tuple(map(int, row.numeric_values_per_center.split("/")))
            encoded = tuple(map(int, row.encoded_values_per_center.split("/")))
            payload = tuple(8 * value for value in encoded)
            require(len(values) == len(payload) == row.rounds and
                    4 * sum(payload) == row.clinic_to_coordinator_protected_bytes,
                    f"Encoded payload count differs at {stage}")
            layouts.add((values, payload))
        if paper_cohort:
            target = paper["stages"][stage]
            values = tuple(target["values_per_center"])
            payload = tuple(target["masked_bytes_per_center"])
            rounds = target["rounds"]
            expand = lambda n: n[:1] + n[-1:] * (rounds - 1)
            require(layouts == {(expand(values), expand(payload))} and
                    subset.clinic_to_coordinator_protected_bytes.eq(target["all_center_masked_bytes"]).all(),
                    f"Table 3 stage layout differs at {stage}")
        record = {"stage": stage, "formal_runs": repeats, "observed_layouts": len(layouts)}
        if len(layouts) == 1:
            values, payload = next(iter(layouts))
            record.update(values_per_center_each_round="/".join(map(str, values)),
                          masked_bytes_per_center_each_round="/".join(map(str, payload)))
        for field in STAGE_METRICS:
            record.update({f"{field}_{key}": value for key, value in describe(subset[field]).items()})
        stage_rows.append(record)

    report = {"measured_runs": repeats, "separate_warmup_verified": warmup is not None,
              "paper_cohort_structure_verified": paper_cohort,
              "rerun": {field: describe(runs[field]) for field in RUN_METRICS},
              "published_reference": paper}
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stage_rows).to_csv(output / "table3_stage_costs.csv", index=False)
    (output / "table3_cost_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Summarized {repeats} accepted runs. Median online wall time: "
          f"{report['rerun']['online_wall_seconds']['median']:.3f} s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--warmup", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--paper-cohort", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.output.resolve() in {path.resolve() for path in (args.measured, args.warmup) if path}:
        parser.error("--output must be separate from measurement inputs")
    summarize(args.measured, args.output, args.warmup, args.repeats, args.paper_cohort)
