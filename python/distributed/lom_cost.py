"""Launch actual TCP roles, audit numeric decisions, and reconcile frame accounting."""
from collections import Counter
import json
import os
from pathlib import Path
import secrets
import select
import statistics
import subprocess
import sys
import time
import traceback

from distributed.lom_worker import COORD, INIT, PHASES
from paper_settings import RMST, PS, PARAMS
from crypto import lom as u
from client.federated_iptw import build_reference_ps_design
from client.time_protocol import months_to_ticks, ticks_to_months
from paper_reference import (frames_from, validate_frozen_partitions, independent_s4, compare, inference, offered_weights)
import numpy as np
import pandas as pd
import tempfile


D = Path(__file__).resolve().parent


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)+"\n")


class RoleFailure(Exception):
    def __init__(self, role, operation, metadata):
        self.evidence = {"role": role, "operation": operation, **metadata}
        super().__init__(role, operation)


class Worker:
    def __init__(self, name):
        self.name = name
        self.proc = subprocess.Popen([sys.executable, "-B", "-m", "distributed.lom_worker", name], cwd=D,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)

    def send(self, data):
        self.proc.stdin.write(json.dumps(data)+"\n")
        self.proc.stdin.flush()

    def read(self, operation):
        if not select.select([self.proc.stdout], [], [], 90)[0]:
            raise RoleFailure(self.name, operation, {"error": "ResultTimeout"})
        line = self.proc.stdout.readline()
        if not line:
            raise RoleFailure(self.name, operation, {"error": "WorkerExited", "exit_code": self.proc.poll()})
        data = json.loads(line)
        if isinstance(data, dict) and "error" in data:
            raise RoleFailure(self.name, operation, data)
        return data

    def call(self, operation, **payload):
        self.send({"operation": operation, **payload})
        return self.read(operation)

    def stop(self):
        if self.proc.poll() is not None:
            return
        try:
            self.send({"operation": "stop"})
            self.proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()


def exact_audit(output, reference, frames):
    """Separate validation in harness memory after timing; no local count sent to coord."""
    vals = output["values"]
    n = sum(len(f) for f in frames.values())
    events = sum(int(f.bi_efs_event.sum()) for f in frames.values())
    adc = sum(int(f.trt_adc.sum()) for f in frames.values())
    if output["cohort"] != {"n_total": n, "events_total": events, "n_adc": adc, "n_chemo": n-adc}:
        raise ValueError("TCP cohort counts differ from the input counts")
    if not output["converged"]:
        raise RuntimeError("TCP propensity or Cox model did not converge")
    from client.federated_iptw import PS_DESIGN_COLUMNS
    if output["parameter_names"] != list(PS_DESIGN_COLUMNS):
        raise ValueError("TCP propensity parameters do not match the model column order")
    weights = offered_weights(frames, vals["PS_parameters"], None)
    vals["weights"] = np.clip(weights, *output["quantiles"])
    comparisons = compare(vals, reference)
    numerical = {key: item["pass"] for key, item in comparisons.items()}
    metric_errors = {key: item["abs_difference"] for key, item in comparisons.items()}
    all_data = pd.concat(frames.values(), ignore_index=True)
    deaths = all_data.loc[all_data.bi_efs_event.eq(1)]
    grid, grid_counts = np.unique(months_to_ticks(deaths.bi_efs_time.to_numpy(float)), return_counts=True)
    grid_matches = ticks_to_months(grid).tolist() == output["event_grid_for_in_memory_audit"]
    group_events = deaths.trt_adc.value_counts().to_dict()
    ranks = (n-1) * np.array([.01, .99])
    orders = np.r_[np.floor(ranks), np.ceil(ranks)]
    lo = np.full(4, PS["secure_rank_search_min"], dtype=float)
    hi = np.full(4, PS["secure_rank_search_max"], dtype=float)
    decisions_equal = True
    integer_mismatches = []
    for item in output["integer_trace"]:
        label, actual = item["label"], item["counts"]
        stage = u.stage(label)
        if stage == "PS":
            counts = [n,adc]
        elif stage == "CDF":
            x = item["candidates"]
            counts = [int(np.sum(weights <= q)) for q in x]
            if label.endswith("bracket_check"):
                decisions_equal &= bool(np.all((orders >= counts[0]) & (orders < counts[1])))
            else:
                mid = (lo+hi)/2
                decisions_equal &= np.array_equal(mid, x)
                move = np.array(counts) <= orders
                lo = np.where(move, mid, lo)
                hi = np.where(move, hi, mid)
        elif stage == "Cox":
            counts = [n,events,n-adc,adc,*grid_counts.tolist()]
        elif stage == "Survival":
            counts = [n-adc,int(group_events.get(0,0)),adc,int(group_events.get(1,0))]
        else:
            raise AssertionError("Unexpected integer count stage")
        if counts != actual:
            integer_mismatches.append(label)
    expected_q = hi[:2] + (ranks - np.floor(ranks))*(hi[2:] - hi[:2])
    decisions_equal &= np.array_equal(expected_q, output["quantiles"]) and grid_matches
    significant = vals["P_value"] < .05 and vals["CI_upper"] < 1
    direction_ok = inference(vals) == inference(reference)
    actual = dict(Counter(x["stage"] for x in output["rounds"]))
    # Preserve a noncanonical count in results and identify the first divergent stage.
    round_stages = [name for name in PHASES if actual.get(name) != BASELINE_ROUNDS[name]]
    expected_integer_trace = sum(actual.get(x, 0) for x in ["PS","CDF","Cox","Survival"])
    passes = (all(numerical.values()) and not integer_mismatches and decisions_equal
              and direction_ok and len(output["integer_trace"]) == expected_integer_trace)
    return {"passed": bool(passes), "S4_absolute_errors": metric_errors, "metric_pass": numerical,
            "all_integer_counts_exact": not integer_mismatches, "integer_mismatch_rounds": integer_mismatches,
            "same_input_CDF_branches_and_grid_agree": bool(decisions_equal), "significant_benefit": significant,
            "direction_agrees": direction_ok, "integer_round_count": len(output["integer_trace"]),
            "max_integer_rounding_error": max(x["max_rounding_error"] for x in output["integer_trace"]),
            "noncanonical_round_count_stages": round_stages}


def accounting(ledgers):
    counts = {"send": {}, "receive": {}}
    for report in ledgers:
        for row in report:
            tag = (row["source"], row["destination"], row["stage"], row["kind"])
            mapping = counts[row["mode"]]
            if tag in mapping:
                raise ValueError(f"Duplicate TCP accounting entry: {tag}")
            mapping[tag] = tuple(row[k] for k in ["messages","frame_bytes","protected_bytes"])
    if counts["send"] != counts["receive"]:
        raise RuntimeError("Actual TCP send counts and receive counts disagree")
    return [dict(zip(["source","destination","stage","kind","messages","frame_bytes","protected_bytes"],
                     list(key)+list(vals), strict=True)) for key,vals in sorted(counts["send"].items())]


def one_run(center_dir, frames, reference):
    roles = [COORD, *u.MEMBERS]
    workers = {}
    startup = time.perf_counter()
    try:
        workers = {name: Worker(name) for name in roles}
        # Symmetric RPC credentials are preprovisioned by the in-process test launcher;
        # Each client generates its own P-256 key after startup.
        signers = {name: secrets.token_hex(32) for name in roles}
        session = secrets.token_hex(16)
        for worker in workers.values():
            worker.send({"session":session,"auth":signers,"center_dir":str(center_dir)})
        ports = {}
        for role, worker in workers.items():
            ready = worker.read("startup")
            if not ready["ready"] or ready["role"] != role:
                raise RuntimeError(f"TCP worker failed readiness or role check: {role}")
            ports[role] = ready["port"]
        for role, worker in workers.items():
            acknowledgement = worker.call("endpoints", endpoints=ports)
            if not acknowledgement["ready"]:
                raise RuntimeError(f"TCP worker did not accept endpoint configuration: {role}")
        startup_seconds = time.perf_counter()-startup
        setup = workers[COORD].call("setup")
        output = workers[COORD].call("run")
        traffic = accounting([w.call("ledger") for w in workers.values()])
        audit = exact_audit(output, reference, frames)
        return startup_seconds, setup, output, traffic, audit
    finally:
        for worker in workers.values():
            worker.stop()


def direction(row):
    src, dst = row["source"], row["destination"]
    if src in u.MEMBERS:
        return "clinic_to_" + dst
    return src + "_to_" + ("clinic" if dst in u.MEMBERS else dst)


def summarize_run(index, start, setup, out, raw, audit):
    common = {"run":index, "backend":u.NAME}
    row = {**common, "process_launch_and_input_ready_seconds": start, **setup,
           "initialization_total_seconds": start+setup["setup_seconds"],
           "online_wall_seconds": out["online_wall_seconds"],
           "statistical_sum_rounds": len(out["rounds"]), "cdf_rounds":out["cdf_rounds"],
           "ps_iterations":out["ps_iterations"], "cox_iterations":out["cox_iterations"],
           **out["cohort"], **{k:x for k,x in out["values"].items() if k not in {"weights","PS_parameters"}},
           "q01":out["quantiles"][0], "q99":out["quantiles"][1],
           "all_S4_passed":all(audit["metric_pass"].values()),
           "integers_exact":audit["all_integer_counts_exact"],
           "critical_discrete_decisions_passed":audit["same_input_CDF_branches_and_grid_agree"],
           "significant_benefit":audit["significant_benefit"],
           "numeric_acceptance_passed":audit["passed"], "tcp_send_receive_equal":True,
           "noncanonical_round_count_stages":",".join(audit["noncanonical_round_count_stages"])}
    stage_rows = []
    for stage in [INIT,*PHASES]:
        t = [item for item in raw if item["stage"] == stage]
        rounds = [item for item in out["rounds"] if item["stage"] == stage]
        stage_row = {**common, "stage":stage, "rounds":len(rounds),
                     "numeric_values_per_center": "/".join(str(x["numeric_values_per_center"]) for x in rounds),
                     "encoded_values_per_center": "/".join(str(x["encoded_values_per_center"]) for x in rounds),
                     "wall_seconds":setup["setup_seconds"] if stage == INIT else out["stage_seconds"][stage]}
        for field in ["client_protect_seconds_sum","aggregation_seconds","decode_seconds"]:
            stage_row[field] = sum(item[field] for item in rounds)
        for key in ["messages","frame_bytes","protected_bytes"]:
            stage_row[key] = sum(item[key] for item in t)
        for name in ["clinic_to_coordinator","coordinator_to_clinic"]:
            for key in ["messages","frame_bytes","protected_bytes"]:
                stage_row[f"{name}_{key}"] = sum(item[key] for item in t if direction(item) == name)
        stage_rows.append(stage_row)
    if not abs(sum(out["stage_seconds"].values()) - out["online_wall_seconds"]) < 1e-9:
        raise RuntimeError("Coordinator stage times do not match the online time")
    tcp_rows = [{**common, **item, "direction":direction(item)} for item in raw]
    for group, chosen in [("init",stage_rows[0:1]),("online",stage_rows[1:])]:
        for k in stage_rows[0]:
            if k.endswith(("frame_bytes","protected_bytes","messages")):
                row[f"{group}_{k}"] = sum(x[k] for x in chosen)
    cdf = next(x for x in stage_rows if x["stage"]=="CDF")
    row["cdf_online_wall_fraction"] = cdf["wall_seconds"]/row["online_wall_seconds"]
    row["cdf_online_frame_fraction"] = cdf["frame_bytes"]/row["online_frame_bytes"]
    row["cdf_online_protected_fraction"] = cdf["protected_bytes"]/row["online_protected_bytes"]
    row["clinic_upload_protected_bytes"] = row["online_clinic_to_coordinator_protected_bytes"]
    return row, stage_rows, tcp_rows


BASELINE_ROUNDS = {"PS":5, "CDF":43, "Cox":5, "Robust":1, "Balance":1, "Survival":1}


def run_measurements(center_dir, output, repeats, frozen_bundle=None):
    frames = frames_from(center_dir)
    if frozen_bundle is not None:
        validate_frozen_partitions(frames, frozen_bundle)
    reference, _ = independent_s4(frames)
    rows, phases, messages, audits = [], [], [], []
    for rep in range(1,repeats+1):
        try:
            result = one_run(center_dir, frames, reference)
            row, stage, traffic = summarize_run(rep,*result)
            online_seconds = sum(x["wall_seconds"] for x in stage if x["stage"] != INIT)
            if not abs(online_seconds - row["online_wall_seconds"]) < 1e-9:
                raise RuntimeError("Recorded stage times do not match the online time")
            if row["online_frame_bytes"] != sum(x["frame_bytes"] for x in traffic if x["stage"] != INIT):
                raise RuntimeError("Recorded online byte count does not match the TCP ledger")
            if row["init_frame_bytes"] != sum(x["frame_bytes"] for x in traffic if x["stage"] == INIT):
                raise RuntimeError("Recorded initialization byte count does not match the TCP ledger")
            rows.append(row); phases.extend(stage); messages.extend(traffic)
            audits.append({"run":rep, **result[-1]})
            pd.DataFrame(rows).to_csv(output/"lom_runs.csv",index=False)
            pd.DataFrame(phases).to_csv(output/"lom_stage_costs.csv",index=False)
            pd.DataFrame(messages).to_csv(output/"lom_tcp_accounting.csv",index=False)
            save(output/"lom_acceptance.json",audits)
            if not row["numeric_acceptance_passed"]:
                raise RuntimeError("TCP numerical acceptance failed. See lom_acceptance.json.")
            if frozen_bundle is not None and row["noncanonical_round_count_stages"]:
                raise RuntimeError(f"Unexpected frozen workload round counts: {row['noncanonical_round_count_stages']}")
        except Exception as error:
            info = {"run":rep,"error_type":type(error).__name__,
                    "stack":[f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in traceback.extract_tb(error.__traceback__)]}
            if isinstance(error,RoleFailure):info["role_failure"]=error.evidence
            save(output/"failure.json",info)
            raise
        print(f"LOM run {rep}: {row['statistical_sum_rounds']} rounds, CDF {row['cdf_rounds']}; accepted",flush=True)
    save(output/"provenance.json", {"upstream":u.verify_vendored_source(),"backend":u.NAME,
         "mode":"loopback TCP","roles":5,"client_dispatch":"serial blocking C1 to C4",
         "time_boundary":"coordinator clock PS start through 24-month weighted RMST",
         "bytes":"length-prefixed signed JSON application frames counted on send and reconciled on receive",
         "completed_runs":len(rows)})


def cost(*, output, center_dir=None, frozen_bundle=None, repeats=1):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    if center_dir is not None:
        return run_measurements(Path(center_dir).resolve(),output,repeats,frozen_bundle)
    from demo import generate_frames
    with tempfile.TemporaryDirectory(prefix="generated_centers_") as tmp:
        for c,f in generate_frames().items():
            f.to_csv(Path(tmp)/f"center_{c}.csv",index=False)
        return run_measurements(Path(tmp),output,repeats)
