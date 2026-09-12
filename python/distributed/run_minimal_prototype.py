"""Run the six-process CKKS Cox research prototype and audit its safeguards."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from distributed.rpc_protocol import new_envelope, rpc_call


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _wait_for(path: Path, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if path.is_file():
            return
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}.")


def _wait_process(process: subprocess.Popen[str], timeout: float, label: str) -> None:
    try:
        return_code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        raise TimeoutError(f"{label} exceeded {timeout} seconds.") from exc
    if return_code != 0:
        raise RuntimeError(f"{label} exited with code {return_code}.")


def _relative(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _launch_service(
    command: list[str],
    *,
    environment: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
) -> tuple[subprocess.Popen[str], Any, Any]:
    stdout_handle = stdout_path.open("w", encoding="utf-8")
    stderr_handle = stderr_path.open("w", encoding="utf-8")
    creationflags = (
        subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    )
    process = subprocess.Popen(
        command,
        env=dict(environment),
        stdout=stdout_handle,
        stderr=stderr_handle,
        text=True,
        creationflags=creationflags,
    )
    return process, stdout_handle, stderr_handle


def _run_clients(
    *,
    python: str,
    root: Path,
    session_dir: Path,
    centers: list[str],
    staged_paths: Mapping[str, Path],
    config: Mapping[str, Any],
    round_id: str,
    kind: str,
    beta: list[float],
    environment: Mapping[str, str],
    information: list[list[float]] | None = None,
    broadcast_path: Path | None = None,
) -> list[dict[str, Any]]:
    commands: list[list[str]] = []
    processes: list[subprocess.Popen[str]] = []
    handles: list[tuple[Any, Any]] = []
    for center in centers:
        log_path = session_dir / f"client_{center}_{round_id}.json"
        stdout_path = session_dir / f"client_{center}_{round_id}.stdout.txt"
        stderr_path = session_dir / f"client_{center}_{round_id}.stderr.txt"
        command = [
            python,
            str(root / "python" / "distributed" / "client_process.py"),
            "--center-id",
            center,
            "--data",
            str(staged_paths[center]),
            "--allowed-root",
            str(staged_paths[center].parent),
            "--experiment-config",
            str(_relative(root, config["experiment_config"])),
            "--ckks-config",
            str(_relative(root, config["ckks_config"])),
            "--event-grid",
            str(_relative(root, config["event_grid_file"])),
            "--public-context",
            str(session_dir / "public_context.bin"),
            "--aggregator-host",
            str(config["host"]),
            "--aggregator-port",
            str(config["aggregator_port"]),
            "--rpc-timeout",
            str(config["rpc_timeout_seconds"]),
            "--round-id",
            round_id,
            "--kind",
            kind,
            "--beta-json",
            json.dumps(beta),
            "--log",
            str(log_path),
        ]
        if information is not None:
            command.extend(["--information-json", json.dumps(information)])
        if broadcast_path is not None:
            command.extend(["--broadcast-json", str(broadcast_path)])
        stdout_handle = stdout_path.open("w", encoding="utf-8")
        stderr_handle = stderr_path.open("w", encoding="utf-8")
        creationflags = (
            subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        )
        process = subprocess.Popen(
            command,
            env=dict(environment),
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
            creationflags=creationflags,
        )
        commands.append(command)
        processes.append(process)
        handles.append((stdout_handle, stderr_handle))
    try:
        for center, process in zip(centers, processes, strict=True):
            _wait_process(
                process,
                float(config["rpc_timeout_seconds"]) + 30.0,
                f"{center}/{round_id}",
            )
    finally:
        for stdout_handle, stderr_handle in handles:
            stdout_handle.close()
            stderr_handle.close()
    return [
        {
            "role": f"Client {center}",
            "center_id": center,
            "command": command,
            "allowed_root": str(staged_paths[center].parent),
            "patient_path_count": 1,
        }
        for center, command in zip(centers, commands, strict=True)
    ]


def _run_expected_timeout_probe(
    *,
    python: str,
    root: Path,
    session_dir: Path,
    centers: list[str],
    staged_paths: Mapping[str, Path],
    config: Mapping[str, Any],
    environment: Mapping[str, str],
    beta: list[float],
) -> dict[str, Any]:
    round_id = "timeout_probe"
    first_manifest = _run_clients(
        python=python,
        root=root,
        session_dir=session_dir,
        centers=[centers[0]],
        staged_paths=staged_paths,
        config=config,
        round_id=round_id,
        kind="cox_statistics",
        beta=beta,
        environment=environment,
    )
    time.sleep(float(config["round_timeout_seconds"]) + 0.25)
    log_path = session_dir / f"client_{centers[1]}_{round_id}.json"
    stdout_path = session_dir / f"client_{centers[1]}_{round_id}.stdout.txt"
    stderr_path = session_dir / f"client_{centers[1]}_{round_id}.stderr.txt"
    command = [
        python,
        str(root / "python" / "distributed" / "client_process.py"),
        "--center-id",
        centers[1],
        "--data",
        str(staged_paths[centers[1]]),
        "--allowed-root",
        str(staged_paths[centers[1]].parent),
        "--experiment-config",
        str(_relative(root, config["experiment_config"])),
        "--ckks-config",
        str(_relative(root, config["ckks_config"])),
        "--event-grid",
        str(_relative(root, config["event_grid_file"])),
        "--public-context",
        str(session_dir / "public_context.bin"),
        "--aggregator-host",
        str(config["host"]),
        "--aggregator-port",
        str(config["aggregator_port"]),
        "--rpc-timeout",
        str(config["rpc_timeout_seconds"]),
        "--round-id",
        round_id,
        "--kind",
        "cox_statistics",
        "--beta-json",
        json.dumps(beta),
        "--log",
        str(log_path),
    ]
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        process = subprocess.run(
            command,
            env=dict(environment),
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
            timeout=float(config["rpc_timeout_seconds"]) + 30.0,
            check=False,
            creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
        )
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
    passed = process.returncode != 0 and "Aggregation round expired" in stderr_text
    first_log = json.loads(
        (session_dir / f"client_{centers[0]}_{round_id}.json").read_text(
            encoding="utf-8"
        )
    )
    second_log = json.loads(log_path.read_text(encoding="utf-8"))
    return {
        "pass": passed,
        "round_timeout_seconds": float(config["round_timeout_seconds"]),
        "first_center_status": first_log["aggregator_response_status"],
        "second_center_return_code": process.returncode,
        "second_center_error_contains_expired": "Aggregation round expired"
        in stderr_text,
        "traffic": {
            "request_bytes": int(first_log["request_bytes"] + second_log["request_bytes"]),
            "response_bytes": int(first_log["response_bytes"] + second_log["response_bytes"]),
            "request_count": 2,
        },
        "manifest": first_manifest
        + [
            {
                "role": f"Client {centers[1]} (expected timeout probe)",
                "center_id": centers[1],
                "command": command,
                "allowed_root": str(staged_paths[centers[1]].parent),
                "patient_path_count": 1,
            }
        ],
    }


def _security_checks(
    *,
    config: Mapping[str, Any],
    admin_secret: str,
) -> dict[str, Any]:
    valid = new_envelope(
        sender_id="ORCHESTRATOR",
        round_id="security_health",
        message_kind="health_check",
        payload={},
        secret=admin_secret,
    )
    valid_response, valid_sent, valid_received = rpc_call(
        config["host"],
        int(config["aggregator_port"]),
        valid,
        timeout_seconds=float(config["rpc_timeout_seconds"]),
    )
    replay_response, replay_sent, replay_received = rpc_call(
        config["host"],
        int(config["aggregator_port"]),
        valid,
        timeout_seconds=float(config["rpc_timeout_seconds"]),
    )
    tampered = new_envelope(
        sender_id="ORCHESTRATOR",
        round_id="security_tamper",
        message_kind="health_check",
        payload={"value": "original"},
        secret=admin_secret,
    )
    tampered["payload"]["value"] = "changed"
    tamper_response, tamper_sent, tamper_received = rpc_call(
        config["host"],
        int(config["aggregator_port"]),
        tampered,
        timeout_seconds=float(config["rpc_timeout_seconds"]),
    )
    return {
        "valid_authenticated_request": {
            "pass": valid_response.get("status") == "HEALTHY",
            "response": valid_response,
        },
        "replay_rejected": {
            "pass": replay_response.get("error_type") == "PermissionError"
            and "Replay" in str(replay_response.get("error", "")),
            "response": replay_response,
        },
        "tamper_rejected": {
            "pass": tamper_response.get("error_type") == "PermissionError"
            and "HMAC" in str(tamper_response.get("error", "")),
            "response": tamper_response,
        },
        "traffic": {
            "request_bytes": int(valid_sent + replay_sent + tamper_sent),
            "response_bytes": int(valid_received + replay_received + tamper_received),
            "request_count": 3,
        },
    }


def _shutdown(
    *,
    config: Mapping[str, Any],
    admin_secret: str,
) -> dict[str, Any]:
    responses: dict[str, Any] = {}
    request_bytes = 0
    response_bytes = 0
    for role, port in (
        ("aggregator", int(config["aggregator_port"])),
        ("coordinator", int(config["coordinator_port"])),
    ):
        envelope = new_envelope(
            sender_id="ORCHESTRATOR",
            round_id=f"shutdown_{role}",
            message_kind="shutdown",
            payload={},
            secret=admin_secret,
        )
        response, sent, received = rpc_call(
            config["host"],
            port,
            envelope,
            timeout_seconds=float(config["rpc_timeout_seconds"]),
        )
        responses[role] = response
        request_bytes += sent
        response_bytes += received
    responses["traffic"] = {
        "request_bytes": int(request_bytes),
        "response_bytes": int(response_bytes),
        "request_count": 2,
    }
    return responses


def _make_report(metrics: Mapping[str, Any]) -> str:
    comparisons = metrics["numerical_validation"]
    lines = [
        "# Minimal distributed CKKS-RPC prototype validation",
        "",
        f"**Overall gate:** {'PASS' if metrics['all_checks_pass'] else 'FAIL'}",
        "",
        "## Scope",
        "",
        "This is a research prototype proving that four center-local client "
        "processes, a public-key-only aggregation server, and an independent "
        "trusted coordinator can execute the weighted Efron Cox/robust-variance, "
        "weighted-balance, and pooled weighted KM/RMST aggregate paths "
        "path without moving patient-level CSV files to the server. It is not a "
        "production hospital network or a claim of full network security.",
        "",
        "## Numerical validation",
        "",
        "| Metric | Distributed | In-process reference | Absolute difference | Gate |",
        "|---|---:|---:|---:|---|",
    ]
    for row in comparisons:
        lines.append(
            f"| {row['metric']} | {row['distributed']:.12g} | "
            f"{row['reference']:.12g} | {row['absolute_difference']:.3g} | "
            f"{'PASS' if row['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Process and security checks",
            "",
            f"- Six roles ran as independent OS processes: "
            f"{metrics['process_validation']['six_distinct_processes']}.",
            f"- Aggregator had no CKKS secret key: "
            f"{metrics['process_validation']['aggregator_public_key_only']}.",
            f"- Aggregator/coordinator commands contained no patient data path: "
            f"{metrics['process_validation']['server_commands_have_no_patient_paths']}.",
            f"- HMAC authentication accepted a valid request: "
            f"{metrics['security_checks']['valid_authenticated_request']['pass']}.",
            f"- Replay was rejected: "
            f"{metrics['security_checks']['replay_rejected']['pass']}.",
            f"- Tampering was rejected: "
            f"{metrics['security_checks']['tamper_rejected']['pass']}.",
            f"- An incomplete round expired and returned an explicit error: "
            f"{metrics['timeout_probe']['pass']}.",
            "",
            "## Performance",
            "",
            f"- Analytical wall time (seven encrypted analysis rounds only): "
            f"{metrics['performance']['analytical_runtime_seconds']:.3f} s.",
            f"- Complete prototype harness wall time: "
            f"{metrics['performance']['prototype_harness_runtime_seconds']:.3f} s.",
            f"- Cox iterations: {metrics['performance']['cox_iterations']}.",
            f"- Total client request traffic across completed rounds: "
            f"{metrics['performance']['client_request_bytes_total']} bytes.",
            f"- Total encrypted aggregate traffic to the coordinator: "
            f"{metrics['performance']['aggregator_to_coordinator_bytes_total']} bytes.",
            f"- Engineering probe request traffic: "
            f"{metrics['performance']['engineering_probe_traffic']['request_bytes']} bytes.",
            "",
            "## Limitations",
            "",
            "- Directory isolation is enforced by client path guards and role-specific "
            "command lines, not by OS accounts, containers, or hospital firewalls.",
            "- The transport is loopback length-prefixed JSON-RPC with HMAC; TLS, "
            "certificate lifecycle, service discovery, and production observability "
            "are outside this paper's scope.",
            "- The frozen event-time grid is public coordination metadata. The "
            "prototype demonstrates distributed CKKS weighted Cox/robust variance, "
            "SMD, and pooled RMST; the global propensity-score fitting and weight "
            "truncation workflow remains validated separately by "
            "the existing in-process federated implementation.",
        ]
    )
    return "\n".join(lines) + "\n"


def _performance_accounting(
    *,
    completed_rounds: list[Mapping[str, Any]],
    cox_iterations: int,
    analytical_runtime_seconds: float,
    analytical_stage_seconds: Mapping[str, float],
    harness_runtime_seconds: float,
    security_traffic: Mapping[str, int],
    timeout_traffic: Mapping[str, int],
    shutdown_traffic: Mapping[str, int],
) -> dict[str, Any]:
    """Separate analytical work from deliberate engineering probes."""
    analytical_request_bytes = int(
        sum(value["client_request_bytes_total"] for value in completed_rounds)
    )
    analytical_forward_bytes = int(
        sum(value["aggregator_to_coordinator_bytes"] for value in completed_rounds)
    )
    engineering_request_bytes = int(
        security_traffic["request_bytes"]
        + timeout_traffic["request_bytes"]
        + shutdown_traffic["request_bytes"]
    )
    engineering_response_bytes = int(
        security_traffic["response_bytes"]
        + timeout_traffic["response_bytes"]
        + shutdown_traffic["response_bytes"]
    )
    return {
        "cox_iterations": int(cox_iterations),
        "completed_secure_aggregation_rounds": len(completed_rounds),
        "analytical_runtime_seconds": float(analytical_runtime_seconds),
        "analytical_stage_wall_seconds": {
            key: float(value) for key, value in analytical_stage_seconds.items()
        },
        "prototype_harness_runtime_seconds": float(harness_runtime_seconds),
        "client_request_bytes_total": analytical_request_bytes,
        "aggregator_to_coordinator_bytes_total": analytical_forward_bytes,
        "analytical_traffic": {
            "round_count": len(completed_rounds),
            "request_bytes": analytical_request_bytes,
            "forward_bytes": analytical_forward_bytes,
        },
        "engineering_probe_traffic": {
            "request_bytes": engineering_request_bytes,
            "forward_bytes": 0,
            "response_bytes": engineering_response_bytes,
            "components": {
                "health_replay_tamper": dict(security_traffic),
                "timeout": dict(timeout_traffic),
                "shutdown": dict(shutdown_traffic),
            },
        },
        "complete_harness_traffic": {
            "request_bytes": analytical_request_bytes + engineering_request_bytes,
            "forward_bytes": analytical_forward_bytes,
        },
        "application_layer_definition": (
            "Includes UTF-8 JSON, base64 ciphertext, metadata, and the "
            "8-byte frame prefix; excludes TCP/IP/link headers, ACKs, "
            "retransmission, connection setup, and TLS."
        ),
        "round_wall_seconds": {
            value["round_id"]: value["round_wall_seconds"]
            for value in completed_rounds
        },
        "end_to_end_wall_seconds": float(harness_runtime_seconds),
    }


def run(config_path: str) -> dict[str, Any]:
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    config_file = _relative(root, config_path).resolve()
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    experiment = yaml.safe_load(
        _relative(root, config["experiment_config"]).read_text(encoding="utf-8")
    )
    output_dir = _relative(root, config["output_dir"]).resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    session_dir = output_dir / "session"
    session_dir.mkdir()

    centers = [str(value) for value in config["expected_centers"]]
    staged_paths: dict[str, Path] = {}
    for center in centers:
        data_dir = session_dir / "clients" / center / "data"
        data_dir.mkdir(parents=True)
        source = _relative(root, experiment["paths"]["center_files"][center])
        target = data_dir / "center.csv"
        shutil.copy2(source, target)
        staged_paths[center] = target

    admin_secret = secrets.token_urlsafe(32)
    aggregator_secret = secrets.token_urlsafe(32)
    center_secrets = {
        center: secrets.token_urlsafe(32) for center in centers
    }
    base_env = os.environ.copy()
    base_env["FEDCOX_HMAC_ADMIN"] = admin_secret
    base_env["FEDCOX_HMAC_AGGREGATOR"] = aggregator_secret
    for center, secret in center_secrets.items():
        base_env[f"FEDCOX_HMAC_{center}"] = secret

    python = sys.executable
    coordinator_command = [
        python,
        str(root / "python" / "distributed" / "coordinator_service.py"),
        "--session-dir",
        str(session_dir),
        "--event-grid",
        str(_relative(root, config["event_grid_file"])),
        "--ckks-config",
        str(_relative(root, config["ckks_config"])),
        "--host",
        str(config["host"]),
        "--port",
        str(config["coordinator_port"]),
        "--clock-skew",
        str(config["clock_skew_seconds"]),
        "--replay-cache",
        str(config["security"]["replay_cache_entries"]),
    ]
    coordinator_env = os.environ.copy()
    coordinator_env["FEDCOX_HMAC_ADMIN"] = admin_secret
    coordinator_env["FEDCOX_HMAC_AGGREGATOR"] = aggregator_secret
    coordinator, coordinator_stdout, coordinator_stderr = _launch_service(
        coordinator_command,
        environment=coordinator_env,
        stdout_path=session_dir / "coordinator.stdout.txt",
        stderr_path=session_dir / "coordinator.stderr.txt",
    )
    aggregator: subprocess.Popen[str] | None = None
    aggregator_stdout = None
    aggregator_stderr = None
    shutdown_responses: dict[str, Any] = {}
    process_manifest: list[dict[str, Any]] = []
    try:
        _wait_for(
            session_dir / "coordinator_ready.json",
            float(config["rpc_timeout_seconds"]),
        )
        aggregator_command = [
            python,
            str(root / "python" / "distributed" / "aggregator_service.py"),
            "--session-dir",
            str(session_dir),
            "--public-context",
            str(session_dir / "public_context.bin"),
            "--host",
            str(config["host"]),
            "--port",
            str(config["aggregator_port"]),
            "--coordinator-host",
            str(config["host"]),
            "--coordinator-port",
            str(config["coordinator_port"]),
            "--centers",
            *centers,
            "--rpc-timeout",
            str(config["rpc_timeout_seconds"]),
            "--round-timeout",
            str(config["round_timeout_seconds"]),
            "--clock-skew",
            str(config["clock_skew_seconds"]),
            "--replay-cache",
            str(config["security"]["replay_cache_entries"]),
        ]
        aggregator_env = base_env.copy()
        aggregator, aggregator_stdout, aggregator_stderr = _launch_service(
            aggregator_command,
            environment=aggregator_env,
            stdout_path=session_dir / "aggregator.stdout.txt",
            stderr_path=session_dir / "aggregator.stderr.txt",
        )
        _wait_for(
            session_dir / "aggregator_ready.json",
            float(config["rpc_timeout_seconds"]),
        )
        process_manifest.extend(
            [
                {
                    "role": "Aggregation Server",
                    "pid": aggregator.pid,
                    "command": aggregator_command,
                    "patient_path_count": 0,
                },
                {
                    "role": "Trusted Coordinator",
                    "pid": coordinator.pid,
                    "command": coordinator_command,
                    "patient_path_count": 0,
                },
            ]
        )
        analytical_started = time.perf_counter()
        analytical_stage_seconds: dict[str, float] = {}
        beta = [float(config["cox"]["initial_beta"])]
        history: list[dict[str, Any]] = []
        converged = False
        final_result: dict[str, Any] | None = None
        cox_started = time.perf_counter()
        for iteration in range(1, int(config["cox"]["max_iterations"]) + 1):
            round_id = f"cox_{iteration:03d}"
            process_manifest.extend(
                _run_clients(
                    python=python,
                    root=root,
                    session_dir=session_dir,
                    centers=centers,
                    staged_paths=staged_paths,
                    config=config,
                    round_id=round_id,
                    kind="cox_statistics",
                    beta=beta,
                    environment=base_env,
                )
            )
            result_path = session_dir / f"coordinator_{round_id}.json"
            _wait_for(result_path, float(config["rpc_timeout_seconds"]))
            result = json.loads(result_path.read_text(encoding="utf-8"))
            history.append(result)
            beta = [float(value) for value in result["beta_new"]]
            final_result = result
            if result["max_abs_delta"] <= float(config["cox"]["tolerance"]):
                converged = True
                break
        if not converged or final_result is None:
            raise RuntimeError("Distributed Cox fit did not converge.")
        analytical_stage_seconds["cox_fitting"] = time.perf_counter() - cox_started

        robust_started = time.perf_counter()
        broadcast_path = session_dir / "tie_aware_broadcast.json"
        _write_json(broadcast_path, final_result["tie_aware_broadcast"])
        robust_round = "robust_final"
        process_manifest.extend(
            _run_clients(
                python=python,
                root=root,
                session_dir=session_dir,
                centers=centers,
                staged_paths=staged_paths,
                config=config,
                round_id=robust_round,
                kind="robust_meat",
                beta=beta,
                information=final_result["information"],
                broadcast_path=broadcast_path,
                environment=base_env,
            )
        )
        robust_path = session_dir / f"coordinator_{robust_round}.json"
        _wait_for(robust_path, float(config["rpc_timeout_seconds"]))
        robust_result = json.loads(robust_path.read_text(encoding="utf-8"))
        analytical_stage_seconds["robust_variance"] = (
            time.perf_counter() - robust_started
        )

        auxiliary_results: dict[str, dict[str, Any]] = {}
        for kind, round_id in (
            ("balance_statistics", "balance_final"),
            ("weighted_survival", "weighted_survival_final"),
        ):
            auxiliary_started = time.perf_counter()
            process_manifest.extend(
                _run_clients(
                    python=python,
                    root=root,
                    session_dir=session_dir,
                    centers=centers,
                    staged_paths=staged_paths,
                    config=config,
                    round_id=round_id,
                    kind=kind,
                    beta=beta,
                    environment=base_env,
                )
            )
            result_path = session_dir / f"coordinator_{round_id}.json"
            _wait_for(result_path, float(config["rpc_timeout_seconds"]))
            auxiliary_results[kind] = json.loads(
                result_path.read_text(encoding="utf-8")
            )
            analytical_stage_seconds[
                "balance" if kind == "balance_statistics" else "weighted_survival_rmst"
            ] = time.perf_counter() - auxiliary_started

        analytical_runtime_seconds = time.perf_counter() - analytical_started

        security_checks = _security_checks(
            config=config, admin_secret=admin_secret
        )
        timeout_probe = _run_expected_timeout_probe(
            python=python,
            root=root,
            session_dir=session_dir,
            centers=centers,
            staged_paths=staged_paths,
            config=config,
            environment=base_env,
            beta=beta,
        )
        process_manifest.extend(timeout_probe.pop("manifest"))
        shutdown_responses = _shutdown(
            config=config, admin_secret=admin_secret
        )
        _wait_process(
            aggregator,
            float(config["rpc_timeout_seconds"]),
            "Aggregation Server",
        )
        _wait_process(
            coordinator,
            float(config["rpc_timeout_seconds"]),
            "Trusted Coordinator",
        )

        reference_path = root / "results" / "jbi_freeze" / "end_to_end_ckks_run1.json"
        if not reference_path.is_file():
            reference_path = (
                root / "results" / "ckks" / "end_to_end_ckks_iptw_validation.json"
            )
        reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
        reference = reference_payload["plain_reference_result"]
        distributed_values = {
            "beta": robust_result["beta"][0],
            "HR": robust_result["HR"][0],
            "SE": robust_result["robust_SE"][0],
            "CI_lower": robust_result["CI_lower"][0],
            "CI_upper": robust_result["CI_upper"][0],
            "P_value": robust_result["P_value"][0],
        }
        comparisons = []
        for metric, distributed_value in distributed_values.items():
            reference_key = "SE" if metric == "SE" else metric
            reference_value = float(reference[reference_key][0])
            difference = abs(float(distributed_value) - reference_value)
            comparisons.append(
                {
                    "metric": metric,
                    "distributed": float(distributed_value),
                    "reference": reference_value,
                    "absolute_difference": difference,
                    "tolerance": 1.0e-6,
                    "pass": difference <= 1.0e-6,
                }
            )
        reference_smd = {
            str(row["variable"]): float(row["SMD_after_IPTW"])
            for row in reference_payload["smd_after_iptw"]
        }
        distributed_smd = {
            str(row["variable"]): float(row["SMD_after_IPTW"])
            for row in auxiliary_results["balance_statistics"]["smd_after_iptw"]
        }
        smd_comparisons = []
        for variable in sorted(reference_smd):
            difference = abs(distributed_smd[variable] - reference_smd[variable])
            smd_comparisons.append(
                {
                    "variable": variable,
                    "distributed": distributed_smd[variable],
                    "reference": reference_smd[variable],
                    "absolute_difference": difference,
                    "tolerance": 0.001,
                    "pass": difference <= 0.001,
                }
            )
        rmst_keys = (
            "weighted_RMST",
            "weighted_survival_at_tau",
            "weighted_RMST_difference_ADC_minus_Chemo",
        )
        reference_rmst = {
            (float(row["tau_months"]), str(row["group"])): row
            for row in reference_payload["weighted_rmst_12_18_24"]
        }
        distributed_rmst = {
            (float(row["tau_months"]), str(row["group"])): row
            for row in auxiliary_results["weighted_survival"][
                "weighted_rmst_12_18_24"
            ]
        }
        rmst_comparisons = []
        for key in sorted(reference_rmst):
            for metric in rmst_keys:
                reference_value = float(reference_rmst[key][metric])
                distributed_value = float(distributed_rmst[key][metric])
                difference = abs(distributed_value - reference_value)
                rmst_comparisons.append(
                    {
                        "tau_months": key[0],
                        "group": key[1],
                        "metric": metric,
                        "distributed": distributed_value,
                        "reference": reference_value,
                        "absolute_difference": difference,
                        "tolerance": 0.01,
                        "pass": difference <= 0.01,
                    }
                )
        count_checks = {
            "sample_size": final_result["sample_size"]
            == int(reference["n_total"]),
            "event_count": final_result["event_count"]
            == int(reference["events_total"]),
            "treatment_counts": final_result["treatment_counts"]
            == {
                "0": int(reference["n_chemo"]),
                "1": int(reference["n_adc"]),
            },
        }
        aggregator_rounds = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(session_dir.glob("aggregator_*.json"))
            if path.name != "aggregator_ready.json"
        ]
        ready_aggregator = json.loads(
            (session_dir / "aggregator_ready.json").read_text(encoding="utf-8")
        )
        ready_coordinator = json.loads(
            (session_dir / "coordinator_ready.json").read_text(encoding="utf-8")
        )
        client_pids = {
            json.loads(path.read_text(encoding="utf-8"))["center_id"]: json.loads(
                path.read_text(encoding="utf-8")
            )["pid"]
            for path in session_dir.glob("client_*_cox_001.json")
        }
        six_pids = set(client_pids.values()) | {
            ready_aggregator["pid"],
            ready_coordinator["pid"],
        }
        patient_path_strings = {
            str(path.resolve()) for path in staged_paths.values()
        }
        server_commands = [coordinator_command, aggregator_command]
        server_command_text = "\n".join(
            token for command in server_commands for token in command
        )
        process_checks = {
            "six_distinct_processes": len(six_pids) == 6,
            "role_pids": {
                **client_pids,
                "AGGREGATOR": ready_aggregator["pid"],
                "COORDINATOR": ready_coordinator["pid"],
            },
            "aggregator_public_key_only": ready_aggregator["has_secret_key"]
            is False,
            "coordinator_has_secret_key": ready_coordinator["has_secret_key"]
            is True,
            "aggregator_received_zero_patient_paths": ready_aggregator[
                "patient_paths_received"
            ]
            == 0,
            "server_commands_have_no_patient_paths": not any(
                path in server_command_text for path in patient_path_strings
            ),
            "directory_isolation_scope": (
                "Logical path guard and role-specific process arguments; "
                "not OS account/container isolation."
            ),
        }
        completed_rounds = [
            value
            for value in aggregator_rounds
            if value.get("status") == "PASS"
        ]
        harness_runtime_seconds = time.perf_counter() - started
        performance = _performance_accounting(
            completed_rounds=completed_rounds,
            cox_iterations=len(history),
            analytical_runtime_seconds=analytical_runtime_seconds,
            analytical_stage_seconds=analytical_stage_seconds,
            harness_runtime_seconds=harness_runtime_seconds,
            security_traffic=security_checks["traffic"],
            timeout_traffic=timeout_probe["traffic"],
            shutdown_traffic=shutdown_responses["traffic"],
        )
        all_checks = (
            all(row["pass"] for row in comparisons)
            and all(row["pass"] for row in smd_comparisons)
            and all(row["pass"] for row in rmst_comparisons)
            and all(count_checks.values())
            and all(
                security_checks[name]["pass"]
                for name in (
                    "valid_authenticated_request",
                    "replay_rejected",
                    "tamper_rejected",
                )
            )
            and timeout_probe["pass"]
            and process_checks["six_distinct_processes"]
            and process_checks["aggregator_public_key_only"]
            and process_checks["server_commands_have_no_patient_paths"]
            and process_checks["aggregator_received_zero_patient_paths"]
        )
        metrics = {
            "stage": "Minimal six-process distributed CKKS weighted Cox/SMD/RMST prototype",
            "all_checks_pass": bool(all_checks),
            "transport": config["transport"],
            "scope": "research prototype, not production network security",
            "distributed_result": robust_result,
            "distributed_balance_result": auxiliary_results["balance_statistics"],
            "distributed_weighted_survival_result": auxiliary_results[
                "weighted_survival"
            ],
            "cox_history": history,
            "numerical_validation": comparisons,
            "smd_numerical_validation": smd_comparisons,
            "rmst_numerical_validation": rmst_comparisons,
            "count_validation": count_checks,
            "process_validation": process_checks,
            "security_checks": security_checks,
            "timeout_probe": timeout_probe,
            "performance": performance,
            "shutdown_responses": shutdown_responses,
            "process_manifest": process_manifest,
        }
        _write_json(output_dir / "distributed_metrics.json", metrics)
        (output_dir / "distributed_validation_report.md").write_text(
            _make_report(metrics), encoding="utf-8"
        )
        return metrics
    finally:
        for process in (aggregator, coordinator):
            if process is not None and process.poll() is None:
                process.kill()
        for handle in (
            aggregator_stdout,
            aggregator_stderr,
            coordinator_stdout,
            coordinator_stderr,
        ):
            if handle is not None:
                handle.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="config/distributed/minimal_prototype.yaml"
    )
    args = parser.parse_args()
    result = run(args.config)
    print(
        json.dumps(
            {
                "all_checks_pass": result["all_checks_pass"],
                "output": "results/distributed_runtime/minimal_prototype",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
