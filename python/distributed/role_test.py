"""Drive five separate synthetic workers and retain aggregate-only test evidence."""
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import sys
import traceback

from distributed.role_worker import u
from distributed.synthetic_vectors import LAYOUTS, local_vector

D = Path(__file__).resolve().parent
RESULTS = None


class Process:
    def __init__(self, role):
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(D / "role_worker.py"), role], cwd=D,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )
        self.hello = self.read()

    def send(self, operation, **payload):
        self.process.stdin.write(json.dumps({"operation": operation, **payload}) + "\n")
        self.process.stdin.flush()

    def read(self):
        if not select.select([self.process.stdout], [], [], 15)[0]:
            raise TimeoutError("Worker did not respond")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Worker ended before responding")
        return json.loads(line)

    def call(self, operation, **payload):
        self.send(operation, **payload)
        return self.read()

    def stop(self):
        if self.process.poll() is None:
            try:
                self.send("stop")
                self.process.wait(timeout=3.)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()


def save(file, data):
    (RESULTS / file).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def verify_import():
    u.verify_vendored_source()


def main(output):
    global RESULTS
    RESULTS = Path(output).resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(role, message, condition):
        checks.append({"role": role, "message_or_check": message, "passed": bool(condition)})
        print(role, message, "pass" if condition else "fail", flush=True)
        if not condition:
            raise RuntimeError(f"Role check failed for {role}: {message}")

    processes = {}
    try:
        verify_import()
        for role in ["coordinator", *u.MEMBERS]:
            processes[role] = Process(role)
        coord = processes["coordinator"]
        clients = {center: processes[center] for center in u.MEMBERS}
        check("all", "five_distinct_child_processes",
              len({worker.process.pid for worker in processes.values()}) == 5 and
              os.getpid() not in {worker.process.pid for worker in processes.values()})
        check("all", "shared_uid_recorded", all(worker.hello["uid"] == os.geteuid() for worker in processes.values()))
        check("coordinator", "no_ecdh_private_or_pairwise_keys_in_role",
              not coord.hello["private_key_loaded"] and not coord.hello["pairwise_secrets_loaded"])
        auth = {center: secrets.token_hex(32) for center in u.MEMBERS}
        prior_pins = None
        prior_session = None

        def session(*, test_bad_pin=False):
            nonlocal prior_pins, prior_session
            sid = secrets.token_hex(16)
            pins = {}
            for center, worker in clients.items():
                result = worker.call("generate", port=coord.hello["port"], auth=auth[center])
                check(center, "independent_key_generation", result.get("held_key_generated_here"))
                pem = result["public_pem"]
                pins[center] = {"pem": pem, "sha256": hashlib.sha256(pem.encode("ascii")).hexdigest()}
            check("all_clients", "distinct_public_keys", len({item["sha256"] for item in pins.values()}) == 4)
            if prior_pins is not None:
                check("all_clients", "fresh_session_and_ephemeral_keys",
                      sid != prior_session and all(pins[c]["sha256"] != prior_pins[c]["sha256"] for c in u.MEMBERS))
            if test_bad_pin:
                wrong = {**pins, "C2": {**pins["C2"], "sha256": "0" * 64}}
                check("C1", "mismatched_peer_public_key_rejected",
                      clients["C1"].call("provision", session=sid, public_keys=wrong).get("error_type") == "ValueError")
            for center, worker in clients.items():
                result = worker.call("provision", session=sid, public_keys=pins)
                check(center, "trusted_peer_pins_and_internal_pairwise_secrets",
                      result.get("verified_peers") == 3 and result.get("key_and_secrets_held_inside_client"))
            prior_pins, prior_session = pins, sid
            return sid

        def round_run(sid, label, tau, size, *, missing=False, exceptions=False, stale=False):
            coord.send("aggregate_round", session=sid, label=label, tau=tau, size=size, auth=auth,
                       timeout=1.2 if missing else 9.)
            check("coordinator", "round_ready", coord.read().get("status") == "round_ready")

            def send(center, variant, status):
                result = clients[center].call("submit", label=label, tau=tau, size=size, variant=variant)
                check(center, f"lom_masked_vector:{variant}:{status}", result.get("status") == status)

            if stale:
                send("C1", "old_session", "old_session_rejected")
            for center in (u.MEMBERS[:-1] if missing else u.MEMBERS):
                send(center, "new", "accepted")
                if center == "C1" and exceptions:
                    send(center, "schema_extra", "schema_rejected")
                    send(center, "same_sender_new_envelope", "duplicate_sender_rejected")
            end = coord.read()
            if missing:
                check("coordinator", "missing_fourth_actual_timeout_no_sum",
                      end["status"] == "timeout_aborted" and end["accepted"] == 3 and not end["sum_released"])
                return
            slots = u.integer_slots(label, size)
            exact = [u.encode(local_vector(c, size, slots), slots)[1] for c in u.MEMBERS]
            expected = [sum(xs) for xs in zip(*exact, strict=True)]
            checked = (end.get("status") == "complete" and end["accepted"] == 4 and
                       end["sum_integer"] == expected and end["count_slots"] == list(slots))
            check("coordinator", f"exact_sum_and_count_slots:{u.stage(label)}", checked)
            if stale:
                check("coordinator", "new_session_retry_exact_and_stale_rejected",
                      checked and end["rejected"].get("old_session_rejected") == 1)

        sid = session(test_bad_pin=True)
        for tau, (label, size) in enumerate(LAYOUTS.items(), start=1):
            round_run(sid, label, tau, size, exceptions=tau == 1)
        interrupted = session()
        round_run(interrupted, "secure_rank_iteration_1", 1, 4, missing=True)
        retry = session()
        round_run(retry, "secure_rank_iteration_1", 1, 4, stale=True)

        save("role_summary.json", {
            "passed": True, "upstream_version": u.UPSTREAM_VERSION, "upstream_commit": u.COMMIT,
            "clients": 4, "coordinators": 1, "distinct_processes": 5, "shared_uid": True,
            "network": "127.0.0.1 TCP using MedFed length-prefixed JSON RPC and per-sender HMAC",
            "relay": "none", "peer_pinning": "trusted local harness, pinned SHA-256 over independently generated public PEM",
            "completed_layouts": {u.stage(k): length for k, length in LAYOUTS.items()},
            "completed_synthetic_sums": 7, "timeout_rounds": 1, "checks": len(checks),
        })
    except Exception as error:
        save("role_failure.json", {"error_type": type(error).__name__,
                                   "stack": [{"file": f.filename, "line": f.lineno, "function": f.name}
                                             for f in traceback.extract_tb(error.__traceback__)]})
        print("all role_test fail", flush=True)
        raise SystemExit(1) from None
    finally:
        for worker in processes.values():
            worker.stop()
        with (RESULTS / "role_tests.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["role", "message_or_check", "passed"])
            writer.writeheader()
            writer.writerows(checks)


if __name__ == "__main__":
    main(sys.argv[1])
