"""Full-chain remote MedFed roles over the existing TCP JSON framing."""
import base64
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import secrets
import socket
import socketserver
import sys
import threading
import time

from client.federated_iptw import ProtectedIPTWClient
from client.protected_client import CoxStatisticsLayout, BalanceStatisticsLayout, WeightedSurvivalStatisticsLayout
from coordinator.federated_iptw_coordinator import fit_encrypted_federated_propensity, secure_linear_quantiles
from coordinator.protected_coordinator import fit_secure_federated_cox
from coordinator.protected_auxiliary import secure_aggregate_balance, secure_aggregate_weighted_survival
from evaluation.metrics import aggregate_balance_statistics, aggregate_weighted_survival_statistics
from paper_settings import CONFIG, PARAMS, PS, LOM_CONFIG, COX_FIELDS, RMST
from crypto import lom as u
from distributed import rpc_protocol as wire
from client.cox_statistics import TieAwareRobustVarianceBroadcast
import numpy as np
import pandas as pd

COORD = "coordinator"
HOST = "127.0.0.1"
INIT = "Initialization"
PHASES = ["PS", "CDF", "Cox", "Robust", "Balance", "Survival"]


def encode_bytes(data):
    return base64.b64encode(data).decode("ascii")


def decode_bytes(data):
    return base64.b64decode(data, validate=True)


def numeric_size(message):
    if message["message_kind"] == "contribution":
        return len(decode_bytes(message["payload"]["masked"]))
    return 0


class Network:
    def __init__(self, name, session, authentication):
        self.name = name
        self.session = session
        self.authentication = authentication
        self.endpoints = {}
        self.lock = threading.Lock()
        self.traffic = defaultdict(lambda: [0, 0, 0])
        self.replay = wire.ReplayWindow(clock_skew_seconds=60, max_entries=4096)

    def envelope(self, destination, stage, kind, data, round_id):
        return wire.new_envelope(sender_id=self.name, round_id=round_id, message_kind=kind, secret=self.authentication[self.name],
                                 payload={**data, "stage": stage, "session": self.session, "destination": destination})

    def accept(self, message, expected_sender=None):
        sender = message["sender_id"]
        if sender not in self.authentication or (expected_sender is not None and sender != expected_sender):
            raise PermissionError("Unexpected TCP message sender")
        with self.lock:
            wire.verify_envelope(message, self.authentication[sender])
            self.replay.check_and_store(message)
            p = message["payload"]
            if p["destination"] != self.name or p["session"] != self.session:
                raise PermissionError("TCP message destination or session does not match")
        return sender

    def record(self, how, source, target, message, size):
        p = message["payload"]
        key = (how, source, target, p["stage"], message["message_kind"])
        protected_size = numeric_size(message)
        with self.lock:
            counts = self.traffic[key]
            counts[0] += 1
            counts[1] += size
            counts[2] += protected_size

    def send(self, conn, target, message):
        size = wire.send_frame(conn, message)
        self.record("send", self.name, target, message, size)

    def receive(self, conn, expected_sender=None):
        message, size = wire.recv_frame(conn)
        source = self.accept(message, expected_sender=expected_sender)
        self.record("receive", source, self.name, message, size)
        return message

    def call(self, target, stage, kind, data, round_id="-"):
        send = self.envelope(target, stage, kind, data, round_id)
        with socket.create_connection((HOST, self.endpoints[target]), timeout=30) as conn:
            conn.settimeout(30)
            self.send(conn, target, send)
            reply = self.receive(conn, expected_sender=target)
        if reply["round_id"] != round_id or reply["message_kind"] != kind + "_reply":
            raise ValueError("TCP reply round or message type does not match the request")
        if "error" in reply["payload"]:
            raise RuntimeError(f"{target} {stage} {kind}: {reply['payload']['error']}")
        return {k: x for k, x in reply["payload"].items() if k not in {"stage", "session", "destination"}}

    def export(self):
        return [{"mode": k[0], "source": k[1], "destination": k[2], "stage": k[3], "kind": k[4],
                 "messages": c[0], "frame_bytes": c[1], "protected_bytes": c[2]}
                for k, c in sorted(self.traffic.items())]


class Listener(socketserver.ThreadingTCPServer):
    daemon_threads = True


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        actor = self.server.actor
        self.request.settimeout(30)
        try:
            query = actor.net.receive(self.request)
        except Exception:
            return
        source = query["sender_id"]
        kind = query["message_kind"]
        phase = query["payload"]["stage"]
        label = query["round_id"]
        data = {k: x for k, x in query["payload"].items() if k not in {"stage", "session", "destination"}}
        try:
            result = actor.dispatch(source, phase, kind, label, data)
        except Exception as error:
            result = {"error": type(error).__name__}
        answer = actor.net.envelope(source, phase, kind + "_reply", result, label)
        actor.net.send(self.request, source, answer)


class Inbox:
    def __init__(self):
        self.pending = {}
        self.closed = set()
        self.lock = threading.Lock()

    def put(self, sender, label, data):
        with self.lock:
            if sender not in u.MEMBERS or label in self.closed:
                raise ValueError("Contribution from an invalid center or to a closed round")
            row = self.pending.setdefault(label, {})
            if sender in row:
                raise ValueError("Duplicate center contribution")
            if set(data) != {"masked", "size", "tau"}:
                raise ValueError("Unexpected contribution fields")
            item = (decode_bytes(data["masked"]), int(data["size"]), int(data["tau"]))
            row[sender] = item
        return {}

    def take(self, label):
        with self.lock:
            if label in self.closed:
                raise ValueError("Round is already closed")
            row = self.pending.pop(label, {})
            self.closed.add(label)
            if set(row) != set(u.MEMBERS):
                raise ValueError("Round requires contributions from all four centers")
        return [row[name] for name in u.MEMBERS]


class LOMProtector:
    public_context_bytes = None

    def __init__(self, center, core, pairwise):
        self.center = center
        self.core = core
        self.pairwise = pairwise
        self.tau = None

    def protect(self, center, label, values):
        if center != self.center:
            raise ValueError("LOM protector can only mask its own center's statistics")
        begin = time.perf_counter()
        slots = u.integer_slots(label, len(values))
        encoded, _ = u.encode(values, slots)
        masked = self.core.protect(node_id=center, pairwise_secrets=self.pairwise, tau=self.tau,
                                   x_u_tau=encoded, node_ids=list(u.MEMBERS))
        payload = np.asarray(masked, dtype="<u8").tobytes()
        return u.Message(center, label, len(values), payload, encryption_seconds=time.perf_counter()-begin)


class Clinic:
    def __init__(self, net, center_dir):
        self.net = net
        self.center = net.name
        self.frame = pd.read_csv(Path(center_dir) / f"center_{self.center}.csv")
        if not self.frame.center_id.eq(self.center).all():
            raise ValueError(f"Input partition does not match {self.center}")
        self.last_tau = 0

    def dispatch(self, sender, stage, kind, label, data):
        if sender != COORD:
            raise PermissionError("Clinic tasks must come from the coordinator")
        if kind == "generate_key":
            started = time.perf_counter()
            self.key = u.dh.DHKey()
            return {"pem": self.key.export_public_key().decode("ascii"), "seconds": time.perf_counter()-started}
        if kind == "install_peers":
            start = time.perf_counter()
            if set(data["peers"]) != set(u.MEMBERS):
                raise ValueError("Peer keys must cover the four-center roster")
            public = {}
            for name, entry in data["peers"].items():
                pem = entry["pem"].encode("ascii")
                if hashlib.sha256(pem).hexdigest() != entry["sha256"]:
                    raise ValueError(f"Public key fingerprint mismatch for {name}")
                public[name] = pem
            if public[self.center] != self.key.export_public_key():
                raise ValueError("Distributed public key differs from the local public key")
            checked = time.perf_counter()
            nonce = bytes.fromhex(self.net.session)
            agreement = u.dh.DHKeyAgreement(self.center, self.key, nonce)
            pairwise = {key: agreement.agree(key, pem) for key, pem in public.items() if key != self.center}
            established = time.perf_counter()
            self.context = LOMProtector(self.center, u.lom.LOM(nonce=nonce), pairwise)
            self.context.public_context_bytes = self.context
            self.ps = ProtectedIPTWClient(
                self.center, self.frame, columns=CONFIG["columns"], covariates=CONFIG["cox"]["covariates"],
                balance_config=CONFIG["balance"], public_context_bytes=self.context, parameters=PARAMS,
            )
            return {**self.design(), "pin_verify_seconds": checked-start, "ecdh_seconds": established-checked}
        if kind == "initialize_weights":
            self.ps.initialize_raw_weights(data["theta"], global_treated_prevalence=data["prevalence"])
            return {}
        if kind == "finalize_weights":
            self.finalize(data)
            return {}
        if kind == "event_grid":
            return {"ticks_months": self.cox.event_times()}
        if kind == "compute":
            tau = data.pop("tau")
            if not tau > self.last_tau:
                raise ValueError("LOM round counter must increase within a session")
            self.last_tau = tau
            self.context.tau = tau
            protected = self.compute(stage, label, data)
            payload = {"masked": encode_bytes(protected.payload), "size": protected.vector_length, "tau": tau}
            self.net.call(COORD, stage, "contribution", payload, label)
            return {"serialized_bytes": protected.serialized_bytes, "encryption_seconds": protected.encryption_seconds,
                    "size": protected.vector_length}
        raise ValueError("Unknown client message")

    def design(self):
        return {"parameter_names": self.ps.parameter_names, "parameter_count": self.ps.parameter_count}

    def finalize(self, data):
        self.cox = self.ps.finalize_protected_cox_client(lower_threshold=data["lo"], upper_threshold=data["hi"],
                                                    public_context_bytes=self.context)

    def compute(self, stage, label, p):
        if stage == "PS":
            return self.ps.compute_encrypted_fit_statistics(p["theta"], label=label)
        if stage == "CDF":
            return self.ps.compute_encrypted_cdf_counts(p["candidates"], search_min=p["search_min"],
                                                         search_max=p["search_max"], label=label)
        if stage == "Cox":
            return self.cox.compute_encrypted_statistics(p["beta"], p["grid"], CoxStatisticsLayout(**p["layout"]),
                                                         label=label)
        if stage == "Robust":
            broadcast = TieAwareRobustVarianceBroadcast(**p["broadcast"])
            return self.cox.compute_encrypted_tie_aware_robust_meat(p["beta"], broadcast, label=label)
        if stage == "Balance":
            layout = balance_layout()
            return self.cox.compute_encrypted_balance_statistics(layout, label=label)
        if stage == "Survival":
            layout = WeightedSurvivalStatisticsLayout(**p["layout"])
            return self.cox.compute_encrypted_weighted_survival_statistics(p["grid"], layout, label=label)
        raise ValueError("Unexpected statistic stage")


def balance_layout():
    return BalanceStatisticsLayout(tuple(CONFIG["balance"]["continuous"]), tuple(CONFIG["balance"]["binary"]),
                                     {key: tuple(x) for key, x in CONFIG["balance_multicategory_levels"].items()})


@dataclass
class Ticket:
    center: str
    label: str
    size: int
    serialized_bytes: int
    encryption_seconds: float


@dataclass
class LOMTotal:
    label: str
    size: int
    raw: list

    @property
    def serialized_bytes(self):
        return 8 * len(self.raw)


class RemoteClinic:
    def __init__(self, coordinator, center_id):
        self.engine = coordinator
        self.center_id = center_id
        self.parameter_names = []
        self.parameter_count = 0
        self.covariates = ["trt_adc"]

    def call(self, stage, kind, p, label="-"):
        if stage in PHASES:
            self.engine.mark(stage)
        return self.engine.net.call(self.center_id, stage, kind, p, label)

    def compute(self, stage, label, p):
        active = self.engine
        tau = active.taus.setdefault(label, len(active.taus)+1)
        reply = self.call(stage, "compute", {**p, "tau": tau}, label)
        return Ticket(self.center_id, label, reply["size"], reply["serialized_bytes"], reply["encryption_seconds"])

    def compute_encrypted_fit_statistics(self, theta, *, label):
        return self.compute("PS", label, {"theta": theta.tolist()})

    def initialize_raw_weights(self, theta, *, global_treated_prevalence):
        self.call("PS", "initialize_weights", {"theta": theta.tolist(), "prevalence": global_treated_prevalence})

    def compute_encrypted_cdf_counts(self, candidates, *, search_min, search_max, label):
        p = {"candidates": list(candidates), "search_min": search_min, "search_max": search_max}
        self.engine.candidates[label] = p["candidates"]
        return self.compute("CDF", label, p)

    def finalize(self, quantiles):
        self.call("CDF", "finalize_weights", {"lo": quantiles[.01], "hi": quantiles[.99]})

    def event_times(self):
        return self.call("Cox", "event_grid", {})["ticks_months"]

    def compute_encrypted_statistics(self, beta, grid, layout, *, label):
        return self.compute("Cox", label, {"beta": beta.tolist(), "grid": list(grid), "layout": asdict(layout)})

    def compute_encrypted_tie_aware_robust_meat(self, beta, broadcast, *, label):
        return self.compute("Robust", label, {"beta": beta.tolist(), "broadcast": asdict(broadcast)})

    def compute_encrypted_balance_statistics(self, layout, *, label):
        return self.compute("Balance", label, {})

    def compute_encrypted_weighted_survival_statistics(self, grid, layout, *, label):
        return self.compute("Survival", label, {"grid": list(grid), "layout": asdict(layout)})


class Coordinator:
    has_secret_key = False
    parameters = PARAMS

    def __init__(self, net):
        self.net = net
        self.inbox = Inbox()
        self.clients = [RemoteClinic(self, c) for c in u.MEMBERS]
        self.taus = {}
        self.candidates = {}
        self.rounds = []
        self.starts = {}
        self.integer_trace = []
        self.active_stage = None

    def dispatch(self, sender, stage, kind, label, data):
        if kind != "contribution" or stage != u.stage(label):
            raise ValueError("Unexpected contribution message type or stage")
        return self.inbox.put(sender, label, data)

    def setup(self):
        start = time.perf_counter()
        setup_metrics = {}
        self.core = u.lom.LOM(nonce=bytes.fromhex(self.net.session))
        replies = {client.center_id: client.call(INIT, "generate_key", {}) for client in self.clients}
        setup_metrics["client_key_generation_seconds_sum"] = sum(x["seconds"] for x in replies.values())
        peers = {center: {"pem": rep["pem"], "sha256": hashlib.sha256(rep["pem"].encode("ascii")).hexdigest()}
                 for center, rep in replies.items()}
        if len({x["sha256"] for x in peers.values()}) != len(u.MEMBERS):
            raise ValueError("The four centers must provide distinct public keys")
        setup_metrics["public_collection_and_pin_wall_seconds"] = time.perf_counter()-start
        start_peers = time.perf_counter()
        installed = []
        for client in self.clients:
            reply = client.call(INIT, "install_peers", {"peers": peers})
            installed.append(reply)
            self.install(client, reply)
        setup_metrics["public_distribution_and_ecdh_wall_seconds"] = time.perf_counter()-start_peers
        for field in ["pin_verify_seconds", "ecdh_seconds"]:
            setup_metrics[field+"_sum"] = sum(x[field] for x in installed)
        return {"setup_seconds": time.perf_counter()-start, **setup_metrics}

    def install(self, client, reply):
        client.parameter_names = reply["parameter_names"]
        client.parameter_count = reply["parameter_count"]

    def mark(self, stage):
        self.active_stage = stage
        if stage not in self.starts:
            self.starts[stage] = time.perf_counter()

    def aggregate(self, tickets):
        if [ticket.center for ticket in tickets] != list(u.MEMBERS):
            raise ValueError("TCP aggregation requires four acknowledgements in center order")
        first = tickets[0]
        label, size = first.label, first.size
        if not all(ticket.label == label and ticket.size == size for ticket in tickets):
            raise ValueError("Center acknowledgements disagree on the round or vector size")
        raw = self.inbox.take(label)
        if not all(n == size and tau == self.taus[label] for _, n, tau in raw):
            raise ValueError("Masked contributions disagree on the round counter or vector size")
        start = time.perf_counter()
        encoded = [np.frombuffer(x, dtype="<u8").tolist() for x, _, _ in raw]
        combined = LOMTotal(label, size, self.core.aggregate(encoded))
        elapsed = time.perf_counter()-start
        self.rounds.append({"stage": u.stage(label), "label": label, "numeric_values_per_center": size,
                            "encoded_values_per_center": (u.DIGITS*size-(u.DIGITS-1)*len(u.integer_slots(label, size))),
                            "client_protect_seconds_sum": sum(x.encryption_seconds for x in tickets),
                            "aggregation_seconds": elapsed})
        return combined, elapsed

    def decrypt_message(self, combined):
        start = time.perf_counter()
        label = combined.label
        size = self.rounds[-1]["numeric_values_per_center"]
        counts = u.integer_slots(label, size)
        exact = u.join_sum(combined.raw, size, counts)
        count_set = set(counts)
        result = np.array([float(x) if j in count_set else x / u.SCALE for j, x in enumerate(exact)])
        self.rounds[-1]["decode_seconds"] = time.perf_counter()-start
        if counts:
            decoded = result[list(counts)]
            rounded = np.rint(decoded)
            max_error = float(np.max(np.abs(decoded-rounded)))
            if not max_error <= self.parameters.integer_rounding_tolerance:
                raise ValueError(f"{u.stage(label)} decoded counts exceed the integer-rounding tolerance")
            self.integer_trace.append({"label": label, "counts": rounded.astype(int).tolist(),
                                       "max_rounding_error": max_error,
                                       "candidates": self.candidates.get(label)})
        return result

    def run(self):
        start = time.perf_counter()
        self.starts["PS"] = start
        self.active_stage = "PS"
        ps, ptele = fit_encrypted_federated_propensity(
            self.clients, server=self, authority=self, max_iterations=PS["max_iterations"],
            tolerance=PS["optimization_tolerance"])
        qs = secure_linear_quantiles(
            self.clients, quantiles=[PS["quantile_lower"], PS["quantile_upper"]], sample_size=ps["n_total"],
            search_min=PS["secure_rank_search_min"], search_max=PS["secure_rank_search_max"],
            search_iterations=PS["secure_rank_search_iterations"], server=self, authority=self, telemetry=ptele)
        for client in self.clients:
            client.finalize(qs)
        # Mark the robust phase at construction of the original broadcast.
        from coordinator import protected_coordinator
        original = protected_coordinator.build_tie_aware_robust_broadcast

        def robust_start(*args, **kwargs):
            self.mark("Robust")
            return original(*args, **kwargs)

        protected_coordinator.build_tie_aware_robust_broadcast = robust_start
        try:
            cox, history, agg = fit_secure_federated_cox(
                self.clients, server=self, authority=self, max_iter=CONFIG["cox"]["max_iter"],
                tolerance=LOM_CONFIG["optimization_tolerance"], robust=True,
                robust_tie_center_order=list(u.MEMBERS), robust_method="efron_tie_aware",
            )
        finally:
            protected_coordinator.build_tie_aware_robust_broadcast = original
        self.mark("Balance")
        bal, _ = secure_aggregate_balance(self.clients, layout=balance_layout(), server=self, authority=self)
        smd = aggregate_balance_statistics([bal])
        self.mark("Survival")
        grid = agg.event_times.tolist()
        layout = WeightedSurvivalStatisticsLayout(len(grid), PARAMS.integer_rounding_tolerance)
        survival, _ = secure_aggregate_weighted_survival(
            self.clients, event_times=grid, layout=layout, server=self, authority=self)
        rmst = aggregate_weighted_survival_statistics(
            [survival], tau=24., numerical_tolerance=LOM_CONFIG["plain_comparison_abs_tolerance"])
        stop = time.perf_counter()
        vals = {key: cox[field][0] for key, field in COX_FIELDS.items()}
        vals.update(PS_parameters=ps["parameters"], max_SMD_gSMD=float(smd.SMD_after_IPTW.abs().max()))
        vals[RMST] = float(rmst.weighted_RMST_difference_ADC_minus_Chemo.iloc[0])
        stage_times = {stage: end-self.starts[stage] for stage, end in
                       zip(PHASES, [self.starts[x] for x in PHASES[1:]]+[stop], strict=True)}
        return {"online_wall_seconds": stop-start, "stage_seconds": stage_times, "rounds": self.rounds,
                "values": vals, "quantiles": [qs[.01], qs[.99]], "parameter_names": ps["parameter_names"],
                "ps_iterations": ps["iterations"], "cdf_rounds": ptele.secure_rank_rounds,
                "cox_iterations": len(history), "cohort": {k: cox[k] for k in
                                                         ["n_total", "events_total", "n_adc", "n_chemo"]},
                "converged": ps["converged"] and cox["converged"], "integer_trace": self.integer_trace,
                "event_grid_for_in_memory_audit": grid}


def write(data):
    print(json.dumps(data, allow_nan=False), flush=True)


def main():
    role = sys.argv[1]
    initial = json.loads(sys.stdin.readline())
    net = Network(role, initial["session"], initial["auth"])
    actor = Coordinator(net) if role == COORD else Clinic(net, initial["center_dir"])
    listener = Listener((HOST, 0), Handler)
    listener.actor = actor
    threading.Thread(target=listener.serve_forever, daemon=True).start()
    write({"ready": True, "port": listener.server_address[1], "role": role})
    for line in sys.stdin:
        request = json.loads(line)
        operation = request["operation"]
        if operation == "stop":
            listener.shutdown()
            listener.server_close()
            return
        try:
            if operation == "endpoints":
                net.endpoints = request["endpoints"]
                result = {"ready": True}
            elif operation == "ledger":
                result = net.export()
            else:
                if role != COORD or operation not in {"setup", "run"}:
                    raise ValueError("Unsupported control operation for this role")
                result = getattr(actor, operation)()
            write(result)
        except Exception as error:
            import traceback
            # Evidence contains only coarse phase and source call sites.
            write({"error": type(error).__name__, "phase": getattr(actor, "active_stage", None),
                   "stack": [f"{Path(f.filename).name}:{f.lineno}:{f.name}"
                             for f in traceback.extract_tb(error.__traceback__)]})


if __name__ == "__main__":
    main()
