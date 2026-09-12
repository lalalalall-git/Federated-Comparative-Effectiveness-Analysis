"""Create restricted loopback protocol metadata from authorized local inputs."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from evaluation.metrics import load_experiment_config
from server.federated_server import create_clients


def main():
    config, root = load_experiment_config(ROOT / 'config/experiment.yaml')
    clients = create_clients(config, root)
    event_times = sorted({float(t) for client in clients for t in client.event_times()})
    path = ROOT / 'results/private_protocol/event_grid.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        'source': 'Canonical event-time union computed from authorized local data.',
        'privacy_note': 'Restricted derived data. Do not publish this file.',
        'event_times': event_times,
    }, indent=2), encoding='utf-8')
    print('Prepared restricted event grid under results/private_protocol/.')


if __name__ == '__main__':
    main()
