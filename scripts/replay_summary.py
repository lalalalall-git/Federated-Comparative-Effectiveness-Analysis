"""Reconstruct final Cox inference from global summaries; does not refit a model."""
from pathlib import Path
import json
import math
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]


def reconstruct(logHR, information, sandwich_meat):
    if not all(math.isfinite(x) for x in [logHR, information, sandwich_meat]):
        raise ValueError('Summary inputs must be finite')
    if information <= 0 or sandwich_meat <= 0:
        raise ValueError('Information and sandwich meat must be positive')
    se = math.sqrt(sandwich_meat) / information
    z = float(norm.ppf(.975))
    return {'logHR': logHR, 'HR': math.exp(logHR), 'robust_SE': se,
            'CI_lower': math.exp(logHR - z * se), 'CI_upper': math.exp(logHR + z * se),
            'P_value': float(2 * norm.sf(abs(logHR / se)))}


def main():
    fixture = json.loads((ROOT / 'expected_outputs/clinical_summary.json').read_text())
    actual = reconstruct(**fixture['cox_summary_replay_inputs'])
    differences = {k: abs(v - fixture['cox'][k]) for k, v in actual.items()}
    result = {'scope': 'Final global Cox-summary arithmetic only. Does not refit clinical PS/Cox, verify CKKS, or regenerate RMST/verification policies.',
              'recomputed': actual, 'max_absolute_difference': max(differences.values()),
              'all_checks_pass': all(x <= 1e-12 for x in differences.values())}
    out = ROOT / 'results/replay'; out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result['all_checks_pass']: raise AssertionError('Summary reconstruction failed')


if __name__ == '__main__': main()
