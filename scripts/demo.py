"""Generated-data end-to-end PS/IPTW, Cox, robust variance, balance and RMST."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import expit
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from centralized.symmetric_reference import _centralized_symmetric, _plain_federated_symmetric, _cox_summary
from client.federated_iptw import ProtectedIPTWClient
from client.protected_client import BalanceStatisticsLayout, WeightedSurvivalStatisticsLayout
from coordinator.protected_auxiliary import secure_aggregate_balance, secure_aggregate_weighted_survival
from coordinator.protected_coordinator import fit_secure_federated_cox
from coordinator.federated_iptw_coordinator import fit_encrypted_federated_propensity, secure_linear_quantiles
from crypto.lom import Backend, load_lom_parameters
from evaluation.metrics import load_experiment_config, aggregate_balance_statistics, aggregate_weighted_survival_statistics


def generate_frames(seed=991, n=400):
    """Prespecified toy distribution; never reads or fits to clinical records."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({'patient_id': [f'SYNTHETIC_{i:04d}' for i in range(n)],
                      'center_id': [f'C{i % 4 + 1}' for i in range(n)]})
    for col, levels in {'sex': ['Female', 'Male'], 'tumor_grade': ['High', 'Low'],
                        't_stage': ['T2', 'T3'], 'n_stage': ['N0', 'N1'],
                        'ecog_ps': ['0', '1', '2'], 'cci_group': ['CCI_0_1', 'CCI_ge2'],
                        'multi_tumor': ['No', 'Yes'], 'her2_group': ['IHC0', 'IHC1', 'IHC2_3'],
                        'pdl1_group': ['CPS_ge1', 'CPS_lt1']}.items():
        d[col] = rng.choice(levels, n)
    d['age'] = rng.uniform(40, 80, n)
    d['bmi'] = rng.uniform(18, 32, n)
    d['egfr'] = rng.uniform(40, 110, n)
    probability = expit(.15 + .025 * (d.age - 60) + .4 * d.sex.eq('Male') - .3 * d.n_stage.eq('N1'))
    d['trt_adc'] = rng.binomial(1, probability)
    d['treatment_group'] = np.where(d.trt_adc.eq(1), 'ADC-Immuno', 'Chemo-Immuno')
    event = rng.exponential(18 * np.exp(.45 * d.trt_adc - .01 * (d.age - 60)))
    censor = rng.uniform(12, 42, n)
    d['bi_efs_event'] = (event <= censor).astype(int)
    d['bi_efs_event_type'] = d['bi_efs_event']
    # Half-month bins deliberately exercise tied events.
    d['bi_efs_time'] = np.maximum(.5, np.round(np.minimum(event, censor) * 2) / 2)
    d['iptw'] = 1.0
    return {cid: frame.reset_index(drop=True) for cid, frame in d.groupby('center_id')}


def run(frames=None, *, seed=991, output_dir=None, check_reference=True, verbose=True, input_label=None):
    started = time.perf_counter()
    experiment, _ = load_experiment_config(ROOT / 'config/experiment.yaml')
    parameters, lom_config = load_lom_parameters(ROOT / 'config/lom.yaml')
    ps_config = lom_config['federated_propensity']
    frames = generate_frames(seed=seed) if frames is None else frames
    print('centralized and plain federated PS/IPTW/Cox', flush=True)
    central, pooled = _centralized_symmetric(frames, experiment, ps_config)
    plain, plain_weights = _plain_federated_symmetric(frames, experiment, ps_config)
    authority = server = Backend(parameters, audit=True)
    clients = [ProtectedIPTWClient(cid, frame, columns=experiment['columns'],
               covariates=experiment['cox']['covariates'], balance_config=experiment['balance'],
               public_context_bytes=authority.public_context_bytes, parameters=parameters)
               for cid, frame in frames.items()]
    print('LOM propensity fit and pooled weight quantiles', flush=True)
    ps, ps_telemetry = fit_encrypted_federated_propensity(clients, server=server, authority=authority,
        max_iterations=ps_config['max_iterations'], tolerance=ps_config['optimization_tolerance'])
    qlo, qhi = ps_config['quantile_lower'], ps_config['quantile_upper']
    quantiles = secure_linear_quantiles(clients, quantiles=[qlo, qhi], sample_size=ps['n_total'],
        search_min=ps_config['secure_rank_search_min'], search_max=ps_config['secure_rank_search_max'],
        search_iterations=ps_config['secure_rank_search_iterations'], server=server, authority=authority,
        telemetry=ps_telemetry)
    cox_clients = [c.finalize_protected_cox_client(lower_threshold=quantiles[qlo], upper_threshold=quantiles[qhi],
                   public_context_bytes=authority.public_context_bytes) for c in clients]
    print('LOM Cox, robust variance, balance and weighted survival', flush=True)
    fitted, _, aggregated = fit_secure_federated_cox(cox_clients, server=server, authority=authority,
        max_iter=experiment['cox']['max_iter'], tolerance=lom_config['optimization_tolerance'],
        robust=True, robust_tie_center_order=list(frames), robust_method='efron_tie_aware')
    layout = BalanceStatisticsLayout(continuous_names=tuple(experiment['balance']['continuous']),
        binary_names=tuple(experiment['balance']['binary']),
        multicategory_levels={k: tuple(map(str, v)) for k, v in experiment['balance_multicategory_levels'].items()})
    balance, balance_telemetry = secure_aggregate_balance(cox_clients, layout=layout, server=server, authority=authority)
    smd = aggregate_balance_statistics([balance])
    grid = aggregated.event_times.tolist()
    survival, survival_telemetry = secure_aggregate_weighted_survival(cox_clients, event_times=grid,
        layout=WeightedSurvivalStatisticsLayout(len(grid), parameters.integer_rounding_tolerance),
        server=server, authority=authority)
    encrypted = {'cox': _cox_summary(fitted), 'propensity_parameters': ps['parameters'],
                 'truncation_lower': quantiles[qlo], 'truncation_upper': quantiles[qhi],
                 'SMD_rows': smd.to_dict(orient='records'), 'weighted_RMST': {}}
    for tau in (12, 18, 24):
        table = aggregate_weighted_survival_statistics([survival], tau=float(tau), numerical_tolerance=1e-6)
        encrypted['weighted_RMST'][str(tau)] = {'difference_ADC_minus_Chemo': float(table['weighted_RMST_difference_ADC_minus_Chemo'].iloc[0])}
    checks = []
    def check(label, actual, expected, tolerance):
        x, y = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        difference = float(np.max(np.abs(x - y)))
        checks.append({'check': label, 'max_abs_difference': difference, 'tolerance': tolerance,
                       'pass': bool(np.isfinite(x).all() and np.isfinite(y).all() and difference <= tolerance)})
    for name, result, tolerance in [('plain', plain, 1e-8), ('lom', encrypted, 1e-6)]:
        for metric in ['logHR', 'HR', 'robust_SE', 'CI_lower', 'CI_upper', 'P_value']:
            check(f'{name}/{metric}', result['cox'][metric], central['cox'][metric], tolerance)
        check(f'{name}/propensity', result['propensity_parameters'], central['propensity_parameters'], tolerance)
        for key in ['truncation_lower', 'truncation_upper']:
            check(f'{name}/{key}', result[key], central[key], tolerance)
        for tau in ['12', '18', '24']:
            key = 'difference_ADC_minus_Chemo'
            check(f'{name}/RMST_{tau}', result['weighted_RMST'][tau][key], central['weighted_RMST'][tau][key], tolerance)
        a = pd.DataFrame(result['SMD_rows']).set_index('variable')['SMD_after_IPTW'].sort_index()
        b = pd.DataFrame(central['SMD_rows']).set_index('variable')['SMD_after_IPTW'].sort_index()
        if not a.index.equals(b.index): raise AssertionError('Balance variables differ')
        check(f'{name}/balance', a, b, 1e-3 if name == 'lom' else tolerance)
    check('plain/individual_weights', [plain_weights[i] for i in pooled.patient_id], pooled.iptw_symmetric, 1e-8)
    lom_weights = {str(pid): float(weight) for c in cox_clients
                    for pid, weight in zip(c._plain_client._data.patient_id, c._plain_client._data.iptw_federated)}
    check('lom/individual_weights', [lom_weights[i] for i in pooled.patient_id], pooled.iptw_symmetric, 1e-6)
    if not fitted['converged']: raise AssertionError('LOM role/convergence gate failed')
    if not all(x['all_fixed_point_integers_exact'] for x in authority.audit_checks):
        raise AssertionError('LOM fixed-point integer recovery failed')
    output = {'data': input_label or 'Generated toy cohort only; no clinical inputs or fitted clinical distributions',
              'integer_sums_exact': True, 'rounds': len(authority.rows),
              'cdf_rounds': ps_telemetry.secure_rank_rounds,
              'seed': seed, 'n': sum(map(len, frames.values())), 'centers': len(frames),
              'scope': 'In-process full PS, IPTW quantiles, Cox, robust variance, balance, KM/RMST; not hospital deployment or clinical-number reproduction',
              'centralized': central['cox'], 'plain_federated': plain['cox'], 'lom_federated': encrypted['cox'],
              'checks': checks, 'all_checks_pass': all(c['pass'] for c in checks),
              'elapsed_seconds': time.perf_counter() - started}
    output['rmst_24'] = {name: result['weighted_RMST']['24']['difference_ADC_minus_Chemo']
                         for name, result in [('centralized', central), ('plain_federated', plain), ('lom_federated', encrypted)]}
    if check_reference:
        fixture = json.loads((ROOT / 'expected_outputs/synthetic_summary.json').read_text())
        for metric, value in fixture['cox'].items():
            check(f'fixed_synthetic/{metric}', central['cox'][metric], value, fixture['absolute_tolerance'])
    output['all_checks_pass'] = all(c['pass'] for c in checks)
    out = Path(output_dir) if output_dir is not None else ROOT / 'results/demo'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(output, indent=2))
    if verbose: print(json.dumps(output, indent=2))
    if not output['all_checks_pass']: raise AssertionError('See results/demo/summary.json')
    return output


if __name__ == '__main__':
    run()
    from synthetic_audit import run_audit
    run_audit(generate_frames())
