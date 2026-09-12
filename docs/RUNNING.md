# Reproduction guide

Run the commands below from the repository directory unless stated otherwise.

## 1. Set up the environment

Use Python 3.12 with the dependencies pinned in `requirements.txt`. Choose either Linux/WSL2 or native Windows; both platforms have been tested for the public workflows. Use the matching setup instructions below. Tested versions and numerical comparisons are listed in [validation results](REPRODUCTION_AUDIT.md).

### Linux / WSL2

From the directory containing this repository:

```bash
cd medfed-survival
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

If the pinned dependencies are already installed in an activated Python 3.12 environment, skip environment creation and installation. Installation needs package access; the analyses run locally. Paths resolve from the repository root. Run commands one at a time and continue only after each succeeds.

### Windows (PowerShell)

From the directory containing the repository:

```powershell
cd medfed-survival
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe run.py verify
.\.venv\Scripts\python.exe run.py tests
```

These commands use the virtual environment's interpreter directly; PowerShell activation is not required. Choose the matching platform block in the following sections. The Windows test configuration uses 64-bit Python 3.12.

## 2. Public experiments and verification

Run these commands individually. The verification workflows generate synthetic inputs; `replay` instead reads supplied global clinical summaries. None of these commands reads patient-level clinical records. Output folders below are relative to `results/`.

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe run.py verify
.\.venv\Scripts\python.exe run.py verify-reference
.\.venv\Scripts\python.exe run.py verify-selection
.\.venv\Scripts\python.exe run.py verify-methods
.\.venv\Scripts\python.exe run.py tests
.\.venv\Scripts\python.exe run.py replay
```

**Linux / WSL2 (activated environment)**

```bash
python run.py verify
python run.py verify-reference
python run.py verify-selection
python run.py verify-methods
python run.py tests
python run.py replay
```

| Command | Evidence and interpretation |
|---|---|
| `verify` | `verification/REPORT.md` and `summary.json`; `all_checks_pass: true`. Three clean seeds (991–993), audit and corrected P3 analyses; numerical results are summarized in [validation results](REPRODUCTION_AUDIT.md) |
| `verify-reference` | `reference_comparators/summary.json`; `all_checks_pass: true`. Independent-formula and comparator checks; synthetic survival and balance profiles are also exported |
| `verify-selection` | `selection_control/REPORT.md` and `summary.json`; `selection_process_verified: true`. Directional synthetic error control with actual injection, candidate comparison, policy freezing and validation. This is a directional functional control, not a clinical or random-error performance estimate |
| `verify-methods` | `synthetic_methods/REPORT.md` and `summary.json`. Check `execution_checks_pass` separately from `status`. Current random-error selection is `INCOMPLETE_POLICY_SELECTION`, not a successful empirical selection |
| `tests` | Read the terminal test summary. Tests requiring unavailable clinical inputs or historical modules are explicitly skipped; observed counts are recorded in [validation results](REPRODUCTION_AUDIT.md) |
| `replay` | `replay/summary.json`; `all_checks_pass: true`, tolerance 1e-12. Recalculates clinical HR, SE, CI and P from final global logHR/information/meat; does not refit PS/Cox or validate clinical RMST, CKKS or policies |

`demo` is an optional smaller workflow; replace `verify` with `demo` in the command for your platform. Both `results/demo/summary.json` and `audit_summary.json` should report `all_checks_pass: true`. It uses seed 991 and the same small audit example, without all the extra verification commands.

### Numerical and correction checks

Plain-federated comparisons use tolerance 1e-8; CKKS uses 1e-6 except balance (1e-3). Checks cover PS parameters, quantiles, individual synthetic weights, six Cox inference metrics, balance and RMST at 12/18/24 months. Fresh encryption keys can change tiny floating-point differences. Seed 991 uses a saved regression reference; seeds 992/993 do not require a fixed expected HR.

`verification/correction_comparison.csv` shows clean, corrupted and corrected estimates. `policy_before_after.csv` covers all 120 policy/budget runs; `hr` and `rmst_difference_24m` are post-review estimates. Five fixed P3 scenarios at the 10% review budget receive three-method reanalysis; other policy rows use plain federation. Empty review must leave input unchanged; full restoration must recover input and estimates. Partial review need not improve every estimate or favor P3. A test deliberately biases a federated HR and requires the check to fail.

### Extended experiments and selection limits

`verify-methods` runs 45 development and 45 held-out error scenarios at 5%/10%/20%, with three repetitions per cell, C1 and the first mechanism per error domain. It also runs six development and six held-out H1–H3 error-free controls, producing 540 policy/budget rows and domain/trigger/sentinel summaries. The 200-repetition bootstrap preserves paired scenario clusters and strata. Nonestimable metric repetitions are counted, not replaced; their sum is not a count of distinct failed resampling draws.

Its targeted experiment ranks all eligible synthetic C1 records for T1–T3, tests k=1/2/3 and ten matched random draws per case: nine targeted cases, 90 random cases, 72 review rows and nine complete-restoration checks. See `targeted_comparison.csv`, `targeted_verification.csv` and `targeted_restoration.csv` in that command's output folder.

The random-error synthetic cohort has no impactful development scenarios. Its selection criterion is undefined: `selected_policy` is null, and H20 is retained only as a fixed reference. The separate `verify-selection` control samples errors from 30 high-influence records whose treatment-label alteration increases synthetic logHR, retaining 5%/10%/20% rates and distinct development/validation seeds. This explicitly directional mechanism exercises selection; it does not replace the random-error result. Artificial rule tests separately cover fallback and pairing logic.

### Scope and run handling

Public workflows are functional experiments on generated data, not a full clinical simulation study or hospital deployment. The six-process code is present, but there is no public synthetic six-process entry point. Original publication artwork is not regenerated. See the [manuscript coverage map](MANUSCRIPT_COVERAGE.md) and [known differences](REPRODUCTION_AUDIT.md).

Outputs are overwritten on rerun. Inspect reports from a completed run, not stale intermediate files left after failure; verification entry points remove their previous top-level success reports before starting.

## 3. Clinical reproduction with authorized inputs

The manuscript's clinical reference results come from the original frozen Windows 11 / Python 3.12.13 analysis. Use the corresponding clinical inputs and frozen configuration to reproduce these reference results.

The input workbook must be `reference/分析的数据.xlsx`, with sheet `主要分析队列`. The governed clinical input is not supplied publicly; see [input instructions](../reference/README.md). With authorized access, run in this order:

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe run.py clinical
.\.venv\Scripts\python.exe run.py core
.\.venv\Scripts\python.exe run.py bootstrap
.\.venv\Scripts\python.exe run.py rpc
.\.venv\Scripts\python.exe run.py stage1 --workers 4
.\.venv\Scripts\python.exe run.py stage2 --workers 4
.\.venv\Scripts\python.exe run.py stage3 --workers 4
.\.venv\Scripts\python.exe run.py targeted --workers 4
.\.venv\Scripts\python.exe run.py tests
```

**Linux / WSL2 (activated environment)**

```bash
python run.py clinical
python run.py core
python run.py bootstrap
python run.py rpc
python run.py stage1 --workers 4
python run.py stage2 --workers 4
python run.py stage3 --workers 4
python run.py targeted --workers 4
python run.py tests
```

`clinical` prepares center data; `core` fits the primary models and comparators; `bootstrap` assesses uncertainty; `rpc` checks the post-weight local loopback prototype. `stage1`–`stage3` run calibration and verification-policy experiments; `targeted` runs targeted stress and cluster-bootstrap comparisons. These full experiments are substantially longer than the demo. Run dependent audit stages sequentially; `--workers` controls local parallelism.

Primary outputs are in `results/jbi_v3/` and `results/method_comparators/`; audit workbooks/parquets are in `results/audit/stage1/`, `stage2/`, `stage3/` and `targeted/`. The headline clinical target is HR **0.556045**, robust SE **0.249764**, 95% CI **0.340808–0.907213**, with weighted 24-month RMST contrast **3.715043 months**. Publication artwork is not regenerated.

## 4. Table 3 calculation from scenario summaries

`scripts/recompute_table3.py` calculates three P3-versus-P0 contrasts at 5%, 10% and 20% review budgets: error-yield ratio, impactful-error recall difference, and inferential-state recovery difference. It resamples paired scenarios within strata, using 2,000 repetitions and seed 65000001 by default. This verifies downstream performance calculations, not upstream error injection, source review or clinical model fitting.

The clinical scenario table is **not included**. The command below requires a separately supplied, authorized input and is not needed for the synthetic quick start:

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe scripts/recompute_table3.py --input "C:\path\to\authorized_table3_summaries.parquet" --output results/table3/metrics.csv
```

**Linux / WSL2 (activated environment)**

```bash
python scripts/recompute_table3.py --input /path/to/authorized_table3_summaries.parquet --output results/table3/metrics.csv
```

Replace the example input path with the location of the authorized table. CSV is also supported. Input must contain exactly these ten fields:

| Fields | Meaning |
|---|---|
| `scenario_id`, `stratum_id` | Stable scenario pairing and resampling stratum labels |
| `strategy` | `P0_stratified_random` or `P3_tiered_hybrid` |
| `review_budget_fraction` | 0.05, 0.10 or 0.20 |
| `review_count`, `true_error_count` | Reviewed records and injected errors in the scenario |
| `reviewed_error_count`, `reviewed_impactful_error_count` | Detected errors and detected impactful errors |
| `scenario_impactful`, `inferential_state_restored` | Boolean indicators (or 0/1) from the upstream experiment |

Each scenario must have both policies at all three budgets, with consistent stratum, true-error count and impact status. Labels must retain the canonical scenario/stratum sorting if exact fixed-seed bootstrap agreement is required. Relabeling strata in a different order can change the seeded bootstrap draws. Nonestimable intervals remain missing and failed repetitions are counted explicitly.

The output contains nine metric/budget rows with point estimates, percentile confidence limits and estimable/failed repetition counts. Comparison results are reported in [numerical validation](REPRODUCTION_AUDIT.md). Input sharing remains subject to the conditions in [data availability](PRIVACY_RELEASE.md).

## Data, code and citation

Clinical inputs and outputs derived from them remain subject to the applicable [data-access conditions](PRIVACY_RELEASE.md). See [numerical validation](REPRODUCTION_AUDIT.md) for verified outputs and reproduction conditions. Clinical held-out analyses use the supplied frozen calibration configuration.

The project code is distributed under the [MIT License](../LICENSE). See [CITATION.cff](../CITATION.cff) for author information and cite the accompanying manuscript and archived code version when available. Clinical-data access is subject to the conditions described in the [data availability statement](PRIVACY_RELEASE.md).

