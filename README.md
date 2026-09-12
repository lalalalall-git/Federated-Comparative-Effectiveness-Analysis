# Federated survival analysis with local source verification

Companion code for **Privacy-preserving federated comparative effectiveness analysis with local source verification under multicenter data sharing constraints**.

The repository provides centralized, federated and CKKS-protected survival analysis, aggregate audit, local source-verification policies, and correction and reanalysis experiments. See the [running guide](docs/RUNNING.md) for detailed instructions.

## Installation

The manuscript's clinical results are based on the original frozen analysis performed on Windows 11 (64-bit) with Python 3.12.13. The public reproducibility workflows have been tested on native Windows 11 (Python 3.12.5) and Linux/WSL2 (Python 3.12.3), using the pinned dependencies. Either platform can be used for the public examples; numerical agreement is assessed within the specified tolerances rather than by exact floating-point equality.

The commands below use Windows PowerShell. For Linux/WSL2, see the [installation and running guide](docs/RUNNING.md#linux--wsl2).

From the directory containing the repository:

```powershell
cd medfed-survival
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
```

All commands below use the repository-local `.venv` interpreter. If using another environment with the pinned dependencies, substitute its Python executable. Installation requires access to packages; the experiments run locally.

## Quick start

Run the synthetic workflow and automated tests:

```powershell
.\.venv\Scripts\python.exe run.py verify
.\.venv\Scripts\python.exe run.py tests
```

The workflow generates synthetic data, compares centralized, plain-federated and CKKS analyses, and exercises error injection, audit, P0–P3 verification, correction and reanalysis. Results are written to `results/verification/`; read `REPORT.md` and check that `summary.json` reports `all_checks_pass: true`. Tests requiring unavailable clinical inputs or historical modules are explicitly skipped.

The two commands above provide the basic functional checks. To run all public verification workflows, follow [Section 2 of the running guide](docs/RUNNING.md#2-public-experiments-and-verification). For correspondence with manuscript analyses, see the [manuscript-to-code map](docs/MANUSCRIPT_COVERAGE.md).

Synthetic experiments verify method execution; their effect estimates and policy performance are not the manuscript's clinical results.

<details>
<summary>Additional synthetic experiments</summary>

Run these commands individually:

```powershell
.\.venv\Scripts\python.exe run.py verify-reference
.\.venv\Scripts\python.exe run.py verify-selection
.\.venv\Scripts\python.exe run.py verify-methods
```

- `verify-reference`: independent pooled calculations and alternative analysis methods.
- `verify-selection`: candidate selection, freezing and validation using a directional synthetic error control, with paired bootstrap.
- `verify-methods`: random-error experiments, heterogeneity controls, trigger/sentinel summaries, targeted stress and bootstrap.

See the [running guide](docs/RUNNING.md#2-public-experiments-and-verification) for outputs, success criteria and scenario coverage.

</details>

## Reproducing manuscript results

The following entry points correspond to the main manuscript and supplementary analyses and distinguish summary-based calculations from full analyses requiring authorized inputs. See the [coverage map](docs/MANUSCRIPT_COVERAGE.md) and [reproduction notes](docs/REPRODUCTION_AUDIT.md) for detailed correspondence and known differences. Original publication artwork is not regenerated.

<details>
<summary>Clinical Cox inference — Table 2 and Supplementary Table S4</summary>

Recalculate the primary clinical HR, robust SE, confidence interval and P value from the included global Cox summaries:

```powershell
.\.venv\Scripts\python.exe run.py replay
```

Output: `results/replay/summary.json`, with `all_checks_pass: true`. This checks final inference arithmetic; it does not refit the clinical models or recompute every comparator in these tables.

</details>

<details>
<summary>Policy-comparison metrics — Table 3 (requires authorized scenario summaries)</summary>

Recalculate three P3-versus-P0 metrics and their paired-bootstrap confidence intervals:

```powershell
.\.venv\Scripts\python.exe scripts/recompute_table3.py --input "C:\path\to\authorized_table3_summaries.parquet" --output results/table3/metrics.csv
```

Replace `C:\path\to\authorized_table3_summaries.parquet` with the actual authorized input path. The clinical scenario input is not included. See the [input specification](docs/RUNNING.md#4-table-3-calculation-from-scenario-summaries). This calculation uses completed experiment summaries; it does not rerun the upstream audit or clinical models.

</details>

<details>
<summary>Clinical models and full audit experiments (requires authorized clinical inputs)</summary>

The clinical workflow includes model comparisons, generation of 2,160 held-out controlled-error scenarios, policy development and validation, heterogeneity controls, targeted stress and bootstrap evaluation. Relevant analyses support Tables 2–3 and Supplementary Tables S4, S6–S11.

Prepare the authorized input described in the [clinical reproduction guide](docs/RUNNING.md#3-clinical-reproduction-with-authorized-inputs), then follow its command sequence. The guide covers `clinical`, `core`, `bootstrap`, `rpc`, `stage1`, `stage2`, `stage3` and `targeted`, including prerequisites and output locations. These experiments take substantially longer than the quick start.

</details>

## Repository structure

```text
medfed-survival/
├── run.py             # Main command-line entry point
├── python/            # Centralized, federated and CKKS analysis implementations
├── audit/             # Calibration, verification policies and stress experiments
│   ├── stage1/        # Audit calibration and reference construction
│   ├── stage2/        # Effect-priority normalization and intermediate evaluation
│   ├── stage3/        # Policy selection and held-out validation
│   └── targeted/      # Influence-guided stress tests and scenario bootstrap
├── config/            # Analysis, encryption and frozen audit configurations
├── scripts/           # Public verification workflows and summary calculators
├── reference/         # Clinical input preparation code and input instructions
├── expected_outputs/  # Synthetic references and selected global clinical summaries
├── tests/             # Automated numerical and protocol checks
└── docs/              # Running guide, manuscript correspondence and data availability
```

Within `python/`, `client/`, `server/` and `coordinator/` implement the federated roles; `crypto/` provides encryption support, `centralized/` provides pooled references, `distributed/` contains the single-host process prototype, and `simulation/` and `evaluation/` contain data generation and analytical evaluation. Clinical inputs are not included in `reference/`. Execution creates `results/` locally.

## Data availability

Patient-level clinical data and clinical scenario-level intermediate tables are not publicly distributed because of patient-privacy and institutional data-governance restrictions. Public inputs comprise software-generated synthetic data and selected global reference outputs. Enquiries about clinical-data access may be directed to Yuan Li (yuanlixy@csu.edu.cn); any access requires applicable institutional and ethical permissions. See the [privacy notes](docs/PRIVACY_RELEASE.md).

## License and citation

The project code is distributed under the [MIT License](LICENSE), copyright 2026 Chenxin Li, Jingwen Zeng, Yuan Li. Dependencies retain their own licenses.

The source code is available at [https://github.com/lalalalall-git/medfed-survival](https://github.com/lalalalall-git/medfed-survival). Please cite the accompanying manuscript and this software using [CITATION.cff](CITATION.cff). The manuscript-associated release [v1.0.0](https://github.com/lalalalall-git/medfed-survival/releases/tag/v1.0.0) is archived in Zenodo: [10.5281/zenodo.22728923](https://doi.org/10.5281/zenodo.22728923).
