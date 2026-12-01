# Federated comparative effectiveness analysis with privacy protection and local source verification for multicenter real-world studies

Manuscript companion code, version [v2.0.0](https://github.com/lalalalall-git/Federated-Comparative-Effectiveness-Analysis/tree/v2.0.0). [Zenodo archive](https://doi.org/10.5281/zenodo.24712981)

The repository provides centralized, plain federated and LOM-protected survival analysis, aggregate audit, local source-verification policies, and correction and reanalysis experiments. The low-overhead masking (LOM) implementation uses [Fed-BioMed v6.4.0](vendor/fedbiomed/PINNED_SOURCE.json). See the [running guide](docs/RUNNING.md) for detailed instructions.

## Installation

We analyzed the 223-patient clinical cohort on WSL2 with Python 3.12.3 and the pinned dependencies. We used the same environment for the Table 3 LOM benchmark and the public verification workflows. Numerical agreement is assessed using the prespecified tolerances.

The commands below use Bash with Python 3.12 on Linux or WSL2. See the [installation and running guide](docs/RUNNING.md#set-up-the-environment).

Run the setup commands from the repository root.

```bash
python3.12 -m venv ../medfed-lom-env
source ../medfed-lom-env/bin/activate
python -m pip install -r requirements-lock.txt
```

All commands below use the activated virtual environment. If using another environment with the pinned dependencies, substitute its Python executable. Installation requires access to packages. The experiments run locally.

## Quick start

Run the synthetic workflow and automated tests.

```bash
OUT="$(mktemp -d ../medfed-lom-output.XXXXXX)"
python -B run.py core --synthetic --output "$OUT/synthetic-core"
python -B run.py tests
```

The `core` example runs pooled, plain federated and in-process LOM analyses on the same 400 software-generated records. It checks whether splitting the computation across centers and applying LOM masking preserve the estimates within the prespecified tolerances.

In our synthetic run, all three analyses gave an HR of about 0.636 and a weighted 24-month RMST difference of about +2.502 months. The estimates and numerical checks are saved in `$OUT/synthetic-core/summary.json`. The clinical results in Section 3.1 and Supplementary Table S4 come from the separate cohort of 223 patients.

For a fuller review, use these guides in order. [1. Run the public examples](docs/RUNNING.md#generated-inputs-and-protocol-checks) · [2. Find the corresponding manuscript analysis](docs/MANUSCRIPT_COVERAGE.md) · [3. Check data availability and access](docs/PRIVACY_RELEASE.md)

<details>
<summary>Additional synthetic experiments</summary>

Run these commands individually.

```bash
python -B run.py reference --synthetic --output "$OUT/synthetic-reference"
python -B run.py verify-selection --output "$OUT/synthetic-selection"
python -B run.py verify-methods --output "$OUT/synthetic-audit"
python -B run.py cost --synthetic --repeats 1 --output "$OUT/lom-synthetic"
python -B run.py roles --output "$OUT/roles"
```

- `reference --synthetic` checks independent pooled calculations and alternative analysis methods.
- `verify-selection` checks policy selection and held-out validation using directed errors in synthetic data.
- `verify-methods` checks the audit workflow using random synthetic errors.
- `cost --synthetic` measures five-process LOM computation and communication. `lom-synthetic/lom_runs.csv` records timing, application-layer traffic and send/receive agreement.
- `roles` checks TCP message handling and key ownership.

The two policy examples check software behavior on synthetic data. The policy comparisons in Table 4 use authorized clinical Stage 3 results. [Example commands and outputs](docs/RUNNING.md#generated-inputs-and-protocol-checks)

</details>

## Reproducing manuscript results

### Public clinical summaries

| File | Contents |
| --- | --- |
| [expected_outputs/clinical_summary.json](expected_outputs/clinical_summary.json) | Main results for the 223-patient cohort, global inputs for the Cox inference check, and selected recovery counts for Table 4. |
| [expected_outputs/lom_table3.json](expected_outputs/lom_table3.json) | Recorded clinical LOM timing, communication volumes, and stage-level costs for Table 3. |

The running guide links to the [synthetic reference results](docs/RUNNING.md#generated-inputs-and-protocol-checks) and [frozen audit-calibration parameters](docs/RUNNING.md#verification-policies-frozen-and-recalibrated).

<details>
<summary>Clinical Cox inference — Table 2 and Supplementary Table S4</summary>

Recalculate the primary clinical HR, robust SE, confidence interval and P value from the included global Cox summaries.

```bash
python -B run.py replay --output "$OUT/cox-replay"
```

The output is `cox-replay/summary.json`. Check that `all_checks_pass` is `true`. This checks the final inference arithmetic from the supplied summaries.

</details>

<details>
<summary>Policy-comparison metrics — Table 4</summary>

This repository provides the code used to calculate Table 4. Recalculating the estimates and confidence intervals requires authorized access to the Stage 3 scenario-level summaries. [Calculation instructions](docs/RUNNING.md#table-4-from-authorized-scenario-summaries)

</details>

<details>
<summary>Clinical models and full audit experiments</summary>

Reproducing the clinical analyses and benchmarks requires authorized access to the study data. The main analysis validates the supplied study bundle before fitting the models. [Clinical reproduction guide](docs/RUNNING.md#frozen-clinical-analysis-and-confirmed-corrections) · [LOM costs](docs/RUNNING.md#table-3-lom-computation-and-communication-costs) · [Clinical sensitivity analyses](docs/RUNNING.md#supplementary-table-s3c-clinical-sensitivity-analyses)

</details>

## Repository structure

```text
.
├── run.py             # Main command-line entry point
├── python/            # Centralized, federated and LOM analysis implementations
├── audit/             # Calibration, verification policies and stress experiments
│   ├── stage1/        # Audit calibration and reference construction
│   ├── stage2/        # Effect-priority normalization and intermediate evaluation
│   ├── stage3/        # Policy selection and held-out validation
│   └── targeted/      # Influence-guided stress tests and scenario bootstrap
├── config/            # Analysis, LOM and frozen audit configurations
├── scripts/           # Public verification workflows and summary calculators
├── reference/         # Clinical input preparation code and input instructions
├── expected_outputs/  # Synthetic references and selected global clinical summaries
├── tests/             # Automated numerical and protocol checks
├── vendor/fedbiomed/  # Pinned upstream LOM and key agreement code
└── docs/              # Running guide, manuscript correspondence and data availability
```

Within `python/`, `client/`, `server/` and `coordinator/` implement the federated roles. The `crypto/` package adapts the upstream LOM implementation, `centralized/` provides pooled references, `distributed/` contains the five-process TCP workflow, and `simulation/` and `evaluation/` contain data generation and analytical evaluation. Clinical input preparation is documented under `reference/`. Execution writes results to the local directory set with `OUT`.

## Data availability

Patient-level clinical data and clinical scenario-level intermediate tables are not publicly distributed because of patient-privacy and institutional data-governance restrictions. Public inputs comprise software-generated synthetic data and selected global reference outputs. Enquiries about clinical-data access may be directed to Yuan Li (yuanlixy@csu.edu.cn). Access requires applicable institutional and ethical permissions. See the [privacy notes](docs/PRIVACY_RELEASE.md).

## License and citation

The project code is distributed under the [MIT License](LICENSE), copyright 2026 Chenxin Li, Jingwen Zeng, Yuan Li. Dependencies retain their own licenses. The vendored Fed-BioMed code retains its [Apache-2.0 license](vendor/fedbiomed/LICENSE.md).

Please cite the accompanying manuscript and this software using [CITATION.cff](CITATION.cff).
