# Reproduction guide

## Set up the environment

Follow the README installation steps for Python 3.12 on Linux or WSL2. Run the commands from the repository root with the virtual environment active. [Installation](../README.md#installation)

## Generated inputs and protocol checks

The public examples cover survival analysis, TCP communication and source verification. The survival example uses 400 generated records. The separate `replay` command recalculates the primary clinical Cox inference from the bundled global summaries. [Synthetic reference results](../expected_outputs/synthetic_summary.json) · [Clinical summary](../expected_outputs/clinical_summary.json)

```bash
OUT="$(mktemp -d ../medfed-lom-output.XXXXXX)"
python -B run.py core --synthetic --output "$OUT/synthetic-core"
python -B run.py reference --synthetic --output "$OUT/synthetic-reference"
python -B run.py cost --synthetic --repeats 1 --output "$OUT/lom-synthetic"
python -B run.py roles --output "$OUT/roles"
python -B run.py audit-correction --output "$OUT/synthetic-correction"
python -B run.py verify-methods --output "$OUT/synthetic-audit"
python -B run.py verify-selection --output "$OUT/synthetic-selection"
python -B run.py replay --output "$OUT/cox-replay"
python -B run.py tests
```

Each example writes to its named output directory. The synthetic estimates are in `synthetic-core/summary.json`, the TCP measurements are in `lom-synthetic/lom_runs.csv`, and the recalculated Cox estimates are in `cox-replay/summary.json`.

If no development scenario meets the impact criteria, `verify-methods` reports `INCOMPLETE_POLICY_SELECTION` and uses H20 as a fixed reference for the remaining analysis. `verify-selection` uses directed synthetic errors to illustrate the selection rule.

## Frozen clinical analysis and confirmed corrections

The clinical workflows require authorized study data. Set `FREEZE` to the root of the supplied `publication-freeze-v3.1` bundle containing `07_reproducibility_manifests/bundle_manifest.json`. Set `OUT` to a new output directory in the authorized workspace. [Data availability and privacy](PRIVACY_RELEASE.md)

```bash
umask 077
FREEZE="/path/to/authorized/publication-freeze-v3.1"
OUT="/path/to/authorized/workspace/medfed-output"
WORKBOOK="$FREEZE/03_private_input_data/分析的数据.xlsx"
python -B run.py core --freeze-root "$FREEZE" --output "$OUT/clinical-core"
python -B run.py audit-replay --freeze-root "$FREEZE" --output "$OUT/clinical-corrections"
```

`core` fits the clinical models and writes the in-process LOM comparison to `clinical-core/S4_lom.csv`. `audit-replay` writes the results before and after correction and after full restoration to `clinical-corrections/scenario_reestimates.csv`. [Paper-to-code map](MANUSCRIPT_COVERAGE.md)

## Table 3. LOM computation and communication costs

The clinical benchmark uses one warm-up and ten measured runs on a single host over TCP loopback. Session setup and online analysis are timed separately. The benchmark reports application-layer traffic. [Paper benchmark summary](../expected_outputs/lom_table3.json)

```bash
python -B run.py cost --freeze-root "$FREEZE" --repeats 1 --output "$OUT/lom-warmup"
python -B run.py cost --freeze-root "$FREEZE" --repeats 10 --output "$OUT/lom-measured"
python -B scripts/manuscript/summarize_lom_cost.py \
  --warmup "$OUT/lom-warmup" --measured "$OUT/lom-measured" \
  --paper-cohort --output "$OUT/table3"
```

The script writes `table3_cost_summary.json` and `table3_stage_costs.csv`. For the five-process column of Supplementary Table S4, take the largest absolute error for each metric across the ten measured runs in `lom-measured/lom_acceptance.json`.

## Supplementary Table S3C. Clinical sensitivity analyses

```bash
python -B run.py clinical-sensitivity --freeze-root "$FREEZE" \
  --output "$OUT/clinical-sensitivity"
```

The command fits the weighting and age-adjusted models and reports E-values and within-center bootstrap intervals for RMST. See `summary.csv`, `rmst_bootstrap_summary.json` and `age_evalues.json` in the output directory.

Additional comparator and resampling commands are available for the authorized inputs. `bootstrap` uses a fixed number of attempts. `loco` targets a fixed number of estimable replicates.

```bash
python -B run.py prepare --workbook "$WORKBOOK" --output "$OUT/prepared"
python -B run.py local-sensitivity --center-dir "$OUT/prepared" \
  --reference-workbook "$OUT/prepared/bi_efs_reference_outputs_python.xlsx" \
  --output "$OUT/local-sensitivity"
python -B run.py bootstrap --freeze-root "$FREEZE" --output "$OUT/bootstrap"
python -B run.py loco --freeze-root "$FREEZE" --output "$OUT/loco"
```

## Verification policies. Frozen and recalibrated

Run the three audit stages in order with the same output directory. The formal audit uses the bundled frozen calibration. The targeted stress analysis also uses the clinical `core` results. [Frozen calibration parameters](../config/frozen_audit_reference.json)

```bash
AUDIT="$OUT/paper-audit"
python -B run.py stage1 --workbook "$WORKBOOK" --output "$AUDIT"
python -B run.py stage2 --workbook "$WORKBOOK" --output "$AUDIT"
python -B run.py stage3 --workbook "$WORKBOOK" --output "$AUDIT"
python -B run.py targeted --workbook "$WORKBOOK" --output "$AUDIT" \
  --core-output "$OUT/clinical-core"
```

### Table 4 from authorized scenario summaries

Calculate the estimates and confidence intervals in Table 4 from the authorized Stage 3 Parquet file. Set `AUDIT` to the directory containing the completed `stage3/` outputs.

```bash
python -B scripts/manuscript/build_policy_contrasts.py \
  --input "$AUDIT/stage3/audit_v3_replicates.parquet" --output "$OUT/table4.csv"
```

### Optional recalibration sensitivity analysis

After completing the formal audit, use this command to evaluate the same held-out scenarios with H20 under the calibration recomputed in Stage 1. The results go to a separate directory.

When recomputing the calibration, propensity-score fits near the limits of numerical estimability can affect which bootstrap draws are retained.

```bash
python -B run.py audit-recalibration --freeze-root "$FREEZE" --audit-dir "$AUDIT" \
  --output "$OUT/audit-recalibration"
```
