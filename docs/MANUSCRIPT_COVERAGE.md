# Manuscript-to-code correspondence

This table links the manuscript's methods and analyses to executable workflows. Synthetic workflows use generated data; clinical workflows require authorized inputs. Task names identify subcommands of `run.py`. See the [running guide](RUNNING.md) for platform-specific commands, prerequisites and output locations. Numerical validation results are reported separately in [REPRODUCTION_AUDIT.md](REPRODUCTION_AUDIT.md).

## Methods and analyses

| Manuscript location | Method or analysis | Public synthetic workflow | Clinical workflow |
|---|---|---|---|
| Methods 2.1; Table 1; Supplementary Methods S1 | Input preparation and logical-client partitioning | Synthetic input generation in `verify` | `clinical` |
| Methods 2.2; Results 3.1; Figure 2A, C; Supplementary Methods S2, Tables S1–S3 and Figure S1 | PS estimation, pooled weight truncation, IPTW, weighted Cox, robust variance, balance and survival/RMST | `verify`, `verify-reference` | `clinical`, `core` |
| Table 2; Figure 2B; Supplementary Methods S4 and Table S6 | Center-specific propensity estimation and center-specific Cox/meta-analysis comparators | `verify-reference` | `core` |
| Figure 2D; Supplementary Methods S2–S3 and Tables S4–S5 | Centralized, plain-federated and CKKS numerical comparisons | `verify`, `verify-reference` | `core` |
| Separate-process comparison in Supplementary Table S4 | Post-weight six-process, single-host communication | No synthetic entry point | `rpc` |
| Methods 2.3; Supplementary Methods S5 and Table S13 | Aggregate audit, calibration, LOCO and two-axis assessment | Audit calculations in `verify`; heterogeneity controls in `verify-methods` | `stage1`, `stage2`, `stage3` |
| Figure 1C; Supplementary Methods S6–S7 and Algorithm S1 | E1–E5 error injection, P0–P3 source verification, correction and reanalysis | `verify`, `verify-methods` | `stage2`, `stage3` |
| Methods 2.5; Supplementary Table S7 | Candidate selection, freezing and validation | `verify-selection` (directional synthetic control) | `stage3` |
| Table 3; Figure 3A, C–D; Supplementary Methods S9 and Table S8 | Fixed-budget policy evaluation and paired scenario-cluster bootstrap | `verify-methods`, `verify-selection` | `stage3`, `targeted` |
| Figure 3B; Supplementary Table S9 and Figure S3 | Error-domain performance, trigger and sentinel decomposition | `verify-methods` | `stage3` |
| Results 3.2; Supplementary Table S10 | Error-free heterogeneity controls | `verify-methods` | `stage3` |
| Figure 4; Supplementary Methods S8, Table S11 and Figure S4 | Influence-guided perturbations, matched random references and restoration | `verify-methods` | `targeted` |
| Supplementary Methods S9 and Figure S2 | Clinical bootstrap uncertainty and LOCO diagnostics | Synthetic calibration and LOCO calculations in `verify`; not the clinical bootstrap distribution | `bootstrap`, `stage1` and reference-analysis modules |
| Supplementary Table S12 | Numerical and protocol checks | `tests` | `tests` with clinical prerequisites |

The clinical tasks depend on prepared inputs and preceding stages; use the [clinical execution sequence](RUNNING.md#3-clinical-reproduction-with-authorized-inputs). References to figures identify their underlying analyses; drawing scripts and publication layouts are not included.

## Summary-based calculations

| Manuscript result | Entry point | Input and calculation scope |
|---|---|---|
| Primary Cox inference in Table 2 / Supplementary Table S4 | `replay` | Included global Cox summaries; final HR, SE, CI and P arithmetic, without model refitting |
| Three P3-versus-P0 comparison metrics and confidence intervals in Table 3 | `scripts/recompute_table3.py` | Authorized ten-field paired-scenario table, not included publicly; see the [command and schema](RUNNING.md#4-table-3-calculation-from-scenario-summaries) |

Synthetic workflows demonstrate the corresponding methods rather than the manuscript's clinical effect sizes or policy-performance estimates. The directional selection control differs from the random-error experiment; its scope and nonestimable results are described in the [experiment specifications](RUNNING.md#extended-experiments-and-selection-limits). Clinical input access is described in [data availability](PRIVACY_RELEASE.md).
