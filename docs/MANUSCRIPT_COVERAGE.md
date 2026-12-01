# Manuscript-to-code correspondence

The table links the main analyses in the manuscript and supplementary appendix to their code entry points. Commands refer to subcommands of `run.py`. The running guide provides input requirements, runnable examples and output locations. [Command-line entry point](../run.py) · [Running guide](RUNNING.md) · [Data access](PRIVACY_RELEASE.md)

| Manuscript location | Analysis | Entry point |
| --- | --- | --- |
| Results 3.1, Table 2, Figure 2A–C and Supplementary Table S3 Parts A–B | Main survival analysis and comparators | `core` fits the models. `reference --synthetic` illustrates the comparator analyses. `replay` recalculates primary Cox inference from the public clinical summaries. |
| Figure 2D and Supplementary Table S4 | Numerical agreement with the independent pooled reference | `core` computes the in-process comparison. `cost` records the five-process TCP comparisons. [Clinical analysis and S4](RUNNING.md#frozen-clinical-analysis-and-confirmed-corrections) |
| Figure 1B, Table 3 and Supplementary Table S5 | LOM protocol, computation and communication costs | `roles` illustrates message handling and key ownership. `cost` runs the five-process benchmark. [Benchmark procedure](RUNNING.md#table-3-lom-computation-and-communication-costs) |
| Supplementary Table S3 Part C and Figure S2 | Clinical sensitivity analyses and resampling diagnostics | `clinical-sensitivity` fits the alternative models. `bootstrap` and `loco` provide separate resampling diagnostics. [Clinical sensitivity analyses](RUNNING.md#supplementary-table-s3c-clinical-sensitivity-analyses) |
| Results 3.2–3.3, Figures 1C–D and 3, and Supplementary Tables S7–S10 | Audit calibration, source verification and evaluation on held-out scenarios | `stage1`, `stage2` and `stage3` implement the clinical audit workflow. `verify-methods` and `verify-selection` illustrate these methods with synthetic data. [Audit workflow](RUNNING.md#verification-policies-frozen-and-recalibrated) |
| Table 4 | Comparison of the hybrid and stratified random review policies | `scripts/manuscript/build_policy_contrasts.py` uses authorized Stage 3 scenario summaries to calculate the estimates and confidence intervals. [Table 4 calculation](RUNNING.md#table-4-from-authorized-scenario-summaries) |
| Results 3.4, Figure 4 and Supplementary Table S11 | Targeted stress testing and reanalysis after correction | `targeted` compares influence-guided errors with matched random scenarios. `audit-replay` re-estimates two representative correction scenarios. |
