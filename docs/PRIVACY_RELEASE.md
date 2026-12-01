# Data availability and privacy

Patient-level clinical data and clinical scenario-level intermediate tables are excluded from public distribution under the study's patient-privacy and institutional data-governance requirements.

Public reproducibility materials include analysis code, software-generated synthetic examples, fixed seeds and configurations, selected global clinical reference results, the Table 3 cost summary and aggregate audit-calibration parameters. The global Cox summaries support inference arithmetic. Full clinical refitting and timing require authorized clinical inputs. The Table 4 downstream calculation uses authorized completed Stage 3 scenario summaries. [Manuscript-to-code map](MANUSCRIPT_COVERAGE.md) · [Running guide](RUNNING.md)

Keep clinical workbooks, center partitions, individual scores and weights, error-injection records, scenario rows, event grids, private keys, credentials and benchmark ledgers in the authorized local workspace. Use a separate output directory when running clinical workflows. Release archives should be generated exclusively from the reviewed public source tree. [Running guide](RUNNING.md)

Requests for access to deidentified clinical data may be directed to the corresponding author listed in the manuscript. Access is subject to the applicable institutional and ethical approvals and any required data-use agreement. Outputs derived from those inputs remain subject to the applicable data-governance conditions.

The TCP validation uses one locally keyed process per center and a coordinator. Each center generates a private key and verifies peer public-key fingerprints. The coordinator receives masked statistical vectors and can read the decoded global sums. To build the common Cox risk sets, the clients send their distinct observed event times on the study's 0.01-month grid without masks or patient identifiers. The role checks cover the single-host message boundary under the trust assumptions in Supplementary Methods S3 and Table S5.

Decoded clinical aggregates can still be sensitive, especially when few patients contribute to a sum. The release includes selected aggregate results and summarized benchmark costs. Per-round clinical statistics and raw benchmark ledgers stay in the authorized workspace.
