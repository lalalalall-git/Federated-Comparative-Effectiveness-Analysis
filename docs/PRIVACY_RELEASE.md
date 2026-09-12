# Data availability and privacy

The patient-level clinical data used in this study are not publicly available because they contain sensitive health information and are subject to patient-privacy and institutional data-governance restrictions.

Public reproducibility materials include analysis code, software-generated synthetic data, analysis configurations, simulation seeds, selected global clinical reference results, and aggregate audit-calibration summaries and thresholds. These materials support public verification of the implemented methods and selected summary calculations.

The repository does not provide patient-level clinical records, individual propensity scores or weights, score residuals, patient-level review lists or influence rankings, clinical error-injection manifests, local event-time statistics, or clinical scenario-level intermediate tables. Encryption keys and credentials are also excluded.

The synthetic experiments can be run without clinical-data access. Reproducing the real-cohort analyses and full clinical verification experiments requires authorized clinical inputs. The included global Cox summaries support final inference calculations; they do not replace the clinical inputs needed to refit the models. The Table 3 summary calculator requires a separately supplied scenario table, which is not included in the public materials. See the [reproduction coverage](MANUSCRIPT_COVERAGE.md) and [running guide](RUNNING.md).

Enquiries about the feasibility of clinical-data access may be directed to the corresponding author, Yuan Li (yuanlixy@csu.edu.cn). Any access would require the applicable institutional and ethical permissions and, where required, a data-use agreement. Availability is not guaranteed by a request or by the software license. Outputs produced using restricted clinical inputs remain subject to the applicable data-governance conditions.
