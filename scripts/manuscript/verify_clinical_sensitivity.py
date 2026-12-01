"""Refit and check the clinical sensitivity analyses in Supplementary Table S3C."""
import csv

from manuscript import bootstrap_rmst, clinical_sensitivity


def run(freeze_root, output):
    study = clinical_sensitivity.read_study(freeze_root)
    results, age = clinical_sensitivity.run(study, output)
    boot = bootstrap_rmst.run(study, freeze_root, output)
    manuscript = [
        ((.556, .341, .907), (3.72, 1.31, 6.11), 499),
        ((.476, .286, .791), (4.73, 1.90, 7.47), 494),
        ((.441, .260, .749), (5.17, 2.64, 7.70), 494),
    ]
    checks = []

    def check(analysis, metric, expected, actual, decimals):
        checks.append(dict(analysis=analysis, metric=metric, manuscript_value=expected,
                           recomputed_value=actual, decimals=decimals,
                           passed=round(actual, decimals) == expected))

    hr_metrics = ("HR", "robust CI lower", "robust CI upper")
    for row, (hrs, rmst, n), mode in zip(results, manuscript, bootstrap_rmst.POLICIES, strict=True):
        name = row["analysis"]
        for metric, expected, field in zip(hr_metrics, hrs, ("hr", "hr_lower_95", "hr_upper_95"), strict=True):
            check(name, metric, expected, row[field], 3)
        boot_row = boot["by_analysis"][mode]
        lo, hi = boot_row["percentile_95_interval_months"]
        for metric, expected, actual in zip(("RMST difference (months)", "RMST CI lower", "RMST CI upper"),
                                           rmst, (row["rmst24_adc_minus_chemo_months"], lo, hi), strict=True):
            check(name, metric, expected, actual, 2)
        check(name, "estimable bootstrap draws", n, boot_row["estimable_draws"], 0)

    for metric, expected, actual in zip(hr_metrics, (.557, .336, .923),
                                        (age["age_adjusted_treatment_hr"], *age["age_adjusted_robust_ci"]), strict=True):
        check("Primary IPTW + age", metric, expected, actual, 3)
    check("Primary IPTW", "E-value for HR", 2.37, age["primary_hr_E_value_common_outcome"], 2)
    check("Primary IPTW", "E-value for upper HR CI", 1.34, age["primary_upper_HR_limit_E_value_common_outcome"], 2)

    with (output / "S3C_checks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    if not all(row["passed"] for row in checks):
        raise RuntimeError("See S3C_checks.csv for differences at manuscript precision")
    print(f"Supplementary Table S3C: {len(checks)}/{len(checks)} checks passed.")
