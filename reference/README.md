# Authorized clinical inputs

Clinical patient data are held under local governance. Supply the authorized
publication-freeze-v3.1 directory to the clinical analysis with
`run.py core --freeze-root BUNDLE --output PRIVATE_OUTPUT`.

To prepare partitions from the authorized source workbook, use
`run.py prepare --workbook WORKBOOK --output PRIVATE_OUTPUT`. The default
worksheet is 主要分析队列. Use `--sheet` if a governed workbook uses a different
worksheet name. The output directory receives four patient-level center CSVs
and a reference workbook. Keep these outside the code release.
