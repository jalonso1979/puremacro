# Treasury observations and vintage

The U.S. Department of the Treasury publishes daily nominal par yields in percent per annum. The bundled CSV contains the last published curve in each calendar month from January 2015 through December 2024. It retains the observation date and eight tenors from three months to ten years. These are month-end snapshots. A one-unit change in the reported yield equals 100 basis points. Treasury adopted monotone convex interpolation on December 6, 2021. The evaluation spans both curve construction methods. [Treasury methodology](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology)

The source is the historical archive retrieved December 3, 2026. It contains 8,757 dated rows, including 2,501 during 2015–2024. Sorting those rows by date and keeping the last row of each calendar month yields 120 complete observations. All eight tenors on each selected row share the same date. No interpolation or imputation enters this selection. The archive preserves the historical series as distributed on the retrieval date. Earlier publication vintages were unavailable for this exercise. [Treasury archive index](https://home.treasury.gov/interest-rates-data-csv-archive/) · [Original daily CSV](https://home.treasury.gov/system/files/276/yield-curve-rates-1990-2024.csv)

| File | SHA-256 |
| --- | --- |
| Treasury daily CSV, 555,456 bytes | `258a594eb64e9d21d9e8574b0b8580b0a5230dce56bb284ec6aa49a9a260897f` |
| Bundled month_end_par_yields.csv | `7e3e703d809496a738859482058163087764485595543fea6fdb5811302ea839` |

To verify the extraction, download the original daily CSV using the link above and run the following command. It authenticates the source bytes, selects the last observation in each month, and compares every date, maturity and yield with the bundled panel. The backtest itself reads only the bundled observations.

```sh
python -m tools.reference_validation.treasury_spread.backtest --verify-source yield-curve-rates-1990-2024.csv
```

## Reuse and attribution

The observations are the official par yields calculated and published by the U.S. Department of the Treasury. U.S. federal government works are generally in the public domain in the United States under 17 U.S.C. § 105. PureMacro’s MIT license applies to the backtest code. Credit the U.S. Department of the Treasury when reusing the data, and identify the month-end selection. [Treasury curve construction](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology) · [17 U.S.C. § 105](https://uscode.house.gov/us/usc/t17/s105/)

## 2025–2026 extension

The eight original tenors were matched across Treasury's annual CSV and XML files retrieved December 3, 2026. There were 250 shared daily rows in 2024, 249 in 2025 and 231 through December 3, 2026. Every date and all eight rates agreed between formats. The last published observation of each completed month was selected with no interpolation. All twelve 2024 month ends also matched the earlier extract. The three observations in December 2026 belong to an incomplete month and were excluded. The resulting [23-row extension](month_end_par_yields_2025_2026.csv) has SHA-256 `0ee23ffbd26ebdacb9c31b96032ab7d1a8b92943faeb4c2e28ddeb9b93e35939`. The original 2015–2024 file retains its hash above. The Treasury attribution and reuse terms apply to the extension.

| Year | Annual CSV and SHA-256 | Annual XML and SHA-256 |
| --- | --- | --- |
| 2024 | [CSV](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives/par-yield-curve-rates-2024.csv) `6775840b76cd7fd41121f61d6f6c60184eca6b2ba49954ec7372c463cbeef34d` | [XML](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives/par-yield-curve-rates-2024.xml) `f83cea1dd355da1d341bb8d939479e4e3cfe7720b043b4b8d2e80b230819dc3a` |
| 2025 | [CSV](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives/par-yield-curve-rates-2025.csv) `cf2fa3da7f160384b63d2ead698532b1d76cd9f789ce4911e2304db85b14e6d5` | [XML](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives/par-yield-curve-rates-2025.xml) `cc5379ee3ddf6f0abc6af82804a67a1d0a85f9b9b5c2fcc9d6755615c2e56972` |
| 2026 | [CSV](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives/par-yield-curve-rates-2026.csv) `05511e054e7953cd0dec90d113bc66b82119ebadfacb7746a80efe64b6993d7a` | [XML](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives/par-yield-curve-rates-2026.xml) `cda4ef1c03a198c8d4f157aa191b7d36a981ddbf363bb12651c87c79341c125e` |

The current-year source file can grow after the retrieval date. To check the selected rows, save the three annual CSVs under their original filenames in one directory and run the following from the repository root. The check compares every selected date and yield through November 2026 against the bundled panel.

```sh
python -m tools.reference_validation.treasury_spread.holdout --verify-source-dir /path/to/treasury-csvs
```
