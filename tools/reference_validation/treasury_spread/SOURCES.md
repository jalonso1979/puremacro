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
