# Third-party data in this directory

puremacro's own code is MIT-licensed (see `LICENSE` at the repository root).
**That licence does not cover the data in this directory.** The table below is the
work of Marek Jarociński and Peter Karadi and keeps their licence, CC BY 4.0. If
you redistribute it, credit the authors, link the licence and state what you
changed.

## `jk2020_fed_announcements.csv`

Monetary policy and central bank information shocks by FOMC announcement, which
the authors publish to update their article: Jarociński, M. and Karadi, P. (2020),
"Deconstructing Monetary Policy Surprises: The Role of Information Shocks",
*AEJ: Macroeconomics* 12(2), 1-43,
[DOI 10.1257/mac.20180090](https://doi.org/10.1257/mac.20180090).

- Publisher: the authors' repository,
  [marekjarocinski/jkshocks_update_fed](https://github.com/marekjarocinski/jkshocks_update_fed).
- Source file: `shocks_fed_jk_t.csv` at commit
  [`f788aef7`](https://github.com/marekjarocinski/jkshocks_update_fed/blob/f788aef7d573f87f28b70ffc3763e73c4886a53f/shocks_fed_jk_t.csv)
  ("update Fed shocks until September 2026"), retrieved 2026-12-22.
- Terms: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
  The section "Licensing" of that repository's README states: "The source data and
  final dataset are licensed under the Creative Commons Attribution 4.0
  International License (CC BY 4.0)."
- Changes: the columns `MP_pm` and `CBI_pm` (the simple sign-restriction shocks)
  were left out and line endings are LF. The remaining values are copied digit by
  digit.

| File | SHA-256 |
| --- | --- |
| `shocks_fed_jk_t.csv`, 24,721 bytes | `c5dda24c4f359722bc56cce99df9fa80f00f4b420941d2d5502073a3c4eeef01` |
| `jk2020_fed_announcements.csv` | `854eac4f2b8ad6c2891b61d69c499befe6d91980d4761f8061674dfc15dd1c5b` |

| Column | Meaning |
| --- | --- |
| `start` | Date and time of the announcement |
| `pc1` | Policy surprise: first principal component of rate-derivative surprises, % p.a. |
| `SP500` | S&P 500 surprise in the same window, 100 x log change |
| `MP_median`, `CBI_median` | The authors' monetary policy and central bank information shocks from the median rotation |

The authors computed `MP_median` and `CBI_median` with their own Matlab code, so
they are an independent reference for `puremacro.hfi.jk_median_target`. The data
are used only by the test suite and are not part of the installed package.
