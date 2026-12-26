> 🇬🇧 English · 🇪🇸 [Español](es/monetary_events.md)

# Does stock market news change the consumption response?

[Download the notebook](tutorials/monetary_events.ipynb) · [Dynamic model guide](dynamic_models.md)

When expected short rates rise, a fall in stocks and a rally in stocks suggest different interpretations. Does real U.S. consumption move differently after these announcements? Estimate the **difference** and its uncertainty using reported market changes and real spending. Install `python -m pip install -e . matplotlib` at the root of the development checkout. The notebook runs offline.

## 1. Choose a window before looking at the response

The [San Francisco Fed event database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/) supplies separate factors for statements, press conferences, the combined monetary event and minutes. The snapshot dated December 18, 2026 includes 281 statements, 97 conferences, 281 combined windows and 176 minutes releases. The windows overlap. Select one. Summing a statement and a combined event would double-count news.

[Acosta, Ajello, Bauer, Loria and Miranda-Agrippino (2025)](https://www.frbsf.org/wp-content/uploads/wp2025-30.pdf) summarize intraday futures rate changes with a principal component scaled using daily changes in the one-year Treasury yield. Here +10 bp means +0.10 percentage point on that scale. The [earlier consumption exercise](incidence_comparison.md) uses a different index, scale, calendar and sample.

```python
from puremacro.hfi import usmpd_events, quarterly_surprises
from puremacro.models.observed_consumption import event_consumption_projection

events = usmpd_events("combined")
print(events.attrs["source"]["windows"])
print(events.loc["2008-01", ["surprise_pp", "sp500_sign", "unclassified"]])
print(quarterly_surprises().loc["2008Q1"])
assert events.unclassified.sum() == 21
```

The S&P 500 return is missing in 17 combined windows and exactly zero in four. Those events keep their observed rate change in `unclassified_pp`. Check `unclassified_count` even if their sum happens to cancel. There is no substitution of stock futures for a missing cash index. The sign rule is descriptive. It cannot establish what news a central bank released.

## 2. Separate events first, then sum by quarter

Apply the sign rule of [Jarociński and Karadi (2020)](https://www.aeaweb.org/articles?id=10.1257/mac.20180090) to each announcement. Opposite signs give a policy-like component. Equal nonzero signs give an information-like component. A quarter can contain both. Comparing the signs of two quarterly totals would discard that distinction.

```python
import numpy as np

meetings = usmpd_events(scheduled_only=True).loc["1996":"2019"]
quarterly = quarterly_surprises(scheduled_only=True).loc["1996Q1":"2019Q4"]
assert not quarterly.unclassified_count.any()
assert len(meetings) == 192 and len(quarterly) == 96
np.testing.assert_allclose(quarterly.surprise_pp,
                           quarterly.opposite_pp + quarterly.same_pp, atol=1e-14)
print(meetings[["opposite_pp", "same_pp"]].ne(0).sum())
print(quarterly.event_count.value_counts().sort_index())
```

Start in 1996Q1 for complete equity coverage and stop in 2019Q4 to use the pre-pandemic [real PCE data](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rcon). Restrict the analysis to scheduled meetings. This drops emergency events even when equity data exist. The sample contains 122 opposite-sign and 70 same-sign events. Empty quarters are never manufactured. The projection rejects missing quarters and unclassified events.

## 3. Test the difference directly

At each horizon \(h\), regress \(100\log(C_{t+h}/C_{t-1})\) on both contemporaneous components, a constant and four lags each of growth and the total surprise. The pooled fit imposes equal slopes. For a 10 bp surprise, the contrast is \(0.10(\hat\beta_o-\hat\beta_s)\). Its variance is \(0.01(V_{oo}+V_{ss}-2V_{os})\), using the joint Bartlett HAC covariance with \(h+1\) lags and no degrees-of-freedom adjustment.

```python
import matplotlib.pyplot as plt

result = event_consumption_projection()
print(result.loc[4].round(4))
contrast = result.xs("difference", level="term")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.axhline(0, color="0.4")
ax.errorbar(contrast.index, contrast.response, yerr=contrast.upper-contrast.response,
            fmt="o", color="#0c6558", capsize=4)
ax.set(xlabel="Quarters after the announcement", ylabel="100 × Δ log PCE",
       title="Opposite minus same sign, pointwise 95% intervals")
plt.show()

for option in ({"window": "statement"}, {"vintage": "2020Q1"}, {"lags": 2}):
    alt = event_consumption_projection(horizons=[4], **option)
    print(option, alt.loc[(4, "difference"), ["response", "se", "n"]].to_dict())
```

For the 2024Q1 PCE vintage, 88 origins remain at \(h=4\). The estimates are +0.456 and +0.478 log percentage points. Their difference is **−0.022**, with a 95% interval of **[−1.522, 1.478]**. This sample cannot distinguish the two responses precisely. The interval includes economically large differences in either direction. It reflects regression uncertainty at one horizon and treats the full-vintage factors as fixed.

**Exercise.** Does changing the event window or changing the PCE vintage move the contrast more? Compare the statement and combined estimates on the same dates. A small contrast alone cannot certify that the two mechanisms coincide.

## Verify the event data

The URLs and hashes are in `events.attrs["source"]`. With `openpyxl` installed, save the original workbook and ZIP in `RAW` and run `python tools/reference_validation/observed_usmpd.py RAW`. The script re-estimates all four factors and compares every event to the published series. Dates lacking a matching one-year yield change are excluded only from the scaling regression. The original factors still cover those meetings.
