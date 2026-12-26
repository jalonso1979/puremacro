"""Offline OECD replay against a separate calculation from the raw levels."""
from collections import defaultdict
import csv
import gzip
from statistics import quantiles

import numpy as np
import pandas as pd
import pytest

from tools.reference_validation.gdp_vintages import SOURCE, load_growth, pooled_wis, ranking_table, replay


def test_gdp_vintage_replay_against_calendar_keyed_levels():
    # Independent path: CSV reader, explicit year-ago keys, inclusive order
    # statistics, and pinball losses instead of interval arithmetic.
    raw = {code: defaultdict(dict) for code in ("MEX", "USA", "CAN")}
    with gzip.open(SOURCE, "rt", encoding="utf-8") as f:
        for code, _, quarter, edition, value in csv.reader(f):
            if code in raw:
                t = 4 * int(quarter[:4]) + int(quarter[-1]) - 1
                raw[code][int(edition)][t] = float(value)
    runs = {}
    levels = [.05, .25, .5, .75, .95]
    gaps = set()
    for code, panel in load_growth().items():
        growth = {
            ed: {t: 100 * (val / data[t-4] - 1) for t, val in data.items() if t-4 in data}
            for ed, data in raw[code].items()
        }
        run = replay(panel, revision_months=12)
        old = replay(panel)
        pd.testing.assert_frame_equal(run.details[old.details.columns], old.details)
        pd.testing.assert_frame_equal(run.quantiles, old.quantiles)
        runs[code] = run.details
        assert run.details.shape[0] == 128
        assert set(run.details.index.get_level_values("target").to_period("Q")) == set(
            pd.period_range("2010Q1", "2025Q4", freq="Q")
        )
        for (model, origin, target), row in run.details.iterrows():
            t = target.year * 4 + target.quarter - 1
            cutoff = target.year * 100 + target.quarter * 3
            assert origin == row.last_vintage == target.to_period("Q").end_time.normalize()
            known = growth[cutoff]
            last = max(known)
            h = t - last
            if h != 1:
                gaps.add((code, str(target.to_period("Q")), h))
            sample = [known[j] for j in range(last - 39, last + 1)]
            if model == "changes":
                sample = [known[last] + (known[j] - known[j-h]) for j in range(last - 39, last + 1)]
            cuts = quantiles(sample, n=100, method="inclusive")
            q = [cuts[i-1] for i in (5, 25, 50, 75, 95)]
            np.testing.assert_allclose(run.quantiles.loc[(model, origin, target)], q, atol=1e-11, rtol=0)
            first = min(ed for ed, data in growth.items() if t in data)
            assert first > cutoff
            editions = {"first": first, "latest": 202608}
            assert int(row.fixed_cutoff.strftime("%Y%m")) == first + 100
            assert row.fixed_censored == (first + 100 > 202608)
            if row.fixed_censored:
                assert pd.isna(row.fixed_vintage) and pd.isna(row.wis_fixed)
            else:
                editions["fixed"] = first + 100
            for label, ed in editions.items():
                y = growth[ed][t]
                wis = 2 * sum((y-x) * (p - (y < x)) for x, p in zip(q, levels)) / len(q)
                assert int(row[label + "_vintage"].strftime("%Y%m")) == ed
                np.testing.assert_allclose([row[label], row["error_" + label], row["wis_" + label]],
                                           [y, y - q[2], wis], atol=1e-11, rtol=0)
    assert gaps == {("MEX", "2014Q4", 2), ("MEX", "2023Q4", 2),
                    ("USA", "2025Q4", 2), ("CAN", "2015Q2", 2)}
    details = pd.concat(runs, names=["country"])
    assert details.fixed_censored.sum() == 14
    matched = details.loc[~details.fixed_censored]
    assert len(matched) == 2 * 185
    np.testing.assert_allclose(
        matched.groupby("model")[["wis_first", "wis_fixed", "wis_latest"]].mean().loc[["changes", "historical"]],
        [[1.200081, 1.242529, 1.335111], [1.271997, 1.270739, 1.321854]], atol=5.1e-7, rtol=0,
    )
    comparisons = ranking_table(details)
    assert comparisons.periods.eq(61).all() and comparisons.cases.eq(183).all()
    assert set(comparisons.block_length) == {4, 8}
    # Independent chronological lookup. The two 2025Q2 cases only enter the
    # unbalanced means above. No rows from partial quarters enter inference.
    balanced = matched.loc[matched.index.get_level_values("target") < "2025-04-01"]
    assert len(balanced) == 2 * 183
    broken = matched.copy()
    broken.loc[broken.index[0], "wis_fixed"] = np.nan
    with pytest.raises(ValueError, match="finite scores"):
        ranking_table(broken)
    for col in ("first", "fixed", "latest", "latest_minus_first"):
        scores = (balanced.wis_latest - balanced.wis_first if col == "latest_minus_first"
                  else balanced["wis_" + col])
        wide = scores.unstack("model")
        gap = (wide.changes - wide.historical).groupby("target").mean().to_numpy()
        for row in comparisons.loc[comparisons.edition == col].itertuples():
            full, rem = divmod(len(gap), row.block_length)
            def block_variance(k):
                sums = [np.roll(gap, -j)[:k].sum() for j in range(len(gap))]
                return np.var(sums)
            se = np.sqrt(full * block_variance(row.block_length) + block_variance(rem)) / len(gap)
            np.testing.assert_allclose([row.difference, row.std_error], [gap.mean(), se], atol=1e-12, rtol=0)
            if col == "latest_minus_first" and row.block_length == 4:
                # Directly form the paired resamples without using the library
                # index generator or the standardized maximum statistic.
                starts = np.random.default_rng(20261213).integers(len(gap), size=(9999, full + 1))
                ids = (starts[..., None] + np.arange(4)).reshape(9999, -1)[:, :len(gap)] % len(gap)
                distances = np.abs(gap[ids].mean(axis=1) - gap.mean())
                radius = np.sort(distances)[9499]
                np.testing.assert_allclose([row.lower, row.upper], gap.mean() + np.array([-radius, radius]),
                                           atol=1e-12, rtol=0)
                assert row.p_adjusted == (1 + (distances >= abs(gap.mean())).sum()) / 10000
    pooled = pooled_wis(details)
    np.testing.assert_allclose(pooled.loc[["historical", "changes"]], [
        [1.24597203675647, 1.29411698016787, .592714700942493, .673007028824764],
        [1.17647725074732, 1.30643131506808, .449682544996821, .547469002039866],
    ], atol=1e-11, rtol=0)
