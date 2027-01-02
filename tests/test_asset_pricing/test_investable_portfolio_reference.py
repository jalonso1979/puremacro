"""Offline checks of the issuer-page reader and the cross-universe study."""
import html
import json

import numpy as np
import pandas as pd
import pytest

from tools.reference_validation import investable_portfolio as study


def issuer_page(*, dates=study.LEVELS, split_jump=False, ticker="EWJ", stated_return=0.):
    """Synthetic issuer-shaped data. A distribution is already in fund wealth."""
    levels = np.full(len(dates), 100.)
    if split_jump:
        levels[dates >= pd.Period("2016-11", "M")] *= 4
    chart = {
        "properties": {"chartType": "MONTHLY_PERFORMANCE,NO_BENCH"},
        "dataPointsByNameMap": {
            "ticker": {"value": ticker}, "currencySymbol": {"value": "$"},
            "fundName": {"value": "iShares MSCI Japan ETF"},
            "benchmarkData": {"value": []},
            "performanceData": {"asOfDate": [int(d.strftime("%Y%m%d")) for d in dates.to_timestamp("M")],
                                "value": list(map(str, levels))},
        },
    }
    years = ("oneYear", "twoYear", "threeYear", "fourYear", "fiveYear")
    calendar = {
        "properties": {"returnTypes": "benchmarkAnnual,annualNav"},
        "dataPointsByNameMap": {key: {"asOfDate": f"{2025 - i}1231", "value": [42., stated_return]}
                                for i, key in enumerate(years)},
    }
    raw = {
        "chart": chart, "inceptionDate": {"value": "19960312"}, "returns.calendar": calendar,
        "distributions.table.exDate": {"value": [20250616]},
        "distributions.table.totalDistribution": {"value": [3.]},
    }
    objects = [{"name": tag, "fullName": "performance." + tag, **data} for tag, data in raw.items()]
    text = "reinvestment of dividends and capital gains. " \
           "Fund expenses, including management fees and other expenses were deducted"
    return (text + html.escape(json.dumps(objects, separators=(",", ":")))).encode()


def test_issuer_growth_excludes_benchmark_and_never_double_counts_cash_or_splits():
    returns, audit = study.read_fund("EWJ", issuer_page())
    assert (returns == 0).all() and len(returns) == 298
    # No quote from a later month is needed to admit the cohort.
    pd.testing.assert_series_equal(returns, study.growth_series({
        "asOfDate": [int(d.strftime("%Y%m%d")) for d in study.LEVELS.to_timestamp("M")],
        "value": [100.] * len(study.LEVELS),
    }).pct_change(fill_method=None).iloc[1:])
    assert audit["annual_nav_checks"] == 5
    assert audit["positive_distribution_rows"] == 1
    with pytest.raises(ValueError, match="reverse split"):
        study.read_fund("EWJ", issuer_page(split_jump=True))
    with pytest.raises(ValueError, match="annual NAV"):
        study.read_fund("EWJ", issuer_page(stated_return=1.))
    with pytest.raises(ValueError, match="identity"):
        study.read_fund("EWJ", issuer_page(ticker="EWI"))


@pytest.mark.parametrize("dates", [study.LEVELS[:-1], study.LEVELS.delete(100)])
def test_missing_or_truncated_series_cannot_drop_a_fund_or_invent_terminal_proceeds(dates):
    with pytest.raises(ValueError, match="terminal proceeds"):
        study.read_fund("EWJ", issuer_page(dates=dates))


def test_roster_and_training_chronology_are_fixed_before_scoring(monkeypatch):
    countries = ("Australia, Austria, Belgium, Canada, France, Germany, Hong Kong, Italy, "
                 "Japan, Malaysia, Mexico, Netherlands, Singapore, Spain, Sweden, Switzerland, "
                 "and the United Kingdom.")
    study.check_cohort(countries)
    with pytest.raises(ValueError, match="roster"):
        study.check_cohort(countries.replace("Austria, ", ""))
    rules = study.rules
    sample = pd.DataFrame(np.random.default_rng(71).normal(0, .025, (298, 17)),
                          index=study.LEVELS[1:].to_timestamp("M"), columns=list(study.COHORT))
    seen = []

    def gmv(history):
        assert len(history) == 120
        seen.append(history.index[-1].to_period("M"))
        return (history.std().rank() <= 5).astype(float) / 5

    monkeypatch.setattr(rules.reference, "minimum_variance", gmv)
    orders, fits, failures = study.targets(sample)
    assert not failures and len(seen) == len(set(seen)) == 59
    assert str(seen[0]) == "2011-02" and str(seen[-1]) == "2025-08"
    assert len(fits) == 2 * 18
    for targets in orders.values():
        assert (targets.index.to_period("M") + rules.LAG).equals(study.SCORE[::3])
    # Changing every scored return cannot alter the first decision.
    changed = sample.copy()
    changed.loc["2021-07":] *= -1
    later, _, failures = study.targets(changed)
    assert not failures
    for name in orders:
        pd.testing.assert_series_equal(orders[name].iloc[0], later[name].iloc[0], check_exact=True)


def test_failed_training_solve_remains_in_the_record(monkeypatch):
    history = pd.DataFrame(0., index=study.LEVELS[1:].to_timestamp("M"), columns=list(study.COHORT))

    def unreliable(frame):
        if frame.index[-1] == pd.Timestamp("2019-02-28"):
            raise RuntimeError("failed test solve")
        return study.ap.equal_weight(frame.columns)

    monkeypatch.setattr(study.rules.reference, "minimum_variance", unreliable)
    orders, _, failures = study.targets(history)
    assert failures[0] == {"method": study.rules.GMV, "decision": "2019-02-28",
                           "error": "failed test solve"}
    assert orders[study.rules.CONDITIONAL].isna().all().all()
