"""Release eligibility, first-print matching and chronological allocation checks."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro import asset_pricing as ap
from tools.reference_validation import release_portfolio as study


def _inputs():
    months = pd.period_range("2023-12", periods=3, freq="M")
    dates = pd.to_datetime(["2024-01-11 08:30", "2024-02-13 08:30", "2024-03-12 08:30"])
    releases = pd.DataFrame({"reference_month": months, "released_at": dates, "actual": [.3, .1, .2]})
    vintages = pd.DataFrame({"reference_month": months.repeat(3),
                             "forecast_at": dates.repeat(3) - pd.to_timedelta([5, 1, 0]*3, unit="D"),
                             "forecast": [.4, .2, 9., -.1, .3, 9., .1, .2, 9.]})
    return releases, vintages


def _match(r, f, **options):
    settings = dict(as_of="2024-02-13 08:30", release_unit="mom_sa_pct", forecast_unit="mom_sa_pct")
    return ap.match_inflation_releases(r, f, **(settings | options))


def test_same_instant_forecast_excluded_but_release_available_at_cutoff():
    r, f = _inputs()
    m = _match(r.iloc[::-1], f.iloc[::-1])
    assert list(m.reference_month) == list(r.reference_month[:2])
    assert_allclose(m.forecast, [.2, .3])
    assert_allclose(m.surprise, [.1, -.2])
    assert (m.forecast_at < m.index).all()
    r.loc[2, "actual"] = -.6
    f.loc[[2, 5, 7], "forecast"] = 77.
    pd.testing.assert_frame_equal(_match(r, f), m)
    assert _match(r, f, as_of="2024-01-11 08:29").empty


@pytest.mark.parametrize("issue", ["annual", "unit", "duplicate", "missing", "ambiguous",
                                   "early", "zone", "invalid"])
def test_ambiguous_dates_or_mismatched_units_raise(issue):
    r, f = _inputs()
    opts = {}
    if issue == "annual":
        opts["forecast_unit"] = "yoy_sa_pct"
    elif issue == "unit":
        opts.update(forecast_unit="bps", release_unit="bps")
    elif issue == "duplicate":
        r = pd.concat([r, r.iloc[:1]])
    elif issue == "missing":
        f = f.iloc[2:]
    elif issue == "ambiguous":
        f = pd.concat([f, f.iloc[:1]])
    elif issue == "early":
        r.loc[0, "released_at"] = pd.Timestamp("2023-11-01")
    elif issue == "zone":
        opts["as_of"] = pd.Timestamp("2024-02-13", tz="UTC")
    elif issue == "invalid":
        f.loc[1, "forecast"] = np.nan
    with pytest.raises(ValueError):
        _match(r, f, **opts)


def test_pinned_first_print_extract_and_calendar():
    saved = json.loads(study.REPORT.read_text())
    pairs = saved["source"]["pairs"]
    assert hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest() == study.PAIRS_SHA256
    result = study.match(pairs)
    assert len(result) == 131
    assert (result.forecast_at < result.index).all()
    assert (result.index.hour == 8).all() and (result.index.minute == 30).all()
    assert result.index[0] == pd.Timestamp("2014-12-17 08:30", tz=study.ZONE)
    assert result.index[-1] == pd.Timestamp("2025-10-24 08:30", tz=study.ZONE)
    assert_allclose(result.surprise.iloc[-1], .310486015759337 - .375968450928606)
    assert result.reference_month.iloc[-1] == pd.Period("2025-09", freq="M")
    check = saved["study"]
    assert check["score_months"] == 72
    assert check["first_decision"] == "2019-11-30" and check["first_return"] == "2020-01"
    assert check["last_decision"] == "2025-10-31" and check["last_return"] == "2025-12"
    results = check["results"]
    assert_allclose(check["paired_monthly_es_stress_minus_historical"]["difference"],
                    results["stress"]["monthly_es"] - results["historical"]["monthly_es"])


def test_chart_year_rollover_and_disagreement_with_independent_calendar(monkeypatch):
    monkeypatch.setattr(study, "MONTHS", pd.period_range("2025-01", periods=1, freq="M"))

    def series(name, stamps):
        return {"seriesname": name, "data": [
            {"value": value, "tooltext": f"{name}{{br}}{day}{{br}}{value}{{br}}"}
            for day, value in stamps]}

    actual = series("Actual CPI Inflation", [("01/15", ".4")])
    estimates = series("CPI Inflation", [("01/15", "9"), ("12/20", ".1"), ("01/14", ".2")])
    panel = [{"chart": {"subcaption": "2024-12", "yaxisname": "Month-over-month percent change"},
              "dataset": [actual, estimates]}]
    assert study.extract(json.dumps(panel).encode()) == [
        ["2024-12", "2025-01-14", ".2", "2025-01-15", ".4"]]
    actual.update(series("Actual CPI Inflation", [("01/16", ".4")]))
    with pytest.raises(ValueError, match="publication date mismatch"):
        study.extract(json.dumps(panel).encode())


def test_exposure_fit_and_trade_calendar_are_strictly_ordered(monkeypatch):
    # Use actual release data with a small synthetic panel for the timing test.
    pairs = json.loads(study.REPORT.read_text())["source"]["pairs"]
    obs = study.match(pairs).iloc[:67]
    monkeypatch.setattr(study, "MONTHS", study.MONTHS[:67])
    monkeypatch.setattr(study, "SCORE", study.SCORE[:8])
    dates = pd.period_range("2014-12", "2020-08", freq="M").to_timestamp("M")
    returns = pd.DataFrame(np.random.default_rng(4).normal(0., .02, (len(dates), 6)),
                           columns=list("abcdef"), index=dates)
    monkeypatch.setattr(study.reference, "panel", lambda raw: (returns, pd.Series(0., index=dates)))
    original = study.decision
    as_of = []

    def checked(history, factors):
        n = len(as_of)
        assert history.index[-1] == study._closes(study.SCORE)[n] - pd.offsets.MonthEnd(2)
        assert history.index[0] == study._closes(study.MONTHS)[n]
        assert_allclose(factors.cpi_error, obs.surprise.iloc[n:n + 60])
        as_of.append(history.index[-1])
        return original(history, factors)

    monkeypatch.setattr(study, "decision", checked)
    comparison = study.evaluate({}, obs)
    assert len(as_of) == comparison["score_months"] == 8
