"""Annualization of the Yahoo realized-volatility loader, without a network."""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from puremacro.fetch import yahoo


def _index_with_constant_volatility(annual_vol: float = 0.16) -> pd.Series:
    """Daily prices whose log returns are exactly +-annual_vol/sqrt(252)."""
    dates = pd.bdate_range("2000-01-03", "2009-12-31")
    signs = np.random.default_rng(0).choice([-1.0, 1.0], size=len(dates))
    steps = signs * annual_vol / np.sqrt(252)
    return pd.Series(100 * np.exp(np.cumsum(steps)), index=dates)


@pytest.fixture
def offline_yahoo(monkeypatch):
    prices = _index_with_constant_volatility()
    stub = types.ModuleType("yfinance")
    stub.download = lambda ticker, **kwargs: pd.DataFrame({"Close": prices})
    monkeypatch.setitem(sys.modules, "yfinance", stub)
    return prices


@pytest.mark.parametrize("freq", ["M", "Q"])
def test_realized_vol_is_the_annual_volatility_at_both_frequencies(offline_yahoo, freq):
    """Every squared daily return equals 0.16**2/252, so each period has 16% a year."""
    out = yahoo.fetch_realized_vol(["USA"], freq=freq)
    np.testing.assert_allclose(out["value"], 0.16, rtol=1e-10)
    assert set(out["variable"]) == {f"rv_{freq.lower()}"}
    assert len(out) == (120 if freq == "M" else 40)
    assert out["date"].iloc[0] == pd.Timestamp("2000-01-01")


def test_realized_vol_matches_a_hand_computation():
    prices = pd.Series([100.0, 102.0, np.nan, 99.0, 100.0],
                       index=pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01",
                                             "2024-02-02", "2024-04-01"]))
    out = yahoo._annualized_realized_vol(prices)
    january = np.sqrt(252 * np.log(1.02) ** 2)
    february = np.sqrt(252 * np.log(99 / 102) ** 2)      # over the missing 1 February
    april = np.sqrt(252 * np.log(100 / 99) ** 2)
    np.testing.assert_allclose(out, [january, february, april], rtol=1e-12)
    # March has no returns: it is absent, not a month of zero volatility.
    assert list(out.index) == list(pd.to_datetime(["2024-01-01", "2024-02-01", "2024-04-01"]))
    with pytest.raises(ValueError, match="freq"):
        yahoo._annualized_realized_vol(prices, "W")
