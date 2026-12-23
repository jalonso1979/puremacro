"""Panel local projections measure lags and horizons in periods, not in rows."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.lp import (
    cce_panel_lp,
    lp_did,
    lp_iv_lewbel,
    mean_group_panel_lp,
    panel_lp,
    panel_lp_dk,
    panel_lp_iv,
)
from puremacro.lp._panel_helpers import fill_panel_gaps, period_numbers
from puremacro.lp.distributional import estimate_distributional_lp
from puremacro.lp.panel import lp_panel_regime_interaction

_HS = [0, 1, 4]


def _panel(seed: int = 0, N: int = 12, T: int = 48, dated: bool = True) -> pd.DataFrame:
    """Balanced panel with an AR(1) outcome; true response 0.8^h."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("1990-01-01", periods=T, freq="QS") if dated else 1900 + np.arange(T)
    rows = []
    for i in range(N):
        yv = rng.standard_normal()
        for t in range(T):
            z, xv = rng.standard_normal(2)
            xv = 0.8 * z + 0.6 * xv
            yv = 0.8 * yv + xv + 0.5 * rng.standard_normal()
            rows.append((f"c{i:02d}", times[t], yv, xv, z, rng.standard_normal()))
    return pd.DataFrame(rows, columns=["code", "date", "y", "x", "z", "w"])


def _encodings(df: pd.DataFrame, seed: int = 1, share: float = 0.15):
    """The same missing observations as absent rows and as NaN rows."""
    rng = np.random.default_rng(seed)
    lost = rng.random(len(df)) < share
    nan_rows = df.copy()
    nan_rows.loc[lost, ["y", "x", "z", "w"]] = np.nan
    return df[~lost].copy(), nan_rows


def _brute_force_beta(df: pd.DataFrame, h: int, n_lags: int) -> float:
    """Dummy-variable OLS on rows found by looking up calendar periods."""
    dates = sorted(df["date"].unique())
    pos = {d: k for k, d in enumerate(dates)}
    y = {(c, pos[d]): v for c, d, v in zip(df["code"], df["date"], df["y"]) if np.isfinite(v)}
    x = {(c, pos[d]): v for c, d, v in zip(df["code"], df["date"], df["x"]) if np.isfinite(v)}
    codes = sorted(df["code"].unique())
    lhs, rhs, ent, per = [], [], [], []
    for c in codes:
        for t in range(len(dates)):
            need_y = [(c, t + h)] + [(c, t - j) for j in range(1, max(n_lags, 1) + 1)]
            need_x = [(c, t)] + [(c, t - j) for j in range(1, n_lags + 1)]
            if all(k in y for k in need_y) and all(k in x for k in need_x):
                lhs.append(y[c, t + h] - y[c, t - 1])
                rhs.append([x[c, t]] + [v for j in range(1, n_lags + 1) for v in (x[c, t - j], y[c, t - j])])
                ent.append(codes.index(c))
                per.append(t)
    D = np.column_stack([np.eye(len(codes))[ent], np.eye(len(dates))[per]])
    return float(np.linalg.lstsq(np.column_stack([rhs, D]), np.array(lhs), rcond=None)[0][0])


@pytest.mark.parametrize("dated", [True, False])
def test_panel_lp_with_absent_rows_matches_brute_force(dated: bool) -> None:
    dropped, _ = _encodings(_panel(dated=dated))
    res = panel_lp(dropped, "y", "x", horizons=_HS, n_lags=2, unit_col="code", time_col="date")
    for i, h in enumerate(_HS):
        assert res["beta"].iloc[i] == pytest.approx(_brute_force_beta(dropped, h, 2), rel=1e-6)


_KW = {"horizons": _HS, "n_lags": 1}
_WIDE = {"unit_col": "code", "time_col": "date"}
_CASES = {
    "panel_lp": lambda d: panel_lp(d, "y", "x", **_KW, **_WIDE),
    "panel_lp_dk": lambda d: panel_lp_dk(d, "y", "x", **_KW, **_WIDE),
    "panel_lp_iv": lambda d: panel_lp_iv(d, "y", "x", "z", **_KW, **_WIDE),
    "mean_group": lambda d: mean_group_panel_lp(d, "y", "x", min_obs=20, **_KW, **_WIDE),
    "lewbel": lambda d: lp_iv_lewbel(d, y="y", x_endog="x", heterosk_source="w", **_KW),
}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", list(_CASES))
@pytest.mark.parametrize("dated", [True, False])
def test_absent_rows_and_nan_rows_give_the_same_answer(name: str, dated: bool) -> None:
    dropped, nan_rows = _encodings(_panel(seed=3, dated=dated))
    a, b = _CASES[name](dropped), _CASES[name](nan_rows)
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-8)
    np.testing.assert_allclose(a["se"], b["se"], rtol=1e-8)


def test_cce_fills_integer_periods_and_refuses_dated_gaps() -> None:
    dropped, nan_rows = _encodings(_panel(seed=4, dated=False))
    a = cce_panel_lp(dropped, "y", "x", **_KW, **_WIDE)
    b = cce_panel_lp(nan_rows, "y", "x", **_KW, **_WIDE)
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-8)
    dropped, _ = _encodings(_panel(seed=4))
    with pytest.raises(ValueError, match="irregular gap"):
        cce_panel_lp(dropped, "y", "x", **_KW, **_WIDE)


def test_distributional_panel_lp_fills_gaps() -> None:
    df = _panel(seed=5)
    df["w"] = df["y"] + df["w"]
    dropped, nan_rows = _encodings(df)
    kw = dict(shock="x", bin_cols=["y", "w"], horizons=_HS, n_lags=1, unit_col="code",
              time_col="date", cov_type="driscoll_kraay", enforce_adding_up=False)
    a = estimate_distributional_lp(dropped, **kw)
    b = estimate_distributional_lp(nan_rows, **kw)
    np.testing.assert_allclose(a.irf_matrix, b.irf_matrix, rtol=1e-8)


def test_regime_interaction_fills_gaps() -> None:
    pytest.importorskip("linearmodels")
    df = _panel(seed=6)
    df["regime"] = np.where(df["w"] > 0, "a", "b")
    dropped, nan_rows = _encodings(df)
    kw = dict(y="y", x="x", regime_col="regime", horizons=_HS, n_lags=1)
    a = lp_panel_regime_interaction(dropped, **kw)
    b = lp_panel_regime_interaction(nan_rows, **kw)
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-8)


def test_teaching_and_deprecated_panel_lp_fill_gaps() -> None:
    pytest.importorskip("linearmodels")
    from puremacro.regress.lp import lp_panel
    from puremacro.teaching.panel_lm import panel_lp as teaching_lp

    dropped, nan_rows = _encodings(_panel(seed=7))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        a, b = (
            lp_panel(d, y="y", shock="x", horizons=_HS, unit="code", date="date")
            for d in (dropped, nan_rows)
        )
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-8)
    np.testing.assert_allclose(a["se"], b["se"], rtol=1e-8)
    a, b = (
        teaching_lp(d.set_index(["code", "date"]), "y", "x", horizons=_HS)
        for d in (dropped, nan_rows)
    )
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-8)


def test_lp_did_dates_leads_by_period() -> None:
    """Noise-free outcome a_i + t + 2 (t - g_i + 1)^+ : the effect at h is 2 (h + 1)."""
    rows = []
    for i in range(12):
        g = 8 + i % 3 if i < 6 else 10_000
        for t in range(20):
            rows.append((i, t, float(t >= g), i + 0.3 * t + 2.0 * max(t - g + 1, 0)))
    df = pd.DataFrame(rows, columns=["unit", "time", "D", "y"])
    lost = df["unit"].isin([0, 7]) & df["time"].isin([3, 11, 12])
    res = lp_did(df[~lost], "y", "D", "unit", "time", horizons=range(0, 5), pre_window=0)
    np.testing.assert_allclose(res.post["beta"], 2.0 * (res.post["h"] + 1), atol=1e-9)
    # Unit 0 switches at t = 8: without that row and the one before it, the date is unknown.
    lost = (df["unit"] == 0) & (df["time"] == 7)
    with pytest.warns(UserWarning, match="treatment date is unknown"):
        res = lp_did(df[~lost], "y", "D", "unit", "time", horizons=range(0, 2), pre_window=0)
    assert res.n_events == 5


# --------------------------------------------------------------------------- #
# Checks of the panel index                                                    #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("dated", [True, False])
def test_a_period_missing_for_every_unit_is_refused(dated: bool) -> None:
    df = _panel(seed=8, dated=dated)
    gone = sorted(df["date"].unique())[20]
    short = df[df["date"] != gone]
    with pytest.raises(ValueError, match="allow_index_gaps=True"):
        panel_lp(short, "y", "x", **_KW, **_WIDE)
    old = panel_lp(short, "y", "x", allow_index_gaps=True, **_KW, **_WIDE)
    # Counting rows is the same as relabelling the periods 0, 1, 2, ...
    relabelled = short.assign(date=short["date"].rank(method="dense").astype(int))
    ref = panel_lp(relabelled, "y", "x", **_KW, **_WIDE)
    np.testing.assert_allclose(old["beta"], ref["beta"], rtol=1e-10)


def _coded(kind: str, periods: pd.PeriodIndex) -> list:
    """Numeric labels that people use for calendar periods."""
    start = periods.to_timestamp()
    end = periods.to_timestamp(how="end").normalize()
    return {
        "YYYYMM": [p.year * 100 + p.month for p in periods],
        "YYYYMMDD start": [int(d.strftime("%Y%m%d")) for d in start],
        "YYYYMMDD end": [int(d.strftime("%Y%m%d")) for d in end],
        "YYYYQ": [p.year * 10 + p.quarter for p in periods],
        "YYYY.MM": [round(p.year + p.month / 100, 2) for p in periods],
        "YYYY.Q": [round(p.year + p.quarter / 10, 1) for p in periods],
        "rounded year fraction": [round(p.year + (p.month - 1) / 12, 2) for p in periods],
        "day count": [(d - pd.Timestamp("1960-01-01")).days for d in start],
    }[kind]


_CODES = [
    ("YYYYMM", "M"), ("YYYYMM", "Q"), ("YYYYMMDD start", "M"), ("YYYYMMDD end", "M"),
    ("YYYYMMDD start", "Q"), ("YYYYQ", "Q"), ("YYYY.MM", "M"), ("YYYY.Q", "Q"),
    ("rounded year fraction", "M"), ("day count", "M"), ("day count", "Q"),
]


@pytest.mark.parametrize("kind, freq", _CODES)
def test_numeric_calendar_codes_are_consecutive_periods(kind: str, freq: str) -> None:
    """201012 is followed by 201101: a complete panel gives the answer of 0, 1, 2, ..."""
    df = _panel(seed=12, N=6, T=40, dated=False)
    order = df["date"] - df["date"].min()
    codes = _coded(kind, pd.period_range("2009-01", periods=40, freq=freq))
    coded = df.assign(date=np.asarray(codes)[order])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = panel_lp(coded, "y", "x", **_KW, **_WIDE)
    ref = panel_lp(df.assign(date=order), "y", "x", **_KW, **_WIDE)
    np.testing.assert_allclose(res["beta"], ref["beta"], rtol=1e-9)
    np.testing.assert_allclose(res["se"], ref["se"], rtol=1e-9)
    # A unit that misses periods inside its sample still loses only those periods.
    lost = (df["code"] == "c01") & order.isin([11, 12, 25])
    nan_rows = df.assign(date=order)
    nan_rows.loc[lost, ["y", "x", "z", "w"]] = np.nan
    np.testing.assert_allclose(
        panel_lp(coded[~lost], "y", "x", **_KW, **_WIDE)["beta"],
        panel_lp(nan_rows, "y", "x", **_KW, **_WIDE)["beta"], rtol=1e-9)


@pytest.mark.parametrize("kind, freq", _CODES)
def test_a_gap_in_numeric_calendar_codes_is_refused(kind: str, freq: str) -> None:
    df = _panel(seed=12, N=6, T=40, dated=False)
    order = df["date"] - df["date"].min()
    codes = _coded(kind, pd.period_range("2009-01", periods=40, freq=freq))
    short = df.assign(date=np.asarray(codes)[order])[order != 24]
    with pytest.raises(ValueError, match="no unit is observed in between"):
        panel_lp(short, "y", "x", **_KW, **_WIDE)


@pytest.mark.parametrize("kind, freq", _CODES)
def test_period_numbers_count_the_missing_periods(kind: str, freq: str) -> None:
    labels = pd.Index(_coded(kind, pd.period_range("2009-01", periods=60, freq=freq)))
    np.testing.assert_array_equal(period_numbers(labels), np.arange(60))
    keep = np.delete(np.arange(60), [7, 8, 30, 47])
    # Unsorted and repeated labels keep their own number.
    order = np.random.default_rng(0).permutation(np.concatenate([keep, keep[:5]]))
    np.testing.assert_array_equal(period_numbers(labels[order]), order)


def _trading_days(n: int) -> pd.DatetimeIndex:
    """New York Stock Exchange sessions from December 2020 (holidays: nyse.com)."""
    holidays = pd.to_datetime(["2020-12-25", "2021-01-01", "2021-01-18", "2021-02-15"])
    return pd.bdate_range("2020-12-01", periods=n + 10).difference(holidays)[:n]


@pytest.mark.parametrize("fn", [panel_lp, mean_group_panel_lp])
def test_holidays_are_not_gaps(fn) -> None:
    """Trading days, and weekly dates moved by a holiday, are consecutive periods."""
    df = _panel(seed=13, N=6, T=60, dated=False)
    order = df["date"] - df["date"].min()
    weekly = pd.date_range("2020-01-03", periods=60, freq="W-FRI").to_series().reset_index(drop=True)
    weekly.iloc[14] -= pd.Timedelta(days=1)  # 10 April 2020 was Good Friday
    ref = fn(df.assign(date=order), "y", "x", **_KW, **_WIDE)
    # Two weeks without any session are a gap, and so is one missing week.
    cases = [(_trading_days(60), order.between(20, 29)), (pd.DatetimeIndex(weekly), order == 20)]
    for dates, lost in cases:
        dated = df.assign(date=dates[order])
        res = fn(dated, "y", "x", **_KW, **_WIDE)
        np.testing.assert_allclose(res["beta"], ref["beta"], rtol=1e-9)
        with pytest.raises(ValueError, match="no unit is observed in between"):
            fn(dated[~lost], "y", "x", **_KW, **_WIDE)


@pytest.mark.parametrize("fmt, freq", [
    ("%Y", "Y"), ("%Y-%m-%d", "Q"), ("%Y-%m", "M"), ("%Y%m", "M"), ("%YQ%q", "Q"), ("%Y-Q%q", "Q"),
])
def test_dates_written_as_text_are_checked_too(fmt: str, freq: str) -> None:
    df = _panel(seed=14, N=6, T=40, dated=False)
    order = df["date"] - df["date"].min()
    labels = np.asarray(pd.period_range("1980-01", periods=40, freq=freq).strftime(fmt))
    text = df.assign(date=labels[order])
    res = panel_lp(text, "y", "x", **_KW, **_WIDE)
    ref = panel_lp(df, "y", "x", **_KW, **_WIDE)
    np.testing.assert_allclose(res["beta"], ref["beta"], rtol=1e-9)
    with pytest.raises(ValueError, match="no unit is observed in between"):
        panel_lp(text[order != 21], "y", "x", **_KW, **_WIDE)


def test_other_text_labels_count_as_consecutive() -> None:
    df = _panel(seed=15, N=6, T=40, dated=False)
    order = df["date"] - df["date"].min()
    text = df.assign(date=[f"wave {k:02d}" for k in order])
    short = panel_lp(text[order != 21], "y", "x", **_KW, **_WIDE)
    ref = panel_lp(df[order != 21], "y", "x", allow_index_gaps=True, **_KW, **_WIDE)
    np.testing.assert_allclose(short["beta"], ref["beta"], rtol=1e-9)


def test_duplicated_rows_are_refused() -> None:
    df = _panel(seed=9, N=4)
    with pytest.raises(ValueError, match="duplicated"):
        panel_lp(pd.concat([df, df.iloc[[5]]]), "y", "x", **_KW, **_WIDE)


def test_fill_panel_gaps_only_adds_interior_periods() -> None:
    idx = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("a", 4), ("b", 3), ("b", 4), ("b", 5)])
    df = pd.DataFrame({"v": np.arange(6.0), "flag": [True] * 6}, index=idx)
    out = fill_panel_gaps(df, func="f")
    assert list(out.index) == [("a", 1), ("a", 2), ("a", 3), ("a", 4), ("b", 3), ("b", 4), ("b", 5)]
    assert np.isnan(out.loc[("a", 3), "v"]) and out["flag"].dtype == float
    regular = df.drop(("a", 4))
    assert fill_panel_gaps(regular, func="f") is regular


def test_spatial_lp_fills_gaps_like_panel_lp() -> None:
    from puremacro.spatial import spatial_lp
    from puremacro.spatial.weights import contiguity_weights

    dropped, nan_rows = _encodings(_panel(seed=10))
    codes = sorted(dropped["code"].unique())
    ring = {c: [codes[(i + 1) % len(codes)]] for i, c in enumerate(codes)}
    W = contiguity_weights(ring, ids=codes)
    kw = dict(horizons=_HS, n_lags=1, spillover_orders=(), cumulative=False, **_WIDE)
    a = spatial_lp(dropped, "y", "x", W, **kw)
    ref = panel_lp_dk(nan_rows, "y", "x", small_sample_correction=False, **_KW, **_WIDE)
    np.testing.assert_allclose(a["beta_direct"], ref["beta"], rtol=1e-8)
    np.testing.assert_allclose(a["se_direct"], ref["se"], rtol=1e-8)


def test_state_by_state_iv_measures_the_horizon_in_periods() -> None:
    pytest.importorskip("linearmodels")
    from puremacro.teaching.bartik_importance import compute_state_iv_coefs

    df = _panel(seed=16, N=3, T=120).rename(columns={"code": "state"})
    dropped, nan_rows = _encodings(df)
    kw = dict(horizon=2, outcome="y", endog="x", instruments=("z", "w"))
    a, b = (compute_state_iv_coefs(d.set_index(["state", "date"]), **kw) for d in (dropped, nan_rows))
    assert list(a["n"]) == list(b["n"])
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-8)
    np.testing.assert_allclose(a["se"], b["se"], rtol=1e-8)
