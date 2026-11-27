"""Targeted regression tests for chronological index guards on LP estimators."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import pytest

from puremacro.lp import (
    la_lp,
    la_lp_iv,
    lp_asymmetric,
    lp_quantile,
    lp_smooth,
    lp_state_dep,
    lp_state_dep_iv,
    smooth_lp,
)


def _make_dated_df(n: int = 80, freq: str = "QS", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = (
        pd.period_range("1995Q1", periods=n, freq="Q")
        if freq == "Q"
        else pd.date_range("1995-01-01", periods=n, freq="QS")
    )
    z = rng.standard_normal(n)
    w = rng.standard_normal(n)
    u = 0.35 * rng.standard_normal(n)
    x = 0.85 * z + 0.25 * w + u
    y = np.zeros(n, dtype=float)
    for t in range(1, n):
        y[t] = 0.50 * y[t - 1] + 0.60 * x[t] + 0.20 * w[t] + 0.25 * u[t] + 0.2 * rng.standard_normal()
    s = np.sin(np.linspace(0.0, 4.0 * np.pi, n)) + 0.3 * rng.standard_normal(n)
    return pd.DataFrame({"y": y, "x": x, "z": z, "w": w, "s": s}, index=idx)


GUARDED_ESTIMATORS: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]] = [
    ("la_lp", lambda d: la_lp(d, y="y", x="x", controls=["w"], horizons=[0, 1, 2], n_lags=1)),
    (
        "la_lp_iv",
        lambda d: la_lp_iv(d, y="y", x="x", z="z", controls=["w"], horizons=[0, 1, 2], n_lags=1),
    ),
    (
        "lp_state_dep",
        lambda d: lp_state_dep(d, y="y", x="x", state="s", horizons=[0, 1], n_lags=1),
    ),
    (
        "lp_state_dep_iv",
        lambda d: lp_state_dep_iv(
            d, y="y", x="x", z="z", state="s", horizons=[0, 1], n_lags=1, cumulative=False
        ),
    ),
    (
        "lp_asymmetric",
        lambda d: lp_asymmetric(d, y="y", x="x", controls=["w"], horizons=[0, 1], n_lags=1),
    ),
    (
        "smooth_lp",
        lambda d: smooth_lp(d, y="y", x="x", controls=["w"], horizons=[0, 1, 2, 3], n_lags=1),
    ),
    (
        "lp_smooth",
        lambda d: lp_smooth(d, y="y", x="x", controls=["w"], horizons=[0, 1, 2, 3], n_lags=1),
    ),
    (
        "lp_quantile",
        lambda d: lp_quantile(
            d, y="y", x="x", controls=["w"], quantiles=(0.5,), horizons=[0, 1], n_lags=1, n_boot=5, seed=0
        ),
    ),
]


@pytest.mark.parametrize("freq", ["QS", "Q"])
@pytest.mark.parametrize("name,fn", GUARDED_ESTIMATORS)
def test_unsorted_and_reversed_dated_indexes_raise_and_recover_on_sort(
    name: str, fn: Callable[[pd.DataFrame], pd.DataFrame], freq: str
) -> None:
    df = _make_dated_df(freq=freq)
    expected = fn(df)

    # Shuffled / interior swap
    order = list(range(len(df)))
    order[20], order[21] = order[21], order[20]
    df_unsorted = df.iloc[order].copy()
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        fn(df_unsorted)

    # Fully reversed
    df_rev = df.iloc[::-1].copy()
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        fn(df_rev)

    # Explicit sort_index() recovers identical estimates
    recovered = fn(df_rev.sort_index())
    pd.testing.assert_frame_equal(pd.DataFrame(recovered), pd.DataFrame(expected))


@pytest.mark.parametrize("freq", ["QS", "Q"])
@pytest.mark.parametrize("name,fn", GUARDED_ESTIMATORS)
def test_duplicate_dated_indexes_raise(
    name: str, fn: Callable[[pd.DataFrame], pd.DataFrame], freq: str
) -> None:
    df = _make_dated_df(freq=freq)
    idx = df.index.to_list()
    idx[15] = idx[14]
    df_dup = df.copy()
    df_dup.index = pd.DatetimeIndex(idx) if freq == "QS" else pd.PeriodIndex(idx, freq="Q")

    with pytest.raises(ValueError, match="duplicate"):
        fn(df_dup)


@pytest.mark.parametrize("freq", ["QS", "Q"])
@pytest.mark.parametrize("name,fn", GUARDED_ESTIMATORS)
def test_nat_dated_indexes_raise(
    name: str, fn: Callable[[pd.DataFrame], pd.DataFrame], freq: str
) -> None:
    df = _make_dated_df(freq=freq)
    idx = df.index.to_list()
    idx[10] = pd.NaT
    df_nat = df.copy()
    df_nat.index = pd.DatetimeIndex(idx) if freq == "QS" else pd.PeriodIndex(idx, freq="Q")

    with pytest.raises(ValueError, match="NaT"):
        fn(df_nat)


@pytest.mark.parametrize("freq", ["QS", "Q"])
@pytest.mark.parametrize("name,fn", GUARDED_ESTIMATORS)
def test_gapped_increasing_dated_index_is_still_allowed(
    name: str, fn: Callable[[pd.DataFrame], pd.DataFrame], freq: str
) -> None:
    """allow_gaps=True preserves pre-existing gap tolerance on default non-cumulative paths."""
    df = _make_dated_df(freq=freq)
    df_gap = df.drop(df.index[30])
    res = fn(df_gap)
    assert len(res) > 0
    # Matches positional behavior on the same rows with a RangeIndex
    res_pos = fn(df_gap.reset_index(drop=True))
    pd.testing.assert_frame_equal(pd.DataFrame(res), pd.DataFrame(res_pos))


@pytest.mark.parametrize("name,fn", GUARDED_ESTIMATORS)
def test_range_and_integer_indexes_are_unaffected(
    name: str, fn: Callable[[pd.DataFrame], pd.DataFrame]
) -> None:
    df = _make_dated_df().reset_index(drop=True)
    res_range = fn(df)
    df_int = df.copy()
    df_int.index = pd.Index(np.arange(len(df))[::-1])  # non-dated integer index is untouched
    res_int = fn(df_int)
    pd.testing.assert_frame_equal(pd.DataFrame(res_range), pd.DataFrame(res_int))


def test_state_dep_stricter_guards_for_state_lag_and_cumulative() -> None:
    df = _make_dated_df()
    df_gap = df.drop(df.index[25])

    # state_lag > 0 on lp_state_dep rejects gaps without misleading cumulative=True wording
    with pytest.raises(ValueError, match="irregular gap") as exc_info:
        lp_state_dep(df_gap, y="y", x="x", state="s", horizons=[0, 1], n_lags=1, state_lag=1)
    assert "cumulative=True" not in str(exc_info.value)

    # state_lag > 0 on lp_state_dep rejects unsorted/duplicate/NaT cleanly
    df_rev = df.iloc[::-1].copy()
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        lp_state_dep(df_rev, y="y", x="x", state="s", horizons=[0, 1], n_lags=1, state_lag=1)

    # lp_state_dep_iv keeps cumulative=True / state_lag > 0 strict error semantics
    with pytest.raises(ValueError, match="lp_state_dep_iv: cumulative=True"):
        lp_state_dep_iv(
            df_gap, y="y", x="x", z="z", state="s", horizons=[0, 1], n_lags=1, cumulative=True
        )
    with pytest.raises(ValueError, match="lp_state_dep_iv: cumulative=True"):
        lp_state_dep_iv(
            df_gap, y="y", x="x", z="z", state="s", horizons=[0, 1], n_lags=1, state_lag=1
        )


def test_smooth_lp_series_and_mixed_index_guards() -> None:
    df = _make_dated_df()
    df_rev = df.iloc[::-1].copy()
    df_shifted = df.copy()
    df_shifted.index = pd.date_range("1995-04-01", periods=len(df), freq="QS")

    # Series mode checks both y and x Series indexes
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        smooth_lp(df_rev["y"], df_rev["x"], horizons=[0, 1, 2, 3], n_lags=1)
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        smooth_lp(df["y"], df_rev["x"], horizons=[0, 1, 2, 3], n_lags=1)
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        smooth_lp(df["y"].to_numpy(), x=df_rev["x"], horizons=[0, 1, 2, 3], n_lags=1)

    # Mismatched Series / controls dated indexes raise
    with pytest.raises(ValueError, match="mismatched"):
        smooth_lp(df["y"], df_shifted["x"], horizons=[0, 1, 2, 3], n_lags=1)
    with pytest.raises(ValueError, match="controls index"):
        smooth_lp(df["y"], df["x"], controls=df_shifted[["w"]], horizons=[0, 1, 2, 3], n_lags=1)
    with pytest.raises(ValueError, match="does not match df index"):
        smooth_lp(df, y="y", x="x", controls=df_shifted[["w"]], horizons=[0, 1, 2, 3], n_lags=1)
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        smooth_lp(df, y="y", x="x", controls=df_rev[["w"]], horizons=[0, 1, 2, 3], n_lags=1)

    # Plain ndarray inputs still match sorted DataFrame output
    res_arr = smooth_lp(
        df["y"].to_numpy(),
        df["x"].to_numpy(),
        controls=df[["w"]].to_numpy(),
        horizons=[0, 1, 2, 3],
        n_lags=1,
    )
    res_df = smooth_lp(df, y="y", x="x", controls=["w"], horizons=[0, 1, 2, 3], n_lags=1)
    np.testing.assert_allclose(res_arr.point, res_df.point, rtol=1e-13, atol=1e-13)


def test_la_lp_error_names_entry_point() -> None:
    df_rev = _make_dated_df().iloc[::-1].copy()
    with pytest.raises(ValueError, match=r"^la_lp:"):
        la_lp(df_rev, y="y", x="x", horizons=[0, 1], n_lags=1)
    with pytest.raises(ValueError, match=r"^la_lp_iv:"):
        la_lp_iv(df_rev, y="y", x="x", z="z", horizons=[0, 1], n_lags=1)
