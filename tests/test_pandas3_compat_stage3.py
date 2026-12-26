"""Pandas 2.x–3.x compatibility conformance tests (Initiative Q2, Stage 3).

Covers the three high-risk compatibility axes across Pandas 2.0 through Pandas 3.1+:
1. Explicit `pd.StringDtype()` (`dtype="string"`) columns and string indexes across
   `runtime.store`, panel Local Projections (`panel_lp`, `panel_lp_dk`), and
   real-time `vintages` (`revision_triangle`, `revision_frame`, `mankiw_shapiro`).
2. Copy-on-Write (CoW) / read-only backing buffer safety: estimators and codecs
   must never mutate caller DataFrames or raise `ChainedAssignmentError` /
   read-only buffer `ValueError` when handed CoW slices or immutable views.
3. Offset frequency aliases (`"QE"` vs `"Q"`, `"ME"` vs `"M"`) and non-nanosecond
   `datetime64[us]` vs `datetime64[ns]` / `PeriodIndex` parity in
   `structural.lp_moment_targets`, `lp_hac`, `estimate_var`, and `runtime.store`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from puremacro.lp import lp_hac, panel_lp, panel_lp_dk
from puremacro.runtime import store as rstore
from puremacro.structural import lp_moment_targets
from puremacro.var.estimate import estimate_var
from puremacro.vintages import mankiw_shapiro, revision_frame, revision_triangle


def _quarterly_timestamps(start: str, periods: int) -> pd.DatetimeIndex:
    """Create a quarterly-end `DatetimeIndex` using `'QE'` on pandas >=2.2 (fallback `'Q'`)."""
    try:
        return pd.date_range(start, periods=periods, freq="QE")
    except ValueError:
        return pd.date_range(start, periods=periods, freq="Q")


def _monthly_timestamps(start: str, periods: int) -> pd.DatetimeIndex:
    """Create a month-end `DatetimeIndex` using `'ME'` on pandas >=2.2 (fallback `'M'`)."""
    try:
        return pd.date_range(start, periods=periods, freq="ME")
    except ValueError:
        return pd.date_range(start, periods=periods, freq="M")


def test_string_dtype_roundtrip_in_runtime_store_and_panel_lp(tmp_path: Path) -> None:
    """`pd.StringDtype()` entity/label columns round-trip through `.pmz`/NPZ and fit panel LPs."""
    rng = np.random.default_rng(314)
    units = ["USA", "MEX", "BRA", "CHL"]
    T = 40
    rows = []
    for u_idx, unit in enumerate(units):
        shocks = rng.normal(size=T)
        y = np.zeros(T, dtype=float)
        for t in range(1, T):
            y[t] = 0.55 * y[t - 1] + 0.8 * shocks[t] + 0.1 * (u_idx + 1) + rng.normal(scale=0.2)
        for t in range(T):
            rows.append({"country": unit, "period": t, "gdp": y[t], "shock": shocks[t]})

    panel = pd.DataFrame(rows)
    panel["country"] = panel["country"].astype(pd.StringDtype())
    panel.attrs = {"source": "synthetic_q2", "schema_stage": 3}

    # 1. Portable store codec round-trip with StringDtype column + string Index + attrs
    cart_path = tmp_path / "string_panel.npz"
    rstore.save_frame(panel, cart_path)
    loaded = rstore.load_frame(cart_path)
    assert list(loaded["country"]) == list(panel["country"])
    assert loaded.attrs.get("source") == "synthetic_q2"
    np.testing.assert_allclose(loaded["gdp"].to_numpy(), panel["gdp"].to_numpy(), atol=0.0, rtol=0.0)

    # Also test StringDtype on the DataFrame Index itself
    indexed = pd.DataFrame(
        {"val": [1.5, -2.25, 3.75]},
        index=pd.Index(["alpha", "beta", "gamma"], dtype=pd.StringDtype(), name="id"),
    )
    restored_idx = rstore.loads_frame(rstore.dumps_frame(indexed))
    assert list(restored_idx.index) == ["alpha", "beta", "gamma"]
    np.testing.assert_allclose(restored_idx["val"].to_numpy(), indexed["val"].to_numpy())

    # 2. Panel LP & Driscoll-Kraay LP on explicit StringDtype entity identifiers
    res_cl = panel_lp(
        panel,
        y="gdp",
        x="shock",
        unit_col="country",
        time_col="period",
        horizon=4,
        lags=1,
    )
    res_dk = panel_lp_dk(
        panel,
        y="gdp",
        x="shock",
        unit_col="country",
        time_col="period",
        horizon=4,
        lags=1,
    )
    df_cl = res_cl if isinstance(res_cl, pd.DataFrame) else res_cl.to_dataframe()
    df_dk = res_dk if isinstance(res_dk, pd.DataFrame) else res_dk.to_dataframe()
    assert np.all(np.isfinite(df_cl.select_dtypes(include=[np.number]).to_numpy()))
    assert np.all(np.isfinite(df_dk.select_dtypes(include=[np.number]).to_numpy()))


def test_string_dtype_vintages_revision_triangle_and_mankiw_shapiro() -> None:
    """Real-time vintage revision helpers accept `StringDtype` vintage/date labels cleanly."""
    rng = np.random.default_rng(2026)
    dates = [f"2023Q{q}" for q in (1, 2, 3, 4)] + [f"2024Q{q}" for q in (1, 2, 3, 4)] + [f"2025Q{q}" for q in (1, 2, 3, 4)]
    vintages = ["2025-05-01", "2025-08-01", "2025-11-01", "2026-02-01"]
    true_vals = rng.normal(loc=100.0, scale=1.5, size=len(dates))

    records = []
    for v_i, v_date in enumerate(vintages):
        for d_i, obs_date in enumerate(dates):
            if d_i <= len(dates) - (len(vintages) - v_i):
                noise = rng.normal(scale=0.15 / (v_i + 1))
                records.append({"date": obs_date, "vintage": v_date, "value": float(true_vals[d_i] + noise)})

    long_df = pd.DataFrame(records)
    long_df["date"] = long_df["date"].astype(pd.StringDtype())
    long_df["vintage"] = long_df["vintage"].astype(pd.StringDtype())

    tri = revision_triangle(long_df)
    assert tri.shape[0] >= 8 and tri.shape[1] == len(vintages)
    rev = revision_frame(long_df, require_observable_first=False)
    assert not rev.empty
    common = tri.dropna()
    ms = mankiw_shapiro(common.iloc[:, 0], common.iloc[:, -1])
    assert ms is not None


def test_copy_on_write_and_readonly_slice_immutability() -> None:
    """Estimators must not mutate caller DataFrames or fail on read-only CoW array slices."""
    rng = np.random.default_rng(99)
    N = 110
    raw = np.zeros((N, 3), dtype=float)
    raw[:, 2] = rng.normal(size=N)
    for t in range(1, N):
        raw[t, 0] = 0.6 * raw[t - 1, 0] + 0.5 * raw[t, 2] + rng.normal(scale=0.3)
        raw[t, 1] = 0.4 * raw[t - 1, 1] - 0.3 * raw[t, 2] + rng.normal(scale=0.25)

    # Mark underlying buffer read-only (simulating strict Pandas 3 CoW shared views)
    raw.setflags(write=False)
    idx = _quarterly_timestamps("2000-03-31", N)
    full_df = pd.DataFrame(raw, index=idx, columns=["y", "pi", "shock"], copy=False)
    view_df = full_df.iloc[10:100]  # non-owning slice
    snapshot_values = view_df.to_numpy(copy=True)

    irf = lp_hac(view_df, y="y", x="shock", horizon=6, lags=2, controls=["pi"])
    var_fit = estimate_var(view_df[["y", "pi"]], p=2)
    targets = lp_moment_targets(
        view_df,
        responses=["y", "pi"],
        shock="shock",
        horizons=[0, 1, 2, 3],
        response_units={"y": "pct", "pi": "pp"},
        shock_unit="sd",
        frequency="Q",
        lags=2,
    )

    assert irf is not None
    assert len(var_fit.A_list) == 2 and var_fit.Sigma.shape == (2, 2)
    assert targets.values.shape == (8,)
    np.testing.assert_array_equal(view_df.to_numpy(), snapshot_values)


def test_frequency_aliases_qe_me_and_microsecond_datetime_parity() -> None:
    """`'QE'`/`'ME'` aliases and Pandas 3 `datetime64[us]` indexes match `'Q'`/`'M'` & `PeriodIndex`."""
    rng = np.random.default_rng(73)
    T = 84
    shock = rng.normal(size=T)
    y = np.zeros(T, dtype=float)
    for t in range(1, T):
        y[t] = 0.5 * y[t - 1] + 0.75 * shock[t] + rng.normal(scale=0.2)

    q_dt_ns = _quarterly_timestamps("2004-03-31", T).as_unit("ns")
    q_dt_us = _quarterly_timestamps("2004-03-31", T).as_unit("us")
    q_per = pd.period_range("2004Q1", periods=T, freq="Q")

    df_ns = pd.DataFrame({"y": y, "shock": shock}, index=q_dt_ns)
    df_us = pd.DataFrame({"y": y, "shock": shock}, index=q_dt_us)
    df_per = pd.DataFrame({"y": y, "shock": shock}, index=q_per)

    common_kw = dict(
        responses=["y"],
        shock="shock",
        horizons=[0, 1, 2, 4],
        response_units={"y": "pct"},
        shock_unit="pp",
        lags=2,
    )
    t_ns = lp_moment_targets(df_ns, frequency="Q", **common_kw)
    t_us = lp_moment_targets(df_us, frequency="QE" if _accepts_qe_frequency() else "Q", **common_kw)
    t_per = lp_moment_targets(df_per, frequency="Q", **common_kw)

    np.testing.assert_allclose(t_ns.values, t_us.values, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(t_ns.values, t_per.values, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(t_ns.covariance, t_us.covariance, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(t_ns.covariance, t_per.covariance, rtol=1e-13, atol=1e-13)

    # Monthly `'ME'` DatetimeIndex (`us` vs `ns`) round-trip through runtime.store + lp_hac
    m_us = _monthly_timestamps("2018-01-31", T).as_unit("us")
    df_m_us = pd.DataFrame({"y": y, "shock": shock}, index=m_us)
    rt_m = rstore.loads_frame(rstore.dumps_frame(df_m_us))
    assert len(rt_m) == T
    np.testing.assert_allclose(rt_m["y"].to_numpy(), y, atol=0.0, rtol=0.0)
    lp_m = lp_hac(rt_m, y="y", x="shock", horizon=6, lags=2)
    lp_m_df = lp_m if isinstance(lp_m, pd.DataFrame) else lp_m.to_dataframe()
    assert len(lp_m_df) == 7


def _accepts_qe_frequency() -> bool:
    """Check whether `lp_moment_targets` normalizes `'QE'` directly or expects canonical `'Q'`."""
    idx = _quarterly_timestamps("2020-03-31", 20)
    probe = pd.DataFrame({"y": np.arange(20, dtype=float), "s": np.sin(np.arange(20, dtype=float))}, index=idx)
    try:
        lp_moment_targets(
            probe,
            responses=["y"],
            shock="s",
            horizons=[0, 1],
            response_units={"y": "pct"},
            shock_unit="pp",
            frequency="QE",
            lags=1,
        )
        return True
    except ValueError:
        return False
