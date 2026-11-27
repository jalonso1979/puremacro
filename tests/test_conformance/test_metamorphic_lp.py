"""Metamorphic conformance tests for Local Projection estimators (``puremacro.lp``).

Tests exact algebraic invariants across time-series, lag-augmented, IV,
state-dependent, asymmetric, smooth, distributional, quantile, and panel LPs:

1. Outcome Scaling Equivariance (``y * c``):
   Point estimates ``beta`` scale by ``c`` and standard errors ``se`` scale by ``|c|``;
   t-statistics flip sign for ``c < 0``; confidence bands scale and order properly;
   first-stage / MOP F-statistics remain invariant; Anderson-Rubin bounds scale by ``c``.
2. Shock & Instrument Scaling Equivariance (``x * c``, ``z * d``):
   Point estimates ``beta`` scale by ``1 / c`` and ``se`` scale by ``1 / |c|``;
   first-stage / MOP F-statistics are invariant to both ``x * c`` and ``z * d``;
   Anderson-Rubin bounds scale by ``1 / c`` and are invariant to instrument rescaling.
3. Additive Shift Invariance (``y + constant``, ``x + constant``, panel FEs):
   Adding a constant to ``y`` (or ``x`` for linear models, or unit/time shifts for
   two-way FE panels) leaves slopes, SEs, and IV diagnostics invariant.
4. Shuffled ``DatetimeIndex`` Contract:
   - Time-series estimators enforcing chronological regularity (``lp_hac``, ``lp_iv``,
     ``estimate_distributional_lp``, ``estimate_quantile_lp``, and ``state_lag > 0`` /
     ``cumulative=True`` paths) reject shuffled ``DatetimeIndex`` inputs with ``ValueError``
     and recover bit-identical estimates after ``df.sort_index()``.
   - Panel LP estimators (``panel_lp``, ``panel_lp_dk``, ``panel_lp_iv``, ``cce_panel_lp``,
     ``mean_group_panel_lp``, panel ``estimate_distributional_lp``) sort by ``(entity, time)``
     and return identical estimates under arbitrary row permutations.
   - Time-series estimators missing chronological guards (``la_lp``, ``la_lp_iv``,
     ``lp_state_dep`` with ``state_lag=0``, ``lp_state_dep_iv`` with ``state_lag=0``,
     ``lp_asymmetric``, ``smooth_lp``, ``lp_quantile``) are marked ``xfail(strict=True)``
     where they silently compute corrupted estimates on shuffled ``DatetimeIndex`` inputs.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import pytest

from puremacro.lp import (
    cce_panel_lp,
    estimate_distributional_lp,
    estimate_quantile_lp,
    la_lp,
    la_lp_iv,
    lp_asymmetric,
    lp_did,
    lp_hac,
    lp_iv,
    lp_quantile,
    lp_state_dep,
    lp_state_dep_iv,
    mean_group_panel_lp,
    panel_lp,
    panel_lp_dk,
    panel_lp_iv,
    smooth_lp,
)


# ---------------------------------------------------------------------------
# Deterministic synthetic data builders
# ---------------------------------------------------------------------------


def _make_ts_df(n: int = 120, seed: int = 101) -> pd.DataFrame:
    """Create a deterministic time-series frame with DatetimeIndex and strong IVs."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1990-01-01", periods=n, freq="QS")
    z1 = rng.standard_normal(n)
    z2 = 0.35 * z1 + rng.standard_normal(n)
    w = rng.standard_normal(n)
    u = 0.4 * rng.standard_normal(n)
    x = 0.85 * z1 + 0.55 * z2 + 0.25 * w + u
    y = np.zeros(n, dtype=float)
    for t in range(1, n):
        y[t] = (
            0.55 * y[t - 1]
            + 0.65 * x[t]
            + 0.20 * x[t - 1]
            + 0.20 * w[t]
            + 0.25 * u[t]
            + 0.20 * rng.standard_normal()
        )
    s = np.sin(np.linspace(0.0, 6.0 * np.pi, n)) + 0.4 * rng.standard_normal(n)
    return pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2, "w": w, "s": s}, index=idx)


def _make_panel_df(
    *,
    n_units: int = 8,
    n_periods: int = 36,
    unbalanced: bool = False,
    seed: int = 202,
) -> pd.DataFrame:
    """Create a MultiIndex ``(code, date)`` panel with DatetimeIndex and strong IV."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-01", periods=n_periods, freq="QS")
    f_t = rng.normal(0.0, 0.4, size=n_periods)
    rows: list[dict] = []
    for i in range(n_units):
        code = f"U{i:02d}"
        z = rng.standard_normal(n_periods)
        w = rng.standard_normal(n_periods) + 0.2 * f_t
        u = 0.35 * rng.standard_normal(n_periods)
        lam = 0.5 + 0.15 * i
        x = 0.9 * z + 0.3 * w + 0.4 * f_t + u
        y = np.zeros(n_periods, dtype=float)
        for t in range(1, n_periods):
            y[t] = (
                0.45 * y[t - 1]
                + 0.60 * x[t]
                + 0.25 * w[t]
                + lam * f_t[t]
                + 0.3 * u[t]
                + 0.25 * rng.standard_normal()
            )
        y = y + (1.2 * i)
        for t_idx, dt in enumerate(dates):
            if unbalanced and ((i == 0 and t_idx < 3) or (i == 2 and t_idx > n_periods - 4)):
                continue
            rows.append(
                {
                    "code": code,
                    "date": dt,
                    "y": float(y[t_idx]),
                    "x": float(x[t_idx]),
                    "z": float(z[t_idx]),
                    "w": float(w[t_idx]),
                }
            )
    return pd.DataFrame(rows).set_index(["code", "date"])


def _make_dist_df(n: int = 110, seed: int = 303) -> pd.DataFrame:
    """Create a regular DatetimeIndex frame with adding-up share bins."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1995-01-01", periods=n, freq="QS")
    x = rng.standard_normal(n)
    w = rng.standard_normal(n)
    b1 = 0.35 + 0.04 * x + 0.02 * w + 0.01 * rng.standard_normal(n)
    b2 = 0.40 - 0.01 * x - 0.01 * w + 0.01 * rng.standard_normal(n)
    b3 = 1.0 - b1 - b2
    return pd.DataFrame({"x": x, "w": w, "b1": b1, "b2": b2, "b3": b3}, index=idx)


def _make_did_df(n_units: int = 12, n_periods: int = 20, seed: int = 404) -> pd.DataFrame:
    """Create a staggered-adoption panel suitable for ``lp_did``."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2005-01-01", periods=n_periods, freq="QS")
    rows: list[dict] = []
    for i in range(n_units):
        adopt = 8 if i < 4 else (12 if i < 8 else n_periods + 5)
        y = np.zeros(n_periods, dtype=float)
        for t in range(n_periods):
            d_it = 1 if t >= adopt else 0
            tau = max(0, t - adopt + 1)
            eff = 0.8 * min(tau, 3) if d_it else 0.0
            y[t] = 0.4 * i + 0.1 * t + eff + 0.25 * rng.standard_normal()
            rows.append({"unit": f"S{i:02d}", "time": dates[t], "y": float(y[t]), "treat": d_it})
    return pd.DataFrame(rows)


def _assert_lp_result_scaled(
    base: pd.DataFrame,
    scaled: pd.DataFrame,
    *,
    beta_factor: float,
    se_factor: float,
    rtol: float = 1e-10,
    atol: float = 1e-11,
    check_iv_invariance: bool = False,
    check_ar_bounds: bool = False,
) -> None:
    """Assert exact metamorphic scaling relationships on an LPResult frame."""
    np.testing.assert_allclose(
        scaled["beta"].to_numpy(float),
        beta_factor * base["beta"].to_numpy(float),
        rtol=rtol,
        atol=atol,
    )
    if "se" in base.columns and np.all(np.isfinite(base["se"].to_numpy(float))):
        np.testing.assert_allclose(
            scaled["se"].to_numpy(float),
            se_factor * base["se"].to_numpy(float),
            rtol=rtol,
            atol=atol,
        )
    if "t" in base.columns:
        expected_t = np.sign(beta_factor) * base["t"].to_numpy(float)
        np.testing.assert_allclose(scaled["t"].to_numpy(float), expected_t, rtol=rtol, atol=atol)
    if "lo" in base.columns and "hi" in base.columns:
        exp_lo = (
            beta_factor * base["lo"].to_numpy(float)
            if beta_factor > 0
            else beta_factor * base["hi"].to_numpy(float)
        )
        exp_hi = (
            beta_factor * base["hi"].to_numpy(float)
            if beta_factor > 0
            else beta_factor * base["lo"].to_numpy(float)
        )
        np.testing.assert_allclose(scaled["lo"].to_numpy(float), exp_lo, rtol=rtol, atol=atol)
        np.testing.assert_allclose(scaled["hi"].to_numpy(float), exp_hi, rtol=rtol, atol=atol)
    if check_iv_invariance:
        for col in ("first_stage_f", "mop_f"):
            if col in base.columns:
                np.testing.assert_allclose(
                    scaled[col].to_numpy(float),
                    base[col].to_numpy(float),
                    rtol=1e-9,
                    atol=1e-9,
                )
    if check_ar_bounds:
        assert list(scaled["ar_set_type"]) == list(base["ar_set_type"])
        bounded = np.asarray(base["ar_set_type"]) == "bounded"
        if np.any(bounded):
            b_lo = base["ar_lo"].to_numpy(float)[bounded]
            b_hi = base["ar_hi"].to_numpy(float)[bounded]
            s_lo = scaled["ar_lo"].to_numpy(float)[bounded]
            s_hi = scaled["ar_hi"].to_numpy(float)[bounded]
            exp_ar_lo = beta_factor * b_lo if beta_factor > 0 else beta_factor * b_hi
            exp_ar_hi = beta_factor * b_hi if beta_factor > 0 else beta_factor * b_lo
            np.testing.assert_allclose(s_lo, exp_ar_lo, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(s_hi, exp_ar_hi, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# Shared estimator dispatch tables
# ---------------------------------------------------------------------------

TS_ESTIMATORS: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame], bool, bool]] = [
    (
        "lp_hac",
        lambda d: lp_hac(d, y="y", x="x", controls=["w"], horizons=[0, 1, 3, 6], n_lags=2),
        False,
        False,
    ),
    (
        "lp_hac_series",
        lambda d: lp_hac(d["y"], d["x"], controls=d[["w"]], horizons=[0, 1, 3], n_lags=2),
        False,
        False,
    ),
    (
        "lp_iv_single",
        lambda d: lp_iv(
            d,
            y="y",
            x="x",
            z="z1",
            controls=["w"],
            horizons=[0, 1, 3],
            n_lags=2,
            anderson_rubin=True,
        ),
        True,
        True,
    ),
    (
        "lp_iv_multi",
        lambda d: lp_iv(
            d,
            y="y",
            x="x",
            z=["z1", "z2"],
            controls=["w"],
            horizons=[0, 1, 3],
            n_lags=2,
            anderson_rubin=True,
        ),
        True,
        True,
    ),
    (
        "lp_iv_cumulative",
        lambda d: lp_iv(
            d,
            y="y",
            x="x",
            z="z1",
            controls=["w"],
            horizons=[0, 1, 3],
            n_lags=2,
            cumulative=True,
        ),
        True,
        False,
    ),
    (
        "la_lp",
        lambda d: la_lp(d, y="y", x="x", controls=["w"], horizons=[0, 1, 3], n_lags=2),
        False,
        False,
    ),
    (
        "la_lp_iv_single",
        lambda d: la_lp_iv(
            d,
            y="y",
            x="x",
            z="z1",
            controls=["w"],
            horizons=[0, 1, 3],
            n_lags=2,
            anderson_rubin=True,
        ),
        True,
        True,
    ),
    (
        "la_lp_iv_multi",
        lambda d: la_lp_iv(
            d,
            y="y",
            x="x",
            z=["z1", "z2"],
            controls=["w"],
            horizons=[0, 1, 3],
            n_lags=2,
            anderson_rubin=True,
        ),
        True,
        True,
    ),
    (
        "smooth_lp_auto",
        lambda d: smooth_lp(
            d, y="y", x="x", controls=["w"], horizons=range(0, 8), n_lags=2
        ),
        False,
        False,
    ),
]

PANEL_ESTIMATORS: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame], bool]] = [
    (
        "panel_lp_cluster",
        lambda d: panel_lp(d, y="y", x="x", controls=["w"], horizons=[0, 1, 3], n_lags=1),
        False,
    ),
    (
        "panel_lp_dk",
        lambda d: panel_lp_dk(d, y="y", x="x", controls=["w"], horizons=[0, 1, 3], n_lags=1),
        False,
    ),
    (
        "panel_lp_cov_dk",
        lambda d: panel_lp(
            d,
            y="y",
            x="x",
            controls=["w"],
            horizons=[0, 1, 3],
            n_lags=1,
            cov_type="driscoll-kraay",
        ),
        False,
    ),
    (
        "panel_lp_iv",
        lambda d: panel_lp_iv(
            d, y="y", x="x", z="z", controls=["w"], horizons=[0, 1, 3], n_lags=1
        ),
        True,
    ),
    (
        "cce_pooled",
        lambda d: cce_panel_lp(
            d, y="y", x="x", controls=["w"], horizons=[0, 1, 3], n_lags=1, estimator="pooled"
        ),
        False,
    ),
    (
        "cce_mean_group",
        lambda d: cce_panel_lp(
            d,
            y="y",
            x="x",
            controls=["w"],
            horizons=[0, 1, 3],
            n_lags=1,
            estimator="mean_group",
        ),
        False,
    ),
    (
        "mean_group_panel_lp",
        lambda d: mean_group_panel_lp(
            d, y="y", x="x", controls=["w"], horizons=[0, 1, 3], n_lags=1, min_obs=20
        ),
        False,
    ),
]


# ---------------------------------------------------------------------------
# 1. Outcome Scaling: y * c -> beta * c, se * |c|
# ---------------------------------------------------------------------------


class TestLPOutcomeScaling:
    """Scaling the outcome variable by ``c`` scales ``beta`` by ``c`` and ``se`` by ``|c|``."""

    @pytest.mark.parametrize("c", [3.5, -2.5, 0.25])
    @pytest.mark.parametrize("name,fn,is_iv,has_ar", TS_ESTIMATORS)
    def test_ts_lp_outcome_scaling_equivariance(
        self,
        name: str,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        is_iv: bool,
        has_ar: bool,
        c: float,
    ) -> None:
        df = _make_ts_df()
        res_base = fn(df)
        df_scaled = df.copy()
        df_scaled["y"] = c * df_scaled["y"]
        res_scaled = fn(df_scaled)

        _assert_lp_result_scaled(
            res_base,
            res_scaled,
            beta_factor=c,
            se_factor=abs(c),
            check_iv_invariance=is_iv,
            check_ar_bounds=has_ar,
        )

    @pytest.mark.parametrize("c", [3.5, -2.5, 1e3])
    @pytest.mark.parametrize("unbalanced", [False, True])
    @pytest.mark.parametrize("name,fn,is_iv", PANEL_ESTIMATORS)
    def test_panel_lp_outcome_scaling_equivariance(
        self,
        name: str,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        is_iv: bool,
        unbalanced: bool,
        c: float,
    ) -> None:
        if unbalanced and name in ("cce_pooled", "cce_mean_group"):
            # CCE checks per-entity regular time index without gaps; interior/edge balanced panels apply
            panel = _make_panel_df(unbalanced=False)
        else:
            panel = _make_panel_df(unbalanced=unbalanced)
        res_base = fn(panel)
        panel_scaled = panel.copy()
        panel_scaled["y"] = c * panel_scaled["y"]
        res_scaled = fn(panel_scaled)

        _assert_lp_result_scaled(
            res_base,
            res_scaled,
            beta_factor=c,
            se_factor=abs(c),
            rtol=1e-9,
            atol=1e-9,
            check_iv_invariance=is_iv,
        )

    @pytest.mark.parametrize("c", [3.5, -2.5])
    def test_state_dep_and_asymmetric_outcome_scaling(self, c: float) -> None:
        df = _make_ts_df()
        df_s = df.copy()
        df_s["y"] = c * df_s["y"]

        for fn in (
            lambda d: lp_state_dep(
                d, y="y", x="x", state="s", horizons=[0, 2], n_lags=1, transition="logistic"
            ),
            lambda d: lp_state_dep_iv(
                d,
                y="y",
                x="x",
                z="z1",
                state="s",
                horizons=[0, 2],
                n_lags=1,
                transition="threshold",
            ),
        ):
            r0 = fn(df)
            r1 = fn(df_s)
            for lab in ("H", "L"):
                np.testing.assert_allclose(r1[f"beta_{lab}"], c * r0[f"beta_{lab}"], rtol=1e-10, atol=1e-11)
                np.testing.assert_allclose(r1[f"se_{lab}"], abs(c) * r0[f"se_{lab}"], rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(r1["diff_HL"], c * r0["diff_HL"], rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(r1["se_diff_HL"], abs(c) * r0["se_diff_HL"], rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(r1["p_diff_HL"], r0["p_diff_HL"], rtol=1e-10, atol=1e-11)

        a0 = lp_asymmetric(df, y="y", x="x", horizons=[0, 2], n_lags=1)
        a1 = lp_asymmetric(df_s, y="y", x="x", horizons=[0, 2], n_lags=1)
        for lab in ("pos", "neg"):
            np.testing.assert_allclose(a1[f"beta_{lab}"], c * a0[f"beta_{lab}"], rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(a1[f"se_{lab}"], abs(c) * a0[f"se_{lab}"], rtol=1e-10, atol=1e-11)

    @pytest.mark.parametrize("c", [3.5, -2.5])
    def test_distributional_quantile_and_did_outcome_scaling(self, c: float) -> None:
        df_d = _make_dist_df()
        df_d_s = df_d.copy()
        for col in ("b1", "b2", "b3"):
            df_d_s[col] = c * df_d_s[col]
        d0 = estimate_distributional_lp(
            df_d, shock="x", bin_cols=["b1", "b2", "b3"], controls=["w"], horizons=[0, 1, 2], n_lags=1
        )
        d1 = estimate_distributional_lp(
            df_d_s, shock="x", bin_cols=["b1", "b2", "b3"], controls=["w"], horizons=[0, 1, 2], n_lags=1
        )
        np.testing.assert_allclose(d1.irf_matrix, c * d0.irf_matrix, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(d1.se_matrix, abs(c) * d0.se_matrix, rtol=1e-9, atol=1e-9)

        df_ts = _make_ts_df()
        df_ts_s = df_ts.copy()
        df_ts_s["y"] = c * df_ts_s["y"]
        # Quantile scaling flips quantile index τ -> 1 - τ when c < 0
        q_pair = (0.25, 0.75)
        q0 = estimate_quantile_lp(
            df_ts, shock="x", outcome="y", quantiles=q_pair, horizons=[0, 1], n_lags=1
        )
        q1 = estimate_quantile_lp(
            df_ts_s, shock="x", outcome="y", quantiles=q_pair, horizons=[0, 1], n_lags=1
        )
        if c > 0:
            np.testing.assert_allclose(q1.irf_matrix, c * q0.irf_matrix, rtol=1e-8, atol=1e-8)
        else:
            np.testing.assert_allclose(q1.irf_matrix, c * q0.irf_matrix[:, ::-1], rtol=1e-8, atol=1e-8)

        did_df = _make_did_df()
        did_s = did_df.copy()
        did_s["y"] = c * did_s["y"]
        r_did0 = lp_did(did_df, y="y", treat="treat", unit="unit", time="time", horizon=3, pre_window=2)
        r_did1 = lp_did(did_s, y="y", treat="treat", unit="unit", time="time", horizon=3, pre_window=2)
        _assert_lp_result_scaled(
            r_did0.estimates, r_did1.estimates, beta_factor=c, se_factor=abs(c), rtol=1e-10, atol=1e-11
        )


# ---------------------------------------------------------------------------
# 2. Shock Scaling: shock * c -> beta / c, se / |c|; instrument scaling z * d
# ---------------------------------------------------------------------------


class TestLPShockAndInstrumentScaling:
    """Scaling the focal shock by ``c`` scales ``beta`` by ``1 / c`` and ``se`` by ``1 / |c|``."""

    @pytest.mark.parametrize("c", [3.5, -2.5, 0.25])
    @pytest.mark.parametrize("name,fn,is_iv,has_ar", TS_ESTIMATORS)
    def test_ts_lp_shock_scaling_equivariance(
        self,
        name: str,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        is_iv: bool,
        has_ar: bool,
        c: float,
    ) -> None:
        df = _make_ts_df()
        res_base = fn(df)
        df_scaled = df.copy()
        df_scaled["x"] = c * df_scaled["x"]
        res_scaled = fn(df_scaled)

        _assert_lp_result_scaled(
            res_base,
            res_scaled,
            beta_factor=1.0 / c,
            se_factor=1.0 / abs(c),
            rtol=1e-10,
            atol=1e-11,
            check_iv_invariance=is_iv,
            check_ar_bounds=has_ar,
        )

    @pytest.mark.parametrize("c", [3.5, -2.5, 0.25])
    @pytest.mark.parametrize("name,fn,is_iv", PANEL_ESTIMATORS)
    def test_panel_lp_shock_scaling_equivariance(
        self,
        name: str,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        is_iv: bool,
        c: float,
    ) -> None:
        panel = _make_panel_df(unbalanced=False)
        res_base = fn(panel)
        panel_scaled = panel.copy()
        panel_scaled["x"] = c * panel_scaled["x"]
        res_scaled = fn(panel_scaled)

        _assert_lp_result_scaled(
            res_base,
            res_scaled,
            beta_factor=1.0 / c,
            se_factor=1.0 / abs(c),
            rtol=1e-9,
            atol=1e-10,
            check_iv_invariance=is_iv,
        )

    @pytest.mark.parametrize("c", [3.5, -2.5])
    def test_state_dep_and_asymmetric_shock_scaling(self, c: float) -> None:
        df = _make_ts_df()
        df_s = df.copy()
        df_s["x"] = c * df_s["x"]

        for fn in (
            lambda d: lp_state_dep(
                d, y="y", x="x", state="s", horizons=[0, 2], n_lags=1, transition="logistic"
            ),
            lambda d: lp_state_dep_iv(
                d,
                y="y",
                x="x",
                z="z1",
                state="s",
                horizons=[0, 2],
                n_lags=1,
                transition="threshold",
            ),
        ):
            r0 = fn(df)
            r1 = fn(df_s)
            for lab in ("H", "L"):
                np.testing.assert_allclose(r1[f"beta_{lab}"], r0[f"beta_{lab}"] / c, rtol=1e-10, atol=1e-11)
                np.testing.assert_allclose(
                    r1[f"se_{lab}"], r0[f"se_{lab}"] / abs(c), rtol=1e-10, atol=1e-11
                )

        a0 = lp_asymmetric(df, y="y", x="x", horizons=[0, 2], n_lags=1)
        a1 = lp_asymmetric(df_s, y="y", x="x", horizons=[0, 2], n_lags=1)
        if c > 0:
            for lab in ("pos", "neg"):
                np.testing.assert_allclose(a1[f"beta_{lab}"], a0[f"beta_{lab}"] / c, rtol=1e-10, atol=1e-11)
                np.testing.assert_allclose(a1[f"se_{lab}"], a0[f"se_{lab}"] / c, rtol=1e-10, atol=1e-11)
        else:
            # Flipping shock sign swaps positive and negative regime sets: x_pos <-> x_neg
            np.testing.assert_allclose(a1["beta_pos"], a0["beta_neg"] / c, rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(a1["beta_neg"], a0["beta_pos"] / c, rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(a1["se_pos"], a0["se_neg"] / abs(c), rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(a1["se_neg"], a0["se_pos"] / abs(c), rtol=1e-10, atol=1e-11)

    @pytest.mark.parametrize("d1,d2", [(4.0, -0.5), (-3.0, 2.5)])
    def test_iv_instrument_scaling_invariance(self, d1: float, d2: float) -> None:
        """2SLS point estimates, SEs, MOP F, and AR sets are invariant to scaling instruments."""
        df = _make_ts_df()
        df_z = df.copy()
        df_z["z1"] = d1 * df_z["z1"]
        df_z["z2"] = d2 * df_z["z2"]

        for fn in (
            lambda d: lp_iv(
                d, y="y", x="x", z="z1", controls=["w"], horizons=[0, 2], n_lags=2, anderson_rubin=True
            ),
            lambda d: lp_iv(
                d,
                y="y",
                x="x",
                z=["z1", "z2"],
                controls=["w"],
                horizons=[0, 2],
                n_lags=2,
                anderson_rubin=True,
            ),
            lambda d: la_lp_iv(
                d,
                y="y",
                x="x",
                z=["z1", "z2"],
                controls=["w"],
                horizons=[0, 2],
                n_lags=2,
                anderson_rubin=True,
            ),
        ):
            r0 = fn(df)
            r1 = fn(df_z)
            _assert_lp_result_scaled(
                r0,
                r1,
                beta_factor=1.0,
                se_factor=1.0,
                rtol=1e-10,
                atol=1e-11,
                check_iv_invariance=True,
                check_ar_bounds=True,
            )

        panel = _make_panel_df()
        panel_z = panel.copy()
        panel_z["z"] = d1 * panel_z["z"]
        p0 = panel_lp_iv(panel, y="y", x="x", z="z", controls=["w"], horizons=[0, 2], n_lags=1)
        p1 = panel_lp_iv(panel_z, y="y", x="x", z="z", controls=["w"], horizons=[0, 2], n_lags=1)
        _assert_lp_result_scaled(
            p0, p1, beta_factor=1.0, se_factor=1.0, rtol=1e-10, atol=1e-11, check_iv_invariance=True
        )


# ---------------------------------------------------------------------------
# 3. Additive Constant Shift Invariance: y + constant
# ---------------------------------------------------------------------------


class TestLPConstantShiftInvariance:
    """Adding a constant to ``y`` (or ``x`` / panel unit-time shifts) leaves slopes invariant."""

    @pytest.mark.parametrize("const", [50.0, -123.45])
    @pytest.mark.parametrize("name,fn,is_iv,has_ar", TS_ESTIMATORS)
    def test_ts_lp_y_constant_shift_invariance(
        self,
        name: str,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        is_iv: bool,
        has_ar: bool,
        const: float,
    ) -> None:
        df = _make_ts_df()
        res_base = fn(df)
        df_shifted = df.copy()
        df_shifted["y"] = df_shifted["y"] + const
        res_shifted = fn(df_shifted)

        _assert_lp_result_scaled(
            res_base,
            res_shifted,
            beta_factor=1.0,
            se_factor=1.0,
            rtol=1e-10,
            atol=1e-10,
            check_iv_invariance=is_iv,
            check_ar_bounds=has_ar,
        )

    def test_la_lp_zero_lag_y_constant_shift_invariance(self) -> None:
        """Even when p_aug=0 (no y_{t-1} differencing), intercept absorbs y + constant."""
        df = _make_ts_df()
        df_shifted = df.copy()
        df_shifted["y"] = df_shifted["y"] + 75.0
        with pytest.warns(UserWarning, match="extra_lags=0"):
            r0 = la_lp(df, y="y", x="x", horizons=[0, 2], n_lags=0, extra_lags=0)
        with pytest.warns(UserWarning, match="extra_lags=0"):
            r1 = la_lp(df_shifted, y="y", x="x", horizons=[0, 2], n_lags=0, extra_lags=0)
        _assert_lp_result_scaled(r0, r1, beta_factor=1.0, se_factor=1.0, rtol=1e-11, atol=1e-11)

    @pytest.mark.parametrize("const", [50.0, -123.45])
    @pytest.mark.parametrize("name,fn,is_iv", PANEL_ESTIMATORS)
    def test_panel_lp_y_constant_shift_invariance(
        self,
        name: str,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        is_iv: bool,
        const: float,
    ) -> None:
        panel = _make_panel_df()
        res_base = fn(panel)
        panel_shifted = panel.copy()
        panel_shifted["y"] = panel_shifted["y"] + const
        res_shifted = fn(panel_shifted)

        _assert_lp_result_scaled(
            res_base,
            res_shifted,
            beta_factor=1.0,
            se_factor=1.0,
            rtol=1e-10,
            atol=1e-10,
            check_iv_invariance=is_iv,
        )

    def test_two_way_fe_panel_unit_and_time_additive_shift_invariance(self) -> None:
        """Two-way FE estimators absorb arbitrary unit-specific c_i and time-specific d_t shifts."""
        panel = _make_panel_df()
        rng = np.random.default_rng(77)
        units = panel.index.get_level_values("code")
        times = panel.index.get_level_values("date")
        unit_shift = pd.Series(rng.normal(0.0, 20.0, len(units.unique())), index=units.unique())
        time_shift = pd.Series(rng.normal(0.0, 15.0, len(times.unique())), index=times.unique())

        panel_shifted = panel.copy()
        panel_shifted["y"] = (
            panel_shifted["y"]
            + units.map(unit_shift).to_numpy(float)
            + times.map(time_shift).to_numpy(float)
        )

        for fn, is_iv in (
            (lambda d: panel_lp(d, y="y", x="x", controls=["w"], horizons=[0, 1, 3], n_lags=1), False),
            (lambda d: panel_lp_dk(d, y="y", x="x", controls=["w"], horizons=[0, 1, 3], n_lags=1), False),
            (
                lambda d: panel_lp_iv(
                    d, y="y", x="x", z="z", controls=["w"], horizons=[0, 1, 3], n_lags=1
                ),
                True,
            ),
        ):
            r0 = fn(panel)
            r1 = fn(panel_shifted)
            _assert_lp_result_scaled(
                r0, r1, beta_factor=1.0, se_factor=1.0, rtol=1e-10, atol=1e-10, check_iv_invariance=is_iv
            )

    def test_state_dep_asymmetric_distributional_quantile_and_did_y_shift(self) -> None:
        df = _make_ts_df()
        df_y = df.copy()
        df_y["y"] = df_y["y"] + 80.0

        sd0 = lp_state_dep(df, y="y", x="x", state="s", horizons=[0, 2], n_lags=1)
        sd1 = lp_state_dep(df_y, y="y", x="x", state="s", horizons=[0, 2], n_lags=1)
        for lab in ("H", "L"):
            np.testing.assert_allclose(sd1[f"beta_{lab}"], sd0[f"beta_{lab}"], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(sd1[f"se_{lab}"], sd0[f"se_{lab}"], rtol=1e-10, atol=1e-10)

        # Affine shift on the state variable with matching threshold leaves weights & slopes unchanged
        df_state = df.copy()
        df_state["s"] = 4.0 * df_state["s"] - 3.0
        sda0 = lp_state_dep(df, y="y", x="x", state="s", horizons=[0, 2], n_lags=1, threshold=0.2)
        sda1 = lp_state_dep(
            df_state, y="y", x="x", state="s", horizons=[0, 2], n_lags=1, threshold=4.0 * 0.2 - 3.0
        )
        for lab in ("H", "L"):
            np.testing.assert_allclose(sda1[f"beta_{lab}"], sda0[f"beta_{lab}"], rtol=1e-12, atol=1e-12)

        as0 = lp_asymmetric(df, y="y", x="x", horizons=[0, 2], n_lags=1)
        as1 = lp_asymmetric(df_y, y="y", x="x", horizons=[0, 2], n_lags=1)
        for lab in ("pos", "neg"):
            np.testing.assert_allclose(as1[f"beta_{lab}"], as0[f"beta_{lab}"], rtol=1e-10, atol=1e-10)

        q0 = estimate_quantile_lp(df, shock="x", outcome="y", quantiles=(0.25, 0.75), horizons=[0, 1], n_lags=1)
        q1 = estimate_quantile_lp(df_y, shock="x", outcome="y", quantiles=(0.25, 0.75), horizons=[0, 1], n_lags=1)
        np.testing.assert_allclose(q1.irf_matrix, q0.irf_matrix, rtol=1e-8, atol=1e-8)

        did_df = _make_did_df()
        did_y = did_df.copy()
        did_y["y"] = did_y["y"] + 45.0
        r_did0 = lp_did(did_df, y="y", treat="treat", unit="unit", time="time", horizon=3, pre_window=2)
        r_did1 = lp_did(did_y, y="y", treat="treat", unit="unit", time="time", horizon=3, pre_window=2)
        _assert_lp_result_scaled(r_did0.estimates, r_did1.estimates, beta_factor=1.0, se_factor=1.0, rtol=1e-10, atol=1e-10)

    def test_x_constant_shift_invariance_for_linear_lps(self) -> None:
        df = _make_ts_df()
        df_x = df.copy()
        df_x["x"] = df_x["x"] + 25.0
        for name, fn, is_iv, has_ar in TS_ESTIMATORS:
            r0 = fn(df)
            r1 = fn(df_x)
            _assert_lp_result_scaled(
                r0,
                r1,
                beta_factor=1.0,
                se_factor=1.0,
                rtol=1e-9,
                atol=1e-9,
                check_iv_invariance=is_iv,
                check_ar_bounds=has_ar,
            )


# ---------------------------------------------------------------------------
# 4. Shuffled DatetimeIndex Contract
# ---------------------------------------------------------------------------


class TestLPShuffledDatetimeIndexContract:
    """Verify chronological-order contracts on shuffled ``DatetimeIndex`` inputs."""

    @pytest.mark.parametrize(
        "name,fn",
        [
            ("lp_hac", lambda d: lp_hac(d, y="y", x="x", controls=["w"], horizons=[0, 1, 2], n_lags=2)),
            (
                "lp_hac_series",
                lambda d: lp_hac(d["y"], d["x"], controls=d[["w"]], horizons=[0, 1, 2], n_lags=2),
            ),
            (
                "lp_iv",
                lambda d: lp_iv(d, y="y", x="x", z="z1", controls=["w"], horizons=[0, 1, 2], n_lags=2),
            ),
            (
                "lp_iv_cumulative",
                lambda d: lp_iv(
                    d,
                    y="y",
                    x="x",
                    z="z1",
                    controls=["w"],
                    horizons=[0, 1, 2],
                    n_lags=2,
                    cumulative=True,
                ),
            ),
            (
                "lp_state_dep_lag1",
                lambda d: lp_state_dep(
                    d, y="y", x="x", state="s", horizons=[0, 1], n_lags=1, state_lag=1
                ),
            ),
            (
                "lp_state_dep_iv_lag1",
                lambda d: lp_state_dep_iv(
                    d, y="y", x="x", z="z1", state="s", horizons=[0, 1], n_lags=1, state_lag=1
                ),
            ),
            (
                "lp_state_dep_iv_cumulative",
                lambda d: lp_state_dep_iv(
                    d, y="y", x="x", z="z1", state="s", horizons=[0, 1], n_lags=1, cumulative=True
                ),
            ),
            (
                "estimate_quantile_lp",
                lambda d: estimate_quantile_lp(
                    d, shock="x", outcome="y", quantiles=(0.25, 0.5, 0.75), horizons=[0, 1], n_lags=1
                ),
            ),
        ],
    )
    def test_ts_estimators_reject_shuffled_datetime_index_and_recover_on_sort(
        self, name: str, fn: Callable[[pd.DataFrame], pd.DataFrame]
    ) -> None:
        df = _make_ts_df()
        rng = np.random.default_rng(999)
        df_shuf = df.iloc[rng.permutation(len(df))].copy()

        expected = fn(df)
        with pytest.raises(ValueError):
            fn(df_shuf)

        recovered = fn(df_shuf.sort_index())
        if hasattr(expected, "irf_matrix"):
            np.testing.assert_allclose(recovered.irf_matrix, expected.irf_matrix, rtol=1e-14, atol=1e-14)
        else:
            pd.testing.assert_frame_equal(pd.DataFrame(recovered), pd.DataFrame(expected))

    def test_distributional_lp_ts_rejects_shuffled_datetime_index(self) -> None:
        df_d = _make_dist_df()
        rng = np.random.default_rng(998)
        df_shuf = df_d.iloc[rng.permutation(len(df_d))].copy()

        expected = estimate_distributional_lp(
            df_d, shock="x", bin_cols=["b1", "b2", "b3"], controls=["w"], horizons=[0, 1], n_lags=1
        )
        with pytest.raises(ValueError, match=r"sort_index\(\)"):
            estimate_distributional_lp(
                df_shuf, shock="x", bin_cols=["b1", "b2", "b3"], controls=["w"], horizons=[0, 1], n_lags=1
            )
        recovered = estimate_distributional_lp(
            df_shuf.sort_index(),
            shock="x",
            bin_cols=["b1", "b2", "b3"],
            controls=["w"],
            horizons=[0, 1],
            n_lags=1,
        )
        np.testing.assert_allclose(recovered.irf_matrix, expected.irf_matrix, rtol=1e-14, atol=1e-14)

    @pytest.mark.parametrize("name,fn,is_iv", PANEL_ESTIMATORS)
    def test_panel_estimators_row_order_invariance_on_shuffled_datetime_index(
        self,
        name: str,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        is_iv: bool,
    ) -> None:
        """All panel LP estimators sort by ``(entity, time)`` and give identical results when shuffled."""
        panel = _make_panel_df()
        rng = np.random.default_rng(888)
        panel_shuf = panel.iloc[rng.permutation(len(panel))].copy()

        res_sorted = fn(panel)
        res_shuf = fn(panel_shuf)
        pd.testing.assert_frame_equal(pd.DataFrame(res_shuf), pd.DataFrame(res_sorted))

        # Long-form DataFrame with shuffled rows and unit_col/time_col matches MultiIndex
        long_shuf = panel_shuf.reset_index()
        if name == "panel_lp_cluster":
            res_long = panel_lp(
                long_shuf,
                y="y",
                x="x",
                controls=["w"],
                horizons=[0, 1, 3],
                n_lags=1,
                unit_col="code",
                time_col="date",
            )
            pd.testing.assert_frame_equal(pd.DataFrame(res_long), pd.DataFrame(res_sorted))

    def test_panel_distributional_and_did_row_order_invariance(self) -> None:
        rng = np.random.default_rng(777)
        panel = _make_panel_df()
        panel["b1"] = 0.4 + 0.03 * panel["x"]
        panel["b2"] = 1.0 - panel["b1"]
        panel_shuf = panel.iloc[rng.permutation(len(panel))].copy()

        d0 = estimate_distributional_lp(
            panel,
            shock="x",
            bin_cols=["b1", "b2"],
            controls=["w"],
            horizons=[0, 1],
            n_lags=1,
            cov_type="driscoll_kraay",
            unit_col="code",
            time_col="date",
        )
        d1 = estimate_distributional_lp(
            panel_shuf,
            shock="x",
            bin_cols=["b1", "b2"],
            controls=["w"],
            horizons=[0, 1],
            n_lags=1,
            cov_type="driscoll_kraay",
            unit_col="code",
            time_col="date",
        )
        np.testing.assert_allclose(d1.irf_matrix, d0.irf_matrix, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(d1.se_matrix, d0.se_matrix, rtol=1e-14, atol=1e-14)

        did_df = _make_did_df()
        did_shuf = did_df.iloc[rng.permutation(len(did_df))].copy()
        r0 = lp_did(did_df, y="y", treat="treat", unit="unit", time="time", horizon=3, pre_window=2)
        r1 = lp_did(did_shuf, y="y", treat="treat", unit="unit", time="time", horizon=3, pre_window=2)
        pd.testing.assert_frame_equal(pd.DataFrame(r1.estimates), pd.DataFrame(r0.estimates))

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "Time-series LP estimators (la_lp, la_lp_iv, lp_state_dep[state_lag=0], "
            "lp_state_dep_iv[state_lag=0], lp_asymmetric, smooth_lp, lp_quantile) "
            "shift rows positionally without calling check_regular_index or sort_index, "
            "silently producing corrupted estimates on a shuffled DatetimeIndex."
        ),
    )
    @pytest.mark.parametrize(
        "name,fn",
        [
            ("la_lp", lambda d: la_lp(d, y="y", x="x", controls=["w"], horizons=[0, 1, 2], n_lags=2)),
            (
                "la_lp_iv",
                lambda d: la_lp_iv(d, y="y", x="x", z="z1", controls=["w"], horizons=[0, 1, 2], n_lags=2),
            ),
            (
                "lp_state_dep_default_lag0",
                lambda d: lp_state_dep(d, y="y", x="x", state="s", horizons=[0, 1], n_lags=1),
            ),
            (
                "lp_state_dep_iv_default_lag0",
                lambda d: lp_state_dep_iv(
                    d, y="y", x="x", z="z1", state="s", horizons=[0, 1], n_lags=1, cumulative=False
                ),
            ),
            (
                "lp_asymmetric",
                lambda d: lp_asymmetric(d, y="y", x="x", horizons=[0, 1], n_lags=1),
            ),
            (
                "smooth_lp",
                lambda d: smooth_lp(d, y="y", x="x", controls=["w"], horizons=[0, 1, 2, 3], n_lags=1),
            ),
            (
                "lp_quantile",
                lambda d: lp_quantile(
                    d, y="y", x="x", quantiles=(0.5,), horizons=[0, 1], n_lags=1, n_boot=5
                ),
            ),
        ],
    )
    def test_ts_estimators_without_index_guard_must_raise_or_match_sorted(
        self, name: str, fn: Callable[[pd.DataFrame], pd.DataFrame]
    ) -> None:
        df = _make_ts_df()
        rng = np.random.default_rng(555)
        df_shuf = df.iloc[rng.permutation(len(df))].copy()
        expected = fn(df)

        try:
            actual = fn(df_shuf)
        except ValueError:
            return
        np.testing.assert_allclose(
            np.asarray(actual.point, dtype=float),
            np.asarray(expected.point, dtype=float),
            rtol=1e-12,
            atol=1e-12,
        )
