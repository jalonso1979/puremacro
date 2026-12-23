"""Finite-sample factors, t critical values and metadata of panel LP inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t as student_t

from puremacro.lp import (
    cce_panel_lp,
    lp_did,
    mean_group_panel_lp,
    panel_lp,
    panel_lp_dk,
    panel_lp_iv,
)

_HS = [0, 2, 4]


def _panel(seed: int = 0, N: int = 8, T: int = 60, drop: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-01", periods=T, freq="QS")
    f = rng.standard_normal(T)
    rows = []
    for i in range(N):
        yv = 0.0
        for t in range(T):
            z, e = rng.standard_normal(2)
            xv = 0.8 * z + 0.6 * e
            yv = 0.8 * yv + xv + 0.3 * f[t] + rng.standard_normal()
            rows.append((f"c{i:02d}", dates[t], yv, xv, z))
    df = pd.DataFrame(rows, columns=["code", "date", "y", "x", "z"]).set_index(["code", "date"])
    if drop:
        df.loc[rng.random(len(df)) < drop, "y"] = np.nan
    return df


def _design(df: pd.DataFrame, h: int, n_lags: int = 2) -> pd.DataFrame:
    g = df.groupby(level="code")
    out = pd.DataFrame({"dy": g["y"].shift(-h) - g["y"].shift(1), "x": df["x"], "z": df["z"]})
    for lag in range(1, n_lags + 1):
        out[f"x{lag}"] = g["x"].shift(lag)
        out[f"y{lag}"] = g["y"].shift(lag)
    return out.dropna()


def _statsmodels_xtreg(sub: pd.DataFrame, rhs: list[str]):
    """Stata's ``xtreg dy rhs i.date, fe vce(cluster code)``.

    ``xtreg, fe`` runs OLS with a constant on variables demeaned by entity (plus
    the grand mean), so K counts slopes, period dummies and the constant;
    statsmodels then applies G/(G-1) * (N-1)/(N-K), which is Stata's factor.
    """
    sm = pytest.importorskip("statsmodels.api")
    code = sub.index.get_level_values("code")
    D = pd.get_dummies(sub.index.get_level_values("date"), drop_first=True, dtype=float)
    D.index = sub.index
    Z = pd.concat([sub[["dy", *rhs]], D], axis=1)
    Z = Z - Z.groupby(level="code").transform("mean") + Z.mean()
    X = sm.add_constant(Z.drop(columns="dy").to_numpy())
    return sm.OLS(Z["dy"].to_numpy(), X).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(code)[0], "use_correction": True},
        use_t=True,
    )


@pytest.mark.parametrize("drop", [0.0, 0.1])
def test_clustered_errors_match_the_xtreg_convention(drop: float) -> None:
    df = _panel(drop=drop)
    res = panel_lp(df, "y", "x", horizons=_HS, n_lags=2, alpha=0.05)
    for i, h in enumerate(_HS):
        ref = _statsmodels_xtreg(_design(df, h), ["x", "x1", "y1", "x2", "y2"])
        assert res["beta"].iloc[i] == pytest.approx(ref.params[1], rel=1e-7)
        assert res["se"].iloc[i] == pytest.approx(ref.bse[1], rel=1e-7)
        # t(G-1) critical value, as Stata and statsmodels use with clusters.
        lo, hi = ref.conf_int(0.05)[1]
        assert res["lo"].iloc[i] == pytest.approx(lo, rel=1e-6)
        assert res["hi"].iloc[i] == pytest.approx(hi, rel=1e-6)


@pytest.mark.parametrize("drop", [0.0, 0.1])
def test_driscoll_kraay_errors_match_linearmodels(drop: float) -> None:
    PanelOLS = pytest.importorskip("linearmodels.panel").PanelOLS
    df = _panel(seed=1, N=12, drop=drop)
    res = panel_lp_dk(df, "y", "x", horizons=_HS, n_lags=2, time_lags=4)
    via_panel_lp = panel_lp(df, "y", "x", horizons=_HS, n_lags=2, cov_type="dk", time_lags=4)
    for i, h in enumerate(_HS):
        sub = _design(df, h)
        ref = PanelOLS(
            sub["dy"], sub[["x", "x1", "y1", "x2", "y2"]], entity_effects=True, time_effects=True
        ).fit(cov_type="kernel", kernel="bartlett", bandwidth=4, debiased=True)
        assert res["se"].iloc[i] == pytest.approx(ref.std_errors["x"], rel=1e-7)
        T = sub.index.get_level_values("date").nunique()
        half = student_t.ppf(0.95, T - 1) * ref.std_errors["x"]
        assert res["hi"].iloc[i] - res["beta"].iloc[i] == pytest.approx(half, rel=1e-7)
    np.testing.assert_allclose(via_panel_lp["se"], res["se"], rtol=1e-12)


def test_iv_errors_and_first_stage_use_the_same_convention() -> None:
    df = _panel(seed=2)
    res = panel_lp_iv(df, "y", "x", "z", horizons=_HS, n_lags=2)
    ols = panel_lp(df, "y", "x", horizons=_HS, n_lags=2)
    self_iv = panel_lp_iv(df, "y", "x", "x", horizons=_HS, n_lags=2)
    np.testing.assert_allclose(self_iv["se"], ols["se"], rtol=1e-9)
    np.testing.assert_allclose(self_iv["lo"], ols["lo"], rtol=1e-9)
    for i, h in enumerate(_HS):
        sub = _design(df, h).rename(columns={"dy": "_", "x": "dy"})
        fs = _statsmodels_xtreg(sub, ["z", "x1", "y1", "x2", "y2"])
        assert res["first_stage_f"].iloc[i] == pytest.approx(fs.tvalues[1] ** 2, rel=1e-6)


def test_cce_pooled_errors_match_the_xtreg_convention() -> None:
    sm = pytest.importorskip("statsmodels.api")
    df = _panel(seed=3)
    res = cce_panel_lp(df, "y", "x", horizons=[0, 2], n_lags=1)
    for i, h in enumerate([0, 2]):
        sub = _design(df, h, 1).drop(columns="z")
        sub["ybar"] = df["y"].groupby(level="date").transform("mean")
        sub["xbar"] = df["x"].groupby(level="date").transform("mean")
        Z = sub - sub.groupby(level="code").transform("mean") + sub.mean()
        X = sm.add_constant(Z[["x", "x1", "y1", "ybar", "xbar"]].to_numpy())
        ref = sm.OLS(Z["dy"].to_numpy(), X).fit(
            cov_type="cluster",
            cov_kwds={"groups": pd.factorize(sub.index.get_level_values("code"))[0]},
            use_t=True,
        )
        assert res["se"].iloc[i] == pytest.approx(ref.bse[1], rel=1e-7)
        assert res["lo"].iloc[i] == pytest.approx(ref.conf_int(0.10)[1][0], rel=1e-6)


@pytest.mark.parametrize("which", ["mean_group", "cce"])
def test_mean_group_bands_use_t_critical_values(which: str) -> None:
    """The mean-group SE is the SE of a mean of N estimates: t with N-1 df."""
    df = _panel(seed=4, N=6)
    if which == "mean_group":
        def fit(**kw):
            return mean_group_panel_lp(df, "y", "x", horizons=_HS, n_lags=1, **kw)
    else:
        def fit(**kw):
            return cce_panel_lp(df, "y", "x", horizons=_HS, n_lags=1, estimator="mean_group", **kw)
    new, old = fit(), fit(small_sample_correction=False)
    np.testing.assert_allclose((new["hi"] - new["beta"]) / new["se"], student_t.ppf(0.95, 5))
    np.testing.assert_allclose((old["hi"] - old["beta"]) / old["se"], norm.ppf(0.95))
    np.testing.assert_allclose(new["se"], old["se"])


@pytest.mark.parametrize("fn", [panel_lp, panel_lp_dk])
def test_correction_can_be_switched_off(fn) -> None:
    df = _panel(seed=5)
    new = fn(df, "y", "x", horizons=_HS, n_lags=2)
    old = fn(df, "y", "x", horizons=_HS, n_lags=2, small_sample_correction=False)
    N = np.array([len(_design(df, h)) for h in _HS], dtype=float)
    T = np.array([60 - 2 - h for h in _HS], dtype=float)
    if fn is panel_lp:
        factor = 8 / 7 * (N - 1) / (N - 5 - T)
    else:
        factor = N / (N - 5 - 8 - T + 1)
    np.testing.assert_allclose(new["se"] / old["se"], np.sqrt(factor), rtol=1e-10)
    np.testing.assert_allclose((old["hi"] - old["beta"]) / old["se"], norm.ppf(0.95), rtol=1e-12)


def test_results_record_how_the_errors_were_computed() -> None:
    df = _panel(seed=6)
    cl = panel_lp(df, "y", "x", horizons=_HS)
    dk = panel_lp_dk(df, "y", "x", horizons=_HS)
    assert cl.metadata["cov_type"] == "cluster" and "clustered by code" in cl.summary()
    assert dk.metadata["cov_type"] == "driscoll-kraay" and dk.method == "panel_lp_dk"
    # floor(4 (T/100)^(2/9)) with T = 58, 56, 54 periods is 3.
    assert dk.metadata["bandwidth_by_horizon"] == {0: 3, 2: 3, 4: 3}
    assert "Bartlett(3)" in dk.summary()
    assert dk.metadata["n_entities_by_horizon"][0] == 8
    assert dk.metadata["n_periods_by_horizon"] == {0: 58, 2: 56, 4: 54}
    assert dk.metadata["n_obs_by_horizon"][0] == 8 * 58
    with pytest.warns(UserWarning, match="time_lags is ignored"):
        panel_lp(df, "y", "x", horizons=[0], time_lags=3)
    with pytest.raises(ValueError, match="time_lags"):
        panel_lp_dk(df, "y", "x", horizons=[0], time_lags=-1)


def _staggered_panel(seed: int = 0, units: int = 12, T: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(units):
        g = 8 + 2 * i if i < 6 else 10_000
        e = 0.0
        for t in range(T):
            e = 0.5 * e + rng.standard_normal()
            rows.append((i, i // 2, t, float(t >= g), rng.standard_normal(), i + e))
    return pd.DataFrame(rows, columns=["unit", "group", "time", "D", "w", "y"])


@pytest.mark.parametrize("weights", ["equal", "vw"])
@pytest.mark.parametrize("cluster", ["unit", "group"])
def test_lp_did_errors_match_wls_with_period_dummies(weights: str, cluster: str) -> None:
    """Stata's ``reghdfe dy dD w [pw], absorb(time) vce(cluster)``: G/(G-1) (N-1)/(N-K), t(G-1).

    K counts the slopes and the period effects; statsmodels applies the same factor.
    """
    sm = pytest.importorskip("statsmodels.api")
    df = _staggered_panel()
    res = lp_did(df, "y", "D", "unit", "time", horizons=[0, 3], pre_window=2, controls=["w"],
                 weights=weights, cluster=cluster, alpha=0.05).estimates.set_index("h", drop=False)
    g = df.groupby("unit")
    for h in (-2, 0, 3):
        d = df.assign(dy=g["y"].shift(-h) - g["y"].shift(1),
                      new=((df["D"] == 1) & (g["D"].shift(1) == 0)).astype(float),
                      later=g["D"].shift(-max(h, 0))).dropna(subset=["dy"])
        d = d[(d["new"] == 1) | (d["later"] == 0)]
        treated = d.groupby("time")["new"].transform("sum")
        clean = d.groupby("time")["new"].transform(lambda s: (1 - s).sum())
        d, treated, clean = (o[(treated > 0) & (clean > 0)] for o in (d, treated, clean))
        w = np.where(d["new"] == 1, 1.0, treated / clean) if weights == "equal" else np.ones(len(d))
        X = pd.concat([d[["new", "w"]], pd.get_dummies(d["time"], dtype=float)], axis=1)
        ref = sm.WLS(d["dy"].to_numpy(), X.to_numpy(), weights=w).fit(
            cov_type="cluster", cov_kwds={"groups": d[cluster].to_numpy()}, use_t=True)
        assert res.loc[h, "beta"] == pytest.approx(ref.params[0], rel=1e-8)
        assert res.loc[h, "se"] == pytest.approx(ref.bse[0], rel=1e-8)
        lo, hi = ref.conf_int(0.05)[0]
        assert res.loc[h, "lo"] == pytest.approx(lo, rel=1e-7)
        assert res.loc[h, "hi"] == pytest.approx(hi, rel=1e-7)


def test_lp_did_correction_can_be_switched_off() -> None:
    df = _staggered_panel(seed=1)
    kw = dict(horizons=[0, 1], pre_window=2)
    new = lp_did(df, "y", "D", "unit", "time", **kw)
    old = lp_did(df, "y", "D", "unit", "time", small_sample_correction=False, **kw)
    e, o = (r.estimates[r.estimates["h"] != -1] for r in (new, old))
    N, T = e["n_obs"], e["n_periods"]
    G = 12  # every unit is a clean control of some event at these horizons
    np.testing.assert_allclose(
        (e["se"] / o["se"]) ** 2, G / (G - 1) * (N - 1) / (N - 1 - T), rtol=1e-10)
    np.testing.assert_allclose((o["hi"] - o["beta"]) / o["se"], norm.ppf(0.95), rtol=1e-12)
    np.testing.assert_allclose((e["hi"] - e["beta"]) / e["se"], student_t.ppf(0.95, G - 1), rtol=1e-12)
    assert "small-sample factor and t" in new.summary()
    assert "small-sample" not in old.summary()
    base = new.estimates.set_index("h").loc[-1]
    assert base["beta"] == base["se"] == base["lo"] == base["hi"] == 0.0


def _null_panel(seed: int, N: int = 6, T: int = 50) -> pd.DataFrame:
    """Random walks and an unrelated regressor: the true response is zero."""
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [list("abcdef")[:N], pd.date_range("2000-01-01", periods=T, freq="QS")],
        names=["code", "date"])
    e, x = rng.standard_normal((2, N, T))
    return pd.DataFrame({"y": e.cumsum(axis=1).ravel(), "x": x.ravel(),
                         "z": x.ravel() + 0.5 * rng.standard_normal(N * T)}, index=idx)


_ESTIMATORS = {
    "panel_lp": lambda d, **kw: panel_lp(d, "y", "x", **kw),
    "panel_lp_dk": lambda d, **kw: panel_lp_dk(d, "y", "x", **kw),
    "panel_lp_iv": lambda d, **kw: panel_lp_iv(d, "y", "x", "z", **kw),
    "cce_pooled": lambda d, **kw: cce_panel_lp(d, "y", "x", **kw),
    "cce_mean_group": lambda d, **kw: cce_panel_lp(d, "y", "x", estimator="mean_group", **kw),
    "mean_group": lambda d, **kw: mean_group_panel_lp(d, "y", "x", **kw),
}


def _stars(res) -> list[str]:
    rows = [ln for ln in res.summary().splitlines() if ln.strip()[:1].isdigit()]
    assert len(rows) == len(res)
    return ["*" * ln.count("*") for ln in rows]


@pytest.mark.parametrize("name", list(_ESTIMATORS))
def test_stars_agree_with_the_bands(name: str) -> None:
    """One, two and three stars mean that the 90%, 95% and 99% bands exclude zero."""
    from puremacro.reports import compare_irfs

    fit = _ESTIMATORS[name]
    seen = set()
    for seed in range(25):
        df = _null_panel(seed)
        n_levels = np.zeros(2, dtype=int)
        for alpha in (0.10, 0.05, 0.01):
            res = fit(df, horizons=[0, 1], n_lags=1, alpha=alpha)
            n_levels += ((res["lo"] > 0) | (res["hi"] < 0)).to_numpy()
        expected = ["*" * int(k) for k in n_levels]
        assert _stars(res) == expected, (seed, res.summary())
        table = compare_irfs({"a": res, "b": res}).to_frame("coef_se")
        assert ["*" * c.count("*") for c in table["a"].iloc[::2]] == expected
        z = np.abs(res["beta"] / res["se"]).to_numpy()
        seen |= {bool(s) for s in expected}
        seen |= {"normal differs"} if np.any((z > norm.ppf(0.95)) & (n_levels == 0)) else set()
    # The samples contain rejections, non-rejections and cases where 1.645 would mislead.
    assert {True, False} <= seen
    assert name == "panel_lp_dk" or "normal differs" in seen


def test_star_thresholds_come_from_the_t_table() -> None:
    """Two-sided critical values of t(5): 2.015, 2.571 and 4.032 (any printed t table)."""
    from puremacro.lp._results import _sig_flag

    for ratio, flag in [(2.01, ""), (2.02, "*"), (2.57, "*"), (2.58, "**"), (4.03, "**"), (4.04, "***")]:
        assert _sig_flag(-ratio, 1.0, np.nan, np.nan, 5.0) == flag
    for ratio, flag in [(1.64, ""), (1.65, "*"), (1.95, "*"), (1.97, "**"), (2.57, "**"), (2.58, "***")]:
        assert _sig_flag(ratio, 1.0, np.nan, np.nan) == flag
    df = _null_panel(0)
    assert "two-sided t, 5 df" in panel_lp(df, "y", "x", horizons=[0]).summary()
    old = panel_lp(df, "y", "x", horizons=[0], small_sample_correction=False)
    assert "two-sided normal" in old.summary()


@pytest.mark.slow
def test_corrected_bands_cover_better_with_eight_units() -> None:
    """Nominal 90%, 8 units and 60 periods; the uncorrected band covers about 0.80."""
    hits = np.zeros((2, 2))
    reps = 400
    for r in range(reps):
        df = _panel(seed=10_000 + r)
        for j, flag in enumerate((True, False)):
            res = panel_lp(df, "y", "x", horizons=[0, 2], n_lags=2, small_sample_correction=flag)
            truth = np.array([1.0, 0.64])
            hits[j] += (res["lo"].to_numpy() <= truth) & (truth <= res["hi"].to_numpy())
    cover = hits / reps
    assert 0.86 < cover[0, 0] < 0.95
    assert np.all(cover[0] > cover[1] + 0.05), cover
