import numpy as np
import pandas as pd
import pytest

from puremacro.lp._panel_helpers import two_way_fe_within


def _make_balanced_panel(rng, N=8, T=40, beta=0.5):
    """Balanced panel with entity + time FE and a true slope of `beta`."""
    rows = []
    entity_fe = rng.standard_normal(N) * 2
    time_fe = rng.standard_normal(T)
    for i in range(N):
        x = rng.standard_normal(T)
        y = entity_fe[i] + time_fe + beta * x + rng.standard_normal(T) * 0.5
        for t in range(T):
            rows.append({"code": f"E{i:02d}", "date": pd.Timestamp("2010-01-01") + pd.DateOffset(months=t),
                         "x": x[t], "y": y[t]})
    return pd.DataFrame(rows).set_index(["code", "date"]).sort_index()


def test_two_way_fe_recovers_slope():
    rng = np.random.default_rng(7)
    df = _make_balanced_panel(rng, N=10, T=60, beta=0.7)
    out = two_way_fe_within(df, y_col="y", x_cols=["x"])
    assert abs(out["beta"][0] - 0.7) < 0.05  # within 5pp of true slope
    assert {"beta", "se", "t", "vcov", "residuals", "n_obs",
            "entity_keys", "time_keys"}.issubset(out.keys())


def test_two_way_fe_parity_with_linearmodels():
    rng = np.random.default_rng(11)
    df = _make_balanced_panel(rng, N=8, T=50, beta=0.4)
    out = two_way_fe_within(df, y_col="y", x_cols=["x"])
    # Reference: linearmodels PanelOLS with entity + time FE, balanced panel.
    from linearmodels.panel import PanelOLS
    ref = PanelOLS.from_formula("y ~ x + EntityEffects + TimeEffects", data=df).fit()
    # PanelOLS prefixes parameter names; for a single regressor it's just 'x'.
    ref_beta = float(ref.params["x"])
    assert abs(out["beta"][0] - ref_beta) < 1e-6, f"beta mismatch: {out['beta'][0]} vs {ref_beta}"


def _slope_with_dummies(df):
    """Slope of y on x with one dummy per entity and per period."""
    dummies = [pd.get_dummies(df.index.get_level_values(i)).to_numpy(float) for i in (0, 1)]
    X = np.column_stack([df["x"], *dummies])
    return np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0][0]


@pytest.mark.parametrize("periods, seen, per_start", [(40, 2, 10), (80, 2, 10), (100, 8, 3)])
def test_two_way_fe_is_the_dummy_regression_in_a_rotating_panel(periods, seen, per_start):
    """Each entity is seen in a few consecutive periods, as in a rotating survey.

    Up to 7.1.1 the means were removed 200 times at most, which is not enough here: with 40
    periods and two visits the slope was 0.926 instead of 0.920.
    """
    rng = np.random.default_rng(1)
    start = np.repeat(np.arange(periods - seen + 1), per_start)
    code = np.repeat(np.arange(len(start)), seen)
    date = (start[:, None] + np.arange(seen)).ravel()
    effect = rng.standard_normal(len(start))[code]
    x = 0.05 * date + effect + rng.standard_normal(len(code))
    y = x + 0.3 * date + effect + rng.standard_normal(len(code))
    df = pd.DataFrame({"y": y, "x": x}, index=pd.MultiIndex.from_arrays([code, date],
                                                                       names=["code", "date"]))
    assert two_way_fe_within(df, y_col="y", x_cols=["x"])["beta"][0] == pytest.approx(
        _slope_with_dummies(df), abs=1e-9)


def test_two_way_fe_handles_groups_that_share_no_period():
    """Two sets of entities seen in different periods: the effects are not unique, the slope is."""
    rng = np.random.default_rng(3)
    df = _make_balanced_panel(rng, N=8, T=20)
    code, date = df.index.get_level_values(0), df.index.get_level_values(1)
    late = date >= pd.Timestamp("2010-11-01")
    df = df[(code < "E04") != late]
    df = df[rng.random(len(df)) < 0.7]
    for rounds in (1, 200):
        out = two_way_fe_within(df, y_col="y", x_cols=["x"], max_iter=rounds)
        assert out["beta"][0] == pytest.approx(_slope_with_dummies(df), abs=1e-8)


def _rotating_iv_panel(periods=60, seen=6, per_start=6, seed=2):
    """Entities seen six periods in a row; x is endogenous and z its instrument."""
    rng = np.random.default_rng(seed)
    start = np.repeat(np.arange(periods - seen + 1), per_start)
    code = np.repeat(np.arange(len(start)), seen)
    date = (start[:, None] + np.arange(seen)).ravel()
    effect = rng.standard_normal(len(start))[code]
    z, u = rng.standard_normal((2, len(code)))
    z = z + 0.1 * date + effect
    x = z + u
    y = np.cumsum(0.5 * x + u + rng.standard_normal(len(code))) + 0.3 * date ** 1.5
    return pd.DataFrame({"code": code, "date": pd.Period("2000-01", "M") + date,
                         "y": y, "x": x, "z": z}).assign(date=lambda d: d["date"].dt.to_timestamp())


def _impact_with_dummies(df, regressors, instruments):
    """2SLS slopes of y(t) - y(t-1) at h = 0 with one dummy per entity and per period."""
    dy = df.groupby("code")["y"].diff()
    sub = df[dy.notna()]
    dummies = np.column_stack([pd.get_dummies(sub[c]).to_numpy(float) for c in ("code", "date")])
    X = np.column_stack([sub[regressors].to_numpy(), dummies])
    Z = np.column_stack([sub[instruments].to_numpy(), dummies])
    fitted = Z @ np.linalg.lstsq(Z, X, rcond=1e-10)[0]
    return np.linalg.lstsq(fitted, dy.dropna().to_numpy(), rcond=1e-10)[0][: len(regressors)]


def test_panel_lp_iv_is_the_dummy_regression_in_a_rotating_panel():
    """500 rounds of removing means were not enough in this panel up to 7.1.1."""
    from puremacro.lp.panel_iv import panel_lp_iv

    df = _rotating_iv_panel(periods=100, seen=3, per_start=4)
    out = panel_lp_iv(df.set_index(["code", "date"]), y="y", x="x", z="z", horizons=[0], n_lags=0)
    assert out.beta[0] == pytest.approx(_impact_with_dummies(df, ["x"], ["z"])[0], abs=1e-9)


def test_teaching_panel_lps_are_dummy_regressions_in_unbalanced_panels():
    """One round is exact only if every entity is seen in every period."""
    from puremacro.teaching.garch_iv import panel_lp_sigma_iv, panel_lp_two_shocks

    df = _rotating_iv_panel()
    common = dict(y="y", horizons=[0], fe="two-way", n_lags=0)
    iv = panel_lp_sigma_iv(df, sigma="x", instruments=["z"], **common)
    assert iv.loc[0, "beta_iv"] == pytest.approx(_impact_with_dummies(df, ["x"], ["z"])[0], abs=1e-8)
    two = panel_lp_two_shocks(df, shock_a="x", shock_b="z", **common)
    for tag, name in (("a", "x"), ("b", "z")):
        assert two.loc[0, f"beta_{tag}"] == pytest.approx(
            _impact_with_dummies(df, [name], [name])[0], abs=1e-8)


@pytest.mark.parametrize("name", ["panel_lp", "panel_lp_dk"])
def test_panel_lps_are_dummy_regressions_in_a_rotating_panel(name):
    """Each entity is seen in 6 of 60 periods.

    Up to 7.1.1 the means were removed 200 times at most: the impact response was 0.975
    instead of 0.937.
    """
    from puremacro.lp import panel, panel_dk

    estimate = {"panel_lp": panel.panel_lp, "panel_lp_dk": panel_dk.panel_lp_dk}[name]
    df = _rotating_iv_panel()
    by_entity = df.groupby("code")
    frame = df.assign(x_lag=by_entity["x"].shift(1), y_lag=by_entity["y"].shift(1))
    res = estimate(df.set_index(["code", "date"]), y="y", x="x", horizons=[0, 1], n_lags=1)
    for h, beta in zip((0, 1), np.ravel(res.beta)):
        change = by_entity["y"].shift(-h) - by_entity["y"].shift(1)
        sub = frame.assign(change=change).dropna(subset=["change", "x_lag", "y_lag"])
        dummies = [pd.get_dummies(sub[c]).to_numpy(float) for c in ("code", "date")]
        X = np.column_stack([sub[["x", "x_lag", "y_lag"]].to_numpy(), *dummies])
        expected = np.linalg.lstsq(X, sub["change"].to_numpy(), rcond=1e-10)[0][0]
        assert beta == pytest.approx(expected, abs=1e-9)
