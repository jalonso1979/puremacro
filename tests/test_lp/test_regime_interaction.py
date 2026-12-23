"""Tests for lp.panel.lp_panel_regime_interaction (ported from legacy)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.lp.panel import lp_panel_regime_interaction


def _toy_regime_panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in "ABCDE":
        for t in range(60):
            regime = 0 if t < 30 else 1
            rows.append({
                "code": c, "date": t,
                "shock": rng.standard_normal(),
                "y": rng.standard_normal(),
                "regime": regime,
            })
    return pd.DataFrame(rows)


def test_lp_panel_regime_interaction_returns_long_dataframe():
    """The function returns a long-form DataFrame keyed by (h, regime).

    PINS the canonical kwarg names: y/x/regime_col/horizons/n_lags/
    entity_level/time_level/alpha. Task 5 rewrites callers to match.
    """
    df = _toy_regime_panel()
    result = lp_panel_regime_interaction(
        df,
        y="y", x="shock",
        regime_col="regime",
        horizons=range(0, 5),
        n_lags=1,
        entity_level="code",
        time_level="date",
    )
    assert isinstance(result, pd.DataFrame)
    # Must expose per-regime beta + SE at each horizon.
    assert "h" in result.columns
    assert "regime" in result.columns
    assert "beta" in result.columns
    assert "se" in result.columns
    assert set(result["regime"].unique()) == {0, 1}
    assert set(result["h"].unique()) == set(range(0, 5))


def test_lp_panel_regime_interaction_respects_alpha_kwarg():
    """alpha=0.10 -> 90% CI columns lo/hi populated."""
    df = _toy_regime_panel()
    result = lp_panel_regime_interaction(
        df, y="y", x="shock", regime_col="regime",
        horizons=range(0, 3), n_lags=1,
        entity_level="code", time_level="date",
        alpha=0.10,
    )
    # CI band columns must be present.
    assert {"lo", "hi"}.issubset(set(result.columns)) or \
           {"ci_lo", "ci_hi"}.issubset(set(result.columns))


# --------------------------------------------------------------------------- #
# Regime-equality test                                                         #
# --------------------------------------------------------------------------- #

def _regime_panel(b1: float, b2: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n, T = 20, 50
    df = pd.DataFrame({
        "code": np.repeat(np.arange(n), T), "date": np.tile(np.arange(T), n),
        "shock": rng.standard_normal(n * T), "regime": rng.integers(0, 2, n * T),
    })
    slope = np.where(df["regime"] == 0, b1, b2)
    df["y"] = slope * df["shock"] + 0.5 * rng.standard_normal(n * T)
    return df


def test_regime_equality_pvalue_is_the_wald_test() -> None:
    PanelOLS = pytest.importorskip("linearmodels.panel").PanelOLS
    from scipy.stats import chi2

    df = _regime_panel(1.0, 1.05, seed=3)
    out = lp_panel_regime_interaction(
        df, y="y", x="shock", regime_col="regime", horizons=[0], n_lags=1)
    d = df.copy()
    d["a"], d["b"] = d["shock"] * (d["regime"] == 0), d["shock"] * (d["regime"] == 1)
    g = d.groupby("code")
    d["y1"], d["x1"] = g["y"].shift(1), g["shock"].shift(1)
    d = d.dropna().set_index(["code", "date"])
    bw = int(0.75 * 50 ** (1 / 3))
    fit = PanelOLS(d["y"], d[["a", "b", "y1", "x1"]], entity_effects=True, time_effects=True).fit(
        cov_type="kernel", kernel="bartlett", bandwidth=bw, debiased=True)
    R = np.array([1.0, -1.0, 0.0, 0.0])
    wald = float((R @ fit.params) ** 2 / (R @ fit.cov.to_numpy() @ R))
    expected = chi2.sf(wald, 1)
    assert 0.001 < expected < 0.999
    np.testing.assert_allclose(out["wald_pval"], expected, rtol=1e-6)
    assert out.metadata["bandwidth"] == bw


@pytest.mark.parametrize("labels", [["pre", "crisis", "post"], [0, 1, 2], [-1.0, 0.0, 0.5, 2.0]])
def test_regime_equality_with_three_or_more_regimes_is_the_joint_wald_test(labels) -> None:
    """All slopes equal: R b' (R V R')^-1 R b on a chi-squared with (regimes - 1) df."""
    PanelOLS = pytest.importorskip("linearmodels.panel").PanelOLS
    from scipy.stats import chi2

    k = len(labels)
    rng = np.random.default_rng(11)
    n, T = 15, 40
    which = rng.integers(0, k, n * T)
    df = pd.DataFrame({
        "code": np.repeat(np.arange(n), T), "date": np.tile(np.arange(T), n),
        "shock": rng.standard_normal(n * T),
        "regime": np.array(labels, dtype=object)[which],
    })
    df["y"] = np.linspace(1.0, 1.08, k)[which] * df["shock"] + rng.standard_normal(n * T)
    out = lp_panel_regime_interaction(
        df, y="y", x="shock", regime_col="regime", horizons=[0, 2], n_lags=1)
    d = df.copy()
    ordered = sorted(labels)
    for j, lab in enumerate(ordered):
        d[f"r{j}"] = d["shock"] * (d["regime"] == lab).astype(float)
    g = d.groupby("code")
    d["y1"], d["x1"] = g["y"].shift(1), g["shock"].shift(1)
    rhs = [f"r{j}" for j in range(k)] + ["y1", "x1"]
    for h in (0, 2):
        sub = d.assign(lead=g["y"].shift(-h))[["code", "date", "lead", *rhs]].dropna()
        sub = sub.set_index(["code", "date"])
        fit = PanelOLS(sub["lead"], sub[rhs], entity_effects=True, time_effects=True).fit(
            cov_type="kernel", kernel="bartlett", bandwidth=int(0.75 * T ** (1 / 3)), debiased=True)
        R = np.zeros((k - 1, k + 2))
        R[np.arange(k - 1), np.arange(k - 1)] = 1.0
        R[np.arange(k - 1), np.arange(1, k)] = -1.0
        diff = R @ fit.params.to_numpy()
        wald = float(diff @ np.linalg.solve(R @ fit.cov.to_numpy() @ R.T, diff))
        rows = out[out["h"] == h]
        assert list(rows["regime"]) == ordered
        np.testing.assert_allclose(rows["beta"], fit.params.to_numpy()[:k], rtol=1e-6)
        np.testing.assert_allclose(rows["wald_pval"], chi2.sf(wald, k - 1), rtol=1e-6)


def test_regime_equality_is_rejected_when_responses_differ() -> None:
    pytest.importorskip("linearmodels")
    out = lp_panel_regime_interaction(
        _regime_panel(0.0, 3.0), y="y", x="shock", regime_col="regime", horizons=[0, 1], n_lags=1)
    assert np.all(np.isfinite(out["wald_pval"]))
    assert out.loc[out["h"] == 0, "wald_pval"].max() < 1e-6


def test_regime_estimation_failure_is_reported() -> None:
    pytest.importorskip("linearmodels")
    df = _regime_panel(1.0, 1.0)
    df["dup"] = 2.0 * df["shock"]  # collinear with the two interactions
    with pytest.warns(UserWarning, match="horizon 0 could not be estimated"):
        out = lp_panel_regime_interaction(
            df, y="y", x="shock", regime_col="regime", horizons=[0], n_lags=1, controls=["dup"])
    assert out["beta"].isna().all()


def test_absent_regime_does_not_stop_the_others() -> None:
    pytest.importorskip("linearmodels")
    df = _regime_panel(1.0, 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out = lp_panel_regime_interaction(
            df, y="y", x="shock", regime_col="regime", horizons=[0], n_lags=1, regimes=[0, 1, 7])
    by = out.set_index("regime")
    assert np.isnan(by.loc[7, "beta"]) and by.loc[1, "beta"] == pytest.approx(2.0, abs=0.1)
    assert np.isfinite(by.loc[0, "wald_pval"])


def test_estimates_survive_a_singular_equality_test(monkeypatch) -> None:
    pytest.importorskip("linearmodels")
    from linearmodels.panel.results import PanelEffectsResults

    def singular(self, *args, **kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(PanelEffectsResults, "wald_test", singular)
    with pytest.warns(UserWarning, match="regime-equality test at horizon 0 is NaN"):
        out = lp_panel_regime_interaction(
            _regime_panel(1.0, 2.0), y="y", x="shock", regime_col="regime", horizons=[0], n_lags=1)
    assert out["wald_pval"].isna().all()
    np.testing.assert_allclose(out["beta"], [1.0, 2.0], atol=0.1)
