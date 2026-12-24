"""Unit-root statistics and p-values against published formulas and tables."""
import math
import warnings

import numpy as np
import pytest

from puremacro._unit_root_core import mackinnon_pvalue
from puremacro.tests.unit_root import (
    adf_test,
    dfgls_test,
    kpss_test,
    ng_perron_test,
    pp_test,
    zivot_andrews_test,
)
from puremacro.var.vecm import engle_granger


def _ma_random_walk(seed: int, T: int = 300, theta: float = -0.5) -> np.ndarray:
    """Random walk with MA(1) increments, the case Phillips-Perron corrects for."""
    e = np.random.default_rng(seed).standard_normal(T + 1)
    return np.cumsum(e[1:] + theta * e[:-1])


@pytest.mark.parametrize("scale", [1e-2, 1e2])
@pytest.mark.parametrize("test", [pp_test, adf_test, kpss_test, dfgls_test, ng_perron_test])
def test_statistics_do_not_depend_on_units(test, scale):
    y = 5.0 + _ma_random_walk(11)
    assert test(scale * y)["stat"] == pytest.approx(test(y)["stat"], rel=1e-7)


def test_statistics_do_not_depend_on_units_for_tiny_series():
    """A growth rate stored as a fraction of a basis point must not hit a floor."""
    y = _ma_random_walk(13)
    for test in (kpss_test, ng_perron_test):
        assert test(1e-8 * y)["stat"] == pytest.approx(test(y)["stat"], rel=1e-6)


# --------------------------------------------------------------------------- #
# P-values                                                                     #
# --------------------------------------------------------------------------- #

# Asymptotic critical values, MacKinnon (2010), "Critical Values for
# Cointegration Tests", Queen's Economics Department WP 1227, Table 2 (beta_inf).
_MACKINNON_2010 = {
    ("n", 1): {0.01: -2.56574, 0.05: -1.94100, 0.10: -1.61682},
    ("c", 1): {0.01: -3.43035, 0.05: -2.86154, 0.10: -2.56677},
    ("ct", 1): {0.01: -3.95877, 0.05: -3.41049, 0.10: -3.12705},
    ("c", 2): {0.01: -3.89644, 0.05: -3.33613, 0.10: -3.04445},
}


@pytest.mark.parametrize("case", list(_MACKINNON_2010))
def test_pvalue_surface_agrees_with_published_critical_values(case):
    for level, cv in _MACKINNON_2010[case].items():
        assert mackinnon_pvalue(cv, *case) == pytest.approx(level, abs=0.002)


@pytest.mark.parametrize("case", list(_MACKINNON_2010))
def test_pvalue_surface_matches_statsmodels(case):
    adfvalues = pytest.importorskip("statsmodels.tsa.adfvalues")
    regression, n = case
    for tau in np.linspace(-25.0, 4.0, 117):
        ref = adfvalues.mackinnonp(tau, regression=regression, N=n)
        assert mackinnon_pvalue(tau, regression, n) == pytest.approx(ref, abs=1e-12)


def test_pvalue_surface_is_monotone_and_spans_the_unit_interval():
    grid = np.linspace(-15.0, 2.5, 400)
    for case in _MACKINNON_2010:
        p = np.array([mackinnon_pvalue(t, *case) for t in grid])
        assert np.all(np.diff(p) > -2e-3)  # the two branches meet within 0.002
        assert p[0] < 1e-6 and p[-1] > 0.95
    with pytest.raises(ValueError, match="surface"):
        mackinnon_pvalue(-3.0, "ctt")


@pytest.mark.parametrize("regression", ["n", "c", "ct"])
def test_adf_pvalue_matches_statsmodels(regression):
    adfuller = pytest.importorskip("statsmodels.tsa.stattools").adfuller
    for seed in range(5):
        y = np.cumsum(np.random.default_rng(seed).standard_normal(200))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = adfuller(y, maxlag=2, autolag=None, regression=regression)
        out = adf_test(y, lags=2, regression=regression)
        assert out["stat"] == pytest.approx(ref[0], rel=1e-7)
        assert out["p_value"] == pytest.approx(ref[1], abs=1e-7)


def test_adf_pvalue_is_not_capped_or_floored():
    rng = np.random.default_rng(3)
    walks = [adf_test(np.cumsum(rng.standard_normal(100)), lags=0)["p_value"] for _ in range(200)]
    # Under the null a p-value is uniform: P(max of 200 <= 0.9) = 0.9**200 < 1e-9.
    assert max(walks) > 0.9
    assert abs(np.mean(walks) - 0.5) < 3.5 * (1 / math.sqrt(12 * 200))
    noise = adf_test(rng.standard_normal(300), lags=0)["p_value"]
    assert noise < 1e-6


def test_dfgls_pvalue_agrees_with_published_table():
    """Elliott, Rothenberg and Stock (1996), Table 1, detrended case, T = inf:
    -3.48, -2.89 and -2.57 at 1%, 5% and 10%."""
    from puremacro._unit_root_core import _DFGLS_CT_PVALUE_SURFACE, _surface_pvalue

    for level, cv, tol in ((0.01, -3.48, 0.003), (0.05, -2.89, 0.006), (0.10, -2.57, 0.004)):
        assert _surface_pvalue(cv, _DFGLS_CT_PVALUE_SURFACE) == pytest.approx(level, abs=tol)


@pytest.mark.parametrize("regression", ["c", "ct"])
def test_dfgls_pvalue_matches_arch(regression):
    unitroot = pytest.importorskip("arch.unitroot")
    for seed in range(5):
        y = np.cumsum(np.random.default_rng(100 + seed).standard_normal(400))
        ref = unitroot.DFGLS(y, lags=2, trend=regression)
        out = dfgls_test(y, lags=2, regression=regression)
        assert out["stat"] == pytest.approx(ref.stat, rel=1e-6)
        # In the constant case arch re-simulated the no-constant Dickey-Fuller law
        # that MacKinnon (1994) tabulates; the two surfaces agree within 0.012.
        # With a trend the surface is that of arch 8; arch 9 simulated it again, within 0.0025.
        assert out["p_value"] == pytest.approx(ref.pvalue, abs=0.012 if regression == "c" else 0.003)


def test_ng_perron_mzt_pvalue_uses_the_dfgls_limit():
    """MZt and the DF-GLS t share one limiting law (Ng and Perron 2001), so the
    published MZt critical values map back to their levels."""
    from puremacro._unit_root_core import (
        _DF_PVALUE_SURFACE, _DFGLS_CT_PVALUE_SURFACE, _surface_pvalue,
    )

    # Ng and Perron (2001), Econometrica 69(6), Table 1, MZt.
    table = {"c": (-2.58, -1.98, -1.62), "ct": (-3.42, -2.91, -2.62)}
    surfaces = {"c": _DF_PVALUE_SURFACE[("n", 1)], "ct": _DFGLS_CT_PVALUE_SURFACE}
    for regression, cvs in table.items():
        for level, cv in zip((0.01, 0.05, 0.10), cvs):
            assert _surface_pvalue(cv, surfaces[regression]) == pytest.approx(level, abs=0.014)
    y = np.cumsum(np.random.default_rng(5).standard_normal(300))
    for regression in ("c", "ct"):
        out = ng_perron_test(y, regression=regression)
        assert out["p_value"] == pytest.approx(
            _surface_pvalue(out["stat"], surfaces[regression]), abs=1e-12
        )


@pytest.mark.parametrize("regression", ["c", "ct"])
def test_kpss_pvalue_is_censored_at_the_table_edges(regression):
    kpss = pytest.importorskip("statsmodels.tsa.stattools").kpss
    rng = np.random.default_rng(19)
    seen = set()
    for i in range(12):
        noise = rng.standard_normal(200)
        y = noise + (0.02 * i) * np.cumsum(rng.standard_normal(200))
        out = kpss_test(y, regression=regression, lags=4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # statsmodels warns when it censors
            ref = kpss(y, regression=regression, nlags=4)
        assert out["stat"] == pytest.approx(ref[0], rel=1e-7)
        assert out["p_value"] == pytest.approx(ref[1], abs=1e-7)
        seen.add(out["p_value_note"])
        if out["stat"] < {"c": 0.347, "ct": 0.119}[regression]:
            assert out["p_value"] == 0.10 and out["p_value_note"] == "p > 0.10"
        if out["stat"] > {"c": 0.739, "ct": 0.216}[regression]:
            assert out["p_value"] == 0.01 and out["p_value_note"] == "p < 0.01"
    assert {"p > 0.10", "p < 0.01"} <= seen


def test_zivot_andrews_pvalue_is_censored_with_a_note():
    y = np.cumsum(np.random.default_rng(0).standard_normal(120))
    out = zivot_andrews_test(y, regression="ct", max_lag=1)
    assert out["stat"] > -4.58  # Zivot and Andrews (1992), Table 2A, 10%
    assert out["p_value"] == 0.10 and out["p_value_note"] == "p > 0.10"


def test_engle_granger_pvalue_uses_the_cointegration_surface():
    adfvalues = pytest.importorskip("statsmodels.tsa.adfvalues")
    for seed in range(5):
        rng = np.random.default_rng(seed)
        y, x = np.cumsum(rng.standard_normal((2, 200)), axis=1)
        out = engle_granger(y, x)
        ref = adfvalues.mackinnonp(out["adf_t"], regression="c", N=2)
        assert out["adf_p"] == pytest.approx(ref, abs=1e-12)


# --------------------------------------------------------------------------- #
# Missing values and degenerate series                                         #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "test", [adf_test, kpss_test, pp_test, dfgls_test, ng_perron_test, zivot_andrews_test]
)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_missing_values_are_refused(test, bad):
    y = np.cumsum(np.random.default_rng(1).standard_normal(120))
    y[40] = bad
    with pytest.raises(ValueError, match="1 missing or infinite"):
        test(y)


def test_engle_granger_refuses_missing_values():
    y, x = np.cumsum(np.random.default_rng(1).standard_normal((2, 120)), axis=1)
    x[3] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        engle_granger(y, x)


def test_undefined_statistic_is_not_a_decision():
    out = kpss_test(np.ones(60))
    assert math.isnan(out["stat"]) and out["decision"] == "undefined"
    out = adf_test(np.arange(60.0), regression="ct", lags=1)
    assert math.isnan(out["stat"]) and out["decision"] == "undefined"


_ALL = [adf_test, kpss_test, pp_test, dfgls_test, ng_perron_test, zivot_andrews_test]


@pytest.mark.parametrize("test", _ALL)
@pytest.mark.parametrize("regression", ["c", "ct"])
@pytest.mark.parametrize("level", [0.0, 1.0, 1e9 / 3])
def test_constant_series_is_undefined(test, regression, level):
    """Without variation there is no statistic, only rounding error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = test(np.full(60, level), regression=regression)
    assert math.isnan(out["stat"]) and math.isnan(out["p_value"])
    assert out["decision"] == "undefined"


@pytest.mark.parametrize("test", _ALL)
def test_exact_linear_trend_is_undefined_with_a_trend(test):
    out = test(5.0 + 0.3 * np.arange(60.0), regression="ct")
    assert math.isnan(out["stat"]) and out["decision"] == "undefined"


@pytest.mark.parametrize("test", _ALL)
@pytest.mark.parametrize("scale", [1e-14, 1e12])
def test_statistic_does_not_depend_on_the_units(test, scale):
    y = np.cumsum(np.random.default_rng(2).standard_normal(150))
    assert test(scale * y)["stat"] == pytest.approx(test(y)["stat"], rel=1e-7)


def test_pp_rejects_unknown_deterministic_terms():
    with pytest.raises(ValueError, match="regression"):
        pp_test(np.arange(50.0), regression="trend")


def test_preflight_reads_the_censored_kpss_pvalue_as_a_rejection_at_one_percent():
    """KPSS (1992) Table 1 starts at 1%, so a statistic beyond it rejects at 1%."""
    import pandas as pd

    from puremacro.data import preflight_panel

    rng = np.random.default_rng(4)
    dates = pd.date_range("1960-01-01", periods=240, freq="QS")
    rows = [
        {"unit": u, "date": d, "y": v}
        for u in "AB"
        for d, v in zip(dates, np.cumsum(rng.standard_normal(240)))
    ]
    report = preflight_panel(pd.DataFrame(rows), alpha=0.01)
    assert "unit_root" in {f.check for f in report.findings}


@pytest.mark.parametrize("alpha", [0.10, 0.15, 0.25])
def test_preflight_does_not_read_the_upper_table_edge_as_a_rejection(alpha):
    """KPSS (1992) Table 1 ends at 10% (0.347): below it, KPSS rejects at no level."""
    import pandas as pd

    from puremacro.data import preflight_panel

    kpss = pytest.importorskip("statsmodels.tsa.stattools").kpss
    dates = pd.date_range("2000-01-01", periods=40, freq="QS")
    found = []
    for seed in range(40):
        e = np.random.default_rng(seed).standard_normal((3, 40))
        y = np.zeros((3, 40))
        for t in range(1, 40):
            y[:, t] = 0.75 * y[:, t - 1] + e[:, t]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # statsmodels warns when it censors
            stats = [kpss(v, regression="c", nlags=4)[0] for v in y]
        df = pd.DataFrame(
            {"unit": np.repeat(list("ABC"), 40), "date": list(dates) * 3, "y": y.ravel()})
        report = preflight_panel(df, alpha=alpha, run_seasonality=False)
        if any(f.check == "unit_root" for f in report.findings):
            found.append(seed)
            assert sum(s > 0.347 for s in stats) >= 2, (seed, stats)
    assert len(found) < 20 and (found or alpha > 0.15)


@pytest.mark.parametrize("regression, T, simulated", [
    ("c", 30, (-3.081, -2.438, -2.130)), ("c", 100, (-2.759, -2.133, -1.821)),
    ("ct", 30, (-4.092, -3.401, -3.071)), ("ct", 100, (-3.618, -3.028, -2.732))])
def test_dfgls_critical_values_match_simulated_quantiles(regression, T, simulated):
    """Quantiles of the statistic without lags in 400,000 random walks of each length."""
    y = np.cumsum(np.random.default_rng(0).standard_normal(T))
    cv = dfgls_test(y, lags=0, regression=regression)["crit_values"]
    for ours, value in zip((cv["1%"], cv["5%"], cv["10%"]), simulated):
        assert ours == pytest.approx(value, abs=0.07)


# --------------------------------------------------------------------------- #
# Short samples                                                                #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("regression", ["c", "ct"])
@pytest.mark.parametrize("test", [adf_test, dfgls_test, ng_perron_test])
def test_automatic_lag_leaves_residual_degrees_of_freedom(test, regression):
    """With 10 to 22 observations the criterion chose lags that fitted the sample exactly."""
    terms = {"c": 1, "ct": 2}[regression] if test is adf_test else 0
    for periods in (10, 12, 15, 18, 19, 20, 21, 22):
        for seed in range(40):
            out = test(np.cumsum(np.random.default_rng(seed).standard_normal(periods)), regression=regression)
            k = out["lag_used"]
            assert k == 0 or (periods - 1 - k) - (terms + 1 + k) >= 3
            assert test is ng_perron_test or abs(out["stat"]) < 60  # up to 1e10 before


@pytest.mark.parametrize("test", [adf_test, dfgls_test])
def test_automatic_lag_in_a_short_sample_is_the_best_sic_among_those_allowed(test):
    api = pytest.importorskip("statsmodels.api")
    for seed in range(10):
        y = np.cumsum(np.random.default_rng(seed).standard_normal(20))
        level, change = y, np.diff(y)
        if test is dfgls_test:
            abar = 1.0 - 7.0 / 20
            quasi = np.r_[1.0, np.full(19, 1.0 - abar)]
            level = y - quasi @ np.r_[y[0], y[1:] - abar * y[:-1]] / (quasi @ quasi)
            change = np.diff(level)
        fits = []
        for k in range(8):
            X = np.column_stack([level[k:19]] + [change[k - j:19 - j] for j in range(1, k + 1)])
            if test is adf_test:
                X = np.column_stack([X, np.ones(19 - k)])
            if k == 0 or len(X) - X.shape[1] >= 3:
                fits.append(api.OLS(change[k:], X).fit())
        # The criterion of the tests: log(RSS/n) + log(n) * regressors / n.
        best = int(np.argmin([np.log(f.ssr / f.nobs) + np.log(f.nobs) * len(f.params) / f.nobs for f in fits]))
        out = test(y, regression="c")
        assert out["lag_used"] == best
        assert out["stat"] == pytest.approx(fits[best].tvalues[0], rel=1e-8)


@pytest.mark.parametrize("test, lags, fits", [(adf_test, 9, 8), (dfgls_test, 10, 9), (ng_perron_test, 10, 9)])
def test_too_many_lags_for_the_sample_raise(test, lags, fits):
    y = np.cumsum(np.random.default_rng(0).standard_normal(21))
    with pytest.raises(ValueError, match=rf"{test.__name__}: {lags} lags leave no residual degrees of freedom "
                                         rf"with 21 observations; use at most {fits}"):
        test(y, lags=lags)
    assert np.isfinite(test(y, lags=fits)["stat"])


def test_zivot_andrews_with_too_many_lags_raises():
    y = np.cumsum(np.random.default_rng(0).standard_normal(12))
    with pytest.raises(ValueError, match="zivot_andrews_test: 4 lags leave no residual degrees of freedom"):
        zivot_andrews_test(y)
    assert np.isfinite(zivot_andrews_test(y, max_lag=1)["stat"])


@pytest.mark.parametrize("n", [8, 9, 10, 11, 12, 20])
def test_engle_granger_needs_residual_degrees_of_freedom(n):
    """Its regression has four lags, a constant and the level: 12 observations leave one."""
    y, x = np.random.default_rng(3).normal(size=(2, n)).cumsum(axis=1)
    result = engle_granger(y, x)
    assert np.isfinite(result["adf_t"]) == np.isfinite(result["adf_p"]) == (n >= 12)
