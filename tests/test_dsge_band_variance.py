"""Analytic checks of spectral integration and variance attribution."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from puremacro import dsge
from puremacro.dsge._moments import spectral_moments, ZeroVarianceWarning


def ar1_variance(rho, low, high):
    """Integral of 1 / |1 - rho exp(-iw)|², using the tangent half-angle."""
    def phase(period):
        return np.arctan2((1 + rho) * np.sin(np.pi / period),
                          (1 - rho) * np.cos(np.pi / period))

    return 2 * (phase(low) - phase(high)) / (np.pi * (1 - rho**2))


@pytest.mark.parametrize("periods", [(2, np.inf), (32, np.inf), (6, 32), (2, 6)])
@pytest.mark.parametrize("rho", [0.99999, -0.99999])
def test_persistent_spectral_moments(periods, rho):
    unit = np.ones((1, 1))
    var_x, var_y, lags = spectral_moments(
        rho * unit, unit, rho * unit, unit, unit, lags=1, bandpass=periods,
    )
    expected = ar1_variance(rho, *periods)
    assert var_x[0, 0] == pytest.approx(expected, rel=1e-9)
    assert var_y[0, 0] == pytest.approx(expected, rel=1e-9)
    # 2 rho cos(w) = 1 + rho² - |1 - rho exp(-iw)|².
    width = 2 / periods[0] - 2 / periods[1]
    lag1 = ((1 + rho**2) * expected - width) / (2 * rho)
    assert lags[0][0, 0] == pytest.approx(lag1, rel=1e-9)


@pytest.fixture
def output_model():
    return dsge.load_mod("""
        var output trend;
        varexo supply demand;
        model(linear);
            output = trend + demand;
            trend = 0.95 * trend(-1) + supply;
        end;
        shocks;
            var supply; stderr 0.5;
            var demand; stderr 1;
        end;
    """)


def test_output_decomposition_matches_closed_form_and_fevd(output_model):
    result = dsge.band_variance_decomposition(output_model)
    assert isinstance(result, dsge.BandVarianceResult)
    assert result.bands == {"short": (2, 6), "business": (6, 32), "long": (32, np.inf)}
    assert list(result.shares.columns) == ["supply", "demand"]
    assert list(result.total_variance.index) == ["output", "trend"]
    for label, (lo, hi) in result.bands.items():
        supply = 0.5**2 * ar1_variance(.95, lo, hi)
        demand = 2 / lo - 2 / hi  # White noise, fraction of the Nyquist interval
        np.testing.assert_allclose(result.contributions.loc["output", label], [supply, demand])
        np.testing.assert_allclose(result.contributions.loc["trend", label], [supply, 0])
        assert result.shares.loc[("output", label), "supply"] == pytest.approx(
            supply / (supply + demand)
        )
        assert result.band_share.loc["output", label] == pytest.approx(
            (supply + demand) / (1 + .25 / (1 - .95**2))
        )
        moments = output_model.theoretical_moments(bandpass_filter=(lo, hi))
        np.testing.assert_allclose(result.band_variance.xs(label, level="Band"),
                                   moments.moments["Variance"])
    np.testing.assert_allclose(result.band_share.groupby(level="Variable").sum(), 1)
    summed = result.contributions.groupby(level="Variable", sort=False).sum()
    np.testing.assert_allclose(summed.sum(axis=1), result.total_variance)
    fevd = dsge.compute_fevd(output_model, horizons=[None])
    np.testing.assert_allclose(summed.div(result.total_variance, axis=0), fevd.table, atol=1e-14)
    table = result.to_frame()
    assert table.index.names == ["Variable", "Band", "Shock"]
    assert table.loc[("trend", "long", "supply"), "Share"] == 1
    assert table.loc[("output", "short", "demand"), "BandShare"] == pytest.approx(
        result.band_share.loc["output", "short"]
    )


def test_omitted_bands_are_not_renormalized(output_model):
    complete = output_model.band_variance_decomposition()
    partial = output_model.band_variance_decomposition({"business": (6, 32)})
    pd.testing.assert_series_equal(partial.band_share, complete.band_share.xs(
        "business", level="Band", drop_level=False,
    ))
    pd.testing.assert_series_equal(partial.total_variance, complete.total_variance)
    split = output_model.band_variance_decomposition({"slow": (12.5, 32), "fast": (6, 12.5)})
    np.testing.assert_allclose(split.contributions.groupby(level="Variable").sum(),
                               partial.contributions)


def test_klein_control_includes_contemporaneous_and_delayed_loadings():
    # x_{t+1} = rho x_t + u_t, y_t = x_t + u_t. Filtering makes x_t and
    # u_t correlated. Omitting the cross term gives the wrong band variance.
    model = dsge.build(
        lambda xp, x, e, p: [xp.a - .5 * x.a - e.news, x.y - x.a - e.news],
        variables=["y", "a"], states=["a"], shocks=["news"],
        params={}, steady_state={"y": 0, "a": 0},
    )
    r = model.band_variance_decomposition()
    for name, (low, high) in r.bands.items():
        var = ar1_variance(.5, low, high)
        width = 2 / low - 2 / high
        lag_one = 1.25 * var - width
        expected = 1.25 * var + lag_one  # y_t = x_{t+1} + .5 x_t
        assert r.band_variance.loc["y", name] == pytest.approx(expected)
        assert r.band_variance.loc["a", name] == pytest.approx(var)


def rules(A, B):
    """Bare Dynare rules including zero-state (pure white noise) systems."""
    variables = tuple(f"v{i}" for i in range(B.shape[0]))
    shocks = tuple(f"u{i}" for i in range(B.shape[1]))
    states = variables[:A.shape[1]]
    return dsge.DynareDR(
        ghx=pd.DataFrame(A, index=variables, columns=states),
        ghu=pd.DataFrame(B, index=variables, columns=shocks),
        ys=pd.Series(0, index=variables), state_variables=states,
        variable_names=variables, shock_names=shocks,
    )


@pytest.mark.parametrize("rho", [.99999, -.99999])
def test_persistent_contributions_and_full_band(rho):
    m = rules(np.array([[rho]]), np.ones((1, 1)))
    r = dsge.band_variance_decomposition(m)
    full = dsge.band_variance_decomposition(m, {"all": (2, np.inf)})
    exact = 1 / (1 - rho**2)
    assert full.band_variance.iloc[0] == pytest.approx(exact, rel=1e-11)
    assert r.band_variance.sum() == pytest.approx(exact, rel=1e-9)
    for label, bounds in r.bands.items():
        assert r.band_variance.loc["v0", label] == pytest.approx(
            ar1_variance(rho, *bounds), rel=1e-9
        )


def test_complex_resonance_inside_business_band():
    # An isotropic rotation has two AR(1) spectra shifted by +/- theta.
    rho, theta = .99999, .71
    co, si = np.cos(theta), np.sin(theta)
    A = rho * np.array([[co, -si], [si, co]])
    r = dsge.band_variance_decomposition(rules(A, np.eye(2)))

    def primitive(w):
        return np.arctan2((1 + rho) * np.sin(w / 2), (1 - rho) * np.cos(w / 2))

    a, b = np.pi / 16, np.pi / 3
    expected = sum(primitive(b + shift) - primitive(a + shift)
                   for shift in [theta, -theta]) / (np.pi * (1 - rho**2))
    np.testing.assert_allclose(r.band_variance.xs("business", level="Band"), expected, rtol=1e-9)
    np.testing.assert_allclose(r.total_variance, 1 / (1 - rho**2), rtol=1e-9)


def test_static_rules_and_relative_units():
    m = rules(np.empty((2, 0)), np.array([[1e-12, 2e-12], [2e12, 1e12]]))
    r = dsge.band_variance_decomposition(m, {"cycle": (6, 32)}, sigma={"u0": 2})
    np.testing.assert_allclose(r.total_variance, [8e-24, 17e24], atol=0)
    np.testing.assert_allclose(r.shares, [[.5, .5], [16/17, 1/17]])
    np.testing.assert_allclose(r.band_share, 2 / 6 - 2 / 32)


def test_zero_variance_is_undefined(output_model):
    with pytest.warns(ZeroVarianceWarning):
        r = output_model.band_variance_decomposition(sigma={"supply": 0})
    assert r.shares.loc["trend"].isna().all().all()
    assert r.band_share.loc["trend"].isna().all()
    assert (r.shares.loc["output", "demand"] == 1).all()
    assert (r.contributions.loc["trend"] == 0).all().all()


@pytest.mark.parametrize("scale", [1, 1e-15])
def test_correlation_is_checked_even_in_small_units(output_model, scale):
    from dataclasses import replace
    m = replace(output_model, _shock_cov=scale * np.array([[1, .4], [.4, 1]]))
    with pytest.raises(ValueError, match="uncorrelated"):
        m.band_variance_decomposition()
    r = m.band_variance_decomposition(sigma=scale**.5)
    np.testing.assert_allclose(r.total_variance["trend"], scale / (1 - .95**2), atol=0)


@pytest.mark.parametrize("root", [1., -.99999999, 1.01])
def test_nonstationary_rejected_even_for_partial_band(root):
    m = rules(np.array([[root]]), np.ones((1, 1)))
    with pytest.raises(ValueError, match="stationary"):
        dsge.band_variance_decomposition(m, {"cycle": (6, 32)})


@pytest.mark.parametrize("bands", [
    {}, {"": (2, 3)}, {"a": (1, 3)}, {"a": (6, 6)}, {"a": (6, np.nan)},
    {"a": (8, 6)}, {"a": (2, 7), "b": (6, 32)}, {"a": (2,)}, {"a": ("2", "6")},
])
def test_invalid_bands(output_model, bands):
    with pytest.raises(ValueError, match="band"):
        output_model.band_variance_decomposition(bands)


@pytest.mark.parametrize("sigma", [np.inf, -.1, {"typo": 1}, {"supply": np.nan}, True])
def test_invalid_shock_std(output_model, sigma):
    with pytest.raises(ValueError, match="sigma"):
        output_model.band_variance_decomposition(sigma=sigma)


def test_large_model_lyapunov_check_preserves_structural_zeros():
    from puremacro.dsge.smets_wouters import solve_sw07
    r = dsge.band_variance_decomposition(solve_sw07())
    assert np.isfinite(r.total_variance).all()
    np.testing.assert_allclose(r.band_share.groupby(level="Variable").sum(), 1, rtol=1e-8)
    assert (r.contributions >= 0).all().all()


def test_excluded_unit_root_near_band_endpoint():
    # The stationary band of a random walk has gain 1 / (4 sin²(w/2)).
    # Its full variance is undefined, so only the filtered kernel applies.
    one = np.ones((1, 1))
    max_period = 1e6
    _, var, _ = spectral_moments(one, one, one, one, one, bandpass=(2, max_period))
    expected = 1 / (2 * np.pi * np.tan(np.pi / max_period))
    assert var[0, 0] == pytest.approx(expected, rel=1e-9)
    with pytest.raises(ValueError, match="unit root"):
        spectral_moments(one, one, one, one, one, bandpass=(32, np.inf))


def test_spectral_integration_budget():
    one = np.ones((1, 1))
    with pytest.raises(ValueError, match="n_quad"):
        spectral_moments(.8 * one, one, one, one, one, n_quad=10**9)
    with pytest.raises(ValueError, match="65536-node limit"):
        spectral_moments(one, one, one, one, one, bandpass=(2, 1e15), n_quad=4096)
