"""Bootstrap bands of ``var.svar.svar_proxy``.

Reference values never come from the bootstrap under test. The sampling
standard deviation of the impact estimate is measured by brute force: many
samples from a known VAR(1), each estimated with a few lines of NumPy written
here. A valid bootstrap band must be about as wide as that sampling
distribution. The Rademacher wild bootstrap is not, because multiplying the
residuals and the proxy by the same weight ``w_t`` with ``w_t**2 == 1`` leaves
``sum(u_t z_t)`` and ``sum(u_t u_t')`` unchanged (Jentsch and Lunsford 2019,
American Economic Review 109(7), 2655-2678).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.var.identify.proxy import proxy_svar
from puremacro.var.svar import svar_proxy

A1 = np.array([[0.5, 0.1], [0.0, 0.4]])
B0 = np.array([[1.0, 0.3], [0.7, 1.0]])
SIGNAL_NOISE = 0.4  # z_t = eps_{1t} + 0.4 v_t: a strong instrument
Z90 = 1.6448536269514722  # standard normal 95th percentile


def _simulate(T: int, seed: int, noise: float = SIGNAL_NOISE):
    rng = np.random.default_rng(seed)
    burn = 100
    eps = rng.standard_normal((T + burn, 2))
    v = rng.standard_normal(T + burn)
    Y = np.zeros((T + burn, 2))
    for t in range(1, T + burn):
        Y[t] = A1 @ Y[t - 1] + B0 @ eps[t]
    z = eps[:, 0] + noise * v
    return Y[burn:], z[burn:]


def _impact_by_hand(Y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """One-s.d. impact column of the proxy SVAR (Mertens and Ravn 2013), VAR(1).

    ``b = Cov(u, z) / sqrt(Cov(u, z)' Sigma^-1 Cov(u, z))``, signed so that the
    first variable rises.
    """
    X = np.column_stack([np.ones(len(Y) - 1), Y[:-1]])
    u = Y[1:] - X @ np.linalg.solve(X.T @ X, X.T @ Y[1:])
    Sigma = u.T @ u / len(u)
    cov = u.T @ (z[1:] - z[1:].mean()) / len(u)
    b = cov / np.sqrt(cov @ np.linalg.solve(Sigma, cov))
    return b * np.sign(b[0])


def _monte_carlo_sd(T: int, noise: float, reps: int = 400) -> np.ndarray:
    est = np.array([_impact_by_hand(*_simulate(T, 10_000 + r, noise)) for r in range(reps)])
    return est.std(axis=0, ddof=1)


@pytest.mark.parametrize("noise", [SIGNAL_NOISE, 2.0])
def test_default_impact_band_is_as_wide_as_the_sampling_distribution(noise):
    """Strong proxy and one with first-stage F near 65: width tracks precision."""
    T = 200
    sd = _monte_carlo_sd(T, noise)
    implied = []
    for seed in range(12):
        Y, z = _simulate(T, seed, noise)
        res = svar_proxy(Y, z, p=1, horizon=2, n_boot=200, alpha=0.10, seed=seed)
        width = (res.ci_upper - res.ci_lower)[0, :, 0]
        implied.append(width / (2.0 * Z90))
    ratio = np.mean(implied, axis=0) / sd
    # The wild bootstrap gives about 0.1 here; an exact band gives 1.
    assert np.all((ratio > 0.75) & (ratio < 1.30)), ratio


def test_default_bootstrap_agrees_with_proxy_svar():
    """Same scheme, same data: the two proxy routes must give the same band.

    Both use a one-s.d. shock, positive here; ``proxy_svar`` reports it in
    column 0. It divides the residual covariance by ``T - p - 1 - n p`` and
    ``svar_proxy`` by ``T - p``, so its responses are larger by the square root
    of that ratio. The rest is Monte Carlo noise between two random streams.
    """
    T = 300
    Y, z = _simulate(T, 3)
    dof = np.sqrt((T - 1) / (T - 1 - 1 - 2))
    ours = svar_proxy(Y, z, p=1, horizon=4, n_boot=1500, alpha=0.10, seed=1)
    ref = proxy_svar(Y, z, p=1, horizon=4, n_boot=1500, ci=0.90, seed=2)
    np.testing.assert_allclose(dof * ours.irf[:, :, 0], ref.irf_point[:, :, 0], rtol=1e-9)
    width = (ref.irf_upper - ref.irf_lower)[:, :, 0]
    assert np.max(np.abs(dof * ours.ci_lower[:, :, 0] - ref.irf_lower[:, :, 0]) / width) < 0.10
    assert np.max(np.abs(dof * ours.ci_upper[:, :, 0] - ref.irf_upper[:, :, 0]) / width) < 0.10


def test_wild_scheme_is_still_available_and_warns():
    Y, z = _simulate(200, 0)
    with pytest.warns(UserWarning, match="inconsistent"):
        wild = svar_proxy(Y, z, p=1, horizon=2, bootstrap="wild")
    default = svar_proxy(Y, z, p=1, horizon=2)
    np.testing.assert_array_equal(wild.irf, default.irf)
    assert wild.metadata["bootstrap"] == "wild"
    assert default.metadata["bootstrap"] == "mbb"
    # The degenerate band is a fraction of the valid one at impact.
    ratio = (wild.ci_upper - wild.ci_lower)[0, 1, 0] / (default.ci_upper - default.ci_lower)[0, 1, 0]
    assert ratio < 0.4


def test_iid_scheme_equals_blocks_of_length_one():
    Y, z = _simulate(150, 5)
    a = svar_proxy(Y, z, p=1, horizon=3, n_boot=50, bootstrap="iid")
    b = svar_proxy(Y, z, p=1, horizon=3, n_boot=50, bootstrap="mbb", block_size=1)
    np.testing.assert_array_equal(a.ci_lower, b.ci_lower)
    np.testing.assert_array_equal(a.ci_upper, b.ci_upper)


def test_scale_and_missing_proxy_dates_carry_through_to_the_band():
    Y, z = _simulate(200, 6)
    z[:60] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one = svar_proxy(Y, z, p=1, horizon=3, n_boot=60)
        two = svar_proxy(Y, z, p=1, horizon=3, n_boot=60, scale=-2.0)
    assert np.isfinite(one.ci_lower).all() and np.isfinite(one.ci_upper).all()
    # Scaling a shock by -2 maps the band [lo, hi] to [-2 hi, -2 lo].
    np.testing.assert_allclose(two.ci_lower[:, :, 0], -2.0 * one.ci_upper[:, :, 0], rtol=1e-10)
    np.testing.assert_allclose(two.ci_upper[:, :, 0], -2.0 * one.ci_lower[:, :, 0], rtol=1e-10)


@pytest.mark.parametrize("noise, bounded", [(SIGNAL_NOISE, True), (40.0, False)])
@pytest.mark.parametrize("scale", [-1.0, -2.0])
def test_anderson_rubin_bounds_keep_their_order_for_a_negative_shock(scale, noise, bounded):
    """Scaling a shock by s < 0 maps the interval [lo, hi] to [s hi, s lo]."""
    Y, z = _simulate(200, 9, noise)
    one = svar_proxy(Y, z, p=1, n_boot=0).diagnostics
    neg = svar_proxy(Y, z, p=1, n_boot=0, scale=scale).diagnostics
    assert one["ar_bounded"] is bounded
    assert np.all(neg["ar_ci_lower"] <= neg["ar_ci_upper"])
    np.testing.assert_allclose(neg["ar_ci_lower"], scale * one["ar_ci_upper"], rtol=1e-12)
    np.testing.assert_allclose(neg["ar_ci_upper"], scale * one["ar_ci_lower"], rtol=1e-12)
    if bounded:  # the set contains the point estimate
        b = scale * _impact_by_hand(Y, z)
        assert np.all((neg["ar_ci_lower"] <= b + 1e-9) & (b - 1e-9 <= neg["ar_ci_upper"]))


@pytest.mark.parametrize("scale", [1.0, -2.0, 10.0])
def test_variance_shares_do_not_depend_on_the_size_of_the_shock(scale):
    """At impact the share of the identified shock in the forecast-error
    variance of variable i is b_i^2 / Sigma_ii, with b the one-s.d. column."""
    Y, z = _simulate(200, 8)
    res = svar_proxy(Y, z, p=1, horizon=3, n_boot=0, scale=scale)
    b = _impact_by_hand(Y, z)
    X = np.column_stack([np.ones(len(Y) - 1), Y[:-1]])
    u = Y[1:] - X @ np.linalg.lstsq(X, Y[1:], rcond=None)[0]
    np.testing.assert_allclose(res.fevd[0, :, 0], b**2 / np.mean(u**2, axis=0), rtol=1e-9)
    np.testing.assert_allclose(res.irf[0, :, 0], scale * b, rtol=1e-9)
    with pytest.raises(ValueError, match="scale"):
        svar_proxy(Y, z, p=1, n_boot=0, scale=0.0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"bootstrap": "nonsense"}, "bootstrap"),
        ({"block_size": 0}, "block_size"),
        ({"block_size": 10_000}, "block_size"),
        ({"bootstrap": "iid", "block_size": 3}, "block_size"),
    ],
)
def test_bootstrap_arguments_are_validated(kwargs, match):
    Y, z = _simulate(120, 7)
    with pytest.raises(ValueError, match=match):
        svar_proxy(Y, z, p=1, horizon=1, n_boot=5, **kwargs)


@pytest.mark.slow
def test_monte_carlo_coverage_of_the_default_band():
    """Nominal 90% band, 400 samples, horizons 0-4, both responses."""
    T, reps, H = 200, 400, 4
    truth = np.stack([np.linalg.matrix_power(A1, h) @ B0[:, 0] for h in range(H + 1)])
    hits = np.zeros((H + 1, 2))
    for r in range(reps):
        Y, z = _simulate(T, 50_000 + r)
        res = svar_proxy(Y, z, p=1, horizon=H, n_boot=200, alpha=0.10, seed=r)
        hits += (res.ci_lower[:, :, 0] <= truth) & (truth <= res.ci_upper[:, :, 0])
    coverage = hits / reps
    # Binomial s.e. at 0.90 with 400 samples is 0.015. The limits leave room for
    # the known shortfall of percentile intervals built from about ten blocks
    # per sample. The wild bootstrap covers the impact response 0.14 of the time.
    assert coverage[0].min() > 0.80, coverage
    assert coverage.min() > 0.72 and coverage.max() < 0.97, coverage
