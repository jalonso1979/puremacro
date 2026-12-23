"""Bias-corrected bootstrap (Kilian 1998) and sup-t bands of ``puremacro.var``.

References: Kendall's (1954, *Biometrika* 41) approximation of the AR(1) bias, a
literal transcription of the steps in Kilian (1998, *Review of Economics and
Statistics* 80(2), 218-230) written here for a scalar AR(1), and brute-force
Monte Carlo coverage.
"""
from __future__ import annotations

import numpy as np
import pytest

from puremacro.var.bootstrap import (
    _kilian_bias_correct,
    _subtract_bias,
    bootstrap_bands,
)
from puremacro.var.estimate import companion, estimate_var
from puremacro.var.identify import cholesky_svar, proxy_svar
from puremacro.var.irf import irf


def _chol(A_list, Sigma):
    return np.linalg.cholesky(Sigma)


def _persistent_var(T: int, seed: int, rho: float = 0.95):
    """Bivariate VAR(1) with largest root ``rho`` and its proxy ``z``."""
    rng = np.random.default_rng(seed)
    A = np.array([[rho, 0.0], [0.1, 0.5]])
    e = rng.standard_normal((T + 300, 2))
    u = e @ np.array([[1.0, 0.4], [0.0, 1.0]])
    Y = np.zeros((T + 300, 2))
    for t in range(1, T + 300):
        Y[t] = A @ Y[t - 1] + u[t]
    return Y[300:], e[300:, 0] + 0.4 * rng.standard_normal(T), A


# ---------------------------------------------------------------------------
# The correction itself
# ---------------------------------------------------------------------------


def test_estimated_bias_matches_kendalls_formula():
    """E[rho_hat] - rho = -(1 + 3 rho) / T + o(1/T) with an estimated mean."""
    rng = np.random.default_rng(0)
    y = np.zeros(401)
    for t in range(1, 401):
        y[t] = 0.7 * y[t - 1] + rng.standard_normal()
    Y = y[:, None]
    rho_hat = estimate_var(Y, 1).A_list[0][0, 0]
    corrected, _ = _kilian_bias_correct(Y, 1, n_pilot=6000, rng=np.random.default_rng(1))
    # Monte Carlo s.e. of the pilot mean: sqrt((1 - rho^2) / 400 / 6000) = 0.0005.
    assert corrected[0][0, 0] - rho_hat == pytest.approx((1 + 3 * rho_hat) / 400, abs=0.0015)


def _kilian_step_1b(A_hat, bias):
    """Step 1b of Kilian (1998), in his notation: Psi_{i+1} = delta_i Psi_i,
    delta_{i+1} = delta_i - 0.01, until the modulus of the largest root is < 1."""
    def m(A):
        return np.abs(np.linalg.eigvals(companion(A))).max()
    if m(A_hat) >= 1:
        return A_hat
    psi, delta = list(bias), 1.0
    out = [A - b for A, b in zip(A_hat, psi)]
    while m(out) >= 1:
        psi = [delta * b for b in psi]
        delta -= 0.01
        out = [A - b for A, b in zip(A_hat, psi)]
    return out


@pytest.mark.parametrize("root, bias, adjusted", [
    (0.90, -0.03, False),   # correction stays stationary
    (0.97, -0.06, True),    # 1.03 without the adjustment
    (0.999, -0.30, True),   # needs many steps
    (1.01, -0.03, False),   # estimate already outside: left alone
])
def test_stationarity_adjustment(root, bias, adjusted):
    A_hat = [np.array([[root - 0.1, 0.0], [0.05, 0.5]]), np.diag([0.1 * root, 0.0])]
    shift = [np.array([[bias, 0.0], [0.01, -0.02]]), np.zeros((2, 2))]
    c, dc = np.array([1.0, 2.0]), np.array([0.5, -0.5])
    got, c_got = _subtract_bias(A_hat, c, shift, dc)
    expected = _kilian_step_1b(A_hat, shift)
    np.testing.assert_allclose(np.stack(got), np.stack(expected), atol=1e-12)
    radius = np.abs(np.linalg.eigvals(companion(A_hat))).max()
    if radius < 1:
        assert np.abs(np.linalg.eigvals(companion(got))).max() < 1
        full = np.allclose(got[0], A_hat[0] - shift[0])
        assert full != adjusted
        # The intercept is scaled by the same factor as the slopes.
        factor = (A_hat[0] - got[0])[0, 0] / bias
        np.testing.assert_allclose(c_got, c - factor * dc)
    else:
        np.testing.assert_array_equal(c_got, c)


def _by_hand_ar1(y, H, n_boot, n_pilot, seed, correct_draws=True):
    """90% interval of Kilian (1998) for rho^h, h = 0..H, scalar AR(1)."""
    rng = np.random.default_rng(seed)
    T = len(y) - 1

    def ols(paths):                       # (draws, T + 1) -> intercepts, slopes
        x, w = paths[:, :-1], paths[:, 1:]
        xd = x - x.mean(axis=1, keepdims=True)
        b = (xd * w).sum(axis=1) / (xd**2).sum(axis=1)
        return w.mean(axis=1) - b * x.mean(axis=1), b

    def simulate(c, b, e, draws):
        out = np.empty((draws, T + 1))
        out[:, 0] = y[0]
        shocks = rng.choice(e, size=(draws, T))
        for t in range(T):
            out[:, t + 1] = c + b * out[:, t] + shocks[:, t]
        return out

    c0, b0 = (v[0] for v in ols(y[None, :]))
    e = y[1:] - c0 - b0 * y[:-1]
    c1, b1 = ols(simulate(c0, b0, e, n_pilot))
    psi_c, psi_b = c1.mean() - c0, b1.mean() - b0

    def adjust(b):
        psi, delta = psi_b, 1.0
        if abs(b) >= 1:
            return b
        while abs(b - psi) >= 1:
            psi, delta = psi * delta, delta - 0.01
        return b - psi

    b_tilde = adjust(b0)
    c_tilde = c0 - psi_c * (b0 - b_tilde) / psi_b
    b_star = ols(simulate(c_tilde, b_tilde, e, n_boot))[1]
    if correct_draws:
        b_star = np.array([adjust(b) for b in b_star])
    paths = b_star[:, None] ** np.arange(H + 1)
    return np.quantile(paths, [0.05, 0.95], axis=0)


def test_bootstrap_after_bootstrap_equals_the_published_steps():
    rng = np.random.default_rng(5)
    y = np.zeros(151)
    for t in range(1, 151):
        y[t] = 0.93 * y[t - 1] + rng.standard_normal()
    H = 12
    out = bootstrap_bands(y[:, None], 1, lambda A, S: np.eye(1), H, n_boot=4000, n_pilot=4000,
                          bias_correct=True, rng=np.random.default_rng(1))
    lo, hi = _by_hand_ar1(y, H, 20_000, 20_000, seed=2)
    np.testing.assert_allclose(out["lower"][:, 0, 0], lo, atol=0.02)
    np.testing.assert_allclose(out["upper"][:, 0, 0], hi, atol=0.02)
    # Leaving the bootstrap estimates uncorrected is a different, lower band.
    half_lo, half_hi = _by_hand_ar1(y, H, 20_000, 20_000, seed=2, correct_draws=False)
    assert np.all(half_lo[2:] < lo[2:] - 0.03) and np.all(half_hi[6:] < hi[6:] - 0.02)


# ---------------------------------------------------------------------------
# Options on the identified VARs
# ---------------------------------------------------------------------------


def test_cholesky_svar_and_bootstrap_bands_give_the_same_corrected_band():
    """Two implementations of the outer loop, different random streams."""
    Y, _, _ = _persistent_var(200, 1)
    a = cholesky_svar(Y, p=1, horizon=12, n_boot=2000, bias_correct=True, seed=3)
    b = bootstrap_bands(Y, 1, _chol, 12, n_boot=2000, n_pilot=500, bias_correct=True)
    width = b["upper"] - b["lower"] + 1e-12
    assert np.max(np.abs(a.irf_lower - b["lower"]) / width) < 0.10
    assert np.max(np.abs(a.irf_upper - b["upper"]) / width) < 0.10
    plain = cholesky_svar(Y, p=1, horizon=12, n_boot=200, seed=3)
    np.testing.assert_array_equal(plain.irf_point, a.irf_point)
    assert np.all(a.irf_upper[6:, 0, 0] > plain.irf_upper[6:, 0, 0])
    assert a.bias_correct and "Kilian" in a.summary()
    assert not plain.bias_correct and "bias correction   : none" in plain.summary()


def test_ordering_is_undone_with_the_correction():
    Y, _, _ = _persistent_var(150, 2)
    a = cholesky_svar(Y, p=1, horizon=4, n_boot=60, bias_correct=True, ordering=[1, 0], seed=1)
    b = cholesky_svar(Y[:, ::-1], p=1, horizon=4, n_boot=60, bias_correct=True, seed=1)
    np.testing.assert_allclose(a.irf_upper, b.irf_upper[:, ::-1, ::-1], rtol=1e-10)


def test_proxy_svar_correction_moves_the_band_up_and_keeps_the_impact():
    Y, z, _ = _persistent_var(200, 3)
    kw = dict(z=z, p=1, horizon=12, n_boot=800, seed=1)
    plain = proxy_svar(Y, **kw)
    fixed = proxy_svar(Y, bias_correct=True, **kw)
    np.testing.assert_array_equal(plain.irf_point, fixed.irf_point)
    assert np.all(fixed.irf_upper[6:, 0, 0] > plain.irf_upper[6:, 0, 0])
    width = plain.irf_upper[0, :, 0] - plain.irf_lower[0, :, 0]
    assert np.max(np.abs(fixed.irf_upper[0, :, 0] - plain.irf_upper[0, :, 0]) / width) < 0.15
    assert fixed.bias_correct and not plain.bias_correct
    with pytest.raises(ValueError, match="wild"):
        proxy_svar(Y, bias_correct=True, bootstrap="wild", **kw)
    with pytest.raises(ValueError, match="n_pilot"):
        proxy_svar(Y, bias_correct=True, n_pilot=0, **kw)


# ---------------------------------------------------------------------------
# sup-t
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bias_correct", [False, True])
def test_supt_band_is_centred_on_the_estimate(bias_correct):
    Y, _, _ = _persistent_var(150, 4)
    out = bootstrap_bands(Y, 1, _chol, 10, n_boot=300, band="sup-t", alpha=0.10,
                          bias_correct=bias_correct, rng=np.random.default_rng(3))
    fit = estimate_var(Y, 1)
    A = [fit.A_list[0]]
    if bias_correct:
        A = _kilian_bias_correct(Y, 1, n_pilot=100, rng=np.random.default_rng(3))[0]
    centre = irf(A, np.linalg.cholesky(fit.Sigma), 10)
    np.testing.assert_allclose(out["point"], centre, atol=1e-12)
    np.testing.assert_allclose(0.5 * (out["lower"] + out["upper"]), centre, atol=1e-12)
    # Critical value by definition: smallest c such that 90% of the paths stay
    # within c bootstrap standard deviations of the centre at every horizon.
    d = out["draws"][:, :, 1, 0]
    sd = d.std(axis=0, ddof=1)
    largest = np.sort(np.max(np.abs(d - centre[:, 1, 0]) / sd, axis=1))
    assert out["crit_value"][1, 0] == pytest.approx(largest[int(np.ceil(0.9 * 300)) - 1])
    np.testing.assert_allclose(out["upper"][:, 1, 0], centre[:, 1, 0] + out["crit_value"][1, 0] * sd)


@pytest.mark.slow
def test_monte_carlo_coverage_with_a_near_unit_root():
    """Root 0.97, 200 observations, nominal 90%: pointwise coverage at horizon
    16 and simultaneous coverage over horizons 0-16 of the response of y1."""
    reps, H = 200, 16
    pointwise = {False: 0, True: 0}
    whole_path = {False: 0, True: 0}
    P = np.linalg.cholesky(np.array([[1.0, 0.4], [0.4, 1.16]]))
    for r in range(reps):
        Y, _, A = _persistent_var(200, 700 + r, rho=0.97)
        truth = np.stack([np.linalg.matrix_power(A, h) @ P for h in range(H + 1)])[:, 0, 0]
        for bc in (False, True):
            rng = np.random.default_rng(r)
            band = bootstrap_bands(Y, 1, _chol, H, n_boot=250, bias_correct=bc, rng=rng)
            pointwise[bc] += band["lower"][H, 0, 0] <= truth[H] <= band["upper"][H, 0, 0]
            supt = bootstrap_bands(Y, 1, _chol, H, n_boot=250, bias_correct=bc, band="sup-t",
                                   rng=np.random.default_rng(r))
            inside = (supt["lower"][:, 0, 0] <= truth) & (truth <= supt["upper"][:, 0, 0])
            whole_path[bc] += inside.all()
    assert pointwise[True] / reps > 0.82
    assert pointwise[False] / reps < 0.75
    assert whole_path[True] / reps > 0.80
    assert whole_path[False] / reps > 0.60
