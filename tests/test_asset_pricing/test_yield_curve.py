"""Tests for puremacro.asset_pricing.yield_curve (Dynamic Nelson-Siegel / Svensson)."""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, getcontext
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import stats
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import brentq

from puremacro.asset_pricing.yield_curve import (
    DNSForecastResult,
    DNSResult,
    fit_dns,
    forecast_dns,
    nelson_siegel_loadings,
    svensson_loadings,
)
from puremacro.var.estimate import estimate_var


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _simulate_dns(
    *,
    T: int = 160,
    maturities: np.ndarray | None = None,
    lam: float = 0.0609,
    sigma_eps: float = 0.04,
    seed: int = 42,
    use_dates: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a stationary 3-factor DNS panel with known ground truth."""
    if maturities is None:
        maturities = np.array([3.0, 6.0, 12.0, 24.0, 36.0, 60.0, 84.0, 120.0])
    rng = np.random.default_rng(seed)
    Z = nelson_siegel_loadings(maturities, lam)
    K = 3
    m = len(maturities)
    A = np.array(
        [
            [0.94, 0.02, -0.01],
            [-0.01, 0.89, 0.03],
            [0.01, -0.02, 0.78],
        ]
    )
    mu = np.array([4.8, -1.4, 0.6])
    c = (np.eye(K) - A) @ mu
    Lq = np.array(
        [
            [0.18, 0.0, 0.0],
            [0.03, 0.22, 0.0],
            [-0.02, 0.04, 0.26],
        ]
    )
    Q = Lq @ Lq.T
    P0 = solve_discrete_lyapunov(A, Q)
    P0 = 0.5 * (P0 + P0.T)

    factors = np.empty((T, K), dtype=float)
    factors[0] = rng.multivariate_normal(mu, P0)
    for t in range(1, T):
        factors[t] = c + A @ factors[t - 1] + rng.multivariate_normal(np.zeros(K), Q)

    noise = rng.normal(0.0, sigma_eps, size=(T, m)) if sigma_eps > 0.0 else 0.0
    y = factors @ Z.T + noise
    cols = [f"y_{int(tau)}m" if float(tau).is_integer() else f"y_{tau:g}" for tau in maturities]
    idx: pd.Index = (
        pd.date_range("2005-01-01", periods=T, freq="MS")
        if use_dates
        else pd.RangeIndex(T, name="period")
    )
    df = pd.DataFrame(y, index=idx, columns=cols)
    return df, maturities, factors, A, c, Q


# ---------------------------------------------------------------------------
# 1. Exact factor recovery from noiseless yields
# ---------------------------------------------------------------------------


def test_exact_factor_recovery_from_noiseless_yields():
    df, taus, f_true, _, _, _ = _simulate_dns(T=40, sigma_eps=0.0, seed=7)
    res = fit_dns(df, taus, lam=0.0609, method="two_step")
    assert isinstance(res, DNSResult)
    assert res.status == "ok"
    assert res.converged is True
    assert_allclose(res.factors.to_numpy(), f_true, rtol=1e-12, atol=1e-12)
    assert_allclose(res.fitted_yields.to_numpy(), df.to_numpy(), rtol=1e-12, atol=1e-12)
    assert res.rmse < 1e-12
    assert np.isnan(res.loglik)

    # Column / maturity permutation invariance
    perm = np.array([5, 0, 7, 2, 4, 1, 6, 3])
    res_perm = fit_dns(df.iloc[:, perm], taus[perm], lam=0.0609, method="two_step")
    assert_allclose(res_perm.factors.to_numpy(), f_true, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method,lam2", [("two_step", 0.025), ("kalman", None)])
def test_forecast_contrast_matches_joint_gaussian(method, lam2):
    from puremacro.asset_pricing import forecast_dns_contrast

    panel, taus, *_ = _simulate_dns(T=35)
    fit = fit_dns(panel, taus, method=method, lam2=lam2, estimate_lambda=False, maxiter=2)
    point = fit.forecast(9)
    # A delayed steepening of the curve, with a second exposure at h=2.
    w = pd.DataFrame([[1., -1.], [-0.6, 0.2]], columns=["y_120m", "y_3m"], index=[9, 2])
    observed = forecast_dns_contrast(fit, w, level=0.95)
    latent = fit.forecast_contrast(w, observed=False, level=0.95)
    mean = (w * point.yields.loc[w.index, w.columns]).to_numpy().sum()

    # Independent forward construction: Cov(f_t, f_s) = A^(t-s) P_s for t >= s.
    Z = fit.loadings[[-1, 0]]
    joint = np.empty((4, 4))
    for i, h in enumerate(w.index):
        for j, k in enumerate(w.index):
            cross = np.linalg.matrix_power(fit.A, abs(h - k)) @ point.factor_cov[min(h, k) - 1]
            joint[2*i:2*i+2, 2*j:2*j+2] = Z @ (cross if h >= k else cross.T) @ Z.T
    vec = w.to_numpy().ravel()
    noise = np.kron(np.eye(2), fit.H[np.ix_([-1, 0], [-1, 0])])
    for result, cov in [(observed, joint + noise), (latent, joint)]:
        assert_allclose(result.mean, mean)
        assert_allclose(result.std**2, vec @ cov @ vec)
        assert_allclose([result.lower, result.upper], stats.norm.interval(0.95, mean, result.std))
        assert_allclose(result.std**2, result.initial_state_variance
                        + result.innovation_variance + result.measurement_variance)
        assert result.status == fit.status
        assert result.to_frame().loc[0, "mean"] == result.mean
    assert (observed.initial_state_variance > 0) == (method == "kalman")
    assert latent.measurement_variance == 0
    assert observed.measurement_variance > 0


def test_forecast_contrast_sparse_long_horizon_and_validation():
    panel, taus, *_ = _simulate_dns(T=90)
    fit = fit_dns(panel, taus)
    weights = pd.DataFrame({"y_6m": [1.]}, index=[10**9])
    distant = fit.forecast_contrast(weights)
    z = fit.loadings[1]
    assert_allclose(distant.mean, z @ fit.mu)
    assert_allclose(distant.std**2, z @ fit.P0 @ z + fit.H[1, 1])
    for bad in (weights.rename(columns={"y_6m": "typo"}), weights.set_axis([0]),
                weights.set_axis([1.5]), weights.set_axis([True]), weights * np.nan,
                weights.astype(bool), weights.astype(complex), pd.concat([weights, weights])):
        with pytest.raises(ValueError):
            fit.forecast_contrast(bad)
    for level in (True, 0, 1, np.nan):
        with pytest.raises(ValueError):
            fit.forecast_contrast(weights, level=level)
    with pytest.raises(ValueError):
        fit.forecast_contrast(weights, observed="false")
    zero = fit.forecast_contrast(weights * 0)
    assert zero.lower == zero.upper == zero.mean == zero.std == 0.0

    numeric_panel = panel.set_axis(taus.astype(int), axis=1)
    numeric_fit = fit_dns(numeric_panel, taus)
    near = pd.DataFrame({6: [1.]}, index=[1])
    assert_allclose(numeric_fit.forecast_contrast(near).mean, fit.forecast(1).yields["y_6m"].iloc[0])
    unstable = replace(numeric_fit, A=1.2 * np.eye(3), status="nonstationary_factors")
    padded = near.reindex([1, 10**9], fill_value=0.)
    assert unstable.forecast_contrast(padded) == unstable.forecast_contrast(near)
    assert unstable.forecast_contrast(padded * 0).std == 0
    with pytest.raises(ValueError, match="unique"):
        fit_dns(numeric_panel.rename(columns={12: "6"}), taus)
    with pytest.raises(ValueError, match="unique"):
        numeric_fit.forecast_contrast(pd.DataFrame([[1., 0.]], columns=[6, "6"], index=[1]))


@pytest.mark.parametrize("method", ["two_step", "kalman"])
def test_unidentified_svensson_curve_rejects_spurious_zero_spread_variance(method):
    from tools.reference_validation.treasury_spread.backtest import MATURITIES, load_panel

    panel = load_panel().iloc[:78]
    maturities = list(MATURITIES.values())
    # This basis has full algebraic rank. Both curvature factors load almost
    # identically. Previously its 12-month latent spread interval had zero width.
    weak = svensson_loadings(maturities, 0.0609, 0.06090001)
    assert np.linalg.matrix_rank(weak) == 4
    with pytest.raises(ValueError, match="numerically unidentified"):
        fit_dns(panel, maturities, method=method, lam=0.0609, lam2=0.06090001,
                estimate_lambda=False)

    if method == "two_step":
        # A result saved by an older version must also fail explicitly.
        ordinary = fit_dns(panel, maturities, lam=0.0609, lam2=0.025)
        legacy = replace(ordinary, loadings=weak, lam2=0.06090001)
        spread = pd.DataFrame({"10 Yr": [1.], "3 Mo": [-1.]}, index=[12])
        with pytest.raises(ValueError, match="numerically unidentified"):
            legacy.forecast_contrast(spread, observed=False)
        with pytest.raises(ValueError, match="numerically unidentified"):
            legacy.forecast(12)


def test_kalman_rejects_unidentified_optimizer_proposal(monkeypatch):
    from types import SimpleNamespace
    from puremacro.asset_pricing import yield_curve

    panel, taus, *_ = _simulate_dns(T=35)
    lam, lam2 = 0.0609, 0.025

    def propose_nearly_equal_decays(objective, initial, *, bounds, **kwargs):
        # Recover the optimizer's common log-decay scale from its two upper
        # bounds, then force the second curvature loading next to the first.
        scale = np.log(lam / lam2) / (bounds[-1][1] - bounds[-2][1])
        proposal = initial.copy()
        proposal[-1] = np.log((lam + 1e-6) / lam2) / scale
        assert objective(proposal) > 1e7
        return SimpleNamespace(x=proposal, success=True)

    monkeypatch.setattr(yield_curve, "minimize", propose_nearly_equal_decays)
    fit = fit_dns(panel, taus, method="kalman", lam=lam, lam2=lam2, estimate_lambda=True)
    assert fit.lam2 == lam2
    assert not fit.converged
    assert fit.forecast_contrast(pd.DataFrame({"y_120m": [1.]}, index=[12])).std > 0


def test_exact_svensson_factor_recovery_from_noiseless_yields():
    rng = np.random.default_rng(19)
    taus = np.array([3.0, 6.0, 12.0, 24.0, 36.0, 60.0, 120.0, 240.0])
    lam1, lam2 = 0.0609, 0.0200
    Z = svensson_loadings(taus, lam1, lam2)
    assert Z.shape == (len(taus), 4)
    T = 30
    t_grid = np.linspace(0.0, 3.0 * np.pi, T)
    f_true = np.column_stack(
        [
            4.5 + 0.4 * np.sin(t_grid) + 0.02 * rng.standard_normal(T),
            -1.2 + 0.3 * np.cos(t_grid) + 0.02 * rng.standard_normal(T),
            0.5 + 0.25 * np.sin(1.5 * t_grid) + 0.02 * rng.standard_normal(T),
            -0.3 + 0.2 * np.cos(0.7 * t_grid) + 0.02 * rng.standard_normal(T),
        ]
    )
    y = f_true @ Z.T
    df = pd.DataFrame(y, columns=[f"m{int(t)}" for t in taus])
    res = fit_dns(df, taus, lam=lam1, lam2=lam2, method="two_step")
    assert res.factor_names == ("level", "slope", "curvature1", "curvature2")
    assert_allclose(res.factors.to_numpy(), f_true, rtol=1e-12, atol=1e-12)
    assert res.rmse < 1e-12


# ---------------------------------------------------------------------------
# 2. Loading limits at tau -> 0 and tau -> inf (+ high-precision oracle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lam", [0.02, 0.0609, 0.5])
def test_nelson_siegel_loading_limits_and_high_precision_oracle(lam):
    L_small = nelson_siegel_loadings([1e-12, 1e-8, 1e-4], lam)
    assert L_small.shape == (3, 3)
    assert_allclose(L_small[0], [1.0, 1.0, 0.0], atol=1e-11)

    L_large = nelson_siegel_loadings([1e8, 1e11], lam)
    assert_allclose(L_large[1], [1.0, 0.0, 0.0], atol=1e-8)

    # Independent 50-digit decimal arithmetic oracle across small and moderate x
    getcontext().prec = 50
    taus_check = [1e-10, 1e-5, 1e-3, 0.05, 1.0, 30.0, 120.0]
    L_num = nelson_siegel_loadings(taus_check, lam)
    lam_d = Decimal(str(lam))
    for i, tau in enumerate(taus_check):
        x_d = lam_d * Decimal(str(tau))
        exp_neg = (-x_d).exp()
        slope_d = (Decimal(1) - exp_neg) / x_d
        curv_d = slope_d - exp_neg
        assert_allclose(L_num[i], [1.0, float(slope_d), float(curv_d)], rtol=1e-14, atol=1e-15)


def test_svensson_loading_limits():
    L_small = svensson_loadings([1e-12, 1e-8], 0.0609, 0.02)
    assert L_small.shape == (2, 4)
    assert_allclose(L_small[0], [1.0, 1.0, 0.0, 0.0], atol=1e-11)

    L_large = svensson_loadings([1e9, 1e12], 0.0609, 0.02)
    assert_allclose(L_large[1], [1.0, 0.0, 0.0, 0.0], atol=1e-8)


# ---------------------------------------------------------------------------
# 3. Curvature peak at 30 months
# ---------------------------------------------------------------------------


def test_lam_0_0609_maximizes_curvature_on_diebold_li_maturities():
    dl_taus = np.array([3, 6, 9, 12, 15, 18, 21, 24, 30, 36, 48, 60, 72, 84, 96, 108, 120], dtype=float)
    curv = nelson_siegel_loadings(dl_taus, 0.0609)[:, 2]
    assert dl_taus[int(np.argmax(curv))] == 30.0

    # Independent root of d/dx[(1 - e^-x)/x - e^-x] = 0 <=> e^x - (1 + x + x^2) = 0
    x_star = brentq(lambda x: np.exp(x) - (1.0 + x + x ** 2), 1.0, 3.0, xtol=1e-14)
    lam_exact_30 = x_star / 30.0
    fine = np.linspace(20.0, 40.0, 20_001)
    tau_peak_exact = fine[int(np.argmax(nelson_siegel_loadings(fine, lam_exact_30)[:, 2]))]
    assert_allclose(tau_peak_exact, 30.0, atol=1e-3)

    tau_peak_0609 = fine[int(np.argmax(nelson_siegel_loadings(fine, 0.0609)[:, 2]))]
    assert_allclose(tau_peak_0609, x_star / 0.0609, atol=1e-3)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Diebold & Li (2006) cite lambda=0.0609 for a 30-month curvature peak, "
        "whereas the continuous argmax of (1-exp(-x))/x - exp(-x) is x*/lambda = "
        "29.4463 months (exact 30.0 requires lambda = x*/30 ~= 0.059776); "
        "lambda=0.0609 peaks at 30 months on the discrete 3/6/.../24/30/36 schedule."
    ),
)
def test_lam_0_0609_continuous_peak_is_not_exactly_30():
    fine = np.linspace(25.0, 35.0, 10_001)
    curv = nelson_siegel_loadings(fine, 0.0609)[:, 2]
    assert abs(fine[int(np.argmax(curv))] - 30.0) < 1e-2


# ---------------------------------------------------------------------------
# 4. Kalman log-likelihood equals dense Gaussian log-likelihood on small T
# ---------------------------------------------------------------------------


def _dense_gaussian_loglik(res: DNSResult, y: np.ndarray) -> float:
    """Independent dense (T*m)-dimensional multivariate normal log-likelihood."""
    T, m = y.shape
    K = res.A.shape[0]
    Z = res.loadings
    A = res.A
    c = res.c
    Q = res.Q
    H = res.H

    mu_y = np.empty(T * m, dtype=float)
    Sigma_y = np.empty((T * m, T * m), dtype=float)

    a_t = res.a0.copy()
    V_t = res.P0.copy()
    V_states: list[np.ndarray] = []
    for t in range(T):
        mu_y[t * m : (t + 1) * m] = Z @ a_t
        V_states.append(V_t)
        a_t = c + A @ a_t
        V_t = A @ V_t @ A.T + Q

    for t in range(T):
        A_pow = np.eye(K)
        for s in range(t, T):
            if s == t:
                blk = Z @ V_states[t] @ Z.T + H
            else:
                A_pow = A @ A_pow
                blk = Z @ A_pow @ V_states[t] @ Z.T
            Sigma_y[s * m : (s + 1) * m, t * m : (t + 1) * m] = blk
            if s != t:
                Sigma_y[t * m : (t + 1) * m, s * m : (s + 1) * m] = blk.T

    Sigma_y = 0.5 * (Sigma_y + Sigma_y.T)
    return float(stats.multivariate_normal.logpdf(y.ravel(), mean=mu_y, cov=Sigma_y))


@pytest.mark.parametrize("factor_dynamics", ["var1", "ar1"])
def test_kalman_loglik_matches_dense_gaussian_on_small_t(factor_dynamics):
    taus = np.array([3.0, 12.0, 24.0, 60.0, 120.0])
    df, taus, _, _, _, _ = _simulate_dns(T=10, maturities=taus, sigma_eps=0.05, seed=31)
    y = df.to_numpy()

    res_kf = fit_dns(df, taus, method="kalman", factor_dynamics=factor_dynamics)
    dense_kf = _dense_gaussian_loglik(res_kf, y)
    assert_allclose(res_kf.loglik, dense_kf, rtol=1e-11, atol=1e-11)

    res_ts = fit_dns(df, taus, method="two_step", factor_dynamics=factor_dynamics)
    dense_ts = _dense_gaussian_loglik(res_ts, y)
    assert_allclose(res_ts.loglik, dense_ts, rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 5. Two-step and Kalman agree at high SNR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [5, 13, 42])
def test_two_step_and_kalman_agree_at_high_snr(seed):
    df, taus, f_true, _, _, _ = _simulate_dns(T=220, sigma_eps=1e-5, seed=seed)
    res_ts = fit_dns(df, taus, lam=0.0609, method="two_step")
    res_kf = fit_dns(df, taus, lam=0.0609, method="kalman")

    assert res_ts.status == "ok" and res_kf.status == "ok"
    assert res_kf.converged is True
    assert_allclose(res_kf.lam, 0.0609, atol=5e-4)
    assert_allclose(res_kf.factors.to_numpy(), res_ts.factors.to_numpy(), atol=5e-4)
    assert_allclose(res_kf.factors.to_numpy(), f_true, atol=5e-4)
    assert_allclose(res_kf.fitted_yields.to_numpy(), res_ts.fitted_yields.to_numpy(), atol=5e-4)
    assert_allclose(res_kf.A, res_ts.A, atol=0.05)
    assert res_kf.loglik >= res_ts.loglik - 1e-8

    fc_ts = forecast_dns(res_ts, 12)
    fc_kf = forecast_dns(res_kf, 12)
    # Exact stationary MLE scores y_1 ~ N(Z mu, Z P_0 Z' + H) while two_step uses
    # conditional OLS on t=2..T, yielding an O(1/T) transition/intercept shift at T=220.
    assert_allclose(fc_kf.yields.iloc[0].to_numpy(), fc_ts.yields.iloc[0].to_numpy(), atol=0.025)
    assert_allclose(fc_kf.yields.to_numpy(), fc_ts.yields.to_numpy(), atol=0.10)


def test_svensson_kalman_converges_at_high_snr():
    taus = np.array([3.0, 6.0, 12.0, 24.0, 36.0, 60.0, 84.0, 120.0])
    Z = svensson_loadings(taus, 0.0609, 0.02)
    rng = np.random.default_rng(7)
    T = 160
    A_true = np.diag([0.92, 0.85, 0.78, 0.72])
    c_true = (np.eye(4) - A_true) @ np.array([4.5, -1.2, 0.4, -0.3])
    f = np.zeros((T, 4))
    f[0] = [4.5, -1.2, 0.4, -0.3]
    for t in range(1, T):
        f[t] = c_true + A_true @ f[t - 1] + 0.08 * rng.standard_normal(4)
    y = f @ Z.T + 1e-5 * rng.standard_normal((T, len(taus)))
    df = pd.DataFrame(y, columns=[f"m{int(t)}" for t in taus])

    res_kf = fit_dns(
        df, taus, lam=0.0609, lam2=0.02, method="kalman", factor_dynamics="ar1", estimate_lambda=True
    )
    assert res_kf.converged is True
    assert res_kf.status == "ok"
    assert res_kf.lam2 is not None
    assert_allclose(res_kf.fitted_yields.to_numpy(), y, atol=5e-4)


def test_kalman_recovers_nondefault_lambda():
    df, taus, _, _, _, _ = _simulate_dns(T=150, lam=0.11, sigma_eps=0.03, seed=99)
    res_kf = fit_dns(df, taus, lam=0.0609, method="kalman")
    assert res_kf.status == "ok"
    assert res_kf.converged is True
    assert abs(res_kf.lam - 0.11) < 0.01


# ---------------------------------------------------------------------------
# 6. Forecast equals an independently iterated VAR(1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["two_step", "kalman"])
@pytest.mark.parametrize("factor_dynamics", ["var1", "ar1"])
def test_forecast_equals_independently_iterated_var1(method, factor_dynamics):
    T = 60 if method == "kalman" else 80
    df, taus, _, _, _, _ = _simulate_dns(T=T, sigma_eps=0.04, seed=17)
    res = fit_dns(df, taus, method=method, factor_dynamics=factor_dynamics)
    horizon = 12
    fc = forecast_dns(res, horizon)
    assert isinstance(fc, DNSForecastResult)
    assert fc.yields.shape == (horizon, len(taus))
    assert fc.factors.shape == (horizon, 3)

    # Independent recursion directly from res.A, res.c, res.Q, res.H, res.loadings
    f_curr = res.factors.iloc[-1].to_numpy(dtype=float).copy()
    P_curr = res.P_last.copy()
    Z = res.loadings
    expected_f = np.empty((horizon, 3))
    expected_y = np.empty((horizon, len(taus)))
    expected_cov = np.empty((horizon, 3, 3))
    expected_std = np.empty((horizon, len(taus)))
    for h in range(horizon):
        f_curr = res.c + res.A @ f_curr
        P_curr = res.A @ P_curr @ res.A.T + res.Q
        expected_f[h] = f_curr
        expected_cov[h] = 0.5 * (P_curr + P_curr.T)
        expected_y[h] = Z @ f_curr
        expected_std[h] = np.sqrt(np.maximum(np.diag(Z @ P_curr @ Z.T + res.H), 0.0))

    assert_allclose(fc.factors.to_numpy(), expected_f, rtol=1e-13, atol=1e-13)
    assert_allclose(fc.yields.to_numpy(), expected_y, rtol=1e-13, atol=1e-13)
    assert_allclose(fc.factor_cov, expected_cov, rtol=1e-13, atol=1e-13)
    assert_allclose(fc.yield_std.to_numpy(), expected_std, rtol=1e-13, atol=1e-13)

    if method == "two_step" and factor_dynamics == "var1":
        indep_var = estimate_var(res.factors.to_numpy(), p=1)
        assert_allclose(res.A, indep_var.A_list[0], atol=1e-14)
        assert_allclose(res.c, indep_var.c, atol=1e-14)

    # Method shortcut matches top-level function
    fc_method = res.forecast(horizon)
    assert_allclose(fc_method.yields.to_numpy(), fc.yields.to_numpy(), atol=1e-15)


# ---------------------------------------------------------------------------
# Fail-closed validation, immutability, status, reporting, and Pyodide safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_lam", [0.0, -0.05, np.nan, np.inf, -np.inf, True, "0.06", 1 + 0j, [0.06]])
def test_invalid_lambda_rejected(bad_lam):
    with pytest.raises(ValueError):
        nelson_siegel_loadings([3.0, 12.0, 60.0], bad_lam)
    with pytest.raises(ValueError):
        svensson_loadings([3.0, 12.0, 60.0, 120.0], bad_lam, 0.02)
    df, taus, _, _, _, _ = _simulate_dns(T=12, seed=1)
    with pytest.raises(ValueError):
        fit_dns(df, taus, lam=bad_lam)


@pytest.mark.parametrize(
    "bad_taus",
    [
        [],
        3.0,
        [[3.0, 12.0, 60.0]],
        [0.0, 12.0, 60.0],
        [-3.0, 12.0, 60.0],
        [3.0, np.nan, 60.0],
        [3.0, np.inf, 60.0],
        [True, 12.0, 60.0],
        ["3", "12", "60"],
    ],
)
def test_invalid_maturities_rejected_in_loadings(bad_taus):
    with pytest.raises(ValueError):
        nelson_siegel_loadings(bad_taus, 0.0609)


def test_fit_dns_fail_closed_validation():
    df, taus, _, _, _, _ = _simulate_dns(T=12, seed=2)

    # Duplicate maturities
    dup_taus = taus.copy()
    dup_taus[1] = dup_taus[0]
    with pytest.raises(ValueError, match="duplicate"):
        fit_dns(df, dup_taus)

    # Too few maturities (< 3 for NS, < 4 for Svensson)
    with pytest.raises(ValueError, match="at least 3"):
        fit_dns(df.iloc[:, :2], taus[:2])
    with pytest.raises(ValueError, match="at least 4"):
        fit_dns(df.iloc[:, :3], taus[:3], lam2=0.02)

    # Equal lam1 == lam2 for Svensson
    with pytest.raises(ValueError, match="distinct"):
        fit_dns(df, taus, lam=0.0609, lam2=0.0609)

    # Column mismatch
    with pytest.raises(ValueError, match="equal number of maturities"):
        fit_dns(df.iloc[:, :-1], taus)

    # Too few observations for VAR(1) on 3 factors
    with pytest.raises(ValueError, match="at least 6"):
        fit_dns(df.iloc[:5], taus, factor_dynamics="var1")

    # NaN / inf in yields names offending column
    df_nan = df.copy()
    df_nan.iloc[3, 2] = np.nan
    with pytest.raises(ValueError, match=df.columns[2]):
        fit_dns(df_nan, taus)

    df_inf = df.copy()
    df_inf.iloc[1, 0] = np.inf
    with pytest.raises(ValueError, match=df.columns[0]):
        fit_dns(df_inf, taus)

    # Unsorted / duplicate DatetimeIndex and duplicate columns
    with pytest.raises(ValueError, match="increasing"):
        fit_dns(df.iloc[::-1], taus)
    df_dup_idx = df.copy()
    df_dup_idx.index = df.index.where(np.arange(len(df)) != 1, df.index[0])
    with pytest.raises(ValueError, match="duplicate"):
        fit_dns(df_dup_idx, taus)
    df_dup_col = df.copy()
    df_dup_col.columns = [df.columns[0]] * len(taus)
    with pytest.raises(ValueError, match="unique column"):
        fit_dns(df_dup_col, taus)

    # Invalid method / factor_dynamics / estimate_lambda / Series input
    with pytest.raises(ValueError, match="method"):
        fit_dns(df, taus, method="ols")
    with pytest.raises(ValueError, match="factor_dynamics"):
        fit_dns(df, taus, factor_dynamics="var2")
    with pytest.raises(ValueError, match="estimate_lambda"):
        fit_dns(df, taus, estimate_lambda="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2-D"):
        fit_dns(df.iloc[:, 0], taus[:1])  # type: ignore[arg-type]

    # Invalid forecast inputs
    res = fit_dns(df, taus)
    for bad_h in (0, -2, 1.5, True, "4"):
        with pytest.raises(ValueError):
            forecast_dns(res, bad_h)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="DNSResult"):
        forecast_dns("not_a_result", 4)  # type: ignore[arg-type]


def test_nonstationary_factors_flagged_in_status():
    taus = np.array([3.0, 12.0, 24.0, 60.0, 120.0])
    Z = nelson_siegel_loadings(taus, 0.0609)
    rng = np.random.default_rng(11)
    T = 40
    f = np.zeros((T, 3))
    f[0] = [3.0, -1.0, 0.2]
    for t in range(1, T):
        f[t] = 1.08 * f[t - 1] + 0.02 * rng.standard_normal(3)
    df = pd.DataFrame(f @ Z.T, columns=[f"y{i}" for i in range(len(taus))])
    res = fit_dns(df, taus, method="two_step")
    assert res.spectral_radius >= 1.0
    assert res.status == "nonstationary_factors"
    assert np.all(np.isnan(res.mu))


def test_readonly_arrays_reporting_quintet_and_plots():
    df, taus, _, _, _, _ = _simulate_dns(T=40, sigma_eps=0.03, seed=5)
    res = fit_dns(df, taus, method="two_step")
    fc = forecast_dns(res, 6)

    for arr in (
        res.loadings,
        res.maturities,
        res.A,
        res.c,
        res.mu,
        res.Q,
        res.H,
        res.a0,
        res.P0,
        res.P_last,
        fc.factor_cov,
        fc.maturities,
    ):
        with pytest.raises(ValueError):
            arr.setflags(write=True)

    # Report quintet on DNSResult
    assert list(res.to_frame().columns) == ["level", "slope", "curvature"]
    assert res.to_frame("loadings").shape == (len(taus), 3)
    assert res.to_frame("fitted").shape == df.shape
    assert res.to_frame("residuals").shape == df.shape
    assert "rmse" in res.to_frame("summary").columns
    with pytest.raises(ValueError):
        res.to_frame("bad")
    assert "|" in res.to_markdown()
    assert "\\begin{tabular}" in res.to_latex()
    assert "#table(" in res.to_typst()
    assert "Nelson-Siegel" in res.summary()

    # Plots on DNSResult
    for kind in ("factors", "curve", "loadings"):
        fig = res.plot(kind=kind)
        assert isinstance(fig, matplotlib.figure.Figure)
        _, ax = plt.subplots()
        assert res.plot(kind=kind, ax=ax) is ax
    assert isinstance(res.plot(kind="curve", date=df.index[5]), matplotlib.figure.Figure)
    with pytest.raises(ValueError):
        res.plot(kind="bad")
    with pytest.raises(ValueError):
        res.plot(kind="curve", date="1999-01-01")

    # Report quintet and plots on DNSForecastResult
    assert fc.to_frame().equals(fc.yields)
    assert fc.to_frame("factors").equals(fc.factors)
    assert fc.to_frame("std").equals(fc.yield_std)
    with pytest.raises(ValueError):
        fc.to_frame("bad")
    assert "|" in fc.to_markdown()
    assert "\\begin{tabular}" in fc.to_latex()
    assert "#table(" in fc.to_typst()
    assert "DNS yield-curve forecast" in fc.summary()
    for kind in ("curve", "factors"):
        assert isinstance(fc.plot(kind=kind), matplotlib.figure.Figure)
        _, ax = plt.subplots()
        assert fc.plot(kind=kind, ax=ax) is ax
    with pytest.raises(ValueError):
        fc.plot(kind="curve", horizons=[99])
    with pytest.raises(ValueError):
        fc.plot(kind="bad")


def test_yield_curve_module_is_pyodide_clean_and_lazy_matplotlib():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import puremacro.asset_pricing.yield_curve as yc; "
                "bad = [m for m in ('matplotlib', 'statsmodels', 'linearmodels', 'arch') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
