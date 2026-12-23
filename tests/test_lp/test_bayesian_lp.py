"""Verification tests for Bayesian Local Projections (puremacro.lp.bayesian)."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import dblquad
from scipy.special import gammaln
from scipy.stats import multivariate_t, norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from puremacro.lp.bayesian import (
    BayesianLPResult,
    _nig_conjugate_update,
    bayesian_lp,
)
from puremacro.lp._results import LPResult
from puremacro.lp.jorda import lp_hac
from puremacro.var.estimate import estimate_var
from puremacro.var.irf import irf as var_irf


def _simulate_var_dgp(
    T: int = 180,
    seed: int = 2026,
    *,
    with_controls: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Generate stationary VAR(2) macro series with shock x and response y."""
    rng = np.random.default_rng(seed)
    n_burn = 40
    tot = T + n_burn
    w = np.zeros(tot)
    x = np.zeros(tot)
    y = np.zeros(tot)
    for t in range(2, tot):
        eps_w = 0.6 * rng.standard_normal()
        eps_x = 0.8 * rng.standard_normal()
        eps_y = 0.5 * rng.standard_normal()
        if with_controls:
            w[t] = 0.45 * w[t - 1] - 0.1 * y[t - 1] + eps_w
            x[t] = 0.3 * x[t - 1] + 0.25 * w[t] - 0.15 * w[t - 1] + eps_x
            y[t] = (
                0.55 * y[t - 1]
                - 0.15 * y[t - 2]
                + 0.40 * x[t]
                + 0.25 * x[t - 1]
                - 0.20 * w[t]
                + 0.10 * w[t - 1]
                + eps_y
            )
        else:
            x[t] = 0.35 * x[t - 1] - 0.10 * y[t - 1] + eps_x
            y[t] = 0.60 * y[t - 1] - 0.15 * y[t - 2] + 0.45 * x[t] + 0.20 * x[t - 1] + eps_y
    return y[n_burn:], x[n_burn:], (w[n_burn:] if with_controls else None)


def _independent_lp_design(
    y: np.ndarray,
    x: np.ndarray,
    controls: np.ndarray | None,
    h: int,
    lags: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (Y_h, X_h) independently using pure pandas shifts (jorda.py layout)."""
    data: dict[str, np.ndarray] = {"y": y, "x": x}
    ctl_names: list[str] = []
    if controls is not None:
        C = np.asarray(controls, dtype=float)
        if C.ndim == 1:
            C = C[:, None]
        for j in range(C.shape[1]):
            cname = f"c{j}"
            data[cname] = C[:, j]
            ctl_names.append(cname)
    df = pd.DataFrame(data)
    sub = df[["y", "x", *ctl_names]].copy()
    sub["dy_h"] = sub["y"].shift(-h) - sub["y"].shift(1)
    reg_cols = ["x"]
    for lag in range(1, lags + 1):
        sub[f"x_L{lag}"] = sub["x"].shift(lag)
        sub[f"y_L{lag}"] = sub["y"].shift(lag)
        reg_cols.extend([f"x_L{lag}", f"y_L{lag}"])
        for c in ctl_names:
            sub[f"{c}_L{lag}"] = sub[c].shift(lag)
            reg_cols.append(f"{c}_L{lag}")
    for c in ctl_names:
        reg_cols.append(c)
    sub = sub.dropna()
    X = np.column_stack([np.ones(len(sub)), sub[reg_cols].to_numpy(dtype=float)])
    Y = sub["dy_h"].to_numpy(dtype=float)
    return Y, X


def _independent_var_irf(
    y: np.ndarray,
    x: np.ndarray,
    controls: np.ndarray | None,
    p_var: int,
    horizons: list[int],
) -> np.ndarray:
    """Compute Cholesky VAR(p_var) IRF independently via puremacro.var."""
    cols: list[np.ndarray] = []
    if controls is not None:
        C = np.asarray(controls, dtype=float)
        if C.ndim == 1:
            C = C[:, None]
        for j in range(C.shape[1]):
            cols.append(C[:, j])
        m = C.shape[1]
    else:
        m = 0
    cols.extend([x, y])
    V = np.column_stack(cols)
    fit = estimate_var(V, p_var)
    B0 = np.linalg.cholesky(fit.Sigma)
    x_idx = m
    y_idx = m + 1
    # 1-unit structural innovation in x ordered after controls and before y
    B0_unit = B0 / B0[x_idx, x_idx]
    all_irf = var_irf(fit.A_list, B0_unit, max(horizons))
    return np.array([all_irf[h, y_idx, x_idx] for h in horizons], dtype=float)


# ---------------------------------------------------------------------------
# 1. Diffuse lambda reproduces OLS LP from puremacro.lp.jorda to 1e-8
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_controls", [False, True])
@pytest.mark.parametrize("lags", [0, 2, 4])
def test_diffuse_lambda_reproduces_jorda_ols_lp(with_controls: bool, lags: int) -> None:
    y, x, w = _simulate_var_dgp(T=160, seed=101, with_controls=with_controls)
    horizons = [0, 1, 3, 6, 10]

    res_blp = bayesian_lp(
        y,
        x,
        horizons=horizons,
        lags=lags,
        controls=w,
        prior_lambda=1e8,
        var_prior_lags=max(1, lags),
    )
    res_ols = lp_hac(y, x, horizons=horizons, n_lags=lags, controls=w)

    np.testing.assert_allclose(res_blp.point, res_ols.point, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(res_blp.ols_beta, res_ols.point, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. lambda -> 0 gives the VAR-implied IRF
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_controls", [False, True])
@pytest.mark.parametrize("p_var", [2, 3])
def test_small_lambda_recovers_var_implied_irf(with_controls: bool, p_var: int) -> None:
    y, x, w = _simulate_var_dgp(T=180, seed=202, with_controls=with_controls)
    horizons = [0, 1, 2, 5, 8]
    ref_irf = _independent_var_irf(y, x, w, p_var=p_var, horizons=horizons)

    res_zero = bayesian_lp(
        y,
        x,
        horizons=horizons,
        lags=2,
        controls=w,
        prior_lambda=0.0,
        var_prior_lags=p_var,
    )
    res_tiny = bayesian_lp(
        y,
        x,
        horizons=horizons,
        lags=2,
        controls=w,
        prior_lambda=1e-7,
        var_prior_lags=p_var,
    )

    np.testing.assert_allclose(res_zero.var_irf, ref_irf, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(res_zero.point, ref_irf, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(res_tiny.point, ref_irf, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(res_zero.se, np.zeros(len(horizons)), atol=1e-15)


# ---------------------------------------------------------------------------
# 3. Posterior mean equals an independent dense precision-weighted formula
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore:bayesian_lp. training_fraction=0.0:UserWarning")
@pytest.mark.parametrize("prior_lam", [0.05, 0.5, 25.0, "ml"])
def test_posterior_mean_matches_dense_precision_weighted_oracle(
    prior_lam: float | str,
) -> None:
    y, x, w = _simulate_var_dgp(T=150, seed=303, with_controls=True)
    horizons = [0, 2, 4, 7]
    lags = 3
    res = bayesian_lp(
        y,
        x,
        horizons=horizons,
        lags=lags,
        controls=w,
        prior_lambda=prior_lam,
        alpha=0.05,
        # The oracle below is the conjugate posterior on the full sample.
        training_fraction=0.0,
        posterior_variance="nig",
    )

    for i_h, h in enumerate(horizons):
        Y_h, X_h = _independent_lp_design(y, x, w, h=h, lags=lags)
        info = res.prior_by_horizon[h]
        b0 = info["b0"]
        Omega0 = info["omega0"]
        lam_h = float(res.lambda_h[i_h])
        V0 = (lam_h ** 2) * Omega0

        # Independent dense precision-weighted Bayesian linear regression formulas
        V0_inv = np.linalg.inv(V0)
        P_post = V0_inv + X_h.T @ X_h
        b_post_dense = np.linalg.solve(P_post, V0_inv @ b0 + X_h.T @ Y_h)
        V_post_dense = np.linalg.inv(P_post)

        resid = Y_h - X_h @ b_post_dense
        diff_pri = b_post_dense - b0
        s_post_dense = info["s0"] + float(resid @ resid + diff_pri @ V0_inv @ diff_pri)
        nu_post_dense = info["nu0"] + len(Y_h)
        se_dense = np.sqrt((s_post_dense / (nu_post_dense - 2.0)) * V_post_dense[1, 1])

        np.testing.assert_allclose(info["b_post"], b_post_dense, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.point[i_h], b_post_dense[1], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(info["V_post"], V_post_dense, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.se[i_h], se_dense, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. Log-ML matches independent multivariate-t density & 1-coeff quadrature
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore:bayesian_lp:UserWarning")
def test_log_ml_matches_independent_multivariate_t_and_optimality() -> None:
    y, x, w = _simulate_var_dgp(T=140, seed=404, with_controls=True)
    horizons = [0, 1, 3, 6]
    lags = 2
    res = bayesian_lp(
        y,
        x,
        horizons=horizons,
        lags=lags,
        controls=w,
        prior_lambda="ml",
        training_fraction=0.0,
        hyperprior="flat",  # optimality is checked against the marginal likelihood alone
    )

    for i_h, h in enumerate(horizons):
        Y_h, X_h = _independent_lp_design(y, x, w, h=h, lags=lags)
        T_h = len(Y_h)
        info = res.prior_by_horizon[h]
        b0 = info["b0"]
        Omega0 = info["omega0"]
        s0 = info["s0"]
        nu0 = info["nu0"]
        lam_h = float(res.lambda_h[i_h])

        loc = X_h @ b0
        shape = (s0 / nu0) * (np.eye(T_h) + (lam_h ** 2) * (X_h @ Omega0 @ X_h.T))
        ref_log_ml = float(multivariate_t.logpdf(Y_h, loc=loc, shape=shape, df=nu0))

        assert res.log_ml_by_horizon[i_h] == pytest.approx(ref_log_ml, rel=1e-10, abs=1e-10)

        # Verify ML optimality against grid and local perturbations inside [1e-4, 1e4]
        assert np.all(res.log_ml_by_horizon[i_h] >= res.log_ml_grid[i_h] - 1e-11)
        for mult in (0.85, 1.15):
            lam_alt = float(np.clip(lam_h * mult, 1e-4, 1e4))
            shape_alt = (s0 / nu0) * (np.eye(T_h) + (lam_alt ** 2) * (X_h @ Omega0 @ X_h.T))
            alt_ml = float(multivariate_t.logpdf(Y_h, loc=loc, shape=shape_alt, df=nu0))
            assert res.log_ml_by_horizon[i_h] >= alt_ml - 1e-8

    assert res.log_ml == pytest.approx(float(np.sum(res.log_ml_by_horizon)), rel=1e-12)


@pytest.mark.parametrize("lam", [0.25, 2.0])
def test_log_ml_matches_raw_2d_quadrature_one_coefficient_case(lam: float) -> None:
    """Integrate p(Y|b,s2) * p(b|s2) * p(s2) numerically via 2D quadrature for k=1."""
    rng = np.random.default_rng(405)
    T = 14
    x = rng.standard_normal((T, 1))
    Y = 1.3 * x[:, 0] + 0.7 * rng.standard_normal(T)
    b0 = np.array([0.8])
    omega0 = np.array([[1.4]])
    s0 = 3.2
    nu0 = 4.0

    _, _, _, _, log_ml_closed = _nig_conjugate_update(Y, x, b0, omega0, s0, nu0, lam)

    # Independent multivariate-t density oracle
    shape = (s0 / nu0) * (np.eye(T) + (lam ** 2) * (x @ omega0 @ x.T))
    log_ml_mvt = float(multivariate_t.logpdf(Y, loc=(x @ b0), shape=shape, df=nu0))
    assert log_ml_closed == pytest.approx(log_ml_mvt, rel=1e-12, abs=1e-12)

    # Independent raw 2-D numerical quadrature over (b, sigma2)
    v_prior = (lam ** 2) * float(omega0[0, 0])
    a0 = 0.5 * nu0
    b_ig = 0.5 * s0
    log_ig_norm = a0 * np.log(b_ig) - gammaln(a0)

    def _joint_integrand(b_val: float, s2_val: float) -> float:
        resid = Y - x[:, 0] * b_val
        rss = float(np.dot(resid, resid))
        ll = -0.5 * T * np.log(2.0 * np.pi * s2_val) - 0.5 * rss / s2_val
        lp_b = -0.5 * np.log(2.0 * np.pi * s2_val * v_prior) - 0.5 * ((b_val - float(b0[0])) ** 2) / (
            s2_val * v_prior
        )
        lp_s2 = log_ig_norm - (a0 + 1.0) * np.log(s2_val) - b_ig / s2_val
        return float(np.exp(ll + lp_b + lp_s2))

    # Integrate over tight support covering virtually 100% of posterior mass
    val, err = dblquad(
        _joint_integrand,
        1e-5,
        100.0,
        lambda _s2: -10.0,
        lambda _s2: 12.0,
        epsabs=0.0,
        epsrel=1e-9,
    )
    assert val > 0.0 and err < 1e-7 * val
    log_ml_quad = float(np.log(val))
    assert log_ml_closed == pytest.approx(log_ml_quad, rel=1e-7, abs=1e-7)


# ---------------------------------------------------------------------------
# 5. Unsorted DatetimeIndex raises
# ---------------------------------------------------------------------------
def test_unsorted_and_irregular_dated_index_raises_and_sort_recovers() -> None:
    y_arr, x_arr, w_arr = _simulate_var_dgp(T=120, seed=505, with_controls=True)
    idx_dt = pd.date_range("1990-01-01", periods=120, freq="QS")
    y_ser = pd.Series(y_arr, index=idx_dt, name="gdp")
    x_ser = pd.Series(x_arr, index=idx_dt, name="shock")
    w_df = pd.DataFrame({"rate": w_arr}, index=idx_dt)

    expected = bayesian_lp(y_ser, x_ser, horizons=4, lags=2, controls=w_df)

    # Reversed DatetimeIndex on y and shock raises with sort_index() hint
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        bayesian_lp(y_ser.iloc[::-1], x_ser.iloc[::-1], horizons=4, lags=2)

    # Interior swap in DatetimeIndex raises
    order = list(range(len(y_ser)))
    order[30], order[31] = order[31], order[30]
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        bayesian_lp(y_ser.iloc[order], x_ser.iloc[order], horizons=4, lags=2)

    # Unsorted DatetimeIndex on controls even when y/x are raw arrays raises
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        bayesian_lp(y_arr, x_arr, horizons=4, lags=2, controls=w_df.iloc[::-1])

    # Unsorted PeriodIndex raises
    idx_pr = pd.period_range("1990Q1", periods=120, freq="Q")
    y_pr = pd.Series(y_arr, index=idx_pr)
    x_pr = pd.Series(x_arr, index=idx_pr)
    with pytest.raises(ValueError, match=r"sort_index\(\)"):
        bayesian_lp(y_pr.iloc[::-1], x_pr.iloc[::-1], horizons=4, lags=2)

    # Duplicate dates raise
    dup_idx = idx_dt.insert(5, idx_dt[5])[:-1]
    with pytest.raises(ValueError, match="duplicate"):
        bayesian_lp(pd.Series(y_arr, index=dup_idx), pd.Series(x_arr, index=dup_idx), horizons=4, lags=2)

    # Gapped DatetimeIndex raises by default, passes when allow_index_gaps=True
    with pytest.raises(ValueError, match="allow_index_gaps=True"):
        bayesian_lp(y_ser.drop(idx_dt[40]), x_ser.drop(idx_dt[40]), horizons=4, lags=2)
    res_gap_ok = bayesian_lp(
        y_ser.drop(idx_dt[40]),
        x_ser.drop(idx_dt[40]),
        horizons=4,
        lags=2,
        allow_index_gaps=True,
    )
    assert res_gap_ok.status == "ok"

    # Explicit sort_index() recovers identical estimates
    recovered = bayesian_lp(
        y_ser.iloc[::-1].sort_index(),
        x_ser.iloc[::-1].sort_index(),
        horizons=4,
        lags=2,
        controls=w_df.iloc[::-1].sort_index(),
    )
    pd.testing.assert_frame_equal(pd.DataFrame(expected), pd.DataFrame(recovered))


# ---------------------------------------------------------------------------
# 6. y * c scales the IRF by c
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scale", [3.5, -2.5, 100.0])
@pytest.mark.parametrize("prior_lam", ["ml", 0.4])
def test_scaling_y_scales_irf_and_preserves_ml_lambda(
    scale: float, prior_lam: str | float
) -> None:
    y, x, w = _simulate_var_dgp(T=150, seed=606, with_controls=True)
    horizons = [0, 1, 3, 6]

    base = bayesian_lp(
        y,
        x,
        horizons=horizons,
        lags=2,
        controls=w,
        prior_lambda=prior_lam,
        n_draws=50,
        seed=99,
    )
    scaled = bayesian_lp(
        y * scale,
        x,
        horizons=horizons,
        lags=2,
        controls=w,
        prior_lambda=prior_lam,
        n_draws=50,
        seed=99,
    )

    np.testing.assert_allclose(scaled.lambda_h, base.lambda_h, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(scaled.point, scale * base.point, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(scaled.var_irf, scale * base.var_irf, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(scaled.se, abs(scale) * base.se, rtol=1e-9, atol=1e-9)
    assert base.draws is not None and scaled.draws is not None
    if scale > 0:
        np.testing.assert_allclose(scaled.draws, scale * base.draws, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(scaled.ci_lower, scale * base.ci_lower, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(scaled.ci_upper, scale * base.ci_upper, rtol=1e-9, atol=1e-9)
    else:
        # Center scales by c and symmetric normal innovation scales by |c|
        np.testing.assert_allclose(
            scaled.draws - scaled.point[None, :],
            abs(scale) * (base.draws - base.point[None, :]),
            rtol=1e-9,
            atol=1e-9,
        )
        np.testing.assert_allclose(scaled.ci_lower, scale * base.ci_upper, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(scaled.ci_upper, scale * base.ci_lower, rtol=1e-9, atol=1e-9)

    # Exact Jacobian shift in log marginal likelihood: log p(cY) = log p(Y) - T_h log|c|
    expected_log_ml = base.log_ml_by_horizon - base.n_obs * np.log(abs(scale))
    np.testing.assert_allclose(scaled.log_ml_by_horizon, expected_log_ml, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# Additional API, posterior draws, training_fraction, and validation tests
# ---------------------------------------------------------------------------
def test_posterior_draws_reproducibility_and_moments() -> None:
    y, x, w = _simulate_var_dgp(T=150, seed=707, with_controls=True)
    res1 = bayesian_lp(y, x, horizons=4, lags=2, controls=w, prior_lambda=0.5, n_draws=3000, seed=123)
    res2 = bayesian_lp(y, x, horizons=4, lags=2, controls=w, prior_lambda=0.5, n_draws=3000, seed=123)

    assert res1.draws is not None and res2.draws is not None
    assert res1.draws.shape == (3000, 5)
    np.testing.assert_array_equal(res1.draws, res2.draws)

    # Monte Carlo empirical mean and SD match closed-form Student-t moments
    np.testing.assert_allclose(res1.draws.mean(axis=0), res1.point, rtol=0.05, atol=0.02)
    np.testing.assert_allclose(res1.draws.std(axis=0, ddof=1), res1.se, rtol=0.06, atol=0.02)


def test_training_fraction_uses_strict_presample_for_var_prior() -> None:
    y, x, w = _simulate_var_dgp(T=200, seed=808, with_controls=True)
    train_frac = 0.25
    n_train = int(np.floor(train_frac * len(y)))

    res_train = bayesian_lp(
        y,
        x,
        horizons=[0, 2, 4],
        lags=2,
        controls=w,
        prior_lambda=0.0,
        var_prior_lags=2,
        training_fraction=train_frac,
    )
    assert res_train.n_train == n_train
    ref_irf_train = _independent_var_irf(
        y[:n_train], x[:n_train], w[:n_train], p_var=2, horizons=[0, 2, 4]
    )
    np.testing.assert_allclose(res_train.var_irf, ref_irf_train, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(res_train.point, ref_irf_train, rtol=1e-11, atol=1e-12)
    # Estimation sample excludes the training prefix
    assert int(res_train.n_obs[0]) == len(y) - n_train - 2

    # ML mode with training_fraction > 0 yields strictly interior positive lambda_h at h=0 too
    res_ml = bayesian_lp(
        y,
        x,
        horizons=[0, 2, 4],
        lags=2,
        controls=w,
        prior_lambda="ml",
        training_fraction=train_frac,
    )
    assert np.all(np.isfinite(res_ml.lambda_h))
    assert np.all(res_ml.lambda_h > 0.0)


def test_result_contract_exports_plot_and_slicing_metadata() -> None:
    y, x, _ = _simulate_var_dgp(T=140, seed=909, with_controls=False)
    idx = pd.date_range("2000-01-01", periods=140, freq="QS")
    y_s = pd.Series(y, index=idx, name="output")
    x_s = pd.Series(x, index=idx, name="policy_shock")

    res = bayesian_lp(y_s, x_s, horizons=6, lags=2, ci=0.90)
    assert isinstance(res, BayesianLPResult)
    assert isinstance(res, LPResult)
    assert isinstance(res, pd.DataFrame)
    assert res.status == "ok"
    assert res.y_name == "output" and res.x_name == "policy_shock"
    assert res.method == "BLP"
    assert res.ci_level == pytest.approx(0.90)
    assert {"h", "beta", "se", "lo", "hi", "lambda", "log_ml", "var_irf", "t"}.issubset(
        res.columns
    )

    frame = res.to_frame()
    assert type(frame) is pd.DataFrame
    summary_txt = res.summary()
    assert "Bayesian Local Projection" in summary_txt
    assert "status = ok" in summary_txt
    assert "total log marginal likelihood" in summary_txt
    assert "| h" in res.to_markdown() or "beta" in res.to_markdown()
    assert "\\begin{tabular}" in res.to_latex()
    assert "table" in res.to_typst()

    fig = res.plot(title="BLP Response")
    assert fig is not None
    plt.close(fig)

    sliced = res.iloc[1:]
    assert isinstance(sliced, BayesianLPResult)
    assert sliced.attrs["specification"]["estimator"] == "bayesian_lp"
    assert sliced.metadata["status"] == "ok"


def test_fail_closed_validation_and_interior_nans() -> None:
    y, x, w = _simulate_var_dgp(T=120, seed=1010, with_controls=True)

    with pytest.raises(ValueError, match="prior_lambda"):
        bayesian_lp(y, x, prior_lambda="invalid")
    with pytest.raises(ValueError, match="prior_lambda"):
        bayesian_lp(y, x, prior_lambda=-0.5)
    with pytest.raises(ValueError, match="prior_lambda"):
        bayesian_lp(y, x, prior_lambda=np.nan)
    with pytest.raises(ValueError, match="training_fraction"):
        bayesian_lp(y, x, training_fraction=1.0)
    with pytest.raises(ValueError, match="training_fraction"):
        bayesian_lp(y, x, training_fraction=-0.1)
    with pytest.raises(ValueError, match="var_prior_lags"):
        bayesian_lp(y, x, var_prior_lags=0)
    with pytest.raises(ValueError, match="n_draws"):
        bayesian_lp(y, x, n_draws=-5)
    with pytest.raises(ValueError, match="conflicting"):
        bayesian_lp(y, x, lags=2, n_lags=3)
    with pytest.raises(ValueError, match="conflicting"):
        bayesian_lp(y, x, horizons=4, horizon=2)
    with pytest.raises(ValueError, match="conflicting"):
        bayesian_lp(y, x, alpha=0.05, ci=0.90)
    with pytest.raises(ValueError, match="same length"):
        bayesian_lp(y, x[:-3])
    with pytest.raises(ValueError, match="zero variance|singular"):
        bayesian_lp(y, np.zeros_like(x), horizons=2, lags=1)

    # ±inf rejected
    y_inf = y.copy()
    y_inf[10] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        bayesian_lp(y_inf, x, horizons=2, lags=1)

    # Interior NaN handled cleanly and still matches jorda.py at diffuse lambda
    y_nan = y.copy()
    y_nan[35] = np.nan
    res_nan_blp = bayesian_lp(y_nan, x, horizons=[0, 2], lags=2, controls=w, prior_lambda=1e8)
    res_nan_ols = lp_hac(y_nan, x, horizons=[0, 2], n_lags=2, controls=w)
    np.testing.assert_allclose(res_nan_blp.point, res_nan_ols.point, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("page", ["docs/bayesian_lp.md", "docs/es/bayesian_lp.md"])
def test_bayesian_lp_doc_blocks_execute_offline(page: str) -> None:
    import contextlib
    import io
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(blocks) >= 2
    ns: dict[str, object] = {"__name__": "__doc__"}
    for i, src in enumerate(blocks):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"{page}:block{i}", "exec"), ns)
        plt.close("all")
    assert "res" in ns and isinstance(ns["res"], BayesianLPResult)
