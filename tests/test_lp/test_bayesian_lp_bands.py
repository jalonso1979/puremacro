"""Width, hyperprior and coverage of the default :func:`bayesian_lp` bands."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import gamma, multivariate_t

from puremacro.lp import bayesian_lp, lp_hac

_B = np.array([[0.8, 0.3], [-0.4, 1.0]])
_HS = [0, 1, 4, 8, 12, 20]


def _var2(root: float) -> tuple[np.ndarray, np.ndarray]:
    """Lag matrices of a bivariate VAR(2) rescaled to a given largest root."""
    A1 = np.array([[0.85, 0.05], [-0.30, 0.45]])
    A2 = np.array([[0.05, 0.00], [0.05, 0.10]])
    F = np.block([[A1, A2], [np.eye(2), np.zeros((2, 2))]])
    c = root / np.max(np.abs(np.linalg.eigvals(F)))
    return c * A1, c * c * A2


def _true_irf(root: float, H: int = 20) -> np.ndarray:
    """Response of variable 2 to structural shock 1 from the MA recursion."""
    A1, A2 = _var2(root)
    Phi = [np.eye(2), A1]
    for _ in range(2, H + 1):
        Phi.append(Phi[-1] @ A1 + Phi[-2] @ A2)
    return np.array([(P @ _B)[1, 0] for P in Phi])


def _simulate(root: float, T: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    A1, A2 = _var2(root)
    eps = np.random.default_rng(seed).standard_normal((T + 300, 2))
    u = eps @ _B.T
    Y = np.zeros_like(u)
    for t in range(2, len(u)):
        Y[t] = A1 @ Y[t - 1] + A2 @ Y[t - 2] + u[t]
    return Y[300:, 1], eps[300:, 0]


def _coverage(root: float, T: int, reps: int, seed0: int, **kw) -> np.ndarray:
    truth = _true_irf(root)[_HS]
    hits = np.zeros(len(_HS))
    for r in range(reps):
        y, x = _simulate(root, T, seed0 + r)
        res = bayesian_lp(y, x, horizons=_HS, **kw)
        hits += (res["lo"].to_numpy() <= truth) & (truth <= res["hi"].to_numpy())
    return hits / reps


def test_default_band_is_as_wide_as_the_data_allow() -> None:
    """The band cannot be a thousandth of the frequentist one on the same data."""
    for seed in range(3):
        y, x = _simulate(0.8, 200, seed)
        res = bayesian_lp(y, x, horizons=_HS)
        ols = lp_hac(y, x, horizons=_HS, n_lags=4)
        ratio = (res["hi"] - res["lo"]).to_numpy() / (ols["hi"] - ols["lo"]).to_numpy()
        assert np.all(ratio > 0.2) and np.all(ratio < 4.0), ratio
        assert np.all(res.lambda_h > 1e-3)
        assert res.status == "ok"


def test_default_band_covers_the_truth_in_a_small_monte_carlo() -> None:
    cover = _coverage(0.8, 200, reps=60, seed0=500)
    # P(at most 45 hits out of 60) at a true coverage of 0.90 is below 0.001.
    assert np.all(cover > 0.76), cover


@pytest.mark.slow
@pytest.mark.parametrize("root", [0.80, 0.98])
def test_default_band_coverage(root: float) -> None:
    """Nominal 90%. The bias of the prior VAR at a root of 0.98 lowers h = 20."""
    cover = _coverage(root, 200, reps=400, seed0=9000)
    assert np.all(cover[:5] > 0.84), cover
    assert cover[5] > (0.84 if root < 0.9 else 0.75), cover


def test_ml_lambda_maximises_marginal_likelihood_times_gamma_hyperprior() -> None:
    """Brute force with scipy densities. Hyperprior: Ferreira, Miranda-Agrippino and
    Ricco, Section 4: mode 0.4; sd 0.1 + 0.4 / (1 + exp(-0.3 (h - 12)))."""
    y, x = _simulate(0.8, 160, 11)
    hs = [0, 6, 12]
    res = bayesian_lp(y, x, horizons=hs, lags=2, training_fraction=0.25)
    est_y, est_x = y[40:], x[40:]
    for i, h in enumerate(hs):
        t = np.arange(2, len(est_y) - h)
        X = np.column_stack([
            np.ones(len(t)), est_x[t], est_x[t - 1], est_y[t - 1], est_x[t - 2], est_y[t - 2],
        ])
        Y = est_y[t + h] - est_y[t - 1]
        info = res.prior_by_horizon[h]
        sd = 0.1 + 0.4 / (1.0 + np.exp(-0.3 * (h - 12)))
        # Gamma(k, s) with (k - 1) s = 0.4 and k s^2 = sd^2.
        s = np.roots([1.0, 0.4, -sd ** 2]).max()
        k = sd ** 2 / s ** 2
        assert (k - 1) * s == pytest.approx(0.4)

        def objective(lam: float) -> float:
            shape = info["s0"] / 4.0 * (np.eye(len(t)) + lam ** 2 * X @ info["omega0"] @ X.T)
            return multivariate_t.logpdf(Y, loc=X @ info["b0"], shape=shape, df=4.0) + gamma.logpdf(
                lam, k, scale=s
            )

        grid = np.geomspace(0.01, 3.0, 400)
        best = grid[int(np.argmax([objective(g) for g in grid]))]
        assert res.lambda_h[i] == pytest.approx(best, rel=0.02)


def test_hac_scale_adds_bartlett_weighted_residual_autocovariances() -> None:
    """Same source, eq. (17), with lags 1..h because the residual here is MA(h)."""
    y, x = _simulate(0.8, 150, 21)
    y[70] = np.nan  # an interior gap: a lag must stay a number of periods
    h, lags = 5, 2
    nig = bayesian_lp(y, x, horizons=[h], lags=lags, prior_lambda=0.7)
    hac = bayesian_lp(y, x, horizons=[h], lags=lags, prior_lambda=0.7, posterior_variance="hac")
    b = nig.prior_by_horizon[h]["b_post"]
    u = np.full(len(y), np.nan)
    for t in range(lags, len(y) - h):
        if np.isnan(y[t]):  # like lp_hac, a row needs the outcome at t as well
            continue
        row = np.array([1.0, x[t], x[t - 1], y[t - 1], x[t - 2], y[t - 2]])
        u[t] = y[t + h] - y[t - 1] - row @ b
    extra = sum(
        2.0 * (1.0 - j / (h + 1)) * np.nansum(u[j:] * u[:-j]) for j in range(1, h + 1)
    )
    s_nig = nig.prior_by_horizon[h]["s_post"]
    assert hac["se"].iloc[0] / nig["se"].iloc[0] == pytest.approx(
        np.sqrt(1.0 + extra / s_nig), rel=1e-9
    )
    assert hac["beta"].iloc[0] == nig["beta"].iloc[0]


def test_double_use_of_the_data_and_grid_edge_are_reported() -> None:
    y, x = _simulate(0.8, 200, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = bayesian_lp(
            y, x, horizons=[0, 4], training_fraction=0.0, hyperprior="flat",
            posterior_variance="nig",
        )
    text = " ".join(str(w.message) for w in caught)
    assert "uses the data twice" in text
    assert "no interior maximum" in text and "[0, 4]" in text
    assert res.status == "lambda_at_grid_edge"


def test_defaults_do_not_warn_and_fixed_lambda_keeps_the_full_sample() -> None:
    y, x = _simulate(0.8, 200, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = bayesian_lp(y, x, horizons=[0, 4])
        fixed = bayesian_lp(y, x, horizons=[0, 4], prior_lambda=0.5)
    assert res.n_train == 40 and res.posterior_variance == "hac" and res.hyperprior == "gamma"
    assert "HAC posterior variance" in res.summary()
    assert fixed.n_train == 0 and fixed.posterior_variance == "nig" and fixed.hyperprior is None


def test_presample_grows_with_the_prior_var_and_short_samples_are_refused() -> None:
    y, x = _simulate(0.8, 90, 5)
    res = bayesian_lp(y, x, horizons=[0, 2], lags=4)
    # VAR(4) in two variables: 9 coefficients per equation, two observations each.
    assert res.n_train == 4 + 2 * 9
    with pytest.raises(ValueError, match="pre-sample"):
        bayesian_lp(y[:20], x[:20], horizons=[0], lags=4)


@pytest.mark.parametrize("kw", [{"hyperprior": "normal"}, {"posterior_variance": "ols"}])
def test_invalid_options(kw: dict) -> None:
    y, x = _simulate(0.8, 90, 5)
    with pytest.raises(ValueError, match=next(iter(kw))):
        bayesian_lp(y, x, horizons=[0], **kw)
