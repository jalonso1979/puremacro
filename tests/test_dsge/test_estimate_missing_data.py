"""Estimation with missing observations.

The likelihood of a Gaussian model with some entries missing is the
multivariate normal density of the entries that are there: a sub-vector of a
Gaussian vector is Gaussian with the matching sub-matrix of its covariance.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from puremacro.dsge import load_mod
from puremacro.dsge.estimate import estimate_dsge
from puremacro.dsge.observation import make_state_space_from_varobs
from puremacro.dsge.priors import log_prior

_MOD = """
var x w; varexo e n; parameters rho; rho = 0.6;
model(linear); x = rho*x(-1) + e; w = 1 + 0.5*x + n; end;
steady_state_model; x = 0; w = 1; end;
shocks; var e; stderr 0.8; var n; stderr 0.4; end;
varobs x w;
estimated_params; rho, beta_pdf, 0.5, 0.2; stderr e, inv_gamma_pdf, 0.7, 2; end;
"""


def _data(T=60):
    rng = np.random.default_rng(21)
    x = np.zeros(T + 50)
    for t in range(1, T + 50):
        x[t] = 0.6 * x[t - 1] + 0.8 * rng.standard_normal()
    x = x[50:]
    frame = pd.DataFrame({"x": x, "w": 1 + 0.5 * x + 0.4 * rng.standard_normal(T)})
    frame.loc[0, "x"] = np.nan            # as after differencing
    frame.loc[20:24, ["x", "w"]] = np.nan  # a gap in every series
    frame.loc[T - 3:, "w"] = np.nan        # a ragged edge
    return frame


def _mvn_loglik(data, rho, se, sn=0.4):
    """log N of the observed entries, from the AR(1) autocovariances."""
    T = len(data)
    gx = se ** 2 / (1 - rho ** 2) * rho ** np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    S = np.block([[gx, 0.5 * gx], [0.5 * gx, 0.25 * gx + sn ** 2 * np.eye(T)]])
    y = np.r_[data["x"], data["w"] - 1.0]
    k = np.isfinite(y)
    return multivariate_normal(np.zeros(k.sum()), S[np.ix_(k, k)]).logpdf(y[k])


def test_posterior_with_missing_data_uses_the_density_of_the_observed_entries():
    model, data = load_mod(_MOD), _data()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        res = model.estimate(data, n_draws=40, n_chains=1, burn_in=40, seed=0)
    priors = model._estimated_params.priors()

    def target(theta):
        return _mvn_loglik(data, theta["rho"], theta["SE_e"]) + log_prior(theta, priors)

    assert res.log_post_mode == pytest.approx(target(res.mode), abs=1e-7)
    # The mode is one: no neighbour of it is better under the reference density.
    for name in res.param_names:
        for step in (-0.02, 0.02):
            near = {**res.mode, name: res.mode[name] + step}
            assert target(near) < target(res.mode)
    for draw, lp in zip(res.draws[0][::13], res.log_posterior_trace[0][::13]):
        assert lp == pytest.approx(target(dict(zip(res.param_names, draw))), abs=1e-7)


def test_likelihood_with_missing_data_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.tsa.statespace.kalman_filter")
    model, data = load_mod(_MOD), _data()
    ssm = make_state_space_from_varobs(model, ["x", "w"])
    kf = sm.KalmanFilter(k_endog=2, k_states=ssm.T.shape[0], k_posdef=ssm.Q.shape[0])
    kf.bind(np.asfortranarray(data.to_numpy().T))
    kf["design"], kf["transition"], kf["selection"] = ssm.Z, ssm.T, ssm.R
    kf["state_cov"], kf["obs_cov"], kf["obs_intercept"] = ssm.Q, ssm.H, ssm.d
    kf.initialize_stationary()
    assert model.smoother(data).loglik == pytest.approx(float(kf.loglike()), abs=1e-8)
    assert model.smoother(data).loglik == pytest.approx(_mvn_loglik(data, 0.6, 0.8), abs=1e-8)


def test_nuts_with_missing_data_differentiates_the_same_posterior():
    model, data = load_mod(_MOD.replace(" stderr e, inv_gamma_pdf, 0.7, 2;", "")), _data(30)
    res = model.estimate(data, method="nuts", n_draws=4, n_chains=1, burn_in=2, seed=0,
                         max_tree_depth=2)
    priors = model._estimated_params.priors()
    trace = np.asarray(res.log_posterior_trace).reshape(-1)
    draws = np.asarray(res.draws).reshape(-1)
    for rho, lp in zip(draws, trace):
        want = _mvn_loglik(data, rho, 0.8) + log_prior({"rho": rho}, priors)
        assert lp == pytest.approx(want, abs=1e-7)


def test_series_without_observations_is_an_error():
    model, data = load_mod(_MOD), _data().assign(w=np.nan)
    with pytest.raises(ValueError, match=r"no observation at all for \['w'\]"):
        model.estimate(data, n_draws=10, n_chains=1, burn_in=10)
    with pytest.raises(ValueError, match="missing columns"):
        estimate_dsge(data[["x"]], observation_eq=None, priors={}, observed_vars=["x", "w"],
                      initial_params={})


def test_prefilter_with_raw_data_is_flagged():
    """w has mean 1 and prefilter drops the constant from the equation."""
    model, data = load_mod(_MOD), _data()
    kwargs = dict(prefilter=True, mode_compute="none", n_draws=2, n_chains=1, burn_in=1)
    with pytest.warns(UserWarning, match=r"expects demeaned data, but \['w'\]"):
        model.estimate(data.assign(x=data["x"] - data["x"].mean()), **kwargs)


def test_smooth_occbin_likelihood_skips_missing_entries():
    """A missing entry is one that has been integrated out.

    The likelihood conditions on the shocks and has Gaussian measurement error,
    so as a function of one observation it is exp(-(y - m)^2 / (2 s^2)) times a
    constant. Three values of y give that parabola, and its integral over y is
    the likelihood without the observation.
    """
    from puremacro.dsge import OccBinConstraint
    from puremacro.dsge.estimate import _make_differentiable_occbin_neg_log_posterior

    model = load_mod(_MOD)
    priors = {"rho": model._estimated_params.priors()["rho"]}
    data = _data().iloc[:20].fillna(0.0)
    constraint = OccBinConstraint(variable="w", threshold=-5.0, operator="<")

    def target(value):
        frame = data.copy()
        frame.loc[7, "w"] = value
        f = _make_differentiable_occbin_neg_log_posterior(
            frame, model, constraint, None, priors, ["rho"], None, ["x", "w"], sigma_meas=0.4)
        return f(np.array([0.5]))

    low, mid, high = target(-1.0), target(0.0), target(1.0)
    curvature = low - 2 * mid + high
    slope = (high - low) / 2
    minimum = mid - slope ** 2 / (2 * curvature)
    assert curvature == pytest.approx(1 / 0.4 ** 2, abs=1e-8)
    integral = minimum - 0.5 * np.log(2 * np.pi / curvature)
    assert target(np.nan) == pytest.approx(integral, abs=1e-8)
