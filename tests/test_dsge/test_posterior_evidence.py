"""Laplace evidence, rejected draws and chain streams of ``estimate_dsge``.

The model is bivariate white noise around an unknown mean, ``y_t ~ N(mu, S)`` with ``S``
known and independent normal priors on ``mu``. Its posterior is exactly Gaussian, so the
posterior mode and covariance and ``log p(y)`` have closed forms, and the Laplace value
must equal ``log p(y)`` to the accuracy of a finite-difference Hessian.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from puremacro.dsge import estimate_dsge
from puremacro.dsge.marginal import laplace_mdd, model_comparison
from puremacro.dsge.priors import NormalPrior, UniformPrior
from puremacro.mcmc import multichain_ess
from puremacro.state_space import StateSpaceModel

_S = np.array([[0.25, 0.12], [0.12, 1.0]])
_PRIOR_MEAN = np.array([0.0, 1.0])
_PRIOR_SD = np.array([1.5, 2.0])
_T = 25


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(12)
    y = np.array([0.6, -0.4]) + rng.standard_normal((_T, 2)) @ np.linalg.cholesky(_S).T
    return pd.DataFrame(y, columns=["y1", "y2"])


def _exact(data: pd.DataFrame):
    """Posterior mean, posterior covariance and log p(y), in closed form."""
    y = data.to_numpy()
    prior_prec = np.diag(1.0 / _PRIOR_SD ** 2)
    prec = _T * np.linalg.inv(_S) + prior_prec
    cov = np.linalg.inv(prec)
    mean = cov @ (np.linalg.inv(_S) @ y.sum(axis=0) + prior_prec @ _PRIOR_MEAN)
    ones = np.ones((_T, _T))
    marginal = np.kron(np.eye(_T), _S) + np.kron(ones, np.diag(_PRIOR_SD ** 2))
    log_py = multivariate_normal(np.tile(_PRIOR_MEAN, _T), marginal).logpdf(y.ravel())
    return mean, cov, float(log_py)


def _observation_eq(params):
    return StateSpaceModel(T=np.zeros((2, 2)), Z=np.eye(2), Q=_S, H=np.zeros((2, 2)),
                           d=np.array([params["mu1"], params["mu2"]]))


def _priors():
    return {f"mu{i + 1}": NormalPrior(_PRIOR_MEAN[i], _PRIOR_SD[i]) for i in range(2)}


def _fit(data, start, observation_eq=_observation_eq, priors=None, **kwargs):
    options = dict(n_draws=60, n_chains=1, burn_in=20, seed=0) | kwargs
    return estimate_dsge(
        data, observation_eq=observation_eq, priors=priors or _priors(),
        observed_vars=["y1", "y2"],
        initial_params={"mu1": float(start[0]), "mu2": float(start[1])}, **options)


def _quiet_fit(*args, **kwargs):
    """``_fit`` with the acceptance-rate warning of these very short chains silenced."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        return _fit(*args, **kwargs)


@pytest.mark.parametrize("mode_compute", ["none", "lbfgs"])
def test_a_supplied_mode_gives_the_exact_laplace_evidence(mode_compute):
    """Dynare's mode_compute=0 workflow. The prior variances used to stand in for the
    inverse Hessian, which put the evidence log(prior sd / posterior sd) too high in each
    direction: about +5 log points here."""
    data = _data()
    mean, cov, log_py = _exact(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        res = _fit(data, mean, mode_compute=mode_compute)
        assert res.log_mdd("laplace") == pytest.approx(log_py, abs=1e-4)
    assert res.mode_hessian_kind == "hessian"
    np.testing.assert_allclose(res.mode_hessian_inv, cov, rtol=1e-4)
    # The wrong value is far outside that tolerance.
    assert laplace_mdd(res.log_post_mode, np.diag(_PRIOR_SD ** 2)) - log_py > 3.0


@pytest.mark.parametrize("method", ["kalman", "nuts"])
def test_laplace_evidence_after_an_ordinary_mode_search(method):
    """NUTS results used to carry no log posterior at the mode, so Laplace raised."""
    data = _data()
    _, _, log_py = _exact(data)
    res = _quiet_fit(data, [2.0, 2.0], method=method)
    assert res.log_mdd("laplace") == pytest.approx(log_py, abs=1e-3)
    assert res.mode_newton_gain == pytest.approx(0.0, abs=1e-4)


def test_no_laplace_evidence_without_a_mode():
    data = _data()
    with pytest.warns(UserWarning, match="is NOT one.*'mu"):
        res = _quiet_fit(data, [2.0, 2.0], mode_compute="none")
    assert res.mode_hessian_kind == "prior"
    np.testing.assert_array_equal(res.mode_hessian_inv, np.diag(_PRIOR_SD ** 2))
    with pytest.raises(ValueError, match="matrix of prior variances.*harmonic"):
        res.log_mdd("laplace")
    good = _quiet_fit(data, [2.0, 2.0])
    with pytest.raises(ValueError, match="cannot supply"):
        model_comparison({"good": good, "no mode": res})
    # The documented way back to the old number still works.
    assert np.isfinite(laplace_mdd(res.log_post_mode, res.mode_hessian_inv))


def test_a_mode_search_that_stopped_early_says_how_far_off_the_evidence_is(monkeypatch):
    """For a Gaussian posterior the Laplace value at any point x is log p(y) minus
    0.5 (x - m)' V^{-1} (x - m), so the reported gain must close the gap exactly."""
    import puremacro.dsge.estimate as est_mod

    data = _data()
    mean, cov, log_py = _exact(data)
    off = mean + np.array([0.12, -0.2])
    gap = 0.5 * float((off - mean) @ np.linalg.solve(cov, off - mean))
    assert gap > 0.5

    def stopped_early(fun, x0, **kwargs):
        from scipy.optimize import OptimizeResult
        return OptimizeResult(x=off, fun=float(fun(off)), success=False, message="maxiter")

    monkeypatch.setattr(est_mod, "_find_mode", stopped_early)
    with pytest.warns(UserWarning, match="stopped before"):
        res = _quiet_fit(data, [2.0, 2.0])
    assert res.mode_newton_gain == pytest.approx(gap, rel=1e-4)
    with pytest.warns(UserWarning, match="not a stationary point"):
        value = res.log_mdd("laplace")
    assert value + gap == pytest.approx(log_py, abs=1e-3)


@pytest.mark.parametrize("start", [(0.5, 1.0), (2.0, 3.0)])
def test_csminwel_finds_the_mode_when_the_parameters_have_different_units(start):
    """Means and standard deviations of two series, one in units of 1e-4. The search took its
    first steps in the units of the parameters and stopped 2% away from the second pair."""
    n, units = 60, np.array([1.0, 1e-4])
    noise = np.column_stack([np.random.default_rng(seed).standard_normal(n) for seed in (3, 4)])
    y = units * (np.array([0.4, 0.2]) + noise * [1.1, 0.7])
    priors = {f"{name}{i}": UniformPrior(low * u, high * u) for i, u in enumerate(units)
              for name, low, high in (("mu", -3.0, 3.0), ("sd", 0.0, 5.0))}

    def observation_eq(params):
        return StateSpaceModel(T=np.zeros((2, 2)), Z=np.eye(2), H=np.zeros((2, 2)),
                               Q=np.diag([params["sd0"] ** 2, params["sd1"] ** 2]),
                               d=np.array([params["mu0"], params["mu1"]]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = estimate_dsge(
            pd.DataFrame(y, columns=["y0", "y1"]), observation_eq=observation_eq, priors=priors,
            observed_vars=["y0", "y1"], n_draws=2, n_chains=1, burn_in=0, seed=0, mode_compute="csminwel",
            initial_params=dict(zip(priors, np.outer(units, start).ravel())))
    exact = np.column_stack([y.mean(axis=0), y.std(axis=0)]).ravel()
    np.testing.assert_allclose([res.mode[name] for name in priors], exact, rtol=2e-4)


def _many_means(k, spread, n=12):
    """``k`` means seen through loads whose squared sizes span ``10 ** (2 * spread)``; the
    exact mode and precision."""
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((k, k)))
    load = q @ np.diag(np.logspace(0.0, spread, k)) @ q.T
    names = [f"mu{i}" for i in range(k)]
    data = pd.DataFrame(rng.standard_normal((n, k)) + load @ np.ones(k), columns=[f"y{i}" for i in range(k)])

    def observation_eq(params):
        return StateSpaceModel(T=np.zeros((k, k)), Z=np.eye(k), Q=np.eye(k), H=np.zeros((k, k)),
                               d=load @ np.array([params[name] for name in names]))

    prec = n * load.T @ load + np.eye(k) / 100.0
    mean = np.linalg.solve(prec, load.T @ data.to_numpy().sum(axis=0))
    return data, observation_eq, {name: NormalPrior(0.0, 10.0) for name in names}, mean, prec


def _search(data, observation_eq, priors):
    return estimate_dsge(data, observation_eq=observation_eq, priors=priors, observed_vars=list(data),
                         initial_params=dict.fromkeys(priors, 0.0), n_draws=5, n_chains=1, burn_in=0, seed=0)


def test_the_default_search_goes_on_where_it_ran_out_of_iterations():
    """One run of 100 iterations stops 0.33 log points short here, and warned."""
    data, observation_eq, priors, mean, prec = _many_means(15, 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        res = _search(data, observation_eq, priors)
    off = np.array([res.mode[name] for name in priors]) - mean
    assert 0.5 * off @ prec @ off < 1e-3


@pytest.mark.parametrize("digits", [5, 6, 7])
def test_the_default_search_goes_on_where_rounding_hid_the_slope(digits):
    """A likelihood good to 5 to 7 decimals has no derivative over 1e-8: the search reported
    convergence several log points short. The mode has a closed form."""
    data, exact_eq, priors, mean, prec = _many_means(3, 0.5)

    def observation_eq(params):
        return exact_eq({name: round(value, digits) for name, value in params.items()})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        res = _search(data, observation_eq, priors)
    off = np.array([res.mode[name] for name in priors]) - mean
    assert 0.5 * off @ prec @ off < 1e-3


def test_the_search_goes_on_from_the_point_scipy_returns_at_its_own_value(monkeypatch):
    """After a line search that fails, L-BFGS-B returns the point before it with the value of a
    trial point, which can be far lower. Taken for the value reached, it made every later
    round look like a loss. The posterior is Gaussian and its mode has a closed form."""
    import puremacro.dsge.estimate as est_mod
    from scipy.optimize import OptimizeResult

    data = _data()
    mean, cov, _ = _exact(data)
    real, calls = est_mod._find_mode, []

    def failed_line_search(fun, x0, **kwargs):
        calls.append(len(calls))
        if calls[-1]:
            return real(fun, x0, **kwargs)
        x = np.asarray(x0, dtype=float) + 1e-3
        return OptimizeResult(x=x, fun=float(fun(x)) - 1e3, success=False, message="ABNORMAL: ")

    monkeypatch.setattr(est_mod, "_find_mode", failed_line_search)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _quiet_fit(data, [2.0, 2.0])
    off = np.array([res.mode["mu1"], res.mode["mu2"]]) - mean
    assert 0.5 * off @ np.linalg.solve(cov, off) < 1e-6


def test_a_search_that_spends_its_budget_says_how_to_go_on(monkeypatch):
    monkeypatch.setattr("puremacro.dsge.estimate._MODE_SEARCH_ROUNDS", 1)
    data, observation_eq, priors, *_ = _many_means(15, 2.0)
    with pytest.warns(UserWarning, match=r"stopped before converging.*initial_params=result\.mode"):
        _search(data, observation_eq, priors)


@pytest.mark.parametrize("mode_compute", ["lbfgs", "csminwel"])
def test_warnings_of_trial_points_are_not_shown_and_those_of_the_mode_are(mode_compute):
    from scipy.linalg import LinAlgWarning

    data = _data()
    mean = _exact(data)[0]

    def shown(radius):
        def observation_eq(params):
            if np.hypot(params["mu1"] - mean[0], params["mu2"] - mean[1]) >= radius:
                warnings.warn("ill-conditioned matrix", LinAlgWarning)
            return _observation_eq(params)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _fit(data, mean + 0.9, observation_eq, mode_compute=mode_compute, n_draws=1, burn_in=0)
        assert res.mode_hessian_kind == "hessian"
        return [w for w in caught if issubclass(w.category, LinAlgWarning)]

    # The start is checked with warnings on as well.
    start = len(shown(1.2))
    assert start <= 3
    assert len(shown(0.0)) > start


def _ridge(gap):
    """Two means seen through their sum (sd 1) and, poorly, their difference (sd 30): their
    posterior correlation is -0.998. The start is moved along the ridge until it is ``gap``
    log points below the mode. Returns the data, the model, priors, start and exact moments."""
    n = 100
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"y1": 1.0 + rng.standard_normal(n), "y2": 30.0 * rng.standard_normal(n)})
    noise, load = np.diag([1.0, 900.0]), np.array([[1.0, 1.0], [1.0, -1.0]])

    def observation_eq(params):
        return StateSpaceModel(T=np.zeros((2, 2)), Z=np.eye(2), Q=noise, H=np.zeros((2, 2)),
                               d=load @ np.array([params["mu1"], params["mu2"]]))

    prec = n * load.T @ np.linalg.inv(noise) @ load + np.eye(2) / 100.0
    mean = np.linalg.solve(prec, load.T @ np.linalg.inv(noise) @ data.to_numpy().sum(axis=0))
    along = np.array([1.0, -1.0])
    start = mean + along * math.sqrt(2.0 * gap / (along @ prec @ along))
    marginal = np.kron(np.eye(n), noise) + np.kron(np.ones((n, n)), 100.0 * load @ load.T)
    log_py = float(multivariate_normal(np.zeros(2 * n), marginal).logpdf(data.to_numpy().ravel()))
    priors = {"mu1": NormalPrior(0.0, 10.0), "mu2": NormalPrior(0.0, 10.0)}
    return data, observation_eq, priors, start, prec, log_py


def test_a_supplied_point_near_the_mode_is_used_and_named_for_what_it_is():
    """No step along one mean gains more than gap (1 - 0.998) / 2 log points here, so the
    point passes any test made one parameter at a time. Its curvature is that of the mode."""
    data, observation_eq, priors, start, prec, log_py = _ridge(gap=0.5)
    with pytest.warns(UserWarning, match=r"is NOT one: one Newton step.*about 0\.5\b"):
        res = _quiet_fit(data, start, observation_eq=observation_eq, priors=priors,
                         mode_compute="none")
    assert res.mode_hessian_kind == "hessian"
    assert res.mode_newton_gain == pytest.approx(0.5, rel=1e-3)
    np.testing.assert_allclose(np.linalg.inv(res.mode_hessian_inv), prec, rtol=1e-3)
    with pytest.warns(UserWarning, match="not a stationary point"):
        value = res.log_mdd("laplace")
    assert value + 0.5 == pytest.approx(log_py, abs=0.01)


def test_a_supplied_point_far_along_a_ridge_is_not_taken_for_a_mode():
    data, observation_eq, priors, start, _, _ = _ridge(gap=4.5)
    with pytest.warns(UserWarning, match=r"is NOT one: one Newton step.*about 4\.5.*prior variances"):
        res = _quiet_fit(data, start, observation_eq=observation_eq, priors=priors,
                         mode_compute="none")
    assert res.mode_hessian_kind == "prior"
    assert res.mode_newton_gain == pytest.approx(4.5, rel=1e-3)
    with pytest.raises(ValueError, match="matrix of prior variances"):
        res.log_mdd("laplace")


@pytest.mark.parametrize("units", [1e4, 1.0, 1e-2, 1e-3, 1e-4])
@pytest.mark.parametrize("mode_compute", ["none", "lbfgs"])
def test_the_laplace_evidence_changes_with_the_units_by_the_jacobian_only(units, mode_compute):
    """White noise with unknown mean and standard deviation under flat priors. The mode is
    the sample mean and standard deviation s, the Hessian there diag(T / s^2, 2 T / s^2), so
    the Laplace value has a closed form. The posterior of the second parameter has standard
    deviation s / sqrt(2 T): 1e-4 is a small step for data in percent and seven of these for
    data in units of 1e-4."""
    n = 60
    y = units * (0.4 + 1.1 * np.random.default_rng(3).standard_normal(n))
    data = pd.DataFrame({"y": y})
    mean, sd = float(y.mean()), float(y.std())
    priors = {"mu": UniformPrior(-3.0 * units, 3.0 * units), "sd": UniformPrior(0.0, 5.0 * units)}
    log_post = (-0.5 * n * (math.log(2.0 * math.pi * sd ** 2) + 1.0)
                - math.log(6.0 * units) - math.log(5.0 * units))
    laplace = log_post + math.log(2.0 * math.pi) - 0.5 * math.log(2.0 * n ** 2 / sd ** 4)

    def observation_eq(params):
        return StateSpaceModel(T=np.zeros((1, 1)), Z=np.eye(1), Q=np.eye(1) * params["sd"] ** 2,
                               H=np.zeros((1, 1)), d=np.array([params["mu"]]))

    start = {"mu": mean, "sd": sd} if mode_compute == "none" else {"mu": 0.5 * units, "sd": units}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        res = estimate_dsge(data, observation_eq=observation_eq, priors=priors,
                            observed_vars=["y"], initial_params=start, n_draws=60, n_chains=1,
                            burn_in=20, mode_compute=mode_compute)
        value = res.log_mdd("laplace")
    assert res.mode_hessian_kind == "hessian"
    # The search stops within a few thousandths of a standard deviation of the mode.
    exact = mode_compute == "none"
    assert value == pytest.approx(laplace, abs=1e-4 if exact else 5e-3)
    np.testing.assert_allclose(np.diag(res.mode_hessian_inv), [sd ** 2 / n, sd ** 2 / (2 * n)],
                               rtol=1e-4 if exact else 2e-2)


def test_draws_the_model_cannot_solve_are_counted_and_reported():
    """Every evaluation the model refuses is counted here independently, by the model."""
    data = _data()
    mean, cov, _ = _exact(data)
    cut = mean[0] + 0.5 * math.sqrt(cov[0, 0])
    refused = []

    def no_solution_above_the_cut(params):
        if params["mu1"] > cut:
            refused.append(params["mu1"])
            raise np.linalg.LinAlgError("indeterminate")
        return _observation_eq(params)

    with pytest.warns(UserWarning, match=r"had no likelihood.*LinAlgError: indeterminate"):
        res = _quiet_fit(data, mean, observation_eq=no_solution_above_the_cut,
                         mode_compute="none", n_draws=400, burn_in=100, n_chains=2)
    assert res.invalid_evaluations == len(refused) > 50
    assert res.outside_support == 0
    assert res.n_evaluations >= 2 * 500
    assert res.draws[:, :, 0].max() <= cut


def test_a_draw_with_a_singular_filter_has_no_likelihood_in_any_units():
    """With a shock standard deviation of zero the model says y = 0, so data that move have
    density zero there. The filter's regularised value used to stand for it, and for data in
    small units that value is an ordinary number."""
    from puremacro.dsge.estimate import _make_neg_log_posterior

    def observation_eq(params):
        return StateSpaceModel(T=np.zeros((1, 1)), Z=np.eye(1),
                               Q=np.eye(1) * params["sd"] ** 2, H=np.zeros((1, 1)))

    for units in (1.0, 1e-5):
        y = units * np.random.default_rng(3).standard_normal((40, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            target = _make_neg_log_posterior(
                y, observation_eq, {"sd": UniformPrior(0.0, 5.0 * units)}, ("sd",), None)
            assert target(np.array([0.0])) == math.inf
            assert np.isfinite(target(np.array([units])))


def test_a_start_drowned_in_the_diffuse_prior_does_not_rule_out_the_draw():
    """A random walk seen twice with a measurement error of 1e-5: under the diffuse prior
    1e6 of a unit root the first innovation covariance is singular to rounding, the others
    are not, and the draw keeps its likelihood. The reference is the joint density of the
    data given the first observation, which is free of that prior."""
    from puremacro.dsge.estimate import _make_neg_log_posterior

    n, step, noise = 40, 1e-3, 1e-5
    rng = np.random.default_rng(0)
    x = np.cumsum(step * rng.standard_normal(n))
    y = np.column_stack([x, x]) + noise * rng.standard_normal((n, 2))

    def observation_eq(params):
        return StateSpaceModel(T=np.eye(1), Z=np.ones((2, 1)), Q=np.eye(1) * params["sd"] ** 2,
                               H=noise ** 2 * np.eye(2))

    target = _make_neg_log_posterior(
        y, observation_eq, {"sd": UniformPrior(0.0, 1.0)}, ("sd",), None)
    with pytest.warns(UserWarning, match="singular in 1 of 40 periods"):
        ratio = target(np.array([2e-3])) - target(np.array([1e-3]))

    def exact(sd):
        # Changes from y_1[0]: the walk from t = 0 on, plus the two sets of errors.
        t = np.arange(n)
        walk = sd ** 2 * np.minimum.outer(t, t)
        cov = np.kron(walk, np.ones((2, 2))) + noise ** 2 * (np.eye(2 * n) + 1.0)
        z = y.ravel() - y[0, 0]
        return multivariate_normal(np.zeros(2 * n - 1), cov[1:, 1:]).logpdf(z[1:])

    assert ratio == pytest.approx(exact(1e-3) - exact(2e-3), abs=0.05)


def test_a_fully_solvable_prior_is_not_reported():
    data = _data()
    mean, _, _ = _exact(data)
    priors = _priors() | {"mu1": NormalPrior(0.0, 1.5, ub=mean[0] + 0.05)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        res = _fit(data, mean, priors=priors, mode_compute="none")
    assert res.invalid_evaluations == 0
    assert res.outside_support > 0          # proposals above the bound of mu1


def _assert_no_shared_chain(first, second):
    for a in first:
        for b in second:
            assert not np.any(a == b)


def test_consecutive_master_seeds_share_no_metropolis_chain():
    data = _data()
    _assert_no_shared_chain(*(
        _quiet_fit(data, [1.0, 1.0], n_chains=3, seed=seed).draws for seed in (0, 1)))


def test_consecutive_master_seeds_share_no_nuts_chain():
    from puremacro.dsge import nuts_sample

    def target(theta):
        return -0.5 * float(theta @ theta), -theta

    _assert_no_shared_chain(*(
        nuts_sample(target, np.zeros((3, 1)), n_draws=50, n_chains=3, warmup=20, seed=seed).draws
        for seed in (0, 1)))


def test_chain_seeds_give_the_stream_of_each_chain():
    """chain_seeds=[seed + c ...] is the rule of 7.1.1, under which chains repeat."""
    data = _data()
    a = _quiet_fit(data, [1.0, 1.0], n_chains=2, chain_seeds=[0, 1]).draws
    b = _quiet_fit(data, [1.0, 1.0], n_chains=2, chain_seeds=[1, 2]).draws
    np.testing.assert_array_equal(a[1], b[0])
    assert not np.any(a[0] == b[0])
    with pytest.raises(ValueError, match="one seed per chain"):
        _fit(data, [1.0, 1.0], n_chains=2, chain_seeds=[0])


@pytest.mark.slow
@pytest.mark.parametrize("method, n_draws", [("kalman", 20_000), ("nuts", 2_500)])
def test_posterior_moments_and_tails_match_the_conjugate_posterior(method, n_draws):
    """Mean, variance, covariance and 5 percent tails against the exact Gaussian."""
    data = _data()
    mean, cov, _ = _exact(data)
    prec = np.linalg.inv(cov)
    # The exact score keeps the NUTS case affordable; only that method reads it.
    res = _fit(data, [2.0, 2.0], method=method, n_draws=n_draws, n_chains=4, burn_in=500,
               grad_log_post_fn=lambda theta: -prec @ (theta - mean))
    z = (res.draws - mean) / np.sqrt(np.diag(cov))
    checks = {
        "mean": (z, 0.0),
        "variance": (z ** 2, 1.0),
        "tails": ((np.abs(z) > 1.959964).astype(float), 0.05),
    }
    for name, (values, exact) in checks.items():
        for i in range(2):
            v = values[:, :, i]
            se = v.std() / math.sqrt(multichain_ess(v))
            assert abs(v.mean() - exact) < 4.0 * se, (name, i, v.mean(), se)
            if name == "variance":
                assert se < 0.03
