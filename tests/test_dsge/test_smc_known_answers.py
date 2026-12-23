"""The two tempered SMC samplers against a target with a closed-form answer.

The likelihood is Gaussian in each parameter with standard deviation ``_SD`` around
``_CENTRE`` and the priors are standard normal, so for each parameter

    integral = N(centre; 0, 1 + sd^2) * sqrt(2 pi) * sd,
    posterior = N(centre / (1 + sd^2), sd^2 / (1 + sd^2)).

A likelihood that is zero for ``a > cut`` multiplies the evidence by the posterior
probability of ``a <= cut`` and truncates the posterior there.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.stats import norm, truncnorm

from puremacro.dsge._smc_common import ancestor_weights, effective_ancestors, evidence_variance
from puremacro.dsge.klein import BlanchardKahnError
from puremacro.dsge.priors import NormalPrior
from puremacro.dsge.smc import smc_estimate
from puremacro.inference.smc import AdaptiveTemperingSchedule, smc_sample

_CENTRE = np.array([1.0, -0.5])
_SD = np.array([0.1, 0.1])
_PRIORS = {"a": NormalPrior(0.0, 1.0), "b": NormalPrior(0.0, 1.0)}
_POST_MEAN = _CENTRE / (1.0 + _SD ** 2)
_POST_SD = _SD / np.sqrt(1.0 + _SD ** 2)
_LOG_EVIDENCE = float(np.sum(norm.logpdf(_CENTRE, 0.0, np.sqrt(1.0 + _SD ** 2))
                             + 0.5 * math.log(2.0 * math.pi) + np.log(_SD)))


def _loglik(params):
    a, b = (params["a"], params["b"]) if isinstance(params, dict) else params
    return -0.5 * (((a - 1.0) / 0.1) ** 2 + ((b + 0.5) / 0.1) ** 2)


def _loglik_and_grad(theta):
    return float(_loglik(theta)), -(theta - _CENTRE) / _SD ** 2


def _runs(sampler, seeds, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*initial draws.*")
        return [sampler(seed=s, **kwargs) for s in seeds]


def _estimate(seed, **kwargs):
    return smc_estimate(_loglik, _PRIORS, seed=seed, **kwargs)


def _sample(seed, **kwargs):
    return smc_sample(_loglik_and_grad, _PRIORS, seed=seed, **kwargs)


def _evidence(res):
    return res.mdd if hasattr(res, "mdd") else res.log_mdd


# ---------------------------------------------------------------------------
# Standard error of the evidence
# ---------------------------------------------------------------------------

def test_evidence_variance_is_the_importance_sampling_variance_without_resampling():
    """With every particle its own ancestor the estimator must be the textbook one,
    var(w) / (n mean(w)^2), with the unbiased sample variance."""
    w = np.random.default_rng(0).lognormal(size=200)
    descended = ancestor_weights(w, np.arange(200))
    assert evidence_variance(descended) == pytest.approx(
        np.var(w, ddof=1) / (200 * w.mean() ** 2), rel=1e-12)
    assert effective_ancestors(descended) == pytest.approx(w.sum() ** 2 / (w ** 2).sum())
    # One surviving ancestor: the relative variance reaches its ceiling of one.
    assert evidence_variance(ancestor_weights(w, np.zeros(200, dtype=int))) == pytest.approx(1.0)


def _check_standard_error(runs, factor=1.6):
    actual = np.std([_evidence(r) for r in runs], ddof=1)
    reported = math.sqrt(np.mean([r.mdd_se ** 2 for r in runs]))
    old = math.sqrt(np.mean([r.mdd_se_iid ** 2 for r in runs]))
    assert actual / factor < reported < actual * factor, (actual, reported)
    assert old < actual / factor, (actual, old)


def test_reported_evidence_error_matches_the_spread_across_seeds():
    """The spread across independent seeds is what the standard error is for. The formula
    for independent particles gives about a third of it here."""
    runs = _runs(_estimate, range(24), n_particles=120, n_stages=20, adaptive_tempering=False)
    _check_standard_error(runs)
    errors = np.array([_evidence(r) for r in runs]) - _LOG_EVIDENCE
    assert abs(np.mean(np.expm1(errors))) < 4.0 * np.std(np.exp(errors)) / math.sqrt(24)


@pytest.mark.slow
@pytest.mark.parametrize("sampler, kwargs", [
    (_estimate, dict(n_particles=500, n_stages=50)),
    (_estimate, dict(n_particles=500, n_stages=50, adaptive_tempering=False)),
    (_sample, dict(n_particles=600, mutation="rw", step_size_init=1.4)),
])
def test_reported_evidence_error_across_configurations(sampler, kwargs):
    _check_standard_error(_runs(sampler, range(100, 130), **kwargs), factor=1.45)


def test_a_collapsed_genealogy_is_reported():
    """Tiny Langevin steps leave the resampled copies where they are, so the cloud
    descends from a handful of prior draws and the evidence is not reliable."""
    with pytest.warns(UserWarning, match=r"smc_sample: .*initial draws.*step_size_init"):
        res = _sample(0, n_particles=200, mutation="mala", step_size_init=0.01, n_steps=1)
    assert res.effective_ancestors < 5.0
    assert res.mdd_se > 0.4 > res.mdd_se_iid


# ---------------------------------------------------------------------------
# Posterior moments, tails and evidence
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("sampler, kwargs", [
    (_estimate, dict(n_particles=1_000, n_stages=40, n_steps=3)),
    (_estimate, dict(n_particles=1_000, n_stages=40, n_steps=3, adaptive_tempering=False)),
    (_sample, dict(n_particles=1_000, mutation="rw", step_size_init=1.6, n_steps=4)),
    (_sample, dict(n_particles=1_000, mutation="mala", step_size_init=1.2, n_steps=4)),
    (_sample, dict(n_particles=1_000, mutation="hmc", step_size_init=0.3)),
])
def test_posterior_and_evidence_match_the_closed_form(sampler, kwargs):
    """Seeds are independent, so their spread gives the Monte Carlo error directly."""
    stats = {"mean": [], "variance": [], "tails": [], "evidence": []}
    for res in _runs(sampler, range(16), **kwargs):
        w = res.weights / res.weights.sum()
        z = (res.particles - _POST_MEAN) / _POST_SD
        stats["mean"].append(w @ z)
        stats["variance"].append(w @ z ** 2 - 1.0)
        stats["tails"].append(w @ (np.abs(z) > norm.ppf(0.975)) - 0.05)
        stats["evidence"].append([math.expm1(_evidence(res) - _LOG_EVIDENCE)])
    for name, values in stats.items():
        v = np.array(values)
        se = v.std(axis=0, ddof=1) / math.sqrt(len(v))
        assert np.all(np.abs(v.mean(axis=0)) < 4.0 * se), (name, v.mean(axis=0), se)
        if name == "variance":
            assert np.all(se < 0.025)


@pytest.mark.parametrize("sampler", ["estimate", "sample"])
def test_a_region_without_a_solution_truncates_the_posterior(sampler):
    """The three ways a likelihood says "no solution" are the same draw to both samplers.
    smc_sample used to abort on the first exception."""
    cut = 0.95
    failures = [ValueError("no stable solution"),
                BlanchardKahnError("indeterminacy", 1, 2, np.array([0.5, 1.2]))]
    calls = [0]

    def loglik(params):
        a = params["a"] if isinstance(params, dict) else params[0]
        if a > cut:
            calls[0] += 1
            if calls[0] % 3 == 2:
                return float("nan")
            raise failures[calls[0] % 3]
        return _loglik(params)

    with pytest.warns(UserWarning, match="draws from the prior .* have no finite likelihood"):
        if sampler == "estimate":
            res = smc_estimate(loglik, _PRIORS, n_particles=800, n_stages=20, n_steps=2,
                               adaptive_tempering=False, seed=1)
        else:
            res = smc_sample(lambda th: (loglik(th), -(th - _CENTRE) / _SD ** 2), _PRIORS,
                             n_particles=800, mutation="hmc", step_size_init=0.3, seed=1)
    below = norm.cdf(cut, _POST_MEAN[0], _POST_SD[0])
    assert _evidence(res) == pytest.approx(_LOG_EVIDENCE + math.log(below), abs=4.0 * res.mdd_se)
    assert res.mdd_se < 0.25
    exact = truncnorm(-np.inf, (cut - _POST_MEAN[0]) / _POST_SD[0], _POST_MEAN[0], _POST_SD[0])
    w = res.weights / res.weights.sum()
    assert w @ res.particles[:, 0] == pytest.approx(exact.mean(), abs=0.3 * exact.std())
    assert res.particles[:, 0].max() <= cut
    assert res.invalid_evaluations == calls[0]
    assert res.n_evaluations > res.invalid_evaluations


# ---------------------------------------------------------------------------
# Defects of the likelihood are not infeasible draws
# ---------------------------------------------------------------------------

def _not_written_yet(params):
    raise NotImplementedError("the likelihood")


@pytest.mark.parametrize("defect, expected", [
    (lambda p: undefined_name, NameError),                             # noqa: F821
    (lambda p: p.no_such_method(), AttributeError),
    (lambda p: p["A"], TypeError),                 # neither a key nor an array index
    (_not_written_yet, NotImplementedError),
])
def test_a_defective_likelihood_raises(defect, expected):
    """It used to return the prior with an evidence of -700 per stage and no warning."""
    with pytest.raises(expected):
        smc_estimate(defect, _PRIORS, n_particles=50, n_stages=5, seed=0)


def test_a_root_finder_that_does_not_converge_marks_an_infeasible_draw():
    """scipy.optimize.newton raises a plain RuntimeError. The draw is counted, not fatal, as
    for the ``ValueError`` of a model without a stable solution."""
    from scipy.optimize import newton

    failed = [0]

    def loglik(p):
        if p["a"] > 0.9:
            failed[0] += 1
            newton(lambda x: x ** 2 + 1.0, 1.0)            # no real root
        return _loglik(p)

    res = smc_estimate(loglik, _PRIORS, n_particles=100, n_stages=5, seed=0)
    assert res.invalid_evaluations == failed[0] > 0


def test_a_defect_met_later_raises_too():
    def loglik(p):
        if p["a"] > 0.9:
            raise KeyError("sigma")
        return _loglik(p)

    with pytest.raises(KeyError, match="sigma"):
        smc_estimate(loglik, _PRIORS, n_particles=100, n_stages=5, seed=0)


@pytest.mark.parametrize("run", [
    lambda f: smc_estimate(f, _PRIORS, n_particles=50, n_stages=5, seed=0),
    lambda f: smc_sample(lambda th: (f(th), np.zeros(2)), _PRIORS, n_particles=50, seed=0),
])
def test_a_likelihood_that_never_evaluates_raises(run):
    def never(params):
        raise np.linalg.LinAlgError("singular everywhere")

    with pytest.raises(RuntimeError, match="none of the 50 draws.*singular everywhere"):
        run(never)


def test_an_infeasible_first_draw_does_not_settle_the_calling_convention():
    """An array likelihood whose first prior draw is infeasible is still read as one."""
    seen = []

    def loglik(theta):
        value = float(theta @ np.ones(2))          # a dict raises TypeError here
        seen.append(value)
        if len(seen) == 1:
            raise ValueError("no stable solution")
        return _loglik(theta)

    res = smc_estimate(loglik, _PRIORS, n_particles=100, n_stages=10, seed=0)
    assert res.invalid_evaluations == 1


def test_a_schedule_that_cannot_reach_the_posterior_raises():
    class Stalled(AdaptiveTemperingSchedule):
        def next_phi(self, phi_curr, loglik_particles, weights, stage_idx):
            return phi_curr + 1e-3

    with pytest.raises(RuntimeError, match="max_stages"):
        _sample(0, n_particles=30, mutation="rw", schedule=Stalled(max_stages=5))
