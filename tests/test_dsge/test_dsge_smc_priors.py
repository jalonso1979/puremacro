"""Regression tests for puremacro.dsge.smc prior particle sampling and truncation."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from puremacro.dsge.priors import (
    BetaPrior,
    GammaPrior,
    InvGammaPrior,
    NormalPrior,
    Prior,
    UniformPrior,
    WeibullPrior,
    ensure_prior,
    log_prior,
)
from puremacro.dsge.smc import _draw_prior_particles, smc_estimate


def test_draw_prior_particles_all_families_strict_support_and_finite_log_prior() -> None:
    """Every initial particle from _draw_prior_particles lies strictly inside support with finite log_prior."""
    priors = {
        "norm_trunc": NormalPrior(mean=-4.0, std=1.0, lb=0.0, ub=4.0),
        "beta_plain": BetaPrior(mean=0.5, std=0.1, lb=0.4, ub=0.6),
        "beta_gen": BetaPrior(mean=0.5, std=0.4, shift=-1.0, scale=3.0, lb=-0.5, ub=1.5),
        "gamma_shift": GammaPrior(mean=1.5, std=0.6, shift=0.2, lb=0.8, ub=2.5),
        "ig_type1": InvGammaPrior(mean=0.1, std=2.0, lb=0.05, ub=0.5),
        "ig_type2": InvGammaPrior(s=0.5, nu=5.0, kind="type2", lb=0.05, ub=1.8),
        "weib_obj": WeibullPrior(mean=1.2, std=0.4, shift=0.1, lb=0.4, ub=2.2),
        "unif_obj": UniformPrior(lb=-0.75, ub=1.25),
    }
    rng = np.random.default_rng(2026)
    particles, names = _draw_prior_particles(priors, 2048, rng)
    assert names == tuple(priors.keys())
    assert particles.shape == (2048, len(priors))

    for j, name in enumerate(names):
        pr = priors[name]
        col = particles[:, j]
        assert np.sum(col == pr.lb) == 0
        assert np.sum(col == pr.ub) == 0
        assert np.all((col > pr.lb) & (col < pr.ub))
        assert np.all(np.isfinite(pr.logpdf(col)))

    for row in particles[:256]:
        par_dict = {nm: float(row[j]) for j, nm in enumerate(names)}
        assert math.isfinite(log_prior(par_dict, priors))


def test_draw_prior_particles_dict_specs_and_truncated_normal_distribution() -> None:
    """Dict specs use priors.py parameterization rules and exact truncated-normal distribution."""
    rng = np.random.default_rng(123)
    dict_priors = {
        "ig_mean_std": {"dist": "invgamma", "mean": 2.0, "std": 0.5},
        "ig_alias": {"dist": "inv_gamma", "mean": 1.5, "std": 0.4},
        "weib_ms": {"dist": "weibull", "mean": 1.2, "std": 0.4},
        "weib_ss": {"dist": "weibull", "shape": 2.5, "scale": 1.0, "shift": 0.3},
        "tn_half": {"dist": "normal", "mean": 0.0, "std": 1.0, "lb": 0.0, "ub": math.inf},
        "unif_ms": {"dist": "uniform", "mean": 0.5, "std": 0.1},
    }
    particles, names = _draw_prior_particles(dict_priors, 4096, rng)

    assert abs(float(np.mean(particles[:, 0])) - 2.0) < 0.08
    assert abs(float(np.mean(particles[:, 1])) - 1.5) < 0.08
    assert np.all(particles[:, 2] > 0.0)
    assert abs(float(np.mean(particles[:, 2])) - 1.2) < 0.06
    assert np.all(particles[:, 3] > 0.3)

    # Half-normal KS test confirms exact truncated sampling without boundary clipping
    tn_draws = particles[:, 4]
    assert np.sum(tn_draws == 0.0) == 0
    assert np.all(tn_draws > 0.0)
    ks_res = stats.kstest(tn_draws, lambda x: 2.0 * stats.norm.cdf(x) - 1.0)
    assert ks_res.pvalue > 0.01

    half_w = math.sqrt(3.0) * 0.1
    assert np.all((particles[:, 5] > 0.5 - half_w) & (particles[:, 5] < 0.5 + half_w))


def test_draw_prior_particles_unknown_distribution_raises_value_error() -> None:
    """Unknown distribution names raise ValueError instead of falling back to Normal."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="unknown distribution"):
        _draw_prior_particles({"x": {"dist": "cauchy", "mean": 0.0, "std": 1.0}}, 32, rng)
    with pytest.raises(ValueError, match="unknown distribution"):
        _draw_prior_particles({"x": Prior("student_t", 0.0, 1.0)}, 32, rng)
    with pytest.raises(ValueError, match="unknown distribution"):
        smc_estimate(
            lambda _p: 0.0,
            {"x": {"dist": "laplace", "mean": 0.0, "std": 1.0}},
            n_particles=20,
            n_stages=2,
            seed=0,
        )


def test_smc_estimate_with_minimal_dict_priors_produces_finite_log_prior() -> None:
    """smc_estimate handles minimal dict specs (without explicit lb/ub) cleanly and keeps finite log_prior."""
    priors = {
        "sig": {"dist": "invgamma", "mean": 1.5, "std": 0.4},
        "w": {"dist": "weibull", "mean": 1.2, "std": 0.4},
    }
    parsed = {k: ensure_prior(v) for k, v in priors.items()}
    res = smc_estimate(
        lambda p: -0.5 * ((p["sig"] - 1.4) ** 2 + (p["w"] - 1.1) ** 2),
        priors,
        n_particles=100,
        n_stages=3,
        adaptive_tempering=False,
        seed=42,
    )
    assert np.all(res.particles[:, 0] > 0.0)
    assert np.all(res.particles[:, 1] > 0.0)
    for row in res.particles:
        assert math.isfinite(log_prior({"sig": float(row[0]), "w": float(row[1])}, parsed))


def test_smc_estimate_four_bounded_priors_all_particles_in_strict_support() -> None:
    """End-to-end smc_estimate across bounded InvGamma, Beta, Gamma, and tail TruncNormal stays strictly inside support."""
    priors = {
        "sig": InvGammaPrior(mean=0.1, std=2.0, lb=0.05, ub=0.5),
        "rho": BetaPrior(mean=0.5, std=0.1, lb=0.4, ub=0.6),
        "gam": GammaPrior(mean=1.0, std=0.5, lb=0.8, ub=2.0),
        "tn": NormalPrior(mean=-5.0, std=1.0, lb=0.0, ub=5.0),
    }
    res = smc_estimate(
        lambda _p: 0.0,
        priors,
        n_particles=120,
        n_stages=2,
        adaptive_tempering=False,
        seed=7,
    )
    for j, name in enumerate(res.param_names):
        pr = priors[name]
        col = res.particles[:, j]
        assert np.all((col > pr.lb) & (col < pr.ub))
        assert np.all(np.isfinite(pr.logpdf(col)))
    for row in res.particles:
        par_dict = {nm: float(row[j]) for j, nm in enumerate(res.param_names)}
        assert math.isfinite(log_prior(par_dict, priors))
