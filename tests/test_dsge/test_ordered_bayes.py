"""Independent ordered posterior checks with the authors' observed inflation."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, roots_hermitenorm, roots_jacobi
from scipy.stats import beta, gamma, invgamma, multivariate_normal, norm

from puremacro.dsge import (
    ModCompatibilityError, ModExecutionError, OrderedPosteriorResult, inspect_mod, load_mod,
)
from puremacro.dsge.sw07_data import load_sw07_data

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/dynare_inflation_posterior"
SOURCE = FIXTURE / "inflation.mod"
TEXT = SOURCE.read_text()
RHO = "rho,.55,beta_pdf,.60,.15;"
MU = "mu,.7,normal_pdf,.70,.30;"
SE = "stderr e,.4,inv_gamma_pdf,.30,.15;"
MU_ONLY = TEXT.replace(RHO, "").replace(SE, "")


@pytest.fixture(scope="module")
def data():
    return load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")


def run(program, data):
    model = load_mod(program, command_mode="ordered")
    return model.execute_mod_commands(ordered=True, data=data).estimation


@pytest.fixture(scope="module")
def fit(data):
    before = data.copy()
    report = inspect_mod(SOURCE, ordered=True, data=data)
    assert report.exit_code == 0
    model = load_mod(SOURCE, command_mode="ordered")
    params = model._params.copy()
    results = model.execute_mod_commands(ordered=True, data=data)
    pd.testing.assert_frame_equal(before, data)
    assert model._params == params
    result = results.estimation
    assert "Laplace log marginal likelihood" in results.summary()
    assert isinstance(result, OrderedPosteriorResult)
    assert results.invocations[-1].input_fingerprint == result.metadata["input_fingerprint"]
    return result


def test_dynare_posterior_numerical_reference(fit):
    ref = json.loads((FIXTURE / "reference.json").read_text())
    for key, path in [
        ("model", SOURCE),
        ("data", ROOT / "puremacro/dsge/_sw07_usmodel_data.csv"),
        ("exporter", ROOT / "tools/reference_validation/export_dynare_posterior.py"),
    ]:
        assert sha256(path.read_bytes()).hexdigest() == ref[key + "_sha256"]
    assert ref["model_sha256"] in fit.metadata["source_hashes"].values()
    assert sha256(SOURCE.read_bytes().replace(
        b"estimation(", b"estimation(datafile=historical,"
    )).hexdigest() == ref["program_sha256"]
    assert fit.metadata["first_observation"] == ref["sample_first"]
    assert fit.metadata["first_scored"] == ref["score_first"]
    assert fit.metadata["last_observation"] == ref["last"]
    assert fit.metadata["identification"] == "untested"
    assert fit.metadata["score_rank"] == 3
    assert fit.metadata["scaled_gradient_norm"] < 1e-5
    assert fit.metadata["curvature_relative_change"] < 1e-4
    assert fit.metadata["support_distance_sd"] > 3
    assert fit.optimized and not fit.parameters.at_bound.any()
    assert "Laplace" in fit.summary() and "112 scored" in fit.summary()
    assert fit.log_joint > fit.initial_log_likelihood + fit.initial_log_prior
    assert fit.log_joint == pytest.approx(ref["log_joint"], abs=1e-6)
    assert fit.laplace_log_marginal_likelihood == pytest.approx(
        ref["laplace_log_marginal_likelihood"], abs=1e-4
    )
    names = ["SE_e" if key == "stderr e" else key for key in ref["curvature_order"]]
    np.testing.assert_allclose(
        fit.estimates[names], [ref["estimates"][key] for key in ref["curvature_order"]],
        rtol=0, atol=3e-5,
    )
    np.testing.assert_allclose(fit.curvature.loc[names, names], ref["curvature"], rtol=.001)
    np.testing.assert_allclose(fit.curvature @ fit.local_covariance, np.eye(3), atol=1e-11)
    np.testing.assert_allclose(fit.parameters.local_sd, np.sqrt(np.diag(fit.local_covariance)))


def _scale_parameters():
    # Match E[sigma] and E[sigma^2] for the prior on sigma, independently
    # of the Dynare prior parser. sigma^2 has shape nu/2 and scale s/2.
    def gap(nu):
        return (.5 * np.log((nu-2)*.1125/2) + gammaln((nu-1)/2)
                - gammaln(nu/2) - np.log(.30))

    nu = brentq(gap, 2.001, 20)
    return nu, (nu-2)*.1125


def test_posterior_uses_normalized_level_priors_once(fit, data):
    nu, s = _scale_parameters()
    a, b = 5.8, 58 / 15
    for vector, lp in [(fit.parameters.initial, fit.initial_log_prior), (fit.estimates, fit.log_prior)]:
        rho, mu, sigma = vector.to_numpy()
        exact = (norm.logpdf(mu, .70, .30) + beta.logpdf(rho, a, b)
                 + invgamma.logpdf(sigma**2, nu/2, scale=s/2) + np.log(2*sigma))
        assert lp == pytest.approx(exact, abs=1e-10)
    y = data.infl.to_numpy()[40:]
    rho, mu, sigma = fit.estimates.to_numpy()
    means = rho * y[3:-1] + (1 - rho) * mu
    np.testing.assert_allclose(fit.log_scores, norm.logpdf(y[4:], means, sigma), atol=1e-9)
    np.testing.assert_allclose(fit.forecasts.infl.iloc[4:], means, atol=1e-10)


def test_closed_form_normal_mode_and_integrated_density(data):
    # Fix rho and sigma. Differencing leaves z_t=(1-rho)*mu+e_t.
    fit = run(MU_ONLY.replace("mu,.7,normal_pdf", "mu,normal_pdf"), data)
    rho, sigma, mean, std = .55, .4, .70, .30
    y = data.infl.to_numpy()[40:]
    z = y[4:] - rho * y[3:-1]
    n, c = len(z), 1 - rho
    variance = 1 / (1 / std**2 + n * c**2 / sigma**2)
    mode = variance * (mean / std**2 + c * z.sum() / sigma**2)
    marginal = multivariate_normal.logpdf(
        z, mean=np.full(n, c * mean), cov=sigma**2 * np.eye(n) + c**2 * std**2
    )
    assert fit.parameters.loc["mu", "initial"] == mean
    assert fit.estimates["mu"] == pytest.approx(mode, abs=2e-7)
    assert fit.local_covariance.loc["mu", "mu"] == pytest.approx(variance, rel=2e-6)
    assert fit.laplace_log_marginal_likelihood == pytest.approx(marginal, abs=1e-6)
    assert fit.metadata["support_distance_sd"] is None


def test_laplace_approximation_error_against_deterministic_quadrature(fit, data):
    # Integrate out sigma^2 analytically and average the remaining likelihood
    # with independent quadrature rules for the beta and normal densities.
    nu, s = _scale_parameters()
    y = data.infl.to_numpy()[40:]
    n = len(y) - 4

    def integrate(order):
        r, wr = roots_jacobi(order, 58 / 15 - 1, 5.8 - 1)
        m, wm = roots_hermitenorm(order)
        rho, mu = (r[:, None] + 1) / 2, .70 + .30*m
        residual = y[4:, None, None] - rho * y[3:-1, None, None] - (1-rho)*mu
        q = (residual**2).sum(axis=0)
        density = (gammaln((nu+n)/2) - gammaln(nu/2) - n * np.log(np.pi)/2
                   + nu * np.log(s)/2 - (nu+n) * np.log(s+q)/2)
        weights = (wr/wr.sum())[:, None] * (wm/wm.sum())
        return logsumexp(density, b=weights)

    reference = integrate(128)
    assert integrate(96) == pytest.approx(reference, abs=1e-8)
    assert reference == pytest.approx(-17.58436899716937, abs=1e-8)
    assert .030 < reference - fit.laplace_log_marginal_likelihood < .031


def test_gamma_and_prior_mean_start_for_shock_scale(data):
    text = TEXT.replace(RHO, "").replace(MU, "").replace(SE, "stderr e,gamma_pdf,.30,.10;")
    fit = run(text, data)
    assert fit.parameters.loc["SE_e", "initial"] == .30
    assert fit.log_prior == pytest.approx(gamma.logpdf(fit.estimates.SE_e, a=9, scale=1/30))


def test_prior_regularization_does_not_hide_rank_deficiency(data):
    src = MU_ONLY.replace("parameters rho mu;", "parameters rho mu shift; shift=.1;")
    src = src.replace("(1-rho)*mu", "(1-rho)*(mu+shift)")
    src = src.replace(MU, MU + " shift,.1,normal_pdf,.1,.3;")
    with pytest.warns(UserWarning, match="Rank-deficient"):
        fit = run(src, data)
    assert fit.metadata["score_rank"] == 1
    assert fit.metadata["score_sensitivity"]["status"] == "rank_deficient"
    assert fit.laplace_log_marginal_likelihood is None
    assert fit.convergence["status"] == "not_sampled"
    assert "rank deficient" in fit.summary()
    assert fit.metadata["identification"] == "untested"
    assert np.all(np.linalg.eigvalsh(fit.curvature) > 0)


@pytest.mark.parametrize("before,after", [
    (RHO, "rho,.55;"),
    (RHO, "rho,.55,.1,.9,beta_pdf,.6,.15;"),
    (RHO, "rho,.55,beta_pdf,.60,.15,0,1;"),
    (RHO, "rho,.55,beta_pdf,.60,.15,,,1;"),
    (RHO, "rho,1,beta_pdf,.60,.15;"),
    (RHO, "rho,-.01,beta_pdf,.60,.15;"),
    (RHO, "rho,.3,beta_pdf,.30,.25;"),
    (RHO, "rho,.3,beta_pdf,.30,.9;"),
    (SE, "stderr e,.4,normal_pdf,.3,.1;"),
    (SE, "stderr e,.4,inv_gamma2_pdf,.3,.1;"),
    (SE, "stderr e,.4,inv_gamma_pdf,.3,;"),
    (SE, "stderr e,.4,gamma_pdf,.1,.2;"),
    (MU, "mu,.7,normal_pdf,.7,0;"),
    (MU, "mu,.7,normal_pdf,.7,nan;"),
    (MU, "mu,.7,normal_pdf,.7,Inf;"),
    (MU, "mu,.7,normal_pdf,.7;"),
    (MU, "mu,.7,uniform_pdf,.7,.3;"),
    ("mode_compute=8", "mode_compute=0"),
    ("cova_compute=1", "cova_compute=0"),
    ("mh_replic=0", "mh_replic=20.5"),
    ("cova_compute=1", "cova_compute"),
])
def test_invalid_prior_program_refused_at_inspection(data, before, after):
    text = TEXT.replace(before, after)
    assert text != TEXT
    assert inspect_mod(text, ordered=True, data=data).exit_code != 0
    with pytest.raises(ModCompatibilityError):
        load_mod(text, command_mode="ordered")


def test_refuse_likelihood_command_with_unimplemented_covariance_request(data):
    text = MU_ONLY.replace(MU, "mu,.7,-1,3;")
    assert inspect_mod(text, ordered=True, data=data).exit_code != 0


def test_excess_prior_boundary_mass_preserves_failure(data):
    src = TEXT.replace(MU, "").replace(SE, "").replace("nobs=116", "nobs=6")
    with pytest.raises(ModExecutionError, match="prior support boundary") as failure:
        run(src, data)
    assert failure.value.results.estimation is None
    assert failure.value.results.invocations[-1].status == "failed"


def test_measurement_scale_scores_match_full_gaussian_conditioning(data):
    from scipy.linalg import toeplitz

    text = TEXT.replace(SE, "stderr infl,.2,inv_gamma1_pdf,.20,.05;")
    fit = run(text, data)
    y = data.infl.to_numpy()[40:]
    rho, mu, error = fit.estimates.to_numpy()
    assert list(fit.estimates.index) == ["rho", "mu", "ME_infl"]
    cov = (.4**2 / (1 - rho**2) * toeplitz(rho**np.arange(len(y)))
           + error**2 * np.eye(len(y)))
    means = np.full(len(y), mu)
    full = multivariate_normal.logpdf(y, mean=means, cov=cov)
    prefix = multivariate_normal.logpdf(y[:4], mean=means[:4], cov=cov[:4, :4])
    assert fit.log_likelihood == pytest.approx(full - prefix, abs=1e-9)


@pytest.mark.parametrize("defect,message", [
    ("singular", "positive definite"),
    ("drift", "step halving"),
    ("gradient", "gradient"),
])
def test_corrupted_local_diagnostics_never_produce_evidence(monkeypatch, data, defect, message):
    from puremacro.dsge import _ordered_posterior as posterior

    original = posterior._derivatives
    calls = 0

    def corrupt(*args):
        nonlocal calls
        calls += 1
        grad, curvature = original(*args)
        if defect == "singular":
            curvature[0, 0] = 0.
        elif defect == "drift" and calls == 1:
            curvature[0, 0] *= 1.1
        elif defect == "gradient":
            grad[0] += 1.
        return grad, curvature

    monkeypatch.setattr(posterior, "_derivatives", corrupt)
    with pytest.raises(ModExecutionError, match=message) as failure:
        run(MU_ONLY, data)
    assert failure.value.results.estimation is None
