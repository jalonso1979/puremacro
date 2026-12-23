"""``var y; stderr s;`` for an observed variable is its measurement error."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal, norm

from puremacro.dsge import inspect_mod, load_mod, read_mod
from puremacro.dsge._estimated_params import EstimatedParamSpec
from puremacro.dsge.build import ModelError, _make_observation_eq

SOURCE = """
var y x z; varexo e u; parameters rho; rho = .8;
model; x = rho*x(-1) + e; y = x + u; z = .5*z(-1) + x + .3*u; end;
varobs y z;
initval; y = 0; x = 0; z = 0; end;
shocks; var e; stderr .5; var u; stderr .2; {error} end;
"""
ERROR = "var y; stderr .3; var z = .04;"

DATA = pd.DataFrame(
    [[-0.802, -1.324], [-0.248, 0.42], [1.136, 0.11], [-0.553, -0.785], [0.749, 1.635],
     [0.273, -1.233], [-0.958, 1.6], [0.203, -1.732], [-0.084, -1.163], [-0.629, -0.488],
     [-0.713, 0.553], [-0.063, -0.589]], columns=["y", "z"])

# Dynare 7.2, calib_smoother(datafile=...) on this file and sample:
# M_.H = diag(.09, .04), oo_.SmoothedShocks.e and oo_.SmoothedMeasurementErrors.y.
DYNARE_E = [-0.044516143043652, 0.874613139941894, -0.137587923751603, -0.58691885311417,
            1.28069904240637, -1.35221003110726, 0.933387812300246, -1.57478460672472,
            0.480030049544956, 0.396145171552102, 0.276940452046052, -0.606369910901392]
DYNARE_ME_Y = [-0.191900169344083, -0.578240418725052, 0.676797220232806, -0.0571258551960471,
               -0.247497631750767, 0.730586001361325, -1.16645884762241, 1.14326021611804,
               0.297209874233258, -0.49448281838969, -0.789613755542191, 0.262312450889557]
# forecast(periods=3), conf_sig .9: oo_.forecast.HPDsup_ME.
DYNARE_BAND_Y = [1.013955873081397, 1.208715626279202, 1.318347873253071]
DYNARE_BAND_Z = [0.891261778672469, 1.392793831328389, 1.751016024870598]


def _models():
    text = SOURCE.format(error=ERROR)
    return {"load_mod": load_mod(text), "read_mod": read_mod(text).solve(),
            "re-solved": load_mod(text).solve(params={"rho": .8})}


@pytest.mark.parametrize("route", ["load_mod", "read_mod", "re-solved"])
def test_smoother_and_forecast_match_dynare(route):
    model = _models()[route]
    smoothed = model.smoother(DATA)
    np.testing.assert_allclose(smoothed.shocks["e"], DYNARE_E, atol=1e-12)
    np.testing.assert_allclose((DATA - smoothed.smoothed_obs)["y"], DYNARE_ME_Y, atol=1e-12)
    band = model.forecast(3).upper
    np.testing.assert_allclose(band["y"], DYNARE_BAND_Y, rtol=1e-10)
    np.testing.assert_allclose(band["z"], DYNARE_BAND_Z, rtol=1e-10)


@pytest.mark.parametrize("variables", [["z", "y"], ["y"], ["y", "z", "x"], ["x", "y"]])
def test_the_band_of_an_observable_does_not_depend_on_what_is_asked_next_to_it(variables):
    model = load_mod(SOURCE.format(error=ERROR))
    band = model.forecast(3, variables=variables).upper
    np.testing.assert_allclose(band["y"], DYNARE_BAND_Y, rtol=1e-10)
    if "x" in variables:
        # x is not observed: Var(x) = .25 (1 + .64 + .64^2), no measurement error.
        np.testing.assert_allclose(
            band["x"], norm.ppf(.95) * .5 * np.sqrt(np.cumsum(.64 ** np.arange(3))), rtol=1e-10)
    # The same for an error given in the call: Var(y_1) = .25 + .04 + .01.
    given = model.forecast(1, variables=variables, measurement_error={"y": .1}).upper
    np.testing.assert_allclose(given["y"], [norm.ppf(.95) * np.sqrt(.3)], rtol=1e-10)


def test_commands_of_the_file_use_it():
    text = SOURCE.format(error=ERROR) + "calib_smoother; shock_decomposition;"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for result in (
            read_mod(text).execute_mod_commands(data=DATA),
            load_mod(text).execute_mod_commands(data=DATA),
            load_mod(text, command_mode="ordered").execute_mod_commands(ordered=True, data=DATA),
        ):
            np.testing.assert_allclose(result.smoother.shocks["e"], DYNARE_E, atol=1e-12)
            decomposition = result.shock_decomposition
            np.testing.assert_allclose(decomposition.smoothed_shocks["e"], DYNARE_E, atol=1e-7)
            # What the shocks do not explain is the smoothed measurement error.
            np.testing.assert_allclose(decomposition.components["y"]["residual"], DYNARE_ME_Y, atol=1e-7)
    assert not any(issue.code == "UNKNOWN_SHOCK" for issue in inspect_mod(text, ordered=True).issues)


def _loglik(error: np.ndarray, rho: float = .8) -> float:
    """Gaussian log density of the stacked sample, from its autocovariances.

    y = x + u and z = sum_j .5^j (x + .3u)(-j), with the moving-average weights
    of (y, z) in (e, u) written out and truncated far beyond their decay.
    """
    n, reach = len(DATA), 400
    weights = np.zeros((reach, 2, 2))
    z = np.zeros(2)
    for k in range(reach):
        x = np.array([rho**k, 0.0])
        u = np.array([0.0, float(k == 0)])
        z = .5 * z + x + .3 * u
        weights[k] = [x + u, z]
    weights = weights * np.array([.5, .2])
    cov = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for j in range(n):
            k = abs(i - j)
            gamma = np.einsum("kiq,kjq->ij", weights[k:], weights[:reach - k])
            cov[2 * i:2 * i + 2, 2 * j:2 * j + 2] = gamma if i >= j else gamma.T
    cov += np.kron(np.eye(n), np.diag(error**2))
    return float(multivariate_normal(np.zeros(2 * n), cov).logpdf(DATA.to_numpy().ravel()))


def test_likelihood_includes_the_calibrated_error():
    model = load_mod(SOURCE.format(error=ERROR))
    np.testing.assert_allclose(model.smoother(DATA).loglik, _loglik(np.array([.3, .2])), rtol=1e-9)
    # Estimation evaluates the same density at other parameter values.
    spec = EstimatedParamSpec(kind="param", target=("rho",), name="rho", prior=None,
                              init=None, lb=-np.inf, ub=np.inf)
    equation = _make_observation_eq(model, (spec,), ["y", "z"])
    from puremacro.dsge.smoother import _initial_condition
    from puremacro.state_space import kalman_filter
    ssm = equation({"rho": .6})
    a0, p0 = _initial_condition(ssm, None, None)
    np.testing.assert_allclose(
        kalman_filter(DATA.to_numpy(), ssm, a0=a0, P0=p0)["loglik"], _loglik(np.array([.3, .2]), .6), rtol=1e-9)


@pytest.mark.parametrize("given,error", [(None, [.3, .2]), ({}, [0.0, 0.0])])
def test_nuts_samples_the_likelihood_the_estimation_asked_for(monkeypatch, given, error):
    import puremacro.dsge.nuts as nuts
    from puremacro.dsge.priors import log_prior

    model = load_mod(SOURCE.format(error=ERROR))
    monkeypatch.setattr(nuts, "nuts_sample", lambda target, **kwargs: target)
    priors = {"rho": {"dist": "normal", "mean": .7, "std": .2, "lb": .1, "ub": .95}}
    target = model.estimate(DATA, priors=priors, initial_params={"rho": .6}, method="nuts",
                            measurement_error=given, n_draws=4, n_chains=1, burn_in=2)
    value, score = target(np.array([.6]))
    exact = [_loglik(np.array(error), .6 + step) + log_prior({"rho": .6 + step}, priors)
             for step in (0.0, 1e-4, -1e-4)]
    np.testing.assert_allclose(value, exact[0], rtol=1e-8)
    np.testing.assert_allclose(score, [(exact[1] - exact[2]) / 2e-4], rtol=1e-4)


def test_score_of_the_calibrated_error():
    from puremacro.dsge._gradients import build_state_space_sensitivities, kalman_score

    model = load_mod(SOURCE.format(error=ERROR))
    sensitivities = build_state_space_sensitivities(model, ["y", "z"], ["stderr_y"])
    np.testing.assert_allclose(sensitivities["stderr_y"].dH, [[2 * .3, 0], [0, 0]])
    _, score = kalman_score(DATA.to_numpy(), sensitivities.state_space, sensitivities)
    numeric = (_loglik(np.array([.3 + 1e-4, .2])) - _loglik(np.array([.3 - 1e-4, .2]))) / 2e-4
    np.testing.assert_allclose(score, [numeric], rtol=1e-5)


def test_an_empty_mapping_recovers_the_error_free_filter():
    model = load_mod(SOURCE.format(error=ERROR))
    plain = load_mod(SOURCE.format(error=""))
    np.testing.assert_allclose(model.smoother(DATA, measurement_error={}).loglik,
                               plain.smoother(DATA).loglik, rtol=1e-12)
    np.testing.assert_allclose(model.smoother(DATA, measurement_error={"y": .1}).loglik,
                               plain.smoother(DATA, measurement_error={"y": .1}).loglik, rtol=1e-12)


def test_particle_filter_starts_from_the_calibrated_error():
    model = load_mod(SOURCE.format(error=ERROR))
    options = dict(n_particles=200, seed=3)
    default = model.particle_filter(DATA, ["y", "z"], **options)
    explicit = model.particle_filter(DATA, ["y", "z"], measurement_error={"y": .3, "z": .2}, **options)
    assert default.log_likelihood == explicit.log_likelihood
    partial = load_mod(SOURCE.format(error="var y; stderr .3;"))
    with pytest.warns(UserWarning, match=r"not of \['z'\]"):
        partial.particle_filter(DATA, ["y", "z"], **options)


@pytest.mark.parametrize("error,message", [
    # Dynare 7.2 refuses the first two as well: "neither an exogenous variable
    # nor an observed endogenous variable" and "Unknown symbol".
    ("var x; stderr .1;", "not observed"),
    ("var typo; stderr .1;", "not a declared variable"),
    ("var y; stderr .3; var z; stderr .2; corr y, z = .5;", "not supported"),
    ("var y, e = .01;", "not supported"),
])
def test_moments_without_a_meaning_here_are_refused(error, message):
    text = SOURCE.format(error=error)
    for reader in (load_mod, read_mod):
        with pytest.raises(ModelError, match=message):
            reader(text)
