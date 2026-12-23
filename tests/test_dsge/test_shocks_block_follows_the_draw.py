"""A parameter used in the ``shocks`` block changes the moments of the shocks when it changes.

``var e; stderr se;`` with ``se`` in ``estimated_params`` kept the calibrated size of the shock at
every draw: the posterior of ``se`` was its prior. The reference is the same model with
``stderr e`` estimated, which writes the standard deviation straight into the covariance.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import load_mod, read_mod
from puremacro.dsge._gradients import log_posterior_and_gradient
from puremacro.dsge.build import _make_observation_eq
from puremacro.dsge.dynare import (
    _resolve_dynare_model, _resolve_parsed_dag_model, _shock_scale_overrides,
)
from puremacro.dsge.estimate import _make_differentiable_occbin_neg_log_posterior, _make_neg_log_posterior
from puremacro.dsge.identification import (
    _identification_jacobians, _resolve_params, identification,
)
from puremacro.dsge.observation import declared_measurement_error
from puremacro.dsge.occbin import OccBinConstraint
from puremacro.dsge.priors import UniformPrior

_FILE = """
var y x;
varexo e u;
parameters rho se su c sy;
rho = 0.7; se = 1; su = 0.5; c = 0.3; sy = 0.2;
model(linear); y = rho*y(-1) + e; x = 0.5*x(-1) + y + u; end;
steady_state_model; y = 0; x = 0; end;
shocks;
{shocks}
end;
varobs y x;
estimated_params;
rho, 0.6, uniform_pdf, , , 0, 0.99;
{estimated}
end;
"""
_BY_PARAMETER = "var e; stderr se; var u = su^2; corr e, u = c; var y; stderr sy;"
_BY_NUMBER = "var e; stderr 1; var u; stderr 0.5; corr e, u = 0.3; var y; stderr 0.2;"
_NAMES = {"se": "stderr e", "su": "stderr u", "sy": "stderr y", "c": "corr e, u"}
_REPORTED = {"se": "SE_e", "su": "SE_u", "sy": "ME_y", "c": "CORR_e_u", "rho": "rho"}


def _pair():
    """The model with parameters in the shocks block, and with the moments estimated directly."""
    prior = "{}, {}, uniform_pdf, , , {}, 3;"
    rows = [("se", 1.0, 0.01), ("su", 0.5, 0.01), ("sy", 0.2, 0.01), ("c", 0.3, -0.9)]
    named, direct = ("\n".join(prior.format(label(name), start, low) for name, start, low in rows)
                     for label in (lambda name: name, _NAMES.get))
    return (load_mod(_FILE.format(shocks=_BY_PARAMETER, estimated=named)),
            load_mod(_FILE.format(shocks=_BY_NUMBER, estimated=direct)))


_AT = {"rho": 0.55, "se": 0.4, "su": 0.9, "sy": 0.1, "c": -0.2}
_COV = np.array([[0.16, -0.2 * 0.4 * 0.9], [-0.2 * 0.4 * 0.9, 0.81]])


def _reported(values):
    return {_REPORTED[name]: value for name, value in values.items()}


def _data(model, periods=80):
    return model.simulate(periods=periods, seed=5)[["y", "x"]]


def test_every_way_to_solve_the_model_again_moves_the_shocks():
    model, _ = _pair()
    dag = model._dag
    for solved in (_resolve_dynare_model(model, _AT), _resolve_parsed_dag_model(dag, _AT)):
        np.testing.assert_allclose(solved._shock_cov, _COV, rtol=1e-14)
    again = _resolve_dynare_model(model, _AT)
    assert declared_measurement_error(again, ["y", "x"]) == pytest.approx({"y": 0.1})
    np.testing.assert_array_equal(_resolve_dynare_model(again, {"rho": 0.2})._shock_cov, again._shock_cov)
    # A standard deviation estimated next to it starts from the moments at the same parameters.
    _, cov = _shock_scale_overrides(model, {**_AT, "SE_u": 0.5})
    np.testing.assert_allclose(cov, _COV * np.outer([1.0, 0.5 / 0.9], [1.0, 0.5 / 0.9]), rtol=1e-14)


def test_a_covariance_given_in_python_stays():
    source = _FILE.format(shocks=_BY_PARAMETER, estimated="se, 1, uniform_pdf, , , 0.01, 3;")
    given = np.array([[2.0, 0.1], [0.1, 1.0]])
    for model in (load_mod(source, shock_cov=given), load_mod(source).solve(shock_cov=given)):
        np.testing.assert_array_equal(_resolve_dynare_model(model, {"se": 0.4})._shock_cov, given)
        equation = _make_observation_eq(model, model._estimated_params.specs, ["y", "x"])
        np.testing.assert_array_equal(equation({"rho": 0.7, "se": 0.4}).Q, given)


@pytest.mark.parametrize("pair", ["corr e, u = 0.3;", "var e, u = 0.15;", ""])
def test_a_covariance_given_in_python_declares_its_correlations(pair):
    """One rule for every route that takes ``shock_cov=``, whatever the file says of the pair."""
    source = _FILE.format(shocks=f"var e; stderr 1; var u; stderr 0.5; {pair}",
                          estimated="stderr e, 1, uniform_pdf, , , 0.01, 3;")
    given = np.array([[1.0, 0.6], [0.6, 4.0]])
    for model in (load_mod(source, shock_cov=given), load_mod(source).solve(shock_cov=given),
                  load_mod(source).solve(params={"rho": 0.5}, shock_cov=given),
                  read_mod(source).solve(shock_cov=given)):
        equation = _make_observation_eq(model, load_mod(source)._estimated_params.specs, ["y", "x"])
        np.testing.assert_allclose(equation({"rho": 0.7, "SE_e": 2.0}).Q, [[4.0, 1.2], [1.2, 4.0]], rtol=1e-14)


def test_the_likelihood_is_that_of_the_moments_estimated_directly():
    named, direct = _pair()
    one = _make_observation_eq(named, named._estimated_params.specs, ["y", "x"])(_AT)
    two = _make_observation_eq(direct, direct._estimated_params.specs, ["y", "x"])(_reported(_AT))
    for matrix in "TRQZH":
        np.testing.assert_allclose(getattr(one, matrix), getattr(two, matrix), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(one.Q, _COV, rtol=1e-13)
    np.testing.assert_allclose(one.H, np.diag([0.01, 0.0]), rtol=1e-13)


def test_the_estimate_is_that_of_the_moments_estimated_directly():
    named, direct = _pair()
    data = _data(named)
    fits = []
    for model in (named, direct):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits.append(model.estimate(data, n_draws=20, n_chains=1, burn_in=10, seed=0))
    assert fits[0].log_post_mode == pytest.approx(fits[1].log_post_mode, abs=1e-6)
    for name, value in fits[0].mode.items():
        assert fits[1].mode[_REPORTED[name]] == pytest.approx(value, abs=2e-4)
    assert abs(fits[0].mode["se"] - 1.0) > 0.01


def test_the_piecewise_likelihood_is_that_of_the_moments_estimated_directly():
    """A floor on ``r`` binds in part of the sample; the standard deviation of ``e`` is estimated."""
    source = """var y z r; varexo e u; parameters rho se; rho = 0.8; se = 0.1;
        model(linear); y = rho*y(-1) + z + e; z = 0.5*z(-1) + u; {rate}; end;
        steady_state_model; y = 0; z = 0; r = 0; end;
        shocks; var e; stderr {scale}; var u; stderr 0.2; end; varobs y;
        estimated_params; {name}, 0.2, uniform_pdf, , , 0.01, 1; end;"""
    data, fits = None, []
    for scale, name in (("se", "se"), ("0.1", "stderr e")):
        free = load_mod(source.format(rate="r = z + 0.5*y", scale=scale, name=name))
        data = free.simulate(periods=40, seed=2)[["y"]] if data is None else data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            floor = load_mod(source.format(rate="r = -0.3", scale=scale, name=name).replace(
                "r = 0; end;", "r = -0.3; end;"))
            fits.append(free.estimate(
                data, method="piecewise_kalman", m_constrained_dict={"floor": floor},
                constraints={"floor": OccBinConstraint(variable="r", threshold=-0.3, operator="<")},
                n_draws=4, n_chains=1, burn_in=2, seed=0))
    assert fits[0].log_post_mode == pytest.approx(fits[1].log_post_mode, abs=1e-6)
    assert fits[0].mode["se"] == pytest.approx(fits[1].mode["SE_e"], abs=1e-4)
    assert abs(fits[0].mode["se"] - 0.2) > 0.005


@pytest.mark.parametrize("rule, scale, unused", [
    ("0.8*y(-1)", "se", ["se"]),           # only the shocks block uses se
    ("se*y(-1)", "se", []),                # so does an equation
    ("0.8*y(-1)", "0.1", ["SE_e"]),        # the entry `stderr e`
])
def test_a_likelihood_given_the_shocks_names_what_cannot_change_it(rule, scale, unused):
    source = f"""var y r; varexo e; parameters se; se = 0.5;
        model(linear); y = {rule} + e; {{rate}}; end;
        shocks; var e; stderr {scale}; end; varobs y;"""
    free, floor = (load_mod(source.format(rate=rate), strict=False) for rate in ("r = y", "r = -0.3"))
    name = "se" if unused != ["SE_e"] else "SE_e"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _make_differentiable_occbin_neg_log_posterior(
            pd.DataFrame({"y": np.zeros(8), "e": np.zeros(8)}), free,
            OccBinConstraint(variable="r", threshold=-0.3, operator="<"), floor,
            {name: UniformPrior(0.1, 0.9)}, [name], None, ["y"])
    said = [str(w.message) for w in caught if "their posterior is their prior" in str(w.message)]
    assert len(said) == bool(unused) and all(str(unused) in text for text in said)


def test_the_gradient_of_nuts_reaches_the_shocks_and_the_measurement_error():
    """The reference is the log posterior of the model with the moments estimated directly."""
    named, direct = _pair()
    data = _data(named).to_numpy()
    priors = named._estimated_params.priors()
    names = list(priors)
    point = np.array([_AT[name] for name in names])
    reference = _make_neg_log_posterior(
        data, _make_observation_eq(direct, direct._estimated_params.specs, ["y", "x"]),
        _reported(priors), [_REPORTED[name] for name in names], {})

    value, gradient = log_posterior_and_gradient(point, names, named, data, ["y", "x"], priors)
    assert value == pytest.approx(-reference(point), rel=1e-10)
    steps = 1e-5 * np.eye(len(names))
    numerical = [(reference(point - h) - reference(point + h)) / 2e-5 for h in steps]
    np.testing.assert_allclose(gradient, numerical, rtol=1e-5)


def test_identification_sees_a_parameter_of_the_shocks_block():
    named, direct = _pair()
    obs, jacobians = ["y", "x"], []
    for model, point in ((named, _AT), (direct, _reported(_AT))):
        assert identification(model, params=point, varobs=obs).is_identified
        jacobians.append(_identification_jacobians(
            model, _resolve_params(model, point, obs), obs, lags=2, omega=np.linspace(0.1, 3.0, 5)))
    for one, two in zip(*jacobians):
        np.testing.assert_allclose(one, two, rtol=1e-6, atol=1e-7)


def test_a_model_that_kept_the_covariance_moves_only_with_what_changes():
    """load_mod(params=) keeps the covariance of the file, as its warning says."""
    source = _FILE.format(shocks=_BY_PARAMETER, estimated="se, 1, uniform_pdf, , , 0.01, 3;")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kept = load_mod(source, params={"se": 2.0})
        again = load_mod(source).solve(params={"se": 2.0})
    declared = np.array([[1.0, 0.15], [0.15, 0.25]])
    for model in (kept, again):
        np.testing.assert_allclose(_resolve_dynare_model(model, {"rho": 0.3})._shock_cov, declared, rtol=1e-14)
        moved = _resolve_dynare_model(model, {"su": 1.0})
        np.testing.assert_allclose(moved._shock_cov, [[1.0, 0.3], [0.3, 1.0]], rtol=1e-14)
        # Estimated, the parameter gives one covariance at each value, the model's own included.
        equation = _make_observation_eq(model, kept._estimated_params.specs, ["y", "x"])
        for se in (2.0, 2.0 + 1e-9):
            np.testing.assert_allclose(equation({"rho": 0.7, "se": se}).Q[0, 0], se ** 2, rtol=1e-12)


def test_a_draw_without_a_covariance_matrix_is_rejected():
    model, _ = _pair()
    equation = _make_observation_eq(model, model._estimated_params.specs, ["y", "x"])
    with pytest.raises(ValueError, match="not a covariance matrix"):
        equation({**_AT, "c": 1.2})
    with pytest.raises(ValueError, match="not a covariance matrix"):
        _shock_scale_overrides(model, {**_AT, "c": 1.2})


@pytest.mark.parametrize("read", [load_mod, read_mod])
def test_a_parameter_computed_in_the_steady_state_block_is_named(read):
    """Dynare gives ``k`` the value 2 there; the model and the shocks keep the declared 7."""
    source = """var y; varexo e; parameters rho se k; rho = 0.5; se = 1; k = 7;
        model(linear); y = rho*y(-1) + e; end;
        steady_state_model; k = 2*se; half = k/2; y = 0; end;
        shocks; var e; stderr k/2; end;"""
    with pytest.warns(UserWarning, match=r"steady_state_model block computes k, but .* \(k = 7\)") as seen:
        read(source)
    assert [w.filename for w in seen] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read(source.replace("k = 2*se; half = k/2; ", ""))


def test_the_threshold_of_the_roots_keeps_the_declarations_of_the_file():
    model, _ = _pair()
    solved = model.solve(qz_criterium=1.0001)
    np.testing.assert_allclose(_resolve_dynare_model(solved, _AT)._shock_cov, _COV, rtol=1e-14)
