"""A parameter that the ``steady_state_model`` block computes has the value of the block.

Up to 7.1.1 the model and the shocks kept the declared value, without a warning. The growth
model used here (log utility, full depreciation) has a closed form for every number compared.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import ModelError, find_steady_state, load_mod, read_mod
from puremacro.dsge.build import _make_observation_eq

_BE, _RHO = 0.96, 0.8
# The usual calibration: chi is what makes hours one third.
_HOURS = """
var y c k n z; varexo e;
parameters al be rho chi;
al = 0.36; be = 0.96; rho = 0.8; {declared}
model;
1/c = be/c(+1)*al*y(+1)/k;
chi*n = (1-al)*y/n/c;
y = exp(z)*k(-1)^al*n^(1-al);
k = y-c;
z = rho*z(-1)+e;
end;
steady_state_model;
z = 0; n = 1/3; k = (al*be*n^(1-al))^(1/(1-al)); y = k^al*n^(1-al); c = y-k;
chi = (1-al)*y/n^2/c;
end;
shocks; var e; stderr 0.01; end;
"""
# The policy coefficient is computed, and no level shows it.
_RULE = """
var p i r; varexo e; parameters b phi rr target;
b = 0.99; rr = 0.5; target = 2; phi = 1.5;
model; i = phi*p; i = p(+1)+r; r = rr*r(-1)+e; end;
steady_state_model; phi = target; p = 0; i = 0; r = 0; end;
shocks; var e; stderr 1; end;
"""


def _exact(al):
    """Output, capital, chi and the standard deviation of output when hours are one third."""
    n = 1.0 / 3.0
    k = (al * _BE * n ** (1 - al)) ** (1 / (1 - al))
    y = k**al * n ** (1 - al)
    first, second = al + _RHO, -al * _RHO
    variance = (1 - second) / ((1 + second) * ((1 - second) ** 2 - first**2)) * 1e-4
    return y, k, (1 - al) * y / n**2 / (y - k), y * variance**0.5


@pytest.fixture(autouse=True)
def _no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


@pytest.mark.parametrize("declared", ["chi = 1;", "", "chi = 11.8;"])
def test_every_route_gives_the_steady_state_of_the_block(declared):
    text = _HOURS.format(declared=declared)
    y, k, chi, deviation = _exact(0.36)
    solved = load_mod(text)
    for model in (solved, read_mod(text).solve(), solved.solve(params={})):
        assert model.steady_state["n"] == pytest.approx(1 / 3, abs=1e-12)
        assert model.steady_state["y"] == pytest.approx(y, abs=1e-12)
        assert model._params["chi"] == pytest.approx(chi, rel=1e-12)
        covariance = model.theoretical_moments().covariance
        assert np.sqrt(covariance.loc["y", "y"]) == pytest.approx(deviation, rel=1e-8)
    assert read_mod(text).steady()["k"] == pytest.approx(k, abs=1e-12)
    assert solved.calibrated_parameters == ("chi",)


def test_it_follows_the_other_parameters():
    # The declared value is the one of the block at al = 0.36, and still has to change with al.
    text = _HOURS.format(declared=f"chi = {_exact(0.36)[2]!r};")
    y, k, chi, deviation = _exact(0.30)
    params = {"al": 0.30}
    for model in (load_mod(text, params=params), load_mod(text).solve(params=params),
                  read_mod(text, params=params).solve()):
        assert model.steady_state["y"] == pytest.approx(y, abs=1e-12)
        assert model._params["chi"] == pytest.approx(chi, rel=1e-12)
        covariance = model.theoretical_moments().covariance
        assert np.sqrt(covariance.loc["y", "y"]) == pytest.approx(deviation, rel=1e-8)
    assert load_mod(text).steady(params)["k"] == pytest.approx(k, abs=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_a_coefficient_that_no_level_shows(order):
    # i = phi*p and i = p(+1) + r give p = r/(phi - rr), with phi = target = 2.
    model = load_mod(_RULE, order=order)
    first = getattr(model, "first_order", model)
    assert first.irf("e", 2)["p"].iloc[0] == pytest.approx(1 / (2 - 0.5), abs=1e-10)
    moved = first.solve(params={"target": 3})
    assert moved.irf("e", 2)["p"].iloc[0] == pytest.approx(1 / (3 - 0.5), abs=1e-10)


def test_it_cannot_be_set_from_outside():
    text = _HOURS.format(declared="chi = 1;")
    model = load_mod(text)
    for call in (lambda: load_mod(text, params={"chi": 2.0}), lambda: read_mod(text, params={"chi": 2.0}),
                 lambda: model.solve(params={"chi": 2.0}), lambda: model.steady({"chi": 2.0}),
                 lambda: find_steady_state(model, params={"chi": 2.0})):
        with pytest.raises(ModelError, match="computed by steady_state_model.*chi.*Change their inputs"):
            call()


def test_find_steady_state_follows_the_parameters_it_is_given():
    model = load_mod(_HOURS.format(declared="chi = 1;"))
    levels = dict(zip(model.variables, find_steady_state(model, params={"al": 0.30})))
    y, k, _, _ = _exact(0.30)
    assert (levels["y"], levels["k"]) == pytest.approx((y, k), abs=1e-9)


def test_estimation_follows_it_at_every_draw():
    estimated = "varobs p;\nestimated_params;\n{}, 2, uniform_pdf, , , 1.1, 5;\nend;\n"
    computed = load_mod(_RULE + estimated.format("target"))
    # The same model with the coefficient written where it is used.
    written = load_mod(
        _RULE.replace("i = phi*p;", "i = target*p;").replace("phi = target; ", "") + estimated.format("target"))
    equation, reference = (
        _make_observation_eq(model, model._estimated_params.specs, ["p"]) for model in (computed, written))
    for target in (1.5, 2.0, 3.0):
        found, expected = equation({"target": target}), reference({"target": target})
        impact = np.asarray(found.Z @ found.R if hasattr(found, "Z") else found.D)
        np.testing.assert_allclose(
            impact, np.asarray(expected.Z @ expected.R if hasattr(expected, "Z") else expected.D), rtol=1e-9)
    direct = load_mod(_RULE + estimated.format("phi"))
    with pytest.raises(ModelError, match="phi"):
        _make_observation_eq(direct, direct._estimated_params.specs, ["p"])


def test_the_posterior_is_that_of_the_model_written_out():
    estimated = "varobs p;\nestimated_params;\ntarget, 2, uniform_pdf, , , 1.1, 5;\nend;\n"
    computed = load_mod(_RULE + estimated)
    written = load_mod(_RULE.replace("i = phi*p;", "i = target*p;").replace("phi = target; ", "") + estimated)
    shocks = np.random.default_rng(3).standard_normal(120)
    data = pd.DataFrame({"p": written.simulate(120, shocks=shocks.reshape(-1, 1))["p"].to_numpy()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [m.estimate(data, n_draws=20, burn_in=0, n_chains=1, seed=1) for m in (computed, written)]
    assert fits[0].mode["target"] == pytest.approx(fits[1].mode["target"], abs=1e-4)
    assert abs(fits[0].mode["target"] - 2.0) > 1e-3


@pytest.mark.parametrize("reader", [load_mod, read_mod])
def test_the_commands_of_the_file_use_it(reader):
    # The mean of y is a target, and the block computes the intercept that gives it.
    source = """
    var y; varexo e; parameters rho target intercept;
    rho = 0.5; target = 2; intercept = 7;
    model; y = intercept + rho*y(-1) + e; end;
    steady_state_model; y = target; intercept = (1-rho)*target; end;
    initval; y = 2; end;
    steady;
    shocks; var e; periods 1; values 1; end;
    perfect_foresight_setup(periods=4); perfect_foresight_solver;
    target = 4;
    steady;
    perfect_foresight_setup(periods=4); perfect_foresight_solver;
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The file gives the shock dated values and no variance.
        done = reader(source).execute_mod_commands(ordered=True).invocations
    levels = [i.result["y"] for i in done if i.command == "steady"]
    assert levels == pytest.approx([2.0, 4.0], abs=1e-10)
    first = next(i for i in done if i.command == "perfect_foresight_solver").result
    np.testing.assert_allclose(np.asarray(first["y"], dtype=float)[:3], [3.0, 2.5, 2.25], atol=1e-8)


def test_an_expression_that_fails_is_named():
    for wrong in ("log(-1)", "1/(target-2)", "inf"):
        with pytest.raises(ValueError, match="'phi' in the steady_state_model block"):
            load_mod(_RULE.replace("phi = target;", f"phi = {wrong};"))
