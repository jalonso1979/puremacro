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
from puremacro.dsge._moments import ZeroVarianceWarning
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


def _deviation_of_output(model):
    """Hours never move in this model, so theoretical_moments() says that only their shares are undefined."""
    with pytest.warns(ZeroVarianceWarning, match=r"is zero for n@h=1(, n@h=\w+)*; the variance shares") as caught:
        covariance = model.theoretical_moments().covariance
    assert len(caught) == 1 and abs(covariance.loc["n", "n"]) < 1e-30
    return covariance.loc["y", "y"] ** 0.5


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
        assert _deviation_of_output(model) == pytest.approx(deviation, rel=1e-8)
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
        assert _deviation_of_output(model) == pytest.approx(deviation, rel=1e-8)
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


# ---------------------------------------------------------------------------
# Functions that vary parameters
# ---------------------------------------------------------------------------
def _regimes():
    """The rule with a floor of -0.5 on the rate: the model, the regime at the floor and the constraint."""
    from puremacro.dsge import OccBinConstraint

    floor = _RULE.replace("i = phi*p;", "i = -0.5;").replace("p = 0; i = 0;", "p = -0.5; i = -0.5;")
    return load_mod(_RULE), load_mod(floor, strict=False), OccBinConstraint(variable="i", threshold=-0.5, operator="<")


def test_functions_that_vary_parameters_refuse_one_that_the_block_computes():
    # They accepted phi and left it at the value of the block: osr returned its starting value
    # as the optimum, and every draw of bayesian_irf gave the same response.
    from puremacro.dsge import NormalPrior, bayesian_irf, osr, solve_differentiable_occbin

    model = load_mod(_RULE + "varobs p;\n")
    draws = pd.DataFrame({"phi": [1.5, 3.0, 5.0]})
    prior = {"phi": NormalPrior(1.5, 0.1)}
    reference, floor, constraint = _regimes()
    calls = {
        "osr": lambda: osr(model, ["phi"], {"p": 1.0, "i": 0.05}, bounds={"phi": (1.1, 6.0)}),
        "bayesian_irf, table": lambda: bayesian_irf(model, draws),
        "bayesian_irf, array": lambda: bayesian_irf(model, draws.to_numpy(), param_names=["phi"]),
        "bayesian_irf, priors": lambda: bayesian_irf(model, priors=prior, n_draws=3),
        "prior_predictive": lambda: model.prior_predictive(prior, n_draws=3),
        "prior_predictive, draws": lambda: model.prior_predictive(draws=draws),
        "identification": lambda: model.identification(params=["phi"]),
        "identification, fixed": lambda: model.identification(params=["target"], fixed_params={"phi": 3.0}),
        "interactive_irf": lambda: model.interactive_irf(["phi"], shocks="e"),
        "interactive_irf, range": lambda: model.interactive_irf({"phi": (1.1, 3.0)}, shocks="e"),
        "solve_differentiable_occbin": lambda: solve_differentiable_occbin(
            reference, floor, constraint, np.r_[-1.0, np.zeros(11)][:, None], horizon=12, param_names=["phi"]),
    }
    for name, call in calls.items():
        with pytest.raises(ModelError, match="computed by steady_state_model.*phi"):
            call()
            pytest.fail(f"{name} accepted phi")


def test_they_follow_the_inputs_of_the_block():
    # p = r/(phi - rr) and phi = target, so p rises by 1/(target - 0.5) on impact.
    from puremacro.dsge import bayesian_irf, osr, solve_differentiable_occbin

    model = load_mod(_RULE + "varobs p;\n")
    responses = bayesian_irf(model, pd.DataFrame({"target": [1.5, 3.0, 5.0]}), horizon=2)
    assert responses.median["p"].iloc[0] == pytest.approx(1 / (3.0 - 0.5), abs=1e-9)
    # The loss var(p) + 0.05*var(i) is (1 + 0.05*phi^2)/(phi - 0.5)^2 times var(r); it falls
    # with phi, so the best rule is at the upper bound.
    best = osr(model, ["target"], {"p": 1.0, "i": 0.05}, bounds={"target": (1.1, 6.0)})
    assert best.optimal_params["target"] == pytest.approx(6.0, abs=1e-3)
    # The gradient is that of the model with the coefficient written where it is used.
    shocks = np.r_[-1.0, np.zeros(11)][:, None]
    written = _RULE.replace("i = phi*p;", "i = target*p;").replace("phi = target; ", "")
    floor = written.replace("i = target*p;", "i = -0.5;").replace("p = 0; i = 0;", "p = -0.5; i = -0.5;")
    reference, at_floor, constraint = _regimes()
    found = solve_differentiable_occbin(reference, at_floor, constraint, shocks, horizon=12, param_names=["target"])
    expected = solve_differentiable_occbin(
        load_mod(written), load_mod(floor, strict=False), constraint, shocks, horizon=12, param_names=["target"])
    assert found.gradient["target"] == pytest.approx(expected.gradient["target"], rel=1e-6)


def test_default_lists_of_parameters_leave_it_out():
    from puremacro.dsge import solve_differentiable_occbin

    model = load_mod(_RULE + "varobs p;\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # prior_predictive says that it chose the distributions.
        assert set(model.prior_predictive(n_draws=3).param_names) == {"b", "rr", "target"}
        assert set(model.interactive_irf(shocks="e").sliders) == {"b", "rr", "target"}
        assert set(model.identification().param_names) == {"b", "rr", "target"}
        reference, floor, constraint = _regimes()
        gradient = solve_differentiable_occbin(
            reference, floor, constraint, np.r_[-1.0, np.zeros(11)][:, None], horizon=12, compute_gradient=True).gradient
    assert set(gradient) == {"b", "rr", "target"}


def test_default_priors_skip_it_when_it_is_declared_first():
    from puremacro.dsge import SMCSampler

    first = "phi = 1.5; b = 0.99; rr = 0.5; target = 2;"
    model = load_mod(_RULE.replace("b = 0.99; rr = 0.5; target = 2; phi = 1.5;", first) + "varobs p;\n")
    assert list(model._params)[0] == "phi"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The sampler says that it chose the priors.
        sampler = SMCSampler(model, pd.DataFrame({"p": np.sin(np.arange(40.0))}), ["p"])
    assert set(sampler._priors) == {"b", "rr", "target"}


def test_the_parameters_of_a_model_are_passed_back_without_the_computed_ones():
    # A copy of every parameter holds chi as well, and the error says what to leave out.
    model = load_mod(_HOURS.format(declared="chi = 1;"))
    assert model.calibrated_parameters == ("chi",)
    with pytest.raises(ModelError, match="leave them out.*calibrated_parameters"):
        model.solve(params={**model._params, "al": 0.30})
    own = {name: value for name, value in model._params.items() if name not in model.calibrated_parameters}
    moved = model.solve(params={**own, "al": 0.30})
    y, k, chi, _ = _exact(0.30)
    assert (moved.steady_state["y"], moved.steady_state["k"], moved._params["chi"]) == pytest.approx((y, k, chi), abs=1e-9)


def test_a_heterogeneous_agent_file_follows_the_block_when_parameters_are_given():
    # load_hank_mod(source, beta=...) kept the interest rate that the block gives for the beta of the file.
    from puremacro.dsge import load_hank_mod

    source = """
    var Y C r pi i; varexo eps;
    parameters beta gamma r_ss phi_pi kappa;
    beta=.985; gamma=1; r_ss=.01; phi_pi=1.5; kappa=.1;
    hetagent_block; model=one_asset_hank; n_a=25; a_max=30; end;
    model(linear);
    Y=C; pi=beta*pi(+1)+kappa*Y; i=phi_pi*pi+eps; r=i-pi(+1);
    end;
    steady_state_model; r_ss = 1/beta - 1.01; Y=0; C=0; r=0; pi=0; i=0; end;
    """
    assert load_hank_mod(source).r_ss == pytest.approx(1 / 0.985 - 1.01, abs=1e-14)
    moved = load_hank_mod(source, beta=0.98)
    assert (moved.beta, moved.r_ss) == pytest.approx((0.98, 1 / 0.98 - 1.01), abs=1e-14)
    with pytest.raises(ModelError, match="computed by steady_state_model.*r_ss"):
        load_hank_mod(source, r_ss=0.02)


@pytest.mark.parametrize("block, line, name", [
    ("i = 0*phi; phi = target; p = 0; r = 0;", "i", "phi"),
    ("p = i; phi = target; i = 0; r = 0;", "p", "i"),
    ("h = 2*g; g = 1; phi = target*g; p = 0; i = 0; r = 0;", "h", "g"),
    ("phi = 2*phi; p = 0; i = 0; r = 0;", "phi", "phi"),
])
def test_a_line_that_uses_a_name_before_the_block_assigns_it_says_so(block, line, name):
    text = _RULE.replace("phi = target; p = 0; i = 0; r = 0;", block)
    for reader in (load_mod, read_mod):
        with pytest.raises(ModelError, match=f"'{line}' in the steady_state_model block uses {name} before the block assigns it"):
            reader(text)
