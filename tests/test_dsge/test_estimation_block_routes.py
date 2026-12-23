"""A model solved from read_mod(file) uses the estimated_params block, as load_mod(file) does."""
import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import SMCSampler, estimate, load_mod, read_mod

MODEL = """
    var y z; varexo e u; parameters rho th scale; rho = 0.6; th = 0.3; scale = 1;
    model(linear); y = rho*y(-1) + scale*e; z = th*z(-1) + u; end;
    initval; y = 0; z = 0; end;
    shocks; var e; stderr 0.5; var u; stderr 0.2; end;
    varobs y z;
    """
BLOCK = """
    estimated_params;
      rho, beta_pdf, 0.6, 0.1; stderr e, inv_gamma_pdf, 0.5, 0.1; corr e, u, normal_pdf, 0, 0.2;
    end;
    """
STARTS = "estimated_params_init; rho, 0.75; stderr e, 0.33; corr u, e, 0.1; end;\n"
BOUNDS = "estimated_params_bounds; rho, 0.1, 0.8; corr u, e, -0.5, 0.5; stderr e, , 4; end;\n"

ROUTES = {
    "load_mod": load_mod,
    "read_mod": lambda text, **options: read_mod(text).solve(**options),
}


@pytest.fixture(params=ROUTES)
def route(request):
    return ROUTES[request.param]


@pytest.fixture(scope="module")
def data():
    return load_mod(MODEL).simulate(periods=80, seed=1)[["y", "z"]]


def test_prior_predictive_draws_from_the_priors_of_the_file(route):
    result = route(MODEL + BLOCK).prior_predictive(n_draws=300, seed=0)
    assert result.param_names == ("rho", "SE_e", "CORR_e_u")
    draws = result.valid_draws
    # Standard deviation of an AR(1) at each draw.
    known = draws.SE_e / np.sqrt(1 - draws.rho**2)
    assert result.prior_moments.loc["y_Std.Dev.", "median"] == pytest.approx(known.median(), rel=1e-8)


def test_identification_tests_the_parameters_that_the_file_estimates(route):
    result = route(MODEL + BLOCK).identification()
    assert result.is_identified and result.param_names == ("rho", "SE_e", "CORR_e_u")


@pytest.mark.parametrize(("rows", "identified"), [
    ("rho, beta_pdf, 0.5, 0.1; b, normal_pdf, 0.5, 0.2; gam, beta_pdf, 0.8, 0.1;", True),
    ("rho, 0.5; b, 0.5; gam, 0.8;", False),
])
def test_identification_tests_the_prior_mean_and_the_start_of_a_row_without_a_prior(route, rows, identified):
    """Dynare 7.2, identification(ar=3), gives these verdicts for the same files.

    gam is seen only through b, and estimated_params_init starts b at 0. With priors Dynare
    tests the prior mean, whatever the start; without them it tests the start.
    """
    text = f"""
        var y x; varexo e u; parameters rho b gam; rho = 0.6; b = 0.5; gam = 0.7;
        model(linear); y = rho*y(-1) + b*x + e; x = gam*x(-1) + u; end;
        initval; y = 0; x = 0; end;
        shocks; var e; stderr 0.5; var u; stderr 0.5; end;
        varobs y;
        estimated_params; {rows} end;
        estimated_params_init; b, 0; end;
        """
    model = route(text)
    for params in (None, ["rho", "b", "gam"], model._estimated_params):
        result = model.identification(params=params, lags=3)
        assert result.is_identified is identified
    assert model._estimated_params.by_name("b").start == 0


def test_estimate_and_smc_use_the_block(route, data):
    model = route(MODEL + BLOCK)
    fit = model.estimate(data, n_draws=20, burn_in=10, n_chains=1, seed=0)
    assert set(fit.param_names) == {"rho", "SE_e", "CORR_e_u"}
    assert set(SMCSampler(model, data, ["y", "z"])._priors) == {"rho", "SE_e", "CORR_e_u"}


@pytest.mark.parametrize("method", ["mle", "ML", "smc", None])
def test_an_unknown_method_is_refused_and_not_replaced_by_metropolis(route, data, method):
    model, options = route(MODEL + BLOCK), dict(method=method, n_draws=20, burn_in=10, n_chains=1)
    for call in (model.estimate, lambda data, **options: estimate(model, data, **options)):
        with pytest.raises(ValueError, match=f"method={method!r}.*'kalman'.*'nuts'.*'piecewise_kalman'.*'particle_smc'"):
            call(data, **options)


def test_observed_vars_selects_the_observables_with_every_method(route, data):
    """The mode search used the varobs of the file, whatever observed_vars said."""
    block = "estimated_params; rho, beta_pdf, 0.6, 0.1; stderr e, inv_gamma_pdf, 0.5, 0.1; end;"
    options = dict(n_draws=20, burn_in=10, n_chains=1, seed=0)
    model = route(MODEL + block)
    fit, same = (model.estimate(data, **{name: ["y"]}, **options) for name in ("observed_vars", "varobs"))
    assert fit.log_post_mode == same.log_post_mode
    # y and z are independent, so the likelihood of z is what separates the two samples.
    assert fit.log_post_mode != pytest.approx(model.estimate(data, **options).log_post_mode, abs=1)


def test_the_estimate_does_not_depend_on_the_reader(data):
    fits = [route(MODEL + BLOCK).estimate(data, n_draws=20, burn_in=10, n_chains=1, seed=0).mode
            for route in ROUTES.values()]
    assert fits[0] == pytest.approx(fits[1], abs=1e-8)


def test_an_estimated_measurement_error_counts_against_stochastic_singularity(route):
    text = """
        var y z; varexo e; parameters rho; rho = 0.6;
        model(linear); y = rho*y(-1) + e; z = 0.5*y; end;
        initval; y = 0; z = 0; end;
        shocks; var e; stderr 0.5; end;
        varobs y z;
        estimated_params; rho, beta_pdf, 0.6, 0.1; stderr z, inv_gamma_pdf, 0.1, 0.1; end;
        """
    assert not route(text).model_diagnostics().stochastic_singularity


def test_starts_and_bounds_are_those_of_dynare(route):
    """Dynare 7.2 writes these values in estim_params_ for the same file."""
    block = route(MODEL + BLOCK + STARTS + BOUNDS)._estimated_params
    rows = {s.name: (s.init, s.lb, s.ub) for s in block.specs}
    assert rows["rho"] == (0.75, 0.1, 0.8)
    assert rows["CORR_e_u"] == (0.1, -0.5, 0.5)
    # Without a lower bound the support of the prior applies.
    assert rows["SE_e"] == (0.33, pytest.approx(1e-4), 4.0)


def test_the_bounds_hold_in_the_posterior(route, data):
    text = MODEL + BLOCK + "estimated_params_bounds; rho, 0.1, 0.3; end;\n"
    fit = route(text).estimate(data, n_draws=200, burn_in=50, n_chains=1, seed=0)
    assert fit.mode["rho"] <= 0.3
    assert fit.draws[..., list(fit.param_names).index("rho")].max() <= 0.3


@pytest.mark.parametrize("order", [1, 2, 3])
def test_every_order_carries_the_block_and_its_first_order_solution_too(route, order):
    model = route(MODEL + BLOCK, order=order)
    for solved in {id(m): m for m in (model, getattr(model, "first_order", model))}.values():
        assert solved._estimated_params.names() == ("rho", "SE_e", "CORR_e_u")


@pytest.mark.parametrize(("block", "said"), [
    ("estimated_params; rho, beta_pdf, 0.6, scale/10; end;", "estimated_params.*scale/10"),
    ("estimated_params; rho, beta_pdf, 0.6, 0.1; end;\nestimated_params_init; th, 0.2; end;",
     "estimated_params_init.*th"),
    ("estimated_params; rho, beta_pdf, 0.6, 0.1; end;\nestimated_params_bounds; rho, 0.2; end;",
     "estimated_params_bounds.*LB, UB"),
])
def test_what_the_estimation_cannot_use_is_announced(route, block, said):
    with pytest.warns(UserWarning, match=f"(?s){said}"):
        route(MODEL + block)


def test_a_readable_block_and_a_file_without_one_are_silent(route):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert route(MODEL)._estimated_params is None
        route(MODEL + BLOCK + STARTS + BOUNDS)


def test_priors_that_nobody_declared_are_announced(route, data):
    model = route(MODEL)
    with pytest.warns(UserWarning, match="within 15% of its calibrated value.*priors="):
        assert model.prior_predictive(n_draws=5).param_names == ("rho", "th", "scale")
    with pytest.warns(UserWarning, match="priors=.*estimated_params"):
        SMCSampler(model, data, ["y", "z"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.prior_predictive(priors={"rho": {"dist": "beta", "mean": 0.6, "std": 0.1}}, n_draws=5)
        model.prior_predictive(draws=pd.DataFrame({"rho": [0.5, 0.6]}))
