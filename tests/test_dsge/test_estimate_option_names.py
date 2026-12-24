"""An option that the chosen method does not have is named, not dropped in silence."""
from __future__ import annotations

import importlib
import inspect
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import OccBinConstraint, estimate_dsge, load_mod
from puremacro.dsge.estimate import estimate

estimation = importlib.import_module("puremacro.dsge.estimate")

TEXT = """
var x i; varexo e; parameters r; r = 0.6;
model(linear); x = r*x(-1) + e; i = 1.5*x; end;
shocks; var e; stderr 1; end;
varobs x;
estimated_params; r, beta_pdf, 0.6, 0.15; stderr e, inv_gamma_pdf, 1, 2; end;
"""
SHORT = dict(n_draws=8, burn_in=8, n_chains=1, seed=1, mode_compute="none")
NUTS = "target_accept, max_tree_depth, step_size, adapt_step_size, adapt_mass_matrix, record_warmup, " \
       "grad_method, grad_eps, grad_log_post_fn"


@pytest.fixture(scope="module")
def model():
    return load_mod(TEXT)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    x = np.zeros(80)
    for t in range(1, 80):
        x[t] = 0.7 * x[t - 1] + rng.normal()
    return pd.DataFrame({"x": x + 0.8 * rng.normal(size=80)})


def _messages(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in caught if "is not an option" in str(w.message)]


@pytest.mark.parametrize("option, method, says", [
    ({"measurment_error": {"x": 0.8}}, "kalman", "Did you mean 'measurement_error'?"),
    ({"draws": 100}, "kalman", "Did you mean 'n_draws'?"),
    ({"presampel": 20}, "kalman", "Did you mean 'presample'?"),
    ({"n_samples": 100}, "kalman", "Did you mean 'n_draws'?"),
    ({"foo": 1}, "kalman", "Correct the name or remove it."),
    ({"target_accept": 0.9}, "kalman", "It belongs to method='nuts'."),
    ({"horizon": 30}, "kalman", "It belongs to method='nuts' with constraint= and method='piecewise_kalman'."),
    ({"n_particles_pf": 100}, "nuts", "It belongs to method='particle_smc'."),
    ({"shock_sequence": [0.0]}, "nuts", "It belongs to method='nuts' with constraint=."),
    ({"foo": 1}, "nuts", f"The method takes {NUTS}."),
])
def test_an_unused_option_is_named(model, data, option, method, says):
    name = next(iter(option))
    short = dict(SHORT, max_tree_depth=2) if method == "nuts" else SHORT
    fit, said = _messages(lambda: model.estimate(data, method=method, **short, **option))
    assert said == [f"estimate(): {name!r} is not an option of method={method!r} and has no effect. {says}"]
    # The estimation is the one without the option.
    plain, none = _messages(lambda: model.estimate(data, method=method, **short))
    assert none == [] and np.array_equal(fit.draws, plain.draws)


def test_the_option_with_its_name_has_an_effect(model, data):
    plain = model.estimate(data, **SHORT)
    fit, said = _messages(lambda: model.estimate(data, measurement_error={"x": 0.8}, **SHORT))
    assert said == [] and not np.array_equal(fit.draws, plain.draws)
    assert fit.log_post_mode != pytest.approx(plain.log_post_mode, abs=1e-3)


def test_every_entry_checks_the_names_once(model, data):
    _, said = _messages(lambda: estimate(model, data, measurment_error=1, max_tree_depth=2, **SHORT))
    assert said == ["estimate(): 'measurment_error' is not an option of method='nuts' and has no effect. "
                    "Did you mean 'measurement_error'?"]

    from puremacro.dsge.build import _make_observation_eq

    specs = model._estimated_params
    call = dict(observation_eq=_make_observation_eq(model, specs.specs, ["x"]), priors=specs.priors(),
                observed_vars=["x"], initial_params=specs.initial_params(), **SHORT)
    _, said = _messages(lambda: estimate_dsge(data, **call, burnin=5, foo=1))
    assert said == ["estimate_dsge: 'burnin' is not an option of method='kalman' and has no effect. "
                    "Did you mean 'burn_in'? 'foo' is not an option of method='kalman' and has no effect. "
                    "Correct the name or remove it."]
    # Here the measurement error is part of the state space, not an argument.
    _, said = _messages(lambda: estimate_dsge(data, **call, measurement_error={"x": 1.0}))
    assert said == ["estimate_dsge: 'measurement_error' is not an option of method='kalman' and has no "
                    "effect. Put it in the state space that observation_eq returns."]


def test_the_warning_points_at_the_line_of_the_call(model, data):
    """Python prints that line with the warning, and shows a warning once for each line."""
    from puremacro.dsge.build import _make_observation_eq

    specs = model._estimated_params
    direct = dict(observation_eq=_make_observation_eq(model, specs.specs, ["x"]), priors=specs.priors(),
                  observed_vars=["x"], initial_params=specs.initial_params(), **SHORT)
    for call in (lambda: model.estimate(data, draws=1, **SHORT),
                 lambda: estimate(model, data, method="kalman", draws=1, **SHORT),
                 lambda: estimate_dsge(data, draws=1, **direct)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        assert [w.filename for w in caught if "is not an option" in str(w.message)] == [__file__]


def test_particle_smc_and_piecewise_kalman_refuse_the_option(model, data):
    with pytest.raises(TypeError, match=r"'n_particle' is not an option of method='particle_smc' and has no "
                                        r"effect. Did you mean 'n_particles_"):
        model.estimate(data, method="particle_smc", n_particle=50)
    # As before, and with the list of the options that the filter takes.
    with pytest.raises(TypeError, match=r"has no options \['max_regime_iters'\]; it takes measurement_error, "
                                        r"prefilter, ridge, horizon, max_regime_iter\."):
        model.estimate(data, method="piecewise_kalman", m_constrained_dict={"zlb": model},
                       constraints={"zlb": OccBinConstraint(variable="i", threshold=-5.0, operator="<")},
                       max_regime_iters=5, **SHORT)


def test_an_unknown_method_is_refused_for_its_name(model, data):
    with pytest.raises(ValueError, match="method='mle' is not one of"):
        model.estimate(data, method="mle", foo=1)


def test_options_with_an_effect_are_accepted(model, data):
    """The options of each method that the guides and the docstrings name."""
    kalman = dict(presample=5, lik_init="diffuse", chain_seeds=[4], measurement_error={"x": 0.5},
                  prefilter=False, ridge=0.0, observation_trends={"x": 0.0},
                  check_identification=True, tau=0.02, model_name="ar1", fixed_params=None, initial_params=None)
    assert _messages(lambda: model.estimate(data, **SHORT, **kalman))[1] == []
    nuts = dict(target_accept=0.9, max_tree_depth=2, step_size=0.1, adapt_step_size=True,
                adapt_mass_matrix=True, record_warmup=True, grad_method="forward", grad_eps=1e-5,
                grad_log_post_fn=None, chain_seeds=[4])
    assert _messages(lambda: model.estimate(data, method="nuts", **SHORT, **nuts))[1] == []
    assert _messages(lambda: estimate(model, data, method="kalman", n_samples=8, n_warmup=8, chains=1,
                                      random_seed=3, mode_compute="none"))[1] == []

    bounded = load_mod(TEXT.replace("i = 1.5*x;", "i = -5;"))
    smooth = dict(nuts, sigma_meas=0.5, horizon=80, shock_sequence=np.zeros((80, 1)))
    floor = OccBinConstraint(variable="i", threshold=-5.0, operator="<")
    assert _messages(lambda: model.estimate(
        data, method="nuts", constraint=floor, m_constrained_dict={"floor": bounded},
        **dict(SHORT, n_draws=3, burn_in=3), **smooth))[1] == []
    piecewise = dict(horizon=20, max_regime_iter=10, measurement_error={"x": 0.5}, prefilter=False, ridge=0.0)
    assert _messages(lambda: model.estimate(
        data, method="piecewise_kalman", constraints={"floor": floor}, m_constrained_dict={"floor": bounded},
        **SHORT, **piecewise))[1] == []
    particle = dict(n_particles_pf=40, n_particles_smc=10, n_stages=2, pf_method="bootstrap",
                    resampling_method="systematic", stochastic_volatility=None, adaptive_tempering=True,
                    target_ess=0.5, lambda_tempering=2.1, n_steps=1, c_init=0.5, measurement_error={"x": 0.8},
                    prefilter=True, ridge=0.01, observation_trends={"x": 0.0})
    assert _messages(lambda: model.estimate(data, method="particle_smc", seed=1, **particle))[1] == []


def test_the_lists_of_options_are_the_names_that_the_code_reads():
    """Each list has what its method reads and nothing else, so no option with an effect is refused."""
    from puremacro.dsge.nuts import nuts_sample
    from puremacro.dsge.smc import smc_estimate

    def named(function):
        return set(inspect.signature(function).parameters)

    def read(function):
        return set(re.findall(r'kwargs\.(?:get|pop)\(\s*"(\w+)"', inspect.getsource(function)))

    nuts, particle = set(estimation._NUTS_OPTIONS), set(estimation._PARTICLE_OPTIONS)
    assert nuts <= named(nuts_sample)
    # estimate_dsge reads some options of the particle filter and passes the others to smc_estimate.
    passed_on = named(smc_estimate) - {"log_lik", "priors", "n_particles", "n_stages", "seed", "model_name",
                                       "data_n_obs"}
    assert read(estimate_dsge) | passed_on == nuts | particle
    assert read(estimate_dsge) - nuts <= particle and passed_on <= particle
    smooth = named(estimation._make_differentiable_occbin_neg_log_posterior)
    assert set(estimation._SMOOTH_OCCBIN_OPTIONS) == smooth - {
        "data", "m_unconstrained", "constraint", "constrained_model", "priors", "names", "fixed_params",
        "observed_vars", "tau", "penalty", "failure", "kwargs"}
    piecewise = named(estimation._make_piecewise_neg_log_posterior)
    assert set(estimation._PIECEWISE_OPTIONS) == piecewise - {
        "data", "m_unconstrained", "m_constrained_dict", "constraints", "priors", "names", "fixed_params",
        "observed_vars", "penalty", "failure"}
    # model.estimate() reads no option that the lists do not have.
    known = {name for names in estimation._OPTIONS_BY_METHOD.values() for name in names}
    for function in (estimation._linear_model_estimate_with_method, estimation._orig_linear_model_estimate):
        assert read(function) <= known
