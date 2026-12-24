"""Measurement error a particle filter has to add must be visible.

The model is linear and Gaussian, so the Kalman filter with the same measurement error
gives the exact log-likelihood the particle filters approximate.
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.linalg
import scipy.stats

from puremacro.dsge import load_mod
from puremacro.dsge.particle_filter import particle_filter, tempered_particle_filter
from puremacro.dsge.priors import BetaPrior
from puremacro.dsge.smc import SMCSampler, bootstrap_particle_filter

_MOD = """
var x z;
varexo ex ez;
parameters rx rz;
rx = 0.8; rz = 0.5;
model;
  x = rx * x(-1) + ex;
  z = rz * z(-1) + 0.4 * x + ez;
end;
steady_state_model; x = 0; z = 0; end;
shocks; var ex; stderr 1; var ez; stderr 0.05; end;
varobs x z;
"""
_OBS = ["x", "z"]


@pytest.fixture(scope="module")
def model():
    return load_mod(_MOD)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    x, z = np.zeros(90), np.zeros(90)
    for t in range(1, 90):
        x[t] = 0.8 * x[t - 1] + rng.standard_normal()
        z[t] = 0.5 * z[t - 1] + 0.4 * x[t] + 0.05 * rng.standard_normal()
    return pd.DataFrame({"x": x, "z": z}).iloc[30:].reset_index(drop=True)


@pytest.mark.parametrize("run", [particle_filter, tempered_particle_filter])
def test_the_default_noise_is_reported_and_is_part_of_the_likelihood(model, data, run):
    """Kalman with the reported noise is the exact value; without noise it is far away."""
    with pytest.warns(UserWarning, match=r"no measurement_error given.*15%.*x 0\.\d+, z 0\.\d+"):
        res = run(model, data, _OBS, n_particles=4_000, seed=0)
    expected = 0.15 * data.to_numpy().std(axis=0)
    np.testing.assert_allclose(res.measurement_error_std[_OBS], expected, rtol=1e-12)
    with_noise = model.smoother(data, measurement_error=dict(zip(_OBS, expected))).loglik
    without = model.smoother(data).loglik
    assert res.log_likelihood == pytest.approx(with_noise, abs=1.5)
    assert abs(with_noise - without) > 10.0


def test_explicit_noise_is_silent_and_a_gap_is_not(model, data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = particle_filter(model, data, _OBS, n_particles=500, seed=0,
                               measurement_error={"x": 0.2, "z": 0.1})
    with pytest.warns(UserWarning, match=r"no entry for \['z'\].*\['Z'\] match no observable"):
        gap = particle_filter(model, data, _OBS, n_particles=500, seed=0,
                              measurement_error={"x": 0.2, "Z": 0.3})
    assert gap.log_likelihood == full.log_likelihood          # 0.1 is what fills the gap


def test_a_covariance_passed_as_an_array_is_not_changed(model, data):
    """The filter used to add its ridge to the caller's own matrix, once per call."""
    R = np.diag([0.04, 0.01])
    first = particle_filter(model, data, _OBS, n_particles=300, seed=0, measurement_error=R)
    second = particle_filter(model, data, _OBS, n_particles=300, seed=0, measurement_error=R)
    np.testing.assert_array_equal(R, np.diag([0.04, 0.01]))
    assert first.log_likelihood == second.log_likelihood


def test_particle_smc_says_it_once(model, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.estimate(data.iloc[:25], priors={"rx": BetaPrior(0.7, 0.1)}, method="particle_smc",
                       n_particles_pf=60, n_particles_smc=12, n_stages=2, seed=0)
    noise = [w for w in caught if "no measurement_error given" in str(w.message)]
    assert len(noise) == 1
    assert "estimate_dsge(method='particle_smc')" in str(noise[0].message)


def test_an_observation_out_of_reach_is_reported(model, data):
    far = data.copy()
    far.loc[10, "x"] = 500.0
    with pytest.warns(UserWarning, match=r"in 1 period.*position 10.*cut off at -200 log points.*"
                                         r"log_likelihood is too high"):
        res = particle_filter(model, far, _OBS, n_particles=200, seed=0,
                              measurement_error={"x": 0.2, "z": 0.1})
    assert res.capped_periods == (10,)
    assert res.log_likelihood_contributions.iloc[10] == -200.0


def test_the_bootstrap_filter_states_its_own_cut_off():
    """Its cut-off is -100 for the period, whatever the number of observables."""
    class Solution:
        state_names, control_names, shock_names = ("x", "z"), (), ("ex", "ez")
        G, N = np.diag([0.8, 0.5]), np.eye(2)
        F, L = np.zeros((0, 2)), np.zeros((0, 2))
        steady_state = np.zeros(2)

    y = np.random.default_rng(0).standard_normal((10, 2))
    y[9] = 300.0
    options = dict(n_particles=300, seed=0, measurement_error={"x": 0.2, "z": 0.1})
    before = bootstrap_particle_filter(Solution(), y[:9], _OBS, **options)[0]
    with pytest.warns(UserWarning, match="in 1 period.*position 9.*cut off at -100 log points"):
        after = bootstrap_particle_filter(Solution(), y, _OBS, **options)[0]
    assert after - before == pytest.approx(-100.0, abs=1e-9)


def test_particle_smc_reports_observations_out_of_reach_once(model, data):
    far = data.iloc[:25].copy()
    far.loc[10, "x"] = 500.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.estimate(far, priors={"rx": BetaPrior(0.7, 0.1)}, method="particle_smc",
                       n_particles_pf=60, n_particles_smc=12, n_stages=2, seed=0,
                       measurement_error={"x": 0.2, "z": 0.1})
    cut = [str(w.message) for w in caught if "cut off" in str(w.message)]
    assert len(cut) == 1
    assert "estimate_dsge(method='particle_smc')" in cut[0]
    assert "at position 10" in cut[0] and "-200 log points" in cut[0]


def test_the_bootstrap_filter_names_an_unknown_observable(data):
    """It used to match an unknown name with whichever variable came in that position."""
    class Solution:
        state_names, control_names, shock_names = ("x",), (), ("e",)
        G, N = np.array([[0.8]]), np.eye(1)
        F, L = np.zeros((0, 1)), np.zeros((0, 1))
        steady_state = np.zeros(1)

    with pytest.raises(ValueError, match="observable 'w' is not a variable"):
        bootstrap_particle_filter(Solution(), data[["x"]].to_numpy(), ["w"], n_particles=20,
                                  measurement_error={"w": 0.1})


# --- SMCSampler: the Kalman likelihood of the model that was declared ---------
#
# Up to 7.1.1 a variance of 1e-4 in the units of the data (at least 1e-5) was added to the
# measurement error of every observable, declared or not. The exact value below is the
# Gaussian density of the whole sample, built from the autocovariances of the model.

def _exact_loglik(y, transition, shock_cov, noise_variances):
    y = np.asarray(y, dtype=float)
    n_dates, n_obs = y.shape
    block = [scipy.linalg.solve_discrete_lyapunov(transition, shock_cov)]
    for _ in range(n_dates - 1):
        block.append(transition @ block[-1])
    cov = np.zeros((n_dates * n_obs, n_dates * n_obs))
    for t in range(n_dates):
        for u in range(t + 1):
            cov[t * n_obs:(t + 1) * n_obs, u * n_obs:(u + 1) * n_obs] = block[t - u]
            cov[u * n_obs:(u + 1) * n_obs, t * n_obs:(t + 1) * n_obs] = block[t - u].T
    cov += np.kron(np.eye(n_dates), np.diag(noise_variances))
    return scipy.stats.multivariate_normal(np.zeros(y.size), cov).logpdf(y.ravel())


_TWO_SHOCKS = (np.array([[0.8, 0.0], [0.32, 0.5]]),
               np.array([[1.0, 0.4], [0.4, 0.16 + 0.05 ** 2]]))
_PRIOR = {"rx": BetaPrior(0.7, 0.1)}


@pytest.mark.parametrize("sd", [0.02, 0.005])
def test_smc_sampler_uses_the_declared_measurement_error(model, data, sd):
    """With 1e-4 added, the value was 0.5 and 0.4 log points below the exact one."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler = SMCSampler(model, data, _OBS, priors=_PRIOR,
                             measurement_error={"x": sd, "z": sd})
    exact = _exact_loglik(data, *_TWO_SHOCKS, [sd ** 2, sd ** 2])
    assert sampler._log_lik({"rx": 0.8}) == pytest.approx(exact, abs=1e-6)


def test_smc_sampler_reads_a_vector_of_standard_deviations(model, data):
    """In the order of varobs. An array gave no draw a likelihood, without saying why."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler = SMCSampler(model, data, _OBS, priors=_PRIOR,
                             measurement_error=np.array([0.02, 0.05]))
    exact = _exact_loglik(data, *_TWO_SHOCKS, [0.02 ** 2, 0.05 ** 2])
    assert sampler._log_lik({"rx": 0.8}) == pytest.approx(exact, abs=1e-6)
    with pytest.raises(ValueError, match=r"measurement_error takes standard deviations.*of shape \(2, 2\)"):
        SMCSampler(model, data, _OBS, priors=_PRIOR, measurement_error=np.diag([0.02, 0.05]))


@pytest.mark.parametrize("unit, ridge", [(1.0, 1e-4), (1e-3, 1e-4), (1.0, 1e-2)])
def test_smc_sampler_adds_no_measurement_error_of_its_own(data, unit, ridge):
    """As many shocks as series: the likelihood exists, in any unit, and nothing warns.

    In thousandths the value was 530 log points too low and almost flat in rx.
    """
    scaled = load_mod(_MOD.replace("var ex; stderr 1; var ez; stderr 0.05;",
                                   f"var ex; stderr {unit!r}; var ez; stderr {0.05 * unit!r};"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler = SMCSampler(scaled, data * unit, _OBS, priors=_PRIOR, ridge=ridge)
    exact = _exact_loglik(data * unit, _TWO_SHOCKS[0], _TWO_SHOCKS[1] * unit ** 2, [0.0, 0.0])
    assert sampler._log_lik({"rx": 0.8}) == pytest.approx(exact, abs=1e-6)


_ONE_SHOCK = """
var x z;
varexo ex;
parameters rx;
rx = 0.8;
model;
  x = rx * x(-1) + ex;
  z = 0.4 * x;
end;
steady_state_model; x = 0; z = 0; end;
shocks; var ex; stderr 1; end;
varobs x z;
"""
_ONE_SHOCK_MATRICES = (np.array([[0.8, 0.0], [0.32, 0.0]]), np.array([[1.0, 0.4], [0.4, 0.16]]))


@pytest.mark.parametrize("how", ["argument", "shocks block", "estimated"])
def test_smc_sampler_counts_a_measurement_error_as_a_source_of_noise(data, how):
    """One shock and one measurement error for two series: nothing more is needed."""
    text, noise, point = _ONE_SHOCK, None, {"rx": 0.8}
    if how == "argument":
        noise = {"z": 0.1}
    elif how == "shocks block":
        text = text.replace("stderr 1; end;", "stderr 1; var z; stderr 0.1; end;")
    else:
        text += "estimated_params; rx, beta_pdf, 0.7, 0.1; stderr z, inv_gamma_pdf, 0.1, 2; end;"
        point["ME_z"] = 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler = SMCSampler(load_mod(text), data, _OBS, measurement_error=noise,
                             priors=None if how == "estimated" else _PRIOR)
    exact = _exact_loglik(data, *_ONE_SHOCK_MATRICES, [0.0, 0.01])
    assert sampler._log_lik(point) == pytest.approx(exact, abs=1e-6)


def test_smc_sampler_reports_the_ridge_of_a_model_with_too_few_shocks(data):
    """This case is as before: the ridge is a variance, at least 1e-3, and it is reported."""
    with pytest.warns(UserWarning, match=r"1 shocks and 0 measurement errors for 2 "
                                         r"observables.*variance of 0\.001 "):
        sampler = SMCSampler(load_mod(_ONE_SHOCK), data, _OBS, priors=_PRIOR)
    exact = _exact_loglik(data, *_ONE_SHOCK_MATRICES, [1e-3, 1e-3])
    assert sampler._log_lik({"rx": 0.8}) == pytest.approx(exact, abs=1e-6)


_IDENTITY = """
var c i y;
varexo ec ei eg;
parameters rc;
rc = 0.8;
model;
  c = rc * c(-1) + ec;
  i = 0.5 * i(-1) + ei;
  y = c + i + 0 * eg;
end;
steady_state_model; c = 0; i = 0; y = 0; end;
shocks; var ec; stderr 1; var ei; stderr 0.5; var eg; stderr 1; end;
varobs c i y;
"""
_IDENTITY_MATRICES = (np.array([[0.8, 0.0, 0.0], [0.0, 0.5, 0.0], [0.8, 0.5, 0.0]]),
                      np.array([[1.0, 0.0, 1.0], [0.0, 0.25, 0.25], [1.0, 0.25, 1.25]]))


@pytest.fixture(scope="module")
def accounts():
    rng = np.random.default_rng(0)
    c, i = np.zeros(80), np.zeros(80)
    for t in range(1, 80):
        c[t] = 0.8 * c[t - 1] + rng.standard_normal()
        i[t] = 0.5 * i[t - 1] + 0.5 * rng.standard_normal()
    return pd.DataFrame({"c": c, "i": i, "y": c + i}).iloc[20:].reset_index(drop=True)


def test_smc_sampler_reports_the_ridge_of_an_observed_identity(accounts):
    """Three shocks for three series, but y = c + i: no likelihood without the ridge.

    The value is the one of 7.1.1, which added the ridge without a word.
    """
    with pytest.warns(UserWarning, match=r"exactly related.*variance of 0\.0001 "):
        sampler = SMCSampler(load_mod(_IDENTITY), accounts, ["c", "i", "y"],
                             priors={"rc": BetaPrior(0.7, 0.1)})
    exact = _exact_loglik(accounts, *_IDENTITY_MATRICES, [1e-4, 1e-4, 1e-4])
    assert sampler._log_lik({"rc": 0.8}) == pytest.approx(exact, abs=1e-6)


def test_smc_sampler_adds_nothing_to_an_identity_observed_with_error(accounts):
    noisy = accounts.assign(y=accounts["y"] + 0.05 * np.random.default_rng(1).standard_normal(60))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler = SMCSampler(load_mod(_IDENTITY), noisy, ["c", "i", "y"],
                             priors={"rc": BetaPrior(0.7, 0.1)}, measurement_error={"y": 0.05})
    exact = _exact_loglik(noisy, *_IDENTITY_MATRICES, [0.0, 0.0, 0.05 ** 2])
    assert sampler._log_lik({"rc": 0.8}) == pytest.approx(exact, abs=1e-6)


_UNIT_ROOT = """
var x z;
varexo ex ez;
parameters rz;
rz = 0.5;
model;
  x = x(-1) + ex;
  z = rz * z(-1) + 0.4 * (x - x(-1)) + ez;
end;
steady_state_model; x = 0; z = 0; end;
shocks; var ex; stderr 1; var ez; stderr 0.5; end;
varobs x z;
"""


def _diffuse_loglik(y, ssm, scale=1e6):
    """Gaussian density of the whole sample when the first state has covariance scale * I."""
    y = np.asarray(y, dtype=float)
    n_dates, n_obs = y.shape
    shocks = ssm.R @ ssm.Q @ ssm.R.T
    variance = [scale * np.eye(ssm.T.shape[0])]
    for _ in range(n_dates - 1):
        variance.append(ssm.T @ variance[-1] @ ssm.T.T + shocks)
    cov = np.zeros((n_dates * n_obs, n_dates * n_obs))
    for u in range(n_dates):
        moved = variance[u]
        for t in range(u, n_dates):
            block = ssm.Z @ moved @ ssm.Z.T
            cov[t * n_obs:(t + 1) * n_obs, u * n_obs:(u + 1) * n_obs] = block
            cov[u * n_obs:(u + 1) * n_obs, t * n_obs:(t + 1) * n_obs] = block.T
            moved = ssm.T @ moved
    cov += np.kron(np.eye(n_dates), ssm.H)
    return scipy.stats.multivariate_normal(np.tile(ssm.d, n_dates), cov).logpdf(y.ravel())


def test_smc_sampler_has_a_likelihood_for_a_model_with_a_unit_root():
    """The first state of such a draw is diffuse, as in model.estimate.

    Every draw stopped with AttributeError; up to 7.1.1 it counted as a draw without a
    likelihood, and the posterior returned was the prior.
    """
    from puremacro.dsge.observation import make_state_space_from_varobs

    rng = np.random.default_rng(5)
    x, z = np.cumsum(rng.standard_normal(50)), np.zeros(50)
    for t in range(1, 50):
        z[t] = 0.5 * z[t - 1] + 0.4 * (x[t] - x[t - 1]) + 0.5 * rng.standard_normal()
    walk = pd.DataFrame({"x": x, "z": z})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler = SMCSampler(load_mod(_UNIT_ROOT), walk, _OBS, priors={"rz": BetaPrior(0.5, 0.15)},
                             n_particles=60, n_stages=4, seed=0)
        solved = {rz: load_mod(_UNIT_ROOT.replace("rz = 0.5", f"rz = {rz}")) for rz in (0.3, 0.7)}
    said = []
    for rz, model in solved.items():
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            value = sampler._log_lik({"rz": rz})
        said.append(sum("SMCSampler" in str(w.message) and "1e6 * I" in str(w.message)
                        for w in seen))
        exact = _diffuse_loglik(walk, make_state_space_from_varobs(model, _OBS))
        assert value == pytest.approx(exact, abs=1e-5)
    assert said == [1, 0]                                  # once, not at every draw
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sampler.sample()
    assert 0.2 < float(res.posterior_summary.loc["rz", "mean"]) < 0.8
    assert float(res.posterior_summary.loc["rz", "std"]) < 0.12       # the prior has 0.15


# --- the filters add nothing to a covariance that has a density ---------------
#
# Up to 7.1.1 `ridge` was a variance in the units of the data, added to every
# measurement variance and to the covariance of the first state: 1e-6, or 1e-4 in
# bootstrap_particle_filter. In logs or decimals the noise is often smaller than that.

_FILTERS = {
    "bootstrap": lambda *a, **k: particle_filter(*a, **k),
    "auxiliary": lambda *a, **k: particle_filter(*a, method="auxiliary", **k),
    "tempered": tempered_particle_filter,
}


@pytest.mark.parametrize("name", list(_FILTERS))
def test_the_likelihood_is_the_kalman_one_in_small_units(data, name):
    """Divided by 1,000 the noise has variances of 4e-8 and 1e-8."""
    noise = {"x": 0.2, "z": 0.1}
    unit = 1e-3
    small = load_mod(_MOD.replace("var ex; stderr 1; var ez; stderr 0.05;",
                                  "var ex; stderr 0.001; var ez; stderr 0.00005;"))
    small_noise = {k: v * unit for k, v in noise.items()}
    exact = small.smoother(data * unit, measurement_error=small_noise).loglik
    res = _FILTERS[name](small, data * unit, _OBS, n_particles=6_000, seed=0,
                         measurement_error=small_noise)
    assert res.log_likelihood == pytest.approx(exact, abs=1.5)
    np.testing.assert_allclose(res.measurement_error_std[_OBS], [2e-4, 1e-4], rtol=1e-12)


@pytest.mark.parametrize("name", list(_FILTERS))
def test_the_likelihood_does_not_depend_on_the_units(model, data, name):
    """The same draws in other units: only the constant T * k * log(unit) changes."""
    noise, unit = {"x": 0.2, "z": 0.1}, 1e-4
    small = load_mod(_MOD.replace("var ex; stderr 1; var ez; stderr 0.05;",
                                  "var ex; stderr 0.0001; var ez; stderr 0.000005;"))
    options = dict(n_particles=400, seed=1)
    one = _FILTERS[name](model, data, _OBS, measurement_error=noise, **options)
    two = _FILTERS[name](small, data * unit, _OBS,
                         measurement_error={k: v * unit for k, v in noise.items()}, **options)
    moved = two.log_likelihood + data.size * np.log(unit)
    assert moved == pytest.approx(one.log_likelihood, abs=1e-6)


def test_the_bootstrap_filter_does_not_depend_on_the_units_either(data):
    def loglik(unit):
        solution = SimpleNamespace(
            state_names=("x", "z"), control_names=(), shock_names=("ex", "ez"),
            G=np.array([[0.8, 0.0], [0.32, 0.5]]), N=np.array([[1.0, 0.0], [0.4, 1.0]]),
            F=np.zeros((0, 2)), L=np.zeros((0, 2)), steady_state=np.zeros(2),
            shock_cov=np.diag([1.0, 0.05 ** 2]) * unit ** 2)
        return bootstrap_particle_filter(
            solution, data.to_numpy() * unit, _OBS, n_particles=6_000, seed=1,
            measurement_error={"x": 0.2 * unit, "z": 0.1 * unit})[0]

    assert loglik(1e-4) + data.size * np.log(1e-4) == pytest.approx(loglik(1.0), abs=1e-6)


@pytest.mark.parametrize("name", list(_FILTERS))
def test_a_series_without_noise_gets_a_reported_share_of_its_variance(model, data, name):
    noise = {"x": 0.2, "z": 0.0}
    with pytest.warns(UserWarning, match=r"measurement error of \['z'\] is zero.*z 0\.\d+") as seen:
        res = _FILTERS[name](model, data, _OBS, n_particles=300, seed=0, ridge=1e-3,
                             measurement_error=noise)
    assert sum("is zero" in str(w.message) for w in seen) == 1
    expected = np.sqrt(1e-3) * data["z"].to_numpy().std()
    assert res.measurement_error_std["z"] == pytest.approx(expected, rel=1e-12)
    assert res.measurement_error_std["x"] == pytest.approx(0.2, rel=1e-12)


def test_exactly_related_errors_get_a_share_of_their_own_variances(model, data):
    R = np.outer([0.2, 1e-3], [0.2, 1e-3])
    res = particle_filter(model, data, _OBS, n_particles=300, seed=0, ridge=1e-4,
                          measurement_error=R)
    np.testing.assert_allclose(res.measurement_error_std[_OBS] ** 2,
                               np.diag(R) * (1.0 + 1e-4), rtol=1e-12)


@pytest.mark.parametrize("name", list(_FILTERS) + ["bootstrap_particle_filter"])
def test_exactly_related_errors_are_reported(model, data, name):
    """Their covariance has no density. The share that is added was not mentioned."""
    R = np.outer([0.2, 0.1], [0.2, 0.1])
    with pytest.warns(UserWarning, match=r"measurement errors of \['x', 'z'\] are exactly "
                                         r"related.*1e-06 of each variance.*ridge") as seen:
        if name == "bootstrap_particle_filter":
            solution = SimpleNamespace(
                state_names=("x", "z"), control_names=(), shock_names=("ex", "ez"),
                G=np.array([[0.8, 0.0], [0.32, 0.5]]), N=np.array([[1.0, 0.0], [0.4, 1.0]]),
                F=np.zeros((0, 2)), L=np.zeros((0, 2)), steady_state=np.zeros(2),
                shock_cov=np.diag([1.0, 0.05 ** 2]))
            bootstrap_particle_filter(solution, data.to_numpy(), _OBS, n_particles=100, seed=0,
                                      measurement_error=R, ridge=1e-6)
        else:
            _FILTERS[name](model, data, _OBS, n_particles=100, seed=0, measurement_error=R)
    assert sum("exactly related" in str(w.message) for w in seen) == 1


def test_only_the_related_errors_are_named_and_others_are_left_alone():
    from puremacro.dsge.particle_filter import _with_density
    y = np.random.default_rng(0).standard_normal((30, 3))
    R = np.zeros((3, 3))
    R[:2, :2] = np.outer([0.2, 1e-3], [0.2, 1e-3])
    R[2, 2] = 0.3 ** 2
    with pytest.warns(UserWarning, match=r"measurement errors of \['a', 'b'\] are exactly"):
        out = _with_density("particle_filter", R, 0.01, ["a", "b", "c"], y)
    np.testing.assert_allclose(out, R + 0.01 * np.diag(np.diag(R)), rtol=1e-12)
    full = np.array([[0.04, 0.019], [0.019, 0.01]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _with_density("particle_filter", full, 0.01, ["a", "b"], y[:, :2]) is full


def test_covariance_factor_reproduces_singular_covariances():
    from puremacro.dsge.particle_filter import _covariance_factor
    rng = np.random.default_rng(0)
    wide = rng.standard_normal((5, 2)) * np.array([1e3, 1.0, 1e-4, 1.0, 0.0])[:, None]
    for cov in (wide @ wide.T, np.array([[1.0, -1.0], [-1.0, 1.0]]), np.zeros((2, 2)),
                np.array([[2.0, 0.3], [0.3, 1.0]])):
        size = np.sqrt(np.maximum(np.diag(cov), np.finfo(float).tiny))
        factor = _covariance_factor(cov)
        np.testing.assert_allclose((factor @ factor.T) / np.outer(size, size),
                                   cov / np.outer(size, size), atol=1e-12)
