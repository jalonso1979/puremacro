"""``estimate(method="particle_smc")``: an estimated measurement error, and the seed."""
import math
import warnings

import numpy as np
import pandas as pd

from puremacro.dsge import load_mod

_AR1 = """
var x; varexo e; parameters rho; rho = 0.5;
model; x = rho * x(-1) + e; end;
steady_state_model; x = 0; end;
shocks; var e; stderr 1; end;
varobs x;
estimated_params; rho, 0.5, uniform_pdf, , , 0, 0.99; {} end;
"""


def _data(rho=0.8, periods=60):
    rng = np.random.default_rng(3)
    x = np.zeros(periods)
    x[0] = rng.standard_normal() / math.sqrt(1.0 - rho ** 2)
    for t in range(1, periods):
        x[t] = rho * x[t - 1] + rng.standard_normal()
    return pd.DataFrame({"x": x})


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def test_the_particle_filter_reads_an_estimated_measurement_error():
    """Up to 7.1.1 the estimated ``stderr`` of an observable never reached the particle filter:
    its posterior was the prior and the other parameters absorbed the noise. The Kalman filter
    gives the exact likelihood of the same model."""
    model = load_mod(_AR1.format("stderr x, 1, uniform_pdf, , , 0.05, 3;"))
    data = _data()
    data += 0.8 * np.random.default_rng(9).standard_normal(data.shape)
    exact = _quiet(model.estimate, data, n_draws=1500, n_chains=2, burn_in=300, seed=0).summary()
    got = _quiet(model.estimate, data, method="particle_smc", n_particles_smc=80, n_stages=8,
                 n_particles_pf=300, measurement_error={"x": 0.3}, seed=0)
    weights = got.weights / got.weights.sum()
    for i, name in enumerate(got.param_names):
        mean, std = exact.loc[name, "mean"], exact.loc[name, "std"]
        assert abs(weights @ got.particles[:, i] - mean) < 0.5 * std
    noise = got.particles[:, list(got.param_names).index("ME_x")]
    spread = math.sqrt(weights @ (noise - weights @ noise) ** 2)
    assert spread < 0.35 * 2.95 / math.sqrt(12.0)       # of the prior; it was 0.84


def test_the_particle_estimation_repeats_with_its_seed():
    model, data = load_mod(_AR1.format("")), _data()
    options = dict(method="particle_smc", measurement_error={"x": 0.3}, n_particles_smc=15,
                   n_stages=3, n_particles_pf=60)
    one, two, other = (_quiet(model.estimate, data, seed=seed, **options) for seed in (7, 7, 8))
    np.testing.assert_array_equal(one.particles, two.particles)
    assert one.log_marginal_likelihood == two.log_marginal_likelihood
    assert one.log_marginal_likelihood != other.log_marginal_likelihood
