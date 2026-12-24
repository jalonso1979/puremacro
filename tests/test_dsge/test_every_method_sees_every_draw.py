"""Every estimation method against an exact likelihood, for every kind of estimated quantity.

A quantity that does not reach the likelihood has its prior as its posterior, and nothing in the
output shows it. Each cell of the table evaluates what the sampler of one method evaluates at two
values of one quantity and compares both numbers with a likelihood written out here. The method
must agree with it, or name the quantity in a warning or an error.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import multivariate_normal, norm

import puremacro.dsge.estimate as estimate_module
import puremacro.dsge.nuts as nuts_module
import puremacro.dsge.smc as smc_module
from puremacro.dsge import OccBinConstraint, SMCSampler, load_mod
from puremacro.dsge.build import ModelError
from puremacro.dsge.priors import UniformPrior, log_prior

_MOD = """
var x z r; varexo e u; parameters rho k b se su c sz;
rho = 0.6; b = 0.4; k = 0.8; se = 1; su = 0.5; c = 0.3; sz = {sz};
model(linear);
  x = rho*x(-1) + e;
  z = 0.3*z(-1) + k*x - 0.7*r + u;
  r = {rate};
end;
steady_state_model; {block} x = 0; r = {bound}; z = -r; end;
shocks;
  var e; stderr se; var u = su^2; corr e, u = c;
  var z; stderr sz; {noise}
end;
varobs x z;
{estimated}
"""
_CALIBRATION = dict(rho=0.6, k=0.8, se=1.0, su=0.5, c=0.3, sz=0.4)
_FLOOR = -0.4

# The row of estimated_params, the name of the result, two values, and the entry of
# _CALIBRATION that takes the value.
_QUANTITIES = {
    "parameter of the equations": ("rho", "rho", (0.3, 0.85), "rho"),
    "parameter of a standard deviation": ("se", "se", (0.5, 2.0), "se"),
    "parameter of a variance": ("su", "su", (0.3, 1.5), "su"),
    "parameter of a correlation": ("c", "c", (-0.6, 0.8), "c"),
    "stderr of a shock": ("stderr e", "SE_e", (0.5, 2.0), "se"),
    "stderr of a correlated shock": ("stderr u", "SE_u", (0.3, 1.5), "su"),
    "corr": ("corr e, u", "CORR_e_u", (-0.6, 0.8), "c"),
    "measurement error by name": ("stderr z", "ME_z", (0.2, 1.5), "sz"),
    "measurement error by parameter": ("sz", "sz", (0.2, 1.5), "sz"),
}
#: What scales the shocks. NUTS with a constraint takes the shocks as given.
_SCALES = [q for q, row in _QUANTITIES.items() if row[3] in ("se", "su", "c")]


def _text(estimated="", *, floor=None, block="", noise="", sz=0.4):
    rate = "0.5*x" if floor is None else str(floor)
    return _MOD.format(rate=rate, bound=floor or 0.0, block=block, noise=noise, sz=sz,
                       estimated=estimated)


def _load(text, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_mod(text, **options)


def _models(quantity, floor=_FLOOR, **options):
    """The reference model with one estimated quantity, and the one at the floor."""
    row, name, _, _ = _QUANTITIES[quantity]
    low, high = (-0.95, 0.95) if name in ("rho", "c", "CORR_e_u") else (0.01, 3.0)
    start = _CALIBRATION[_QUANTITIES[quantity][3]]
    block = f"estimated_params; {row}, {start}, uniform_pdf, , , {low}, {high}; end;"
    return (_load(_text(block, **options)),
            _load(_text(block, floor=floor, **options), strict=False))


def _sample(floor=-np.inf, periods=50, seed=1):
    """Data and shocks of the model at other parameter values than the calibration."""
    p = dict(rho=0.7, k=0.5, se=1.4, su=0.8, c=-0.3, sz=0.9)
    rng = np.random.default_rng(seed)
    x = z = 0.0
    rows = []
    for _ in range(periods):
        one, two, error = rng.standard_normal(3)
        e, u = p["se"] * one, p["su"] * (p["c"] * one + np.sqrt(1 - p["c"] ** 2) * two)
        x = p["rho"] * x + e
        z = 0.3 * z + p["k"] * x - 0.7 * max(0.5 * x, floor) + u
        rows.append((x, z + p["sz"] * error, e, u))
    return pd.DataFrame(rows, columns=["x", "z", "e", "u"])


def _state_covariance(p):
    slope = p["k"] - 0.35
    move = np.array([[p["rho"], 0.0], [slope * p["rho"], 0.3]])
    impact = np.array([[1.0, 0.0], [slope, 1.0]])
    cross = p["c"] * p["se"] * p["su"]
    shocks = np.array([[p["se"] ** 2, cross], [cross, p["su"] ** 2]])
    return move, solve_discrete_lyapunov(move, impact @ shocks @ impact.T)


def _linear(data, p, *, noise_x=0.0, ridge=0.0):
    """The joint normal density of the whole sample when the constraint never binds."""
    move, block = _state_covariance(p)
    periods = len(data)
    joint = np.zeros((2 * periods, 2 * periods))
    for lag in range(periods):
        for t in range(periods - lag):
            joint[2 * (t + lag):2 * (t + lag) + 2, 2 * t:2 * t + 2] = block
            joint[2 * t:2 * t + 2, 2 * (t + lag):2 * (t + lag) + 2] = block.T
        block = move @ block
    joint += np.diag(np.tile([noise_x ** 2 + ridge, p["sz"] ** 2 + ridge], periods))
    return multivariate_normal(np.zeros(2 * periods), joint).logpdf(data[["x", "z"]].to_numpy().ravel())


def _at_the_floor(data, p, floor=_FLOOR):
    """``x`` is observed, so the dates at the floor are known: its density times that of ``z``."""
    x, z = data["x"].to_numpy(), data["z"].to_numpy()
    _, start = _state_covariance(p)
    assert 0.5 * x[0] > floor
    total = norm.logpdf(x[0], 0.0, np.sqrt(start[0, 0]))
    mean, var = start[1, 0] / start[0, 0] * x[0], start[1, 1] - start[1, 0] ** 2 / start[0, 0]
    for t in range(len(x)):
        if t:
            e = x[t] - p["rho"] * x[t - 1]
            total += norm.logpdf(e, 0.0, p["se"])
            mean = (0.3 * mean + p["k"] * x[t] - 0.7 * max(0.5 * x[t], floor)
                    + p["c"] * p["su"] / p["se"] * e)
            var = 0.09 * var + p["su"] ** 2 * (1.0 - p["c"] ** 2)
        whole = var + p["sz"] ** 2
        total += norm.logpdf(z[t], mean, np.sqrt(whole))
        mean, var = mean + var / whole * (z[t] - mean), var * (1.0 - var / whole)
    return total


def _given_shocks(data, p, *, noise_x, floor=_FLOOR):
    """The path that the given shocks produce, plus independent measurement errors."""
    x = z = total = 0.0
    for row in data.itertuples():
        x = p["rho"] * x + row.e
        z = 0.3 * z + p["k"] * x - 0.7 * max(0.5 * x, floor) + row.u
        total += norm.logpdf(row.x, x, noise_x) + norm.logpdf(row.z, z, p["sz"])
    return total


class _Captured(Exception):
    pass


def _target(monkeypatch, method, call):
    """The function that the sampler of ``method`` evaluates in ``call``."""
    module, name = {"nuts": (nuts_module, "nuts_sample"), "particle_smc": (smc_module, "smc_estimate"),
                    }.get(method, (estimate_module, "random_walk_metropolis"))
    got = []

    def capture(function, *args, **kwargs):
        got.append(function)
        raise _Captured

    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        patch.setattr(module, name, capture)
        with pytest.raises(_Captured):
            call()
    return got[0]


def _log_likelihoods(monkeypatch, method, name, values, call, priors=None):
    """The likelihood inside the target of ``method`` at each value of ``name``."""
    target = _target(monkeypatch, method, call)
    out = []
    for value in values:
        got = target(np.array([value]))
        got = float(got[0] if isinstance(got, tuple) else got)
        out.append(got if method == "particle_smc" else got - log_prior({name: value}, priors))
    return np.array(out)


def _estimate(model, data, method, **options):
    return lambda: model.estimate(data, method=method, mode_compute="none", n_draws=2, burn_in=1,
                                  n_chains=1, seed=0, **options)


def _points(quantity):
    _, _, values, entry = _QUANTITIES[quantity]
    return values, [{**_CALIBRATION, entry: value} for value in values]


def _check(got, exact, tolerance=1e-6):
    assert abs(exact[0] - exact[1]) > max(1.0, 5.0 * tolerance), "these two values do not tell the likelihood from a flat one"
    np.testing.assert_allclose(got, exact, rtol=0, atol=tolerance)


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("quantity", _QUANTITIES)
@pytest.mark.parametrize("method", ["kalman", "nuts", "SMCSampler"])
def test_the_linear_methods(method, quantity, monkeypatch):
    model, _ = _models(quantity)
    name, data = _QUANTITIES[quantity][1], _sample()
    values, points = _points(quantity)
    if method == "SMCSampler":
        target = SMCSampler(model, data, ["x", "z"], ridge=1e-4)._log_lik
        got = [target({name: value}) for value in values]
        return _check(got, [_linear(data, p, ridge=1e-4) for p in points])
    got = _log_likelihoods(monkeypatch, method, name, values, _estimate(model, data, method),
                           model._estimated_params.priors())
    _check(got, [_linear(data, p) for p in points])


@pytest.mark.parametrize("quantity", _QUANTITIES)
@pytest.mark.parametrize("binds", [False, True])
def test_the_piecewise_filter(binds, quantity, monkeypatch):
    """With a floor that is never reached it is the linear filter; with one that is, the closed form."""
    floor = _FLOOR if binds else -50.0
    model, at_floor = _models(quantity, floor)
    name, data = _QUANTITIES[quantity][1], _sample(floor)
    assert (0.5 * data["x"] < floor).sum() == (13 if binds else 0)
    values, points = _points(quantity)
    call = _estimate(model, data, "piecewise_kalman", m_constrained_dict={"floor": at_floor},
                     constraints={"floor": OccBinConstraint("r", floor, "<")})
    got = _log_likelihoods(monkeypatch, "piecewise_kalman", name, values, call,
                           model._estimated_params.priors())
    _check(got, [_at_the_floor(data, p) if binds else _linear(data, p) for p in points], 1e-5)


@pytest.mark.parametrize("quantity", _QUANTITIES)
def test_nuts_with_a_constraint(quantity, monkeypatch):
    """Its likelihood takes the shocks as given: what scales them has no effect, and it says so."""
    model, at_floor = _models(quantity)
    name, data = _QUANTITIES[quantity][1], _sample(_FLOOR)
    values, points = _points(quantity)
    call = _estimate(model, data, "nuts", m_constrained_dict=at_floor, tau=1e-4, sigma_meas=0.5,
                     constraint=OccBinConstraint("r", _FLOOR, "<"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = _log_likelihoods(monkeypatch, "nuts", name, values, call, model._estimated_params.priors())
    named = [w for w in caught if "their posterior is their prior" in str(w.message)]
    if quantity in _SCALES:
        assert named and f"['{name}']" in str(named[0].message)
        assert got[0] == got[1]
        return
    assert not named
    _check(got, [_given_shocks(data, p, noise_x=0.5) for p in points], 0.05)


@pytest.mark.parametrize("computed, line", [
    ("k", "k = 2*b;"), ("su", "su = b + 0.1;"), ("sz", "sz = b;")])
def test_a_parameter_computed_by_the_steady_state_block(computed, line):
    """The model keeps the declared value of such a parameter at every draw, and loading says so."""
    with pytest.warns(UserWarning, match=f"steady_state_model block computes {computed}, but the model"):
        load_mod(_text("estimated_params; b, 0.4, uniform_pdf, , , 0.01, 3; end;", block=line))


# ---------------------------------------------------------------------------
# Values that are held fixed, or given when the file is loaded
# ---------------------------------------------------------------------------

_AT = {"se": 1.5, "sz": 0.9}


@pytest.mark.parametrize("how", ["fixed", "loaded"])
def test_a_measurement_error_that_is_held_fixed_or_loaded(how, monkeypatch):
    """The piecewise filter takes the values of the shocks block at the same point as the linear one."""
    data = _sample(-50.0)
    exact = _linear(data, {**_CALIBRATION, **_AT})
    constraint = dict(constraints={"floor": OccBinConstraint("r", -50.0, "<")})
    if how == "fixed":
        model, at_floor = _models("parameter of the equations", -50.0)
        name, value, options = "rho", 0.6, dict(fixed_params=_AT)
        priors = model._estimated_params.priors()
    else:       # the estimated names have the value that params= gave them
        model = _load(_text(), params=_AT)
        at_floor = _load(_text(floor=-50.0), params=_AT, strict=False)
        name, value, options = "se", 1.5, dict(fixed_params={"sz": 0.9})
        priors = {"se": UniformPrior(0.01, 3.0), "sz": UniformPrior(0.01, 3.0)}
        for method, extra in (("kalman", {}),
                              ("piecewise_kalman", dict(m_constrained_dict={"floor": at_floor}, **constraint))):
            target = _target(monkeypatch, method, _estimate(model, data, method, priors=priors, **extra))
            got = target(np.array([1.5, 0.9])) - log_prior(_AT, priors)
            assert got == pytest.approx(exact, abs=1e-5), method
        return
    got = _log_likelihoods(monkeypatch, "piecewise_kalman", name, [value], _estimate(
        model, data, "piecewise_kalman", m_constrained_dict={"floor": at_floor}, **constraint, **options),
        priors)
    assert got[0] == pytest.approx(exact, abs=1e-5)
