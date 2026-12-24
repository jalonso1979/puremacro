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
# A parameter that the steady_state_model block computes from the estimated b: the row also has
# the line of the block and the entry of _CALIBRATION as a function of b.
_QUANTITIES = {quantity: (*row, "", float) for quantity, row in _QUANTITIES.items()}
_QUANTITIES.update({
    "computed parameter of the equations": ("b", "b", (0.15, 0.6), "k", "k = 2*b;", lambda b: 2.0 * b),
    "computed parameter of a variance": ("b", "b", (0.2, 1.4), "su", "su = b + 0.1;", lambda b: b + 0.1),
    "computed measurement error": ("b", "b", (0.2, 1.5), "sz", "sz = b;", lambda b: b),
})
#: Values for the particle filter, near enough to the data for 20,000 particles: by entry of
#: _CALIBRATION, with this error of z at the calibration and this one of x.
_NEAR = {"rho": (-0.3, 0.8), "se": (0.6, 2.0), "su": (0.5, 2.5), "c": (-0.6, 0.6), "sz": (1.2, 2.9)}
_NEAR_SZ, _NEAR_X = 0.8, 1.0
#: The same for b, by the entry that it computes.
_NEAR_B = {"k": (0.1, 0.65), "su": (0.4, 2.4), "sz": (1.2, 2.9)}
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
    row, name, _, entry, line, _ = _QUANTITIES[quantity]
    low, high = (-0.95, 0.95) if name in ("rho", "c", "CORR_e_u") else (0.01, 3.0)
    start = 0.4 if line else _CALIBRATION[entry]
    block = f"estimated_params; {row}, {start}, uniform_pdf, , , {low}, {high}; end;"
    return (_load(_text(block, block=line, **options)),
            _load(_text(block, floor=floor, block=line, **options), strict=False))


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
    _, _, values, entry, _, entry_of = _QUANTITIES[quantity]
    return values, [{**_CALIBRATION, entry: entry_of(value)} for value in values]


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
        target = SMCSampler(model, data, ["x", "z"])._log_lik
        got = [target({name: value}) for value in values]
        return _check(got, [_linear(data, p) for p in points])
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
        # A value in fixed_params does not stop a name with a prior from being estimated.
        assert "fixed_params" not in str(named[0].message) and "out of priors=" in str(named[0].message)
        assert got[0] == got[1]
        return
    assert not named
    _check(got, [_given_shocks(data, p, noise_x=0.5) for p in points], 0.05)


@pytest.mark.parametrize("quantity", _QUANTITIES)
def test_the_particle_filter(quantity, monkeypatch):
    """First order, so that the exact likelihood is known, up to the error of the simulation."""
    _, name, _, entry, line, entry_of = _QUANTITIES[quantity]
    model, _ = _models(quantity, noise=f"var x; stderr {_NEAR_X};", sz=_NEAR_SZ)
    data, values = _sample(), (_NEAR_B if line else _NEAR)[entry]
    points = [{**_CALIBRATION, "sz": _NEAR_SZ, entry: entry_of(value)} for value in values]
    call = _estimate(model, data, "particle_smc", n_particles_pf=20_000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = _log_likelihoods(monkeypatch, "particle_smc", name, values, call)
    assert not [w for w in caught if "measurement_error" in str(w.message)]
    _check(got, [_linear(data, p, noise_x=_NEAR_X) for p in points], 0.6)


# ---------------------------------------------------------------------------
# A computed parameter that sets the steady state of the rate, and so the floor
# ---------------------------------------------------------------------------

_RATE = """
var x r y; varexo e u; parameters beta rho phi g rr; beta = 0.99; rho = 0.6; phi = 1.5; g = 0.8;
model; x = rho*x(-1) + e; r = {rate}; y = 0.5*y(-1) - g*(r - rr) + x + u; end;
steady_state_model; rr = 100*(1/beta - 1); x = 0; r = {level}; y = {output}; end;
shocks; var e; stderr 1; var u; stderr 0.5; end;
varobs x y;
estimated_params; beta, 0.99, uniform_pdf, , , 0.9, 0.9999; g, 0.8, uniform_pdf, , , 0, 3; end;
"""
_RATE_POINTS = ((0.995, 0.8), (0.985, 0.8), (0.98, 1.2))


def _rate_models():
    """The reference model and the one at the floor of zero, rr below the steady state of the rate."""
    model = _load(_RATE.format(rate="rr + phi*x", level="rr", output="0"))
    at_floor = _load(_RATE.format(rate="0", level="0", output="2*g*rr"), strict=False)
    return model, at_floor, OccBinConstraint("r", -float(model.steady_state["r"]), "<")


def _rate_sample(periods=60):
    """Data of that model at beta = 0.99 and g = 0.8, and its shocks."""
    rng, rr = np.random.default_rng(7), 100.0 * (1.0 / 0.99 - 1.0)
    x, y, e, u = (np.zeros(periods) for _ in range(4))
    for t in range(1, periods):
        e[t], u[t] = rng.standard_normal(), 0.5 * rng.standard_normal()
        x[t] = 0.6 * x[t - 1] + e[t]
        y[t] = 0.5 * y[t - 1] - 0.8 * (max(0.0, rr + 1.5 * x[t]) - rr) + x[t] + u[t]
    return pd.DataFrame({"x": x, "y": y, "e": e, "u": u})


def _with_a_floor_at_zero(data, beta, g):
    """``x`` and ``y`` are observed without error, so the shocks of every date are known."""
    rr, x, y = 100.0 * (1.0 / beta - 1.0), data["x"].to_numpy(), data["y"].to_numpy()
    r = np.maximum(0.0, rr + 1.5 * x)
    assert 8 < (r[1:] == 0.0).sum() < 40
    move = np.array([[0.6, 0.0], [(1.0 - 1.5 * g) * 0.6, 0.5]])
    impact = np.array([[1.0, 0.0], [1.0 - 1.5 * g, 0.5]])
    start = multivariate_normal(np.zeros(2), solve_discrete_lyapunov(move, impact @ impact.T))
    e = x[1:] - 0.6 * x[:-1]
    u = y[1:] - 0.5 * y[:-1] + g * (r[1:] - rr) - x[1:]
    return start.logpdf([x[0], y[0]]) + norm.logpdf(e).sum() + norm.logpdf(u, 0.0, 0.5).sum()


def _path_with_a_floor_at_zero(data, beta, g, noise=0.5):
    """The path that the shocks give, observed with independent errors."""
    rr, x, y, total = 100.0 * (1.0 / beta - 1.0), 0.0, 0.0, 0.0
    for row in data.itertuples():
        x = 0.6 * x + row.e
        y = 0.5 * y - g * (max(0.0, rr + 1.5 * x) - rr) + x + row.u
        total += norm.logpdf(row.x, x, noise) + norm.logpdf(row.y, y, noise)
    return total


@pytest.mark.parametrize("method", ["piecewise_kalman", "nuts"])
def test_a_computed_parameter_follows_the_draw_in_the_regime_at_the_floor(method, monkeypatch):
    """``rr`` is computed from ``beta``. The regime at the floor kept the ``rr`` of the calibration."""
    data, (model, at_floor, floor) = _rate_sample(), _rate_models()
    priors = model._estimated_params.priors()
    if method == "nuts":
        options = dict(m_constrained_dict=at_floor, constraint=floor, tau=1e-4, sigma_meas=0.5)
        exact, tolerance = _path_with_a_floor_at_zero, 0.05
    else:
        options = dict(m_constrained_dict={"floor": at_floor}, constraints={"floor": floor})
        data, exact, tolerance = data[["x", "y"]], _with_a_floor_at_zero, 1e-4
    target = _target(monkeypatch, method, _estimate(model, data, method, **options))
    got = []
    for beta, g in _RATE_POINTS:
        value = target(np.array([beta, g]))
        got.append(float(value[0] if isinstance(value, tuple) else value) - log_prior({"beta": beta, "g": g}, priors))
    reference = [exact(data, beta, g) for beta, g in _RATE_POINTS]
    assert np.ptp(reference) > 5.0
    np.testing.assert_allclose(got, reference, rtol=0, atol=tolerance)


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


# ---------------------------------------------------------------------------
# Second- and third-order solutions in the particle filter
# ---------------------------------------------------------------------------

_CURVED = """
var y a; varexo e; parameters rho g se sy; rho = 0.6; g = 0.4; se = 0.6; sy = 0.3;
model; a = rho*a(-1) + e; y = a + g*a^2; end;
steady_state_model; a = 0; y = 0; end;
shocks; var e; stderr se; var y; stderr sy; end;
varobs y;
"""

#: The same file with the curvature computed in the steady_state_model block: g = 2*h.
_CURVED_BLOCK = _CURVED.replace("parameters rho g se sy;", "parameters rho g se sy h; h = 0.2;").replace(
    "steady_state_model;", "steady_state_model; g = 2*h;")


def _curved_data(periods=150):
    rng = np.random.default_rng(3)
    a, y = 0.0, []
    for _ in range(periods):
        a = 0.6 * a + rng.standard_normal()
        y.append(a + 0.4 * a * a + 0.3 * rng.standard_normal())
    return pd.DataFrame({"y": y})


def _on_a_grid(data, *, rho=0.6, g=0.4, se=0.6, sy=0.3, points=1200):
    """The filter of the scalar state on a grid of values. Both orders solve this model exactly."""
    spread = se / np.sqrt(1.0 - rho ** 2)
    a = np.linspace(-7.0 * spread, 7.0 * spread, points)
    move = norm.pdf(a[:, None], rho * a[None, :], se) * (a[1] - a[0])
    weight, total = norm.pdf(a, 0.0, spread), 0.0
    weight = weight / weight.sum()
    for y in data["y"]:
        weight = weight * norm.pdf(y, a + g * a ** 2, sy)
        total += np.log(weight.sum())
        weight = move @ (weight / weight.sum())
    return total


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("name, entry, values", [
    ("rho", "rho", (0.2, 0.6)), ("g", "g", (0.15, 0.4)), ("se", "se", (1.1, 2.0)), ("SE_e", "se", (1.1, 2.0)),
    ("sy", "sy", (0.3, 1.2)), ("ME_y", "sy", (0.3, 1.2)), ("h", "g", (0.075, 0.2))])
def test_a_higher_order_solution_is_solved_again_at_every_draw(order, name, entry, values, monkeypatch):
    """Every particle used to go through the solution at the calibration: the posterior was the prior."""
    from puremacro.dsge.estimate import estimate

    file, times = (_CURVED_BLOCK, 2.0) if name == "h" else (_CURVED, 1.0)
    data, solution = _curved_data(), _load(file, order=order)
    base = {} if entry == "se" else {"SE_e": 1.0}
    # The error that the file declares is for the parameter that sets it.
    given = {} if name == "sy" else {"measurement_error": {"y": 0.3}}

    def call():
        estimate(solution, data, ["y"], {name: UniformPrior(0.01, 3.0)}, method="particle_smc",
                 initial_params={name: values[0]}, fixed_params=base, n_particles_pf=8000, **given)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _log_likelihoods(monkeypatch, "particle_smc", name, values, call)
    exact = [_on_a_grid(data, **{"se": 1.0, entry: times * value}) for value in values]
    # At these values the simulation error has a standard deviation of at most 0.45.
    _check(got, exact, 1.5)


_GROWTH = """
var c k a y v; varexo e u; parameters alpha beta delta rho gam se sy sv cc;
alpha = 0.33; beta = 0.96; delta = 0.1; rho = 0.8; gam = 2; se = {se}; sy = 0.01; sv = {sv}; cc = {cc};
model;
  c^(-gam) = beta*c(+1)^(-gam)*(alpha*exp(a(+1))*k^(alpha-1) + 1 - delta);
  k = exp(a)*k(-1)^alpha + (1-delta)*k(-1) - c + v;
  a = rho*a(-1) + e;
  v = 0.5*v(-1) + u;
  y = exp(a)*k(-1)^alpha;
end;
steady_state_model;
  a = 0; v = 0; k = ((1/beta - 1 + delta)/alpha)^(1/(alpha-1)); y = k^alpha; c = y - delta*k;
end;
shocks; var e; stderr se; var u = sv^2; corr e, u = cc; var y; stderr sy; end;
varobs y c;
"""


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("name, entry, value", [
    ("SE_e", "se", 0.05), ("SE_u", "sv", 0.03), ("CORR_e_u", "cc", -0.4), ("sv", "sv", 0.03), ("cc", "cc", -0.5)])
def test_a_higher_order_solution_with_correlated_shocks_is_that_of_the_file_at_the_draw(
        order, name, entry, value, monkeypatch):
    """Two states leave no grid to filter on: the particles must get the solution of the file written at the draw."""
    import dataclasses
    import importlib
    from types import SimpleNamespace

    from puremacro.dsge.estimate import estimate

    calibration = dict(se=0.02, sv=0.01, cc=0.3)
    solution = _load(_GROWTH.format(**calibration), order=order)
    want = _load(_GROWTH.format(**{**calibration, entry: value}), order=order)
    level = solution.first_order.steady_state
    rng = np.random.default_rng(0)
    data = pd.DataFrame({v: level[v] * (1.0 + 0.01 * rng.standard_normal(12)) for v in ("y", "c")})
    seen = []

    def capture(solved, *args, **kwargs):
        seen.append(solved)
        return SimpleNamespace(log_likelihood=0.0)

    # The package gives that name to the function, so the module is taken by its full name.
    monkeypatch.setattr(importlib.import_module("puremacro.dsge.particle_filter"), "particle_filter", capture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        target = _target(monkeypatch, "particle_smc", lambda: estimate(
            solution, data, ["y", "c"], {name: UniformPrior(-0.95, 3.0)}, method="particle_smc",
            initial_params={name: calibration[entry]}))
        target(np.array([value]))
    got, compared = seen[-1], 0
    assert type(got) is type(want)
    for field in dataclasses.fields(want):
        expected = getattr(want, field.name)
        if isinstance(expected, (np.ndarray, pd.Series, pd.DataFrame)):
            np.testing.assert_allclose(np.asarray(getattr(got, field.name), dtype=float),
                                       np.asarray(expected, dtype=float), rtol=1e-9, atol=1e-12, err_msg=field.name)
            compared += 1
    assert compared > 5
    # The draw is not the calibration: the covariance of the shocks moved.
    assert not np.allclose(want.shock_cov, solution.shock_cov, rtol=1e-3, atol=0.0)


def test_the_solution_keeps_the_covariance_it_was_given(monkeypatch):
    """A covariance given in Python stays, whatever parameter of the equations is estimated."""
    from puremacro.dsge.estimate import estimate

    data, solution = _curved_data(), _load(_CURVED, order=2, shock_cov=np.array([[1.0]]))
    got = _log_likelihoods(monkeypatch, "particle_smc", "rho", (0.01, 0.6), lambda: estimate(
        solution, data, ["y"], {"rho": UniformPrior(0.0, 0.95)}, method="particle_smc",
        initial_params={"rho": 0.6}, n_particles_pf=8000))
    _check(got, [_on_a_grid(data, se=1.0, rho=value) for value in (0.01, 0.6)], 0.8)


def test_a_model_that_cannot_be_solved_again_is_refused():
    from puremacro.dsge.estimate import estimate_dsge

    solution = _load(_CURVED, order=2)
    object.__setattr__(solution, "first_order", None)
    options = dict(observed_vars=["y"], method="particle_smc", initial_params={"rho": 0.6},
                   priors={"rho": UniformPrior(0.0, 0.95)})
    with pytest.raises(ModelError, match=r"cannot be solved again .*\['rho'\].*observation_eq="):
        estimate_dsge(_curved_data(), m_unconstrained=solution, **options)


# ---------------------------------------------------------------------------
# prefilter, observation_trends and ridge in the particle filter
# ---------------------------------------------------------------------------

_MEAN = """
var y; varexo e; parameters rho m; rho = 0.5; m = 2;
model; y = m*(1 - rho) + rho*y(-1) + e; end;
steady_state_model; y = m; end;
shocks; var e; stderr 1; {noise} end;
varobs y;
estimated_params; rho, 0.5, uniform_pdf, , , 0, 0.99; end;
"""


def _around_a_mean(y, rho, *, mean=0.0, noise=0.25):
    """The joint normal density of an AR(1) with unit shocks around ``mean``, observed with noise."""
    gap = np.abs(np.subtract.outer(np.arange(len(y)), np.arange(len(y))))
    joint = rho ** gap / (1.0 - rho ** 2) + noise * np.eye(len(y))
    return multivariate_normal(np.full(len(y), mean), joint).logpdf(y)


@pytest.mark.parametrize("option", ["prefilter", "observation_trends", "ridge"])
def test_the_particle_filter_takes_the_options_of_the_kalman_filter(option, monkeypatch):
    """They were dropped: demeaned data were compared with the steady state of the model, 2."""
    rng, y = np.random.default_rng(5), np.zeros(60)
    for t in range(1, 60):
        y[t] = 0.8 * y[t - 1] + rng.standard_normal()
    y = y + 0.5 * rng.standard_normal(60)
    y, trend = y - y.mean(), 0.05 * np.arange(60)
    data, options, exact, without = {
        "prefilter": (y, dict(prefilter=True), lambda rho: _around_a_mean(y, rho),
                      lambda rho: _around_a_mean(y, rho, mean=2.0)),
        "observation_trends": (2.0 + y + trend, dict(observation_trends={"y": 0.05}),
                               lambda rho: _around_a_mean(2.0 + y, rho, mean=2.0),
                               lambda rho: _around_a_mean(2.0 + y + trend, rho, mean=2.0)),
        "ridge": (2.0 + y, dict(ridge=1.0), lambda rho: _around_a_mean(2.0 + y, rho, mean=2.0, noise=1.25),
                  lambda rho: _around_a_mean(2.0 + y, rho, mean=2.0)),
    }[option]
    model = _load(_MEAN.format(noise="var y; stderr 0.5;"))
    values = (0.1, 0.8)
    assert max(abs(exact(rho) - without(rho)) for rho in values) > 3.0      # the option matters in these data
    got = _log_likelihoods(monkeypatch, "particle_smc", "rho", values, _estimate(
        model, pd.DataFrame({"y": data}), "particle_smc", n_particles_pf=5000, **options))
    np.testing.assert_allclose(got, [exact(rho) for rho in values], rtol=0, atol=0.5)


def test_the_particle_filter_says_what_it_does_not_check():
    model = _load(_MEAN.format(noise="var y; stderr 0.5;"))
    data = pd.DataFrame({"y": 2.0 + np.random.default_rng(0).standard_normal(20)})
    options = dict(method="particle_smc", n_particles_smc=5, n_stages=2, n_particles_pf=20, seed=0)
    with pytest.warns(UserWarning, match="check_identification is not run with method='particle_smc'"):
        model.estimate(data, check_identification=True, **options)
    with pytest.warns(UserWarning, match="prefilter=True .* expects demeaned data"):
        model.estimate(data, prefilter=True, **options)


def test_the_default_error_is_for_the_observables_without_one(monkeypatch):
    """The declared error of ``z`` stays; ``x`` gets the default and the warning names only it."""
    model, _ = _models("measurement error by parameter")
    with pytest.warns(UserWarning, match=r"each observable without one gets 15% .*\(x 0\.\d+\)"):
        _target(monkeypatch, "particle_smc", _estimate(model, _sample(), "particle_smc"))


# ---------------------------------------------------------------------------
# Names that change nothing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, error, message", [
    ("SE_x", ModelError, r"priors are given for \['SE_x'\], which are neither"),
    ("ME_r", ValueError, r"measurement_error names \['r'\], which are not among the observables")])
@pytest.mark.parametrize("method", ["particle_smc", "piecewise_kalman"])
def test_a_name_that_changes_nothing_is_refused(method, name, error, message):
    model, at_floor = _models("parameter of the equations")
    options = {} if method == "particle_smc" else dict(m_constrained_dict={"floor": at_floor})
    with pytest.raises(error, match=message):
        _estimate(model, _sample(), method, priors={name: UniformPrior(0.01, 3.0)}, **options)()


def test_the_sampler_reads_the_same_names_as_estimate():
    model, data = _load(_text()), _sample()
    prior = UniformPrior(0.01, 3.0)
    with pytest.raises(ModelError, match=r"SMCSampler: priors are given for \['SE_x'\]"):
        SMCSampler(model, data, ["x", "z"], priors={"SE_x": prior})
    target = SMCSampler(model, data, ["x", "z"], priors={"SE_e": prior})._log_lik
    _check([target({"SE_e": value}) for value in (0.5, 2.0)],
           [_linear(data, {**_CALIBRATION, "se": value}) for value in (0.5, 2.0)])


def test_the_sampler_moves_the_shocks_of_a_build_model():
    """``SE_e`` and ``ME_y`` of a ``build()`` model went to the solver as parameters it never reads."""
    from puremacro.dsge import build

    model = build(lambda after, now, shock, p: [after.a - p.rho * now.a - shock.e, now.y - now.a],
                  variables=["a", "y"], states=["a"], shocks=["e"], params={"rho": 0.6},
                  guess={"a": 0.0, "y": 0.0}, linearize="level")
    y = np.random.default_rng(0).standard_normal(40)
    gap = np.abs(np.subtract.outer(np.arange(40), np.arange(40)))
    target = SMCSampler(model, pd.DataFrame({"y": y}), ["y"], priors={
        "SE_e": UniformPrior(0.01, 3.0), "ME_y": UniformPrior(0.01, 3.0)})._log_lik
    for se, noise in ((0.5, 0.2), (0.5, 1.5), (2.0, 0.2)):
        joint = se ** 2 / (1.0 - 0.36) * 0.6 ** gap + noise ** 2 * np.eye(40)
        assert target({"SE_e": se, "ME_y": noise}) == pytest.approx(
            multivariate_normal(np.zeros(40), joint).logpdf(y), abs=1e-6)


@pytest.mark.parametrize("name, entry, values", [("rho", "rho", (0.3, 0.85)), ("ME_z", "sz", (0.2, 1.5))])
def test_the_sampler_takes_the_measurement_errors_as_a_vector(name, entry, values):
    """In the order of the observables. Every particle had a likelihood of minus infinity."""
    model, data = _load(_text()), _sample()
    target = SMCSampler(model, data, ["x", "z"], measurement_error=np.array([0.3, 0.9]),
                        priors={name: UniformPrior(0.01, 3.0)})._log_lik
    _check([target({name: value}) for value in values],
           [_linear(data, {**_CALIBRATION, "sz": 0.9, entry: value}, noise_x=0.3) for value in values])


@pytest.mark.parametrize("given", [0.3, np.eye(2), np.array([0.3, 0.9, 0.1])])
def test_the_sampler_refuses_measurement_errors_that_it_cannot_read(given):
    with pytest.raises(ValueError, match=r"SMCSampler: measurement_error takes standard deviations.*\['x', 'z'\]"):
        SMCSampler(_load(_text()), _sample(), ["x", "z"], measurement_error=given)


@pytest.mark.parametrize("given", ["measurement_error", "shock_cov"])
@pytest.mark.parametrize("method", ["kalman", "nuts", "piecewise_kalman", "nuts+constraint", "particle_smc",
                                    "SMCSampler"])
def test_a_parameter_whose_role_a_value_given_in_python_takes(method, given, monkeypatch):
    """``shock_cov=`` replaces ``var e; stderr se;`` and ``measurement_error=`` replaces ``var z; stderr sz;``."""
    name, loaded = ("sz", {}) if given == "measurement_error" else ("se", dict(shock_cov=np.eye(2)))
    block = f"estimated_params; {name}, 0.4, uniform_pdf, , , 0.01, 3; rho, 0.6, uniform_pdf, , , 0, 0.9; end;"
    model = _load(_text(block), **loaded)
    at_floor = _load(_text(block, floor=_FLOOR), strict=False, **loaded)
    data, constraint = _sample(_FLOOR), OccBinConstraint("r", _FLOOR, "<")
    options = {"piecewise_kalman": dict(m_constrained_dict={"floor": at_floor}, constraints={"floor": constraint}),
               "nuts+constraint": dict(m_constrained_dict=at_floor, constraint=constraint)}.get(method, {})
    errors = dict(measurement_error={"x": 0.5, "z": 0.5}) if given == "measurement_error" else {}

    def call(**priors):
        if method == "SMCSampler":
            return SMCSampler(model, data, ["x", "z"], **errors, **priors)
        sampler = method.split("+")[0]
        return _target(monkeypatch, sampler, _estimate(model, data, sampler, **errors, **priors, **options))

    with pytest.warns(UserWarning, match=rf"\['{name}'\] appear only in the shocks block") as caught:
        call()
    said = next(str(w.message) for w in caught if "appear only in the shocks block" in str(w.message))
    # What it asks for: a value in fixed_params does not stop a name with a prior from being estimated.
    assert "fixed_params" not in said and "leave them out of priors= or of the estimated_params block" in said
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(priors={"rho": UniformPrior(0.0, 0.9)})
    assert not [w for w in caught if "appear only in the shocks block" in str(w.message)]


_BOTH = {
    "ME_z": ("stderr z", "sz", (0.2, 1.5), dict(sz=0.9)),
    "SE_e": ("stderr e", "se", (0.5, 2.0), dict(se=1.4)),
    "CORR_e_u": ("corr e, u", "c", (-0.6, 0.8), dict(c=-0.2)),
}


@pytest.mark.parametrize("other", _BOTH)
@pytest.mark.parametrize("method", ["kalman", "nuts", "piecewise_kalman", "nuts+constraint", "particle_smc",
                                    "SMCSampler"])
def test_a_parameter_whose_role_an_estimated_name_takes(method, other, monkeypatch):
    """``stderr z`` is estimated next to the ``sz`` of ``var z; stderr sz;``: ``sz`` moves nothing."""
    row, name, values, at = _BOTH[other]
    start = next(iter(at.values()))
    block = (f"estimated_params; {row}, {start}, uniform_pdf, , , -0.95, 3; "
             f"{name}, {_CALIBRATION[name]}, uniform_pdf, , , -0.95, 3; end;")
    model, at_floor = _load(_text(block)), _load(_text(block, floor=_FLOOR), strict=False)
    data, constraint = _sample(_FLOOR), OccBinConstraint("r", _FLOOR, "<")
    options = {"piecewise_kalman": dict(m_constrained_dict={"floor": at_floor}, constraints={"floor": constraint}),
               "nuts+constraint": dict(m_constrained_dict=at_floor, constraint=constraint)}.get(method, {})
    said = rf"\['{name}'\] appear only in the shocks block, and the estimated \['{other}'\] replace"
    with pytest.warns(UserWarning, match=said):
        if method == "SMCSampler":
            SMCSampler(model, data, ["x", "z"])
        else:
            sampler = method.split("+")[0]
            target = _target(monkeypatch, sampler, _estimate(model, data, sampler, **options))
    if method not in ("kalman", "piecewise_kalman"):
        return
    # It is true: the likelihood is the exact one at the estimated name, whatever the parameter.
    priors = model._estimated_params.priors()
    exact = (_linear if method == "kalman" else _at_the_floor)(data, {**_CALIBRATION, **at})
    for value in values:
        got = target(np.array([start, value])) - log_prior({other: start, name: value}, priors)
        assert got == pytest.approx(exact, abs=1e-5)


def test_a_covariance_given_to_a_second_order_solution_takes_that_role_too(monkeypatch):
    from puremacro.dsge.estimate import estimate

    solution = _load(_CURVED).solve(order=2, shock_cov=np.eye(1))
    with pytest.warns(UserWarning, match=r"\['se'\] appear only in the shocks block"):
        _target(monkeypatch, "particle_smc", lambda: estimate(
            solution, _curved_data(), ["y"], {"se": UniformPrior(0.01, 3.0)}, method="particle_smc",
            initial_params={"se": 0.6}, n_particles_pf=50))


# ---------------------------------------------------------------------------
# A prior, or a fixed value, for a parameter that the steady_state_model block computes
# ---------------------------------------------------------------------------

def _with_the_floor(at_floor, sampler="piecewise_kalman"):
    constraint = OccBinConstraint("r", _FLOOR, "<")
    if sampler == "nuts":
        return dict(method="nuts", m_constrained_dict=at_floor, constraint=constraint, tau=1e-4, sigma_meas=0.5)
    return dict(method="piecewise_kalman", m_constrained_dict={"floor": at_floor}, constraints={"floor": constraint})


@pytest.mark.parametrize("method, how", [
    (method, how) for method in ("kalman", "nuts", "piecewise_kalman", "nuts+constraint", "particle_smc", "SMCSampler")
    for how in ("prior", "fixed") if (method, how) != ("SMCSampler", "fixed")])        # which has no fixed_params
def test_a_value_for_a_computed_parameter_is_refused(method, how, monkeypatch):
    """``k = 2*b;`` in the block: with a constraint every value given for ``k`` was replaced by it in silence."""
    model, at_floor = _models("computed parameter of the equations")
    data, constraint = _sample(_FLOOR), OccBinConstraint("r", _FLOOR, "<")
    options = {"piecewise_kalman": dict(m_constrained_dict={"floor": at_floor}, constraints={"floor": constraint}),
               "nuts+constraint": dict(m_constrained_dict=at_floor, constraint=constraint)}.get(method, {})
    given = (dict(priors={"k": UniformPrior(0.01, 3.0)}) if how == "prior" else
             dict(priors={"rho": UniformPrior(0.0, 0.9)}, fixed_params={"k": 1.2}))
    with pytest.raises(ModelError, match=r"computed by steady_state_model: \['k'\]"):
        if method == "SMCSampler":
            SMCSampler(model, data, ["x", "z"], **given)._log_lik({"k": 1.2})
        else:
            sampler = method.split("+")[0]
            _target(monkeypatch, sampler, _estimate(model, data, sampler, **given, **options))


def test_a_prior_for_a_parameter_that_the_model_at_the_floor_computes_is_refused(monkeypatch):
    """Only the file of the floor computes ``k``: its regime took the computed value at every draw."""
    model = _load(_text())
    at_floor = _load(_text(floor=_FLOOR, block="k = 2*b;"), strict=False)
    with pytest.raises(ModelError, match=r"computed by steady_state_model: \['k'\]"):
        _target(monkeypatch, "piecewise_kalman", _estimate(
            model, _sample(_FLOOR), priors={"k": UniformPrior(0.01, 3.0)}, **_with_the_floor(at_floor)))


@pytest.mark.parametrize("how", ["prior", "fixed"])
def test_a_second_order_solution_refuses_a_value_for_a_computed_parameter(how, monkeypatch):
    """``g = 2*h;`` in the block. ``estimate`` is called without the model of ``model.estimate``."""
    from puremacro.dsge.estimate import estimate

    priors, fixed = ({"g": UniformPrior(0.01, 3.0)}, {}) if how == "prior" else ({"rho": UniformPrior(0.0, 0.9)}, {"g": 0.4})
    with pytest.raises(ModelError, match=r"computed by steady_state_model: \['g'\]"):
        _target(monkeypatch, "particle_smc", lambda: estimate(
            _load(_CURVED_BLOCK, order=2), _curved_data(), ["y"], priors, method="particle_smc",
            initial_params={name: 0.4 for name in priors}, fixed_params=fixed, n_particles_pf=50))
