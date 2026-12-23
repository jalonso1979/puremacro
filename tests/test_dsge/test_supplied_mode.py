"""``initial_params`` through ``model.estimate`` and ``puremacro.dsge.estimate``.

The model is an AR(1) observed without error under flat priors on its coefficient and on the
standard deviation of its shock. The reference is written here from the exact Gaussian
likelihood of a stationary AR(1), maximised and differentiated on a unit-free scale.
"""
from __future__ import annotations

import importlib
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

from puremacro.dsge import load_mod
from puremacro.dsge.estimate import estimate

_MOD = """
var x;
varexo e;
parameters rho unused;
rho = 0.5; unused = 1;
model; x = rho * x(-1) + unused * e; end;
steady_state_model; x = 0; end;
shocks; var e; stderr {units}; end;
varobs x;
estimated_params;
rho, 0.3, uniform_pdf, , , 0, 0.99;
stderr e, {start}, uniform_pdf, , , 0, {top};
end;
"""
_T = 120
_QUICK = dict(n_draws=40, burn_in=20, n_chains=1, seed=0)


def _model(units=1.0):
    return load_mod(_MOD.format(units=units, start=0.7 * units, top=5.0 * units))


def _data(units=1.0):
    rng = np.random.default_rng(5)
    x = np.zeros(_T)
    x[0] = rng.standard_normal() / math.sqrt(1.0 - 0.6 ** 2)
    for t in range(1, _T):
        x[t] = 0.6 * x[t - 1] + rng.standard_normal()
    return pd.DataFrame({"x": units * x})


def _reference(units=1.0):
    """The posterior mode and the Laplace value of log p(y)."""
    x = _data(units)["x"].to_numpy()

    def log_post(rho, sd):
        return (norm(0.0, sd / math.sqrt(1.0 - rho ** 2)).logpdf(x[0])
                + norm(0.0, sd).logpdf(x[1:] - rho * x[:-1]).sum()
                - math.log(0.99) - math.log(5.0 * units))

    def negative(q):                       # q = (rho, log(sd / units))
        return -log_post(q[0], units * math.exp(q[1]))

    found = minimize(negative, [0.5, 0.0], method="Nelder-Mead",
                     options=dict(xatol=1e-10, fatol=1e-13, maxiter=4000))
    h, curvature = 1e-3, np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = h * np.eye(2)[i], h * np.eye(2)[j]
            curvature[i, j] = (negative(found.x + ei + ej) - negative(found.x + ei - ej)
                               - negative(found.x - ei + ej) + negative(found.x - ei - ej)
                               ) / (4.0 * h * h)
    sd = units * math.exp(found.x[1])
    # At a stationary point the Hessian in (rho, sd) differs by the Jacobian d log(sd) / d sd.
    log_det = np.linalg.slogdet(curvature)[1] - 2.0 * math.log(sd)
    mode = {"rho": float(found.x[0]), "SE_e": sd}
    return mode, -found.fun + math.log(2.0 * math.pi) - 0.5 * log_det


def _model_estimate(model, data, **kwargs):
    return model.estimate(data, **kwargs)


def _dsge_estimate(model, data, **kwargs):
    return estimate(model, data, **kwargs)


@pytest.mark.parametrize("units", [1.0, 1e-4])
@pytest.mark.parametrize("method", ["kalman", "nuts"])
@pytest.mark.parametrize("run", [_model_estimate, _dsge_estimate])
def test_a_supplied_mode_reaches_the_estimation(run, method, units):
    """Up to 7.1.1 both routes dropped initial_params and started from the declared values,
    0.3 and 0.7 here."""
    mode, laplace = _reference(units)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        res = run(_model(units), _data(units), method=method, mode_compute="none",
                  initial_params=mode, **(_QUICK | dict(n_draws=8, burn_in=4)))
        assert res.log_mdd("laplace") == pytest.approx(laplace, abs=1e-3)
    assert res.mode == pytest.approx(mode)
    assert res.mode_hessian_kind == "hessian"


def test_the_mode_of_a_run_can_start_the_next_one():
    """What the messages of log_mdd and estimate advise, with a parameter held fixed: the
    mode of a result carries it, and it is not a stranger to the next estimation."""
    options = dict(fixed_params={"unused": 1.0}, **_QUICK)
    first = _model().estimate(_data(), **options)
    assert "unused" in first.mode
    again = _model().estimate(_data(), mode_compute="none", initial_params=first.mode, **options)
    assert again.mode == pytest.approx(first.mode)
    mode, laplace = _reference()
    assert again.mode["rho"] == pytest.approx(mode["rho"], abs=1e-4)
    assert again.log_mdd("laplace") == pytest.approx(laplace, abs=1e-3)


def test_names_left_out_keep_their_declared_start_and_unknown_ones_are_refused():
    with pytest.warns(UserWarning, match="is NOT one"):
        res = _model().estimate(_data(), mode_compute="none", initial_params={"rho": 0.45},
                                **_QUICK)
    assert res.mode == pytest.approx({"rho": 0.45, "SE_e": 0.7})
    for method in ("kalman", "nuts", "piecewise_kalman"):
        with pytest.raises(ValueError, match=r"initial_params names \['stderr_e'\].*SE_e"):
            _model().estimate(_data(), method=method, initial_params={"stderr_e": 1.0}, **_QUICK)


def test_the_identification_check_runs_at_the_supplied_start(monkeypatch):
    # The package exports a function of the same name as the module.
    identification_module = importlib.import_module("puremacro.dsge.identification")
    original, seen = identification_module.identification, []

    def spy(model, **kwargs):
        seen.append({spec.name: spec.start for spec in kwargs["params"]})
        return original(model, **kwargs)

    monkeypatch.setattr(identification_module, "identification", spy)
    mode, _ = _reference()
    _model().estimate(_data(), mode_compute="none", initial_params=mode,
                      check_identification=True, **_QUICK)
    assert seen == [pytest.approx(mode)]
