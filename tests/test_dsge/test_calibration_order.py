"""Top-level calibration runs in file order, and nothing in it disappears."""
from __future__ import annotations

import math
import random
import warnings

import numpy as np
import pytest

from puremacro.dsge import load_mod, read_mod
from puremacro.dsge.build import ModelError
from puremacro.dsge.dynare import parse_mod

MODEL = """
var x; varexo e; parameters beta rho sig;
{calibration}
model; x = rho*x(-1) + e; end;
initval; x = 0; end;
shocks; var e; stderr sig; end;
{after}
"""


def _values(calibration: str, after: str = "") -> list[dict]:
    text = MODEL.format(calibration=calibration, after=after)
    return [dict(load_mod(text)._params), dict(read_mod(text).solve()._params)]


def test_a_derived_parameter_keeps_the_input_value_it_was_computed_from():
    # Dynare 7.2 on this calibration: M_.params = [0.5, 0.904382...].
    for values in _values("beta = 0.99; rho = beta^10; beta = 0.5; sig = 1;"):
        np.testing.assert_allclose([values["beta"], values["rho"]], [0.5, 0.99**10], rtol=1e-15)


def test_an_assignment_can_update_its_own_parameter():
    for values in _values("beta = 0.9; beta = beta + 0.05; rho = beta/2; sig = 1;"):
        np.testing.assert_allclose([values["beta"], values["rho"]], [0.95, 0.475], rtol=1e-15)


def test_shock_variances_are_computed_where_the_block_stands():
    # Dynare 7.2: with sig = 1/(rho - .5), rho = .99^10, before the block and
    # sig = 3 after it, M_.Sigma_e = 6.1153 while M_.params(sig) = 3.
    text = MODEL.format(calibration="beta = .99; rho = beta^10; sig = 1/(rho - .5);", after="sig = 3;")
    for model in (load_mod(text), read_mod(text).solve()):
        np.testing.assert_allclose(model._shock_cov, [[(1 / (0.99**10 - 0.5)) ** 2]], rtol=1e-14)
        assert model._params["sig"] == 3


TWO_SHOCKS = """
var x y; varexo e u; parameters rho sig;
rho = .5; sig = .1;
model; x = rho*x(-1) + e; y = .3*y(-1) + x + u; end;
initval; x = 0; y = 0; end;
{blocks}
"""


@pytest.mark.parametrize("blocks,expected", [
    # The second block restates the shock at the parameter's new value.
    ("shocks; var e; stderr sig; var u = .04; end; sig = .2; shocks; var e; stderr sig; end;",
     [[.04, 0.0], [0.0, .04]]),
    # Dynare 7.2 on this file: M_.Sigma_e = [.25 .003; .003 .09]. The covariance
    # of the second block uses Var(e) = .1^2 as the first block left it, and a
    # later variance does not rescale it.
    ("shocks; var e; stderr sig; var u; stderr 2*sig; end; sig = .2;"
     "shocks; var u; stderr sig + .1; corr e, u = sig/2; end; sig = .5;"
     "shocks; var e; stderr sig; end; sig = 7;",
     [[.25, .1 * .1 * .3], [.1 * .1 * .3, .09]]),
    # A shock the second block does not mention keeps the first block's variance.
    ("shocks; var e; stderr sig; var u = sig; end; sig = .2; shocks; var u = sig; end; sig = 3;",
     [[.01, 0.0], [0.0, .2]]),
    ("shocks; var e; stderr sig; var u = sig; end; sig = .2;"
     "shocks(overwrite); var u = sig; end; sig = 3;",
     [[0.0, 0.0], [0.0, .2]]),
])
@pytest.mark.filterwarnings("ignore:parse_mod. the shocks; block declares no variance")
def test_each_shocks_block_uses_the_parameter_values_of_its_own_position(blocks, expected):
    text = TWO_SHOCKS.format(blocks=blocks)
    for model in (load_mod(text), read_mod(text).solve()):
        np.testing.assert_allclose(model._shock_cov, expected, rtol=1e-14, atol=1e-18)


def test_moments_of_several_shocks_blocks_match_a_sequential_interpreter():
    """Random programs against running each line with Python's own arithmetic."""
    rng = random.Random(20)
    for _ in range(40):
        lines, cov = [], np.zeros((2, 2))
        for block in range(rng.randint(2, 4)):
            sig = round(rng.uniform(.2, 1.4), 3)
            lines += [f"sig = {sig};", "shocks;"]
            for i, shock in enumerate(("e", "u")):
                if block and rng.random() < .5:
                    continue
                c = round(rng.uniform(.1, .9), 3)
                if rng.random() < .5:
                    lines.append(f"var {shock}; stderr {c}*sig;")
                    cov[i, i] = (c * sig) ** 2
                else:
                    lines.append(f"var {shock} = {c} + sig^2;")
                    cov[i, i] = c + sig**2
            if rng.random() < .6:
                lines.append("corr e, u = .4/(1 + sig);")
                cov[0, 1] = cov[1, 0] = .4 / (1 + sig) * math.sqrt(cov[0, 0] * cov[1, 1])
            lines.append("end;")
        text = TWO_SHOCKS.format(blocks="\n".join([*lines, "sig = 2.5;"]))
        np.testing.assert_allclose(parse_mod(text)["shock_cov"], cov, rtol=1e-13, atol=1e-18, err_msg=text)


def test_use_before_assignment_is_announced():
    text = MODEL.format(calibration="rho = beta^10; beta = 0.99; sig = 1;", after="")
    with pytest.warns(UserWarning, match=r"rho \(line 3\) uses beta before it has a value"):
        model = load_mod(text)
    # Dynare leaves rho as NaN; the reader completes it from the later value.
    np.testing.assert_allclose(model._params["rho"], 0.99**10)


@pytest.mark.parametrize("calibration,reason", [
    ("beta = .5; rho = .5; sig = 1/(rho - beta);", "sig .line 3.: ZeroDivisionError"),
    ("beta = .5; rho = beta + phi; sig = 1;", "rho .line 3.: no value for phi"),
    ("beta = .5; rho = .5; sig = 1; rho = 1/(rho - beta);", "rho .line 3.: ZeroDivisionError"),
])
def test_an_assignment_that_cannot_be_evaluated_does_not_vanish(calibration, reason):
    text = MODEL.format(calibration=calibration, after="")
    for reader in (load_mod, read_mod):
        with pytest.warns(UserWarning, match=reason), pytest.raises(ModelError, match="value"):
            reader(text)


def test_missing_value_names_the_parameter_and_can_be_supplied():
    text = MODEL.format(calibration="beta = .5; sig = 1;", after="")
    with pytest.raises(ModelError, match="rho: declared but never assigned"):
        load_mod(text)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_mod(text, params={"rho": .3})._params["rho"] == .3


def test_recalibration_between_commands_says_what_else_it_changes():
    text = MODEL.format(
        calibration="beta = .8; rho = beta/2; sig = beta;",
        after="stoch_simul(order=1, irf=0); simul(periods=2); beta = .4; stoch_simul(order=1, irf=0);")
    # Dynare 7.2 would keep rho = .4 and Var(e) = .64 for the second command.
    with pytest.warns(UserWarning, match="beta also changes rho, sig, the variances of the shocks block"):
        result = read_mod(text).execute_mod_commands()
    second = result.invocations[-1].result.theoretical_moments.moments.loc["x", "Variance"]
    np.testing.assert_allclose(second, .16 / (1 - .04))
    # Restating what depends on beta before the next command fixes the values,
    # so nothing is left to announce.
    for after in ("beta = .4; rho = .4; sig = .8; shocks; var e; stderr sig; end;",
                  "beta = .4; rho = .4; sig = .8; shocks(overwrite); var e; stderr .8; end;"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = read_mod(text.replace("beta = .4;", after)).execute_mod_commands()
        np.testing.assert_allclose(
            result.invocations[-1].result.theoretical_moments.moments.loc["x", "Variance"], .64 / (1 - .16))
    with pytest.warns(UserWarning, match="sig also changes the variances of the shocks block"):
        read_mod(text.replace("beta = .4;", "beta = .4; rho = .4; sig = .8;")).execute_mod_commands()
