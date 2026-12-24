"""``read_mod(file).steady()`` leaves the level of a unit-root variable where ``load_mod(file)`` does.

Technology follows a random walk, so its level is free. The other levels have a closed form at
any level of technology (log utility, full depreciation).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.dsge import (
    StructuralSingularityError, StructuralSingularityWarning, allow_structural_singularity,
    find_steady_state, load_mod, read_mod,
)

_AL, _BE = 0.36, 0.96
_ORDERS = ("k a y c n m", "a m c k y n", "y c k n a m")
_MODEL = """
var {order};
varexo e em;
parameters al be rm;
al = 0.36; be = 0.96; rm = 0.5;
model;
1/c = be/c(+1)*al*y(+1)/k;
n^2 = (1-al)*y/c;
y = exp(a+m)*k(-1)^al*n^(1-al);
k = y-c;
a = a(-1)+e;
m = rm*m(-1)+em;
end;
{initval}
shocks; var e; stderr 0.01; var em; stderr 0.01; end;
"""


def _exact(a=0.0):
    n = ((1 - _AL) / (1 - _AL * _BE)) ** 0.5
    k = (_AL * _BE * np.exp(a) * n ** (1 - _AL)) ** (1 / (1 - _AL))
    y = np.exp(a) * k**_AL * n ** (1 - _AL)
    return {"k": k, "a": a, "y": y, "c": y - k, "n": n, "m": 0.0}


def _file(order, start):
    return _MODEL.format(order=order, initval="initval;\n" + "\n".join(
        f"{name} = {value!r};" for name, value in start.items()) + "\nend;" if start else "")


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def _starts():
    exact = _exact()
    rounded = {v: round(x, 1) for v, x in exact.items()}
    return [exact, rounded, dict.fromkeys("kycn", 1.0) | {"a": 0.0, "m": 0.0}]


@pytest.mark.parametrize("order", _ORDERS)
@pytest.mark.parametrize("which", [0, 1, 2])
def test_the_level_does_not_move_with_the_order_or_the_guess(order, which):
    text = _file(order, _starts()[which])
    with pytest.warns(StructuralSingularityWarning, match="a keeps the level of the guess"):
        levels = read_mod(text).steady()
    solved = _quiet(load_mod, text).steady_state
    found = dict(zip(order.split(), _quiet(find_steady_state, read_mod(text))))
    for name, value in _exact().items():
        assert levels[name] == pytest.approx(value, abs=1e-8), name
        assert found[name] == pytest.approx(value, abs=1e-8), name
        assert levels[name] == pytest.approx(solved[name], abs=1e-8), name


@pytest.mark.parametrize("order", _ORDERS)
def test_the_level_is_the_one_that_initval_declares(order):
    text = _file(order, {**_starts()[1], "a": 0.25})
    for levels in (_quiet(read_mod(text).steady), _quiet(load_mod, text).steady_state):
        for name, value in _exact(0.25).items():
            assert levels[name] == pytest.approx(value, abs=1e-8), name
    # A guess given in Python has the last word.
    asked = _quiet(read_mod(text).steady, guess={**_starts()[1], "a": -0.1})
    assert asked["y"] == pytest.approx(_exact(-0.1)["y"], abs=1e-8)


def test_the_level_is_zero_when_the_file_declares_none():
    # Dynare starts at zero what initval leaves out.
    text = """
    var x z; varexo e; parameters rho; rho = 0.5;
    model; x = rho*x(-1) + 1 + z; z = z(-1) + e; end;
    shocks; var e; stderr 1; end;
    """
    for levels in (_quiet(read_mod(text).steady), _quiet(load_mod, text).steady_state,
                   dict(zip("xz", _quiet(find_steady_state, read_mod(text))))):
        assert levels["z"] == pytest.approx(0.0, abs=1e-12)
        assert levels["x"] == pytest.approx(2.0, abs=1e-9)


def test_a_refused_unit_root_is_refused_here_too():
    text = _file(_ORDERS[0], _starts()[0])
    with allow_structural_singularity(False), pytest.raises(StructuralSingularityError):
        read_mod(text).steady()


def test_a_model_without_a_unit_root_gives_no_warning():
    text = _file(_ORDERS[0], _starts()[1]).replace("a = a(-1)+e;", "a = 0.9*a(-1)+e;")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        levels = read_mod(text).steady()
    assert levels["y"] == pytest.approx(_exact()["y"], abs=1e-9)
