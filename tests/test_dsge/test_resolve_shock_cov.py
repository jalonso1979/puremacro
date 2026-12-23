"""A solved first-order model that is solved again with another shock covariance uses it."""
from __future__ import annotations

import numpy as np
import pytest

from puremacro.dsge import build, load_mod, read_mod

MOD = """
var x; varexo e; parameters r; r = 0.9;
model(linear); x = r*x(-1) + e; end;
shocks; var e; stderr 1; end;
"""


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    path = tmp_path_factory.mktemp("mod") / "ar1.mod"
    path.write_text(MOD)
    return load_mod(path).solve(order=1)


@pytest.mark.parametrize("options", [{}, {"qz_criterium": 1.0 + 1e-6}])
def test_new_covariance_reaches_the_moments(solved, options):
    again = solved.solve(order=1, shock_cov=np.array([[4.0]]), **options)
    variance = again.theoretical_moments().moments.loc["x", "Variance"]
    assert variance == pytest.approx(4.0 / (1 - 0.81), rel=1e-10)
    # The model it came from keeps its own covariance.
    assert solved.theoretical_moments().moments.loc["x", "Variance"] == pytest.approx(1 / (1 - 0.81), rel=1e-10)


@pytest.mark.parametrize("make", [
    lambda: read_mod(MOD.replace("shocks;", "initval; x = 0; end; shocks;")).solve(),
    lambda: load_mod(MOD),
    lambda: build(lambda ahead, now, e, p: [ahead.x - p.r * now.x - e.e], variables=["x"], states=["x"],
                  shocks=["e"], params={"r": 0.9}, steady_state={"x": 0.0}, linearize="level"),
], ids=["result of solve()", "load_mod", "build"])
def test_every_kind_of_solved_model_uses_the_new_covariance(make):
    for again in (make().solve(shock_cov=np.array([[4.0]])), make().solve(shock_cov=np.array([[4.0]]), params={})):
        variance = again.theoretical_moments().moments.loc["x", "Variance"]
        assert variance == pytest.approx(4.0 / (1 - 0.81), rel=1e-10)


def test_wrong_shape_is_an_error(solved):
    with pytest.raises(ValueError, match="shock_cov"):
        solved.solve(order=1, shock_cov=np.eye(2))
