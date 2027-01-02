"""Local identification when a reported moment already hits its target."""
from importlib.resources import files

import numpy as np
import pytest
from numpy.testing import assert_allclose

from puremacro import dp
from puremacro.dp._economy_calibration import _slopes


SOURCE = files("puremacro.dp").joinpath("_examples/redistribution.mod").read_text()


def _model(row, scale=1.):
    # The diagnostic parameter is separate from household decisions, so
    # that both its true slope and the feasible set are known exactly.
    text = SOURCE.replace("parameters beta", "parameters theta beta").replace(
        "beta=.94;", "theta=1; beta=.94;").replace(
        "inputs;", f"targets; [solve_for='theta',{row}; end; inputs;").replace(
        "K=assets;", f"0={scale}*(K-assets);")
    return dp.load_economy(text, params={"nodes": 70})


@pytest.mark.parametrize("literal", ["NaN", "Inf", "1e500"])
def test_nonfinite_target_moment_is_a_source_error(literal):
    with pytest.raises(dp.ModelSpecError, match=r":8: targets: .*finite"):
        _model(f"lower=0] theta+{literal}=1")


@pytest.mark.parametrize("bounds", ["lower=1", "upper=1", "lower=.9999999"])
def test_weak_slope_at_bound_is_not_identified_by_curvature(bounds):
    with pytest.raises(dp.ModelSpecError, match="unidentified.*rank 0/1"):
        _model(f"{bounds}] (theta-1)^2+1e-10*(theta-1)=0")


def test_plateau_and_out_of_bounds_solution_do_not_certify():
    with pytest.raises(dp.ModelSpecError, match="one-sided"):
        _model("lower=0] max(theta-1,0)=0")
    # Required theta=1.001. The raw discrepancy is below the model
    # tolerance but cannot be corrected within the declared bounds.
    with pytest.raises(dp.ModelSpecError, match="calibration bounds"):
        _model("upper=1] 1e-7*(theta-1)=1e-10")


def test_valid_active_bound_preserves_rank_under_market_rescaling():
    fit = _model("lower=1] theta^2=1", scale=1e-20).calibration
    assert fit.rank == 1
    assert_allclose(fit.jacobian, [[2.]], atol=1e-8, rtol=0.)


@pytest.mark.parametrize("lower,upper", [(1., 2.), (0., 1.), (.9999996, 2.), (0., 2.)])
def test_feasible_quadratic_derivative_at_and_near_bounds(lower, upper):
    def evaluate(x):
        assert lower <= x[0] <= upper
        return (np.array([(x[0]-1.)**2 + 3*(x[0]-1.)]),)

    slope = _slopes(evaluate, np.ones(1), np.zeros(1), [lower], [upper], central=True)
    assert_allclose(slope, [[3.]], atol=1e-12, rtol=0.)
