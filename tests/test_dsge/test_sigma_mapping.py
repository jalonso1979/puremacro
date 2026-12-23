"""``sigma={name: value}`` replaces the shocks it names and only those."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import load_mod, read_mod
from puremacro.dsge.build import ModelError
from puremacro.dsge.smets_wouters import SW07_SHOCK_STDS, solve_sw07

SOURCE = """
var x y; varexo e1 e2;
model; x = .5*x(-1) + e1; y = 2*x + e2; end;
initval; x = 0; y = 0; end;
shocks; var e1; stderr .5; var e2; stderr .2; end;
"""


def _share(s1: float, s2: float) -> float:
    """Unconditional share of e1 in Var(y) = 4 s1^2/(1 - .25) + s2^2."""
    first = 4 * s1**2 / .75
    return first / (first + s2**2)


@pytest.mark.parametrize("sigma,expected", [
    ({"e1": .5}, _share(.5, .2)), ({"e2": .2}, _share(.5, .2)), ({}, _share(.5, .2)),
    ({"e1": .1}, _share(.1, .2)), ({"e2": 1.0}, _share(.5, 1.0)),
])
def test_variance_shares_keep_the_other_declared_size(sigma, expected):
    model = load_mod(SOURCE)
    np.testing.assert_allclose(model.fevd([None], sigma=sigma).loc[("y", "Infinity"), "e1"], 100 * expected)
    np.testing.assert_allclose(
        model.fevd_result([None], sigma=sigma).table.loc[("y", "Infinity"), "e1"], expected)
    np.testing.assert_allclose(
        model.theoretical_moments(sigma=sigma).fevd.loc[("y", "Infinity"), "e1"], 100 * expected)
    np.testing.assert_allclose(
        model.stoch_simul(order=2, irf=0, sigma=sigma).theoretical_moments.fevd.loc[("y", "Infinity"), "e1"],
        100 * expected)


def test_historical_decomposition_keeps_the_other_declared_size():
    model = load_mod(SOURCE)
    data = pd.DataFrame({"y": [.3, -.2, .5, .1, -.4]})
    declared = model.shock_decomposition(data).smoothed_shocks
    np.testing.assert_allclose(model.shock_decomposition(data, sigma={"e1": .5}).smoothed_shocks, declared,
                               atol=1e-12)
    doubled = model.shock_decomposition(data, sigma={"e1": 1.0, "e2": .2}).smoothed_shocks
    np.testing.assert_allclose(model.shock_decomposition(data, sigma={"e1": 1.0}).smoothed_shocks, doubled,
                               atol=1e-12)
    assert np.max(np.abs(doubled - declared).to_numpy()) > 1e-3


def test_smets_wouters_solution_keeps_its_published_sizes():
    result = solve_sw07()
    name = result.shock_names[0]
    from puremacro.dsge import compute_fevd
    pd.testing.assert_frame_equal(
        compute_fevd(result, [4, None], sigma={name: SW07_SHOCK_STDS[name]}).table,
        compute_fevd(result, [4, None]).table)


def test_a_misspelled_shock_is_an_error():
    model = load_mod(SOURCE)
    for call in (model.fevd, model.fevd_result, model.simulate, model.theoretical_moments):
        with pytest.raises(ModelError, match=r"names \['e_1'\]"):
            call(sigma={"e_1": .5})


CORRELATED = SOURCE.replace("var e2; stderr .2;", "var e2; stderr .2; corr e1, e2 = .6;")


@pytest.mark.parametrize("call", [
    lambda model, sigma: model.theoretical_moments(sigma=sigma).moments,
    lambda model, sigma: model.stoch_simul(order=1, irf=0, sigma=sigma).theoretical_moments.moments,
    lambda model, sigma: model.stoch_simul(order=2, irf=0, sigma=sigma).theoretical_moments.moments,
    lambda model, sigma: load_mod(CORRELATED + "stoch_simul(order=1, irf=0);").execute_mod_commands(
        sigma=sigma).stoch_simul.theoretical_moments.moments,
])
def test_a_mapping_describes_uncorrelated_shocks_and_says_so(call):
    # Var(y) = 4 s1^2/.75 + s2^2 + 2 * 2 * corr * s1 * s2.
    model = load_mod(CORRELATED)
    independent = 4 * .25 / .75 + .04
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(call(model, None).loc["y", "Variance"], independent + 4 * .6 * .5 * .2)
    with pytest.warns(UserWarning, match=r"drops the declared correlation of e1 and e2 \(0.6\)") as caught:
        np.testing.assert_allclose(call(model, {"e1": .5}).loc["y", "Variance"], independent)
    assert len([w for w in caught if "correlation" in str(w.message)]) == 1


def test_an_uncorrelated_decomposition_can_be_asked_for():
    # The refusal of a correlated decomposition points to this call.
    model = load_mod(CORRELATED)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = model.fevd_result([None], sigma={"e1": .5, "e2": .2}).table
    np.testing.assert_allclose(table.loc[("y", "Infinity"), "e1"], _share(.5, .2))


def _smoothed(sizes: tuple[float, float], data: pd.DataFrame) -> np.ndarray:
    """E[e1 | y] from the joint normal density of the shocks and the sample."""
    n = len(data)
    lags = np.subtract.outer(np.arange(n), np.arange(n))
    loading = np.where(lags >= 0, 2 * .5 ** np.clip(lags, 0, None), 0.0)
    before = .5 ** np.add.outer(np.arange(1, n + 1), np.arange(1, n + 1)) / .75   # x(0) is stationary
    cov = sizes[0] ** 2 * (loading @ loading.T + 4 * before) + sizes[1] ** 2 * np.eye(n)
    return sizes[0] ** 2 * loading.T @ np.linalg.solve(cov, data["y"].to_numpy())


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("how", ["read_mod", "load_mod", "ordered"])
def test_sigma_reaches_the_smoother_of_every_runner(declared, how):
    text = SOURCE if declared else SOURCE.split("shocks;")[0]
    text += "varobs y; calib_smoother; shock_decomposition;"
    data = pd.DataFrame({"y": [.3, -.2, .5, .1, -.4]})
    model = read_mod(text) if how == "read_mod" else load_mod(text)
    options = {"ordered": True} if how == "ordered" else {}
    sizes = {"e1": .1} if declared else {"e1": .1, "e2": .2}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = model.execute_mod_commands(data=data, sigma=sizes, **options)
    np.testing.assert_allclose(result.smoother.shocks["e1"], _smoothed((.1, .2), data), atol=1e-12)
    np.testing.assert_allclose(
        result.shock_decomposition.smoothed_shocks["e1"], _smoothed((.1, .2), data), atol=1e-8)


@pytest.mark.parametrize("run", [
    lambda text, sigma: read_mod(text).execute_mod_commands(sigma=sigma),
    lambda text, sigma: load_mod(text).execute_mod_commands(sigma=sigma),
    lambda text, sigma: load_mod(text).execute_mod_commands(sigma=sigma, ordered=True),
])
def test_commands_keep_the_values_of_the_file(run):
    command = "stoch_simul(order=1, irf=0);"
    result = run(SOURCE + command, {"e1": .1}).stoch_simul.theoretical_moments
    np.testing.assert_allclose(result.moments.loc["y", "Variance"], 4 * .01 / .75 + .04)
    # A file that declares nothing has zero variances, as in Dynare.
    bare = SOURCE.split("shocks;")[0] + command
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = run(bare, {"e1": .1}).stoch_simul.theoretical_moments
    np.testing.assert_allclose(result.moments.loc["y", "Variance"], 4 * .01 / .75)
