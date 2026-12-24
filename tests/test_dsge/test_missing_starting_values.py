"""A model file without starting values asks for them when zero is no place to start."""
from __future__ import annotations

import warnings

import pytest

from puremacro.dsge import SteadyStateError, load_mod

# n = 0 solves n = n^h, and the derivative there is infinite. The other steady state is n = 1.
POWER = """var n; varexo e; parameters h; h = 0.4;
model; n = n(-1)^h*exp(e); end;
{start}shocks; var e; stderr 0.1; end;"""
# log(0) is not finite.
LOG = """var c k; varexo e; parameters h; h = 0.4;
model; c = log(k(-1)) + e; k = 2 + h*c(-1); end;
{start}shocks; var e; stderr 0.1; end;"""
ADVICE = ("The file gives no starting values, so the search started from zero: write them in an initval or "
          "steady_state_model block, or pass guess=.")

SOLVERS = [load_mod, lambda text: load_mod(text, order=2)]


@pytest.mark.parametrize("solve", SOLVERS, ids=["load_mod", "second order"])
def test_infinite_derivatives_at_zero_ask_for_starting_values(solve):
    with pytest.raises(SteadyStateError) as caught:
        solve(POWER.format(start=""))
    assert str(caught.value) == (
        "The derivatives of equation 1 are not finite at the steady state (n = 0), so the model cannot be "
        "solved around that point. Give starting values near another steady state. " + ADVICE)


@pytest.mark.parametrize("solve", SOLVERS, ids=["load_mod", "second order"])
def test_a_search_that_fails_from_zero_says_where_it_started(solve):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(SteadyStateError) as caught:
            solve(LOG.format(start=""))
    assert str(caught.value).endswith(" " + ADVICE)


@pytest.mark.parametrize("start", ["initval; n = 0.8; end;\n", "steady_state_model; n = 1; end;\n"])
def test_with_starting_values_the_power_model_solves(start):
    """Around n = 1 the model is log n = h log n(-1) + e."""
    model = load_mod(POWER.format(start=start))
    assert model.steady_state["n"] == pytest.approx(1.0)
    assert model.irf("e", 2)["n"].tolist() == pytest.approx([1.0, 0.4, 0.16])


def test_with_starting_values_the_log_model_solves():
    """The steady state solves k = 2 + h log k, and c follows k with a lag."""
    model = load_mod(LOG.format(start="initval; c = 1; k = 2; end;\n"))
    k = model.steady_state["k"]
    assert k == pytest.approx(2 + 0.4 * model.steady_state["c"]) and k > 2
    assert model.irf("e", 2)["k"].tolist() == pytest.approx([0.0, 0.4, 0.0])


@pytest.mark.parametrize("given", [dict(text="initval; n = 0; end;\n"), dict(guess={"n": 0.0})], ids=["initval", "guess"])
def test_a_starting_value_of_the_user_is_not_called_a_missing_one(given):
    with pytest.raises(SteadyStateError, match=r"not finite at the steady state \(n = 0\)") as caught:
        load_mod(POWER.format(start=given.get("text", "")), guess=given.get("guess"))
    assert "started from zero" not in str(caught.value)
