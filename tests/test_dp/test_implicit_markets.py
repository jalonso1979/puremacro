"""Matched market equations for a gradual tax reform and a fixed debt stock."""

from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import puremacro as pm
from puremacro import dp


EXAMPLES = Path(str(files("puremacro.dp"))) / "_examples"
IMPLICIT = EXAMPLES / "implicit_tax.mod"
EXPLICIT = EXAMPLES / "smoothed_tax.mod"
SOURCE = IMPLICIT.read_text()
PREFIX, REST = SOURCE.split("equilibrium;\n")
ROWS, SUFFIX = REST.split("end;", 1)
BUDGET, RULE, CAPITAL = ROWS.strip().splitlines()


def _with_markets(*rows):
    return PREFIX + "equilibrium;\n" + "\n".join(rows) + "\nend;" + SUFFIX


def _line(source, statement):
    return source[:source.index(statement)].count("\n") + 1


def test_matching_is_independent_of_source_order_and_does_not_solve():
    original = pm.load(IMPLICIT).spec
    report = original.market_structure()
    assert report.index.name == "unknown"
    assert list(report.index) == ["K", "rebate", "tau"]
    assert report.name.tolist() == ["capital", "government budget", "tax rule"]
    assert report.sign.tolist() == [-1, 1, 1]
    assert report.attrs["structural_rank"] == 3
    assert report.loc["K", "line"] == _line(SOURCE, "assets = K + B")
    assert report.loc["K", "direct"] == ("K",)
    assert report.loc["K", "dependencies"] == ("K", "rebate", "tau")
    assert report.loc["rebate", "dependencies"] == ("K", "rebate", "tau")
    assert report.loc["tau", "dependencies"] == ("tau",)
    assert "structural rank 3/3" in original.explain()
    assert "government budget (line" in original.explain()
    changed = dp.load_economy(_with_markets(CAPITAL, BUDGET, RULE)).market_structure()
    pd.testing.assert_frame_equal(changed.drop(columns="line"), report.drop(columns="line"))
    report.loc["K", "sign"] = 0
    assert original.market_structure().loc["K", "sign"] == -1


def test_full_matching_follows_prices_and_the_household_distribution():
    # No bare unknown on either side of the capital or revenue restriction.
    # The policy pins tau, revenue can then use only K via the wage, leaving
    # the asset distribution to identify the household transfer.
    model = dp.load_economy(_with_markets(
        "assets = 4;", RULE, '[name="tax collection"] revenue = .01;'
    ))
    report = model.market_structure()
    assert report.loc["K", "name"] == "tax collection"
    assert report.loc["K", "direct"] == ()
    assert report.loc["K", "dependencies"] == ("K", "tau")
    assert report.loc["rebate", "equation"] == "assets = 4"
    assert report.loc["rebate", "direct"] == ()
    assert report.loc["rebate", "dependencies"] == ("K", "rebate", "tau")


def test_reordered_implicit_transition_matches_independently_specified_model():
    old = pm.load(EXPLICIT).solve()
    for case in (pm.load(IMPLICIT).spec, dp.load_economy(_with_markets(CAPITAL, RULE, BUDGET))):
        x = case.solve()
        assert_allclose(x.initial.levels, old.initial.levels, rtol=0, atol=2e-8)
        assert_allclose(x.terminal.levels, old.terminal.levels, rtol=0, atol=2e-8)
        assert_allclose(x.path, old.path, rtol=0, atol=2e-8)
        assert_allclose(x.distributions, old.distributions, rtol=0, atol=1e-8)
        assert_allclose(x.welfare_percent, old.welfare_percent, atol=1e-7)
        assert list(x.markets) == ["K", "rebate", "tau"]
        assert x.checks.abs().max().max() < case.tol
        assert_allclose(x.path.tau, .12 - .07 * .5 ** np.arange(1, 161), atol=2e-9)


@pytest.mark.parametrize("dates", [None, [0, 3, 5]])
def test_market_and_solution_derivatives_match_after_reordering(dates):
    params = {"T": 6, "reform_tax": .05}
    opts = dict(inputs=["target"], outputs=["K", "rebate", "tau", "C"], dates=dates)
    expected = pm.load(EXPLICIT, params=params).jacobian(**opts)
    # Multiple identical left sides are legitimate. Signed residuals use
    # the same orientation as the separate target equations.
    source = _with_markets(
        "0 = revenue - rebate - r*B;", "0 = assets - K - B;", RULE
    )
    case = dp.load_economy(source, params=params)
    actual = case.jacobian(**opts, verify=True)
    for field in ("market_jacobian", "market_forcing", "jacobian", "direct", "feedback"):
        pd.testing.assert_frame_equal(
            getattr(actual, field), getattr(expected, field), atol=1e-7, rtol=1e-7
        )
    assert actual.verified_error < 1e-4
    assert_allclose(actual.check_jacobian, 0, atol=1e-7)


def test_lead_on_the_left_uses_the_terminal_level():
    source = _with_markets(
        "tau - persistence*tau(+1) = (1-persistence)*target;", BUDGET, CAPITAL
    )
    model = dp.load_economy(source, params={"T": 5, "reform_tax": .05})
    j = model.jacobian(inputs=["target"], outputs=["tau"], dates=[4])
    assert_allclose(j.jacobian.values[:, 0], .5 ** np.arange(5, 0, -1), atol=1e-8)


def test_nonlinear_residual_retains_its_units_and_equilibrium_derivative():
    source = SOURCE.replace("assets = K + B", "K^2 = (assets - B)^2")
    model = dp.load_economy(source)
    options = dict(inputs=["target"], outputs=["K", "tau", "C"])
    old = pm.load(EXPLICIT).jacobian(**options)
    new = model.jacobian(**options)
    # At the positive root, d(K²-assets²) = 2K d(K-assets). This scaling
    # matters for market derivatives and cancels in the equilibrium response.
    assert_allclose(new.market_jacobian.loc["K"],
                    2 * new.levels.K * old.market_jacobian.loc["K"], atol=1e-6)
    assert_allclose(new.jacobian, old.jacobian, atol=1e-6)


def test_positive_debt_is_serviced_and_excluded_from_physical_investment():
    bonds = .2
    m = pm.load(IMPLICIT, params={"B": bonds})
    x = m.steady_state().levels
    assert_allclose(x.assets, x.K + bonds, rtol=0, atol=1e-8)
    assert_allclose(x.rebate + x.r * bonds, x.tau * x.w * x.L, rtol=0, atol=1e-8)
    assert_allclose(x.Y - x.C, .08 * x.K, rtol=0, atol=1e-8)
    j = m.jacobian(parameters=["B"], outputs=["assets", "K", "r", "rebate", "revenue"])
    change = j.jacobian["B"]
    assert_allclose(change.assets - change.K, 1, atol=1e-7)
    assert_allclose(change.revenue - change.rebate, x.r + bonds * change.r, atol=1e-7)
    with pytest.raises(RuntimeError, match="accounting check"):
        dp.load_economy(SOURCE.replace("rebate + r*B", "rebate"), params={"B": bonds}).steady_state()


@pytest.mark.parametrize("example", ["labor_supply", "redistribution_types"])
def test_endogenous_hours_and_permanent_types(example):
    source = (EXAMPLES / f"{example}.mod").read_text()
    indirect = source.replace("K=assets;", "assets-K=0;").replace(
        "L=labor;", "labor-L=0;"
    ).replace("rebate=tax_revenue;", "tax_revenue-rebate=0;").replace(
        "rebate=revenue;", "revenue-rebate=0;"
    )
    old = dp.load_economy(source)
    new = dp.load_economy(indirect)
    report = new.market_structure()
    assert report.loc["K", "dependencies"] == tuple(old.unknowns)
    if new.labor:
        assert report.loc["L", "dependencies"] == tuple(old.unknowns)
    assert_allclose(new.steady_state().levels, old.steady_state().levels, rtol=0, atol=1e-9)


def test_missing_extra_duplicate_and_unmatched_equations_locate_sources():
    missing = _with_markets(RULE, BUDGET)
    with pytest.raises(dp.ModelSpecError, match=rf"missing market for K \(line {_line(missing, 'K=4.9')}\)"):
        dp.load_economy(missing)
    with pytest.raises(dp.ModelSpecError, match="Structural rank 0.*missing market"):
        dp.load_economy(_with_markets())
    with pytest.raises(dp.ModelSpecError, match="unmatched equations .*line .*checks"):
        dp.load_economy(_with_markets(CAPITAL, RULE, BUDGET, "[name='extra'] K=4;"))
    duplicate = _with_markets(BUDGET, RULE, "[name='again'] 0 = revenue - (rebate + r*B);")
    with pytest.raises(dp.ModelSpecError) as err:
        dp.load_economy(duplicate)
    assert f":{_line(duplicate, 'again')}: duplicate equilibrium equation" in str(err.value)
    assert f"'government budget' at line {_line(duplicate, 'government budget')}" in str(err.value)
    with pytest.raises(dp.ModelSpecError, match="duplicate market name 'capital'.*line"):
        dp.load_economy(_with_markets(CAPITAL, RULE.replace("tax rule", "capital"), BUDGET))
    # All unknowns occur, yet two equations depend on tau alone.
    with pytest.raises(dp.ModelSpecError, match="Structural rank 2.*missing market.*unmatched"):
        dp.load_economy(_with_markets("K + rebate = 4;", RULE, "tau = target;"))


def test_numerical_singularity_is_distinct_from_structural_matching():
    case = dp.load_economy(_with_markets(
        "[name='joint'] K + rebate = 0;", RULE, "[name='scaled'] 2*(K + rebate) = 0;"
    ))
    assert case.market_structure().attrs["structural_rank"] == 3
    with pytest.raises(RuntimeError, match="Numerical rank 2/3.*full structural rank") as err:
        case.steady_state()
    assert "joint (line " in str(err.value) and "scaled (line " in str(err.value)


@pytest.mark.parametrize("bad", [
    "K == assets;", "K = (assets > 0);", "K = assets = 0;", "= assets;",
    "[name=''] K=assets;", "[capital] K=assets;", "K(+2) = assets;",
])
def test_invalid_equation_reports_original_statement(bad):
    source = _with_markets(RULE, bad, BUDGET)
    with pytest.raises(dp.ModelSpecError, match=rf":{_line(source, bad)}: "):
        dp.load_economy(source)
