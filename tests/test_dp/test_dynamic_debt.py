"""Public borrowing, fiscal feedback and the household balance sheet."""

from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import puremacro as pm
from puremacro import dp


EXAMPLES = Path(str(files("puremacro.dp"))) / "_examples"
SOURCE = EXAMPLES / "dynamic_debt.mod"
TEXT = SOURCE.read_text()


@pytest.fixture(scope="module")
def experiment():
    m = pm.load(SOURCE)
    return m.spec, m.solve()


def test_fixed_debt_is_the_stationary_limit(experiment):
    m, x = experiment
    assert dict(m.stock_targets) == {"B": "debt_target"}
    assert "Opening stock B(-1)" in m.explain()
    with pytest.raises(TypeError):
        m.stock_targets["B"] = "tau"
    fixed = pm.load(
        EXAMPLES / "implicit_tax.mod", params={"B": .2, "nodes": 160}
    ).steady_state()
    fields = ["K", "C", "Y", "r", "w", "assets", "next_assets", "rebate"]
    assert_allclose(x.initial.levels[fields], fixed.levels[fields], rtol=0, atol=1e-8)
    assert_allclose(x.initial.distribution, fixed.distribution, rtol=0, atol=1e-9)
    assert_allclose(x.initial.levels.primary_surplus, .2 * fixed.levels.r, atol=1e-9)
    flat = m.transition(periods=8, paths={})
    assert_allclose(flat.path.B, .2, atol=1e-9)
    assert_allclose(flat.path.issuance, 0, atol=1e-9)
    assert_allclose(flat.path.K, fixed.levels.K, atol=1e-8)
    assert_allclose(flat.welfare_percent, 0, atol=1e-7)


def test_nonlinear_transition_reconciles_micro_and_macro_accounts(experiment):
    m, x = experiment
    p = x.path
    mass = x.distributions
    levels = mass.sum(axis=2) @ m.assets
    labor = mass[:-1].sum(axis=1) @ np.exp(m.efficiency)
    consumption = (mass[:-1] * x.consumption).sum(axis=(1, 2))
    income = (1 - p.tau) * p.w * labor + p.rebate
    opening = np.r_[.2, p.B.iloc[:-1]]
    assert_allclose(p.opening, opening, rtol=0, atol=1e-10)
    assert_allclose(levels[:-1], p.K + opening, rtol=0, atol=1e-8)
    assert_allclose(levels[1:], (mass[:-1] * x.savings).sum(axis=(1, 2)), rtol=0, atol=1e-9)
    assert_allclose(levels[1:] + consumption, (1 + p.r) * levels[:-1] + income,
                    rtol=0, atol=1e-9)
    output = p.A * p.K**.36 * labor**.64
    capital_next = levels[1:] - p.B
    assert_allclose(output + .92 * p.K, consumption + capital_next, rtol=0, atol=1e-8)
    assert_allclose(capital_next.iloc[:-1], p.K.iloc[1:], rtol=0, atol=1e-8)
    tax = .64 * output * p.tau
    assert_allclose(p.primary_surplus, tax - p.rebate, atol=1e-9)
    assert_allclose(p.interest, p.r * opening, atol=1e-9)
    assert_allclose(p.issuance, p.B - opening, atol=1e-9)
    assert_allclose(p.B + tax, (1 + p.r) * opening + p.rebate, rtol=0, atol=1e-8)
    assert_allclose(p.B - .2, (1 + p.r - .4) * (opening - .2) + p.stimulus,
                    rtol=0, atol=1e-8)
    assert list(x.checks) == ["treasury", "households", "goods"]
    assert x.checks.abs().max().max() < m.tol
    assert x.markets.abs().max().max() < m.tol


def test_news_moves_consumption_before_the_treasury_borrows(experiment):
    _, x = experiment
    p = x.path
    assert_allclose(p.stimulus, np.r_[0, .025, np.zeros(len(p) - 2)])
    assert p.C.iloc[0] > x.initial.levels.C
    assert_allclose(p.B.iloc[:2], [.2, .225], atol=1e-9)
    assert_allclose(p.issuance.iloc[:2], [0, .025], atol=1e-9)
    assert p.issuance.iloc[2] < 0
    # Rates respond to the change in productive capital. Holding the rate
    # fixed at its stationary value misses the first repayment.
    frozen = .2 + (1 + x.initial.levels.r - .4) * .025
    assert abs(p.B.iloc[2] - frozen) > 1e-7


def test_horizon_extension_and_new_long_run_target(experiment):
    _, x = experiment
    longer = pm.load(SOURCE, params={"T": 180}).solve()
    cols = ["B", "K", "issuance", "rebate", "C"]
    assert_allclose(x.path[cols].iloc[:40], longer.path[cols].iloc[:40], atol=1e-8, rtol=0)
    assert_allclose(x.path[cols], longer.path[cols].iloc[:len(x.path)], atol=1e-6, rtol=0)
    assert longer.terminal_asset_gap < x.terminal_asset_gap
    assert longer.terminal_total_variation < x.terminal_total_variation
    change = pm.load(SOURCE, params={"terminal_debt": .23, "shock": 0}).solve()
    assert_allclose(change.path.opening.iloc[0], .20, atol=1e-9)
    assert .20 < change.path.B.iloc[0] < .23
    assert_allclose(change.path.B.iloc[-1], .23, atol=1e-8)
    assert_allclose(change.terminal.levels.B, .23, atol=1e-9)


def test_small_announcement_matches_linearized_debt_law():
    step = 1e-4
    plus, minus = (
        pm.load(SOURCE, params={"T": 30, "shock": sign * step}).solve()
        for sign in (1, -1)
    )
    # At the stationary target the derivative of r multiplies a zero gap.
    decay = 1 + plus.initial.levels.r - .4
    expected = np.r_[0, decay ** np.arange(29)]
    assert_allclose((plus.path.B - minus.path.B) / (2 * step), expected, atol=2e-5, rtol=0)


def test_missed_endpoints_are_not_accepted():
    with pytest.raises(RuntimeError, match="terminal stock B.*Increase periods"):
        pm.load(SOURCE, params={"T": 6}).solve()
    with pytest.raises(RuntimeError, match="stationary stock B misses debt_target"):
        dp.load_economy(SOURCE).steady_state(inputs={"stimulus": .01})


def test_stationary_derivatives_check_the_stock_target(experiment):
    m, _ = experiment
    result = m.jacobian(inputs=["debt_target", "stimulus"], outputs=["B"], strict=False)
    assert_allclose(result.jacobian.loc["B", "debt_target"], 1., atol=1e-7)
    assert_allclose(result.check_jacobian.loc["stock(B)", "debt_target"], 0., atol=1e-7)
    # A permanent increase in transfers violates the endpoint commitment.
    assert result.check_jacobian.loc["stock(B)", "stimulus"] > 1.
    with pytest.raises(RuntimeError, match="unresolved"):
        result.require()


@pytest.mark.parametrize("old,new,match", [
    ("B=debt_target;", "", "stocks needs"),
    ("B=debt_target;", "X=debt_target;", "declared unknown"),
    ("B=debt_target;", "B=initial_debt;", "unknown = input"),
    ("B=debt_target;", "B=debt_target; B=tau;", "duplicate"),
    ("opening=B(-1);", "opening=B;", "reference inherited"),
])
def test_stocks_block_validates_names_and_timing(old, new, match):
    with pytest.raises(dp.ModelSpecError, match=match):
        dp.load_economy(TEXT.replace(old, new))
