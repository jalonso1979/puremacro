"""Shared tail convention, integration, and failure diagnostics."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro import _tail_risk, asset_pricing as ap, portfolio


@pytest.fixture
def panel():
    return pd.DataFrame(
        [[-.09, .03], [.02, -.06], [.01, -.03], [.03, .01], [.07, .05]],
        index=pd.date_range("2020", periods=5), columns=["stocks", "bonds"])


def test_legacy_optimizer_and_scoring_share_fractional_tail(panel):
    selected = ap.optimize_expected_shortfall(panel, alpha=.3)
    legacy = portfolio.optimize_portfolio(panel, method="min_cvar", cvar_alpha=.3)
    assert_allclose(selected.weights, legacy.weights)
    returns = panel @ selected.weights
    losses = -np.sort(returns)
    exact = (losses[0] + .5 * losses[1]) / 1.5
    assert_allclose([selected.expected_shortfall, legacy.cvar_95,
                     ap.expected_shortfall(returns, .3, method="fractional")], exact)
    # Fixed equal positions make the fractional convention distinguishable.
    held = panel.mean(axis=1)
    assert_allclose(ap.expected_shortfall(held, .3, method="fractional"), (.03 + .5*.02) / 1.5)
    assert_allclose(ap.expected_shortfall(held, .3), .025)
    assert_allclose(ap.value_at_risk(held, .3, method="fractional"), .02)
    assert_allclose(ap.value_at_risk(np.arange(100)/1000, .1, method="fractional"), -.009)
    assert_allclose(portfolio.optimize_portfolio(
        panel, method="min_cvar", min_weight=.5, cvar_alpha=.3).cvar_95, (.03 + .5*.02) / 1.5)
    with pytest.raises(ValueError, match="cvar_alpha"):
        portfolio.optimize_portfolio(panel, method="min_cvar", cvar_alpha=0)


def test_uniform_tie_attribution_is_stable_across_units():
    # The minimax weights equalize the two scenario losses.
    for s in (1., .1, .01, 1e-9):
        r = pd.DataFrame(-s * np.diag([.02, .13]), columns=["a", "b"],
                         index=pd.date_range("2000", periods=2))
        result = ap.optimize_expected_shortfall(r)
        assert_allclose(result.weights, [13/15, 2/15])
        assert_allclose(result.risk_contributions / s, [.13/15, .13/15])


def test_uncertainty_and_lagged_execution_do_not_see_future_returns(panel):
    def decisions(r):
        return ap.walk_forward_weights(
            r, lambda h: ap.optimize_expected_shortfall(
                h, alpha=.4, wasserstein_radius=.002).as_series(), min_history=2)

    targets = decisions(panel)
    changed = panel.copy()
    changed.iloc[3:, 0] = -.12
    pd.testing.assert_frame_equal(decisions(changed).iloc[:3], targets.iloc[:3])
    run = ap.backtest_portfolio(panel, targets, execution_lag=2, cost_bps=10)
    assert_allclose(run.weights.iloc[:3], 0.)
    assert_allclose(run.weights.iloc[3], targets.iloc[1])
    assert_allclose(run.ledger.cost.iloc[3], .001/1.001)
    pd.testing.assert_frame_equal(ap.replay_backtest(run.to_json()).ledger, run.ledger)


def test_probabilities_align_by_date_and_can_exclude_a_crash(panel):
    p = pd.Series([0., .25, .25, .25, .25], index=panel.index).iloc[::-1]
    result = ap.optimize_expected_shortfall(panel, probabilities=p)
    assert_allclose(result.weights, [1., 0.])
    assert result.expected_shortfall == pytest.approx(-.01)
    assert result.to_markdown() and result.to_latex() and result.to_typst()
    with pytest.raises(ValueError):
        result.weights[0] = 0
    with pytest.raises(ValueError):
        result.risk_contributions[0] = 0
    for invalid in [p.iloc[1:], p.set_axis([panel.index[0]]*5), p*2, p*float('nan'),
                    p.where(p.index != panel.index[0], -.2), p.reset_index(drop=True)]:
        with pytest.raises(ValueError, match="probabilities"):
            ap.optimize_expected_shortfall(panel, probabilities=invalid)


@pytest.mark.parametrize("options", [
    dict(alpha=0), dict(alpha=1), dict(alpha=np.nan), dict(wasserstein_radius=-.01),
    dict(max_weight=.4), dict(max_weight=pd.Series({"a": .7, "b": .8})),
    dict(previous_weights=[1., .01]), dict(previous_weights=[-.1, .1]),
    dict(max_turnover=1.), dict(turnover_penalty=.01), dict(turnover_penalty=-.1),
    dict(max_turnover=-1., previous_weights=[0., 0.]), dict(target_return=np.inf),
    dict(tolerance=0),
])
def test_invalid_designs_raise(panel, options):
    with pytest.raises(ValueError):
        ap.optimize_expected_shortfall(panel, **options)


def test_bad_data_are_not_repaired(panel):
    for bad in [panel.iloc[::-1], panel*100, panel.reset_index(drop=True),
                panel.where(panel > 0), panel.mask(panel < 0, -1.01)]:
        with pytest.raises(ValueError):
            ap.optimize_expected_shortfall(bad)


def test_both_entry_points_reject_solver_failure(panel, monkeypatch):
    def failure(*args, **kwargs):
        return SimpleNamespace(success=False, status=4, message="numerical error")

    monkeypatch.setattr(_tail_risk, "linprog", failure)
    with pytest.raises(RuntimeError, match="numerical error"):
        ap.optimize_expected_shortfall(panel)
    with pytest.raises(RuntimeError, match="numerical error"):
        portfolio.optimize_portfolio(panel, method="min_cvar")


def test_dual_check_catches_feasible_but_suboptimal_positions(panel, monkeypatch):
    original = _tail_risk.linprog

    def unreliable(*args, **kwargs):
        result = original(*args, **kwargs)
        result.x[:2] = [1., 0.]
        return result

    monkeypatch.setattr(_tail_risk, "linprog", unreliable)
    with pytest.raises(RuntimeError, match="gap"):
        ap.optimize_expected_shortfall(panel)


def test_comparison_resamples_dates_in_common_and_reselects_each_tail(panel):
    r = panel.assign(copy=panel.bonds, gain=panel.bonds+.01)
    options = dict(alpha=.3, block_length=2, n_boot=49, seed=72)
    out = ap.compare_expected_shortfall(r, panel.bonds, **options)
    assert_allclose(out.loc["copy", ["difference", "lower", "upper"]], 0.)
    assert_allclose(out.loc["gain", ["difference", "lower", "upper"]], -.01)
    assert_allclose(out.tail_mass_rows, 1.5)
    assert_allclose(out.expected_shortfall, ap.expected_shortfall(r, .3, "fractional"))
    # Reproduce the actual paired draws by taking each month and its successor.
    def worst(x):
        lo, hi = sorted(x)[:2]
        return -(2 * lo + hi) / 3

    rng = np.random.default_rng(72)
    differences = []
    for _ in range(49):
        dates = [j % 5 for i in rng.integers(0, 5, 3) for j in (i, i+1)][:5]
        differences.append(worst(r.stocks.iloc[dates]) - worst(r.bonds.iloc[dates]))
    assert_allclose(out.loc["stocks", ["lower", "upper"]], np.quantile(differences, [.025, .975]))
    with pytest.raises(ValueError, match="benchmark"):
        ap.compare_expected_shortfall(r, panel.bonds.iloc[::-1], **options)
    with pytest.raises(ValueError, match="block_length"):
        ap.compare_expected_shortfall(r, panel.bonds, block_length=len(r))
