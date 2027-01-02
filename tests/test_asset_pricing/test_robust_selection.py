"""Independent finite-scenario checks for portfolio expected shortfall."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro import asset_pricing as ap


def _returns(rows):
    return pd.DataFrame(rows, index=pd.date_range("2000", periods=len(rows)),
                        columns=["a", "b"])


@pytest.mark.parametrize("radius, penalty", [(0., 0.), (.006, .004), (.003, .03)])
def test_weighted_solution_matches_all_two_asset_breakpoints(radius, penalty):
    r = _returns([[-.15, .04], [.01, -.03], [-.05, -.01],
                  [.04, -.07], [.08, .01], [.02, .025]])
    counts = np.array([1, 2, 3, 1, 2, 1])
    expanded = np.repeat(r.to_numpy(), counts, axis=0)
    prior = .72
    alpha = .275

    # Between crossings of scenario returns, the ordering is fixed. The only
    # other kinks are the largest-position switch and the no-trade point.
    candidates = {0., 1., .5, prior}
    for (a, b), (c, d) in combinations(r.to_numpy(), 2):
        slope = (a - b) - (c - d)
        if slope and 0 < (d - b) / slope < 1:
            candidates.add((d - b) / slope)

    def score(x):
        worst = np.sort(expanded @ [x, 1 - x])[:3]
        # The worst 27.5% of ten equiprobable scenarios contains 2.75 rows.
        es = -np.average(worst, weights=[1., 1., .75])
        robust = es + radius / alpha * max(x, 1 - x)
        return robust + penalty * 2 * abs(x - prior), es, robust

    x = min(candidates, key=lambda x: score(x)[0])
    objective, es, robust = score(x)
    options = dict(alpha=alpha, wasserstein_radius=radius, turnover_penalty=penalty,
                   previous_weights=pd.Series({"b": 1 - prior, "a": prior}))
    weighted = ap.optimize_expected_shortfall(
        r, probabilities=pd.Series(counts / counts.sum(), index=r.index), **options)
    repeated = ap.optimize_expected_shortfall(_returns(expanded), **options)
    for out in (weighted, repeated):
        assert tuple(out.as_series().index) == ("a", "b")
        assert_allclose(out.weights, [x, 1 - x], atol=1e-9)
        assert_allclose(out.expected_return, expanded.mean(axis=0) @ [x, 1 - x])
        assert_allclose(out.turnover, 2 * abs(x - prior))
        assert_allclose([out.objective, out.expected_shortfall, out.robust_expected_shortfall],
                        [objective, es, robust], atol=1e-10)
        assert_allclose(out.risk_contributions.sum(), es)
        assert 0 <= out.optimality_gap < 1e-7
        assert out.constraint_violation < 1e-9


def test_only_required_mass_at_tied_boundary_counts():
    r = _returns([[-.10, -.02], [-.08, .04], [.01, -.05], [.02, .04]])
    p = pd.Series([.1, .2, .2, .5], index=r.index)
    out = ap.optimize_expected_shortfall(r, alpha=.25, probabilities=p, max_weight=.5)
    # The cap fixes equal weights. Only .15 of the .40 mass at 2% loss fits.
    assert_allclose(out.expected_shortfall, (.10 * .06 + .15 * .02) / .25)
    assert_allclose(out.risk_contributions.sum(), out.expected_shortfall)
    assert out.turnover == 0


def test_all_gains_have_negative_es_and_adversarial_shift_attains_robust_loss():
    r = _returns([[.02, .01], [.08, .07], [.03, .02], [.05, .04]])
    nominal = ap.optimize_expected_shortfall(r, alpha=.25)
    assert_allclose(nominal.weights, [1., 0.], atol=1e-10)
    assert_allclose(nominal.expected_shortfall, -.02)

    # Asset a earns 1pp more in every state. Moving one quarter of the mass
    # by 2pp along its largest holding costs .005 and makes 50/50 optimal.
    robust = ap.optimize_expected_shortfall(r, alpha=.25, wasserstein_radius=.005)
    assert_allclose(robust.weights, [.5, .5])
    stressed = r.to_numpy(copy=True)
    stressed[0, 0] -= .02
    assert_allclose(robust.robust_expected_shortfall, -(stressed @ robust.weights).min())


@pytest.mark.parametrize("constraint", [
    dict(max_weight=pd.Series({"b": .4, "a": .9})),
    dict(previous_weights=[.8, .2], max_turnover=.4),
    dict(target_return=.022),
])
def test_binding_constraints_and_tail_contributions(constraint):
    # Mean returns are .03 and .01. Each constraint separately forces a
    # minimum 60% allocation to a, the riskier asset in the worst state.
    r = _returns([[-.12, -.01], [.10, .01], [.11, .03]])
    out = ap.optimize_expected_shortfall(
        r, alpha=.2, wasserstein_radius=.001, **constraint)
    assert_allclose(out.weights, [.6, .4])
    assert_allclose(out.expected_return, .022)
    assert_allclose(out.risk_contributions, [.072, .004])
    assert_allclose(out.robust_expected_shortfall, .079)


def test_unreachable_floor_is_not_relaxed_to_the_best_feasible_return():
    r = _returns([[-.12, -.01], [.10, .01], [.11, .03]])
    # Starting from 20% in a, the gross turnover budget only allows 55%.
    with pytest.raises(ValueError, match="infeasible"):
        ap.optimize_expected_shortfall(
            r, target_return=.022, previous_weights=[.2, .8], max_turnover=.7)
