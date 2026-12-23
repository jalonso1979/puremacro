"""Units, names and failures of the allocation functions in ``puremacro.portfolio``.

Every reference is computed in the test from first principles (quadratic forms,
the normal expected-shortfall formula, the He-Litterman posterior), never read
off the functions under test.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.portfolio import (
    black_litterman,
    hierarchical_risk_parity,
    markowitz_frontier,
    optimize_portfolio,
    shrink_covariance,
)
from puremacro.portfolio import allocation as alloc_mod
from puremacro.portfolio._inputs import observations_per_year


# Normal 95% expected shortfall per unit of volatility: pdf(z)/0.05 at z = -1.6448536,
# i.e. exp(-1.6448536**2/2)/sqrt(2 pi)/0.05 (McNeil, Frey and Embrechts, eq. 2.24).
ES95 = np.exp(-0.5 * 1.6448536269514722**2) / np.sqrt(2.0 * np.pi) / 0.05


def _returns(T: int, sd, freq: str, seed: int = 0, start: str = "2015-01-01") -> pd.DataFrame:
    sd = np.asarray(sd, dtype=float)
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((T, 1))
    data = 0.02 * sd + sd * (0.5 * common + np.sqrt(0.75) * rng.standard_normal((T, len(sd))))
    index = pd.date_range(start, periods=T, freq=freq)
    return pd.DataFrame(data, index=index, columns=["A", "B", "C", "D"][: len(sd)])


@pytest.fixture
def daily() -> pd.DataFrame:
    """Five years of daily returns whose last 60 days are three times as volatile."""
    R = _returns(1260, [0.012, 0.004, 0.008], "B")
    R.iloc[-60:] *= 3.2
    return R


@pytest.fixture
def monthly() -> pd.DataFrame:
    return _returns(120, [0.045, 0.020, 0.035, 0.015], "ME", seed=3)


# ---------------------------------------------------------------------------
# Units of a supplied covariance
# ---------------------------------------------------------------------------


def test_per_period_covariance_is_annualized_however_turbulent_its_window(daily):
    S = daily.iloc[-60:].cov().to_numpy()
    assert np.mean(np.diag(S)) > 2.5 * np.mean(daily.var())  # the case a size rule got wrong
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = optimize_portfolio(daily, S, method="min_variance", periods_per_year=252)
    w = res.weights
    assert res.volatility == pytest.approx(np.sqrt(252 * w @ S @ w), rel=1e-10)
    assert res.expected_return == pytest.approx(252 * float(daily.mean() @ w), rel=1e-10)
    assert res.metadata["cov_units"] == "per_period"


def test_volatility_is_continuous_in_the_supplied_covariance(monthly):
    S = monthly.cov().to_numpy()
    lo = optimize_portfolio(monthly, 2.4 * S, method="equal_weight").volatility
    hi = optimize_portfolio(monthly, 2.6 * S, method="equal_weight").volatility
    assert hi / lo == pytest.approx(np.sqrt(2.6 / 2.4), rel=1e-10)


def test_kelly_weights_do_not_depend_on_how_the_covariance_is_expressed(daily):
    S = daily.iloc[-60:].cov().to_numpy()
    mu = 252 * daily.mean().to_numpy()
    per_period = optimize_portfolio(daily, S, method="kelly", periods_per_year=252)
    annual = optimize_portfolio(daily, 252 * S, method="kelly", periods_per_year=252, cov_units="annual")
    from_mu = optimize_portfolio(mu, 252 * S, method="kelly")
    np.testing.assert_allclose(per_period.weights, annual.weights, atol=1e-7)
    np.testing.assert_allclose(per_period.weights, from_mu.weights, atol=1e-7)


@pytest.mark.parametrize("periods, freq", [(2, "2QE"), (4, "QE"), (12, "ME")])
def test_annual_covariance_is_used_as_given(periods, freq):
    R = _returns(80, [0.05, 0.03], freq)
    S = periods * R.cov().to_numpy()
    res = optimize_portfolio(R, S, method="equal_weight", cov_units="annual", periods_per_year=periods)
    w = np.array([0.5, 0.5])
    assert res.volatility == pytest.approx(np.sqrt(w @ S @ w), rel=1e-12)


def test_covariance_that_looks_annual_warns_unless_its_unit_is_stated(monthly):
    annual = 12 * monthly.cov().to_numpy()
    with pytest.warns(UserWarning, match="cov_units='annual'"):
        optimize_portfolio(monthly, annual, method="equal_weight")
    with pytest.warns(UserWarning, match="cov_units='per_period'"):
        optimize_portfolio(monthly, annual / 12, method="equal_weight", cov_units="annual")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        optimize_portfolio(monthly, annual, method="equal_weight", cov_units="annual")
        optimize_portfolio(monthly, annual / 12, method="equal_weight")
        optimize_portfolio(monthly, 5 * annual / 12, method="equal_weight", cov_units="per_period")
    with pytest.raises(ValueError, match="cov_units"):
        optimize_portfolio(monthly, annual, cov_units="monthly")


def test_frontier_and_hrp_read_the_covariance_unit(daily):
    S = daily.iloc[-60:].cov().to_numpy()
    front = markowitz_frontier(daily, S, n_points=4, periods_per_year=252)
    for w, vol in zip(front.frontier_weights, front.frontier_vols):
        assert vol == pytest.approx(np.sqrt(252 * w @ S @ w), rel=1e-10)
    hrp = hierarchical_risk_parity(S, is_cov=True, cov_units="per_period", periods_per_year=252)
    assert hrp.volatility == pytest.approx(np.sqrt(252 * hrp.weights @ S @ hrp.weights), rel=1e-10)
    # Zero-mean normal expected shortfall over one day.
    assert hrp.cvar_95 == pytest.approx(ES95 * np.sqrt(hrp.weights @ S @ hrp.weights), rel=1e-8)


def test_hrp_through_optimize_portfolio_uses_the_covariance_and_rf(monthly):
    S = np.diag([0.04, 0.01, 0.09, 0.0025]) / 12
    res = optimize_portfolio(monthly, S, method="hrp", rf=0.01)
    # HRP on a diagonal covariance splits every cluster by inverse variance, which
    # is the inverse-variance portfolio (Lopez de Prado 2016, section 4.3).
    ivp = (1 / np.diag(S)) / np.sum(1 / np.diag(S))
    np.testing.assert_allclose(res.weights, ivp, atol=1e-10)
    vol = np.sqrt(12 * res.weights @ S @ res.weights)
    assert res.sharpe_ratio == pytest.approx((12 * float(monthly.mean() @ res.weights) - 0.01) / vol)
    with pytest.warns(UserWarning, match="does not impose"):
        optimize_portfolio(monthly, S, method="hrp", max_weight=0.3)


def test_labelled_covariance_is_matched_by_name(monthly):
    S = monthly.cov()
    shuffled = S.loc[["C", "A", "D", "B"], ["C", "A", "D", "B"]]
    a = optimize_portfolio(monthly, S, method="min_variance")
    b = optimize_portfolio(monthly, shuffled, method="min_variance")
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-10)
    with pytest.raises(ValueError, match="labelled"):
        optimize_portfolio(monthly, S.rename(columns={"A": "X"}, index={"A": "X"}))
    unlabelled = optimize_portfolio(monthly.to_numpy(), shuffled, method="min_variance",
                                    asset_names=list("ABCD"))
    np.testing.assert_allclose(unlabelled.weights, a.weights, atol=1e-10)
    mu = pd.Series([0.05, 0.03], index=["B", "A"])
    named = optimize_portfolio(mu, 12 * S.loc[["A", "B"], ["A", "B"]], method="equal_weight")
    assert named.asset_names == ("B", "A")
    assert named.risk_contributions[0] == pytest.approx(
        (S.loc["B", "B"] + S.loc["A", "B"]) / S.loc[["A", "B"], ["A", "B"]].to_numpy().sum()
    )


def test_covariance_labels_may_follow_asset_names(monthly):
    """asset_names renames the assets; a covariance may use the old or the new names."""
    S = monthly.cov()
    new = ["a", "b", "c", "d"]
    ref = optimize_portfolio(monthly, S, method="min_variance")
    renamed = S.set_axis(new, axis=0).set_axis(new, axis=1)
    shuffled = renamed.loc[["c", "a", "d", "b"], ["c", "a", "d", "b"]]
    for cov in (S, renamed, shuffled):
        res = optimize_portfolio(monthly, cov, method="min_variance", asset_names=new)
        assert res.asset_names == tuple(new)
        np.testing.assert_allclose(res.weights, ref.weights, atol=1e-10)


def test_covariance_with_permuted_rows_is_refused(monthly):
    S = monthly.cov()
    rows_moved = S.loc[["C", "A", "D", "B"]]
    calls = [
        lambda: optimize_portfolio(monthly, rows_moved),
        lambda: optimize_portfolio([0.05, 0.04, 0.03, 0.02], rows_moved),
        lambda: hierarchical_risk_parity(rows_moved, is_cov=True),
        lambda: black_litterman(rows_moved, [0.25] * 4, P=np.array([[1.0, -1.0, 0.0, 0.0]]), Q=[0.0]),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="rows and columns of cov"):
            call()


def test_invalid_covariances_are_reported(monthly):
    with pytest.raises(ValueError, match="shape"):
        optimize_portfolio(monthly, np.eye(3))
    with pytest.raises(ValueError, match="NaN"):
        optimize_portfolio(monthly, np.full((4, 4), np.nan))
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]]) * 0.01  # eigenvalues 0.03 and -0.01
    with pytest.warns(UserWarning, match="not a covariance matrix"):
        optimize_portfolio([0.05, 0.04], indefinite, method="equal_weight")


# ---------------------------------------------------------------------------
# Black-Litterman: one time unit
# ---------------------------------------------------------------------------


def _bl_inputs(monthly):
    return dict(P=np.array([[1.0, -1.0, 0.0, 0.0]]), Q=[0.04 / 12], confidences=[0.7])


def test_black_litterman_statistics_share_the_unit_of_the_inputs(monthly):
    S = shrink_covariance(monthly)
    mkt = [0.5, 0.3, 0.1, 0.1]
    res = black_litterman(S, mkt, asset_names=monthly.columns, **_bl_inputs(monthly))
    w = res.weights
    sd = np.sqrt(w @ S @ w)
    mean = float(res.metadata["posterior_returns"] @ w)
    assert res.asset_names == tuple(monthly.columns)
    assert res.expected_return == pytest.approx(mean, rel=1e-12)
    assert res.volatility == pytest.approx(sd, rel=1e-12)
    # The expected shortfall is the one those two numbers imply, over one month.
    assert res.cvar_95 == pytest.approx(-mean + ES95 * sd, rel=1e-8)

    year = black_litterman(S, mkt, periods_per_year=12, **_bl_inputs(monthly))
    np.testing.assert_allclose(year.weights, w, atol=1e-10)
    assert year.expected_return == pytest.approx(12 * mean, rel=1e-10)
    assert year.volatility == pytest.approx(np.sqrt(12) * sd, rel=1e-10)
    assert year.sharpe_ratio == pytest.approx(np.sqrt(12) * mean / sd, rel=1e-10)
    assert year.cvar_95 == pytest.approx(-mean + ES95 * sd, rel=1e-8)


def test_black_litterman_posterior_matches_the_textbook_formula(monthly):
    """He-Litterman (1999): mu = [(tau S)^-1 + P'O^-1 P]^-1 [(tau S)^-1 pi + P'O^-1 Q]."""
    S = monthly.cov().to_numpy()
    mkt = np.array([0.5, 0.3, 0.1, 0.1])
    P = np.array([[1.0, -1.0, 0.0, 0.0]])
    Q = np.array([0.04 / 12])
    tau, delta = 0.05, 2.5
    omega = np.diag(np.diag(P @ (tau * S) @ P.T))
    prior = np.linalg.inv(tau * S)
    view = np.linalg.inv(omega)
    expected = np.linalg.solve(prior + P.T @ view @ P, prior @ (delta * S @ mkt) + P.T @ view @ Q)
    res = black_litterman(S, mkt, P=P, Q=Q, tau=tau, delta=delta)
    np.testing.assert_allclose(res.metadata["posterior_returns"], expected, rtol=1e-9)


def test_black_litterman_matches_named_inputs(monthly):
    S = shrink_covariance(monthly)
    ref = black_litterman(S, [0.5, 0.3, 0.1, 0.1], **_bl_inputs(monthly))
    caps = pd.Series([50.0, 30.0, 10.0, 10.0], index=list("ABCD"))
    from_series = black_litterman(S, caps, **_bl_inputs(monthly))
    assert from_series.asset_names == ("A", "B", "C", "D")
    np.testing.assert_allclose(from_series.weights, ref.weights, atol=1e-9)

    frame = pd.DataFrame(S, index=list("ABCD"), columns=list("ABCD"))
    view = pd.DataFrame([[-1.0, 1.0, 0.0, 0.0]], columns=list("BADC"))
    named = black_litterman(frame, {"D": 1, "C": 1, "B": 3, "A": 5}, P=view, Q=[0.04 / 12],
                            confidences=[0.7])
    np.testing.assert_allclose(named.weights, ref.weights, atol=1e-9)
    with pytest.raises(ValueError, match="match no asset"):
        black_litterman(frame, {"A": 1, "B": 1, "C": 1, "Z": 1}, P=view, Q=[0.0])
    # A single view may come as a Series; its labels count too.
    one_view = pd.Series([-1.0, 1.0, 0.0, 0.0], index=list("BADC"))
    for cov, mkt in ((frame, [0.5, 0.3, 0.1, 0.1]), (S, caps)):
        res = black_litterman(cov, mkt, P=one_view, Q=[0.04 / 12], confidences=[0.7])
        np.testing.assert_allclose(res.weights, ref.weights, atol=1e-9)
    with pytest.raises(ValueError, match="P has columns"):
        black_litterman(frame, [0.25] * 4, P=one_view.rename({"A": "Z"}), Q=[0.0])


# ---------------------------------------------------------------------------
# No silent substitutions
# ---------------------------------------------------------------------------


def test_unattainable_target_return_raises(monthly):
    means = 12 * monthly.mean()
    for bad in (means.max() + 0.01, means.min() - 0.01):
        with pytest.raises(ValueError, match="cannot be reached"):
            optimize_portfolio(monthly, method="target_return", target_return=bad)
    # With a 40% cap the best portfolio is 0.4/0.4/0.2 in the three best assets.
    best = float(np.sort(means.to_numpy())[::-1][:3] @ [0.4, 0.4, 0.2])
    with pytest.raises(ValueError, match="cannot be reached"):
        optimize_portfolio(monthly, method="target_return", target_return=best + 1e-4, max_weight=0.4)
    edge = optimize_portfolio(monthly, method="target_return", target_return=best, max_weight=0.4)
    assert edge.expected_return == pytest.approx(best, abs=1e-6)


def test_target_return_solution_matches_two_asset_algebra():
    mu, S = np.array([0.08, 0.02]), np.array([[0.04, 0.002], [0.002, 0.01]])
    res = optimize_portfolio(mu, S, method="target_return", target_return=0.05)
    np.testing.assert_allclose(res.weights, [0.5, 0.5], atol=1e-7)  # 0.08 w + 0.02 (1 - w) = 0.05


def test_minimum_variance_matches_the_closed_form():
    """Without binding bounds the weights are S^-1 1 / (1' S^-1 1)."""
    rng = np.random.default_rng(2)
    R = rng.normal(0, 0.004, (60, 1)) + rng.normal(0, 0.004, (60, 25))   # daily bond funds
    S = np.cov(R, rowvar=False)
    exact = np.linalg.solve(S, np.ones(25))
    exact /= exact.sum()
    assert np.abs(exact).max() < 1.0
    res = optimize_portfolio(R, method="min_variance", long_only=False, periods_per_year=252)
    np.testing.assert_allclose(res.weights, exact, atol=1e-5)


@pytest.mark.parametrize("excess, sd, rho", [
    ((0.01, -0.04), (0.1, 0.2), -0.9), ((0.01, -0.04), (0.1, 0.2), -0.8), ((0.01, -0.06), (0.1, 0.3), -0.8),
])
def test_max_sharpe_finds_the_asset_that_beats_rf(excess, sd, rho):
    """The first asset alone has ratio 0.01 / 0.1; mixing in the losing one only lowers it.

    Because the two hedge each other, a portfolio that loses money is a local optimum.
    Reference: every weight in steps of 1e-4.
    """
    mu, sd = 0.02 + np.array(excess), np.array(sd)
    S = np.outer(sd, sd) * np.array([[1.0, rho], [rho, 1.0]])
    grid = np.linspace(0.0, 1.0, 10_001)
    X = np.column_stack([grid, 1.0 - grid])
    best = float(np.max(X @ np.array(excess) / np.sqrt(np.sum(X @ S * X, axis=1))))
    assert best == pytest.approx(0.1, rel=1e-12)
    for call in (lambda: optimize_portfolio(mu, S, method="max_sharpe", rf=0.02),
                 lambda: markowitz_frontier(mu, S, n_points=3, rf=0.02)):
        res = call()
        np.testing.assert_allclose(res.weights, [1.0, 0.0], atol=1e-6)
        assert res.sharpe_ratio == pytest.approx(best, rel=1e-6)


def test_max_sharpe_when_every_asset_loses_is_the_best_single_asset():
    """With all excess returns negative the ratio is highest at a vertex of the simplex.

    Volatility over loss is a convex function over a positive linear one, hence
    quasi-convex, so its maximum lies at an extreme point: a single asset.
    """
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(2, 7))
        B = rng.normal(size=(n, n))
        S = 0.01 * B @ B.T + 1e-3 * np.eye(n)
        excess = -rng.uniform(0.002, 0.06, n)
        res = optimize_portfolio(excess, S, method="max_sharpe")
        assert res.sharpe_ratio == pytest.approx(np.max(excess / np.sqrt(np.diag(S))), rel=1e-9)


def test_expected_returns_without_a_covariance_raise():
    for call in (optimize_portfolio, markowitz_frontier):
        with pytest.raises(ValueError, match="cov is required"):
            call([0.08, 0.03, 0.05])


def test_failed_cvar_program_raises(monthly, monkeypatch):
    class Failed:
        success, x, message = False, None, "simulated failure"

    monkeypatch.setattr(alloc_mod, "linprog", lambda *a, **k: Failed())
    with pytest.raises(RuntimeError, match="simulated failure"):
        optimize_portfolio(monthly, method="min_cvar")


def test_unconverged_weights_are_reported(monthly, monkeypatch):
    solve = alloc_mod.minimize

    def stop_early(*args, **kwargs):
        kwargs["options"] = {**kwargs.get("options", {}), "maxiter": 1}
        return solve(*args, **kwargs)

    monkeypatch.setattr(alloc_mod, "minimize", stop_early)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        res = optimize_portfolio(monthly, method="max_sharpe")
    assert res.metadata["converged"] is False


def test_singular_sample_covariance_is_reported():
    # 60 assets on 30 observations: the sample covariance has rank 29.
    R = np.random.default_rng(0).normal(0.004, 0.04, (30, 60))
    with pytest.warns(RuntimeWarning, match="ledoit_wolf"):
        optimize_portfolio(R, method="max_sharpe")


@pytest.mark.parametrize("kwargs", [
    dict(method="min_variance"), dict(method="max_sharpe"), dict(method="kelly"),
    dict(method="target_return"), dict(method="risk_parity"),
    dict(method="risk_parity", max_weight=0.35), dict(method="min_cvar"),
])
def test_well_posed_problems_do_not_warn(monthly, kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = optimize_portfolio(monthly, **kwargs)
    assert res.metadata["converged"] is True
    if kwargs["method"] != "min_cvar":             # a linear program solved exactly
        assert res.metadata["relative_optimality_gap"] < 1e-4


# ---------------------------------------------------------------------------
# Risk parity: the defining condition w_i (S w)_i / w'Sw = 1/N
# ---------------------------------------------------------------------------


def _risk_shares(w, S):
    return w * (S @ w) / (w @ S @ w)


@pytest.mark.parametrize("rho", [-0.9, -0.99978, -0.99999])
def test_risk_parity_with_nearly_offsetting_assets(rho):
    """Two equally volatile assets with correlation rho and an independent third one.

    By symmetry w = (a, a, c). Equal contributions a^2 (1 + rho) = c^2 give
    c / a = sqrt(1 + rho).
    """
    sd = 0.14
    S = sd**2 * np.array([[1.0, rho, 0.0], [rho, 1.0, 0.0], [0.0, 0.0, 1.0]])
    exact = np.array([1.0, 1.0, np.sqrt(1.0 + rho)])
    exact /= exact.sum()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = optimize_portfolio([0.05, 0.05, 0.05], S, method="risk_parity")
    np.testing.assert_allclose(res.weights, exact, rtol=1e-6)
    np.testing.assert_allclose(res.risk_contributions, 1 / 3, rtol=1e-6)


def test_risk_parity_with_fewer_observations_than_assets():
    # 60 assets on 30 observations. The covariance has rank 29, but in this sample no
    # long-only portfolio is riskless, so equal risk contributions are well defined.
    R = np.random.default_rng(0).normal(0.004, 0.04, (30, 60))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = optimize_portfolio(R, method="risk_parity")
    assert res.metadata["converged"] is True
    # Zero eigenvalues are floored at 1e-12, which moves the shares by about 1e-4 of their size.
    np.testing.assert_allclose(_risk_shares(res.weights, np.cov(R, rowvar=False)), 1 / 60, rtol=1e-3)


def test_risk_parity_without_risk_is_reported():
    # The second asset offsets the first exactly, so half of each has no variance and the
    # risk contributions are those of rounding errors.
    x = np.random.default_rng(0).normal(0.0, 0.04, (60, 2))
    R = np.column_stack([x[:, 0], -x[:, 0], x[:, 1]])
    with pytest.warns(RuntimeWarning, match="almost no risk"):
        optimize_portfolio(R, method="risk_parity")


def test_unconverged_risk_parity_is_reported(monthly, monkeypatch):
    monkeypatch.setattr(alloc_mod, "_solve_risk_budgeting", lambda cov, budgets=None: np.full(4, 0.25))
    with pytest.warns(RuntimeWarning, match="risk_parity: the optimizer did not converge"):
        res = optimize_portfolio(monthly, method="risk_parity")
    assert res.metadata["converged"] is False
    shares = _risk_shares(np.full(4, 0.25), monthly.cov().to_numpy())
    assert res.metadata["relative_optimality_gap"] == pytest.approx(np.abs(4 * shares - 1).max(), rel=1e-6)


def test_bounded_risk_parity_is_judged_by_its_own_objective(monthly, monkeypatch):
    """With binding bounds the weights minimize the squared distance to equal shares."""
    S = monthly.cov().to_numpy()
    res = optimize_portfolio(monthly, method="risk_parity", max_weight=0.35)
    assert res.weights.max() == pytest.approx(0.35, abs=1e-6)
    distance = lambda w: float(np.sum((_risk_shares(w, S) - 0.25) ** 2))
    best = distance(res.weights)
    grid = np.linspace(0.0, 0.35, 36)
    for a in grid:                                 # brute force over the feasible weights
        for b in grid:
            for c in grid[(grid >= 0.65 - a - b - 1e-12) & (grid <= 1.0 - a - b + 1e-12)]:
                assert distance(np.array([a, b, c, 1.0 - a - b - c])) >= best - 1e-9

    solve = alloc_mod.minimize

    def stop_early(*args, **kwargs):
        kwargs["options"] = {**kwargs.get("options", {}), "maxiter": 1}
        out = solve(*args, **kwargs)
        out.success = True                         # a solver that claims success
        return out

    monkeypatch.setattr(alloc_mod, "minimize", stop_early)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        early = optimize_portfolio(monthly, method="risk_parity", max_weight=0.35)
    assert early.metadata["converged"] is False


def test_supplied_covariance_leaves_the_historical_cvar_alone(monthly):
    S = monthly.cov().to_numpy()
    kwargs = dict(method="equal_weight", cov_units="per_period")
    calm, stress = (optimize_portfolio(monthly, k * S, **kwargs) for k in (1, 5))
    assert stress.volatility == pytest.approx(np.sqrt(5) * calm.volatility, rel=1e-10)
    # Historical CVaR: the mean loss in the worst 6 of 120 months.
    losses = np.sort(-monthly.to_numpy() @ np.full(4, 0.25))[::-1]
    assert stress.cvar_95 == calm.cvar_95 == pytest.approx(losses[:6].mean(), rel=1e-12)


# ---------------------------------------------------------------------------
# Observations per year
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("freq, expected", [
    ("B", 252), ("D", 365), ("W-FRI", 52), ("ME", 12), ("MS", 12), ("BME", 12),
    ("QE", 4), ("QS", 4), ("YE", 1), ("2QE", 2),
])
def test_observations_per_year_from_dates(freq, expected):
    index = pd.date_range("2010-01-01", periods=60, freq=freq)
    assert observations_per_year(index) == expected
    assert observations_per_year(index.delete([7, 8, 20])) == expected  # isolated gaps
    assert observations_per_year(index.tz_localize("Europe/Madrid")) == expected
    if freq in ("D", "ME", "QE", "YE"):
        assert observations_per_year(index.to_period()) == expected
    assert observations_per_year(pd.RangeIndex(60)) is None


def test_daily_dates_set_the_annualization_of_the_optimizer(daily):
    with pytest.warns(UserWarning, match="252"):
        res = optimize_portfolio(daily, method="equal_weight")
    assert res.expected_return == pytest.approx(252 * daily.mean().mean(), rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        undated = optimize_portfolio(daily.to_numpy(), method="equal_weight")
    assert undated.expected_return == pytest.approx(12 * daily.mean().mean(), rel=1e-12)
