"""Independent dense portfolio program and piecewise self-financing trades."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from puremacro import asset_pricing as ap


@pytest.mark.reference
def test_separate_purchases_and_sales_lp():
    rng = np.random.default_rng(17)
    errors = []
    for k in range(160):
        n = rng.integers(2, 9)
        t = rng.integers(4, 14)
        r = rng.normal(0.008, 0.03, (t, n))
        rf = rng.uniform(-0.003, 0.014)
        c = rng.uniform(0.0, 0.004)
        buyer, seller = rng.uniform(0.0, 0.025, (2, n))
        if k % 3 == 0:
            buyer = np.zeros(n)
        if k % 5 == 0:
            seller = np.zeros(n)
        u = rng.dirichlet(np.ones(n + 1))[:-1]
        if k % 2 == 0:
            u /= u.sum()
        alpha = rng.uniform(0.06, 0.7)
        probabilities = rng.dirichlet(np.ones(t))
        premium = rng.uniform(0.0, 0.005)
        v0 = 1 - u.sum()
        cap = rng.uniform(u, 1)
        mincash = rng.uniform(0, max(0, v0))
        maxcash = rng.uniform(max(0, v0), 1)
        turn = rng.uniform(0.03, 2.0)
        floor = (probabilities @ r) @ u + rf * v0 - rng.uniform(0.0, 0.005)
        panel = pd.DataFrame(
            r, index=pd.date_range("2010", periods=t), columns=[f"x{i}" for i in range(n)]
        )
        out = ap.rebalance_expected_shortfall(
            panel,
            previous_weights=u,
            cost_bps=c * 1e4,
            buy_bps=buyer * 1e4,
            sell_bps=seller * 1e4,
            cash_return=rf,
            target_return=floor,
            max_turnover=turn,
            alpha=alpha,
            max_weight=cap,
            min_cash=mincash,
            max_cash=maxcash,
            wasserstein_radius=premium * alpha,
            probabilities=pd.Series(probabilities, index=panel.index),
        )
        # independent LP on nonnegative positions, buys, sales, cash, peak, threshold, excesses
        dim = 3 * n + 3 + t
        basis = np.eye(dim)
        x = basis[:n]
        b = basis[n : 2 * n]
        s = basis[2 * n : 3 * n]
        cash, peak, z = basis[3 * n : 3 * n + 3]
        slack = basis[3 * n + 3 :]
        fee = (c + buyer) @ b + (c + seller) @ s
        budget = x.sum(axis=0) + cash
        eq = np.vstack([x - b + s, budget + fee])
        rhs = np.r_[u, 1.0]
        losses = fee - r @ x - rf * cash
        obj = z + premium * peak + (probabilities / alpha) @ slack
        aub = np.vstack(
            [
                x - cap[:, None] * budget,
                x - peak,
                mincash * budget - cash,
                cash - maxcash * budget,
                (b + s).sum(axis=0),
                probabilities @ losses,
                losses - z - slack,
            ]
        )
        bub = np.r_[np.zeros(2 * n + 2), turn, -floor, np.zeros(t)]
        res = linprog(
            obj,
            A_ub=aub,
            b_ub=bub,
            A_eq=eq,
            b_eq=rhs,
            bounds=[(None, None) if i == 3 * n + 2 else (0.0, None) for i in range(dim)],
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        assert res.success, (res.status, res.message)
        trades = out.trades
        fee_chk = np.sum(
            (c + buyer) * np.maximum(trades, 0) + (c + seller) * np.maximum(-trades, 0)
        )
        errors.append(
            [
                abs(out.robust_expected_shortfall - res.fun),
                abs(out.fee - fee_chk),
                out.constraint_violation,
                out.optimality_gap,
            ]
        )
    assert np.max(errors) < 1e-9


@pytest.mark.reference
def test_breakpoint_fills_and_exact_withdrawals():
    rng = np.random.default_rng(9710)
    errs = []
    for case in range(64):
        n = rng.integers(1, 11)
        t = 50
        cols = list("ABCDEFGHIJ")[:n]
        ix = pd.date_range("2022-03-01", periods=t, tz="US/Eastern")
        lag = rng.integers(1, 5)
        buy, sell = rng.uniform(0.00001, 0.011, (2, t, n))
        c = 0.0001
        rf = rng.uniform(-0.001, 0.02, t)
        r = rng.normal(0.008, 0.03, (t, n))
        prior = rng.dirichlet(np.ones(n + 1))[:-1]
        flows = rng.uniform(-0.01, 0.008, t)
        target = rng.dirichlet(np.ones(n + 1), size=t)[:, :-1]
        target[::2] /= target[::2].sum(axis=1)[:, None]
        target[::4] = np.nan

        def panel(a):
            return pd.DataFrame(a, index=ix, columns=cols)

        run = ap.backtest_portfolio(
            panel(r),
            panel(target),
            execution_lag=lag,
            execution_costs=ap.ExecutionCosts(panel(1e4 * buy), panel(1e4 * sell)),
            initial_weights=pd.Series(prior, index=cols),
            cash_returns=pd.Series(rf, index=ix),
            cost_bps=c * 1e4,
            cash_flows=pd.Series(flows, index=ix),
        )
        cash = 1.0 - prior.sum()
        risk = prior
        for i in range(t):
            initial = cash + risk.sum()
            traded = np.zeros(n)
            fee = side = turn = 0
            if i >= lag and np.isfinite(target[i - lag, 0]):
                w = target[i - lag]
                # Piecewise-linear equation. Enumerate break points and solve within each interval.
                pts = np.unique(np.clip(np.r_[0.0, initial, risk / w], 0.0, initial))
                for a, b in zip(pts[:-1], pts[1:]):
                    rates = np.where(w * (a + b) / 2 > risk, c + buy[i - 1], -c - sell[i - 1])
                    q = (initial + rates @ risk) / (1 + rates @ w)
                    if a - 1e-14 <= q <= b + 1e-14:
                        break
                else:
                    raise AssertionError("trade has no self-financing segment")
                traded = q * w - risk
                turn = np.abs(traded).sum()
                fee = initial - q
                side = fee - turn * c
                risk = q * w
                cash = q - risk.sum()
            risk *= 1.0 + r[i]
            cash = cash * (1 + rf[i]) + flows[i]
            if cash < -1e-14:
                fraction = -cash / (risk @ (1 - c - sell[i]))
                sale = risk * fraction
                cash = 0.0
                risk -= sale
                turn += sale.sum()
                traded -= sale
                fee += sale @ (c + sell[i])
                side += sale @ sell[i]
            row = run.ledger.iloc[i]
            errs.append(
                [
                    abs(row.wealth - cash - risk.sum()),
                    abs(row.execution_cost - side / initial),
                    abs(row.cost - fee / initial),
                    abs(row.turnover - turn / initial),
                    abs(run.trades.iloc[i].values - traded / initial).max(),
                ]
            )
        assert ap.replay_backtest(run.to_json()).ledger.equals(run.ledger)
    assert np.max(errs) < 1e-9
