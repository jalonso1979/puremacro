"""Stationary pension accounts with endogenous saving, hours and claiming.

One unit of households enters each period with no initial assets. Investments
of households that die earn the same gross return as other investments. The
treasury receives the entire estate at the start of the following period.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from puremacro._quality import SolutionQuality

from .lifecycle import LifeCycleModel, LifeCycleSolution
from .olg import _integer, _number

__all__ = ["PensionBalance", "balance_pension", "pension_accounts"]


def _stationary(model):
    if not isinstance(model, LifeCycleModel):
        raise TypeError("expected a LifeCycleModel")
    if model.initial_assets != 0:
        raise ValueError("stationary pension accounts require initial_assets = 0")
    if len(set(model.gross_return)) != 1:
        raise ValueError("stationary pension accounts require a uniform gross_return")


def pension_accounts(household: LifeCycleSolution, *, strict: bool = True) -> pd.Series:
    """Annual flows and stocks per unit of entrants, including gross estates.

    Age profiles are conditional on survival. Multiply each row by the
    probability of reaching that age. In stationarity last period's lost
    saving equals this period's lost saving. Current estate receipts include
    the return on that principal. Set strict=False for trial household solves
    during price searches and validate the final solution separately.
    """
    if not isinstance(household, LifeCycleSolution):
        raise TypeError("expected a LifeCycleSolution")
    if not isinstance(strict, bool):
        raise ValueError("strict must be Boolean")
    m = household.model
    _stationary(m)
    if strict:
        household.validate(strict=True)
    p = household.profile()
    cols = ["earnings", "tax", "pension", "saving", "assets", "exit_assets", "consumption", "hours"]
    totals = (p.alive @ p[cols]).rename({"tax": "payroll"})
    totals["estates"] = m.gross_return[0] * totals.exit_assets
    totals["balance"] = totals.payroll + totals.estates - totals.pension
    if not np.isfinite(totals).all() or totals.pension <= 0:
        raise ArithmeticError("unresolved pension accounts or nonpositive pension spending")
    return totals


def _controls(model, instrument, bracket, tol, max_iter):
    _stationary(model)
    if not isinstance(instrument, str) or instrument not in ("tax", "pension"):
        raise ValueError("instrument must be 'tax' or 'pension'")
    tol = _number(tol, "tol")
    max_iter = _integer(max_iter, "max_iter")
    if not 0 < tol <= 1e-6 or not 1 <= max_iter <= 10000:
        raise ValueError("require 0 < tol <= 1e-6 and 1 <= max_iter <= 10000")
    if bracket is None:
        benefits = model.pension[model._start:]
        bracket = (0., .9) if instrument == "tax" else (.05*min(benefits), 2*max(benefits))
    if not isinstance(bracket, (tuple, list, np.ndarray)) or np.ndim(bracket) != 1 or len(bracket) != 2:
        raise ValueError("bracket must contain two finite endpoints")
    lo, hi = (_number(x, "bracket endpoint") for x in bracket)
    if instrument == "tax" and not 0 <= lo < hi < 1:
        raise ValueError("tax bracket requires 0 <= lower < upper < 1")
    if instrument == "pension" and not 0 < lo < hi:
        raise ValueError("pension bracket requires 0 < lower < upper")
    return (lo, hi), tol, max_iter


@dataclass(frozen=True)
class PensionBalance(SolutionQuality):
    """One verified stationary budget closure at fixed factor prices.

    The input model is preserved. The household's model includes the solved
    uniform instrument. Other age schedules and claim multipliers are fixed.
    """

    model: LifeCycleModel
    household: LifeCycleSolution
    instrument: str
    value: float
    bracket: tuple[float, float]
    tol: float
    max_iter: int
    _trials: tuple[tuple[float, float, float, float, float], ...]

    @property
    def accounts(self) -> pd.Series:
        """Current household policies aggregated per entrant. See pension_accounts."""
        return pension_accounts(self.household, strict=False)

    @property
    def residual(self) -> float:
        """Payroll plus estates less pensions, in goods per entrant."""
        return float(self.accounts.balance)

    @property
    def history(self) -> pd.DataFrame:
        """Distinct instrument values evaluated in order, including rejected trials."""
        return pd.DataFrame(self._trials, columns=["value", "payroll", "estates", "pension", "balance"])

    def _collect(self, audit):
        h = self.household
        try:
            (lo, hi), tol, _ = _controls(
                self.model, self.instrument, self.bracket, self.tol, self.max_iter
            )
            x = _number(self.value, "instrument value")
            expected = replace(self.model, **{self.instrument: x})
            valid = lo <= x <= hi and isinstance(h, LifeCycleSolution) and h.model == expected
        except (ArithmeticError, TypeError, ValueError):
            valid = False
        audit.flag("instrument", valid, "Uniform instrument within bracket, all other inputs unchanged")
        if not valid:
            return

        h._collect(audit)
        if any(c.status == "fail" for c in audit.checks):
            return

        # Independent reconstruction. With common survival, conditional
        # claim shares retain their original weights at every later age.
        m = h.model
        alive = np.cumprod((1., *m.survival[:-1]))
        z = len(m.initial)
        labor = np.sum(h.distribution[:, :z] * h.hours[:, :z], axis=2) @ np.array(m.productivity)
        earnings = np.asarray(m.wage) * m.efficiency * labor
        claims = np.sum(h.distribution[:, :z] * h.retired[:, :z], axis=(1, 2))
        multipliers = np.zeros(m.horizon)
        multipliers[m._start:m._start+len(m.claim_factors)] = m.claim_factors
        pension = alive @ (np.cumsum(claims * multipliers) * m.pension)
        payroll = alive @ (earnings * m.tax)
        grid = np.asarray(m.assets)
        saving = alive @ np.sum(h.distribution * h.saving, axis=(1, 2))
        assets = alive @ np.sum(h.distribution * grid, axis=(1, 2))
        gross = m.gross_return[0]
        a = self.accounts
        audit.error("estate_flow", (saving-assets-a.exit_assets)/max(saving, a.pension),
                    1e-10, "Investment splits between survivor assets and estate principal")
        audit.error("accounts", [(payroll-a.payroll)/a.pension, (pension-a.pension)/a.pension,
                                (gross*(saving-assets)-a.estates)/max(gross*saving, a.pension)],
                    1e-10, "Payroll, locked claim factors and gross estate receipts")
        audit.error("resources", (a.consumption+a.balance+(1-gross)*saving-alive@earnings)
                    / max(a.consumption, gross*saving, a.pension),
                    1e-9, "Consumption and surplus equal earnings plus net capital income")
        audit.error("fiscal", a.balance, tol, "Government surplus in goods per entrant")
        audit.error("relative_fiscal", a.balance/a.pension, tol, "Surplus relative to pension spending")
        # The search can return an earlier trial. Check every recorded row,
        # then compare the selected one with the independently solved household.
        trace = self._trials
        count = len(trace) if isinstance(trace, tuple) else 0
        valid_history = matches = False
        if (0 < count <= self.max_iter + 2
                and all(isinstance(row, tuple) and len(row) == 5 for row in trace)):
            try:
                rows = [tuple(_number(v, "trial") for v in row) for row in trace]
                valid_history = (
                    rows[0][0] == lo
                    and (count == 1 if x == lo else count >= 2 and rows[1][0] == hi)
                    and len({row[0] for row in rows}) == count
                    and all(lo <= rate <= hi and pay >= 0 and estate >= 0 and bill > 0
                            and pay + estate - bill == gap
                            for rate, pay, estate, bill, gap in rows)
                )
                trials = [row[1:] for row in rows if row[0] == x]
                matches = len(trials) == 1 and np.allclose(
                    trials[0], (a.payroll, a.estates, a.pension, a.balance),
                    rtol=0, atol=1e-12*min(1., a.pension),
                )
            except (ArithmeticError, TypeError, ValueError):
                valid_history = False
        audit.flag("history", bool(valid_history and matches),
                   "Finite, distinct trials within the bracket and consistent government accounts")
        audit.flag("selected_trial", bool(matches), "Selected instrument and receipts match the search record")
        audit.metadata.update(calibration=vars(self.model), instrument=self.instrument, value=x,
                              bracket=self.bracket, max_iter=self.max_iter, tol=tol,
                              accounts=a.to_dict(), evaluations=count)
        audit.add("scope", "info", "Stationary fixed prices. A bracket selects one candidate. "
                  "Search other intervals and refine the asset grid before comparing policies.")


def balance_pension(
    model: LifeCycleModel,
    *,
    instrument: str = "tax",
    bracket: tuple[float, float] | None = None,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> PensionBalance:
    """Reoptimize the household at each trial and balance the stationary budget.

    Use instrument='tax' to replace payroll rates with one rate in [0, 1).
    Use 'pension' to replace the base pension with a positive constant while
    keeping the claim multipliers. Default brackets are [0, .9] and [5% of
    the smallest eligible benefit, twice the largest eligible benefit].
    A supplied bracket selects a candidate. Multiple solutions and jumps
    across zero can occur. Both absolute and pension-relative residuals
    must be at most tol, including for a candidate at an endpoint.
    """
    bounds, tol, max_iter = _controls(model, instrument, bracket, tol, max_iter)
    trials: dict[float, tuple[float, float, float, float, float]] = {}

    def evaluate(x):
        if x not in trials:
            h = replace(model, **{instrument: x}).solve(strict=False)
            a = pension_accounts(h, strict=False)
            trials[x] = (x, float(a.payroll), float(a.estates), float(a.pension), float(a.balance))
        return trials[x][-1]

    def balanced(x):
        return abs(evaluate(x)) <= tol*min(1., trials[x][-2])

    lo, hi = bounds
    if balanced(lo):
        x = lo
    elif balanced(hi):
        x = hi
    else:
        f_lo, f_hi = evaluate(lo), evaluate(hi)
        if np.signbit(f_lo) == np.signbit(f_hi):
            raise ValueError(f"{instrument} bracket {bounds} has no endpoint sign change "
                             f"(balances {f_lo:.8g}, {f_hi:.8g}). Try narrower intervals.")
        x, info = brentq(evaluate, lo, hi, xtol=np.finfo(float).tiny, maxiter=max_iter,
                         full_output=True, disp=False)
        if not info.converged:
            raise ValueError(f"{instrument} search reached max_iter={max_iter} without convergence")
        if not balanced(x):
            raise ValueError(f"unbalanced candidate at {instrument}={x:.14g}, "
                             f"residual={evaluate(x):.8g} on spending={trials[x][-2]:.8g}. "
                             "Discrete choices can jump across zero. Refine the grid or change bracket.")

    household = replace(model, **{instrument: x}).solve(strict=False)
    result = PensionBalance(model, household, instrument, x, bounds, tol, max_iter, tuple(trials.values()))
    result.validate(strict=True)
    return result
