"""Overlapping generations with a wage-indexed PAYG pension and retirement choice.

Households choose a permanent retirement date and continuous saving under a
borrowing constraint. Conditional on survival, future prices and taxes are
known. Actuarially fair annuities pool mortality risk. A reform is announced
before decisions at date zero, after inherited asset and retirement states
have been fixed.
"""
from __future__ import annotations

from puremacro._quality import SolutionQuality, solve_spec

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from puremacro.vfi.olg import stationary_age_weights

from ._expr import ModelSpecError
from .modfile import _IDENT, _Numbers, _assignment, _read_source, _statements

__all__ = ["OLGModel", "OLGSteadyState", "OLGTransition", "load_olg", "solve_olg"]


@dataclass(frozen=True)
class OLGSteadyState(SolutionQuality):
    """Stationary cross-section. Arrays follow ages 0, ..., J-1."""
    retirement_age: int
    capital: float
    labor: float
    wage: float
    gross_return: float
    tax: float
    pension_rate: float
    age_weights: np.ndarray
    assets: np.ndarray
    consumption: np.ndarray
    utility: float


@dataclass(frozen=True)
class OLGTransition(SolutionQuality):
    """Equilibrium accounts and remaining-life welfare for each cohort."""
    initial: OLGSteadyState
    terminal: OLGSteadyState
    path: pd.DataFrame
    cohorts: pd.DataFrame
    decisions: pd.DataFrame
    iterations: int
    residual: float
    tail_error: float

    def summary(self) -> str:
        """Compact reform and accuracy report."""
        return (
            f"Retirement age {self.initial.retirement_age} -> {self.terminal.retirement_age}\n"
            f"Payroll tax {self.initial.tax:.3%} -> {self.terminal.tax:.3%}\n"
            f"Birth 0 welfare change {self.cohorts.loc[0, 'cev_percent']:+.4f}%\n"
            f"{len(self.path)} dates, {self.iterations} evaluations, "
            f"residual {self.residual:.3g}, tail error {self.tail_error:.3g}"
        )


def _number(x, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (float, int, np.floating, np.integer)):
        raise ModelSpecError(f"{name} must be a finite number")
    if not np.isfinite(float(x)):
        raise ModelSpecError(f"{name} must be finite")
    return float(x)


def _integer(x, name: str) -> int:
    result = _number(x, name)
    if not result.is_integer():
        raise ModelSpecError(f"{name} must be an integer")
    return int(result)


@dataclass(frozen=True)
class OLGModel:
    """An economy with one type per cohort and ages starting at zero.

    Pension rates multiply the prevailing wage per efficiency unit. Household
    utility is log consumption plus a leisure bonus in each retired period.
    Supply either production parameters or fixed prices. Use load_olg for
    the declarative interface.
    """
    beta: float
    efficiency: tuple[float, ...]
    survival: tuple[float, ...]
    leisure: float
    eligibility: int
    pension: float
    prices: str
    new_pension: float
    start: int = 0
    protect: bool = False
    productivity: float | None = None
    alpha: float | None = None
    delta: float | None = None
    wage: float | None = None
    gross_return: float | None = None
    periods: int = 60
    tol: float = 1.e-9
    damping: float = .4
    max_iter: int = 500

    def __post_init__(self):
        for key in ("eligibility", "start", "periods", "max_iter"):
            object.__setattr__(self, key, _integer(getattr(self, key), key))
        for key in ("beta", "leisure", "pension", "new_pension", "tol", "damping"):
            object.__setattr__(self, key, _number(getattr(self, key), key))
        if not isinstance(self.protect, (bool, np.bool_)):
            raise ModelSpecError("protect must be true or false")
        for key in ("efficiency", "survival"):
            x = getattr(self, key)
            if np.ndim(x) != 1:
                raise ModelSpecError(f"{key} must be a vector")
            object.__setattr__(self, key, tuple(_number(v, key) for v in x))
        J = self.horizon
        if J < 2 or len(self.efficiency) != J:
            raise ModelSpecError("efficiency and survival must have the same length of at least two")
        if self.survival[-1] != 0 or not all(0. < s <= 1. for s in self.survival[:-1]):
            raise ModelSpecError("survival must be in (0,1] before the last age and end at zero")
        if min(self.efficiency) < 0 or self.efficiency[0] <= 0:
            raise ModelSpecError("efficiency must be nonnegative and positive at entry")
        if not 0. < self.beta <= 1. or not 1 <= self.eligibility < J:
            raise ModelSpecError("require 0 < beta <= 1 and 1 <= eligibility < horizon")
        if min(self.pension, self.new_pension) <= 0.:
            raise ModelSpecError("both pension rates must be positive")
        if not isinstance(self.prices, str):
            raise ModelSpecError("prices must be fixed or production")
        if self.prices == "fixed":
            used, unused = ("wage", "gross_return"), ("productivity", "alpha", "delta")
        elif self.prices == "production":
            used, unused = ("productivity", "alpha", "delta"), ("wage", "gross_return")
        else:
            raise ModelSpecError("prices must be fixed or production")
        if any(getattr(self, k) is not None for k in unused):
            raise ModelSpecError(f"prices={self.prices} cannot use {unused}")
        for key in used:
            object.__setattr__(self, key, _number(getattr(self, key), key))
        if self.prices == "fixed":
            if self.wage <= 0 or self.gross_return <= 0:
                raise ModelSpecError("wage and gross_return must be positive")
        elif self.productivity <= 0 or not (0 < self.alpha < 1) or not (0 <= self.delta <= 1):
            raise ModelSpecError("require productivity > 0, 0 < alpha < 1 and 0 <= delta <= 1")
        if not 0 <= self.start < self.periods:
            raise ModelSpecError("reform start must fall in the transition window")
        if self.max_iter < 1 or not 0 < self.tol < 1 or not 0 < self.damping <= 1:
            raise ModelSpecError("require max_iter >= 1, 0 < tol < 1 and 0 < damping <= 1")
        cells = (self.periods+J-1)*J*(J-self.eligibility)
        if cells > 1_000_000 or cells*J > 100_000_000:
            raise ModelSpecError("age and transition arrays too large for retirement enumeration")
        if np.prod(self.survival[:-1])*self.beta**(J-1) == 0.:
            raise ModelSpecError("discounted survival underflows at the oldest age")

    @property
    def horizon(self) -> int:
        return len(self.survival)

    @property
    def age_weights(self) -> np.ndarray:
        return stationary_age_weights(self.horizon, survival=self.survival)

    @property
    def _capital_scale(self) -> float:
        """Multiplying productivity by A scales K/L by A**(1/(1-alpha))."""
        if self.prices == "fixed":
            return 1.
        assert self.productivity is not None and self.alpha is not None
        try:
            scale = self.productivity**(1./(1.-self.alpha))
        except OverflowError as exc:
            raise ModelSpecError("productivity implies an unrepresentable capital scale") from exc
        if scale <= 0 or not np.isfinite(scale):
            raise ModelSpecError("productivity implies an unrepresentable capital scale")
        return scale

    def steady_states(self, *, reformed: bool = False) -> tuple[OLGSteadyState, ...]:
        """Search one market-clearing capital ratio per possible common retirement age."""
        rate = self.new_pension if reformed else self.pension
        results = []
        for h in range(self.eligibility, self.horizon):
            state = _steady(self, rate, h)
            if state is not None:
                results.append(state)
        return tuple(results)

    def steady_state(self, *, reformed: bool = False, retirement_age: int | None = None) -> OLGSteadyState:
        """Require one pure stationary candidate or select a supported retirement age."""
        candidates = self.steady_states(reformed=reformed)
        if retirement_age is not None:
            h = _integer(retirement_age, "retirement_age")
            candidates = tuple(s for s in candidates if s.retirement_age == h)
        if not candidates:
            raise RuntimeError("no admissible pure stationary equilibrium found for the specified pension and prices")
        if len(candidates) > 1:
            raise RuntimeError("multiple stationary retirement ages found, select a candidate explicitly")
        return candidates[0]

    def solve(self, *, initial_age: int | None = None, terminal_age: int | None = None) -> OLGTransition:
        """Compute a perfect-foresight transition between stationary economies."""
        initial = self.steady_state(retirement_age=initial_age)
        terminal = self.steady_state(reformed=True, retirement_age=terminal_age)
        return _transition(self, initial, terminal)


def _prices(m, ratio):
    if m.prices == "fixed":
        return np.full_like(ratio, m.wage, dtype=float), np.full_like(ratio, m.gross_return, dtype=float)
    if np.any(ratio <= 0.):
        raise RuntimeError("production requires positive capital per unit of effective labor")
    return ((1.-m.alpha)*m.productivity*ratio**m.alpha,
            1.-m.delta+m.alpha*m.productivity*ratio**(m.alpha-1.))


def _saving(beta, survival, income, returns, inherited, start_age):
    """Exact liquid-wealth solution for each deterministic retirement plan.

    Shape (cohort, candidate retirement date, age). At any starting age with
    no inherited balances, the tightest prefix present-value budget pins
    down first consumption. Carry Euler growth forward until another prefix
    binds. Recover assets backward to avoid compounding cancellation errors
    when gross returns are high. A balance at the first active age is
    included in resources only once.
    """
    B, _, J = income.shape
    cash = income.copy()
    cash[np.arange(B), :, start_age] += (returns[np.arange(B), start_age]*inherited)[:, None]
    c = np.zeros_like(cash)
    for j in range(J):
        pv = np.cumprod(survival[j:-1] / returns[:, j+1:], axis=1)
        pv = np.column_stack((np.ones(B), pv))
        weight = np.r_[1., np.cumprod(beta*survival[j:-1])].cumsum()
        budgets = np.cumsum(cash[:, :, j:]*pv[:, None, :], axis=2)
        now = np.min(budgets/weight, axis=2)
        if j:
            now = np.maximum(now, beta*returns[:, j, None]*c[:, :, j-1])
        c[:, :, j] = np.where((start_age <= j)[:, None], now, 0.)
    a = np.zeros_like(c)
    for j in range(J-1, 0, -1):
        premium = survival[j]*a[:, :, j+1] if j+1 < J else 0.
        value = (c[:, :, j]+premium-income[:, :, j])/returns[:, j, None]
        a[:, :, j] = np.where((start_age < j)[:, None], np.maximum(0., value), 0.)
    a[np.arange(B), :, start_age] = inherited[:, None]
    return c, a


def _plans(m, wage, returns, tax, pension, start_age, inherited, ages, allowed=None):
    """Value all remaining career lengths, given the prices and taxes paid at each age."""
    work = np.arange(m.horizon)[None, :] < ages[:, None]
    active = np.arange(m.horizon)[None, :] >= start_age[:, None]
    income = np.where(work[None, :, :],
                      (wage*(1-tax))[:, None, :]*np.asarray(m.efficiency),
                      (wage*pension)[:, None, :])
    c, a = _saving(m.beta, np.asarray(m.survival), income, returns, inherited, start_age)
    if not np.isfinite(c).all() or not np.isfinite(a).all():
        raise RuntimeError("nonfinite household solution")
    # Certify the conditional optima, including any alternatives later
    # rejected by the retirement decision. The annuity survival probability
    # cancels out of the Euler equation. A zero balance allows a positive gap.
    ap = np.zeros_like(a)
    ap[:, :, :-1] = a[:, :, 1:]
    spend = c+ap*np.asarray(m.survival)
    resources = returns[:, None, :]*a+income
    slack = c[:, :, 1:]-m.beta*returns[:, None, 1:]*c[:, :, :-1]
    budget_error = np.abs(spend-resources)/np.maximum(1., resources)
    if (np.any((budget_error > 1e-9) & active[:, None, :])
            or np.any((slack < -1e-9*np.maximum(1., c[:, :, 1:])) & active[:, None, :-1])
            or np.any((np.abs(slack) > 1e-9*np.maximum(1., c[:, :, 1:]))
                      & (a[:, :, 1:] > 1e-9) & active[:, None, :-1])):
        raise RuntimeError("household budget or Euler conditions failed. Check numerical precision")
    feasible = ~np.any((c <= 0.) & active[:, None, :], axis=2)
    if allowed is not None:
        feasible &= allowed
    return c, a, _choice(m, c, a, income, returns, work, feasible)


def _choice(m, c, a, income, returns, work, feasible):
    """Compare remaining utility before summing, favoring earlier exact ties.

    At low survival, the extra earnings from one more year of work can
    change initial consumption by less than machine precision. Recover the
    linear part of the utility difference from the budgets instead. Write
    M=max(c1,c0), x=(c1-c0)/M. Then

      log(c1/c0) = [log(c1/c0) - x] + x.

    In the discounted sum, x = (dy + R da - s da')/M contributes
    dy/M - s da' (1/M - beta R'/M') after shifting the inherited assets
    one date. The initial da is zero. The bracketed log remainder is
    second order in x. This identity holds with binding constraints too.
    """
    if not feasible.any(axis=1).all():
        raise RuntimeError("cohort has no feasible retirement plan")
    best = feasible.argmax(axis=1)
    weights = m.age_weights*m.beta**np.arange(m.horizon)
    eps = 32*np.finfo(float).eps
    for k in range(1, feasible.shape[1]):
        rows = np.flatnonzero(feasible[:, k] & (best < k))
        if not len(rows):
            continue
        b = best[rows]
        # Both plans have identical, inactive histories before entry.
        c0, c1 = c[rows, b], c[rows, k]
        scale = np.maximum(c0, c1)
        scale[scale == 0.] = 1.
        x = (c1-c0)/scale
        # log1p preserves small ratios. Subtract logs directly when the
        # smaller consumption may have vanished in the relative change.
        rem = np.zeros_like(x)
        small = (abs(x) > eps) & (abs(x) < .5)
        rem[small] = -np.sign(x[small])*np.log1p(-abs(x[small]))-x[small]
        large = abs(x) >= .5
        rem[large] = np.log(c1[large])-np.log(c0[large])-x[large]
        diff = rem+(income[rows, k]-income[rows, b])/scale
        gap = 1.-m.beta*returns[rows, 1:]*scale[:, :-1]/scale[:, 1:]
        gap[abs(gap) <= eps] = 0.
        da = a[rows, k, 1:]-a[rows, b, 1:]
        diff[:, :-1] -= np.asarray(m.survival[:-1])*da*gap/scale[:, :-1]
        diff -= m.leisure*(work[k] & ~work[b])
        gain = diff @ weights
        if not np.isfinite(gain).all():
            raise RuntimeError("nonfinite household utility comparison")
        best[rows[gain > 0.]] = k
    return best


def _steady(m, rate, h):
    mass = m.age_weights
    labor = mass[:h] @ np.asarray(m.efficiency[:h])
    tax = rate*mass[h:].sum()/labor
    if not 0 <= tax < 1:
        return None
    shape = (1, m.horizon)

    def evaluate(ratio, ages):
        wage, gross = _prices(m, np.full(shape, ratio))
        return _plans(m, wage, gross, tax, rate, np.array([0]), np.array([0.]), ages)

    scale = m._capital_scale

    def market(normalized):
        _, assets, _ = evaluate(scale*normalized, np.array([h]))
        return (assets[0, 0] @ mass)/labor/scale-normalized

    ratio = 1.
    if m.prices == "production":
        lower, upper = .1, 1.
        for _ in range(16):
            if market(lower) >= 0:
                break
            lower /= 2.
        else:
            return None
        for _ in range(16):
            if market(upper) <= 0:
                break
            upper *= 2.
        else:
            return None
        ratio = scale*brentq(market, lower, upper, xtol=1e-14)
    ages = np.arange(m.eligibility, m.horizon)
    c, a, best = evaluate(ratio, ages)
    index = h-m.eligibility
    if best[0] != index:
        return None
    wage, gross = _prices(m, np.array([ratio]))
    capital = float(a[0, index] @ mass)
    if m.prices == "production" and abs(capital/labor-ratio)/scale > m.tol:
        raise RuntimeError("stationary capital market did not clear")
    weights = mass*m.beta**np.arange(m.horizon)
    flow = np.log(c[0, index])+m.leisure*(np.arange(m.horizon) >= h)
    return OLGSteadyState(h, capital, float(labor), float(wage[0]), float(gross[0]),
                          float(tax), rate, mass, a[0, index], c[0, index],
                          float(flow @ (weights/weights[0])))


def _transition(m, old, new):
    """Update the anticipated tax and capital-labor ratio using actual household paths."""
    J, T = m.horizon, m.periods
    # Rows are cohorts and columns are ages. Date zero inherits either a worker
    # or someone who retired strictly before this date. A worker at the old
    # retirement threshold can still reconsider.
    birth = np.arange(1-J, T)
    idx = np.arange(len(birth))
    first = np.maximum(0, -birth)
    past = first > old.retirement_age
    age = np.arange(J)
    dates = birth[:, None]+age
    active = dates >= 0
    future = np.maximum(dates, 0)
    protected = past & m.protect
    rates = np.where((dates < m.start) | protected[:, None], m.pension, m.new_pension)
    candidates = np.arange(m.eligibility, J)
    feasible = np.where(past[:, None], candidates == old.retirement_age,
                        candidates >= first[:, None])
    # Solve for the first T dates. Each cohort sees its entire remaining
    # lifetime. The next J-1 dates use terminal prices, tested below.
    before = idx < m.start
    ratio = np.where(before, old.capital/old.labor, new.capital/new.labor)
    tax = np.where(before, old.tax, new.tax)
    cross = idx[:, None]-age+J-1
    continuation = cross >= len(birth)
    rows = np.minimum(cross, len(birth)-1)
    mass = old.age_weights
    scale = m._capital_scale

    def calendar(x, tail):
        return np.where(continuation, tail, x[rows, age])

    for iteration in range(1, m.max_iter+1):
        wage, gross = _prices(m, ratio)
        c, a, best = _plans(m, wage[future], gross[future], tax[future], rates,
                             first, old.assets[first], candidates, feasible)
        c, a = c[idx, best], a[idx, best]
        retire = candidates[best]
        retired = age >= retire[:, None]
        assets = calendar(a, new.assets)
        receiving = calendar(retired, age >= new.retirement_age)
        capital = assets @ mass
        labor = ((~receiving)*np.asarray(m.efficiency)) @ mass
        spending = (calendar(rates, m.new_pension)*receiving) @ mass
        target_tax = spending/labor
        if not np.isfinite(target_tax).all() or np.any(target_tax >= 1.):
            raise RuntimeError("implied payroll tax reaches 100% or is nonfinite during iteration")
        change = target_tax-tax
        move = capital/labor-ratio if m.prices == "production" else np.zeros_like(tax)
        errors = np.maximum(np.abs(change), np.abs(move)/scale)
        residual = float(errors[:T].max())
        if not np.isfinite(errors).all():
            raise RuntimeError("nonfinite equilibrium residual")
        if residual <= m.tol:
            break
        tax[:T] += m.damping*change[:T]
        ratio[:T] += m.damping*move[:T]
    else:
        raise RuntimeError(f"OLG transition did not converge in {m.max_iter} evaluations "
                           f"(residual {residual:.3g}). Check retirement switches and damping.")
    tail = float(errors[T:].max())
    if tail > m.tol:
        raise RuntimeError(f"terminal prices do not clear the tail (error {tail:.3g}). Increase periods.")

    # Recover remaining-life consumption equivalents. All dates before the
    # announcement drop out of welfare for cohorts already alive.
    weights = active*(mass*m.beta**age)
    u0 = np.log(old.consumption)+m.leisure*(age >= old.retirement_age)
    u1 = np.log(np.where(active, c, 1.))+m.leisure*retired
    conditional = weights / weights[idx, first, None]
    gain = np.sum(weights*(u1-u0), axis=1)/weights.sum(axis=1)
    cohorts = pd.DataFrame(dict(
        age_at_start=first, already_retired=past, protected=protected,
        initial_assets=old.assets[first], retirement_age=retire,
        baseline_value=conditional @ u0, value=np.sum(conditional*u1, axis=1),
        cev_percent=100*np.expm1(gain),
    ), index=pd.Index(birth, name="birth"))

    next_assets = np.column_stack((a[:, 1:], np.zeros(len(birth))))
    savings = next_assets*np.asarray(m.survival)
    benefit = retired*wage[future]*rates
    income = benefit+(~retired)*wage[future]*(1-tax[future])*np.asarray(m.efficiency)
    slack = gross[future]*a+income-c-savings
    available = np.maximum(1., gross[future]*a+income)
    if np.max(np.abs(slack[active])/available[active]) > 1e-9 or not np.isfinite(cohorts.cev_percent).all():
        raise RuntimeError("the cohort budget or welfare check failed")
    b, j = np.nonzero(active)
    decisions = pd.DataFrame(dict(
        birth=birth[b], age=j, date=dates[b, j], age_weight=mass[j], retired=retired[b, j],
        wage=wage[dates[b, j]], gross_return=gross[dates[b, j]], tax=tax[dates[b, j]],
        assets=a[b, j], next_assets=next_assets[b, j], saving=savings[b, j],
        income=income[b, j], pension=benefit[b, j], consumption=c[b, j],
    ))
    # Date-by-date flow accounts. Only production economies have a domestic
    # resource constraint. Fixed-price saving and borrowing can flow abroad.
    consumption = calendar(c, new.consumption) @ mass
    next_capital = (savings[rows[:T], age] @ mass)
    if not np.allclose(next_capital, capital[1:T+1], atol=1.e-12, rtol=1.e-12):
        raise RuntimeError("annuity premia and inherited balances disagree")
    accounts = dict(capital=capital[:T], next_capital=next_capital, labor=labor[:T],
                    retired_share=receiving[:T] @ mass, wage=wage[:T], gross_return=gross[:T],
                    tax=tax[:T], pensions=(spending*wage)[:T], consumption=consumption[:T],
                    budget_residual=(wage*(tax*labor-spending))[:T])
    if m.prices == "production":
        y = m.productivity*capital[:T]**m.alpha*labor[:T]**(1-m.alpha)
        accounts["output"] = y
        accounts["resource_residual"] = y+(1-m.delta)*capital[:T]-consumption[:T]-next_capital
    path = pd.DataFrame(accounts, index=pd.RangeIndex(T, name="date"))
    if not np.isfinite(path.to_numpy()).all() or not np.isfinite(cohorts[["baseline_value", "value"]]).all().all():
        raise RuntimeError("nonfinite OLG accounts")
    return OLGTransition(old, new, path, cohorts, decisions, iteration, residual, tail)


_FIELDS = {
    "olg": {"beta", "survival", "efficiency", "leisure", "eligibility", "pension", "prices",
            "wage", "gross_return", "productivity", "alpha", "delta"},
    "reform": {"start", "pension", "protect"},
    "solve": {"periods", "tol", "max_iter", "damping"},
}


def load_olg(source: str | Path, *, params: Mapping[str, Any] | None = None) -> OLGModel:
    """Read and validate a pension .mod file or text without solving it.

    A parameters declaration and calibrations may precede olg and reform
    blocks, followed by an optional solve(...) command. Overrides are applied
    to declared parameters before evaluating dependent expressions.
    """
    text, label, _ = _read_source(source)
    items = _statements(text, label)
    overrides = dict(params or {})
    declared: set[str] = set()
    values: dict[str, Any] = {}
    numbers = _Numbers(values)
    blocks: dict[str, dict[str, Any]] = {}
    block = None
    try:
        for row in items:
            s = row.text
            if "solve" in blocks:
                raise ModelSpecError("solve must be the last command")
            if s == "end":
                if not block:
                    raise ModelSpecError("unexpected end")
                block = None
            elif s in ("olg", "reform"):
                if block or s in blocks or (s == "reform" and "olg" not in blocks):
                    raise ModelSpecError("declare one olg block followed by one reform block")
                blocks[s] = {}
                block = s
            elif block:
                key, expr = _assignment(s)
                if key not in _FIELDS[block] or key in blocks[block]:
                    raise ModelSpecError(f"unknown or repeated {block} field {key}")
                blocks[block][key] = (expr if key == "prices" else numbers.evaluate(expr))
            elif re.match(r"solve\s*\(", s):
                if "reform" not in blocks:
                    raise ModelSpecError("solve must follow reform")
                _, args, opts = numbers.call(s, "solve")
                if args or set(opts)-_FIELDS["solve"]:
                    raise ModelSpecError("solve accepts only periods, tol, max_iter and damping")
                blocks["solve"] = opts
            elif blocks:
                raise ModelSpecError("only reform and solve may follow olg")
            elif re.match(r"parameters\s+", s):
                for name in s.split()[1:]:
                    if not _IDENT.fullmatch(name) or name in declared or name in ("true", "false"):
                        raise ModelSpecError(f"duplicate or invalid parameter name {name}")
                    declared.add(name)
            else:
                name, expr = _assignment(s)
                if name not in declared or name in values:
                    raise ModelSpecError(f"undeclared or duplicate calibration {name}")
                original = numbers.evaluate(expr)
                value = overrides.get(name, original)
                values[name] = value if isinstance(value, (bool, np.bool_)) else _Numbers.checked(value)
        if block or not {"olg", "reform"} <= blocks.keys():
            raise ModelSpecError("both olg and reform blocks must be present and closed")
        if set(overrides)-declared or declared-values.keys():
            raise ModelSpecError("unknown override or uncalibrated parameter")
        reform = blocks["reform"]
        if "pension" not in reform:
            raise ModelSpecError("a pension rate is required in the reform block")
        reform["new_pension"] = reform.pop("pension")
        return OLGModel(**blocks["olg"], **reform, **blocks.get("solve", {}))
    except (ValueError, TypeError, ArithmeticError) as exc:
        line = row.line if items else 1
        raise ModelSpecError(f"{label}:{line}: {exc}") from exc


def solve_olg(source: str | Path, *, params: Mapping[str, Any] | None = None,
              initial_age: int | None = None, terminal_age: int | None = None) -> OLGTransition:
    """Read a pension model, solve both stationary equilibria and compute the reform path."""
    return solve_spec(load_olg(source, params=params), initial_age=initial_age, terminal_age=terminal_age)
