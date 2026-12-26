"""Sequence-space equilibrium around a declared bond and consol economy.

The NK block follows the pricing, common-hours and nominal-debt timing of
hank_two_asset_equilibrium. Unlike calibration at chosen rates, the initial
prices clear declared supplies. A temporary issuance changes the fiscal
budget on both the issue and repayment dates. No sampled histories enter.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from puremacro._quality import SolutionQuality
from puremacro.models.hank_sequence_space import (
    _TA_C_FLOOR, _two_asset_backward, _two_asset_cost, _two_asset_expectation,
    _two_asset_forward, _two_asset_household_jacobians,
)
from .two_asset_economy import TwoAssetEquilibrium

_INPUTS = ("monetary", "debt")
_UNKNOWNS = ("pi", "wage", "Y", "q")
_HH = ("C", "A", "B", "CHI", "M")
_GAPS = ("pricing_gap", "labor_gap", "liquid_gap", "illiquid_gap")
_TOL = 1.e-9


def _paths(paths, periods, base):
    if not isinstance(paths, Mapping) or not paths or set(paths) - set(_INPUTS):
        raise ValueError("supply monetary or debt deviations by date")
    series = []
    for key in _INPUTS:
        x = paths.get(key, np.zeros(periods))
        if isinstance(x, pd.Series) and (x.index.dtype.kind not in "iu"
                                        or not x.index.equals(pd.RangeIndex(periods))):
            raise ValueError("label paths by consecutive dates starting at 0")
        a = np.asarray(x)
        if (a.shape != (periods,) or a.dtype.kind not in "ifu"
                or not np.isfinite(a).all()
                or any(isinstance(v, (bool, np.bool_)) for v in x)):
            raise ValueError(f"{key} must have {periods} finite real entries")
        series.append(a.astype(float, copy=True))
    bonds = base.economy.bonds + series[1]
    if np.any(bonds <= 0) or np.any(bonds >= base.household.raw.hh_block.b_grid[-1]):
        raise ValueError("each outstanding debt level must be positive and inside the liquid grid")
    return np.concatenate(series)


def _calibration(ss):
    p = ss.economy.policy
    if p is None:
        raise ValueError("missing hank_policy")
    hh = ss.household.raw.hh_block
    wage = 1 / p["markup"]
    # The common-hours union prices a marginal unit of output. Productivity
    # is normalized only here, leaving the declared household budget intact.
    M = np.sum(hh.D_ss*hh.s_grid*hh.c_ss**(-hh.gamma)) / ss.economy.mean_efficiency
    return p, hh, wage, M


@dataclass(frozen=True)
class TwoAssetJacobian:
    """Equilibrium derivatives in levels. Rows are response dates, columns are implementation dates."""

    steady: TwoAssetEquilibrium = field(repr=False)
    periods: int
    condition_number: float
    _matrices: Mapping[str, np.ndarray] = field(repr=False)
    _feedback: np.ndarray = field(repr=False)

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(self._matrices)

    def matrix(self, output: str, instrument: str) -> np.ndarray:
        """Return a detached T by T matrix for `monetary` or `debt` deviations."""
        if output not in self._matrices or instrument not in _INPUTS:
            raise ValueError("unknown output or policy instrument")
        start = self.periods * _INPUTS.index(instrument)
        return self._matrices[output][:, start:start+self.periods].copy()

    def apply(self, *, paths: Mapping[str, Any]) -> pd.DataFrame:
        """First-order changes from stationary levels, for announcements made at date zero."""
        x = _paths(paths, self.periods, self.steady)
        with np.errstate(over="ignore", invalid="ignore"):
            table = pd.DataFrame({name: mat @ x for name, mat in self._matrices.items()},
                                 index=pd.RangeIndex(self.periods, name="t"))
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError("linear policy response is nonfinite, reduce intervention size")
        return table

    def transition(self, *, paths: Mapping[str, Any]) -> TwoAssetTransition:
        """Re-solve household choices and the four equilibrium equations at every date."""
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return _solve_path(self, _paths(paths, self.periods, self.steady))
        except FloatingPointError as exc:
            raise ValueError("invalid return, output or policy scale in transition") from exc


def linearize(steady: TwoAssetEquilibrium, periods: int) -> TwoAssetJacobian:
    """Form the implicit equilibrium derivative using T+1 realized household returns."""
    if (isinstance(periods, bool) or not isinstance(periods, (int, np.integer))
            or not 1 <= periods <= 256):
        raise ValueError("periods must be an integer in 1..256")
    T = int(periods)
    N = T + 1
    steady.validate(strict=True)
    m, s = steady.economy, steady.levels
    p, hh, w, M = _calibration(steady)
    if N * hh.D_ss.size > 2_000_000:
        raise ValueError("reduce periods or grid size for the sequence-space workspace")
    # Output derivative also needs productivity-weighted marginal utility.
    def outcomes(step, changes=None):
        c, ap, bp, chi = step[2], step[3], step[4], step[6]
        return dict(C=c, A=ap, B=bp, CHI=chi,
                    M=hh.s_grid*c**(-hh.gamma) / m.mean_efficiency)

    J = {}
    for key, scale in (("r_b", 1+s.r_b), ("r_a", 1+s.r_a), ("z", hh.w_ss)):
        J.update(_two_asset_household_jacobians(
            hh, N, inputs=[key], outputs=_HH, output_eval=outcomes, h=1.e-6*scale,
        ))
    # Columns correspond to absolute deviations in pi,w,Y,q,monetary,debt.
    # Append one zero row for the continuation date. The last new nominal
    # debt and the last consol valuation both affect that date's payoff.
    pi, wage, y, q, shock, debt = np.split(np.eye(6*T), 6)
    def pad(x):
        return np.vstack([x, np.zeros_like(x[:1])])

    def lag(x):
        return np.vstack([np.zeros_like(x[:1]), x])

    nominal = p["phi"]*pi + shock
    rb = lag(nominal) - (1+s.r_b)*pad(pi)
    ra = (pad(q) - (1+s.r_a)*lag(q)) / s.q
    tax = m.bonds*rb + (1+s.r_b)*lag(debt) - pad(debt)
    z = (pad(y)-tax) / m.mean_efficiency
    H = {o: J[o, "r_b"][:T] @ rb + J[o, "r_a"][:T] @ ra + J[o, "z"][:T] @ z for o in _HH}
    pricing = p["kappa"]*wage-pi+pad(pi)[1:]/(1+s.r_b)
    labor = wage/w+H["M"]/M-y/(s.Y*p["frisch"])
    rows = np.vstack([pricing, labor, (H["B"]-debt)/m.bonds,
                      (H["A"]-m.consols*q)/(s.q*m.consols)])
    F, E = rows[:, :4*T], rows[:, 4*T:]
    cond = np.linalg.cond(F)
    if not np.isfinite(cond) or cond > 1.e12:
        raise RuntimeError("ill-conditioned transition equations. Check the horizon and asset grids")
    control = np.linalg.solve(F, -E)
    if np.max(abs(F @ control + E)) > 1.e-7 * max(1., np.max(abs(E))):
        raise RuntimeError("equilibrium derivative failed the implicit equations")
    derivative = np.vstack([control, np.eye(2*T)])
    direct = dict(pi=pi, wage=wage, Y=y, q=q, nominal=nominal, r_b=rb[:T],
                  r_a=ra[:T], Tax=tax[:T], income=z[:T], **H)
    matrices = {k: a @ derivative for k, a in direct.items()}
    for a in (*matrices.values(), F):
        if not np.isfinite(a).all():
            raise RuntimeError("nonfinite transition derivative")
        a.flags.writeable = False
    return TwoAssetJacobian(steady, T, float(cond), MappingProxyType(matrices), F)


def _prices(steady, u, x):
    m, s = steady.economy, steady.levels
    p, _, w0, _ = _calibration(steady)
    # At T, prices are pinned. Realized returns, redemptions and taxes
    # still reflect date T-1. Only the conditions at dates 0..T-1 clear.
    pi, w, y, q = [np.r_[a, 0.] + base for a, base in
                   zip(np.split(u, 4), (0., w0, s.Y, s.q))]
    shock, debt = np.split(x, 2)
    B = m.bonds + np.r_[debt, 0.]
    nominal = s.r_b + p["phi"]*pi + np.r_[shock, 0.]
    if min((1+pi).min(), w.min(), y.min(), q.min(), (1+nominal).min()) <= 0:
        raise ValueError("outside the positive price and output domain")
    rb = (1+np.r_[s.r_b, nominal[:-1]]) / (1+pi) - 1
    ra = (q + m.coupon) / np.r_[s.q, q[:-1]] - 1
    tax = (1+rb)*np.r_[m.bonds, B[:-1]] - B + m.coupon*m.consols
    adj = p["markup"]/(p["markup"]-1)*np.log1p(pi)**2*y/(2*p["kappa"])
    income = (y-adj-tax) / m.mean_efficiency
    prices = dict(pi=pi, wage=w, Y=y, q=q, nominal=nominal, r_b=rb, r_a=ra,
                  Tax=tax, income=income, adjustment=adj, bonds=B)
    if not np.isfinite(list(prices.values())).all() or income.min() <= 0:
        raise ValueError("infeasible disposable income or returns")
    return prices


def _accuracy(hh, step, expected, d, rb, ra, z):
    """KKT and accounting on all grid nodes, independently of market clearance."""
    a, b = hh.a_grid[:, None, None], hh.b_grid[None, :, None]
    c, ap, bp, chi = step[2], step[3], step[4], step[6]
    cost, cd, _, _ = _two_asset_cost(ap, a, ra, hh.chi_0, hh.chi_1, hh.a_bar)
    budget = c+ap+bp+cost-(1+rb)*b-(1+ra)*a-z*hh.s_grid
    error = np.zeros_like(c)
    for next_value, lhs, choice in zip(expected, (1+cd, 1.), (ap, bp)):
        rhs = hh.beta*_two_asset_expectation(next_value, ap, bp, hh.a_grid, hh.b_grid, hh.pi_s)
        gap = rhs*c**hh.gamma-lhs
        # At zero the corresponding asset's return cannot exceed marginal cost.
        error = np.maximum(error, np.where(choice == 0., np.maximum(gap, 0.), abs(gap)))
    return dict(budget=max(np.max(abs(budget)), np.max(abs(cost-chi))),
                kkt=np.max(error), mean_kkt=np.sum(d*error),
                mass_error=abs(d.sum()-1), min_mass=d.min(), min_c=c.min(),
                upper_hits=np.count_nonzero(ap >= hh.a_grid[-1])+np.count_nonzero(bp >= hh.b_grid[-1]))


def _evaluate(steady, u, x, *, details=False):
    p, hh, w0, M0 = _calibration(steady)
    m = steady.economy
    v = _prices(steady, u, x)
    T = len(x)//2
    steps: list[Any] = [None]*(T+1)
    start = hh.Va_ss, hh.Vb_ss
    values = start
    for t in range(T, -1, -1):
        step = _two_asset_backward(hh, *values, r_b=v["r_b"][t], r_a=v["r_a"][t], z=v["income"][t])
        if step[2].min() <= _TA_C_FLOOR or not all(np.isfinite(a).all() for a in step):
            raise ValueError("household transition reached a consumption floor or a nonfinite value")
        steps[t] = step
        values = step[:2]
    d = hh.D_ss
    totals = np.empty((5, T+1))
    checks, groups = [], []
    # Follow the cohort with exactly zero liquid assets at announcement.
    # Propagating its initial mass separately keeps membership fixed.
    cohort = np.zeros_like(d)
    cohort[:, 0] = d[:, 0]
    for t, step in enumerate(steps):
        c, ap, bp, cost = step[2], step[3], step[4], step[6]
        totals[:, t] = [(d*item).sum() for item in
                        (c, ap, bp, cost, hh.s_grid*c**(-hh.gamma)/m.mean_efficiency)]
        if details:
            expected = start if t == T else steps[t+1][:2]
            checks.append(_accuracy(hh, step, expected, d, v["r_b"][t], v["r_a"][t], v["income"][t]))
            groups.append((cohort.sum(), np.sum(cohort*c), np.sum((d-cohort)*c)))
            cohort = _two_asset_forward(cohort, ap, bp, hh.a_grid, hh.b_grid, hh.pi_s)
        if t < T:
            d = _two_asset_forward(d, ap, bp, hh.a_grid, hh.b_grid, hh.pi_s)
    v.update(zip(_HH, totals))
    pricing = p["kappa"]*(v["wage"]-w0)-np.log1p(v["pi"])
    pricing[:-1] += v["Y"][1:]/v["Y"][:-1]*np.log1p(v["pi"][1:])/(1+v["r_b"][1:])
    labor = (v["wage"]/w0)*(v["M"]/M0) - (v["Y"]/m.output)**(1/p["frisch"])
    v.update(pricing_gap=pricing, labor_gap=labor, liquid_gap=v["B"]-v["bonds"],
             illiquid_gap=v["A"]-v["q"]*m.consols,
             goods_gap=v["Y"]-v["C"]-v["CHI"]-v["adjustment"])
    norm = np.array([1., 1., m.bonds, steady.levels.q*m.consols])
    errors = np.array([v[k] for k in _GAPS])/norm[:, None]
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite equilibrium residual")
    if not details:
        return errors[:, :-1].ravel()
    v["mass_zero"], v["C_zero"], v["C_positive"] = np.array(groups).T
    table = pd.DataFrame(v, index=pd.RangeIndex(T+1, name="t"))
    tail = dict(continuation_gap=float(abs(errors[:, -1]).max()),
                distribution_tv=float(np.sum(abs(d-hh.D_ss))/2))
    return table, pd.DataFrame(checks, index=table.index), tail


@dataclass(frozen=True)
class TwoAssetTransition(SolutionQuality):
    """Nonlinear perfect-foresight levels on dates 0..T-1, plus a separate pinned continuation."""

    steady: TwoAssetEquilibrium = field(repr=False)
    levels: pd.DataFrame
    continuation: pd.Series
    diagnostics: pd.DataFrame
    residual_history: tuple[float, ...]
    _paths: np.ndarray = field(repr=False)
    _control: np.ndarray = field(repr=False)

    @property
    def deviations(self) -> pd.DataFrame:
        """Changes in economic levels in the same units as Jacobian.apply()."""
        s = self.steady.levels
        _, _, wage, M = _calibration(self.steady)
        reference = pd.Series(dict(pi=0., wage=wage, Y=s.Y, q=s.q, nominal=s.r_b,
                                   r_b=s.r_b, r_a=s.r_a, Tax=s.Tax, income=s.w,
                                   C=s.C, A=s.A, B=s.B, CHI=s.CHI, M=M))
        return self.levels[reference.index] - reference

    def _collect(self, audit):
        ss, m = self.steady, self.steady.economy
        audit.flag("steady", ss.validate().passed, "Initial stationary solution passes independent checks")
        # Recompute from the original interventions, not the reported residual columns.
        actual, checks, tail = _evaluate(ss, self._control, self._paths, details=True)
        for name, found, expected in [
            ("levels", self.levels, actual.iloc[:-1]),
            ("continuation", self.continuation, actual.iloc[-1]),
            ("diagnostics", self.diagnostics, checks),
        ]:
            audit.flag(name, found.equals(expected), "Matches a new backward and forward pass")
        clear = actual.iloc[:-1]
        scale = [1., 1., m.bonds, ss.levels.q*m.consols]
        audit.error("markets", clear[list(_GAPS)].to_numpy()/scale, _TOL,
                    "Pricing, labor and both asset markets, with assets relative to steady supply")
        history = np.asarray(self.residual_history)
        audit.flag("correction", history.ndim == 1 and history.size > 0
                   and bool(np.all(np.isfinite(history)) and (history >= 0).all()
                            and (np.diff(history) < 0).all()
                            and np.isclose(history[-1], abs(clear[list(_GAPS)].to_numpy()/scale).max(),
                                           rtol=1.e-12, atol=1.e-15)), "Decreasing residual and verified endpoint")
        audit.error("goods", clear.goods_gap/m.output, 1.e-7, "Output net of consumption and both costs")
        audit.error("mass", checks.mass_error, 1.e-10, "Full distribution sums to one")
        audit.flag("domain", checks.min_mass.min() >= 0 and checks.min_c.min() > _TA_C_FLOOR,
                   "Nonnegative probability and feasible consumption")
        audit.error("groups", [actual.mass_zero-actual.mass_zero.iloc[0],
                              (actual.C_zero+actual.C_positive-actual.C)/m.output],
                    1.e-10, "Fixed cohort mass and additive consumption contributions")
        audit.error("budget", checks.budget/m.output, 1.e-10, "Every household budget relative to output")
        audit.error("euler", checks.kkt, 0.01, "Both asset KKT conditions at every node and date")
        audit.flag("upper_grid", checks.upper_hits.max() == 0, "No policy hits a numerical ceiling")
        # The pinned boundary is outside the solved dates. Expose its actual
        # imbalances and allow explicit thresholds without disguising them.
        for code, value in tail.items():
            if code in audit.limits:
                audit.error(code, value, 0., "User-specified continuation tolerance")
            else:
                audit.add(code, "info", "Pinned boundary. Check longer horizons", value=value)
        audit.metadata.update(boundary=tail, scope="temporary policy, finite horizon, stationary continuation")


def _solve_path(jac, x):
    ss = jac.steady
    ss.validate(strict=True)
    u = np.concatenate([jac._matrices[k] @ x for k in _UNKNOWNS])
    errors = _evaluate(ss, u, x)
    history = [float(np.max(abs(errors)))]
    for _ in range(30):
        if history[-1] <= _TOL:
            break
        correction = np.linalg.solve(jac._feedback, errors)
        for j in range(12):
            trial = u - 0.5**j * correction
            try:
                candidate = _evaluate(ss, trial, x)
            except (ValueError, FloatingPointError):
                continue
            norm = float(np.max(abs(candidate)))
            if norm < history[-1]:
                u, errors = trial, candidate
                history.append(norm)
                break
        else:
            raise RuntimeError(f"equilibrium correction stalled at residual {history[-1]:.3g}")
    if history[-1] > _TOL:
        raise RuntimeError(f"transition failed to clear, residual {history[-1]:.3g}")
    table, checks, _ = _evaluate(ss, u, x, details=True)
    u.flags.writeable = x.flags.writeable = False
    result = TwoAssetTransition(ss, table.iloc[:-1].copy(), table.iloc[-1].copy(), checks, tuple(history), x, u)
    object.__setattr__(result, "_provenance", dict(
        source_hashes={"model": ss.economy.source_sha256}, calibration=dict(ss.economy.parameters),
        settings=dict(periods=jac.periods, policy=dict(ss.economy.policy or {}),
                      paths=dict(zip(_INPUTS, np.split(x, 2)))),
    ))
    result.validate(strict=True)
    return result
