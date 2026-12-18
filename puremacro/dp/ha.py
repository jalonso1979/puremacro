"""Declarative incomplete markets with aggregate capital or zero net bonds.

In production the firm rents inherited capital. In exchange, households
contract the return on newly issued bonds. Both economies support perfect
foresight after a date-zero announcement, with idiosyncratic income risk.
"""
from __future__ import annotations

from puremacro._quality import SolutionQuality, solve_spec

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from puremacro._linalg import markov_stationary_gth
from puremacro.vfi.continuous_distribution import build_continuous_transition_matrix
from puremacro.vfi.continuous_transition import _solve_transition_broyden
from puremacro.vfi.distribution import lottery_push
from puremacro.vfi.egm import egm_step, solve_egm

from ._expr import ModelSpecError

__all__ = ["HAModel", "HASteadyState", "HATransition", "load_ha", "solve_ha"]


@dataclass(frozen=True)
class HASteadyState(SolutionQuality):
    """Stationary equilibrium. Arrays are indexed by assets, then efficiency.

    K is mean asset holdings, targeting zero in an exchange economy. There
    the unit price w normalizes the endowment and Y equals mean endowment.
    """
    economy: str
    r: float
    w: float
    K: float
    L: float
    Y: float
    C: float
    savings: np.ndarray
    consumption: np.ndarray
    distribution: np.ndarray
    constrained_share: float
    residual: float
    stationarity_error: float
    resource_residual: float
    euler_max: float
    euler_mean: float
    egm_iterations: int

    def summary(self) -> str:
        """Show prices, allocations and separate accuracy checks."""
        return (
            f"{self.economy} steady state, r={self.r:.6f}, w={self.w:.6f}\n"
            f"Assets={self.K:.6f}, efficiency={self.L:.6f}, consumption={self.C:.6f}\n"
            f"At borrowing limit {self.constrained_share:.3%}, market error {self.residual:.3g}, "
            f"maximum Euler error {self.euler_max:.3g}"
        )


@dataclass(frozen=True)
class HATransition(SolutionQuality):
    """Perfect-foresight path with T policies and T+1 joint distributions.

    In exchange, r is the inherited return and r_next prices today's bonds.
    asset_grids[t] holds their dated asset coordinates. The Euler equation
    at T-1 uses continuation_consumption at T, with the last contracted rate.
    In production the grid is fixed and the continuation is terminal.consumption.
    """
    initial: HASteadyState
    terminal: HASteadyState
    path: pd.DataFrame
    distributions: np.ndarray
    savings: np.ndarray
    consumption: np.ndarray
    iterations: int
    residual: float
    tail_error: float
    terminal_capital_gap: float
    terminal_total_variation: float
    asset_grids: np.ndarray | None = None
    continuation_consumption: np.ndarray | None = None

    @property
    def terminal_rate_gap(self) -> float:
        """Deviation of the last contracted bond return from its stationary value."""
        if self.initial.economy != "Huggett":
            return 0.
        return abs(float(self.path.r_next.iloc[-1])-self.terminal.r)

    def summary(self) -> str:
        """Report initial equilibrium, impact and terminal checks."""
        if self.initial.economy == "Huggett":
            return (
                f"{self.initial.summary()}\n{len(self.path)} exchange dates, "
                f"{self.iterations} Broyden iterations\n"
                f"Inherited r={self.initial.r:.6f}, first new return={self.path.r_next.iloc[0]:.6f}, "
                f"consumption={self.path.C.iloc[0]:.6f}\n"
                f"Maximum bond market error {self.residual:.3g}, "
                f"terminal return gap {self.terminal_rate_gap:.3g}, "
                f"terminal total variation {self.terminal_total_variation:.3g}"
            )
        return (
            f"{self.initial.summary()}\n{len(self.path)} transition dates, "
            f"{self.iterations} Broyden iterations\n"
            f"Impact r={self.path.r.iloc[0]:.6f}, w={self.path.w.iloc[0]:.6f}, "
            f"consumption={self.path.C.iloc[0]:.6f}\n"
            f"Maximum market error {self.residual:.3g}, "
            f"terminal capital gap {self.terminal_capital_gap:.3g}, "
            f"terminal total variation {self.terminal_total_variation:.3g}"
        )


def _scalar(x, name):
    if not isinstance(x, (int, float, np.integer, np.floating)) or isinstance(x, (bool, np.bool_)):
        raise ModelSpecError(f"{name} must be a number")
    if not np.isfinite(float(x)):
        raise ModelSpecError(f"{name} must be finite")
    return float(x)


def _array(x, dim, name):
    result = np.array(x, dtype=float, copy=True)
    if result.ndim != dim or not result.size or not np.isfinite(result).all():
        raise ModelSpecError(f"{name} must be a finite nonempty {dim}D array")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class HAModel:
    """One liquid asset and CRRA households with a common earnings chain.

    Supply alpha and delta for a production economy. Omit both for zero
    net bonds in an exchange economy. Supply productivity_path in production
    or endowment_path in exchange. These are announced levels for dates
    0 through T-1. At T the scale switches to terminal_productivity or
    terminal_endowment, defaulting to the corresponding initial level.
    An exchange household receives endowment times individual efficiency.
    """
    beta: float
    gamma: float
    assets: np.ndarray
    efficiency: np.ndarray
    P: np.ndarray
    alpha: float | None = None
    delta: float | None = None
    productivity: float = 1.
    bracket: tuple[float, float] | None = None
    tol: float = 1e-7
    egm_tol: float = 1e-10
    egm_max_iter: int = 10_000
    euler_tol: float = .01
    max_iter: int = 100
    productivity_path: np.ndarray | None = None
    terminal_productivity: float | None = None
    tail_tol: float = .001
    endowment: float = 1.
    endowment_path: np.ndarray | None = None
    terminal_endowment: float | None = None

    def __post_init__(self):
        for name in ("beta", "gamma", "productivity", "endowment", "tol", "egm_tol", "euler_tol", "tail_tol"):
            object.__setattr__(self, name, _scalar(getattr(self, name), name))
        for name in ("max_iter", "egm_max_iter"):
            value = _scalar(getattr(self, name), name)
            if value < 1 or not value.is_integer():
                raise ModelSpecError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        for name in ("assets", "efficiency", "P"):
            object.__setattr__(self, name, _array(getattr(self, name), 2 if name == "P" else 1, name))
        a, z, P = self.assets, self.efficiency, self.P
        if len(a) < 3 or np.any(np.diff(a) <= 0.) or a[-1] <= 0:
            raise ModelSpecError("assets require at least three increasing nodes with positive maximum")
        if len(z) < 2 or np.any(z <= 0) or len(np.unique(z)) != len(z):
            raise ModelSpecError("require distinct positive earnings levels. For log shocks use exp(z)")
        if P.shape != (len(z), len(z)) or np.any(P < 0) or np.max(abs(P.sum(axis=1)-1.)) > 1.e-12:
            raise ModelSpecError("P must be a row-stochastic matrix on the earnings states")
        if connected_components(sparse.csr_matrix(P), connection="strong")[0] != 1:
            raise ModelSpecError("require an irreducible earnings chain")
        if not 0 < self.beta < 1 or self.gamma <= 0 or self.productivity <= 0:
            raise ModelSpecError("require beta in (0,1), gamma > 0 and positive productivity")
        if any(not 0. < x < 1. for x in (self.tol, self.egm_tol, self.euler_tol, self.tail_tol)):
            raise ModelSpecError("tolerances must lie in (0,1)")
        if len(a)*len(z)**2 > 1_000_000 or len(a)*len(z) > 50_000:
            raise ModelSpecError("asset and shock grids are too large for the sparse stationary solve")
        if self.alpha is None:
            if self.delta is not None or self.productivity != 1 or a[0] >= 0:
                raise ModelSpecError("Huggett requires a negative borrowing limit and no firm")
            if self.productivity_path is not None or self.terminal_productivity is not None:
                raise ModelSpecError("productivity paths require a production economy")
            if self.endowment <= 0.:
                raise ModelSpecError("require a positive endowment")
        else:
            if self.endowment != 1. or self.endowment_path is not None or self.terminal_endowment is not None:
                raise ModelSpecError("endowment paths require a Huggett exchange economy")
            alpha, delta = _scalar(self.alpha, "alpha"), _scalar(self.delta, "delta")
            if not 0 < alpha < 1 or not 0 <= delta <= 1:
                raise ModelSpecError("require 0 < alpha < 1 and 0 <= delta <= 1")
            object.__setattr__(self, "alpha", alpha)
            object.__setattr__(self, "delta", delta)
        lower = -1. if self.delta is None else -self.delta
        if self.bracket is not None:
            if np.shape(self.bracket) != (2,):
                raise ModelSpecError("bracket requires two endpoints")
            object.__setattr__(self, "bracket", tuple(_scalar(x, "bracket") for x in self.bracket))
        lo, hi = self._bounds
        if not lower < lo < hi < 1./self.beta-1.:
            raise ModelSpecError(f"stationary bracket must satisfy {lower:g} < lo < hi < 1/beta-1")
        name = "endowment" if self.alpha is None else "productivity"
        levels = getattr(self, name + "_path")
        final = getattr(self, "terminal_" + name)
        if levels is None:
            if final is not None:
                raise ModelSpecError(f"terminal_{name} requires a transition")
        else:
            path = _array(levels, 1, name + "_path")
            if final is not None:
                final = _scalar(final, "terminal_" + name)
                object.__setattr__(self, "terminal_" + name, final)
            if np.min(path) <= 0 or (final is not None and final <= 0):
                raise ModelSpecError(f"{name} must remain positive at every date")
            if len(path) > 1500 or len(a)*len(z)*(len(path)+1) > 3_000_000:
                raise ModelSpecError("transition too large for the Broyden and policy arrays")
            object.__setattr__(self, name + "_path", path)

    @property
    def _bounds(self) -> tuple[float, float]:
        if self.bracket is not None:
            return self.bracket
        lower = -1. if self.delta is None else -self.delta
        ceiling = 1./self.beta-1.
        lo = max(.5*lower, -.05) if lower < 0 else ceiling*.01
        return lo, ceiling-min(.001, ceiling*.05)

    @property
    def economy(self) -> str:
        return "Huggett" if self.alpha is None else "Aiyagari"

    @property
    def labor(self) -> float:
        return float(markov_stationary_gth(self.P) @ self.efficiency)

    def explain(self) -> str:
        """Describe the validated model and numerical methods without solving it."""
        a = self.assets
        details = ("Cobb-Douglas capital demand and efficiency labor supply"
                   if self.alpha is not None else "Zero net bond supply, unit endowment price")
        path = ("" if self.productivity_path is None else
                f"\n{len(self.productivity_path)} announced productivity dates, nonlinear Broyden solve")
        if self.endowment_path is not None:
            path = (f"\n{len(self.endowment_path)} announced endowment dates, "
                    "inherited impact return, nonlinear Broyden solve for new bond returns")
        return (f"{self.economy} with {len(a)} asset nodes [{a[0]:g}, {a[-1]:g}] and "
                f"{len(self.efficiency)} earnings levels\n"
                f"CRRA saving by EGM, beta={self.beta:g}, gamma={self.gamma:g}\n{details}{path}")

    def steady_state(self) -> HASteadyState:
        """Solve the pre-announcement stationary economy."""
        return _stationary(self, self.endowment if self.alpha is None else self.productivity)

    def solve(self) -> HASteadyState | HATransition:
        """Solve the steady state and any declared transition."""
        initial = self.steady_state()
        if self.endowment_path is not None:
            final = self.endowment if self.terminal_endowment is None else self.terminal_endowment
            terminal = initial if self.endowment == final else _stationary(self, final)
            return _bond_transition(self, initial, terminal, self.endowment_path, final)
        if self.productivity_path is None:
            return initial
        terminal = initial
        if self.terminal_productivity is not None and self.terminal_productivity != self.productivity:
            terminal = _stationary(self, self.terminal_productivity)
        return _transition(self, initial, terminal)


def _prices(m, labor, productivity, r):
    if m.alpha is None:
        return 1., 0.
    ratio = (m.alpha*productivity/(r+m.delta))**(1./(1.-m.alpha))
    return (1.-m.alpha)*productivity*ratio**m.alpha, labor*ratio


def _invariant(m, saving):
    """Solve normalized sparse flow balance on the unique recurrent class."""
    matrix = build_continuous_transition_matrix(saving, m.assets, m.P, m.efficiency)
    matrix.eliminate_zeros()
    n, labels = connected_components(matrix, connection="strong")
    src, dst = matrix.nonzero()
    closed = np.ones(n, bool)
    closed[labels[src[labels[src] != labels[dst]]]] = False
    if np.sum(closed) != 1:
        raise RuntimeError("joint process has multiple recurrent classes. Review the grid and bracket")
    keep = np.flatnonzero(closed[labels])
    P = matrix[keep][:, keep]
    # An upper boundary hit by several high earners can attract the most
    # *unweighted* incoming edges but virtually no stationary probability.
    # Normalize on the most accessible state at the lowest recurrent asset.
    low = keep//len(m.efficiency) == keep[0]//len(m.efficiency)
    incoming = np.asarray(P.sum(axis=0)).ravel()
    k = int(np.argmax(incoming*low))
    A = sparse.eye(len(keep), format="csc")-P.T
    A = A+sparse.csc_matrix(([1.], ([k], [k])), shape=A.shape)
    b = np.zeros(len(keep))
    b[k] = 1.
    p = spsolve(A, b)
    if not np.isfinite(p).all() or np.min(p) < -1.e-10*max(1., p.max()):
        raise RuntimeError("failed to recover a nonnegative invariant distribution")
    mu = np.zeros(matrix.shape[0])
    mu[keep] = np.maximum(0., p)
    mu = (mu/mu.sum()).reshape(saving.shape)
    error = float(np.max(abs(lottery_push(mu, saving, m.assets, m.P)-mu)))
    if not np.isfinite(error) or error > 1.e-10:
        raise RuntimeError("invariant distribution fails the forward balance check")
    return mu, error


def _audit(m, mu, c, saving, next_c, next_r, *, next_grid=None):
    """Relative Euler violations at the actual continuous choices, including corners."""
    a = m.assets if next_grid is None else next_grid
    if np.any(c <= 1.e-10) or not np.isfinite(c).all():
        raise RuntimeError("nonpositive or unresolved consumption near the borrowing limit")
    if np.any(saving >= a[-1]):
        raise RuntimeError("saving reaches the numerical upper boundary. Increase the asset maximum")
    rhs = np.zeros_like(c)
    for j in range(len(m.efficiency)):
        rhs += m.P[:, j]*np.interp(saving, a, next_c[:, j])**(-m.gamma)
    gap = 1.-m.beta*(1.+next_r)*rhs*c**m.gamma
    constrained = saving <= a[0]+1.e-12
    errors = np.abs(np.where(constrained, np.minimum(gap, 0.), gap))
    maximum = float(errors.max())
    if not np.isfinite(maximum) or maximum > m.euler_tol:
        raise RuntimeError(f"Euler violation {maximum:.3g} exceeds euler_tol. Refine the asset grid")
    return float(np.sum(mu*constrained)), maximum, float(np.sum(mu*errors))


def _stationary(m, scale):
    a, z, L = m.assets, m.efficiency, m.labor

    def evaluate(r):
        w, demand = _prices(m, L, scale, r)
        income = (scale if m.alpha is None else w)*z
        if not np.isfinite(w+demand) or income.min()+r*a[0] <= 1.e-10:
            raise ValueError("infeasible prices at borrowing limit. Check bracket and borrowing limit")
        sol = solve_egm(a, z, income, m.P, beta=m.beta, r=r, gamma=m.gamma,
                        tol=m.egm_tol, max_iter=m.egm_max_iter)
        mu, error = _invariant(m, sol.aprime)
        capital = float(np.sum(a[:, None]*mu))
        return capital-demand, w, capital, mu, error, sol

    lo, hi = m._bounds
    try:
        r = brentq(lambda x: evaluate(x)[0], lo, hi, xtol=1.e-14, maxiter=m.max_iter)
    except ValueError as exc:
        if "different signs" in str(exc):
            raise RuntimeError(f"market residual does not change sign in bracket [{lo:g}, {hi:g}]") from exc
        raise
    excess, w, K, mu, error, sol = evaluate(r)
    if not np.isfinite(excess) or abs(excess) > m.tol:
        raise RuntimeError(f"stationary market did not clear (error {excess:.3g})")
    share, worst, mean = _audit(m, mu, sol.c, sol.aprime, sol.c, r)
    C = float(np.sum(mu*sol.c))
    if m.alpha is None:
        Y, resource = scale*L, scale*L-C
    else:
        Y = scale*K**m.alpha*L**(1.-m.alpha)
        resource = Y-C-m.delta*K
    if not np.isfinite(resource) or abs(resource) > max(m.tol, 1.e-9):
        raise RuntimeError("stationary goods market did not clear")
    return HASteadyState(m.economy, r, w, K, L, Y, C, sol.aprime, sol.c, mu,
                         share, abs(excess), error, resource, worst, mean, sol.n_iter)


def _bond_rates(m, evaluate, scales, r, budget):
    """Broyden's inverse update for cleared new positions at each date."""
    # Representative-agent preconditioner only. The trial excess b[t+1]
    # changes spending by about b[t]-b[t+1]. Differencing these changes
    # in the log Euler equation gives a tridiagonal inverse Jacobian.
    slope = m.gamma/(m.labor*scales[:-1])
    B0 = np.diag(slope + np.r_[slope[1:], 0.])
    B0 -= np.diag(slope[1:], k=1) + np.diag(slope[1:], k=-1)
    # At the borrowing limit E*z + r*a_min must stay positive. Short
    # rates can exceed 1/beta-1 during the adjustment.
    ceiling = (scales[1:]*m.efficiency.min()-1.e-9)/(-m.assets[0])
    r = np.clip(r, -1.+1.e-9, ceiling)
    result = evaluate(r)
    gap = result[0]
    B = B0.copy()
    def loss(g):
        # A single trade imbalance persists in every later bond stock.
        # Measure the descent in the B0 metric so that one early shock
        # cannot dominate the line search just because T is large.
        change = np.diff(g, prepend=0.)
        return float(np.sqrt(np.dot(slope, change**2)))

    merit = loss(gap)
    for it in range(budget+1):
        # Market clearing implies C=Y. Check both to the requested
        # tolerance, including repayment on small inherited imbalances.
        goods = np.r_[0., (1.+r[:-1])*gap[:-1]]-gap
        if max(abs(gap).max(), abs(goods).max()) <= m.tol*.9:
            return r, result, it
        if it == budget or not np.isfinite(merit):
            break
        # Backtrack first with the secant approximation, then retry
        # with the original positive-definite preconditioner.
        for attempt in range(2):
            if attempt:
                B = B0.copy()
            step = -B @ gap
            for k in range(12):
                candidate = np.clip(r+step*2.**(-k), -1.+1.e-9, ceiling)
                trial = evaluate(candidate)
                cost = loss(trial[0])
                if cost < merit:
                    break
            if cost < merit:
                break
        else:
            break
        dr, dh = candidate-r, trial[0]-gap
        B += np.outer(dr-B @ dh, dh)/np.dot(dh, dh)
        r, result, gap, merit = candidate, trial, trial[0], cost
    raise RuntimeError(f"bond transition did not clear in {it} iterations (market error {abs(gap).max():.3g})")


def _bond_transition(m, initial, terminal, levels, final):
    """Solve endowment changes with outstanding debt priced before the news."""
    a, z, T = m.assets, m.efficiency, len(levels)
    scales = np.r_[levels, final]
    incomes = scales[:, None]*z
    if incomes[0].min()+initial.r*a[0] <= 1.e-10:
        raise RuntimeError("initial repayment makes the borrowing limit infeasible")
    grids = np.tile(a, (T+1, 1))

    def evaluate(new):
        rates = np.r_[initial.r, new]
        c = np.empty((T+1, len(a), len(z)))
        saving = np.empty_like(c)
        mu = np.empty_like(c)
        nxt, rate = terminal.consumption, terminal.r
        # The interest on B_T is contracted at T-1. Recompute date-T
        # consumption at that return, holding the T+1 continuation fixed.
        for t in reversed(range(T+1)):
            future = grids[t+1] if t < T else a
            rhs = m.beta*(1.+rate)*(nxt**(-m.gamma) @ m.P.T)
            inv = rhs**(-1./m.gamma)
            assets = grids[t]
            cash = (1.+rates[t])*assets[:, None]+incomes[t]
            # Invert EGM on tomorrow's grid, evaluate on today's grid.
            # A clamped upper extrapolation is only a trial. A violation
            # triggers regridding before any path can be returned.
            resources = inv+future[:, None]
            for j in range(len(z)):
                c[t, :, j] = np.interp(cash[:, j], resources[:, j], inv[:, j])
            saving[t] = np.maximum(cash-c[t], a[0])
            c[t] = cash-saving[t]
            nxt, rate = c[t], rates[t]
        mu[0] = initial.distribution
        for t in range(T):
            mu[t+1] = lottery_push(mu[t], saving[t], grids[t+1], m.P)
        holdings = (mu.sum(axis=2)*grids).sum(axis=1)
        return holdings[1:], mu, saving, c

    # Guess the Euler-implied return without individual risk. The full
    # incomplete-market problem and distribution are solved in evaluate.
    new = (1.+terminal.r)*(scales[1:]/scales[:-1])**m.gamma-1.
    count = 0
    for _ in range(5):
        new, (gap, mu, saving, c), steps = _bond_rates(m, evaluate, scales, new, m.max_iter-count)
        count += steps
        rates = np.r_[initial.r, new]
        if np.all(saving[:-1].max(axis=(1, 2)) < grids[1:, -1]):
            break
        # A high temporary return can push an upper state outside *any*
        # constant asset grid. Carry an upper envelope forward using the
        # old top consumption, then recompute decisions on the new grids.
        # Keep the first and final stationary grids fixed.
        top = a[-1]
        for t in range(T):
            required = ((1.+rates[t])*top+incomes[t]-c[t, -1]).max()
            if required >= grids[t+1, -1]:
                if t == T-1:
                    raise RuntimeError("terminal asset grid too small. Increase periods")
                stretch = required-grids[t+1, -1]+.1*(a[-1]-a[-2])
                grids[t+1] += stretch*np.maximum(0., 2.*a/a[-1]-1.)
            top = grids[t+1, -1]
    else:
        raise RuntimeError("bond saving reaches the numerical upper boundary after refinement")
    if not np.isfinite(mu).all() or mu.min() < 0 or np.max(abs(mu.sum(axis=(1, 2))-1.)) > 1.e-10:
        raise RuntimeError("forward distribution lost mass")
    asset_gap = abs(float(gap[-1]-terminal.K))
    tv = float(.5*np.sum(abs(mu[-1]-terminal.distribution)))
    tail = max(asset_gap, tv, abs(new[-1]-terminal.r))
    if not np.isfinite(tail) or tail > m.tail_tol:
        raise RuntimeError(f"terminal discrepancy {tail:.3g} exceeds tail_tol. Increase periods")
    checks = np.array([_audit(m, mu[t], c[t], saving[t], c[t+1], new[t],
                              next_grid=grids[t+1]) for t in range(T)])
    _audit(m, mu[-1], c[-1], saving[-1], terminal.consumption, terminal.r)
    C = (mu[:-1]*c[:-1]).sum(axis=(1, 2))
    Y = levels*initial.L
    lending = (mu[:-1]*np.maximum(0., saving[:-1])).sum(axis=(1, 2))
    borrowing = (mu[:-1]*np.maximum(0., -saving[:-1])).sum(axis=(1, 2))
    path = pd.DataFrame(dict(endowment=levels, r=rates[:-1], r_next=new, w=1., L=initial.L,
                             B=np.r_[initial.K, gap[:-1]], B_next=gap, lending=lending,
                             borrowing=borrowing, C=C, Y=Y, constrained_share=checks[:, 0],
                             euler_max=checks[:, 1], euler_mean=checks[:, 2],
                             market_residual=gap, resource_residual=Y-C),
                        index=pd.RangeIndex(T, name="date"))
    if not np.isfinite(path.to_numpy()).all() or max(abs(Y-C)) > m.tol:
        raise RuntimeError("nonfinite transition or goods market discrepancy")
    if max(abs(lending-borrowing-gap)) > 1.e-10:
        raise RuntimeError("lottery did not preserve aggregate bond positions")
    return HATransition(initial, terminal, path, mu, saving[:-1], c[:-1], count,
                        float(max(abs(gap))), tail, asset_gap, tv, grids, c[-1])


def _transition(m, initial, terminal):
    a, z, L = m.assets, m.efficiency, initial.L
    A = m.productivity_path
    T = len(A)

    def evaluate(r):
        w, demand = _prices(m, L, A, r)
        c = np.empty((T, len(a), len(z)))
        saving = np.empty_like(c)
        mu = np.empty((T+1, len(a), len(z)))
        nxt, rate = terminal.consumption, terminal.r
        for t in reversed(range(T)):
            income = w[t]*z
            cash = (1.+r[t])*a[:, None]+income
            if cash[0].min()-a[0] <= 1.e-10:
                raise RuntimeError("transition prices make the borrowing limit infeasible")
            rhs = m.beta*(1.+rate)*(nxt**(-m.gamma) @ m.P.T)
            consumption = egm_step(rhs, a, income, 1.+r[t], lambda x: x**(-1./m.gamma))
            saving[t] = np.clip(cash-consumption, a[0], a[-1])
            c[t] = cash-saving[t]
            nxt, rate = c[t], r[t]
        mu[0] = initial.distribution
        for t in range(T):
            mu[t+1] = lottery_push(mu[t], saving[t], a, m.P)
        K = mu.sum(axis=2) @ a
        return K[:-1]-demand, K, demand, w, mu, saving, c

    # Use the firm's rate at inherited capital as the impact guess. Unlike
    # a stationary trial, a temporary price can exceed 1/beta-1.
    guess = m.alpha*A*(initial.K/L)**(m.alpha-1.)-m.delta
    r, evaluated, it, converged = _solve_transition_broyden(
        evaluate, guess, m.alpha, m.delta, tol=m.tol, max_iter=m.max_iter,
        r_min=-m.delta+1.e-9, r_max=max(1., 2.*max(guess), 2.*terminal.r))
    excess, K, demand, w, mu, saving, c = evaluated
    residual = float(np.max(abs(excess)))
    if not converged or not np.isfinite(residual) or residual > m.tol:
        raise RuntimeError(f"transition did not clear in {it} iterations (market error {residual:.3g})")
    if np.max(abs(mu.sum(axis=(1, 2))-1.)) > 1.e-10 or mu.min() < 0:
        raise RuntimeError("forward distribution lost mass")
    capital_gap = abs(float(K[-1]-terminal.K))
    tv = float(.5*np.sum(abs(mu[-1]-terminal.distribution)))
    tail = max(capital_gap, tv)
    if not np.isfinite(tail) or tail > m.tail_tol:
        raise RuntimeError(f"terminal discrepancy {tail:.3g} exceeds tail_tol. Increase periods")
    C = (mu[:-1]*c).sum(axis=(1, 2))
    Y = A*K[:-1]**m.alpha*L**(1.-m.alpha)
    resources = Y+(1.-m.delta)*K[:-1]-C-K[1:]
    checks = np.array([_audit(m, mu[t], c[t], saving[t],
                             c[t+1] if t+1 < T else terminal.consumption,
                             r[t+1] if t+1 < T else terminal.r) for t in range(T)])
    path = pd.DataFrame(dict(productivity=A, r=r, w=w, K=K[:-1], K_next=K[1:], K_demand=demand,
                             L=L, C=C, Y=Y, constrained_share=checks[:, 0], euler_max=checks[:, 1],
                             euler_mean=checks[:, 2], market_residual=excess, resource_residual=resources),
                        index=pd.RangeIndex(T, name="date"))
    if not np.isfinite(path.to_numpy()).all() or max(abs(resources)) > max(m.tol, 1.e-9):
        raise RuntimeError("nonfinite transition or goods market discrepancy")
    return HATransition(initial, terminal, path, mu, saving, c, it, residual, tail, capital_gap, tv)


def load_ha(source: str | Path, *, params: Mapping[str, Any] | None = None) -> HAModel:
    """Validate symbolic household, firm, equilibrium and transition declarations."""
    from ._ha_spec import read_ha
    return read_ha(source, params)


def solve_ha(source: str | Path, *, params: Mapping[str, Any] | None = None) -> HASteadyState | HATransition:
    """Parse and solve a stationary model or a declared nonlinear transition."""
    return solve_spec(load_ha(source, params=params))
