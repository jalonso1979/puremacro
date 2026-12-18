"""Declarative incomplete markets with aggregate capital or zero net bonds.

Prices clear the market for beginning-of-period assets. A production economy
can also solve a deterministic transition following a date-zero announcement.
All reported interest rates are net of depreciation.
"""
from __future__ import annotations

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
class HASteadyState:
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
            f"Assets={self.K:.6f}, labor/endowment={self.L:.6f}, consumption={self.C:.6f}\n"
            f"At borrowing limit {self.constrained_share:.3%}, market error {self.residual:.3g}, "
            f"maximum Euler error {self.euler_max:.3g}"
        )


@dataclass(frozen=True)
class HATransition:
    """Perfect-foresight path with T policies and T+1 joint distributions."""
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

    def summary(self) -> str:
        """Report initial equilibrium, impact and terminal checks."""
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
    net bonds in an exchange economy. For a transition, productivity_path
    contains exactly the announced levels for dates 0 through T-1. At T,
    productivity switches to terminal_productivity (defaulting to its
    pre-announcement value).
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

    def __post_init__(self):
        for name in ("beta", "gamma", "productivity", "tol", "egm_tol", "euler_tol", "tail_tol"):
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
            if self.productivity_path is not None:
                raise ModelSpecError("transitions require a production economy")
        else:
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
        if self.productivity_path is None:
            if self.terminal_productivity is not None:
                raise ModelSpecError("terminal_productivity requires a transition")
        else:
            path = _array(self.productivity_path, 1, "productivity_path")
            terminal = (self.productivity if self.terminal_productivity is None
                        else _scalar(self.terminal_productivity, "terminal_productivity"))
            if np.min(path) <= 0 or terminal <= 0:
                raise ModelSpecError("productivity must remain positive at every date")
            if len(path) > 1500 or len(a)*len(z)*(len(path)+1) > 3_000_000:
                raise ModelSpecError("transition too large for the Broyden and policy arrays")
            object.__setattr__(self, "productivity_path", path)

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
        return (f"{self.economy} with {len(a)} asset nodes [{a[0]:g}, {a[-1]:g}] and "
                f"{len(self.efficiency)} earnings levels\n"
                f"CRRA saving by EGM, beta={self.beta:g}, gamma={self.gamma:g}\n{details}{path}")

    def steady_state(self) -> HASteadyState:
        """Solve the pre-announcement stationary economy."""
        return _stationary(self, self.productivity)

    def solve(self) -> HASteadyState | HATransition:
        """Solve the steady state and any declared transition."""
        initial = self.steady_state()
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


def _audit(m, mu, c, saving, next_c, next_r):
    """Relative Euler violations at the actual continuous choices, including corners."""
    a = m.assets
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


def _stationary(m, productivity):
    a, z, L = m.assets, m.efficiency, m.labor

    def evaluate(r):
        w, demand = _prices(m, L, productivity, r)
        if not np.isfinite(w+demand) or w*z.min()+r*a[0] <= 1.e-10:
            raise ValueError("infeasible prices at borrowing limit. Check bracket and borrowing limit")
        sol = solve_egm(a, z, w*z, m.P, beta=m.beta, r=r, gamma=m.gamma,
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
        Y, resource = L, L-C
    else:
        Y = productivity*K**m.alpha*L**(1.-m.alpha)
        resource = Y-C-m.delta*K
    if not np.isfinite(resource) or abs(resource) > max(m.tol, 1.e-9):
        raise RuntimeError("stationary goods market did not clear")
    return HASteadyState(m.economy, r, w, K, L, Y, C, sol.aprime, sol.c, mu,
                         share, abs(excess), error, resource, worst, mean, sol.n_iter)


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
    return load_ha(source, params=params).solve()
