"""Couple a one-asset saving problem to named aggregate equations and input paths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from puremacro._linalg import markov_stationary_gth
from puremacro.vfi._scale import crra_constant, crra_net, value_unit
from puremacro.vfi.continuous_distribution import build_continuous_transition_matrix
from puremacro.vfi.distribution import lottery_push
from puremacro.vfi.egm import egm_step, solve_egm

from .._quality import SolutionQuality, solve_spec
from ._economy_spec import _number, read_economy
from ._expr import ModelSpecError
from .ha import _audit, _invariant
from .modfile import _count


@dataclass(frozen=True)
class EconomySteadyState(SolutionQuality):
    """Equilibrium levels and signed market and accounting residuals."""

    levels: pd.Series
    markets: pd.Series
    checks: pd.Series
    distribution: np.ndarray
    consumption: np.ndarray
    savings: np.ndarray
    value: np.ndarray
    stationarity_error: float
    iterations: int

    def summary(self) -> str:
        return f"Stationary equilibrium\n{self.levels.to_string()}"


@dataclass(frozen=True)
class EconomyTransition(SolutionQuality):
    """Date-zero announcement, with T policies and T+1 distributions.

    cev_percent is the permanent percentage change in baseline consumption
    equivalent to the reform, conditional on inherited assets and current z.
    welfare_percent compares expected utility before observing the initial state.
    """

    initial: EconomySteadyState
    terminal: EconomySteadyState
    path: pd.DataFrame
    markets: pd.DataFrame
    checks: pd.DataFrame
    distributions: np.ndarray
    consumption: np.ndarray
    savings: np.ndarray
    cev_percent: np.ndarray
    welfare_percent: float
    terminal_total_variation: float
    terminal_asset_gap: float
    iterations: int

    welfare_threshold_percent: ClassVar[float] = 1e-4

    def welfare_shares(self, *, threshold_percent: float | None = None) -> dict[str, float]:
        """Return fractions of the initial population gaining, losing or unresolved.

        The default reporting threshold is 0.0001% of baseline consumption.
        Changes exactly on either boundary count as unresolved. A threshold
        of zero counts every strictly signed change, including roundoff.
        This convention leaves the underlying CEVs and ex-ante welfare intact.
        It is independent of market residual units and supplies no bound on
        numerical error. Check sensitivity to tighter solves and finer grids.
        """
        if threshold_percent is None:
            threshold_percent = self.welfare_threshold_percent
        threshold = _number(threshold_percent, "threshold_percent")
        if threshold < 0:
            raise ValueError("threshold_percent must be nonnegative")
        mu, cev = self.initial.distribution, self.cev_percent
        return {
            "winners": float(mu[cev > threshold].sum()),
            "losers": float(mu[cev < -threshold].sum()),
            "unresolved": float(mu[np.abs(cev) <= threshold].sum()),
        }

    @property
    def winner_share(self) -> float:
        """Initial mass gaining more than the default reporting threshold."""
        return self.welfare_shares()["winners"]

    @property
    def loser_share(self) -> float:
        """Initial mass losing more than the default reporting threshold."""
        return self.welfare_shares()["losers"]

    @property
    def unresolved_share(self) -> float:
        """Initial mass whose absolute CEV is within the reporting threshold."""
        return self.welfare_shares()["unresolved"]

    def summary(self) -> str:
        shares = self.welfare_shares()
        return (
            f"{len(self.path)} periods, {self.iterations} iterations\n"
            f"Maximum market error {self.path.market_residual.max():.3g}, "
            f"accounting error {self.path.check_residual.max():.3g}\n"
            f"Terminal distribution distance {self.terminal_total_variation:.3g}, "
            f"asset gap {self.terminal_asset_gap:.3g}\n"
            f"Ex-ante welfare {self.welfare_percent:.5g}%, winners {shares['winners']:.2%}, "
            f"losers {shares['losers']:.2%}, unresolved {shares['unresolved']:.2%}\n"
            f"CEV reporting threshold ±{self.welfare_threshold_percent:g}% of consumption. "
            "Check sensitivity to tighter solves and finer grids.\n"
            f"{self.path.head().to_string()}"
        )


def _value(m, consumption, savings, continuation=None):
    """Policy evaluation with the same asset lottery as the distribution.

    Utility is net of the constant -1/(1-gamma), see ``_value_level``.
    """
    P = build_continuous_transition_matrix(savings, m.assets, m.P, m.efficiency)
    u = crra_net(consumption.ravel(), m.gamma)
    if continuation is None:
        value = spsolve(sparse.eye(P.shape[0], format="csr") - m.beta * P, u)
        if np.max(abs(value - u - m.beta * (P @ value))) > 1e-8 * value_unit(value):
            raise RuntimeError("policy value fails the Bellman identity")
    else:
        value = u + m.beta * (P @ continuation.ravel())
    if not np.isfinite(value).all():
        raise RuntimeError("nonfinite household value")
    return value.reshape(consumption.shape)


def _value_level(m):
    """Present value of the utility constant that ``_value`` leaves out."""
    return crra_constant(m.gamma) / (1.0 - m.beta)


def _cev(m, v, base):
    """Permanent percentage change in consumption that turns ``base`` into ``v``.

    Both are values net of the utility constant. They are then homogeneous of
    degree 1-gamma in consumption, and the ratio is free of cancellation however
    small utility is in the chosen unit of account.
    """
    h = 1.0 - m.gamma
    gain = (1.0 - m.beta) * (v - base)
    if h != 0:
        kept = -h * crra_constant(m.gamma)      # 1 if the constant was left out, else 0
        gain = np.log1p(h * gain / (1.0 - kept + h * (1.0 - m.beta) * base)) / h
    result = 100 * np.expm1(gain)
    if not np.isfinite(result).all():
        raise RuntimeError("cannot recover consumption-equivalent welfare")
    return result


def _broyden(evaluate, initial, tol, max_iter):
    """Solve x - target(x) = 0, using rank-one inverse updates and backtracking."""
    x = initial.ravel().copy()
    residual, data = evaluate(initial)
    inverse = np.eye(len(x))
    for it in range(max_iter + 1):
        norm = float(np.max(abs(residual)))
        if norm <= tol:
            return data, it
        if it == max_iter:
            break
        for direction in (-inverse @ residual, -residual):
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
                step = scale * direction
                try:
                    trial, out = evaluate((x + step).reshape(initial.shape))
                except (ValueError, FloatingPointError):
                    continue
                if np.linalg.norm(trial) < np.linalg.norm(residual):
                    break
            else:
                continue
            break
        else:
            raise RuntimeError(
                f"transition stalled at market error {norm:.3g}. Check guesses and equations"
            )
        delta = trial - residual
        factor = inverse @ delta
        denom = step @ factor
        if abs(denom) > 1.0e-10 * np.linalg.norm(step) * np.linalg.norm(factor):
            inverse += np.outer((step - factor) / denom, step @ inverse)
        else:
            inverse = np.eye(len(x))
        x += step
        residual, data = trial, out
    raise RuntimeError(f"transition did not converge in {max_iter} steps (market error {norm:.3g})")


@dataclass(frozen=True)
class Economy:
    """Simultaneously clear user-defined markets for a CRRA household.

    Unknowns name a vector of current aggregate variables. The model block
    determines prices for each trial vector. Aggregates are mass-weighted
    household expressions. Each equilibrium row sets one unknown equal to
    a target. Independent checks are enforced only after market clearing.
    """

    parameters: Mapping[str, float]
    assets: np.ndarray
    efficiency: np.ndarray
    P: np.ndarray
    gamma: float
    inputs: Mapping[str, float]
    unknowns: Mapping[str, float]
    _macro: Mapping[str, Any] = field(repr=False)
    _income: Any = field(repr=False)
    _aggregates: Mapping[str, Any] = field(repr=False)
    _targets: Mapping[str, Any] = field(repr=False)
    _checks: Mapping[str, Any] = field(repr=False)
    periods: int
    paths: Mapping[str, Any]
    terminal: Mapping[str, float]
    _equations: str
    tol: float = 1e-8
    euler_tol: float = 0.01
    egm_tol: float = 1e-10
    max_iter: int = 80
    egm_max_iter: int = 10000
    tail_tol: float = 0.001

    @property
    def beta(self) -> float:
        return self.parameters["beta"]

    def explain(self) -> str:
        """Show the economic coupling without running a solver."""
        return (
            f"Saving by EGM on {len(self.assets)} asset and {len(self.efficiency)} shock states\n"
            f"Inputs: {', '.join(self.inputs)}\nPrices and quantities: {', '.join(self._macro)}\n"
            f"Household aggregates: {', '.join(self._aggregates)}\n"
            f"Markets:\n{self._equations}\nIndependent checks: {', '.join(self._checks)}\n"
            f"Transition periods: {self.periods}"
        )

    def _schedule(self, periods, paths, terminal):
        if not isinstance(paths, Mapping) or not isinstance(terminal, Mapping):
            raise ModelSpecError("paths and terminal must map input names to levels")
        T = _count(_number(periods, "periods"))
        if (
            T * len(self.unknowns) > 2000
            or (T + 1) * len(self.assets) * len(self.efficiency) > 3_000_000
        ):
            raise ModelSpecError("transition too large for policies or inverse Jacobian")
        if (set(paths) | set(terminal)) - self.inputs.keys():
            raise ModelSpecError("only declared inputs can change over a transition")
        end = {**self.inputs, **{k: _number(v, k) for k, v in terminal.items()}}
        schedule = {}
        for name, final in end.items():
            x = np.asarray(paths.get(name, final))
            if (
                x.dtype.kind not in "ifu"
                or x.ndim > 1
                or not 1 <= x.size <= T
                or not np.isfinite(x).all()
            ):
                raise ModelSpecError(f"{name} requires finite levels for 1 through {T} dates")
            schedule[name] = (
                np.full(T, float(x)) if x.ndim == 0 else np.r_[x, np.full(T - len(x), final)]
            )
        return schedule, end

    def _prices(self, unknowns, inputs):
        n = len(unknowns)
        dist = markov_stationary_gth(self.P)
        env = {k: np.broadcast_to(v, (n,)) for k, v in {**self.parameters, **inputs}.items()}
        env.update(zip(self.unknowns, unknowns.T))

        def by_shock(fn):
            scope = {k: v[:, None] for k, v in env.items()}
            scope["z"] = self.efficiency[None, :]
            return np.broadcast_to(fn(scope), (n, len(dist)))

        for name, (mean, fn) in self._macro.items():
            env[name] = by_shock(fn) @ dist if mean else np.broadcast_to(fn(env), (n,))
        income = by_shock(self._income)
        if np.any(env["r"] <= -1) or np.min(income + env["r"][:, None] * self.assets[0]) <= 1.0e-10:
            raise ValueError("infeasible income or gross return at borrowing limit")
        return env, income

    def _clear(self, env, income, mu, c, s):
        scope = {k: v[:, None, None] for k, v in env.items()}
        scope.update(
            a=self.assets[None, :, None],
            z=self.efficiency[None, None, :],
            c=c,
            income=income[:, None, :],
        )
        scope["a(+1)"] = s
        for name, fn in self._aggregates.items():
            env[name] = np.sum(mu * fn(scope), axis=(1, 2))
        errors = np.column_stack([env[k] - fn(env) for k, fn in self._targets.items()])
        if not np.isfinite(errors).all():
            raise ValueError("nonfinite market residual")
        return errors.ravel(), (env, errors, mu, c, s)

    def _report(self, data, continuation=None):
        env, errors, mu, c, s = data
        T = len(c)
        index = pd.RangeIndex(T, name="date")
        markets = pd.DataFrame(errors, index=index, columns=list(self.unknowns))
        checks = pd.DataFrame(
            {k: np.broadcast_to(f(env), (T,)) for k, f in self._checks.items()}, index=index
        )
        values = pd.DataFrame({k: v for k, v in env.items() if k not in self.parameters}, index=index)
        values["market_residual"] = markets.abs().max(axis=1)
        values["check_residual"] = checks.abs().max(axis=1)
        if not np.isfinite(values.to_numpy()).all() or values.market_residual.max() > self.tol:
            raise RuntimeError("unresolved market residual or nonfinite levels")
        if values.check_residual.max() > self.tol:
            date = int(values.check_residual.idxmax())
            check = checks.loc[date].abs().idxmax()
            raise RuntimeError(
                f"accounting check {check} fails at date {date} ({checks.loc[date, check]:.4g})"
            )
        if not np.isfinite(mu).all() or mu.min() < 0 or max(abs(mu.sum(axis=(1, 2)) - 1.0)) > 1e-10:
            raise RuntimeError("household distribution lost mass")
        end_c, end_r = (
            (c[0], env["r"][0])
            if continuation is None
            else (continuation.consumption, continuation.levels["r"])
        )
        audit = np.empty((T, 3))
        for t in range(T):
            try:
                stats = _audit(
                    self,
                    mu[t],
                    c[t],
                    s[t],
                    c[t + 1] if t + 1 < T else end_c,
                    env["r"][t + 1] if t + 1 < T else end_r,
                )
            except RuntimeError as exc:
                raise RuntimeError(f"household at date {t}: {exc}") from exc
            audit[t] = stats
        values[["constrained_share", "euler_max", "euler_mean"]] = audit
        return values, markets, checks

    def steady_state(self, *, inputs: Mapping[str, float] | None = None) -> EconomySteadyState:
        """Clear the stationary markets with optional input level overrides."""
        _, levels = self._schedule(1, {}, {} if inputs is None else inputs)

        def evaluate(x):
            env, y = self._prices(x[None, :], levels)
            r = env["r"][0]
            if self.beta * (1 + r) >= 1:
                raise ValueError("stationary trial requires beta*(1+r)<1. Check the unknowns block")
            sol = solve_egm(
                self.assets,
                self.efficiency,
                y[0],
                self.P,
                beta=self.beta,
                r=r,
                gamma=self.gamma,
                tol=self.egm_tol,
                max_iter=self.egm_max_iter,
            )
            mu, err = _invariant(self, sol.aprime)
            residual, data = self._clear(env, y, mu[None], sol.c[None], sol.aprime[None])
            return residual, data, err

        # A full Newton step can cross beta*(1+r)=1 even from a feasible
        # starting guess. Backtrack on the actual equilibrium residuals.
        x = np.array(list(self.unknowns.values()))
        f, data, error = evaluate(x)
        for iteration in range(self.max_iter + 1):
            jac = np.empty((len(x), len(x)))
            for j in range(len(x)):
                h = 1.0e-6 * max(1.0, abs(x[j]))
                trial = x.copy()
                trial[j] += h
                try:
                    shifted = evaluate(trial)[0]
                except (ValueError, RuntimeError):
                    h = -h
                    trial[j] = x[j] + h
                    shifted = evaluate(trial)[0]
                jac[:, j] = (shifted - f) / h
            if np.linalg.matrix_rank(jac) < len(x):
                raise RuntimeError("rank-deficient stationary markets. Check redundant equations")
            if max(abs(f)) <= self.tol * 0.1:
                break
            if iteration == self.max_iter:
                raise RuntimeError(f"stationary markets failed to clear (error {max(abs(f)):.3g})")
            step = np.linalg.solve(jac, -f)
            for i in range(16):
                trial = x + step / (2**i)
                try:
                    candidate = evaluate(trial)
                except (RuntimeError, ValueError):
                    continue
                if np.linalg.norm(candidate[0]) < np.linalg.norm(f):
                    f, data, error = candidate
                    x = trial
                    break
            else:
                raise RuntimeError("stationary markets stalled. Check initial guesses and equations")
        path, markets, checks = self._report(data)
        _, _, mu, c, s = data
        return EconomySteadyState(
            path.iloc[0],
            markets.iloc[0],
            checks.iloc[0],
            mu[0],
            c[0],
            s[0],
            _value(self, c[0], s[0]) + _value_level(self),
            error,
            iteration,
        )

    def solve(self) -> EconomySteadyState | EconomyTransition:
        """Use the transition if declared, otherwise solve stationary markets."""
        if not self.periods:
            return self.steady_state()
        return self.transition(periods=self.periods, paths=self.paths, terminal=self.terminal)

    def transition(
        self, *, periods: int, paths: Mapping[str, Any], terminal: Mapping[str, float] | None = None
    ) -> EconomyTransition:
        """Solve an announced intervention from the original stationary distribution.

        An input vector starts on date 0 and is padded with its terminal level.
        A scalar applies on every date before T. Unspecified terminal levels
        equal the initial ones. This call replaces all file path instructions.
        """
        schedule, end = self._schedule(periods, paths, {} if terminal is None else terminal)
        initial = self.steady_state()
        final = initial if end == self.inputs else self.steady_state(inputs=end)
        T = len(next(iter(schedule.values()))) if schedule else int(periods)
        a, z, P = self.assets, self.efficiency, self.P

        def evaluate(x):
            env, y = self._prices(x, schedule)
            c = np.empty((T, len(a), len(z)))
            s = np.empty_like(c)
            mu = np.empty((T + 1, len(a), len(z)))
            nxt, rate = final.consumption, final.levels["r"]
            for t in reversed(range(T)):
                gross = 1 + env["r"][t]
                cash = gross * a[:, None] + y[t]
                rhs = self.beta * (1 + rate) * (nxt ** (-self.gamma) @ P.T)
                spending = egm_step(rhs, a, y[t], gross, lambda u: u ** (-1.0 / self.gamma))
                s[t] = np.clip(cash - spending, a[0], a[-1])
                c[t] = cash - s[t]
                nxt, rate = c[t], env["r"][t]
            mu[0] = initial.distribution
            for t in range(T):
                mu[t + 1] = lottery_push(mu[t], s[t], a, P)
            residual, data = self._clear(env, y, mu[:-1], c, s)
            return residual, (data, mu)

        start = initial.levels[list(self.unknowns)].to_numpy()
        guess = np.tile(start, (T, 1))
        (data, mu), it = _broyden(evaluate, guess, self.tol * 0.1, self.max_iter)
        path, markets, checks = self._report(data, final)
        tv = float(0.5 * np.sum(abs(mu[-1] - final.distribution)))
        gap = abs(float(np.sum((mu[-1] - final.distribution) * a[:, None])))
        # An asset gap is judged as a share of consumption, so the unit of account is irrelevant.
        spending = float(np.sum(final.distribution * final.consumption))
        if not np.isfinite(gap + tv) or max(tv, gap / spending) > self.tail_tol:
            raise RuntimeError(
                f"terminal mismatch (assets {gap:.3g}, {gap / spending:.3g} times consumption per "
                f"period; total variation {tv:.3g}). Increase periods"
            )
        _, _, _, c, s = data
        v = _value(self, final.consumption, final.savings)
        for t in reversed(range(T)):
            v = _value(self, c[t], s[t], v)
        base = _value(self, initial.consumption, initial.savings)
        cev = _cev(self, v, base)
        welfare = float(_cev(self, np.sum(mu[0] * v), np.sum(mu[0] * base)))
        return EconomyTransition(
            initial, final, path, markets, checks, mu, c, s, cev, welfare, tv, gap, it
        )


def load_economy(source: str | Path, *, params: Mapping[str, Any] | None = None) -> Economy:
    """Read named markets, aggregate rules, independent checks and optional paths."""
    return read_economy(source, params)


def solve_economy(
    source: str | Path, *, params: Mapping[str, Any] | None = None
) -> EconomySteadyState | EconomyTransition:
    """Compile and solve a coupled economy from its text or file."""
    return solve_spec(load_economy(source, params=params))
