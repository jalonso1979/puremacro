"""Couple a one-asset saving problem to named aggregate equations and input paths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from puremacro._linalg import markov_stationary_gth
from puremacro.vfi.continuous_distribution import build_continuous_transition_matrix
from puremacro.vfi.distribution import lottery_push
from puremacro.vfi.egm import egm_step, solve_egm

from .._quality import SolutionQuality, solve_spec
from ._economy_calibration import EconomyCalibration
from ._economy_spec import _number, read_economy
from ._expr import ModelSpecError
from .ha import _audit, _invariant
from ._labor import _LaborAudit, labor_errors, labor_step, stationary_labor
from .modfile import _count


class _AggregateValues(dict):
    """Evaluate dated references without adding temporary names to the model."""

    def __init__(self, values, endpoints, *, fixed=None):
        super().__init__(values)
        self.endpoints = endpoints
        self.fixed = fixed

    def shifted(self, name, lead):
        values = self[name]
        if self.fixed is not None:
            # Freeze lead and lag references when probing the current slope,
            # including the extra singleton shock axis inside mean().
            return self.fixed.shifted(name, lead).reshape(values.shape)
        if self.endpoints is None:
            # In a stationary trial the date does not change the trial level.
            return values
        initial, final = self.endpoints
        # Only axis zero is time. In a mean() expression the second axis
        # broadcasts over the idiosyncratic shock grid.
        result = np.empty_like(values)
        if lead == -1:
            result[0], result[1:] = initial[name], values[:-1]
        else:
            result[-1], result[:-1] = final[name], values[1:]
        return result


@dataclass(frozen=True)
class EconomySteadyState(SolutionQuality):
    """Equilibrium levels and signed market and accounting residuals.

    With a types block, distribution is the joint mass over (type, asset, z).
    The policy and value arrays have the same shape. Each row of type_levels
    reports means conditional on that type and its own numerical diagnostics.
    With a labor choice, hours has the consumption shape. Value includes
    hours costs while consumption_value contains only consumption utility.
    """

    levels: pd.Series
    markets: pd.Series
    checks: pd.Series
    distribution: np.ndarray
    consumption: np.ndarray
    savings: np.ndarray
    value: np.ndarray
    stationarity_error: float
    iterations: int
    type_levels: pd.DataFrame = field(default_factory=pd.DataFrame)
    hours: np.ndarray | None = None
    consumption_value: np.ndarray | None = None
    _labor_audit: _LaborAudit | None = field(default=None, repr=False, compare=False, kw_only=True)

    def summary(self) -> str:
        text = f"Stationary equilibrium\n{self.levels.to_string()}"
        if not self.type_levels.empty:
            text += "\nBy household type\n" + self.type_levels.to_string()
        return text


@dataclass(frozen=True)
class EconomyTransition(SolutionQuality):
    """Date-zero announcement, with T policies and T+1 distributions.

    cev_percent is the permanent percentage change in baseline consumption
    equivalent to the reform, conditional on inherited assets and current z.
    welfare_percent compares expected utility before observing the initial state.
    For permanent types this uses population weights on lifetime utilities
    normalized by (1-beta_i). The type axis precedes assets and shocks.
    type_welfare reports conditional shares and ex-ante welfare for each type.
    With endogenous hours the consumption equivalent scales the baseline
    consumption stream holding the baseline hours policy fixed.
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
    type_welfare: pd.DataFrame = field(default_factory=pd.DataFrame)
    hours: np.ndarray | None = None
    welfare_threshold_percent: ClassVar[float] = 1e-4
    _labor_audit: _LaborAudit | None = field(default=None, repr=False, compare=False, kw_only=True)

    def welfare_shares(
        self, *, threshold_percent: float | None = None, household_type: str | None = None
    ) -> dict[str, float]:
        """Return fractions of the initial population gaining, losing or unresolved.

        The default reporting threshold is 0.0001% of baseline consumption.
        Set household_type to condition on a name declared in the types block.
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
        if household_type is not None:
            if household_type not in self.initial.type_levels.index:
                raise ValueError(f"unknown household type {household_type!r}")
            i = self.initial.type_levels.index.get_loc(household_type)
            mu, cev = mu[i] / mu[i].sum(), cev[i]
        return _shares(mu, cev, threshold)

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
        text = (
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
        if not self.type_welfare.empty:
            text += "\nBy household type\n" + self.type_welfare.to_string()
        return text


def _shares(mu, cev, threshold):
    return {
        "winners": float(mu[cev > threshold].sum()),
        "losers": float(mu[cev < -threshold].sum()),
        "unresolved": float(mu[np.abs(cev) <= threshold].sum()),
    }


def _value(m, consumption, savings, continuation=None, *, hours=None):
    """Policy evaluation with the same asset lottery as the distribution."""
    P = build_continuous_transition_matrix(savings, m.assets, m.P, m.efficiency)
    log_c = np.log(consumption.ravel())
    h = 1.0 - m.gamma
    u = log_c if h == 0 else np.expm1(h * log_c) / h
    if hours is not None:
        chi, nu = m.labor
        u -= chi * hours.ravel() ** (1 + nu) / (1 + nu)
    if continuation is None:
        value = spsolve(sparse.eye(P.shape[0], format="csr") - m.beta * P, u)
        if np.max(abs(value - u - m.beta * (P @ value))) > 1e-8:
            raise RuntimeError("policy value fails the Bellman identity")
    else:
        value = u + m.beta * (P @ continuation.ravel())
    if not np.isfinite(value).all():
        raise RuntimeError("nonfinite household value")
    return value.reshape(consumption.shape)


def _cev(m, v, base, consumption_base=None):
    if consumption_base is None:
        consumption_base = base
    return _equivalent(
        m.gamma, (1.0 - m.beta) * (v - base), (1.0 - m.beta) * consumption_base
    )


def _equivalent(gamma, gain, base):
    """Invert a common scaling of consumption given normalized utility gains."""
    h = 1.0 - gamma
    if h != 0:
        gain = np.log1p(h * gain / (1.0 + h * base)) / h
    result = 100 * np.expm1(gain)
    if not np.isfinite(result).all():
        raise RuntimeError("cannot recover consumption-equivalent welfare")
    return result


def _broyden(evaluate, initial, tol, max_iter, market_diagonal):
    """Solve the matched residual system with inverse updates and backtracking."""
    x = initial.ravel().copy()
    raw, data = evaluate(initial)
    diagonal = market_diagonal(data[0][0])
    residual = raw / diagonal
    inverse = np.eye(len(x))
    for it in range(max_iter + 1):
        norm = float(max(np.max(abs(raw)), np.max(abs(residual))))
        if norm <= tol:
            return data, it
        if it == max_iter:
            break
        for direction in (-inverse @ residual, -residual):
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
                step = scale * direction
                try:
                    raw_trial, out = evaluate((x + step).reshape(initial.shape))
                    trial = raw_trial / diagonal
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
        raw, residual, data = raw_trial, trial, out
    raise RuntimeError(f"transition did not converge in {max_iter} steps (market error {norm:.3g})")


@dataclass(frozen=True)
class Economy:
    """Simultaneously clear user-defined markets for one or more CRRA households.

    Unknowns name a vector of current aggregate variables. The model block
    determines prices for each trial vector. Aggregates are mass-weighted
    household expressions. Equilibrium rows are matched to unknowns using
    structural incidence. Independent checks run only after market clearing.
    Inputs and unknowns admit one lead or lag in model equations, markets
    and checks. Values outside the announced path use the corresponding
    initial and terminal steady states.
    The optional stocks block pairs each closing stock with an input
    fixing its stationary target. Its lag is the inherited opening stock.
    In a types block each name maps to (population share, discount factor).
    Assets, risk aversion, prices and the Markov chain are shared across types.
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
    types: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    _asset_expression: str = field(default="", repr=False)
    labor: tuple[float, float] | None = None
    _net_wage: Any = field(default=None, repr=False)
    stock_targets: Mapping[str, str] = field(default_factory=dict)
    calibration: EconomyCalibration | None = field(default=None, kw_only=True, compare=False)

    def jacobian(self, **options):
        """Differentiate w.r.t. inputs. Use pm.load for file parameter derivatives."""
        from .economy_jacobian import economy_jacobian

        return economy_jacobian(self, **options)

    def robustness(
        self, *, grids=None, horizons=None, tolerances=None, upper_bounds=None,
        outcomes=("welfare", "winners", "group_welfare"),
        threshold_percent=EconomyTransition.welfare_threshold_percent,
        stability_pp=0.01, upper_mass_tol=1e-6,
    ):
        """Re-solve the declared reform over a Cartesian set of numerical choices.

        The study holds economic inputs fixed. Grid sizes change only the node
        count in the asset expression. Bounds rescale distances from the borrowing
        limit. Each run re-solves both endpoint equilibria. See RobustnessStudy
        for diagnostics, matched comparisons, plots and exports.
        """
        from .robustness import _study

        return _study(
            self, grids, horizons, tolerances, upper_bounds, outcomes,
            threshold_percent, stability_pp, upper_mass_tol,
        )

    @property
    def beta(self) -> float:
        """The common discount factor of a model without an explicit types block."""
        if self.types:
            raise ValueError("discount factors are specified by type. Read model.types instead")
        return self.parameters["beta"]

    def _check_stationary_rate(self, r):
        for name, (_, beta) in self._composition.items():
            if beta * (1 + r) >= 1:
                raise ValueError(
                    f"{name} stationary trial requires beta*(1+r)<1. Check the unknowns block"
                )

    @property
    def _composition(self):
        return self.types or {"household": (1.0, self.beta)}

    def _households(self):
        # Each household can use the existing EGM, audit and value operators.
        if not self.types:
            return (self,)
        return tuple(
            replace(self, parameters={**self.parameters, "beta": beta}, types={})
            for _, beta in self.types.values()
        )

    @property
    def _weights(self):
        return np.array([share for share, _ in self._composition.values()])

    def _public(self, x):
        # Internally the type axis is always immediately before (assets, shocks).
        return x if self.types else x.squeeze(axis=-3)

    def _typed(self, x):
        return x if self.types else x[None]

    def _indicators(self, ndim):
        for i, name in enumerate(self.types):
            mask = (np.arange(len(self.types)) == i).astype(float)
            yield name, mask.reshape((1, -1) + (1,) * (ndim - 2))

    def market_structure(self) -> pd.DataFrame:
        """Describe market rows in unknown order without solving the model.

        direct lists unknowns appearing on either side, including dated
        references. dependencies also follows definitions and the household
        solution. sign multiplies left minus right in the residual vector.
        The structural rank in attrs counts matched rows. Numerical rank
        is checked separately at the stationary trial prices.
        """
        columns = ("name", "line", "equation", "direct", "dependencies", "sign")
        table = pd.DataFrame(
            [{k: getattr(row, k) for k in columns} for row in self._targets.values()],
            index=pd.Index(self.unknowns, name="unknown"),
        )
        table.attrs["structural_rank"] = len(table)
        return table

    def explain(self) -> str:
        """Show the economic coupling without running a solver."""
        description = "".join(
            f"Type {name}: share={share:g}, beta={beta:g}\n"
            for name, (share, beta) in self.types.items()
        )
        if self.labor:
            chi, nu = self.labor
            description += f"Endogenous hours in [0,1], chi={chi:g}, inverse Frisch={nu:g}\n"
        if self.calibration is not None:
            description += self.calibration.summary() + "\n"
        for stock, target in self.stock_targets.items():
            description += f"Opening stock {stock}(-1), stationary target {stock} = {target}\n"
        return (
            f"{description}Saving by EGM on {len(self.assets)} asset and {len(self.efficiency)} shock states\n"
            f"Inputs: {', '.join(self.inputs)}\nPrices and quantities: {', '.join(self._macro)}\n"
            f"Household aggregates: {', '.join(self._aggregates)}\n"
            f"Markets (structural rank {len(self._targets)}/{len(self.unknowns)}):\n"
            f"{self._equations}\nIndependent checks: {', '.join(self._checks)}\n"
            f"Transition periods: {self.periods}"
        )

    def _schedule(self, periods, paths, terminal):
        if not isinstance(paths, Mapping) or not isinstance(terminal, Mapping):
            raise ModelSpecError("paths and terminal must map input names to levels")
        T = _count(_number(periods, "periods"))
        if (
            T * len(self.unknowns) > 2000
            or (T + 1) * max(1, len(self.types)) * len(self.assets) * len(self.efficiency)
            > 3_000_000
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

    def _market_diagonal(self, env):
        """Precondition each signed equation in units of its matched unknown.

        Recompute definitions, fixing the household moments and all leads and
        lags. A ratio, a change of units or a reversed equality can change
        both the size and sign of the initial Broyden step. The original
        residuals remain available for diagnostics and differentiation.
        """
        diagonal = []
        for name, row in self._targets.items():
            center = env[name]
            h = 1e-5 * np.maximum(1.0, abs(center))
            trial = _AggregateValues(env, env.endpoints, fixed=env)
            try:
                trial[name] = center + h
                self._definitions(trial, center.shape)
                above = row(trial)
                trial[name] = center - h
                self._definitions(trial, center.shape)
                below = row(trial)
                with np.errstate(all="ignore"):
                    diff = (above - below) / (2 * h)
                # Retain unit scale for purely indirect household effects
                # and avoid introducing roundoff in a unit-coefficient row.
                use = np.isfinite(diff) & (diff != 0) & (abs(diff - 1) > 1e-8)
                slope = np.where(use, diff, 1.)
            except (ArithmeticError, ValueError):
                # The first trial can be at the edge of a valid domain.
                slope = np.ones_like(center, dtype=float)
            diagonal.append(slope)
        return np.column_stack(diagonal).ravel()

    def _definitions(self, env, shape):
        dist = markov_stationary_gth(self.P)

        def by_shock(fn):
            scope = _AggregateValues(
                {k: v[..., None] for k, v in env.items()}, env.endpoints, fixed=env.fixed
            )
            scope["z"] = self.efficiency[None, :]
            return np.broadcast_to(fn(scope), (*shape, len(dist)))

        for name, (mean, fn) in self._macro.items():
            env[name] = by_shock(fn) @ dist if mean else np.broadcast_to(fn(env), shape)

    def _prices(self, unknowns, inputs, *, endpoints=None):
        # Axis zero is always time. The optional second axis separates
        # simultaneous price trials, including their lag and lead references.
        shape = unknowns.shape[:-1]
        env = _AggregateValues(
            {k: np.broadcast_to(v, shape) for k, v in {**self.parameters, **inputs}.items()},
            endpoints,
        )
        env.update(zip(self.unknowns, np.moveaxis(unknowns, -1, 0)))
        self._definitions(env, shape)
        scope = {k: v[..., None, None] for k, v in env.items()}
        scope["z"] = self.efficiency[None, None, :]
        scope.update(self._indicators(3))
        income = np.broadcast_to(self._income(scope), (*shape, max(1, len(self.types)), len(self.efficiency)))
        resources = income + env["r"][..., None, None] * self.assets[0]
        if self.labor:
            wage = np.broadcast_to(self._net_wage(scope), income.shape)
            if np.any(wage <= 0):
                raise ValueError("endogenous labor requires a strictly positive net wage")
            resources = resources + wage
        if np.any(env["r"] <= -1) or np.min(resources) <= 1.0e-10:
            raise ValueError("infeasible income or gross return at borrowing limit")
        return env, (income, wage) if self.labor else income

    def _aggregate_scope(self, env, income, c, s, hours=None, wage=None):
        scope = {k: v[:, None, None, None] for k, v in env.items()}
        scope.update(
            a=self.assets[None, None, :, None],
            z=self.efficiency[None, None, None, :],
            c=c,
            income=income[:, :, None, :],
        )
        if hours is not None:
            scope.update(hours=hours, net_wage=wage[:, :, None, :], transfer=scope["income"])
            scope["income"] = scope["net_wage"] * hours + scope["transfer"]
        scope.update(self._indicators(4))
        scope["a(+1)"] = s
        return scope

    def _clear(self, env, income, mu, c, s, hours=None, wage=None):
        scope = self._aggregate_scope(env, income, c, s, hours, wage)
        for name, fn in self._aggregates.items():
            env[name] = np.sum(mu * fn(scope), axis=(1, 2, 3))
        errors = np.column_stack([row(env) for row in self._targets.values()])
        if not np.isfinite(errors).all():
            raise ValueError("nonfinite market residual")
        return errors.ravel(), (env, errors, mu, c, s, hours, wage, income)

    def _report(self, data, continuation=None):
        env, errors, mu, c, s, hours, wage, income = data
        T = len(c)
        index = pd.RangeIndex(T, name="date")
        markets = pd.DataFrame(errors, index=index, columns=list(self.unknowns))
        checks = pd.DataFrame(
            {k: np.broadcast_to(f(env), (T,)) for k, f in self._checks.items()}, index=index
        )
        values = pd.DataFrame(
            {k: v for k, v in env.items() if k not in self.parameters}, index=index
        )
        if hours is not None:
            values["budget_error"], values["hours_error"] = labor_errors(
                self, c, s, hours, env["r"], wage, income
            )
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
        self._check_mass(mu)
        end_c, end_r = (
            (c[0], env["r"][0])
            if continuation is None
            else (self._typed(continuation.consumption), continuation.levels["r"])
        )
        households = self._households()
        weights = self._weights
        names = list(self._composition)
        audit = np.empty((T, len(households), 3))
        for t in range(T):
            for i, hh in enumerate(households):
                try:
                    audit[t, i] = _audit(
                        hh,
                        mu[t, i] / weights[i],
                        c[t, i],
                        s[t, i],
                        c[t + 1, i] if t + 1 < T else end_c[i],
                        env["r"][t + 1] if t + 1 < T else end_r,
                    )
                except RuntimeError as exc:
                    name = f" {names[i]}" if self.types else ""
                    raise RuntimeError(f"household{name} at date {t}: {exc}") from exc
        values["constrained_share"] = audit[:, :, 0] @ weights
        values["euler_max"] = audit[:, :, 1].max(axis=1)
        values["euler_mean"] = audit[:, :, 2] @ weights
        return values, markets, checks, audit

    def _check_mass(self, mu):
        relative = mu.sum(axis=(2, 3)) / self._weights
        if not np.isfinite(mu).all() or mu.min() < 0 or np.max(abs(relative - 1.0)) > 1e-10:
            raise RuntimeError("household distribution lost mass")

    def _stationary_trial(self, x, levels):
        """Evaluate all market residuals at a common trial price vector."""
        households, weights = self._households(), self._weights
        env, y = self._prices(x[None, :], levels)
        wage = None
        if self.labor:
            y, wage = y
        r = env["r"][0]
        self._check_stationary_rate(r)
        # Separate invariant laws are essential. A chain that includes
        # permanent type as a state has multiple closed classes.
        shape = (1, len(households), len(self.assets), len(self.efficiency))
        mu, c, s = np.empty(shape), np.empty(shape), np.empty(shape)
        hours = np.empty(shape) if self.labor else None
        errors = np.empty(len(households))
        for i, hh in enumerate(households):
            if hours is not None:
                c[0, i], s[0, i], hours[0, i] = stationary_labor(hh, y[0, i], wage[0, i], 1 + r)
            else:
                sol = solve_egm(
                    self.assets,
                    self.efficiency,
                    y[0, i],
                    self.P,
                    beta=hh.beta,
                    r=r,
                    gamma=self.gamma,
                    tol=self.egm_tol,
                    max_iter=self.egm_max_iter,
                )
                c[0, i], s[0, i] = sol.c, sol.aprime
            law, errors[i] = _invariant(hh, s[0, i])
            mu[0, i] = weights[i] * law
        residual, data = self._clear(env, y, mu, c, s, hours, wage)
        return residual, data, errors

    def steady_state(self, *, inputs: Mapping[str, float] | None = None) -> EconomySteadyState:
        """Clear the stationary markets with optional input level overrides."""
        _, levels = self._schedule(1, {}, {} if inputs is None else inputs)

        households, weights = self._households(), self._weights

        def evaluate(x):
            return self._stationary_trial(x, levels)

        # A full Newton step can cross beta*(1+r)=1 even from a feasible
        # starting guess. Backtrack on the actual equilibrium residuals.
        x = np.array(list(self.unknowns.values()))
        f, data, error = evaluate(x)
        diagonal = self._market_diagonal(data[0])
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
            jac /= diagonal[:, None]
            rank = np.linalg.matrix_rank(jac)
            if rank < len(x):
                raise RuntimeError(
                    f"rank-deficient stationary markets. Numerical rank {rank}/{len(x)} at "
                    f"the trial prices despite full structural rank. Check redundant equations "
                    f"and calibration.\n{self._equations}"
                )
            if max(max(abs(f)), max(abs(f / diagonal))) <= self.tol * 0.1:
                break
            if iteration == self.max_iter:
                raise RuntimeError(f"stationary markets failed to clear (error {max(abs(f)):.3g})")
            step = np.linalg.solve(jac, -f / diagonal)
            for i in range(16):
                trial = x + step / (2**i)
                try:
                    candidate = evaluate(trial)
                except (RuntimeError, ValueError):
                    continue
                if np.linalg.norm(candidate[0] / diagonal) < np.linalg.norm(f / diagonal):
                    f, data, error = candidate
                    x = trial
                    break
            else:
                raise RuntimeError(
                    "stationary markets stalled. Check initial guesses and equations"
                )
        path, markets, checks, audit = self._report(data)
        # These are restrictions on the solved endpoints. Individual Newton
        # trials and derivatives of the market equations must remain free.
        for stock, target in self.stock_targets.items():
            gap = path[stock].iat[0] - levels[target]
            if abs(gap) > self.tol:
                raise RuntimeError(
                    f"stationary stock {stock} misses {target} by {gap:.4g}. "
                    "Check the stationary policy and input levels"
                )
        _, _, mu, c, s, hours, wage, transfer = data
        value = np.stack([_value(hh, c[0, i], s[0, i]) for i, hh in enumerate(households)])
        consumption_value = None
        if hours is not None:
            consumption_value = self._public(value)
            value = np.stack([
                _value(hh, c[0, i], s[0, i], hours=hours[0, i])
                for i, hh in enumerate(households)
            ])
        levels_by_type = pd.DataFrame()
        if self.types:
            levels_by_type = pd.DataFrame(
                dict(
                    share=weights,
                    beta=[hh.beta for hh in households],
                    assets=(mu[0] * self.assets[:, None]).sum((1, 2)) / weights,
                    consumption=(mu[0] * c[0]).sum((1, 2)) / weights,
                    constrained_share=audit[0, :, 0],
                    euler_max=audit[0, :, 1],
                    euler_mean=audit[0, :, 2],
                    stationarity_error=error,
                ),
                index=pd.Index(list(self.types), name="type"),
            )
            if hours is not None:
                levels_by_type["hours"] = (mu[0] * hours[0]).sum((1, 2)) / weights
        return EconomySteadyState(
            path.iloc[0],
            markets.iloc[0],
            checks.iloc[0],
            self._public(mu[0]),
            self._public(c[0]),
            self._public(s[0]),
            self._public(value),
            float(max(error)),
            iteration,
            levels_by_type,
            self._public(hours[0]) if hours is not None else None,
            consumption_value,
            _labor_audit=_LaborAudit.capture(
                self, hours[0] if hours is not None else None, wage, transfer
            ),
        )

    def solve(self) -> EconomySteadyState | EconomyTransition:
        """Use the transition if declared, otherwise solve stationary markets."""
        if not self.periods:
            return self.steady_state()
        return self.transition(periods=self.periods, paths=self.paths, terminal=self.terminal)

    def _backward(self, env, y, final):
        """Household decisions at announced prices, with a fixed continuation."""
        T, a, z, P = len(env["r"]), self.assets, self.efficiency, self.P
        households = self._households()
        shape = (len(households), len(a), len(z))
        terminal_c = self._typed(final.consumption)
        wage = None
        if self.labor:
            y, wage = y
        c = np.empty((T, *shape))
        hours = np.empty_like(c) if self.labor else None
        s = np.empty_like(c)
        for i, hh in enumerate(households):
            nxt, rate = terminal_c[i], final.levels["r"]
            for t in reversed(range(T)):
                gross = 1 + env["r"][t]
                rhs = hh.beta * (1 + rate) * (nxt ** (-self.gamma) @ P.T)
                if hours is not None:
                    c[t, i], s[t, i], hours[t, i] = labor_step(
                        hh, y[t, i], wage[t, i], gross, rhs
                    )
                else:
                    cash = gross * a[:, None] + y[t, i]
                    spending = egm_step(rhs, a, y[t, i], gross, lambda u: u ** (-1.0 / self.gamma))
                    s[t, i] = np.clip(cash - spending, a[0], a[-1])
                    c[t, i] = cash - s[t, i]
                nxt, rate = c[t, i], env["r"][t]
        return y, c, s, hours, wage

    def _transition_trial(self, x, schedule, initial, final):
        """Evaluate a sequence of prices, with fixed initial and terminal laws."""
        T, a, P = len(x), self.assets, self.P
        env, y = self._prices(x, schedule, endpoints=(initial.levels, final.levels))
        y, c, s, hours, wage = self._backward(env, y, final)
        shape = c.shape[1:]
        mu = np.empty((T + 1, *shape))
        mu[0] = self._typed(initial.distribution)
        for i in range(len(self._composition)):
            for t in range(T):
                mu[t + 1, i] = lottery_push(mu[t, i], s[t, i], a, P)
        residual, data = self._clear(env, y, mu[:-1], c, s, hours, wage)
        return residual, (data, mu)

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
        a = self.assets
        households, weights = self._households(), self._weights

        def evaluate(x):
            return self._transition_trial(x, schedule, initial, final)

        start = initial.levels[list(self.unknowns)].to_numpy()
        guess = np.tile(start, (T, 1))
        timed = any(getattr(fn, "_uses_timing", False) for fn in self._targets.values())
        timed |= any(getattr(fn, "_uses_timing", False) for _, fn in self._macro.values())
        if self.labor or timed:
            # With flexible labor or intertemporal market rules, a permanent
            # change can move prices and quantities together. Start future
            # dates at their joint terminal levels. The solve frees all dates.
            guess[1:] = final.levels[list(self.unknowns)].to_numpy()
        (data, mu), it = _broyden(
            evaluate, guess, self.tol * 0.1, self.max_iter, self._market_diagonal
        )
        path, markets, checks, audit = self._report(data, final)
        # The last closing stock is inherited by the terminal economy. The
        # household asset gap alone cannot tell public bonds from capital.
        for stock in self.stock_targets:
            gap = path[stock].iat[-1] - final.levels[stock]
            if abs(gap) > self.tail_tol:
                raise RuntimeError(
                    f"terminal stock {stock} misses its stationary level by {gap:.4g}. "
                    "Increase periods or check the policy rule"
                )
        self._check_mass(mu[-1:])
        difference = mu[-1] - self._typed(final.distribution)
        tv = float(0.5 * np.sum(abs(difference)))
        gap = abs(float(np.sum(difference * a[:, None])))
        # A small type's failure to reach its terminal law must not disappear
        # behind population weights or offsetting movements in other types.
        type_tv = 0.5 * np.sum(abs(difference), axis=(1, 2)) / weights
        type_gap = abs(np.sum(difference * a[:, None], axis=(1, 2))) / weights
        for i, name in enumerate(self._composition):
            if (
                not np.isfinite(type_gap[i] + type_tv[i])
                or max(type_tv[i], type_gap[i]) > self.tail_tol
            ):
                raise RuntimeError(
                    f"terminal mismatch for {name} (assets {type_gap[i]:.3g}, "
                    f"total variation {type_tv[i]:.3g}). Increase periods"
                )
        _, _, _, c, s, hours, wage, transfer = data
        base, end_v = self._typed(initial.value), self._typed(final.value)
        base_c = (base if initial.consumption_value is None
                  else self._typed(initial.consumption_value))
        cev = np.empty_like(base)
        rows = []
        gain = baseline = 0.0
        for i, hh in enumerate(households):
            v = end_v[i]
            for t in reversed(range(T)):
                n = hours[t, i] if hours is not None else None
                v = _value(hh, c[t, i], s[t, i], v, hours=n)
            cev[i] = _cev(hh, v, base[i], base_c[i])
            new = np.sum(mu[0, i] * v)
            old = np.sum(mu[0, i] * base[i])
            old_c = np.sum(mu[0, i] * base_c[i])
            baseline += (1 - hh.beta) * old_c
            gain += (1 - hh.beta) * (new - old)
            if self.types:
                shares = _shares(
                    mu[0, i] / weights[i], cev[i], EconomyTransition.welfare_threshold_percent
                )
                rows.append(
                    dict(
                        share=weights[i],
                        beta=hh.beta,
                        welfare_percent=float(_cev(
                            hh, new / weights[i], old / weights[i], old_c / weights[i]
                        )),
                        **shares,
                        euler_max=audit[:, i, 1].max(),
                        terminal_asset_gap=type_gap[i],
                        terminal_total_variation=type_tv[i],
                    )
                )
        welfare = float(_equivalent(self.gamma, gain, baseline))
        by_type = pd.DataFrame(rows, index=pd.Index(list(self.types), name="type"))
        return EconomyTransition(
            initial,
            final,
            path,
            markets,
            checks,
            self._public(mu),
            self._public(c),
            self._public(s),
            self._public(cev),
            welfare,
            tv,
            gap,
            it,
            by_type,
            self._public(hours) if hours is not None else None,
            _labor_audit=_LaborAudit.capture(self, hours, wage, transfer),
        )


def load_economy(source: str | Path, *, params: Mapping[str, Any] | None = None) -> Economy:
    """Read named markets, checks and paths. An optional targets block fits
    parameters jointly with the initial stationary markets. Pass all target
    parameters in params to fix them and report discrepancies without refitting.
    """
    return read_economy(source, params)


def solve_economy(
    source: str | Path, *, params: Mapping[str, Any] | None = None
) -> EconomySteadyState | EconomyTransition:
    """Compile and solve a coupled economy from its text or file."""
    return solve_spec(load_economy(source, params=params))
