"""Paired experiments on a solved Dynare model and its recursive companion."""

from __future__ import annotations

from puremacro._quality import SolutionQuality

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from ._policy_reporting import _PolicyReport
from .global_solution import Policy, _positive, _vector, audit_policy
from .local_global import LocalGlobalResult
from .pruning import PrunedDSGESolution
from .recursive_mod import _RecursiveProblem

__all__ = ["LocalGlobalPaths", "simulate_local_global"]


@dataclass(frozen=True)
class LocalGlobalPaths(_PolicyReport, SolutionQuality):
    """Two innovation paths, evaluated from the same inherited levels.

    Levels and responses use the original nonlinear identities for each
    policy, in normalized end-of-period timing. Select one method with
    levels.loc["global"], for example. Diagnostics, states, residuals and
    constraints add an outer scenario index ("shock" or "baseline").
    Linear and pruned IRFs instead perturb every endogenous variable.
    """

    innovations: pd.DataFrame
    baseline_innovations: pd.DataFrame
    initial_lags: pd.Series
    levels: pd.DataFrame
    baseline: pd.DataFrame
    states: pd.DataFrame
    diagnostics: pd.DataFrame
    residuals: pd.DataFrame
    kkt_residuals: pd.DataFrame
    constraints: pd.DataFrame
    linear_irf: pd.DataFrame
    pruned_irf: pd.DataFrame | None
    source_passed: bool
    audit_tol: float
    binding_tol: float

    @property
    def responses(self) -> pd.DataFrame:
        """Shock minus baseline, using each policy's own simulated baseline."""
        return self.levels - self.baseline

    @property
    def binding_dates(self) -> pd.DataFrame:
        """Controls at a box endpoint, excluding violations."""
        c = self.constraints
        return c.loc[c.at_lower | c.at_upper].copy()

    @property
    def passed(self) -> bool:
        """Require independent solve acceptance and accurate global paths in both runs."""
        return bool(
            self.source_passed and self.diagnostics.xs("global", level="method").passed.all()
        )

    @property
    def summary_frame(self) -> pd.DataFrame:
        """Counts and maxima by scenario and method, including incomplete paths."""
        rows = []
        for (scenario, method), group in self.diagnostics.groupby(
            level=["scenario", "method"], sort=False
        ):
            d = group.droplevel(["scenario", "method"])
            outside = d.state_observed & ~d.state_inside
            failed = d.index[~d.passed]
            rows.append(
                dict(
                    scenario=scenario,
                    method=method,
                    passed=bool(d.passed.all()),
                    evaluated=int(d.evaluated.sum()),
                    failed_dates=len(failed),
                    first_failure=failed[0] if len(failed) else None,
                    first_exit=d.index[outside][0] if outside.any() else None,
                    outside_dates=int(outside.sum()),
                    infeasible_dates=int((d.evaluated & ~d.feasible).sum()),
                    future_infeasible_dates=int((d.evaluated & ~d.future_feasible).sum()),
                    binding_dates=int(d.binding.sum()),
                    max_violation=d.bound_violation.max(),
                    max_scaled_residual=d.max_scaled_residual.max(),
                    max_kkt_residual=d.max_kkt_residual.max(),
                    max_exit_mass=d.next_state_outside_mass.max(),
                )
            )
        return pd.DataFrame(rows).set_index(["scenario", "method"])

    def accuracy_report(self) -> pd.DataFrame:
        """Return an independent per-scenario and per-method accuracy table."""
        return self.summary_frame.copy()

    def to_frame(self) -> pd.DataFrame:
        return self.summary_frame

    def summary(self) -> str:
        return (
            f"Source passed {self.source_passed}, global experiment passed {self.passed}\n"
            + self.summary_frame.to_string()
        )

    def plot(
        self,
        variables: str | Sequence[str] | None = None,
        *,
        scenario: str = "shock",
        figsize: tuple[float, float] | None = None,
    ):
        """Plot policy levels or responses by variable, returning a Matplotlib figure."""
        import matplotlib.pyplot as plt

        if scenario not in ("shock", "baseline", "response"):
            raise ValueError("scenario must be shock, baseline or response")
        values = (
            self.responses
            if scenario == "response"
            else (self.levels if scenario == "shock" else self.baseline)
        )
        names = (
            [variables]
            if isinstance(variables, str)
            else list(values.columns if variables is None else variables)
        )
        if not names or not set(names) <= set(values.columns):
            raise ValueError(f"Choose variables from {list(values.columns)}")
        fig, axes = plt.subplots(
            len(names),
            1,
            sharex=True,
            squeeze=False,
            figsize=figsize or (8, 1.9 * len(names) + 1.5),
            layout="constrained",
        )
        dates = self.innovations.index
        ticks = np.linspace(0, len(dates) - 1, min(8, len(dates)), dtype=int)
        labels = {"local_1": "First order", "local_2": "Second order", "global": "Global"}
        styles = {
            "local_1": ("#a64b19", "--"),
            "local_2": ("#5953a0", ":"),
            "global": ("#006d66", "-"),
        }
        for name, ax in zip(names, axes[:, 0]):
            if scenario == "response":
                ax.axhline(0.0, color="#9098a1", lw=0.8)
            for method, frame in values.groupby(level="method", sort=False):
                color, style = styles[method]
                ax.plot(
                    frame[name].to_numpy(),
                    label=labels[method],
                    color=color,
                    ls=style,
                    lw=2.0,
                    marker="." if method == "global" else None,
                )
            ax.set_ylabel(name)
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["right", "top"]].set_visible(False)
        axes[-1, 0].set_xticks(ticks, [str(dates[t]) for t in ticks])
        axes[-1, 0].set_xlabel("Date")
        axes[0, 0].legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
        return fig

    def plot_irfs(self, variables: str | Sequence[str] | None = None, **kwargs: Any):
        """Plot paired policy responses using the original identities."""
        return self.plot(variables, scenario="response", **kwargs)

    def plot_constraints(self, control: str, *, scenario: str = "shock", **kwargs: Any):
        """Mark binding and violated bounds on a level plot for one control."""
        if scenario not in ("shock", "baseline"):
            raise ValueError("Bound comparisons require shock or baseline levels")
        if control not in self.constraints.index.get_level_values("control"):
            raise ValueError(f"{control!r} has no declared bounds")
        fig = self.plot(control, scenario=scenario, **kwargs)
        ax = fig.axes[0]
        rows = self.constraints.xs((scenario, control), level=("scenario", "control"))
        # Keep the data scale when a second bound lies far from all decisions.
        limits = ax.get_ylim()
        for key in ("lower", "upper"):
            bound = rows[key].dropna()
            if len(bound) and np.isfinite(bound.iloc[0]):
                ax.axhline(bound.iloc[0], ls="--", color="#607180", lw=1)
        for flag, label, symbol, color in (
            (rows.at_lower | rows.at_upper, "At bound", "o", "#006d66"),
            (rows.violation > 1.0e-10, "Violation", "x", "#b91c1c"),
        ):
            if flag.any():
                i = self.innovations.index.get_indexer(rows.index.get_level_values("date")[flag])
                ax.scatter(i, rows.value[flag], marker=symbol, color=color, label=label, zorder=5)
        ax.set_ylim(limits)
        ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
        return fig


def _innovations(
    data: Any, names: tuple[str, ...], label: str, dates: pd.Index | None = None
) -> pd.DataFrame:
    if isinstance(data, pd.Series):
        if len(names) != 1 or data.name not in (None, names[0]):
            raise ValueError(f"{label} must match source shock order {names}")
        data = data.to_frame(name=names[0])
    if isinstance(data, pd.DataFrame):
        if tuple(data.columns) != names:
            raise ValueError(f"{label} columns must follow source shock order {names}")
        idx = data.index
        if (
            isinstance(idx, pd.MultiIndex)
            or idx.dtype == bool
            or idx.hasnans
            or not idx.is_unique
            or not idx.is_monotonic_increasing
        ):
            raise ValueError(f"{label} dates must be unique, complete and increasing")
        if dates is not None and not idx.equals(dates):
            raise ValueError("baseline dates must match innovation dates")
        dates = idx.copy()
    array = np.asarray(data)
    if array.ndim == 1 and len(names) == 1:
        array = array[:, None]
    if (
        array.ndim != 2
        or array.shape[1] != len(names)
        or not len(array)
        or array.dtype.kind not in "fiu"
        or not np.isfinite(array).all()
    ):
        raise ValueError(
            f"{label} must be a nonempty finite numeric matrix with {len(names)} columns"
        )
    if dates is None:
        dates = pd.RangeIndex(len(array))
    if len(dates) != len(array):
        raise ValueError("baseline and innovations must cover the same number of dates")
    return pd.DataFrame(array.astype(float), index=dates.rename("date"), columns=names)


def _references(
    result: LocalGlobalResult, shock: pd.DataFrame, baseline: pd.DataFrame, initial: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Conventional local responses in normalized timing, without identity substitution."""
    local = result.local_solution
    linear = local.first_order if isinstance(local, PrunedDSGESolution) else local
    if linear is None:
        raise ValueError("Missing underlying first-order solution")
    # Initial deviations cancel in the linear difference. Set them explicitly
    # to prevent a histval declaration from affecting the experiment.
    irf = linear.simulate(
        periods=len(shock),
        burn=0,
        shocks=(shock - baseline).to_numpy(),
        initial_state=np.zeros(len(initial)),
    )
    irf.index = shock.index
    irf = irf.loc[:, list(linear.variables)]
    if not isinstance(local, PrunedDSGESolution):
        return irf, None
    names = list(local.state_names)
    if local.steady_state is None:
        raise ValueError("Missing second-order steady state")
    x0 = (initial.loc[names] - local.steady_state.loc[names]).to_numpy()

    def pruned(eps: pd.DataFrame) -> pd.DataFrame:
        # The entire inherited deviation is first order. Higher-order
        # corrections never enter the quadratic terms of the next date.
        x1, x2, y1, y2 = local._pruned_path(eps.to_numpy(), sigma=1.0, x0=x0)
        return pd.DataFrame(
            np.hstack([x1 + x2, y1 + y2]),
            index=eps.index,
            columns=names + list(local.control_names),
        )

    return irf, (pruned(shock) - pruned(baseline)).loc[:, irf.columns]


def _replay(
    problem: _RecursiveProblem,
    policy: Policy,
    method: str,
    eps: pd.DataFrame,
    initial: pd.Series,
    audit_tol: float,
    binding_tol: float,
) -> dict[str, pd.DataFrame]:
    """Advance this method's own lags. Never extrapolate a realized global decision."""
    dates = eps.index
    levels = np.full((len(eps), len(problem.variables)), np.nan)
    states = np.full((len(eps), problem.n_states), np.nan)
    lags = initial.to_dict()
    messages = ["stopped at an earlier date"] * len(eps)
    observed = np.zeros(len(eps), dtype=bool)
    inside = np.zeros(len(eps), dtype=bool)
    controls = np.full((len(eps), problem.n_controls), np.nan)
    n = 0
    for i, innovation in enumerate(eps.to_numpy()):
        try:
            state = _vector(problem.observe(lags, innovation), problem.n_states, "observed state")
            states[i] = state
            observed[i] = True
            inside[i] = bool(problem.contains(state)[0])
            if method == "global" and not inside[i]:
                raise ValueError("realized state outside the global policy domain")
            choice = _vector(policy(state), problem.n_controls, "control")
            lags = problem.reconstruct(state, choice)
            levels[i] = [lags[name] for name in problem.variables]
            controls[i] = choice
            messages[i] = ""
            n += 1
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            messages[i] = f"{type(exc).__name__}: {exc}"
            break

    # Audit the realized states with the full conditional shock rule, not
    # tomorrow's realized innovation. Permit hypothetical extrapolation only
    # to report exit mass. The audit will fail whenever it is positive.
    d = pd.DataFrame(
        dict(
            state_observed=observed,
            state_inside=inside,
            evaluated=np.arange(len(eps)) < n,
            passed=False,
            feasible=False,
            future_feasible=False,
            binding=False,
            bound_violation=np.nan,
            max_scaled_residual=np.nan,
            max_kkt_residual=np.nan,
            next_state_outside_mass=np.nan,
            failure=messages,
        ),
        index=dates,
    )
    residuals = pd.DataFrame(np.nan, index=dates, columns=problem.equation_names)
    kkt = residuals.copy()
    if n:
        audit = audit_policy(problem, policy, states[:n], tol=audit_tol, require_domain=True)
        residuals.iloc[:n] = audit.residuals.to_numpy()
        kkt.iloc[:n] = audit.kkt_residuals.to_numpy()
        for key, column in audit.diagnostics.items():
            d.loc[dates[:n], key] = column.to_numpy()

    # The companion grammar only permits constant numeric box bounds. Keep
    # feasibility independent of the (possibly much looser) residual tolerance.
    lo, hi = problem.bounds(np.mean(problem.domain, axis=1))
    violation = np.maximum(np.maximum(lo - controls, controls - hi), 0.0)
    d["bound_violation"] = violation.max(axis=1)
    d["feasible"] &= d.bound_violation <= 1.0e-10
    d["passed"] &= d.feasible
    bounded = np.isfinite(lo) | np.isfinite(hi)
    index = pd.MultiIndex.from_product(
        [dates, np.asarray(problem.control_names)[bounded]], names=["date", "control"]
    )
    at_lower = (violation <= 1.0e-10) & (np.abs(controls - lo) <= binding_tol)
    at_upper = (violation <= 1.0e-10) & (np.abs(controls - hi) <= binding_tol)
    d["binding"] = (at_lower | at_upper).any(axis=1)
    constraints = pd.DataFrame(
        dict(
            value=controls[:, bounded].ravel(),
            lower=np.tile(lo[bounded], len(eps)),
            upper=np.tile(hi[bounded], len(eps)),
            at_lower=at_lower[:, bounded].ravel(),
            at_upper=at_upper[:, bounded].ravel(),
            violation=violation[:, bounded].ravel(),
        ),
        index=index,
    )
    return dict(
        levels=pd.DataFrame(levels, index=dates, columns=problem.variables),
        states=pd.DataFrame(states, index=dates, columns=problem.state_names),
        diagnostics=d,
        residuals=residuals,
        kkt_residuals=kkt,
        constraints=constraints,
    )


def simulate_local_global(
    result: LocalGlobalResult,
    innovations: Any,
    *,
    baseline: Any = None,
    initial_lags: Mapping[str, float] | pd.Series | None = None,
    audit_tol: float | None = None,
    binding_tol: float = 1e-8,
    strict: bool = False,
) -> LocalGlobalPaths:
    """Replay common dated innovations on each solved policy, then subtract its baseline.

    Supply one row of innovations per period in source shock order, in model
    units. For a single shock a vector also works. DataFrame columns and dates
    are checked. The baseline defaults to zero shocks. Set inherited levels
    before row zero with initial_lags, using variable names without date
    suffixes. Unspecified lags default to their deterministic steady states.

    Each path reconstructs source identities and updates its own lagged levels.
    A global domain exit stops that run. A local infeasible choice remains
    visible while the equations can be evaluated. Audit failures, incomplete
    dates and violations are retained in the diagnostics. The expected-equation
    tolerance defaults to the independent solve tolerance. The binding tolerance
    measures distance to a box endpoint and never relaxes feasibility.

    With strict=True, a failed initial solve audit or either global path failing
    raises. Local failures remain evidence for comparison. These are conditional
    scenarios, with no averaging over random future draws.
    """
    if not isinstance(result, LocalGlobalResult) or not isinstance(
        result.audit_problem, _RecursiveProblem
    ):
        raise TypeError("result must come from solve_local_global")
    if not isinstance(strict, bool):
        raise ValueError("strict must be boolean")
    tolerance = (
        result.global_audit.tolerance if audit_tol is None else _positive(audit_tol, "audit_tol")
    )
    binding_tol = _positive(binding_tol, "binding_tol")
    problem = result.audit_problem
    lo, hi = problem.bounds(np.mean(problem.domain, axis=1))
    if np.any(2 * binding_tol >= hi - lo):
        raise ValueError("binding_tol must be less than half the width of every control interval")
    dr = result.local_solution.decision_rules()
    names = tuple(dr.shock_names)
    shock = _innovations(innovations, names, "innovations")
    if baseline is None:
        baseline = np.zeros(shock.shape)
    base = _innovations(baseline, names, "baseline", shock.index)
    initial = dr.ys.loc[list(dr.state_variables)].copy()
    if isinstance(initial_lags, pd.Series):
        if not initial_lags.index.is_unique:
            raise ValueError("initial_lags labels must be unique")
        initial_lags = initial_lags.to_dict()
    if initial_lags is not None:
        if not isinstance(initial_lags, Mapping):
            raise ValueError("initial_lags must map lagged variable names to levels")
        for name, value in initial_lags.items():
            if name not in initial.index:
                raise ValueError(f"Unknown initial lag {name!r}. Choose from {list(initial.index)}")
            if (
                np.ndim(value)
                or np.asarray(value).dtype.kind not in "fiu"
                or not np.isfinite(value)
            ):
                raise ValueError(f"initial_lags[{name!r}] must be a finite number")
            initial.loc[name] = float(value)

    policies: dict[str, Policy] = {"local_1": result.first_order_policy}
    if result.local_policy.order == 2:
        policies["local_2"] = result.local_policy
    # The replay enforces realized domain membership before evaluation.
    policies["global"] = replace(result.global_solution.policy, extrapolation="allow")
    runs = {
        (scenario, method): _replay(problem, policy, method, eps, initial, tolerance, binding_tol)
        for scenario, eps in (("shock", shock), ("baseline", base))
        for method, policy in policies.items()
    }

    def collect(key: str) -> pd.DataFrame:
        return pd.concat({k: run[key] for k, run in runs.items()}, names=["scenario", "method"])

    levels = collect("levels")
    linear, pruned = _references(result, shock, base, initial)
    paths = LocalGlobalPaths(
        shock,
        base,
        initial,
        levels.loc["shock"],
        levels.loc["baseline"],
        collect("states"),
        collect("diagnostics"),
        collect("residuals"),
        collect("kkt_residuals"),
        collect("constraints"),
        linear,
        pruned,
        result.passed,
        tolerance,
        binding_tol,
    )
    if strict and not paths.passed:
        raise RuntimeError("Failed source or global path audit. " + paths.summary())
    return paths
