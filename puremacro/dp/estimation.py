"""Stationary structural minimum distance for declarative dynamic programs."""
from __future__ import annotations

from puremacro._quality import SolutionQuality

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2

from ._estimation_sim import DPSimulation, _integer, _poll
from ._expr import ModelSpecError
from .modfile import load_mod, solve_mod
from .sensitivity import differentiate_mod

__all__ = ["DPEstimate", "DPSimulation", "estimate_mod"]


def _support(result, control):
    """Detect changes in discrete support, including the identity of a mixed branch."""
    active = []
    for key, value in result.levels.items():
        if key.startswith("pi[") and value > 0.:
            active.append(key)
        elif key.startswith("u["):
            active.append((key, value == control[1], value == control[2]))
    return tuple(active)


def _matrix(data, labels, what):
    if isinstance(data, pd.DataFrame):
        for axis in (data.index, data.columns):
            if axis.has_duplicates or set(axis) != set(labels):
                raise ModelSpecError(f"{what} row and column labels must match targets")
        data = data.loc[labels, labels]
    shape = (len(labels), len(labels))
    if not np.isrealobj(data):
        raise ModelSpecError(f"{what} must be real")
    a = np.asarray(data, dtype=float)
    if (a.shape != shape or not np.isfinite(a).all()
            or not np.allclose(a, a.T, rtol=1.e-10, atol=0.)):
        raise ModelSpecError(f"{what} must be a finite symmetric {shape} matrix")
    try:
        return np.linalg.cholesky((a+a.T)/2.)
    except np.linalg.LinAlgError as exc:
        raise ModelSpecError(f"{what} must be positive definite") from exc


def _sample(text, parameters, design, labels):
    solution = solve_mod(text, params=parameters, distribution=True)
    table = design.sample(solution)
    if set(labels) != set(table.columns):
        raise ModelSpecError("simulated statistic names must match targets exactly")
    return table[labels]


@dataclass(frozen=True)
class DPEstimate(SolutionQuality):
    """Local structural fit, moment discrepancies and identification diagnostics.

    The objective is the weighted sum of squared residuals. Each column
    of jacobian corresponds to an estimated parameter. The singular values
    and rank use whitened rows and columns scaled by the parameter ranges.
    For simulation, jacobian contains finite-window secants. Structural
    standard errors are available only for regular exact fits when the
    sampling covariance of the observed targets was supplied.
    """

    method: str
    params: pd.Series
    moments: pd.DataFrame
    objective: float
    jacobian: pd.DataFrame
    rank: int
    condition_number: float
    singular_values: np.ndarray
    active_bounds: tuple[str, ...]
    n_evals: int
    equilibrium: int | None
    diagnostics: tuple[str, ...]
    covariance: pd.DataFrame | None
    stderr: pd.Series | None
    j_stat: float | None
    j_pvalue: float | None
    _text: str = field(repr=False)
    _fixed: dict[str, Any] = field(repr=False)
    _simulation: DPSimulation | None = field(repr=False)

    def summary(self) -> str:
        """Print estimates and diagnostics without imputing missing uncertainty."""
        table = self.params.to_frame()
        if self.stderr is not None:
            table["std_error"] = self.stderr
        lines = [f"Stationary DP fit ({self.method}), objective {self.objective:.6g}, "
                 f"{self.n_evals} search evaluations",
                 f"Moment rank {self.rank}/{len(self.params)}, condition {self.condition_number:.5g}",
                 table.to_string(), self.moments.to_string()]
        if self.j_stat is not None:
            lines.append(f"J = {self.j_stat:.6g}, df = {len(self.moments)-len(self.params)}, "
                         f"p = {self.j_pvalue:.6g}")
        return "\n".join([*lines, *self.diagnostics])

    def counterfactual(self, changes: Mapping[str, float]) -> pd.DataFrame:
        """Solve again at changed fixed parameters, keeping estimated inputs fixed.

        For exact fits show all sensitivity outputs and, where available,
        delta-method errors of the *difference*, sharing the same parameter
        draw. Refuse a different policy support. For simulated fits show the
        matched statistics using paired random streams across scenarios.
        """
        if not changes or set(changes).intersection(self.params.index):
            raise ModelSpecError("change one or more fixed parameters, leaving estimated inputs unchanged")
        params = {**self._fixed, **self.params.to_dict()}
        scenarios = [params, {**params, **changes}]
        if self._simulation is not None:
            labels = list(self.moments.index)
            before, after = [_sample(self._text, p, self._simulation, labels) for p in scenarios]
            out = pd.DataFrame({"baseline": before.mean(), "counterfactual": after.mean(),
                                "change": (after-before).mean()})
            if len(before) > 1:
                out["mc_se"] = (after-before).sem()
            return out
        names = list(self.params.index)
        a, b = [differentiate_mod(self._text, params=p, wrt=names, equilibrium=self.equilibrium)
                for p in scenarios]
        if _support(a, load_mod(self._text, params=params)._continuous) != _support(
                b, load_mod(self._text, params=scenarios[1])._continuous):
            raise ModelSpecError("counterfactual changes policy support. Solve the regimes separately.")
        out = pd.DataFrame({"baseline": a.levels, "counterfactual": b.levels,
                            "change": b.levels-a.levels})
        if self.covariance is not None:
            delta = (b.jacobian-a.jacobian).to_numpy()
            var = np.einsum("ij,ij->i", delta @ self.covariance.to_numpy(), delta)
            out["std_error"] = np.sqrt(np.maximum(var, 0.))
        return out


@dataclass(frozen=True)
class _Problem:
    """Map unit-box optimizer coordinates to model inputs and weighted residuals."""

    text: str
    fixed: dict[str, Any]
    names: list[str]
    labels: list[str]
    observed: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    ranges: np.ndarray
    root: np.ndarray

    def unscale(self, x):
        return np.clip(self.lo + self.ranges*x, self.lo, self.hi)

    def parameters(self, x):
        return {**self.fixed, **dict(zip(self.names, self.unscale(x)))}

    def residual(self, prediction):
        r = self.root @ (prediction-self.observed)
        if not np.isfinite(r @ r):
            raise ModelSpecError("nonfinite fitting criterion")
        return r


def _exact(problem, branch, control, x0, maximum):
    # scipy asks for the residual and Jacobian separately at accepted steps.
    # Keep only the latest solution, including its analytic derivatives.
    previous = result = support = None

    def evaluate(x):
        nonlocal previous, result, support
        if not np.array_equal(x, previous):
            result = differentiate_mod(problem.text, wrt=problem.names, equilibrium=branch,
                                       params=problem.parameters(x))
            unknown = set(problem.labels)-set(result.levels.index)
            if unknown:
                raise ModelSpecError(f"unknown moment targets {sorted(unknown)}")
            current = _support(result, control)
            if support is not None and current != support:
                raise ModelSpecError("optimization changed policy support. Narrow bounds or fit separate regimes.")
            previous, support = x.copy(), current
        return result

    def fun(x):
        return problem.residual(evaluate(x).levels.loc[problem.labels].to_numpy())

    def jac(x):
        return evaluate(x).jacobian.loc[problem.labels].to_numpy()

    # A common scale keeps termination tolerances independent of moment units.
    root, ranges = problem.root, problem.ranges
    factor = max(np.linalg.norm(fun(x0)), np.linalg.norm((root @ jac(x0))*ranges)) or 1.
    fit = least_squares(lambda x: fun(x)/factor, x0, bounds=(0., 1.),
                        jac=lambda x: ((root @ jac(x))*ranges)/factor, max_nfev=maximum,
                        ftol=1.e-12, xtol=1.e-12, gtol=1.e-13)
    if not fit.success:
        raise RuntimeError(f"exact estimation failed: {fit.message}")
    return fit.x, fit.nfev, evaluate(fit.x).levels.loc[problem.labels].to_numpy(), jac(fit.x)


def _simulated(problem, design, x0, maximum):
    def sample(x):
        return _sample(problem.text, problem.parameters(x), design, problem.labels)

    def loss(x):
        r = problem.residual(sample(x).mean().to_numpy())
        return float(r @ r)

    x, count, best = _poll(loss, x0, maximum)
    draws = sample(x)
    trial = problem.residual(draws.mean().to_numpy())
    if not np.isclose(trial @ trial, best, rtol=1.e-10, atol=1.e-14):
        raise ModelSpecError("cannot reproduce simulated objective. Use deterministic statistics.")
    # A finite panel gives a staircase in the transition probabilities.
    # These secants diagnose movement over an economic window.
    G = np.empty((len(problem.labels), len(problem.names)))
    for j in range(len(problem.names)):
        a, b = x.copy(), x.copy()
        a[j], b[j] = max(0., x[j]-design.step), min(1., x[j]+design.step)
        distance = problem.unscale(b)[j]-problem.unscale(a)[j]
        if distance <= 0.:
            raise ModelSpecError("simulation secant step is below floating-point resolution")
        G[:, j] = (sample(b).mean()-sample(a).mean()).to_numpy()/distance
    return x, count, draws, G


def _inference(jac, ranges, root, sample_chol, active, simulated, efficient, objective):
    q, p = jac.shape
    # Avoid forming normal equations: R'R=W, A=R G diag(ranges).
    U, values, Vt = np.linalg.svd((root @ jac)*ranges, full_matrices=False)
    rank = int(np.count_nonzero(values > np.sqrt(np.finfo(float).eps)*values[0]))
    cond = float(values[0]/values[-1]) if values[-1] else np.inf
    notes = []
    if rank < p:
        notes.append("Numerically rank deficient. The moments do not locally distinguish all parameters.")
    if active:
        notes.append(f"At or near parameter bounds: {', '.join(active)}.")
    if simulated:
        notes.append("Simulated fit. Rank uses finite-window secants. Monte Carlo errors exclude data uncertainty.")
    elif sample_chol is None:
        notes.append("No sampling covariance supplied.")
    covariance = stderr = j_stat = j_pvalue = None
    if not notes:
        # D = diag(ranges) A^+ R maps target perturbations to parameters.
        mapped = ((ranges[:, None]*Vt.T)/values) @ U.T @ root @ sample_chol
        covariance = mapped @ mapped.T
        stderr = np.linalg.norm(mapped, axis=1)
        if efficient and q > p:
            j_stat, j_pvalue = objective, float(chi2.sf(objective, q-p))
    else:
        notes.append("Structural standard errors unavailable.")
    return rank, cond, values, tuple(notes), covariance, stderr, j_stat, j_pvalue


def estimate_mod(
    source: str | Path, *,
    targets: Mapping[str, float] | pd.Series,
    bounds: Mapping[str, tuple[float, float]],
    start: Mapping[str, float] | None = None,
    params: Mapping[str, Any] | None = None,
    equilibrium: int | None = None,
    covariance: Any = None,
    weight: Any = None,
    simulation: DPSimulation | None = None,
    max_evals: int = 200,
) -> DPEstimate:
    """Fit stationary DP parameters by bounded minimum distance.

    Supply a file or its text. Keys of bounds select estimated parameters.
    Starts default to the file's calibration. params overrides other, fixed
    inputs. An estimated parameter replaces its calibration assignment.

    Without simulation, target any named row of differentiate_mod. Pure and
    mixed equilibria are supported on a fixed policy support. An enumeration
    index is zero-based in ascending price order. With a DPSimulation design,
    match panel means or auxiliary estimates from one stationary DPSolution.

    covariance is the sampling covariance of target estimates, already scaled
    for sample size and design. The default weight is its inverse or identity
    when absent. Matrices follow target order or have matching DataFrame
    labels. Structural errors assume smooth, locally identified, correctly
    specified population moments. Simulated fits use a bounded direct search
    and report only replication uncertainty. max_evals limits optimization,
    excluding post-fit diagnostics.
    """
    _integer(max_evals, "max_evals", 1)
    if not isinstance(targets, (Mapping, pd.Series)) or not isinstance(bounds, Mapping):
        raise ModelSpecError("targets and bounds must be named mappings")
    if not len(targets) or not len(bounds) or len(targets) < len(bounds):
        raise ModelSpecError("supply at least one parameter and at least as many targets as parameters")
    if isinstance(targets, pd.Series):
        if targets.index.has_duplicates:
            raise ModelSpecError("target names must be distinct")
        targets = targets.to_dict()
    labels, names = list(targets), list(bounds)
    if not all(isinstance(k, str) and k for k in labels+names):
        raise ModelSpecError("parameter and target names must be nonempty strings")
    try:
        observed = np.asarray(list(targets.values()), dtype=float)
        limits = np.asarray(list(bounds.values()), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ModelSpecError("supply real scalar targets and numeric bound pairs") from exc
    if observed.shape != (len(labels),) or not np.isfinite(observed).all():
        raise ModelSpecError("targets must contain finite scalars")
    if limits.shape != (len(names), 2) or not np.isfinite(limits).all():
        raise ModelSpecError("bounds must contain finite (lower, upper) pairs")
    lo, hi = limits.T
    ranges = hi-lo
    if not np.all(ranges > 0.) or not np.isfinite(ranges).all():
        raise ModelSpecError("bounds must have finite, strictly positive widths")
    fixed = {} if params is None else dict(params)
    starts = {} if start is None else dict(start)
    if set(fixed).intersection(names) or set(starts).difference(names):
        raise ModelSpecError("params may only fix other inputs and start may only set estimated inputs")
    model = load_mod(source, params={**fixed, **starts})
    assert model._mod_source is not None
    text = model._mod_source["text"]
    unknown = set(names) - model._params.keys()
    if unknown:
        raise ModelSpecError(f"unknown estimated parameters {sorted(unknown)}")
    initial = np.asarray([model._params[k] for k in names], dtype=float)
    if initial.shape != lo.shape or not np.all((lo <= initial) & (initial <= hi)):
        raise ModelSpecError("starting values must be scalars inside their bounds")
    if model._horizon is not None:
        raise ModelSpecError("estimation requires a stationary DP")
    x0 = (initial-lo)/ranges
    sample_chol = None if covariance is None else _matrix(covariance, labels, "covariance")
    if weight is not None:
        root = _matrix(weight, labels, "weight").T
    elif sample_chol is not None:
        root = np.linalg.solve(sample_chol, np.eye(len(labels)))
    else:
        root = np.eye(len(labels))

    problem = _Problem(text, fixed, names, labels, observed, lo, hi, ranges, root)
    draws = None
    if simulation is None:
        method = "exact"
        x, count, fitted, G = _exact(problem, equilibrium, model._continuous, x0, max_evals)
    else:
        if not isinstance(simulation, DPSimulation):
            raise ModelSpecError("simulation must be a DPSimulation design")
        if equilibrium is not None or "equilibria" in model._mod_options:
            raise ModelSpecError("simulation requires one stationary solution, not equilibrium enumeration")

        method = "smm" if simulation.statistics is None else "indirect"
        x, count, draws, G = _simulated(problem, simulation, x0, max_evals)
        fitted = draws.mean().to_numpy()

    r = problem.residual(fitted)
    objective = float(r @ r)
    if not np.isfinite(G).all():
        raise ModelSpecError("nonfinite moment sensitivity")
    active = tuple(k for k, v in zip(names, x) if min(v, 1.-v) <= 1.e-6)
    rank, cond, singular, notes, cov, se, j_stat, pvalue = _inference(
        G, ranges, root, sample_chol, active, draws is not None, weight is None, objective)
    moments = pd.DataFrame({"target": observed, "fitted": fitted, "residual": fitted-observed}, index=labels)
    if draws is not None and len(draws) > 1:
        moments["mc_se"] = draws.sem()
    return DPEstimate(
        method, pd.Series(problem.unscale(x), index=names, name="estimate"), moments, objective,
        pd.DataFrame(G, index=labels, columns=names), rank, cond, singular, active,
        int(count), equilibrium, notes,
        None if cov is None else pd.DataFrame(cov, index=names, columns=names),
        None if se is None else pd.Series(se, index=names, name="std_error"),
        j_stat, pvalue, text, fixed, simulation)
