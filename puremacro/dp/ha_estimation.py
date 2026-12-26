"""Minimum distance in a stationary one-asset production economy."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from puremacro._quality import SolutionQuality

from ._expr import ModelSpecError
from .ha import HAModel, HASteadyState, load_ha
from ._ha_spec import load_risk_ha
from .ha_risk import RiskEconomy, RiskEquilibrium
from .modfile import _read_source, _statements

__all__ = ["HAEstimate", "estimate_ha", "ha_moments"]

_LABELS = ("capital_output", "wealth_gini", "top10_share", "top1_share",
           "bottom50_share", "nonpositive_share")


_BUSINESS = ("owner_share", "owner_wealth_share", "owner_gini", "nonowner_gini",
             "owner_fraction_top10", "owner_fraction_top1",
             "owner_wealth_share_top10", "owner_wealth_share_top1")


def _base(model):
    return model.model if isinstance(model, RiskEconomy) else model


def _same(first, second):
    if type(first) is not type(second):
        return False
    return all(_same(v, getattr(second, k)) if k == "model" else np.array_equal(v, getattr(second, k))
               for k, v in vars(first).items())


def _moments(model: HAModel, state: HASteadyState | RiskEquilibrium) -> pd.Series:
    a = model.assets
    mass = state.distribution.sum(axis=1)
    wealth = mass @ a
    if not wealth > 0 or not state.Y > 0:
        raise RuntimeError("wealth shares require positive mean assets and output")

    # Assets are sorted. Split the probability at a percentile that falls
    # inside an atom. Accumulate from each relevant tail to avoid cancellation.
    def share(asset, weight, fraction):
        before = np.r_[0., np.cumsum(weight[:-1])]
        return asset @ np.clip(fraction-before, 0., weight) / wealth

    gini = (a*mass) @ (2.*mass.cumsum()-mass-1.) / wealth
    values = [state.K/state.Y, gini, share(a[::-1], mass[::-1], .1),
              share(a[::-1], mass[::-1], .01), share(a, mass, .5), mass[a <= 0].sum()]
    if not np.isfinite(values).all():
        raise RuntimeError("nonfinite model moments")
    return pd.Series(values, index=_LABELS, name="fitted")


def _production(model):
    if not isinstance(model, HAModel) or model.alpha is None:
        raise ModelSpecError("wealth estimation requires an Aiyagari production economy")


def ha_moments(model: HAModel | RiskEconomy) -> pd.Series:
    """Solve the initial stationary economy and return pooled and available group moments.

    Wealth is the current asset stock, integrating out earnings with the
    invariant joint distribution. Top and bottom shares split atoms at the
    cutoff. Nonpositive share measures the mass with assets <= 0 today.
    Negative holdings are retained. Exchange economies with zero net bonds
    have undefined wealth shares.
    """
    if isinstance(model, RiskEconomy):
        return model.steady_state().moments
    _production(model)
    return _moments(model, model.steady_state())


def _comparison(observed, fitted, units):
    table = pd.DataFrame({"target": observed, "fitted": fitted.loc[observed.index]})
    table["residual"] = table.fitted-table.target
    table["targeted"] = table.index.isin(units.index)
    table["scale"] = units
    table["contribution"] = (table.residual/table.scale)**2
    return table


@dataclass(frozen=True)
class _Evidence:
    """Keep the design independent of mutable pandas objects and report fields."""

    source: str
    observed: tuple
    units: tuple
    estimates: tuple
    bounds: tuple
    jacobian: tuple
    evaluations: int


@dataclass(frozen=True)
class HAEstimate(SolutionQuality):
    """Bounded local fit of an Aiyagari equilibrium to observed moments.

    The Jacobian is in original moment and parameter units. Its rank and
    condition use rows divided by target scales and columns multiplied by
    parameter ranges. The history includes derivative probes. Only targeted
    rows enter the loss. No sampling covariance is assumed. To require a
    maximum absolute scaled gap in addition to equilibrium and rank checks,
    supply e.g. validate(tolerances={"scaled_residual": .05}).
    """

    params: pd.Series
    moments: pd.DataFrame
    objective: float
    jacobian: pd.DataFrame
    rank: int
    condition_number: float
    singular_values: np.ndarray
    active_bounds: tuple[str, ...]
    diagnostics: tuple[str, ...]
    model: HAModel | RiskEconomy = field(repr=False)
    steady_state: HASteadyState | RiskEquilibrium = field(repr=False)
    history: pd.DataFrame = field(repr=False)
    metadata: dict[str, Any] = field(repr=False)
    _evidence: _Evidence = field(repr=False)

    @property
    def n_evals(self) -> int:
        """Number of equilibrium solves, including derivative probes."""
        return len(self.history)

    def summary(self) -> str:
        """Show the fit, the held-out discrepancies and local diagnostics."""
        return "\n".join([
            f"Aiyagari minimum distance, objective {self.objective:.6g}, "
            f"{self.n_evals} equilibrium solves",
            self.params.to_string(), self.moments.to_string(),
            f"Scaled Jacobian rank {self.rank}/{len(self.params)}, "
            f"condition number {self.condition_number:.5g}",
            *self.diagnostics,
        ])

    def _collect(self, audit):
        from puremacro._solution_checks import collect
        from puremacro.vfi.distribution import lottery_push

        base = _base(self.model)
        audit.settings = dict(audit.settings, tol=base.tol, euler_tol=base.euler_tol)
        state = self.steady_state
        if isinstance(self.model, RiskEconomy):
            if not isinstance(state, RiskEquilibrium) or not _same(self.model, state.economy):
                audit.flag("domain", False, "Fitted model and risk equilibrium disagree")
                return
            collect(state, audit)
            if any(check.status == "fail" for check in audit.checks):
                if "scaled_residual" in audit.limits:
                    audit.error("scaled_residual", np.nan, 0., "Cannot evaluate the fitted moments")
                return
            fitted = state.moments
        else:
            if not isinstance(state, HASteadyState):
                audit.flag("domain", False, "Expected the original one-type stationary equilibrium")
                return
            mass, assets = state.distribution, self.model.assets
            shape = (len(assets), len(self.model.efficiency))
            if (any(a.shape != shape or not np.isfinite(a).all()
                    for a in (mass, state.savings, state.consumption))
                    or mass.min() < 0. or state.savings.min() < assets[0] or state.savings.max() >= assets[-1]
                    or assets @ mass.sum(axis=1) <= 0. or not state.Y > 0):
                audit.flag("domain", False, "Invalid stationary distribution, mean assets or output")
                if "scaled_residual" in audit.limits:
                    audit.error("scaled_residual", np.nan, 0., "Cannot evaluate the fitted moments")
                return
            collect(state, audit)
            flow = lottery_push(mass, state.savings, assets, self.model.P)
            audit.error("flow", flow-mass, 1.e-10, "Current policy preserves the joint distribution")
            resources = (1.+state.r)*assets[:, None] + state.w*self.model.efficiency
            audit.error("budget", state.consumption+state.savings-resources, self.model.tol,
                        "Household budgets at reported prices")
            audit.error("capital", (assets[:, None]*mass).sum()-state.K, self.model.tol,
                        "Asset holdings aggregate to reported capital")
            fitted = _moments(self.model, state)
        # Derive every fitted and held-out row from current probability mass.
        # Never use an editable residual, target flag or scale to certify a fit.
        e = self._evidence
        observed = pd.Series(dict(e.observed))
        units = pd.Series(dict(e.units))
        params = pd.Series(dict(e.estimates))
        expected = _comparison(observed, fitted, units)
        loss = float(expected.contribution.sum())
        discrepancies = (expected.residual.loc[units.index]/units).abs()
        audit.flag("moments", self.moments.equals(expected),
                   "Reported observations, model moments, discrepancies and weights agree")
        audit.flag("loss", bool(np.isclose(self.objective, loss, rtol=1.e-12, atol=1.e-15)),
                   "Objective equals the recomputed sum of squared scaled discrepancies")
        audit.add("objective", "info", "Scaled sum of squared target discrepancies", loss)
        # Recompile so that transformed parameters (e.g. earnings volatility)
        # can be checked against the actual model, even without a named field.
        try:
            reader = load_risk_ha if isinstance(self.model, RiskEconomy) else load_ha
            rebuilt = reader(e.source, params={**self.metadata["fixed"], **params.to_dict()})
            same = _same(rebuilt, self.model)
        except (KeyError, ValueError, TypeError):
            same = False
        bounds = dict(e.bounds)
        active = tuple(k for k, (a, b) in bounds.items()
                       if min(params[k]-a, b-params[k]) <= 1.e-6*(b-a))
        audit.flag("parameters", self.params.equals(params) and same and self.active_bounds == active
                   and self.metadata.get("bounds") == bounds,
                   "Estimated parameters and fixed overrides reproduce the fitted model")
        jac = pd.DataFrame(e.jacobian, index=units.index, columns=params.index)
        widths = np.array([b-a for a, b in bounds.values()])
        singular = np.linalg.svd(jac.to_numpy()*widths/units.to_numpy()[:, None], compute_uv=False)
        rank = int(np.sum(singular > np.sqrt(np.finfo(float).eps)*singular[0]))
        cond = float(singular[0]/singular[-1]) if rank == len(params) else np.inf
        audit.flag("jacobian", self.jacobian.equals(jac) and self.rank == rank
                   and np.isclose(self.condition_number, cond)
                   and self.singular_values.shape == singular.shape
                   and np.allclose(self.singular_values, singular, rtol=1.e-10, atol=1.e-14),
                   "Jacobian matches fitted labels, estimated parameters and local sensitivities")
        audit.flag("identification", rank == len(params),
                   f"Local moment Jacobian rank {rank}/{len(params)}")
        final = {"objective": loss, **{"param."+k: v for k, v in e.estimates}, **fitted.to_dict(),
                 "market_error": state.residual, "euler_max": state.euler_max}
        try:
            row = self.history.loc[self.history["phase"] == "final", list(final)]
            trace_ok = (len(self.history) == e.evaluations and row.shape == (1, len(final))
                        and np.allclose(row.to_numpy(), list(final.values()), rtol=1.e-12, atol=1.e-15))
        except (KeyError, ValueError, TypeError):
            trace_ok = False
        audit.flag("trace", bool(trace_ok), "Final equilibrium agrees with the search history")
        detail = "Largest absolute scaled gap among fitted moments"
        if "scaled_residual" in audit.limits:
            audit.error("scaled_residual", discrepancies, 0., detail, labels=units.index.__getitem__)
        else:
            audit.add("scaled_residual", "info", detail, float(discrepancies.max()),
                      location=discrepancies.idxmax())
        audit.metadata.update(**self.metadata, estimates=self.params.to_dict(),
                              moments=self.moments.to_dict("split"),
                              jacobian=self.jacobian.to_dict("split"),
                              singular_values=self.singular_values, active_bounds=self.active_bounds)
        for note in self.diagnostics:
            audit.add("estimation", "warning", note)


def _numeric(x, label):
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(float(x)):
        raise ModelSpecError(f"{label} must contain finite real scalars")
    return float(x)


def _mapping(x, label):
    if isinstance(x, pd.Series):
        if x.index.has_duplicates:
            raise ModelSpecError(f"{label} requires distinct names")
        x = x.to_dict()
    if not isinstance(x, Mapping) or not all(isinstance(k, str) and k for k in x):
        raise ModelSpecError(f"{label} must be a mapping with nonempty string names")
    return dict(x)


def _design(targets, moments, scales, bounds, start, params, allowed):
    data = _mapping(targets, "targets")
    if not data or set(data).difference(allowed):
        raise ModelSpecError(f"targets must be drawn from {allowed}")
    observed = pd.Series({k: _numeric(v, "targets") for k, v in data.items()})
    for key in ("owner_share", "owner_fraction_top10", "owner_fraction_top1"):
        if key in data and not 0 <= observed[key] <= 1:
            raise ModelSpecError(f"{key} must be a probability")
    if ("capital_output" in data and observed["capital_output"] <= 0
            or "wealth_gini" in data and observed["wealth_gini"] < 0
            or "nonpositive_share" in data and not 0 <= observed["nonpositive_share"] < 1):
        raise ModelSpecError("targets are incompatible with positive mean assets")
    if isinstance(moments, str) or not isinstance(moments, Sequence):
        raise ModelSpecError("moments must be a sequence of target names")
    labels = list(moments)
    if (not labels or not all(isinstance(k, str) and k in data for k in labels)
            or len(set(labels)) != len(labels)):
        raise ModelSpecError("moments must name distinct entries of targets")
    units = dict.fromkeys(labels, 1.) if scales is None else _mapping(scales, "scales")
    if set(units) != set(labels):
        raise ModelSpecError("scales must cover exactly the fitted moments")
    scale = np.array([_numeric(units[k], "scales") for k in labels])
    if np.any(scale <= 0.):
        raise ModelSpecError("scales must be strictly positive")

    bounds = _mapping(bounds, "bounds")
    names = list(bounds)
    if not names or len(names) > len(labels):
        raise ModelSpecError("estimate at least one parameter and no more than fitted moments")
    limits = []
    for pair in bounds.values():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ModelSpecError("bounds must be (lower, upper) pairs")
        limits.append([_numeric(v, "bounds") for v in pair])
    lo, hi = np.array(limits).T
    if np.any(lo >= hi) or not np.isfinite(hi-lo).all():
        raise ModelSpecError("bounds require finite strictly positive widths")
    fixed = {} if params is None else _mapping(params, "params")
    starts = {} if start is None else _mapping(start, "start")
    if set(fixed).intersection(names) or set(starts).difference(names):
        raise ModelSpecError("params can only fix other inputs and start can only set estimated inputs")
    initial = np.array([_numeric(starts.get(k, a+.5*(b-a)), "start")
                        for k, a, b in zip(names, lo, hi)])
    if np.any((initial < lo) | (initial > hi)):
        raise ModelSpecError("start must lie inside bounds")
    return observed, labels, scale, names, lo, hi, initial, fixed


def estimate_ha(
    source: str | Path,
    targets: Mapping[str, float] | pd.Series,
    *,
    bounds: Mapping[str, tuple[float, float]],
    start: Mapping[str, float] | None = None,
    params: Mapping[str, Any] | None = None,
    moments: Sequence[str] = ("capital_output", "wealth_gini"),
    scales: Mapping[str, float] | None = None,
    max_evals: int = 40,
    step: float = 1.e-4,
) -> HAEstimate:
    """Estimate declared parameters by stationary minimum distance.

    Supply Aiyagari .mod text or a path and named ha_moments statistics.
    A risk_types file also permits the ownership moments returned by its solution. Only names in moments enter the loss. Other
    observed rows are held out. Each fitted residual is divided by its
    positive scale (default 1) before squaring. Supply fixed overrides in
    params. Bounds select the free parameters and start defaults to their
    midpoints. Starts on the boundary move inward by one millionth of
    the parameter range. Calibrations and the equilibrium are recomputed
    at every trial. Any declared transition is inactive.

    The optimizer works in fractions of each parameter range. step sets
    the finite difference window in those units. max_evals limits search
    evaluations, excluding derivative probes. Numerical failures abort
    the fit. Inspect residuals, active bounds and local rank even when
    optimization succeeds. Scales are user choices, not standard errors.
    """
    text, label, digest = _read_source(source)
    risk = any(row.text == "risk_types" for row in _statements(text, label))
    reader = load_risk_ha if risk else load_ha
    observed, labels, scale, names, lo, hi, initial, fixed = _design(
        targets, moments, scales, bounds, start, params, _LABELS+_BUSINESS if risk else _LABELS)
    step = _numeric(step, "step")
    if not 0 < step < .5:
        raise ModelSpecError("step must be in (0, 0.5)")
    if not isinstance(max_evals, Integral) or isinstance(max_evals, bool) or max_evals < 1:
        raise ModelSpecError("max_evals must be a positive integer")
    width = hi-lo
    reference = _base(reader(text, params={**fixed, **dict(zip(names, initial))}))
    _production(reference)
    target = observed.loc[labels].to_numpy()
    history: list[dict[str, Any]] = []
    cache: dict[tuple, np.ndarray] = {}

    def evaluate(x, phase):
        values = np.clip(lo+x*width, lo, hi)
        override = dict(zip(names, values.tolist()))
        model = reader(text, params={**fixed, **override})
        base = _base(model)
        if (not np.array_equal(reference.assets, base.assets) or reference.P.shape != base.P.shape
                or any(getattr(base, k) != getattr(reference, k) for k in
                       ("tol", "egm_tol", "euler_tol", "egm_max_iter", "max_iter", "bracket"))):
            raise ModelSpecError("hold asset grid, earnings state count and solver settings fixed")
        try:
            state = model.steady_state()
            fitted = state.moments if isinstance(state, RiskEquilibrium) else _moments(base, state)
            if not observed.index.isin(fitted.index).all():
                raise ValueError("a requested group moment is undefined at these parameters")
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            raise RuntimeError(f"equilibrium failed at {override}: {exc}") from exc
        y = fitted.loc[labels].to_numpy()
        r = (y-target)/scale
        if not np.isfinite(r @ r):
            raise ModelSpecError("nonfinite objective, review targets and scales")
        history.append(dict(phase=phase, objective=float(r @ r),
                            **{"param."+k: v for k, v in override.items()},
                            **fitted.to_dict(), market_error=state.residual, euler_max=state.euler_max))
        cache[tuple(x)] = y
        return model, state, fitted

    def levels(x, phase):
        key = tuple(x)
        if key not in cache:
            evaluate(x, phase)
        return cache[key]

    def derivative(x, h, *, centered):
        out = np.empty((len(labels), len(names)))
        for j in range(len(names)):
            a, b = x.copy(), x.copy()
            if centered and h <= x[j] <= 1.-h:
                a[j] -= h
                b[j] += h
            elif x[j] <= .5:
                b[j] += h
            else:
                a[j] -= h
            if lo[j]+width[j]*b[j] <= lo[j]+width[j]*a[j]:
                raise ModelSpecError("step is below parameter precision")
            out[:, j] = (levels(b, "derivative")-levels(a, "derivative"))/(b[j]-a[j])
        return out

    # A trust region initialized at the lower corner can otherwise have
    # effectively zero radius, ending the search before a meaningful step.
    x0 = np.clip((initial-lo)/width, 1.e-6, 1.-1.e-6)
    # Common rescaling prevents the absolute gradient test from terminating
    # prematurely when all user-specified units are large.
    normalization = max(np.linalg.norm((levels(x0, "search")-target)/scale),
                        np.linalg.norm(derivative(x0, step, centered=False)/scale[:, None])) or 1.
    fit = least_squares(
        lambda x: (levels(x, "search")-target)/scale/normalization,
        x0, bounds=(0., 1.), max_nfev=max_evals,
        jac=lambda x: derivative(x, step, centered=False)/scale[:, None]/normalization,
        ftol=1.e-10, xtol=1.e-9, gtol=1.e-9,
    )
    if not fit.success:
        raise RuntimeError(f"HA minimum distance did not converge: {fit.message}")
    x = fit.x
    model, state, fitted = evaluate(x, "final")
    coarse = derivative(x, step, centered=True)/scale[:, None]
    fine = derivative(x, .5*step, centered=True)
    scaled = fine/scale[:, None]
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = int(np.sum(singular > np.sqrt(np.finfo(float).eps)*singular[0]))
    cond = float(singular[0]/singular[-1]) if rank == len(names) else np.inf
    change = float(np.linalg.norm(scaled-coarse)/(np.linalg.norm(scaled) or 1.))
    active = tuple(k for k, u in zip(names, x) if min(u, 1.-u) <= 1.e-6)
    notes = []
    if rank < len(names):
        notes.append("Rank deficient. Selected moments cannot locally distinguish all parameters.")
    if active:
        notes.append("At or near bounds for " + ", ".join(active) + ".")
    if change > .01:
        notes.append("Scaled Jacobian changes by over 1% when halving the difference step.")
    units = pd.Series(scale, index=labels)
    table = _comparison(observed, fitted, units)
    objective = float(table.contribution.sum())
    meta = dict(source_sha256=digest, fixed=fixed, start=dict(zip(names, initial.tolist())),
                target_name=targets.name if isinstance(targets, pd.Series) else None,
                target_attrs=dict(targets.attrs) if isinstance(targets, pd.Series) else {},
                bounds=dict(zip(names, zip(lo.tolist(), hi.tolist()))), step=step,
                jacobian_relative_change=change, max_evals=max_evals,
                search_evals=int(fit.nfev), termination=fit.message,
                asset_nodes=len(reference.assets), earnings_states=len(reference.efficiency))
    estimates = pd.Series(np.clip(lo+x*width, lo, hi), index=names, name="estimate")
    jacobian = pd.DataFrame(fine/width, index=labels, columns=names)
    evidence = _Evidence(text, tuple(observed.items()), tuple(units.items()), tuple(estimates.items()),
                         tuple(meta["bounds"].items()), tuple(map(tuple, jacobian.to_numpy())), len(history))
    return HAEstimate(estimates, table, objective, jacobian, rank, cond, singular, active,
                      tuple(notes), model, state, pd.DataFrame(history), meta, evidence)
