"""Matched numerical experiments for announced reforms in coupled economies."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from itertools import combinations, product
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._economy_spec import _number
from .modfile import _count, _Numbers

_AXES = ("nodes", "periods", "tol", "upper")
_SHARES = ("winners", "losers", "unresolved")


def _dimension(values, default, name, *, integer=False):
    if values is None:
        return [default]
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} requires a sequence of numbers")
    try:
        numbers = [_number(x, name) for x in values]
    except TypeError as exc:
        raise ValueError(f"{name} requires a sequence of numbers") from exc
    if not numbers or len(set(numbers)) != len(numbers):
        raise ValueError(f"{name} must contain distinct values and cannot be empty")
    return sorted(_count(x) for x in numbers) if integer else sorted(numbers)


def _grid(model, n):
    """Change a single grid constructor. Do not recalibrate other equations."""
    if n == len(model.assets):
        return model.assets
    numbers = _Numbers(model.parameters)
    if not model._asset_expression:
        raise ValueError("grid refinement requires the declared state a expression")
    node = numbers._parse(model._asset_expression)
    calls = [
        x for x in ast.walk(node)
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)
        and x.func.id in {"linspace", "logspace", "geomspace"}
    ]
    if len(calls) != 1 or len(calls[0].args) != 3:
        raise ValueError("grid refinement needs one linspace, geomspace or logspace with three arguments")
    calls[0].args[2] = ast.Constant(n)
    with np.errstate(all="raise"):
        grid = np.asarray(numbers.visit(node), dtype=float)
    if (grid.shape != (n,) or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0)
            or not np.allclose(grid[[0, -1]], model.assets[[0, -1]], rtol=1e-13, atol=1e-14)):
        raise ValueError("refinement must preserve increasing assets and both endpoints")
    grid.setflags(write=False)
    return grid


def _columns(model, outcomes):
    if isinstance(outcomes, str):
        outcomes = [outcomes]
    choices = {
        "welfare": ["welfare"],
        "winners": list(_SHARES),
        "group_welfare": [f"group_{j}" for j in range(len(model.efficiency))],
        "type_welfare": [f"type_{name}" for name in model.types],
    }
    names = list(outcomes)
    if not names or len(names) != len(set(names)) or any(not choices.get(k) for k in names):
        raise ValueError("choose distinct outcomes from welfare, winners, group_welfare "
                         "and (with explicit types) type_welfare")
    return [c for key in names for c in choices[key]]


def _measure(x, band):
    mu = x.initial.distribution
    axes = tuple(range(mu.ndim - 1))
    weights = mu.sum(axis=axes)
    if np.any(weights <= 0):
        raise RuntimeError("empty initial efficiency group")
    means = (mu * x.cev_percent).sum(axis=axes) / weights
    shares = x.welfare_shares(threshold_percent=band)
    levels = pd.concat([x.initial.levels.to_frame().T, x.path, x.terminal.levels.to_frame().T])
    top = x.distributions[..., -1, :].sum(axis=-1)
    end = x.terminal.distribution[..., -1, :].sum(axis=-1)
    if not x.type_welfare.empty:
        # Also guard against concentrating a small type at the upper boundary.
        pop = x.type_welfare.share.to_numpy()
        top, end = top / pop, end / pop
    diagnostics = {
        "market_error": float(levels.market_residual.max()),
        "accounting_error": float(levels.check_residual.max()),
        "euler_max": float(levels.euler_max.max()),
        "upper_mass": float(max(np.max(top), np.max(end))),
        "terminal_tv": x.terminal_total_variation,
        "terminal_asset_gap": x.terminal_asset_gap,
    }
    metrics = {
        "welfare": x.welfare_percent,
        **{key: 100 * value for key, value in shares.items()},
        **{f"group_{j}": v for j, v in enumerate(means)},
        **{f"type_{k}": row.welfare_percent for k, row in x.type_welfare.iterrows()},
    }
    if not np.isfinite([*metrics.values(), *diagnostics.values()]).all():
        raise RuntimeError("nonfinite outcome or diagnostic")
    return metrics, diagnostics


def _assess(runs, cols, band, stability, boundary):
    good = runs.loc[runs.status == "ok"]
    rows = []
    for name in cols:
        values = good[name]
        lo, hi = values.min(), values.max()
        change = name not in _SHARES and lo < 0 < hi
        if name in _SHARES:
            direction = "share"
        elif change:
            direction = "sign change"
        elif lo > band:
            direction = "gain"
        elif hi < -band:
            direction = "loss"
        else:
            direction = "unresolved"
        if values.empty:
            direction = "unknown"
        if len(values) < len(runs):
            verdict = "incomplete"
        elif len(values) < 2:
            verdict = "untested"
        elif good.upper_mass.max() > boundary:
            verdict = "boundary"
        elif name not in _SHARES and max(abs(lo), abs(hi)) <= band:
            verdict = "unresolved"
        elif change or hi - lo > stability:
            verdict = "sensitive"
        elif direction == "unresolved":
            verdict = "unresolved"
        else:
            verdict = "stable"
        rows.append(dict(outcome=name, minimum=lo, maximum=hi, spread_pp=hi-lo,
                         direction=direction, verdict=verdict))
    return pd.DataFrame(rows).set_index("outcome")


def _rankings(good, cols, band, complete):
    rows = []
    for prefix in ("group_", "type_"):
        for left, right in combinations([c for c in cols if c.startswith(prefix)], 2):
            diff = good[left] - good[right]
            lo, hi = diff.min(), diff.max()
            if len(diff) < 2 or not complete:
                rank = "incomplete"
            elif lo < -band and hi > band:
                rank = "reversal"
            elif lo > band:
                rank = "left higher"
            elif hi < -band:
                rank = "right higher"
            else:
                rank = "unresolved"
            rows.append([left, right, lo, hi, rank])
    return pd.DataFrame(rows, columns=["left", "right", "min_gap_pp", "max_gap_pp", "ranking"])


@dataclass(frozen=True)
class RobustnessStudy:
    """Outcome ranges, within-family rankings and all attempted runs.

    Welfare and shares are percentages. Differences are percentage points.
    Stability is descriptive over the requested design, never a bound on error.
    """

    runs: pd.DataFrame
    assessment: pd.DataFrame
    rankings: pd.DataFrame
    metadata: dict[str, Any]

    def contrasts(self, axis="nodes") -> pd.DataFrame:
        """Adjacent changes, holding every other axis fixed. Never skip failed cells."""
        if axis not in _AXES:
            raise ValueError(f"axis must be one of {_AXES}")
        fixed = [c for c in _AXES if c != axis]
        data = self.runs.sort_values([*fixed, axis], ascending=[True]*3 + [axis != "tol"])
        grouped = data.groupby(fixed, sort=False)
        changes = data[fixed].copy()
        changes["before"] = grouped[axis].shift()
        changes["after"] = data[axis]
        changes["ok"] = data.status.eq("ok") & grouped.status.shift().eq("ok")
        for c in self.assessment.index:
            changes[c] = grouped[c].diff()
        return changes.dropna(subset=["before"]).reset_index(drop=True)

    def sensitivity(self) -> pd.DataFrame:
        """Maximum absolute adjacent change in pp per varied axis.

        Each comparison holds all other settings fixed. Report the number
        of valid pairs alongside the number attempted. An unobserved change
        remains missing even if the other axes have valid comparisons.
        """
        rows = []
        outcomes = list(self.assessment.index)
        for axis in _AXES:
            if self.runs[axis].nunique() <= 1:
                continue
            pairs = self.contrasts(axis)
            changes = pairs.loc[pairs.ok, outcomes].abs().max()
            rows.append(dict(axis=axis, valid_pairs=int(pairs.ok.sum()),
                             attempted_pairs=len(pairs), **changes.to_dict()))
        return pd.DataFrame(
            rows, columns=["axis", "valid_pairs", "attempted_pairs", *outcomes],
        ).set_index("axis")

    def summary(self) -> str:
        good = self.runs.status.eq("ok")
        lines = [
            f"{int(good.sum())}/{len(good)} runs solved. Welfare and shares in %, spreads in pp.",
            f"Reporting band ±{self.metadata['threshold_percent']:g}%, "
            f"spread limit {self.metadata['stability_pp']:g} pp.",
            self.assessment.to_string(),
        ]
        if good.any():
            lines.append(f"Largest upper-node mass {self.runs.upper_mass.max():.3g}, "
                         f"terminal asset gap {self.runs.terminal_asset_gap.max():.3g}.")
        sensitivity = self.sensitivity()
        if not sensitivity.empty:
            lines.extend(["Largest matched changes (pp)", sensitivity.to_string()])
        if not self.rankings.empty:
            lines.append(self.rankings.to_string(index=False))
        if not good.all():
            lines.append(self.runs.loc[~good, [*_AXES, "error"]].to_string(index=False))
        return "\n".join(lines)

    def plot(self, outcome="welfare", *, axis="nodes", ax=None):
        """One line per matched configuration. Failed solves leave gaps."""
        import matplotlib.pyplot as plt

        if axis not in _AXES or outcome not in self.assessment.index:
            raise ValueError("select a numerical axis and one of the requested outcomes")
        if ax is None:
            _, ax = plt.subplots()
        fixed = [k for k in _AXES if k != axis]
        for keys, part in self.runs.groupby(fixed):
            label = ", ".join(f"{k}={v:g}" for k, v in zip(fixed, keys))
            part = part.sort_values(axis)
            ax.plot(part[axis], part[outcome], "o-", label=label)
        if outcome not in _SHARES:
            b = self.metadata["threshold_percent"]
            ax.axhspan(-b, b, color="0.6", alpha=0.18)
            ax.axhline(0, lw=0.7, color="0.3")
        if axis == "tol":
            ax.set_xscale("log")
        ax.set(xlabel=axis, ylabel=f"{outcome} (%)", title=self.assessment.loc[outcome, "verdict"])
        ax.legend(fontsize="small")
        return ax

    def export(self, path: str | Path) -> Path:
        """Write runs to CSV, an assessment to LaTeX or the complete study to JSON."""
        path = Path(path)
        ext = path.suffix.lower()
        if ext == ".csv":
            self.runs.to_csv(path, index=False)
        elif ext == ".tex":
            # Avoid an optional Jinja dependency. Names consist of model identifiers.
            rows = [r"\begin{tabular}{lrrrll}", r"\hline",
                    r"Outcome & Min (\%) & Max (\%) & Range (pp) & Direction & Verdict \\",
                    r"\hline"]
            for name, row in self.assessment.iterrows():
                values = ["--" if pd.isna(x) else f"{x:.8g}" for x in row.iloc[:3]]
                rows.append(" & ".join([str(name).replace("_", r"\_"), *values,
                                        row.direction, row.verdict]) + r" \\")
            rows.extend([r"\hline", r"\end{tabular}", ""])
            path.write_text("\n".join(rows), encoding="utf-8")
        elif ext == ".json":
            def records(frame):
                return frame.astype(object).where(frame.notna(), None).to_dict("records")

            data = dict(metadata=self.metadata, runs=records(self.runs),
                        assessment=records(self.assessment.reset_index()),
                        sensitivity=records(self.sensitivity().reset_index()),
                        rankings=records(self.rankings))
            path.write_text(json.dumps(data, indent=2, allow_nan=False,
                                       default=lambda x: np.asarray(x).tolist()) + "\n",
                            encoding="utf-8")
        else:
            raise ValueError("use a .csv, .json or .tex destination")
        return path


def _study(model, grids, horizons, tolerances, upper_bounds, outcomes,
           threshold_percent, stability_pp, upper_mass_tol):
    import scipy
    from puremacro import __version__

    if not model.periods:
        raise ValueError("declare a transition before comparing reform outcomes")
    nodes = _dimension(grids, len(model.assets), "grids", integer=True)
    lengths = _dimension(horizons, model.periods, "horizons", integer=True)
    tols = _dimension(tolerances, model.tol, "tolerances")
    bounds = _dimension(upper_bounds, float(model.assets[-1]), "upper_bounds")
    band = _number(threshold_percent, "threshold_percent")
    limit = _number(stability_pp, "stability_pp")
    boundary = _number(upper_mass_tol, "upper_mass_tol")
    if min(band, limit, boundary) < 0 or boundary > 1:
        raise ValueError("require nonnegative bands and an upper_mass_tol between 0 and 1")
    if min(nodes) < 3 or min(tols) <= 0 or max(tols) >= 1 or min(bounds) <= model.assets[0]:
        raise ValueError("need at least three nodes, 0 < tol < 1 and upper above the borrowing limit")
    z = len(model.efficiency)
    size = max(nodes) * z * max(1, len(model.types))
    if size * z > 1_000_000 or size > 50_000:
        raise ValueError("asset and shock grids too large")
    for name, path in model.paths.items():
        end = model.terminal.get(name, model.inputs[name])
        if np.ndim(path) == 0 and float(path) != end and any(t != model.periods for t in lengths):
            raise ValueError(f"changing periods changes the duration of {name}. Use an explicit vector")
        if np.size(path) > min(lengths):
            raise ValueError(f"horizon would truncate the announced {name} path")
    cols = _columns(model, outcomes)
    rows = []
    for n, t, tol, top in product(nodes, lengths, tols, bounds):
        grid = _grid(model, n)
        if top != grid[-1]:
            grid = grid[0] + (grid-grid[0]) * ((top-grid[0]) / (grid[-1]-grid[0]))
            if not np.isfinite(grid).all() or not np.all(np.diff(grid) > 0):
                raise ValueError("invalid rescaled grid")
            grid.setflags(write=False)
        case = replace(model, assets=grid, periods=t, tol=tol)
        row: dict[str, Any] = dict(nodes=n, periods=t, tol=tol, upper=top)
        try:
            values, diagnostics = _measure(case.solve(), band)
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        else:
            row.update(status="ok", error="", **diagnostics)
            row.update({key: values[key] for key in cols})
        rows.append(row)

    runs = pd.DataFrame(rows, columns=[
        *_AXES, "status", "error", *cols, "market_error", "accounting_error", "euler_max",
        "upper_mass", "terminal_tv", "terminal_asset_gap",
    ])
    good = runs.loc[runs.status == "ok"]
    assessment = _assess(runs, cols, band, limit, boundary)
    rankings = _rankings(good, cols, band, len(good) == len(runs))
    meta = dict(
        puremacro=__version__, numpy=np.__version__, scipy=scipy.__version__,
        threshold_percent=band, stability_pp=limit, upper_mass_tol=boundary,
        efficiency=model.efficiency.tolist(), types=dict(model.types),
        parameters=dict(model.parameters), asset_expression=model._asset_expression,
        inputs=dict(model.inputs), paths=dict(model.paths), terminal=dict(model.terminal),
        egm_tol=model.egm_tol, euler_tol=model.euler_tol, tail_tol=model.tail_tol,
    )
    return RobustnessStudy(runs, assessment, rankings, meta)
