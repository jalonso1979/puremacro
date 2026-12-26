"""Numerical sensitivity of a declared pension reform, retaining failed searches."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from puremacro.core.results import _TabularResultMixin

from .olg import _integer, _number
from .pension_ge import resolve_ev1_homotopy_schedule

__all__ = ["PensionRefinement"]


@dataclass(frozen=True)
class PensionRefinement(_TabularResultMixin):
    """One row per search and remaining-lifetime welfare for every common cohort.

    The ranges describe successful searches. Classification requires *every*
    requested search to succeed. Stability on a finite set of grids never
    establishes uniqueness or convergence to a continuous-state equilibrium.
    """

    runs: pd.DataFrame
    cohorts: pd.DataFrame
    metadata: dict[str, Any]

    @property
    def complete(self) -> bool:
        """Did every requested combination clear and meet the terminal bound?"""
        return bool(self.runs.cleared.all())

    def ranges(self, *, band: float = 0.) -> pd.DataFrame:
        """Range in percentage points and direction outside a symmetric welfare band."""
        band = _number(band, "band")
        if band < 0:
            raise ValueError("band must be nonnegative")
        low, high = self.cohorts.min(axis=1), self.cohorts.max(axis=1)
        ok = self.complete & self.cohorts.notna().all(axis=1)
        direction = np.select([ok & (low > band), ok & (high < -band)],
                              ["gain", "loss"], default="unresolved")
        return pd.DataFrame(dict(minimum=low, maximum=high, spread=high-low, direction=direction))


def _sizes(values, default, name):
    if values is None:
        return [default]
    try:
        out = [_integer(x, name) for x in values]
    except TypeError as exc:
        raise ValueError(f"{name} requires a sequence of integers") from exc
    if not out or min(out) < 2 or len(set(out)) != len(out):
        raise ValueError(f"{name} requires distinct integers of at least two")
    return sorted(out)


def study(
    economy,
    *,
    nodes=None,
    periods=None,
    saving=None,
    sigma_eps: float | None = None,
    homotopy_schedule: Sequence[float] | bool | None = None,
):
    policy, m = economy.transition_spec, economy.model
    if policy is None:
        raise ValueError("declare a pension transition before studying its sensitivity")
    sched = resolve_ev1_homotopy_schedule(sigma_eps, homotopy_schedule)
    if saving is None:
        methods = ["continuous" if sched else m.saving]
    elif isinstance(saving, str):
        methods = [saving]
    elif isinstance(saving, (list, tuple)):
        methods = list(saving)
    else:
        raise ValueError("saving requires a method name or a list of method names")
    if (not methods or not all(isinstance(v, str) and v in ("discrete", "continuous") for v in methods)
            or len(set(methods)) != len(methods)):
        raise ValueError("saving requires distinct discrete or continuous methods")
    sizes = _sizes(nodes, len(m.assets), "nodes")
    horizons = _sizes(periods, policy.periods, "periods")
    if (max(sizes) > 4_000 or min(horizons) < policy.start+m.horizon
            or len(methods)*len(sizes)*len(horizons) > 256):
        raise ValueError("check grid size, allow a full lifetime after implementation and at most 256 runs")
    if max(horizons) > 10000:
        raise ValueError("periods must be at most 10000")
    if sizes != [len(m.assets)] and not np.allclose(
            m.assets, np.linspace(0., m.assets[-1], len(m.assets)), rtol=1e-13, atol=0.):
        raise ValueError("changing nodes requires a uniform baseline grid")
    keys = pd.MultiIndex.from_product([methods, sizes, horizons], names=["saving", "nodes", "periods"])
    welfare = pd.DataFrame(index=pd.RangeIndex(1-m.horizon, min(horizons), name="entry"),
                           columns=keys, dtype=float)
    records = []
    for method, n in product(methods, sizes):
        # Change only the asset mesh. A calibration parameter named nodes
        # might also determine an economic primitive in the original file.
        assets = m.assets if n == len(m.assets) else tuple(np.linspace(0., m.assets[-1], n))
        household = replace(m, assets=assets, saving=method)
        for T in horizons:
            plan = replace(policy, periods=T)
            candidate = replace(economy, model=household, transition_spec=plan)
            try:
                if sched:
                    result = candidate.solve(sigma_eps=sched[-1], homotopy_schedule=sched)
                else:
                    result = candidate.solve()
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                records.append(dict(cleared=False, error=str(exc)))
                continue
            cev = result.cohorts.cev_percent
            welfare[method, n, T] = cev.reindex(welfare.index)
            records.append(dict(cleared=True, error="", impact_tax=result.path.tax.iloc[0],
                                capital=result.initial.capital, final_capital=result.terminal.capital,
                                entrant_cev=cev.at[0], oldest_cev=cev.iloc[0],
                                market_error=result.residual_history[-1], tail_error=result.tail_error,
                                iterations=len(result.residual_history)))
            del result
    meta: dict[str, Any] = dict(
        pension=policy.pension,
        start=policy.start,
        protect=policy.protect,
        ceiling=m.assets[-1],
        tol=policy.tol,
        tail_tol=policy.tail_tol,
    )
    if sched:
        meta["sigma_eps"] = float(sched[-1])
        meta["homotopy_schedule"] = tuple(sched)
    return PensionRefinement(pd.DataFrame(records, index=keys), welfare, meta)
