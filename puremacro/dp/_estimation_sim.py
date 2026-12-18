"""Fixed random streams for simulated moments and auxiliary estimators."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._expr import ModelSpecError
from ._panel import Panel
from ._results import DPSolution


def _integer(value, label, minimum):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ModelSpecError(f"{label} must be an integer >= {minimum}")


@dataclass(frozen=True)
class DPSimulation:
    """Common-random-number design for stationary simulated minimum distance.

    By default each target is the mean of one recorded expression. Supply a
    deterministic statistics(panel) -> mapping to match auxiliary estimates,
    e.g. a regression fitted separately in each simulated sample. The estimator
    averages these estimates across replications, never across stacked panels.

    Each independent panel starts from the solution's stationary distribution.
    The same child seeds are used at all parameter vectors. The reported
    sensitivity is a secant with half-width step times each parameter range.
    """

    record: Sequence[str]
    n_agents: int
    periods: int
    statistics: Callable[[Panel], Mapping[str, float]] | None = None
    seed: int = 0
    replications: int = 1
    burn_in: int = 0
    step: float = 0.025

    def __post_init__(self) -> None:
        for label in ("n_agents", "periods", "replications", "seed", "burn_in"):
            _integer(getattr(self, label), label, 0 if label in ("seed", "burn_in") else 1)
        if (isinstance(self.record, str) or not isinstance(self.record, Sequence)
                or not self.record or not all(isinstance(x, str) and x for x in self.record)
                or len(set(self.record)) != len(self.record)):
            raise ModelSpecError("record must be a nonempty sequence of distinct expressions")
        object.__setattr__(self, "record", tuple(self.record))
        if self.statistics is not None and not callable(self.statistics):
            raise ModelSpecError("statistics must be a deterministic function of a Panel")
        if not 0. < self.step <= .5:
            raise ModelSpecError("step must be in (0, .5] as a fraction of parameter range")

    def sample(self, solution: DPSolution) -> pd.DataFrame:
        """Compute one row per independent panel, reusing this design's streams."""
        if (not isinstance(solution, DPSolution) or solution._c.finite
                or solution.distribution is None or solution.method.endswith("+ks")):
            raise ModelSpecError("simulation requires one stationary DPSolution with a distribution")
        rows: list[dict[str, float]] = []
        seeds = np.random.SeedSequence(self.seed)
        for _ in range(self.replications):
            seed = int(seeds.spawn(1)[0].generate_state(1, dtype=np.uint64)[0])
            panel = solution.simulate(self.n_agents, self.periods, seed=seed, init="stationary",
                                      record=self.record, burn_in=self.burn_in)
            values = ({name: panel[name].mean() for name in self.record}
                      if self.statistics is None else self.statistics(panel))
            if (not isinstance(values, Mapping) or not values
                    or not all(isinstance(k, str) and k for k in values)
                    or (rows and values.keys() != rows[0].keys())):
                raise ModelSpecError("statistics must return the same nonempty mapping of named scalars")
            if any(np.ndim(v) != 0 or not np.isrealobj(v) for v in values.values()):
                raise ModelSpecError("statistics must return real scalar estimates")
            row = {k: float(v) for k, v in values.items()}
            if not np.isfinite(list(row.values())).all():
                raise ModelSpecError("nonfinite simulated statistic")
            rows.append(row)
        return pd.DataFrame(rows)


def _poll(loss, initial, max_evals):
    """Bounded coordinate search in the unit cube for a discontinuous objective.

    Poll all axes in both directions before moving. Keep the incumbent on ties.
    The stopping rule certifies only a discrete local comparison at the
    final mesh, never convergence of a derivative or a global optimum.
    """
    x = initial.copy()
    best = loss(x)
    seen = {tuple(x)}
    step = .25
    while step >= 2.**-11:
        candidate, value = x, best
        for j in range(len(x)):
            for direction in (-1, 1):
                trial = x.copy()
                trial[j] = np.clip(x[j] + direction*step, 0., 1.)
                if tuple(trial) in seen:
                    continue
                if len(seen) >= max_evals:
                    raise RuntimeError("simulation search exhausted max_evals before the final poll")
                seen.add(tuple(trial))
                score = loss(trial)
                if score < value:
                    candidate, value = trial, score
        if value < best:
            x, best = candidate, value
            # Previously visited locations cannot beat the current incumbent.
        else:
            step *= .5
    return x, len(seen), best
