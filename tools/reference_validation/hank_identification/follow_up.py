"""Exploratory income refinement with a second generating resolution."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .audit import KEY, LABELS
from .solve import CENTER, EXTENDED, MAIN, REFERENCE, wider_caps


def compare(rows, extra, caps):
    """Cross two candidate grids with two targets using identical errors."""
    from .analyze import COV, POINTS, evaluate, simulation

    data = pd.concat([rows, extra, caps]).set_index(KEY)
    if not data.index.is_unique:
        raise ValueError("follow-up and original experiments overlap")
    # The original 31-state run had a saving choice above the grid.
    # Use the first wider grid with valid household and equilibrium checks.
    targets = [(*key[2:], 240) for key in wider_caps()
               if data.loc[(*key, 240), "status"] == "ok"]
    if not targets:
        raise ValueError("no supported 31-state target")
    tables, summaries, probabilities = [], [], []
    for grid in (MAIN, EXTENDED):
        predictions = data[LABELS].xs(grid, level=KEY[2:]).loc[POINTS]
        for target_grid in (REFERENCE, targets[0]):
            target = data.loc[(*CENTER, *target_grid), LABELS].to_numpy(dtype=float)
            if not np.isfinite(target).all():
                raise ValueError("unavailable follow-up target")
            settings = dict(n_e=grid[1], target_n_e=target_grid[1], target_cap=target_grid[2])
            for q in (4, 5):
                result = evaluate(target[:q], COV[:q, :q], predictions)
                scenario = f"compare_{grid[1]}_{target_grid[1]}"
                tables.append(result.assign(**settings, n_a=grid[0], a_max=grid[2],
                                            horizon=grid[3], scenario=scenario, scale=1.))
            stats, prob = simulation(target, predictions)
            summaries.append(stats[stats.generator == "reference"].assign(**settings))
            probabilities.append(prob[prob.generator == "reference"].assign(**settings))
    return (pd.concat(tables).reset_index(), pd.concat(summaries, ignore_index=True),
            pd.concat(probabilities, ignore_index=True))
