"""Forecast comparisons refuse missing losses instead of ignoring the test."""
from __future__ import annotations

import numpy as np
import pytest

from puremacro.forecast.mcs import model_confidence_set
from puremacro.nowcast import combine


def _losses() -> np.ndarray:
    L = np.random.default_rng(0).standard_normal((100, 3)) ** 2
    L[:, 2] += 1.5
    return L


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_model_confidence_set_refuses_missing_losses(bad: float) -> None:
    L = _losses()
    clean = model_confidence_set(L, seed=1, n_boot=300)
    assert clean["included"].tolist() == [0, 1]
    L[17, 1] = bad
    with pytest.raises(ValueError, match=r"1 of 100 periods and in model\(s\) \[1\]"):
        model_confidence_set(L, seed=1, n_boot=300)
    kept = model_confidence_set(L[np.isfinite(L).all(axis=1)], seed=1, n_boot=300)
    assert kept["included"].tolist() == [0, 1]


@pytest.mark.parametrize("fn", [combine.model_confidence_set, combine.rank_weight])
def test_combination_weights_refuse_missing_values(fn) -> None:
    F = np.random.default_rng(1).standard_normal((40, 3))
    y = np.zeros(40)
    assert fn(F, y)["weights"].sum() == pytest.approx(1.0)
    y[-1] = np.nan
    with pytest.raises(ValueError, match="1 forecast"):
        fn(F, y)
