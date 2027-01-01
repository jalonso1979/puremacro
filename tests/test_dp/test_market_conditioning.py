"""Equivalent equations must yield the same physical transition and checks."""

from importlib.resources import files

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro import dp


PATH = files("puremacro.dp").joinpath("_examples/implicit_tax.mod")
DEBT = {"B": .15}


@pytest.mark.pyodide_smoke
def test_matched_markets_are_available_at_preflight():
    model = pm.load(PATH, params=DEBT)
    pd.testing.assert_frame_equal(model.structure(), model.spec.market_structure())
    report = model.diagnose().summary()
    assert "Structural rank 3/3" in report
    assert "government budget (line" in report
    assert "Numerical rank" in report
    for opts in ({"all_dates": True}, {"static": True}):
        with pytest.raises(ValueError, match="Dynare"):
            model.structure(**opts)


@pytest.fixture(scope="module")
def debt_path():
    return pm.load(PATH, params=DEBT).solve()


@pytest.mark.parametrize("factor", [-2., .01, 100., None])
def test_market_units_do_not_change_the_allocation(factor, debt_path):
    text = PATH.read_text()
    if factor is None:
        text = text.replace("assets = K + B", "assets/(K+B) = 1")
    else:
        text = text.replace("assets = K + B", f"0 = {factor}*(assets-K-B)")
        text = text.replace("rebate + r*B = revenue", f"{factor}*(rebate+r*B-revenue) = 0")
    model = dp.load_economy(text, params=DEBT)
    result = model.solve()
    for field in ("initial", "terminal"):
        np.testing.assert_allclose(getattr(result, field).levels, getattr(debt_path, field).levels,
                                   atol=1e-8, rtol=0)
    p = result.path
    np.testing.assert_allclose(p, debt_path.path, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.welfare_percent, debt_path.welfare_percent, atol=1e-8)
    np.testing.assert_allclose(p.assets - p.K, DEBT["B"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(p.rebate + p.r * DEBT["B"], p.revenue, atol=1e-8, rtol=0)
    # The solver's scaling must never change the public units of each residual.
    raw = (p.assets / (p.K + DEBT["B"]) - 1 if factor is None
           else -factor * (p.assets - p.K - DEBT["B"]))
    np.testing.assert_allclose(result.markets.K, model.market_structure().loc["K", "sign"] * raw,
                               atol=1e-14, rtol=0)
    assert result.markets.abs().max().max() < model.tol
    assert result.checks.abs().max().max() < model.tol


@pytest.mark.parametrize("indirect", [False, True])
def test_small_market_in_model_units_cannot_mask_a_large_policy_error(indirect, debt_path):
    text = PATH.read_text()
    rule = "tau - persistence*tau(-1) - (1-persistence)*target"
    if indirect:
        text = text.replace("model;", f"model;\n    gap = {rule};\n    stock = K;")
        text = text.replace("assets = K + B", "assets = stock + B")
        rule = "gap"
    text = text.replace("tau - persistence*tau(-1) = (1-persistence)*target",
                        f"0 = 1e-13*({rule})")
    result = dp.load_economy(text, params=DEBT).solve()
    assert result.path.tau.iloc[0] == pytest.approx(.085, abs=1e-9)
    np.testing.assert_allclose(result.path[["K", "tau", "C", "rebate"]],
                               debt_path.path[["K", "tau", "C", "rebate"]], atol=1e-8, rtol=0)
