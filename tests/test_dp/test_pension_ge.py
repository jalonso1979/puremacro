"""Production, reform comparisons, parser and validation of stationary pension economies."""
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dp import (
    ModelSpecError, PensionEconomy, PensionEquilibrium, load_lifecycle, load_pension_ge,
)

EXAMPLE = Path(str(files("puremacro.dp").joinpath("_examples/pension_ge.mod")))
TEXT = EXAMPLE.read_text(encoding="utf8")


@pytest.fixture(scope="module")
def base():
    return pm.load(EXAMPLE).steady_state()


def test_loader_dispatch_calibration_and_reproducibility(tmp_path):
    path = tmp_path / "model.mod"
    path.write_text(TEXT)
    handle = pm.load(path, params={"nodes": 81, "productivity_scale": 1.5})
    assert handle.kind == "pension_ge"
    assert handle.diagnose(strict=True).metadata["calibration"]["model"]["pension"][0] == .30
    assert len(handle.spec.model.assets) == 81
    ss = handle.solve()
    assert isinstance(ss, PensionEquilibrium)
    report = ss.validate(strict=True, required=["government", "goods", "ownership", "history", "capital"])
    assert report.metadata["source_hashes"] == handle.source_hashes
    assert report.metadata["overrides"]["nodes"] == 81
    assert ss.household.model.tax == (ss.tax,)*14
    assert ss.history.iloc[-1].goods_gap == pytest.approx(0., abs=1e-9)
    with pytest.raises(ValueError, match="lifecycle"):
        handle.balance_pension()
    path.write_text(TEXT+"\n")
    with pytest.raises(ValueError, match="reload"):
        handle.steady_state()


def test_fixed_price_file_supports_budget_closure():
    m = pm.load(EXAMPLE.with_name("lifecycle_claim.mod"))
    s = m.balance_pension(bracket=(.24, .30))
    assert s.value == pytest.approx(.271557879, abs=1e-8)
    assert s.validate(strict=True).metadata["operation"] == "balance_pension"


@pytest.mark.parametrize("old,new", [
    ("tfp = productivity_scale", "tfp = true"),
    ("tfp = productivity_scale", "tfp = 1; tfp = 1.2"),
    ("alpha = 0.32", "alpha = 1"), ("depreciation = 0.08;", ""),
    ("alpha = 0.32;", "share = 0.32;"), ("pension_ge;", "solve; pension_ge;"),
    ("solve;", "solve; solve;"), ("initial_assets = 0", "initial_assets = .05"),
    ("pension_ge;", "pension_ge; end; pension_ge;"),
])
def test_invalid_declarations(old, new):
    with pytest.raises(ModelSpecError):
        load_pension_ge(TEXT.replace(old, new))


def test_strict_parser_and_equivalent_programmatic_model():
    original = load_lifecycle(EXAMPLE.with_name("lifecycle_claim.mod"))
    assert load_pension_ge(TEXT) == PensionEconomy(original, .32, .08, 1.5)
    assert load_pension_ge(TEXT, params={"productivity_scale": 1.25}).tfp == 1.25
    with pytest.raises(ModelSpecError):
        load_lifecycle(TEXT)
    with pytest.raises(ModelSpecError):
        load_pension_ge(TEXT.split("pension_ge;")[0])


@pytest.mark.parametrize("options", [
    {"initial": (0., .1)}, {"tol": 0}, {"tol": 1e-3}, {"max_evals": 1},
    {"max_evals": True}, {"initial": (2., np.nan)}, {"strict": 1},
    {"tax_bracket": (.1, 1)}, {"ratio_bracket": (1., 1.)},
    {"ratio_bracket": (0., 2.)}, {"tax_bracket": (.5, .2)}, {"initial": [True, .2]},
])
def test_search_controls(options):
    with pytest.raises(ValueError):
        load_pension_ge(TEXT).solve(**options)


def test_common_baseline_attribution_and_identity(base):
    reform = base.reform(.34, fiscal_bracket=(.10, .20))
    table = reform.summary(age=65)
    np.testing.assert_allclose(table.cev_percent, [0., 1.67118123, -3.24686550, -4.84238809], atol=1e-6)
    np.testing.assert_allclose(table.balance, [0., -.3239179, 0., 0.], atol=1e-7)
    assert table.loc["financed", "wage"] == base.wage > reform.equilibrium.wage
    assert table.loc["fixed", "tax"] == base.tax < reform.equilibrium.tax
    assert reform.equilibrium.gross_return > base.gross_return
    np.testing.assert_allclose(table.retired, [.2690363, .4214607, .42693, .5866359], atol=1e-6)
    # Multiple fiscal roots exist even when the benefit stays the same.
    same = base.reform(.30).summary(age=65)
    np.testing.assert_allclose(same.cev_percent, 0., atol=1e-9)
    np.testing.assert_allclose(same.tax, base.tax)
    with pytest.raises(ValueError, match="age"):
        reform.summary(age=72)
    with pytest.raises(ValueError):
        replace(reform, financed=replace(reform.financed, household=reform.fixed)).summary()
    with pytest.raises(ValueError):
        replace(reform, equilibrium=base).summary()


@pytest.mark.parametrize("key", ["ratio", "tax", "wage", "gross_return", "capital", "labor",
                                 "output", "consumption", "pensions", "revenue", "estates"])
def test_tampered_aggregates_fail(base, key):
    assert not replace(base, **{key: getattr(base, key)*1.01}).validate().passed


def test_invalid_trace_and_nonpositive_saving(base):
    bad = (base.ratio, base.tax, 1., 2., 3., 4., 5.)
    for records in [(), (bad,), ((np.nan,)*7, *base._trials), base._trials*2]:
        assert not replace(base, _trials=records).validate().passed
    detached = base.history
    detached.loc[:, "tax"] = .20
    assert base.validate().passed
    with pytest.raises(ValueError, match="no verified equilibrium"):
        base.economy.solve(ratio_bracket=(4., 4.05), tax_bracket=(.01, .02), strict=False)
