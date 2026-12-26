"""Closed-form identities and independently solved deterministic portfolio problems."""

from dataclasses import replace
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.sparse import issparse

import puremacro as pm
from puremacro.dp._egm_two_asset import TwoAssetEGMPlan
from puremacro.dp.two_asset_economy import TwoAssetEconomy, load_two_asset_economy

SOURCE = Path(str(files("puremacro.dp").joinpath("_examples/two_asset_economy.mod")))
TEXT = SOURCE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def baseline():
    model = pm.load(SOURCE)
    assert model.kind == "two_asset_economy" and isinstance(model.spec, TwoAssetEconomy)
    assert model.diagnose(strict=True).passed
    return model.solve()


def test_structural_prices_markets_and_budget(baseline):
    x = baseline
    q, hh = x.levels, x.household
    assert x.history.shape[0] > 1
    assert abs(x.history.bonds.iloc[0]) > 1e-4
    assert abs(x.history.consols.iloc[0]) > 1e-5
    assert_allclose(x.history.iloc[-1][["bonds", "consols"]], 0, atol=1e-8)
    assert_allclose(q.r_a*q.q, .03)
    assert_allclose(q.r_b, .024867, atol=1e-6)
    assert_allclose(q.q, .999167, atol=1e-6)
    assert_allclose(q.C + q.CHI, 1., atol=1e-9)
    assert_allclose(q.Tax, .09*q.r_b + .03*.02)
    assert_allclose(q.w + q.Tax, 1.)
    assert_allclose([hh.mean("b"), hh.mean("b(+1)")], .09, atol=1e-8)
    assert_allclose([hh.mean("a"), hh.mean("a(+1)")], .02*q.q, atol=1e-8)
    report = x.validate(required=["budget", "stationarity", "market", "accounting", "euler",
                                  "valuation", "envelope", "relative_market", "relative_accounting"],
                        strict=True)
    assert report.metadata["source_hashes"]["model"] == sha256(SOURCE.read_bytes()).hexdigest()
    assert report.metadata["calibration"]["B"] == .09
    assert not x.validate(tolerances={"euler": 1e-6}).passed
    json.dumps(report.to_dict(), allow_nan=False)


def test_debt_change_moves_both_prices(baseline):
    alternative = pm.load(SOURCE, params={"B": .1}).steady_state()
    assert_allclose(alternative.levels.B, .1, atol=1e-8)
    assert_allclose(alternative.levels.A, .02*alternative.levels.q, atol=1e-8)
    assert alternative.levels.r_b > baseline.levels.r_b
    assert alternative.levels.q < baseline.levels.q
    assert alternative.levels.Tax > baseline.levels.Tax
    assert alternative.validate().metadata["overrides"] == {"B": .1}


def test_tied_wealth_groups_reconcile(baseline):
    x = baseline
    # More than one quintile at the origin. Equal wealth ties split proportionately.
    assert x.distribution[0, 0].sum() > .2
    table = x.profile(groups=10)
    assert_allclose(table.mass, .1)
    assert_allclose(table.iloc[:, :4].sum(), 1.)
    assert_allclose(table.zero_liquid @ table.mass, x.distribution[:, 0].sum())
    assert_allclose(table.illiquid_only @ table.mass, x.distribution[1:, 0].sum())
    assert_allclose(table.binding_next @ table.mass, x.household.raw.hh_block.htm_share)
    assert_allclose(table.consumption_share.iloc[:3], table.consumption_share.iloc[0])
    assert_allclose(x.profile(1).iloc[0, :4], 1.)
    for bad in (True, 0, 3.5, 101):
        with pytest.raises(ValueError, match="groups"):
            x.profile(bad)


def test_sparse_household_matches_existing_dense_solver_and_detects_coarse_grid():
    # This grid clears markets but fails strict off-grid KKT acceptance.
    spec = load_two_asset_economy(SOURCE, params={"nodes": 12})
    x = spec.solve(strict=False)
    assert not x.validate().passed
    with pytest.raises(ValueError, match="euler"):
        x.validate(strict=True)
    h = x.household
    plan = TwoAssetEGMPlan(h._c.model.check())
    independent = plan.solve_household(h.params, tol=spec.tol)
    assert issparse(h.raw.hh_block.Lambda)
    assert h.raw.hh_block.Lambda.nnz <= 8 * x.distribution.size
    assert_allclose(h.raw.hh_block.Lambda.toarray(), independent.hh_block.Lambda, atol=1e-13)
    assert_allclose(x.distribution, independent.hh_block.D_ss, atol=1e-12)
    assert_allclose(h.V, independent.V, atol=1e-10)
    assert_allclose(h.raw.c, independent.c, atol=1e-12)


def test_mutations_invalidate_report(baseline):
    from copy import copy

    altered = baseline.levels.copy()
    altered["q"] *= 1.01
    assert not replace(baseline, levels=altered).validate().passed
    h = copy(baseline.household)
    h.distribution = np.roll(h.distribution, 1, axis=0)
    assert not replace(baseline, household=h).validate().passed
    h = copy(baseline.household)
    h.raw = replace(h.raw, c=h.raw.c * 1.1)
    assert not replace(baseline, household=h).validate().passed


@pytest.mark.parametrize("before, after", [
    ("two_asset_economy;", "market_block;"),
    ("two_asset_economy;", "two_asset_economy; two_asset_economy;"),
    ("consols=U;", ""),
    ("output=1;", "output=1; output=2;"),
    ("coupon=.03;", "coupon=-.03;"),
    ("bonds=B;", "bonds=2;"),
    ("bonds=B;", "bonds=false;"),
    ("consols=U;", "consols=w;"),
    ("price_guess=1;", "price_guess=.2;"),
    ("bond_guess=.025;", "bond_guess=.04;"),
    ("nodes=36;", "nodes=2000;"),
    ("U=.02;", "U=w;"),
    ("[.9,.1],[.1,.9]", "[1,0],[0,1]"),
    ("[.8,1.2]", "[-.8,1.2]"),
    ("choose a(+1), b(+1);", "choose b(+1);"),
    ("-chi;", "+chi;"),
    ("crra(c,gamma)", "crra(c,w)"),
    ("+w*z", "+w*z*2"),
    ("method=egm", "method=vfi"),
    ("method=egm", "method=egm,distribution=false"),
])
def test_reject_unsupported_declarations(before, after):
    assert before in TEXT
    with pytest.raises(ValueError):
        load_two_asset_economy(TEXT.replace(before, after))


def test_overrides_before_evaluation_and_no_endogenous_override(tmp_path):
    source = TEXT.replace("bonds=B;", "bonds=B+.01;")
    spec = load_two_asset_economy(source, params={"B": .11})
    assert_allclose(spec.bonds, .12)
    assert "consol" in spec.explain()
    for bad in ({"r_b": .05}, {"w": 1}, {"nodes": True}, {"other": 1}):
        with pytest.raises(ValueError):
            load_two_asset_economy(source, params=bad)
    path = tmp_path / SOURCE.name
    path.write_text(TEXT)
    model = pm.load(path)
    path.write_text(source)
    with pytest.raises(ValueError, match="reload"):
        model.solve()


def test_reject_unresolved_equilibrium():
    source = TEXT.replace("max_evals=40", "max_evals=1")
    with pytest.raises(RuntimeError, match="markets failed"):
        load_two_asset_economy(source, params={"nodes": 10}).solve(strict=False)
    with pytest.raises(ValueError, match="euler"):
        load_two_asset_economy(TEXT, params={"nodes": 12}).solve()


@pytest.mark.parametrize("field,check", [("V", "valuation"), ("Va", "envelope"), ("Vb", "envelope")])
def test_bad_household_values_fail_even_with_unchanged_decisions(baseline, field, check):
    from copy import copy

    h = copy(baseline.household)
    original = h.raw
    value = getattr(original, field)
    for wrong, code in ((value + 1, check), (value[:-1], "domain"), (np.full_like(value, np.nan), "domain")):
        h.raw = replace(original, **{field: wrong})
        report = replace(baseline, household=h).validate()
        assert any(c.code == code and c.status == "fail" for c in report.checks)


def _rescaled(units, debt, consols, xtol=1e-8, max_evals=40):
    options = f"tol={1e-9*units},xtol={xtol},max_evals={max_evals}"
    text = (TEXT.replace("output=1;", f"output={units};")
            .replace("state a=.8*", f"state a={.8*units}*")
            .replace("state b=.9*", f"state b={.9*units}*")
            .replace("tol=1e-9,xtol=1e-8,max_evals=40", options))
    params = {"a_bar": .25*units, "B": debt*units, "U": consols*units}
    return load_two_asset_economy(text, params=params)


@pytest.mark.parametrize("units,xtol", [(1., .5), (1e-8, 1e-8)])
def test_absolute_tolerance_cannot_hide_unmet_asset_demand(units, xtol):
    # Both supplies exceed demand by over 75% at the starting prices, even
    # though the absolute excess demands are already below xtol.
    model = _rescaled(units, .4, .3, xtol=xtol, max_evals=1)
    with pytest.raises(RuntimeError, match="markets failed"):
        model.solve()


def test_prices_unchanged_in_small_units(baseline):
    x = _rescaled(1e-8, .09, .02).solve()
    prices = ["r_a", "r_b", "q"]
    assert len(x.history) > 1
    assert_allclose(x.levels[prices], baseline.levels[prices], atol=1e-9, rtol=0)


def test_unit_free_checks_recomputed_on_validation(baseline):
    # Make the absolute tests permissive. Relative failures still invalidate
    # the result even if prices and policy arrays are left unchanged.
    m = replace(baseline.economy, xtol=.5, bonds=.4, consols=.3, output=1.01)
    report = replace(baseline, economy=m).validate()
    failures = {c.code for c in report.checks if c.status == "fail"}
    assert {"relative_market", "relative_accounting"} <= failures
    assert failures.isdisjoint({"market", "accounting"})


def test_wealth_ties_use_economic_totals_despite_roundoff():
    text = (TEXT.replace(".8*linspace(0,1,nodes)^2", ".0005*linspace(0,40,41)^2")
            .replace(".9*linspace(0,1,nodes)^1.5", ".0005*linspace(0,42,43)^2"))
    x = load_two_asset_economy(text).solve()
    profile = x.profile(groups=100)
    # Rebuild wealth from integer squares to avoid rounding economic ties
    # differently for households with different portfolios.
    a = np.arange(41)[:, None]**2
    wealth = a + np.arange(43)[None, :]**2
    d = x.distribution.sum(axis=2)
    reference = np.zeros(100)
    edges = np.arange(101)/100
    before = 0.
    for level in np.unique(wealth):
        weight = d * (wealth == level)
        mass = weight.sum()
        if mass > 0:
            overlap = np.clip(edges-before, 0., mass)
            reference += np.diff(overlap) * (weight*a).sum()/mass
            before += mass
    assert_allclose(profile.illiquid_share, reference/(d*a).sum(), atol=1e-12, rtol=0)
