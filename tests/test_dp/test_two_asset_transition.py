"""Analytical restrictions and re-solved counterfactuals, with no sampled histories."""
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dp import ModelSpecError, TwoAssetJacobian, TwoAssetTransition, load_two_asset_economy

SOURCE = Path(str(files("puremacro.dp").joinpath("_examples/two_asset_hank.mod")))
TEXT = SOURCE.read_text()
T = 6


@pytest.fixture(scope="module")
def jac():
    parsed = pm.load(SOURCE)
    assert parsed.kind == "two_asset_economy"
    assert parsed.diagnose(strict=True).passed
    linear = parsed.jacobian(periods=T)
    assert isinstance(linear, TwoAssetJacobian)
    assert 1 <= linear.condition_number < 1.e5
    return linear


@pytest.fixture(scope="module")
def solution(jac):
    return jac.transition(paths={"monetary": [.001]+[0.]*(T-1), "debt": [0., .0006]+[0.]*(T-2)})


def test_timing_and_full_nonlinear_accounting(jac, solution):
    ss = jac.steady
    m, s = ss.economy, ss.levels
    x = solution
    assert isinstance(x, TwoAssetTransition)
    assert x.validate(strict=True).passed
    tab = pd.concat([x.levels, x.continuation.to_frame().T])
    np.testing.assert_allclose(tab.bonds, [m.bonds, m.bonds+.0006]+[m.bonds]*(T-1))
    np.testing.assert_allclose(tab.nominal, s.r_b+1.5*tab.pi+np.r_[.001, np.zeros(T)])
    np.testing.assert_allclose((1+tab.r_b)*(1+tab.pi), 1+np.r_[s.r_b, tab.nominal[:-1].values])
    np.testing.assert_allclose((1+tab.r_a)*np.r_[s.q, tab.q[:-1].values], tab.q+m.coupon)
    before = np.r_[m.bonds, tab.bonds[:-1].values]
    np.testing.assert_allclose(tab.Tax + tab.bonds, before*(1+tab.r_b)+m.coupon*m.consols)
    np.testing.assert_allclose(tab.income*m.mean_efficiency + tab.Tax + tab.adjustment, tab.Y)
    z = x.levels
    np.testing.assert_allclose(z.Y, z.C + z.CHI + z.adjustment, atol=1.e-8, rtol=0)
    np.testing.assert_allclose(z.q*m.consols, z.A, atol=1.e-10, rtol=0)
    np.testing.assert_allclose(z.bonds, z.B, atol=1.e-10, rtol=0)
    np.testing.assert_allclose(z.mass_zero, ss.distribution[:, 0, :].sum(), atol=1.e-11, rtol=0)
    np.testing.assert_allclose(z.C, z.C_zero+z.C_positive, atol=1.e-12)
    assert np.all(np.diff(x.residual_history)<0)
    assert x.residual_history[-1] < 1.e-9
    assert x.diagnostics.kkt.max() < .001
    assert x.diagnostics.shape[0] == T+1


def test_equilibrium_conditions_by_hand(jac, solution):
    z = solution.levels
    ss = jac.steady
    hh = ss.household.raw.hh_block
    labor_utility = np.sum(ss.distribution * hh.s_grid * hh.c_ss**(-hh.gamma))
    np.testing.assert_allclose(z.wage*z.M, (1/1.2)*labor_utility*(z.Y/ss.levels.Y)**2,
                               atol=2.e-9, rtol=0)
    y_next = np.r_[z.Y.to_numpy()[1:], ss.levels.Y]
    real_next = np.r_[z.r_b.to_numpy()[1:], solution.continuation.r_b]
    pi_next = np.r_[z.pi.to_numpy()[1:], 0.]
    np.testing.assert_allclose(np.log1p(z.pi), .1*(z.wage-1/1.2)
                               + y_next/z.Y*np.log1p(pi_next)/(1+real_next), atol=1.e-9, rtol=0)


@pytest.mark.parametrize("input_name", ["monetary", "debt"])
@pytest.mark.parametrize("date", [0, 2, T-1])
def test_jacobian_columns_against_re_solved_paths(jac, input_name, date):
    # A final-period rate affects next-period returns. Truncating the
    # household Jacobian one step early would lose this entire column.
    h = 1.e-6
    instrument = np.eye(T)[date]
    plus, minus = [jac.transition(paths={input_name:sign*h*instrument})
                   for sign in (1, -1)]
    fresh = (plus.deviations-minus.deviations)/(2*h)
    assert abs(fresh.Y.iloc[date]) > .1
    for out in jac.outputs:
        np.testing.assert_allclose(jac.matrix(out, input_name)[:, date], fresh[out],
                                   atol=2.e-5, rtol=.0004, err_msg=out)
    assert jac.matrix("Y", input_name)[0, date] != 0.
    tab = jac.apply(paths={input_name:instrument*.0001})/.0001
    np.testing.assert_allclose(tab.C+tab.CHI, tab.Y, atol=1.e-6)
    np.testing.assert_allclose(tab.B, instrument if input_name=="debt" else 0., atol=1.e-9)
    np.testing.assert_allclose(tab.A, tab.q*jac.steady.economy.consols, atol=1.e-9)


def test_reporting_and_validation_after_edits(jac, solution):
    x = solution
    p = x.levels.copy()
    p.loc[1, "C"] += .01
    assert not replace(x, levels=p).validate().passed
    assert not replace(x, continuation=x.continuation*1.1).validate().passed
    assert not replace(x, diagnostics=x.diagnostics*0).validate().passed
    assert not replace(x, residual_history=(0., 1.)).validate().passed
    assert not x.validate(tolerances={"distribution_tv": 0.}).passed
    a = jac.matrix("C", "debt")
    a[:] = 0
    assert np.max(abs(jac.matrix("C", "debt"))) > 0
    with pytest.raises(ValueError):
        jac.matrix("foreign", "monetary")


def test_no_policy_returns_stationary_levels(jac):
    x = jac.transition(paths={"debt":np.zeros(T)})
    np.testing.assert_allclose(x.deviations, 0, atol=2.e-8)
    np.testing.assert_allclose(jac.apply(paths={"monetary":np.zeros(T)}), 0, atol=0)
    assert x.continuation.name == T


def test_public_transition_and_income_normalization(tmp_path):
    path = tmp_path/"income.mod"
    path.write_text(TEXT.replace("[.8,1.2]", "[1.6,2.4]"))
    spec = pm.load(path)
    solution = spec.transition(periods=1, paths={"monetary":[.0001]})
    assert solution.validate().passed
    assert solution.levels.income.iloc[0] < .51
    assert .99 < solution.levels.Y.iloc[0] < 1.
    assert solution.levels.pi.iloc[0] < 0.
    with pytest.raises(ValueError, match="terminal"):
        spec.transition(periods=1, paths={"debt":[0.]}, terminal={"B":0.11})
    path.write_text(TEXT)
    with pytest.raises(ValueError, match="changed"):
        spec.jacobian(periods=2)


@pytest.mark.parametrize("before, after", [
    ("phi=1.5", "phi=1"), ("frisch=.5", "frisch=0"), ("markup=1.2", "markup=1"),
    ("kappa=.1", "kappa=-.5"), ("phi=1.5;", ""), ("phi=1.5", "kappa=2"),
    ("phi=1.5", "Taylor=2"), ("hank_policy;", "hank_policy; hank_policy;"),
    ("kappa=.1", "kappa=w"), ("hank_policy;", "hank_policy; end; hank_policy;"),
])
def test_bad_policy_closure_is_rejected(before, after):
    with pytest.raises(ModelSpecError):
        load_two_asset_economy(TEXT.replace(before, after))


@pytest.mark.parametrize("bad", [
    {}, {"rate":[0.]*T}, {"debt":1.}, {"debt":[.1]}, {"monetary":[0., 0., True, 0., 0., 0.]},
    {"monetary":[np.inf]*T}, {"debt":[-.09]*T}, {"debt":[.9]*T}, {"debt":[1j]*T},
    {"monetary":pd.Series(np.zeros(T), index=range(1,T+1))},
])
def test_bad_paths_fail_early(jac, bad):
    with pytest.raises(ValueError):
        jac.apply(paths=bad)
    with pytest.raises(ValueError):
        jac.transition(paths=bad)


@pytest.mark.parametrize("T_bad", [True, 1.5, 0, 257])
def test_bad_horizon(jac, T_bad):
    with pytest.raises(ValueError, match="periods"):
        jac.steady.jacobian(periods=T_bad)


def test_stationary_files_do_not_invent_policy():
    with pytest.raises(ModelSpecError, match="hank_policy"):
        pm.load(SOURCE.with_name("two_asset_economy.mod")).jacobian(periods=1)

@pytest.mark.parametrize("field", ["D_ss", "c_ss", "Va_ss", "beta", "gamma", "w_ss", "pi_s", "a_grid"])
def test_stale_household_block_is_rejected(jac, field):
    from copy import copy
    h = copy(jac.steady.household)
    block = h.raw.hh_block
    h.raw = replace(h.raw, hh_block=replace(block, **{field: 1.01*getattr(block, field)}))
    invalid = replace(jac.steady, household=h)
    assert not invalid.validate().passed
    with pytest.raises(ValueError, match="household_block"):
        invalid.jacobian(periods=2)


def test_invalid_price_and_declaration(jac):
    for method in (jac.apply, jac.transition):
        with pytest.raises(ValueError):
            method(paths={"monetary": np.full(T, 1.e308)})
    head, rest = TEXT.split("hank_policy;")
    policy, end = rest.split("end;", 1)
    with pytest.raises(ModelSpecError):
        load_two_asset_economy(head + end + "hank_policy;" + policy + "end;")
    for kappa in ("+true", "+'1'", "-False"):
        with pytest.raises(ModelSpecError):
            load_two_asset_economy(TEXT.replace("kappa=.1", "kappa="+kappa))
