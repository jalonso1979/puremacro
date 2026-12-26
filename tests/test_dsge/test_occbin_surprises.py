"""Direct native parity for joint switching and changing information sets."""
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import read_occbin_mod
from puremacro.dsge.build import ModelError


ROOT = Path(__file__).resolve().parents[2]
REFS = files("puremacro.dsge").joinpath("_references")
FILE = REFS.joinpath("two_floors.mod")
SOURCE = FILE.read_text(encoding="utf-8")
ORACLE = json.loads((ROOT / "tests/fixtures/dynare_irf/occbin_two_floors.json").read_text())


def _observed_regimes(history, periods, key):
    """Realized regime uses the current forecast until the next surprise."""
    forecasts = history if isinstance(history, list) else [history]
    observed = []
    for t in range(periods):
        origin = min(t, len(forecasts)-1)
        starts = np.atleast_1d(forecasts[origin]["regimestart"+key])
        states = np.atleast_1d(forecasts[origin]["regime"+key])
        index = np.searchsorted(starts, 1+t-origin, side="right") - 1
        observed.append(states[index])
    return np.asarray(observed, dtype=bool)


@pytest.mark.parametrize(("case", "defines", "counts"), [
    ("default", None, (5, 3)), ("room", {"RATE_ROOM": 1}, (0, 1)), ("dated", {"DATED": 1}, (7, 4))
])
def test_native_two_constraints_match_all_equations_dates_and_regimes(case, defines, counts):
    m = pm.load(FILE, defines=defines)
    assert m.kind == "occbin"
    assert m.spec.constraint_names == ("RATE", "INV")
    assert m.spec.constraint_name == "RATE"
    assert m.spec.shocks == ("e", "policy_shock")
    assert sha256(FILE.read_bytes()).hexdigest() == ORACLE["source_sha256"]
    native = ORACLE[case]
    observations = np.zeros_like(np.atleast_2d(native["shocks"]))
    for t, shock, value in m.spec.surprises:
        observations[t-1, m.spec.shocks.index(shock)] = value
    np.testing.assert_allclose(observations, np.atleast_2d(native["shocks"]), rtol=0, atol=1e-15)

    result = m.run()
    assert result.converged and result.max_residual < 1e-12
    assert list(result.path.columns) == ORACLE["variables"]
    assert result.path.index.tolist() == list(range(1, 41))
    assert result.binding_history.index.equals(result.path.index)
    assert result.expected_next.index.equals(result.path.index)
    assert result.shadow_path.index.equals(result.path.index)
    np.testing.assert_allclose(result.path, native["piecewise"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.linear_path, native["linear"], rtol=0, atol=1e-12)
    a, b = (_observed_regimes(native["regimes"], 40, key) for key in ("1", "2"))
    np.testing.assert_array_equal(result.binding_history["RATE"], a)
    np.testing.assert_array_equal(result.binding_history["INV"], b)
    np.testing.assert_array_equal(result.regimes, a + 2*b)
    assert tuple(result.binding_history.sum()) == counts
    assert result.binding_periods == int((a | b).sum())

    # Independently check the lower bounds and the joint-only transfer.
    x = result.path
    p = m.spec.parameter_values
    np.testing.assert_allclose(x.r, np.maximum(-p["rbar"], x.desired_r), atol=1.e-13)
    np.testing.assert_allclose(x.inv, np.maximum(-p["ibar"], x.desired_inv), atol=1.e-13)
    np.testing.assert_allclose(x.support, np.where(a & b, -p["rebate"]*x.g, 0), atol=1.e-13)


def test_date_two_uses_its_own_forecast_even_when_both_shocks_arrive_tomorrow():
    surprise = read_occbin_mod(FILE, defines={"DATED": 1})
    baseline = read_occbin_mod(FILE).run()
    assert surprise.surprises == ((1, "e", -.04), (3, "e", .035), (3, "policy_shock", -.02),
                                  (5, "policy_shock", .01), (6, "e", -.02), (7, "e", -.02))
    dated = surprise.run()
    for path in ("path", "linear_path", "expected_next"):
        np.testing.assert_allclose(getattr(dated, path).loc[:2], getattr(baseline, path).loc[:2],
                                   rtol=0, atol=1e-13)
    assert dated.expected_next.loc[2, "x"] < -.06 and dated.path.loc[3, "x"] > .05
    y, future = dated.path, dated.expected_next
    np.testing.assert_allclose(y.pi, .99 * future.pi + .08 * y.x, rtol=0, atol=1e-13)
    np.testing.assert_allclose(y.x, future.x - .5*(y.r - future.pi) + y.g + .15*y.inv + y.support,
                               rtol=0, atol=1e-13)
    known = [t for t in range(1, 40) if t+1 not in {3, 5, 6, 7}]
    np.testing.assert_allclose(future.loc[known], y.loc[np.add(known, 1)], rtol=0, atol=1e-13)


def test_declaration_order_and_wildcard_tags():
    lines = SOURCE.splitlines()
    a = next(i for i, line in enumerate(lines) if "name 'RATE';" in line)
    lines[a], lines[a+1] = lines[a+1], lines[a]
    mixed = "\n".join(lines).replace("bind='RATE,INV'", "bind='INV, RATE'")
    m = read_occbin_mod(mixed)
    assert m.constraint_names == ("INV", "RATE")
    assert m.constraint.variable == "inv"
    m.constraints["RATE"].threshold = 0
    result = m.run()
    assert result.regimes[:6] == [3, 3, 3, 2, 2, 0]
    np.testing.assert_allclose(result.path, ORACLE["default"]["piecewise"], rtol=0, atol=1e-12)
    assert m.constraints["RATE"].threshold == pytest.approx(-.0125-1e-9)


def test_complete_four_way_replacement_can_change_one_equation_in_all_regimes():
    four = SOURCE.replace("[name='relief',relax='RATE'] support=0;",
                          "[name='relief',relax='RATE,INV'] support=0;\n"
                          "[name='relief',relax='RATE',bind='INV'] support=-.01*g;")
    result = read_occbin_mod(four, defines={"RATE_ROOM": 1}).run()
    assert result.converged and result.regimes[0] == 2
    assert result.path.support.iloc[0] == pytest.approx(.0004)
    np.testing.assert_allclose(result.path.support.iloc[1:], 0., atol=1e-14)


def test_independent_rows_and_zero_surprise():
    separate = "\n".join(s for s in SOURCE.splitlines() if "name='relief'" not in s)
    separate = separate.replace("+support;", ";").replace("g support;", "g;")
    unrestricted = read_occbin_mod(separate.replace("values (-.04)", "values 0")).run()
    assert unrestricted.converged and unrestricted.binding_periods == 0
    np.testing.assert_array_equal(unrestricted.path, 0.)
    result = read_occbin_mod(separate).run()
    expected = read_occbin_mod(FILE, params={"rebate": 0}).run()
    assert result.converged
    np.testing.assert_allclose(result.path, expected.path.drop(columns="support"), atol=1e-12)


def test_delayed_single_constraint_has_no_anticipation_and_preserves_shock_order():
    single = REFS.joinpath("investment_floor.mod").read_text(encoding="utf-8")
    reference = read_occbin_mod(single, defines={"CHOQUE_EQUIPO": 1}).run()
    delayed = read_occbin_mod(single.replace("periods 1", "periods 4"), defines={"CHOQUE_EQUIPO": 1})
    assert delayed.surprises == ((4, "e_q", pytest.approx(np.log(.7))),)
    result = delayed.run()
    assert result.converged and result.binding_history.columns.tolist() == ["INV"]
    np.testing.assert_allclose(result.path.iloc[:3], 0, atol=1e-13)
    np.testing.assert_allclose(result.expected_next.iloc[:3], 0, atol=1e-13)
    np.testing.assert_allclose(result.path.iloc[3:], reference.path.iloc[:-3], atol=1e-13)
    np.testing.assert_allclose(result.linear_path.iloc[3:], reference.linear_path.iloc[:-3], atol=1e-13)
    assert result.regimes[3:6] == [1, 1, 1]


def test_unverified_late_shock_is_retained_for_diagnostics():
    late = read_occbin_mod(SOURCE.replace("periods 1; values (-.04)", "periods 40; values (-.04)"))
    with pytest.warns(UserWarning, match="terminal"):
        result = late.run()
    assert not result.converged and result.regimes[-1] != 0
    np.testing.assert_array_equal(result.path.iloc[:-1], 0.)


@pytest.mark.parametrize(("old", "new", "message"), [
    ("bind='RATE,INV'", "bind='RATE,INV,OTHER'", "one variant"),
    ("bind='RATE,INV'", "bind='RATE,RATE'", "duplicate"),
    ("bind='RATE,INV'", "bind='RATE,'", "Empty"),
    ("bind='RATE,INV'", "bind='RATE'", "one variant"),
    ("bind='RATE,INV'", "bind='RATE',relax='RATE'", "Conflicting"),
    ("[name='relief',bind='RATE,INV'] support=-rebate*g;", "", "one variant"),
    ("name 'INV'; bind", "name 'RATE'; bind", "Duplicate OccBin constraint"),
    ("name 'INV'; bind inv < -ibar-1e-9; relax desired_inv > -ibar+1e-9;", "", "declaration"),
    ("periods 1; values (-.04)", "periods 1 2; values (-.04)", "one scalar"),
    ("periods 1; values (-.04)", "periods 1; values (-.04) .1", "one scalar"),
    ("periods 1; values (-.04)", "periods 1:2,2; values (-.04) .1", "Duplicate surprise"),
    ("periods 1; values (-.04)", "periods 1.5; values 0", "positive integer"),
    ("periods 1; values (-.04)", "periods 41; values 0", "exceeds simul_periods"),
    ("periods 1; values (-.04)", "periods 1:500000000; values 0", "positive integer"),
])
def test_invalid_or_incomplete_regime_sets_and_schedules_fail_at_read(old, new, message):
    assert old in SOURCE
    with pytest.raises(ModelError, match=message):
        read_occbin_mod(SOURCE.replace(old, new))


def test_work_limit_counts_each_replan():
    text = SOURCE.replace("periods 1; values (-.04)", "periods 1:5000; values (-.04)")
    with pytest.raises(ModelError, match="recursion work limit"):
        read_occbin_mod(text.replace("simul_periods=40", "simul_periods=5000"))
