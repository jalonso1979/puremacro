"""Group dated shock values before expanding Dynare's inclusive periods."""
from importlib.resources import files

import numpy as np
import pytest

from puremacro.dsge import inspect_mod, parse_mod, read_mod


BASE = "var x; varexo e; parameters a; a=.5; model; x=a*x(-1)+e; end;"


@pytest.mark.parametrize(("periods", "values"), [
    ("4:6, 8, 1:2", "(a/2), -1, (2*a)"),
    ("4:6 8 1:2", ".25 -1 1"),
    ("[4:6,8,1:2]", "[.25,-1,1]"),
])
def test_one_value_per_group_reaches_ordered_simulation(periods, values):
    source = BASE + f"""
        initval; x=0; e=0; end;
        shocks; var e; periods {periods}; values {values}; end;
        simul(periods=8);
    """
    assert inspect_mod(source, ordered=True).exit_code == 0
    assert parse_mod(source)["anticipated_shocks"]["e"] == {
        "periods": [1, 2, 4, 5, 6, 8], "values": [1, 1, .25, .25, .25, -1],
    }
    path = read_mod(source).execute_mod_commands(ordered=True).perfect_foresight.path
    np.testing.assert_allclose(path.x - .5*path.x.shift(fill_value=0),
                               [1, 1, 0, .25, .25, .25, 0, -1], atol=1e-10)


def test_baseline_ranges_are_the_previous_information_set_for_news():
    source = files("puremacro.dsge").joinpath("_references/dividend_news.mod").read_text(
        encoding="utf-8").replace("periods 5, 8;", "periods 4:6, 8;")
    plans = read_mod(source).execute_mod_commands(ordered=True).perfect_foresight.exogenous_plans
    np.testing.assert_allclose(plans[1].loc[4:8, "d"], [1.2, 1.2, 1.2, 1, 1.4])
    np.testing.assert_allclose(plans[3].loc[4:8, "d"], [1.2, 1.5, 1.2, 1, 1.4])
    np.testing.assert_allclose(plans[6].loc[6:8, "d"], [1.1, 1.1, 1.1])


@pytest.mark.parametrize(("values", "expected"), [
    ("-2", [-2, -2, -2, -2]),
    ("1, 2", [1, 1, 1, 2]),
    ("1 2 3 4", [1, 2, 3, 4]),
])
def test_stepped_ranges_still_accept_scalar_and_per_date_values(values, expected):
    source = BASE + f"shocks; var e periods (1:2:5 8); values {values}; end;"
    assert parse_mod(source)["anticipated_shocks"]["e"] == {
        "periods": [1, 3, 5, 8], "values": expected,
    }


def test_redeclared_dates_override_only_their_own_periods():
    source = BASE + """
        shocks; var e; periods 1:2, 4:6; values 1, 2;
        periods 2:4, 6; values 3, 4; end;
    """
    assert parse_mod(source)["anticipated_shocks"]["e"] == {
        "periods": [1, 2, 3, 4, 5, 6], "values": [1, 3, 3, 3, 2, 4],
    }


@pytest.mark.parametrize(("periods", "values"), [
    ("1:3, 5", "1 2 3"), ("3:2, 5", "1"), ("1:0:3, 5", "1, 2"),
    ("1:2, 4:5", "1 2 3 4 5"), ("1:2,,5", "1 2"), ("[1:2,5)", "1 2"),
    ("1:999999999999999999999", "1"), ("1:60000, 60001:100001", "1, 2"),
])
def test_malformed_or_oversized_ranges_never_fall_back(periods, values):
    source = BASE + f"shocks; var e; periods {periods}; values {values}; end; simul(periods=6);"
    assert inspect_mod(source, ordered=True).exit_code
    with pytest.raises(ValueError, match="[Ss]hock periods"):
        parse_mod(source)
