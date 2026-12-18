"""Dynare's beginning-of-period stocks are a change of coordinates."""

import numpy as np
import pytest

from puremacro.dsge import inspect_mod, load_mod, parse_mod, read_mod
from puremacro.dsge._moments import ZeroVarianceWarning
from puremacro.dsge._utils import model_info
from puremacro.dsge.dynare import _resolve_parsed_dag_model
from puremacro.dsge.klein import BlanchardKahnError


# Dynare 7.2 / Octave 11.3: oo_.irfs.k_e and .y_e verified over four
# dates on both files. They also follow directly by substitution.
END = """
var k y;
varexo e;
model;
  k = .9*k(-1) + e;
  y = k(-1);
end;
"""
BEGIN = """
var k y;
varexo e;
predetermined_variables k;
model;
  k(+1) = .9*k + e;
  y = k;
end;
"""
COMMANDS = """
initval; k=0; y=0; end;
shocks; var e; stderr 1; end;
stoch_simul(order=1,irf=4,nograph);
"""


@pytest.mark.parametrize("source", [END, BEGIN], ids=["end", "begin"])
def test_stock_conventions_match_dynare_and_exact_irfs(source):
    source += COMMANDS
    expected = np.array([[1., 0.], [.9, 1.], [.81, .9], [.729, .81]])
    assert inspect_mod(source, ordered=True).exit_code == 0
    spec = read_mod(source)
    assert spec.timing["k"] == (-1, 0)
    np.testing.assert_allclose(spec.residuals([4, 3], [2.8, 2], [2, 0], [1]), 0, atol=1e-15)
    ordered = load_mod(source, command_mode="ordered")
    for solved in (load_mod(source), ordered, spec.solve(), _resolve_parsed_dag_model(spec._dag, {})):
        assert solved.states == ("k",)
        np.testing.assert_allclose(solved.irf("e", horizon=3)[["k", "y"]], expected, atol=1e-12)
    for model in (spec, ordered):
        with pytest.warns(ZeroVarianceWarning, match="zero for y@h=1"):
            result = model.execute_mod_commands(ordered=True).stoch_simul
        np.testing.assert_allclose(result.irfs["k_e"][:4], expected[:, 0], atol=1e-12)
        np.testing.assert_allclose(result.irfs["y_e"][:4], expected[:, 1], atol=1e-12)


@pytest.mark.parametrize("source", [END, BEGIN], ids=["end", "begin"])
def test_explosive_stock_not_reclassified_as_a_jump(source):
    with pytest.raises(BlanchardKahnError):
        load_mod(source.replace(".9", "1.1") + COMMANDS)


MIXED = """
var a k y; varexo e;
parameters rho; rho=.5;
predetermined_variables k;
model;
  # inherited = k;
  a = rho*a(-1) + e;
  k(+1) = .8*inherited + a;
  y = inherited + 2*inherited(+1);
end;
initval; a=0; k=0; y=0; end;
"""


def test_declared_stock_does_not_hide_undeclared_lags_or_retime_shocks():
    parsed = parse_mod(MIXED)
    dag = parsed["_dag"]
    assert parsed["predetermined_variables"] == ["k"]
    assert dag.local_variables["inherited"].variables() == {("k", -1)}
    assert dag.equations[0].variables() == {("a", 0), ("a", -1), ("e", 0)}
    assert dag.equations[2].variables() == {("y", 0), ("k", -1), ("k", 0)}
    assert model_info(dag).states == ("a", "k")
    for model in (load_mod(MIXED), read_mod(MIXED).solve(), _resolve_parsed_dag_model(dag, {})):
        assert model.states == ("a", "k")
        np.testing.assert_allclose(model.irf("e", horizon=2)["y"], [2., 3.6, 3.88], atol=1e-12)
    override = load_mod(MIXED, states=["k", "a"])
    assert override.states == ("k", "a")
    np.testing.assert_allclose(override.irf("e", horizon=2)["y"], [2., 3.6, 3.88], atol=1e-12)


@pytest.mark.parametrize("production", [
    "y = k + .2*k(-1);",
    "# capital = k; y = capital + .2*capital(-1);",
])
def test_normalize_before_auxiliaries_and_keep_history_in_solution_dates(production):
    source = BEGIN.replace("y = k;", production)
    spec = read_mod(source + """
        initval; k=0; y=0; end;
        histval; k(0)=1; k(-1)=2; end;
        perfect_foresight_setup(periods=4);
        perfect_foresight_solver;
    """)
    assert spec.variables == ("k", "y", "AUX_LAG_k_1")
    assert spec.histval_values == {"k": 1., "AUX_LAG_k_1": 2.}
    assert spec.solve().states == ("k", "AUX_LAG_k_1")
    path = spec.execute_mod_commands().invocations[-1].result.path
    np.testing.assert_allclose(path["y"], [1.4, 1.1, .99, .891], atol=1e-12)
    # A two-period lead under the stock convention is a single lead internally.
    ahead = read_mod(BEGIN.replace("y = k;", "y = k(+2);"))
    assert ahead.variables == ("k", "y")
    assert ahead.timing["k"] == (-1, 0, 1)


@pytest.mark.parametrize("name", ["e", "missing"])
def test_stock_must_be_endogenous(name):
    text = BEGIN.replace("predetermined_variables k;", f"predetermined_variables {name};")
    with pytest.raises(ValueError, match="predetermined_variables"):
        parse_mod(text)
    assert inspect_mod(text, ordered=True).exit_code != 0


@pytest.mark.parametrize("order", [2, 3])
def test_stock_timing_applies_before_perturbation_derivatives(order):
    source = BEGIN.replace(".9*k + e", ".9*k + .12*k^2 + .02*k^3 + e") + COMMANDS
    for solution in (load_mod(source, order=order), read_mod(source).solve(order=order)):
        rule = solution.decision_rules()
        assert solution.state_names == ("k",)
        np.testing.assert_allclose(rule.ghxx["k_k"], [.24, 0.], atol=1e-12)
        if order == 3:
            np.testing.assert_allclose(rule.ghxxx["k_k_k"], [.12, 0.], atol=1e-12)


def test_multiple_stocks_and_steady_state_levels():
    source = """
    var k h x;
    varexo e;
    predetermined_variables k h;
    model;
        k(+1)=.9*k+e;
        h(+1)=.4*h+k;
        x=k+h-STEADY_STATE(k);
    end;
    """
    spec = read_mod(source)
    np.testing.assert_allclose(
        spec.residuals([0, 0, 0], [2.8, 3.2, 4], [2, 3, 0], [1], steady_state=[1, 0, 0]),
        0, atol=1e-12,
    )
    statement = next(s for s in inspect_mod(source).statements if s.name == "predetermined_variables")
    assert statement.status == "supported"
    assert "beginning-of-period" in statement.reason


def test_no_silent_unshifted_legacy_fallback(monkeypatch):
    import puremacro.dsge.dynare as dynare

    def fail(*args, **kwargs):
        raise RuntimeError("structured parser unavailable")

    monkeypatch.setattr(dynare, "parse_mod_to_dag", fail)
    with pytest.raises(ValueError, match="predetermined_variables.*structured parser unavailable"):
        parse_mod(BEGIN)
