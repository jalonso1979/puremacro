"""Independent checks of date-aware deflation and multi-period expectations."""
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import inspect_mod, load_mod, read_mod
from puremacro.dsge._parser import parse_mod_to_dag

SOURCE = Path(str(files("puremacro.dsge").joinpath("_references/trend_growth.mod")))
TEXT = SOURCE.read_text(encoding="utf8")


def test_level_equations_match_direct_stationary_model_with_recalibration():
    stationary = (TEXT.replace("trend_var(growth_factor=g) A;", "")
                  .replace("var(deflator=A)", "var")
                  .replace("keep*k(-1) + A", "keep*k(-1)/g + 1")
                  .replace("ratio = k/A", "ratio = k"))
    assert pm.dynare.inspect(SOURCE).exit_code == 0
    for g in [1.02, 1.04]:
        r = pm.dynare(SOURCE, params={"gross": g})
        alternative = read_mod(stationary, params={"gross": g}).execute_mod_commands(ordered=True)
        assert r.check.is_determinate
        k = 1/(1-.9/g)
        np.testing.assert_allclose(r.steady, [g, k, k])
        assert r.stoch_simul.irfs["k_e"].iloc[0] == pytest.approx(-.01*.9*k/g**2)
        for key, series in r.stoch_simul.irfs.items():
            np.testing.assert_allclose(series, alternative.stoch_simul.irfs[key], atol=1e-12)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_dated_money_over_technology_deflator(k):
    # M(t-1)/A(t) at t+k uses future money growth through t+k-1.
    src = f"""
    var m g;
    trend_var(growth_factor=g) A;
    trend_var(growth_factor=m) M;
    var(deflator=M(-1)/A) p;
    model;
        g=1.02;
        m=1.05;
        p=p(+{k}) + M(-1)/A;
    end;
    """
    from puremacro.dsge._parser import Parser, Tokenizer
    parser = Parser(Tokenizer(src).tokenize(), raw_text=src, collect_only=True)
    p = parser.parse().equations[-1]
    values = {("p", 0): 1.5, ("p", k): 3.4}
    for t in range(k + 1):
        values["g", t] = 1.01 + t*.05
        values["m", t] = 1.07 + t*.04
    future = np.prod([values["m", t] for t in range(1, k)]) / np.prod(
        [values["g", t] for t in range(1, k+1)])
    expected = (1.5 - 1)/values["m", 0] - 3.4*future
    assert p.eval(values, {}) == pytest.approx(expected)


def test_additive_growth_and_shifted_model_locals():
    src = """
    parameters a g;
    a=.6; g=.02;
    log_trend_var(log_growth_factor=g) L;
    var(log_deflator=L) x;
    varexo e;
    model;
      # gap = x - L;
      x = a*x(-1) + (1-a)*L + e;
    end;
    steady_state_model; x=-a*g/(1-a); end;
    shocks;var e;stderr .01;end;
    stoch_simul(order=1,irf=3);
    """
    a = load_mod(src)
    np.testing.assert_allclose(a.steady_state["x"], -.03)
    alternate = src.replace("a*x(-1) + (1-a)*L", "L+a*(gap(-1)-g)")
    b = load_mod(alternate)
    np.testing.assert_allclose(a.stoch_simul(irf=3).irfs["x_e"], .01*.6**np.arange(4))
    np.testing.assert_allclose(a.stoch_simul(irf=3).irfs["x_e"], b.stoch_simul(irf=3).irfs["x_e"])


def test_declared_deflator_changes_with_predetermined_stock_timing():
    beginning = (TEXT.replace("var ratio;", "var ratio; predetermined_variables k;")
                 .replace("k = keep*k(-1)", "k(+1) = keep*k").replace("ratio = k/A", "ratio = k(+1)/A"))
    a = read_mod(beginning).execute_mod_commands(ordered=True)
    b = pm.dynare(SOURCE)
    for key in a.stoch_simul.irfs:
        np.testing.assert_allclose(a.stoch_simul.irfs[key], b.stoch_simul.irfs[key])


def test_multiplicative_symbolic_powers_and_trend_lags():
    src = """
    parameters a gross;
    trend_var(growth_factor=exp(gross)) A;
    var(deflator=A) k;
    model;
        k=k(-1)^a*A^(1-a);
    end;
    """
    eq = parse_mod_to_dag(src).equations[0]
    for a, rate in [(.3, .01), (.4, .03)]:
        np.testing.assert_allclose(
            eq.eval({("k",-1): 1.2, ("k",0): 1.5}, {"gross":rate, "a":a}),
            1.5-(1.2/np.exp(rate))**a)


@pytest.mark.parametrize(("old", "new"), [
    ("growth_factor=g", "growth_factor=unknown"),
    ("growth_factor=g", "growth_factor=log(g,2)"),
    ("growth_factor=g", "log_growth_factor=g"),
    ("deflator=A", "deflator=unknown"),
    ("deflator=A", "deflator=A(-70)"),
    ("deflator=A", "log_deflator=A"),
    ("deflator=A", "log,deflator=A"),
    ("+ A;", "+ 1;"),
    ("keep*k(-1)", "keep*log(k(-1))"),
    ("ratio = k/A", "ratio = k"),
    ("model;", "model(linear);"),
    ("var ratio;", "var ratio; var(deflator=A) k;"),
    ("ratio = k/A", "ratio = k/A(-1000000)"),
])
def test_inconsistent_or_unsupported_declarations_stop_before_execution(old, new):
    assert old in TEXT
    source = TEXT.replace(old,new)
    report = inspect_mod(source, ordered=True)
    assert report.exit_code and report.issues
    with pytest.raises((ValueError, RuntimeError)):
        read_mod(source)


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("trending", [False, True])
def test_joint_multiperiod_payoff_retains_conditional_variance(order, k, trending):
    # The unconditional mean of E_t[x(t+k)^2] is Var(x), by the tower property.
    # Squaring the separately forecast x instead loses the conditional variance.
    if trending:
        header = "trend_var(growth_factor=1.02) A; var(deflator=A) x;"
        law = "x=.5*x(-1)*1.02 + A*e;"
        level = f"(x(+{k})/A(+{k}))"
    else:
        header, law, level = "var x;", "x=.5*x(-1)+e;", f"x(+{k})"
    src = f"""
    {header} var q; varexo e;
    model; {law} q={"x/A" if trending else "x"}+{level}^2; end;
    steady_state_model; x=0; q=0; end;
    shocks; var e; stderr .1; end;
    """
    model = load_mod(src, order=order)
    q = model.theoretical_moments().moments.loc["q","Mean"]
    np.testing.assert_allclose(q, .1**2/(1-.5**2), atol=1e-12)



def test_stationary_source_export_preserves_tags_locals_and_solution():
    from puremacro.dsge import detrend_bgp
    source = TEXT.replace("model;\n    [name=", "model;\n    # investment = A;\n    [name=").replace(
        "keep*k(-1) + A", "keep*k(-1) + investment")
    output = detrend_bgp(source)
    assert "trend_var" not in output and "deflator" not in output
    assert "[name='Capital in levels']" in output
    spec = read_mod(output)
    r = spec.execute_mod_commands(ordered=True)
    np.testing.assert_allclose(r.stoch_simul.irfs["k_e"], pm.dynare(SOURCE).stoch_simul.irfs["k_e"])


def test_metadata_only_trend_cannot_be_executed_with_implicit_unit_growth():
    from puremacro.dsge import detrend_bgp
    source = TEXT.replace("(growth_factor=g)", "")
    assert detrend_bgp(source) == source
    with pytest.raises(ValueError, match="growth_factor"):
        load_mod(source)


def test_stationary_export_with_reporting_locals_preserves_steady_state():
    from puremacro.dsge import detrend_bgp
    original = TEXT.replace("ratio = k;", "ratio = k; extra = ratio / g;")
    assert "extra" in original
    exported = detrend_bgp(original)
    assert "extra" in exported
    results = read_mod(exported).execute_mod_commands()
    assert results.steady["ratio"] == pytest.approx(8.5)
