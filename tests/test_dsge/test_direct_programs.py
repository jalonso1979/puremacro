"""The Dynare display rule is separate from numerical response storage."""
from __future__ import annotations

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import allow_structural_singularity, inspect_mod, read_mod
from puremacro.dsge.cli import run_cli
from puremacro.dsge._mod_execution import ModExecutionError

pytestmark = [
    pytest.mark.filterwarnings("ignore:klein_solve"),
    pytest.mark.filterwarnings("ignore:forecast-error variance is zero"),
    pytest.mark.filterwarnings("ignore:Unit root"),
    pytest.mark.filterwarnings("ignore:Model is structurally singular"),
]

BASE = """
var gap pi;
varexo e other;
model(linear);
gap = .5*gap(-1)-e;
pi = gap(-1)+other;
end;
shocks; var e = 1; var other = 0; end;
"""


def panels(result, **kwargs):
    import matplotlib.pyplot as plt

    fig = result.plot(**kwargs)
    if fig is None:
        return {}
    try:
        loc = plt.rcParams["axes.titlelocation"]
        return {ax.get_title(loc=loc): ax.lines[0].get_data() for ax in fig.axes if ax.get_visible()}
    finally:
        plt.close(fig)


def test_threshold_is_inclusive_and_only_sees_requested_dates():
    study = read_mod(BASE + """
        stoch_simul(order=1,irf=1,irf_plot_threshold=1) pi gap;
        stoch_simul(order=1,irf=2) pi gap;
        stoch_simul(order=1,irf_plot_threshold=1.01);
    """).execute_mod_commands()
    a, b, c = study.invocations
    assert a.result.irfs["pi_e"].iloc[1] == -1
    assert list(panels(a.result)) == ["gap to e"]
    assert list(panels(a.selected_result)) == ["gap to e"]
    assert b.effective_options["irf_plot_threshold"] == 1
    shown = panels(b.selected_result)
    assert list(shown) == ["pi to e", "gap to e"]
    np.testing.assert_allclose(shown["gap to e"], [[1, 2], [-1., -.5]])
    assert not panels(c.selected_result)
    np.testing.assert_allclose(c.selected_result.irfs["pi_e"], [0., -1.])
    np.testing.assert_allclose(study.stoch_simul.irfs["gap_e"], [-1., -.5, -.25])


@pytest.mark.parametrize("prefix", ["", "steady;"])
def test_plot_defaults_to_requested_variables_on_full_and_selected_results(prefix):
    run = read_mod(BASE + prefix + "stoch_simul(order=1,irf=2) pi;").execute_mod_commands()
    last = run.invocations[-1]
    for result in (run.stoch_simul, last.result, last.selected_result):
        assert list(panels(result)) == ["pi to e"]
    assert "gap_e" in last.result.irfs
    assert list(panels(last.result, variables=["gap"])) == ["gap to e"]


def test_zero_threshold_keeps_zero_response_but_skips_inactive_shocks(tmp_path):
    source = tmp_path / "prices.mod"
    source.write_text(BASE + """
        steady;
        stoch_simul(order=1,irf=1) pi;
        shocks; var other=1; var e=0; end;
        stoch_simul(order=1,irf=1,irf_plot_threshold=0,nograph) gap pi;
        stoch_simul(order=1,irf=0);
    """)
    _, a, b, c = pm.dynare(source).invocations
    assert a.effective_options["irf_plot_threshold"] == 1e-10
    assert not panels(a.selected_result)
    assert list(panels(b.selected_result)) == ["gap to other", "pi to other"]
    assert not panels(b.selected_result, shocks=["e"])
    assert not panels(c.selected_result)
    assert set(b.selected_result.irfs) == {"gap_e", "pi_e", "gap_other", "pi_other"}


@pytest.mark.parametrize("option", ["=-1", "=1e309", "", "=rho", "=(1,2)", "=0,irf_plot_threshold=1"])
def test_reject_invalid_display_options_before_solving(option):
    source = BASE + f"stoch_simul(order=1,irf_plot_threshold{option});"
    assert inspect_mod(source, ordered=True).exit_code != 0


def test_quoted_comments_tex_tables_and_collection(tmp_path):
    source = tmp_path / "labels.mod"
    source.write_text(r"""
        var y_gap $y$ (long_name='// demand & growth 5%');
        varexo e (long_name='shock');
        parameters rho $\rho$ (long_name='persistence');
        rho=.8;
        model; [name='rate /* net */'] y_gap=rho*y_gap(-1)+e; end;
        write_latex_parameter_table;
        write_latex_dynamic_model;
        write_latex_definitions;
        collect_latex_files;
    """)
    (tmp_path / "other.tex").write_text("Do not collect")
    table, equations, definitions, doc = pm.dynare(source).invocations
    assert r"0.800 & persistence" in table.result
    assert r"{\rho}" in table.result
    assert r"// demand \& growth 5\%" in definitions.result
    assert "t-1" in equations.result
    assert "Do not collect" not in doc.result
    assert all(doc.result.count(inv.result) == 1 for inv in (table, equations, definitions))
    assert doc.result.count(r"\begin{document}") == 1
    assert run_cli(["execute", str(source), "--outdir", str(tmp_path), "--quiet"]) == 0
    assert (tmp_path / "invocation_3_collect_latex_files.tex").read_text() == doc.result


@pytest.mark.parametrize("cmd", ["collect_latex_files", "write_latex_definitions gap",
                                 "write_latex_parameter_table(unknown)"])
def test_invalid_tex_output_is_blocked(cmd):
    assert inspect_mod(BASE + cmd + ";", ordered=True).exit_code


NOMINAL = """
var p lp; varexo e;
model;
 p=p(-1)*exp(e);
 lp=log(p);
end;
steady_state_model;
 p=2; lp=log(p);
end;
stoch_simul(order=1,irf=3);
"""


def test_explicit_nonlinear_price_level_normalization():
    result = read_mod(NOMINAL).execute_mod_commands().invocations[-1].selected_result
    np.testing.assert_allclose(result.irfs["lp_e"], 1.)
    np.testing.assert_allclose(result.irfs["p_e"], 2.)
    with allow_structural_singularity(False), pytest.raises(ModExecutionError, match="singular"):
        read_mod(NOMINAL).execute_mod_commands()


@pytest.mark.parametrize("change", [
    ("steady_state_model", "initval"),
    ("p=2; lp=log(p);", "p=2; lp=0.1;"),
    ("p=2; lp=log(p);", "p=1;"),
])
def test_no_inferred_normalization_for_missing_or_inconsistent_level(change):
    source = NOMINAL.replace(*change)
    with pytest.raises((ModExecutionError, ValueError)):
        read_mod(source).execute_mod_commands()
