"""Path timing, source accounting, Dynare parity and constraint diagnostics.

The frozen fixtures/recursive_growth.json was exported in Octave with Dynare
7.2 from _references/recursive_growth.mod. To reproduce, invoke Dynare on a
trusted copy in a scratch directory. Use the source SHA-256, M_.Sigma_e(1,1)
for the variance, oo_.dr.ys for the solved steady state and oo_.irfs.<name>_e
for each variable in M_.endo_names. The original file requests order 1, 12
periods. The first element is impact. No PureMacro output formed this fixture.
"""

import hashlib
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge.local_global import solve_local_global
from puremacro.dsge.paths import simulate_local_global

ROOT = files("puremacro.dsge").joinpath("_references")
GROWTH = ROOT.joinpath("recursive_growth.pm")


@pytest.fixture(scope="module")
def growth():
    return solve_local_global(
        GROWTH,
        points=[[0.16, 0.01], [0.23, -0.04]],
        local_order=2,
        orders=(8, 4),
        tol=1e-8,
        audit_quadrature_order=5,
        strict=True,
    )


@pytest.fixture(scope="module")
def capacity():
    return solve_local_global(
        ROOT.joinpath("recursive_capacity.pm"),
        points=[[0, -0.15], [0.06, -0.12], [0.05, 0]],
        orders=(17, 33),
        basis="linear",
        tol=1e-7,
        project_bounds=True,
        audit_tol=0.003,
        audit_quadrature_order=5,
        strict=True,
    )


def _exact(innovations, k, a, alpha=0.33, beta=0.95, rho=0.5):
    path = []
    for e in innovations:
        a = rho * a + e
        y = np.exp(a) * k**alpha
        k = alpha * beta * y
        path.append([y, y - k, k, a])
    return np.array(path)


def test_growth_linear_irfs_match_stock_dynare_and_global_levels_match_exact(growth):
    data = json.loads(
        Path(__file__).with_name("fixtures").joinpath("recursive_growth.json").read_text()
    )
    source = ROOT.joinpath("recursive_growth.mod").read_bytes()
    assert hashlib.sha256(source).hexdigest() == data["source_sha256"]
    assert data["dynare_version"] == "7.2" and data["periods"] == 12
    assert data["order"] == 1 and data["impact"] == 0 and data["shock"] == "e"
    eps = np.r_[data["shock_size"], np.zeros(11)]
    p = simulate_local_global(growth, eps, strict=True)
    assert p.passed and p.source_passed
    assert list(p.linear_irf.columns) == ["y", "c", "k", "a"]
    np.testing.assert_allclose(p.linear_irf, pd.DataFrame(data["irfs"]), atol=1e-10, rtol=0)
    np.testing.assert_allclose(p.initial_lags, [data["steady_state"]["k"], 0.0], atol=1e-13)
    np.testing.assert_allclose(p.responses.loc["local_1", "k"], p.linear_irf.k, atol=1e-13)
    # Exact production includes the exponential of the innovation. Its
    # first-order DR approximation is deliberately reported separately.
    assert p.responses.loc[("local_1", 0), "y"] > p.linear_irf.y.iloc[0] + 1.0e-4
    exact = _exact(eps, p.initial_lags.k, 0.0)
    np.testing.assert_allclose(p.levels.loc["global"], exact, atol=1.0e-5, rtol=0)
    for method in ("local_1", "local_2", "global"):
        levels = p.levels.loc[method]
        np.testing.assert_allclose(levels.y, levels.c + levels.k, atol=1e-14, rtol=0)
        lag = np.r_[p.initial_lags.k, levels.k[:-1]]
        np.testing.assert_allclose(levels.y, np.exp(levels.a) * lag**0.33, atol=1e-14, rtol=0)
        np.testing.assert_allclose(p.states.loc["shock"].loc[method, "k(-1)"], lag)
    assert p.diagnostics.loc["shock"].loc["global"].passed.all()
    assert p.constraints.empty and p.binding_dates.empty
    assert not p.summary_frame.loc[("shock", "local_1"), "passed"]
    assert p.summary_frame.loc[("shock", "local_2"), "max_kkt_residual"] < 1.0e-6
    assert len(p.to_frame()) == 6
    assert "global experiment passed True" in p.summary()


def test_common_dated_nonzero_baseline_and_pruned_response(growth):
    idx = pd.period_range("2026Q4", periods=4, freq="Q")
    b = pd.DataFrame({"e": [0.011, -0.016, 0.0, 0.028]}, index=idx)
    e = b.copy()
    e.iloc[1, 0] += 0.02
    p = simulate_local_global(growth, e, baseline=b, strict=True)
    assert p.linear_irf.index.equals(idx)
    np.testing.assert_allclose(p.pruned_irf.iloc[0], 0.0, atol=1e-14)
    for method in ("local_1", "local_2", "global"):
        np.testing.assert_allclose(p.responses.loc[method].iloc[0], 0.0, atol=1e-14)
    sim = growth.local_solution.simulate
    expected = (
        sim(4, shocks=e.to_numpy(), burn=0).to_frame()
        - sim(4, shocks=b.to_numpy(), burn=0).to_frame()
    )
    np.testing.assert_allclose(p.pruned_irf, expected[p.pruned_irf.columns], atol=1e-14)
    np.testing.assert_allclose(
        p.responses.loc["global"],
        _exact(e.e, p.initial_lags.k, 0) - _exact(b.e, p.initial_lags.k, 0),
        atol=1.0e-5,
        rtol=0,
    )
    assert not np.allclose(p.pruned_irf, p.linear_irf, rtol=0, atol=1.0e-7)
    e.iloc[:, 0] = 0.987
    b.iloc[:, 0] = 0.876
    assert p.innovations.e.iloc[0] == 0.011 and p.baseline_innovations.e.iloc[0] == 0.011


def test_custom_lags_apply_before_impact_and_audit_uses_future_quadrature(growth):
    eps = [0.011, -0.016, 0.02]
    k, a = 0.205, -0.025
    p = simulate_local_global(growth, eps, initial_lags={"k": k, "a": a}, strict=True)
    np.testing.assert_allclose(p.levels.loc["global"], _exact(eps, k, a), atol=1e-5, rtol=0)
    replay = simulate_local_global(growth, eps, initial_lags=p.initial_lags, strict=True)
    np.testing.assert_allclose(replay.levels, p.levels)
    assert p.states.loc[("shock", "global", 0), "a"] == pytest.approx(0.5 * a + eps[0])
    # The residual at impact is an expectation. Realized later shocks
    # cannot influence it, even at the last reported date.
    other = simulate_local_global(growth, eps[:1], initial_lags={"k": k, "a": a})
    for method in ["local_1", "local_2", "global"]:
        i = ("shock", method, 0)
        np.testing.assert_allclose(p.residuals.loc[i], other.residuals.loc[i], atol=1e-14)
    # Pruning evaluates the cross derivative around the supplied capital.
    expected = p.initial_lags.k - growth.local_policy.steady_controls[0]
    yss = growth.local_solution.steady_state.y
    diff = yss * (eps[0] + 0.5 * ((0.5 * a + eps[0]) ** 2 - (0.5 * a) ** 2))
    diff += 0.33 * yss / growth.local_policy.steady_controls[0] * expected * eps[0]
    assert p.pruned_irf.y.iloc[0] == pytest.approx(diff, abs=1e-12)


def test_capacity_shutdown_reopening_and_counterfactual_baseline(capacity):
    p = simulate_local_global(capacity, [-0.15, -0.04] + [0.0] * 6, strict=True)
    assert p.passed and p.audit_tol == 0.003 and p.pruned_irf is None
    assert p.binding_dates.index.tolist() == [
        ("shock", "global", 0, "k"),
        ("shock", "global", 1, "k"),
    ]
    assert p.binding_dates.at_lower.all() and not p.binding_dates.at_upper.any()
    levels = p.levels.loc["global"]
    np.testing.assert_allclose(levels.k[:2], 0.0, atol=1e-10)
    assert levels.k.iloc[2] == pytest.approx(0.008355, abs=1e-6)
    assert p.responses.loc[("global", 0), "k"] == pytest.approx(-0.05, abs=1e-6)
    assert p.levels.loc[("local_1", 0), "k"] < -0.013
    d = p.summary_frame.loc["shock"]
    assert d.loc["local_1", "first_exit"] == 1 and d.loc["local_1", "infeasible_dates"] == 3
    assert d.loc["local_1", "max_violation"] > 0.022
    assert d.loc["global", "max_kkt_residual"] < 0.00004
    assert p.residuals.loc[("shock", "global", 0), "adjustment"] > 0.03
    assert p.kkt_residuals.loc[("shock", "global", 0), "adjustment"] == pytest.approx(0.0)
    # Even tolerating a large KKT residual cannot turn a negative control
    # into a feasible choice or a binding lower bound.
    loose = simulate_local_global(capacity, [-0.15], audit_tol=0.1, binding_tol=0.02)
    assert not loose.diagnostics.loc[("shock", "local_1", 0), "feasible"]
    assert not loose.constraints.loc[("shock", "local_1", 0, "k"), "at_lower"]


def test_domain_exit_stops_global_without_corrupting_other_runs(growth):
    p = simulate_local_global(growth, [0.01, 0.18, 0.0])
    assert p.source_passed and not p.passed
    assert p.summary_frame.loc[("shock", "global"), "first_exit"] == 1
    global_path = p.levels.loc["global"]
    assert np.isfinite(global_path.iloc[0]).all() and global_path.iloc[1:].isna().all().all()
    assert np.isfinite(p.baseline.loc["global"]).all().all()
    assert np.isfinite(p.levels.loc["local_1"]).all().all()
    assert not p.diagnostics.loc[("shock", "local_1", 1), "state_inside"]
    assert "outside" in p.diagnostics.loc[("shock", "global", 1), "failure"]
    assert "stopped" in p.diagnostics.loc[("shock", "global", 2), "failure"]
    assert p.states.loc[("shock", "global", 1), "a"] == pytest.approx(0.185)
    with pytest.raises(RuntimeError, match="global path audit"):
        simulate_local_global(growth, [0.0, 0.0], baseline=[0.2, 0.0], strict=True)
    with pytest.raises(RuntimeError, match="global path audit"):
        simulate_local_global(growth, [0.02], audit_tol=1e-13, strict=True)


def test_unusable_source_identity_stops_local_and_records_cause(growth):
    p = simulate_local_global(growth, [0.0, 0.0], initial_lags={"k": -0.2})
    assert not p.passed and not p.diagnostics.evaluated.any()
    assert "Non-real" in p.diagnostics.loc[("shock", "local_1", 0), "failure"]
    assert "outside" in p.diagnostics.loc[("shock", "global", 0), "failure"]


def test_ordered_correlated_two_shocks_two_controls_risk_correction_and_snapshot(tmp_path):
    file = tmp_path / "two.mod"
    file.write_text("""
        var a b y z; varexo v u;
        model;
            [name='first'] a=.3*a(-1)+.2*b(-1)+u;
            [name='second'] b=.4*b(-1)+v;
            [name='cross'] y=a*b+(a(+1)-.3*a-.2*b)*(b(+1)-.4*b);
            [name='slope'] z=b-a;
        end;
        steady_state_model; a=0; b=0; y=0; z=0; end;
        shocks; var v; stderr .01; var u; stderr .02; corr u,v=-.35; end;""")
    pm = """use "two.mod"; recursive;
        observe b,a; choose z,y; expect slope,cross;
        innovation first, gaussian(u); innovation second, gaussian(v);
        domain a=[-.2,.2]; domain b=[-.2,.2]; end;"""
    r = solve_local_global(
        pm,
        base_dir=tmp_path,
        points=[[0.12, -0.034], [-0.09, -0.11]],
        local_order=2,
        orders=(4, 4),
        audit_quadrature_order=5,
        audit_tol=1.0e-10,
        strict=True,
    )
    file.write_text("the source file has changed")
    eps = pd.DataFrame({"v": [0.01, -0.01], "u": [0.07, 0.02]})
    p = simulate_local_global(r, eps, initial_lags={"a": 0.04, "b": -0.03}, strict=True)
    a0 = 0.3 * 0.04 - 0.2 * 0.03 + 0.07
    b0 = 0.4 * (-0.03) + 0.01
    a = np.array([a0, 0.3 * a0 + 0.2 * b0 + 0.02])
    b = np.array([b0, 0.4 * b0 - 0.01])
    for method in ("global", "local_2"):
        levels = p.levels.loc[method]
        np.testing.assert_allclose(levels.a, a, atol=1e-14)
        np.testing.assert_allclose(levels.b, b, atol=1e-14)
        np.testing.assert_allclose(levels.z, b - a, atol=1e-13)
        np.testing.assert_allclose(levels.y, a * b - 0.35 * 0.01 * 0.02, atol=1e-13)
    assert p.states.columns.tolist() == ["b", "a"]
    np.testing.assert_allclose(p.responses.loc["global"], p.pruned_irf, atol=1e-13)
    assert p.baseline.loc[("local_2", 0), "y"] != 0
    with pytest.raises(ValueError, match="source shock order"):
        simulate_local_global(r, eps[["u", "v"]])


def test_zero_innovation_deterministic_quadratic_and_pruning(tmp_path):
    (tmp_path / "quad.mod").write_text("""
        var x; model; [name='quad'] x=x(-1)^2; end;
        steady_state_model; x=0; end;""")
    pm = """use "quad.mod"; recursive; observe x(-1); choose x;
            expect quad; domain x(-1)=[-.2,.2]; end;"""
    r = solve_local_global(
        pm, base_dir=tmp_path, points=[[0.13]], local_order=2, orders=4, strict=True
    )
    p = simulate_local_global(r, np.empty((3, 0)), initial_lags={"x": 0.15}, strict=True)
    np.testing.assert_allclose(p.levels.loc["local_2"].x, 0.15 ** np.array([2, 4, 8]), atol=1e-14)
    np.testing.assert_allclose(p.levels.loc["global"].x, 0.15 ** np.array([2, 4, 8]), atol=1e-14)
    np.testing.assert_allclose(p.responses, 0.0)
    np.testing.assert_allclose(p.pruned_irf, 0.0)
    assert not p.diagnostics.loc[("shock", "local_1", 0), "passed"]


def test_reordered_states_beginning_stock_and_parameter_override(tmp_path):
    source = ROOT.joinpath("recursive_growth.mod").read_text()
    source = (
        source.replace("varexo e;", "varexo e; predetermined_variables k;")
        .replace("c+k=y", "c+k(+1)=y")
        .replace("k(-1)^alpha", "k^alpha")
        .replace("(k*c(+1))", "(k(+1)*c(+1))")
    )
    pm = GROWTH.read_text().replace("observe k(-1), a", "observe a, k(-1)")
    (tmp_path / "recursive_growth.mod").write_text(source)
    r = solve_local_global(
        pm,
        base_dir=tmp_path,
        params={"alpha": 0.3, "rho": 0.32},
        points=[[0.04, 0.2]],
        orders=(4, 8),
        strict=True,
        tol=1e-8,
    )
    e = np.array([0.01, 0.015, -0.003])
    p = simulate_local_global(r, e, initial_lags={"a": 0.025, "k": 0.15}, strict=True)
    expected = _exact(e, 0.15, 0.025, alpha=0.3, rho=0.32)
    np.testing.assert_allclose(p.levels.loc["global"], expected, atol=1e-5, rtol=0)
    assert p.states.columns.tolist() == ["a", "k(-1)"]
    assert p.linear_irf.k.iloc[0] == pytest.approx(0.01 * (0.3 * 0.95) ** (1 / 0.7), abs=1e-12)


def test_bound_and_report_figures_return_independent_tables(growth, capacity):
    import matplotlib.pyplot as plt

    e = pd.Series([-0.15, -0.04, 0.0, 0.0], name="e", index=pd.date_range("2025-01-01", periods=4))
    p = simulate_local_global(capacity, e)
    report = p.accuracy_report()
    report.loc[("shock", "global"), "evaluated"] = -1
    assert p.accuracy_report().loc[("shock", "global"), "evaluated"] == 4
    assert p.binding_dates.index.get_level_values("date").tolist() == list(e.index[:2])
    figures = [p.plot(), p.plot_irfs(["k", "a"]), p.plot_constraints("k")]
    try:
        assert [len(fig.axes) for fig in figures] == [2, 2, 1]
        assert len(figures[-1].axes[0].collections) == 2
        np.testing.assert_allclose(figures[-1].axes[0].collections[0].get_offsets()[:, 0], [0, 1])
        for fig in figures:
            fig.canvas.draw()
    finally:
        for fig in figures:
            plt.close(fig)
    with pytest.raises(ValueError, match="bounds"):
        simulate_local_global(growth, [0.02]).plot_constraints("k")
    with pytest.raises(ValueError, match="scenario"):
        p.plot(scenario="wrong")
    with pytest.raises(ValueError, match="variables"):
        p.plot("unknown")


@pytest.mark.parametrize(
    ("eps", "opts", "match"),
    [
        ([], {}, "nonempty"),
        ([[0.01, 0.02]], {}, "columns"),
        ([np.inf], {}, "finite"),
        ([np.nan], {}, "finite"),
        ([True], {}, "numeric"),
        ([0.01j], {}, "numeric"),
        ([0.02], {"baseline": [0.0, 0.0]}, "same number"),
        ([0.02], {"baseline": pd.DataFrame({"e": [0.0]}, index=[1])}, "dates"),
        (pd.DataFrame({"e": [1, 2]}, index=[2, 2]), {}, "dates"),
        (pd.DataFrame({"e": [1, 2]}, index=[2, 1]), {}, "dates"),
        (pd.DataFrame({"wrong": [0.0]}), {}, "shock order"),
        ([0.01], {"initial_lags": {"k(-1)": 0.17}}, "Unknown initial lag"),
        ([0.01], {"initial_lags": {"k": np.nan}}, "finite number"),
        ([0.01], {"initial_lags": [0.17]}, "map lagged"),
        ([0.01], {"strict": "yes"}, "boolean"),
        ([0.01], {"audit_tol": 0}, "positive"),
        ([0.01], {"binding_tol": np.inf}, "positive"),
    ],
)
def test_bad_paths_are_rejected(growth, eps, opts, match):
    with pytest.raises(ValueError, match=match):
        simulate_local_global(growth, eps, **opts)


def test_ambiguous_binding_tolerance_and_unsolved_problem_are_rejected(capacity):
    with pytest.raises(ValueError, match="width"):
        simulate_local_global(capacity, [0.02], binding_tol=0.16)
    with pytest.raises(TypeError, match="solve_local_global"):
        simulate_local_global(capacity.problem, [0.02])


def test_current_news_can_depend_on_unobserved_inherited_choice(tmp_path):
    # Only current a enters the control rule. The innovation law also
    # needs lagged x when synthesizing that observation on the first date.
    (tmp_path / "news.mod").write_text("""
        var a x; varexo e;
        model;
            [name='news'] a=.2*a(-1)+.5*x(-1)+e+.5*e^2;
            [name='decision'] x=a^2;
        end;
        steady_state_model; a=0; x=0; end;
        shocks; var e; stderr .02; end;""")
    pm = """use "news.mod"; recursive; observe a; choose x; expect decision;
            innovation news, gaussian(e); domain a=[-.2,.2]; end;"""
    r = solve_local_global(
        pm,
        base_dir=tmp_path,
        points=[[-0.12], [0.077]],
        local_order=2,
        orders=5,
        audit_tol=1.0e-9,
        strict=True,
    )
    p = simulate_local_global(r, [0.03, 0.0], initial_lags={"a": 0.08, "x": 0.04}, strict=True)
    a0 = 0.2 * 0.08 + 0.5 * 0.04 + 0.03 + 0.5 * 0.03**2
    for method in ("local_1", "local_2", "global"):
        assert p.levels.loc[(method, 0), "a"] == pytest.approx(a0, abs=1e-13)
    assert p.levels.loc[("local_1", 1), "a"] == pytest.approx(0.2 * a0, abs=1e-13)
    assert p.levels.loc[("global", 1), "a"] == pytest.approx(0.2 * a0 + 0.5 * a0**2, abs=1e-13)
    np.testing.assert_allclose(p.levels.loc["global"], p.levels.loc["local_2"], atol=1e-12)


def test_upper_then_lower_bound_dates_and_signs(tmp_path):
    (tmp_path / "bounds.mod").write_text("""
        var a x; varexo e;
        model;
            [name='news'] a=.3*a(-1)+e;
            [name='decision'] x=a;
        end;
        steady_state_model; a=0; x=0; end;
        shocks; var e; stderr .02; end;""")
    pm = """use "bounds.mod"; recursive; observe a; choose x; expect decision;
            innovation news, gaussian(e); domain a=[-.2,.2];
            bounds x=[-.1,.1]; complementarity decision,x; end;"""
    r = solve_local_global(
        pm,
        base_dir=tmp_path,
        points=[[0.123], [-0.08]],
        adaptive=True,
        project_bounds=True,
        strict=True,
    )
    p = simulate_local_global(r, [0.15, -0.195, 0.045], strict=True)
    assert p.binding_dates.at_upper.tolist() == [True, False]
    assert p.binding_dates.at_lower.tolist() == [False, True]
    np.testing.assert_allclose(
        p.residuals.loc["shock"].loc["global"].decision, [-0.05, 0.05, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(p.kkt_residuals.loc["shock"].loc["global"], 0.0, atol=1e-12)


def test_clean_path_cannot_overrule_failed_adaptive_search():
    r = solve_local_global(
        ROOT.joinpath("recursive_capacity.pm"),
        points=[[0.05, 0.0]],
        project_bounds=True,
        adaptive=True,
        max_nodes=17,
        audit_tol=0.003,
    )
    assert r.global_solution.converged and not r.refinement.accepted
    p = simulate_local_global(r, [0.002, -0.001])
    assert p.accuracy_report().xs("global", level="method").passed.all()
    assert not p.source_passed and not p.passed
    with pytest.raises(RuntimeError, match="source"):
        simulate_local_global(r, [0.002, -0.001], strict=True)
