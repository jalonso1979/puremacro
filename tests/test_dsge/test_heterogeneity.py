"""Analytic policy and distribution checks for the ordered heterogeneity reader."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

import puremacro as pm
from puremacro.dsge import ModCompatibilityError, ModExecutionError
from puremacro.dsge._heterogeneity import run_heterogeneity

# Mean-one shocks. At R=0 the mean of c is 4/3. Consequently E[a]=1.2
# requires theta=.45. Policy leads transmit news and lagged wealth carries it.
DECLARATIONS = """
heterogeneity_dimension families;
var(heterogeneity=families) c a (long_name='wealth');
varexo(heterogeneity=families) e;
var K R;
varexo eps;
parameters theta;
"""

GUESS = """
verbatim;
g = struct;
g.agg.K = 1.2;
g.agg.R = 0;
[egrid, ~, transition] = rouwenhorst(.5, .15, 2, 1e-13, 1000);
g.shocks.grids.e = egrid;
g.shocks.Pi.e = transition;
wealth = linspace(0,4,7);
g.pol.grids.a = wealth;
g.pol.order = {'e', 'a'};
g.pol.values.c = ones(2,7);
g.pol.values.a = .5 * wealth + .5 * egrid;
g.free_parameters.theta.initial_guess = .4;
g.free_parameters.theta.lower_bound = 0;
g.free_parameters.theta.upper_bound = 1;
end;
"""

MODELS = """
model(heterogeneity=families);
    c = e + R + 0.25*c(+1);
    a = 0.5*a(-1) + theta*c ⟂ a >= 0;
end;
model;
    [name='clearing'] K = sum(a);
    R = eps;
end;
"""

SHOCKS = "shocks; var eps; stderr 0.02; end;"
COMPUTE = "heterogeneity_compute_steady_state(variable=g, calibration_target_equations=['clearing']);"
SOLVE = "heterogeneity_solve(truncation_horizon=8);"
IRF = "heterogeneity_simulate(irf=5);"
SOURCE = DECLARATIONS + GUESS + MODELS + SHOCKS + COMPUTE + SOLVE + IRF


def _model(tmp_path, source=SOURCE):
    path = tmp_path / "test.mod"
    path.write_text(source, encoding="utf8")
    return path


def _run(path, data=None):
    return run_heterogeneity(pm.dynare.inspect(path, data=data), data=data)


def _exact_jacobian():
    t = np.arange(8)
    diff = t[:, None] - t
    return 0.45 * np.tril(0.5**diff) @ np.triu(0.25 ** (-diff))


def test_market_calibration_distribution_and_anticipated_sequence(tmp_path):
    f = _model(tmp_path)
    report = pm.dynare.inspect(f)
    assert report.exit_code == 0
    assert report.entry_point == "heterogeneity"
    assert report.declarations["household_variables"] == 2
    assert report.statements[0].location.line == SOURCE.count("\n") + 1
    assert json.loads(report.to_json())["statements"][-1]["effective_options"]["irf"] == 5
    result = _run(f)
    assert [inv.status for inv in result.invocations] == ["success"] * 3
    state = result.stationary
    assert state.calibrated == ("theta",)
    assert state.parameters["theta"] == pytest.approx(0.45, abs=1.0e-9)
    assert state.distribution.shape == (2, 7)
    d = state.distribution.ravel()
    assert d.min() >= 0 and d.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(state.transition.T @ d, d, atol=1.0e-12)
    assert d @ state.policies["a"].ravel() == pytest.approx(1.2)
    assert d @ state.policies["c"].ravel() == pytest.approx(4 / 3)
    assert state.household_residual < 1.0e-9 and state.aggregate_residual < 1.0e-9
    G = _exact_jacobian()
    np.testing.assert_allclose(result.solution.G["K"]["eps"], G, atol=2.0e-8)
    np.testing.assert_allclose(result.simulation.irfs["K_eps"], 0.02 * G[:5, 0], atol=1.0e-10)
    assert result.solution.covariance.loc["K", "K"] == pytest.approx(0.02**2 * np.sum(G[:, 0] ** 2))


def test_declared_labels_with_parentheses_preserve_identifiers(tmp_path):
    source = (
        SOURCE.replace(
            "c a (long_name='wealth')",
            "c (long_name='spending (goods)') a (long_name='wealth (net)')",
        )
        .replace("var K R;", "var K $K$ (long_name='capital (units, net)'), R;")
        .replace("varexo eps;", "varexo eps (long_name='policy (rate) shock');")
        .replace("parameters theta;", "parameters theta (long_name='slope (saving)');")
    )
    path = _model(tmp_path, source)
    result = _run(path)
    assert result.stationary.parameters["theta"] == pytest.approx(0.45, abs=1.0e-9)
    np.testing.assert_allclose(result.solution.G["K"]["eps"], _exact_jacobian(), atol=2.0e-8)


def test_known_news_changes_earlier_wealth_and_preserves_mass(tmp_path):
    news = "shocks; var eps; periods 3:4; values .1; end;"
    result = _run(_model(tmp_path, SOURCE.replace(SHOCKS, news).replace(IRF, "heterogeneity_simulate;")))
    sim = result.simulation
    np.testing.assert_allclose(sim.news.eps, [0.0, 0.0, 0.1, 0.1])
    assert sim.levels.K.iloc[0] > 1.2
    np.testing.assert_allclose(sim.levels.K, 1.2 + 0.1 * _exact_jacobian()[:4, 2:4].sum(1), atol=1.0e-9)
    assert sim.irfs == {}
    for horizon, row in result.solution.horizon_diagnostics.iterrows():
        assert horizon >= len(sim.news)
        assert row.impact_K == pytest.approx(sim.levels.K.iloc[0] - result.steady.K)
    with pytest.raises(ValueError, match="stochastic"):
        result.solution.filter_innovations(sim.news)


def test_stochastic_program_keeps_solve_and_marks_failed_command(tmp_path):
    f = _model(tmp_path, SOURCE.replace(IRF, "heterogeneity_simulate(irf=4, periods=5);"))
    report = pm.dynare.inspect(f)
    assert [i.code for i in report.issues] == ["HETEROGENEITY_STOCHASTIC_PATH"]
    with pytest.raises(ModExecutionError, match="Random time series") as ex:
        _run(f)
    partial = ex.value.results
    assert partial.commands_executed == ("heterogeneity_compute_steady_state", "heterogeneity_solve")
    assert partial.invocations[-1].status == "failed"
    assert partial.simulation is None
    theory = run_heterogeneity(report, theoretical_only=True)
    assert theory.invocations[-1].status == "partial"
    assert theory.invocations[-1].explicit_options["periods"] == 5
    assert theory.invocations[-1].effective_options["periods"] == 0
    assert theory.simulation.levels is None and "5 random periods" in theory.omissions[0]
    assert theory.commands_executed == partial.commands_executed
    np.testing.assert_allclose(theory.simulation.irfs["K_eps"], 0.02 * _exact_jacobian()[:4, 0], atol=1.0e-10)
    np.testing.assert_allclose(partial.solution.G["K"]["eps"], _exact_jacobian(), atol=2.0e-8)


def test_loaded_two_asset_grid_reproduces_conditional_cross_moment(tmp_path):
    # For independent binary decisions with constant policies, the product
    # of the two lagged assets has expectation E[a] E[b]. Tilt both choices.
    f = _model(
        tmp_path,
        """
    heterogeneity_dimension h;
    var(heterogeneity=h) a b product;
    varexo(heterogeneity=h) e;
    var M;
    varexo u;
    parameters sensitivity;
    sensitivity=1;
    model(heterogeneity=h);
      a=.25+sensitivity*u;
      b=.75-u;
      product=a(-1)*b(-1);
    end;
    model; M=SUM(product); end;
    shocks; var u; stderr .1; end;
    heterogeneity_load_steady_state(filename=test);
    heterogeneity_solve(truncation_horizon=6);
    heterogeneity_simulate(irf=4);
    """,
    )
    assert pm.dynare.inspect(f).issues[0].code == "DATA_REQUIRED"
    with pytest.raises(ModCompatibilityError):
        _run(f)
    grid = np.array([0.0, 1.0])
    hist = np.einsum("i,j,k->ijk", [0.5, 0.5], [0.75, 0.25], [0.25, 0.75])
    values = dict(
        a=np.full_like(hist, 0.25),
        b=np.full_like(hist, 0.75),
        product=np.broadcast_to(np.outer(grid, grid), hist.shape),
    )
    state = dict(
        agg=dict(M=0.1875),
        pol=dict(order=np.array(["e", "a", "b"], dtype=object), grids=dict(a=grid, b=grid), values=values),
        shocks=dict(grids=dict(e=[0.5, 1.5]), Pi=dict(e=[[0.6, 0.4], [0.4, 0.6]])),
        d=dict(hist=hist),
    )
    mat = tmp_path / "test.mat"
    savemat(mat, dict(steady_state=state))
    report = pm.dynare.inspect(f, data=tmp_path)
    assert report.source_hashes[str(mat.resolve())] == hashlib.sha256(mat.read_bytes()).hexdigest()
    loaded = _run(f, data=tmp_path)
    np.testing.assert_allclose(loaded.simulation.irfs["M_u"], [0, 0.05, 0, 0], atol=1.0e-9)
    # Keep the supplied histogram stationary at the loaded policies. The
    # source changes that equilibrium slightly, with feedback through M(+1).
    # At the corrected steady state a=.2501+.1*(M-.1875), M=.75*a.
    approximate = f.read_text().replace("a=.25+", "a=.2501+.1*(M(+1)-.1875)+")
    f.write_text(approximate)
    approx = pm.dynare.inspect(f, data=tmp_path)
    with pytest.warns(RuntimeWarning, match="approximate policies"):
        literal = run_heterogeneity(approx, data=tmp_path)
    refined = run_heterogeneity(approx, data=tmp_path, refine_steady_state=True)
    assert literal.stationary is literal.loaded_stationary
    assert refined.invocations[0].input_fingerprint != literal.invocations[0].input_fingerprint
    assert refined.invocations[0].effective_options["refine_steady_state"] is True
    assert refined.loaded_stationary.household_residual == pytest.approx(1e-4)
    np.testing.assert_array_equal(refined.loaded_stationary.policies["a"], values["a"])
    np.testing.assert_array_equal(refined.loaded_stationary.distribution, hist)
    assert refined.stationary.parameters == literal.stationary.parameters
    corrected = 0.25 + 0.0001 / (1 - 0.075)
    assert refined.steady.M == pytest.approx(0.75 * corrected, abs=1e-12)
    np.testing.assert_allclose(refined.stationary.policies["a"], corrected, atol=1e-12, rtol=0)
    assert refined.stationary.household_residual < 1e-12
    assert refined.stationary.aggregate_residual < 1e-12
    assert refined.stationary.distribution_residual < 1e-12
    assert refined.stationary.distribution.min() >= 0
    assert refined.stationary.distribution.sum() == pytest.approx(1)
    f.write_text(approximate.replace("a=.2501+.1*(M(+1)-.1875)+", "a=.25+"))
    tampered = state | dict(
        params=dict(sensitivity=2), free_parameters=dict(sensitivity=dict(initial_guess=2))
    )
    savemat(mat, dict(steady_state=tampered))
    with pytest.raises(ModExecutionError, match="free_parameters"):
        _run(f, data=tmp_path)
    savemat(mat, dict(steady_state=state | dict(params=dict(sensitivity=2))))
    with pytest.raises(ModExecutionError, match="differs from its declaration"):
        _run(f, data=tmp_path)
    savemat(mat, dict(steady_state=state | {"d": dict(hist=hist * 1.1)}))
    with pytest.raises(ModExecutionError, match="normalized stationary histogram"):
        _run(f, data=tmp_path)
    values["a"] = np.full_like(hist, 0.7)
    savemat(mat, dict(steady_state=state))
    with pytest.raises(ModExecutionError, match="scaled household residual"):
        _run(f, data=tmp_path)
    mat.write_bytes(b"invalid")
    with pytest.raises(ModExecutionError, match="changed after inspection"):
        run_heterogeneity(report, data=tmp_path)


@pytest.mark.parametrize(
    "before,after",
    [
        ("g = struct;", "g = struct; system('unsafe');"),
        ("wealth = linspace(0,4,7)", "wealth = missing.__class__"),
        ("(long_name='wealth')", "(long_name='wealth (net)') unsupported()"),
        ("(long_name='wealth')", "(long_name='wealth'),"),
        ("(long_name='wealth')", "(long_name='wealth)"),
        ("(long_name='wealth')", "(long_name='wealth (net)'"),
        ("R = eps;", "R = eps(-2);"),
        ("0.25*c(+1)", "log(c(+1)+a)"),
        ("R = eps;", "R = c;"),
        ("a >= 0", "a <= 0"),
        ("g.pol.values.c", "g.pol.values.extra"),
        ("equations=['clearing']", "equations=['clearing','clearing']"),
        ("stderr 0.02;", "periods 1:2; values 0; var eps; periods 2; values 1;"),
        ("irf=5", "irf=9"),
        ("irf=5", "irf=1,irf=2"),
        ("irf=5", "unknown=1"),
        ("equations=['clearing']", "equations=['unknown']"),
        ("families;", "families; heterogeneity_dimension firms;"),
        ("stderr 0.02;", "periods 1; values .2;"),
    ],
)
def test_unsupported_grammar_blocked_before_execution(tmp_path, before, after):
    f = _model(tmp_path, SOURCE.replace(before, after))
    report = pm.dynare.inspect(f)
    assert report.issues and report.exit_code != 0
    with pytest.raises(ModCompatibilityError):
        _run(f)


def test_infeasible_calibration_never_claims_success(tmp_path):
    f = _model(tmp_path, SOURCE.replace("upper_bound = 1", "upper_bound = .41"))
    with pytest.raises(ModExecutionError, match="Aggregate residual") as failure:
        _run(f)
    assert failure.value.results.commands_executed == ()


def test_nonlinear_lead_is_integrated_before_taking_the_mean(tmp_path):
    model = SOURCE.replace("c = e + R + 0.25*c(+1)", "c = e + R").replace("theta*c ⟂", "theta*c(+1)^2 ⟂")
    result = _run(_model(tmp_path, model))
    state = result.stationary
    second_moment = np.mean(state.grids["e"] ** 2)
    assert state.parameters["theta"] == pytest.approx(0.6 / second_moment, abs=1.0e-9)
    assert state.parameters["theta"] < 0.599
    # News one period ahead acts directly on the squared future income term.
    assert result.solution.G["K"]["eps"][0, 1] == pytest.approx(1.2 / second_moment)


def test_active_lower_bound_replaces_the_euler_equation(tmp_path):
    source = SOURCE.replace("g.agg.K = 1.2", "g.agg.K = .5*(exp(.30)-1)/(exp(.30)+1)")
    source = source.replace("c = e + R + 0.25*c(+1)", "c = e + R")
    source = source.replace("0.5*a(-1) + theta*c", "0*a(-1) + c - 1")
    source = source.replace(COMPUTE, "heterogeneity_compute_steady_state(variable=g);")
    source = "\n".join(line for line in source.splitlines() if not line.startswith("g.free_parameters."))
    result = _run(_model(tmp_path, source))
    state = result.stationary
    assert state.binding_nodes["a"] == 7
    assert state.minimum_multiplier["a"] == pytest.approx(1 - state.grids["e"][0])
    assert state.minimum_slack["a"] == pytest.approx(state.grids["e"][1] - 1)
    assert state.outside_grid_mass == {"a": 0.0}
    np.testing.assert_allclose(state.policies["a"][0], 0.0, atol=1.0e-12)
    assert np.all(state.policies["a"][1] > 0)
    np.testing.assert_allclose(result.simulation.irfs["K_eps"], [0.01, 0, 0, 0, 0], atol=1.0e-9)


def test_condition_warning_survives_in_solution(tmp_path):
    f = _model(tmp_path, SOURCE.replace("R = eps;", "1e-8*R = eps;"))
    with pytest.warns(RuntimeWarning, match="truncation_horizon"):
        result = _run(f)
    assert result.solution.condition_lower_bound > 1.0e8
    assert result.solution.warnings


def test_real_borrowing_constraint_and_stationary_euler_error(tmp_path):
    source = DECLARATIONS + GUESS + """
    model(heterogeneity=families);
      c^(-1)=theta*(1.01+R(+1))*c(+1)^(-1) ⟂ a>=0;
      c+a=e+(1.01+R)*a(-1);
    end;
    model;
      [name='clearing'] K=SUM(a);
      R=eps;
    end;
    """ + SHOCKS + COMPUTE + SOLVE + IRF
    source = (
        source.replace("wealth = linspace(0,4,7)", "wealth = logspace(0,1,30)-1")
        .replace("ones(2,7)", "0.1*(egrid + wealth)")
        .replace(".5 * wealth + .5 * egrid", ".9*(egrid + wealth)")
    )
    source = source.replace("initial_guess = .4", "initial_guess = .97").replace(
        "upper_bound = 1", "upper_bound = .9899"
    )
    source = source.replace(".5, .15, 2", ".75, .35, 2")
    state = _run(_model(tmp_path, source)).stationary
    c, a = state.policies["c"], state.policies["a"]
    e, wealth = state.grids["e"], state.grids["a"]
    p = np.array([[0.875, 0.125], [0.125, 0.875]])
    marginal = p @ (1.0 / c)
    forecast = np.array([np.interp(rule, wealth, value) for rule, value in zip(a, marginal)])
    gap = 1.0 / c - state.parameters["theta"] * 1.01 * forecast
    assert np.min(a) >= 0 and state.binding_nodes["a"] > 0
    assert np.min(gap) >= -1.0e-9
    np.testing.assert_allclose(a * gap, 0.0, atol=1.0e-9)
    np.testing.assert_allclose(c + a, e[:, None] + 1.01 * wealth, atol=1.0e-9)
    assert np.sum(a * state.distribution) == pytest.approx(1.2)


def test_inspection_parses_initial_guesses_without_evaluation(tmp_path):
    source = SOURCE.replace("g.agg.R = 0", "g.agg.R = 1/0")
    f = _model(tmp_path, source)
    assert pm.dynare.inspect(f).exit_code == 0
    with pytest.raises(ModExecutionError, match="division by zero"):
        _run(f)


def test_multiple_closed_classes_are_not_a_unique_invariant_distribution(tmp_path):
    source = SOURCE.replace("0.5*a(-1) + theta*c", "a(-1)").replace("0.25*c(+1)", "theta*c(+1)")
    source = source.replace(
        "g.pol.values.a = .5 * wealth + .5 * egrid", "g.pol.values.a = wealth + 0 * egrid"
    )
    with pytest.raises(ModExecutionError, match="not unique"):
        _run(_model(tmp_path, source))


@pytest.mark.parametrize(
    "assignment",
    [
        "g = struct;",
        "g = 3;",
        "[g,~,P] = rouwenhorst(.5,.1,2,1e-12,100);",
    ],
)
def test_initial_guess_fields_do_not_survive_root_reassignment(tmp_path, assignment):
    f = _model(tmp_path, SOURCE.replace("g.agg.R = 0;", "g.agg.R = 0; " + assignment))
    with pytest.raises(ModCompatibilityError, match="Cannot reassign"):
        _run(f)


def test_unused_free_parameter_cannot_be_reported_as_calibrated(tmp_path):
    f = _model(tmp_path, SOURCE.replace("theta*c", ".45*c"))
    with pytest.raises(ModCompatibilityError, match="Unused free parameters"):
        _run(f)


def test_matching_market_with_cancelled_parameter_is_not_identified(tmp_path):
    f = _model(tmp_path, SOURCE.replace("theta*c", "(theta-theta+.45)*c"))
    with pytest.raises(ModExecutionError, match="Jacobian has rank 0") as exc:
        _run(f)
    assert exc.value.results.stationary is None


def _two_parameter_source():
    return (
        SOURCE.replace("parameters theta;", "parameters theta eta;")
        .replace(
            "g.free_parameters.theta.initial_guess",
            "g.free_parameters.eta.initial_guess=.05; g.free_parameters.theta.initial_guess",
        )
        .replace("theta*c", "(theta+eta)*c")
        .replace("R = eps;", "[name='other'] R = eps + theta + eta - .45;")
        .replace("['clearing']", "['clearing','other']")
    )


def test_two_equations_only_identifying_a_sum_fail_the_rank_check(tmp_path):
    f = _model(tmp_path, _two_parameter_source())
    with pytest.raises(ModExecutionError, match="Jacobian has rank 1"):
        _run(f)


def test_repeated_equation_label_does_not_hide_missing_calibration_target(tmp_path):
    f = _model(tmp_path, _two_parameter_source().replace("name='other'", "name='clearing'"))
    with pytest.raises(ModCompatibilityError, match="exactly one equation"):
        _run(f)


def test_optimizer_nonconvergence_blocks_success_even_if_markets_clear(tmp_path, monkeypatch):
    from scipy import optimize

    original = optimize.least_squares

    def failed(*args, **kwargs):
        estimate = original(*args, **kwargs)
        estimate.success = False
        estimate.message = "evaluation limit"
        return estimate

    monkeypatch.setattr(optimize, "least_squares", failed)
    with pytest.raises(ModExecutionError, match="failed to converge.*evaluation limit"):
        _run(_model(tmp_path))


def test_infinite_euler_gap_cannot_be_hidden_by_an_active_bound(tmp_path):
    model = SOURCE.replace("g.agg.K = 1.2", "g.agg.K = 0")
    model = model.replace(".5 * wealth + .5 * egrid", "0*ones(2,7)")
    model = model.replace("a = 0.5*a(-1) + theta*c", "1/a=0*a(-1)")
    model = model.replace(COMPUTE, "heterogeneity_compute_steady_state(variable=g);")
    model = "\n".join(line for line in model.splitlines() if not line.startswith("g.free_parameters."))
    with pytest.raises(ModExecutionError, match="Nonfinite household residual"):
        _run(_model(tmp_path, model))


def test_refinement_requires_a_loaded_state(tmp_path):
    report = pm.dynare.inspect(_model(tmp_path))
    with pytest.raises(ValueError, match="requires heterogeneity_load_steady_state"):
        run_heterogeneity(report, refine_steady_state=True)


def test_horizon_sensitivity_reassembles_both_terminal_and_initial_conditions(tmp_path):
    source = SOURCE.replace("R = eps;", "R = eps + .5*R(+1) + .45*R(-1);")
    with pytest.warns(RuntimeWarning, match="sensitive to truncation_horizon"):
        solution = _run(_model(tmp_path, source)).solution
    assert solution.horizon_stable is False
    table = solution.horizon_diagnostics
    assert table.index.tolist() == [4, 6, 8, 9]
    assert table.loc[8, "within_tolerance"] and not table.loc[4, "within_tolerance"]
    for horizon, row in table.iterrows():
        I = np.eye(horizon)
        lhs = I - 0.5 * np.eye(horizon, k=1) - 0.45 * np.eye(horizon, k=-1)
        assert row.impact_R_eps == pytest.approx(np.linalg.solve(lhs, I[:, 0])[0], abs=1e-12)
        assert row.linear_residual < 1e-10
    with pytest.raises(ValueError, match="Unstable horizon comparison"):
        solution.filter_innovations(pd.DataFrame({"eps": [1.0]}))


def test_structural_innovation_filter_uses_first_column_and_model_units(tmp_path):
    source = SOURCE.replace("varexo eps;", "varexo eps cost;").replace("R = eps;", "R = eps - 2*cost;")
    source = source.replace("stderr 0.02;", "stderr 0.02; var cost; stderr .05;")
    sol = _run(_model(tmp_path, source)).solution
    assert sol.horizon_stable is True
    # Dated basis vectors test the linear operator. No generated sample.
    basis = pd.DataFrame({"cost": np.eye(12)[3], "eps": np.eye(12)[1]})
    response = sol.filter_innovations(basis)
    assert response.index.equals(basis.index)
    expected = np.zeros(12)
    expected[1:9] = _exact_jacobian()[:, 0]
    expected[3:11] -= 2 * _exact_jacobian()[:, 0]
    np.testing.assert_allclose(response.K, expected, atol=1e-9)
    np.testing.assert_allclose(response.R, basis.eps - 2 * basis.cost, atol=1e-9)
    for bad in (
        basis[["eps"]],
        basis.assign(extra=0),
        basis.assign(cost=np.nan),
        basis.assign(cost=np.inf),
        basis.assign(cost="unknown"),
        basis.iloc[::-1],
        basis.iloc[[1, 1]],
        basis.iloc[:0],
    ):
        with pytest.raises(ValueError):
            sol.filter_innovations(bad)
