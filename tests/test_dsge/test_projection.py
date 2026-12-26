"""Joint nonlinear projection, companion declarations and unchanged Dynare inputs."""
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import (
    EquilibriumProblem, ModelError, audit_policy, read_recursive_mod, solve_recursive_mod,
)
from puremacro.dsge.global_solution import TimeIterationResult, _Basis
from puremacro.dsge.local_global import LocalDecisionRule
from puremacro.dsge.projection import ProjectionResult, _system, solve_projection


REF = Path(str(files("puremacro.dsge").joinpath("_references")))
GROWTH = REF / "projection_growth.pm"


def _declaration(options):
    return GROWTH.read_text().split("solve(")[0] + f"solve({options});"


def test_installed_projection_is_independently_accurate():
    model = pm.load(GROWTH)
    solution = model.solve(method="declared")
    assert isinstance(solution, ProjectionResult)
    assert solution.converged and solution.audit.passed and solution.require_domain
    assert solution.audit.max_kkt_residual <= 1e-9
    assert solution.iterations == len(solution.history) > 0
    assert solution.callback_evaluations["residual_evaluations"] > 0
    assert "projection" in solution.summary()
    assert list(solution.to_frame()) == ["k(-1)", "a", "k"]
    assert len(solution.to_frame()) == 9 * 5
    k, a = np.meshgrid(np.linspace(.083, .344, 15), np.linspace(-.127, .146, 13))
    points = np.column_stack((k.ravel(), a.ravel()))
    exact = .33 * .95 * np.exp(points[:, 1]) * points[:, 0]**.33
    np.testing.assert_allclose(solution(points)[:, 0], exact, atol=2e-6, rtol=0)
    independent = audit_policy(read_recursive_mod(GROWTH, quadrature_order=5),
                               solution, points, tol=1e-4)
    assert independent.passed and independent.max_kkt_residual > solution.audit.max_kkt_residual
    assert solution.jacobian(points[0]).shape == (1, 2)
    with pytest.raises(ValueError, match="outside"):
        solution([.42, .01])

    # Different explicit methods drop projection settings entirely.
    rule = model.solve(method="perturbation", order=2)
    assert isinstance(rule, LocalDecisionRule) and rule.order == 2
    np.testing.assert_allclose(rule.slope[0, 0], .33, atol=1e-10)
    iteration = model.solve(method="time_iteration", orders=(5, 3), strict=True)
    assert isinstance(iteration, TimeIterationResult)
    assert iteration.converged and len(iteration.to_frame()) == 6 * 4


def test_declarative_overrides_and_lagged_model_without_name_tags(tmp_path):
    # A nonidentifier tag and a missing tag require no edits to the model.
    source = """var x z; model;
       [name='Current output'] z = .3 + .2*x(-1);
       x = z + .25*x(+1);
    end;
    steady_state_model; x=.3/.55; z=.3+.2*x; end;
    stoch_simul(order=1,irf=0,nograph);
    """
    original = tmp_path / "original.mod"
    original.write_text(source)
    comp = tmp_path / "options.pm"
    comp.write_text("""use "original.mod";
    recursive;
        equation output = 1;
        observe x(-1);
        choose x;
        identities output;
        expect equation_2;
        domain x(-1)=[0,1];
        initial x=.4;
    end;
    solve(method=projection, orders=6, tol=1e-10, strict=true);""")
    problem = read_recursive_mod(comp)
    assert problem.metadata["equation_aliases"] == {"output": 1}
    result = pm.load(original, companion=comp).solve(method="projection", orders=4)
    assert original.read_text() == source
    assert len(result.to_frame()) == 5
    # Stable affine solution b = .2 + .25*b*b, a = .3+.25*a*(1+b).
    b = 2 * (1 - np.sqrt(.8))
    a = .3 / (1 - .25 * (1+b))
    np.testing.assert_allclose(result([.17]), [a + .17*b], atol=1e-10, rtol=0)


def test_quoted_alias_matches_original_name_and_rejects_conflicts():
    text = GROWTH.read_text().replace("resources = 1", 'resources = "goods market"')
    problem = read_recursive_mod(text, base_dir=REF)
    assert problem.metadata["equation_aliases"] == {"resources": "goods market"}
    assert problem.reconstruct([.16, .02], [.1])["c"] == pytest.approx(np.exp(.02)*.16**.33 - .1)
    with pytest.raises(ModelError, match="unique dynamic equation"):
        read_recursive_mod(text.replace("goods market", "steady saving"), base_dir=REF)
    with pytest.raises(ModelError, match="duplicate alias"):
        read_recursive_mod(text.replace("recursive;", "recursive; equation foo=1;"), base_dir=REF)


def test_declarations_choose_seed_quadrature_and_switch_methods():
    text = _declaration("orders=[4, 3], method=projection, quadrature_order=4, seed=perturbation1")
    p = read_recursive_mod(text, base_dir=REF)
    assert len(p.shock_weights) == 4
    assert p.metadata["solve_options"]["orders"] == (4, 3)
    # An explicit policy overrides the declared seed, even if it is wrong.
    with pytest.raises(ValueError, match="inadmissible"):
        solve_recursive_mod(text, base_dir=REF, initial_policy=[1.])
    with pytest.raises(ModelError, match="initial_policy"):
        solve_recursive_mod(text, base_dir=REF, initial_policy=[.16], seed="perturbation1")
    local = solve_recursive_mod(text, base_dir=REF, method="perturbation")
    assert local.order == 1
    local2 = solve_recursive_mod(_declaration("method=perturbation, order=2"), base_dir=REF)
    assert local2.order == 2
    timed = _declaration("method=time_iteration, orders=[4,3], seed=perturbation1, strict=true")
    assert solve_recursive_mod(timed, base_dir=REF).converged


def test_occasionally_binding_capacity_checks_sign_and_continuations():
    model = pm.load(REF / "recursive_capacity.mod")
    result = model.solve(method="projection", seed="perturbation1", orders=(8, 8),
                         basis="linear", tol=1e-9, strict=True)
    assert result.audit.max_residual > 1e-3
    assert result.audit.max_kkt_residual < 1e-9
    assert result.audit.diagnostics.future_feasible.all()
    assert result([0, -.145])[0] == pytest.approx(0., abs=1e-9)
    assert result([.15, .08])[0] > .05


def _test_problem(*, batched=False):
    def transition(s, x, e):
        return .45*s + .15*x[..., :1] + e

    def residual(s, x, sp, xp, e):
        return x - .1*xp - .2*sp - .3*s + .1*xp[..., ::-1]**2

    return EquilibriumProblem(["s"], ["x", "y"], [(-1., 1.)], transition, residual,
                              shock_nodes=[[-.1], [.1]], shock_weights=[.35, .65],
                              residual_scale=[2., .4], batched=batched)


@pytest.mark.parametrize("basis,batched", [("chebyshev", False), ("linear", True), ("smolyak", False)])
def test_joint_derivative_includes_policy_continuation_and_state_feedback(basis, batched):
    problem = _test_problem(batched=batched)
    grid = _Basis(problem, 3, basis, 32)
    x = np.column_stack((.2*grid.nodes[:, 0] + .07, .4*grid.nodes[:, 0] - .03))
    delta = np.linspace(-.17, .1, x.size).reshape(x.shape)
    cardinal = grid.fit(np.eye(len(x)), extrapolation="allow")
    _, jac = _system(problem, grid.fit(x, extrapolation="allow"), cardinal, {})
    h = 1e-6
    def residual(controls):
        return _system(problem, grid.fit(controls, extrapolation="allow"), None, {})[0]
    direct = (residual(x+h*delta) - residual(x-h*delta)) / (2*h)
    np.testing.assert_allclose(jac @ delta.ravel(), direct, atol=5e-8, rtol=1e-7)
    solved = solve_projection(problem, x, orders=3, basis=basis, strict=True)
    assert solved.audit.passed and solved.converged


def test_projection_stops_on_failure_and_preserves_evidence():
    problem = _test_problem()
    short = solve_projection(problem, [0., 0.], tol=1e-11, max_iter=1)
    assert not short.converged and short.message == "iteration limit"
    with pytest.raises(RuntimeError, match="iteration limit"):
        solve_projection(problem, [0., 0.], tol=1e-11, max_iter=1, strict=True)
    singular = EquilibriumProblem(["s"], ["x"], [(0., 1.)], lambda s,x,e: s,
                                  lambda s,x,sp,xp,e: np.ones(1))
    failed = solve_projection(singular, [.2])
    assert not failed.converged and "Newton step failed" in failed.message
    assert failed.audit.max_residual == 1 and not failed.iterations


def test_small_residual_does_not_waive_domain_or_feasibility_checks():
    problem = EquilibriumProblem(["s"], ["x"], [(0., 1.)], lambda s,x,e: s+2,
                                 lambda s,x,sp,xp,e: x)
    result = solve_projection(problem, [0.])
    assert not result.converged and result.audit.max_kkt_residual == 0
    assert (result.audit.diagnostics.next_state_outside_mass == 1).all()
    with pytest.raises(RuntimeError, match="domain audit"):
        solve_projection(problem, [0.], strict=True)
    assert solve_projection(problem, [0.], require_domain=False, strict=True).converged
    problem.admissible = lambda s,x: s[0] <= 1.
    assert not solve_projection(problem, [0.], require_domain=False).converged


@pytest.mark.parametrize("option", [
    "method=projection, order=2", "method=perturbation, orders=3", "orders=2",
    "method=projection, method=projection", "method=projection, strict=1",
    "method=projection, seed=invalid", "method=projection, orders=[8,]",
    "method=projection, tol=1e999", "method=projection, tol=0", "method=projection,",
    "method=projection, orders=__import__('sys')", "method=perturbation, order=3",
    "method=time_iteration, quadrature_order=101", "method=vfi", "method=projection, bad=1",
])
def test_invalid_solver_declaration_rejected_on_read(option):
    with pytest.raises(ModelError):
        read_recursive_mod(_declaration(option), base_dir=REF)


@pytest.mark.parametrize("aliases", [
    "equation bad=0;", "equation bad=5;", "equation dup=1; equation dup=2;",
    "equation foo=1; equation foo2=1;", "equation Euler=1;",
])
def test_alias_indices_are_one_based_and_unique(aliases):
    with pytest.raises(ModelError):
        read_recursive_mod(GROWTH.read_text().replace("recursive;", "recursive; " + aliases),
                           base_dir=REF)


@pytest.mark.parametrize("kwargs", [
    {"tol": -1}, {"orders": 512}, {"strict": 1}, {"max_nodes": True},
    {"require_domain": 1}, {"extrapolation": "clip"}, {"orders": 1000, "max_nodes": 2000},
])
def test_invalid_options_and_limits(kwargs):
    with pytest.raises(ValueError):
        solve_projection(_test_problem(), [0., 0.], **kwargs)
