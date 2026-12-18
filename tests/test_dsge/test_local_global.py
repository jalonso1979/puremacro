"""Local and global solutions in the same observed-state coordinates."""

from importlib.resources import files

import numpy as np
import pytest

from puremacro.dsge.build import ModelError
from puremacro.dsge.local_global import solve_local_global

ROOT = files("puremacro.dsge").joinpath("_references")
GROWTH = ROOT.joinpath("recursive_growth.pm")


def growth_points():
    k, a = np.meshgrid(np.linspace(.083, .344, 15), np.linspace(-.127, .146, 13))
    return np.column_stack((k.ravel(), a.ravel()))


def test_growth_uses_current_productivity_instead_of_lagged_loading():
    states = growth_points()
    r = solve_local_global(GROWTH, points=states, local_order=2, orders=(8, 4),
                           tol=1e-8, strict=True, audit_quadrature_order=5)
    alpha, beta = .33, .95
    k_ss = (alpha*beta)**(1/(1-alpha))
    assert r.passed
    assert r.local_policy.state_names == ("k(-1)", "a")
    assert r.local_policy.control_names == ("k",)
    np.testing.assert_allclose(r.local_policy.steady_controls, [k_ss])
    np.testing.assert_allclose(r.local_policy.slope, [[alpha, k_ss]], atol=1e-10)
    np.testing.assert_allclose(r.local_policy.hessian[0],
                               [[alpha*(alpha-1)/k_ss, alpha], [alpha, k_ss]], atol=1e-9)
    np.testing.assert_allclose(r.local_policy.risk_adjustment, [0.], atol=1.e-11)
    assert len(r.audit_problem.shock_nodes) == 5 and len(r.problem.shock_nodes) == 3
    assert r.comparison.index.tolist() == ["local_1", "local_2", "global"]
    assert r.comparison.passed.tolist() == [False, False, True]
    assert r.comparison.max_kkt_residual.is_monotonic_decreasing
    exact = alpha*beta*np.exp(states[:, 1])*states[:, 0]**alpha
    np.testing.assert_allclose(r.global_solution(states)[:, 0], exact, atol=8.e-6, rtol=0)
    np.testing.assert_array_equal(r.local_audit.points, states)
    np.testing.assert_array_equal(r.global_audit.points, states)


def _files(tmp_path, src, pm):
    (tmp_path / "example.mod").write_text(src)
    file = tmp_path / "example.pm"
    file.write_text('use "example.mod"; recursive; ' + pm + ' end;')
    return file


def test_second_order_removes_observation_curvature_and_adds_risk(tmp_path):
    source = """
        var a y w; varexo e; parameters rho sig;
        rho=.4; sig=.02;
        model;
            [name='news'] a=rho*a(-1) + 2*e+.5*e^2;
            [name='forward'] y=a+(a(+1)-rho*a)^2;
            [name='today'] w=a^2;
        end;
        steady_state_model; a=0; y=0; w=0; end;
        shocks; var e; stderr sig; end;"""
    pm = """observe a; choose w,y; expect today,forward;
        innovation news, gaussian(e); domain a=[-.2,.2];"""
    # The observation itself contains e^2. At fixed *observed* a the
    # contemporaneous curvature in y must vanish. Future risk remains.
    path = _files(tmp_path, source, pm)
    pts = np.array([[.05], [-.1]])
    sigma = .015
    result = solve_local_global(path, params={"sig": sigma}, points=pts, local_order=2,
                                orders=5, strict=True, tol=1e-9, audit_tol=1e-8,
                                audit_quadrature_order=5)
    rule = result.local_policy
    np.testing.assert_allclose(rule.slope, [[0.], [1.]], atol=1.e-13)
    np.testing.assert_allclose(rule.risk_adjustment, [0., 4*sigma**2], atol=1.e-13)
    np.testing.assert_allclose(rule.hessian[:, 0, 0], [2., 0.], atol=1.e-12)
    np.testing.assert_allclose(rule.jacobian(pts)[:, :, 0], [[.1, 1.], [-.2, 1.]])
    np.testing.assert_allclose(rule.jacobian(pts[0]), rule.jacobian(pts)[0])
    # E[e^4] = 3 sigma^4, beyond second order. Quadrature captures it.
    expected = np.c_[pts**2, pts + 4*sigma**2 + .75*sigma**4]
    np.testing.assert_allclose(result.global_solution(pts), expected, atol=1.e-11, rtol=0)
    assert result.local_audit.max_residual == pytest.approx(.75*sigma**4, abs=1e-13)
    assert result.local_policy.to_frame().index.tolist() == ["w", "y"]
    assert result.global_audit.passed and not result.local_audit.passed
    pts[:] = 25
    assert result.global_audit.points.iloc[0, 0] == .05


def test_growth_with_reordered_states_and_parameter_overrides(tmp_path):
    source = ROOT.joinpath("recursive_growth.mod").read_text()
    # Translate to beginning-of-period stocks, retaining the same normalized companion.
    source = (source.replace("varexo e;", "varexo e; predetermined_variables k;")
              .replace("c+k=y", "c+k(+1)=y").replace("k(-1)^alpha", "k^alpha")
              .replace("(k*c(+1))", "(k(+1)*c(+1))"))
    pm = (GROWTH.read_text().replace("observe k(-1), a", "observe a, k(-1)")
          .replace("initial k=.16", "initial k=-100"))
    (tmp_path / "recursive_growth.mod").write_text(source)
    result = solve_local_global(pm, base_dir=tmp_path, params={"alpha": .3, "rho": .32},
                                points=[[.04, .2]], orders=(4, 8), strict=True, tol=1e-8)
    k_ss = (.3*.95)**(1/.7)
    np.testing.assert_allclose(result.local_policy.slope, [[k_ss, .3]], atol=1e-11)
    dr = result.local_solution.decision_rules()
    assert dr.ghx.loc["k", "a"] == pytest.approx(k_ss*.32)
    assert result.global_solution([.04,.2])[0] == pytest.approx(
        .3*.95*np.exp(.04)*.2**.3, abs=8.e-6)
    assert result.first_order_policy is result.local_policy
    assert result.first_order_audit is result.local_audit
    assert result.problem.metadata["initial_policy"] == (-100.,)
    assert result.projected_nodes == 0
    assert result.comparison.index.tolist() == ["local_1", "global"]


def test_local_rule_really_initializes_the_nodes(tmp_path, monkeypatch):
    from puremacro.dsge import local_global
    original = local_global.solve_time_iteration
    seen = []

    def observe(problem, seed, **kwargs):
        for s in ([.12, -.02], [.23, .04]):
            seen.append(seed(np.array(s)))
        # Replacing the source here must not change the independent audit.
        (tmp_path / "recursive_growth.mod").write_text("changed")
        return original(problem, seed, **kwargs)

    (tmp_path / "recursive_growth.mod").write_text(ROOT.joinpath("recursive_growth.mod").read_text())
    monkeypatch.setattr(local_global, "solve_time_iteration", observe)
    result = solve_local_global(GROWTH.read_text(), base_dir=tmp_path, local_order=2,
                                points=[[.12,-.02]], orders=(7,4),
                                strict=True, audit_quadrature_order=5)
    np.testing.assert_allclose(seen, result.local_policy([[.12,-.02],[.23,.04]]))
    assert abs(seen[0][0] - result.first_order_policy([.12,-.02])[0]) > 1e-4
    assert result.problem.metadata["source_hashes"] == result.audit_problem.metadata["source_hashes"]


def test_constrained_policy_has_correct_sign_and_off_grid_error():
    source = ROOT.joinpath("recursive_capacity.pm")
    pts = [[0., -.15], [.06008, -.12], [.12, .01]]
    with pytest.raises(ModelError, match="project_bounds"):
        solve_local_global(source, points=pts, basis="linear", orders=(9,17))
    r = solve_local_global(source, points=pts, orders=(9,17), basis="linear",
                           tol=1e-7, project_bounds=True, audit_tol=.003, audit_quadrature_order=5)
    # Independent saddle-path coefficients from the quadratic objective.
    beta, g, rho = .94, 1.2, .45
    d = 1 + g + beta*g
    a = (d - np.sqrt(d*d-4*beta*g*g)) / (2*beta*g)
    b = 1/(d-beta*g*(a+rho))
    np.testing.assert_allclose(r.local_policy.slope, [[a,b]], atol=1e-12)
    assert r.local_policy(pts[0])[0] < -.03
    assert r.global_solution(pts[0])[0] == pytest.approx(0, abs=1e-10)
    assert r.global_audit.residuals.iloc[0,0] > .09
    assert r.global_audit.kkt_residuals.iloc[0,0] == pytest.approx(0., abs=1.e-10)
    assert r.projected_nodes == 19
    assert r.global_solution.converged and r.global_solution.audit.passed
    assert r.global_audit.max_kkt_residual > .005 and not r.passed
    assert not r.local_audit.diagnostics.loc[0, "feasible"]
    assert "global convergence True" in r.summary()
    assert r.to_frame().equals(r.comparison)


def test_deterministic_lag_vanishing_at_first_order(tmp_path):
    source = """var x; model; [name='quad'] x=x(-1)^2; end;
                steady_state_model; x=0; end;"""
    file = _files(tmp_path, source, "observe x(-1); choose x; expect quad; domain x(-1)=[-.2,.2];")
    result = solve_local_global(file, points=[[.13]], local_order=2, orders=4, strict=True)
    assert result.local_policy([.13])[0] == pytest.approx(.13**2)
    assert result.first_order_policy([.13])[0] == pytest.approx(0.)
    assert result.global_solution.iterations == 1


def test_weak_shock_loading_and_redundant_observations_are_rejected(tmp_path):
    src = """var k a; varexo e;
        model;
            [name='law'] a=.2*k(-1)+e^2;
            [name='demand'] k=.5*a;
        end;
        steady_state_model; k=0; a=0; end;
        shocks; var e; stderr .02; end;"""
    pm = """observe k(-1),a; choose k; expect demand;
        innovation law, gaussian(e); domain k(-1)=[-.2,.2]; domain a=[-.2,.2];"""
    with pytest.raises(ModelError, match="rank deficient"):
        solve_local_global(_files(tmp_path, src, pm), points=[[.1, .1]])


def test_integration_domain_is_a_separate_requirement(tmp_path):
    src = """var x a; varexo e;
        model;
            [name='law'] a=.5*a(-1)+e;
            [name='forward'] x=a(+1);
        end;
        steady_state_model; x=0; a=0; end;
        shocks; var e; stderr .02; end;"""
    pm = """observe a; choose x; expect forward;
        innovation law, gaussian(e); domain a=[-.08,.08];"""
    file = _files(tmp_path, src, pm)
    options = dict(points=[[.075],[.085]], orders=4, quadrature_order=3, audit_quadrature_order=5)
    result = solve_local_global(file, **options)
    assert result.global_solution.converged
    assert result.global_audit.max_residual < 1e-12
    assert not result.passed
    d = result.global_audit.diagnostics
    assert d.state_inside.tolist() == [True, False]
    np.testing.assert_allclose(d.next_state_outside_mass, result.audit_problem.shock_weights[-1])
    assert result.comparison.outside_points.tolist() == [1, 1]
    with pytest.raises(RuntimeError, match="independent accuracy"):
        solve_local_global(file, strict=True, **options)
    with pytest.raises(ValueError, match="outside"):
        result.global_solution([.085])


def test_nonconvergence_never_passes_despite_loose_audit_tolerance():
    with pytest.warns(RuntimeWarning):
        result = solve_local_global(GROWTH, points=[[.2, .01]], orders=(5, 4),
                                    max_iter=1, audit_tol=1.)
    assert result.global_audit.passed
    assert not result.global_solution.converged and not result.passed


@pytest.mark.parametrize("options, message", [
    (dict(points=np.empty((0, 2))), "nonempty"),
    (dict(points=[.3]), "shape"),
    (dict(points=[.2,np.nan]), "finite"),
    (dict(initial_policy=[.2]), "initial policy"),
    (dict(audit_tol=-1), "audit_tol"),
    (dict(local_order=3), "local_order"),
    (dict(local_order=True), "local_order"),
    (dict(strict="yes"), "boolean"),
    (dict(project_bounds=1), "boolean"),
    (dict(audit_quadrature_order=True), "quadrature_order"),
])
def test_invalid_input(options, message):
    with pytest.raises(ValueError, match=message):
        solve_local_global(GROWTH, **{"points": [[.2, 0]], **options})


def test_labeled_audit_states_must_follow_observe_order():
    import pandas as pd
    with pytest.raises(ValueError, match="observe order"):
        solve_local_global(GROWTH, points=pd.DataFrame({"a":[0], "k(-1)":[.2]}))


def test_correlated_innovations_and_mixed_curvature(tmp_path):
    source = """
        var a b y; varexo v u;
        model;
            [name='first'] a=.3*a(-1)+.2*b(-1)+u;
            [name='second'] b=.4*b(-1)+v;
            [name='cross'] y=a*b+(a(+1)-.3*a-.2*b)*(b(+1)-.4*b);
        end;
        steady_state_model; a=0; b=0; y=0; end;
        shocks; var v; stderr .01; var u; stderr .02; corr u,v=-.35; end;"""
    pm = """observe b,a; choose y; expect cross;
        innovation first, gaussian(u); innovation second, gaussian(v);
        domain a=[-.2,.2]; domain b=[-.2,.2];"""
    points = np.array([[.12,-.034], [-.09,-.11]])
    r = solve_local_global(_files(tmp_path, source, pm), points=points, local_order=2,
                           orders=(4,4), audit_quadrature_order=5, audit_tol=1.e-10, strict=True)
    covariance = -.35*.01*.02
    np.testing.assert_allclose(r.local_policy.hessian[0], [[0,1],[1,0]], atol=1.e-10)
    np.testing.assert_allclose(r.local_policy.risk_adjustment, [covariance], atol=1.e-12)
    expected = np.prod(points, axis=1)+covariance
    np.testing.assert_allclose(r.local_policy(points)[:,0], expected, atol=1.e-12)
    np.testing.assert_allclose(r.global_solution(points)[:,0], expected, atol=1.e-12)
