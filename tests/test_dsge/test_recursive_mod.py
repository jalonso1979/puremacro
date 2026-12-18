"""Declarative local-to-global bridge checked against independent policies."""

from importlib.resources import files

import numpy as np
import pytest

from puremacro.dsge import ModelError, audit_policy, read_mod
from puremacro.dsge.recursive_mod import read_recursive_mod, solve_recursive_mod


GROWTH = """
var y c k a;
varexo e;
parameters alpha beta rho;
alpha=.33; beta=.95; rho=0;
model;
    [name='resources'] c+k=y;
    [name='production'] y=exp(a)*k(-1)^alpha;
    [name='Euler'] 1/c=beta*alpha*y(+1)/(k*c(+1));
    [name='productivity'] a=rho*a(-1)+e;
end;
shocks; var e; stderr .02; end;
"""
COMPANION = """
use "growth.mod";
recursive;
    observe k(-1), a; // stock inherited, current productivity known
    choose k;
    identities production, resources;
    expect Euler;
    innovation productivity, gaussian(e);
    domain k(-1)=[.08,.35];
    domain a=[-.15,.15];
    feasible c>0, k>0;
    initial k=.16;
end;
solve(method=time_iteration);
"""


def _files(tmp_path, model=GROWTH, companion=COMPANION):
    (tmp_path / "growth.mod").write_text(model)
    target = tmp_path / "growth.pm"
    target.write_text(companion)
    return target


def test_installed_growth_example_supports_local_and_global_solutions():
    folder = files("puremacro.dsge").joinpath("_references")
    source = read_mod(folder.joinpath("recursive_growth.mod"))
    local = source.solve()
    assert local is not None
    path = folder.joinpath("recursive_growth.pm")
    solution = solve_recursive_mod(path, orders=(8, 4), tol=1e-8, strict=True)
    x, a = np.meshgrid(np.linspace(.08, .35, 25), np.linspace(-.15, .15, 23))
    points = np.column_stack([x.ravel(), a.ravel()])
    exact = .33 * .95 * np.exp(points[:, 1]) * points[:, 0]**.33
    np.testing.assert_allclose(solution(points)[:, 0], exact, atol=8.e-6, rtol=0)
    assert audit_policy(read_recursive_mod(path), solution, points, tol=1.e-4).passed


def test_growth_policy_and_all_source_equations(tmp_path):
    file = _files(tmp_path)
    problem = read_recursive_mod(file)
    assert problem.state_names == ("k(-1)", "a")
    assert problem.control_names == ("k",)
    assert problem.equation_names == ("Euler",)
    assert problem.metadata["source_hashes"]
    assert not problem.admissible([.1, 0], [.6])
    assert not problem.admissible([.1, 0], [0])
    assert not problem.admissible([-.1, 0], [.1])
    result = solve_recursive_mod(file, orders=(8, 4), tol=1e-8, strict=True)
    assert result.converged and result.audit.passed
    points = np.random.default_rng(72).uniform([.08, -.15], [.35, .15], size=(40, 2))

    def exact(s):
        return np.array([.33 * .95 * np.exp(s[1]) * s[0]**.33])

    assert audit_policy(problem, exact, points, tol=1e-12).passed
    assert audit_policy(problem, result, points, tol=1.e-4).passed
    np.testing.assert_allclose(result(points), [exact(s) for s in points], atol=8e-6, rtol=0)

    # Evaluate the full original model independently, including eliminated rows.
    source = read_mod(tmp_path / "growth.mod")

    def current(s):
        y = np.exp(s[1]) * s[0]**.33
        k = result(s)[0]
        return [y, y - k, k, s[1]]

    for state in points[:5]:
        yc = current(state)
        for shock in problem.shock_nodes:
            following = problem.transition(state, result(state), shock)
            np.testing.assert_allclose(following, [yc[2], shock[0]])
            yp = current(following)
            raw = source.residuals(yp, yc, [0, 0, state[0], 0], [state[1]])
            np.testing.assert_allclose(raw[[0, 1, 3]], 0, atol=1.e-13)
            equation = problem.residual(state, result(state), following, result(following), shock)
            np.testing.assert_allclose(equation, raw[[2]], atol=1.e-13)


def test_persistent_innovation_overrides_and_snapshot(tmp_path):
    file = _files(tmp_path)
    problem = read_recursive_mod(COMPANION, base_dir=tmp_path,
                                 params={"rho": .7, "alpha": .4}, quadrature_order=5)
    (tmp_path / "growth.mod").write_text("changed")
    file.write_text("changed")
    s = np.array([.14, .04])
    sp = problem.transition(s, [.19], [-.01])
    np.testing.assert_allclose(sp, [.19, .7 * .04 - .01])
    assert len(problem.shock_nodes) == 5
    assert problem.shock_weights @ problem.shock_nodes[:, 0]**2 == pytest.approx(.02**2)
    c = np.exp(.04) * .14**.4 - .19
    yp = np.exp(sp[1]) * .19**.4
    r = problem.residual(s, [.19], sp, [.17], [-.01])
    assert r[0] == pytest.approx(1/c - .95*.4*yp/(.19*(yp-.17)))


def test_control_need_not_be_the_stock(tmp_path):
    # Saving is now implied by resources. The Euler expectation remains intact.
    pm = COMPANION.replace("choose k", "choose c").replace("initial k=.16", "initial c=.25")
    problem = read_recursive_mod(_files(tmp_path, companion=pm))
    np.testing.assert_allclose(problem.transition([.2, .03], [.35], [.01]),
                               [np.exp(.03)*.2**.33 - .35, .01])


def test_deterministic_complementarity_and_explicit_initial_policy(tmp_path):
    model = """var x; model; [name='slack'] x=.5*x(-1)-.25; end;"""
    pm = """use "growth.mod"; recursive;
        observe x(-1); choose x; expect slack;
        domain x(-1)=[0,1]; bounds x=[0,1]; complementarity slack, x;
    end;"""
    file = _files(tmp_path, model, pm)
    problem = read_recursive_mod(file)
    assert problem.complementarity == {0: 0}
    with pytest.raises(ModelError, match="initial"):
        solve_recursive_mod(file)
    result = solve_recursive_mod(file, initial_policy=[.3], orders=10, basis="linear", strict=True)
    grid = np.linspace(0, 1, 21)[:, None]
    np.testing.assert_allclose(result(grid), np.maximum(.5*grid - .25, 0), atol=1e-7)


@pytest.mark.parametrize("old,new,reason", [
    ("choose k;", "choose k; choose k;", "duplicate"),
    ("k(-1), a;", "a;", "domain"),
    ("expect Euler;", "expect resources;", "equation"),
    ("expect Euler;", "expect Euler, missing;", "equation"),
    ("production, resources", "resources, production", "resources"),
    ("domain a=", "domain c=", "domain"),
    ("-.15,.15", ".15,-.15", "increasing"),
    ("gaussian(e)", "gaussian(u)", "shock"),
    ("gaussian(e)", "uniform(e)", "invalid"),
    ("feasible c>0", "feasible x>0", "feasible"),
    ("c>0", "c>__import__('os')", "invalid"),
    ("initial k=.16;", "initial k=1e999;", "finite"),
    ("time_iteration", "vfi", "solve"),
    ("end;", "end; ignored;", "end"),
    ("initial k=.16;", "initial k=.16; system('boom');", "invalid"),
])
def test_invalid_companion(tmp_path, old, new, reason):
    with pytest.raises(ModelError, match=reason):
        read_recursive_mod(_files(tmp_path, companion=COMPANION.replace(old, new)))


@pytest.mark.parametrize("old,new,reason", [
    ("c+k=y", "c^2+k=y", "resources"),
    ("exp(a)", "exp(a(+1))", "production"),
    ("1/c=", "1/c(-1)=", "Euler"),
    ("1/c=", "1/c+e=", "Euler"),
    ("rho*a(-1)+e", "rho*a(-1)", "productivity"),
    ("rho*a(-1)+e", "rho*k+e", "productivity"),
    ("1/c=", "1/steady_state(c)=", "STEADY_STATE"),
    ("1/c=", "1/expectation(-1)(c)=", "EXPECTATION"),
    ("k(-1)", "k(-2)", "auxiliary"),
    ("k(-1)", "k(-1.5)", "integer"),
    ("a(-1)", "a(-1.1)", "integer"),
    ("exp(a)", "max(exp(a),NaN)", "finite"),
    ("1/c=", "min(1/c,Inf)=", "finite"),
    ("beta=.95", "beta=max(.95,NaN)", "finite"),
    ("[name='resources'] c+k=y", "# extra=sign(NaN); [name='resources'] c+k=y+extra", "finite"),
    ("[name='resources'] c+k=y", "# total=y; [name='resources'] c+k=total+sign(NaN)", "finite"),
    ("stderr .02;", "stderr max(.02,NaN);", "finite"),
    ("stderr .02;", "stderr .02; var e; stderr .03;", "duplicate"),
    ("stderr .02;", "stderr -.02;", "negative"),
    ("stderr .02;", "stderr .02; var e,e=.03;", "distinct shocks"),
    ("stderr .02;", "stderr .02; var e; periods 1:2; values .1;", "deterministic"),
    ("shocks; var e; stderr .02; end;", "", "variance"),
    ("name='Euler'", "name='resources'", "duplicate"),
])
def test_invalid_model_roles(tmp_path, old, new, reason):
    with pytest.raises(ModelError, match=reason):
        read_recursive_mod(_files(tmp_path, model=GROWTH.replace(old, new)))


def test_correlated_future_risk_and_domain_exit(tmp_path):
    # An exact second moment distinguishes conditional integration from
    # evaluating the residual at the mean future shock.
    model = """
    var x a b; varexo e u;
    model;
        [name='law_a'] a=e;
        [name='law_b'] b=u;
        [name='moment'] x=(a(+1)+b(+1))^2;
    end;
    shocks; var e; stderr .03; var u; stderr .02; corr e,u=.5; end;
    """
    pm = """use "growth.mod"; recursive;
      observe b, a; choose x;
      innovation law_b, gaussian(u);
      innovation law_a, gaussian(e);
      expect moment;
      domain b=[-.2,.2]; domain a=[-.2,.2];
      initial x=0;
    end;"""
    file = _files(tmp_path, model, pm)
    problem = read_recursive_mod(file)
    # Order of declarations in the source defines the shock vector.
    np.testing.assert_allclose(problem.transition([0, 0], [0], [.04, -.01]), [-.01, .04])
    result = solve_recursive_mod(file, orders=(2, 2), strict=True, tol=1e-10)
    exact = .03**2 + .02**2 + 2*.03*.02*.5
    np.testing.assert_allclose(result([.07, -.02]), [exact], atol=1.e-11, rtol=0)
    small = read_recursive_mod(pm.replace("[-.2,.2]", "[-.01,.01]"), base_dir=tmp_path)
    report = audit_policy(small, lambda _: [exact], [[0, 0]], tol=1e-10)
    assert report.max_residual < 1e-12
    assert not report.passed
    assert report.diagnostics.next_state_outside_mass.iloc[0] > .1

    # Changing just one variance does not reapply the previous correlation.
    revised = model + "shocks; var e; stderr .04; end;"
    newer = read_recursive_mod(_files(tmp_path, model=revised, companion=pm))
    revised_moment = newer.shock_weights @ newer.shock_nodes.sum(axis=1)**2
    assert revised_moment == pytest.approx(.04**2 + .02**2 + 2*.03*.02*.5)


def test_initial_admissibility_and_solver_override(tmp_path):
    file = _files(tmp_path, companion=COMPANION.replace("initial k=.16", "initial k=1"))
    with pytest.raises(ValueError, match="inadmissible"):
        solve_recursive_mod(file)
    solution = solve_recursive_mod(file, initial_policy=[.16], orders=(7, 3), strict=True)
    assert solution.converged


@pytest.mark.parametrize("order", [0, -1, 1.5, True, 101])
def test_invalid_integration_budget(tmp_path, order):
    with pytest.raises(ModelError, match="quadrature_order"):
        read_recursive_mod(_files(tmp_path), quadrature_order=order)


@pytest.mark.parametrize("old,new,reason", [
    ("k(-1), a", "k(-1), k", "distinct"),
    ("k(-1), a", "k(-1), k(-1), a", "duplicate"),
    ("initial k=.16;", "initial c=.16;", "initial"),
    ("initial k=.16;", "bounds y=[0,.35];", "bounds"),
    ("initial k=.16;", "complementarity Euler, k;", "bounded control"),
    ("initial k=.16;", "domain k(-1)=[.1,.4];", "duplicate"),
    ("domain a=[-.15,.15];", "domain a=[-.15,.15]; bounds k=[.1,.1];", "increasing"),
    ("end;", "end; solve(method=time_iteration);", "end"),
    ("time_iteration);", "time_iteration)", "semicolon"),
])
def test_other_invalid_declarations(tmp_path, old, new, reason):
    pm = COMPANION.replace(old, new)
    if new == "k(-1), k":
        pm = pm.replace("domain a=", "domain k=")
    with pytest.raises(ModelError, match=reason):
        read_recursive_mod(_files(tmp_path, companion=pm))


def test_stock_timing_variants_match_in_the_same_companion(tmp_path):
    stock_start = (GROWTH.replace("varexo e;", "varexo e; predetermined_variables k;")
                   .replace("c+k=y", "c+k(+1)=y")
                   .replace("k(-1)^alpha", "k^alpha")
                   .replace("(k*c(+1))", "(k(+1)*c(+1))"))
    base = read_recursive_mod(_files(tmp_path), params={"rho": .65})
    alternate = read_recursive_mod(_files(tmp_path, model=stock_start), params={"rho": .65})
    s, x, e, xp = [.16, .03], [.17], [.02], [.2]
    sp = base.transition(s, x, e)
    np.testing.assert_allclose(alternate.transition(s, x, e), sp)
    np.testing.assert_allclose(alternate.residual(s, x, sp, xp, e), base.residual(s, x, sp, xp, e))


def test_multiple_controls_and_model_locals(tmp_path):
    model = """
    var x y z;
    model;
        #budget=2*z(-1);
        [name='sum'] x+y=budget;
        [name='spread'] y-x=.5;
        [name='carry'] x+.25=z;
    end;
    """
    pm = """use "growth.mod"; recursive;
        observe z(-1); choose x,y;
        identities carry;
        expect sum,spread;
        domain z(-1)=[1,2];
        initial x=1; initial y=1;
    end;"""
    file = _files(tmp_path, model, pm)
    problem = read_recursive_mod(file)
    np.testing.assert_allclose(problem.transition([1.6], [1.35, 1.85], []), [1.6])
    sol = solve_recursive_mod(file, orders=3, strict=True)
    np.testing.assert_allclose(sol([1.6]), [1.35, 1.85], atol=1e-8, rtol=0)
