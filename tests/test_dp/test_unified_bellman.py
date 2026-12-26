"""An explicit Bellman equation has the same timing and constraints in three solvers."""
from importlib.resources import files

import numpy as np
import pytest

import puremacro as pm
from puremacro import dp
from puremacro.validation import audit_result

EXAMPLES = files("puremacro.dp").joinpath("_examples")
PATH = EXAMPLES.joinpath("bellman_saving.mod")
SOURCE = PATH.read_text()


def test_choices_are_compiled_without_solving(monkeypatch):
    monkeypatch.setattr(dp.Model, "solve", lambda *_a, **_kw: pytest.fail("unexpected solve"))
    m = pm.load(PATH)
    assert m.kind == "dp"
    for method in ("vfi", "policy_iteration", "egm"):
        report = m.diagnose(method=method)
        assert report.passed and "Recover c" in str(report)
    assert not m.diagnose(method="hjb").passed
    summary = dp.explain_mod(PATH)
    assert "Control c" in summary and "expect(V(a(+1),z(+1)))" in summary
    assert m.spec._mod_source["text"] == SOURCE
    assert pm.load(files("puremacro.dsge").joinpath("_references/nk_policy.mod")).kind == "dynare"


@pytest.mark.parametrize("method", ["vfi", "policy_iteration", "egm"])
def test_original_style_and_explicit_bellman_agree(method):
    baseline = """
    parameters beta r gamma; beta=.89; r=.03; gamma=1;
    state a=20*linspace(0,1,51)^2;
    exogenous z=markov([.7,1.3],[.85,.15;.25,.75]);
    model; c=(1+r)*a+z-a(+1); reward=crra(c,gamma); end;
    constraints; c>0; end;
    """
    expected = dp.solve_mod(baseline, method=method, tol=1e-9)
    result = pm.load(PATH, params={"nodes": 51, "r": .03, "beta": .89, "gamma": 1}).solve(method=method)
    np.testing.assert_allclose(result.V, expected.V, atol=1.e-11)
    np.testing.assert_allclose(result.distribution, expected.distribution, atol=1.e-12)
    np.testing.assert_allclose(result.policy("c+a(+1)"), 1.03*result.grids["a"][:, None] + [.7, 1.3])
    assert result.method == method


def test_bellman_fixed_point_and_transition_direction_independently():
    # Compute the entire Bellman operator without calling PureMacro's evaluator.
    s = dp.solve_mod(PATH, params={"nodes": 41}, method="policy_iteration")
    a = s.grids["a"]
    income = np.array([.7, 1.3])
    P = np.array([[.85, .15], [.25, .75]])
    c = 1.02*a[:, None, None] + income - a[None, :, None]
    payoff = np.where(c > 0, 1 - 1/c, -np.inf)
    action_values = payoff + .95 * (s.V @ P.T)[None, :, :]
    np.testing.assert_allclose(action_values.max(axis=1), s.V, atol=2.e-12, rtol=0)
    np.testing.assert_allclose(a[action_values.argmax(axis=1)], s.policy("a(+1)"))
    np.testing.assert_allclose(s.mean("c"), .925 + .02*s.mean("a"), atol=5.e-10, rtol=0)


def test_discount_is_bound_once_and_control_can_feed_a_payoff_local():
    text = SOURCE.replace("beta", "patience").replace("crra(c,gamma)", "flow")
    text = text.replace("value V", "# flow=crra(c,gamma); value V")
    expected = dp.solve_mod(SOURCE, params={"beta": .93})
    s = dp.solve_mod(text, params={"patience": .93})
    np.testing.assert_allclose(s.V, expected.V)
    np.testing.assert_allclose(s.policy("flow"), 1 - 1/s.policy("c"))


def test_value_equation_on_a_discrete_machine_replacement_model():
    original = EXAMPLES.joinpath("replacement.mod").read_text()
    source = original.replace("maximize profit", "value J(wear) = maximize profit + beta*expect(J(wear(+1)))")
    np.testing.assert_allclose(dp.solve_mod(source).V, dp.solve_mod(original).V)


def test_multiple_costly_controls_and_both_budget_signs():
    source = """
    parameters b; b=.90;
    state assets=[0,1]; state stock=[0,1];
    bellman;
      choose spend for assets(+1), invest for stock(+1);
      value W(assets,stock) = maximize log(spend)+stock-.2*invest
                             + b*expect(W(assets(+1),stock(+1)));
    end;
    transitions; assets(+1)=assets+2-spend; stock(+1)=0+invest; end;
    constraints; spend>0; end;
    solve(method=policy_iteration,distribution=false);
    """
    s = dp.solve_mod(source)
    np.testing.assert_allclose(s.policy("assets+2"), s.policy("spend+assets(+1)"))
    np.testing.assert_allclose(s.policy("invest"), 1.)
    np.testing.assert_allclose(s.policy("stock(+1)"), 1.)


@pytest.mark.parametrize(("before", "after", "message"), [
    ("V(a,z)", "V(z,a)", "arguments"),
    ("V(a,z)", "V(a)", "arguments"),
    ("V(a(+1),z(+1))", "V(a(+1),z)", "continuation"),
    ("V(a(+1),z(+1))", "V(z(+1),a(+1))", "continuation"),
    ("V(a(+1),z(+1))", "V(a(+2),z(+1))", "continuation"),
    ("V(a(+1),z(+1))", "J(a(+1),z(+1))", "continuation"),
    ("V(a(+1),z(+1))", "V(a(+1)+1,z(+1))", "continuation"),
    ("beta*expect", "expect", "continuation"),
    ("beta*expect", "gamma*expect", "strictly between"),
    ("beta*expect", "beta*expect(V(a(+1),z(+1))) + beta*expect", "final continuation"),
    ("beta*expect", "undeclared*expect", "declared discount"),
    ("beta*expect", "beta*eval", "continuation"),
    ("value V", "maximize c; value V", "duplicate"),
    ("choose c", "choose z", "duplicate"),
    ("choose c for a(+1)", "choose c for a(+1), d for a(+1)", "duplicate"),
    ("choose c for a(+1)", "choose c for x(+1)", "deterministic transition"),
    ("a(+1)=cash-c;", "", "deterministic transition"),
    ("cash-c", "cash-c^2", "resources"),
    ("cash-c", "cash-2*c", "resources"),
    ("cash-c", "cash+c-c", "independent"),
    ("# cash=(1+r)*a+z", "cash=a(+1)+z", "current values"),
    ("# cash=(1+r)*a+z", "cash=(1+r)*a+z-c", "independent"),
    ("# cash=(1+r)*a+z", "cash=cash+1", "previously defined"),
    ("method=egm", "method=hjb", "continuous-time"),
    ("bellman(", "discount gamma; bellman(", "conflicts"),
    ("bellman(", "discount_rate beta; bellman(", "discount_rate"),
    ("# cash", "# expect=2; # cash", "reserved"),
    ("bellman(", "horizon=3; bellman(", "stationary"),
])
def test_invalid_controls_and_continuations_report_a_source_line(before, after, message):
    with pytest.raises(dp.ModelSpecError, match=rf"<dp.mod>:\d+: .*{message}"):
        dp.load_mod(SOURCE.replace(before, after))


@pytest.mark.parametrize(("old", "new"), [
    ("V(a,z)", "V(z,a)"), ("cash-c", "cash-c^2"), ("method=egm", "method=hjb"),
    ("crra(c,gamma)", "crra(c(+1),gamma)"), ("crra(c,gamma)", "crra(c+z(+1),gamma)"),
])
def test_compiler_errors_name_the_corresponding_statement(old, new):
    line = SOURCE[:SOURCE.index(old)].count("\n") + 1
    with pytest.raises(dp.ModelSpecError, match=rf"<dp.mod>:{line}:"):
        dp.load_mod(SOURCE.replace(old, new))


@pytest.mark.parametrize("method", ["vfi", "policy_iteration", "egm"])
def test_independent_euler_with_state_dependent_returns_and_bounds(method):
    text = SOURCE.replace("(1+r)*a", "(1+r*z)*a")
    s = dp.solve_mod(text, method=method, params={"nodes": 43})
    a = s.grids["a"]
    ap = s.policy("a(+1)")
    points = np.linspace(0., 20., 103)
    result = s.euler_residuals(points)
    assert result.shape == (103, 2)
    # Explicitly average over next period's income and use its return.
    R = np.array([1.014, 1.026])
    c = R*a[:, None] + [.7, 1.3] - ap
    for i, x in enumerate(points):
        for j in range(2):
            saving = np.interp(x, a, ap[:, j])
            now = np.interp(x, a, c[:, j])
            g = .95 * now**2 * sum(s.P[j, k] * R[k] * np.interp(saving, a, c[:, k]**-2)
                                   for k in range(2)) - 1
            expected = max(g, 0.) if saving == a[0] else min(g, 0.) if saving == a[-1] else g
            assert result[i, j] == pytest.approx(expected, abs=1.e-12)
    assert result[0, 0] == 0.


def test_euler_upper_cap_and_existing_validation_convention():
    capped = dp.solve_mod(SOURCE.replace("20*linspace", ".1*linspace"), method="policy_iteration")
    assert capped.policy("a(+1)")[-1, 1] == .1
    assert capped.euler_residuals()[-1, 1] == 0.
    s = dp.solve_mod(PATH)
    audit = next(record for record in audit_result(s).records if record.check == "euler_kkt_a")
    assert np.max(abs(s.euler_residuals())) == pytest.approx(audit.value)
    s.raw.c[1, 0] += .1
    with pytest.raises(dp.ModelSpecError, match="budget"):
        s.euler_residuals()


def test_euler_invalid_points_and_unsupported_programs(lc_sol, hjb_sol):
    s = dp.solve_mod(PATH)
    for points in ([-.01], [np.nan], [[1]], [21], [True], [], "x"):
        with pytest.raises(dp.ModelSpecError, match="inside the grid"):
            s.euler_residuals(points)
    for other in (lc_sol, hjb_sol, dp.solve_mod(EXAMPLES.joinpath("replacement.mod"))):
        with pytest.raises(dp.ModelSpecError, match="stationary one-asset"):
            other.euler_residuals()
