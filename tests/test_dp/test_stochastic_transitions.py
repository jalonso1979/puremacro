"""Stationary controlled Bernoulli risk, checked against explicit Markov chains."""
from itertools import product

import numpy as np
import pytest

from puremacro import dp

SEARCH = """
parameters beta b tax cost;
beta=.95; b=.6; tax=.1; cost=.3;
state job=[0,1];
discrete effort=[0,1];
bellman;
    choose effort;
    pay = job*(1-tax)+(1-job)*b;
    hire = .2 + .5*effort;
    maximize pay - cost*effort;
end;
constraints; effort <= 1-job; end;
transitions;
    job(+1) ~ bernoulli(
        .9*job + (1-job)*hire
    );
end;
aggregates; employment=job; access=job(+1)^2; end;
"""


@pytest.mark.parametrize("method", ["vfi", "policy_iteration"])
@pytest.mark.parametrize("tax, search", [(.1, 1), (.3, 0)])
def test_job_search_matches_all_policies(method, tax, search):
    values = []
    for d in (0, 1):
        q = .2 + .5*d
        P = np.array([[1-q, q], [.1, .9]])
        values.append(np.linalg.solve(np.eye(2) - .95*P, [.6-.3*d, 1-tax]))
    result = dp.solve_mod(SEARCH, params={"tax": tax}, method=method, tol=1e-11)
    assert result.method == method
    np.testing.assert_allclose(result.V[:, 0], np.max(values, axis=0), rtol=0, atol=3e-10)
    np.testing.assert_array_equal(result.policy("effort")[:, 0], [search, 0])
    q = .2 + .5*search
    P = np.array([[1-q, q], [.1, .9]])
    np.testing.assert_allclose(result.policy("job(+1)")[:, 0], P[:, 1])
    np.testing.assert_allclose(result.policy("job(+1)^2")[:, 0], P[:, 1])
    np.testing.assert_allclose(result.raw.transition.toarray(), P)
    np.testing.assert_allclose(result.distribution[:, 0], np.array([.1, q])/(.1+q))
    assert result.aggregates["employment"] == pytest.approx(q/(.1+q))
    assert result.aggregates["access"] == pytest.approx(q/(.1+q))
    assert result.raw.bellman_residual <= 1e-11
    assert result.raw.value_error_bound == pytest.approx(result.raw.bellman_residual/.05)
    assert "Bellman residual" in result.summary().index
    assert "job(+1) ~ bernoulli" in dp.explain_mod(SEARCH)


def test_simulation_records_draws_and_choices():
    sol = dp.solve_mod(SEARCH, distribution=False)
    assert sol.distribution is None
    kwargs = dict(seed=44, init={"job": 0}, record=["job", "job(+1)", "effort"])
    panel = sol.simulate(30_000, 3, **kwargs)
    same = sol.simulate(30_000, 3, **kwargs)
    np.testing.assert_array_equal(panel["job(+1)"], same["job(+1)"])
    np.testing.assert_array_equal(panel["job"][:, 1:], panel["job(+1)"][:, :-1])
    np.testing.assert_array_equal(panel["effort"], 1-panel["job"])
    assert panel["job"][:, 1].mean() == pytest.approx(.7, abs=.01)
    assert panel["job"][:, 2].mean() == pytest.approx(.7*.9 + .3*.7, abs=.01)


def test_shocks_and_binary_success_use_joint_conditional_law():
    P = np.array([[.8,.2], [.3,.7]])
    m = dp.Model().parameters(beta=.9).state("x", [0, 1]).discrete("d", [0, 1])
    m.exogenous("z", dp.Markov([0, 1], P))
    m.bernoulli("x", ".1+.3*d+.4*z").reward("x*(1+z)-.35*d")
    m.aggregate(success="x(+1)*z")
    all_values = []
    for d in product([0, 1], repeat=4):
        q = .1 + .3*np.array(d) + np.array([0., .4, 0., .4])
        joint = np.column_stack(((1-q[:, None])*np.tile(P, (2, 1)), q[:, None]*np.tile(P, (2, 1))))
        reward = np.array([0., 0., 1., 2.])-.35*np.array(d)
        all_values.append(np.linalg.solve(np.eye(4)-.9*joint, reward))
    sol = m.solve(method="policy_iteration")
    np.testing.assert_allclose(sol.V.ravel(), np.max(all_values, axis=0), atol=1e-12)
    mu = sol.distribution.ravel()
    np.testing.assert_allclose(mu @ sol.raw.transition, mu, atol=1e-12)
    assert sol.aggregates["success"] == pytest.approx(mu[1::2] @ sol.raw.success_probability[:, 1])
    # Condition next job on today's shock, independently of tomorrow's shock.
    p = sol.simulate(30_000, 2, init={"x": 0, "z": 1}, seed=46)
    assert (p["x"][:,1]*p["z"][:,1]).mean() == pytest.approx(.7*sol.raw.success_probability[0,1], abs=.012)


@pytest.mark.parametrize("law", ["1-job", "job"])
def test_periodic_and_reducible_chains_use_long_run_mass(law):
    sol = dp.solve_mod(SEARCH.replace(".9*job + (1-job)*hire", law))
    np.testing.assert_allclose(sol.distribution[:,0], [.5, .5])
    p = sol.simulate(5, 4, init={"job":0})
    expected = [0.,1.,0.,1.] if law=="1-job" else [0.]*4
    np.testing.assert_array_equal(p["job"], np.tile(expected, (5,1)))


def test_kernel_conditions_prices_and_masks_infeasible_actions():
    from puremacro.dp._stochastic import bernoulli_kernel

    source = SEARCH.replace("beta b tax cost", "beta b cost").replace("tax=.1;", "price tax=[0,.5];")
    source += "clear=tax*employment-b*(1-employment);"
    compiled = dp.load_mod(source).check()
    k = bernoulli_kernel(compiled, prices={"tax": .25})
    np.testing.assert_allclose(k.reward[:,0], [[.6,.3],[.75,-np.inf]])
    np.testing.assert_allclose(k.probability[:,0], [[.2,.7],[.9,0.]])
    np.testing.assert_allclose(k.aggregate("access")[:,0], [[.2,.7],[.9,0.]])
    with pytest.raises(dp.ModelSpecError, match="price"):
        bernoulli_kernel(compiled)
    with pytest.raises(dp.ModelSpecError, match="enumerate"):
        dp.solve_mod(source)
    # Invalid only for an explicitly excluded state-action pair.
    sol = dp.solve_mod(SEARCH.replace(".9*job", "(.9+effort)*job"))
    assert sol.mean("job") == pytest.approx(.875)


@pytest.mark.parametrize("rhs", ["1.00000001", "-.000001", "sqrt(-1)", ".7+.4*effort"])
def test_invalid_probabilities_fail_on_feasible_rows(rhs):
    with pytest.raises(dp.ModelSpecError, match="probabilit"):
        dp.solve_mod(SEARCH.replace(".9*job + (1-job)*hire", rhs))


@pytest.mark.parametrize("old,new", [
    ("[0,1];\ndiscrete", "[1,2];\ndiscrete"),
    ("state job", "state a=[0,1]; state job"),
    ("state job", "horizon=2; state job"),
    ("transitions;", "taste_shocks=.2; transitions;"),
    ("hire =", "hire = job(+1)+"),
    ("maximize pay", "maximize job(+1)*pay"),
    ("effort <=", "job(+1)*effort <="),
    ("transitions;", "transitions; job(+1)=1;"),
    ("job(+1) ~", "missing(+1) ~"),
    ("bernoulli(", "unknown("),
    ("beta=.95", "beta=1"),
])
def test_reject_unsupported_declarations(old, new):
    with pytest.raises(dp.ModelSpecError):
        dp.load_mod(SEARCH.replace(old, new))


@pytest.mark.parametrize("options", ["method=egm", "method=hjb", "backend=mlx",
                                      "ties=mix", "equilibria=enumerate", "ties=x"])
def test_reject_inapplicable_options(options):
    with pytest.raises(dp.ModelSpecError):
        dp.load_mod(SEARCH + f"solve({options});")


@pytest.mark.parametrize("method", ["vfi", "policy_iteration"])
def test_exhausted_solves_do_not_return_a_policy(method):
    with pytest.raises(RuntimeError, match="converge"):
        dp.solve_mod(SEARCH, method=method, max_iter=1, tol=1e-12)


def test_explicit_constraints_distinguish_bad_payoffs_from_excluded_actions():
    bad = SEARCH.replace("maximize pay - cost*effort", "maximize sqrt(-effort)")
    with pytest.raises(dp.ModelSpecError, match="reward"):
        dp.solve_mod(bad)
    good = bad.replace("effort <= 1-job", "effort <= 0")
    np.testing.assert_array_equal(dp.solve_mod(good).policy("effort"), 0.)


def test_deterministic_successor_ignores_impossible_undefined_terms():
    sol = dp.solve_mod(SEARCH.replace(".9*job + (1-job)*hire", "1"))
    np.testing.assert_array_equal(sol.policy("1/job(+1)"), 1.)


@pytest.mark.parametrize("expr", ["1/0", "(-1)^.5"])
def test_invalid_probability_domain(expr):
    with pytest.raises(dp.ModelSpecError):
        dp.solve_mod(SEARCH.replace(".9*job + (1-job)*hire", expr))


def test_shock_transition_cannot_silently_change_total_mass():
    m = dp.load_mod(SEARCH)
    m.exogenous("z", dp.Markov([0, 1], [[.8,.2], [.3,.70000001]]))
    with pytest.raises(dp.ModelSpecError, match="summing"):
        m.solve()


def test_no_jumps_into_singular_chains_or_hidden_action_changes():
    source = SEARCH.replace(".9*job + (1-job)*hire", "job*(1-1e-9)+(1-job)*3e-9")
    s = dp.solve_mod(source, method="policy_iteration")
    np.testing.assert_allclose(s.distribution[:,0], [.25, .75], atol=1e-8)
    np.testing.assert_array_equal(s.policy("effort"), 0.)


@pytest.mark.parametrize("term", ["job", "effort", "pay"])
def test_clearing_requires_aggregation_of_household_variables(term):
    source = SEARCH.replace("beta b tax cost", "beta b cost").replace("tax=.1;", "price tax=[0,.5];")
    source += f"clear=tax*employment-b*(1-employment)+{term};"
    with pytest.raises(dp.ModelSpecError, match="aggregate"):
        dp.load_mod(source)


def test_tied_policy_evaluation_does_not_cycle_at_machine_precision():
    m = (dp.Model().parameters(beta=.95).state("x", [0,1]).discrete("d", [0,1])
         .bernoulli("x", ".3+.5*d").reward("1").subject_to("d<=1-x"))
    sol = m.solve(method="policy_iteration", max_iter=8)
    np.testing.assert_allclose(sol.V, 20., atol=1e-12, rtol=0)
    np.testing.assert_allclose(sol.distribution.ravel() @ sol.raw.transition,
                               sol.distribution.ravel(), atol=1e-13)


@pytest.mark.parametrize("beta", [.999999999, np.nextafter(1., 0.)])
def test_policy_evaluation_persistent_discount_constant_flow(beta):
    m = (dp.Model().parameters(beta=beta).state("x", [0,1]).discrete("d", [0,1])
         .bernoulli("x", ".3").reward("1-d"))
    sol = m.solve(method="policy_iteration")
    np.testing.assert_allclose(sol.V, 1./(1.-beta), rtol=1.e-15)


def test_separate_value_levels_in_disconnected_bernoulli_classes():
    beta = np.nextafter(1., 0.)
    model = (dp.Model().parameters(beta=beta).state("x", [0,1]).discrete("d", [0,1])
             .bernoulli("x", "x").reward("1-x+1e-20*x-d"))
    sol = model.solve(method="policy_iteration")
    np.testing.assert_allclose(sol.V[:,0], np.array([1., 1e-20])/(1.-beta), rtol=1e-15)
