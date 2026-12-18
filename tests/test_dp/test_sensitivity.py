"""Independent checks on stationary DP implicit derivatives."""
from importlib.resources import files

import numpy as np
import pytest

from puremacro import dp
from puremacro.dp.sensitivity import differentiate_mod

EXAMPLES = files("puremacro.dp").joinpath("_examples")
SEARCH = EXAMPLES.joinpath("search.mod").read_text()
MACHINE = EXAMPLES.joinpath("replacement.mod").read_text()


def test_analytical_extreme_and_mixed_branches():
    for i, finding in [(0, .7), (2, .2)]:
        pure = differentiate_mod(SEARCH, wrt=["b", "sep"], equilibrium=i)
        assert not pure.mixed
        np.testing.assert_allclose(pure.jacobian.loc["tax"], [.1/finding, .6/finding], atol=1e-14)
        np.testing.assert_allclose(pure.jacobian.loc["mu[0]"], [0., finding/(finding+.1)**2], atol=1e-14)
        np.testing.assert_allclose(pure.jacobian.loc["pi[0,1]"], 0.)
    mixed = differentiate_mod(SEARCH, wrt=["b", "cost", "sep"], equilibrium=1)
    # Bellman indifference requires V1-V0 = cost / (beta * .5).
    assert mixed.mixed
    np.testing.assert_allclose(mixed.jacobian.loc["tax"],
                               [-1., -(1.-.95*(1-.1-.2))/(.95*.5), -.3/.5], atol=1e-13)
    t = mixed.levels["tax"]
    assert mixed.jacobian.loc["mu[0]", "b"] == pytest.approx(-1./(.6+t))
    assert mixed.jacobian.loc["pi[0,1]", "b"] == pytest.approx(.1*(.6+t)/(.5*t*t))
    assert mixed.residual < 1e-13
    assert 1 < mixed.condition_number < 1e5


def test_select_branch_and_refuse_switch():
    with pytest.raises(dp.ModelSpecError, match="equilibrium"):
        differentiate_mod(SEARCH, wrt="b")
    cutoff = (1-.3*(1-.95*(1-.1-.2))/(.95*.5))/1.5
    with pytest.raises(dp.ModelSpecError, match="tie|switch"):
        differentiate_mod(SEARCH, wrt="b", params={"b":cutoff}, equilibrium=1)


INSURANCE = EXAMPLES.joinpath("training_insurance.mod").read_text()


def _levels(source, params, branch=None):
    """Resolve independently with the public solver, never calling the differentiator."""
    result = dp.solve_mod(source, params=params)
    if branch is not None:
        eq = result.equilibria[branch]
        v, m = np.array(eq.values), np.array(eq.distribution)
        data = {result.price_name: eq.price, **eq.aggregates}
        for i, row in enumerate(eq.action_probabilities):
            data.update({f"pi[{i},{a}]":p for a,p in enumerate(row)})
    else:
        v, m = result.V.ravel(), result.distribution.ravel()
        data = {**result.prices, **result.aggregates}
    data.update({f"V[{i}]":x for i,x in enumerate(v)})
    data.update({f"mu[{i}]":x for i,x in enumerate(m)})
    data["E[V]"] = m @ v
    return data


def _check_perturbations(src, base, index=None):
    answer = dp.differentiate_mod(src, params=base, wrt=list(base), equilibrium=index)
    target = _levels(src, base, index)
    rows = list(target)
    np.testing.assert_allclose(answer.levels.loc[rows], list(target.values()), atol=1e-12)
    for name, value in base.items():
        h = 1.e-6
        hi = _levels(src, {**base, name:value+h}, index)
        lo = _levels(src, {**base, name:value-h}, index)
        fd = [(hi[k]-lo[k])/(2*h) for k in rows]
        np.testing.assert_allclose(answer.jacobian.loc[rows,name], fd, rtol=2.e-6, atol=3.e-8)
    np.testing.assert_allclose(answer.within_state + answer.composition,
                               answer.jacobian.loc[answer.composition.index], atol=1.e-12)
    np.testing.assert_allclose(answer.jacobian.filter(regex=r"^mu\[", axis=0).sum(), 0., atol=1.e-12)
    return answer


@pytest.mark.parametrize("branch", [0, 1, 2])
def test_independent_resolves_by_branch(branch):
    result = _check_perturbations(SEARCH, {"b":.6, "sep":.1, "cost":.3, "beta":.95}, branch)
    if branch == 1:
        assert result.within_state.loc["Search", "b"] == pytest.approx(1.061453, abs=1e-6)
        assert result.composition.loc["Search", "b"] == pytest.approx(-.300438, abs=1e-6)


def test_training_implicit_price_and_policy_optimum():
    from scipy.optimize import brentq
    result = _check_perturbations(INSURANCE, {"b":.60, "effect":.18, "cost":.08})
    assert result.levels["U"] == pytest.approx(.18/(.25+.18+.18))
    assert result.jacobian.loc["U","effect"] == pytest.approx(-.18/(.25+.18+.18)**2)
    # In this model only the unemployed train, adding one unit of upward
    # probability per unit of effectiveness, at a fixed distribution.
    assert result.within_state.loc["Up","effect"] == pytest.approx(result.levels["U"])
    assert result.composition.loc["Up","effect"] < 0.
    np.testing.assert_allclose(result.jacobian.loc["C"], result.jacobian.loc["Y"], atol=1.e-14)
    def welfare_slope(b):
        return differentiate_mod(INSURANCE, wrt="b", params={"b":b}).jacobian.loc["E[V]","b"]
    optimum = brentq(welfare_slope, .6, .95)
    # Fixed training decisions, log utility, proportional tax. The solution
    # equates b to unconditional pretax payroll Y.
    assert optimum == pytest.approx(result.levels["Y"], abs=1e-10)
    other = differentiate_mod(INSURANCE.replace("[0,.34]","[.40,.70]"), wrt="b", params={"b":optimum})
    assert other.levels["pi[0,1]"] == 0.
    assert other.levels["tax"] == pytest.approx(.5537514, abs=1.e-7)


def test_price_feedback_into_transition_matrix():
    text = """
    parameters beta alpha; beta=.96; alpha=.2;
    state x=[0,1]; discrete d=[0,1]; price p=[0,.8];
    bellman; choose d; q=alpha+.2*p; maximize x-d; end;
    transitions; x(+1) ~ categorical([1-q,q]); end;
    aggregates; X=x; Z=exp(x(+1)); end;
    clear=p-X;
    solve(method=policy_iteration,xtol=1e-12);
    """
    s = _check_perturbations(text, {"alpha":.2})
    assert s.jacobian.loc["p","alpha"] == pytest.approx(1.25)
    assert s.jacobian.loc["Z","alpha"] == pytest.approx(1.25*np.expm1(1.))


def test_periodic_replacement_policy_and_cost():
    result = _check_perturbations(MACHINE, {"cost":4., "wear_cost":1., "beta":.95})
    assert result.jacobian.loc["E[V]","cost"] == pytest.approx(-1/(3*(1-.95)))
    assert result.policy_gap > 0


def test_dependent_calibrations_and_overrides():
    text = MACHINE.replace("parameters beta", "parameters root beta").replace("cost = 4;", "root=1; cost=exp(root-1)+3*root^2;")
    a = _check_perturbations(text, {"root":1.})
    b = differentiate_mod(MACHINE, wrt="cost")
    np.testing.assert_allclose(a.jacobian, 7*b.jacobian, atol=1e-13)
    fixed = differentiate_mod(text, wrt=["root","cost"], params={"cost":4.})
    np.testing.assert_allclose(fixed.jacobian["root"], 0.)
    np.testing.assert_allclose(fixed.jacobian["cost"], b.jacobian["cost"])
    with pytest.raises(dp.ModelSpecError, match="depends"):
        differentiate_mod(text, wrt=["root","cost"])


def test_fixed_bernoulli_and_independent_shocks():
    text = """
    parameters beta p; beta=.93; p=.34;
    state x=[0,1]; exogenous z=markov([0,1],[.83,.17;.43,.57]); discrete d=[0,1];
    bellman; choose d; maximize x+z-.1*d; end;
    transitions; x(+1) ~ bernoulli(p+.2*d+.1*z); end;
    aggregates; Risk=x(+1)^2; end;
    solve(method=policy_iteration);
    """
    s = _check_perturbations(text, {"p":.34})
    assert s.jacobian.loc["Risk","p"] == pytest.approx(1.)
    # Nonlinear successor aggregate uses the integral of f(x'), not f(E x').
    assert s.jacobian.loc["Risk","p"] != pytest.approx(2.*s.levels["Risk"])


@pytest.mark.parametrize("gamma",[1., 1.5])
def test_freely_chosen_saving_and_crra(gamma):
    text = """
    parameters beta w gamma; beta=.7; w=1.2; gamma=1.;
    state a=[0,.5,1.5];
    bellman; choose a(+1); c=w+.9*a-a(+1); maximize crra(c,gamma); end;
    constraints; c>0; end;
    aggregates; C=c; end;
    solve(method=policy_iteration);
    """
    res = differentiate_mod(text, params={"gamma":gamma},wrt=["w","gamma"])
    assert res.jacobian.loc["V[0]","w"] == pytest.approx(1.2**(-gamma)/.3)
    if gamma == 1.:
        assert res.jacobian.loc["V[0]","gamma"] == pytest.approx(-.5*np.log(1.2)**2/.3)
    else:
        _check_perturbations(text,{"w":1.2,"gamma":gamma})


@pytest.mark.parametrize("arg", ["unknown", [], ["cost", "cost"]])
def test_bad_request(arg):
    with pytest.raises(dp.ModelSpecError):
        differentiate_mod(MACHINE,wrt=arg)


@pytest.mark.parametrize("index", [-1, True, 1.5, 3])
def test_price_selection(index):
    with pytest.raises(dp.ModelSpecError, match="equilibrium"):
        differentiate_mod(SEARCH, wrt="b", equilibrium=index)


def test_no_isolated_population():
    source = MACHINE.replace("(1-replace)*min(wear+1, 4)", "wear")
    with pytest.raises(dp.ModelSpecError, match="singular"):
        differentiate_mod(source,wrt="cost")


def test_no_derivatives_at_policy_kink_or_moving_boundaries():
    with pytest.raises(dp.ModelSpecError, match="kink"):
        differentiate_mod(MACHINE.replace("cost*replace","(4+abs(cost-4))*replace"),wrt="cost")
    with pytest.raises(dp.ModelSpecError, match="switching"):
        differentiate_mod(MACHINE.replace("transitions;", "constraints; cost<=4; end; transitions;"),wrt="cost")
    with pytest.raises(dp.ModelSpecError, match="moving grids"):
        differentiate_mod(MACHINE.replace("2, 3, 4]", "2, 3, cost]"),wrt="cost")
    with pytest.raises(dp.ModelSpecError, match="boundary"):
        differentiate_mod(SEARCH.replace("[0,.5]","[0,.3]"),wrt="b",equilibrium=2)
    text = """
    parameters beta p; beta=.9; p=0;
    state x=[0,1]; discrete d=[0,1];
    bellman; choose d; maximize x-d; end;
    transitions; x(+1) ~ bernoulli(p); end;
    solve(method=policy_iteration);
    """
    with pytest.raises(dp.ModelSpecError, match="support boundary"):
        differentiate_mod(text,wrt="p")


def test_categorical_path_must_conserve_mass():
    bad = INSURANCE.replace("1-p0-p2", "1-p0-p2+effect-.18")
    with pytest.raises(dp.ModelSpecError, match="sum to zero"):
        differentiate_mod(bad,wrt="effect")


def test_fixed_price_boolean_policy_tie():
    fixed = SEARCH.replace("price tax = [0,.5];","parameters tax; tax=.10;")
    fixed = fixed.split("clear =")[0] + "solve(method=policy_iteration);"
    cost = (.95*.5*(1-.1-.6))/(1.-.95*(1-.1-.2))
    with pytest.raises(dp.ModelSpecError, match="tie"):
        differentiate_mod(fixed,wrt="b",params={"cost":cost})


TRAINING = EXAMPLES.joinpath("training.mod").read_text()
STRICT = TRAINING.replace("effort_cost*search^2/2", "effort_cost*search^2/2 - .01*search")


def test_continuous_control_policy_response_and_bounds():
    with pytest.raises(dp.ModelSpecError, match="switching bound"):
        dp.differentiate_mod(TRAINING, wrt="benefit")
    d = dp.differentiate_mod(STRICT,wrt=["benefit","fee","effort_cost"])
    assert d.levels["u[2]"] == 0.
    assert d.jacobian.loc["u[0]","benefit"] < 0.
    # Closed-form first order condition for grade zero, after conditioning
    # on the chosen training decision. The probability slopes are -.50, .47, .03.
    V = d.jacobian.loc[["V[0]", "V[1]", "V[2]"]]
    expected = .94*np.array([-.50,.47,.03])@V.to_numpy()/1.2
    expected[2] -= d.levels["u[0]"]/1.2
    np.testing.assert_allclose(d.jacobian.loc["u[0]"], expected, atol=1.e-13)
    np.testing.assert_allclose(d.jacobian.loc["u[2]"], 0.)
    def report(name, value):
        ss = dp.solve_mod(STRICT,params={name:value})
        return np.r_[ss.raw.control.ravel(), ss.distribution.ravel(), ss.V.ravel()]
    rows = [f"{x}[{i}]" for x in ["u","mu","V"] for i in range(3)]
    for param, x in [("benefit",.5), ("fee",.19), ("effort_cost",1.2)]:
        # Golden-section roundoff limits how small this independent step can be.
        h = .0005
        fd = (report(param,x+h)-report(param,x-h))/(2*h)
        np.testing.assert_allclose(d.jacobian.loc[rows,param], fd, atol=6.e-5, rtol=2.e-6)


@pytest.mark.parametrize("old,new,reason", [
    ("search^2", "search^3", "quadratic"),
    (".50*search", ".50*search^2", "affine"),
    ("- effort_cost*search^2", "+ effort_cost*search^2", "curvature"),
    ("continuous search = [0,1]", "continuous search = [0,benefit]", "moving grids"),
])
def test_unsupported_controls(old,new,reason):
    with pytest.raises(dp.ModelSpecError, match=reason):
        dp.differentiate_mod(STRICT.replace(old,new), wrt="benefit")


def test_joint_continuous_policy_and_market_response():
    # A small value residual can still leave a materially suboptimal search effort.
    source = (
        STRICT.replace("state grade", "price tax=[0,.35]; state grade")
        .replace("maximize income", "maximize income-tax*(grade>0)")
        .replace("solve(method", "clear = tax*(1-unemployment)-benefit*unemployment; solve(method")
    )
    b = .501
    result = dp.differentiate_mod(source, wrt="benefit", params={"benefit": b})
    U = result.levels["unemployment"]
    dU = result.jacobian.loc["unemployment", "benefit"]
    # Each employed worker pays tax = b U / (1-U). Search falls, expanding U.
    assert result.jacobian.loc["u[0]", "benefit"] < 0. < dU
    assert result.jacobian.loc["tax", "benefit"] == pytest.approx(U/(1-U) + b*dU/(1-U)**2)
    assert result.jacobian.loc["tax", "benefit"] == pytest.approx(.25733388, abs=1.e-6)
