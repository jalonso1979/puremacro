"""The planner must replace the policy rule, not an identity that contains the instrument.

References are the textbook closed forms for the New Keynesian model with an AR(1)
cost-push shock u (persistence rho), pi = beta*E pi(+1) + kappa*x + u,
x = E x(+1) - (i - E pi(+1)), and period loss pi^2 + lam*x^2:

* Discretion (Clarida, Gali and Gertler 1999, JEL 37(4), section 3): x = -kappa*q*u,
  pi = lam*q*u, q = 1/(kappa^2 + lam*(1 - beta*rho)).
* Commitment (Gali 2015, Monetary Policy, Inflation, and the Business Cycle, 2nd ed.,
  section 5.2.2): the price level p follows p = delta*p(-1) + delta/(1 - delta*beta*rho)*u
  with a = lam/(lam*(1 + beta) + kappa^2), delta = (1 - sqrt(1 - 4*beta*a^2))/(2*a*beta),
  pi = p - p(-1) and x = -(kappa/lam)*p.

The interest rate then follows from the IS curve.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.dsge.dynare import build_dynare, load_mod
from puremacro.dsge.policy import discretionary_policy, lq_commitment, optimal_policy
from puremacro.dsge.ramsey import ramsey_model

BETA, KAPPA, LAM, RHO, SD = 0.99, 0.15, 0.25, 0.5, 0.1
WEIGHTS = {"pi": 1.0, "x": LAM}
PHILLIPS = "[name='PC'] pi = bet*pi(+1) + kappa*x + u;"
IS = "[name='IS'] x = x(+1) - (i - pi(+1));"
SHOCK = "u = rho*u(-1) + e;"
TAYLOR = "i = 1.5*pi + 0.5*x;"


def _mod(*equations, extra_vars=""):
    return f"""
    var pi x u i {extra_vars}; varexo e; parameters bet kappa rho;
    bet = {BETA}; kappa = {KAPPA}; rho = {RHO};
    model(linear);
    {chr(10).join(equations)}
    end;
    shocks; var e; stderr {SD}; end;
    """


def _discretion_paths(horizon):
    q = 1.0 / (KAPPA**2 + LAM * (1 - BETA * RHO))
    u = RHO ** np.arange(horizon + 1)
    return {"pi": LAM * q * u, "x": -KAPPA * q * u, "i": q * (KAPPA * (1 - RHO) + LAM * RHO) * u}


def _discretion_loss():
    q = 1.0 / (KAPPA**2 + LAM * (1 - BETA * RHO))
    return (LAM**2 + LAM * KAPPA**2) * q**2 * SD**2 / (1 - RHO**2)


def _commitment_paths(horizon):
    a = LAM / (LAM * (1 + BETA) + KAPPA**2)
    delta = (1 - np.sqrt(1 - 4 * BETA * a**2)) / (2 * a * BETA)
    p = np.zeros(horizon + 3)  # p[0] is p_{-1} = 0
    for t in range(horizon + 2):
        p[t + 1] = delta * p[t] + delta / (1 - delta * BETA * RHO) * RHO**t
    pi, x = np.diff(p), -(KAPPA / LAM) * p[1:]
    return {"pi": pi[:-1], "x": x[:-1], "i": np.diff(x) + pi[1:]}


def _assert_paths(model, expected, atol):
    irf = model.irf("e", horizon=8)
    for name, path in expected.items():
        np.testing.assert_allclose(irf[name].to_numpy(), path[:9], atol=atol, err_msg=name)


MODELS = {
    "plain": _mod(PHILLIPS, IS, SHOCK, TAYLOR),
    # The instrument has the largest coefficient of this identity.
    "annualised": _mod(PHILLIPS, IS, SHOCK, "i_ann = 4*i;", TAYLOR, extra_vars="i_ann"),
    # The lending rate enters demand, so dropping either equation leaves a solvable system.
    "pass_through": _mod(PHILLIPS, "x = x(+1) - (rl - pi(+1));", SHOCK, "rl = i;", TAYLOR, extra_vars="rl"),
    "pass_through_tagged": _mod(
        PHILLIPS, "x = x(+1) - (rl - pi(+1));", SHOCK, "[name='pass-through'] rl - i = 0;",
        "[name='Taylor rule'] i - 1.5*pi - 0.5*x = 0;", extra_vars="rl"),
    "rule_written_backwards": _mod(PHILLIPS, IS, SHOCK, "i_ann = 4*i;", "1.5*pi + 0.5*x = i;", extra_vars="i_ann"),
    # The rule reacts to expected inflation, so it has a lead like the IS curve.
    "forward_rule": _mod(PHILLIPS, IS, SHOCK, "i_ann = 4*i;", "i = 1.5*pi(+1) + 0.5*x;", extra_vars="i_ann"),
}


@pytest.mark.parametrize("name", MODELS)
def test_commitment_and_discretion_ignore_identities_with_the_instrument(name):
    model = load_mod(MODELS[name])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        disc = discretionary_policy(model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
        comm = lq_commitment(model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
        ramsey = ramsey_model(model, f"pi^2 + {LAM}*x^2", BETA, "i")
    # Dennis iteration stops at a policy change below 1e-9.
    assert disc.loss == pytest.approx(_discretion_loss(), rel=1e-7)
    _assert_paths(disc.linear_model, _discretion_paths(8), atol=1e-7)
    _assert_paths(comm.linear_model, _commitment_paths(8), atol=1e-10)
    _assert_paths(ramsey.augmented_model, _commitment_paths(8), atol=1e-10)


@pytest.mark.parametrize("policy_eq", ["Taylor rule", "taylor rule", 4, np.int64(4), ["Taylor rule"], "i"])
def test_policy_eq_accepts_a_tag_a_row_or_the_instrument(policy_eq):
    model = load_mod(_mod(PHILLIPS, IS, SHOCK, "[name='annual'] i_ann = 4*i;",
                          "[name='Taylor rule'] i = 1.5*pi + 0.5*x;", extra_vars="i_ann"))
    comm = lq_commitment(model, ["pi", "x"], WEIGHTS, "i", beta=BETA, policy_eq=policy_eq)
    _assert_paths(comm.linear_model, _commitment_paths(8), atol=1e-10)
    ramsey = ramsey_model(model, f"pi^2 + {LAM}*x^2", BETA, "i", policy_eq=policy_eq)
    _assert_paths(ramsey.augmented_model, _commitment_paths(8), atol=1e-10)


@pytest.mark.parametrize("policy_eq, message", [
    ("Tailor rule", r"Unknown policy equation identifier: Tailor rule.*'PC', 'IS'"),
    (7, "out of range"),
    (-1, "out of range"),
    ([3, 3], "twice"),
])
def test_policy_eq_that_matches_nothing_raises(policy_eq, message):
    model = load_mod(MODELS["plain"])
    with pytest.raises(ValueError, match=message):
        lq_commitment(model, ["pi", "x"], WEIGHTS, "i", beta=BETA, policy_eq=policy_eq)


def _python_model(pass_through):
    """The same economy as residual functions, which carry neither tags nor left-hand sides."""
    names = ["pi", "x", "u", "i"] + (["rl"] if pass_through else [])

    def equations(lead, curr, lag, shocks, p):
        rate = curr.rl if pass_through else curr.i
        out = [
            curr.pi - BETA * lead.pi - KAPPA * curr.x - curr.u,
            curr.x - lead.x + rate - lead.pi,
            curr.u - RHO * lag.u - shocks.e,
        ]
        if pass_through:
            out.append(curr.rl - curr.i)
        out.append(curr.i - 1.5 * curr.pi - 0.5 * curr.x)
        return out

    return build_dynare(equations, variables=names, shocks=["e"], params={"unused": 0.0},
                        steady_state={n: 0.0 for n in names})


def test_rule_without_tags_is_found_from_timing_when_unique():
    comm = lq_commitment(_python_model(False), ["pi", "x"], WEIGHTS, "i", beta=BETA)
    _assert_paths(comm.linear_model, _commitment_paths(8), atol=1e-10)


def test_ramsey_policy_method_takes_the_arguments_that_its_errors_ask_for():
    planner = f"planner_objective pi^2 + {LAM}*x^2; ramsey_policy(planner_discount = {BETA}, instruments = (i));"
    text = _mod(PHILLIPS, IS_LENDING, SHOCK, "i = rl;", "i - 1.5*pi = 0.5*x;", extra_vars="rl") + planner
    model = load_mod(text)
    with pytest.raises(ValueError, match=r"(?s)row 3.*row 4.*policy_eq=.*\[name='Policy rule'\]"):
        model.ramsey_policy()
    _assert_paths(model.ramsey_policy(policy_eq=4).augmented_model, _commitment_paths(8), atol=1e-10)
    # The other remedy in the message: a tag in the file.
    tagged = load_mod(text.replace("i - 1.5*pi", "[name='Policy rule'] i - 1.5*pi"))
    _assert_paths(tagged.ramsey_policy().augmented_model, _commitment_paths(8), atol=1e-10)


def test_indistinguishable_equations_raise_and_list_the_candidates():
    model = _python_model(True)
    for solve in (
        lambda **kw: lq_commitment(model, ["pi", "x"], WEIGHTS, "i", beta=BETA, **kw),
        lambda **kw: discretionary_policy(model, ["pi", "x"], WEIGHTS, "i", beta=BETA, **kw),
        lambda **kw: optimal_policy(model, WEIGHTS, "commitment", instruments="i", beta=BETA, **kw),
        lambda **kw: ramsey_model(model, f"pi^2 + {LAM}*x^2", BETA, "i", **kw),
    ):
        with pytest.raises(ValueError, match=r"(?s)policy rule for instrument 'i'.*row 3.*row 4.*policy_eq="):
            solve()
        res = solve(policy_eq=4)
        solved = getattr(res, "augmented_model", None) or res.linear_model
        expected = _discretion_paths(8) if getattr(res, "regime", "") == "discretion" else _commitment_paths(8)
        _assert_paths(solved, expected, atol=1e-7)


# ---------------------------------------------------------------------------
# Evidence that contradicts itself
# ---------------------------------------------------------------------------
#
# The lending rate rl enters demand. Removing the pass-through instead of the rule
# leaves the paths of pi and x optimal and only the reported path of i wrong, so
# these tests check that path, and losses that weight i.

IS_LENDING = "x = x(+1) - (rl - pi(+1));"
NATURAL = "rn = 0.3*rn(-1) + 0*e;"


def _assert_optimal_or_ambiguous(model, candidates, right):
    """No policy_eq: the error lists the candidates. With it: the paths are optimal."""
    listed = r"(?s)policy rule for instrument 'i'.*" + ".*".join(rf"row {r}\b" for r in sorted(candidates))
    for solve in (
        lambda **kw: discretionary_policy(model, ["pi", "x"], WEIGHTS, "i", beta=BETA, **kw),
        lambda **kw: lq_commitment(model, ["pi", "x"], WEIGHTS, "i", beta=BETA, **kw),
        lambda **kw: ramsey_model(model, f"pi^2 + {LAM}*x^2", BETA, "i", **kw),
    ):
        with pytest.raises(ValueError, match=listed + ".*policy_eq="):
            solve()
        res = solve(policy_eq=right)
        solved = getattr(res, "augmented_model", None) or res.linear_model
        expected = _discretion_paths(8) if getattr(res, "regime", "") == "discretion" else _commitment_paths(8)
        _assert_paths(solved, expected, atol=1e-7)


@pytest.mark.parametrize("identity, rule, extra", [
    # A tag that mentions the policy rate does not make an equation the rule.
    ("[name='Pass-through of the policy rate'] rl - i = 0;", "[name='MP'] i = 1.5*pi + 0.5*x;", ""),
    ("[name='policy rate pass-through'] i = rl;", "[name='MP'] i = 1.5*pi + 0.5*x;", ""),
    ("[name='spread rule'] rl - i = 0.1*x;", "[name='Interest rate'] i = 1.5*pi + 0.5*x;", ""),
    ("[name='macroprudential policy'] rl - i = 0.1*x;", "i = 0.8*i(-1) + 0.2*(1.5*pi + 0.5*x);", ""),
    ("[name='Lending rate follows policy rate'] rl - i = 0;", "[name='MP'] i - 1.5*pi - 0.5*x = 0;", ""),
    # Nor does writing the identity for the instrument.
    ("i = rl;", "i - 1.5*pi = 0.5*x;", ""),
    ("i = rl;", "i - rn = 1.5*pi + 0.5*x;", "rn"),
    ("i = rl;", "i = 1.5*pi + 0.5*x;", ""),
    # A rule that reacts to current and expected inflation looks like an Euler equation.
    ("rl - i = 0;", "i - 1.2*pi - 0.5*pi(+1) - 0.5*x = 0;", ""),
    ("i = rl;", "i - 1.2*pi - 0.5*pi(+1) - 0.5*x = 0;", ""),
])
def test_contradictory_evidence_raises_instead_of_removing_the_identity(identity, rule, extra):
    model = load_mod(_mod(PHILLIPS, IS_LENDING, SHOCK, identity, rule, *([NATURAL] if extra else []),
                          extra_vars=f"rl {extra}"))
    if "0.1*x" in identity:
        # The spread changes the IS curve, so the closed forms do not apply; the error is what matters.
        with pytest.raises(ValueError, match=r"(?s)row 3\b.*row 4\b.*policy_eq="):
            lq_commitment(model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
    else:
        _assert_optimal_or_ambiguous(model, (3, 4), right=4)


def test_chain_of_identities_and_static_fisher_equation_raise():
    # i = rd and rl - rd = spread: the two rates share one other static equation.
    chain = load_mod(_mod(PHILLIPS, IS_LENDING, SHOCK, "i = rd;", "i - 1.5*pi = 0.5*x;", "rl - rd - sp = 0;",
                          "sp = 0.5*sp(-1) + 0*e;", extra_vars="rl rd sp"))
    _assert_optimal_or_ambiguous(chain, (3, 4), right=4)
    fisher = load_mod(_mod(PHILLIPS, "x = x(+1) - rr;", SHOCK, "i = rr + pie;", "i - 1.5*pi = 0.5*x;",
                           "pie = pi(+1);", extra_vars="rr pie"))
    _assert_optimal_or_ambiguous(fisher, (3, 4), right=4)


@pytest.mark.parametrize("identity, rule", [
    ("rl - i = 0;", "i = 1.5*pi + 0.5*x;"),
    ("rl - i = 0;", "i = 1.2*pi + 0.5*pi(+1) + 0.5*x;"),
    ("[name='pass-through'] rl - i = 0;", "[name='Monetary policy'] i - 1.5*pi - 0.5*x = 0;"),
    ("[name='policy rate definition'] i = rl;", "[name='Taylor rule'] i = 1.5*pi + 0.5*x;"),
    ("[name='rl'] i = rl;", "[name='i'] i = 1.5*pi + 0.5*x;"),
    ("rl = i;", "i - 1.2*pi - 0.5*pi(+1) = 0.5*x;"),
])
def test_consistent_evidence_still_finds_the_rule(identity, rule):
    model = load_mod(_mod(PHILLIPS, IS_LENDING, SHOCK, identity, rule, extra_vars="rl"))
    weights = {**WEIGHTS, "i": 0.1}
    plain = load_mod(MODELS["plain"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        comm = lq_commitment(model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
        disc = discretionary_policy(model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
        with_i = [solve(m, list(weights), weights, "i", beta=BETA).loss
                  for solve in (lq_commitment, discretionary_policy) for m in (model, plain)]
    _assert_paths(comm.linear_model, _commitment_paths(8), atol=1e-10)
    _assert_paths(disc.linear_model, _discretion_paths(8), atol=1e-7)
    # The same economy without the lending rate has the same loss.
    assert with_i[0] == pytest.approx(with_i[1], rel=1e-8)
    assert with_i[2] == pytest.approx(with_i[3], rel=1e-6)


def _python_forward_rule(pass_through):
    names = ["pi", "x", "u", "i"] + (["rl"] if pass_through else [])

    def equations(lead, curr, lag, shocks, p):
        rate = curr.rl if pass_through else curr.i
        return [
            curr.pi - BETA * lead.pi - KAPPA * curr.x - curr.u,
            curr.x - lead.x + rate - lead.pi,
            curr.u - RHO * lag.u - shocks.e,
            *([curr.rl - curr.i] if pass_through else []),
            curr.i - 1.2 * curr.pi - 0.5 * lead.pi - 0.5 * curr.x,
        ]

    return build_dynare(equations, variables=names, shocks=["e"], params={"unused": 0.0},
                        steady_state={n: 0.0 for n in names})


@pytest.mark.parametrize("rates, right, right_instrument", [
    # The rule sets the real rate rr or the rate rl; i only reports it.
    (("x = x(+1) - rr;", "rr = i - pi(+1);", "rr = 0.5*pi + 0.5*x;"), 4, "rr"),
    (("x = x(+1) - (rl - pi(+1));", "i = rl;", "rl = 1.5*pi + 0.5*x;"), 4, "rl"),
])
def test_instrument_that_the_economy_does_not_use_raises(rates, right, right_instrument):
    # Removing the only equation with i leaves the true rule in place, so the "planner" chooses nothing.
    demand, report, rule = rates
    text = _mod(PHILLIPS, demand, SHOCK, report, rule, extra_vars=right_instrument)
    model = load_mod(text)
    for solve in (discretionary_policy, lq_commitment):
        with pytest.raises(ValueError, match=r"(?s)instrument 'i' is in no equation.*row 3.*instruments="):
            solve(model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
        assert solve(model, ["pi", "x"], WEIGHTS, "i", beta=BETA, policy_eq=right).loss == pytest.approx(
            solve(load_mod(MODELS["plain"]), ["pi", "x"], WEIGHTS, "i", beta=BETA).loss, rel=1e-8)
    expected = {k: v for k, v in _commitment_paths(8).items() if k != "i"}
    for kwargs in ({}, {"instruments": right_instrument}):  # the detected instrument is the right one
        _assert_paths(ramsey_model(model, f"pi^2 + {LAM}*x^2", BETA, **kwargs).augmented_model, expected, atol=1e-10)


def test_python_model_with_a_forward_looking_rule_raises():
    # The only equation without expectations is the pass-through; it must not win for that reason.
    _assert_optimal_or_ambiguous(_python_forward_rule(True), (3, 4), right=4)
    # Without the pass-through nothing separates the rule from the IS curve.
    _assert_optimal_or_ambiguous(_python_forward_rule(False), (1, 3), right=3)


def test_python_model_with_capital_and_two_euler_equations_finds_the_rule():
    # Bond and capital Euler equations both price consumption; the rule reacts to output,
    # which only static equations determine.
    names = ["c", "k", "y", "n", "w", "mc", "rk", "pi", "i", "a"]

    def equations(lead, curr, lag, shocks, p):
        return [
            -curr.c + lead.c - (curr.i - lead.pi),
            -curr.c + lead.c - 0.035 * lead.rk,
            curr.pi - BETA * lead.pi - 0.1 * curr.mc,
            curr.w - curr.c - curr.n,
            curr.w - curr.mc - curr.y + curr.n,
            curr.rk - curr.mc - curr.y + lag.k,
            curr.y - curr.a - 0.33 * lag.k - 0.67 * curr.n,
            curr.y - 0.75 * curr.c - 10.0 * (curr.k - 0.975 * lag.k),
            curr.a - 0.9 * lag.a - shocks.e,
            curr.i - 1.5 * curr.pi - 0.125 * curr.y,
        ]

    model = build_dynare(equations, variables=names, shocks=["e"], params={"unused": 0.0},
                         steady_state={n: 0.0 for n in names})
    weights = {"pi": 1.0, "mc": 0.1}
    found = lq_commitment(model, list(weights), weights, "i", beta=BETA)
    told = lq_commitment(model, list(weights), weights, "i", beta=BETA, policy_eq=9)
    np.testing.assert_array_equal(found.linear_model.irf("e", horizon=4).to_numpy(),
                                  told.linear_model.irf("e", horizon=4).to_numpy())


def test_fisher_equation_written_for_the_instrument_is_not_the_rule():
    # Both equations have i on the left; only the second one is static.
    model = load_mod(_mod(PHILLIPS, "x = x(+1) - rr;", SHOCK, "i = rr + pi(+1);", TAYLOR, extra_vars="rr"))
    comm = lq_commitment(model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
    _assert_paths(comm.linear_model, _commitment_paths(8), atol=1e-10)


def test_instrument_that_is_in_no_equation_raises():
    text = _mod(PHILLIPS, "x = x(+1) - (rl - pi(+1));", SHOCK, "rl = 1.5*pi;", "i = 0.9*i(-1) + e;", extra_vars="rl")
    model = load_mod(text)
    with pytest.raises(ValueError, match="not found in model variables"):
        lq_commitment(model, ["pi", "x"], WEIGHTS, "rate", beta=BETA)


def test_discretion_needs_one_rule_per_instrument():
    model = load_mod(MODELS["plain"])
    with pytest.raises(ValueError, match="one equation per instrument"):
        discretionary_policy(model, ["pi", "x"], WEIGHTS, "i", beta=BETA, policy_eq=[2, 3])
