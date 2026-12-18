"""External accounting, Euler and cohort checks for the declarative pension model."""

from importlib.resources import files
from math import fsum

import numpy as np
import pytest

from puremacro.dp.olg import load_olg, solve_olg
from puremacro.dp import ModelSpecError

PENSION = files("puremacro.dp").joinpath("_examples/pension_olg.mod")
SOURCE = PENSION.read_text()

TWO = """
olg;
    beta=.9;
    efficiency=[1,0];
    survival=[.75,0];
    leisure=.2;
    eligibility=1;
    pension=.2;
    prices=fixed;
    wage=1;
    gross_return=1.04;
end;
reform;
    pension=.12;
    start=0;
    protect=false;
end;
solve(periods=5, tol=1e-10);
"""


def test_two_ages_fair_annuities_and_unanticipated_cut():
    result = solve_olg(TWO)
    # PAYG taxes equal .75 times the benefit. Old consumption is 1.04*a1 + b.
    old_c = (.85 + .75*.2/1.04)/(1+.9*.75)
    old_a = (.85-old_c)/.75
    old_retired = 1.04*old_a + .2
    new_c = (.91 + .75*.12/1.04)/(1+.9*.75)
    new_a = (.91-new_c)/.75
    np.testing.assert_allclose(result.initial.assets, [0, old_a])
    np.testing.assert_allclose(result.initial.consumption, [old_c, old_retired])
    np.testing.assert_allclose(result.path.tax, .09)
    np.testing.assert_allclose(result.path.capital, .75/1.75*np.array([old_a]+4*[new_a]))
    assert result.cohorts.loc[-1, "cev_percent"] == pytest.approx(-100*.08/old_retired)
    assert result.cohorts.loc[0, "cev_percent"] == pytest.approx(100*(new_c/old_c-1))


def test_no_reform_rolls_steady_state_forward():
    model = load_olg(PENSION)
    result = solve_olg(SOURCE, params={"new_rate": model.pension})
    np.testing.assert_allclose(result.path.tax, result.initial.tax, atol=1e-9)
    np.testing.assert_allclose(result.path.capital, result.initial.capital, atol=1e-9)
    np.testing.assert_allclose(result.cohorts.cev_percent, 0., atol=1e-8)


@pytest.mark.parametrize("wage", [1., 3.])
@pytest.mark.parametrize("survival", [.005, .0005])
def test_rare_survivor_has_strict_incentive_to_work(wage, survival):
    # Postponing retirement raises income with no leisure cost. Even when
    # the decision has very little weight at birth, the survivor prefers work.
    from dataclasses import replace
    m = replace(load_olg(TWO), beta=.96, efficiency=[1]*8, survival=[survival]*7+[0],
                eligibility=6, leisure=0., wage=wage, gross_return=1., new_pension=.2)
    assert [ss.retirement_age for ss in m.steady_states()] == [7]
    result = m.solve()
    assert np.all(result.cohorts.retirement_age == 7)
    np.testing.assert_allclose(result.cohorts.cev_percent, 0., atol=1.e-10)


@pytest.mark.parametrize("multiplier, expected_age", [(.99, 14), (1.01, 13)])
def test_rare_retirement_threshold_with_interior_saving(multiplier, expected_age):
    # Interior saving makes consumption proportional to lifetime wealth.
    # At age 13, the extra wage is worth less than 1e-19 at birth. Use
    # log1p and the analytical wealth change to price the lost leisure.
    from dataclasses import replace
    beta, gross, s = .96, 1.05, .03
    weights = (beta*s)**np.arange(15)
    prices = (s/gross)**np.arange(15)
    wealth = prices[:13].sum()+.2*prices[13:].sum()
    cutoff = weights.sum()*np.log1p(.8*prices[13]/wealth)/weights[13]
    m = replace(load_olg(TWO), beta=beta, efficiency=[1]*15, survival=[s]*14+[0],
                eligibility=13, leisure=multiplier*cutoff, wage=2., gross_return=gross, new_pension=.2)
    result = m.solve()
    assert result.initial.tax < 1e-19
    assert min(result.initial.assets[1:]) > 0.
    assert np.all(result.cohorts.retirement_age == expected_age)
    np.testing.assert_allclose(result.cohorts.cev_percent, 0., atol=1.e-10)


@pytest.mark.parametrize("productivity", [1.e-4, 1.e4])
def test_productivity_rescales_prices_and_quantities_without_changing_behavior(productivity):
    from dataclasses import replace
    m = load_olg(PENSION)
    base = m.solve()
    alt = replace(m, productivity=productivity).solve()
    factor = productivity**(1./(1.-m.alpha))
    assert alt.residual <= m.tol and alt.tail_error <= m.tol
    for field in ("capital", "wage", "output", "consumption", "pensions"):
        np.testing.assert_allclose(alt.path[field]/factor, base.path[field], atol=1.e-9)
    for field in ("tax", "gross_return", "labor", "retired_share"):
        np.testing.assert_allclose(alt.path[field], base.path[field], atol=1.e-9)
    np.testing.assert_allclose(alt.cohorts.cev_percent, base.cohorts.cev_percent, atol=1.e-8)
    np.testing.assert_array_equal(alt.cohorts.retirement_age, base.cohorts.retirement_age)


def test_general_equilibrium():
    model = load_olg(PENSION)
    result = model.solve()
    p = result.path
    np.testing.assert_allclose(p.wage, (1-model.alpha)*model.productivity*(p.capital/p.labor)**model.alpha, atol=1e-8)
    np.testing.assert_allclose(p.gross_return, 1-model.delta+model.alpha*p.output/p.capital, atol=1e-8)
    np.testing.assert_allclose(p.tax*p.labor*p.wage, p.pensions, atol=1e-8)
    np.testing.assert_allclose(p.consumption+p.next_capital, p.output+(1-model.delta)*p.capital, atol=1e-8)
    np.testing.assert_allclose(p.next_capital[:-1], p.capital[1:], atol=1e-10)
    assert result.tail_error < 1e-7


def _fixed_at_old_prices(m):
    from dataclasses import replace
    old = m.steady_state()
    return replace(m, prices="fixed", wage=old.wage, gross_return=old.gross_return,
                   alpha=None, delta=None, productivity=None)


@pytest.mark.parametrize("protect", [True, False])
def test_remaining_lives_and_government_accounts(protect):
    m = load_olg(PENSION, params={"protect_old": protect})
    result = m.solve()
    p, cohorts = result.path, result.cohorts
    assert result.initial.retirement_age == 3
    assert result.terminal.retirement_age == 4
    assert result.initial.tax == pytest.approx(.3*sum(np.cumprod(m.survival)[2:5])/3.5)
    assert result.terminal.tax == pytest.approx(.2*(.98*.95)*(1+.9)/(3.5+.9*.98))
    assert cohorts.loc[-4, "cev_percent"] == pytest.approx(1.286646 if protect else -2.080919, abs=2e-5)
    assert cohorts.loc[0, "cev_percent"] == pytest.approx(6.76514 if protect else 7.431579, abs=2e-5)
    assert p.loc[1, "tax"] == pytest.approx(.099856 if protect else .080735, abs=1e-6)
    # BLAS can sum the same age contributions in different orders for a dot
    # product and a matrix-vector product. Check each against an independent
    # sum, allowing one ULP per age. Inherited assets below must match exactly.
    inherited = fsum(result.initial.assets * m.age_weights)
    np.testing.assert_array_max_ulp(
        [result.initial.capital, p.loc[0, "capital"]], [inherited, inherited], maxulp=m.horizon
    )
    assert np.max(abs(p.budget_residual)) <= m.tol
    assert np.max(abs(p.resource_residual)) <= m.tol
    assert result.residual <= m.tol and result.tail_error <= m.tol
    assert np.isclose(p.capital.iloc[-1], result.terminal.capital)
    # Test every inherited position and newborn path independently, including
    # decisions made after the final reported market-clearing date.
    ss = result.terminal
    full_wage = np.r_[p.wage, np.repeat(ss.wage, m.horizon-1)]
    full_R = np.r_[p.gross_return, np.repeat(ss.gross_return, m.horizon-1)]
    full_tax = np.r_[p.tax, np.repeat(ss.tax, m.horizon-1)]
    for birth, plan in result.decisions.groupby("birth"):
        j = plan.age.to_numpy()
        t = plan.date.to_numpy()
        c = plan.consumption.to_numpy()
        annuity = np.array(m.survival)[j]
        retired = plan.retired.to_numpy()
        np.testing.assert_array_equal(j, np.arange(max(0, -birth), m.horizon))
        np.testing.assert_array_equal(j+birth, t)
        np.testing.assert_array_equal(retired, j >= cohorts.loc[birth, "retirement_age"])
        assert plan.assets.iloc[0] == result.initial.assets[j[0]]
        assert plan.next_assets.iloc[-1] == 0.
        np.testing.assert_allclose(plan.assets.to_numpy()[1:], plan.next_assets.to_numpy()[:-1])
        # Only those who had already retired at date -1 have protection.
        gets_old = (t < 1) | (protect and birth < -3)
        amount = np.where(gets_old, .3, .2)*full_wage[t]
        np.testing.assert_allclose(plan.pension, amount*retired)
        earnings = (1-full_tax[t])*full_wage[t]*np.asarray(m.efficiency)[j]
        income = np.where(retired, amount, earnings)
        np.testing.assert_allclose(c+annuity*plan.next_assets, income+full_R[t]*plan.assets, atol=1e-12)
        assert np.min(plan.assets) >= 0.
        gap = c[1:]-m.beta*full_R[t[1:]]*c[:-1]
        assert np.all(gap >= -1e-13)
        np.testing.assert_allclose(gap*plan.assets.to_numpy()[1:], 0., atol=1e-13)
        reference = result.initial.consumption[j]
        change = np.log(c/reference)+m.leisure*(retired.astype(int)-(j>=3).astype(int))
        discount = np.r_[1., np.cumprod((m.beta*annuity)[:-1])]
        welfare = np.average(change, weights=discount)
        base = np.log(reference)+m.leisure*(j>=3)
        assert cohorts.loc[birth, "baseline_value"] == pytest.approx(discount @ base)
        assert cohorts.loc[birth, "value"] == pytest.approx(discount @ (base+change))
        np.testing.assert_allclose(plan.wage, full_wage[t])
        np.testing.assert_allclose(plan.gross_return, full_R[t])
        np.testing.assert_allclose(plan.tax, full_tax[t])
        assert cohorts.loc[birth, "cev_percent"] == pytest.approx(100*np.expm1(welfare), abs=1e-10)
    # Aggregate using the full age-by-date panel.
    panel = result.decisions[result.decisions.date < m.periods]
    grouped = panel.groupby("date")
    np.testing.assert_allclose(grouped.age_weight.sum(), 1., atol=1e-12)
    for field, expected in (("consumption", p.consumption), ("pension", p.pensions),
                            ("assets", p.capital), ("retired", p.retired_share)):
        totals = (panel[field]*panel.age_weight).groupby(panel.date).sum()
        np.testing.assert_allclose(totals, expected, atol=1e-12)


def test_fixed_prices_and_retirement_ambiguity():
    from dataclasses import replace
    fixed = _fixed_at_old_prices(load_olg(PENSION))
    result = fixed.solve()
    assert "output" not in result.path
    np.testing.assert_allclose(result.path.wage, fixed.wage)
    np.testing.assert_allclose(result.path.gross_return, fixed.gross_return)
    assert result.cohorts.loc[0, "cev_percent"] == pytest.approx(9.585117, abs=1e-5)
    ambiguous = replace(fixed, leisure=.47)
    assert [x.retirement_age for x in ambiguous.steady_states()] == [3, 4]
    with pytest.raises(RuntimeError, match="multiple"):
        ambiguous.steady_state()
    for age in (3, 4):
        assert ambiguous.steady_state(retirement_age=age).retirement_age == age
    with pytest.raises(RuntimeError, match="no admissible"):
        ambiguous.steady_state(retirement_age=5)
    with pytest.raises(RuntimeError, match="no admissible"):
        replace(fixed, pension=100.).steady_state()


def test_first_age_cannot_borrow_against_later_pay():
    source = TWO.replace("[1,0]", "[.1,3,0]").replace("[.75,0]", "[1,1,0]")
    source = source.replace("eligibility=1", "eligibility=2")
    steady = load_olg(source).steady_state()
    net = 1-.2/3.1
    assert steady.assets[1] == pytest.approx(0., abs=1e-14)
    assert steady.consumption[0] == pytest.approx(.1*net)
    assert steady.consumption[1] == pytest.approx((3*net+.2/1.04)/1.9)
    assert steady.consumption[1] > 1.04*.9*steady.consumption[0]
    assert steady.consumption[2] == pytest.approx(1.04*.9*steady.consumption[1])


def test_conditional_retirement_and_saving_match_independent_constrained_optimizer():
    from scipy.optimize import minimize
    m = load_olg(PENSION)
    result = m.solve()
    for birth in (0, 1, -2):
        life = result.decisions.query("birth == @birth")
        p = result.path.loc[life.date]
        ages = life.age.to_numpy()
        R = p.gross_return.to_numpy()
        s = np.asarray(m.survival)[ages]
        w = p.wage.to_numpy()
        benefit = np.where(life.date < m.start, m.pension, m.new_pension)*w
        earnings = (1-p.tax.to_numpy())*w*np.asarray(m.efficiency)[ages]
        weights = np.r_[1., np.cumprod(m.beta*s[:-1])]
        scores = {}
        for h in range(m.eligibility, m.horizon):
            retired = ages >= h
            income = np.where(retired, benefit, earnings)

            def consumption(x):
                return income + R*np.r_[life.assets.iloc[0], x] - s*np.r_[x, 0.]

            def objective(x):
                return -weights @ (np.log(np.maximum(consumption(x), 1.e-10))+m.leisure*retired)

            k = len(ages)-1
            res = minimize(objective, np.zeros(k), bounds=[(0., None)]*k, method="SLSQP",
                           constraints={"type": "ineq", "fun": lambda x: consumption(x)-1.e-9},
                           options={"ftol": 1.e-13, "maxiter": 200})
            assert res.success
            scores[h] = -res.fun
            if h == result.cohorts.loc[birth, "retirement_age"]:
                np.testing.assert_allclose(consumption(res.x), life.consumption, atol=4.e-7, rtol=0.)
        assert max(scores, key=scores.get) == result.cohorts.loc[birth, "retirement_age"]


def test_horizon_extension_and_residual_failures():
    from dataclasses import replace
    m = load_olg(PENSION)
    with pytest.raises(RuntimeError, match="tail"):
        replace(m, periods=5).solve()
    with pytest.raises(RuntimeError, match="did not converge"):
        replace(m, max_iter=1).solve()
    base = m.solve()
    longer = replace(m, periods=80).solve()
    np.testing.assert_allclose(base.path, longer.path.iloc[:m.periods], atol=1e-9)
    np.testing.assert_allclose(base.cohorts.cev_percent, longer.cohorts.loc[base.cohorts.index, "cev_percent"],
                               atol=1.e-8)


@pytest.mark.parametrize("old,new", [
    ("beta=.9", "beta=-1"), ("beta=.9", "beta=1e999"),
    ("survival=[.75,0]", "survival=[1,1]"), ("survival=[.75,0]", "survival=[0,0]"),
    ("survival=[.75,0]", "survival=[0]"), ("efficiency=[1,0]", "efficiency=[0,1]"),
    ("efficiency=[1,0]", "efficiency=[1,-1]"), ("prices=fixed", "prices=adaptive"),
    ("wage=1", "wage=0"), ("wage=1", "wage=1; alpha=.4"),
    ("wage=1", "wage=__import__('pathlib')"), ("wage=1", "wage=lambda: 3"),
    ("wage=1", "wage=1; wage=2"), ("eligibility=1", "eligibility=2"),
    ("protect=false", "protect=1"), ("start=0", "start=5"), ("start=0", "start=1.5"),
    ("olg;", "olg; start=0;"), ("olg;", "olg; olg;"), ("end;", "end; end;"),
    ("reform;", "surprise;"), ("periods=5", "periods=1e8"),
    ("periods=5", "sweep=5"), ("periods=5", "periods=5, periods=4"),
    ("tol=1e-10", "tol=0"), ("tol=1e-10", "damping=1.01"),
    ("tol=1e-10", "max_iter=.2"), ("pension=.12;", ""),
    ("pension=.12", "pension=-.12"), ("gross_return=1.04", "gross_return=0"),
])
def test_invalid_olg_declarations(old, new):
    with pytest.raises(ModelSpecError):
        load_olg(TWO.replace(old, new))


def test_dependent_calibration_and_unused_overrides(tmp_path):
    path = tmp_path / "policy.mod"
    path.write_text("parameters x y; x=.3; y=x/2; "+TWO.replace("pension=.12", "pension=y"))
    assert load_olg(path).new_pension == pytest.approx(.15)
    assert load_olg(str(path), params={"x": .4}).new_pension == pytest.approx(.2)
    with pytest.raises(ModelSpecError, match="override"):
        load_olg(path, params={"pension": .4})
    with pytest.raises(ModelSpecError, match="must be the last"):
        load_olg(TWO+"x=2;")
