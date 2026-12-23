"""What validate() and solve() say about a truncated grid and an untested policy.

A report that passes must rest on a test of the household's choice. Expected
values are computed here from the returned arrays: masses by iterating the
distribution, Euler residuals from the marginal conditions, closed forms where
they exist.
"""
from __future__ import annotations

import warnings
from importlib.resources import files

import numpy as np
import pytest

import puremacro as pm
from puremacro import dp
from puremacro._quality import Check, QualityReport

EXAMPLES = files("puremacro.dp").joinpath("_examples")
CAP = r"top of the asset grid for a"


def _saver(cap, n=150, r=0.02, curve=2.0):
    m = dp.Model("saver")
    m.parameters(beta=0.96, gamma=2.0, r=r)
    m.exogenous("z", dp.AR1(rho=0.9, sigma=0.15, n=5, method="rouwenhorst"))
    m.state("a", cap * np.linspace(0, 1, n) ** curve)
    m.local("c = (1 + r)*a + exp(z) - a(+1)")
    m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    return m


def _life(method, cap=8.0, taste=None, discrete=False, n=80, T=6):
    m = dp.Model("life")
    m.parameters(beta=0.95, gamma=2.0, r=0.03, chi=0.4)
    m.exogenous("z", dp.Markov([-0.2, 0.2], [[0.9, 0.1], [0.1, 0.9]]))
    m.state("a", cap * np.linspace(0, 1, n) ** 1.5)
    if discrete:
        m.discrete("h", [0.0, 1.0])
        m.local("c = (1 + r)*a + (0.4 + 0.6*h)*exp(z)*(age < 4) + 0.3 - a(+1)")
        m.reward("crra(c, gamma) - chi*h")
    else:
        m.local("c = (1 + r)*a + exp(z)*(age < 4) + 0.3 - a(+1)")
        m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    m.horizon(T, survival=np.full(T, 0.98))
    if taste:
        m.taste_shocks(taste)
    return m.solve(method)


def _worker(taste=None):
    m = dp.Model("worker")
    m.parameters(beta=0.94, gamma=2.0, r=0.02, chi=0.4)
    m.exogenous("z", dp.Markov([-0.3, 0.3], [[0.8, 0.2], [0.2, 0.8]]))
    m.state("a", 20 * np.linspace(0, 1, 120) ** 2)
    m.discrete("h", [0.0, 1.0])
    m.local("c = (1 + r)*a + (0.4 + 0.6*h)*exp(z) - a(+1)")
    m.reward("crra(c, gamma) - chi*h")
    m.subject_to("c > 0")
    if taste:
        m.taste_shocks(taste)
    return m.solve("egm")


def _continuous(top=20.0, r=0.03):
    m = dp.Model("continuous")
    m.parameters(rho=0.05, gamma=2.0, r=r)
    m.exogenous("e", dp.Jump([0.2, 1.0], [[-0.1, 0.1], [0.1, -0.1]]))
    m.state("a", np.linspace(0.0, top, 100))
    m.control("c")
    m.drift("a", "r*a + e - c")
    m.reward("crra(c, gamma)")
    return m


def _row(report, code):
    return next(c for c in report.checks if c.code == code)


# ------------------------------------------------------------ truncated grids
@pytest.mark.parametrize("method", ["vfi", "policy_iteration", "egm"])
def test_a_binding_cap_warns_at_solve_time_and_fails_validation(method):
    with pytest.warns(RuntimeWarning, match=CAP) as caught:
        sol = _saver(3.0).solve(method)
    assert [w.filename for w in caught if "asset grid" in str(w.message)] == [__file__]
    report = sol.validate()
    assert not report.passed
    row = _row(report, "upper_mass")
    assert row.status == "fail" and row.limit == 1e-3

    # The same mass from 20,000 forward steps of the reported policy.
    a, P, ap = sol.grids["a"], sol.P, sol.policy("a(+1)")
    k = np.clip(np.searchsorted(a, ap, side="right") - 1, 0, len(a) - 2)
    up = (ap - a[k]) / (a[k + 1] - a[k])
    mu = np.full(ap.shape, 1 / ap.size)
    for _ in range(3000):
        nxt = np.zeros_like(mu)
        for z in range(5):
            row_mass = (np.bincount(k[:, z], mu[:, z] * (1 - up[:, z]), len(a))
                        + np.bincount(k[:, z] + 1, mu[:, z] * up[:, z], len(a)))
            nxt += row_mass[:, None] * P[z]
        mu = nxt
    assert row.value == pytest.approx(mu[-1].sum(), rel=1e-6)
    assert row.value > 0.05
    # An economic bound is not a truncation: the user can say so.
    loose = sol.validate(tolerances={"boundary_mass": 1.0})
    assert _row(loose, "upper_mass").status == "pass"


@pytest.mark.parametrize("method", ["vfi", "policy_iteration", "egm"])
def test_a_long_grid_is_silent_and_passes(method):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = _saver(40.0).solve(method)
    assert sol.validate().passed


def test_cap_is_reported_in_life_cycles_and_continuous_time():
    for solve in (lambda: _life("vfi", cap=1.0), lambda: _life("egm", cap=1.0), lambda: _continuous(3.0).solve()):
        with pytest.warns(RuntimeWarning, match=CAP):
            sol = solve()
        assert _row(sol.validate(), "upper_mass").status == "fail"


def test_impatience_failure_is_named_by_solve_and_diagnose(tmp_path):
    source = """
        parameters beta gamma r;
        beta=.95; gamma=2; r={r};
        state a=20*linspace(0,1,81)^2;
        exogenous z=rouwenhorst(.8,.2,3);
        model;
            c=(1+r)*a+exp(z)-a(+1);
            reward=crra(c,gamma);
        end;
        constraints; c>0; end;
        solve(method={method});
    """
    for method in ("vfi", "policy_iteration", "egm"):
        (tmp_path / "bad.mod").write_text(source.format(r=0.08, method=method))
        (tmp_path / "good.mod").write_text(source.format(r=0.02, method=method))
        bad, good = pm.load(tmp_path / "bad.mod"), pm.load(tmp_path / "good.mod")
        report = bad.diagnose()
        assert not report.passed
        assert "beta*R = 1.026" in _row(report, "dp.stationarity").detail
        assert good.diagnose().passed
        with pytest.warns(RuntimeWarning, match=CAP) as caught:
            sol = bad.solve()
        # No grid is long enough here, so the advice cannot be a longer one.
        (message,) = [str(w.message) for w in caught if "asset grid" in str(w.message)]
        assert "beta*R = 1.026" in message and "no grid is long enough" in message
        assert "Raise the top" not in message
        # Every household ends on the last node: the mean is the grid's top.
        assert sol.mean("a") == pytest.approx(20.0, rel=0.02)
        assert not sol.validate().passed
    # Continuous time: r >= rho.
    with pytest.warns(RuntimeWarning, match=r"return 0\.06 is not below the discount rate 0\.05"):
        _continuous(r=0.06).solve()

    class Wrapped:
        spec, kind = _continuous(r=0.06), "dp"

    from puremacro.dp._preflight import diagnose_dp

    rows = []
    diagnose_dp(Wrapped, lambda code, status, detail: rows.append((code, status)))
    assert ("dp.stationarity", "fail") in rows


def _riskless(r):
    m = dp.Model("riskless saver")
    m.parameters(rho=0.05, gamma=2.0, r=r)
    m.state("a", np.linspace(0.0, 5.0, 80))
    m.control("c")
    m.drift("a", "r*a + 1 - c")
    m.reward("crra(c, gamma)")
    return m


def test_continuous_time_cause_without_income_risk_and_with_return_risk():
    # r > rho and no risk: consumption grows for ever at (r - rho)/gamma.
    with pytest.warns(RuntimeWarning, match="100% of households .*return 0.06 is not below the discount rate 0.05"):
        _riskless(0.06).solve()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _riskless(0.03).solve()
    # A return above rho half of the time, and 0.02 on average, is no such case.
    from puremacro.dp._hjb import HJBPlan
    from puremacro.dp._preflight import _stationarity

    m = dp.Model("risky return")
    m.parameters(rho=0.05, gamma=2.0)
    m.exogenous("r", dp.Jump([-0.03, 0.07], [[-0.5, 0.5], [0.5, -0.5]]))
    m.state("a", np.linspace(0.0, 20.0, 100))
    m.control("c")
    m.drift("a", "r*a + 1 - c")
    m.reward("crra(c, gamma)")
    assert _stationarity(HJBPlan(m), None, None) is None
    assert m.solve().distribution[-1].sum() < 1e-6


def test_a_short_grid_is_told_apart_from_impatience_failure():
    # beta*R = 0.979 < 1: a longer grid is the cure, whatever the engine.
    for method in ("vfi", "policy_iteration", "egm"):
        with pytest.warns(RuntimeWarning, match=CAP) as caught:
            _saver(3.0).solve(method)
        assert "Raise the top of the grid." in str(caught[0].message)
        assert "beta*R" not in str(caught[0].message)

    # A resource constraint with a curved technology has no beta*R condition.
    m = dp.Model("growth with a short grid")
    m.parameters(beta=0.95, alpha=0.36, delta=0.1)
    m.exogenous("z", dp.Markov([-0.1, 0.1], [[0.8, 0.2], [0.2, 0.8]]))
    m.state("k", np.linspace(0.5, 3.0, 40))
    m.local("c = exp(z)*k^alpha + (1 - delta)*k - k(+1)")
    m.reward("log(c)")
    m.subject_to("c > 0")
    with pytest.warns(RuntimeWarning, match="Raise the top of the grid"):
        m.solve()


def _krusell_smith(top, n, method="egm", K=(25.0, 45.0, 5), **ks):
    m = dp.Model("krusell-smith")
    m.parameters(beta=0.99, gamma=1.0, alpha=0.36, delta=0.025, L=0.9)
    m.exogenous("e", dp.Markov([0.5, 1.1], [[0.6, 0.4], [0.2, 0.8]]))
    m.aggregate_shock("Z", dp.Markov([0.99, 1.01], [[0.875, 0.125], [0.125, 0.875]]))
    m.state("a", top * np.linspace(0, 1, n) ** 1.5)
    m.aggregate_state("K", np.linspace(*K), mean="a")
    m.local("r = alpha*Z*(K/L)^(alpha - 1) - delta", "w = (1 - alpha)*Z*(K/L)^alpha")
    m.local("c = (1 + r)*a + w*e - a(+1)")
    m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    return m.solve(method, ks=dict(dict(T=400, burn_in=100), **ks))


def _simulated_top_share(sol, T=400, burn_in=100, seed=0):
    """Mean share at the last asset node, pushing the cross-section household by household."""
    from puremacro.vfi.krusell_smith import _simulate_markov_path

    a, K_grid, Pe = sol.grids["a"], sol.grids["K"], np.array([[0.6, 0.4], [0.2, 0.8]])
    Z = _simulate_markov_path(np.array([[0.875, 0.125], [0.125, 0.875]]), T, np.random.default_rng(seed))
    raw = sol.raw
    saving = (raw.aprime if hasattr(raw, "aprime") else a[raw.policy_aprime]).reshape(len(a), 2, 2, len(K_grid))
    mu, shares = sol._ks_mu0.copy(), []
    for t in range(T + 1):
        shares.append(mu[-1].sum())
        if t == T:
            break
        K = float(mu.sum(axis=1) @ a)
        j = int(np.clip(np.searchsorted(K_grid, K) - 1, 0, len(K_grid) - 2))
        w = np.clip((K - K_grid[j]) / (K_grid[j + 1] - K_grid[j]), 0, 1)
        new = np.zeros_like(mu)
        for e in range(2):
            ap = (1 - w) * saving[:, e, Z[t], j] + w * saving[:, e, Z[t], j + 1]
            i = np.clip(np.searchsorted(a, ap, side="right") - 1, 0, len(a) - 2)
            up = (ap - a[i]) / (a[i + 1] - a[i])
            row = np.bincount(i, mu[:, e] * (1 - up), len(a)) + np.bincount(i + 1, mu[:, e] * up, len(a))
            new += row[:, None] * Pe[e]
        mu = new
    return float(np.mean(shares[burn_in:]))


@pytest.mark.parametrize("method,options", [("egm", {}), ("vfi", {"max_outer": 2})])
def test_krusell_smith_reports_truncated_wealth(method, options):
    # Mean capital is 6% too low on this grid: 5.6% of households are at its top.
    with pytest.warns(RuntimeWarning, match=CAP) as caught:
        sol = _krusell_smith(38.0, 150, method, **options)
    (own,) = [w for w in caught if "asset grid" in str(w.message)]
    assert own.filename == __file__
    row = _row(sol.validate(), "upper_mass")
    assert row.status == "fail" and row.value > 0.01
    assert row.value == pytest.approx(_simulated_top_share(sol), rel=1e-9)
    assert sol.equilibrium.mass_at_a_max == row.value
    assert _row(sol.validate(tolerances={"boundary_mass": 1.0}), "upper_mass").status == "pass"


def test_krusell_smith_on_a_long_grid_is_silent_and_passes():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = _krusell_smith(150.0, 150)
    report = sol.validate()
    assert report.passed, str(report)
    assert _row(report, "upper_mass").value < 1e-6


def test_mass_at_the_top_is_unavailable_without_a_distribution():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = _saver(3.0).solve("egm", distribution=False)
    row = _row(sol.validate(), "upper_mass")
    assert row.status == "unavailable" and "distribution=True" in row.detail


@pytest.mark.parametrize("name", ["huggett.mod", "household.mod", "portfolio.mod"])
def test_an_economic_bound_is_declared_with_the_same_key_everywhere(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = pm.load(EXAMPLES.joinpath(name)).solve()
    assert _row(sol.validate(), "upper_mass").limit == 1e-3
    assert _row(sol.validate(tolerances={"boundary_mass": 0.5}), "upper_mass").limit == 0.5


def test_mass_on_the_last_label_of_a_discrete_state_is_not_a_cap():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jobs = pm.load(EXAMPLES.joinpath("job_flows.mod")).solve()
    row = _row(jobs.validate(), "upper_mass")
    assert row.status == "info" and row.value > 0.5
    assert jobs.validate().passed


# ------------------------------------------------- a pass rests on optimality
ENGINES = {
    "life-cycle vfi": (lambda: _life("vfi"), "optimality"),
    "life-cycle egm": (lambda: _life("egm"), "euler"),
    "life-cycle discrete egm": (lambda: _life("egm", discrete=True), "optimality"),
    "life-cycle taste shocks": (lambda: _life("egm", discrete=True, taste=0.1), "optimality"),
    "discrete egm": (_worker, "optimality"),
    "taste shocks": (lambda: _worker(0.1), "optimality"),
    "hjb": (lambda: _continuous().solve(), "optimality"),
}


@pytest.mark.parametrize("name", ENGINES)
def test_every_engine_tests_its_policy_and_detects_a_wrong_one(name):
    solve, code = ENGINES[name]
    sol = solve()
    report = sol.validate()
    assert report.passed, str(report)
    assert _row(report, code).status == "pass"

    # Move 5% of consumption into savings in a well-to-do state, or one node on a grid.
    raw = sol.raw
    where = (1, -20, 1) if sol._c.finite else (-20, 1)
    if hasattr(raw, "policy_aprime"):
        raw.policy_aprime[where] += 3
    elif name == "hjb":
        raw.c_policy[where] *= 0.95
        code = "policy"
    elif raw.choice_prob is not None:
        idx = (1, 1, -20, 1) if sol._c.finite else (1, -20, 1)
        step = 0.2 * raw.c_by_choice[idx]
        raw.c_by_choice[idx] -= step
        raw.aprime_by_choice[idx] += step
    else:
        step = 0.2 * raw.c[where]
        raw.c[where] -= step
        raw.aprime[where] += step
    broken = sol.validate()
    assert not broken.passed
    assert _row(broken, code).status == "fail"


@pytest.mark.parametrize("method,options,n,T", [("vfi", 1, 500, 60), ("vfi", 3, 500, 20), ("egm", 2, 400, 46)])
def test_life_cycles_of_ordinary_size_are_tested(method, options, n, T):
    # Seven shocks. Every case has more than 100 million candidate choices over
    # the life, and the second more than 5 million at each age.
    m = dp.Model("ordinary size")
    m.parameters(beta=0.96, gamma=2.0, r=0.03, chi=0.3)
    m.exogenous("z", dp.AR1(rho=0.9, sigma=0.2, n=7, method="rouwenhorst"))
    m.state("a", 60 * np.linspace(0, 1, n) ** 2)
    hours = "1"
    if options > 1:
        m.discrete("h", np.linspace(0, 1, options))
        hours = "(0.5 + 0.5*h)"
    m.local(f"c = (1 + r)*a + (exp(z)*(age < 15) + 0.4)*{hours} - a(+1)")
    m.reward("crra(c, gamma) - chi*h" if options > 1 else "crra(c, gamma)")
    m.subject_to("c > 0")
    m.horizon(T)
    sol = m.solve(method)
    report = sol.validate()
    assert report.passed, str(report)
    assert _row(report, "optimality").status == "pass"
    if method == "egm":
        return
    # One household saves one node more than it should, late in the grid and in life.
    sol.raw.policy_aprime[T - 3, n // 2, 5] += 1
    broken = _row(sol.validate(), "optimality")
    assert broken.status == "fail"
    assert broken.location == f"age={T - 3}, a={sol.grids['a'][n // 2]:.8g}, z={sol.grids['z'][5]:.8g}"
    sol.raw.policy_aprime[T - 3, n // 2, 5] = -1
    assert "Invalid state policy indices" in _row(sol.validate(), "optimality").detail


def test_the_tables_of_a_test_do_not_grow_with_shocks_or_options(monkeypatch):
    # The solver holds options x assets^2 x shocks entries at once. The test of
    # its policy goes one option and one shock at a time, so it always fits.
    from puremacro.vfi import returnfn

    sizes, build = [], returnfn.build_return_tensor

    def spy(*args, **kwargs):
        table = build(*args, **kwargs)
        sizes.append(table.size)
        return table

    sol = _life("vfi", discrete=True)
    monkeypatch.setattr(returnfn, "build_return_tensor", spy)
    assert _row(sol.validate(), "optimality").status == "pass"
    assert set(sizes) == {80 * 80} and len(sizes) == 6 * 2 * 2


def test_life_cycle_with_forbidden_final_states_is_tested():
    # A terminal value of -inf forbids dying in debt: the last age must save a >= 0.
    m = dp.Model("no debt at death")
    m.parameters(beta=0.95, gamma=2.0, r=0.03)
    m.exogenous("z", dp.Markov([0.8, 1.2], [[0.7, 0.3], [0.3, 0.7]]))
    a = np.linspace(-0.5, 4.0, 91)
    m.state("a", a)
    m.local("c = (1 + r)*a + z - a(+1)")
    m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    m.horizon(4, terminal=np.where(a < -1e-12, -np.inf, 0.0)[:, None] * np.ones(2))
    sol = m.solve("vfi")
    assert a[sol.raw.policy_aprime[-1]].min() >= -1e-12
    assert _row(sol.validate(), "optimality").status == "pass"
    sol.raw.policy_aprime[-1, 40, 0] = 0
    assert _row(sol.validate(), "optimality").status == "fail"


def test_life_cycle_euler_check_accepts_a_closed_form():
    # beta*(1+r) = 1 and constant income: consumption is income plus the annuity
    # value of wealth, linear in a, so EGM is exact and the Euler errors are zero.
    m = dp.Model("annuity")
    m.parameters(beta=1 / 1.05, gamma=3.0, r=0.05)
    m.state("a", np.linspace(0.0, 10.0, 41))
    m.local("c = (1 + r)*a + 1 - a(+1)")
    m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    m.horizon(4)
    sol = m.solve("egm")
    a = sol.grids["a"]
    for age in range(4):
        annuity = sum(1.05**-k for k in range(4 - age))
        np.testing.assert_allclose(sol.raw.c[age, :, 0], 1 + 1.05 * a / annuity, rtol=1e-12)
    row = _row(sol.validate(), "euler")
    assert row.status == "pass" and row.value < 1e-10


def test_krusell_smith_households_are_audited(ks_sol):
    report = ks_sol.validate()
    assert _row(report, "euler").status == "pass"
    assert _row(report, "equilibrium").status == "fail"        # one outer iteration only


def test_missing_optimality_is_not_a_pass():
    checks = (Check("mass", "pass", "ok"), Check("optimality", "not_checked", "no test"))
    report = QualityReport("Result", checks, {})
    assert not report.passed
    assert report.not_checked == ("optimality",)
    assert str(report).splitlines()[0] == "Result | NOT VERIFIED (optimality not checked)"
    with pytest.raises(ValueError, match="optimality not checked"):
        report.require()
    assert QualityReport("Result", checks[:1], {}).passed
    failed = QualityReport("Result", (*checks, Check("budget", "fail", "bad")), {})
    assert str(failed).splitlines()[0] == "Result | FAIL (checks run)"


def test_grid_search_says_that_the_grid_error_is_not_measured():
    coarse, fine = _saver(40.0, 60).solve(), _saver(40.0, 240).solve()
    row = _row(coarse.validate(), "grid_error")
    assert row.status == "unavailable" and "refined=" in row.detail
    assert fine.validate().passed


# -------------------------------------------------------- between the nodes
@pytest.mark.parametrize("n,status", [(60, "warning"), (300, "info")])
def test_euler_error_between_nodes_is_reported(n, status):
    sol = _saver(40.0, n).solve("egm")
    a, c, ap, P = sol.grids["a"], sol.raw.c, sol.raw.aprime, sol.P
    mid, cm, apm = (a[1:] + a[:-1]) / 2, (c[1:] + c[:-1]) / 2, (ap[1:] + ap[:-1]) / 2
    expected = np.zeros_like(cm)
    for z in range(5):
        for zp in range(5):
            expected[:, z] += P[z, zp] * np.interp(apm[:, z], a, c[:, zp]) ** -2.0
    gap = 0.96 * 1.02 * expected * cm**2 - 1
    gap = np.where(apm <= 1e-12, np.maximum(gap, 0), gap)
    worst = np.unravel_index(np.argmax(np.abs(gap)), gap.shape)
    row = _row(sol.validate(), "euler_between_nodes")
    assert row.value == pytest.approx(np.abs(gap).max(), rel=1e-10)
    assert f"'a': {mid[worst[0]]}" in row.location
    assert row.status == status
    # The largest error sits in the cell where the borrowing limit stops binding.
    assert ap[worst[0], worst[1]] <= 1e-12 < ap[worst[0] + 1, worst[1]]
    assert row.value > 10 * _row(sol.validate(), "euler").value
