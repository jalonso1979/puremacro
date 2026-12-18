"""Economic interventions and independent checks for the named equation system."""

from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro import dp
from puremacro.dp.cli import main

ROOT = Path(str(files("puremacro.dp"))) / "_examples"
SOURCE = ROOT / "redistribution.mod"
TEXT = SOURCE.read_text()


@pytest.fixture(scope="module")
def reform():
    return pm.load(SOURCE).solve()


def test_timing_and_independent_flow_accounting(reform):
    x = reform
    assert isinstance(x, dp.EconomyTransition)
    m = dp.load_economy(SOURCE)
    np.testing.assert_allclose(x.path.tau, np.r_[0.05, 0.08, np.full(158, 0.12)])
    np.testing.assert_allclose(x.distributions.sum((1, 2)), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(x.distributions[0], x.initial.distribution)
    assets = x.distributions.sum(2) @ m.assets
    np.testing.assert_allclose(x.path.K, assets[:-1], rtol=0, atol=1e-8)
    np.testing.assert_allclose(x.path.next_assets, assets[1:], rtol=0, atol=1e-10)
    labor = x.distributions[:-1].sum(1) @ np.exp(m.efficiency)
    output = assets[:-1] ** 0.36 * labor**0.64
    np.testing.assert_allclose(output + 0.92 * assets[:-1] - assets[1:], x.path.C, rtol=0, atol=1e-8)
    np.testing.assert_allclose(x.path.rebate, 0.64 * x.path.tau * output, rtol=0, atol=1e-8)
    net_pay = (1.0 - x.path.tau) * x.path.w
    resources = (1 + x.path.r.to_numpy()[:, None, None]) * m.assets[None, :, None]
    earnings = (
        net_pay.to_numpy()[:, None, None] * np.exp(m.efficiency)
        + x.path.rebate.to_numpy()[:, None, None]
    )
    np.testing.assert_allclose(x.consumption + x.savings, resources + earnings, rtol=0, atol=1e-11)
    assert x.path.market_residual.max() < m.tol
    assert x.checks.abs().max().max() < m.tol
    assert x.terminal_total_variation < m.tail_tol and x.terminal_asset_gap < m.tail_tol
    assert x.path.euler_max.max() < 1e-4
    # Households anticipate the reform on date 0 although taxes are unchanged.
    assert x.path.C.iloc[0] > x.initial.levels.C
    assert x.initial.levels.K > x.terminal.levels.K


def test_discounted_utility_forward_matches_backward_and_cev(reform):
    # At gamma 2 normalized utility is 1 - 1/c. Integrate using forward
    # population weights, independent of the backward policy evaluation.
    x = reform
    beta = 0.94
    flow = ((1 - 1 / x.consumption) * x.distributions[:-1]).sum((1, 2))
    v = beta ** np.arange(len(flow)) @ flow + beta ** len(flow) * np.sum(
        x.distributions[-1] * x.terminal.value
    )
    base = np.sum((1 - 1 / x.initial.consumption) * x.initial.distribution) / (1 - beta)
    equivalent = 100 * ((1 - (1 - beta) * base) / (1 - (1 - beta) * v) - 1)
    assert x.welfare_percent == pytest.approx(equivalent, abs=1e-10)
    assert 0.48 < x.welfare_percent < 0.49 and 0.83 < x.winner_share < 0.86
    implied_value = (1 - (1 - (1 - beta) * x.initial.value) / (1 + x.cev_percent / 100)) / (1 - beta)
    assert np.sum(implied_value * x.distributions[0]) == pytest.approx(v, abs=1e-10)
    assert x.cev_percent.min() < 0 < x.cev_percent.max()


@pytest.mark.parametrize("tol", ["1e-8", "1e-6", "1e-5"])
def test_neutral_transfer_is_unresolved_across_market_tolerances(tol):
    # Labor income is independent of the tax when the worker's own tax is returned.
    neutral = TEXT.replace("+rebate;", "+rebate*exp(z)/L;").replace("tol=1e-8", f"tol={tol}")
    x = dp.solve_economy(neutral, params={"T": 10})
    assert abs(x.cev_percent).max() < 1e-5
    assert x.winner_share == x.loser_share == 0
    assert x.unresolved_share == pytest.approx(1)
    assert "unresolved 100.00%" in x.summary()


def test_welfare_shares_use_initial_mass_and_closed_reporting_band(reform):
    x = reform
    assert x.welfare_threshold_percent == 1e-4
    assert x.welfare_shares() == pytest.approx(
        {"winners": 0.847379, "losers": 0.152621, "unresolved": 0.0}, abs=1e-5
    )
    # Place mass on both boundaries and on both sides of the band.
    mu = np.array([[0.10, 0.05, 0.20], [0.15, 0.30, 0.20]])
    cev = np.array([[0.01, 0.0, -0.01], [-0.02, 0.005, 0.03]])
    result = replace(x, initial=replace(x.initial, distribution=mu), cev_percent=cev.copy())
    assert result.welfare_shares(threshold_percent=0.01) == pytest.approx(
        {"winners": 0.20, "losers": 0.15, "unresolved": 0.65}
    )
    assert result.welfare_shares(threshold_percent=0.0) == pytest.approx(
        {"winners": 0.60, "losers": 0.35, "unresolved": 0.05}
    )
    np.testing.assert_array_equal(result.cev_percent, cev)
    assert result.welfare_percent == x.welfare_percent


@pytest.mark.parametrize("bad", [True, -1.0, np.inf, np.nan, [0.1], "0.1"])
def test_invalid_welfare_threshold_rejected(reform, bad):
    with pytest.raises(ValueError, match="threshold_percent"):
        reform.welfare_shares(threshold_percent=bad)


@pytest.mark.parametrize(
    "rhs",
    [
        "tau*w*L==rebate",
        "tau*w*L=rebate",
        "abs(tau*w*L==rebate)",
        "tau*w*L<rebate",
        "(tau*w*L!=rebate)",
        "tau*w*L>=rebate",
    ],
)
def test_accounting_rejects_comparisons_at_the_original_line(rhs):
    broken = TEXT.replace("treasury=tau*w*L-rebate;", f"treasury={rhs};")
    line = broken[: broken.index("treasury=")].count("\n") + 1
    with pytest.raises(dp.ModelSpecError, match=f":{line}: .*treasury.*signed residual"):
        dp.load_economy(broken)


def test_false_accounting_equality_cannot_validate_a_half_rebate(reform):
    # Indicators remain legitimate as aggregate integrands.
    low = reform.distributions[:-1, :, 0].sum(axis=1)
    np.testing.assert_allclose(reform.path.low_share, low)
    half = TEXT.replace("rebate=revenue;", "rebate=.5*revenue;")
    comparisons = half.replace("K-C-next_assets;", "K==C+next_assets;").replace(
        "w*L-rebate;", "w*L==rebate;"
    )
    with pytest.raises(dp.ModelSpecError, match="goods.*signed residual"):
        dp.solve_economy(comparisons)
    with pytest.raises(RuntimeError, match="accounting check .* fails at date 0"):
        dp.solve_economy(half)


def test_independent_aiyagari_closure():
    m = pm.load(SOURCE, params={"initial_tax": 0})
    x = m.transition(periods=120, paths={"A": [0.95, 0.97, 0.99]})
    reference = pm.load(ROOT / "aiyagari.mod").solve()
    for col in ["r", "w", "K", "Y", "C"]:
        np.testing.assert_allclose(x.path[col], reference.path[col], rtol=0, atol=1e-7)
    np.testing.assert_allclose(x.savings, reference.savings, rtol=0, atol=3e-7)
    np.testing.assert_allclose(x.path.rebate, 0, atol=1e-9)


def test_steady_state_cli_no_news_and_reload(tmp_path, capsys):
    f = tmp_path / "fiscal.mod"
    f.write_text(TEXT.split("transition;")[0])
    m = pm.load(f)
    assert m.kind == "economy" and isinstance(m.spec, dp.Economy)
    for flag in ("--check", "--explain"):
        assert main([str(f), flag]) == 0
    assert "K = assets" in capsys.readouterr().out
    assert isinstance(m.solve(), dp.EconomySteadyState)
    x = m.transition(periods=5, paths={})
    np.testing.assert_allclose(x.cev_percent, 0, atol=1e-6)
    np.testing.assert_allclose(x.path.K, x.initial.levels.K, atol=1e-8)
    assert abs(x.welfare_percent) < 1e-7
    f.write_text(TEXT)
    with pytest.raises(ValueError, match="reload"):
        m.steady_state()
    with pytest.raises(ValueError, match="reload"):
        m.transition(periods=5, paths={})


def test_change_equations_and_market_order():
    # Rebate proportional to labor earnings removes the redistribution motive.
    new = TEXT.replace("+rebate;", "+rebate*exp(z)/L;").replace(
        "K=assets;\n    rebate=revenue;", "rebate=revenue;\n    K=assets;"
    )
    x = dp.solve_economy(new, params={"T": 10})
    assert x.path.rebate.iloc[-1] > 2 * x.path.rebate.iloc[0]
    np.testing.assert_allclose(x.path.K, x.initial.levels.K, atol=2e-8, rtol=0)
    assert abs(x.welfare_percent) < 1e-7


@pytest.mark.parametrize("utility", ["log(c)", "crra(c,1.000001)"])
def test_log_and_near_log_stable(utility):
    from puremacro.dp.economy import _cev

    m = dp.load_economy(TEXT.replace("crra(c,gamma)", utility))
    h = 1 - m.gamma

    def v(c):
        return (np.log(c) if h == 0 else np.expm1(h * np.log(c)) / h) / (1 - m.beta)

    np.testing.assert_allclose(_cev(m, v(1.12), v(1.0)), 12, atol=1e-10)


@pytest.mark.parametrize(
    "old,new,match",
    [
        ("tau=initial_tax;", "periods=initial_tax;", "reserved"),
        ("K=assets;", "K=missing;", "not available"),
        ("K=assets;", "K=assets; K=assets;", "duplicate"),
        ("K=assets;", "", "matching"),
        ("K=assets;", "k=assets;", "matching"),
        ("K=4.9;", "z=2;", "reserved"),
        ("K=assets;", "K=c;", "not available"),
        ("a(+1);\n    revenue", "c(+1);\n    revenue", "timing"),
        ("income=(1-tau)", "income=a+(1-tau)", "not available"),
        ("income=(1-tau)", "income=__import__('os')+(1-tau)", "cannot parse|not available"),
        ("K=assets;", "K=K(-1);", "parse|supported|available"),
        ("(1+r)*a", "(1+2*r)*a", "unsupported"),
        ("L=mean(exp(z));", "L=exp(z);", "not available"),
        ("tau=reform_tax", "beta=.9", "declared inputs"),
        ("tau=[initial_tax,initial_tax+3*(reform_tax-initial_tax)/7]", "tau=[]", "finite levels"),
        ("periods=T", "periods=2.5", "integer"),
        ("tol=1e-8", "mystery=2", "options"),
        ("solve(method=egm", "solve(method=vfi", "egm"),
        ("checks;", "typo;", "unexpected"),
    ],
)
def test_invalid_model_rejected_before_solving(old, new, match):
    assert old in TEXT
    with pytest.raises(dp.ModelSpecError, match=match):
        dp.load_economy(TEXT.replace(old, new))


def test_solve_refuses_bad_evidence():
    with pytest.raises(RuntimeError, match="treasury"):
        dp.solve_economy(TEXT.replace("treasury=tau", "treasury=.1+tau"))
    with pytest.raises(RuntimeError, match="terminal"):
        dp.solve_economy(SOURCE, params={"T": 10})
    with pytest.raises(RuntimeError, match="rank-deficient"):
        dp.solve_economy(TEXT.replace("rebate=revenue;", "rebate=rebate;"))
    with pytest.raises(ValueError, match="beta"):
        dp.solve_economy(TEXT.replace("K=4.9;", "K=1;"))
    with pytest.raises(RuntimeError, match="upper boundary"):
        dp.solve_economy(SOURCE, params={"amax": 12})


def test_input_validation_and_immutable_paths():
    m = pm.load(SOURCE)
    assert m.steady_state().levels.tau == 0.05
    with pytest.raises(ValueError):
        m.spec.paths["tau"][0] = 0
    for paths in (
        {"tau": [1, 2, 3]},
        {"gamma": 1},
        {"tau": float("inf")},
        {"tau": True},
        {"tau": "a"},
        [0.1],
    ):
        with pytest.raises(dp.ModelSpecError):
            m.transition(periods=2, paths=paths)
    with pytest.raises(ValueError, match="unknowns"):
        pm.load(ROOT / "huggett.mod").transition(periods=3, paths={})


@pytest.mark.parametrize("invalid", [np.array(True), np.complex64(0.12 + 0.1j), None, ".12", np.inf])
def test_no_implicit_coercion_of_inputs(invalid):
    with pytest.raises(dp.ModelSpecError, match="finite scalar"):
        dp.load_economy(SOURCE).transition(periods=3, paths={}, terminal={"tau": invalid})


def test_shipped_policy_lab_matches_household_solution(reform):
    import json
    import re

    from tools.build_redistribution_lab import DATA, DEST, TEMPLATE

    page = DEST.read_text(encoding="utf-8")
    match = re.search(DATA, page)
    assert match and TEMPLATE.read_text(encoding="utf-8").replace("@SOLUTIONS@", match[1]) == page
    rows = json.loads(match[1])
    assert [row["tax"] for row in rows] == list(range(21))
    for row in rows:
        assert row["error"] < 1e-8 and max(row["gap"], row["tv"]) < 0.001
        assert len(row["capital"]) == len(row["consumption"]) == 160
        assert abs(row["capital"][0]) < 1e-6
        assert row["threshold_percent"] == reform.welfare_threshold_percent
        assert row["winners"] + row["losers"] + row["unresolved"] == pytest.approx(100, abs=2e-6)
    assert abs(rows[5]["welfare"]) < 1e-6
    assert rows[5]["unresolved"] == 100 and rows[5]["winners"] == rows[5]["losers"] == 0
    for name, share in reform.welfare_shares().items():
        assert rows[12][name] == pytest.approx(100 * share, abs=1e-6)
    assert rows[12]["welfare"] == pytest.approx(reform.welfare_percent, abs=1e-6)
    np.testing.assert_allclose(
        rows[12]["capital"], 100 * (reform.path.K / reform.initial.levels.K - 1.0), atol=1.0e-6
    )
    np.testing.assert_allclose(
        rows[12]["consumption"], 100 * (reform.path.C / reform.initial.levels.C - 1.0), atol=1.0e-6
    )
