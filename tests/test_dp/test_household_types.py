"""Permanent types in a general equilibrium with a common treasury."""

from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro import dp

ROOT = Path(str(files("puremacro.dp"))) / "_examples"
SOURCE = ROOT / "redistribution_types.mod"
TEXT = SOURCE.read_text()


@pytest.fixture(scope="module")
def reform():
    model = pm.load(SOURCE)
    return model, model.solve()


def test_common_prices_markets_and_separate_distributions(reform):
    model, x = reform
    m = model.spec
    assert model.kind == "economy"
    assert model.diagnose(strict=True).passed
    assert list(m.types) == ["impatient", "patient"]
    assert m.types["impatient"] == (0.35, 0.92)
    assert "Type patient" in m.explain()
    assert "patient" in x.summary() and "patient" in x.initial.summary()
    with pytest.raises(TypeError):
        m.types["patient"] = (0.5, 0.95)
    with pytest.raises(ValueError, match="by type"):
        _ = m.beta
    mu = x.distributions
    assert mu.shape == (161, 2, 240, 3)
    assert x.cev_percent.shape == (2, 240, 3)
    shares = np.array([0.35, 0.65])
    np.testing.assert_allclose(mu.sum((2, 3)), np.tile(shares, (161, 1)), atol=1e-12, rtol=0)
    assets = mu.sum(3) @ m.assets
    np.testing.assert_allclose(assets[:-1].sum(1), x.path.K, atol=1e-8, rtol=0)
    np.testing.assert_allclose(assets[1:].sum(1), x.path.next_assets, atol=1e-10, rtol=0)
    np.testing.assert_allclose(assets[:-1], x.path[["impatient_assets", "patient_assets"]])
    np.testing.assert_allclose((mu[:-1] * x.consumption).sum((1, 2, 3)), x.path.C)
    np.testing.assert_allclose(x.path.rebate, 0.64 * x.path.Y * x.path.tau, atol=1e-8, rtol=0)
    for ss in (x.initial, x.terminal):
        assert ss.validate(required=["type_mass", "stationarity"], strict=True).passed
        types = ss.type_levels
        assert list(types.index) == list(m.types)
        assert types.assets.patient > types.assets.impatient
        assert types.constrained_share.impatient > types.constrained_share.patient
        assert types.assets @ shares == pytest.approx(ss.levels.K, abs=1e-8)
        assert types.consumption @ shares == pytest.approx(ss.levels.C)
        assert types.stationarity_error.max() == ss.stationarity_error
        assert types.euler_max.max() == ss.levels.euler_max
        assert types.euler_mean @ shares == pytest.approx(ss.levels.euler_mean)
    assert x.checks.abs().max().max() < m.tol
    assert x.markets.abs().max().max() < m.tol


def test_independent_forward_utility_and_incidence(reform):
    _, x = reform
    # With gamma=2, normalized expected utility is 1 - E(1/c).
    # Include the inherited date-T population, not its limiting distribution.
    old, new = [], []
    by_type = x.type_welfare
    for i, (name, row) in enumerate(by_type.iterrows()):
        mu = x.distributions[:, i] / row.share
        flow = (mu[:-1] * (1 - 1 / x.consumption[:, i])).sum((1, 2))
        final = np.sum(mu[-1] * x.terminal.value[i])
        baseline = np.sum(mu[0] * (1 - 1 / x.initial.consumption[i]))
        experiment = (1 - row.beta) * (
            row.beta ** np.arange(len(flow)) @ flow + row.beta ** len(flow) * final
        )
        expected = 100 * ((1 - baseline) / (1 - experiment) - 1)
        assert row.welfare_percent == pytest.approx(expected, abs=1e-9)
        old.append(row.share * baseline)
        new.append(row.share * experiment)
        shares = x.welfare_shares(household_type=name)
        for key, value in shares.items():
            assert row[key] == pytest.approx(value)
        assert sum(shares.values()) == pytest.approx(1)
        winners = x.welfare_shares(household_type=name, threshold_percent=0.1)["winners"]
        assert winners == pytest.approx(mu[0][x.cev_percent[i] > 0.1].sum())
    assert x.welfare_percent == pytest.approx(100 * ((1 - sum(old)) / (1 - sum(new)) - 1), abs=1e-9)
    assert x.winner_share == pytest.approx(by_type.share @ by_type.winners)
    assert by_type.winners.impatient < by_type.winners.patient
    assert by_type.welfare_percent.impatient > by_type.welfare_percent.patient
    with pytest.raises(ValueError, match="unknown household type"):
        x.welfare_shares(household_type="unknown")


def test_earmark_reform_changes_incidence_with_a_balanced_budget(reform):
    model, uniform = reform
    m = model.spec
    x = model.transition(periods=m.periods, paths=m.paths, terminal={**m.terminal, "target": 0.15})
    np.testing.assert_allclose(x.path.paid, x.path.rebate, atol=1e-9)
    np.testing.assert_allclose(x.path.tau, uniform.path.tau)
    assert x.welfare_percent > uniform.welfare_percent > 0
    assert x.winner_share < 0.36 < uniform.winner_share
    assert x.type_welfare.welfare_percent.patient < 0 < x.type_welfare.welfare_percent.impatient
    # Reconstruct per-household transfers at each (t, i, a, z).
    resources = (1 + x.path.r.to_numpy()[:, None]) * m.assets
    net_wage = ((1 - x.path.tau) * x.path.w).to_numpy()[:, None] * np.exp(m.efficiency)
    multipliers = np.array([0.85 + 0.15 / 0.35, 0.85])
    rebates = x.path.rebate.to_numpy()[:, None] * multipliers
    cash = resources[:, None, :, None] + net_wage[:, None, None, :] + rebates[:, :, None, None]
    np.testing.assert_allclose(x.savings + x.consumption, cash, atol=1e-11, rtol=0)


def test_duplicate_preferences_recover_single_type_equilibrium():
    one = pm.load(ROOT / "redistribution.mod", params={"nodes": 100}).solve()
    two = pm.load(SOURCE, params={"nodes": 100, "beta_low": 0.94}).solve()
    assert one.type_welfare.empty and one.initial.type_levels.empty
    assert one.distributions.ndim == 3 and one.cev_percent.ndim == 2
    for col in ["K", "w", "C", "rebate", "r", "constrained_share"]:
        np.testing.assert_allclose(one.path[col], two.path[col], atol=1e-8, rtol=0)
    for i, share in enumerate([0.35, 0.65]):
        np.testing.assert_allclose(two.distributions[:, i] / share, one.distributions, atol=1e-10)
        np.testing.assert_allclose(two.cev_percent[i], one.cev_percent, atol=1e-7)
    assert two.welfare_percent == pytest.approx(one.welfare_percent, abs=1e-7)


def test_validation_detects_cross_type_leakage_and_offsetting_terminal_errors(reform):
    model, x = reform
    report = x.validate(required=["type_mass", "type_welfare"], strict=True)
    assert report.metadata["household_types"]["patient"]["beta"] == 0.94
    assert report.metadata["welfare_weights"] == "population share times (1-beta)"
    changed = x.distributions.copy()
    changed[3, 1] += 0.1 * changed[3, 0]
    changed[3, 0] *= 0.9
    checks = {r.code: r for r in replace(x, distributions=changed).validate().checks}
    assert checks["mass"].status == "pass"
    assert checks["type_mass"].status == "fail"
    assert "date 3, type impatient" == checks["type_mass"].location
    # The tolerances should apply within types, even if the average passes.
    assert max(x.terminal_total_variation, x.terminal_asset_gap) < 0.00025
    assert x.type_welfare.terminal_asset_gap.patient > 0.00025
    assert not x.validate(tolerances={"tail": 0.00025}).passed
    with pytest.raises(RuntimeError, match="terminal mismatch for patient"):
        replace(model.spec, tail_tol=0.00025).solve()


def test_preflight_checks_most_patient_type_and_memory_limits():
    model = pm.load(SOURCE, params={"beta_high": 0.98})
    report = model.diagnose()
    assert not report.passed and "patient stationary" in str(report)
    with pytest.raises(ValueError, match="patient stationary"):
        model.steady_state()
    with pytest.raises(dp.ModelSpecError, match="too large"):
        dp.load_economy(SOURCE, params={"T": 400, "nodes": 1500})
    with pytest.raises(dp.ModelSpecError, match="too large"):
        dp.load_economy(SOURCE, params={"nodes": 9000})


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("impatient=[share,beta_low];", "impatient=[0,beta_low];", "positive share"),
        ("impatient=[share,beta_low];", "impatient=[.4,beta_low];", "sum to one"),
        ("impatient=[share,beta_low];", "impatient=[share,1];", "0 < beta"),
        ("impatient=[share,beta_low];", "impatient=[share,0];", "0 < beta"),
        ("impatient=[share,beta_low];", "impatient=[share,true];", "finite scalar"),
        ("impatient=[share,beta_low];", "impatient=['.35',.9];", "finite scalar"),
        ("impatient=[share,beta_low];", "impatient=beta_low;", "population share"),
        ("impatient=[share,beta_low];", "impatient=[share,.9,1];", "population share"),
        ("impatient=[share,beta_low];", "patient=[share,.9];", "duplicate"),
        ("impatient=[share,beta_low];", "K=[share,.9];", "reserved"),
        ("impatient=[share,beta_low];", "a=[share,.9];", "reserved"),
        ("types;", "types; end; types;", "duplicate"),
        ("r=alpha*Y", "r=impatient*alpha*Y", "not available"),
        ("K=assets;", "K=patient;", "not available"),
        ("tau=reform_tax;", "patient=.3;", "declared inputs"),
    ],
)
def test_reject_malformed_types_and_out_of_scope_indicators(old, new, match):
    assert old in TEXT
    with pytest.raises(dp.ModelSpecError, match=match):
        dp.load_economy(TEXT.replace(old, new))


def test_log_utility_for_one_explicit_type_and_empty_types_rejected():
    original = (ROOT / "redistribution.mod").read_text()
    body = original.replace("crra(c,gamma)", "log(c)")
    with pytest.raises(dp.ModelSpecError, match="types block"):
        dp.load_economy(body.replace("household;", "types; end; household;"))
    body = body.replace("household;", "types; worker=[1,beta]; end; household;")
    x = dp.solve_economy(body, params={"nodes": 120, "T": 200})
    assert x.cev_percent.shape == (1, 120, 3)
    expected = 100 * np.expm1(np.sum(x.initial.distribution * np.log1p(x.cev_percent / 100)))
    assert x.welfare_percent == pytest.approx(expected, abs=1e-10)
    assert x.type_welfare.welfare_percent.worker == pytest.approx(expected, abs=1e-10)
