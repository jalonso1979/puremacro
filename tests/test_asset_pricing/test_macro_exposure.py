"""Independent exposure estimates, release cutoffs and joint scenario tests."""
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro import asset_pricing as ap

UNITS = {"rate": "pp", "inflation": "pp"}
INTERCEPT = np.array([.004, .002, .005])
LOADINGS = np.array([[-.02, .01], [-.04, -.03], [.01, .02]])


def _panel():
    # Within every four-date block, each interaction residual is orthogonal
    # to both regressors and to the intercept. Cross-asset errors are related.
    idx = pd.date_range("2021", periods=24, freq="MS")
    u = np.tile([-1., -1., 1., 1.], 6)
    v = np.tile([-1., 1., -1., 1.], 6)
    shocks = pd.DataFrame({"rate": .25*u, "inflation": .5*v}, index=idx)
    interaction = u*v
    size = np.repeat(np.arange(1., 7.), 4)
    errors = pd.DataFrame({"fund": .006*interaction, "bond": -.001*size*interaction,
                           "equity": .002*(size - 2)*interaction}, index=idx)
    returns = errors + (INTERCEPT + shocks.to_numpy() @ LOADINGS.T)
    releases = pd.Series(idx + pd.Timedelta(days=4), index=idx)
    return returns, shocks, releases, errors


def _fit(r, shocks, released, **changes):
    args = dict(available_at=released, as_of="2025-12-31", units=UNITS, hac_lags=0)
    return ap.fit_macro_exposures(r, shocks, **(args | changes))


@pytest.mark.parametrize("lags", [0, 2])
def test_known_coefficients_and_independent_bartlett_sandwich(lags):
    r, shocks, released, errors = _panel()
    fit = _fit(r, shocks, released, hac_lags=lags)
    assert fit.loadings.index.equals(r.columns)
    assert fit.loadings.columns.equals(shocks.columns)
    assert_allclose(fit.intercept, INTERCEPT, atol=1e-14)
    assert_allclose(fit.loadings, LOADINGS, atol=1e-14)
    assert_allclose(fit.residuals, errors, atol=1e-14)
    assert_allclose(fit.r_squared, 1 - (errors**2).sum() / ((r - r.mean())**2).sum())

    # Form the complete time-by-time kernel independently of any HAC helper.
    x = np.column_stack([np.ones(len(r)), shocks])
    dates = np.arange(len(r))
    kernel = np.maximum(1 - abs(dates[:, None] - dates) / (lags + 1), 0)
    projection = np.linalg.solve(x.T @ x, x.T)
    for name in r:
        e = errors[name].to_numpy()
        cov = projection @ (kernel * np.outer(e, e)) @ projection.T
        assert_allclose(fit.standard_errors.loc[name], np.sqrt(np.diag(cov)[1:]), atol=1e-14)


def test_late_release_excluded_even_for_early_observation_and_cutoff_inclusive():
    r, shocks, released, _ = _panel()
    cutoff = released.iloc[18]
    released.iloc[2] = cutoff + pd.Timedelta(days=1)
    released.iloc[5] = cutoff
    kept = released <= cutoff
    fit = _fit(r, shocks, released, as_of=cutoff)
    assert fit.residuals.index.equals(r.index[kept])
    assert fit.available_at.index.equals(r.index[kept])
    assert_allclose(fit.scenarios().returns, r.loc[kept], atol=1e-14)
    r.loc[~kept] += .06
    shocks.loc[~kept] *= -3.
    other = _fit(r, shocks, released, as_of=cutoff)
    pd.testing.assert_frame_equal(fit.loadings, other.loadings)
    pd.testing.assert_frame_equal(fit.residuals, other.residuals)
    pd.testing.assert_frame_equal(fit.standard_errors, other.standard_errors)


def test_constant_shock_retains_the_entire_joint_residual_distribution():
    r, shocks, released, errors = _panel()
    fit = _fit(r, shocks, released)
    historical = fit.scenarios()
    assert historical.returns.index.equals(r.index)
    assert historical.returns.columns.equals(r.columns)
    assert_allclose(historical.returns, r, atol=1e-14)
    assert_allclose(historical.probabilities, 1 / len(r))
    assert dict(fit.units) == UNITS
    stress = pd.Series({"rate": .5, "inflation": -.25})
    scenario = fit.scenarios(stress, units=UNITS)
    levels = INTERCEPT + LOADINGS @ stress.to_numpy()
    assert_allclose(scenario.returns - levels, errors, atol=1e-14)
    assert_allclose(scenario.returns.cov(), errors.cov(), atol=1e-14)
    assert_allclose(fit.scenarios().returns, r, atol=1e-14)


def test_dated_stress_and_probabilities_reach_both_allocators():
    r, shocks, released, _ = _panel()
    fit = _fit(r, shocks, released)
    change = shocks.copy()
    change["rate"] = np.linspace(-.5, .75, len(r))
    p = pd.Series(np.arange(1., len(r) + 1), index=r.index)
    p /= p.sum()
    scenario = fit.scenarios(change, units=UNITS, probabilities=p)
    expected = r + (change - shocks).to_numpy() @ LOADINGS.T
    assert_allclose(scenario.returns, expected, atol=1e-14)
    assert_allclose(scenario.shocks, change)
    assert_allclose(scenario.probabilities, p)
    policy = dict(alpha=.29, max_weight=.55, wasserstein_radius=.0005)
    costs = dict(previous_weights=ap.equal_weight(r.columns), max_cash=.05, cost_bps=20)
    for via, direct in [
        (scenario.optimize(**policy),
         ap.optimize_expected_shortfall(expected, probabilities=p, **policy)),
        (scenario.rebalance(**costs, **policy),
         ap.rebalance_expected_shortfall(expected, probabilities=p, **costs, **policy)),
    ]:
        assert_allclose(via.weights, direct.weights, atol=1e-10)
        assert_allclose(via.expected_return, direct.expected_return, atol=1e-12)
        assert_allclose(via.robust_expected_shortfall, direct.robust_expected_shortfall,
                        atol=1e-12)


@pytest.mark.parametrize("problem", ["early", "missing", "dates", "rank", "empty", "lags", "units"])
def test_invalid_inputs_raise(problem):
    r, shocks, released, _ = _panel()
    kwargs = {}
    if problem == "early":
        released.iloc[0] = r.index[0] - pd.Timedelta(days=1)
    elif problem == "missing":
        released.iloc[2] = pd.NaT
    elif problem == "dates":
        shocks = shocks.iloc[1:]
    elif problem == "rank":
        shocks["inflation"] = 2 * shocks.rate
    elif problem == "empty":
        kwargs["as_of"] = "2020-01-01"
    elif problem == "lags":
        kwargs["hac_lags"] = len(r)
    elif problem == "units":
        kwargs["units"] = {"rate": "pp"}
    with pytest.raises(ValueError):
        _fit(r, shocks, released, **kwargs)


def test_stress_must_match_model_units_assets_dates_and_probability_mass():
    r, shocks, released, _ = _panel()
    fit = _fit(r, shocks, released)
    stress = shocks.iloc[0]
    for value, settings in [
        (stress, {}),
        (stress, {"units": {"rate": "bp", "inflation": "pp"}}),
        (stress.drop("rate"), {"units": UNITS}),
        (shocks.iloc[1:], {"units": UNITS}),
        (stress, {"units": UNITS, "probabilities": pd.Series(.5, index=r.index)}),
        (stress, {"units": UNITS, "probabilities": pd.Series([1.], index=r.index[:1])}),
    ]:
        with pytest.raises(ValueError):
            fit.scenarios(value, **settings)


def test_factor_translation_and_change_of_units_leave_stresses_invariant():
    r, shocks, released, _ = _panel()
    original = _fit(r, shocks, released, hac_lags=2)
    translated = shocks.assign(rate=100 * (shocks.rate + 2.))
    alternate = {"rate": "bp", "inflation": "pp"}
    converted = _fit(r, translated, released, units=alternate, hac_lags=2)
    assert_allclose(converted.loadings.rate * 100, original.loadings.rate)
    assert_allclose(converted.standard_errors.rate * 100, original.standard_errors.rate)
    assert_allclose(converted.intercept, original.intercept - 2 * original.loadings.rate)
    a = original.scenarios(pd.Series({"rate": .25, "inflation": .1}), units=UNITS)
    b = converted.scenarios(pd.Series({"inflation": .1, "rate": 225.}), units=alternate)
    assert_allclose(a.returns, b.returns, atol=1e-14)


def test_filter_precedes_value_checks_and_impossible_stress_is_rejected():
    r, shocks, released, _ = _panel()
    r.iloc[-1] = np.nan
    shocks.iloc[-1] = np.nan
    fit = _fit(r, shocks, released, as_of=released.iloc[-2])
    assert len(fit.residuals) == len(r) - 1
    with pytest.raises(ValueError):
        _fit(r, shocks, released)
    with pytest.raises(ValueError):
        fit.scenarios(pd.Series({"rate": 40., "inflation": 0.}), units=UNITS)


@pytest.mark.pyodide_smoke
def test_joint_stress_and_change_in_expected_returns_use_the_same_units():
    r, x, released, _ = _panel()
    fit = _fit(r, x, released)
    delta = pd.DataFrame({"inflation": [.1, -.2], "rate": [.25, 0.]}, index=[0, 1])
    changes = fit.return_changes(delta, units=UNITS)
    assert_allclose(changes, delta[x.columns].to_numpy() @ LOADINGS.T)
    high = fit.scenarios(x + delta.iloc[0], units=UNITS)
    assert_allclose(high.returns - r, np.tile(changes.iloc[0], (len(r), 1)))
    assert high.optimize(alpha=.1, max_weight=.55).optimality_gap < 1e-7
    with pytest.raises(ValueError, match="units"):
        fit.return_changes(delta, units={"inflation": "pp", "rate": "bp"})
    for bad in [delta.iloc[::-1], delta[["rate"]], delta.assign(rate=np.nan),
                delta.rename(columns={"rate": "unknown"}), delta.assign(rate=False)]:
        with pytest.raises(ValueError):
            fit.return_changes(bad, units=UNITS)


def test_portfolio_response_to_declared_debt_experiment():
    # Controlled linear exposures check model timing and scaling. No economic
    # claim about return predictability is inferred from this constructed panel.
    from importlib.resources import files
    import puremacro as pm

    model = pm.load(files("puremacro.dp").joinpath("_examples/dynamic_debt.mod"))
    seq = model.sequence_jacobian(periods=10, inputs=["stimulus"], outputs=["C", "r"])
    path = seq.response(pd.DataFrame({"stimulus": [.01]}, index=[1]))
    r, x, dates, _ = _panel()
    units = {"C": "goods per person", "r": "decimal per period"}
    x.columns = list(units)
    fit = ap.fit_macro_exposures(r, x, available_at=dates, as_of=dates.max(), units=units)
    mapped = fit.return_changes(path, units=units)
    assert mapped.index.equals(path.index) and mapped.columns.equals(r.columns)
    assert_allclose(mapped, path.to_numpy() @ LOADINGS.T, atol=1e-14)
    assert mapped.fund.iloc[0] < 0.
