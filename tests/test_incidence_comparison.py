"""Survey accounting, matched HANK shocks and independent HAC checks."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro.lp.distributional import estimate_distributional_lp
from puremacro.models.hank_distributional_bridge import solve_hank_group_irf
from puremacro.models.incidence import compare_hank_incidence, household_consumption_shares


def _survey():
    rng = np.random.default_rng(93)
    t = pd.period_range("1990Q1", periods=90, freq="Q")
    innovations = pd.DataFrame({"rate": rng.normal(1, 10, len(t)), "x": rng.normal(size=len(t))}, index=t)
    a = rng.integers(0, 12, len(t) * 40)
    survey = pd.DataFrame({
        "period": t.repeat(40), "household": np.tile(np.arange(40), len(t)),
        "assets": a, "consumption": 2 + a / 15 + rng.uniform(0, 1, len(a)),
        "weight": rng.uniform(0.5, 3, len(a)),
    })
    return survey, innovations


def _compare(survey, innovations, **overrides):
    kwargs = dict(
        source="Simulated survey", shock="rate", shock_unit="rate_bp",
        impulse_path=-10.0 * 0.6 ** np.arange(30), horizons=[0, 3, 7],
        model_frequency="Q", model_options={"n_a": 80}, n_lags=1,
        controls=["x"], edges=(0, 0.25, 0.75, 1),
    )
    return compare_hank_incidence(survey, innovations, **(kwargs | overrides))


@pytest.fixture(scope="module")
def result():
    return _compare(*_survey())


def test_exact_fractional_tie_split_and_weight_scaling():
    data = pd.DataFrame({
        "period": [pd.Period("1990Q1")] * 4, "household": [0, 1, 2, 3],
        "assets": [0, 0, 1, 4], "consumption": [2, 10, 3, 7], "weight": [1, 3, 2, 2],
    })
    for frame in [data, data.iloc[::-1].assign(weight=lambda d: d.weight * 10000)]:
        sample = household_consumption_shares(frame, edges=(0, 0.25, 0.75, 1))
        assert_allclose(sample.shares.iloc[0], np.array([16, 22, 14]) / 52)
        assert_allclose(sample.mass.iloc[0], [0.25, 0.50, 0.25])
        assert_allclose(sample.effective_n.iloc[0], [1.6, 16 / 6.5, 1])
        assert sample.counts.iloc[0] == 4


def test_matched_shock_and_cross_section(result):
    # A negative innovation is solved directly, with zero spending shocks.
    model = solve_hank_group_irf(
        shock_seq=np.zeros(30), monetary_shock_seq=-0.001 * 0.6 ** np.arange(30),
        horizon=30, groups=(0, 0.25, 0.75, 1), tracking="cross_section", n_a=80,
    )
    assert_allclose(result.model.consumption_share_irf, model.consumption_share_irf, atol=1e-13)
    assert_allclose(result.sample.shares.sum(axis=1), 1)
    assert_allclose(result.joint.observations, [89, 86, 82])
    assert_allclose(result.joint.df, 2)
    assert result.lp.bins == ("G1", "G2", "G3") == result.model.groups
    frame = result.to_frame().groupby("horizon")
    assert_allclose(frame["lp"].sum(), 0, atol=1e-14)
    assert_allclose(frame["model"].sum(), 0, atol=1e-12)
    assert "Simulated survey" in result.summary()
    assert "diseño muestral" in result.summary("es")
    with pytest.raises(ValueError, match="distinct"):
        result.contrast("G1", "G1")


def test_full_hac_and_signed_normalization_against_dense_kernel(result):
    # Rebuild a regression for share differences using a pseudoinverse and
    # an explicit n x n Bartlett matrix, without PureMacro LP helpers.
    _, innovations = _survey()
    u = innovations.rate.to_numpy()
    z = innovations.x.to_numpy()
    s = result.sample.shares.to_numpy()
    for i, h in enumerate((0, 3, 7)):
        t = np.arange(1, len(s) - h)
        x = np.column_stack([np.ones(len(t)), u[t], u[t-1], z[t], z[t-1]])
        y = s[t+h] - s[t-1]
        pinv = np.linalg.pinv(x)
        beta = pinv @ y
        scores = (y - x @ beta) * pinv[1, :, None]
        kernel = np.maximum(0, 1 - abs(t[:, None] - t[None, :]) / (h + 2))
        cov = 100 * scores.T @ kernel @ scores
        assert_allclose(result.lp.irf_matrix[i], -10 * beta[1], atol=1e-13)
        assert_allclose(result.lp.covariance_by_horizon[i], cov, atol=1e-14)
        assert_allclose(result.lp.se_matrix[i] ** 2, np.diag(cov), atol=1e-14)
        contrast = result.contrast().loc[h]
        assert_allclose(contrast["lp"], -10 * (beta[1, 0] - beta[1, -1]))
        assert_allclose(contrast["se"]**2, cov[0, 0] + cov[-1, -1] - 2 * cov[0, -1])
        # Drop a different group and verify invariance to this choice.
        delta = (result.model.consumption_share_irf[h] + 10 * beta[1])[1:]
        assert_allclose(result.joint.loc[h, "wald"], delta @ np.linalg.solve(cov[1:, 1:], delta))
        assert 0 <= result.joint.loc[h, "p_value"] <= 1


def test_invariance_to_rate_units(result):
    data, x = _survey()
    x["rate"] /= 10000
    decimal = _compare(data, x, shock_unit="rate_decimal", impulse_path=result.impulse_path / 10000)
    assert_allclose(decimal.contrast(), result.contrast(), atol=1e-14)


def test_spending_and_degenerate_share_variance():
    data, x = _survey()
    data["consumption"] = 2.0
    data["weight"] = 1.0
    x["rate"] *= 0.001
    path = 0.01 * 0.5 ** np.arange(30)
    result = _compare(data, x, shock_unit="spending_level", impulse_path=path, n_lags=0)
    assert_allclose(result.model.source_result.dG, path, atol=1e-13)
    assert (result.joint.status == "singular_covariance").all()
    assert result.joint["p_value"].isna().all()
    assert result.contrast()[["se", "lower", "upper"]].isna().all().all()


@pytest.mark.parametrize("options, message", [
    ({"model_frequency": "M"}, "model_frequency"),
    ({"impulse_path": [0, 1]}, "nonzero"),
    ({"shock_unit": "rate_annualized"}, "shock_unit"),
    ({"shock_unit": "spending_level"}, "Spending"),
    ({"source": "  "}, "source"),
    ({"model_options": {"tracking": "cohort"}}, "model_options"),
    ({"horizons": [1, 1]}, "horizons"),
    ({"horizons": [1.5]}, "horizons"),
    ({"horizons": [0, 30]}, "horizons"),
    ({"n_lags": 40}, "Insufficient"),
    ({"controls": ["rate"]}, "unique"),
    ({"edges": [0, 0.2, 0.2, 1]}, "edges"),
])
def test_configuration_errors(options, message):
    with pytest.raises(ValueError, match=message):
        _compare(*_survey(), **options)


def test_reject_missing_dates_bad_inputs_and_singular_design():
    data, x = _survey()
    with pytest.raises(ValueError, match="irregular gap"):
        _compare(data[data.period != x.index[10]], x.drop(x.index[10]))
    with pytest.raises(ValueError, match="exactly match"):
        _compare(data, x.iloc[::-1])
    with pytest.raises(ValueError, match="unique"):
        _compare(pd.concat([data, data.iloc[:1]]), x)
    with pytest.raises(ValueError, match="weights"):
        _compare(data.assign(weight=0), x)
    with pytest.raises(ValueError, match="total consumption"):
        _compare(data.assign(consumption=0), x)
    with pytest.raises(ValueError, match="Non-finite"):
        _compare(data.assign(assets=np.nan), x)
    with pytest.raises(ValueError, match="Non-finite"):
        _compare(data, x.assign(rate=np.inf))
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        _compare(data, x.assign(rate=1))


def test_joint_covariance_opt_in_and_guardrails():
    data, x = _survey()
    shares = household_consumption_shares(data).shares
    frame = shares.join(x)
    columns = list(shares)
    default = estimate_distributional_lp(frame, "rate", columns, horizons=[0])
    assert default.covariance_by_horizon is None
    raw = estimate_distributional_lp(
        frame, "rate", columns, horizons=[0], retain_covariance=True, enforce_adding_up=False,
    )
    assert_allclose(raw.se_matrix[0]**2, np.diag(raw.covariance_by_horizon[0]))
    assert_allclose(default.irf_matrix, raw.irf_matrix, atol=1e-14)
    with pytest.raises(ValueError, match="time-series"):
        estimate_distributional_lp(frame, "rate", columns, retain_covariance=True, cov_type="driscoll_kraay")
    with pytest.raises(ValueError, match="No observations"):
        estimate_distributional_lp(frame, "rate", columns, horizons=[90], retain_covariance=True)
    with pytest.raises(ValueError, match="degrees of freedom"):
        estimate_distributional_lp(frame, "rate", columns, horizons=[85], retain_covariance=True)


def test_plot_shows_only_matched_horizons_and_pp(result):
    import matplotlib.pyplot as plt

    fig = result.plot("G2", "G3", lang="es")
    try:
        ax = fig.axes[0]
        assert_allclose(ax.get_xticks(), [0, 3, 7])
        assert "Participación" in ax.get_ylabel()
        lines = {line.get_label(): line for line in ax.lines}
        assert_allclose(lines["LP"].get_ydata(), 100 * result.contrast("G2", "G3")["lp"])
    finally:
        plt.close(fig)
