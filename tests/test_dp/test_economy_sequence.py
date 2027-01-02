"""Independent dated equilibrium checks for the household news recursion."""

from hashlib import sha256
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import puremacro as pm


EXAMPLES = Path(str(files("puremacro.dp"))) / "_examples"
DEBT = EXAMPLES / "dynamic_debt.mod"


def _compare_full_matrices(model, inputs, outputs=None):
    # The independent method perturbs one date at a time and recomputes
    # the full household policy and distribution paths for each column.
    T = model.spec.periods
    seq = model.sequence_jacobian(periods=T, inputs=inputs, outputs=outputs)
    dense = model.jacobian(dates=list(range(T)), inputs=inputs, outputs=outputs)
    assert seq.passed and dense.passed
    assert seq.source_sha256 == dense.source_sha256 == sha256(model.path.read_bytes()).hexdigest()
    assert seq.verification is None
    for key in ("market_jacobian", "market_forcing", "unknown_jacobian", "direct",
                "feedback", "jacobian", "check_jacobian"):
        pd.testing.assert_frame_equal(
            getattr(seq, key), getattr(dense, key), atol=2e-7, rtol=2e-7
        )
    assert_allclose(seq.direct + seq.feedback, seq.jacobian, rtol=0, atol=1e-12)
    assert_allclose(seq.market_jacobian @ seq.unknown_jacobian,
                    -seq.market_forcing, rtol=0, atol=1e-9)
    return seq


@pytest.mark.parametrize("file,params,inputs", [
    ("dynamic_debt.mod", {"shock": 0}, ["stimulus", "debt_target", "A"]),
    ("redistribution_types.mod", {"reform_tax": .05}, ["A", "tau", "target"]),
    ("implicit_tax.mod", {"reform_tax": .05, "B": .15}, ["target", "A"]),
])
def test_sequence_matches_individual_columns_of_stationary_path(file, params, inputs):
    model = pm.load(EXAMPLES / file, params={"T": 5, **params})
    result = _compare_full_matrices(model, inputs)
    # Today's total wealth is inherited. Tomorrow it equals today's saving.
    wealth = result.jacobian.xs("assets", level="output")
    saving = result.jacobian.xs("next_assets", level="output")
    assert_allclose(wealth.iloc[0], 0., atol=1e-9)
    assert_allclose(wealth.iloc[1:], saving.iloc[:-1], atol=1e-7)
    if model.spec.types:
        by_type = sum(
            result.jacobian.xs(f"{kind}_assets", level="output")
            for kind in model.spec.types
        )
        assert_allclose(by_type, wealth, atol=1e-8)


def test_hours_and_labor_income_match_dense_solution(tmp_path):
    source = (EXAMPLES / "labor_supply.mod").read_text()
    path = tmp_path / "labor.mod"
    path.write_text(source.replace("tau=.10;", "tau=.05;"))
    model = pm.load(path, params={"T": 4})
    result = _compare_full_matrices(model, ["tau"], ["H", "L", "labor", "C", "disposable"])
    assert_allclose(result.jacobian.xs("L", level="output"),
                    result.jacobian.xs("labor", level="output"), atol=1e-7)


@pytest.mark.parametrize("T", [1, 5])
def test_price_news_and_forward_rule_do_not_wrap_endpoints(tmp_path, T):
    # One productivity shock moves prices on three dates. An input at the
    # first or last date can affect only the price dates inside the horizon.
    source = (EXAMPLES / "implicit_tax.mod").read_text().replace(
        "Y=A*K^alpha", "effective=.3*A(-1)+.5*A+.2*A(+1); Y=effective*K^alpha"
    ).replace("tau(-1)", "tau(+1)").replace(
        "checks;", "checks; revision=effective-.3*A(-1)-.5*A-.2*A(+1);"
    )
    path = tmp_path / "anticipated.mod"
    path.write_text(source)
    model = pm.load(path, params={"T": T, "reform_tax": .05})
    j = _compare_full_matrices(model, ["target", "A"], ["C", "K", "effective", "tau"])
    offset = np.arange(T)[None, :] - np.arange(T)[:, None]
    price = j.jacobian.xs("effective", level="output").xs("A", level="intervention", axis=1)
    expected = .3 * (offset == -1) + .5 * (offset == 0) + .2 * (offset == 1)
    assert_allclose(price, expected, rtol=0, atol=1e-8)
    rate = j.jacobian.xs("tau", level="output").xs("target", level="intervention", axis=1)
    assert_allclose(rate, np.where(offset >= 0, .5 ** (offset + 1), 0.), atol=1e-8)


def test_announcement_matches_nonlinear_resolves_and_linearized_debt_law():
    # The file declares a transfer of .025 and a longer transition. This
    # method uses the initial stationary allocation for every date instead.
    m = pm.load(DEBT)
    T, step = 30, 1e-4
    outputs = ["C", "K", "B", "opening", "issuance", "interest", "rebate"]
    seq = m.sequence_jacobian(periods=T, inputs=["stimulus", "debt_target"], outputs=outputs)
    assert_allclose(seq.intervention_levels.xs("stimulus", level="intervention"), 0.)
    predicted = seq.response(pd.DataFrame({"stimulus": [step]}, index=[1]))
    assert list(predicted.columns) == outputs and list(predicted.index) == list(range(T))
    plus, minus = (
        m.transition(periods=T, paths={"stimulus": [0, s * step]}) for s in (1, -1)
    )
    assert_allclose(predicted, plus.path[outputs] - plus.initial.levels[outputs],
                    rtol=0, atol=3e-9)
    assert_allclose(predicted, (plus.path[outputs] - minus.path[outputs]) / 2,
                    rtol=0, atol=3e-9)
    decay = 1 + plus.initial.levels.r - .40
    assert_allclose(predicted.B / step, np.r_[0., decay ** np.arange(T-1)], atol=1e-8)
    assert_allclose(predicted.opening, np.r_[0., predicted.B.iloc[:-1]], atol=1e-12)
    assert predicted.C.iloc[0] > 0 and abs(predicted.B.iloc[0]) < 1e-12


def test_cache_reuses_exact_requests_and_protects_results(tmp_path, monkeypatch):
    from puremacro.dp import _economy_sequence

    original = _economy_sequence.sequence_jacobian
    calls = []

    def count(*args, **kwargs):
        calls.append(kwargs["periods"])
        return original(*args, **kwargs)

    monkeypatch.setattr(_economy_sequence, "sequence_jacobian", count)
    path = tmp_path / "debt.mod"
    path.write_bytes(DEBT.read_bytes())
    m = pm.load(path, params={"T": 4})
    assert m._sequence_cache is None
    opts = dict(inputs=["stimulus"], outputs=["B", "C"])
    first = m.sequence_jacobian(**opts)
    first.jacobian.iloc[0, 0] = -12
    first.diagnostics.iloc[0, :] = np.inf
    again = m.sequence_jacobian(periods=4, **opts)
    assert calls == [4] and again.passed
    assert again.jacobian.iloc[0, 0] == pytest.approx(1.)
    saved = m._sequence_cache
    m.sequence_jacobian(periods=3, cache=False, **opts)
    assert m._sequence_cache is saved
    m.sequence_jacobian(**opts)
    assert calls == [4, 3]
    m.sequence_jacobian(step=1e-6, **opts)
    m.sequence_jacobian(step=1e-6, inputs=["stimulus"], outputs=["C", "B"])
    assert calls == [4, 3, 4, 4]
    path.write_text(path.read_text() + "\n// changed after load\n")
    with pytest.raises(ValueError, match="reload"):
        m.sequence_jacobian(step=1e-6, inputs=["stimulus"], outputs=["C", "B"])
    assert calls == [4, 3, 4, 4]


def test_unresolved_kink_cannot_yield_a_response(tmp_path):
    path = tmp_path / "kink.mod"
    path.write_text(DEBT.read_text().replace("model;", "model; kink=max(stimulus,0);"))
    model = pm.load(path)
    opts = dict(periods=3, inputs=["stimulus"], outputs=["kink"])
    j = model.sequence_jacobian(strict=False, **opts)
    assert not j.passed
    with pytest.raises(RuntimeError, match="unresolved"):
        j.response(pd.DataFrame({"stimulus": [.01]}, index=[0]))
    with pytest.raises(RuntimeError, match="unresolved"):
        model.sequence_jacobian(**opts)


@pytest.mark.pyodide_smoke
def test_response_sums_by_labels_and_rejects_invalid_changes():
    j = pm.load(DEBT).sequence_jacobian(
        periods=5, inputs=["stimulus", "tau"], outputs=["B", "C"]
    )
    shocks = pd.DataFrame({"tau": [.02, 0], "stimulus": [0, -.01]}, index=[4, 1])
    response = j.response(shocks)
    expected = .02 * j.jacobian[4, "tau"] - .01 * j.jacobian[1, "stimulus"]
    assert_allclose(response, expected.unstack("output"), atol=1e-12)
    invalid = [
        {}, pd.DataFrame(), pd.DataFrame({"other": [.1]}),
        pd.DataFrame({"tau": [.1]}, index=[5]), pd.DataFrame({"tau": [.1]}, index=[0.]),
        pd.DataFrame({"tau": [.1]}, index=[True]), pd.DataFrame({"tau": [.1, .2]}, index=[0, 0]),
        pd.DataFrame([[.1, .2]], columns=["tau", "tau"]),
        *(pd.DataFrame({"tau": [bad]}) for bad in (np.nan, np.inf, True, 1+2j, "1.2")),
    ]
    for changes in invalid:
        with pytest.raises((ValueError, TypeError)):
            j.response(changes)


@pytest.mark.parametrize("options", [
    {"periods": 0}, {"periods": False}, {"periods": 4.}, {"periods": 1_000_000},
    {"inputs": []}, {"outputs": []}, {"inputs": ["A", "A"]}, {"outputs": ["missing"]},
    {"strict": 1}, {"cache": 0}, {"step": np.nan}, {"diagnostic_tol": 0},
])
def test_invalid_sequence_options(options):
    model = pm.load(DEBT)
    with pytest.raises(ValueError):
        model.sequence_jacobian(**options)
    assert model._sequence_cache is None


def test_wrong_model_and_undated_response_are_rejected():
    with pytest.raises(ValueError, match="one-asset economy"):
        pm.load(EXAMPLES / "huggett.mod").sequence_jacobian(periods=4)
    j = pm.load(DEBT).jacobian(inputs=["debt_target"], outputs=["B"])
    with pytest.raises(ValueError, match="dated"):
        j.response(pd.DataFrame({"debt_target": [.01]}))
