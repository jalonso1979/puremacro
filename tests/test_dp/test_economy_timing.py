"""Independent paths and derivatives for dated, named aggregate equations."""

from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import puremacro as pm
from puremacro import dp


EXAMPLES = Path(str(files("puremacro.dp"))) / "_examples"
SOURCE = EXAMPLES / "smoothed_tax.mod"
TEXT = SOURCE.read_text()


def test_smoothed_tax_matches_independently_announced_path():
    model = pm.load(SOURCE)
    assert model.kind == "economy"
    reform = model.solve()
    assert reform.initial.levels.tau == pytest.approx(.05)
    assert reform.terminal.levels.tau == pytest.approx(.12)
    tax = .05
    path = []
    for _ in range(len(reform.path)):
        tax += .5 * (.12 - tax)
        path.append(tax)
    assert_allclose(reform.path.tau, path, rtol=0, atol=2e-9)
    direct = pm.load(EXAMPLES / "redistribution.mod").transition(
        periods=len(path), paths={"tau": path}, terminal={"tau": .12}
    )
    cols = ["K", "C", "w", "r", "rebate", "next_assets"]
    assert_allclose(reform.path[cols], direct.path[cols], rtol=0, atol=5e-8)
    assert_allclose(reform.welfare_percent, direct.welfare_percent, rtol=0, atol=1e-6)
    assert reform.checks.abs().max().max() < model.spec.tol


@pytest.mark.parametrize("dates", [[.17], [.17, .08, .09, .13]])
def test_announced_dates_and_both_endpoints(dates):
    # Isolate the dated equations from household behavior so even T=1
    # satisfies the original terminal distribution test.
    source = TEXT.replace("income=(1-tau)", "income=(1-initial_tax)").replace(
        "revenue=tau*w", "revenue=initial_tax*w"
    ).replace("treasury=tau*w", "treasury=initial_tax*w")
    source = source.replace("L=mean(exp(z));", """
        L=mean(exp(z));
        x0=mean(exp(z)*target(-1));
        x1=target(+1);
        before=tau(-1);
        after=tau(+1);
    """).replace("checks;", """
        checks;
        left_boundary=target(-1)*L-x0;
        right_boundary=target(+1)-x1;
        weighted=tau(-1)+tau(+1)-before-after;
        change=diff(alpha*tau)-alpha*(tau-before);
    """)
    m = dp.load_economy(source)
    result = m.transition(periods=len(dates), paths={"target": dates}, terminal={"target": .12})
    x = result.path
    expected = [.05]
    for target in dates:
        expected.append((expected[-1] + target) / 2)
    expected.append(.12)
    assert_allclose(x.tau, expected[1:-1], atol=2e-9)
    assert_allclose(x.before, expected[:-2], atol=2e-9)
    assert_allclose(x.after, expected[2:], atol=2e-9)
    assert_allclose(x.x0, x.L * np.r_[.05, dates[:-1]])
    assert_allclose(x.x1, np.r_[dates[1:], .12])
    assert all("(" not in name for name in x.columns)


def test_terminal_accounting_failure_names_check_and_date():
    source = TEXT.replace("inputs;", "inputs; extra=.02;").replace(
        "checks;", "checks; boundary=extra(+1)-extra;"
    )
    m = dp.load_economy(source)
    with pytest.raises(RuntimeError, match="check boundary fails at date 1"):
        m.transition(periods=2, paths={"extra": [.03, .03]})


@pytest.mark.parametrize("shift", [-1, 1])
def test_policy_jacobian_in_both_time_directions(tmp_path, shift):
    policy = f"tau({shift:+d})"
    source = TEXT.replace("tau(-1)", policy).replace(
        "checks;", f"checks; adjustment=tau-{policy}-(1-persistence)*(target-{policy});"
    ).replace("model;", "model; revision=target(+1)-target(-1);")
    path = tmp_path / "rule.mod"
    path.write_text(source)
    model = pm.load(path, params={"T": 6, "reform_tax": .05})
    stationary = model.jacobian(inputs=["target"], outputs=["tau"])
    assert_allclose(stationary.jacobian.loc["tau", "target"], 1, atol=1e-8)
    dates = [0, 3, 5]
    j = model.jacobian(inputs=["target"], outputs=["tau", "revision"], dates=dates, verify=True)
    offset = np.array(dates) - np.arange(6)[:, None]
    distance = shift * offset
    expected = np.where(distance >= 0, .5 ** (distance + 1), 0.)
    assert_allclose(j.jacobian.xs("tau", level="output"), expected, atol=1e-8)
    expected_revision = (offset == 1).astype(int) - (offset == -1)
    assert_allclose(j.jacobian.xs("revision", level="output"), expected_revision, atol=1e-8)
    assert_allclose(j.check_jacobian, 0, atol=1e-7)
    assert j.verified_error < 1e-4


@pytest.mark.parametrize(
    "original, invalid",
    [
        ("tau(-1)", "tau(-2)"),
        ("L=mean(exp(z))", "L=mean(exp(z)*target(+2))"),
        ("treasury=tau", "treasury=target(+3)"),
        ("Y=A*K", "Y=alpha(+1)*K"),
        ("r=alpha*Y", "r=alpha*Y(-1)"),
        ("r=alpha*Y", "r=alpha*diff(Y)"),
        ("K=assets;", "K=assets(+1);"),
        ("income=(1-tau)", "income=(1-tau(-1))"),
        ("income=(1-tau)", "income=(1-diff(target))"),
        ("revenue=tau*w", "revenue=target(+1)*w"),
        ("next_assets=a(+1)", "next_assets=a(-1)"),
    ],
)
def test_invalid_timing_reports_statement_at_load(original, invalid):
    broken = TEXT.replace(original, invalid)
    line = broken[:broken.index(invalid)].count("\n") + 1
    with pytest.raises(dp.ModelSpecError, match=rf":{line}: .*unsupported timing"):
        dp.load_economy(broken)
