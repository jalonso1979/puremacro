from importlib.resources import files

import numpy as np
import pytest

from puremacro import dp
from puremacro.dp.cli import main

SOURCE = files("puremacro.dp").joinpath("_examples/search.mod").read_text()


def test_balanced_insurance_three_equilibria_and_independent_optimality():
    result = dp.solve_mod(SOURCE)
    assert len(result.equilibria) == 3
    cutoff = 1 - .30 * (1 - .95 * (1 - .10 - .20)) / (.95 * .50)
    taxes = [.60/7, cutoff - .60, .30]
    np.testing.assert_allclose(result.to_frame()["tax"], taxes, atol=1e-13, rtol=0)
    for eq, tax in zip(result.equilibria, taxes):
        q = .06 / tax
        effort = (q-.20)/.50
        u = .10 / (.10+q)
        np.testing.assert_allclose(eq.distribution, [u, 1-u], atol=1e-13)
        np.testing.assert_allclose(eq.action_probabilities, [[1-effort, effort], [1, 0]], atol=1e-13)
        assert eq.aggregates["L"] == pytest.approx(1-u)
        assert eq.aggregates["Search"] == pytest.approx(u*effort, abs=1e-13)
        assert abs(tax * (1-u) - .60*u) < 1e-13
        assert abs(eq.clearing_residual) < 1e-13
        assert eq.bellman_residual < 1e-12
        vu, ve = eq.values
        alternatives = [.6 - .3*d + .95*((.8-.5*d)*vu+(.2+.5*d)*ve) for d in (0,1)]
        assert vu == pytest.approx(max(alternatives), abs=1e-11)
        assert ve == pytest.approx(1-tax + .95*(.9*ve+.1*vu), abs=1e-11)
        if eq.mixed:
            assert abs(alternatives[0]-alternatives[1]) < 1e-12
    assert [e.mixed for e in result.equilibria] == [False, True, False]
    assert len(dp.solve_mod(SOURCE, ties="pure").equilibria) == 2


@pytest.mark.parametrize("benefit,count", [(.4, 1), (.525, 1), (.526, 3), (.689, 3), (.69, 1), (.8, 1)])
def test_regime_changes(benefit, count):
    result = dp.enumerate_equilibria(dp.load_mod(SOURCE, params={"b": benefit}), ties="mix")
    assert len(result.equilibria) == count


def test_bracket_and_no_false_crossing():
    mid = SOURCE.replace("[0,.5]", "[.15,.25]")
    assert not dp.solve_mod(mid, ties="pure").equilibria
    assert dp.solve_mod(mid).equilibria[0].mixed
    assert not dp.solve_mod(SOURCE.replace("[0,.5]", "[.35,.45]")).equilibria


def test_reordered_action_grid_and_mirrored_state():
    alternate = SOURCE.replace("discrete effort = [0,1]", "discrete effort = [1,0]")
    r = dp.solve_mod(alternate)
    assert r.actions == (1., 0.)
    assert r.equilibria[0].action_probabilities[0] == (1., 0.)
    flipped = (SOURCE.replace("job*(1-tax) + (1-job)*b", "(1-job)*(1-tax) + job*b")
               .replace("effort <= 1-job", "effort <= job")
               .replace("job*(1-sep) + (1-job)*(.2+.5*effort)", "(1-job)*sep + job*(.8-.5*effort)")
               .replace("L = job", "L = 1-job"))
    np.testing.assert_allclose(dp.solve_mod(flipped).to_frame()["tax"], r.to_frame()["tax"])


@pytest.mark.parametrize("old,new,reason", [
    ("1-tax", "1-tax^2", "affine"),
    ("1-tax", "1-abs(tax)", "affine"),
    ("1-tax", "1-tax*tax", "affine"),
    ("1-sep", "1-sep*tax", "price"),
    ("effort <= 1-job", "effort <= 1-job-tax", "price"),
    ("L = job", "L = tax*job", "price"),
    ("tax*L - b*(1-L)", "tax*L^2 - b*(1-L)", "affine"),
    ("tax*L - b*(1-L)", "0*tax", "identif"),
    ("sep = .10", "sep = 0", "irreducible"),
    ("effort <= 1-job", "effort <= 1", "feasible"),
])
def test_unsupported_enumeration_rejected(old, new, reason):
    with pytest.raises(dp.ModelSpecError, match=reason):
        dp.solve_mod(SOURCE.replace(old, new))


def test_cli_and_ties_request(tmp_path, capsys):
    path = tmp_path / "search.mod"
    path.write_text(SOURCE)
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "3 stationary" in out and "tax" in out
    with pytest.raises(dp.ModelSpecError):
        dp.solve_mod(SOURCE, ties="arbitrary")


@pytest.mark.parametrize("actions", ["[1,0]", "[0,1]"])
@pytest.mark.parametrize("factor", [1/1.5, 7/8])
def test_at_indifference_endpoints_keep_both_pure_policies_without_duplicate_mixtures(actions, factor):
    base = 1 - .30*(1-.95*(1-.1-.2))/(.95*.5)
    src = SOURCE.replace("discrete effort = [0,1]", "discrete effort = " + actions)
    result = dp.solve_mod(src, params={"b": base*factor})
    assert len(result.equilibria) == 2
    assert all(not eq.mixed for eq in result.equilibria)


@pytest.mark.parametrize("actions", ["[0,1]", "[1,0]"])
def test_price_root_is_action_switch_with_identical_transitions(actions):
    src = (SOURCE.replace("discrete effort = [0,1]", "discrete effort = " + actions)
           .replace("pay - cost*effort", "(.3-tax)*effort").replace(".2+.5*effort", ".2"))
    # At tax=.3 workers are indifferent. The extra Search term forces low
    # effort. Without it every mixture clears at that price.
    unique = dp.solve_mod(src.replace("tax*L - b*(1-L)", "tax*L - b*(1-L) + Search"))
    assert len(unique.equilibria) == 1
    assert unique.equilibria[0].price == pytest.approx(.3)
    assert unique.equilibria[0].aggregates["Search"] == 0.
    with pytest.raises(dp.ModelSpecError, match="isolated"):
        dp.solve_mod(src)
