from importlib.resources import files

import numpy as np
import pytest

from puremacro import dp

RETIRE = files("puremacro.dp").joinpath("_examples/retirement.mod").read_text()


def test_retirement_switch_and_continuous_reference():
    report = dp.refine_decision(RETIRE, state="assets", event="retire", nodes=[17, 33, 65, 129, 257],
                                params={"pension": 1.068})
    assert report.nodes.tolist() == [17, 33, 65, 129, 257]
    assert report.mean_period_given_event.tolist() == [4., 4., 3., 3., 3.]
    assert np.isnan(report.changed_share.iloc[0])
    assert report.changed_share.tolist()[1:] == [0., 1., 0., 0.]
    # Interior consumption allocation for fixed retirement date 3 and 4.
    w = .95**np.arange(5)
    def value(work):
        y = np.array([2.4,2.2,1.8,1.4,1.])
        y[work:] = 1.068
        c = w * (y.sum()/w.sum())
        assert np.min(np.cumsum(y-c)) > -1e-12
        return w @ np.log(c) + .45*w[work:].sum()
    assert value(2) > value(3)
    assert np.all(np.diff(report.initial_value) >= 0.)
    assert 0. < value(2) - report.initial_value.iloc[-1] < 3e-5


def test_first_hit_survival_and_common_shock_histories():
    src = """
    parameters beta; beta=.95;
    horizon=3; survival=[.5,.25,0];
    state a=[0,1,3]; exogenous z=markov([0,1],[.75,.25;.25,.75]);
    bellman; choose a(+1); maximize -(a(+1)-.6)^2; end;
    """
    # First event occurs on a high shock. Death before a later opportunity
    # contributes to no event. Returning to the high state never counts twice.
    table = dp.refine_decision(src, state="a", event="z", nodes=[3, 5])
    np.testing.assert_allclose(table.first_event_mass.iloc[1], [.5,.5*.5*.25,.5*.5*.75*.25*.25])
    assert table.no_event_probability.iloc[0] == pytest.approx(1-sum(table.first_event_mass.iloc[0]))
    assert table.changed_share.iloc[1] == 0.
    # Same marginal probability in period 2, but opposite households.
    swapped = dp.refine_decision(src, state="a", event="(age==1)*((a>.75)==z)", nodes=[3, 5])
    np.testing.assert_allclose(swapped.event_probability, [.25, .25])
    assert swapped.changed_share.iloc[1] == pytest.approx(.5)


def test_event_never_and_nested_grid_newborns():
    src = """
    parameters beta; beta=.95;
    horizon=2; state a=[0,1,2]; newborns=[0;1;0];
    bellman; choose a(+1); maximize a-a(+1); end;
    """
    table = dp.refine_decision(src, state="a", event="a>1", nodes=[3,5])
    assert table.mean_period_given_event.isna().all()
    np.testing.assert_allclose(table.initial_value, [1.,1.])
    assert list(table.no_event_probability) == [1.,1.]


def test_newborn_shocks_in_a_nearly_absorbing_chain():
    src = """
    parameters beta; beta=.95;
    horizon=2; state a=[0,1];
    exogenous z=markov([0,1],[1-1e-16,1e-16;3e-16,1-3e-16]);
    bellman; choose a(+1); maximize a-a(+1); end;
    """
    table = dp.refine_decision(src, state="a", event="z", nodes=[2, 3])
    # Flow balance puts a quarter of newborns in the high state.
    for mass in table.first_event_mass:
        np.testing.assert_allclose(mass, [.25, .75e-16], rtol=1e-13, atol=0)


def test_separate_closed_classes_require_an_explicit_newborn_population():
    src = """
    parameters beta; beta=.95;
    horizon=2; state a=[0,1]; exogenous z=markov([0,1],[1,0;0,1]);
    bellman; choose a(+1); maximize a-a(+1); end;
    """
    with pytest.raises(ValueError, match="newborn.*not unique"):
        dp.refine_decision(src, state="a", event="z", nodes=[2, 3])
    declared = src + "newborns=[.25,0;0,.75];"
    table = dp.refine_decision(declared, state="a", event="z", nodes=[2, 3])
    np.testing.assert_allclose(table.initial_value, [.75, .75])
    for mass in table.first_event_mass:
        np.testing.assert_allclose(mass, [.75, 0.])


@pytest.mark.parametrize("kwargs,match", [
    ({"nodes":[17, 38]}, "nested"), ({"nodes":[17,17]}, "increasing"),
    ({"nodes":[17,33.5]}, "integers"), ({"state":"zz"}, "state"),
    ({"event":"c"}, "binary"), ({"nodes":[17]}, "at least two"),
])
def test_invalid_refinement(kwargs, match):
    with pytest.raises(dp.ModelSpecError, match=match):
        dp.refine_decision(RETIRE, **({"state":"assets","nodes":[17,33],"event":"retire"} | kwargs))
