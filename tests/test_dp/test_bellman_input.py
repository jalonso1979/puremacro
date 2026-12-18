from importlib.resources import files
from itertools import product

import numpy as np
import pytest

from puremacro import dp
from puremacro.dp.cli import main


REPLACEMENT = files("puremacro.dp").joinpath("_examples/replacement.mod").read_text()


def test_machine_replacement_matches_exhaustive_stationary_policies():
    # Evaluate all 32 deterministic policies without using the model compiler.
    wear = np.arange(5)
    values = []
    for actions in product((0, 1), repeat=5):
        action = np.array(actions)
        following = np.where(action, 0, np.minimum(wear + 1, 4))
        matrix = np.eye(5) - .95 * np.eye(5)[following]
        values.append(np.linalg.solve(matrix, 5 - wear - 4 * action))
    expected = np.max(values, axis=0)
    for method in ("policy_iteration", "vfi"):
        result = dp.solve_mod(REPLACEMENT, method=method)
        assert result.method == method
        np.testing.assert_allclose(result.V[:, 0], expected, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(result.policy("replace")[:, 0], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(result.policy("wear(+1)")[:, 0], [1, 2, 0, 0, 0])
        np.testing.assert_allclose(result.distribution[:, 0], [1/3, 1/3, 1/3, 0, 0], atol=1e-12)
        assert result.mean("replace") == pytest.approx(1/3)


def test_check_decision_timing_without_solving(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dp.Model, "solve", lambda *a, **k: pytest.fail("unexpected solve"))
    path = tmp_path / "machine.mod"
    path.write_text(REPLACEMENT)
    assert main([str(path), "--explain"]) == 0
    out = capsys.readouterr().out
    for phrase in ("Choices today: replace", "Next state wear(+1)", "Period payoff: profit", "policy_iteration"):
        assert phrase in out


@pytest.mark.parametrize(("old", "new", "error"), [
    ("choose replace", "choose wear(+1), replace", "free states"),
    ("choose replace", "choose wear", "declared discrete action"),
    ("choose replace", "choose 1 + replace", "choose expects"),
    ("maximize profit", "maximize profit; maximize profit", "duplicate"),
    ("wear(+1) =", "wear =", "must have the form"),
    ("(1-replace)*min(wear+1, 4)", "wear(+1)", "current values"),
    ("(1-replace)*min(wear+1, 4)", "future", "unknown name"),
    ("method=policy_iteration", "method=egm", "grid transitions"),
    ("tol=1e-10", "howard=5", "do not apply"),
    ("tol=1e-10", "backend=jax", "stationary discrete-time NumPy"),
])
def test_invalid_transitions_and_methods(old, new, error):
    with pytest.raises(dp.ModelSpecError, match=error):
        dp.load_mod(REPLACEMENT.replace(old, new))


def test_grid_transition_requires_an_attainable_point():
    source = REPLACEMENT.replace("(1-replace)*min(wear+1, 4)", "1.5")
    with pytest.raises((ValueError, RuntimeError), match="feasible"):
        dp.solve_mod(source)


def test_chosen_saving_and_law_of_motion_can_coexist():
    source = """
    parameters beta; beta=.8; state a=[0,1]; state b=[0,1];
    bellman; choose a(+1); maximize 2*b - a(+1); end;
    transitions; b(+1)=a(+1); end;
    solve(method=policy_iteration, distribution=false);
    """
    result = dp.solve_mod(source)
    np.testing.assert_array_equal(result.policy("a(+1)"), 1)
    np.testing.assert_array_equal(result.policy("b(+1)"), 1)
    np.testing.assert_allclose(result.V[:, 0], [3, 5, 3, 5])


def test_retirement_and_saving_match_independent_backward_induction():
    source = files("puremacro.dp").joinpath("_examples/retirement.mod").read_text()
    result = dp.solve_mod(source)
    assets = result.grids["assets"]
    future = np.zeros((len(assets), 2))
    for t, wage in reversed(list(enumerate([2.4, 2.2, 1.8, 1.4, 1.0]))):
        value = np.empty_like(future)
        for i, wealth in enumerate(assets):
            for retired in (0, 1):
                value[i, retired] = max(
                    np.log(c) + .45*r + .95*future[j, r]
                    for r in range(retired, 2)
                    for j, savings in enumerate(assets)
                    if (c := wealth + (1-r)*wage + r - savings) > 0
                )
        np.testing.assert_allclose(result.V[t, :, 0], value.ravel(), atol=1e-12, rtol=0)
        future = value
    np.testing.assert_array_equal(result.mean("retire"), [0, 0, 0, 1, 1])
    higher = dp.solve_mod(source, params={"pension": 1.25})
    np.testing.assert_array_equal(higher.mean("retire"), [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(higher.policy("retire")[:, 1::2, 0], 1)


def test_decimal_transition_matches_roundoff_but_preserves_the_declared_grid():
    text = """
    parameters beta; beta=.8; state a=linspace(0,1,11);
    bellman; maximize a; end;
    transitions; a(+1)=min(a+.1,1); end;
    solve(method=policy_iteration,distribution=false);
    """
    result = dp.solve_mod(text)
    grid = result.grids["a"]
    np.testing.assert_array_equal(result.policy("a(+1)")[:, 0], np.r_[grid[1:], grid[-1]])
    for outside in ("-.001", "1.001"):
        with pytest.raises(RuntimeError, match="feasible"):
            dp.solve_mod(text.replace("min(a+.1,1)", outside))


def test_tiny_and_irregular_transition_grids_do_not_admit_neighboring_choices():
    # Two adjacent floats near one; rewarding a larger next state would
    # expose any tolerance that admits the wrong neighbor.
    adjacent = np.nextafter(1.0, 2.0)
    model = dp.Model().parameters(beta=0.9)
    model.state("k", [-2.0, 0.0, 1e-20, 1.0, adjacent, 4.0])
    model.state("b", [1e-22, 2e-22])
    model.transition("k", "k").transition("b", "b")
    model.reward("k(+1) + b(+1)")
    sol = model.solve(method="policy_iteration", distribution=False)
    np.testing.assert_array_equal(sol.policy("k(+1)"), sol.policy("k"))
    np.testing.assert_array_equal(sol.policy("b(+1)"), sol.policy("b"))
    # A very small number in model units is economically off grid here.
    model = dp.Model().parameters(beta=0.8).state("b", [0., 1e-22])
    model.transition("b", "1e-23").reward("b")
    with pytest.raises(RuntimeError, match="feasible"):
        model.solve(method="policy_iteration", distribution=False)


def test_finite_horizon_and_backend_dispatch_with_transition_laws():
    base = """
    parameters beta; beta=.9; state k=[0,1]; horizon=2;
    bellman; maximize k; end; transitions; k(+1)=1-k; end;
    """
    finite = dp.solve_mod(base)
    np.testing.assert_allclose(finite.V[:, :, 0], [[.9, 1.0], [0.0, 1.0]])
    with pytest.raises(dp.ModelSpecError, match="stationary discrete-time NumPy"):
        dp.solve_mod(base, method="policy_iteration")
    with pytest.raises(dp.ModelSpecError, match="stationary discrete-time NumPy"):
        dp.solve_mod(base.replace("horizon=2;", ""), method="policy_iteration", backend="cupy")
    with pytest.raises(RuntimeError, match=r"age 1, state .*no feasible"):
        dp.solve_mod(base.replace("1-k", "0.75"))


def test_exact_stationary_price_equilibrium_uses_sparse_household_solve():
    text = """
    parameters beta; beta=.9; state a=[0, 1]; price p=[.5, 1.5];
    bellman; choose a(+1); maximize (1+p)*a-.25*a(+1); end;
    aggregates; assets=a; end;
    clear = assets-p;
    solve(method=policy_iteration);
    """
    result = dp.solve_mod(text)
    assert result.method == "policy_iteration"
    assert result.equilibrium.problem.options["method"] == "policy_iteration"
    assert result.prices["p"] == pytest.approx(1.0)
    assert result.aggregates["assets"] == pytest.approx(1.0)
    assert result.raw.bellman_residual < 1e-12


def test_modfile_backends_match_the_discrete_solver_registry():
    text = REPLACEMENT.replace("policy_iteration", "vfi")
    for backend in ("numba", "mlx", "cupy"):
        # Parsing a model for another machine does not require its hardware.
        file = text.replace("tol=1e-10", f"tol=1e-10,backend={backend}")
        assert dp.load_mod(file)._mod_options["backend"] == backend
    legacy = text.replace("tol=1e-10", "tol=1e-10,backend=jax")
    with pytest.raises(dp.ModelSpecError, match="unsupported DP backend 'jax'"):
        dp.load_mod(legacy)
    np.testing.assert_array_equal(dp.solve_mod(legacy, backend="numpy").policy("replace")[:, 0],
                                  [0, 0, 1, 1, 1])


def test_stationary_replacement_distribution_accounts_for_the_three_year_cycle():
    for method in ("vfi", "policy_iteration"):
        sol = dp.solve_mod(REPLACEMENT, method=method, distribution=True)
        np.testing.assert_allclose(sol.distribution[:, 0], [1/3, 1/3, 1/3, 0, 0], atol=1e-14)
        assert sol.mean("replace") == pytest.approx(1/3)
