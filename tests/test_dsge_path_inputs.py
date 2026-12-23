"""How the deterministic path solvers read an experiment.

Reference values never come from the solvers: the zero-lower-bound paths are
solved here by guess-and-verify over regimes, the growth paths use the exact
policy of the Brock-Mirman model, and the linear processes have closed forms.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import (
    OccBinConstraint,
    ShockAnnouncement,
    build_dynare,
    extended_path,
    load_mod,
    read_mod,
    solve_announced_path,
    solve_occbin,
    solve_perfect_foresight,
    solve_transition,
)
from puremacro.dsge.perfect_foresight import MCPResult, find_steady_state, simulate_surprise_shocks

# ---------------------------------------------------------------------------
# Zero lower bound: an independent solution
# ---------------------------------------------------------------------------
BETA, KAPPA, PHI_PI, PHI_Y, RHO, FLOOR = 0.99, 0.1, 1.5, 0.125, 0.8, -0.01
T_ZLB = 60


def _zlb_path(innovations, g0=0.0):
    """Guess-and-verify solution of r = max(FLOOR, phi_pi*pi + phi_y*y).

    For each guess of the binding dates the model is one linear system in
    (y, pi, r) with zero values after the last date. The guess is updated until
    the dates at which the rule falls below the floor are the dates assumed.
    """
    T = len(innovations)
    g, last = np.zeros(T), g0
    for t in range(T):
        last = g[t] = RHO * last + innovations[t]
    binding = np.zeros(T, dtype=bool)
    for _ in range(100):
        A, b = np.zeros((3 * T, 3 * T)), np.zeros(3 * T)
        for t in range(T):
            y, pi, r = 3 * t, 3 * t + 1, 3 * t + 2
            A[y, [y, r]], b[y] = 1.0, g[t]
            A[pi, pi], A[pi, y], A[r, r] = 1.0, -KAPPA, 1.0
            if t + 1 < T:
                A[y, [y + 3, pi + 3]] = -1.0
                A[pi, pi + 3] = -BETA
            if binding[t]:
                b[r] = FLOOR
            else:
                A[r, pi], A[r, y] = -PHI_PI, -PHI_Y
        x = np.linalg.solve(A, b).reshape(T, 3)
        implied = PHI_PI * x[:, 1] + PHI_Y * x[:, 0] < FLOOR
        if np.array_equal(implied, binding):
            return pd.DataFrame(x, columns=["y", "pi", "r"]), g
        binding = implied
    raise AssertionError("no regime sequence verifies")


def _nk(order="y pi r g", tag="", rule="r = phi_pi*pi + phi_y*y;"):
    return read_mod(f"""
        var {order}; varexo eps_g;
        parameters beta kappa phi_pi phi_y rho_g;
        beta=0.99; kappa=0.1; phi_pi=1.5; phi_y=0.125; rho_g=0.8;
        model;
        y = y(+1) - (r - pi(+1)) + g;
        pi = beta*pi(+1) + kappa*y;
        {tag} {rule}
        g = rho_g*g(-1) + eps_g;
        end;
        initval; y=0; pi=0; r=0; g=0; eps_g=0; end;
    """)


def _demand_shock(size=-0.04, T=T_ZLB):
    shocks = np.zeros((T, 1))
    shocks[0] = size
    return shocks


@pytest.fixture(scope="module")
def zlb():
    path, _ = _zlb_path(_demand_shock().ravel())
    assert (path["r"] == FLOOR).sum() >= 5 and path["y"].iloc[0] < -0.2
    return path


ORDERS = ["y pi r g", "r y pi g", "pi r y g", "g y pi r"]


@pytest.mark.parametrize("order", ORDERS)
def test_an_unpaired_bound_raises_and_lists_the_equations(order):
    """Relaxing the IS curve instead of the policy rule is another model.

    The solvers used to choose by the position of r in the var line: y, pi, r, g
    gave the lower-bound path (output -0.25 at date 1) and the other three orders
    a converged path with output -0.0007.
    """
    model = _nk(order)
    boundary = np.zeros(4)
    bounds = {"r": (FLOOR, None)}
    calls = [
        lambda: solve_perfect_foresight(model, y_init=boundary, y_end=boundary, periods=T_ZLB,
                                        shocks=_demand_shock(), mcp_bounds=bounds),
        lambda: extended_path(model, periods=2, horizon=T_ZLB, shocks=_demand_shock(T=2), y_ss=boundary,
                              mcp_bounds=bounds),
        lambda: solve_transition(model, y_init=boundary, y_end=boundary, shocks=_demand_shock(), mcp_bounds=bounds),
        lambda: simulate_surprise_shocks(model, _demand_shock(T=2), horizon=T_ZLB, y_ss=boundary, mcp_bounds=bounds),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="does not say which equation the bound relaxes") as error:
            call()
        assert "(2, 1)  equation 3: r = " in str(error.value)
        assert "(0, 1)  equation 1: y = " in str(error.value)


@pytest.mark.parametrize("order", ORDERS)
def test_a_paired_bound_gives_the_same_path_whatever_the_variable_order(order, zlb):
    boundary = np.zeros(4)
    stated = dict(mcp_bounds={"r": (FLOOR, None)}, mcp_equations={"r": (2, 1)})
    for model, options in ((_nk(order), stated), (_nk(order, tag=f"[mcp='r > {FLOOR}']"), dict(mcp=True))):
        path = solve_perfect_foresight(model, y_init=boundary, y_end=boundary, periods=T_ZLB,
                                       shocks=_demand_shock(), **options)
        assert path.converged and path.solver_diagnostics["mcp_equations"] == {"r": (2, 1.0)}
        rolled = extended_path(model, periods=2, horizon=T_ZLB, shocks=_demand_shock(T=2), y_ss=boundary, **options)
        np.testing.assert_allclose(path.path[["y", "pi", "r"]], zlb, atol=1e-8)
        # No later shock arrives, so the rolled dates are the first dates of the plan.
        np.testing.assert_allclose(rolled.path[["y", "pi", "r"]], zlb.iloc[:2], atol=1e-7)


def test_a_borrowing_limit_relaxes_the_euler_equation():
    """The debt appears in the budget constraint only, which must keep holding.

    With beta*R = 1 consumption is constant while the limit is slack. Income is
    0.6 for four dates and 1 afterwards; debt reaches the limit 0.1 at date 4 and
    stays there. Then sum_{j<4} R^j (c - 0.6) = 0.1 and c = 1 - 0.1 (R - 1) later.
    """
    model = read_mod("""
        var c b; varexo y; parameters beta R; beta=0.95; R=1/0.95;
        model;
        c^(-2) = beta*R*c(+1)^(-2);
        b = R*b(-1) + y - c;
        end;
        initval; c=1; b=0; y=1; end;
    """)
    income = np.ones((30, 1))
    income[:4] = 0.6
    problem = dict(y_init=[1.0, 0.0], y_end=[1.0, 0.0], periods=30, shocks=income,
                   mcp_bounds={"b": (-0.1, None)})
    with pytest.raises(ValueError, match="first-order condition for that quantity") as error:
        solve_perfect_foresight(model, **problem)
    assert "(0, 1 or -1)  equation 1: " in str(error.value)
    result = solve_perfect_foresight(model, mcp_equations={"b": (0, 1)}, **problem)
    gross = 1 / 0.95
    early = 0.6 + 0.1 / sum(gross**j for j in range(4))
    np.testing.assert_allclose(result.path["c"], np.r_[np.full(4, early), np.full(26, 1 - 0.1 * (gross - 1))],
                               atol=1e-8)
    np.testing.assert_allclose(result.path["b"].iloc[3:], -0.1, atol=1e-8)


@pytest.mark.parametrize("bounds", [None, {"r": (FLOOR, None)}, {"r": (FLOOR, np.inf)}])
def test_tagged_equation_carries_the_bound_without_a_warning(bounds, zlb):
    model = _nk("r y pi g", tag=f"[mcp='r > {FLOOR}']")
    options = dict(mcp=True, mcp_bounds=bounds)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = solve_perfect_foresight(model, periods=T_ZLB, shocks=_demand_shock(), **options).path
        rolled = extended_path(model, periods=3, horizon=T_ZLB, shocks=_demand_shock(T=3), **options).path
        continued = solve_transition(model, y_init=np.zeros(4), y_end=np.zeros(4), shocks=_demand_shock(),
                                     **options)
    assert continued.converged
    np.testing.assert_allclose(path[["y", "pi", "r"]], zlb, atol=1e-8)
    np.testing.assert_allclose(continued.path[["y", "pi", "r"]], zlb, atol=1e-7)
    # No later shock arrives, so the rolled dates are the first dates of the plan.
    np.testing.assert_allclose(rolled[["y", "pi", "r"]], zlb.iloc[:3], atol=1e-7)


def _nk_residual(lead, current, lag, shock):
    r, y, pi, g = current
    return np.array([y - lead[1] + r - lead[2] - g, pi - BETA * lead[2] - KAPPA * y,
                     PHI_PI * pi + PHI_Y * y - r, g - RHO * lag[3] - shock[0]])


def test_residual_function_needs_the_equation_and_the_error_lists_the_candidates(zlb):
    problem = dict(y_init=np.zeros(4), y_end=np.zeros(4), periods=T_ZLB, shocks=_demand_shock(),
                   variable_names=["r", "y", "pi", "g"], mcp_bounds={"r": (FLOOR, None)})
    with pytest.raises(ValueError, match="mcp_equations") as error:
        solve_perfect_foresight(_nk_residual, **problem)
    assert "(0, 1)  equation 1" in str(error.value) and "(2, -1)  equation 3" in str(error.value)
    result = solve_perfect_foresight(_nk_residual, mcp_equations={"r": (2, -1)}, **problem)
    np.testing.assert_allclose(result.path[["y", "pi", "r"]], zlb, atol=1e-8)


def test_a_partial_mapping_is_completed_from_the_tags():
    """The tagged rate keeps its row; only the untagged bound has to be stated."""
    model = read_mod(f"""
        var y pi r g i; varexo eps_g;
        model;
        y = y(+1) - (r - pi(+1)) + g;
        pi = {BETA}*pi(+1) + {KAPPA}*y;
        [mcp='r > {FLOOR}'] r = {PHI_PI}*pi + {PHI_Y}*y;
        g = {RHO}*g(-1) + eps_g;
        i = 0.5*y + 0.02;
        end;
        initval; i=0.02; end;
    """)
    rest = np.array([0.0, 0.0, 0.0, 0.0, 0.02])
    path, _ = _zlb_path(_demand_shock().ravel())
    expected = path.assign(i=np.maximum(0.0, 0.5 * path["y"] + 0.02))
    problem = dict(mcp_bounds={"r": (FLOOR, None), "i": (0.0, None)}, mcp_equations={"i": (4, 1)})
    results = [
        solve_perfect_foresight(model, y_init=rest, y_end=rest, periods=T_ZLB, shocks=_demand_shock(), **problem),
        solve_transition(model, y_init=rest, y_end=rest, shocks=_demand_shock(), **problem),
        extended_path(model, periods=2, horizon=T_ZLB, shocks=_demand_shock(T=2), y_ss=rest, **problem),
        simulate_surprise_shocks(model, _demand_shock(T=2), horizon=T_ZLB, y_ss=rest, **problem),
    ]
    for result in results:
        assert result.converged
        np.testing.assert_allclose(result.path[["y", "pi", "r", "i"]], expected.iloc[:len(result.path)], atol=1e-7)
    assert results[0].solver_diagnostics["mcp_equations"] == {"r": (2, 1.0), "i": (4, 1.0)}
    with pytest.raises(ValueError, match="names \\['g'\\], and the bounds are on \\['r'\\]"):
        solve_perfect_foresight(model, y_init=rest, y_end=rest, periods=T_ZLB, shocks=_demand_shock(),
                                mcp_bounds={"r": (FLOOR, None)}, mcp_equations={"g": (3, 1)})


def test_the_error_of_a_partial_mapping_keeps_the_rows_already_stated():
    problem = dict(y_init=np.zeros(4), y_end=np.zeros(4), periods=T_ZLB, shocks=_demand_shock(),
                   mcp_bounds={"r": (FLOOR, None), "pi": (-1.0, None)})
    with pytest.raises(ValueError, match=r"limits 'pi'.*mcp_equations=\{'r': \(2, 1\), 'pi': \(row, sign\)\}"):
        solve_perfect_foresight(_nk(), mcp_equations={"r": (2, 1)}, **problem)


def test_a_bound_that_can_only_relax_one_equation_needs_no_mapping():
    # Relaxing the first equation would leave x undetermined and r = e in force,
    # so the bound can only relax the second: r = max(0, e).
    def residual(lead, current, lag, shock):
        x, r = current
        return np.array([x - 1.0 + 3.0 * lag[1], shock[0] - r])

    shocks = np.array([[-1.0], [0.5], [-2.0]])
    result = solve_perfect_foresight(residual, y_init=[1.0, 0.0], y_end=[1.0, 0.0], periods=3,
                                     shocks=shocks, variable_names=["x", "r"], mcp_bounds={"r": (0.0, None)})
    np.testing.assert_allclose(result.path["r"], [0.0, 0.5, 0.0], atol=1e-8)
    np.testing.assert_allclose(result.path["x"], [1.0, 1.0, -0.5], atol=1e-8)


# ---------------------------------------------------------------------------
# The documented examples
# ---------------------------------------------------------------------------
DOCS = Path(__file__).resolve().parents[1] / "docs"


def _run_documented_block(page, marker):
    """Execute the Python block of a guide that contains ``marker``, as printed."""
    matplotlib.use("Agg")
    text = (DOCS / page).read_text(encoding="utf-8")
    blocks = [block for block in re.findall(r"```python\n(.*?)```", text, re.S) if marker in block]
    assert len(blocks) == 1
    namespace = {"__name__": "__doc__"}
    try:
        exec(compile(blocks[0], page, "exec"), namespace)
    finally:
        import matplotlib.pyplot as plt
        plt.close("all")
    return namespace, text


@pytest.mark.parametrize("page", ["dsge_higher_order.md", "es/dsge_higher_order.md"])
def test_documented_complementarity_example_solves_the_lower_bound_model(page, zlb):
    # The example is the model above with the policy rate in levels, 0.01 at rest.
    namespace, _ = _run_documented_block(page, "MOD_ZLB")
    path = namespace["res_mcp"].path
    np.testing.assert_allclose(path[["y", "pi"]], zlb[["y", "pi"]], atol=1e-8)
    np.testing.assert_allclose(path["i"], zlb["r"] + 0.01, atol=1e-8)
    assert namespace["res_mcp"].binding_periods["i"] == list(range(1, 9))
    assert round(float(path["y"].iloc[0]), 2) == -0.25
    assert round(float(namespace["free"].path["y"].iloc[0]), 2) == -0.06


@pytest.mark.parametrize("page", ["dsge_build.md", "es/dsge_build.md"])
def test_documented_occbin_example_and_attributes_exist(page):
    namespace, text = _run_documented_block(page, "nk_zlb")
    result = namespace["res_occbin"]
    expected, _ = _zlb_path(_demand_shock(T=30).ravel())
    np.testing.assert_allclose(result.path[["y", "pi", "r"]], expected, atol=2e-4)
    section = re.split(r"`OccBinResult`[^\n]*\n", text)[1].split("\n\n")[0]
    names = [name for line in section.splitlines()
             for name in re.findall(r"`\.?(\w+)(?:\(\))?`", line.split(":")[0])]
    assert {"path", "regimes", "binding_periods", "plot", "to_markdown"} <= set(names)
    assert [name for name in names if not hasattr(result, name)] == []


# ---------------------------------------------------------------------------
# Nothing to enforce
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bounds", [None, {}])
def test_mcp_without_tags_or_bounds_raises(bounds):
    model = _nk()
    match = "mcp=True requires explicit mcp_bounds or supported model MCP tags"
    with pytest.raises(ValueError, match=match):
        solve_perfect_foresight(model, periods=T_ZLB, shocks=_demand_shock(), mcp=True, mcp_bounds=bounds)
    with pytest.raises(ValueError, match=match):
        extended_path(model, periods=2, horizon=20, shocks=_demand_shock(T=2), mcp=True, mcp_bounds=bounds)
    with pytest.raises(ValueError, match=match):
        simulate_surprise_shocks(model, _demand_shock(T=2), horizon=20, y_ss=np.zeros(4), mcp=True,
                                 mcp_bounds=bounds)


# ---------------------------------------------------------------------------
# Unanticipated shocks while the bound binds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("linear_solver", ["direct", "krylov"])
def test_surprise_shocks_continue_after_the_bound_binds(linear_solver):
    model = _nk(tag=f"[mcp='r > {FLOOR}']")
    surprises = np.array([-0.04, 0.0, -0.02, 0.0, 0.03])
    expected, g = [], 0.0
    for size in surprises:
        plan, demand = _zlb_path(_demand_shock(size).ravel(), g0=g)
        expected.append(plan.iloc[0])
        g = demand[0]
    expected = np.array(expected)
    assert np.sum(expected[:, 2] == FLOOR) >= 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = simulate_surprise_shocks(model, surprises, horizon=T_ZLB, y_ss=np.zeros(4), mcp=True,
                                          linear_solver=linear_solver)
    assert isinstance(result, MCPResult) and result.converged
    np.testing.assert_allclose(result.path[["y", "pi", "r"]], expected, atol=1e-7)
    assert result.binding_periods["r"] == [int(t) + 1 for t in np.flatnonzero(expected[:, 2] == FLOOR)]


@pytest.mark.parametrize("linear_solver", ["direct", "krylov"])
def test_bounded_path_can_start_from_a_state_on_the_bound(linear_solver, zlb):
    model = _nk(tag=f"[mcp='r > {FLOOR}']")
    first = np.append(zlb.iloc[0], -0.04)
    result = solve_perfect_foresight(model, y_init=first, y_end=np.zeros(4), periods=T_ZLB,
                                     shocks=np.zeros((T_ZLB, 1)), mcp=True, linear_solver=linear_solver)
    assert result.converged
    expected, _ = _zlb_path(np.zeros(T_ZLB), g0=-0.04)
    np.testing.assert_allclose(result.path[["y", "pi", "r"]], expected, atol=1e-7)


# ---------------------------------------------------------------------------
# Rows of the shock array
# ---------------------------------------------------------------------------
AR1 = "var x; varexo e; model; x = 0.5*x(-1) + e; end; initval; x=0; e=0; end;"


def _ar1_residual(lead, current, lag, shock):
    return current - 0.5 * lag - shock


@pytest.mark.parametrize("model", [read_mod(AR1), _ar1_residual], ids=["model", "function"])
def test_row_zero_is_date_one_for_every_array_length(model):
    options = dict(y_init=[0.0], y_end=[0.0])
    expected = 0.5 ** np.arange(10)
    with pytest.raises(ValueError, match="Pass exactly 10 rows"):
        solve_perfect_foresight(model, periods=10, shocks=np.eye(12, 1), **options)
    for rows in (10, 11, 13, 20):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            path = solve_perfect_foresight(model, periods=10, shocks=np.eye(rows, 1), **options).path
        np.testing.assert_allclose(path.iloc[:, 0], expected, atol=1e-12)


def test_padded_layout_is_accepted_only_with_zero_outer_rows_and_warns():
    model = read_mod(AR1)
    padded = np.zeros((12, 1))
    padded[1] = 1.0
    with pytest.warns(UserWarning, match="row 1 is date 1"):
        result = solve_perfect_foresight(model, periods=10, shocks=padded)
    np.testing.assert_allclose(result.path["x"], 0.5 ** np.arange(10), atol=1e-12)
    # A constant path means the same under both readings.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        constant = solve_perfect_foresight(model, periods=10, shocks=np.ones((12, 1)))
    np.testing.assert_allclose(constant.path["x"], 2.0 * (1.0 - 0.5 ** np.arange(1, 11)), atol=1e-12)


def test_ignored_nonzero_rows_warn_and_the_horizon_follows_the_array():
    model = read_mod(AR1)
    late = np.zeros((250, 1))
    late[150] = 1.0
    with pytest.warns(UserWarning, match="rows 100 to 249 are ignored"):
        solve_perfect_foresight(model, periods=100, shocks=late)
    for rows in (120, 250):
        shocks = np.zeros((rows, 1))
        shocks[rows - 2] = 1.0
        path = solve_perfect_foresight(model, shocks=shocks).path
        assert len(path) == rows
        np.testing.assert_allclose(path["x"].iloc[-3:], [0.0, 1.0, 0.5], atol=1e-12)
        assert len(load_mod(AR1).perfect_foresight(shocks=shocks).path) == rows
    # 102 rows used to mean 100 dates between two boundary rows.
    old = np.zeros((102, 1))
    old[1] = 1.0
    with pytest.warns(UserWarning, match="read as 102 dates"):
        path = solve_perfect_foresight(model, shocks=old).path
    np.testing.assert_allclose(path["x"].iloc[:3], [0.0, 1.0, 0.5], atol=1e-12)


# ---------------------------------------------------------------------------
# Labelled inputs
# ---------------------------------------------------------------------------
TWO_SHOCKS = """
    var x z; varexo e u;
    model; x = 0.5*x(-1) + e; z = 0.9*z(-1) + 2*u; end;
    initval; x=0; z=0; e=0; u=0; end;
"""


def _impulse(columns, rows=5):
    frame = pd.DataFrame(0.0, index=range(rows), columns=list(columns))
    frame.loc[0, "u"] = 1.0
    return frame


@pytest.mark.parametrize("shocks", [_impulse(["u", "e"]), _impulse(["e", "u"]), _impulse(["u"]),
                                    {"u": [1.0], "e": np.zeros(5)}, {"u": [1.0, 0.0, 0.0, 0.0, 0.0]}],
                         ids=["swapped", "ordered", "omitted", "short", "mapping"])
def test_named_shocks_reach_the_shock_they_name(shocks):
    model = read_mod(TWO_SHOCKS)
    boundaries = dict(y_init=np.zeros(2), y_end=np.zeros(2))
    calendar = ShockAnnouncement(1, shocks)
    paths = {
        "path": solve_perfect_foresight(model, periods=5, shocks=shocks, **boundaries).path,
        "transition": solve_transition(model, shocks=shocks, **boundaries).path,
        "announced": solve_announced_path(model, [calendar], **boundaries).path,
        "extended": extended_path(model, periods=5, horizon=10, shocks=shocks).path,
        "surprise": simulate_surprise_shocks(model, shocks, horizon=10, y_ss=np.zeros(2)).path,
        "method": load_mod(TWO_SHOCKS).simulate_surprise_shocks(shocks, horizon=10).path,
        "linear": load_mod(TWO_SHOCKS).simulate(periods=5, shocks=shocks, burn=0),
        "order 2": load_mod(TWO_SHOCKS).solve_second_order(np.eye(2)).simulate(5, shocks=shocks, burn=0),
    }
    for name, path in paths.items():
        np.testing.assert_allclose(path["x"], 0.0, atol=1e-10, err_msg=name)
        np.testing.assert_allclose(path["z"], 2.0 * 0.9 ** np.arange(5), atol=1e-10, err_msg=name)


def test_mapping_paths_are_completed_with_zeros_up_to_the_horizon():
    model = read_mod(TWO_SHOCKS)
    expected = 2.0 * 0.9 ** np.arange(6)
    direct = solve_perfect_foresight(model, periods=6, shocks={"u": [1.0]}).path
    rolled = extended_path(model, periods=6, horizon=10, shocks={"u": [1.0]}).path
    linear = load_mod(TWO_SHOCKS).simulate(periods=6, shocks={"u": [1.0]})
    np.testing.assert_allclose(linear["z"], expected, atol=1e-10)
    np.testing.assert_allclose(direct["z"], expected, atol=1e-10)
    np.testing.assert_allclose(rolled["z"], expected, atol=1e-10)
    with pytest.raises(ValueError, match="at least n_periods"):
        solve_perfect_foresight(model, periods=6, shocks=pd.DataFrame({"u": [1.0], "e": [0.0]}))


@pytest.mark.parametrize("shocks", [{"uu": np.eye(5, 1).ravel()}, _impulse(["e", "u"]).rename(columns={"u": "uu"}),
                                    _impulse(["e", "u"]).assign(extra=0.0)])
def test_unknown_shock_names_raise_everywhere(shocks):
    model = read_mod(TWO_SHOCKS)
    boundaries = dict(y_init=np.zeros(2), y_end=np.zeros(2))
    calls = [
        lambda: solve_perfect_foresight(model, periods=5, shocks=shocks, **boundaries),
        lambda: solve_transition(model, shocks=shocks, **boundaries),
        lambda: extended_path(model, periods=5, horizon=10, shocks=shocks),
        lambda: simulate_surprise_shocks(model, shocks, horizon=10, y_ss=np.zeros(2)),
        lambda: load_mod(TWO_SHOCKS).simulate_surprise_shocks(shocks, horizon=10),
        lambda: load_mod(TWO_SHOCKS).simulate(periods=5, shocks=shocks, burn=0),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="does not declare.*declared shocks: \\['e', 'u'\\]"):
            call()


def test_unnamed_shock_arrays_need_one_column_per_shock():
    model = read_mod(TWO_SHOCKS)
    for shocks in (np.zeros((5, 3)), np.zeros((5, 1)), np.zeros(5)):
        with pytest.raises(ValueError, match="one column per shock"):
            solve_perfect_foresight(model, periods=5, shocks=shocks)
        with pytest.raises(ValueError, match="one column per shock"):
            solve_transition(model, y_init=np.zeros(2), y_end=np.zeros(2), shocks=shocks)


def test_omitting_a_shock_with_a_nonzero_declared_value_raises():
    model = read_mod("""
        var x; varexo level e; model; x = 0.5*x(-1) + level + e; end;
        initval; x=2; level=1; e=0; end;
    """)
    with pytest.raises(ValueError, match="omits 'level', whose declared value is 1"):
        solve_perfect_foresight(model, periods=5, shocks={"e": np.zeros(5)})
    with pytest.raises(ValueError, match="omits 'level', whose declared value is 1"):
        solve_transition(model, y_init=[2.0], y_end=[2.0], shocks=pd.DataFrame({"e": np.zeros(5)}))
    with pytest.warns(UserWarning, match="initval gives {'level': 1.0}.*Pass their paths"):
        solve_perfect_foresight(model, periods=5)
    with pytest.raises(ValueError, match="ends before the last date for 'level'"):
        solve_perfect_foresight(model, periods=5, shocks={"level": [1.0, 1.0]})
    path = solve_perfect_foresight(model, periods=5, shocks={"e": np.zeros(5), "level": np.ones(5)}).path
    np.testing.assert_allclose(path["x"], 2.0, atol=1e-12)


def test_state_vectors_are_read_by_name():
    model = read_mod(TWO_SHOCKS)
    # x starts at 8 and halves, z starts at 1 and falls by a tenth.
    for start in (pd.Series({"z": 1.0, "x": 8.0}), {"z": 1.0, "x": 8.0}, [8.0, 1.0]):
        path = solve_perfect_foresight(model, y_init=start, y_end=np.zeros(2), periods=4,
                                       shocks=np.zeros((4, 2))).path
        np.testing.assert_allclose(path["x"], 8.0 * 0.5 ** np.arange(1, 5), atol=1e-12)
        np.testing.assert_allclose(path["z"], 0.9 ** np.arange(1, 5), atol=1e-12)
    with pytest.raises(ValueError, match="no value for \\['z'\\]"):
        solve_perfect_foresight(model, y_init={"x": 1.0}, periods=4, shocks=np.zeros((4, 2)))
    with pytest.raises(ValueError, match="does not declare"):
        solve_perfect_foresight(model, y_init={"x": 1.0, "z": 0.0, "w": 0.0}, periods=4, shocks=np.zeros((4, 2)))


def test_initial_state_of_linear_and_pruned_simulations_is_read_by_name():
    # x starts at 8 and halves, z starts at 1 and falls by a tenth.
    model = load_mod(TWO_SHOCKS)
    dates = np.arange(1, 5)
    expected = pd.DataFrame({"x": 8.0 * 0.5**dates, "z": 0.9**dates})
    second = model.solve_second_order(np.eye(2))
    positional = [{"x": 8.0, "z": 1.0}[name] for name in model.states]
    for start in (pd.Series({"z": 1.0, "x": 8.0}), {"z": 1.0, "x": 8.0}, positional):
        path = model.simulate(periods=4, shocks=np.zeros((4, 2)), initial_state=start)
        np.testing.assert_allclose(path[["x", "z"]], expected, atol=1e-12)
        # The pruned recursion carries the state into the response to a shock in u.
        response = second.girf("u", horizon=4, x0=start)
        np.testing.assert_allclose(response["z"].iloc[:3], 2.0 * 0.9 ** np.arange(3), atol=1e-12)
        response = model.solve_third_order(np.eye(2)).girf("u", horizon=4, x0=start)
        np.testing.assert_allclose(response["z"].iloc[:3], 2.0 * 0.9 ** np.arange(3), atol=1e-12)
        paths = second._pruned_path(np.zeros((4, 2)), 1.0, x0=start)[0]
        np.testing.assert_allclose(paths[:, list(second.state_names).index("x")], expected["x"], atol=1e-12)
    with pytest.raises(ValueError, match="initial_state has no value for \\['z'\\]"):
        model.simulate(periods=4, shocks=np.zeros((4, 2)), initial_state={"x": 8.0})
    with pytest.raises(ValueError, match="does not declare"):
        model.simulate(periods=4, shocks=np.zeros((4, 2)), initial_state={"x": 8.0, "z": 1.0, "w": 0.0})


def test_shock_decomposition_reads_the_initial_state_by_name():
    # Without shocks the whole path is the effect of the state before date 1.
    model = load_mod(TWO_SHOCKS)
    dates = np.arange(1, 9)
    data = pd.DataFrame({"x": 8.0 * 0.5**dates, "z": 0.9**dates})
    for start in (pd.Series({"z": 1.0, "x": 8.0}), {"x": 8.0, "z": 1.0}):
        decomposition = model.shock_decomposition(data, initial_state=start)
        for name in ("x", "z"):
            np.testing.assert_allclose(decomposition.to_frame(name)["initial_condition"], data[name], atol=1e-6)


@pytest.mark.parametrize("burn", [0, 7])
def test_short_shock_mappings_are_completed_in_pruned_simulations(burn):
    model = load_mod(TWO_SHOCKS)
    expected = 2.0 * 0.9 ** np.arange(5)
    for solution in (model.solve_second_order(np.eye(2)), model.solve_third_order(np.eye(2))):
        # Paths that cover the returned dates only leave nothing for a burn-in.
        path = solution.simulate(5, shocks={"u": [1.0]}, burn=burn)
        assert len(path["z"]) == 5
        np.testing.assert_allclose(path["z"], expected, atol=1e-12)
        whole = {"u": np.r_[1.0, np.zeros(burn + 4)]}
        path = solution.simulate(5, shocks=whole, burn=burn)
        np.testing.assert_allclose(path["z"], 2.0 * 0.9 ** np.arange(burn, burn + 5), atol=1e-12)
    states, _ = model.solve_second_order(np.eye(2)).simulate_raw(5, shocks={"u": [1.0]}, burn=burn)
    np.testing.assert_allclose(states[:, list(model.states).index("z")], expected, atol=1e-12)


def test_steady_state_solver_rejects_unknown_exogenous_names_and_reports_failure():
    model = read_mod(TWO_SHOCKS)
    with pytest.raises(ValueError, match="does not declare"):
        find_steady_state(model, exo_values={"uu": 1.0})
    np.testing.assert_allclose(find_steady_state(model, exo_values={"u": 1.0}), [0.0, 20.0], atol=1e-9)
    no_root = read_mod("var x; model; x = x + 1 + x^2; end; initval; x=0; end;")
    with pytest.warns(RuntimeWarning, match="no steady state was found"):
        find_steady_state(no_root)


def _occbin_regimes():
    """The zero-lower-bound model with a policy shock declared before demand."""
    def equations(rule):
        return lambda lead, curr, lag, e, p: [
            curr.y - lead.y + curr.r - lead.pi - curr.g,
            curr.pi - BETA * lead.pi - KAPPA * curr.y,
            rule(curr, e),
            curr.g - RHO * lag.g - e.eps_g,
        ]

    options = dict(variables=["y", "pi", "r", "g"], shocks=["eps_r", "eps_g"], params={},
                   steady_state=dict.fromkeys(["y", "pi", "r", "g"], 0.0))
    taylor = equations(lambda curr, e: curr.r - PHI_PI * curr.pi - PHI_Y * curr.y - e.eps_r)
    pegged = equations(lambda curr, e: curr.r - FLOOR)
    return (build_dynare(taylor, **options),
            build_dynare(pegged, check_steady_state=False, strict=False, **options))


def test_occbin_reads_named_shocks_and_reports_rows_after_the_horizon(zlb):
    reference, pegged = _occbin_regimes()
    constraint = OccBinConstraint("r", FLOOR, "<")
    row = {"eps_g": [-0.04], "eps_r": [0.0]}
    for shocks in (np.array([0.0, -0.04]), np.array([[0.0, -0.04]]), pd.DataFrame(row), {"eps_g": -0.04},
                   pd.Series({"eps_g": -0.04, "eps_r": 0.0}), pd.Series([0.0, -0.04])):
        result = solve_occbin(reference, pegged, constraint, shocks, horizon=T_ZLB)
        np.testing.assert_allclose(result.path[["y", "pi", "r"]], zlb, atol=1e-7)
    with pytest.raises(ValueError, match="does not declare"):
        solve_occbin(reference, pegged, constraint, {"eps_d": -0.04}, horizon=T_ZLB)
    late = np.zeros((T_ZLB, 2))
    late[0, 1], late[45, 0] = -0.04, 0.01
    with pytest.warns(UserWarning, match="shocks after date 40 are ignored"):
        solve_occbin(reference, pegged, constraint, late, horizon=40)


def test_differentiable_occbin_likelihood_reads_named_shocks(zlb):
    """Data generated by the demand shock have a Gaussian density with zero error."""
    from puremacro.dsge.estimate import _make_differentiable_occbin_neg_log_posterior

    reference, pegged = _occbin_regimes()
    data, sigma = zlb[["y", "pi"]].iloc[:20], 0.05
    exact = 20 * 2 * 0.5 * np.log(2.0 * np.pi * sigma**2)

    def objective(shocks):
        return _make_differentiable_occbin_neg_log_posterior(
            data, reference, OccBinConstraint("r", FLOOR, "<"), pegged, {}, [], None, ["y", "pi"], tau=1e-5,
            horizon=T_ZLB, sigma_meas=sigma, shock_sequence=shocks)(np.zeros(0))

    for shocks in ([[0.0, -0.04]], pd.DataFrame({"eps_g": [-0.04], "eps_r": [0.0]}), {"eps_g": [-0.04]}):
        np.testing.assert_allclose(objective(shocks), exact, rtol=1e-3)
    with pytest.raises(ValueError, match="does not declare"):
        objective({"eps_d": [-0.04]})


# ---------------------------------------------------------------------------
# Extended path
# ---------------------------------------------------------------------------
def test_rows_after_the_simulated_dates_do_not_move_the_result():
    model = load_mod("var z; varexo e; model; z = 0.9*z(-1) + e; end; initval; z=0; end;"
                     " shocks; var e; stderr 1; end;")
    shocks = 0.05 * np.eye(60, 1)
    expected = 0.05 * 0.9 ** np.arange(10)
    for rows in (10, 60):
        result = extended_path(model, periods=10, horizon=20, shocks=shocks[:rows])
        np.testing.assert_allclose(result.path["z"], expected, atol=1e-10)
        np.testing.assert_allclose(result.shocks["e"], shocks[:10, 0], atol=0)
    burned = extended_path(model, periods=10, burn=5, horizon=20, shocks=shocks[:15])
    np.testing.assert_allclose(burned.path["z"], 0.05 * 0.9 ** np.arange(5, 15), atol=1e-10)
    # The same ten values cover the returned dates in every container.
    for table in ({"e": shocks[:10, 0]}, {"e": [0.05]}, pd.DataFrame({"e": shocks[:10, 0]}), shocks[:10]):
        rolled = extended_path(model, periods=10, burn=5, horizon=20, shocks=table).path
        linear = model.simulate(periods=10, burn=5, shocks=table)
        np.testing.assert_allclose(rolled["z"], expected, atol=1e-10)
        np.testing.assert_allclose(linear["z"], expected, atol=1e-10)
    # A longer mapping path reaches into the burn-in and is completed for it.
    for simulated in (extended_path(model, periods=10, burn=5, horizon=20, shocks={"e": shocks[:12, 0]}).path,
                      model.simulate(periods=10, burn=5, shocks={"e": shocks[:12, 0]})):
        np.testing.assert_allclose(simulated["z"], 0.05 * 0.9 ** np.arange(5, 15), atol=1e-10)
    shocks[30] = 1.0
    with pytest.warns(UserWarning, match="rows 10 to 59 are ignored"):
        result = extended_path(model, periods=10, horizon=20, shocks=shocks)
    np.testing.assert_allclose(result.path["z"], expected, atol=1e-10)
    with pytest.raises(ValueError, match="10 rows \\(no burn-in\\) or 15 rows"):
        extended_path(model, periods=10, burn=5, horizon=20, shocks=np.zeros((12, 1)))


@pytest.mark.parametrize("order", [1, 2, -1, True, "banana"])
def test_extended_path_rejects_orders_it_does_not_compute(order):
    with pytest.raises(NotImplementedError, match="order=0 only"):
        extended_path(read_mod(AR1), periods=2, horizon=5, shocks=np.zeros((2, 1)), order=order)


def test_drawn_innovations_take_the_scale_given_for_each_shock():
    model = read_mod(TWO_SHOCKS)
    options = dict(periods=200, horizon=5, seed=3)
    # The documented generator, scaled here by hand.
    draws = np.random.default_rng(3).standard_normal((200, 2))
    for sigma, scale in ((np.array([0.1, 0.2]), [0.1, 0.2]), ({"u": 0.2}, [0.0, 0.2]), (0.3, [0.3, 0.3])):
        shocks = extended_path(model, sigma=sigma, **options).shocks
        np.testing.assert_allclose(shocks, draws * scale, atol=1e-15)
    correlated = extended_path(model, sigma=np.array([[0.04, 0.03], [0.03, 0.04]]), **options).shocks
    assert correlated.corr().iloc[0, 1] > 0.6       # population value 0.75
    with pytest.raises(ValueError, match="sigma names \\['uu'\\]"):
        extended_path(model, sigma={"uu": 0.2}, **options)


LEVELS = """
    var k c; varexo e;
    model; k = 2 + 0.6*k(-1) + e; c = 0.5*c(+1) + 0.1*k; end;
    {initval}
"""


@pytest.mark.parametrize("initval", ["", "initval; k=4; c=2; end;"])
def test_rolling_solvers_solve_for_an_undeclared_steady_state(initval):
    # k = 2/(1-0.6) = 5 and c = 0.1*k/(1-0.5) = 1.
    model = read_mod(LEVELS.format(initval=initval))
    assert model.steady_state is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rolled = extended_path(model, periods=5, horizon=30, shocks=np.zeros((5, 1)))
        surprise = simulate_surprise_shocks(model, np.zeros((5, 1)), horizon=30)
    for result in (rolled, surprise):
        assert result.converged
        np.testing.assert_allclose(result.path["k"], 5.0, atol=1e-8)
        np.testing.assert_allclose(result.path["c"], 1.0, atol=1e-8)


def test_extended_path_raises_without_a_steady_state():
    no_root = read_mod("var x; varexo e; model; x^2 = -1 + e; end; initval; x=1; e=0; end;")
    with pytest.warns(RuntimeWarning, match="no steady state"), pytest.raises(ValueError, match="pass y_ss"):
        extended_path(no_root, periods=2, horizon=5, shocks=np.zeros((2, 1)))

    def residual(lead, current, lag, shock):
        return current - 1.0 - 0.5 * lag - shock

    with pytest.raises(ValueError, match="needs y_ss"):
        extended_path(residual, periods=2, horizon=5, shocks=np.zeros((2, 1)), variable_names=["x"])
    path = extended_path(residual, periods=2, horizon=5, shocks=np.zeros((2, 1)), y_ss=[2.0]).path
    np.testing.assert_allclose(path, 2.0, atol=1e-10)
    with pytest.raises(ValueError, match="no value for \\['c'\\]"):
        extended_path(read_mod(LEVELS.format(initval="")), periods=2, shocks=np.zeros((2, 1)), y_ss={"k": 5.0})


# ---------------------------------------------------------------------------
# Terminal boundary
# ---------------------------------------------------------------------------
ALPHA, DISCOUNT = 0.36, 0.95


def _brock_mirman():
    return read_mod(f"""
        var c k; varexo a; parameters alpha beta; alpha={ALPHA}; beta={DISCOUNT};
        model;
        1/c = beta*(1/c(+1))*alpha*exp(a(+1))*k^(alpha-1);
        c + k = exp(a)*k(-1)^alpha;
        end;
        steady_state_model; k = (alpha*beta)^(1/(1-alpha)); c = k^alpha - k; end;
    """)


def _exact_capital(k0, productivity):
    """Log utility and full depreciation: k = alpha*beta*exp(a)*k(-1)^alpha."""
    path = []
    for a in productivity:
        k0 = ALPHA * DISCOUNT * np.exp(a) * k0**ALPHA
        path.append(k0)
    return np.array(path)


def test_old_steady_state_after_a_permanent_change_warns():
    model = _brock_mirman()
    names = list(model.variables)
    old, new = (pd.Series(model.steady(exo_values={"a": a}))[names] for a in (0.0, 0.1))
    shocks = np.full((50, 1), 0.1)
    exact = _exact_capital(old["k"], shocks.ravel())
    with pytest.warns(UserWarning, match="y_end is not a rest point.*check_terminal=False"):
        stale = solve_perfect_foresight(model, y_init=old, y_end=old, periods=50, shocks=shocks)
    assert np.max(np.abs(stale.path["k"] - exact)) > 0.01
    with pytest.warns(UserWarning, match="y_end is not a rest point.*horizon comparison does not detect"):
        solve_transition(model, y_init=old, y_end=old, shocks=shocks, horizon_tolerance=1e-6,
                         max_periods=200, shock_tail=[0.1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        right = solve_perfect_foresight(model, y_init=old, y_end=new, periods=50, shocks=shocks)
        literal = solve_perfect_foresight(model, y_init=old, y_end=old, periods=50, shocks=shocks,
                                          check_terminal=False)
        solve_transition(model, y_init=old, y_end=old, shocks=shocks, check_terminal=False)
    np.testing.assert_allclose(right.path["k"], exact, atol=1e-9)
    pd.testing.assert_frame_equal(literal.path, stale.path)


def test_terminal_check_is_silent_when_the_boundary_is_consistent_or_irrelevant():
    model = _brock_mirman()
    steady = np.array(list(model.steady().values()))
    rng = np.random.default_rng(0)
    temporary = np.r_[0.1, np.zeros(39)][:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for shocks in (temporary, rng.normal(0, 0.05, (40, 1)), 0.1 * 0.9 ** np.arange(40)[:, None]):
            solve_perfect_foresight(model, y_init=steady, y_end=steady, periods=40, shocks=shocks)
        # A rounded steady state is a steady state for this purpose.
        solve_perfect_foresight(model, y_init=steady, y_end=steady.round(5), periods=40, shocks=temporary)
        # Capital has no lead, so its terminal value never enters the equations.
        for share in (0.1, 0.5, 0.9, 2.0):
            end = steady * np.where(np.array(list(model.variables)) == "k", share, 1.0)
            path = solve_perfect_foresight(model, y_init=steady, y_end=end, periods=40, shocks=temporary).path
            np.testing.assert_allclose(path["k"], _exact_capital(steady[1], temporary.ravel()), atol=1e-9)
        # Without leads the boundary never enters the equations.
        solve_perfect_foresight(read_mod(AR1), y_init=[0.0], y_end=[7.0], periods=10,
                                shocks=np.ones((10, 1)))


def test_terminal_warning_measures_the_distance_to_the_steady_state():
    # Consumption leads, so a terminal value 10 percent too high moves the path. With
    # capital far away as well, the distance reported is still the true one.
    model = _brock_mirman()
    steady = pd.Series(model.steady())[list(model.variables)]
    end = steady.copy()
    end[["c", "k"]] *= [1.1, 0.5]
    with pytest.warns(UserWarning, match=f"'c' is about {0.1 * steady['c']:.3g} away from rest"):
        solve_perfect_foresight(model, y_init=steady, y_end=end, periods=20, shocks=np.zeros((20, 1)))


def test_terminal_warning_finds_a_steady_state_on_the_bound():
    # With d = -0.1 for good the rate stays at its floor, i = 0, so p = 0.5*p - 0.1 = -0.2,
    # while the rule alone would give p = -0.088 and a negative rate.
    model = read_mod("""
        var i p; varexo d;
        model; [mcp='i > 0'] i = 0.02 + 1.5*p; p = 0.5*p(+1) - 0.5*i + d; end;
        initval; i=0.02; p=0; end;
    """)
    problem = dict(y_init=[0.02, 0.0], periods=40, shocks=np.full((40, 1), -0.1), mcp=True)
    with pytest.warns(UserWarning, match="'p' is about 0.2 away from rest"):
        solve_perfect_foresight(model, y_end=[0.02, 0.0], **problem)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = solve_perfect_foresight(model, y_end=[0.0, -0.2], **problem).path
    np.testing.assert_allclose(path, np.tile([0.0, -0.2], (40, 1)), atol=1e-8)


def test_starting_values_used_as_boundaries_warn_and_name_the_remedy():
    model = read_mod(LEVELS.format(initval="initval; k=4; c=2; end;"))
    with pytest.warns(UserWarning, match="starting values but no steady state.*model.steady"):
        solve_perfect_foresight(model, periods=10, shocks=np.zeros((10, 1)))


# ---------------------------------------------------------------------------
# Dampening
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dampening", [1.0, 0.5, 0.1])
def test_dampening_limits_the_first_steps_only(dampening):
    model = _brock_mirman()
    steady = pd.Series(model.steady())[list(model.variables)]
    start = steady * np.where(steady.index == "k", 0.02, 1.0)
    result = solve_perfect_foresight(model, y_init=start, y_end=steady, periods=60, shocks=np.zeros((60, 1)),
                                     dampening=dampening)
    assert result.converged and result.iterations <= 20
    np.testing.assert_allclose(result.path["k"], _exact_capital(start["k"], np.zeros(60)), atol=1e-9)


# ---------------------------------------------------------------------------
# Exogenous variables with a level at rest
# ---------------------------------------------------------------------------
SPENDING = """
    var k c; varexo e g;
    model; k = 0.5*k(-1) + g + e; c = 0.9*c(+1) + 0.02*k; end;
    {block}
"""
SPENDING_BLOCKS = ["steady_state_model; k=2; c=0.4; end;", "initval; k=2; c=0.4; g=1; e=0; end;"]


def _spending(block):
    return read_mod(SPENDING.format(block=block))


@pytest.mark.parametrize("block", SPENDING_BLOCKS, ids=["declared", "initval"])
def test_surprise_plans_settle_at_the_steady_state_of_their_baseline(block):
    """With g=1 the steady state is k = 1/(1-0.5) = 2 and c = 0.02*k/(1-0.9) = 0.4."""
    model = _spending(block)
    for baseline in (np.array([[0.0, 1.0]]), {"g": [1.0]}, pd.DataFrame({"g": np.ones(100), "e": 0.0})):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = simulate_surprise_shocks(model, np.tile([0.0, 1.0], (4, 1)), baseline_shocks=baseline)
        np.testing.assert_allclose(result.path["k"], 2.0, atol=1e-9)
        np.testing.assert_allclose(result.path["c"], 0.4, atol=1e-9)
    # From g=1 to g=1.5 for good: k_t = 3 - 0.5^t, and c_t = 0.02*sum_j 0.9^j k_(t+j).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = simulate_surprise_shocks(model, np.tile([0.0, 1.5], (6, 1)), baseline_shocks=[[0.0, 1.5]])
    dates = np.arange(1, 7)
    np.testing.assert_allclose(result.path["k"], 3.0 - 0.5**dates, atol=1e-9)
    np.testing.assert_allclose(result.path["c"], 0.02 * (30.0 - 0.5**dates / 0.55), atol=1e-8)


@pytest.mark.parametrize("block", SPENDING_BLOCKS, ids=["declared", "initval"])
def test_expecting_zero_for_an_exogenous_level_warns(block):
    # Spending is 1 at every simulated date and expected to be 0 after each: k stays
    # at 2 and c_t = 0.02*sum_j 0.9^j * 2*0.5^j = 0.04/0.55.
    model = _spending(block)
    rows = np.tile([0.0, 1.0], (4, 1))
    with pytest.warns(UserWarning, match="baseline_shocks"):
        surprise = simulate_surprise_shocks(model, rows)
    with pytest.warns(UserWarning, match="extended_path expects"):
        rolled = extended_path(model, periods=4, shocks=rows)
    for result in (surprise, rolled):
        np.testing.assert_allclose(result.path["k"], 2.0, atol=1e-9)
        np.testing.assert_allclose(result.path["c"], 0.04 / 0.55, atol=1e-8)


@pytest.mark.parametrize("block", [
    "steady_state_model; k = (alpha*beta)^(1/(1-alpha)); c = k^alpha - k; end;",
    "initval; A=1; k=0.2; c=0.4; end;"], ids=["declared", "initval"])
def test_productivity_level_with_one_at_rest(block):
    """Log utility and full depreciation: k = alpha*beta*A*k(-1)^alpha at every date."""
    model = read_mod(f"""
        var c k; varexo A; parameters alpha beta; alpha={ALPHA}; beta={DISCOUNT};
        model; 1/c = beta*(1/c(+1))*alpha*A(+1)*k^(alpha-1); c + k = A*k(-1)^alpha; end;
        {{block}}
    """.replace("{block}", block))
    levels = np.array([1.05, 1.0, 0.97, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = simulate_surprise_shocks(model, levels, horizon=60, baseline_shocks=np.ones(60))
    rest = (ALPHA * DISCOUNT) ** (1 / (1 - ALPHA))
    np.testing.assert_allclose(result.path["k"], _exact_capital(rest, np.log(levels)), atol=1e-9)


# ---------------------------------------------------------------------------
# Horizon when periods is not given
# ---------------------------------------------------------------------------
def _demand_loadings():
    """y = a*g and pi = b*g solve the model without the bound (undetermined coefficients)."""
    system = [[1 - RHO + PHI_Y, PHI_PI - RHO], [-KAPPA, 1 - BETA * RHO]]
    return np.linalg.solve(system, [1.0, 0.0])


def test_short_shock_arrays_need_periods_and_mappings_are_completed():
    model, rest = _nk(), dict(y_init=np.zeros(4), y_end=np.zeros(4))
    linear = load_mod(AR1)
    for rows in (1, 3, 99):
        for table in (_demand_shock(T=rows), pd.DataFrame({"eps_g": _demand_shock(T=rows).ravel()})):
            with pytest.raises(ValueError, match=rf"must be at least n_periods \(100\).*periods={rows} "):
                solve_perfect_foresight(model, shocks=table, **rest)
        with pytest.raises(ValueError, match=rf"periods={rows} "):
            linear.perfect_foresight(shocks=np.zeros((rows, 1)))
    a, b = _demand_loadings()
    demand = -0.04 * RHO ** np.arange(100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = solve_perfect_foresight(model, shocks={"eps_g": [-0.04]}, **rest).path
        assert len(linear.perfect_foresight(shocks={"e": [1.0]}).path) == 100
    np.testing.assert_allclose(path["y"], a * demand, atol=1e-8)
    np.testing.assert_allclose(path["pi"], b * demand, atol=1e-8)
    assert len(solve_perfect_foresight(model, shocks={"eps_g": np.zeros(130)}, **rest).path) == 130


@pytest.mark.parametrize("shocks", [_demand_shock(T=1), _demand_shock(T=5), {"eps_g": [-0.04, 0.0, 0.0]}],
                         ids=["one row", "five rows", "mapping"])
def test_surprise_rows_are_the_simulated_dates_and_not_the_plan_length(shocks):
    model, rest = _nk(), dict(y_init=np.zeros(4), y_end=np.zeros(4))
    rows = len(shocks["eps_g"]) if isinstance(shocks, dict) else len(shocks)
    a, b = _demand_loadings()
    demand = -0.04 * RHO ** np.arange(rows)
    path = solve_perfect_foresight(model, shocks=shocks, surprise=True, **rest).path
    assert len(path) == rows
    np.testing.assert_allclose(path["y"], a * demand, atol=1e-8)
    np.testing.assert_allclose(path["pi"], b * demand, atol=1e-8)


# ---------------------------------------------------------------------------
# Tail of a refined horizon
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tail", [
    pd.Series({"u": 0.1, "e": 0.0}),
    {"u": 0.1},
    {"u": [0.1], "e": 0.0},
    pd.DataFrame({"u": [0.1], "e": [0.0]}),
    lambda old, new: pd.DataFrame({"u": np.full(new - old, 0.1), "e": 0.0}),
    lambda old, new: {"u": np.full(new - old, 0.1)},
    lambda old, new: np.tile([0.0, 0.1], (new - old, 1)),
    np.array([0.0, 0.1]),
], ids=["series", "omitted", "mapping", "frame", "callable frame", "callable mapping", "callable array", "array"])
@pytest.mark.parametrize("columns", [["e", "u"], ["u", "e"]], ids=["declared order", "swapped"])
def test_shock_tail_reaches_the_shock_it_names(columns, tail):
    # u = 0.1 for good: z_t = 0.2*(1 + 0.9 + ... + 0.9^(t-1)) = 2*(1 - 0.9^t), and x stays at 0.
    model = read_mod(TWO_SHOCKS)
    shocks = pd.DataFrame({"e": np.zeros(20), "u": np.full(20, 0.1)})[columns]
    with warnings.catch_warnings():
        # A tail without names next to swapped columns is the subject of the next test.
        warnings.simplefilter("ignore" if columns == ["u", "e"] else "error")
        result = solve_transition(model, y_init=np.zeros(2), y_end=np.zeros(2), shocks=shocks,
                                  horizon_tolerance=1e-9, max_periods=80, shock_tail=tail)
    assert result.reason == "horizon_accepted" and len(result.path) == 40
    np.testing.assert_allclose(result.path["x"], 0.0, atol=1e-10)
    np.testing.assert_allclose(result.path["z"], 2.0 * (1.0 - 0.9 ** np.arange(1, 41)), atol=1e-9)


def test_a_tail_without_names_warns_when_the_shocks_were_named_in_another_order():
    model = read_mod(TWO_SHOCKS)
    swapped = pd.DataFrame({"u": np.full(20, 0.1), "e": np.zeros(20)})
    problem = dict(y_init=np.zeros(2), y_end=np.zeros(2), horizon_tolerance=1e-9, max_periods=80)
    with pytest.warns(UserWarning, match=r"shock_tail has no shock names.*\['e', 'u'\].*\['u', 'e'\]"):
        solve_transition(model, shocks=swapped, shock_tail=[0.1, 0.0], **problem)
    with pytest.warns(UserWarning, match="shock_tail has no shock names"):
        solve_transition(model, shocks={"u": np.full(20, 0.1)}, shock_tail=0.1, **problem)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve_transition(model, shocks=swapped, shock_tail=0.0, **problem)
        solve_transition(model, shocks=swapped, shock_tail=swapped.iloc[-1], **problem)
    with pytest.raises(ValueError, match="does not declare"):
        solve_transition(model, shocks=swapped, shock_tail={"uu": 0.1}, **problem)
    with pytest.raises(ValueError, match="shock_tail must match each exogenous row"):
        solve_transition(model, shocks=swapped, shock_tail={"u": [0.1, 0.1, 0.1]}, **problem)
