"""Ordinary stationary models must solve whatever the units of their variables.

LAPACK refuses to reorder a generalised Schur form when a swap leaves an error above a
bound proportional to the entries it swaps. A pencil whose variables are measured in units
a few hundred apart can exceed that bound although its roots are well separated. The
references here are laws of motion known before the model is written, so no solver of the
package produces them.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from puremacro.dsge import load_mod, read_mod
from puremacro.dsge._qz import ordqz_sorted
from puremacro.dsge.klein import klein_solve

# A backward-looking model of five variables. One is white noise whose lag is used.
TRANSITION = np.array([
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.6, -0.5, 0.0, 0.6, -0.3],
    [0.5, 0.0, 0.0, 0.0, 0.0],
    [0.0, -0.7, 0.6, -0.8, 0.0],
    [-0.2, 0.2, 0.0, 0.0, -0.1],
])
IMPACT = np.array([[1.0, 0.0], [0.3, 0.0], [-0.1, 0.0], [0.2, -0.9], [0.0, 0.0]])
UNITS = np.array([1e-3, 1e-2, 1e2, 1e-1, 1e2])


def _mod_text(transition: np.ndarray, impact: np.ndarray) -> str:
    names = [f"v{i}" for i in range(len(transition))]
    rows = []
    for i, name in enumerate(names):
        terms = [f"({c!r})*{names[j]}(-1)" for j, c in enumerate(transition[i].tolist()) if c]
        terms += [f"({c!r})*e{k}" for k, c in enumerate(impact[i].tolist()) if c]
        rows.append(f"{name} = {' + '.join(terms) or '0'};")
    return (f"var {' '.join(names)}; varexo e0 e1; model(linear); {' '.join(rows)} end; "
            "shocks; var e0; stderr 1; var e1; stderr 1; end;")


def test_backward_model_in_mixed_units_solves_and_has_the_moments_of_its_law_of_motion():
    model = load_mod(_mod_text(TRANSITION * UNITS[:, None] / UNITS, IMPACT * UNITS[:, None]))

    variance = np.zeros((5, 5))
    response = IMPACT.copy()
    for _ in range(3000):
        variance += response @ response.T
        response = TRANSITION @ response
    names = list(model.variables)
    got = model.theoretical_moments().covariance.loc[names, names].to_numpy()
    np.testing.assert_allclose(got / np.outer(UNITS, UNITS), variance, atol=1e-10)


# A coefficient that is zero on paper and rounding in the file, 0.3 - 0.1 - 0.2, says nothing
# about units. Neither does a small coefficient between variables in comparable units.
SMALL = {
    "two": ("""var x z; varexo ex ez; parameters s; s = %s; model(linear);
        x = -0.5*x(-1) + ex; z = 0.5*z(-1) + s*x(-1) + ez; end;
        shocks; var ex; stderr 1; var ez; stderr 1; end;""",
            lambda s: [[-0.5, 0.0], [s, 0.5]], [2 / np.sqrt(3), 2 / np.sqrt(3)]),
    "three": ("""var x w z; varexo ex ew ez; parameters s; s = %s; model(linear);
        x = -0.8*x(-1) + ex; w = 0.7*x(-1) + ew; z = 0.8*w(-1) + 0.9*z(-1) + s*x(-1) + ez; end;
        shocks; var ex; stderr 1; var ew; stderr 1; var ez; stderr 1; end;""",
              # Dynare 7.2 prints 1.6667, 1.5366 and 3.0623.
              lambda s: [[-0.8, 0.0, 0.0], [0.7, 0.0, 0.0], [s, 0.8, 0.9]],
              [5 / 3, 1.5365907428821477, 3.0623424002668655]),
}


@pytest.mark.parametrize("size", ["0.3-0.1-0.2", *(f"1.234e-{k}" for k in range(4, 19))])
@pytest.mark.parametrize("name", SMALL)
def test_small_coefficient_leaves_the_other_rules_alone(name, size):
    text, law, deviations = SMALL[name]
    model = load_mod(text % size)
    order = list(model.variables)
    rule = model.decision_rules().ghx.loc[order].to_numpy()
    want = np.array(law(eval(size)))[:, [order.index(v) for v in model.states]]
    np.testing.assert_allclose(rule, want, rtol=1e-9, atol=1e-14)
    if eval(size) < 1e-6:
        moments = model.theoretical_moments().moments["Std.Dev."]
        np.testing.assert_allclose(moments.loc[order], deviations, rtol=1e-5)


def test_backward_models_with_rounding_level_coefficients():
    """The law of motion is written down, so the rules are known before the model is solved."""
    solved = 0
    for seed in range(400):
        rng = np.random.default_rng([seed, 5])
        n = int(rng.integers(2, 5))
        law = np.where(rng.random((n, n)) < 0.4, np.round(rng.uniform(-0.9, 0.9, (n, n)), 1), 0.0)
        if np.max(np.abs(np.linalg.eigvals(law))) > 0.97:
            continue
        written = np.where((law == 0) & (rng.random((n, n)) < 0.3), 0.3 - 0.1 - 0.2, law)
        states = np.flatnonzero(np.any(written != 0.0, axis=0))
        k = states.size
        a = np.zeros((n + k, n + k))
        b = np.zeros((n + k, n + k))
        b[:n, :k], b[:n, k:] = written[:, states], -np.eye(n)
        a[n:, :k], b[n:, k:] = np.eye(k), np.eye(n)[states]
        sol = klein_solve(a, b, n_pre=k, strict=True)
        np.testing.assert_allclose(sol.F, law[:, states], atol=1e-13, err_msg=str(seed))
        solved += 1
    assert solved > 200


def _factored(seed: int, largest_power: int):
    """Klein form of ``M (I - F L^-1)(I - T L) y_t = M R e_t`` in random units.

    The unique stable solution is ``y_t = T y_{t-1} + R e_t`` when T and F both have
    spectral radius below one. Returns the pencil, the known rules in those units, the
    units and whether each radius is below one.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 9))
    density = rng.uniform(0.2, 0.8)

    def sparse(rows: int, columns: int) -> np.ndarray:
        keep = rng.random((rows, columns)) < density
        return np.where(keep, np.round(rng.uniform(-0.9, 0.9, (rows, columns)), 1), 0.0)

    back, forward = sparse(n, n), sparse(n, n)
    for matrix in (back, forward):
        if rng.random() < 0.6:                 # white noise, or a variable nobody expects
            matrix[int(rng.integers(n))] = 0.0
        matrix[:, rng.random(n) < 0.3] = 0.0
    mix = np.eye(n) + np.triu(sparse(n, n), 1)
    impact = sparse(n, 2)
    radii = [float(np.max(np.abs(np.linalg.eigvals(m)))) for m in (back, forward)]

    units = 10.0 ** rng.integers(-largest_power, largest_power + 1, n)
    lead = -mix @ forward / units
    current = (mix + mix @ forward @ back) / units
    lag = -mix @ back / units
    states = np.flatnonzero(np.any(lag != 0.0, axis=0))
    k = states.size
    a, b = np.zeros((n + k, n + k)), np.zeros((n + k, n + k))
    a[:n, k:], b[:n, :k], b[:n, k:] = lead, -lag[:, states], -current
    a[n:, :k], b[n:, k:] = np.eye(k), np.eye(n)[states]
    c = np.vstack([mix @ impact, np.zeros((k, 2))])
    rules = back[:, states] * units[:, None] / units[states]
    return a, b, c, k, rules, impact * units[:, None], units, states, radii


@pytest.mark.parametrize("largest_power,atol", [(1, 1e-12), (2, 1e-12), (3, 1e-12), (6, 1e-12), (8, 1e-8)])
def test_solution_and_verdict_match_the_known_factorisation(largest_power, atol):
    solved = 0
    for seed in range(600):
        a, b, c, k, rules, impact, units, states, radii = _factored(seed, largest_power)
        if min(abs(r - 1.0) for r in radii) < 0.01 or min(radii) > 1.0:
            continue
        verdict = (1, 1) if max(radii) < 1.0 else (1, 0) if radii[0] < 1.0 else (0, 0)
        sol = klein_solve(a, b, n_pre=k, C=c)
        assert sol.eu == verdict, seed
        if verdict == (1, 1):
            solved += 1
            np.testing.assert_allclose(
                sol.F / units[:, None] * units[states], rules / units[:, None] * units[states],
                atol=atol, err_msg=str(seed))
            np.testing.assert_allclose(sol.L / units[:, None], impact / units[:, None],
                                       atol=atol, err_msg=str(seed))
            np.testing.assert_allclose(sol.G / units[states][:, None] * units[states],
                                       (rules / units[:, None] * units[states])[states],
                                       atol=atol, err_msg=str(seed))
    assert solved > 300


def test_units_1e16_apart_are_read_a_second_time():
    """A coefficient of 1e-16 is then a unit and not the rounding of a zero."""
    from puremacro.dsge import klein

    a, b, c, k, rules, impact, units, states, _ = _factored(2977, 8)
    with pytest.raises((np.linalg.LinAlgError, klein.KleinResidualError)):
        klein._solve_in_units(a, b, c, k, klein._largest_coefficient_scales(a, b),
                              strict=True, div=1 + 1e-8)
    sol = klein_solve(a, b, n_pre=k, C=c, strict=True)
    np.testing.assert_allclose(sol.F / units[:, None] * units[states],
                               rules / units[:, None] * units[states], atol=1e-6)


def test_balanced_pencil_keeps_its_arithmetic(monkeypatch):
    """A model in comparable units reaches LAPACK exactly as it was written."""
    from puremacro.dsge import klein

    seen = []

    def spy(a, b, *args, **kwargs):
        seen.append((a.copy(), b.copy()))
        return ordqz_sorted(a, b, *args, **kwargs)

    monkeypatch.setattr(klein, "ordqz_sorted", spy)
    a = np.array([[1.0, 0.0], [0.3, 0.99]])
    b = np.array([[0.9, 0.0], [0.02, 1.0]])
    klein_solve(a, b, n_pre=1, strict=True)
    klein_solve(a * [1.0, 1e4], b * [1.0, 1e4], n_pre=1, strict=True)
    np.testing.assert_array_equal(seen[0][0], a)
    np.testing.assert_array_equal(seen[0][1], b)
    assert np.abs(seen[1][1]).max() < 10.0


def test_real_reordering_that_lapack_refuses_is_retried_in_complex_arithmetic(monkeypatch):
    ordqz = scipy.linalg.ordqz

    def refuse_real(a, b, sort=None, output="real", **kwargs):
        if output == "real":
            raise ValueError("Reordering of (A, B) failed because the transformed matrix pair "
                             "(A, B) would be too far from generalized Schur form")
        return ordqz(a, b, sort=sort, output=output, **kwargs)

    monkeypatch.setattr(scipy.linalg, "ordqz", refuse_real)
    a, b = np.eye(2), np.array([[1.2, 0.4], [0.0, 0.5]])
    s, t, alpha, beta, q, z = ordqz_sorted(a, b, lambda x, y: abs(y) < abs(x))
    np.testing.assert_allclose(np.abs(beta / alpha), [0.5, 1.2], atol=1e-12)
    np.testing.assert_allclose(q @ s @ z.conj().T, a, atol=1e-12)
    np.testing.assert_allclose(q @ t @ z.conj().T, b, atol=1e-12)


def test_the_units_with_the_smaller_residual_are_chosen():
    # First-order conditions of a planner with three multipliers, in units up to 1e15 apart. Read
    # in its own units the rule is right, but it leaves a residual of 5e-9 of an equation.
    A, B, C = np.zeros((8, 8)), np.zeros((8, 8)), np.zeros((8, 1))
    A[[0, 2, 4], [3, 6, 7]] = -0.2, -0.38, -0.475
    A[[5, 6, 7], [0, 1, 2]] = 1.0
    B[0, [0, 3, 4]] = 0.4, -1.0, 1.0
    B[1, [1, 3, 5]] = 0.5, 1.0, -1.0
    B[2, [2, 3, 6, 7]] = 0.2 / 0.95, 1.0, -1.0, 1.0
    B[3, [4, 6]], B[4, 7] = [2.0, 1.0], -1.0
    B[[5, 6, 7], [3, 5, 6]] = 1.0
    C[0] = 1.0
    rows = np.array([1.0, 1.0, 1e-9, 1e6, 1e-9, 1e9, 1e9, 1.0])[:, None]
    cols = np.array([1e-9, 1e-9, 1.0, 1e-9, 1e6, 1e-9, 1.0, 1.0])
    first, second = klein_solve(A, B, 3, C), klein_solve(rows * A * cols, rows * B * cols, 3, rows * C)
    np.testing.assert_allclose(cols[:3, None] * second.G / cols[:3], first.G, atol=1e-12)
    np.testing.assert_allclose(cols[3:, None] * second.F / cols[:3], first.F, atol=1e-12)
    np.testing.assert_allclose(cols[3:, None] * second.L, first.L, atol=1e-12)
    assert max(first.residual, second.residual) < 1e-12
