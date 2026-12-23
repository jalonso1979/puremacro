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

from puremacro.dsge import load_mod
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


@pytest.mark.parametrize("largest_power", [1, 2, 3])
def test_solution_and_verdict_match_the_known_factorisation(largest_power):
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
                atol=1e-10, err_msg=str(seed))
            np.testing.assert_allclose(sol.L / units[:, None], impact / units[:, None],
                                       atol=1e-10, err_msg=str(seed))
            np.testing.assert_allclose(sol.G / units[states][:, None] * units[states],
                                       (rules / units[:, None] * units[states])[states],
                                       atol=1e-10, err_msg=str(seed))
    assert solved > 300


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
