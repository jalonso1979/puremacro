

# ---------------------------------------------------------------------------
# Regression tests for the gensys impact matrix (fixed after 1.9.0).
#
# `Impact` used to be computed as (Gamma0 - G Gamma1)^-1 Psi, which drops the
# Pi N term: it solves the system as if the expectation errors did not respond
# to the shocks, when responding to them is the entire content of the
# rational-expectations solution.
#
# gensys had two test files and neither could catch it.
# `tests/test_dsge_gensys_coverage.py` asserts shapes, dtypes, that `eu` is a
# tuple of length 2, and that each entry is in (0, 1) — nothing about the
# numbers. `tests/test_dsge/test_qz_fallback.py` asserts that the real and
# complex QZ paths return the SAME Impact, which is a self-consistency check:
# both paths run the same wrong formula, so it holds exactly as well when the
# formula is wrong. No fixture anywhere compared Impact against a model whose
# answer is known in closed form, which is the only check that can fail.
# ---------------------------------------------------------------------------
import numpy as np
import pytest

from puremacro.dsge.gensys import gensys
from puremacro.dsge.klein import klein_solve


def test_gensys_impact_matches_a_closed_form_solution():
    """x_t = rho x_{t-1} + eps ; y_t = a E_t y_{t+1} + c x_t.

    The unique stable solution is y_t = c/(1 - a rho) x_t, so from eps = 1 with
    x_{-1} = 0 the impact vector is [1, k, rho k] with k = c/(1 - a rho).
    The old expression returned [0.6032, -0.8547, -1.6802] against a truth of
    [1, 3.0769, 2.1538] — the wrong sign on y, and an x that did not even
    follow the AR(1) that defines it.
    """
    import numpy as np
    from puremacro.dsge.gensys import gensys

    rho, a, c = 0.7, 0.5, 2.0
    k = c / (1.0 - a * rho)
    truth = np.array([1.0, k, rho * k])

    # z = (x, y, xi) with xi_t = E_t y_{t+1}
    Gamma0 = np.array([[1.0, 0.0, 0.0], [-c, 1.0, -a], [0.0, 1.0, 0.0]])
    Gamma1 = np.array([[rho, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    Psi = np.array([[1.0], [0.0], [0.0]])
    Pi = np.array([[0.0], [0.0], [1.0]])

    sol = gensys(Gamma0, Gamma1, Psi, Pi)
    assert sol.eu == (1, 1)
    np.testing.assert_allclose(sol.Impact.ravel(), truth, atol=1e-10)

    # and the whole path, not just impact: z_h = G^h Impact
    z = sol.Impact[:, 0].copy()
    for h in range(6):
        np.testing.assert_allclose(
            z[:2], [rho ** h, k * rho ** h], atol=1e-10,
            err_msg=f"IRF departs from the closed form at horizon {h}",
        )
        z = sol.G @ z


def test_gensys_impact_on_a_purely_forward_looking_model():
    """y_t = a E_t y_{t+1} + eps_t has the unique stable solution y_t = eps_t.

    The simplest possible case, and the old code returned [0, -2] at a = 0.5:
    the variable did not respond to its own shock at all.
    """
    import numpy as np
    from puremacro.dsge.gensys import gensys

    a = 0.5
    sol = gensys(
        np.array([[1.0, -a], [1.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 1.0]]),
        np.array([[1.0], [0.0]]),
        np.array([[0.0], [1.0]]),
    )
    assert sol.eu == (1, 1)
    np.testing.assert_allclose(sol.Impact.ravel(), [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(sol.G, np.zeros((2, 2)), atol=1e-12)


def test_gensys_solves_a_model_with_no_unstable_roots():
    """A purely backward-looking model used to raise on an empty Z2 slice.

    `sv_Z2.max()` on the zero-column slice raised
    "zero-size array to reduction operation maximum", so gensys could not
    solve x_t = rho x_{t-1} + eps at all.
    """
    import numpy as np
    from puremacro.dsge.gensys import gensys

    sol = gensys(np.array([[1.0]]), np.array([[0.7]]),
                 np.array([[1.0]]), np.zeros((1, 0)))
    assert sol.eu == (1, 1)
    np.testing.assert_allclose(sol.G, [[0.7]], atol=1e-12)
    np.testing.assert_allclose(sol.Impact, [[1.0]], atol=1e-12)


# ---------------------------------------------------------------------------
# The decision rule itself (fixed after 2.4.0).
#
# `G` used to be computed as `Z1 inv(S11) T11 Z1^H`, which is Sims's rule
# composed with the ORTHOGONAL PROJECTOR onto span(Z1) — it drops the
# `[tmat T][:, n_stable:]` block. The two agree exactly on any z_{t-1} that
# already lies on the stable manifold, which is why every test in the package
# passed: `test_gensys_impact_matches_a_closed_form_solution` above seeds its
# iteration from `Impact`, `tests/test_dsge_gensys_coverage.py` never asserts a
# numeric G, and `validation/cases_dsge.py::_klein_gensys_cross` compares only
# eigenvalues — and the projected form has exactly the same spectrum.
#
# Off the manifold — which is the whole point of a state-transition matrix —
# it disagreed with Sims on 300/300 random determinate models, worst relative
# error 0.994, and did not satisfy the model's own equations.
# ---------------------------------------------------------------------------
def _ar1_euler_model():
    """x_t = rho x_{t-1} + eps ; y_t = a E_t y_{t+1} + c x_t, with z=(x,y,xi)."""
    import numpy as np

    rho, a, c = 0.7, 0.5, 2.0
    Gamma0 = np.array([[1.0, 0.0, 0.0], [-c, 1.0, -a], [0.0, 1.0, 0.0]])
    Gamma1 = np.array([[rho, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    Psi = np.array([[1.0], [0.0], [0.0]])
    Pi = np.array([[0.0], [0.0], [1.0]])
    return Gamma0, Gamma1, Psi, Pi, rho, a, c


def test_gensys_G_is_the_closed_form_decision_rule():
    """The unique stable solution is y_t = k x_t with k = c/(1 - a rho), and
    x is the only thing that carries state, so

        G = [[rho, 0, 0], [k rho, 0, 0], [k rho^2, 0, 0]]

    (row 2 is xi_t = E_t y_{t+1} = k x_{t+1} = k rho x_t = k rho^2 x_{t-1}).
    Nothing but x carries state, so columns 1 and 2 are exactly zero. The
    projected form returned
    [[0.1241, 0, 0.2674], [0.3820, 0, 0.8227], [0.2674, 0, 0.5759]] — an AR(1)
    coefficient of 0.124 on a process the model literally defines as 0.7, and
    a spurious dependence on xi_{t-1}.
    """
    import numpy as np
    from puremacro.dsge.gensys import gensys

    Gamma0, Gamma1, Psi, Pi, rho, a, c = _ar1_euler_model()
    k = c / (1.0 - a * rho)
    sol = gensys(Gamma0, Gamma1, Psi, Pi)
    assert sol.eu == (1, 1)
    truth = np.array([[rho, 0.0, 0.0],
                      [k * rho, 0.0, 0.0],
                      [k * rho ** 2, 0.0, 0.0]])
    np.testing.assert_allclose(sol.G, truth, atol=1e-12)


def test_gensys_G_satisfies_the_model_off_the_stable_manifold():
    """Model-free check, valid for any determinate model: for EVERY z_{t-1},

        Gamma0 (G z_{t-1}) - Gamma1 z_{t-1}  must lie in col(Pi)

    because the only thing the equations leave free is Pi eta_t. Seeding from
    `Impact` cannot detect a violation — that state is already on the stable
    manifold, where the projected and the true rule agree to 5e-15.
    """
    import numpy as np
    from puremacro.dsge.gensys import gensys

    Gamma0, Gamma1, Psi, Pi, *_ = _ar1_euler_model()
    sol = gensys(Gamma0, Gamma1, Psi, Pi)
    proj = Pi @ np.linalg.pinv(Pi)
    rng = np.random.default_rng(20260906)
    for _ in range(25):
        z = rng.standard_normal(3)
        target = Gamma0 @ (sol.G @ z) - Gamma1 @ z
        np.testing.assert_allclose(
            target - proj @ target, 0.0, atol=1e-12,
            err_msg="G must solve the model from an arbitrary state, not only "
                    "from one already on the stable manifold",
        )


# ---------------------------------------------------------------------------
# eu: indeterminacy and non-existence are different diagnoses.
# ---------------------------------------------------------------------------
def _nk_model(phi_pi):
    """Three-equation NK model in gensys form.

    z = (x, pi, i, v, E x, E pi); eta on the two expectations; v is the AR(1)
    monetary shock. Determinate iff the Taylor principle holds.
    """
    import numpy as np

    sigma, kappa, beta, rho_v = 1.0, 0.1, 0.99, 0.5
    n = 6
    ix, ipi, ii, iv, iEx, iEpi = range(n)
    G0 = np.zeros((n, n)); G1 = np.zeros((n, n))
    # IS:  x_t = E_t x_{t+1} - (1/sigma)(i_t - E_t pi_{t+1})
    G0[0, ix] = 1.0; G0[0, iEx] = -1.0
    G0[0, ii] = 1.0 / sigma; G0[0, iEpi] = -1.0 / sigma
    # NKPC: pi_t = beta E_t pi_{t+1} + kappa x_t
    G0[1, ipi] = 1.0; G0[1, iEpi] = -beta; G0[1, ix] = -kappa
    # Taylor: i_t = phi_pi pi_t + v_t
    G0[2, ii] = 1.0; G0[2, ipi] = -phi_pi; G0[2, iv] = -1.0
    # AR(1) shock
    G0[3, iv] = 1.0; G1[3, iv] = rho_v
    # expectation definitions: x_t = E_{t-1} x_t + eta_x
    G0[4, ix] = 1.0; G1[4, iEx] = 1.0
    G0[5, ipi] = 1.0; G1[5, iEpi] = 1.0
    Psi = np.zeros((n, 1)); Psi[3, 0] = 1.0
    Pi = np.zeros((n, 2)); Pi[4, 0] = 1.0; Pi[5, 1] = 1.0
    return G0, G1, Psi, Pi


def test_gensys_reports_indeterminacy_as_indeterminacy_not_non_existence():
    """A passive Taylor rule makes the NK model indeterminate — stable
    solutions exist, there is a continuum of them. The old code answered
    eu=(0, 0), "no stable solution", which is the opposite diagnosis and
    points a user at the opposite fix.
    """
    from puremacro.dsge.gensys import gensys

    assert gensys(*_nk_model(0.8)).eu == (1, 0)
    assert gensys(*_nk_model(1.5)).eu == (1, 1)


def test_gensys_solves_a_model_with_a_redundant_expectation_error():
    """Two identical columns in Pi describe the same expectation error twice.

    The model is unchanged and still determinate, but the root count
    n_eta == n_unstable now fails, and the pre-2.5.0 order-condition gate
    refused it outright with eu=(0, 0). Sims's rank tests see through the
    duplication: the answer is the single-column answer.
    """
    import numpy as np
    from puremacro.dsge.gensys import gensys

    Gamma0, Gamma1, Psi, Pi, rho, a, c = _ar1_euler_model()
    k = c / (1.0 - a * rho)
    sol = gensys(Gamma0, Gamma1, Psi, np.hstack([Pi, Pi]))
    assert sol.eu == (1, 1)
    np.testing.assert_allclose(sol.Impact.ravel(), [1.0, k, rho * k], atol=1e-10)


def test_gensys_reports_non_existence_when_Q2Pi_is_rank_deficient():
    """Two unstable roots and two Pi columns, but only ONE independent
    expectation-error direction.

    z1_t = 2 z1_{t-1} + eps + (eta1 + eta2)
    z2_t = 3 z2_{t-1} +       (eta1 + eta2)

    Both roots are explosive, so stability forces z == 0 from a zero initial
    state, which needs eta1 + eta2 = -eps from the first equation and
    eta1 + eta2 = 0 from the second. There is no solution. But the root count
    n_eta == n_unstable == 2 is satisfied, so the pre-2.5.0 order-condition
    gate set eu[0] = 1 — asserting existence — and blamed the failure on
    uniqueness, returning eu=(1, 0). Sims's existence test looks at whether
    Q2 Psi lies in col(Q2 Pi), which is the question that actually matters.
    """
    import numpy as np
    from puremacro.dsge.gensys import gensys

    sol = gensys(
        np.eye(2),
        np.diag([2.0, 3.0]),
        np.array([[1.0], [0.0]]),
        np.array([[1.0, 1.0], [1.0, 1.0]]),
    )
    assert sol.eu == (0, 0), (
        "Q2 Pi is rank 1 against 2 unstable roots and Q2 Psi is not in its "
        "column space, so no stable solution exists"
    )
    np.testing.assert_array_equal(sol.G, np.zeros((2, 2)))


def test_gensys_is_invariant_to_a_uniform_rescaling_of_the_system():
    """Multiplying (Gamma0, Gamma1, Psi, Pi) by s does not change the model.

    The stability count used to be taken from |beta/alpha| guarded by an
    ABSOLUTE |alpha| > 1e-12, while the pencil had been ordered by the
    relative |beta| < div|alpha|. At s = 1e-13 every |alpha| falls under the
    absolute floor, every eigenvalue is reported infinite, n_stable collapses
    to 0 and the solver refused a model it solves at s = 1.
    """
    import numpy as np
    from puremacro.dsge.gensys import gensys

    Gamma0, Gamma1, Psi, Pi, *_ = _ar1_euler_model()
    base = gensys(Gamma0, Gamma1, Psi, Pi)
    for s in (1e-14, 1e-13, 1e-8, 1.0, 1e8, 1e13):
        scaled = gensys(s * Gamma0, s * Gamma1, s * Psi, s * Pi)
        assert scaled.eu == base.eu, f"eu changed under a uniform rescale by {s:g}"
        np.testing.assert_allclose(scaled.G, base.G, atol=1e-10,
                                   err_msg=f"G changed under a rescale by {s:g}")
        np.testing.assert_allclose(scaled.Impact, base.Impact, atol=1e-10,
                                   err_msg=f"Impact changed under a rescale by {s:g}")


def test_gensys_refuses_a_singular_pencil():
    """z2 appears in no equation, so every value of it solves the model.

    Both alpha and beta vanish for that direction: det(Gamma0 - lambda Gamma1)
    is identically zero and there is no stable/unstable split to take. The old
    code answered eu=(1, 1) with a zero row for z2 — a plausible-looking
    number for a quantity the model does not determine.
    """
    import numpy as np
    import pytest
    from puremacro.dsge.gensys import gensys

    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        gensys(np.diag([1.0, 0.0]), np.diag([0.5, 0.0]),
               np.array([[1.0], [0.0]]), np.zeros((2, 0)))


# ---------------------------------------------------------------------------
# A shock to an explosive root, and equations in other units
# ---------------------------------------------------------------------------

def _known_model(seed: int, kind: str):
    """A model with a verdict known by construction, in Klein's form and in Sims's.

    States with roots ``down`` and jumps with roots ``up`` are written in mixed variables
    and mixed equations. The jumps ``y - K x`` have no stable path but zero, so
    ``y = K x`` plus the effect of the shocks when every root is where it should be.
    """
    rng = np.random.default_rng(seed)
    n_x, n_y, n_u = int(rng.integers(1, 4)), int(rng.integers(1, 4)), 2
    n = n_x + n_y
    down = rng.uniform(-0.9, 0.9, n_x)
    up = rng.uniform(1.2, 3.0, n_y) * rng.choice([-1.0, 1.0], n_y)
    c_x, c_y = rng.normal(size=(n_x, n_u)), rng.normal(size=(n_y, n_u))
    if kind != "unique":
        down[0], up[0] = 1.1 + rng.uniform(0.0, 0.5), rng.uniform(-0.9, 0.9)
    if kind == "indeterminate":
        c_x[0] = 0.0                                # nothing drives the explosive state
    P = np.eye(n_x) + 0.5 * rng.uniform(-1, 1, (n_x, n_x)) / n_x
    R = np.eye(n_y) + 0.5 * rng.uniform(-1, 1, (n_y, n_y)) / n_y
    K = rng.normal(size=(n_y, n_x))
    W = np.eye(n) + 0.7 * rng.uniform(-1, 1, (n, n)) / n
    V = np.block([[P, np.zeros((n_x, n_y))], [-R @ K, R]])
    A, B = W @ V, W @ np.diag(np.concatenate([down, up])) @ V
    C = W @ np.vstack([c_x, c_y])

    # z_t = (x_{t+1}, y_t, E_t y_{t+1})
    size = n + n_y
    g0, g1, pi = np.zeros((size, size)), np.zeros((size, size)), np.zeros((size, n_y))
    g0[:n] = np.hstack([A[:, :n_x], -B[:, n_x:], A[:, n_x:]])
    g1[:n, :n_x] = B[:, :n_x]
    g0[n:, n_x:n], g1[n:, n:], pi[n:] = np.eye(n_y), np.eye(n_y), np.eye(n_y)
    psi = np.vstack([C, np.zeros((n_y, n_u))])

    step = np.linalg.solve(P, down[:, None] * P)
    jump = np.linalg.solve(R, -c_y / up[:, None])
    rule = np.hstack([np.vstack([step, K, K @ step]), np.zeros((size, 2 * n_y))])
    impact = np.vstack([np.linalg.solve(P, c_x), jump, K @ np.linalg.solve(P, c_x)])
    return (A, B, C, n_x), (g0, g1, psi, pi), (rule, impact)


def test_gensys_refuses_a_shock_to_an_explosive_root():
    """x = 1.1 x(-1) + e and E y(+1) = 0.5 y, added in different proportions.

    One explosive root and one expectation error, but the error does not reach the root. It
    used to report ``eu = (1, 1)`` with coefficients of 1e16, because the rounding error of a
    zero has rank one when it is only compared with itself.
    """
    w = np.array([[1.0, 0.3], [0.2, 1.0]])
    b = w @ np.diag([1.1, 0.5])
    g0, g1 = np.zeros((3, 3)), np.zeros((3, 3))
    g0[:2] = np.column_stack([w[:, 0], -b[:, 1], w[:, 1]])
    g1[:2, 0] = b[:, 0]
    g0[2, 1] = g1[2, 2] = 1.0
    psi = np.array([[1.0], [0.2], [0.0]])
    pi = np.array([[0.0], [0.0], [1.0]])
    sol = gensys(g0, g1, psi, pi)
    assert sol.eu == (0, 0)
    assert not sol.G.any() and not sol.Impact.any()
    assert gensys(g0, g1, 0.0 * psi, pi).eu == (1, 0)          # without the shock: sunspots


@pytest.mark.parametrize("kind, eu", [("unique", (1, 1)), ("explosive", (0, 0)), ("indeterminate", (1, 0))])
def test_gensys_verdict_and_rule_on_random_models_in_any_units(kind, eu):
    for seed in range(150):
        (a, b, c, n_x), (g0, g1, psi, pi), (rule, impact) = _known_model(seed, kind)
        assert klein_solve(a, b, n_x, C=c).eu == eu, seed
        rng = np.random.default_rng(1000 + seed)
        for spread in (0, 6):
            row, col = (10.0 ** rng.uniform(-spread, spread, len(g0)) for _ in range(2))
            shock, error = 10.0 ** rng.uniform(-spread, spread, 2), 10.0 ** rng.uniform(-spread, spread, pi.shape[1])
            sol = gensys(row[:, None] * g0 / col, row[:, None] * g1 / col,
                         row[:, None] * psi * shock, row[:, None] * pi * error)
            assert sol.eu == eu, (seed, spread)
            if eu == (1, 1):
                np.testing.assert_allclose(sol.G / col[:, None] * col, rule, atol=1e-9, err_msg=str(seed))
                np.testing.assert_allclose(sol.Impact / col[:, None] / shock, impact, atol=1e-9, err_msg=str(seed))


def _sims_form(lead, now, lag, shock):
    """Sims's form of ``lead E y(+1) + now y + lag y(-1) + shock e = 0`` with z = (y, E y(+1))."""
    n = len(now)
    ahead = np.flatnonzero(np.any(lead != 0.0, axis=0))
    f = len(ahead)
    g0, g1 = np.zeros((n + f, n + f)), np.zeros((n + f, n + f))
    g0[:n], g1[:n, :n] = np.hstack([now, lead[:, ahead]]), -lag
    g0[n + np.arange(f), ahead] = 1.0
    g1[n:, n:] = np.eye(f)
    return g0, g1, np.vstack([-shock, np.zeros((f, shock.shape[1]))]), np.vstack([np.zeros((n, f)), np.eye(f)])


@pytest.mark.parametrize("units", [(1.0, 1.0), (1e3, 1e-3), (1e6, 1.0), (1e7, 1.0), (1e5, 1e-5), (1e-6, 1e6)])
def test_gensys_two_expected_values_in_very_different_units(units):
    # x = 0.5 E x(+1) + 0.4 E z(+1) + e and z = 0.3 E x(+1) + 0.5 E z(+1) + e: both react by one.
    # 7.1.1 answered 0.5 for z in units 1e6 apart, and "not unique" for 1e3 and 1e-3.
    u = np.array(units)
    lead = -np.array([[0.5, 0.4], [0.3, 0.5]])
    for row in (np.ones(2), u):
        sol = gensys(*_sims_form(row[:, None] * lead / u, np.diag(row / u), np.zeros((2, 2)), -row[:, None]))
        assert sol.eu == (1, 1)
        np.testing.assert_allclose(sol.Impact.ravel() / np.r_[u, u], [1.0, 1.0, 0.0, 0.0], atol=1e-8)


def test_gensys_accepts_a_small_unique_model_in_mixed_units():
    # y1 = 0.1 y2(-1) - 0.2 e1 - 0.9 e2 and y2 = 0.1 e1 - 0.6 e2, with y1 in units of 1e-4 and y2
    # of 1e4, solved with equations that hold expected values. It was reported as (0, 0).
    sol = gensys(*_sims_form(
        np.array([[1e-9, 0.6], [-0.2, 0.0]]), np.array([[-1e-8, 0.49], [0.0, -9.8e7]]),
        np.array([[0.0, 0.1], [0.0, 0.0]]), np.array([[-2.5e-5, -6e-5], [1e3, -6e3]]),
    ))
    assert sol.eu == (1, 1)
    np.testing.assert_allclose(sol.Impact[:2] / [[1e4], [1e-4]], [[-0.2, -0.9], [0.1, -0.6]], atol=1e-8)


def _factored_model(seed: int, spread: int):
    """``M (I - F L^-1) (I - T L) y = M R e`` with sparse matrices, in units up to ``10**spread``.

    The roots of ``T`` drive the past and those of ``F`` the expected future, so the verdict is
    known: unique if all are stable, not unique if only those of ``F`` are explosive, and without a
    solution if a shock reaches an explosive root of ``T``. Returns ``None`` if both have one.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 9))
    p = rng.uniform(0.2, 0.8)

    def sparse(columns: int) -> np.ndarray:
        return np.where(rng.random((n, columns)) < p, np.round(rng.uniform(-0.9, 0.9, (n, columns)), 1), 0.0)

    T, F, R = sparse(n), sparse(n), sparse(2)
    for x in (T, F):
        if rng.random() < 0.5:
            x[int(rng.integers(n))] = 0.0
    M = np.eye(n) + 0.3 * sparse(n)
    roots, left = np.linalg.eig(T.T)
    past, ahead = np.abs(roots).max(), np.abs(np.linalg.eigvals(F)).max()
    if min(abs(past - 1), abs(ahead - 1)) < 0.01 or min(past, ahead) > 1 or np.linalg.cond(M) > 100:
        return None
    if past > 1:
        reached = np.abs(left[:, np.abs(roots) > 1].T @ R).max()
        if reached < 1e-3:
            return None
        eu = (0, 0)
    else:
        eu = (1, 1) if ahead < 1 else (1, 0)
    unit, row = (10.0 ** rng.integers(-spread, spread + 1, n) for _ in range(2))
    k = row[:, None] / unit
    return (-M @ F * k, (M + M @ F @ T) * k, -M @ T * k, -M @ R * row[:, None]), (T, R, unit), eu


@pytest.mark.parametrize("spread", [0, 3, 4, 5])
def test_gensys_verdict_on_sparse_models_in_any_units(spread):
    # From 1e4 in both directions it called one unique model in a hundred not unique or without
    # a solution, because one tolerance decided what counts as zero in any units.
    seen = {(1, 1): 0, (1, 0): 0, (0, 0): 0}
    for seed in range(1500):
        model = _factored_model(seed, spread)
        if model is None:
            continue
        equations, (T, R, unit), eu = model
        g0, g1, psi, pi = _sims_form(*equations)
        seen[eu] += 1
        sol = gensys(g0, g1, psi, pi)
        assert sol.eu == eu, seed
        if spread < 5:
            # The same expectation errors, written as combinations of one more error than needed.
            mixed = np.random.default_rng(seed).normal(size=(pi.shape[1], pi.shape[1] + 1))
            assert gensys(g0, g1, psi, pi @ mixed).eu == eu, seed
        if eu == (1, 1):
            z, y = sol.Impact, R
            for _ in range(5):
                np.testing.assert_allclose(z[:len(unit)] / unit[:, None], y, atol=1e-5, err_msg=str(seed))
                z, y = sol.G @ z, T @ y
    assert min(seen.values()) > 40, seen
