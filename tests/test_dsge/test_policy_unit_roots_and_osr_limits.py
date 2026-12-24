"""Losses in models with a price level, and simple rules without a finite optimum.

References: the closed forms of the New Keynesian model with an AR(1) cost-push shock
(discretion: Clarida, Gali and Gertler 1999, section 3; commitment: Gali 2015, section
5.2.2), and a loss function of the rule coefficients written here with undetermined
coefficients and minimised with L-BFGS-B.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.optimize

from puremacro.dsge.dynare import load_mod
from puremacro.dsge.klein import BlanchardKahnError
from puremacro.dsge.policy import (
    _model_variances, _stationary_covariance, discretionary_policy, lq_commitment, osr,
)
from puremacro.dsge.ramsey import ramsey_model

BETA, KAPPA, LAM, RHO, SD = 0.99, 0.15, 0.25, 0.5, 0.1
WEIGHTS = {"pi": 1.0, "x": LAM}
A = LAM / (LAM * (1 + BETA) + KAPPA**2)
DELTA = (1 - np.sqrt(1 - 4 * BETA * A**2)) / (2 * A * BETA)


def _nk(extra_var="", extra_eq="", rule="i = fpi*pi + fx*x;", demand=False):
    names = f"pi x u i g {extra_var}".split()
    return load_mod(f"""
    var pi x u i g {extra_var}; varexo e eg; parameters bet kappa rho rg fpi fx;
    bet = {BETA}; kappa = {KAPPA}; rho = {RHO}; rg = 0.8; fpi = 1.5; fx = 0.5;
    model(linear);
      pi = bet*pi(+1) + kappa*x + u;
      x = x(+1) - (i - pi(+1)) + g;
      u = rho*u(-1) + e;
      g = rg*g(-1) + eg;
      {rule}
      {extra_eq}
    end;
    shocks; var e; stderr {SD}; var eg; stderr {0.2 if demand else 0.0}; end;
    """, steady_state=dict.fromkeys(names, 0.0))


@pytest.fixture(scope="module")
def price_level_model():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # load_mod reports the unit root of p
        return _nk("p", "p = p(-1) + pi;")


def _discretion_loss():
    q = 1.0 / (KAPPA**2 + LAM * (1 - BETA * RHO))
    return (LAM**2 + LAM * KAPPA**2) * q**2 * SD**2 / (1 - RHO**2)


def _commitment_moments():
    """Var(p), Var(pi) and Var(x) for p = d*p(-1) + b*u, pi = p - p(-1), x = -(kappa/lam)*p."""
    b = DELTA / (1 - DELTA * BETA * RHO)
    var_u = SD**2 / (1 - RHO**2)
    cov_pu = b * var_u / (1 - DELTA * RHO)                    # E[p_t u_t]
    var_p = (b**2 * var_u + 2 * DELTA * b * RHO * cov_pu) / (1 - DELTA**2)
    autocov_p = DELTA * var_p + b * RHO * cov_pu              # E[p_t p_{t-1}]
    return var_p, 2 * (var_p - autocov_p), (KAPPA / LAM) ** 2 * var_p


def test_price_level_leaves_the_losses_of_both_regimes_unchanged(price_level_model):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        disc = discretionary_policy(price_level_model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
        comm = lq_commitment(price_level_model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
    assert not [w for w in caught if "loss" in str(w.message)]
    _, var_pi, var_x = _commitment_moments()
    assert disc.loss == pytest.approx(_discretion_loss(), rel=1e-7)
    assert comm.loss == pytest.approx(var_pi + LAM * var_x, rel=1e-9)
    assert disc.stabilization_bias == pytest.approx(_discretion_loss() - var_pi - LAM * var_x, rel=1e-6)


def test_price_level_is_stationary_under_commitment_only(price_level_model):
    comm = lq_commitment(price_level_model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
    # Under commitment shocks never excite the unit root of p (Gali 2015: the price level returns).
    var_p, var_pi, _ = _commitment_moments()
    variances = _model_variances(comm.linear_model)
    assert variances["p"] == pytest.approx(var_p, rel=1e-8)
    assert variances["pi"] == pytest.approx(var_pi, rel=1e-8)
    disc = discretionary_policy(price_level_model, ["pi", "x"], WEIGHTS, "i", beta=BETA)
    assert np.isnan(_model_variances(disc.linear_model)["p"])


def test_weight_on_a_variable_with_a_unit_root_is_still_nan_and_warns(price_level_model):
    with pytest.warns(RuntimeWarning, match="depend on that root.*unconditional loss is NaN"):
        disc = discretionary_policy(price_level_model, ["pi", "x", "p"],
                                    {"pi": 1.0, "x": LAM, "p": 0.0}, "i", beta=BETA)
        assert np.isfinite(disc.loss)  # a zero weight does not involve the price level
        random_walk = _nk("w", "w = w(-1) + e;")
        assert np.isnan(discretionary_policy(random_walk, ["pi", "w"], {"pi": 1.0, "w": 0.1}, "i", beta=BETA).loss)


def test_stationary_part_of_a_cointegrated_pair():
    # y1 and y2 share a random walk; y1 - y2 is an AR(1) with coefficient 0.6 and variance s^2/(1 - 0.36).
    G = np.array([[1.0, 0.0], [0.0, 0.6]])
    N = np.array([[1.0, 0.3], [0.0, 0.5]])
    M = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    cov = _stationary_covariance(G, N, M @ G, M @ N, np.eye(2))
    assert np.isnan(cov[0, 0]) and np.isnan(cov[1, 1]) and np.isnan(cov[0, 2])
    assert cov[2, 2] == pytest.approx(0.25 / (1 - 0.36), rel=1e-12)


def test_repeated_unit_root_leaves_the_losses_unchanged():
    # p = p(-1) + pi and pp = pp(-1) + p share a double root at one, which rounding splits by about
    # 1e-8. Neither variable is in the loss, so every loss equals that of the model without them.
    # On some processors the split exceeds the default threshold, and the message of the solver then
    # gives the one used here (test_a_repeated_unit_root_is_solved_or_names_the_option).
    def hybrid(extra_var="", extra_eq="", **options):
        names = f"pi x u i g {extra_var}".split()
        return load_mod(f"""
        var pi x u i g {extra_var}; varexo e eg; parameters bet kappa; bet = 0.99; kappa = 0.05;
        model(linear);
          pi = 0.2*pi(-1) + 0.79*pi(+1) + kappa*x + u;
          x = 0.5*x(-1) + 0.5*x(+1) - 0.3*(i - pi(+1)) + g;
          u = 0.3*u(-1) + e;
          g = 0.6*g(-1) + eg;
          i = 0.7*i(-1) + 0.3*(1.5*pi + 0.5*x);
          {extra_eq}
        end;
        shocks; var e; stderr 0.1; var eg; stderr 0.2; end;
        """, steady_state=dict.fromkeys(names, 0.0), **options)

    weights = {"pi": 1.0, "x": 0.25, "i": 0.1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = hybrid("p pp", "p = p(-1) + pi; pp = pp(-1) + p;", qz_criterium=1.000001)
        tracked = discretionary_policy(model, list(weights), weights, "i", beta=BETA)
    plain = discretionary_policy(hybrid(), list(weights), weights, "i", beta=BETA)
    assert tracked.loss == pytest.approx(plain.loss, rel=1e-9)
    assert tracked.commitment_result.loss == pytest.approx(plain.commitment_result.loss, rel=1e-8)
    assert tracked.commitment_result.conditional_loss == pytest.approx(
        plain.commitment_result.conditional_loss, rel=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ramsey = ramsey_model(model, "pi^2 + 0.25*x^2 + 0.1*i^2", BETA, "i", strict=True)
    commitment = plain.commitment_result.linear_model.irf("e", horizon=8)
    for name in weights:
        np.testing.assert_allclose(ramsey.augmented_model.irf("e", horizon=8)[name], commitment[name], atol=1e-9)


def test_a_repeated_unit_root_is_solved_or_names_the_option():
    text = """
    var x p pp; varexo e; model(linear); x = 0.5*x(-1) + e; p = p(-1) + x; pp = pp(-1) + p; end;
    shocks; var e; stderr 1; end;"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chosen = load_mod(text, qz_criterium=1.000001).irf("e", horizon=4)
        try:
            default = load_mod(text).irf("e", horizon=4)
        except BlanchardKahnError as error:
            assert "pass qz_criterium=1.000001" in str(error)
        else:
            np.testing.assert_allclose(default[["x", "p", "pp"]], chosen[["x", "p", "pp"]], rtol=1e-7)
    np.testing.assert_allclose(chosen["p"].iloc[:4], [1.0, 1.5, 1.75, 1.875], rtol=1e-7)
    np.testing.assert_allclose(chosen["pp"].iloc[:4], [1.0, 2.5, 4.25, 6.125], rtol=1e-7)


def test_stationary_part_next_to_a_repeated_unit_root():
    # w = Q^{-1} x has two AR(1) elements, whose covariance is a known geometric sum, and an I(2) pair.
    ar = np.array([[0.7, 0.1], [0.0, 0.4]])
    shock = np.array([[1.0, 0.2], [0.3, 0.8]])
    reference = sum(np.linalg.matrix_power(ar, j) @ shock @ shock.T @ np.linalg.matrix_power(ar, j).T
                    for j in range(200))
    rng = np.random.default_rng(3)
    for _ in range(40):
        G = np.block([[ar, np.zeros((2, 2))], [rng.normal(size=(2, 2)), np.array([[1.0, 1.0], [0.0, 1.0]])]])
        N = np.vstack([shock, rng.normal(size=(2, 2))])
        Q = rng.normal(size=(4, 4)) + 3.0 * np.eye(4)
        inverse = np.linalg.inv(Q)
        loadings = np.vstack([inverse[:2], np.eye(4)])
        cov = _stationary_covariance(Q @ G @ inverse, Q @ N, loadings, np.zeros((6, 2)), np.eye(2))
        np.testing.assert_allclose(cov[:2, :2], reference, rtol=1e-6)
        assert np.all(np.isnan(np.diag(cov)[2:]))


# ---------------------------------------------------------------------------
# Optimal simple rules
# ---------------------------------------------------------------------------

def _rule_loss(coefficients, i_weight):
    """Loss of i = fpi*pi + fx*x: responses to u and g by undetermined coefficients."""
    fpi, fx = coefficients
    total = 0.0
    for rho, sd, load in ((RHO, SD, (1.0, 0.0)), (0.8, 0.2, (0.0, 1.0))):
        pi, x = np.linalg.solve([[1 - BETA * rho, -KAPPA], [fpi - rho, 1 - rho + fx]], load)
        total += (pi**2 + LAM * x**2 + i_weight * (fpi * pi + fx * x) ** 2) * sd**2 / (1 - rho**2)
    return total


@pytest.mark.parametrize("i_weight", [0.0, 0.1])
@pytest.mark.parametrize("optimizer", ["Nelder-Mead", "Powell"])
def test_rule_whose_loss_keeps_falling_is_not_reported_as_converged(i_weight, optimizer):
    model = _nk(demand=True)
    weights = {"pi": 1.0, "x": LAM, **({"i": i_weight} if i_weight else {})}
    with pytest.warns(RuntimeWarning, match=r"no finite optimum.*Set bounds="):
        best = osr(model, ["fpi", "fx"], weights, optimizer=optimizer)
    assert not best.converged
    assert best.message.startswith("No finite optimum")
    # Independent evidence that no finite optimum exists: widening the box always lowers the minimum,
    # with the reaction to inflation on its upper limit.
    minima = []
    for limit in (20.0, 200.0, 2000.0):
        box = scipy.optimize.minimize_scalar(lambda fx: _rule_loss((limit, fx), i_weight), bounds=(0.0, 2 * limit),
                                             method="bounded", options={"xatol": 1e-9 * limit})
        minima.append(box.fun)
        assert _rule_loss((0.9 * limit, 0.9 * box.x), i_weight) > box.fun
    assert minima[0] > minima[1] > minima[2]
    assert best.loss_opt == pytest.approx(minima[-1], rel=1e-4)


def test_bounded_and_interior_optima_are_converged():
    # Nelder-Mead used to stop at the corner (20, 20), which is not the optimum of this box.
    model = _nk(demand=True)
    weights = {"pi": 1.0, "x": LAM, "i": 0.1}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        best = osr(model, ["fpi", "fx"], weights, bounds={"fpi": (1.01, 20.0), "fx": (0.0, 20.0)})
        # A heavy weight on the interest rate gives an interior optimum in one coefficient.
        single = osr(model, ["fpi"], {"pi": 1.0, "x": LAM, "i": 5.0})
    reference = scipy.optimize.minimize(_rule_loss, [1.5, 0.5], args=(0.1,), method="L-BFGS-B",
                                        bounds=[(1.01, 20), (0, 20)], options={"ftol": 1e-15, "gtol": 1e-12})
    assert best.converged
    assert best.loss_opt == pytest.approx(reference.fun, rel=1e-9)
    assert [best.optimal_params[k] for k in ("fpi", "fx")] == pytest.approx(reference.x, rel=1e-4)
    scalar = scipy.optimize.minimize_scalar(lambda f: _rule_loss((f, 0.5), 5.0), bounds=(1.0, 50.0),
                                            method="bounded", options={"xatol": 1e-10})
    assert single.converged
    assert single.optimal_params["fpi"] == pytest.approx(scalar.x, rel=1e-6)


@pytest.mark.parametrize("limits, message", [
    ({"maxiter": 2}, "iterations"),
    ({"maxiter": 3}, "iterations"),
    ({"options": {"maxfev": 5}}, "evaluations"),
    ({"optimizer": "Powell", "maxiter": 1}, "iterations"),
])
def test_truncated_search_does_not_claim_that_no_optimum_exists(limits, message):
    # This rule has an interior optimum (see the reference in the test above); the search is cut short.
    model = _nk(demand=True)
    weights = {"pi": 1.0, "x": LAM, "i": 5.0}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        best = osr(model, ["fpi"], weights, **limits)
    assert not best.converged
    assert "Maximum number" in best.message and message in best.message
    assert not [w for w in caught if "optimum" in str(w.message)]


@pytest.mark.parametrize("tolerance", [0.05, 0.3, 1.0])
def test_loose_tolerances_do_not_claim_that_no_optimum_exists(tolerance):
    # The optimizer stops early and reports success; the loss is still falling at twice the distance.
    model = _nk(demand=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        best = osr(model, ["fpi"], {"pi": 1.0, "x": LAM, "i": 5.0}, xatol=tolerance, fatol=10.0)
    assert best.converged
    assert 1.5 <= best.optimal_params["fpi"] <= 5.0


def test_truncated_search_towards_a_distant_optimum_is_not_called_unbounded():
    # Targeting rule x = -phi*pi with a cost-push shock: the optimum phi = kappa/(lam*(1 - beta*rho)) is
    # finite but 2e4 times the starting value.
    lam = 1e-5
    model = load_mod(f"""
    var pi x u; varexo e; parameters bet kappa rho phi;
    bet = {BETA}; kappa = {KAPPA}; rho = {RHO}; phi = 1;
    model(linear); pi = bet*pi(+1) + kappa*x + u; x = -phi*pi; u = rho*u(-1) + e; end;
    shocks; var e; stderr {SD}; end;
    """)
    optimum = KAPPA / (lam * (1 - BETA * RHO))
    for maxiter in (9, 12, 14):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            cut = osr(model, ["phi"], {"pi": 1.0, "x": lam}, maxiter=maxiter)
        assert 1.0 < cut.optimal_params["phi"] < optimum and "Maximum number" in cut.message
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        full = osr(model, ["phi"], {"pi": 1.0, "x": lam})
    assert full.converged and full.optimal_params["phi"] == pytest.approx(optimum, rel=1e-5)


def test_price_level_does_not_stop_the_search(price_level_model):
    bounds = {"fpi": (1.01, 20.0), "fx": (0.0, 20.0)}
    weights = {"pi": 1.0, "x": LAM, "i": 0.5}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with_p = osr(price_level_model, ["fpi", "fx"], weights, bounds=bounds)
    without_p = osr(_nk(), ["fpi", "fx"], weights, bounds=bounds)
    assert np.isfinite(with_p.loss_initial) and with_p.converged
    assert with_p.loss_initial == pytest.approx(without_p.loss_initial, rel=1e-10)
    assert with_p.loss_opt == pytest.approx(without_p.loss_opt, rel=1e-9)


def test_osr_weight_on_an_unknown_variable_raises():
    with pytest.raises(ValueError, match=r"\['y'\] are not in the model"):
        osr(_nk(), ["fpi"], {"pi": 1.0, "y": 0.5})
