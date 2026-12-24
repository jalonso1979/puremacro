"""Numerical-differentiation primitives + sandwich-vcov helper +
maximum-likelihood wrapper.

Lets you write your own log-likelihood in numpy and immediately get
gradient, Hessian, and heteroskedasticity-robust ("sandwich") standard
errors. Pairs naturally with ``puremacro.garch.fit`` (Gaussian GARCH)
or any user-coded MLE.

References
----------
Huber (1967) / White (1980) / Newey-McFadden (1994) — the
sandwich-vcov for misspecified MLEs is

    V = H^{-1} J H^{-1} / T,

where H is (the negative of) the average Hessian of the per-obs
log-likelihood and J is the average outer product of per-obs scores.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.optimize import minimize


def numerical_gradient(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    h: float = 1e-5,
) -> np.ndarray:
    """Central-difference gradient of scalar f at x."""
    x = np.asarray(x, dtype=float).ravel()
    g = np.zeros_like(x)
    for i in range(len(x)):
        ei = np.zeros_like(x); ei[i] = h
        g[i] = (float(f(x + ei)) - float(f(x - ei))) / (2.0 * h)
    return g


def numerical_hessian(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    h: float | np.ndarray = 1e-4,
) -> np.ndarray:
    """Central-difference Hessian via four-point stencil.

    ``h`` is the step, one for all coordinates or one for each. It must be small
    against the scale on which ``f`` changes: for coordinates of very different
    sizes pass a vector.

    Cost: O(n^2) function evaluations.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    step = np.broadcast_to(np.asarray(h, dtype=float), (n,))
    H = np.zeros((n, n))
    for i in range(n):
        ei = np.zeros_like(x); ei[i] = step[i]
        for j in range(i, n):
            ej = np.zeros_like(x); ej[j] = step[j]
            f_pp = float(f(x + ei + ej))
            f_pm = float(f(x + ei - ej))
            f_mp = float(f(x - ei + ej))
            f_mm = float(f(x - ei - ej))
            H[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4.0 * step[i] * step[j])
            H[j, i] = H[i, j]
    return H


#: Longest finite-difference step at the minimum of an objective in log points, relative
#: to the standard deviation the curvature implies for the coordinate.
_LONGEST_STEP = 0.05

#: A second difference this many times the rounding error of the function gives the
#: curvature to a few tenths of a percent.
_RESOLVED = 1e3


def _rounding_error(f: Callable[[np.ndarray], float], x: np.ndarray, f0: float) -> float:
    """Size of the rounding error of ``f`` around ``x``, where its value is ``f0``.

    Taken from the second and fourth differences of ``f`` over seven points so close together
    that nothing but rounding tells them apart (Moré and Wild 2011, SIAM J. Sci. Comput. 33).
    """
    tiny = 1e-10 * np.maximum(np.abs(x), 1e-3)
    for move in (tiny, -tiny, *np.diag(tiny), *np.diag(-tiny)):
        values = [f0]
        while len(values) < 7 and math.isfinite(values[-1]):
            values.append(f(x + len(values) * move))
        if math.isfinite(values[-1]):
            second = np.diff(values, 2)
            fourth = np.diff(second, 2)
            return math.sqrt(max(np.mean(second ** 2) / 6.0, np.mean(fourth ** 2) / 70.0))
    return 0.0


def _curvature_steps(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    h: float | np.ndarray = 1e-4,
    infeasible: float = math.inf,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(steps, gradient, own second derivatives)`` of a negative log density at ``x``.

    The step of a coordinate is ``h`` unless that is long or short for it. The second
    difference is about ``(step / sd)^2``, ``sd`` being the standard deviation of the
    coordinate given the others, so it says which: the standard deviation of a shock to
    data in decimals can have a posterior narrower than 1e-4, and for a parameter in large
    units the change of ``f`` over 1e-4 is lost in rounding. The rounding error of ``f`` is
    measured, because it can be far above that of one sum: with a unit root the filter starts
    from a variance of 1e6, and the likelihood is good to 1e-6 instead of 1e-12. The step is
    the first of ``h``, ``10 h``, ... whose second difference stands well above that error,
    if the curvature over a step of some hundredths of ``sd`` is the same to 1%; else it is
    that longer step. Usually 4 to 6 evaluations per coordinate and 6 more.

    Values of ``f`` from ``infeasible`` on count as infinite. A coordinate that cannot
    move both ways by a resolvable distance (``x`` on a bound) keeps ``h``, with ``nan``
    for its derivatives.

    The second derivative is exactly 0 where ``f`` is flat: no step that can be taken changes
    it by a visible amount, or ``f`` changes by less than 0.1 one standard deviation away,
    where a density changes by 0.5. The second is looked at where the curvature over the
    longer step is all there is and where no longer step could be taken; if ``f`` has no value
    one standard deviation away on either side, it is looked at as far away as it has one.
    That is a parameter the function does not depend on, or one that runs off to infinity or
    to where the model has no solution.
    """
    def value(point: np.ndarray) -> float:
        try:
            out = float(f(point))
        except ArithmeticError:           # an exploding density in plain floats
            return math.inf
        return out if out < infeasible else math.inf

    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    steps = np.array(np.broadcast_to(np.asarray(h, dtype=float), (n,)))
    gradient, curvature = np.full(n, np.nan), np.full(n, np.nan)
    f0 = value(x)
    if not math.isfinite(f0):
        return steps, gradient, curvature
    longest = _LONGEST_STEP ** 2
    resolved = _RESOLVED * max(float(np.finfo(float).eps) * max(1.0, abs(f0)),
                               _rounding_error(value, x, f0))
    # What the longer step has to reach: more where rounding blurs it.
    visible = min(max(resolved, 0.2 * longest), 0.6 * longest)

    def differences(i: int, step: float) -> tuple[float, float]:
        """``f(x + step) - f(x - step)`` and the second difference, or infinities."""
        move = np.zeros(n)
        move[i] = step
        up, down = value(x + move), value(x - move)
        if not (math.isfinite(up) and math.isfinite(down)):
            return math.inf, math.inf
        return up - down, up - 2.0 * f0 + down

    def still(i: int, sd: float, reach: float) -> bool:
        """Whether ``f`` is much the same one standard deviation away, where it exists.

        Where it exists on neither side, half as far away, and so on down to ``reach``.
        """
        while True:
            move = np.zeros(n)
            move[i] = sd
            there = [v for v in (value(x + move), value(x - move)) if math.isfinite(v)]
            if there or sd <= reach:
                return bool(there) and max(abs(v - f0) for v in there) < 0.1
            sd = max(0.5 * sd, reach)

    for i in range(n):
        step = float(steps[i])
        first, second = differences(i, step)
        for _ in range(10):
            if abs(second) <= longest:
                break
            step *= max(0.1, 0.5 * _LONGEST_STEP / math.sqrt(abs(second)))
            first, second = differences(i, step)
        if not abs(second) <= longest:
            continue
        # Longer steps, until the second difference is visible or no longer step can be taken.
        short: tuple[float, float, float] | None = None
        blocked, limit = False, 1e16 * step
        while True:
            if short is None and abs(second) >= resolved:
                short = step, first, second
            if abs(second) >= visible or blocked or step >= limit:
                break
            factor = min(10.0, 0.9 * math.sqrt(longest / max(abs(second), 1e-300)))
            for _ in range(4):
                longer = differences(i, factor * step)
                blocked = not abs(longer[1]) <= longest
                if not blocked:
                    step, (first, second) = factor * step, longer
                    break
                factor = math.sqrt(factor)
        flat = abs(second) < visible and not blocked
        if blocked and abs(second) < 0.03 * resolved:
            if step <= 1e-3 * max(1.0, abs(x[i])):
                continue                  # next to a bound
            flat = True
        long, own = (step, first), second / (step * step)
        same = False
        if short is not None and abs(short[2] / short[0] ** 2 - own) <= 0.01 * abs(own):
            same, (step, first, second) = True, short
            own = second / (step * step)
        if flat or (own > 0.0 and (blocked or not same) and still(i, 1.0 / math.sqrt(own), long[0])):
            steps[i], gradient[i], curvature[i] = 0.5 * long[0], long[1] / (2.0 * long[0]), 0.0
            continue
        gradient[i] = first / (2.0 * step)
        curvature[i] = own
        # The Hessian moves twice as far as the step.
        if not same and not math.isfinite(differences(i, 2.0 * step)[1]):
            step *= 0.5
        steps[i] = step
    return steps, gradient, curvature


def sandwich_vcov(
    neg_loglik_per_obs: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    h_grad: float = 1e-5,
    h_hess: float = 1e-4,
) -> np.ndarray:
    """Quasi-MLE / mis-specification-robust sandwich covariance.

    Parameters
    ----------
    neg_loglik_per_obs : callable theta -> (T,) array of per-obs neg-log-liks.
        Required form so the score outer-product can be computed.
    theta : MLE point estimate.

    Returns
    -------
    V : (k, k) sandwich vcov of theta.
    """
    theta = np.asarray(theta, dtype=float).ravel()
    T = len(neg_loglik_per_obs(theta))

    # Per-obs scores via central differences (numpy-vectorised over t).
    k = len(theta)
    scores = np.zeros((T, k))
    for j in range(k):
        ej = np.zeros_like(theta); ej[j] = h_grad
        # Score on per-obs negative log-lik; flip sign to get score of log-lik
        scores[:, j] = -(
            neg_loglik_per_obs(theta + ej) - neg_loglik_per_obs(theta - ej)
        ) / (2.0 * h_grad)

    # Hessian of *summed* neg-log-lik
    f_total = lambda t: float(np.sum(neg_loglik_per_obs(t)))
    H_total = numerical_hessian(f_total, theta, h=h_hess)

    # H = -d^2/dtheta^2 log-lik (positive-definite at the MLE);
    # H_total is the Hessian of neg-log-lik, so already positive.
    H_per_obs = H_total / T
    J_per_obs = (scores.T @ scores) / T
    try:
        H_inv = np.linalg.inv(H_per_obs)
    except np.linalg.LinAlgError:
        H_inv = np.linalg.pinv(H_per_obs)
    return H_inv @ J_per_obs @ H_inv / T


def mle_fit(
    neg_loglik: Callable[[np.ndarray], float],
    theta_init: np.ndarray,
    *,
    bounds=None,
    method: str = "L-BFGS-B",
    sandwich: bool = False,
    neg_loglik_per_obs: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Fit by minimising ``neg_loglik`` and (optionally) compute SE.

    Parameters
    ----------
    neg_loglik : scalar function of theta. ``mle_fit`` minimises this.
    theta_init : initial guess.
    bounds : passed to scipy.optimize.minimize.
    method : optimiser.
    sandwich : if True, also compute sandwich SE (requires
        ``neg_loglik_per_obs``).
    neg_loglik_per_obs : per-observation neg-log-lik for sandwich.

    Returns
    -------
    dict with theta, loglik, hessian, vcov_classical, vcov_sandwich (if
    sandwich=True), se_classical, se_sandwich, converged.
    """
    res = minimize(neg_loglik, np.asarray(theta_init, dtype=float).ravel(),
                   method=method, bounds=bounds)
    theta = res.x
    H = numerical_hessian(neg_loglik, theta)
    try:
        vcov_cls = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        vcov_cls = np.linalg.pinv(H)
    out = {
        "theta": theta,
        "loglik": float(-res.fun),
        "hessian": H,
        "vcov_classical": vcov_cls,
        "se_classical": np.sqrt(np.maximum(np.diag(vcov_cls), 0.0)),
        "converged": bool(res.success),
        "n_iter": int(res.nit) if hasattr(res, "nit") else None,
    }
    if sandwich:
        if neg_loglik_per_obs is None:
            raise ValueError("sandwich=True requires neg_loglik_per_obs.")
        V = sandwich_vcov(neg_loglik_per_obs, theta)
        out["vcov_sandwich"] = V
        out["se_sandwich"] = np.sqrt(np.maximum(np.diag(V), 0.0))
    return out


__all__ = [
    "numerical_gradient", "numerical_hessian",
    "sandwich_vcov", "mle_fit",
]
