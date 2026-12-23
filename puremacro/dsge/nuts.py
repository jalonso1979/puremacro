"""Pure-Python Hamiltonian Monte Carlo & No-U-Turn Sampler (NUTS).

Provides high-efficiency gradient-based MCMC sampling for DSGE posterior distributions
and general continuous targets. Adheres strictly to the Pyodide four-package contract:
numpy, scipy, pandas, matplotlib ONLY.

Key Features
------------
1. Symplectic leapfrog integrator with kinetic energy K(p) = 0.5 * p' M^{-1} p.
2. Recursive binary tree expansion with multinomial sampling of the trajectory
   states, weights exp(H0 - H) (Betancourt 2017, appendices A.2-A.3), the Hoffman-Gelman
   (2014) no-U-turn stopping rule and Hamiltonian divergence detection
   (Delta_max = 1000).
3. Nesterov / Hoffman-Gelman dual averaging step size adaptation targeting delta* = 0.80.
4. Welford online diagonal mass matrix adaptation M^{-1} ≈ Var(theta) with Stan-style
   staged warmup schedule (fast buffer, doubling slow windows, final fast buffer).
5. MCMC diagnostics: rank-normalized split R-hat in result summaries,
   multichain bulk and tail ESS, E-BFMI, and
   NUTSResult container with visualization methods.

References
----------
Betancourt, M. (2017). A Conceptual Introduction to Hamiltonian Monte Carlo.
    arXiv:1701.02434.
Hoffman, M. D. and Gelman, A. (2014). The No-U-Turn Sampler: Adaptively Setting Path
    Lengths in Hamiltonian Monte Carlo. Journal of Machine Learning Research 15, 1593-1623.
"""
from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
import pandas as pd

from puremacro.dsge._results import NUTSResult
from puremacro.mcmc import _chain_streams, gelman_rubin, multichain_ess


# ---------------------------------------------------------------------------
# Diagnostics: Split-R_hat, Bulk/Tail ESS, E-BFMI
# ---------------------------------------------------------------------------

def compute_split_rhat(chains: np.ndarray) -> float:
    r"""Compute split Gelman-Rubin \hat{R} for an (n_chains, n_draws) array.

    Splits each chain in half to detect both within-chain non-stationarity
    and between-chain lack of mixing (Gelman et al. BDA3). Delegates to
    :func:`puremacro.mcmc.gelman_rubin` with ``split=True``.
    """
    chains = np.asarray(chains, dtype=float)
    if chains.ndim == 1:
        chains = chains[None, :]
    if chains.ndim != 2:
        raise ValueError("chains must have shape (chains, draws)")
    if chains.shape[0] < 1 or chains.shape[1] < 4 or not np.all(np.isfinite(chains)):
        return float("nan")
    half = chains.shape[1] // 2
    halves = np.concatenate((chains[:, :half], chains[:, -half:]), axis=0)
    if np.all(halves == halves[:, :1]):
        return float("nan") if np.all(halves == halves.flat[0]) else float("inf")
    res = gelman_rubin(chains, split=True)
    W = res["W"]
    var_plus = res["var_plus"]
    if W <= 0.0 or not np.isfinite(W) or not np.isfinite(var_plus):
        return float("nan")
    return float(np.sqrt(max(1.0, var_plus / W)))


def compute_bulk_ess(chains: np.ndarray) -> float:
    """Rank-normalized split multichain bulk ESS; penalizes between-chain disagreement."""
    return multichain_ess(chains, method="bulk")


def compute_tail_ess(chains: np.ndarray) -> float:
    """Minimum split multichain ESS of the pooled 5% and 95% quantile indicators."""
    return multichain_ess(chains, method="tail")


def compute_ebfmi(energy_trace: np.ndarray) -> float:
    r"""Energy Bayesian Fraction of Missing Information (Betancourt 2016).

    E-BFMI = \frac{\sum_{i=1}^{N-1} (E_{i+1} - E_i)^2}{(N - 1) \operatorname{Var}(E)}.
    Values below 0.3 indicate inefficient momentum exploration.
    """
    E = np.asarray(energy_trace, dtype=float).ravel()
    N = len(E)
    if N < 2 or not np.all(np.isfinite(E)) or np.all(E == E[0]):
        return float("nan")
    from puremacro._mcmc_rank import _center_scale
    E, _ = _center_scale(E)
    numerator = float(np.sum(np.diff(E) ** 2)) / (N - 1.0)
    denominator = float(np.var(E, ddof=1))
    if denominator <= 0 or not np.isfinite(denominator):
        return float("nan")
    return float(numerator / denominator)


# ---------------------------------------------------------------------------
# Leapfrog Integrator & Stopping Conditions
# ---------------------------------------------------------------------------

def leapfrog(
    theta: np.ndarray,
    p: np.ndarray,
    grad: np.ndarray,
    eps: float,
    log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    M_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    r"""Single symplectic leapfrog integration step of size eps.

    Parameters
    ----------
    theta : ndarray of shape (K,)
        Position vector.
    p : ndarray of shape (K,)
        Momentum vector.
    grad : ndarray of shape (K,)
        Gradient of target log-posterior at theta.
    eps : float
        Integration step size.
    log_prob_and_grad : Callable
        Evaluator returning (log_prob, grad).
    M_inv : ndarray of shape (K,)
        Diagonal inverse mass matrix elements.

    Returns
    -------
    theta_next, p_next, log_p_next, grad_next
    """
    p_half = p + 0.5 * eps * grad
    theta_next = theta + eps * (M_inv * p_half)
    log_p_next, grad_next = log_prob_and_grad(theta_next)
    p_next = p_half + 0.5 * eps * grad_next
    return theta_next, p_next, log_p_next, grad_next


def _check_u_turn(
    theta_minus: np.ndarray,
    theta_plus: np.ndarray,
    p_minus: np.ndarray,
    p_plus: np.ndarray,
    M_inv: np.ndarray,
) -> bool:
    r"""Check the no-U-turn stopping criterion of Hoffman and Gelman (2014, eq. 9).

    Returns True when extending the trajectory at either end would shorten it, i.e. when
    the half squared distance |theta^+ - theta^-|^2 / 2 has a negative time derivative:
    (theta^+ - theta^-)' M^{-1} p^+ < 0 or (theta^+ - theta^-)' M^{-1} p^- < 0,
    with M^{-1} p the velocity. The rule is a function of the trajectory alone, so it
    leaves the target invariant for any metric.
    """
    d_theta = theta_plus - theta_minus
    return bool(
        float(np.dot(d_theta, M_inv * p_plus)) < 0.0
        or float(np.dot(d_theta, M_inv * p_minus)) < 0.0
    )


# ---------------------------------------------------------------------------
# Recursive Binary Tree Building (Betancourt 2017 Multinomial NUTS)
# ---------------------------------------------------------------------------

def _log_add_exp(a: float, b: float) -> float:
    """``log(exp(a) + exp(b))`` for scalars, either of which may be ``-inf``."""
    hi, lo = (a, b) if a >= b else (b, a)
    if lo == -math.inf:
        return hi
    return hi + math.log1p(math.exp(lo - hi))


def _log_uniform(rng: np.random.Generator) -> float:
    """Log of a uniform draw on (0, 1]."""
    return math.log(1.0 - float(rng.random()))


class _Tree(NamedTuple):
    """A subtree of leapfrog states, in the time order of the trajectory.

    ``left`` and ``right`` are the end states ``(theta, p, grad)`` and ``proposal`` is the
    state ``(theta, log_prob, grad, H)`` drawn from the subtree with probability
    proportional to ``exp(H0 - H)``; ``log_weight`` is the log of the sum of those weights.
    """

    left: tuple[np.ndarray, np.ndarray, np.ndarray]
    right: tuple[np.ndarray, np.ndarray, np.ndarray]
    proposal: tuple[np.ndarray, float, np.ndarray, float]
    log_weight: float
    valid: bool
    accept_sum: float
    n_states: int
    divergent: bool
    left_support: bool


def _build_tree(
    start: tuple[np.ndarray, np.ndarray, np.ndarray],
    v: int,
    j: int,
    eps: float,
    H0: float,
    log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    M_inv: np.ndarray,
    delta_max: float,
    rng: np.random.Generator,
) -> _Tree:
    r"""Recursively build 2^j leapfrog states from ``start`` in direction v \in {-1, +1}.

    Every state carries the multinomial weight exp(H0 - H) of Betancourt (2017, appendix
    A.2). The weight must not be capped at one: exp(-H) is the target density on phase
    space, and capping it over-represents the states of higher energy, i.e. the tails.
    """
    if j == 0:
        th_new, p_new, lp_new, g_new = leapfrog(
            *start, float(v) * eps, log_prob_and_grad, M_inv
        )
        state = (th_new, p_new, g_new)
        # Zero target density: the trajectory left the support. That is a property of the
        # support, not of the integrator, so it is not a divergence.
        left_support = bool(lp_new == -math.inf)
        if left_support or not (
            math.isfinite(lp_new) and np.all(np.isfinite(p_new)) and np.all(np.isfinite(g_new))
        ):
            return _Tree(state, state, (th_new, lp_new, g_new, math.inf), -math.inf, False,
                         0.0, 1, not left_support, left_support)

        H_new = -lp_new + 0.5 * float(np.sum(M_inv * (p_new ** 2)))
        log_weight = H0 - H_new
        if not log_weight >= -delta_max:
            return _Tree(state, state, (th_new, lp_new, g_new, H_new), -math.inf, False,
                         0.0, 1, True, False)
        return _Tree(state, state, (th_new, lp_new, g_new, H_new), log_weight, True,
                     math.exp(min(0.0, log_weight)), 1, False, False)

    first = _build_tree(start, v, j - 1, eps, H0, log_prob_and_grad, M_inv, delta_max, rng)
    if not first.valid:
        return first
    second = _build_tree(
        first.left if v == -1 else first.right,
        v, j - 1, eps, H0, log_prob_and_grad, M_inv, delta_max, rng,
    )
    left = second.left if v == -1 else first.left
    right = first.right if v == -1 else second.right

    # Within a subtree the two halves are combined by plain multinomial sampling.
    log_weight = _log_add_exp(first.log_weight, second.log_weight)
    proposal = first.proposal
    if second.log_weight > -math.inf and _log_uniform(rng) < second.log_weight - log_weight:
        proposal = second.proposal

    u_turn = _check_u_turn(left[0], right[0], left[1], right[1], M_inv)
    return _Tree(
        left, right, proposal, log_weight,
        bool(second.valid and not u_turn),
        first.accept_sum + second.accept_sum,
        first.n_states + second.n_states,
        second.divergent, second.left_support,
    )


def _nuts_transition(
    theta: np.ndarray,
    log_p: float,
    grad: np.ndarray,
    eps: float,
    log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    M_inv: np.ndarray,
    max_tree_depth: int,
    delta_max: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray, float, int, bool, float, bool]:
    """:func:`nuts_step`, also reporting whether the trajectory left the support."""
    p0 = rng.standard_normal(len(theta)) / np.sqrt(M_inv)
    H0 = -log_p + 0.5 * float(np.sum(M_inv * (p0 ** 2)))

    left = right = (theta.copy(), p0, grad.copy())
    current = (theta.copy(), log_p, grad.copy(), H0)
    log_weight = 0.0                      # the initial state: exp(H0 - H0) = 1
    depth = 0
    divergent = left_support = False
    accept_sum = 0.0
    n_states = 0

    while depth < max_tree_depth:
        v = 1 if rng.uniform() < 0.5 else -1
        tree = _build_tree(
            left if v == -1 else right,
            v, depth, eps, H0, log_prob_and_grad, M_inv, delta_max, rng,
        )
        depth += 1
        accept_sum += tree.accept_sum
        n_states += tree.n_states
        divergent = divergent or tree.divergent
        left_support = left_support or tree.left_support
        if not tree.valid:
            break
        # Biased progressive sampling (Betancourt 2017, appendix A.3.2): move to the new
        # subtree's state with probability min(1, w_new / w_old). It leaves the multinomial
        # distribution over the trajectory invariant and favours distant states.
        if _log_uniform(rng) < tree.log_weight - log_weight:
            current = tree.proposal
        log_weight = _log_add_exp(log_weight, tree.log_weight)
        if v == -1:
            left = tree.left
        else:
            right = tree.right
        if _check_u_turn(left[0], right[0], left[1], right[1], M_inv):
            break

    # Statistic targeted by dual averaging: min(1, exp(H0 - H)) averaged over every state
    # visited, rejected subtrees included (Hoffman and Gelman 2014, Algorithm 6, average it
    # over the last doubling only; the whole trajectory is what Stan uses).
    accept = float(min(1.0, accept_sum / max(1, n_states)))
    return (*current, depth, divergent, accept, left_support)


def nuts_step(
    theta: np.ndarray,
    log_p: float,
    grad: np.ndarray,
    eps: float,
    log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    M_inv: np.ndarray,
    max_tree_depth: int = 10,
    delta_max: float = 1000.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, np.ndarray, float, int, bool, float]:
    r"""Execute a single No-U-Turn Sampler transition.

    The next state is drawn from the trajectory with the multinomial weights exp(H0 - H)
    of Betancourt (2017), so the transition leaves exp(log_prob) invariant for any step
    size and metric.

    Returns
    -------
    theta, log_p, grad, H, tree_depth, divergent, accept_stat
        ``divergent`` is True when the energy error exceeded ``delta_max`` or the target
        returned a non-finite value other than ``-inf``. A trajectory that reaches a
        point of zero density (``log_prob = -inf``, such as a prior bound) stops there
        and is not counted as divergent.
    """
    if rng is None:
        rng = np.random.default_rng()
    return _nuts_transition(
        theta, log_p, grad, eps, log_prob_and_grad, M_inv, max_tree_depth, delta_max, rng,
    )[:7]


# ---------------------------------------------------------------------------
# Initial Step Size Heuristic (Hoffman-Gelman 2014 Algorithm 4)
# ---------------------------------------------------------------------------

def find_reasonable_step_size(
    theta: np.ndarray,
    log_p: float,
    grad: np.ndarray,
    log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    M_inv: np.ndarray,
    rng: np.random.Generator,
) -> float:
    r"""Heuristic for finding a numerically stable initial leapfrog step size eps."""
    eps = 1.0
    p = rng.standard_normal(len(theta)) / np.sqrt(M_inv)
    H0 = -log_p + 0.5 * float(np.sum(M_inv * (p ** 2)))

    th_new, p_new, lp_new, g_new = leapfrog(theta, p, grad, eps, log_prob_and_grad, M_inv)
    if not math.isfinite(lp_new) or not np.all(np.isfinite(p_new)):
        H_new = math.inf
    else:
        H_new = -lp_new + 0.5 * float(np.sum(M_inv * (p_new ** 2)))

    diff = -H_new + H0
    a = 1 if (math.isfinite(diff) and math.exp(min(0.0, diff)) > 0.5) else -1

    count = 0
    while count < 30:
        if a == 1 and not (math.isfinite(diff) and math.exp(min(0.0, diff)) > 0.5):
            break
        if a == -1 and not (not math.isfinite(diff) or math.exp(min(0.0, diff)) <= 0.5):
            break
        eps = eps * (2.0 ** a)
        th_new, p_new, lp_new, g_new = leapfrog(theta, p, grad, eps, log_prob_and_grad, M_inv)
        if not math.isfinite(lp_new) or not np.all(np.isfinite(p_new)):
            H_new = math.inf
        else:
            H_new = -lp_new + 0.5 * float(np.sum(M_inv * (p_new ** 2)))
        diff = -H_new + H0
        count += 1
        if eps < 1e-6 or eps > 1e2:
            break

    return float(np.clip(eps, 1e-5, 10.0))


# ---------------------------------------------------------------------------
# Dual Averaging Step Size Adaptation (Nesterov 2009 / Hoffman-Gelman 2014)
# ---------------------------------------------------------------------------

class DualAveraging:
    r"""Dual averaging step size adaptation targeting acceptance probability delta*."""

    def __init__(
        self,
        eps0: float,
        target_accept: float = 0.80,
        gamma: float = 0.05,
        t0: float = 10.0,
        kappa: float = 0.75,
    ) -> None:
        self.target_accept = target_accept
        self.gamma = gamma
        self.t0 = t0
        self.kappa = kappa
        self.mu = math.log(max(1e-10, 10.0 * eps0))
        self.log_eps = math.log(max(1e-10, eps0))
        self.log_eps_bar = math.log(max(1e-10, eps0))
        self.H_bar = 0.0
        self.m = 0

    def step(self, alpha: float) -> float:
        r"""Update dual averaging accumulator with acceptance statistic alpha."""
        self.m += 1
        eta = 1.0 / (self.m + self.t0)
        self.H_bar = (1.0 - eta) * self.H_bar + eta * (self.target_accept - alpha)
        self.log_eps = self.mu - (math.sqrt(self.m) / self.gamma) * self.H_bar
        eta_m = self.m ** (-self.kappa)
        self.log_eps_bar = eta_m * self.log_eps + (1.0 - eta_m) * self.log_eps_bar
        return float(np.clip(math.exp(self.log_eps), 1e-6, 10.0))

    def get_step_size(self, finalized: bool = False) -> float:
        r"""Return current step size (smoothed log_eps_bar if finalized else log_eps)."""
        val = self.log_eps_bar if finalized else self.log_eps
        return float(np.clip(math.exp(val), 1e-6, 10.0))

    def reset_for_new_metric(self, current_eps: float) -> None:
        r"""Re-center mu and step size accumulator when mass matrix metric updates."""
        self.mu = math.log(max(1e-10, 10.0 * current_eps))
        self.log_eps = math.log(max(1e-10, current_eps))
        self.log_eps_bar = math.log(max(1e-10, current_eps))
        self.H_bar = 0.0
        self.m = 0


# ---------------------------------------------------------------------------
# Welford Online Covariance Estimator for Mass Matrix Adaptation
# ---------------------------------------------------------------------------

class WelfordVariance:
    r"""Welford's online single-pass sample variance accumulator."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.count = 0
        self.mean = np.zeros(dim)
        self.M2 = np.zeros(dim)

    def add_sample(self, x: np.ndarray) -> None:
        r"""Accumulate parameter vector sample."""
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.M2 += delta * delta2

    def variance(self, regularize_prior_var: np.ndarray | None = None) -> np.ndarray:
        r"""Compute sample variance regularized with prior variance shrinkage."""
        if self.count <= 1:
            if regularize_prior_var is not None:
                return np.asarray(regularize_prior_var, dtype=float)
            return np.ones(self.dim)

        sample_var = self.M2 / max(1, self.count - 1)
        if regularize_prior_var is not None:
            prior_v = np.asarray(regularize_prior_var, dtype=float)
            w = self.count / (self.count + 5.0)
            reg_var = w * sample_var + (1.0 - w) * prior_v
        else:
            w = self.count / (self.count + 5.0)
            reg_var = w * sample_var + (1.0 - w) * 1.0

        # Any absolute bound would tie the step size to the units of the parameters.
        return np.maximum(reg_var, np.finfo(float).tiny)

    def reset(self) -> None:
        r"""Reset accumulator for next adaptation window."""
        self.count = 0
        self.mean = np.zeros(self.dim)
        self.M2 = np.zeros(self.dim)


# ---------------------------------------------------------------------------
# Fast Vectorized / Forward-Sensitivity Numerical Gradient Engine
# ---------------------------------------------------------------------------

def _numerical_gradient(
    f: Callable[[np.ndarray], Any],
    x: np.ndarray,
    eps: float = 1e-5,
    *,
    fx: float | None = None,
    method: str = "central",
    bounds: Sequence[tuple[float, float]] | None = None,
    vectorized: bool = False,
) -> np.ndarray:
    r"""Compute numerical gradient of a scalar log-posterior / objective function ``f(x)``.

    Features:
    - Adaptive per-coordinate step sizes ``h_i = eps * max(|x_i|, 1.0)``.
    - ``method="forward"``: reuses cached baseline value ``fx = f(x)`` so computing
      the gradient requires only ``d`` evaluations instead of ``2d + 1``; automatically
      flips to a backward step if ``x_i + h_i`` crosses a prior boundary or enters an
      indeterminate/non-finite region.
    - ``method="central"``: second-order central finite differences with automatic
      one-sided fallback reusing ``fx`` when either ``x_i + h_i`` or ``x_i - h_i``
      violates bounds or yields ``-inf`` / ``NaN``.
    - ``method="complex"``: complex-step derivative ``Im(f(x + i h e_j)) / h`` with zero
      subtractive cancellation (falls back to ``"central"`` if ``f`` rejects complex input).
    - ``vectorized=True``: evaluates all perturbed parameter vectors in a single batch
      call ``f(X_batch)`` when ``f`` accepts a 2D ``(M, d)`` array.
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    d = x_arr.size
    if d == 0:
        return np.zeros(0, dtype=float)

    eps = float(eps)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and strictly positive")
    h = eps * np.maximum(np.abs(x_arr), 1.0)
    method_norm = method.lower()
    if method_norm not in ("forward", "central", "complex"):
        raise ValueError("method must be 'forward', 'central', or 'complex'")

    def _scalar_eval(pt: np.ndarray) -> float:
        res = f(pt[None, :]) if vectorized else f(pt)
        if isinstance(res, tuple):
            return float(res[0])
        return float(np.asarray(res, dtype=float).item())

    if method_norm == "complex":
        try:
            grad_c = np.empty(d, dtype=float)
            for i in range(d):
                xc = x_arr.astype(complex)
                xc[i] += 1j * h[i]
                val_c = f(xc)
                if isinstance(val_c, tuple):
                    val_c = val_c[0]
                grad_c[i] = float(np.imag(val_c)) / h[i]
            if np.all(np.isfinite(grad_c)):
                return grad_c
        except Exception:
            pass
        method_norm = "central"

    lb = np.full(d, -np.inf, dtype=float)
    ub = np.full(d, np.inf, dtype=float)
    if bounds is not None:
        if len(bounds) != d:
            raise ValueError("bounds must have one pair per parameter")
        for i, (lo, hi) in enumerate(bounds):
            if lo is not None:
                lb[i] = float(lo)
            if hi is not None:
                ub[i] = float(hi)
        if np.any(lb >= ub) or np.any(x_arr < lb) or np.any(x_arr > ub):
            raise ValueError("bounds must be nonempty intervals containing x")
        # Keep at least one stencil point inside even for very narrow priors.
        h = np.minimum(h, np.maximum(x_arr - lb, ub - x_arr))

    if method_norm == "forward":
        f0 = float(fx) if fx is not None else _scalar_eval(x_arr)
        if not math.isfinite(f0):
            return np.zeros(d, dtype=float)

        step_vec = np.where(x_arr + h <= ub, h, -h)
        X_pert = np.broadcast_to(x_arr, (d, d)).copy()
        X_pert[np.arange(d), np.arange(d)] += step_vec

        if vectorized:
            f_pert = np.asarray(f(X_pert), dtype=float).ravel()
        else:
            f_pert = np.array([_scalar_eval(X_pert[i]) for i in range(d)], dtype=float)

        grad = np.zeros(d, dtype=float)
        for i in range(d):
            if math.isfinite(f_pert[i]):
                grad[i] = (f_pert[i] - f0) / step_vec[i]
            else:
                alt_step = -step_vec[i]
                if lb[i] <= x_arr[i] + alt_step <= ub[i]:
                    x_alt = x_arr.copy()
                    x_alt[i] += alt_step
                    f_alt = _scalar_eval(x_alt)
                    if math.isfinite(f_alt):
                        grad[i] = (f_alt - f0) / alt_step
        return grad

    # Default: central difference with one-sided boundary fallback
    X_plus = np.broadcast_to(x_arr, (d, d)).copy()
    X_minus = np.broadcast_to(x_arr, (d, d)).copy()
    X_plus[np.arange(d), np.arange(d)] += h
    X_minus[np.arange(d), np.arange(d)] -= h

    if vectorized:
        X_both = np.vstack([X_plus, X_minus])
        valid = np.r_[x_arr + h <= ub, x_arr - h >= lb]
        f_both = np.full(2 * d, -math.inf)
        f_both[valid] = np.asarray(f(X_both[valid]), dtype=float).ravel()
        f_plus = f_both[:d]
        f_minus = f_both[d:]
    else:
        f_plus = np.empty(d, dtype=float)
        f_minus = np.empty(d, dtype=float)
        for i in range(d):
            f_plus[i] = _scalar_eval(X_plus[i]) if X_plus[i, i] <= ub[i] else -math.inf
            f_minus[i] = _scalar_eval(X_minus[i]) if X_minus[i, i] >= lb[i] else -math.inf

    grad = np.zeros(d, dtype=float)
    f0_cached: float | None = float(fx) if fx is not None else None

    for i in range(d):
        fp = f_plus[i]
        fm = f_minus[i]
        if math.isfinite(fp) and math.isfinite(fm):
            grad[i] = (fp - fm) / (2.0 * h[i])
        elif math.isfinite(fp):
            if f0_cached is None:
                f0_cached = _scalar_eval(x_arr)
            if math.isfinite(f0_cached):
                grad[i] = (fp - f0_cached) / h[i]
        elif math.isfinite(fm):
            if f0_cached is None:
                f0_cached = _scalar_eval(x_arr)
            if math.isfinite(f0_cached):
                grad[i] = (f0_cached - fm) / h[i]
    return grad


def _log_prob_and_numerical_grad(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float = 1e-5,
    *,
    method: str = "central",
    bounds: Sequence[tuple[float, float]] | None = None,
    vectorized: bool = False,
) -> tuple[float, np.ndarray]:
    """Evaluate ``(f(x), grad_f(x))`` reusing ``fx = f(x)`` across finite-difference stencils."""
    x_arr = np.asarray(x, dtype=float).ravel()
    res = f(x_arr)
    if isinstance(res, tuple) and len(res) == 2:
        return float(res[0]), np.asarray(res[1], dtype=float)
    fx = float(res)
    if not math.isfinite(fx):
        return -math.inf, np.zeros_like(x_arr)
    grad = _numerical_gradient(
        f, x_arr, eps=eps, fx=fx, method=method, bounds=bounds, vectorized=vectorized,
    )
    return fx, grad


# ---------------------------------------------------------------------------
# Main NUTS Sampler Driver
# ---------------------------------------------------------------------------

def nuts_sample(
    target_log_prob_and_grad: Callable[[np.ndarray], Any],
    init_params: np.ndarray,
    n_draws: int = 1000,
    n_chains: int = 2,
    warmup: int = 500,
    target_accept: float = 0.80,
    max_tree_depth: int = 10,
    step_size: float | None = None,
    adapt_step_size: bool = True,
    adapt_mass_matrix: bool = True,
    mass_matrix_diag: np.ndarray | None = None,
    param_names: Sequence[str] | None = None,
    seed: int = 0,
    model_name: str = "nuts_model",
    mode: dict[str, float] | None = None,
    mode_hessian_inv: np.ndarray | None = None,
    data_n_obs: int = 0,
    record_warmup: bool = False,
    *,
    grad_log_post_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    grad_method: str = "central",
    grad_eps: float = 1e-5,
    bounds: Sequence[tuple[float, float]] | None = None,
    vectorized_grad: bool = False,
    priors: dict[str, Any] | None = None,
    chain_seeds: Sequence[int] | None = None,
    log_post_mode: float | None = None,
    mode_hessian_kind: str | None = None,
    mode_newton_gain: float | None = None,
) -> NUTSResult:
    r"""Sample posterior distribution using Hamiltonian Monte Carlo / No-U-Turn Sampler.

    The chains use independent random streams spawned from ``seed``; ``chain_seeds``
    gives the seed of each chain explicitly instead. Parameters are sampled on their own
    scale: a trajectory that reaches a point of zero density (a prior bound, or a draw at
    which the model has no solution) stops there, which is valid but costs acceptance, and
    is counted in ``NUTSResult.support_exits``, not as a divergence.

    ``log_post_mode``, ``mode_hessian_kind`` and ``mode_newton_gain`` describe the point
    passed as ``mode``; they are stored on the result for ``NUTSResult.log_mdd("laplace")``.

    Raises
    ------
    ValueError
        If the log density is not finite at a starting point: a chain cannot start where
        the density is zero.
    """
    init_arr = np.asarray(init_params, dtype=float)
    if init_arr.ndim == 1:
        n_params = len(init_arr)
    else:
        n_params = init_arr.shape[1]

    def _wrapped_log_prob_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        if grad_log_post_fn is not None:
            res = target_log_prob_and_grad(th)
            lp_val = float(res[0] if isinstance(res, tuple) else res)
            if not math.isfinite(lp_val):
                return -math.inf, np.zeros_like(th)
            g_val = np.asarray(grad_log_post_fn(th), dtype=float)
            return lp_val, g_val
        res = target_log_prob_and_grad(th)
        if isinstance(res, tuple) and len(res) == 2:
            return float(res[0]), np.asarray(res[1], dtype=float)
        lp_val = float(res)
        if not math.isfinite(lp_val):
            return -math.inf, np.zeros_like(th)
        g_val = _numerical_gradient(
            target_log_prob_and_grad,
            th,
            eps=grad_eps,
            fx=lp_val,
            method=grad_method,
            bounds=bounds,
            vectorized=vectorized_grad,
        )
        return lp_val, g_val

    if param_names is None:
        p_names = tuple(f"param_{i}" for i in range(n_params))
    else:
        p_names = tuple(param_names)

    if mass_matrix_diag is not None:
        base_M_inv = np.asarray(mass_matrix_diag, dtype=float)
    else:
        base_M_inv = np.ones(n_params)

    draws_all = np.empty((n_chains, n_draws, n_params), dtype=float)
    log_post_all = np.empty((n_chains, n_draws), dtype=float)
    tree_depths_all = np.empty((n_chains, n_draws), dtype=int)
    divergences_all = np.empty((n_chains, n_draws), dtype=bool)
    support_exits_all = np.empty((n_chains, n_draws), dtype=bool)
    energy_all = np.empty((n_chains, n_draws), dtype=float)
    warmup_draws_all = np.empty((n_chains, warmup, n_params), dtype=float) if record_warmup else None

    accept_rates_list = []
    step_sizes_list = []
    adapted_M_inv_list = []

    if warmup >= 150:
        fast_init_end = 75
        fast_final_start = warmup - 50
    else:
        fast_init_end = warmup
        fast_final_start = warmup

    for c, stream in enumerate(_chain_streams(seed, n_chains, chain_seeds)):
        rng = np.random.default_rng(stream)

        if init_arr.ndim == 2:
            theta = init_arr[c].copy()
        else:
            if c == 0:
                theta = init_arr.copy()
            else:
                perturb = rng.normal(0.0, 0.01 * np.sqrt(base_M_inv))
                theta = init_arr + perturb

        lp, grad = _wrapped_log_prob_and_grad(theta)
        if not math.isfinite(lp) and init_arr.ndim == 1:
            theta = init_arr.copy()       # the perturbation left the support
            lp, grad = _wrapped_log_prob_and_grad(theta)
        if not math.isfinite(lp):
            raise ValueError(
                f"nuts_sample: the log density at the starting point of chain {c}, "
                f"{dict(zip(p_names, theta.tolist()))}, is {lp}. Start every chain "
                "inside the support, at a point where the model can be solved."
            )

        M_inv = base_M_inv.copy()

        if step_size is not None:
            eps = float(step_size)
        else:
            eps = find_reasonable_step_size(theta, lp, grad, _wrapped_log_prob_and_grad, M_inv, rng)

        da = DualAveraging(eps, target_accept=target_accept)
        welford = WelfordVariance(n_params)

        slow_window_size = 25
        slow_window_end = fast_init_end + slow_window_size

        for m in range(warmup):
            theta, lp, grad, H, depth, div, alpha, _ = _nuts_transition(
                theta, lp, grad, eps, _wrapped_log_prob_and_grad, M_inv,
                max_tree_depth, 1000.0, rng,
            )

            if record_warmup and warmup_draws_all is not None:
                warmup_draws_all[c, m] = theta

            if adapt_step_size:
                eps = da.step(alpha)

            if adapt_mass_matrix and warmup >= 150:
                if fast_init_end <= m < fast_final_start:
                    welford.add_sample(theta)
                    if m == slow_window_end - 1:
                        M_inv = welford.variance(regularize_prior_var=base_M_inv)
                        da.reset_for_new_metric(eps)
                        welford.reset()
                        slow_window_size *= 2
                        slow_window_end = min(m + 1 + slow_window_size, fast_final_start)
                        if fast_final_start - slow_window_end < 25:
                            slow_window_end = fast_final_start

        if adapt_step_size:
            eps = da.get_step_size(finalized=True)

        step_sizes_list.append(eps)
        adapted_M_inv_list.append(M_inv.copy())

        alphas_retained = np.empty(n_draws, dtype=float)
        for t in range(n_draws):
            theta, lp, grad, H, depth, div, alpha, left_support = _nuts_transition(
                theta, lp, grad, eps, _wrapped_log_prob_and_grad, M_inv,
                max_tree_depth, 1000.0, rng,
            )
            draws_all[c, t] = theta
            log_post_all[c, t] = lp
            tree_depths_all[c, t] = depth
            divergences_all[c, t] = div
            support_exits_all[c, t] = left_support
            energy_all[c, t] = H
            alphas_retained[t] = alpha

        accept_rates_list.append(float(np.mean(alphas_retained)))

    lp_mode_raw = log_post_mode
    if lp_mode_raw is None and mode:
        lp_mode_raw = mode.get("log_post_mode")
    lp_mode_val = float(lp_mode_raw) if lp_mode_raw is not None else None

    return NUTSResult(
        draws=draws_all,
        param_names=p_names,
        log_posterior_trace=log_post_all,
        accept_rates=tuple(accept_rates_list),
        step_sizes=tuple(step_sizes_list),
        tree_depths=tree_depths_all,
        divergences=divergences_all,
        energy_trace=energy_all,
        mass_matrix_diag=np.array(adapted_M_inv_list),
        mode=mode,
        mode_hessian_inv=mode_hessian_inv,
        n_warmup=warmup,
        data_n_obs=data_n_obs,
        seed=seed,
        model_name=model_name,
        log_post_mode=lp_mode_val,
        warmup_draws=warmup_draws_all,
        priors=dict(priors) if priors is not None else None,
        max_tree_depth=int(max_tree_depth),
        support_exits=support_exits_all,
        mode_hessian_kind=mode_hessian_kind,
        mode_newton_gain=mode_newton_gain,
    )


__all__ = [
    "NUTSResult",
    "leapfrog",
    "nuts_step",
    "nuts_sample",
    "find_reasonable_step_size",
    "DualAveraging",
    "WelfordVariance",
    "compute_split_rhat",
    "compute_bulk_ess",
    "compute_tail_ess",
    "compute_ebfmi",
]


