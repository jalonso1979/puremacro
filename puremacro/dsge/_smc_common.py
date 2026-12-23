"""What the two tempered SMC samplers share: infeasible draws and evidence precision.

Infeasible draws
----------------
A likelihood may say "this parameter vector has no likelihood" in three ways: it returns
a non-finite number, or it raises one of :data:`INFEASIBLE_DRAW_ERRORS` (no unique stable
solution, no steady state, a singular or overflowing linear-algebra step, a root finder
that did not converge, or the plain ``ValueError`` user code raises for the same purpose).
Such a draw is scored ``-inf`` and counted. Every other exception is a defect in the
likelihood and propagates: scoring it ``-inf`` would return the prior as if it were a
posterior.

Precision of the evidence
-------------------------
The particles of an SMC run are not independent. Resampling copies them and a mutation
step moves the copies only part of the way apart, so a variance formula that treats the
stage weights as independent draws understates the run-to-run variation of ``log p(y)``,
several-fold when the mutation mixes slowly. :func:`evidence_variance` instead follows the
genealogy. Let ``S_i`` be the total final weight of the particles descended from initial
particle ``i``. Descendants of different initial particles are independent given the
schedule, so

    Var(p_hat / p) ~= N / (N - 1) * sum_i (S_i - 1/N)^2,

which is the estimator of Chan and Lai (2013) and, up to a factor that tends to one, of
Lee and Whiteley (2018). Without resampling it is the usual importance-sampling variance.
It cannot exceed one, so when few ancestors survive it is a lower bound.

References
----------
Chan, H. P. and Lai, T. L. (2013). A general theory of particle filters in hidden Markov
    models and some applications. Annals of Statistics 41(6), 2877-2904.
Lee, A. and Whiteley, N. (2018). Variance estimation in the particle filter.
    Biometrika 105(3), 609-625.
"""
from __future__ import annotations

import warnings

import numpy as np

#: Exceptions that mean "this draw is infeasible". ``ModelError`` and ``SteadyStateError``
#: are subclasses of ``ValueError``; ``BlanchardKahnError`` and ``KleinResidualError`` of
#: ``RuntimeError``, which is also what ``scipy.optimize.newton`` raises when it does not
#: converge. Pass what is caught to :func:`raise_if_defect`.
INFEASIBLE_DRAW_ERRORS: tuple[type[Exception], ...] = (
    np.linalg.LinAlgError,
    ArithmeticError,
    ValueError,
    RuntimeError,
)


def raise_if_defect(exc: Exception) -> None:
    """Re-raise the two ``RuntimeError`` subclasses that say nothing about the draw."""
    if isinstance(exc, (NotImplementedError, RecursionError)):
        raise exc


#: Share of the prior draws without a likelihood above which the samplers warn.
_UNSOLVED_SHARE_WARN = 0.05

#: Fewer effective ancestors than this and the standard error is only a lower bound.
_MIN_ANCESTORS = 5.0


def ancestor_weights(weights: np.ndarray, ancestors: np.ndarray) -> np.ndarray:
    """Total normalised weight descended from each initial particle."""
    w = np.asarray(weights, dtype=float)
    return np.bincount(ancestors, weights=w / w.sum(), minlength=len(w))


def evidence_variance(descended: np.ndarray) -> float:
    """Relative variance of the evidence estimate, the variance of its log to first order.

    ``descended`` is :func:`ancestor_weights` right after the last reweighting.
    """
    n = len(descended)
    if n < 2:
        return float("nan")
    return float(n / (n - 1.0) * np.sum((descended - 1.0 / n) ** 2))


def effective_ancestors(descended: np.ndarray) -> float:
    """Number of equally weighted initial particles the final cloud amounts to."""
    return float(1.0 / np.sum(descended ** 2))


def warn_few_ancestors(caller: str, ancestors: float, n_particles: int, advice: str) -> None:
    if ancestors >= _MIN_ANCESTORS:
        return
    warnings.warn(
        f"{caller}: the final particles descend from about {ancestors:.1f} of the "
        f"{n_particles} initial draws, so the evidence can move by a log point or more "
        "between seeds and the posterior means and quantiles are imprecise. The reported "
        f"standard error is a lower bound here. {advice}",
        UserWarning,
        stacklevel=3,
    )


def check_prior_draws(caller: str, n_unsolved: int, n: int, last: Exception | None) -> None:
    """Raise when no prior draw has a likelihood; warn when a material share has none."""
    detail = f" The last failure was {type(last).__name__}: {last}" if last is not None else ""
    if n_unsolved >= n:
        raise RuntimeError(
            f"{caller}: none of the {n} draws from the prior has a finite likelihood, so "
            "there is nothing to weight: the result would be the prior with an arbitrary "
            "evidence. Check the likelihood at a parameter vector you trust, and that the "
            f"prior covers the region where the model can be solved.{detail}"
        ) from last
    if n_unsolved >= _UNSOLVED_SHARE_WARN * n:
        warnings.warn(
            f"{caller}: {n_unsolved} of the {n} draws from the prior "
            f"({n_unsolved / n:.0%}) have no finite likelihood and get zero weight. The "
            "posterior is the one under a prior truncated to the region where the model "
            "can be solved, and the evidence counts the rest of the prior mass as zero "
            f"likelihood.{detail}",
            UserWarning,
            stacklevel=3,
        )
