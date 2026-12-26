"""Monetary sensitivities for the linearized one-asset HANK equilibrium."""
from __future__ import annotations

import warnings
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.linalg.lapack import get_lapack_funcs

from .._numeric_contracts import readonly_array, real_vector
from ..inference._results import _ReportMixin
from .hank_moments import _steady_checks
from .one_asset_hank import OneAssetHANKSteadyState, _linear_system

__all__ = ["HANKConsumptionGradientResult", "hank_consumption_gradient"]


@dataclass(frozen=True)
class HANKConsumptionGradientResult(_ReportMixin):
    """Gradient of a weighted sum of aggregate consumption level responses.

    Each gradient entry is per unit change in that date's Taylor-rule intercept
    (decimal rates). The adjoint stacks the Phillips curve, asset and labor
    market multipliers, each in date order. Arrays are detached and read-only.
    """

    weights: np.ndarray
    gradient: np.ndarray
    direct: np.ndarray
    equilibrium: np.ndarray
    adjoint: np.ndarray
    residual_norm: float
    backward_error: float
    reciprocal_condition: float

    def __post_init__(self) -> None:
        for name in ("weights", "gradient", "direct", "equilibrium", "adjoint"):
            object.__setattr__(self, name, readonly_array(getattr(self, name)))

    @property
    def horizon(self) -> int:
        """Number of consumption dates and monetary shocks."""
        return len(self.weights)

    def summary(self) -> str:
        """Report the accuracy of the aggregate transpose solve."""
        return (f"One-asset HANK consumption gradient, T={self.horizon}\n"
                f"Residual infinity norm = {self.residual_norm:.3g}, "
                f"backward error = {self.backward_error:.3g}, "
                f"estimated reciprocal condition = {self.reciprocal_condition:.3g}")

    def to_dataframe(self) -> pd.DataFrame:
        """Show the objective weights and decomposition by calendar date."""
        return pd.DataFrame(
            {"weight": self.weights, "direct": self.direct,
             "equilibrium": self.equilibrium, "gradient": self.gradient},
            index=pd.RangeIndex(self.horizon, name="period"), copy=True,
        )

    def plot(self, *, ax: Any = None, show: bool = False) -> Any:
        """Plot the response to a one-basis-point increase at each date."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        ax.plot(np.arange(self.horizon), 1e-4 * self.gradient)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(xlabel="Shock date", ylabel="Weighted consumption change per +1 bp")
        if show:
            plt.show()
        return ax.figure


def hank_consumption_gradient(
    steady_state: OneAssetHANKSteadyState, weights: ArrayLike,
) -> HANKConsumptionGradientResult:
    """Differentiate a scalar consumption response with respect to the shock path.

    Supply a calibrated one-asset equilibrium and a finite real vector of T >= 2
    weights. The steady state must satisfy the consumption moment checks,
    including Euler KKT error <= 0.01 and upper-grid mass <= 1e-8.
    No normalization or discounting is applied. For a perturbation
    ``shock`` in decimal rate units, ``gradient @ shock`` gives the linearized
    weighted sum of deviations of aggregate consumption from steady state.

    For equilibrium A x + B shock = 0 and consumption C x + D shock, solve
    A.T lambda = C.T weights once. The direct term D.T weights holds aggregate
    unknowns fixed. The equilibrium feedback is -B.T lambda. The initial
    distribution and terminal marginal value are fixed. Household derivatives
    use the model's finite differences and fixed lottery brackets.

    Raises ValueError for invalid inputs and RuntimeError if the dense system
    is numerically singular, nonfinite or fails its normwise backward check.
    """
    w = real_vector(weights, "weights")
    t = len(w)
    if t < 2:
        raise ValueError("weights must have length at least 2")
    if not isinstance(steady_state, OneAssetHANKSteadyState):
        raise ValueError("a converged OneAssetHANKSteadyState is required")
    # The mutable household cache is keyed by horizon alone. Rebuild it from
    # a validated snapshot without reading or modifying the caller's cache.
    ss = deepcopy(replace(steady_state, _jacobians={}))
    _steady_checks(ss)
    A, B, outcomes, external, _, _ = _linear_system(ss, t)
    C, D = outcomes["C"], external["C"]
    if any(not np.isfinite(m).all() for m in (A, B, C, D)):
        raise RuntimeError("nonfinite linearized HANK system")

    with warnings.catch_warnings():
        warnings.simplefilter("error", LinAlgWarning)
        try:
            factors = lu_factor(A)
        except LinAlgWarning as exc:
            raise RuntimeError("singular HANK system") from exc
    # Estimate 1 / cond_1(A) = 1 / cond_inf(A.T) from the existing LU.
    norm = float(np.linalg.norm(A, 1))
    gecon = get_lapack_funcs("gecon", (A,))
    rcond, info = gecon(factors[0], norm)
    if info or not np.isfinite(rcond) or rcond <= len(A) * np.finfo(float).eps:
        raise RuntimeError("numerically singular HANK system")

    with np.errstate(over="ignore", invalid="ignore"):
        rhs = C.T @ w
        if not np.isfinite(rhs).all():
            raise RuntimeError("nonfinite HANK adjoint right-hand side")
        adjoint = lu_solve(factors, rhs, trans=1)
        residual = float(np.max(abs(A.T @ adjoint - rhs)))
        scale = float(norm * np.max(abs(adjoint)) + np.max(abs(rhs)))
        direct = D.T @ w
        equilibrium = -(B.T @ adjoint)
        gradient = direct + equilibrium
    if not np.isfinite([residual, scale]).all() or not np.isfinite(gradient).all():
        raise RuntimeError("nonfinite HANK adjoint result")
    error = residual / scale if scale else residual
    if error > 1e-10:
        raise RuntimeError(f"HANK adjoint backward error {error:.3g} exceeds 1e-10")
    return HANKConsumptionGradientResult(
        w, gradient, direct, equilibrium, adjoint, residual, error, float(rcond),
    )
