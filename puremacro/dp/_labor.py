"""Endogenous grid method with separable hours disutility and a unit time budget."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _allocation(resources, wage, gamma, chi, nu):
    """Solve c = B + w n and chi n**nu = w c**(-gamma) at interior hours.

    B is after saving and before labor earnings. A negative B is feasible
    when full earnings cover the difference. The household has one unit of
    time. At full hours the marginal gain from working may be positive.
    """
    full = resources + wage
    if np.any(full <= 1.e-10):
        raise ValueError("full labor income cannot finance this saving choice")
    if gamma == nu:
        # c**2 - B*c - w*(w/chi)**(1/nu) = 0. Use the conjugate
        # root when B < 0 to avoid subtracting nearly equal values.
        scale = (wage / chi) ** (1 / nu)
        twice = 2 * wage * scale
        d = np.sqrt(resources**2 + 2 * twice)
        c = np.minimum(full, np.where(
            resources >= 0, (resources + d) / 2, twice / (d - np.minimum(resources, 0))
        ))
        n = np.minimum(1., scale / c)
    else:
        # Divide consumption and earnings w*n by their common level at B=0.
        # The smaller quantity is exp(t), the larger is exp(t)+d. The log
        # FOC t+k*log(exp(t)+d)=0 is increasing and convex. Starting Newton
        # from an upper bound keeps iterates above the root, even for B<0.
        scale = np.exp(((1 + nu) * np.log(wage) - np.log(chi)) / (gamma + nu))
        d = np.abs(resources) / scale
        k = np.where(resources >= 0, gamma / nu, nu / gamma)
        t = -k * np.log(np.maximum(1., d))
        for _ in range(16):
            y = np.exp(t)
            gap = t + k * np.log(y + d)
            if np.max(abs(gap)) < 1.e-13:
                # Avoid subtraction when the household needs to work to consume.
                small = scale * y
                n = np.minimum(1., (small + np.maximum(-resources, 0.)) / wage)
                c = np.minimum(full, small + np.maximum(resources, 0.))
                break
            t -= gap * (y + d) / ((1 + k) * y + d)
        else:
            # Extreme exponent ratios can leave the log residual at its
            # roundoff floor. Fall back to the bracket in feasible hours.
            lo = np.maximum(0., -resources / wage)
            hi = np.ones_like(lo)
            for _ in range(49):
                mid = (lo + hi) / 2
                cost = chi * mid**nu * np.maximum(resources + wage * mid, 0.)**gamma
                lo, hi = np.where(cost < wage, mid, lo), np.where(cost < wage, hi, mid)
            n = np.where(chi * full**gamma <= wage, 1., (lo + hi) / 2)
            c = resources + wage * n
    if not np.isfinite(c).all() or not np.isfinite(n).all() or np.any(c <= 1.e-10):
        raise ValueError("unresolved static consumption and hours")
    return c, n


def labor_step(m, transfer, wage, gross, rhs):
    """Invert the Euler equation, interpolate saving, then solve hours exactly."""
    chi, nu = m.labor
    c = rhs ** (-1. / m.gamma)
    n = np.minimum(1., (wage * rhs / chi) ** (1. / nu))
    a = m.assets
    endogenous = (a[:, None] + c - wage * n - transfer) / gross
    if not np.isfinite(endogenous).all() or np.any(np.diff(endogenous, axis=0) <= 0):
        raise ValueError("labor EGM requires a strictly increasing endogenous grid")
    s = np.empty_like(c)
    for j in range(len(wage)):
        s[:, j] = np.interp(a, endogenous[:, j], a)
    # Interpolating saving in both the interior and the debt-constrained
    # region keeps the budget and the hours FOC simultaneous at actual nodes.
    c, n = _allocation(gross * a[:, None] + transfer - s, wage, m.gamma, chi, nu)
    return c, s, n


def stationary_labor(m, transfer, wage, gross):
    """Stationary policy iteration at fixed prices, without random draws."""
    c, _ = _allocation(
        gross * m.assets[:, None] + transfer - m.assets[0], wage, m.gamma, *m.labor
    )
    for _ in range(m.egm_max_iter):
        rhs = m.beta * gross * (c ** (-m.gamma) @ m.P.T)
        updated, s, n = labor_step(m, transfer, wage, gross, rhs)
        if np.max(np.abs(updated - c)) < m.egm_tol:
            return updated, s, n
        c = updated
    raise RuntimeError(f"labor EGM did not converge in {m.egm_max_iter} iterations")


@dataclass(frozen=True)
class _LaborAudit:
    """Keep prices and preferences for rechecking the public policies.

    No duplicate policy arrays or reference to the mutable source model.
    Wage and transfer axes are date, type, shock even for singleton axes.
    """

    shape: tuple[int, ...]
    assets: np.ndarray
    wage: np.ndarray
    transfer: np.ndarray
    gamma: float
    labor: tuple[float, float]

    @classmethod
    def capture(cls, model, hours, wage, transfer):
        if hours is None:
            return None

        def snapshot(values):
            saved = values.copy()
            saved.setflags(write=False)
            return saved

        return cls(model._public(hours).shape, snapshot(model.assets),
                   snapshot(wage), snapshot(transfer), model.gamma, model.labor)

    def errors(self, c, s, hours, rate):
        dates, types, shocks = self.wage.shape
        shape = (dates, types, len(self.assets), shocks)
        # Restore singleton date/type axes removed from public results.
        policies = (np.asarray(x).reshape(shape) for x in (c, s, hours))
        return _residuals(self, *policies, np.atleast_1d(rate), self.wage, self.transfer)


def _residuals(m, c, s, hours, rate, wage, transfer):
    chi, nu = m.labor
    gap = c + s - ((1 + rate)[:, None, None, None] * m.assets[:, None]
                   + transfer[:, :, None, :] + wage[:, :, None, :] * hours)
    wedge = 1 - chi * hours**nu * c**m.gamma / wage[:, :, None, :]
    violation = np.where(hours == 1., np.minimum(wedge, 0.), wedge)
    axes = (1, 2, 3)
    budget = np.max(abs(gap), axis=axes)
    error = np.max(abs(violation), axis=axes)
    return budget, error


def labor_errors(m, c, s, hours, rate, wage, transfer):
    """Enforce the budget and complementary hours conditions during a solve."""
    if not np.isfinite(hours).all() or np.any((hours <= 0) | (hours > 1)):
        raise RuntimeError("hours violate the unit time budget")
    budget, error = _residuals(m, c, s, hours, rate, wage, transfer)
    if not np.isfinite(budget + error).all() or budget.max() > 1e-9 or error.max() > 1e-8:
        raise RuntimeError("household budget or intratemporal labor condition failed")
    return budget, error
