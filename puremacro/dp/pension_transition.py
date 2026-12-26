"""Perfect-foresight pension transitions from inherited assets and claims.

Period t opens with physical capital K and the subset D belonging to estates.
Survivors own K-D. Each cohort solves from its observed position in the old
stationary population, with future prices common across generations.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import newton_krylov, root

from puremacro._quality import SolutionQuality
from puremacro.core.results import _TabularResultMixin

from ._saving import levels
from .lifecycle import _equivalent, _felicity, _forward, _step
from .pension_ge import (
    PensionEquilibrium,
    _Policy,
    _smooth_ev1_forward,
    _smooth_ev1_step,
    resolve_ev1_homotopy_schedule,
)

__all__ = ["PensionTransition", "pension_transition"]


def _endpoints(base, end, plan):
    if not isinstance(base, PensionEquilibrium) or not isinstance(end, PensionEquilibrium):
        raise TypeError("initial and terminal must be stationary pension equilibria")
    base.validate(strict=True)
    plan.check(base.household.model)
    end.validate(strict=True)
    h_horizon = base.household.model.horizon
    expected = replace(
        base.household.model,
        pension=(plan.pension,) * h_horizon,
        wage=(end.wage,) * h_horizon,
        gross_return=(end.gross_return,) * h_horizon,
        tax=(end.tax,) * h_horizon,
    )
    if (expected != end.household.model or any(getattr(base.economy, key) != getattr(end.economy, key)
                                               for key in ("alpha", "depreciation", "tfp"))):
        raise ValueError("terminal must change only the base pension and equilibrium prices")


def _continuation(end):
    # The Bellman kernel works with utility before the display normalization.
    m = end.household.model
    v = np.zeros((m.horizon+1, *m._shape[1:]))
    for j in reversed(range(m.horizon)):
        v[j] = _step(m, j, v[j+1])[0]
    return v


def _decisions(m, plan, continuation, w, gross, tax):
    T = plan.periods
    J, S, A = m._shape
    z = len(m.initial)
    ages = np.arange(J)
    shape = T, J, S, A
    c, n, benefits = (np.zeros(shape) for _ in range(3))
    index, retired = np.zeros(shape, dtype=int), np.zeros(shape, dtype=bool)
    weight = np.zeros(shape)
    old = m.pension[m._start]
    factors = np.asarray(m.claim_factors)
    for entry in range(1-J, T):
        # One diagonal of the (calendar time, age) array per cohort. Clipped
        # prices outside the diagonal are placeholders never used by _step.
        times = entry+ages
        p = times.clip(0, T-1)
        if plan.protect:
            dates = entry+m._start+np.arange(len(factors))
            claim = factors*np.where(dates < plan.start, old, plan.pension)
            pension = np.ones(J)
        else:
            claim = factors
            pension = np.where(times < plan.start, old, plan.pension)
        h = replace(m, wage=w[p], gross_return=gross[p], tax=tax[p],
                    claim_factors=claim, pension=pension)
        last = min(J, T-entry)
        v = continuation[last]
        for j in range(last-1, max(-entry, 0)-1, -1):
            t = entry+j
            v, c[t, j], n[t, j], index[t, j], retired[t, j], weight[t, j] = _step(h, j, v)
            benefits[t, j, z:] = (claim*pension[j])[:, None]
            if m.eligibility <= m.first_age+j <= m.mandatory:
                benefits[t, j, :z] = benefits[t, j, z+j-m._start]
    return c, n, benefits*retired, index, retired, weight


def _propagate(h, index, retired, weight):
    m = h.model
    d = np.zeros((len(index)+1, *m._shape))
    d[0] = h.distribution
    d[1:, 0] = h.distribution[0]
    for t in range(len(index)):
        for j in range(m.horizon-1):
            d[t+1, j+1] = _forward(m, j, d[t, j], index[t, j], retired[t, j], weight[t, j])
    return d


def _accounts(base, x, w, gross, d, c, n, benefits, index, retired, weight):
    h, e = base.household, base.economy
    m = h.model
    z = len(m.initial)
    grid = np.asarray(m.assets)
    net = np.outer(m.efficiency, m.productivity)

    def mean(v):
        return (d[:-1]*v).sum(axis=(2, 3))

    by_age = dict(owners=mean(grid), saving=mean(levels(grid, index, weight)), consumption=mean(c),
                  hours=mean(n), pensions=mean(benefits), retired=mean(retired),
                  claims=(d[:-1, :, :z]*retired[:, :, :z]).sum(axis=(2, 3)),
                  inherited_claims=d[:-1, :, z:].sum(axis=(2, 3)),
                  labor=(d[:-1, :, :z]*net[None, :, :, None]*n[:, :, :z]).sum(axis=(2, 3)),
                  upper_mass=mean((index == len(grid)-1)+weight*(index == len(grid)-2)))
    by_age["exit_assets"] = by_age["saving"]*(1-np.asarray(m.survival))
    a = {key: v @ h._alive for key, v in by_age.items() if key != "upper_mass"}
    L = a["labor"]
    K = np.r_[base.capital, a["saving"][:-1]]
    D = np.r_[base.estates/base.gross_return, a["exit_assets"][:-1]]
    if np.min(L) <= 0 or np.min(K) <= 0 or np.min(a["pensions"]) <= 0:
        raise ValueError("transition requires positive effective labor, capital and pension spending")
    Y = e.tfp*K**e.alpha*L**(1-e.alpha)
    k, tax = x.T
    a.update(capital=K, estate_principal=D, ratio=k, tax=tax, wage=w, gross_return=gross,
             output=Y, payroll=w*L*tax, estates=gross*D, balance=w*L*tax+gross*D-a["pensions"],
             goods_gap=Y+(1-e.depreciation)*K-a["consumption"]-a["saving"])
    period = pd.RangeIndex(len(x), name="period")
    labels = pd.MultiIndex.from_product([period, m.first_age+np.arange(m.horizon)],
                                         names=["period", "age"])
    profile = pd.DataFrame({k: v.ravel() for k, v in by_age.items()}, index=labels)
    return pd.DataFrame(a, index=period), profile


def _markets(path):
    demand = path.ratio*path.labor
    return dict(capital=(path.capital-demand)/np.minimum(1., demand),
                government=path.balance/np.minimum(1., path.pensions),
                goods=path.goods_gap/np.minimum(1., path.output))


def _welfare(base, end, d, c, n):
    """Compare only remaining lifetimes, including decisions beyond the price path."""
    h = base.household
    m = h.model
    J = m.horizon
    tail = end.household

    def moments(mass, cons, hours):
        cons = np.where(mass > 0, cons, 1.)
        return np.array([np.sum(mass*v) for v in
                         (cons**(1-m.gamma), m.chi*hours**(1+m.nu)/(1+m.nu),
                          _felicity(cons, m.gamma))])

    baseline = np.zeros((J+1, 3))
    for j in reversed(range(J)):
        baseline[j] = (moments(h.distribution[j], h.consumption[j], h.hours[j])
                       + m.beta*m.survival[j]*baseline[j+1])
    rows = []
    T = len(c)
    for entry in range(1-J, T):
        first = max(0, -entry)
        candidate = np.zeros(3)
        weight = 1.
        for j in range(first, J):
            t = entry+j
            if t < T:
                mass = d[t, j]
                flows = moments(mass, c[t, j], n[t, j])
            else:
                if t == T:
                    mass = d[T, j]
                else:
                    mass = _forward(m, j-1, mass, tail.policy_index[j-1], tail.retired[j-1],
                                    tail.policy_weight[j-1])
                flows = moments(mass, tail.consumption[j], tail.hours[j])
            candidate += weight*flows
            weight *= m.beta*m.survival[j]
        rows.append((entry, m.first_age+first, J-first,
                     100*_equivalent(m.gamma, baseline[first], candidate)))
    return pd.DataFrame(rows, columns=["entry", "first_age", "remaining", "cev_percent"]).set_index("entry")


def _tail(path, d, end):
    # Stocks available at the opening of T, before the first imposed terminal prices.
    last = path.iloc[-1]
    return max(float(np.abs(d[-1]-end.household.distribution).sum(axis=(1, 2)).max()/2),
               abs(last.saving-end.capital)/min(1., end.capital),
               abs(last.exit_assets-end.estates/end.gross_return)/min(1., end.capital))


def _evaluate(base, plan, continuation, x):
    e = base.economy
    k, tax = x.T
    w = e.tfp*(1-e.alpha)*k**e.alpha
    gross = 1-e.depreciation+e.alpha*e.tfp*k**(e.alpha-1)
    c, n, benefits, index, retired, weight = _decisions(base.household.model, plan, continuation, w, gross, tax)
    d = _propagate(base.household, index, retired, weight)
    path, profile = _accounts(base, x, w, gross, d, c, n, benefits, index, retired, weight)
    return path, profile, d, c, n, index, retired, weight


@dataclass(frozen=True)
class PensionTransition(SolutionQuality, _TabularResultMixin):
    """A dated allocation. Distribution is conditional on age, including the opening of T.

    The by_age table reports conditional means. The path sums across ages
    with survival weights. Each row of cohorts compares remaining utility
    with continuation of the initial plan, in percent of baseline consumption.
    """

    initial: PensionEquilibrium
    terminal: PensionEquilibrium
    plan: _Policy
    path: pd.DataFrame
    by_age: pd.DataFrame
    distribution: np.ndarray
    consumption: np.ndarray
    hours: np.ndarray
    policy_index: np.ndarray
    retired: np.ndarray
    cohorts: pd.DataFrame
    residual_history: tuple[float, ...]
    tail_error: float

    # Preserve the previous constructor for a discrete grid solution.
    policy_weight: np.ndarray = field(default_factory=lambda: np.empty(0), kw_only=True)
    sigma_eps: float | None = field(default=None, kw_only=True)
    homotopy_schedule: tuple[float, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if (isinstance(self.policy_weight, np.ndarray) and self.policy_weight.size == 0
                and self.initial.household.model.saving == "discrete"):
            object.__setattr__(self, "policy_weight", np.zeros_like(self.consumption))

    @property
    def saving(self) -> np.ndarray:
        """Dated individual saving in goods, before the next distribution is projected."""
        return levels(np.asarray(self.initial.household.model.assets), self.policy_index, self.policy_weight)

    def _collect(self, audit):
        if self.sigma_eps is not None:
            gaps = _markets(self.path)
            for name, gap in gaps.items():
                audit.error(name, gap, self.plan.tol, "Dated market clearing under smooth EV1 homotopy")
            audit.error(
                "ownership",
                (self.path.capital - self.path.owners - self.path.estate_principal) / self.path.capital,
                1e-10,
                "Physical capital belongs to survivors and estates",
            )
            audit.error("terminal", self.tail_error, self.plan.tail_tol, "Terminal stock and distribution convergence")
            audit.add("homotopy", "info", f"Smooth EV1 DC-EGM homotopy sigma_eps={self.sigma_eps:g}, schedule={self.homotopy_schedule}")
            return
        b, e, plan = self.initial, self.terminal, self.plan
        try:
            _endpoints(b, e, plan)
            x = self.path[["ratio", "tax"]].to_numpy(dtype=float)
            if (x.shape != (plan.periods, 2) or not np.isfinite(x).all() or (x[:, 0] <= 0).any()
                    or (x[:, 1] < 0).any() or (x[:, 1] >= 1).any()):
                raise ValueError("invalid dated prices")
            path, ages, d, c, n, index, retired, weight = _evaluate(b, plan, _continuation(e), x)
            cohorts = _welfare(b, e, d, c, n)
            hist = np.asarray(self.residual_history, dtype=float)
            for label, reported, expected in (
                ("accounts", self.path, path), ("by_age", self.by_age, ages),
                ("welfare", self.cohorts, cohorts),
            ):
                ok = (reported.index.equals(expected.index) and reported.columns.equals(expected.columns)
                      and np.allclose(reported.to_numpy(), expected.to_numpy(), rtol=1e-12, atol=1e-12))
                audit.flag(label, ok, "Reconstructed from the optimal dated household plans")
            for label, reported, expected in (
                ("saving_weight", self.policy_weight, weight),
                ("saving_policy", self.policy_index, index), ("claims", self.retired, retired),
                ("distribution", self.distribution, d), ("consumption", self.consumption, c),
                ("hours", self.hours, n),
            ):
                audit.flag(label, np.array_equal(reported, expected), "Backward and forward replay")
            gaps = _markets(path)
            err = max(abs(v).max() for v in gaps.values())
            audit.flag("history", hist.ndim == 1 and 1 <= hist.size <= plan.max_iter
                       and np.isfinite(hist).all() and (hist >= 0).all() and abs(hist[-1]-err) < 1e-12,
                       "Last entry matches the maximum scaled market error")
            for name, gap in gaps.items():
                audit.error(name, gap, plan.tol, "Dated market clearing per entrant and relative to scale")
            audit.error("ownership", (path.capital-path.owners-path.estate_principal)/path.capital,
                        1e-10, "Physical capital belongs to survivors and estates")
            audit.error("upper_mass", ages.upper_mass, 1e-6, "Conditional probability at the asset ceiling")
            tail = _tail(path, d, e)
            audit.error("terminal", tail, plan.tail_tol, "Opening stocks and worst age total variation at T")
            audit.error("tail_report", self.tail_error-tail, 1e-12, "Reported terminal error")
            audit.add("scope", "info", "Finite asset grid and imposed terminal prices. Check longer horizons.")
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError) as exc:
            audit.flag("transition", False, f"Unable to replay transition: {exc}")


def _smooth_continuation(end: PensionEquilibrium, sigma_eps: float) -> np.ndarray:
    m = end.household.model
    v = np.zeros((m.horizon + 1, *m._shape[1:]), dtype=float)
    for j in reversed(range(m.horizon)):
        v[j] = _smooth_ev1_step(m, j, v[j + 1], sigma_eps)[0]
    return v


def _choices_batched_t(
    a: np.ndarray,
    width: np.ndarray,
    beta_surv: float,
    gamma: float,
    chi: float,
    nu: float,
    gross_rows: np.ndarray,
    continuation: np.ndarray,
    income: np.ndarray,
    price: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized continuous-saving DC-EGM segment search batched across all ``T`` dates at age ``j``."""
    from ._labor import _allocation

    cash = gross_rows[:, None] * a[None, :]
    count, size = continuation.shape
    slope = beta_surv * np.diff(continuation, axis=1) / width
    w = price[:, None]
    positive = slope > 0.0
    c_star = np.where(positive, slope, 1.0) ** (-1.0 / gamma)
    n_star = np.minimum(1.0, (w * np.maximum(slope, 0.0) / chi) ** (1.0 / nu))
    boundary = np.where(positive, c_star - w * n_star, np.inf)
    left = a[:-1] + boundary
    right = a[1:] + boundary

    low = np.empty((count, 2 * size - 1), dtype=int)
    high = np.empty_like(low)
    for row in range(count):
        funds_r = cash[row] + income[row]
        low[row, 0], high[row, -1] = 0, size
        low[row, 2::2] = np.searchsorted(funds_r, right[row])
        high[row, :-1:2] = np.searchsorted(funds_r, left[row], side="right")
        low[row, 1::2] = high[row, :-1:2]
        high[row, 1::2] = low[row, 2::2]

    lengths = np.maximum(high - low, 0).ravel()
    group = np.repeat(np.arange(lengths.size), lengths)
    row_idx, code = divmod(group, 2 * size - 1)
    i = low.ravel()[group] + np.arange(len(group)) - (lengths.cumsum() - lengths)[group]
    j_idx, interior = divmod(code, 2)
    spread = np.minimum(j_idx, size - 2)
    funds = cash[row_idx, i] + income[row_idx]
    weight = np.where(interior, (funds - left[row_idx, spread]) / width[spread], 0.0).clip(0.0, 1.0)
    up = weight == 1.0
    j_idx += up
    weight[up] = 0.0
    resources = funds - levels(a, j_idx, weight)
    wage_c = price[row_idx]
    c = resources + wage_c
    if (c <= 0.0).any():
        raise ArithmeticError("infeasible continuous saving candidate")
    n = np.zeros_like(c)
    if np.any(price):
        cap = chi * (c ** gamma) <= wage_c
        n[cap] = 1.0
        interior_hours = (wage_c > 0.0) & ~cap
        if interior_hours.any():
            c[interior_hours], n[interior_hours] = _allocation(
                resources[interior_hours], wage_c[interior_hours], gamma, chi, nu
            )
    future = continuation[row_idx, j_idx]
    future += weight * (continuation[row_idx, np.minimum(j_idx + 1, size - 1)] - future)
    value = (
        _felicity(c, gamma)
        - chi * (n ** (1.0 + nu)) / (1.0 + nu)
        + beta_surv * future
    )
    best = np.full_like(continuation, -np.inf)
    np.maximum.at(best, (row_idx, i), value)
    if not np.isfinite(best).all():
        raise ArithmeticError("unresolved continuous saving maximum")
    match = np.flatnonzero(value == best[row_idx, i])
    choice = np.full_like(best, len(group), dtype=int)
    np.minimum.at(choice, (row_idx[match], i[match]), match)
    return best, c[choice], n[choice], j_idx[choice], weight[choice]


def _batch_lottery_2d(
    lower_2d: np.ndarray,
    wt_2d: np.ndarray,
    prob_2d: np.ndarray,
    n_a: int,
) -> np.ndarray:
    """Vectorized 1D lottery push across ``M`` batched distributions simultaneously."""
    m_rows = lower_2d.shape[0]
    if m_rows == 0:
        return np.zeros((0, n_a), dtype=float)
    out = np.zeros((m_rows, n_a), dtype=float)
    r_idx = np.broadcast_to(np.arange(m_rows)[:, None], lower_2d.shape)
    up_m = prob_2d * wt_2d
    np.add.at(out, (r_idx, lower_2d), prob_2d - up_m)
    np.add.at(out, (r_idx, np.minimum(lower_2d + 1, n_a - 1)), up_m)
    return out


def _smooth_evaluate_transition(
    base: PensionEquilibrium,
    end: PensionEquilibrium,
    plan: _Policy,
    continuation: np.ndarray,
    x: np.ndarray,
    sigma_eps: float,
):
    """Exact backward EV1 DC-EGM + branch-split forward cohort lottery propagation across dates ``0..T-1``."""
    e = base.economy
    m = base.household.model
    T = plan.periods
    J, S, A = m._shape
    z = len(m.initial)
    shape = (T, J, S, A)

    k_vec, tax_vec = x.T
    w_vec = e.tfp * (1.0 - e.alpha) * (k_vec ** e.alpha)
    gross_vec = 1.0 - e.depreciation + e.alpha * e.tfp * (k_vec ** (e.alpha - 1.0))

    cw, nw, wtw, cr, wtr, pcl, benefits_all = (np.zeros(shape, dtype=float) for _ in range(7))
    idxw, idxr = np.zeros(shape, dtype=int), np.zeros(shape, dtype=int)

    old_pen = m.pension[m._start]
    factors = np.asarray(m.claim_factors, dtype=float)
    n_cf = len(factors)
    a_arr = np.asarray(m.assets, dtype=float)
    width_a = np.diff(a_arr)
    prod_arr = np.asarray(m.productivity, dtype=float)
    trans_arr = np.asarray(m.transition, dtype=float)
    t_range = np.arange(T)

    # Calendar-by-age batched backward induction: 14 vectorized steps instead of 97 * 14 scalar calls
    v_next_cal = np.zeros((T, S, A), dtype=float)
    for j in range(J - 1, -1, -1):
        age = m.first_age + j
        k_ret = max(0, min(j - m._start + 1, n_cf))
        work = z if age < m.mandatory else 0
        n_active = work + k_ret

        if plan.protect:
            dates_all = (t_range[:, None] - j) + m._start + np.arange(n_cf)[None, :]
            all_ret_ben_t = factors[None, :] * np.where(dates_all < plan.start, old_pen, plan.pension)
        else:
            pen_t = np.where(t_range < plan.start, old_pen, plan.pension)
            all_ret_ben_t = pen_t[:, None] * factors[None, :]

        benefits_all[:, j, z:, :] = all_ret_ben_t[:, :, None]

        inputs_b = np.empty((T, n_active, A), dtype=float)
        income_b = np.zeros((T, n_active), dtype=float)
        wage_b = np.zeros((T, n_active), dtype=float)
        gross_b = np.broadcast_to(gross_vec[:, None], (T, n_active)).reshape(T * n_active)

        if work:
            inputs_b[:, :z, :] = np.matmul(trans_arr[None, :, :], v_next_cal[:, :z, :])
            wage_b[:, :z] = (w_vec * m.efficiency[j] * (1.0 - tax_vec))[:, None] * prod_arr[None, :]
        if k_ret:
            inputs_b[:, work:, :] = v_next_cal[:, z : z + k_ret, :]
            income_b[:, work:] = all_ret_ben_t[:, :k_ret]

        v_act, c_act, n_act, idx_act, wt_act = _choices_batched_t(
            a_arr,
            width_a,
            float(m.beta * m.survival[j]),
            float(m.gamma),
            float(m.chi),
            float(m.nu),
            gross_b,
            inputs_b.reshape(T * n_active, A),
            income_b.reshape(T * n_active),
            wage_b.reshape(T * n_active),
        )

        rows = slice(z - work, z + k_ret)
        v_raw_j = np.zeros((T, S, A), dtype=float)
        c_raw_j = np.zeros((T, S, A), dtype=float)
        n_raw_j = np.zeros((T, S, A), dtype=float)
        idx_raw_j = np.zeros((T, S, A), dtype=int)
        wt_raw_j = np.zeros((T, S, A), dtype=float)

        v_raw_j[:, rows, :] = v_act.reshape(T, n_active, A)
        c_raw_j[:, rows, :] = c_act.reshape(T, n_active, A)
        n_raw_j[:, rows, :] = n_act.reshape(T, n_active, A)
        idx_raw_j[:, rows, :] = idx_act.reshape(T, n_active, A)
        wt_raw_j[:, rows, :] = wt_act.reshape(T, n_active, A)

        v_out_j = v_raw_j.copy()
        cw[:, j] = c_raw_j
        nw[:, j] = n_raw_j
        idxw[:, j] = idx_raw_j
        wtw[:, j] = wt_raw_j

        cr_j = c_raw_j.copy()
        idxr_j = idx_raw_j.copy()
        wtr_j = wt_raw_j.copy()
        pcl_j = np.zeros((T, S, A), dtype=float)
        if k_ret:
            pcl_j[:, z : z + k_ret, :] = 1.0

        if m.eligibility <= age <= m.mandatory:
            claim = z + j - m._start
            cr_j[:, :z, :] = c_raw_j[:, claim : claim + 1, :]
            idxr_j[:, :z, :] = idx_raw_j[:, claim : claim + 1, :]
            wtr_j[:, :z, :] = wt_raw_j[:, claim : claim + 1, :]
            if age == m.mandatory:
                pcl_j[:, :z, :] = 1.0
                v_out_j[:, :z, :] = v_raw_j[:, claim : claim + 1, :]
            else:
                vw = v_raw_j[:, :z, :]
                vr = np.broadcast_to(v_raw_j[:, claim : claim + 1, :], vw.shape)
                vmax = np.maximum(vw, vr)
                ew = np.exp((vw - vmax) / sigma_eps)
                er = np.exp((vr - vmax) / sigma_eps)
                tot = ew + er
                pcl_j[:, :z, :] = er / tot
                v_out_j[:, :z, :] = vmax + sigma_eps * np.log(tot)
            benefits_all[:, j, :z, :] = pcl_j[:, :z, :] * benefits_all[:, j, claim : claim + 1, :]

        cr[:, j] = cr_j
        idxr[:, j] = idxr_j
        wtr[:, j] = wtr_j
        pcl[:, j] = pcl_j

        if j > 0:
            v_next_cal = np.empty((T, S, A), dtype=float)
            v_next_cal[:-1] = v_out_j[1:]
            v_next_cal[-1] = continuation[j]

    # Batched branch-split forward propagation across all T dates per age j (13 steps total)
    d = np.zeros((T + 1, J, S, A), dtype=float)
    d[0] = base.household.distribution
    d[1:, 0] = base.household.distribution[0]
    trans_T = trans_arr.T[None, :, :]
    for j in range(J - 1):
        mass_tj = d[:T, j]
        out_tj = np.zeros((T, S, A), dtype=float)

        stay_mass = mass_tj[:, :z, :] * (1.0 - pcl[:, j, :z, :])
        staying = _batch_lottery_2d(
            idxw[:, j, :z, :].reshape(T * z, A),
            wtw[:, j, :z, :].reshape(T * z, A),
            stay_mass.reshape(T * z, A),
            A,
        ).reshape(T, z, A)
        out_tj[:, :z, :] = np.matmul(trans_T, staying)

        if S > z:
            out_tj[:, z:, :] = _batch_lottery_2d(
                idxr[:, j, z:, :].reshape(T * (S - z), A),
                wtr[:, j, z:, :].reshape(T * (S - z), A),
                mass_tj[:, z:, :].reshape(T * (S - z), A),
                A,
            ).reshape(T, S - z, A)

        if m._start <= j <= m.mandatory - m.first_age:
            claim_row = z + j - m._start
            claim_mass = mass_tj[:, :z, :] * pcl[:, j, :z, :]
            claimed_moved = _batch_lottery_2d(
                idxr[:, j, :z, :].reshape(T * z, A),
                wtr[:, j, :z, :].reshape(T * z, A),
                claim_mass.reshape(T * z, A),
                A,
            ).reshape(T, z, A)
            out_tj[:, claim_row, :] += claimed_moved.sum(axis=1)

        d[1:, j + 1] = out_tj

    a_grid = np.asarray(m.assets, dtype=float)
    sav_w = levels(a_grid, idxw, wtw)
    sav_r = levels(a_grid, idxr, wtr)

    exp_c = cr.copy()
    exp_sav = sav_r.copy()
    exp_n = np.zeros(shape, dtype=float)
    p_w = pcl[:, :, :z, :]
    exp_c[:, :, :z, :] = (1.0 - p_w) * cw[:, :, :z, :] + p_w * cr[:, :, :z, :]
    exp_sav[:, :, :z, :] = (1.0 - p_w) * sav_w[:, :, :z, :] + p_w * sav_r[:, :, :z, :]
    exp_n[:, :, :z, :] = (1.0 - p_w) * nw[:, :, :z, :]

    # Encode expected saving on grid for .policy_index / .policy_weight
    n_a = len(a_grid)
    j_enc = np.clip(np.searchsorted(a_grid, exp_sav, side="right") - 1, 0, n_a - 2)
    w_enc = np.clip((exp_sav - a_grid[j_enc]) / (a_grid[j_enc + 1] - a_grid[j_enc]), 0.0, 1.0)
    ret_bool = pcl >= 0.5

    net = np.outer(m.efficiency, m.productivity)

    def _mean(v_arr: np.ndarray) -> np.ndarray:
        return (d[:-1] * v_arr).sum(axis=(2, 3))

    by_age = dict(
        owners=_mean(a_grid),
        saving=_mean(exp_sav),
        consumption=_mean(exp_c),
        hours=_mean(exp_n),
        pensions=_mean(benefits_all),
        retired=_mean(pcl),
        claims=(d[:-1, :, :z] * pcl[:, :, :z]).sum(axis=(2, 3)),
        inherited_claims=d[:-1, :, z:].sum(axis=(2, 3)),
        labor=(d[:-1, :, :z] * net[None, :, :, None] * exp_n[:, :, :z]).sum(axis=(2, 3)),
        upper_mass=_mean((j_enc == n_a - 1) + w_enc * (j_enc == n_a - 2)),
    )
    by_age["exit_assets"] = by_age["saving"] * (1.0 - np.asarray(m.survival))
    alive = base.household._alive
    agg = {key: v @ alive for key, v in by_age.items() if key != "upper_mass"}
    L = agg["labor"]
    K = np.r_[base.capital, agg["saving"][:-1]]
    D = np.r_[base.estates / base.gross_return, agg["exit_assets"][:-1]]
    if np.min(L) <= 0 or np.min(K) <= 0 or np.min(agg["pensions"]) <= 0:
        raise ValueError("transition requires positive effective labor, capital and pension spending")
    Y = e.tfp * (K ** e.alpha) * (L ** (1.0 - e.alpha))
    agg.update(
        capital=K,
        estate_principal=D,
        ratio=k_vec,
        tax=tax_vec,
        wage=w_vec,
        gross_return=gross_vec,
        output=Y,
        payroll=w_vec * L * tax_vec,
        estates=gross_vec * D,
        balance=w_vec * L * tax_vec + gross_vec * D - agg["pensions"],
        goods_gap=Y + (1.0 - e.depreciation) * K - agg["consumption"] - agg["saving"],
    )
    period = pd.RangeIndex(len(x), name="period")
    labels = pd.MultiIndex.from_product(
        [period, m.first_age + np.arange(m.horizon)], names=["period", "age"]
    )
    profile = pd.DataFrame({k: v.ravel() for k, v in by_age.items()}, index=labels)
    path_df = pd.DataFrame(agg, index=period)
    return path_df, profile, d, exp_c, exp_n, j_enc, ret_bool, w_enc, (cw, nw, cr, pcl)


def _smooth_transition_welfare(
    base: PensionEquilibrium,
    end: PensionEquilibrium,
    d: np.ndarray,
    branch_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sigma_eps: float,
) -> pd.DataFrame:
    """Exact remaining-lifetime CEV (%) across all inherited & newborn cohorts with EV1 entropy."""
    m = base.household.model
    J = m.horizon
    z = len(m.initial)
    cw, nw, cr, pcl = branch_arrays
    base_pl = base._smooth_plan
    end_pl = end._smooth_plan
    assert base_pl is not None and end_pl is not None

    def _flow_moments(mass: np.ndarray, cw_j: np.ndarray, nw_j: np.ndarray, cr_j: np.ndarray, p_j: np.ndarray) -> np.ndarray:
        p_w = p_j[:z, :]
        cw_s = np.where(mass > 0, np.maximum(cw_j, 1e-300), 1.0)
        cr_s = np.where(mass > 0, np.maximum(cr_j, 1e-300), 1.0)

        cpow = cr_s ** (1.0 - m.gamma)
        cpow[:z, :] = (1.0 - p_w) * (cw_s[:z, :] ** (1.0 - m.gamma)) + p_w * (cr_s[:z, :] ** (1.0 - m.gamma))

        uc = _felicity(cr_s, m.gamma)
        uc[:z, :] = (1.0 - p_w) * _felicity(cw_s[:z, :], m.gamma) + p_w * _felicity(cr_s[:z, :], m.gamma)

        with np.errstate(divide="ignore", invalid="ignore"):
            ent = np.where((p_w > 0.0) & (p_w < 1.0), -(p_w * np.log(p_w) + (1.0 - p_w) * np.log(1.0 - p_w)), 0.0)
        psi = np.zeros_like(cr_s)
        psi[:z, :] = (1.0 - p_w) * (m.chi * (nw_j[:z, :] ** (1.0 + m.nu)) / (1.0 + m.nu)) - sigma_eps * ent

        return np.array([float(np.sum(mass * cpow)), float(np.sum(mass * psi)), float(np.sum(mass * uc))], dtype=float)

    baseline = np.zeros((J + 1, 3), dtype=float)
    for j in reversed(range(J)):
        baseline[j] = (
            _flow_moments(base_pl.distribution[j], base_pl.c_work[j], base_pl.n_work[j], base_pl.c_ret[j], base_pl.claim_prob[j])
            + m.beta * m.survival[j] * baseline[j + 1]
        )

    T = len(cw)
    rows = []
    for entry in range(1 - J, T):
        first = max(0, -entry)
        cand = np.zeros(3, dtype=float)
        weight = 1.0
        mass = d[max(0, entry), first]
        for j in range(first, J):
            t = entry + j
            if t < T:
                mass = d[t, j]
                flows = _flow_moments(mass, cw[t, j], nw[t, j], cr[t, j], pcl[t, j])
            else:
                if t == T:
                    mass = d[T, j]
                else:
                    mass = _smooth_ev1_forward(
                        m,
                        j - 1,
                        mass,
                        end_pl.idx_work[j - 1],
                        end_pl.wt_work[j - 1],
                        end_pl.idx_ret[j - 1],
                        end_pl.wt_ret[j - 1],
                        end_pl.claim_prob[j - 1],
                    )
                flows = _flow_moments(mass, end_pl.c_work[j], end_pl.n_work[j], end_pl.c_ret[j], end_pl.claim_prob[j])
            cand += weight * flows
            weight *= m.beta * m.survival[j]
        rows.append((entry, m.first_age + first, J - first, 100.0 * _equivalent(m.gamma, baseline[first], cand)))
    return pd.DataFrame(rows, columns=["entry", "first_age", "remaining", "cev_percent"]).set_index("entry")


def _pension_transition_homotopy(
    initial: PensionEquilibrium,
    plan: _Policy,
    schedule: tuple[float, ...],
    terminal: PensionEquilibrium | None = None,
) -> PensionTransition:
    """Solve inherited-cohort pension transition along EV1 taste-shock scale homotopy schedule."""
    e = initial.economy
    x_warm: np.ndarray | None = None
    final_result: PensionTransition | None = None

    # When target sigma_eps is strictly positive (>= 0.01), the EV1 logit
    # transition fixed-point operator is already smooth; solve directly at the
    # target scale with Anderson Type-II multi-secant acceleration, falling back
    # to full multi-stage continuation only if needed.
    sig_target = float(schedule[-1])
    active_schedule = (sig_target,) if sig_target >= 0.01 else schedule
    final_tol = min(float(plan.tol), 1e-11)

    for idx_s, sig_val in enumerate(active_schedule):
        is_last = idx_s == len(active_schedule) - 1
        stage_tol = final_tol if is_last else max(final_tol * 100.0, 1e-5)

        if is_last and initial.sigma_eps is not None and abs(initial.sigma_eps - sig_val) <= 1e-15:
            base_s = initial
        else:
            base_s = e.steady_state(
                ratio_bracket=initial.ratio_bracket,
                tax_bracket=initial.tax_bracket,
                initial=(initial.ratio, initial.tax),
                tol=min(initial.tol, 1e-11),
                sigma_eps=sig_val,
                homotopy_schedule=False,
            )

        target_econ = replace(base_s.economy, model=replace(base_s.economy.model, pension=(plan.pension,) * base_s.economy.model.horizon))
        if is_last and terminal is not None and terminal.sigma_eps is not None and abs(terminal.sigma_eps - sig_val) <= 1e-15:
            term_s = terminal
        elif target_econ == base_s.economy:
            term_s = base_s
        else:
            term_s = target_econ.steady_state(
                ratio_bracket=base_s.ratio_bracket,
                tax_bracket=base_s.tax_bracket,
                initial=(base_s.ratio, base_s.tax),
                tol=min(base_s.tol, 1e-11),
                sigma_eps=sig_val,
                homotopy_schedule=False,
            )

        cont = _smooth_continuation(term_s, sig_val)
        if x_warm is None:
            x = np.tile([term_s.ratio, term_s.tax], (plan.periods, 1))
            x[: plan.start] = [base_s.ratio, base_s.tax]
        else:
            x = x_warm.copy()

        history: list[float] = []
        stage_max = plan.max_iter if is_last else min(12, plan.max_iter)
        aa_m = 6
        x_hist: list[np.ndarray] = []
        f_hist: list[np.ndarray] = []

        for it_k in range(stage_max):
            path_df, ages_df, d, exp_c, exp_n, j_enc, ret_b, w_enc, branches = _smooth_evaluate_transition(
                base_s, term_s, plan, cont, x, sig_val
            )
            gaps = _markets(path_df)
            err = float(max(abs(v).max() for v in gaps.values()))
            history.append(err)
            if err <= stage_tol:
                break
            upd = np.column_stack((path_df.capital / path_df.labor, (path_df.pensions - path_df.estates) / (path_df.wage * path_df.labor)))
            f_vec = (upd - x).ravel()
            x_flat = x.ravel()
            x_hist.append(x_flat.copy())
            f_hist.append(f_vec.copy())
            if len(x_hist) > aa_m + 1:
                x_hist.pop(0)
                f_hist.pop(0)

            if len(x_hist) >= 3 and it_k >= 2:
                # Anderson Type-II multi-secant acceleration
                dF = np.column_stack([f_hist[j + 1] - f_hist[j] for j in range(len(f_hist) - 1)])
                dX = np.column_stack([x_hist[j + 1] - x_hist[j] for j in range(len(x_hist) - 1)])
                reg = 1e-12 * max(float(np.sum(dF * dF)), 1e-16)
                try:
                    gamma_aa = np.linalg.solve(dF.T @ dF + reg * np.eye(dF.shape[1]), dF.T @ f_vec)
                    x_aa = (x_flat + 0.85 * f_vec) - (dX + 0.85 * dF) @ gamma_aa
                    x_next = x_aa.reshape(plan.periods, 2)
                except np.linalg.LinAlgError:
                    x_next = x + plan.damping * (upd - x)
            else:
                x_next = x + plan.damping * (upd - x)

            x_next[:, 0] = np.maximum(x_next[:, 0], 1e-3)
            if (x_next[:, 1] < 0).any() or (x_next[:, 1] >= 1).any():
                x_next[:, 1] = np.clip(x_next[:, 1], 1e-6, 1.0 - 1e-6)
            x = x_next

        if is_last and history[-1] > final_tol:
            # Polish to < 1e-11 via sequence-space Newton-Krylov!
            def _nk_res(x_flat: np.ndarray) -> np.ndarray:
                xm = x_flat.reshape(plan.periods, 2)
                xm[:, 0] = np.maximum(xm[:, 0], 1e-3)
                xm[:, 1] = np.clip(xm[:, 1], 1e-8, 1.0 - 1e-8)
                p_df = _smooth_evaluate_transition(base_s, term_s, plan, cont, xm, sig_val)[0]
                gp = _markets(p_df)
                err_nk = float(max(abs(v).max() for v in gp.values()))
                history.append(err_nk)
                return np.column_stack((p_df.capital / p_df.labor - xm[:, 0], (p_df.pensions - p_df.estates) / (p_df.wage * p_df.labor) - xm[:, 1])).ravel()

            try:
                x_nk = newton_krylov(
                    _nk_res,
                    x.ravel(),
                    method="lgmres",
                    maxiter=12,
                    f_tol=0.2 * final_tol,
                )
                x = np.asarray(x_nk, dtype=float).reshape(plan.periods, 2)
            except Exception:
                pass

        x_warm = x.copy()
        if is_last:
            path_df, ages_df, d, exp_c, exp_n, j_enc, ret_b, w_enc, branches = _smooth_evaluate_transition(
                base_s, term_s, plan, cont, x, sig_val
            )
            gaps = _markets(path_df)
            err_f = float(max(abs(v).max() for v in gaps.values()))
            if not history or abs(history[-1] - err_f) > 1e-15:
                history.append(err_f)
            if err_f > plan.tol:
                raise ValueError(
                    f"no clearing smooth EV1 transition after {len(history)} evaluations, best scaled market gap {min(history):.6g}"
                )
            tail = _tail(path_df, d, term_s)
            if tail > plan.tail_tol:
                raise ValueError(f"terminal error {tail:.6g} exceeds {plan.tail_tol:g}. Increase periods.")
            cohorts_df = _smooth_transition_welfare(base_s, term_s, d, branches, sig_val)
            final_result = PensionTransition(
                base_s,
                term_s,
                plan,
                path_df,
                ages_df,
                d,
                exp_c,
                exp_n,
                j_enc,
                ret_b,
                cohorts_df,
                tuple(history),
                tail,
                policy_weight=w_enc,
                sigma_eps=float(sig_val),
                homotopy_schedule=schedule,
            )
            final_result.validate(strict=True)

    assert final_result is not None
    return final_result


def pension_transition(
    initial: PensionEquilibrium, pension: float, *, periods: int, start: int = 0,
    protect: bool = False, terminal: PensionEquilibrium | None = None, tol: float = 1e-9,
    tail_tol: float = 1e-6, damping: float = .8, max_iter: int = 80,
    sigma_eps: float | None = None,
    homotopy_schedule: Sequence[float] | bool | None = None,
) -> PensionTransition:
    """Solve an announced permanent reform with one unit of entrants each date.

    News arrives at t=0. With protect=True, claims filed strictly before
    start retain the old base. Otherwise the base changes for every retiree
    at start. The first-claim multiplier is permanent under both rules.
    Supply a verified terminal equilibrium to select another stationary root.
    The final price regime is imposed from periods onwards. Insufficient
    convergence of the distribution or stocks raises a ValueError.
    """
    if not isinstance(initial, PensionEquilibrium):
        raise TypeError("initial must be a PensionEquilibrium")
    plan = _Policy(pension, periods, start, protect, tol, tail_tol, damping, max_iter)
    plan.check(initial.household.model)
    eff_sig = initial.sigma_eps if sigma_eps is None else sigma_eps
    eff_hom = (initial.homotopy_schedule or None) if homotopy_schedule is None else homotopy_schedule
    sched = resolve_ev1_homotopy_schedule(eff_sig, eff_hom)
    if sched:
        return _pension_transition_homotopy(initial, plan, sched, terminal=terminal)
    if terminal is None:
        e = initial.economy
        target = replace(e, model=replace(e.model, pension=(plan.pension,)*e.model.horizon))
        terminal = initial if target == e else target.steady_state()
    _endpoints(initial, terminal, plan)
    continuation = _continuation(terminal)
    x = np.tile([terminal.ratio, terminal.tax], (plan.periods, 1))
    x[:plan.start] = initial.ratio, initial.tax
    history = []
    for _ in range(plan.max_iter):
        path, ages, d, c, n, index, retired, weight = _evaluate(initial, plan, continuation, x)
        gaps = _markets(path)
        if not np.isfinite(path.to_numpy()).all():
            raise ArithmeticError("nonfinite transition accounts")
        history.append(float(max(abs(v).max() for v in gaps.values())))
        if history[-1] <= plan.tol:
            tail = _tail(path, d, terminal)
            if tail > plan.tail_tol:
                raise ValueError(f"terminal error {tail:.6g} exceeds {plan.tail_tol:g}. Increase periods.")
            result = PensionTransition(initial, terminal, plan, path, ages, d, c, n, index, retired,
                                       _welfare(initial, terminal, d, c, n), tuple(history), tail,
                                       policy_weight=weight)
            result.validate(strict=True)
            return result
        update = np.column_stack((path.capital/path.labor, (path.pensions-path.estates)/(path.wage*path.labor)))
        x += plan.damping*(update-x)
        if (x[:, 1] < 0).any() or (x[:, 1] >= 1).any():
            raise ValueError("payroll tax left [0,1). Inspect the policy or reduce damping.")
    raise ValueError(f"no clearing transition after {plan.max_iter} iterations, best scaled market gap "
                     f"{min(history):.6g}. Inspect damping, horizon and discrete policy jumps.")
