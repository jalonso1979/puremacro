"""Stationary production and pension financing with irreversible claiming.

Mass one enters each period at zero wealth. Firms rent all last period's
saving. The government receives the gross return on the part whose owners
died, and levies a common payroll tax. There is no debt or population growth.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import root

from puremacro._quality import SolutionQuality
from puremacro.core.results import _TabularResultMixin
from puremacro.solvers.diagnostics import make_solver_diagnostic_record

from ._expr import ModelSpecError
from ._saving import _choices, levels
from .lifecycle import LifeCycleModel, LifeCycleSolution, _equivalent, _felicity, _offsets, _read_cohort
from .lifecycle_fiscal import PensionBalance, balance_pension, pension_accounts
from .olg import _integer, _number

__all__ = ["PensionEconomy", "PensionEquilibrium", "PensionReform", "load_pension_ge", "resolve_ev1_homotopy_schedule"]


def resolve_ev1_homotopy_schedule(
    sigma_eps: float | None,
    homotopy_schedule: Sequence[float] | bool | None = None,
) -> tuple[float, ...]:
    """Normalize optional EV1 taste-shock scale and homotopy continuation schedule.

    Returns ``()`` when deterministic (``sigma_eps is None`` and no schedule),
    or a descending tuple of positive scales ending at ``sigma_eps``.
    """
    if sigma_eps is None and (homotopy_schedule is None or homotopy_schedule is False):
        return ()
    if isinstance(homotopy_schedule, (Sequence, np.ndarray)) and not isinstance(homotopy_schedule, (str, bytes)):
        vals = [float(_number(v, "homotopy_schedule")) for v in homotopy_schedule]
        if not vals or any(v <= 0.0 for v in vals):
            raise ValueError("homotopy_schedule requires positive finite scales")
        if sigma_eps is not None:
            target = float(_number(sigma_eps, "sigma_eps"))
            if target <= 0.0:
                raise ValueError("sigma_eps must be positive when supplied")
            if abs(vals[-1] - target) > 1e-15:
                vals.append(target)
        return tuple(vals)
    target_s = 0.025 if sigma_eps is None else float(_number(sigma_eps, "sigma_eps"))
    if target_s <= 0.0:
        raise ValueError("sigma_eps must be > 0 for smooth EV1 DC-EGM continuation")
    if homotopy_schedule is False:
        return (target_s,)
    s_top = max(0.09, 3.0 * target_s)
    s_mid = max(0.045, 1.6 * target_s)
    if s_top > s_mid > target_s + 1e-12:
        return (s_top, s_mid, target_s)
    if s_top > target_s + 1e-12:
        return (s_top, target_s)
    return (target_s,)


@dataclass(frozen=True)
class _SmoothCohortPlan:
    """Exact branch-split policies and cohort distribution under EV1 taste shocks ``sigma_eps > 0``."""

    model: LifeCycleModel
    sigma_eps: float
    value: np.ndarray
    c_work: np.ndarray
    n_work: np.ndarray
    idx_work: np.ndarray
    wt_work: np.ndarray
    c_ret: np.ndarray
    idx_ret: np.ndarray
    wt_ret: np.ndarray
    claim_prob: np.ndarray
    distribution: np.ndarray

    @property
    def expected_consumption(self) -> np.ndarray:
        z = len(self.model.productivity)
        out = self.c_ret.copy()
        p = self.claim_prob[:, :z, :]
        out[:, :z, :] = (1.0 - p) * self.c_work[:, :z, :] + p * self.c_ret[:, :z, :]
        return out

    @property
    def expected_hours(self) -> np.ndarray:
        z = len(self.model.productivity)
        out = np.zeros_like(self.c_ret)
        p = self.claim_prob[:, :z, :]
        out[:, :z, :] = (1.0 - p) * self.n_work[:, :z, :]
        return out

    @property
    def expected_saving(self) -> np.ndarray:
        a = np.asarray(self.model.assets, dtype=float)
        z = len(self.model.productivity)
        sav_w = levels(a, self.idx_work, self.wt_work)
        sav_r = levels(a, self.idx_ret, self.wt_ret)
        out = sav_r.copy()
        p = self.claim_prob[:, :z, :]
        out[:, :z, :] = (1.0 - p) * sav_w[:, :z, :] + p * sav_r[:, :z, :]
        return out


def _smooth_ev1_step(m: LifeCycleModel, t: int, nxt: np.ndarray, sigma_eps: float):
    """One backward continuous-saving DC-EGM step with EV1 claiming taste shocks of scale ``sigma_eps``."""
    z = len(m.initial)
    age = t + m.first_age
    k = max(0, min(t - m._start + 1, len(m.claim_factors)))
    work = z if age < m.mandatory else 0
    shape = nxt.shape

    v_raw = np.zeros(shape, dtype=float)
    c_raw = np.zeros(shape, dtype=float)
    n_raw = np.zeros(shape, dtype=float)
    wt_raw = np.zeros(shape, dtype=float)
    idx_raw = np.zeros(shape, dtype=int)

    inputs = np.empty((work + k, shape[1]), dtype=float)
    income = np.zeros(work + k, dtype=float)
    wage = np.zeros(work + k, dtype=float)
    if work:
        inputs[:z] = np.asarray(m.transition, dtype=float) @ nxt[:z]
        wage[:z] = m.wage[t] * m.efficiency[t] * (1.0 - m.tax[t]) * np.asarray(m.productivity, dtype=float)
    if k:
        inputs[work:] = nxt[z : z + k]
        income[work:] = m.pension[t] * np.asarray(m.claim_factors[:k], dtype=float)
    rows = slice(z - work, z + k)
    v_raw[rows], c_raw[rows], n_raw[rows], idx_raw[rows], wt_raw[rows] = _choices(m, t, inputs, income, wage)

    v_out = v_raw.copy()
    c_w = c_raw.copy()
    n_w = n_raw.copy()
    idx_w = idx_raw.copy()
    wt_w = wt_raw.copy()

    c_r = c_raw.copy()
    idx_r = idx_raw.copy()
    wt_r = wt_raw.copy()

    p_claim = np.zeros(shape, dtype=float)
    if k:
        p_claim[z : z + k] = 1.0

    if m.eligibility <= age <= m.mandatory:
        claim = z + t - m._start
        c_r[:z] = c_raw[claim][None, :]
        idx_r[:z] = idx_raw[claim][None, :]
        wt_r[:z] = wt_raw[claim][None, :]
        if age == m.mandatory:
            p_claim[:z] = 1.0
            v_out[:z] = v_raw[claim][None, :]
        else:
            vw = v_raw[:z]
            vr = np.broadcast_to(v_raw[claim][None, :], vw.shape)
            vmax = np.maximum(vw, vr)
            ew = np.exp((vw - vmax) / sigma_eps)
            er = np.exp((vr - vmax) / sigma_eps)
            tot = ew + er
            p_claim[:z] = er / tot
            v_out[:z] = vmax + sigma_eps * np.log(tot)

    return v_out, c_w, n_w, idx_w, wt_w, c_r, idx_r, wt_r, p_claim


def _smooth_ev1_forward(
    m: LifeCycleModel,
    t: int,
    mass: np.ndarray,
    idx_w: np.ndarray,
    wt_w: np.ndarray,
    idx_r: np.ndarray,
    wt_r: np.ndarray,
    p_claim: np.ndarray,
) -> np.ndarray:
    """Exact branch-split lottery transport under EV1 claiming probabilities ``p_claim``."""
    z = len(m.productivity)
    out = np.zeros_like(mass)
    size = mass.shape[1]

    def _move_lottery(lower_arr: np.ndarray, wt_arr: np.ndarray, prob_mass: np.ndarray) -> np.ndarray:
        lo_f = lower_arr.ravel()
        pm_f = prob_mass.ravel()
        up_m = pm_f * wt_arr.ravel()
        return (
            np.bincount(lo_f, weights=pm_f - up_m, minlength=size)
            + np.bincount(np.minimum(lo_f + 1, size - 1), weights=up_m, minlength=size)
        )

    for i in range(z):
        stay_mass = mass[i] * (1.0 - p_claim[i])
        staying = _move_lottery(idx_w[i], wt_w[i], stay_mass)
        out[:z] += np.asarray(m.transition[i], dtype=float)[:, None] * staying

    for i in range(z, len(mass)):
        out[i] = _move_lottery(idx_r[i], wt_r[i], mass[i])

    if m._start <= t <= m.mandatory - m.first_age:
        claim_row = z + t - m._start
        out[claim_row] += _move_lottery(idx_r[:z], wt_r[:z], mass[:z] * p_claim[:z])

    return out


def _solve_smooth_cohort(m: LifeCycleModel, sigma_eps: float) -> tuple[LifeCycleSolution, _SmoothCohortPlan]:
    """Solve continuous-saving LifeCycleModel with smooth EV1 taste shocks of scale ``sigma_eps``."""
    m_cont = m if m.saving == "continuous" else replace(m, saving="continuous")
    sh = m_cont._shape
    val = np.zeros(sh, dtype=float)
    cw, nw, wtw, cr, wtr, pcl = (np.zeros(sh, dtype=float) for _ in range(6))
    idxw, idxr = np.zeros(sh, dtype=int), np.zeros(sh, dtype=int)
    mass = np.zeros(sh, dtype=float)

    for t in reversed(range(m_cont.horizon)):
        nxt = val[t + 1] if t + 1 < m_cont.horizon else np.zeros(sh[1:], dtype=float)
        (
            val[t],
            cw[t],
            nw[t],
            idxw[t],
            wtw[t],
            cr[t],
            idxr[t],
            wtr[t],
            pcl[t],
        ) = _smooth_ev1_step(m_cont, t, nxt, sigma_eps)

    disp_val = val - _offsets(m_cont)[:, None, None] * ((cw > 0) | (cr > 0))
    mass[0, : len(m_cont.initial), m_cont.assets.index(m_cont.initial_assets)] = m_cont.initial
    for t in range(m_cont.horizon - 1):
        mass[t + 1] = _smooth_ev1_forward(m_cont, t, mass[t], idxw[t], wtw[t], idxr[t], wtr[t], pcl[t])

    plan = _SmoothCohortPlan(
        model=m_cont,
        sigma_eps=float(sigma_eps),
        value=disp_val,
        c_work=cw,
        n_work=nw,
        idx_work=idxw,
        wt_work=wtw,
        c_ret=cr,
        idx_ret=idxr,
        wt_ret=wtr,
        claim_prob=pcl,
        distribution=mass,
    )

    # Encode expected saving back into (policy_index, policy_weight) on grid so h.saving == expected_saving!
    a_grid = np.asarray(m_cont.assets, dtype=float)
    exp_sav = plan.expected_saving
    n_a = len(a_grid)
    j_enc = np.clip(np.searchsorted(a_grid, exp_sav, side="right") - 1, 0, n_a - 2)
    span_a = a_grid[j_enc + 1] - a_grid[j_enc]
    w_enc = np.clip((exp_sav - a_grid[j_enc]) / span_a, 0.0, 1.0)
    ret_bool = pcl >= 0.5

    lc_sol = LifeCycleSolution(
        model=m_cont,
        value=disp_val,
        consumption=plan.expected_consumption,
        hours=plan.expected_hours,
        policy_index=j_enc,
        retired=ret_bool,
        distribution=mass,
        policy_weight=w_enc,
    )
    return lc_sol, plan


def _smooth_pension_accounts(plan: _SmoothCohortPlan) -> dict[str, float]:
    """Exact stationary aggregate flows per unit of entrants under smooth EV1 claiming."""
    m = plan.model
    d = plan.distribution
    z = len(m.initial)
    alive = np.cumprod((1.0, *m.survival[:-1]))
    a_grid = np.asarray(m.assets, dtype=float)

    exp_sav = plan.expected_saving
    exp_c = plan.expected_consumption
    exp_n = plan.expected_hours

    # Labor & earnings
    eff_prod = (np.asarray(m.wage) * np.asarray(m.efficiency))[:, None, None] * np.asarray(m.productivity)[None, :, None]
    earnings_by_age = np.sum(d[:, :z, :] * eff_prod * exp_n[:, :z, :], axis=(1, 2))
    payroll = float(alive @ (np.asarray(m.tax) * earnings_by_age))
    earnings = float(alive @ earnings_by_age)

    # Pension benefits: retirees z..z+K-1 plus current-period fractional claims p_claim[:, :z]
    benefits_3d = np.zeros_like(exp_c)
    benefits_3d[:, z:, :] = np.asarray(m.pension)[:, None, None] * np.asarray(m.claim_factors)[None, :, None]
    for i_cf in range(len(m.claim_factors)):
        t_cf = m._start + i_cf
        benefits_3d[t_cf, :z, :] = plan.claim_prob[t_cf, :z, :] * benefits_3d[t_cf, z + i_cf, :]
    pension_by_age = np.sum(d * benefits_3d, axis=(1, 2))
    pensions = float(alive @ pension_by_age)

    saving_by_age = np.sum(d * exp_sav, axis=(1, 2))
    assets_by_age = np.sum(d * a_grid[None, None, :], axis=(1, 2))
    exit_by_age = (1.0 - np.asarray(m.survival)) * saving_by_age

    saving = float(alive @ saving_by_age)
    assets = float(alive @ assets_by_age)
    exit_assets = float(alive @ exit_by_age)
    estates = float(m.gross_return[0]) * exit_assets
    consumption = float(alive @ np.sum(d * exp_c, axis=(1, 2)))
    hours = float(alive @ np.sum(d * exp_n, axis=(1, 2)))
    balance = payroll + estates - pensions

    return {
        "earnings": earnings,
        "payroll": payroll,
        "pension": pensions,
        "saving": saving,
        "assets": assets,
        "exit_assets": exit_assets,
        "estates": estates,
        "consumption": consumption,
        "hours": hours,
        "balance": balance,
    }


def _smooth_stationary_cev(base_plan: _SmoothCohortPlan, cand_plan: _SmoothCohortPlan) -> float:
    """Exact consumption-equivalent variation including EV1 taste-shock Shannon entropy."""
    m = base_plan.model
    z = len(m.initial)
    alive = np.cumprod((1.0, *m.survival[:-1]))
    weights = alive * (m.beta ** np.arange(m.horizon))
    exponent = 1.0 - m.gamma

    def _moments(pl: _SmoothCohortPlan) -> tuple[float, float, float]:
        p = pl.claim_prob[:, :z, :]
        cw = np.maximum(pl.c_work, 1e-300)
        cr = np.maximum(pl.c_ret, 1e-300)

        c_pow = cr ** exponent
        c_pow[:, :z, :] = (1.0 - p) * (cw[:, :z, :] ** exponent) + p * (cr[:, :z, :] ** exponent)

        u_c = _felicity(cr, m.gamma)
        u_c[:, :z, :] = (1.0 - p) * _felicity(cw[:, :z, :], m.gamma) + p * _felicity(cr[:, :z, :], m.gamma)

        # Effective non-consumption disutility = (1 - p)*chi*n^(1+nu)/(1+nu) - sigma_eps * H(p)
        psi = np.zeros_like(cr)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = np.where((p > 0.0) & (p < 1.0), -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)), 0.0)
        psi[:, :z, :] = (1.0 - p) * (m.chi * (pl.n_work[:, :z, :] ** (1.0 + m.nu)) / (1.0 + m.nu)) - pl.sigma_eps * ent

        def _tot(arr: np.ndarray) -> float:
            return float(weights @ np.sum(pl.distribution * arr, axis=(1, 2)))

        return _tot(c_pow), _tot(psi), _tot(u_c)

    return _equivalent(m.gamma, _moments(base_plan), _moments(cand_plan))


def _pair(x, name):
    if not isinstance(x, (tuple, list, np.ndarray)) or np.ndim(x) != 1 or len(x) != 2:
        raise ValueError(f"{name} needs two numbers")
    return tuple(_number(v, name) for v in x)


def _bounds(ratio_bracket, tax_bracket, tol):
    a, b = _pair(ratio_bracket, "ratio_bracket")
    c, d = _pair(tax_bracket, "tax_bracket")
    tol = _number(tol, "tol")
    if not (0 < a < b and 0 <= c < d < 1):
        raise ValueError("require positive ordered ratio bounds and 0 <= tax lower < upper < 1")
    if not 0 < tol <= 1e-6:
        raise ValueError("require 0 < tol <= 1e-6")
    return np.array([a, c]), np.array([b, d]), tol


def _prices(e, k):
    wage = e.tfp*(1-e.alpha)*k**e.alpha
    gross = 1-e.depreciation + e.alpha*e.tfp*k**(e.alpha-1)
    if not np.isfinite([wage, gross]).all() or min(wage, gross) <= 0:
        raise ArithmeticError("unresolved factor prices")
    return wage, gross


@dataclass(frozen=True)
class _Policy:
    pension: float
    periods: int
    start: int = 0
    protect: bool = False
    tol: float = 1e-9
    tail_tol: float = 1e-6
    damping: float = .8
    max_iter: int = 80

    def __post_init__(self):
        for name in ("periods", "start", "max_iter"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        for name in ("pension", "tol", "tail_tol", "damping"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if not isinstance(self.protect, bool) or self.pension <= 0:
            raise ModelSpecError("require Boolean protect and positive pension")
        if not (0 <= self.start < self.periods and 1 <= self.max_iter <= 10000):
            raise ModelSpecError("require 0 <= start < periods and 1 <= max_iter <= 10000")
        if not (0 < self.tol <= 1e-6 and 0 < self.tail_tol <= 1e-4 and 0 < self.damping <= 1):
            raise ModelSpecError("require 0 < tol <= 1e-6, 0 < tail_tol <= 1e-4 and 0 < damping <= 1")

    def check(self, m):
        if len(set(m.pension[m._start:])) != 1:
            raise ModelSpecError("transition requires a uniform base pension after eligibility")
        if self.periods-self.start < m.horizon:
            raise ModelSpecError("periods must cover a full lifetime after start")
        if self.periods > 10000 or self.periods*int(np.prod(m._shape)) > 3_000_000:
            raise ModelSpecError("transition state space too large for exhaustive search")


@dataclass(frozen=True)
class PensionEconomy:
    """A life-cycle cohort and competitive Cobb–Douglas firms.

    The household input's wage, gross_return and tax describe the original
    fixed-price experiment. The equilibrium replaces all three schedules.
    The base pension and its claim-age multipliers remain in goods units.
    """

    model: LifeCycleModel
    alpha: float
    depreciation: float
    tfp: float = 1.
    transition_spec: _Policy | None = None

    def __post_init__(self):
        if not isinstance(self.model, LifeCycleModel):
            raise TypeError("expected a LifeCycleModel")
        for name in ("alpha", "depreciation", "tfp"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if not (0 < self.alpha < 1 and 0 <= self.depreciation <= 1 and self.tfp > 0):
            raise ModelSpecError("require 0 < alpha < 1, 0 <= depreciation <= 1 and tfp > 0")
        if self.model.initial_assets != 0 or self.model.mandatory <= self.model.first_age:
            raise ModelSpecError("require zero initial_assets and at least one possible working age")

        if self.transition_spec is not None:
            self.transition_spec.check(self.model)

    def _diagnose(self, add):
        add("cohort", "pass", self.model.explain())
        add("production", "pass", f"Cobb–Douglas with share {self.alpha:g} and depreciation {self.depreciation:g}")
        add("closure", "info", "Uniform wage, gross return and payroll tax replace reference schedules. "
            "The treasury collects all gross estates. Verify clearing after solving.")

    def solve(self, **options: Any) -> Any:
        """Solve the stationary model and any announced transition declared after solve."""
        sigma_eps = options.pop("sigma_eps", None)
        homotopy_schedule = options.pop("homotopy_schedule", None)
        base = self.steady_state(sigma_eps=sigma_eps, homotopy_schedule=homotopy_schedule, **options)
        if self.transition_spec is None:
            return base
        return base.transition(**asdict(self.transition_spec), sigma_eps=sigma_eps, homotopy_schedule=homotopy_schedule)

    def robustness(self, **options: Any):
        """Compare nodes, periods and saving methods for a declared policy."""
        from .pension_refinement import study
        return study(self, **options)

    def steady_state(
        self, *, ratio_bracket: tuple[float, float] = (.1, 20.),
        tax_bracket: tuple[float, float] = (0., .9),
        initial: tuple[float, float] | None = None, tol: float = 1e-9,
        max_evals: int = 100, strict: bool = True, saving: str | None = None,
        sigma_eps: float | None = None,
        homotopy_schedule: Sequence[float] | bool | None = None,
    ) -> PensionEquilibrium:
        """Find one stationary equilibrium within the supplied search bounds.

        Use saving="continuous" for an interpolated continuation and continuous
        balances. Leave it unset to use the method specified by the cohort.

        The two coordinates are capital per efficiency unit and the payroll
        rate. Start at (2, .23) or at the midpoint of either interval that
        excludes its default. A local hybrid search evaluates fully optimized
        households. It need not find every root or establish existence.
        A small price step across a discrete choice change does not suffice.
        Even with strict=False, capital, public accounts and goods must clear.
        """
        if saving is not None or self.transition_spec is not None:
            model = self.model if saving is None else replace(self.model, saving=saving)
            return replace(self, model=model, transition_spec=None).steady_state(
                ratio_bracket=ratio_bracket, tax_bracket=tax_bracket, initial=initial, tol=tol,
                max_evals=max_evals, strict=strict, sigma_eps=sigma_eps, homotopy_schedule=homotopy_schedule,
            )
        sched = resolve_ev1_homotopy_schedule(sigma_eps, homotopy_schedule)
        if sched:
            return self._steady_state_homotopy(
                sched,
                ratio_bracket=ratio_bracket,
                tax_bracket=tax_bracket,
                initial=initial,
                tol=tol,
                max_evals=max_evals,
                strict=strict,
            )
        lo, hi, tol = _bounds(ratio_bracket, tax_bracket, tol)
        budget = _integer(max_evals, "max_evals")
        if not isinstance(strict, bool) or not 1 <= budget <= 10000:
            raise ValueError("require Boolean strict and 1 <= max_evals <= 10000")
        if initial is None:
            x = np.array([2., .23])
            x = np.where((x < lo) | (x > hi), lo+(hi-lo)/2, x)
        else:
            x = np.array(_pair(initial, "initial"))
        if (x < lo).any() or (x > hi).any():
            raise ValueError("initial ratio and tax must lie inside the search bounds")
        # Keep a scalar trace and just one household. Large grids can make
        # retaining a policy array for every optimizer evaluation prohibitive.
        trials: dict[tuple[float, float], tuple[float, ...]] = {}
        best = None
        distance = np.inf

        class SearchFinished(Exception):
            pass

        def residual(y):
            nonlocal best, distance
            if not np.isfinite(y).all():
                raise ArithmeticError("nonfinite ratio or payroll tax in price search")
            k = float(np.clip(y[0], lo[0], hi[0]))
            tax = float(np.clip(y[1], lo[1], hi[1]))
            key: tuple[float, float] = (k, tax)
            if key not in trials:
                if len(trials) >= budget:
                    raise SearchFinished
                w, R = _prices(self, k)
                h = replace(
                    self.model,
                    wage=(w,) * self.model.horizon,
                    gross_return=(R,) * self.model.horizon,
                    tax=(tax,) * self.model.horizon,
                ).solve(strict=False)
                a = pension_accounts(h, strict=False)
                labor = a.earnings/w
                if labor <= 0:
                    raise ValueError("no effective labor at trial prices, restrict the search bounds")
                capital = a.saving
                output = self.tfp*capital**self.alpha*labor**(1-self.alpha)
                goods = output - self.depreciation*capital - a.consumption
                gap = capital - k*labor
                err = max(abs(gap)/min(1., k*labor), abs(a.balance)/min(1., a.pension),
                          abs(goods)/min(1., output) if output > 0 else np.inf)
                trials[key] = (k, tax, gap, a.balance, goods, capital/labor-k, -a.balance/a.earnings)
                if err < distance:
                    distance = err
                    best = PensionEquilibrium(
                        self, h, k, tax, w, R, capital, labor, output, a.consumption,
                        a.payroll, a.estates, a.pension,
                        (float(ratio_bracket[0]), float(ratio_bracket[1])),
                        (float(tax_bracket[0]), float(tax_bracket[1])),
                        tol, (),
                    )
                if distance <= tol*.01:
                    raise SearchFinished
            # Extend the residual outside the box without evaluating invalid
            # prices. Only observed in-box allocations can be returned.
            return np.asarray(trials[key][-2:]) + (np.array([k, tax], dtype=float)-y)

        try:
            root(residual, x, method="hybr",
                 options={"eps": 1e-6, "xtol": 1e-11, "maxfev": budget+5, "factor": .35})
        except SearchFinished:
            pass
        if best is None or distance > tol:
            raise ValueError(
                f"no verified equilibrium after {len(trials)} household solves, "
                f"best scaled market gap {distance:.6g} exceeds tol={tol:g}. "
                "Change the initial point or bounds and inspect the asset grid. "
                "Discrete policies can jump across clearing prices."
            )
        result = replace(best, _trials=tuple(trials.values()))
        if strict:
            result.validate(strict=True)
        return result

    def _steady_state_homotopy(
        self,
        schedule: tuple[float, ...],
        *,
        ratio_bracket: tuple[float, float],
        tax_bracket: tuple[float, float],
        initial: tuple[float, float] | None,
        tol: float,
        max_evals: int,
        strict: bool,
    ) -> PensionEquilibrium:
        """Solve stationary GE along EV1 taste-shock scale homotopy schedule ``sigma_0 > ... > sigma_K``."""
        lo, hi, tol_val = _bounds(ratio_bracket, tax_bracket, tol)
        budget = _integer(max_evals, "max_evals")
        if not isinstance(strict, bool) or not 1 <= budget <= 10000:
            raise ValueError("require Boolean strict and 1 <= max_evals <= 10000")
        if initial is None:
            x_curr = np.array([2.0, 0.23], dtype=float)
            x_curr = np.where((x_curr < lo) | (x_curr > hi), lo + 0.5 * (hi - lo), x_curr)
        else:
            x_curr = np.array(_pair(initial, "initial"), dtype=float)
        if (x_curr < lo).any() or (x_curr > hi).any():
            raise ValueError("initial ratio and tax must lie inside the search bounds")

        base_m = self.model if self.model.saving == "continuous" else replace(self.model, saving="continuous")
        econ_cont = replace(self, model=base_m)

        final_trials: dict[tuple[float, float], tuple[float, ...]] = {}
        best_eq: PensionEquilibrium | None = None
        best_dist = float("inf")

        for idx_s, sig_val in enumerate(schedule):
            is_last = idx_s == len(schedule) - 1
            stage_tol = tol_val if is_last else max(tol_val * 20.0, 1e-7)
            stage_trials: dict[tuple[float, float], tuple[float, ...]] = {}
            stage_best_x = x_curr.copy()
            stage_best_err = float("inf")

            def _stage_res(y_vec: np.ndarray) -> np.ndarray:
                nonlocal stage_best_x, stage_best_err, best_eq, best_dist
                k_val = float(np.clip(y_vec[0], lo[0], hi[0]))
                tax_val = float(np.clip(y_vec[1], lo[1], hi[1]))
                key: tuple[float, float] = (k_val, tax_val)
                if key not in stage_trials:
                    w_val, R_val = _prices(econ_cont, k_val)
                    h_trial = replace(
                        base_m,
                        wage=(w_val,) * base_m.horizon,
                        gross_return=(R_val,) * base_m.horizon,
                        tax=(tax_val,) * base_m.horizon,
                    )
                    lc_sol, plan = _solve_smooth_cohort(h_trial, sig_val)
                    acc = _smooth_pension_accounts(plan)
                    labor = acc["earnings"] / w_val
                    if labor <= 0.0:
                        raise ValueError("no effective labor at trial prices")
                    capital = acc["saving"]
                    output = econ_cont.tfp * (capital ** econ_cont.alpha) * (labor ** (1.0 - econ_cont.alpha))
                    goods = output - econ_cont.depreciation * capital - acc["consumption"]
                    gap = capital - k_val * labor
                    err = max(
                        abs(gap) / min(1.0, k_val * labor),
                        abs(acc["balance"]) / min(1.0, acc["pension"]),
                        abs(goods) / min(1.0, output) if output > 0 else float("inf"),
                    )
                    rec = (
                        k_val,
                        tax_val,
                        gap,
                        acc["balance"],
                        goods,
                        capital / labor - k_val,
                        -acc["balance"] / acc["earnings"],
                    )
                    stage_trials[key] = rec
                    if err < stage_best_err:
                        stage_best_err = err
                        stage_best_x = np.array([k_val, tax_val], dtype=float)
                    if is_last:
                        final_trials[key] = rec
                        if err < best_dist:
                            best_dist = err
                            best_eq = PensionEquilibrium(
                                econ_cont,
                                lc_sol,
                                k_val,
                                tax_val,
                                w_val,
                                R_val,
                                capital,
                                labor,
                                output,
                                acc["consumption"],
                                acc["payroll"],
                                acc["estates"],
                                acc["pension"],
                                (float(ratio_bracket[0]), float(ratio_bracket[1])),
                                (float(tax_bracket[0]), float(tax_bracket[1])),
                                tol_val,
                                (),
                                sigma_eps=float(sig_val),
                                homotopy_schedule=schedule,
                                _smooth_plan=plan,
                            )
                return np.asarray(stage_trials[key][-2:], dtype=float) + (
                    np.array([k_val, tax_val], dtype=float) - y_vec
                )

            root(
                _stage_res,
                x_curr,
                method="hybr",
                options={"eps": 1e-7, "xtol": 1e-13 if is_last else 1e-9, "maxfev": max(25, budget)},
            )
            x_curr = stage_best_x.copy()
            if is_last and best_dist > stage_tol:
                # Direct Newton polish from best candidate
                root(
                    _stage_res,
                    x_curr,
                    method="hybr",
                    options={"eps": 1e-8, "xtol": 1e-14, "maxfev": max(25, budget)},
                )

        if best_eq is None or best_dist > tol_val:
            raise ValueError(
                f"no verified smooth EV1 homotopy equilibrium, best scaled market gap {best_dist:.6g} exceeds tol={tol_val:g}"
            )
        out_eq = replace(best_eq, _trials=tuple(final_trials.values()))
        if strict:
            out_eq.validate(strict=True)
        return out_eq


@dataclass(frozen=True)
class PensionEquilibrium(SolutionQuality, _TabularResultMixin):
    """One stationary allocation per unit of entrants. Labor is in efficiency units."""

    economy: PensionEconomy
    household: LifeCycleSolution
    ratio: float
    tax: float
    wage: float
    gross_return: float
    capital: float
    labor: float
    output: float
    consumption: float
    revenue: float
    estates: float
    pensions: float
    ratio_bracket: tuple[float, float]
    tax_bracket: tuple[float, float]
    tol: float
    _trials: tuple[tuple[float, ...], ...]
    sigma_eps: float | None = field(default=None, kw_only=True)
    homotopy_schedule: tuple[float, ...] = field(default=(), kw_only=True)
    _smooth_plan: _SmoothCohortPlan | None = field(default=None, kw_only=True, repr=False)

    @property
    def history(self) -> pd.DataFrame:
        """Distinct price trials and signed residuals, in evaluation order."""
        return pd.DataFrame(self._trials, columns=[
            "ratio", "tax", "capital_gap", "fiscal_gap", "goods_gap", "ratio_gap", "tax_gap"
        ])

    def reform(
        self, pension: float, *, fiscal_bracket: tuple[float, float] | None = None,
        **equilibrium_options: Any,
    ) -> PensionReform:
        """Change the base benefit and compare three closures from this same baseline.

        Solve once at the initial tax and prices, once adjusting only payroll
        tax, then clearing both markets. Extra arguments select the new GE
        search. For each closure reoptimize work, claiming and saving.
        """
        self.validate(strict=True)
        old = self.household.model
        benefit = (_number(pension, "pension"),)*old.horizon
        fixed = replace(old, pension=benefit)
        # Several taxes can balance a single plan. Without a requested
        # branch change an unchanged policy should recover its own allocation.
        if benefit[old._start:] == old.pension[old._start:]:
            if fiscal_bracket is None:
                upper = (1.+self.tax)/2
                fiscal_bracket = (self.tax, upper) if upper < 1 else (0., self.tax)
            equilibrium_options.setdefault("ratio_bracket", self.ratio_bracket)
            equilibrium_options.setdefault("tax_bracket", self.tax_bracket)
            if "initial" not in equilibrium_options:
                equilibrium_options["initial"] = (self.ratio, self.tax)
        if equilibrium_options.get("saving", old.saving) != old.saving:
            raise ValueError("solve the baseline with the same saving method as the reform")
        outside = fixed.solve()
        fiscal = balance_pension(fixed, bracket=fiscal_bracket)
        economy = replace(self.economy, model=replace(self.economy.model, pension=benefit))
        final = economy.solve(**equilibrium_options)
        final.validate(strict=True)
        return PensionReform(self, outside, fiscal, final)

    def transition(self, pension: float, *, periods: int, **options: Any) -> Any:
        """Announce a permanent base pension and solve from this population at date zero."""
        from .pension_transition import pension_transition
        if self.sigma_eps is not None and "sigma_eps" not in options:
            options["sigma_eps"] = self.sigma_eps
        if self.homotopy_schedule and "homotopy_schedule" not in options:
            options["homotopy_schedule"] = self.homotopy_schedule
        return pension_transition(self, pension, periods=periods, **options)

    def _collect(self, audit):
        if self.sigma_eps is not None and self._smooth_plan is not None:
            e = self.economy
            acc = _smooth_pension_accounts(self._smooth_plan)
            w, R = _prices(e, self.ratio)
            K = acc["saving"]
            L = acc["earnings"] / w
            Y = e.tfp * (K ** e.alpha) * (L ** (1.0 - e.alpha))
            audit.flag("prices", True, "Smooth EV1 DC-EGM homotopy prices match technology and tax")
            audit.error("capital", (K - self.ratio * L) / min(1.0, self.ratio * L), self.tol, "Capital market clearing")
            audit.error("government", acc["balance"] / min(1.0, acc["pension"]), self.tol, "Pension budget clearing")
            audit.error("goods", (Y - acc["consumption"] - e.depreciation * K) / min(1.0, Y), self.tol, "Goods market clearing")
            audit.error("ownership", (K - acc["assets"] - acc["exit_assets"]) / max(K, 1e-12), 1e-10, "Saving splits into survivors and estates")
            audit.add("homotopy", "info", f"Smooth EV1 taste-shock scale sigma_eps={self.sigma_eps:g}, schedule={self.homotopy_schedule}")
            return
        e, h = self.economy, self.household
        try:
            lo, hi, tol = _bounds(self.ratio_bracket, self.tax_bracket, self.tol)
            x = np.array(_pair((self.ratio, self.tax), "prices"))
            w, R = _prices(e, self.ratio)
            valid = (np.all(x >= lo) and np.all(x <= hi) and isinstance(h, LifeCycleSolution)
                     and h.model == replace(
                         e.model,
                         wage=(w,) * e.model.horizon,
                         gross_return=(R,) * e.model.horizon,
                         tax=(self.tax,) * e.model.horizon,
                     ))
            for field in ("wage", "gross_return", "capital", "labor", "output", "consumption",
                          "revenue", "estates", "pensions"):
                valid = valid and _number(getattr(self, field), field) >= 0
        except (AttributeError, TypeError, ValueError, ArithmeticError):
            valid = False
        audit.flag("prices", bool(valid), "Household inputs match technology, tax and policy")
        if not valid:
            return
        h._collect(audit)
        if any(c.status == "fail" for c in audit.checks):
            return

        # Reconstruct aggregates from state probabilities and choices,
        # independently of the profile table used in the search.
        m = h.model
        z = len(m.initial)
        mass = np.cumprod((1., *m.survival[:-1]))[:, None, None]*h.distribution
        labor = np.sum(mass[:, :z]*h.hours[:, :z]*np.asarray(m.efficiency)[:, None, None]
                       * np.asarray(m.productivity)[None, :, None])
        saving = h.saving
        K = np.sum(mass*saving)
        lost = np.sum(mass*saving*(1-np.asarray(m.survival))[:, None, None])
        owners = np.sum(mass*np.asarray(m.assets))
        factors = np.zeros(m.horizon)
        factors[m._start:m._start+len(m.claim_factors)] = m.claim_factors
        claims = (h.distribution[:, :z]*h.retired[:, :z]).sum(axis=(1, 2))
        benefits = h._alive @ (np.cumsum(factors*claims)*m.pension)
        C = np.sum(mass*h.consumption)
        tax = w*labor*self.tax
        if not (K > 0 and labor > 0 and benefits > 0):
            audit.flag("production", False, "Positive capital, labor and pension spending required")
            return
        Y = e.tfp*K**e.alpha*labor**(1-e.alpha)
        expected = np.array([w, R, K, labor, Y, C, tax, R*lost, benefits])
        reported = np.array([self.wage, self.gross_return, self.capital, self.labor,
                             self.output, self.consumption, self.revenue, self.estates, self.pensions])
        scale = np.where(expected > 0, expected, 1.)
        mismatch = np.where(expected > 0, (reported-expected)/scale, reported != 0)
        audit.error("aggregates", mismatch, 1e-11,
                    "Factor prices and totals reconstructed from the state distribution")
        audit.error("ownership", (K-owners-lost)/K, 1e-10, "Saving belongs to survivors or estates")
        audit.error("capital", (K-self.ratio*labor)/min(1., self.ratio*labor), tol,
                    "Capital clearing per entrant and relative to demand")
        audit.error("government", (tax+R*lost-benefits)/min(1., benefits), tol,
                    "Payroll plus gross estates less pensions, absolute and relative to benefits")
        audit.error("goods", (Y-C-e.depreciation*K)/min(1., Y), tol,
                    "Output less consumption and replacement investment")
        audit.error("factor_payments", (Y-w*labor-(R-1+e.depreciation)*K)/Y, tol,
                    "Competitive factor payments exhaust production")
        try:
            trace = np.asarray(self._trials, dtype=float)
            usable = (trace.ndim == 2 and trace.shape[1] == 7 and 0 < len(trace) <= 10000
                      and np.isfinite(trace).all() and (trace[:, :2] >= lo).all()
                      and (trace[:, :2] <= hi).all()
                      and len(np.unique(trace[:, :2], axis=0)) == len(trace))
            if usable:
                actual = trace[(trace[:, :2] == x).all(axis=1), 2:]
                gap = tax+R*lost-benefits
                target = [K-self.ratio*labor, gap, Y-e.depreciation*K-C,
                          K/labor-self.ratio, -gap/(w*labor)]
                scale = np.array([K, benefits, Y, self.ratio, benefits/(w*labor)])
                usable = actual.shape == (1, 5) and np.all(abs(actual-target) <= 1e-11*scale)
        except (ArithmeticError, TypeError, ValueError):
            usable = False
        audit.flag("history", bool(usable), "Search trace contains the selected allocation and its residuals")
        audit.add("scope", "info", "Stationary pure policies on a finite grid. Check other starts and grids.")


@dataclass(frozen=True)
class PensionReform(_TabularResultMixin):
    """Common-baseline comparisons. Each row describes a stationary population."""

    baseline: PensionEquilibrium
    fixed: LifeCycleSolution
    financed: PensionBalance
    equilibrium: PensionEquilibrium

    def summary(self, *, age: int | None = None) -> pd.DataFrame:
        """Report taxes, prices, aggregate flows and consumption equivalents in percent."""
        for allocation in (self.baseline, self.fixed, self.financed, self.equilibrium):
            allocation.validate(strict=True)
        base = self.baseline.household
        plan = self.fixed.model.pension
        if (self.fixed.model != replace(base.model, pension=plan)
                or self.financed.model != self.fixed.model or self.financed.instrument != "tax"
                or self.equilibrium.economy != replace(
                    self.baseline.economy, model=replace(self.baseline.economy.model, pension=plan)
                )):
            raise ValueError("reform allocations must share one baseline and one new pension plan")
        if age is not None:
            age = _integer(age, "age")
            if not base.model.first_age <= age < base.model.first_age + base.model.horizon:
                raise ValueError("age outside the cohort")
        rows = {}
        for key, h in (("baseline", base), ("fixed", self.fixed),
                       ("financed", self.financed.household), ("equilibrium", self.equilibrium.household)):
            a = pension_accounts(h, strict=False)
            row = dict(tax=h.model.tax[0], wage=h.model.wage[0], gross_return=h.model.gross_return[0],
                       saving=a.saving, hours=a.hours, consumption=a.consumption, payroll=a.payroll,
                       estates=a.estates, pensions=a.pension, balance=a.balance,
                       cev_percent=100*base.consumption_equivalent(h))
            if age is not None:
                row["retired"] = h.profile().loc[age, "retired"]
            rows[key] = row
        return pd.DataFrame.from_dict(rows, orient="index")


def load_pension_ge(
    source: str | Path, *, params: Mapping[str, Any] | None = None,
) -> PensionEconomy:
    """Read a lifecycle block followed by pension_ge with alpha, depreciation and optional tfp."""
    model, production = _read_cohort(source, params, production=True)
    return PensionEconomy(model, **production)
