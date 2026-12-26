"""Two-asset HANK equilibrium with nominal bonds and an illiquid real consol.

The consol has fixed unit supply and a constant real coupon. Its price clears
the illiquid asset market; capital gains affect household returns, while taxes
finance coupons and liquid interest. Common hours are set by a flexible union.
This aggregate closure is distinct from a model with productive capital.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
import numpy as np

from .hank_sequence_space import (_solve_two_asset_household_block, _two_asset_step,
    _two_asset_forward, _two_asset_expectation, _two_asset_cost, _lottery_2d,
    _two_asset_refine_root)

__all__ = ["TwoAssetHANKSteadyState", "calibrate_two_asset_equilibrium"]


@dataclass
class _TwoAssetTape:
    """Recorded 2D EGM brackets, slopes, and active sets for matrix-free analytic JVPs."""
    a_grid: np.ndarray
    b_grid: np.ndarray
    s_grid: np.ndarray
    pi_s: np.ndarray
    beta_eff: float | np.ndarray
    gamma: float
    r_b: float
    r_a: float
    z: float
    chi_0: float
    chi_1: float
    a_bar: float
    # Unconstrained root-finding state on (na, nb, ns)
    j0: np.ndarray
    j1: np.ndarray
    w_a: np.ndarray
    sWb: np.ndarray
    corner_lo: np.ndarray
    corner_hi: np.ndarray
    Wb_at: np.ndarray
    c_endo: np.ndarray
    b_endo: np.ndarray
    cd_endo: np.ndarray
    cdd_endo: np.ndarray
    dg_unc: np.ndarray
    # 1D b_endo -> b_grid interpolation brackets on (na, ns, nb)
    k_b: np.ndarray
    w_b: np.ndarray
    span_b: np.ndarray
    ae0: np.ndarray
    ae1: np.ndarray
    db_step: np.ndarray
    # Liquidity-constrained active set (b' = b_min)
    constrained: np.ndarray
    ic: np.ndarray
    kc: np.ndarray
    sc: np.ndarray
    c_lo: np.ndarray
    c_hi: np.ndarray
    m0: np.ndarray
    m1: np.ndarray
    w_ac: np.ndarray
    c_con: np.ndarray
    cd_con: np.ndarray
    cdd_con: np.ndarray
    dh_con: np.ndarray
    # Final policy & envelope state
    ap: np.ndarray
    bp: np.ndarray
    c: np.ndarray
    uc: np.ndarray
    chi: np.ndarray
    chi_d: np.ndarray
    chi_a: np.ndarray
    chi_dd: np.ndarray
    clamp_a: np.ndarray
    clamp_b: np.ndarray
    floored: np.ndarray


def _build_two_asset_tape(hh: Any, r_b: float, r_a: float, z: float) -> _TwoAssetTape:
    """Record 2D EGM brackets and implicit-function slopes at steady state (O(N) memory)."""
    a = hh.a_grid
    b_grid = hh.b_grid
    s_grid = hh.s_grid
    pi_s = hh.pi_s
    beta_eff = hh.beta_vec[None, None, :] if getattr(hh, "beta_vec", None) is not None else float(hh.beta)
    gamma = float(hh.gamma)
    chi_0, chi_1, a_bar = float(hh.chi_0), float(hh.chi_1), float(hh.a_bar)

    na, nb, ns = len(a), len(b_grid), len(s_grid)
    Wa = beta_eff * (hh.Va_ss @ pi_s.T)
    Wb = beta_eff * (hh.Vb_ss @ pi_s.T)
    chi_n, chid_n, _, _ = _two_asset_cost(a[:, None], a[None, :], r_a, chi_0, chi_1, a_bar)

    ia = np.arange(na)[:, None, None]
    ib = np.arange(nb)[None, :, None]
    is_ = np.arange(ns)[None, None, :]
    income = z * s_grid[None, None, :]

    G = Wa[:, None, :, :] - Wb[:, None, :, :] * (1.0 + chid_n[:, :, None, None])
    neg = G < 0
    any_neg = neg.any(axis=0)
    first = np.argmax(neg, axis=0)
    corner_lo = any_neg & (first == 0)
    corner_hi = ~any_neg
    j1 = np.where(any_neg & (first > 0), first, 1)
    j0 = j1 - 1
    x0 = a[j0]
    dx = a[j1] - x0
    Wa0, Wa1 = Wa[j0, ib, is_], Wa[j1, ib, is_]
    Wb0, Wb1 = Wb[j0, ib, is_], Wb[j1, ib, is_]
    sWa = (Wa1 - Wa0) / dx
    sWb = (Wb1 - Wb0) / dx
    a_now = np.broadcast_to(a[:, None, None], (na, nb, ns))

    def g_unc(x):
        Wa_x = Wa0 + sWa * (x - x0)
        Wb_x = Wb0 + sWb * (x - x0)
        _, cd, _, cdd = _two_asset_cost(x, a_now, r_a, chi_0, chi_1, a_bar)
        return Wa_x - Wb_x * (1.0 + cd), sWa - sWb * (1.0 + cd) - Wb_x * cdd

    ap_endo = _two_asset_refine_root(g_unc, x0, a[j1], G[j0, ia, ib, is_], G[j1, ia, ib, is_])
    ap_endo = np.where(corner_lo, a[0], np.where(corner_hi, a[-1], ap_endo))
    w_a = np.clip((ap_endo - x0) / dx, 0.0, 1.0)
    Wb_at = np.where(
        corner_lo, Wb[0, ib, is_],
        np.where(corner_hi, Wb[-1, ib, is_], Wb0 + sWb * (w_a * dx)),
    )
    c_endo = Wb_at ** (-1.0 / gamma)
    chi_endo, cd_endo, _, cdd_endo = _two_asset_cost(ap_endo, a_now, r_a, chi_0, chi_1, a_bar)
    cdd_endo = np.where(np.isfinite(cdd_endo), cdd_endo, 0.0)
    dg_unc = sWa - sWb * (1.0 + cd_endo) - Wb_at * cdd_endo
    b_endo = (c_endo + ap_endo + b_grid[None, :, None] + chi_endo - (1.0 + r_a) * a_now - income) / (1.0 + r_b)

    be = np.moveaxis(b_endo, 1, 2)
    ae = np.moveaxis(ap_endo, 1, 2)
    k_b = np.clip((be[:, :, None, :] <= b_grid[None, None, :, None]).sum(axis=-1) - 1, 0, nb - 2)
    xb0 = np.take_along_axis(be, k_b, axis=-1)
    xb1 = np.take_along_axis(be, k_b + 1, axis=-1)
    span_b = np.where(np.abs(xb1 - xb0) > 1e-300, xb1 - xb0, 1e-300)
    w_b = (b_grid[None, None, :] - xb0) / span_b
    db_step = b_grid[k_b + 1] - b_grid[k_b]
    ae0 = np.take_along_axis(ae, k_b, axis=-1)
    ae1 = np.take_along_axis(ae, k_b + 1, axis=-1)
    bp_raw = np.moveaxis(b_grid[k_b] + w_b * db_step, 2, 1)
    ap_raw = np.moveaxis(ae0 * (1.0 - w_b) + ae1 * w_b, 2, 1)
    cash = (1.0 + r_b) * b_grid[None, :, None] + (1.0 + r_a) * a[:, None, None] + income

    constrained = b_grid[None, :, None] < b_endo[:, 0:1, :]
    if constrained.any():
        ic, kc, sc = np.nonzero(constrained)
        cash_c = cash[ic, kc, sc] - b_grid[0]
        c_nodes = cash_c[None, :] - a[:, None] - chi_n[:, ic]
        slope_n = 1.0 + chid_n[:, ic]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            H = Wa[:, 0, sc] - np.maximum(c_nodes, 1e-300) ** (-gamma) * slope_n
        H = np.where(c_nodes > 0, H, np.where(slope_n > 0, -np.inf, np.inf))
        negc = H < 0
        any_c = negc.any(axis=0)
        fc = np.argmax(negc, axis=0)
        c_lo = any_c & (fc == 0)
        c_hi = np.asarray(~any_c, dtype=bool)
        m1 = np.where(any_c & (fc > 0), fc, 1)
        m0 = m1 - 1
        x0c = a[m0]
        dxc = a[m1] - x0c
        Wa0c = Wa[m0, 0, sc]
        sWac = (Wa[m1, 0, sc] - Wa0c) / dxc
        a_c = a[ic]

        def h_con(x):
            chi_x, cd, _, cdd = _two_asset_cost(x, a_c, r_a, chi_0, chi_1, a_bar)
            c_v = cash_c - x - chi_x
            cp = np.maximum(c_v, 1e-300)
            with np.errstate(over="ignore", invalid="ignore"):
                u1 = cp ** (-gamma)
                h = Wa0c + sWac * (x - x0c) - u1 * (1.0 + cd)
                dh = sWac - (gamma * cp ** (-gamma - 1.0) * (1.0 + cd) ** 2 + u1 * cdd)
            h = np.where(c_v > 0, h, np.where(1.0 + cd > 0, -np.inf, np.inf))
            return h, np.where(c_v > 0, dh, np.nan)

        cols = np.arange(len(ic))
        h_lo = np.where(np.isfinite(H[m0, cols]), H[m0, cols], 1.0)
        h_hi = np.where(np.isfinite(H[m1, cols]), H[m1, cols], -1.0)
        ap_c = _two_asset_refine_root(h_con, x0c, a[m1], h_lo, h_hi)
        ap_c_fin = np.where(c_lo, a[0], np.where(c_hi, a[-1], ap_c))
        w_ac = np.clip((ap_c_fin - x0c) / dxc, 0.0, 1.0)
        chi_con, cd_con, _, cdd_con = _two_asset_cost(ap_c_fin, a_c, r_a, chi_0, chi_1, a_bar)
        cdd_con = np.where(np.isfinite(cdd_con), cdd_con, 0.0)
        c_con = np.maximum(cash_c - ap_c_fin - chi_con, 1e-300)
        dh_con = sWac - (gamma * (c_con ** (-gamma - 1.0)) * ((1.0 + cd_con) ** 2) + (c_con ** (-gamma)) * cdd_con)
        ap_raw[ic, kc, sc] = ap_c_fin
        bp_raw[ic, kc, sc] = b_grid[0]
    else:
        ic = kc = sc = m0 = m1 = np.empty(0, dtype=np.intp)
        c_lo = c_hi = np.empty(0, dtype=bool)
        w_ac = c_con = cd_con = cdd_con = dh_con = np.empty(0, dtype=float)

    clamp_a = (ap_raw < a[0]) | (ap_raw > a[-1])
    clamp_b = (bp_raw < b_grid[0]) | (bp_raw > b_grid[-1])
    ap = np.clip(ap_raw, a[0], a[-1])
    bp = np.clip(bp_raw, b_grid[0], b_grid[-1])
    chi, chi_d, chi_a, chi_dd = _two_asset_cost(ap, a[:, None, None], r_a, chi_0, chi_1, a_bar)
    chi_dd = np.where(np.isfinite(chi_dd), chi_dd, 0.0)
    raw_c = cash - ap - bp - chi
    floored = raw_c < 1e-12
    c = np.maximum(raw_c, 1e-12)
    uc = c ** (-gamma)

    return _TwoAssetTape(
        a_grid=a, b_grid=b_grid, s_grid=s_grid, pi_s=pi_s, beta_eff=beta_eff,
        gamma=gamma, r_b=r_b, r_a=r_a, z=z, chi_0=chi_0, chi_1=chi_1, a_bar=a_bar,
        j0=j0, j1=j1, w_a=w_a, sWb=sWb, corner_lo=corner_lo, corner_hi=corner_hi,
        Wb_at=Wb_at, c_endo=c_endo, b_endo=b_endo, cd_endo=cd_endo, cdd_endo=cdd_endo, dg_unc=dg_unc,
        k_b=k_b, w_b=w_b, span_b=span_b, ae0=ae0, ae1=ae1, db_step=db_step,
        constrained=constrained, ic=ic, kc=kc, sc=sc, c_lo=c_lo, c_hi=c_hi,
        m0=m0, m1=m1, w_ac=w_ac, c_con=c_con, cd_con=cd_con, cdd_con=cdd_con, dh_con=dh_con,
        ap=ap, bp=bp, c=c, uc=uc, chi=chi, chi_d=chi_d, chi_a=chi_a, chi_dd=chi_dd,
        clamp_a=clamp_a, clamp_b=clamp_b, floored=floored,
    )


def _two_asset_jvp(
    tape: _TwoAssetTape,
    dVa_next: np.ndarray,
    dVb_next: np.ndarray,
    dr_b: float,
    dr_a: float,
    dz: float,
) -> np.ndarray:
    """Exact matrix-free directional JVP of 2D EGM step returning packed ``(dVa, dVb, dc, da, db, dchi)``."""
    na, nb, ns = tape.ap.shape
    dWa = tape.beta_eff * (dVa_next @ tape.pi_s.T)
    dWb = tape.beta_eff * (dVb_next @ tape.pi_s.T)

    ib = np.arange(nb)[None, :, None]
    is_ = np.arange(ns)[None, None, :]
    a_3d = tape.a_grid[:, None, None]
    b_3d = tape.b_grid[None, :, None]
    s_3d = tape.s_grid[None, None, :]

    # 1. Unconstrained implicit root JVP
    dWa_at = (1.0 - tape.w_a) * dWa[tape.j0, ib, is_] + tape.w_a * dWa[tape.j1, ib, is_]
    dWb_part = (1.0 - tape.w_a) * dWb[tape.j0, ib, is_] + tape.w_a * dWb[tape.j1, ib, is_]
    delta_g = dWa_at - dWb_part * (1.0 + tape.cd_endo) + tape.Wb_at * tape.cdd_endo * (a_3d * dr_a)
    dap_endo = np.where(
        tape.corner_lo | tape.corner_hi,
        0.0,
        -delta_g / np.where(np.abs(tape.dg_unc) > 1e-300, tape.dg_unc, -1.0),
    )
    dWb_tot = np.where(
        tape.corner_lo, dWb[0, ib, is_],
        np.where(tape.corner_hi, dWb[-1, ib, is_], dWb_part + tape.sWb * dap_endo),
    )
    dc_endo = (-1.0 / tape.gamma) * tape.c_endo * (dWb_tot / tape.Wb_at)
    dchi_endo = tape.cd_endo * (dap_endo - a_3d * dr_a)
    db_endo = (
        dc_endo + dap_endo + dchi_endo - a_3d * dr_a - s_3d * dz - tape.b_endo * dr_b
    ) / (1.0 + tape.r_b)

    # 2. Invert b_endo(a, ., s) onto b_grid JVP
    dbe = np.moveaxis(db_endo, 1, 2)
    dae = np.moveaxis(dap_endo, 1, 2)
    dxb0 = np.take_along_axis(dbe, tape.k_b, axis=-1)
    dxb1 = np.take_along_axis(dbe, tape.k_b + 1, axis=-1)
    dae0 = np.take_along_axis(dae, tape.k_b, axis=-1)
    dae1 = np.take_along_axis(dae, tape.k_b + 1, axis=-1)
    dw_b = -((1.0 - tape.w_b) * dxb0 + tape.w_b * dxb1) / tape.span_b
    dbp = np.moveaxis(dw_b * tape.db_step, 2, 1)
    dap = np.moveaxis(
        (1.0 - tape.w_b) * dae0 + tape.w_b * dae1 + dw_b * (tape.ae1 - tape.ae0), 2, 1
    )

    # 3. Liquidity-constrained (b' = b_min) implicit root JVP
    if len(tape.ic) > 0:
        a_c = tape.a_grid[tape.ic]
        b_c = tape.b_grid[tape.kc]
        s_c = tape.s_grid[tape.sc]
        dcash_c = b_c * dr_b + a_c * dr_a + s_c * dz
        dWa_atc = (
            (1.0 - tape.w_ac) * dWa[tape.m0, 0, tape.sc]
            + tape.w_ac * dWa[tape.m1, 0, tape.sc]
        )
        delta_c = dcash_c + tape.cd_con * (a_c * dr_a)
        delta_cd = -tape.cdd_con * (a_c * dr_a)
        delta_h = (
            dWa_atc
            + tape.gamma * (tape.c_con ** (-tape.gamma - 1.0)) * (1.0 + tape.cd_con) * delta_c
            - (tape.c_con ** (-tape.gamma)) * delta_cd
        )
        dap_c = np.where(
            tape.c_lo | tape.c_hi,
            0.0,
            -delta_h / np.where(np.abs(tape.dh_con) > 1e-300, tape.dh_con, -1.0),
        )
        dap[tape.ic, tape.kc, tape.sc] = dap_c
        dbp[tape.ic, tape.kc, tape.sc] = 0.0

    # 4. Grid clamping, budget consumption, and envelope marginal values
    dap = np.where(tape.clamp_a, 0.0, dap)
    dbp = np.where(tape.clamp_b, 0.0, dbp)
    dd_dep = dap - a_3d * dr_a
    dchi = tape.chi_d * dd_dep
    den = a_3d + tape.a_bar
    dchi_a = -dr_a * tape.chi_d - ((1.0 + tape.r_a) * tape.chi_dd + (tape.chi_1 / den) * tape.chi_d) * dd_dep
    dcash = b_3d * dr_b + a_3d * dr_a + s_3d * dz
    dc = np.where(tape.floored, 0.0, dcash - dap - dbp - dchi)
    duc = -tape.gamma * (tape.uc / tape.c) * dc
    dVb = dr_b * tape.uc + (1.0 + tape.r_b) * duc
    dVa = (dr_a - dchi_a) * tape.uc + (1.0 + tape.r_a - tape.chi_a) * duc

    return np.r_[dVa.ravel(), dVb.ravel(), dc.ravel(), dap.ravel(), dbp.ravel(), dchi.ravel()]


@dataclass
class TwoAssetHANKSteadyState:
    """Solved household distribution and a fully accounted aggregate steady state.

    Bond supply and consol unit supply are the household demands at the supplied
    steady returns. Labor disutility is calibrated to common hours equal to
    output. These are calibration targets, not externally fixed stock targets.
    """
    calibration: dict[str, float]
    distribution: np.ndarray
    aggregates: dict[str, float]
    diagnostics: dict[str, Any]
    converged: bool
    _household: Any = field(repr=False)


def calibrate_two_asset_equilibrium(*, n_a: int = 15, n_b: int = 15, a_max: float = 80., b_max: float = 10.,
                                    beta: float = .98, gamma: float = 1., r_b: float = .005, r_a: float = .0125,
                                    income: float = 1., chi_0: float = 1., chi_1: float = 1., a_bar: float = .25,
                                    mu: float = 1.2, kappa: float = .1, phi: float = 1.5, frisch: float = .5,
                                    household_tolerance: float = 1e-10,
                                    n_s: int = 2, income_process: Any = None,
                                    permanent_types: Any = None, backend: str = "numpy") -> TwoAssetHANKSteadyState:
    """Calibrate a liquid-bond/illiquid-consol economy from the two-asset EGM."""
    from .hank_recursive import _integer
    _integer(n_a, "n_a", 3)
    _integer(n_b, "n_b", 3)
    _integer(n_s, "n_s", 2)
    values = [a_max, b_max, beta, gamma, r_b, r_a, income, chi_0, chi_1, a_bar,
              mu, kappa, phi, frisch, household_tolerance]
    if not np.isfinite(values).all() or not (0 < beta < 1 and mu > 1 and phi > 1
            and kappa > 0 and frisch > 0 and r_a > r_b > -1 and r_a > 0
            and chi_1 >= 1 and household_tolerance > 0):
        raise ValueError("invalid two-asset equilibrium parameters")
    hh = _solve_two_asset_household_block(n_a=n_a, n_b=n_b, a_max=a_max, b_max=b_max,
        beta=beta, gamma=gamma, r_b_ss=r_b, r_a_ss=r_a, w_ss=income,
        chi_0=chi_0, chi_1=chi_1, a_bar=a_bar, tol=household_tolerance,
        n_s=n_s, income_process=income_process, permanent_types=permanent_types,
        backend=backend)
    if not hh.converged or abs(hh.budget_residual) > 1e-8 or min(hh.A_ss, hh.B_ss) <= 0:
        raise ValueError("two-asset stationary household or aggregate budget did not converge with positive asset supplies")
    if abs(hh.N_ss-1) > 1e-10:
        raise ValueError("two-asset productivity must have stationary mean one")
    Y, w = hh.Y_ss, 1/mu
    uc_e = float(np.sum(hh.D_ss*hh.s_grid*hh.c_ss**(-gamma)))
    p = dict(beta=beta, gamma=gamma, r=r_b, r_a=r_a, coupon=r_a, B=hh.B_ss,
             consol_units=hh.A_ss, q=1., Y=Y, w=w, mu=mu, kappa=kappa, phi=phi,
             frisch=frisch, vphi=w*uc_e/Y**(1/frisch), income=income,
             chi_0=chi_0, chi_1=chi_1, a_bar=a_bar)
    tax, div = r_b*hh.B_ss+r_a*hh.A_ss, (1-w)*Y
    proc_desc = (
        "fixed two-state chain"
        if (income_process is None and permanent_types is None and n_s == 2)
        else f"{len(hh.s_grid)}-state discrete household process"
    )
    dist_Err = (
        float(np.max(abs(hh.Lambda @ hh.D_ss.ravel() - hh.D_ss.ravel())))
        if hh.Lambda.size > 0
        else float(np.max(abs(_two_asset_forward(hh.D_ss, hh.a_ss, hh.b_ss, hh.a_grid, hh.b_grid, hh.pi_s) - hh.D_ss)))
    )
    diagnostics = dict(household_policy_error=hh.residual,
        distribution_error=dist_Err,
        budget_error=abs(hh.budget_residual), upper_illiquid_mass=hh.mass_at_a_max,
        upper_liquid_mass=hh.mass_at_b_max, income_process=proc_desc,
        scope="liquid nominal government bonds and fixed-supply illiquid real consols")
    return TwoAssetHANKSteadyState(p, hh.D_ss.copy(),
        dict(Y=Y, C=hh.C_ss, CHI=hh.CHI_ss, A=hh.A_ss, B=hh.B_ss, Tax=tax, Div=div,
             w=w, q=1., N=Y), diagnostics, True, hh)


class _TwoAssetKernel:
    aggregate_names = ("pi", "w", "Y", "q")
    model = "two_asset_consol"

    def __init__(self, ss):
        if not isinstance(ss, TwoAssetHANKSteadyState) or not ss.converged:
            raise ValueError("a converged one- or two-asset HANK steady state is required")
        self.ss = deepcopy(ss)
        self.hh = self.ss._household
        self.d, self.p = self.ss.distribution, self.ss.calibration
        self.shape = self.d.shape
        self.m = np.r_[self.hh.Va_ss.ravel(), self.hh.Vb_ss.ravel()]
        self.Y, self.w, self.r, self.phi = [self.p[k] for k in ("Y", "w", "r", "phi")]
        h = self.hh
        self.constraints = np.column_stack([
            *[np.broadcast_to(np.eye(len(h.s_grid))[j], self.shape).ravel() for j in range(len(h.s_grid))],
            np.broadcast_to(h.b_grid[None, :, None], self.shape).ravel()])
        self._derivatives = None
        self.fd_step = 1e-5
        self._hh_tape = _build_two_asset_tape(self.hh, self.r, self.p["r_a"], self.p["income"])

    def prices(self, u, lag_nominal, shock, distribution=None, lag_q=None):
        p = self.p
        pi, w, Y, q = np.expm1(u[0]), self.w*np.exp(u[1]), self.Y*np.exp(u[2]), np.exp(u[3])
        nominal = self.r+shock+self.phi*pi
        rb = (1+self.r+lag_nominal)/(1+pi)-1
        if lag_q is None:
            d = self.d if distribution is None else distribution
            lag_q = np.sum(d*self.hh.a_grid[:, None, None])/p["consol_units"]
        ra = (q+p["coupon"])/lag_q-1
        adj = p["mu"]/(p["mu"]-1)/(2*p["kappa"])*u[0]**2*Y
        tax = rb*p["B"]+p["coupon"]*p["consol_units"]
        income = Y-adj-tax
        if not np.isfinite([pi, w, Y, q, rb, ra, income]).all() or min(1+nominal, 1+rb, 1+ra, w, Y, q, lag_q, income) <= 0:
            raise ValueError("two-asset equilibrium left the positive price/income domain")
        return dict(pi=pi, w=w, Y=Y, q=q, nominal=nominal, r=rb, r_a=ra, adj=adj,
                    tax=tax, div=(1-w)*Y-adj, income=income)

    def backward(self, expected, prices):
        h, nm = self.hh, self.d.size
        result = _two_asset_step(expected[:nm].reshape(self.shape), expected[nm:].reshape(self.shape),
            h.a_grid, h.b_grid, h.s_grid, h.pi_s, h.beta, h.gamma, prices["r"], prices["r_a"],
            prices["income"], h.chi_0, h.chi_1, h.a_bar)
        Va, Vb, c, a, b, deposit, cost = result
        return dict(m=np.r_[Va.ravel(), Vb.ravel()], c=c, a=a, b=b, deposit=deposit, chi=cost)

    def forward(self, d, h):
        hh = self.hh
        return _two_asset_forward(d, h["a"], h["b"], hh.a_grid, hh.b_grid, hh.pi_s)

    def fixed_forward(self, delta):
        if self.hh.Lambda.size > 0:
            return self.hh.Lambda @ delta
        hh = self.hh
        return _two_asset_forward(
            delta.reshape(self.shape), hh.a_ss, hh.b_ss, hh.a_grid, hh.b_grid, hh.pi_s
        ).ravel()

    def _pack(self, h):
        return np.r_[h["m"], h["c"].ravel(), h["a"].ravel(), h["b"].ravel(), h["chi"].ravel()]

    def _response(self, dm, dp, epsilon):
        v = dict(r=self.r, r_a=self.p["r_a"], income=self.p["income"])
        out = []
        for sign in (1, -1):
            prices = {key: v[key]+sign*epsilon*value for key, value in zip(v, dp)}
            out.append(self._pack(self.backward(self.m+sign*epsilon*dm, prices)))
        return (out[0]-out[1])/(2*epsilon)

    def _forward_dot(self, dd, da, db):
        h = self.hh
        al, ah, wal, wah, bl, bh, wbl, wbh = _lottery_2d(h.a_ss, h.b_ss, h.a_grid, h.b_grid)
        ad = np.divide(da, h.a_grid[ah]-h.a_grid[al], out=np.zeros_like(da), where=ah!=al)
        bd = np.divide(db, h.b_grid[bh]-h.b_grid[bl], out=np.zeros_like(db), where=bh!=bl)
        na, nb, ne = self.shape
        out = np.zeros_like(self.d)
        for ia, wa, dwa in ((al, wal, -ad), (ah, wah, ad)):
            for ib, wb, dwb in ((bl, wbl, -bd), (bh, wbh, bd)):
                mass = dd*wa*wb+self.d*(dwa*wb+wa*dwb)
                for e in range(ne):
                    out[:, :, e] += np.bincount((ia[:, :, e]*nb+ib[:, :, e]).ravel(),
                        weights=mass[:, :, e].ravel(), minlength=na*nb).reshape(na, nb)
        return out@h.pi_s

    def seed_directions(self):
        n = self.d.size
        seeds = []
        for dp in np.eye(3):
            out = self._response(np.zeros_like(self.m), dp, self.fd_step)
            seeds.append(self._forward_dot(np.zeros_like(self.d), out[3*n:4*n].reshape(self.shape),
                                          out[4*n:5*n].reshape(self.shape)).ravel())
        return np.column_stack(seeds)

    def moment_directions(self):
        h = self.hh
        return np.column_stack([h.a_ss.ravel(), h.b_ss.ravel(), h.c_ss.ravel(), h.chi_ss.ravel(),
            (h.s_grid*h.c_ss**(-h.gamma)).ravel(),
            np.broadcast_to(h.a_grid[:, None, None], self.shape).ravel()])

    def _tangent(self, dm, dp):
        """Matrix-free piecewise-analytic 2D EGM JVP (allocates zero dense derivative cache)."""
        n = self.d.size
        dm_arr = np.asarray(dm, dtype=float)
        dp_arr = np.asarray(dp, dtype=float)
        if not np.any(dm_arr) and not np.any(dp_arr):
            return np.zeros(6 * n, dtype=float)
        if getattr(self.hh, "r_b_spread", None) is not None or getattr(self.hh, "r_a_spread", None) is not None:
            scale = max(float(np.max(abs(dm_arr) / (1.0 + abs(self.m)))), float(np.max(abs(dp_arr))))
            if scale == 0.0:
                return np.zeros(6 * n, dtype=float)
            return self._response(dm_arr / scale, dp_arr / scale, 1e-6) * scale
        return _two_asset_jvp(
            self._hh_tape,
            dm_arr[:n].reshape(self.shape),
            dm_arr[n:].reshape(self.shape),
            float(dp_arr[0]),
            float(dp_arr[1]),
            float(dp_arr[2]),
        )

    def linear_residual(self, cur, nxt, basis, rho):
        k, n, p, hh = basis.rank, self.d.size, self.p, self.hh
        ns = k+2
        dd = (basis.vectors@cur[:k]).reshape(self.shape)
        ilag, shock = cur[k:ns]
        pi, w, Y, q = cur[-4:]
        drb = ilag-(1+self.r)*pi
        lagq = np.sum(dd*hh.a_grid[:, None, None])/p["consol_units"]
        dra = q-(1+p["r_a"])*lagq
        dz = self.Y*Y-p["B"]*drb
        response = self._tangent(nxt[ns:ns+2*n], np.array([drb, dra, dz]))
        dm = response[:2*n]
        dc, da, db, dchi = [v.reshape(self.shape) for v in np.split(response[2*n:], 4)]
        dist = self._forward_dot(dd, da, db)
        uc = hh.c_ss**(-hh.gamma)
        duce = np.sum(hh.s_grid*(dd*uc-self.d*hh.gamma*uc/hh.c_ss*dc))
        labor = self.w*(w*np.sum(self.d*hh.s_grid*uc)+duce)-p["vphi"]*self.Y**(1/p["frisch"])*Y/p["frisch"]
        return np.r_[nxt[:k]-basis.vectors.T@dist.ravel(), nxt[k]-shock-self.phi*pi,
            nxt[k+1]-rho*shock, cur[ns:ns+2*n]-dm,
            p["kappa"]*self.w*w-pi+nxt[-4]/(1+self.r),
            np.sum(self.d*db+dd*hh.b_ss),
            labor, np.sum(self.d*da+dd*hh.a_ss)-p["consol_units"]*q]

    def markets(self, d, h, v, continuation):
        p, hh = self.p, self.hh
        A, B, C, chi = [float(np.sum(d*h[key])) for key in ("a", "b", "c", "chi")]
        labor = v["w"]*np.sum(d*hh.s_grid*h["c"]**(-hh.gamma))-p["vphi"]*v["Y"]**(1/p["frisch"])
        nkpc = p["kappa"]*(v["w"]-self.w)-np.log1p(v["pi"])+continuation
        return np.array([nkpc, B-p["B"], labor, A-v["q"]*p["consol_units"]]), dict(
            pi=v["pi"], w=v["w"]-self.w, Y=v["Y"]-self.Y, q=v["q"]-1,
            C=C-self.ss.aggregates["C"], A=A-p["consol_units"], B=B-p["B"],
            r=v["r"]-self.r, r_a=v["r_a"]-p["r_a"], CHI=chi-self.ss.aggregates["CHI"],
            Tax=v["tax"]-self.ss.aggregates["Tax"], Div=v["div"]-self.ss.aggregates["Div"],
            nkpc_res=nkpc, liquid_mkt=B-p["B"], illiquid_mkt=A-v["q"]*p["consol_units"],
            labor_mkt=labor, goods_mkt=v["Y"]-C-chi-v["adj"])

    def household_checks(self, d, h, v, expected):
        hh, n = self.hh, self.d.size
        a, b = hh.a_grid[:, None, None], hh.b_grid[None, :, None]
        budget = h["c"]+h["a"]+h["b"]+h["chi"]-(1+v["r"])*b-(1+v["r_a"])*a-v["income"]*hh.s_grid
        uc = h["c"]**(-hh.gamma)
        cd = _two_asset_cost(h["a"], a, v["r_a"], hh.chi_0, hh.chi_1, hh.a_bar)[1]
        errors = []
        for marginal, lhs, policy, grid in ((expected[:n], uc*(1+cd), h["a"], hh.a_grid),
                                            (expected[n:], uc, h["b"], hh.b_grid)):
            rhs = hh.beta*_two_asset_expectation(marginal.reshape(self.shape), h["a"], h["b"],
                                                 hh.a_grid, hh.b_grid, hh.pi_s)
            gap = np.where(policy <= grid[0]+1e-10, np.maximum(rhs-lhs, 0),
                           np.where(policy >= grid[-1]-1e-10, np.maximum(lhs-rhs, 0), abs(lhs-rhs)))
            errors.append(gap/uc)
        error = np.maximum(*errors)
        return dict(budget_error=float(abs(budget).max()), euler_kkt_max=float(error.max()),
            euler_kkt_mean=float(np.sum(d*error)), minimum_consumption=float(h["c"].min()),
            grid_exit_mass=float(np.sum(d[(h["a"]<hh.a_grid[0]) | (h["a"]>hh.a_grid[-1]) |
                                         (h["b"]<hh.b_grid[0]) | (h["b"]>hh.b_grid[-1])])),
            upper_grid_mass=float(max(d[-1].sum(), d[:, -1].sum())))
