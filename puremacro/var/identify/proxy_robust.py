"""Weak-IV-robust Anderson-Rubin & Kleibergen KLM confidence sets for Proxy-SVARs.

Implements single- and multi-instrument (``k_z >= 1``) delta-method,
Anderson-Rubin (AR), and Kleibergen (2002) KLM confidence sets of
Montiel Olea, Stock & Watson (2021) for impulse responses of a Structural
Vector Autoregression identified with external instrument(s), together with
Montiel Olea & Pflueger (2013) Patnaik ``K_eff`` effective degrees-of-freedom
critical values and simultaneous ``supt`` horizon projection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from ..._linalg import inv_xtx
from ...core.results import _TabularResultMixin
from ...inference.hac import newey_west_se
from ...inference.supt import supt_band
from ...inference.weak_iv import _bartlett_lrv
from ...lp.iv import (
    _eval_klm_statistic,
    _invert_ar_statistic_with_intervals,
    mop_critical_values,
    patnaik_effective_df,
)
from ...regress.ols import _default_maxlags
from ...reports import _df_to_latex, _df_to_markdown, _df_to_typst
from ..estimate import estimate_var

__all__ = ["ProxyARSetResult", "proxy_svar_ar_set"]

_VALID_HAC_ALIASES: dict[str, str] = {
    "newey_west": "newey_west",
    "nw": "newey_west",
    "bartlett": "newey_west",
    "ehw": "ehw",
    "white": "ehw",
    "hc0": "ehw",
}

_OP_CUTOFF_10PCT = 23.1086


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous read-only float copy for frozen dataclass storage."""
    out = np.array(arr, dtype=float, copy=True)
    out.setflags(write=False)
    return out


def _check_int(value: Any, name: str, *, minimum: int) -> int:
    """Validate an integer parameter strictly (rejects bool and non-integral floats)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {out}")
    return out


def _compute_ma_matrices(A_list: Sequence[np.ndarray], horizon: int) -> list[np.ndarray]:
    """Compute reduced-form Wold MA matrices C_0, ..., C_horizon for VAR(p)."""
    n = A_list[0].shape[0]
    p = len(A_list)
    C: list[np.ndarray] = [np.eye(n, dtype=float)]
    for h in range(1, horizon + 1):
        ch = np.zeros((n, n), dtype=float)
        for j in range(1, min(h, p) + 1):
            ch += C[h - j] @ A_list[j - 1]
        C.append(ch)
    return C


def _solve_ar_quadratic(
    a: float,
    b: float,
    c: float,
) -> tuple[str, float, float, tuple[float, float], tuple[tuple[float, float], ...]]:
    """Solve ``a * lambda^2 + b * lambda + c <= 0`` exactly."""
    if a == 0.0:
        if b == 0.0:
            if c <= 0.0:
                return "real_line", -np.inf, np.inf, (-np.inf, np.inf), ((-np.inf, np.inf),)
            return "empty", np.nan, np.nan, (np.nan, np.nan), ()
        root = float(-c / b)
        if b > 0.0:
            return "union_of_rays", -np.inf, np.inf, (-np.inf, root), ((-np.inf, root),)
        return "union_of_rays", -np.inf, np.inf, (root, np.inf), ((root, np.inf),)

    disc = math.fsum([b * b, -4.0 * a * c])
    if a > 0.0:
        if disc < 0.0:
            tol = 64.0 * float(np.finfo(float).eps) * (b * b + 4.0 * abs(a * c))
            if abs(disc) <= tol:
                r = float(-b / (2.0 * a))
                return "bounded", r, r, (r, r), ((r, r),)
            return "empty", np.nan, np.nan, (np.nan, np.nan), ()
        if disc == 0.0:
            r = float(-b / (2.0 * a))
            return "bounded", r, r, (r, r), ((r, r),)
        sqrt_d = math.sqrt(disc)
        q = -0.5 * (b + math.copysign(sqrt_d, b))
        r1 = float(q / a) if q != 0.0 else 0.0
        r2 = float(c / q) if q != 0.0 else 0.0
        if np.isfinite(r1) and np.isfinite(r2):
            r_lo, r_hi = (r1, r2) if r1 <= r2 else (r2, r1)
            return "bounded", r_lo, r_hi, (r_lo, r_hi), ((r_lo, r_hi),)
        return _solve_ar_quadratic(0.0, b, c)

    if disc <= 0.0:
        return "real_line", -np.inf, np.inf, (-np.inf, np.inf), ((-np.inf, np.inf),)
    sqrt_d = math.sqrt(disc)
    q = -0.5 * (b + math.copysign(sqrt_d, b))
    r1 = float(q / a) if q != 0.0 else 0.0
    r2 = float(c / q) if q != 0.0 else 0.0
    if not (np.isfinite(r1) and np.isfinite(r2)):
        return _solve_ar_quadratic(0.0, b, c)
    r_lo, r_hi = (r1, r2) if r1 <= r2 else (r2, r1)
    if r_lo == r_hi:
        return "real_line", -np.inf, np.inf, (-np.inf, np.inf), ((-np.inf, np.inf),)
    return "union_of_rays", -np.inf, np.inf, (r_lo, r_hi), ((-np.inf, r_lo), (r_hi, np.inf))


def _map_lp_kind_to_proxy_type(kind: str) -> str:
    if kind == "unbounded_rays":
        return "union_of_rays"
    if kind == "all_real":
        return "real_line"
    return kind


def _sim_sup_chi2_quantile(
    Q_blocks: list[np.ndarray],
    V_theta: np.ndarray,
    level: float,
    n_mc: int,
    seed: int,
) -> float:
    """Simultaneous ``level`` quantile of ``max_{h in H} ||V_{h}^{-1/2} g_h||_2^2``.

    ``Q_blocks`` contains one ``(d, dim_theta)`` linearized moment Jacobian per
    active horizon ``h``. Under the joint Gaussian limit of ``theta_hat``, the
    stacked whitened vector ``zeta`` has covariance ``Omega_zeta`` across all
    horizons, reducing identically to ``supt^2`` when ``d == 1``.
    """
    if not Q_blocks:
        return float(chi2.ppf(level, df=1))
    d = Q_blocks[0].shape[0]
    if len(Q_blocks) == 1:
        return float(chi2.ppf(level, df=d))

    whitened_rows: list[np.ndarray] = []
    for Q_h in Q_blocks:
        V_h = 0.5 * (Q_h @ V_theta @ Q_h.T + (Q_h @ V_theta @ Q_h.T).T)
        vals, vecs = np.linalg.eigh(V_h)
        pos = np.maximum(vals, 1e-30)
        inv_sqrt = (vecs * (1.0 / np.sqrt(pos))) @ vecs.T
        whitened_rows.append(inv_sqrt @ Q_h)

    W_stack = np.vstack(whitened_rows)  # (m * d, dim_theta)
    Omega = W_stack @ V_theta @ W_stack.T
    Omega = 0.5 * (Omega + Omega.T)
    ew, ev = np.linalg.eigh(Omega)
    factor = ev * np.sqrt(np.clip(ew, 0.0, None))
    rng = np.random.default_rng(seed)
    m_active = len(Q_blocks)
    Z = rng.standard_normal((n_mc, W_stack.shape[0])) @ factor.T
    Z_blocks = Z.reshape(n_mc, m_active, d)
    chi2_by_h = np.sum(Z_blocks ** 2, axis=2)
    sup_vals = np.max(chi2_by_h, axis=1)
    return float(max(chi2.ppf(level, df=d), float(np.quantile(sup_vals, level))))


@dataclass(frozen=True)
class ProxyARSetResult(_TabularResultMixin):
    """Weak-IV-robust Anderson-Rubin & Kleibergen KLM confidence set result for Proxy-SVAR."""

    point: np.ndarray
    se: np.ndarray
    dm_lower: np.ndarray
    dm_upper: np.ndarray
    ar_lower: np.ndarray
    ar_upper: np.ndarray
    endpoints: np.ndarray
    intervals: tuple[tuple[tuple[float, float], ...], ...]
    set_type: tuple[str, ...]
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    first_stage_F: float
    Gamma: np.ndarray
    A_list: tuple[np.ndarray, ...]
    vcov: np.ndarray
    horizon: int
    p: int
    target_var: int
    normalize_var: int
    level: float
    hac: str
    bandwidth: int
    n_obs: int
    n_proxy_obs: int
    var_names: tuple[str, ...]
    status: str
    k_z: int = 1
    k_eff: float = 1.0
    mop_cv_10: float = _OP_CUTOFF_10PCT
    mop_cv_20: float = 15.0623
    klm_lower: np.ndarray | None = None
    klm_upper: np.ndarray | None = None
    klm_set_type: tuple[str, ...] = ()
    klm_intervals: tuple[tuple[tuple[float, float], ...], ...] = ()
    supt_crit: float | None = None
    ar_supt_crit: float | None = None
    dm_supt_lower: np.ndarray | None = None
    dm_supt_upper: np.ndarray | None = None
    ar_supt_lower: np.ndarray | None = None
    ar_supt_upper: np.ndarray | None = None
    ar_supt_set_type: tuple[str, ...] = ()
    _moment_blocks: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...] = field(
        default=(), repr=False
    )

    def __post_init__(self) -> None:
        for attr in (
            "point",
            "se",
            "dm_lower",
            "dm_upper",
            "ar_lower",
            "ar_upper",
            "endpoints",
            "a",
            "b",
            "c",
            "Gamma",
            "vcov",
        ):
            object.__setattr__(self, attr, _freeze_array(getattr(self, attr)))
        for opt_attr in (
            "klm_lower",
            "klm_upper",
            "dm_supt_lower",
            "dm_supt_upper",
            "ar_supt_lower",
            "ar_supt_upper",
        ):
            val = getattr(self, opt_attr)
            if val is not None:
                object.__setattr__(self, opt_attr, _freeze_array(val))
        object.__setattr__(
            self,
            "A_list",
            tuple(_freeze_array(mat) for mat in self.A_list),
        )

    @property
    def n_instruments(self) -> int:
        """Number of excluded external instruments ``k_z``."""
        return int(self.k_z)

    @property
    def f_eff(self) -> float:
        """Montiel Olea-Pflueger effective first-stage F-statistic."""
        return float(self.first_stage_F)

    @property
    def chi2_crit(self) -> float:
        """Pointwise ``chi2(k_z)`` Anderson-Rubin critical value at ``self.level``."""
        return float(chi2.ppf(self.level, df=self.k_z))

    @property
    def ar_intervals(self) -> tuple[tuple[tuple[float, float], ...], ...]:
        """Disjoint accepted Anderson-Rubin intervals per horizon."""
        return self.intervals

    @property
    def is_bounded(self) -> bool:
        """True if every horizon's AR confidence set is a bounded interval."""
        return all(st == "bounded" for st in self.set_type)

    def contains(self, h: int, value: float | np.ndarray) -> bool | np.ndarray:
        """Test whether candidate value(s) lie inside the AR confidence set at horizon ``h``."""
        h_int = _check_int(h, "h", minimum=0)
        if h_int > self.horizon:
            raise ValueError(f"h={h_int} out of bounds for horizon={self.horizon}")
        arr = np.asarray(value, dtype=float)
        if np.iscomplexobj(value):
            raise ValueError("value must be real")
        accepted = np.zeros(arr.shape, dtype=bool)
        for lo, hi in self.intervals[h_int]:
            accepted |= (arr >= lo) & (arr <= hi)
        return bool(accepted) if accepted.ndim == 0 else accepted

    def ar_stat(self, h: int, value: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the Anderson-Rubin Wald statistic ``AR(lambda)`` at horizon ``h``."""
        h_int = _check_int(h, "h", minimum=0)
        if h_int > self.horizon:
            raise ValueError(f"h={h_int} out of bounds for horizon={self.horizon}")
        lam = np.asarray(value, dtype=float)
        if np.iscomplexobj(value):
            raise ValueError("value must be real")

        if self.k_z == 1 and not self._moment_blocks:
            crit = float(chi2.ppf(self.level, df=1))
            a_h = float(self.a[h_int])
            b_h = float(self.b[h_int])
            c_h = float(self.c[h_int])
            d0 = float(self.Gamma[self.normalize_var])
            C_list = _compute_ma_matrices(self.A_list, h_int)
            ckh = C_list[h_int][self.target_var, :]
            d1 = float(ckh @ self.Gamma)
            num = (d1 - lam * d0) ** 2
            quad = a_h * (lam ** 2) + b_h * lam + c_h
            denom = (num - quad) / crit
            with np.errstate(divide="ignore", invalid="ignore"):
                stat = np.where(
                    denom > 0.0,
                    num / denom,
                    np.where(num == 0.0, 0.0, np.inf),
                )
            return float(stat) if lam.ndim == 0 else stat

        d1_v, d0_v, S11, S10, S00 = self._moment_blocks[h_int]
        flat = np.atleast_1d(lam).ravel()
        d = d1_v[None, :] - flat[:, None] * d0_v[None, :]
        Scross = S10 + S10.T
        V = (
            S11[None, :, :]
            - flat[:, None, None] * Scross[None, :, :]
            + (flat * flat)[:, None, None] * S00[None, :, :]
        )
        out = np.empty(flat.shape[0], dtype=float)
        for i in range(flat.shape[0]):
            di = d[i]
            Vi = 0.5 * (V[i] + V[i].T)
            if np.all(di == 0.0):
                out[i] = 0.0
                continue
            try:
                sol = np.linalg.solve(Vi, di)
            except np.linalg.LinAlgError:
                sol = np.linalg.pinv(Vi) @ di
            val = float(di @ sol)
            out[i] = val if val >= 0.0 else 0.0
        res = out.reshape(lam.shape)
        return float(res) if lam.ndim == 0 else res

    def klm_stat(self, h: int, value: float | np.ndarray) -> float | np.ndarray:
        """Evaluate Kleibergen's (2002) ``KLM(lambda)`` ``chi2(1)`` statistic at horizon ``h``."""
        h_int = _check_int(h, "h", minimum=0)
        if h_int > self.horizon:
            raise ValueError(f"h={h_int} out of bounds for horizon={self.horizon}")
        if np.iscomplexobj(value):
            raise ValueError("value must be real")
        if self.k_z == 1 and not self._moment_blocks:
            return self.ar_stat(h_int, value)
        lam = np.asarray(value, dtype=float)
        d1_v, d0_v, S11, S10, S00 = self._moment_blocks[h_int]
        flat = np.atleast_1d(lam).ravel()
        vals = _eval_klm_statistic(flat, d1_v, d0_v, S11, S10, S00)
        res = vals.reshape(lam.shape)
        return float(res) if lam.ndim == 0 else res

    def to_frame(self, digits: int | None = None) -> pd.DataFrame:
        """Return a tidy DataFrame of point estimates, delta-method CIs, and AR/KLM/supt sets."""
        cols: dict[str, Any] = {
            "h": np.arange(self.horizon + 1, dtype=int),
            "point": np.array(self.point, copy=True),
            "se": np.array(self.se, copy=True),
            "dm_lower": np.array(self.dm_lower, copy=True),
            "dm_upper": np.array(self.dm_upper, copy=True),
            "ar_lower": np.array(self.ar_lower, copy=True),
            "ar_upper": np.array(self.ar_upper, copy=True),
            "endpoint_lo": np.array(self.endpoints[:, 0], copy=True),
            "endpoint_hi": np.array(self.endpoints[:, 1], copy=True),
            "set_type": list(self.set_type),
            "a": np.array(self.a, copy=True),
            "b": np.array(self.b, copy=True),
            "c": np.array(self.c, copy=True),
        }
        if self.klm_lower is not None and self.klm_upper is not None:
            cols["klm_lower"] = np.array(self.klm_lower, copy=True)
            cols["klm_upper"] = np.array(self.klm_upper, copy=True)
            cols["klm_set_type"] = list(self.klm_set_type)
        if self.dm_supt_lower is not None and self.dm_supt_upper is not None:
            cols["dm_supt_lower"] = np.array(self.dm_supt_lower, copy=True)
            cols["dm_supt_upper"] = np.array(self.dm_supt_upper, copy=True)
        if self.ar_supt_lower is not None and self.ar_supt_upper is not None:
            cols["ar_supt_lower"] = np.array(self.ar_supt_lower, copy=True)
            cols["ar_supt_upper"] = np.array(self.ar_supt_upper, copy=True)
            cols["ar_supt_set_type"] = list(self.ar_supt_set_type)

        df = pd.DataFrame(cols)
        if digits is not None:
            str_cols = {"h", "set_type", "klm_set_type", "ar_supt_set_type"}
            num_cols = [c for c in df.columns if c not in str_cols]
            df[num_cols] = df[num_cols].round(digits)
        return df

    def to_markdown(self, digits: int | None = 4) -> str:
        """Render the AR confidence set table as GitHub-flavored Markdown."""
        return _df_to_markdown(self.to_frame(digits=digits), index=False, digits=digits)

    def to_latex(self, digits: int | None = 4) -> str:
        """Render the AR confidence set table as a LaTeX ``tabular``."""
        return _df_to_latex(self.to_frame(digits=digits), index=False, digits=digits)

    def to_typst(self, digits: int | None = 4) -> str:
        """Render the AR confidence set table as a Typst ``#table``."""
        return _df_to_typst(self.to_frame(digits=digits), index=False, digits=digits)

    def summary(self) -> str:
        """Return a human-readable summary of the proxy-SVAR AR/KLM confidence sets."""
        t_name = self.var_names[self.target_var]
        n_name = self.var_names[self.normalize_var]
        f_flag = (
            "STRONG"
            if self.first_stage_F >= self.mop_cv_10
            else "WEAK (delta-method CIs unreliable; use AR / KLM sets)"
        )
        counts = {
            st: sum(1 for x in self.set_type if x == st)
            for st in ("bounded", "union_of_rays", "real_line", "empty")
        }
        lines = [
            "Proxy-SVAR Anderson-Rubin Confidence Set (Montiel Olea, Stock & Watson 2021)",
            f"  target response   : {t_name} (idx={self.target_var})",
            f"  normalized shock  : unit impact on {n_name} (idx={self.normalize_var})",
            f"  instruments (k_z) : k_z={self.k_z} (Patnaik K_eff={self.k_eff:.2f}, MOP 10% CV={self.mop_cv_10:.2f})",
            f"  VAR(p) / horizon  : p={self.p}, H={self.horizon}, T_eff={self.n_obs} (T_z={self.n_proxy_obs})",
            f"  HAC / bandwidth   : {self.hac} (bandwidth={self.bandwidth})",
            f"  confidence level  : {self.level:.2f}",
            f"  first-stage F (OP): {self.first_stage_F:.2f}  [{f_flag}]",
            f"  status            : {self.status} "
            f"(bounded={counts['bounded']}, rays={counts['union_of_rays']}, "
            f"real_line={counts['real_line']}, empty={counts['empty']})",
            "",
            "  h     point        se      dm_CI                  ar_set               type",
        ]
        show_hs = list(range(min(self.horizon + 1, 11)))
        for h in show_hs:
            dm_str = f"[{self.dm_lower[h]:+.3f}, {self.dm_upper[h]:+.3f}]"
            st = self.set_type[h]
            if st == "bounded":
                ar_str = f"[{self.ar_lower[h]:+.3f}, {self.ar_upper[h]:+.3f}]"
            elif st == "union_of_rays":
                e0, e1 = self.endpoints[h]
                ar_str = f"(-inf,{e0:+.2f}]U[{e1:+.2f},inf)"
            elif st == "real_line":
                ar_str = "(-inf, +inf)"
            else:
                ar_str = "empty"
            lines.append(
                f"  {h:<3d} {self.point[h]:+8.4f}  {self.se[h]:7.4f}  {dm_str:<21s}  {ar_str:<21s}  {st}"
            )
        if self.horizon >= 11:
            lines.append(f"  ... ({self.horizon + 1 - 11} more horizons; call .to_frame() for all)")
        return "\n".join(lines)

    def plot(
        self,
        *,
        show_delta_method: bool = True,
        title: str = "",
        ylabel: str = "Response",
        ax: Any = None,
    ) -> Any:
        """Plot point estimates, delta-method CIs, and Anderson-Rubin sets."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
        else:
            fig = ax.figure

        h_grid = np.arange(self.horizon + 1)
        ax.axhline(0.0, color="0.35", linewidth=0.8, linestyle=":")
        ax.plot(h_grid, self.point, color="0.0", linewidth=1.6, label="Point estimate")

        if show_delta_method:
            ax.plot(h_grid, self.dm_lower, color="0.45", linewidth=1.0, linestyle="--", label="Delta-method CI")
            ax.plot(h_grid, self.dm_upper, color="0.45", linewidth=1.0, linestyle="--")

        bounded_mask = np.array([st == "bounded" for st in self.set_type], dtype=bool)
        if bounded_mask.any():
            labeled = False
            idx = 0
            while idx <= self.horizon:
                if not bounded_mask[idx]:
                    idx += 1
                    continue
                end = idx
                while end + 1 <= self.horizon and bounded_mask[end + 1]:
                    end += 1
                sl = slice(idx, end + 1)
                ax.fill_between(
                    h_grid[sl],
                    self.ar_lower[sl],
                    self.ar_upper[sl],
                    color="0.78",
                    alpha=0.55,
                    label=None if labeled else f"{int(round(100 * self.level))}% AR set (bounded)",
                )
                if idx == end:
                    ax.plot([idx, idx], [self.ar_lower[idx], self.ar_upper[idx]], color="0.35", linewidth=3.0)
                labeled = True
                idx = end + 1

        finite_vals = [self.point[np.isfinite(self.point)]]
        if show_delta_method:
            finite_vals.append(self.dm_lower[np.isfinite(self.dm_lower)])
            finite_vals.append(self.dm_upper[np.isfinite(self.dm_upper)])
        if bounded_mask.any():
            finite_vals.append(self.ar_lower[bounded_mask])
            finite_vals.append(self.ar_upper[bounded_mask])
        flat_fin = np.concatenate([v for v in finite_vals if v.size > 0]) if finite_vals else np.array([0.0])
        ymin, ymax = float(np.min(flat_fin)), float(np.max(flat_fin))
        pad = 0.15 * max(ymax - ymin, 1.0)
        y_lo, y_hi = ymin - pad, ymax + pad
        ax.set_ylim(y_lo, y_hi)

        ray_labeled = False
        real_labeled = False
        for h_idx, st in enumerate(self.set_type):
            if st == "union_of_rays":
                r_left, r_right = self.endpoints[h_idx]
                lbl = None if ray_labeled else "AR set (union of rays)"
                if np.isfinite(r_left):
                    top = min(r_left, y_hi)
                    if top > y_lo:
                        ax.vlines(h_idx, y_lo, top, colors="0.2", linestyles="-", linewidth=2.2, label=lbl)
                        lbl = None
                    ax.plot(h_idx, r_left, marker="v", color="0.2", markersize=4)
                if np.isfinite(r_right):
                    bot = max(r_right, y_lo)
                    if bot < y_hi:
                        ax.vlines(h_idx, bot, y_hi, colors="0.2", linestyles="-", linewidth=2.2, label=lbl)
                        lbl = None
                    ax.plot(h_idx, r_right, marker="^", color="0.2", markersize=4)
                ray_labeled = True
            elif st == "real_line":
                ax.axvspan(
                    h_idx - 0.35,
                    h_idx + 0.35,
                    color="0.88",
                    alpha=0.5,
                    hatch="//",
                    label=None if real_labeled else "AR set (real line)",
                )
                real_labeled = True

        t_name = self.var_names[self.target_var]
        n_name = self.var_names[self.normalize_var]
        ax.set_xlabel("Horizon (h)")
        ax.set_ylabel(ylabel)
        ax.set_title(title or f"Proxy-SVAR AR Set: {t_name} (unit shock to {n_name})")
        ax.legend(loc="best", frameon=False, fontsize=8)
        fig.tight_layout()
        return fig


def proxy_svar_ar_set(
    Y: np.ndarray | pd.DataFrame,
    z: Sequence[float] | np.ndarray | pd.Series | pd.DataFrame,
    p: int,
    *,
    horizon: int = 20,
    target_var: int = 0,
    normalize_var: int = 0,
    level: float = 0.95,
    hac: str = "newey_west",
    bandwidth: int | None = None,
    kleibergen_lm: bool = False,
    simultaneous: bool = False,
    n_supt_mc: int = 20_000,
    seed: int = 0,
) -> ProxyARSetResult:
    """Weak-IV-robust Anderson-Rubin & Kleibergen KLM confidence sets for Proxy-SVAR IRFs.

    Supports both a single external proxy (``k_z = 1``, exact closed-form
    quadratic inversion) and multiple external proxies (``k_z >= 2``, rational
    degree-``2 k_z`` Anderson-Rubin inversion + Kleibergen 2002 ``chi2(1)`` KLM
    inversion + Montiel Olea-Pflueger Patnaik ``K_eff`` critical values +
    simultaneous ``supt`` horizon projection).
    """
    p_int = _check_int(p, "p", minimum=1)
    horizon_int = _check_int(horizon, "horizon", minimum=0)
    n_mc_int = _check_int(n_supt_mc, "n_supt_mc", minimum=200)

    if (
        isinstance(level, (bool, np.bool_))
        or not isinstance(level, (int, float, np.integer, np.floating))
    ):
        raise ValueError(f"level must be a finite scalar strictly in (0, 1); got {level!r}")
    level_val = float(level)
    if not math.isfinite(level_val) or not (0.0 < level_val < 1.0):
        raise ValueError(f"level must lie strictly in (0, 1); got {level!r}")

    if not isinstance(hac, str):
        raise ValueError(f"hac must be a string ('newey_west' or 'ehw'); got {hac!r}")
    hac_key = hac.strip().lower().replace("-", "_")
    if hac_key not in _VALID_HAC_ALIASES:
        raise ValueError(
            f"Unsupported hac={hac!r}; expected one of 'newey_west' or 'ehw'."
        )
    hac_canon = _VALID_HAC_ALIASES[hac_key]

    if isinstance(Y, pd.DataFrame):
        var_names = tuple(str(col) for col in Y.columns)
        Y_arr = Y.to_numpy(dtype=float)
    else:
        Y_arr = np.asarray(Y, dtype=float)
        if Y_arr.ndim != 2:
            raise ValueError(f"Y must be 2-D of shape (T, n); got shape {Y_arr.shape}")
        var_names = tuple(f"y_{i}" for i in range(Y_arr.shape[1]))

    if Y_arr.ndim != 2:
        raise ValueError(f"Y must be 2-D of shape (T, n); got shape {Y_arr.shape}")
    T, n = Y_arr.shape
    if n < 1:
        raise ValueError(f"Y must have at least 1 variable; got n={n}")
    if not np.isfinite(Y_arr).all():
        raise ValueError("Y contains non-finite (NaN or +/-inf) values.")

    target_int = _check_int(target_var, "target_var", minimum=0)
    norm_int = _check_int(normalize_var, "normalize_var", minimum=0)
    if target_int >= n:
        raise ValueError(f"target_var={target_int} out of bounds for n={n} variables.")
    if norm_int >= n:
        raise ValueError(f"normalize_var={norm_int} out of bounds for n={n} variables.")

    T_eff = T - p_int
    if T_eff <= 1 + n * p_int:
        raise ValueError(
            f"Effective VAR sample T - p = {T_eff} is too short for p={p_int}, n={n} "
            f"(require T - p > 1 + n*p = {1 + n * p_int})."
        )

    z_arr = z.to_numpy(dtype=float) if isinstance(z, pd.DataFrame) else np.asarray(z, dtype=float)
    if z_arr.ndim == 1:
        Z_raw = z_arr[:, None]
    elif z_arr.ndim == 2 and z_arr.shape[1] >= 1:
        Z_raw = z_arr
    else:
        raise ValueError(f"z must be 1-D or 2-D (L, k_z) with k_z >= 1; got shape {z_arr.shape}")
    k_z = int(Z_raw.shape[1])

    if Z_raw.shape[0] == T:
        Z_eff = Z_raw[p_int:]
    elif Z_raw.shape[0] == T_eff:
        Z_eff = Z_raw
    else:
        raise ValueError(
            f"z length ({Z_raw.shape[0]}) must equal T ({T}) or T - p ({T_eff})."
        )
    if np.isinf(Z_eff).any():
        raise ValueError("z contains +/-inf values.")
    valid_z = np.all(np.isfinite(Z_eff), axis=1)
    T_z = int(valid_z.sum())
    if T_z < max(3, k_z + 2):
        raise ValueError(
            f"z must have at least {max(3, k_z + 2)} finite observations in the effective sample; got {T_z}."
        )

    if bandwidth is None:
        if hac_canon == "ehw":
            bw = 0
        else:
            bw = max(0, min(T_z - 1, _default_maxlags(T_eff)))
    else:
        bw = _check_int(bandwidth, "bandwidth", minimum=0)
        if hac_canon == "ehw" and bw != 0:
            raise ValueError(
                f"bandwidth must be None or 0 when hac='ehw'; got bandwidth={bw}."
            )
        if bw >= T_z:
            raise ValueError(
                f"bandwidth ({bw}) must be strictly less than the valid proxy sample size T_z ({T_z})."
            )

    # 1. Reduced-form VAR(p) with intercept
    A_list, _, _, resid, X = estimate_var(Y_arr, p_int)
    X_lag = X[:, 1:]
    X_c = X_lag - X_lag.mean(axis=0, keepdims=True)
    try:
        XtX_inv = inv_xtx(X_c, name="proxy_svar_ar_set (VAR lags)")
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"VAR lag design matrix is singular: {exc}") from exc

    X_proj = X_c @ XtX_inv
    psi_A = np.einsum("ti,tj->tij", X_proj, resid).reshape(T_eff, n * n * p_int)

    Z_sub = Z_eff[valid_z]
    u_sub = resid[valid_z]
    Zc = Z_sub - Z_sub.mean(axis=0, keepdims=True)
    uc = u_sub - u_sub.mean(axis=0, keepdims=True)

    col_vars = np.sum(Zc * Zc, axis=0)
    if not np.all(np.isfinite(col_vars)) or np.any(col_vars <= 1e-24):
        raise ValueError("Instrument z has zero variance on valid observations.")
    W_fs = np.column_stack([np.ones(T_z, dtype=float), Zc])
    try:
        inv_xtx(W_fs, name="proxy_svar_ar_set (instrument)")
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Instrument matrix [1, z] is singular: {exc}") from exc

    Sigma_zz = (Zc.T @ Zc) / T_z  # (k_z, k_z)
    Sigma_zz_inv = inv_xtx(Zc, name="proxy_svar_ar_set (Zc)") * T_z
    Gamma_mat = (uc.T @ Zc) / T_z  # (n, k_z)
    Pi_hat = Sigma_zz_inv @ Gamma_mat.T  # (k_z, n)
    v_sub = uc - Zc @ Pi_hat             # (T_z, n)

    # Stack vec(Gamma_mat) in column-major order (k_z blocks of length n):
    # Gamma_mat[:, l] = E_T[u_t z_{t,l}]
    psi_G_cols: list[np.ndarray] = []
    for l_idx in range(k_z):
        psi_l = np.zeros((T_eff, n), dtype=float)
        psi_l[valid_z] = (Zc[:, l_idx : l_idx + 1] * v_sub) / T_z
        psi_G_cols.append(psi_l)
    psi_G = np.hstack(psi_G_cols)  # (T_eff, n * k_z)

    psi_joint = np.hstack([psi_A, psi_G])
    V_theta = _bartlett_lrv(psi_joint, bw)
    V_theta = 0.5 * (V_theta + V_theta.T)

    # First-stage Olea-Pflueger HAC effective F & Patnaik K_eff on normalize_var
    if k_z == 1:
        se_fs = newey_west_se(W_fs, v_sub[:, norm_int], bw)
        se_pi_norm = float(se_fs[1])
        pi0 = float(Pi_hat[0, norm_int])
        if se_pi_norm > 0.0 and math.isfinite(se_pi_norm):
            first_stage_F = float((pi0 / se_pi_norm) ** 2)
        elif pi0 != 0.0:
            first_stage_F = float("inf")
        else:
            first_stage_F = 0.0
        k_eff_val = 1.0
        cv_10, cv_20 = mop_critical_values(1)
    else:
        scores_fs = Zc * v_sub[:, norm_int : norm_int + 1]
        Omega_fs = _bartlett_lrv(scores_fs, bw)
        ZtZ = Zc.T @ Zc
        ZtZ_inv = Sigma_zz_inv / T_z
        pi_norm_vec = Pi_hat[:, norm_int]
        num_f = float(pi_norm_vec @ ZtZ @ pi_norm_vec)
        ew_z, ev_z = np.linalg.eigh(ZtZ)
        ZtZ_inv_sqrt = (ev_z * (1.0 / np.sqrt(np.maximum(ew_z, 1e-30)))) @ ev_z.T
        W_1 = 0.5 * (ZtZ_inv_sqrt @ Omega_fs @ ZtZ_inv_sqrt + (ZtZ_inv_sqrt @ Omega_fs @ ZtZ_inv_sqrt).T)
        denom_f = float(np.trace(W_1))
        first_stage_F = float(num_f / denom_f) if denom_f > 0.0 else float("inf")
        k_eff_val = patnaik_effective_df(W_1, tau=0.10)
        cv_10, cv_20 = mop_critical_values(k_z, W=W_1, tau=(0.10, 0.20))

    # 3. Precompute MA matrices C_0..C_H and companion vectors per instrument column
    C_list = _compute_ma_matrices(A_list, horizon_int)
    n_A = n * n * p_int
    dim_theta = n_A + n * k_z

    if horizon_int > 0:
        comp = np.zeros((n * p_int, n * p_int), dtype=float)
        comp[:n, :] = np.hstack(A_list)
        if p_int > 1:
            comp[n:, :-n] = np.eye(n * (p_int - 1), dtype=float)
        f_gamma_by_l: list[list[np.ndarray]] = []
        for l_idx in range(k_z):
            fg_l = [np.zeros(n * p_int, dtype=float)]
            fg_l[0][:n] = Gamma_mat[:, l_idx]
            for _ in range(1, horizon_int):
                fg_l.append(comp @ fg_l[-1])
            f_gamma_by_l.append(fg_l)
    else:
        f_gamma_by_l = [[] for _ in range(k_z)]

    Q0 = np.zeros((k_z, dim_theta), dtype=float)
    for l_idx in range(k_z):
        Q0[l_idx, n_A + l_idx * n + norm_int] = 1.0
    S00 = 0.5 * (Q0 @ V_theta @ Q0.T + (Q0 @ V_theta @ Q0.T).T)
    d0_vec = Gamma_mat[norm_int, :].copy()  # (k_z,)

    crit_ar = float(chi2.ppf(level_val, df=k_z))
    crit_klm = float(chi2.ppf(level_val, df=1))
    z_crit = float(norm.ppf(0.5 + 0.5 * level_val))
    do_klm = bool(kleibergen_lm)

    H_plus = horizon_int + 1
    point = np.empty(H_plus, dtype=float)
    se = np.empty(H_plus, dtype=float)
    dm_lower = np.empty(H_plus, dtype=float)
    dm_upper = np.empty(H_plus, dtype=float)
    ar_lower = np.empty(H_plus, dtype=float)
    ar_upper = np.empty(H_plus, dtype=float)
    endpoints = np.empty((H_plus, 2), dtype=float)
    a_arr = np.full(H_plus, np.nan, dtype=float)
    b_arr = np.full(H_plus, np.nan, dtype=float)
    c_arr = np.full(H_plus, np.nan, dtype=float)
    set_types: list[str] = []
    intervals_list: list[tuple[tuple[float, float], ...]] = []

    klm_lo_arr = np.empty(H_plus, dtype=float) if do_klm else None
    klm_hi_arr = np.empty(H_plus, dtype=float) if do_klm else None
    klm_types: list[str] = []
    klm_ivs_list: list[tuple[tuple[float, float], ...]] = []

    moment_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    dm_grads: list[np.ndarray] = []
    Q1_list: list[np.ndarray] = []

    # First-stage projection weights w_z = Sigma_zz^{-1} d0_vec (exact 2SLS linear combination)
    w_z = Sigma_zz_inv @ d0_vec
    denom_2sls = float(w_z @ d0_vec)

    for h in range(H_plus):
        ckh = C_list[h][target_int, :]
        Q1 = np.zeros((k_z, dim_theta), dtype=float)
        for l_idx in range(k_z):
            gkh_l = np.zeros(n_A, dtype=float)
            for m in range(h):
                gkh_l += np.outer(f_gamma_by_l[l_idx][h - 1 - m], C_list[m][target_int, :]).ravel()
            Q1[l_idx, :n_A] = gkh_l
            Q1[l_idx, n_A + l_idx * n : n_A + (l_idx + 1) * n] = ckh

        Q1_list.append(Q1)
        d1_vec = (ckh @ Gamma_mat).ravel()  # (k_z,)
        S11 = 0.5 * (Q1 @ V_theta @ Q1.T + (Q1 @ V_theta @ Q1.T).T)
        S10 = Q1 @ V_theta @ Q0.T
        moment_blocks.append((d1_vec, d0_vec, S11, S10, S00))

        # Plug-in point estimate & delta-method standard error
        if denom_2sls > 1e-30:
            if h == 0 and target_int == norm_int:
                lam_hat = 1.0
                se_h = 0.0
                grad = np.zeros(dim_theta, dtype=float)
            else:
                num_2sls = float(w_z @ d1_vec)
                lam_hat = float(num_2sls / denom_2sls)
                # Total derivative wrt theta (holding weighting matrix Sigma_zz fixed at sample):
                # f = (d0' S_zz^{-1} d1) / (d0' S_zz^{-1} d0)
                # df = [w_z' Q1 + (S_zz^{-1} d1 - 2 lam_hat w_z)' Q0] / denom_2sls
                d_num_d0 = Sigma_zz_inv @ d1_vec
                grad = (w_z @ Q1 + (d_num_d0 - 2.0 * lam_hat * w_z) @ Q0) / denom_2sls
                var_dm = max(0.0, float(grad @ V_theta @ grad))
                se_h = math.sqrt(var_dm)
            point[h] = lam_hat
            se[h] = se_h
            dm_lower[h] = lam_hat - z_crit * se_h
            dm_upper[h] = lam_hat + z_crit * se_h
        else:
            point[h] = np.nan
            se[h] = np.nan
            dm_lower[h] = np.nan
            dm_upper[h] = np.nan
            grad = np.zeros(dim_theta, dtype=float)
        dm_grads.append(grad)

        if k_z == 1:
            d0_s = float(d0_vec[0])
            d1_s = float(d1_vec[0])
            v00 = max(0.0, float(S00[0, 0]))
            v11 = max(0.0, float(S11[0, 0]))
            v10 = float(S10[0, 0])
            ivs: tuple[tuple[float, float], ...]
            if h == 0 and target_int == norm_int:
                a_h = float(d0_s * d0_s - crit_ar * v00)
                b_h = float(-2.0 * a_h)
                c_h = a_h
                if a_h > 0.0:
                    st, ar_lo, ar_hi = "bounded", 1.0, 1.0
                    ep, ivs = (1.0, 1.0), ((1.0, 1.0),)
                else:
                    st, ar_lo, ar_hi = "real_line", -np.inf, np.inf
                    ep, ivs = (-np.inf, np.inf), ((-np.inf, np.inf),)
            else:
                a_h = float(d0_s * d0_s - crit_ar * v00)
                b_h = float(-2.0 * (d1_s * d0_s - crit_ar * v10))
                c_h = float(d1_s * d1_s - crit_ar * v11)
                st, ar_lo, ar_hi, ep, ivs = _solve_ar_quadratic(a_h, b_h, c_h)
            a_arr[h] = a_h
            b_arr[h] = b_h
            c_arr[h] = c_h
            ar_lower[h] = ar_lo
            ar_upper[h] = ar_hi
            endpoints[h, 0] = ep[0]
            endpoints[h, 1] = ep[1]
            set_types.append(st)
            intervals_list.append(ivs)
            if do_klm and klm_lo_arr is not None and klm_hi_arr is not None:
                klm_lo_arr[h] = ar_lo
                klm_hi_arr[h] = ar_hi
                klm_types.append(st)
                klm_ivs_list.append(ivs)
        else:
            try:
                stat_inf_ar = float(d0_vec @ np.linalg.solve(S00, d0_vec))
            except np.linalg.LinAlgError:
                stat_inf_ar = float(d0_vec @ np.linalg.pinv(S00) @ d0_vec)

            ivs = ()
            if h == 0 and target_int == norm_int:
                if stat_inf_ar > crit_ar:
                    st, ar_lo, ar_hi = "bounded", 1.0, 1.0
                    ep, ivs = (1.0, 1.0), ((1.0, 1.0),)
                else:
                    st, ar_lo, ar_hi = "real_line", -np.inf, np.inf
                    ep, ivs = (-np.inf, np.inf), ((-np.inf, np.inf),)
            else:
                Scross = S10 + S10.T

                def _ar_fn(
                    b_cand: np.ndarray,
                    _d1: np.ndarray = d1_vec,
                    _d0: np.ndarray = d0_vec,
                    _S11: np.ndarray = S11,
                    _Sc: np.ndarray = Scross,
                    _S00: np.ndarray = S00,
                ) -> np.ndarray:
                    b_c = np.asarray(b_cand, dtype=float)
                    scale = np.hypot(1.0, b_c)
                    u = 1.0 / scale
                    v = np.where(np.isinf(b_c), np.sign(b_c), b_c / scale)
                    diff = u[:, None] * _d1[None, :] - v[:, None] * _d0[None, :]
                    Vm = (
                        (u * u)[:, None, None] * _S11[None, :, :]
                        - (u * v)[:, None, None] * _Sc[None, :, :]
                        + (v * v)[:, None, None] * _S00[None, :, :]
                    )
                    try:
                        sol = np.linalg.solve(Vm, diff[:, :, None])[:, :, 0]
                    except np.linalg.LinAlgError:
                        sol = np.stack([np.linalg.pinv(Vi) @ di for Vi, di in zip(Vm, diff)])
                    return np.maximum(0.0, np.einsum("ij,ij->i", diff, sol))

                with np.errstate(divide="ignore", invalid="ignore"):
                    iv_ratios = d1_vec / d0_vec
                lo_i, hi_i, kind_i, ivs = _invert_ar_statistic_with_intervals(
                    _ar_fn,
                    crit_ar,
                    stat_inf_ar,
                    float(point[h]) if np.isfinite(point[h]) else 0.0,
                    float(se[h]) if (np.isfinite(se[h]) and se[h] > 0) else 1.0,
                    extra_seeds=iv_ratios,
                    max_roots=2 * k_z,
                )
                st = _map_lp_kind_to_proxy_type(kind_i)
                if st == "bounded":
                    ar_lo, ar_hi = lo_i, hi_i
                    ep = (lo_i, hi_i)
                elif st == "union_of_rays":
                    ar_lo, ar_hi = -np.inf, np.inf
                    ep = (hi_i, lo_i)
                elif st == "real_line":
                    ar_lo, ar_hi = -np.inf, np.inf
                    ep = (-np.inf, np.inf)
                else:
                    ar_lo, ar_hi = np.nan, np.nan
                    ep = (np.nan, np.nan)

            ar_lower[h] = ar_lo
            ar_upper[h] = ar_hi
            endpoints[h, 0] = ep[0]
            endpoints[h, 1] = ep[1]
            set_types.append(st)
            intervals_list.append(ivs)

            if do_klm and klm_lo_arr is not None and klm_hi_arr is not None:
                if h == 0 and target_int == norm_int:
                    klm_lo_arr[h] = 1.0 if stat_inf_ar > crit_klm else -np.inf
                    klm_hi_arr[h] = 1.0 if stat_inf_ar > crit_klm else np.inf
                    kst = "bounded" if stat_inf_ar > crit_klm else "real_line"
                    klm_types.append(kst)
                    klm_ivs_list.append(((1.0, 1.0),) if kst == "bounded" else ((-np.inf, np.inf),))
                else:
                    # Projective exact limit KLM(+/-inf)
                    try:
                        s00_inv_d0 = np.linalg.solve(S00, d0_vec)
                    except np.linalg.LinAlgError:
                        s00_inv_d0 = np.linalg.pinv(S00) @ d0_vec
                    d1_orth = d1_vec - S10 @ s00_inv_d0
                    try:
                        s00_inv_d1o = np.linalg.solve(S00, d1_orth)
                    except np.linalg.LinAlgError:
                        s00_inv_d1o = np.linalg.pinv(S00) @ d1_orth
                    denom_inf = float(d1_orth @ s00_inv_d1o)
                    if denom_inf > 1e-28:
                        stat_inf_klm = float(((d1_orth @ s00_inv_d0) ** 2) / denom_inf)
                    else:
                        stat_inf_klm = stat_inf_ar

                    def _klm_fn(
                        b_cand: np.ndarray,
                        _d1: np.ndarray = d1_vec,
                        _d0: np.ndarray = d0_vec,
                        _S11: np.ndarray = S11,
                        _S10: np.ndarray = S10,
                        _S00: np.ndarray = S00,
                    ) -> np.ndarray:
                        return _eval_klm_statistic(b_cand, _d1, _d0, _S11, _S10, _S00)

                    with np.errstate(divide="ignore", invalid="ignore"):
                        iv_ratios = d1_vec / d0_vec
                    k_lo, k_hi, k_kind, k_ivs = _invert_ar_statistic_with_intervals(
                        _klm_fn,
                        crit_klm,
                        stat_inf_klm,
                        float(point[h]) if np.isfinite(point[h]) else 0.0,
                        float(se[h]) if (np.isfinite(se[h]) and se[h] > 0) else 1.0,
                        extra_seeds=iv_ratios,
                        max_roots=4 * k_z,
                    )
                    kst = _map_lp_kind_to_proxy_type(k_kind)
                    if kst == "bounded":
                        klm_lo_arr[h], klm_hi_arr[h] = k_lo, k_hi
                    elif kst in ("union_of_rays", "real_line"):
                        klm_lo_arr[h], klm_hi_arr[h] = -np.inf, np.inf
                    else:
                        klm_lo_arr[h], klm_hi_arr[h] = np.nan, np.nan
                    klm_types.append(kst)
                    klm_ivs_list.append(k_ivs)

    # 4. Optional simultaneous supt horizon projection
    supt_c: float | None = None
    ar_supt_c: float | None = None
    dm_supt_lo: np.ndarray | None = None
    dm_supt_hi: np.ndarray | None = None
    ar_supt_lo: np.ndarray | None = None
    ar_supt_hi: np.ndarray | None = None
    ar_supt_types: list[str] = []

    if simultaneous:
        G_mat = np.vstack(dm_grads)  # (H+1, dim_theta)
        Sigma_lam = 0.5 * (G_mat @ V_theta @ G_mat.T + (G_mat @ V_theta @ G_mat.T).T)
        active_dm = np.flatnonzero((np.diag(Sigma_lam) > 1e-24) & np.isfinite(point))
        dm_supt_lo = point.copy()
        dm_supt_hi = point.copy()
        if active_dm.size >= 1:
            sb = supt_band(
                point[active_dm],
                Sigma_lam[np.ix_(active_dm, active_dm)],
                method="plugin",
                alpha=1.0 - level_val,
                n_mc=n_mc_int,
                rng=seed,
            )
            supt_c = float(sb.crit_value)
            dm_supt_lo[active_dm] = sb.lower
            dm_supt_hi[active_dm] = sb.upper
        else:
            supt_c = z_crit

        # Simultaneous weak-IV-robust AR sup-chi2 critical value across active horizons
        Q_active: list[np.ndarray] = []
        for h in range(H_plus):
            if h == 0 and target_int == norm_int:
                continue
            lam_ref = float(point[h]) if np.isfinite(point[h]) else 0.0
            Q_active.append(Q1_list[h] - lam_ref * Q0)
        ar_supt_c = _sim_sup_chi2_quantile(Q_active, V_theta, level_val, n_mc_int, seed + 1)

        ar_supt_lo = np.empty(H_plus, dtype=float)
        ar_supt_hi = np.empty(H_plus, dtype=float)
        for h in range(H_plus):
            d1_v, d0_v, S11, S10, S00 = moment_blocks[h]
            if k_z == 1:
                d0_s, d1_s = float(d0_v[0]), float(d1_v[0])
                v00, v11, v10 = max(0.0, float(S00[0, 0])), max(0.0, float(S11[0, 0])), float(S10[0, 0])
                if h == 0 and target_int == norm_int:
                    a_s = float(d0_s * d0_s - ar_supt_c * v00)
                    st_s = "bounded" if a_s > 0.0 else "real_line"
                    ar_supt_lo[h] = 1.0 if a_s > 0.0 else -np.inf
                    ar_supt_hi[h] = 1.0 if a_s > 0.0 else np.inf
                else:
                    a_s = float(d0_s * d0_s - ar_supt_c * v00)
                    b_s = float(-2.0 * (d1_s * d0_s - ar_supt_c * v10))
                    c_s = float(d1_s * d1_s - ar_supt_c * v11)
                    st_s, ar_supt_lo[h], ar_supt_hi[h], _, _ = _solve_ar_quadratic(a_s, b_s, c_s)
                ar_supt_types.append(st_s)
            else:
                try:
                    stat_inf_s = float(d0_v @ np.linalg.solve(S00, d0_v))
                except np.linalg.LinAlgError:
                    stat_inf_s = float(d0_v @ np.linalg.pinv(S00) @ d0_v)
                if h == 0 and target_int == norm_int:
                    st_s = "bounded" if stat_inf_s > ar_supt_c else "real_line"
                    ar_supt_lo[h] = 1.0 if stat_inf_s > ar_supt_c else -np.inf
                    ar_supt_hi[h] = 1.0 if stat_inf_s > ar_supt_c else np.inf
                else:
                    Scross = S10 + S10.T

                    def _ar_s_fn(
                        b_cand: np.ndarray,
                        _d1: np.ndarray = d1_v,
                        _d0: np.ndarray = d0_v,
                        _S11: np.ndarray = S11,
                        _Sc: np.ndarray = Scross,
                        _S00: np.ndarray = S00,
                    ) -> np.ndarray:
                        b_c = np.asarray(b_cand, dtype=float)
                        diff = _d1[None, :] - b_c[:, None] * _d0[None, :]
                        Vm = (
                            _S11[None, :, :]
                            - b_c[:, None, None] * _Sc[None, :, :]
                            + (b_c * b_c)[:, None, None] * _S00[None, :, :]
                        )
                        try:
                            sol = np.linalg.solve(Vm, diff[:, :, None])[:, :, 0]
                        except np.linalg.LinAlgError:
                            sol = np.stack([np.linalg.pinv(Vi) @ di for Vi, di in zip(Vm, diff)])
                        return np.maximum(0.0, np.einsum("ij,ij->i", diff, sol))

                    with np.errstate(divide="ignore", invalid="ignore"):
                        iv_ratios = d1_v / d0_v
                    lo_s, hi_s, kind_s, _ = _invert_ar_statistic_with_intervals(
                        _ar_s_fn,
                        ar_supt_c,
                        stat_inf_s,
                        float(point[h]) if np.isfinite(point[h]) else 0.0,
                        float(se[h]) if (np.isfinite(se[h]) and se[h] > 0) else 1.0,
                        extra_seeds=iv_ratios,
                        max_roots=2 * k_z,
                    )
                    st_s = _map_lp_kind_to_proxy_type(kind_s)
                    if st_s == "bounded":
                        ar_supt_lo[h], ar_supt_hi[h] = lo_s, hi_s
                    elif st_s in ("union_of_rays", "real_line"):
                        ar_supt_lo[h], ar_supt_hi[h] = -np.inf, np.inf
                    else:
                        ar_supt_lo[h], ar_supt_hi[h] = np.nan, np.nan
                ar_supt_types.append(st_s)

    unique_types = set(set_types)
    if unique_types == {"bounded"}:
        status = "bounded"
    elif unique_types == {"empty"}:
        status = "empty"
    elif "empty" in unique_types:
        status = "contains_empty"
    elif unique_types <= {"union_of_rays", "real_line"}:
        status = "unbounded"
    else:
        status = "partially_unbounded"

    gamma_out = Gamma_mat[:, 0] if k_z == 1 else Gamma_mat

    return ProxyARSetResult(
        point=point,
        se=se,
        dm_lower=dm_lower,
        dm_upper=dm_upper,
        ar_lower=ar_lower,
        ar_upper=ar_upper,
        endpoints=endpoints,
        intervals=tuple(intervals_list),
        set_type=tuple(set_types),
        a=a_arr,
        b=b_arr,
        c=c_arr,
        first_stage_F=first_stage_F,
        Gamma=gamma_out,
        A_list=tuple(A_list),
        vcov=V_theta,
        horizon=horizon_int,
        p=p_int,
        target_var=target_int,
        normalize_var=norm_int,
        level=level_val,
        hac=hac_canon,
        bandwidth=bw,
        n_obs=T_eff,
        n_proxy_obs=T_z,
        var_names=var_names,
        status=status,
        k_z=k_z,
        k_eff=float(k_eff_val),
        mop_cv_10=float(cv_10),
        mop_cv_20=float(cv_20),
        klm_lower=klm_lo_arr,
        klm_upper=klm_hi_arr,
        klm_set_type=tuple(klm_types),
        klm_intervals=tuple(klm_ivs_list),
        supt_crit=supt_c,
        ar_supt_crit=ar_supt_c,
        dm_supt_lower=dm_supt_lo,
        dm_supt_upper=dm_supt_hi,
        ar_supt_lower=ar_supt_lo,
        ar_supt_upper=ar_supt_hi,
        ar_supt_set_type=tuple(ar_supt_types),
        _moment_blocks=tuple(moment_blocks),
    )
