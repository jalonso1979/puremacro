"""Weak-IV-robust Anderson-Rubin confidence sets for Proxy-SVARs.

Implements the delta-method and Anderson-Rubin (AR) quadratic-inequality
confidence sets of Montiel Olea, Stock & Watson (2021) for impulse responses
of a Structural Vector Autoregression identified with an external instrument.

For a target variable ``k = target_var``, normalization variable
``i0 = normalize_var``, and horizon ``h``, the unit-effect impulse response is

    lambda_{k, h} = (e_k' C_h(A) Gamma) / (e_{i0}' Gamma),

where ``C_h(A)`` are the reduced-form Wold moving-average matrices of the
``VAR(p)`` and ``Gamma = E[u_t z_t]`` is the covariance of the reduced-form
innovations ``u_t`` with the external instrument ``z_t``. Inverting the
joint HAC Anderson-Rubin Wald test for ``H_0: lambda_{k,h} = lambda`` reduces
to solving a scalar quadratic inequality

    a_h * lambda^2 + b_h * lambda + c_h <= 0,

yielding an exact weak-instrument-robust confidence set classified per horizon
as ``"bounded"``, ``"union_of_rays"``, ``"real_line"``, or ``"empty"``.

References
----------
Montiel Olea, J.L., Stock, J.H. and Watson, M.W. (2021). Inference in
    structural vector autoregressions identified with an external instrument.
    Journal of Econometrics 225(1), 74-97.
Anderson, T.W. and Rubin, H. (1949). Estimation of the parameters of a single
    equation in a complete system of stochastic equations. Annals of
    Mathematical Statistics 20(1), 46-63.
Olea, J.L.M. and Pflueger, C. (2013). A robust test for weak instruments.
    Journal of Business & Economic Statistics 31(3), 358-369.
Newey, W.K. and West, K.D. (1987). A simple, positive semi-definite,
    heteroskedasticity and autocorrelation consistent covariance matrix.
    Econometrica 55(3), 703-708.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from ..._linalg import inv_xtx
from ...inference.hac import newey_west_se
from ...inference.weak_iv import _bartlett_lrv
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

# Olea-Pflueger (2013) 5% critical value for 10% worst-case bias with 1 instrument.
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
    """Solve ``a * lambda^2 + b * lambda + c <= 0`` exactly.

    Returns ``(set_type, ar_lower, ar_upper, endpoints, intervals)``.
    For ``"union_of_rays"``, ``ar_lower == -inf`` and ``ar_upper == +inf``,
    while ``endpoints == (r_left, r_right)`` records the finite boundary roots
    of ``(-inf, r_left] U [r_right, +inf)`` and ``intervals`` holds the exact
    disjoint closed intervals.
    """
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
        # Extreme near-zero positive leading term that overflowed q / a.
        return _solve_ar_quadratic(0.0, b, c)

    # a < 0.0: downward-opening parabola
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


@dataclass(frozen=True)
class ProxyARSetResult:
    """Weak-IV-robust Anderson-Rubin confidence set result for Proxy-SVAR.

    Implements Montiel Olea, Stock & Watson (2021) confidence sets for unit-effect
    structural impulse responses ``lambda_{k,h} = e_k' C_h(A) Gamma / e_{i0}' Gamma``
    alongside plug-in delta-method standard errors and confidence intervals.

    Attributes
    ----------
    point : ndarray, shape (horizon + 1,)
        Plug-in unit-effect impulse response estimates ``lambda_hat_{k,h}``.
    se : ndarray, shape (horizon + 1,)
        Delta-method HAC standard errors of ``lambda_hat_{k,h}``.
    dm_lower : ndarray, shape (horizon + 1,)
        Lower delta-method normal confidence bound.
    dm_upper : ndarray, shape (horizon + 1,)
        Upper delta-method normal confidence bound.
    ar_lower : ndarray, shape (horizon + 1,)
        Outer lower bound of the Anderson-Rubin confidence set (finite for
        ``"bounded"``, ``-inf`` for ``"union_of_rays"`` and ``"real_line"``,
        ``nan`` for ``"empty"``).
    ar_upper : ndarray, shape (horizon + 1,)
        Outer upper bound of the Anderson-Rubin confidence set (finite for
        ``"bounded"``, ``+inf`` for ``"union_of_rays"`` and ``"real_line"``,
        ``nan`` for ``"empty"``).
    endpoints : ndarray, shape (horizon + 1, 2)
        Ordered quadratic boundary roots ``(r_left, r_right)``. For ``"bounded"``,
        the set is ``[r_left, r_right]``; for ``"union_of_rays"``, the set is
        ``(-inf, r_left] U [r_right, +inf)`` (or a single half-line if one
        endpoint is infinite); for ``"real_line"``, ``(-inf, +inf)``; for
        ``"empty"``, ``(nan, nan)``.
    intervals : tuple of tuple of tuple of float
        Per-horizon exact representation as a tuple of disjoint closed
        ``(lo, hi)`` intervals.
    set_type : tuple of str
        Per-horizon classification, each in
        ``{"bounded", "union_of_rays", "real_line", "empty"}``.
    a : ndarray, shape (horizon + 1,)
        Quadratic coefficient ``a_h`` in ``a_h * lambda^2 + b_h * lambda + c_h <= 0``.
    b : ndarray, shape (horizon + 1,)
        Linear coefficient ``b_h`` in ``a_h * lambda^2 + b_h * lambda + c_h <= 0``.
    c : ndarray, shape (horizon + 1,)
        Constant coefficient ``c_h`` in ``a_h * lambda^2 + b_h * lambda + c_h <= 0``.
    first_stage_F : float
        Olea-Pflueger (2013) HAC effective F-statistic on the ``normalize_var``
        first-stage residual regression.
    Gamma : ndarray, shape (n,)
        Estimated covariance ``E_T[u_t z_t]`` between reduced-form VAR residuals
        and the demeaned external instrument.
    A_list : tuple of ndarray
        Estimated VAR coefficient matrices ``(A_1, ..., A_p)``.
    vcov : ndarray, shape (n^2 * p + n, n^2 * p + n)
        Joint HAC covariance matrix of ``(vec(A_hat), Gamma_hat)``.
    horizon : int
        Maximum IRF horizon ``H``.
    p : int
        VAR lag order.
    target_var : int
        Response variable index ``k``.
    normalize_var : int
        Normalization variable index ``i0`` in the denominator ``e_{i0}' Gamma``.
    level : float
        Confidence level in ``(0, 1)``.
    hac : str
        Canonical HAC covariance option (``"newey_west"`` or ``"ehw"``).
    bandwidth : int
        Bartlett kernel lag truncation bandwidth used (``0`` for EHW).
    n_obs : int
        Effective VAR sample size ``T - p``.
    n_proxy_obs : int
        Number of finite instrument observations in the effective sample.
    var_names : tuple of str
        Names of the ``n`` VAR variables.
    status : str
        Overall set geometry status across horizons: ``"bounded"``,
        ``"partially_unbounded"``, ``"unbounded"``, ``"empty"``, or
        ``"contains_empty"``.
    """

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
        object.__setattr__(
            self,
            "A_list",
            tuple(_freeze_array(mat) for mat in self.A_list),
        )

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
        crit = float(chi2.ppf(self.level, df=1))
        a_h = float(self.a[h_int])
        b_h = float(self.b[h_int])
        c_h = float(self.c[h_int])
        # Recover numerator m(lam)^2 and denominator var(m(lam)) directly from
        # quadratic coefficients and point components:
        #   a = d0^2 - crit*v00, b = -2*(d1*d0 - crit*v10), c = d1^2 - crit*v11.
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

    def to_frame(self, digits: int | None = None) -> pd.DataFrame:
        """Return a tidy DataFrame of point estimates, delta-method CIs, and AR sets."""
        df = pd.DataFrame(
            {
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
        )
        if digits is not None:
            num_cols = [c for c in df.columns if c not in ("h", "set_type")]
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
        """Return a human-readable summary of the proxy-SVAR AR confidence set."""
        t_name = self.var_names[self.target_var]
        n_name = self.var_names[self.normalize_var]
        f_flag = (
            "STRONG"
            if self.first_stage_F >= _OP_CUTOFF_10PCT
            else "WEAK (delta-method CIs unreliable; use AR sets)"
        )
        counts = {
            st: sum(1 for x in self.set_type if x == st)
            for st in ("bounded", "union_of_rays", "real_line", "empty")
        }
        lines = [
            "Proxy-SVAR Anderson-Rubin Confidence Set (Montiel Olea, Stock & Watson 2021)",
            f"  target response   : {t_name} (idx={self.target_var})",
            f"  normalized shock  : unit impact on {n_name} (idx={self.normalize_var})",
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
        """Plot point estimates, delta-method CIs, and Anderson-Rubin sets.

        Lazily imports ``matplotlib`` so the module stays lightweight and
        Pyodide-safe when plotting is unused. Bounded AR horizons are drawn as
        shaded bands; ``"union_of_rays"`` and ``"real_line"`` horizons are
        indicated explicitly along the upper/lower axes rather than truncated.
        """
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
            # Shade contiguous bounded spans without bridging across unbounded gaps.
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

        # Establish y-limits from finite plotted quantities before drawing rays.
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
    z: Sequence[float] | np.ndarray | pd.Series,
    p: int,
    *,
    horizon: int = 20,
    target_var: int = 0,
    normalize_var: int = 0,
    level: float = 0.95,
    hac: str = "newey_west",
    bandwidth: int | None = None,
) -> ProxyARSetResult:
    """Weak-IV-robust Anderson-Rubin confidence sets for Proxy-SVAR IRFs.

    Implements Montiel Olea, Stock & Watson (2021) inference for the unit-effect
    impulse response ``lambda_{k,h} = e_k' C_h(A) Gamma / e_{i0}' Gamma`` of
    variable ``k = target_var`` at horizons ``h = 0, ..., horizon`` with respect
    to a structural shock normalized to move ``i0 = normalize_var`` by one unit
    on impact.

    Parameters
    ----------
    Y : array-like or pd.DataFrame, shape (T, n)
        Endogenous VAR time series (must be finite and 2-D).
    z : array-like or pd.Series, shape (T,) or (T - p,)
        External instrument / proxy series. May contain ``NaN`` outside the
        proxy availability window, but must not contain ``+/-inf`` and must have
        at least 3 finite observations with positive variance in the effective
        sample.
    p : int
        VAR lag order (``>= 1``).
    horizon : int, default 20
        Maximum IRF horizon (evaluates ``h = 0, ..., horizon``).
    target_var : int, default 0
        Index ``k`` of the target response variable in ``0..n-1``.
    normalize_var : int, default 0
        Index ``i0`` of the denominator normalization variable in ``0..n-1``.
    level : float, default 0.95
        Nominal confidence level strictly in ``(0, 1)``.
    hac : {"newey_west", "ehw"}, default "newey_west"
        HAC covariance estimator for ``(vec A, Gamma)``. ``"newey_west"`` uses
        Bartlett-kernel Newey-West (accepts aliases ``"nw"``, ``"bartlett"``);
        ``"ehw"`` uses lag-0 Eicker-Huber-White (aliases ``"white"``, ``"hc0"``).
    bandwidth : int, optional
        Bartlett lag truncation bandwidth ``L >= 0``. When ``None``, defaults to
        ``0`` for ``hac="ehw"`` and ``min(T_z - 1, floor(4 * (T_eff / 100)^(2/9)))``
        for ``hac="newey_west"``.

    Returns
    -------
    ProxyARSetResult
        Frozen dataclass containing point estimates, delta-method CIs, exact
        quadratic Anderson-Rubin confidence sets, quadratic coefficients, and
        first-stage effective F diagnostics.

    Raises
    ------
    ValueError
        If inputs have invalid dimensions, out-of-range indices, invalid
        ``level`` / ``hac`` / ``bandwidth``, non-finite ``Y``, or degenerate
        instruments.
    """
    p_int = _check_int(p, "p", minimum=1)
    horizon_int = _check_int(horizon, "horizon", minimum=0)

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

    z_arr = np.asarray(z, dtype=float)
    if z_arr.ndim == 2 and z_arr.shape[1] == 1:
        z_arr = z_arr[:, 0]
    elif z_arr.ndim != 1:
        raise ValueError(f"z must be 1-D (or (L, 1)); got shape {z_arr.shape}")

    if z_arr.shape[0] == T:
        z_eff = z_arr[p_int:]
    elif z_arr.shape[0] == T_eff:
        z_eff = z_arr
    else:
        raise ValueError(
            f"z length ({z_arr.shape[0]}) must equal T ({T}) or T - p ({T_eff})."
        )
    if np.isinf(z_eff).any():
        raise ValueError("z contains +/-inf values.")
    valid_z = np.isfinite(z_eff)
    T_z = int(valid_z.sum())
    if T_z < 3:
        raise ValueError(
            f"z must have at least 3 finite observations in the effective sample; got {T_z}."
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

    # Influence scores for vec(A_hat) (column-major stacking of A = [A_1, ..., A_p]):
    #   psi_{A, t} = ((X_c' X_c)^{-1} x_c_t) kron u_hat_t, shape (T_eff, n^2 * p)
    X_proj = X_c @ XtX_inv
    psi_A = np.einsum("ti,tj->tij", X_proj, resid).reshape(T_eff, n * n * p_int)

    # 2. Instrument moments Gamma = E_T[u_t z_t] and regression scores
    z_sub = z_eff[valid_z]
    u_sub = resid[valid_z]
    zc = z_sub - z_sub.mean()
    uc = u_sub - u_sub.mean(axis=0, keepdims=True)
    zz = float(zc @ zc)
    if not math.isfinite(zz) or zz <= 1e-24:
        raise ValueError("Instrument z has zero variance on valid observations.")
    W_fs = np.column_stack([np.ones(T_z, dtype=float), zc])
    try:
        inv_xtx(W_fs, name="proxy_svar_ar_set (instrument)")
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Instrument matrix [1, z] is singular: {exc}") from exc

    var_z = zz / T_z
    Gamma = (uc.T @ zc) / T_z
    pi_hat = Gamma / var_z
    v_sub = uc - zc[:, None] * pi_hat[None, :]

    psi_G = np.zeros((T_eff, n), dtype=float)
    psi_G[valid_z] = (zc[:, None] * v_sub) / T_z

    psi_joint = np.hstack([psi_A, psi_G])
    V_theta = _bartlett_lrv(psi_joint, bw)
    V_theta = 0.5 * (V_theta + V_theta.T)

    # First-stage Olea-Pflueger HAC effective F via puremacro.inference.hac
    se_fs = newey_west_se(W_fs, v_sub[:, norm_int], bw)
    se_pi_norm = float(se_fs[1])
    if se_pi_norm > 0.0 and math.isfinite(se_pi_norm):
        first_stage_F = float((pi_hat[norm_int] / se_pi_norm) ** 2)
    elif pi_hat[norm_int] != 0.0:
        first_stage_F = float("inf")
    else:
        first_stage_F = 0.0

    # 3. Precompute MA matrices C_0..C_H and companion vectors F_0*Gamma..F_{H-1}*Gamma
    C_list = _compute_ma_matrices(A_list, horizon_int)
    n_A = n * n * p_int
    if horizon_int > 0:
        comp = np.zeros((n * p_int, n * p_int), dtype=float)
        comp[:n, :] = np.hstack(A_list)
        if p_int > 1:
            comp[n:, :-n] = np.eye(n * (p_int - 1), dtype=float)
        f_gamma: list[np.ndarray] = [np.zeros(n * p_int, dtype=float)]
        f_gamma[0][:n] = Gamma
        for _ in range(1, horizon_int):
            f_gamma.append(comp @ f_gamma[-1])
    else:
        f_gamma = []

    q0 = np.zeros(n_A + n, dtype=float)
    q0[n_A + norm_int] = 1.0
    v00 = max(0.0, float(q0 @ V_theta @ q0))
    d0 = float(Gamma[norm_int])

    crit = float(chi2.ppf(level_val, df=1))
    z_crit = float(norm.ppf(0.5 + 0.5 * level_val))

    H_plus = horizon_int + 1
    point = np.empty(H_plus, dtype=float)
    se = np.empty(H_plus, dtype=float)
    dm_lower = np.empty(H_plus, dtype=float)
    dm_upper = np.empty(H_plus, dtype=float)
    ar_lower = np.empty(H_plus, dtype=float)
    ar_upper = np.empty(H_plus, dtype=float)
    endpoints = np.empty((H_plus, 2), dtype=float)
    a_arr = np.empty(H_plus, dtype=float)
    b_arr = np.empty(H_plus, dtype=float)
    c_arr = np.empty(H_plus, dtype=float)
    set_types: list[str] = []
    intervals_list: list[tuple[tuple[float, float], ...]] = []

    for h in range(H_plus):
        ckh = C_list[h][target_int, :]
        gkh = np.zeros(n_A, dtype=float)
        for m in range(h):
            gkh += np.outer(f_gamma[h - 1 - m], C_list[m][target_int, :]).ravel()

        q1 = np.concatenate([gkh, ckh])
        d1 = float(ckh @ Gamma)
        v11 = max(0.0, float(q1 @ V_theta @ q1))
        v10 = float(q1 @ V_theta @ q0)

        if d0 != 0.0:
            if h == 0 and target_int == norm_int:
                lam_hat = 1.0
                se_h = 0.0
            else:
                lam_hat = float(d1 / d0)
                grad = (q1 - lam_hat * q0) / d0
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

        ivs: tuple[tuple[float, float], ...]
        ep: tuple[float, float]
        if h == 0 and target_int == norm_int:
            a_h = float(d0 * d0 - crit * v00)
            b_h = float(-2.0 * a_h)
            c_h = a_h
            if a_h > 0.0:
                st, ar_lo, ar_hi = "bounded", 1.0, 1.0
                ep, ivs = (1.0, 1.0), ((1.0, 1.0),)
            else:
                st, ar_lo, ar_hi = "real_line", -np.inf, np.inf
                ep, ivs = (-np.inf, np.inf), ((-np.inf, np.inf),)
        else:
            a_h = float(d0 * d0 - crit * v00)
            b_h = float(-2.0 * (d1 * d0 - crit * v10))
            c_h = float(d1 * d1 - crit * v11)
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
        Gamma=Gamma,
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
    )
