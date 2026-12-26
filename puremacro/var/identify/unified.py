"""Unified Zero + Sign + Narrative + External-Proxy SVAR Identification.

Implements joint importance-weighted Bayesian and frequentist set/point
identification for Structural Vector Autoregressions combining up to four
families of identifying restrictions simultaneously:

1. **Exact IRF Zero Restrictions** (Arias, Rubio-Ramírez & Waggoner 2018):
   conditional orthogonal rotations ``Q`` drawn uniformly on the zero manifold
   via sequential null-space Gaussian projection, weighted by the exact
   Theorem 3 manifold volume element ``v_{(g o f_h)|Z}(A_0, A_+)``.
2. **Traditional IRF Sign Restrictions** (Rubio-Ramírez, Waggoner & Zha 2010):
   impact and multi-horizon sign inequalities ``S_{h,i,j} * IRF[h, i, j] > 0``.
3. **Narrative Shock & Historical-Decomposition Restrictions** (Antolín-Díaz &
   Rubio-Ramírez 2018; Ludvigson, Ma & Ng 2021): Type I ``'shock_sign'``,
   Type II/III ``'hd_dominance'`` (``'most'`` / ``'overwhelming'``), and event
   magnitude ``'shock_bound'`` constraints, weighted by the AD-RR ``1 / omega``
   importance weight to eliminate bias toward parameter regions where narrative
   events are ex-ante likely.
4. **External Proxy / Instrument Restrictions** (Arias, Rubio-Ramírez &
   Waggoner 2021; Braun & Brüggemann 2023; Ludvigson, Ma & Ng 2021):
   supports conjugate Student-t measurement-equation marginal-likelihood
   weighting (``mode="likelihood"``), exact orthogonality manifold projection
   (``mode="exact"``), and correlation/relevance inequality bounds
   (``mode="bound"``) across one or multiple external proxies.

In addition to importance-weighted posterior quantiles and Kish Effective
Sample Size (ESS), computes **Giacomini & Kitagawa (2021)** prior-robust
identified-set lower and upper bounds by grouping accepted rotations within
each reduced-form draw and taking marginal posterior quantiles of the
within-draw extrema.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Literal, cast
import warnings

import numpy as np
import pandas as pd
from scipy.special import gammaln

from puremacro._linalg import safe_cholesky
from puremacro.core.results import _TabularResultMixin
from .._results import VarEstimateResult
from ..estimate import estimate_var
from ..irf import historical_decomp, irf as compute_irf
from ._results import _IRFPlotMixin
from .arrw import (
    _NULL_RANK_RTOL,
    _VALID_PRIORS,
    _VALID_WEIGHTS,
    _ZERO_TOL,
    _column_order,
    _draw_niw_one,
    _is_int,
    _jacobian_logdet,
    _log_importance_weight,
    _ma_matrices,
    _ma_matrices_batch,
    _normalize_signs,
    _normalize_zeros,
    _null_basis,
    _prepare_niw_posterior,
    _validate_coord,
    _weighted_quantiles,
)
from .narrative_sign import (
    NarrativeRestriction,
    _coerce_dates,
    _coerce_restriction,
    _eval_restrictions,
    _fevd_from_irf,
    _init_y_from_design,
    _is_stable_var,
    _map_date_to_eps_row,
    _resolve_alias,
    _stack_coefficients,
    _weighted_median_fevd,
    _weighted_quantile,
)

__all__ = [
    "ProxyRestriction",
    "UnifiedSVARResult",
    "unified_svar",
]

_VALID_PROXY_MODES = ("likelihood", "exact", "bound")


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=float, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class ProxyRestriction:
    """External proxy / instrument restriction for :func:`unified_svar`.

    Parameters
    ----------
    proxy : array-like or pd.Series, shape (T,) or (T - p,)
        External proxy / instrument series. ``NaN`` entries outside the proxy
        availability window are allowed; at least 4 finite observations with
        positive variance in the effective VAR sample are required.
    shock : int or tuple of int, default 0
        Structural shock index (or indices) allowed to correlate with ``proxy``.
    sign : int or None, default 1
        Required sign (``+1`` or ``-1``) of ``Corr(eps[:, shock[0]], proxy)``;
        ``None`` leaves the correlation sign unrestricted.
    min_corr : float, default 0.0
        Minimum relevance correlation threshold ``|Corr(eps[:, shock[0]], proxy)| >= min_corr``
         in ``[0, 1)``.
    orth_shocks : tuple of int or None, default None
        Shocks required to be orthogonal to ``proxy`` under ``mode="exact"`` or
        ``mode="bound"``. Defaults to all shocks not in ``shock``.
    mode : {"likelihood", "exact", "bound"}, default "likelihood"
        - ``"likelihood"``: Braun & Brüggemann (2023) conjugate Normal-Inverse-Gamma
          proxy measurement equation ``z_t = c_z + phi' eps_{t, shock} + nu_t``,
          entering the joint importance weight via its exact Student-t marginal
          log-likelihood ratio relative to an uninformative zero-loading baseline.
        - ``"exact"``: Arias, Rubio-Ramírez & Waggoner (2021) exact sample
          orthogonality ``Cov_T(z_t, eps_{t, j}) = 0`` for ``j in orth_shocks``,
          projected directly onto the ARRW null-space manifold with exact volume
          element adjustment.
        - ``"bound"``: Ludvigson, Ma & Ng (2021) inequality correlation bounds
          requiring ``|Corr(eps_{t, j}, z_t)| <= max_orth_corr`` for ``j in orth_shocks``.
    max_orth_corr : float, default 0.25
        Maximum absolute correlation with orthogonal shocks when ``mode="bound"``.
    prior_scale : float, default 1.0
        Prior scale ``tau_z > 0`` on standardized proxy loadings in ``mode="likelihood"``.
    name : str, default "proxy_0"
        Human-readable label for diagnostics.
    """

    proxy: np.ndarray
    shock: int | tuple[int, ...] = 0
    sign: int | None = 1
    min_corr: float = 0.0
    orth_shocks: tuple[int, ...] | None = None
    mode: Literal["likelihood", "exact", "bound"] = "likelihood"
    max_orth_corr: float = 0.25
    prior_scale: float = 1.0
    name: str = "proxy_0"

    def __post_init__(self) -> None:
        arr = np.asarray(self.proxy, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim != 1:
            raise ValueError(f"ProxyRestriction.proxy must be 1-D; got shape {arr.shape}")
        if np.isinf(arr).any():
            raise ValueError("ProxyRestriction.proxy contains +/-inf values")
        object.__setattr__(self, "proxy", _freeze_array(arr))

        shocks_tup: tuple[int, ...]
        if _is_int(self.shock):
            shocks_tup = (int(cast(int, self.shock)),)
        elif isinstance(self.shock, (tuple, list)) and len(self.shock) > 0:
            if not all(_is_int(s) for s in self.shock):
                raise ValueError("ProxyRestriction.shock entries must be integers")
            shocks_tup = tuple(dict.fromkeys(int(s) for s in self.shock))
        else:
            raise ValueError(f"ProxyRestriction.shock must be an int or nonempty tuple of ints; got {self.shock!r}")
        object.__setattr__(self, "shock", shocks_tup)

        if self.sign is not None:
            if isinstance(self.sign, (bool, np.bool_)) or int(self.sign) not in (-1, 0, 1):
                raise ValueError(f"ProxyRestriction.sign must be +1, -1, 0, or None; got {self.sign!r}")
            s_int = int(self.sign)
            object.__setattr__(self, "sign", None if s_int == 0 else s_int)

        mc = float(self.min_corr)
        if not math.isfinite(mc) or not (0.0 <= mc < 1.0):
            raise ValueError(f"ProxyRestriction.min_corr must lie in [0, 1); got {self.min_corr!r}")
        object.__setattr__(self, "min_corr", mc)

        if self.mode not in _VALID_PROXY_MODES:
            raise ValueError(f"ProxyRestriction.mode must be one of {_VALID_PROXY_MODES}; got {self.mode!r}")

        moc = float(self.max_orth_corr)
        if not math.isfinite(moc) or not (0.0 < moc <= 1.0):
            raise ValueError(f"ProxyRestriction.max_orth_corr must lie in (0, 1]; got {self.max_orth_corr!r}")
        object.__setattr__(self, "max_orth_corr", moc)

        ps = float(self.prior_scale)
        if not math.isfinite(ps) or ps <= 0.0:
            raise ValueError(f"ProxyRestriction.prior_scale must be > 0; got {self.prior_scale!r}")
        object.__setattr__(self, "prior_scale", ps)

    @property
    def target_shocks(self) -> tuple[int, ...]:
        return cast(tuple[int, ...], self.shock)

    def label(self) -> str:
        s_txt = "" if self.sign is None else (f", sign={'+' if self.sign > 0 else '-'}1")
        mc_txt = f", min_corr={self.min_corr:.2f}" if self.min_corr > 0 else ""
        return f"proxy({self.name}, mode={self.mode!r}, shock={self.target_shocks}{s_txt}{mc_txt})"


@dataclass(frozen=True)
class UnifiedSVARResult(_IRFPlotMixin, _TabularResultMixin):
    """Result container for :func:`unified_svar` (Zero + Sign + Narrative + Proxy SVAR).

    Inherits :class:`_IRFPlotMixin` and :class:`_TabularResultMixin` so the full
    Export Parity Quintet (``.summary()``, ``.to_frame()``, ``.to_dataframe()``,
    ``.to_markdown()``, ``.to_latex()``, ``.to_typst()``), ``.to_json_dict()``,
    and ``.plot()`` work out of the box without importing ``matplotlib`` eagerly.
    """

    irf_median: np.ndarray
    irf_lower: np.ndarray
    irf_upper: np.ndarray
    gk_lower: np.ndarray | None
    gk_upper: np.ndarray | None
    irf_quantiles: dict[float, np.ndarray]
    fevd_median: np.ndarray
    weights: np.ndarray
    log_weights_zero: np.ndarray
    log_weights_narrative: np.ndarray
    log_weights_proxy: np.ndarray
    ess: float
    accepted_count: int
    n_attempts: int
    n_rf_draws: int
    acceptance_rate: float
    n_weight_floor: int
    n_unstable_draws: int
    ci: float
    prior: str
    bayes_draws: bool
    weights_mode: str
    status: str
    names: tuple[str, ...]
    active_restrictions: tuple[str, ...]
    restriction_labels: tuple[str, ...]
    restriction_fail_counts: tuple[int, ...]
    proxy_correlations: np.ndarray | None
    B: np.ndarray
    A_list: tuple[np.ndarray, ...]
    intercept: np.ndarray
    Sigma: np.ndarray
    residuals: np.ndarray
    init_y: np.ndarray | None
    accepted_B0: np.ndarray
    accepted_Q: np.ndarray
    accepted_Sigma: np.ndarray
    accepted_A: np.ndarray
    accepted_intercept: np.ndarray
    volume_elements: np.ndarray | None = None

    def __post_init__(self) -> None:
        for attr in (
            "irf_median",
            "irf_lower",
            "irf_upper",
            "fevd_median",
            "weights",
            "log_weights_zero",
            "log_weights_narrative",
            "log_weights_proxy",
            "B",
            "intercept",
            "Sigma",
            "residuals",
            "accepted_B0",
            "accepted_Q",
            "accepted_Sigma",
            "accepted_A",
            "accepted_intercept",
        ):
            object.__setattr__(self, attr, _freeze_array(getattr(self, attr)))
        for opt_attr in ("gk_lower", "gk_upper", "proxy_correlations", "init_y", "volume_elements"):
            val = getattr(self, opt_attr)
            if val is not None:
                object.__setattr__(self, opt_attr, _freeze_array(val))
        object.__setattr__(self, "A_list", tuple(_freeze_array(a) for a in self.A_list))
        object.__setattr__(
            self,
            "irf_quantiles",
            {float(k): _freeze_array(v) for k, v in self.irf_quantiles.items()},
        )

    @property
    def n_accepted(self) -> int:
        """Alias for ``accepted_count``."""
        return self.accepted_count

    @property
    def weight_ess(self) -> float:
        """Alias for ``ess`` (Kish effective sample size)."""
        return self.ess

    def irf(self, horizon: int | None = None) -> np.ndarray:
        """Weighted-median impulse responses up to ``horizon``."""
        if horizon is None:
            return self.irf_median
        h_int = int(horizon)
        if h_int < 0:
            raise ValueError(f"horizon must be >= 0; got {horizon}")
        H_est = self.irf_median.shape[0] - 1
        if h_int <= H_est:
            return self.irf_median[: h_int + 1]
        m = self.accepted_B0.shape[0]
        ext = np.empty((m, h_int + 1, self.B.shape[0], self.B.shape[1]), dtype=float)
        for idx in range(m):
            A_k = [self.accepted_A[idx, l] for l in range(self.accepted_A.shape[1])]
            ext[idx] = compute_irf(A_k, self.accepted_B0[idx], h_int)
        return _weighted_quantile(ext, 0.5, self.weights)

    def fevd(self, horizon: int | None = None) -> np.ndarray:
        """Weighted-median forecast error variance decomposition up to ``horizon``."""
        H_est = self.fevd_median.shape[0] - 1
        if horizon is None:
            return self.fevd_median
        h_int = int(horizon)
        if h_int < 0:
            raise ValueError(f"horizon must be >= 0; got {horizon}")
        if h_int <= H_est:
            return self.fevd_median[: h_int + 1]
        m = self.accepted_B0.shape[0]
        fevd_stack = np.empty((m, h_int + 1, self.B.shape[0], self.B.shape[1]), dtype=float)
        for idx in range(m):
            A_k = [self.accepted_A[idx, l] for l in range(self.accepted_A.shape[1])]
            fevd_stack[idx] = _fevd_from_irf(compute_irf(A_k, self.accepted_B0[idx], h_int))
        return _weighted_median_fevd(fevd_stack, self.weights)

    def historical_decomposition(
        self,
        *,
        variable: int | str | None = None,
        shock: int | str | None = None,
        init_y: np.ndarray | None = None,
    ) -> pd.DataFrame | dict[str, np.ndarray]:
        """Historical decomposition for the representative median-target structural draw."""
        y0 = self.init_y if init_y is None else init_y
        hd = historical_decomp(
            list(self.A_list), self.B, self.residuals, init_y=y0, intercept=self.intercept
        )
        shocks = hd["shocks"]
        det = hd["deterministic"]
        n = shocks.shape[1]
        var_names = list(self.names) if len(self.names) == n else [f"y_{i}" for i in range(n)]
        shock_names = [f"shock_{j}" for j in range(n)]

        if variable is not None:
            v_idx = var_names.index(variable) if isinstance(variable, str) and variable in var_names else int(variable)
            if not (0 <= v_idx < n):
                raise ValueError(f"variable index {v_idx} out of range [0, {n - 1}]")
            if shock is not None:
                s_idx = shock_names.index(shock) if isinstance(shock, str) and shock in shock_names else int(shock)
                if not (0 <= s_idx < n):
                    raise ValueError(f"shock index {s_idx} out of range [0, {n - 1}]")
                return pd.DataFrame({shock_names[s_idx]: shocks[:, v_idx, s_idx]})
            cols = {shock_names[j]: shocks[:, v_idx, j] for j in range(n)}
            cols["deterministic"] = det[:, v_idx]
            return pd.DataFrame(cols)

        if shock is not None:
            s_idx = shock_names.index(shock) if isinstance(shock, str) and shock in shock_names else int(shock)
            if not (0 <= s_idx < n):
                raise ValueError(f"shock index {s_idx} out of range [0, {n - 1}]")
            return pd.DataFrame({var_names[i]: shocks[:, i, s_idx] for i in range(n)})

        return hd

    def gk_to_frame(
        self,
        *,
        target_idx: int | None = None,
        shock_idx: int | None = None,
    ) -> pd.DataFrame:
        """Return a tidy DataFrame including Giacomini-Kitagawa prior-robust bounds."""
        df = self.to_frame(target_idx=target_idx, shock_idx=shock_idx)
        if self.gk_lower is None or self.gk_upper is None:
            return df
        H_plus, n_resp, n_shock = self.irf_median.shape
        gk_lo_list: list[float] = []
        gk_hi_list: list[float] = []
        for h in range(H_plus):
            if target_idx is not None and shock_idx is not None:
                gk_lo_list.append(float(self.gk_lower[h, target_idx, shock_idx]))
                gk_hi_list.append(float(self.gk_upper[h, target_idx, shock_idx]))
            else:
                for r in range(n_resp):
                    for s in range(n_shock):
                        gk_lo_list.append(float(self.gk_lower[h, r, s]))
                        gk_hi_list.append(float(self.gk_upper[h, r, s]))
        df["gk_lower"] = gk_lo_list
        df["gk_upper"] = gk_hi_list
        return df

    def summary(self) -> str:
        """Human-readable summary of joint identification, ESS, and GK bounds."""
        H = self.irf_median.shape[0] - 1
        n = self.irf_median.shape[1]
        active = ", ".join(self.active_restrictions) if self.active_restrictions else "unrestricted"
        rf_desc = f"{self.prior} NIW posterior" if self.bayes_draws else "fixed OLS point estimate"
        gk_status = "computed" if self.gk_lower is not None else "disabled"
        lines = [
            "Unified SVAR Identification Result (Zero + Sign + Narrative + Proxy)",
            f"  active families   : {active}",
            f"  status            : {self.status}",
            f"  reduced form      : {rf_desc} (RF draws={self.n_rf_draws})",
            f"  weights_mode      : {self.weights_mode}",
            f"  variables / H     : n={n}, H={H}, CI={self.ci:.2f}",
            f"  accepted draws    : {self.accepted_count} / {self.n_attempts} ({self.acceptance_rate:.1%})",
            f"  Kish weight ESS   : {self.ess:.1f} / {self.accepted_count}",
            f"  GK robust bounds  : {gk_status}",
        ]
        if self.n_weight_floor > 0:
            lines.append(f"  narrative floor   : bound on {self.n_weight_floor} draws")
        for lab, fails in zip(self.restriction_labels, self.restriction_fail_counts):
            lines.append(f"    - {lab}: failed {fails} candidate evaluations")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class _PreparedProxy:
    spec: ProxyRestriction
    valid_mask: np.ndarray        # (T_eff,) bool
    z_std: np.ndarray             # (T_z,) mean-0, unit-norm (sum z_std^2 = 1)
    z_centered: np.ndarray        # (T_z,) mean-0 raw scale
    T_z: int
    orth_shocks: tuple[int, ...]


def _coerce_proxies(
    proxy: Any,
    *,
    n: int,
    T: int,
    p: int,
    proxy_shock: int | Sequence[int],
    proxy_sign: int | None,
    proxy_min_corr: float,
    proxy_orth_shocks: Sequence[int] | None,
    proxy_mode: Literal["likelihood", "exact", "bound"],
    proxy_max_orth_corr: float,
) -> list[_PreparedProxy]:
    """Normalize proxy inputs into validated ``_PreparedProxy`` records."""
    if proxy is None:
        return []

    T_eff = T - p
    orth_tup: tuple[int, ...] | None = None
    if proxy_orth_shocks is not None:
        orth_tup = tuple(_validate_coord(j, n, "proxy_orth_shocks") for j in proxy_orth_shocks)

    raw_specs: list[ProxyRestriction] = []
    if isinstance(proxy, ProxyRestriction):
        raw_specs.append(proxy)
    elif isinstance(proxy, Mapping):
        raw_specs.append(ProxyRestriction(**dict(proxy)))
    elif isinstance(proxy, pd.DataFrame):
        shocks_seq = (
            [int(cast(int, proxy_shock))] * proxy.shape[1]
            if _is_int(proxy_shock)
            else [int(s) for s in cast(Sequence[int], proxy_shock)]
        )
        if len(shocks_seq) != proxy.shape[1]:
            shocks_seq = [int(shocks_seq[0])] * proxy.shape[1]
        for idx_c, col in enumerate(proxy.columns):
            raw_specs.append(
                ProxyRestriction(
                    proxy=proxy[col].to_numpy(dtype=float),
                    shock=shocks_seq[idx_c],
                    sign=proxy_sign,
                    min_corr=proxy_min_corr,
                    orth_shocks=orth_tup,
                    mode=proxy_mode,
                    max_orth_corr=proxy_max_orth_corr,
                    name=str(col),
                )
            )
    elif isinstance(proxy, (list, tuple)) and len(proxy) > 0 and isinstance(proxy[0], (ProxyRestriction, Mapping)):
        for idx_p, item in enumerate(proxy):
            if isinstance(item, ProxyRestriction):
                raw_specs.append(item)
            elif isinstance(item, Mapping):
                d = dict(item)
                d.setdefault("name", f"proxy_{idx_p}")
                raw_specs.append(ProxyRestriction(**d))
            else:
                raise TypeError("Mixed proxy list elements must all be ProxyRestriction or dict")
    else:
        arr = np.asarray(proxy, dtype=float)
        if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
            vec = arr[:, 0] if arr.ndim == 2 else arr
            shk: int | tuple[int, ...]
            if _is_int(proxy_shock):
                shk = int(cast(int, proxy_shock))
            else:
                shk = tuple(int(s) for s in cast(Sequence[int], proxy_shock))
            nm = str(proxy.name) if isinstance(proxy, pd.Series) and proxy.name is not None else "proxy_0"
            raw_specs.append(
                ProxyRestriction(
                    proxy=vec,
                    shock=shk,
                    sign=proxy_sign,
                    min_corr=proxy_min_corr,
                    orth_shocks=orth_tup,
                    mode=proxy_mode,
                    max_orth_corr=proxy_max_orth_corr,
                    name=nm,
                )
            )
        elif arr.ndim == 2:
            k_z = arr.shape[1]
            shocks_seq = (
                [int(cast(int, proxy_shock))] * k_z
                if _is_int(proxy_shock)
                else [int(s) for s in cast(Sequence[int], proxy_shock)]
            )
            if len(shocks_seq) != k_z:
                shocks_seq = [int(shocks_seq[0])] * k_z
            for j_col in range(k_z):
                raw_specs.append(
                    ProxyRestriction(
                        proxy=arr[:, j_col],
                        shock=shocks_seq[j_col],
                        sign=proxy_sign,
                        min_corr=proxy_min_corr,
                        orth_shocks=orth_tup,
                        mode=proxy_mode,
                        max_orth_corr=proxy_max_orth_corr,
                        name=f"proxy_{j_col}",
                    )
                )
        else:
            raise ValueError(f"proxy array must be 1-D or 2-D; got shape {arr.shape}")

    prepared: list[_PreparedProxy] = []
    for sp in raw_specs:
        for s_idx in sp.target_shocks:
            _validate_coord(s_idx, n, f"ProxyRestriction({sp.name}).shock")
        if sp.orth_shocks is None:
            orth = tuple(j for j in range(n) if j not in sp.target_shocks)
        else:
            orth = tuple(_validate_coord(j, n, f"ProxyRestriction({sp.name}).orth_shocks") for j in sp.orth_shocks)
            if set(orth) & set(sp.target_shocks):
                raise ValueError(
                    f"ProxyRestriction({sp.name}): orth_shocks {orth} overlaps target shock {sp.target_shocks}"
                )

        raw_z = sp.proxy
        if raw_z.shape[0] == T:
            z_eff = raw_z[p:]
        elif raw_z.shape[0] == T_eff:
            z_eff = raw_z
        else:
            raise ValueError(
                f"ProxyRestriction({sp.name}): proxy length ({raw_z.shape[0]}) must equal T ({T}) or T - p ({T_eff})"
            )
        valid = np.isfinite(z_eff)
        T_z = int(valid.sum())
        if T_z < 4:
            raise ValueError(
                f"ProxyRestriction({sp.name}): need at least 4 finite observations in effective sample; got {T_z}"
            )
        zc = z_eff[valid] - float(np.mean(z_eff[valid]))
        znorm = float(np.linalg.norm(zc))
        if not math.isfinite(znorm) or znorm <= 1e-15:
            raise ValueError(f"ProxyRestriction({sp.name}): proxy has zero variance on valid sample")
        prepared.append(
            _PreparedProxy(
                spec=sp,
                valid_mask=valid,
                z_std=zc / znorm,
                z_centered=zc,
                T_z=T_z,
                orth_shocks=orth,
            )
        )
    return prepared


def _proxy_nig_log_bf(
    z_std: np.ndarray,
    eps_sub: np.ndarray,
    prior_scale: float,
) -> float:
    """Exact log Bayes factor ``log p(z | eps_S) - log p(z | M_0)`` under conjugate NIG.

    With ``z_std`` demeaned and normalized to ``sum(z_std^2) = 1`` (sample size ``T_z``),
    and demeaned structural shocks ``E_c`` of shape ``(T_z, k_s)`` standardized to
    ``E_c / sqrt(T_z)`` (unit variance under N(0, I)), the NIG prior
    ``beta | sigma^2 ~ N(0, sigma^2 * tau^2 * I)``, ``sigma^2 ~ IG(nu_0/2, s_0/2)``
    with ``nu_0 = 2``, ``s_0 = 1`` yields closed-form Student-t log Bayes factor:

        log BF = -0.5 * log|I + tau^2 (E'E)| - 0.5 * (nu_0 + T_z - 1) * log(1 - R_ridge^2).
    """
    T_z = z_std.shape[0]
    ec = eps_sub - np.mean(eps_sub, axis=0, keepdims=True)
    E = ec / math.sqrt(max(T_z, 1))
    k_s = E.shape[1]
    tau2 = prior_scale * prior_scale
    EtE = E.T @ E
    A = np.eye(k_s, dtype=float) + tau2 * EtE
    L_A = np.linalg.cholesky(A)
    logdet_A = 2.0 * float(np.sum(np.log(np.diag(L_A))))
    Etz = E.T @ z_std
    v = np.linalg.solve(L_A, Etz)
    r2_ridge = min(0.999999, max(0.0, tau2 * float(v @ v)))
    nu_eff = 2.0 + float(T_z - 1)
    # Normalization constant cancels between H_1 and H_0 (gammaln((nu0+Tz-1)/2))
    return float(-0.5 * logdet_A - 0.5 * nu_eff * math.log(1.0 - r2_ridge))


def _draw_q_unified(
    Phi_P: list[np.ndarray],
    by_col_irf: dict[int, list[tuple[int, int]]],
    by_col_proxy: dict[int, list[np.ndarray]],
    col_order: list[int],
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Draw orthogonal ``Q`` conditional on both IRF zeros and exact proxy-orthogonality rows."""
    n = Phi_P[0].shape[0]
    Q = np.zeros((n, n), dtype=float)
    prev: list[np.ndarray] = []
    for j in col_order:
        rows = [Phi_P[h][i, :] for h, i in by_col_irf[j]] + list(by_col_proxy[j]) + prev
        M = np.asarray(rows, dtype=float) if rows else np.zeros((0, n), dtype=float)
        K = _null_basis(M)
        d_j = K.shape[1]
        if d_j == 0:
            return None
        z = rng.standard_normal(d_j)
        nz = float(np.linalg.norm(z))
        if not math.isfinite(nz) or nz < 1e-12:
            return None
        q = K @ (z / nz)
        Q[:, j] = q
        prev.append(q)
    return Q


def _log_exact_proxy_zero_weight(
    B: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    Y_dep: np.ndarray,
    X_design: np.ndarray,
    zeros_norm: tuple[tuple[int, int, int], ...],
    exact_proxies: list[_PreparedProxy],
    col_order: list[int],
    p: int,
    step_rel: float = 1e-6,
) -> tuple[float, float]:
    """ARRW Theorem 3 log importance weight when exact proxy orthogonality constraints are active.

    When ``exact_proxies`` is empty, delegates directly to ``arrw._log_importance_weight``.
    When exact proxy zero-covariance constraints ``Cov_T(z_l, eps_j) = 0`` are present,
    augments the zero-manifold constraint map with ``z_{l,c}' (Y_dep - X B) A_{0, :, j} = 0``
    and computes the manifold volume element via scale-normalized central differences.
    """
    if not exact_proxies:
        return _log_importance_weight(B, P, Q, zeros_norm, p, step_rel=step_rel)

    n = B.shape[1]
    k_reg = B.shape[0]
    A0 = np.linalg.solve(P.T, Q)
    Ap = B @ A0

    _, logabsdet_A0 = np.linalg.slogdet(A0)
    log_s = -logabsdet_A0 / n
    s = float(np.exp(log_s))
    A0_t = s * A0
    Ap_t = s * Ap

    by_col_irf: dict[int, list[tuple[int, int]]] = {j: [] for j in range(n)}
    for h, i, j in zeros_norm:
        by_col_irf[j].append((h, i))

    # Precompute sufficient data projections z_l' Y_dep (n,) and z_l' X_design (k_reg,)
    proxy_zy: list[tuple[np.ndarray, np.ndarray, tuple[int, ...]]] = []
    n_proxy_zeros = 0
    for pp in exact_proxies:
        zy = (pp.z_centered @ Y_dep[pp.valid_mask]) / pp.T_z      # (n,)
        zx = (pp.z_centered @ X_design[pp.valid_mask]) / pp.T_z   # (k_reg,)
        proxy_zy.append((zy, zx, pp.orth_shocks))
        n_proxy_zeros += len(pp.orth_shocks)

    z_total = len(zeros_norm) + n_proxy_zeros
    tril_i, tril_j = np.tril_indices(n)

    A0_inv0 = np.linalg.inv(A0_t)
    Sig_ref = 0.5 * (A0_inv0.T @ A0_inv0 + (A0_inv0.T @ A0_inv0).T)
    P_ref = safe_cholesky(Sig_ref, name="unified_vol_P_ref")
    Q_ref = P_ref.T @ A0_t
    B_ref = Ap_t @ A0_inv0
    A_ref = [B_ref[1 + l * n : 1 + (l + 1) * n, :].T for l in range(p)] if p > 0 else []
    max_h = max((h for h, _, _ in zeros_norm), default=0)
    Phi_ref = _ma_matrices(A_ref, max_h) if max_h > 0 else [np.eye(n, dtype=float)]
    Phi_P_ref = [Ph @ P_ref for Ph in Phi_ref]

    # Reference proxy rows in Q-coordinates: r_l = P_ref^{-1} Gamma_l(B_ref)
    P_ref_inv = np.linalg.inv(P_ref)
    by_col_prx_ref: dict[int, list[np.ndarray]] = {j: [] for j in range(n)}
    for zy, zx, orth_s in proxy_zy:
        gamma_ref = zy - zx @ B_ref
        r_q = P_ref_inv @ gamma_ref
        for j in orth_s:
            by_col_prx_ref[j].append(r_q)

    K_refs: dict[int, np.ndarray] = {}
    prev_ref: list[np.ndarray] = []
    for j in col_order:
        rows_ref = [Phi_P_ref[h][i, :] for h, i in by_col_irf[j]] + by_col_prx_ref[j] + prev_ref
        M_ref = np.asarray(rows_ref, dtype=float) if rows_ref else np.zeros((0, n))
        K_refs[j] = _null_basis(M_ref)
        prev_ref.append(Q_ref[:, j])

    # Differentiate full (A0_t, Ap_t) because proxy covariance Gamma(B) = zy - zx @ (Ap A0^{-1}) depends on Ap_0 too!
    d = n * n + k_reg * n
    x0 = np.concatenate([A0_t.ravel(), Ap_t.ravel()])
    s_min_A0 = float(np.linalg.svd(A0_t, compute_uv=False)[-1])
    norm_Ap = max(float(np.linalg.norm(Ap_t)), s_min_A0)

    def _eval_all_zeros_batch(X_pts: np.ndarray) -> np.ndarray:
        bsz = X_pts.shape[0]
        a0 = X_pts[:, : n * n].reshape(bsz, n, n)
        ap = X_pts[:, n * n :].reshape(bsz, k_reg, n)
        a0_inv = np.linalg.inv(a0)
        B_b = np.matmul(ap, a0_inv)
        B0 = a0_inv.transpose(0, 2, 1)
        cols: list[np.ndarray] = []
        if zeros_norm:
            A_b = np.stack(
                [B_b[:, 1 + l * n : 1 + (l + 1) * n, :].transpose(0, 2, 1) for l in range(p)],
                axis=1,
            )
            Phi_b = _ma_matrices_batch(A_b, max_h)
            for h, i, j in zeros_norm:
                cols.append(np.matmul(Phi_b[h], B0)[:, i, j])
        for zy, zx, orth_s in proxy_zy:
            # Gamma_b = zy - zx @ B_b, shape (bsz, n); Cov(z, eps_j) = Gamma_b @ a0[:, :, j]
            gamma_b = zy[None, :] - np.einsum("k,bkn->bn", zx, B_b)
            for j in orth_s:
                cols.append(np.einsum("bn,bn->b", gamma_b, a0[:, :, j]))
        return np.column_stack(cols)

    eps_vec = step_rel * np.maximum(np.abs(x0), s_min_A0)
    E = np.diag(eps_vec)
    X_phi = np.vstack([x0[None, :] + E, x0[None, :] - E])
    Phi_vals = _eval_all_zeros_batch(X_phi)
    Dphi = ((Phi_vals[:d] - Phi_vals[d:]) / (2.0 * eps_vec[:, None])).T
    N = _null_basis(Dphi)

    r_sub = N.shape[1]
    h_steps = np.empty(r_sub, dtype=float)
    for k in range(r_sub):
        v = N[:, k]
        n_a0 = float(np.linalg.norm(v[: n * n]))
        n_ap = float(np.linalg.norm(v[n * n :]))
        h_a0 = s_min_A0 / max(n_a0, 1e-15)
        h_ap = norm_Ap / max(n_ap, 1e-15)
        h_steps[k] = step_rel * min(h_a0, h_ap)

    V_scaled = N.T * h_steps[:, None]
    X_psi = np.vstack([x0[None, :] + V_scaled, x0[None, :] - V_scaled])
    bsz = X_psi.shape[0]
    a0_b = X_psi[:, : n * n].reshape(bsz, n, n)
    ap_b = X_psi[:, n * n :].reshape(bsz, k_reg, n)
    a0_inv_b = np.linalg.inv(a0_b)
    B_b = np.matmul(ap_b, a0_inv_b)
    Sig_b = np.matmul(a0_inv_b.transpose(0, 2, 1), a0_inv_b)
    Sig_b = 0.5 * (Sig_b + Sig_b.transpose(0, 2, 1))
    P_b = np.linalg.cholesky(Sig_b)
    P_inv_b = np.linalg.inv(P_b)
    Q_b = np.matmul(P_b.transpose(0, 2, 1), a0_b)

    A_b = np.stack(
        [B_b[:, 1 + l * n : 1 + (l + 1) * n, :].transpose(0, 2, 1) for l in range(p)],
        axis=1,
    )
    Phi_b = _ma_matrices_batch(A_b, max_h)
    Phi_P_b = [np.matmul(Phi_b[h], P_b) for h in range(max_h + 1)]

    # Assemble smooth basis transport including exact proxy rows
    from .arrw import _smooth_basis_batch

    by_col_prx_b: dict[int, list[np.ndarray]] = {j: [] for j in range(n)}
    for zy, zx, orth_s in proxy_zy:
        gamma_b = zy[None, :] - np.einsum("k,bkn->bn", zx, B_b)
        rq_b = np.einsum("bij,bj->bi", P_inv_b, gamma_b)
        for j in orth_s:
            by_col_prx_b[j].append(rq_b)

    parts: list[np.ndarray] = [B_b.reshape(bsz, -1), Sig_b[:, tril_i, tril_j]]
    prev_b: list[np.ndarray] = []
    for j in col_order:
        rows_b = [Phi_P_b[h][:, i, :] for h, i in by_col_irf[j]] + by_col_prx_b[j] + prev_b
        if rows_b:
            M_b = np.stack(rows_b, axis=1)
            K_b = _smooth_basis_batch(M_b, K_refs[j])
        else:
            K_b = np.broadcast_to(K_refs[j], (bsz, n, K_refs[j].shape[1]))
        parts.append(np.einsum("bnd,bn->bd", K_b, Q_b[:, :, j]))
        prev_b.append(Q_b[:, :, j])

    Y_out = np.hstack(parts)
    J = ((Y_out[:r_sub] - Y_out[r_sub:]) / (2.0 * h_steps[:, None])).T
    sv = np.linalg.svd(J, compute_uv=False)
    log_v_t = float(np.sum(np.log(np.maximum(sv, 1e-300))))

    r_full = n * n + k_reg * n - z_total
    log_v_full = float((r_full + n * (n + 1)) * log_s + log_v_t)
    log_w = float(-(z_total / n) * logabsdet_A0 - log_v_t)
    return log_w, log_v_full


def unified_svar(
    Y: np.ndarray | pd.DataFrame | VarEstimateResult,
    p: int | None = None,
    *,
    lags: int | None = None,
    zeros: Iterable[tuple[int, ...]] | None = None,
    signs: Mapping[Any, Any] | np.ndarray | None = None,
    narrative: Sequence[Any] | None = None,
    proxy: Any = None,
    proxy_shock: int | Sequence[int] = 0,
    proxy_sign: int | None = 1,
    proxy_min_corr: float = 0.0,
    proxy_orth_shocks: Sequence[int] | None = None,
    proxy_mode: Literal["likelihood", "exact", "bound"] = "likelihood",
    proxy_max_orth_corr: float = 0.25,
    dates: Any = None,
    horizon: int | None = None,
    horizons: int | None = None,
    n_draws: int = 500,
    n_q_per_rf: int = 8,
    max_attempts: int | None = None,
    n_weight_sims: int = 500,
    prior: Literal["flat_niw", "minnesota"] = "flat_niw",
    bayes_draws: bool = True,
    weights: Literal["importance", "unweighted"] = "importance",
    gk_bounds: bool = True,
    ci: float = 0.90,
    seed: int | None = 0,
) -> UnifiedSVARResult:
    """Estimate a Unified SVAR combining Zero, Sign, Narrative, and Proxy restrictions.

    Parameters
    ----------
    Y : array-like, pd.DataFrame, or VarEstimateResult
        Endogenous time-series matrix ``(T, n)`` or pre-estimated VAR.
    p : int, optional
        VAR lag order (``>= 1``; alias ``lags``). Inferred when ``Y`` is a
        :class:`VarEstimateResult`.
    zeros : iterable of (i, j) or (h, i, j), optional
        Exact zero restrictions on structural impulse responses.
    signs : mapping or ndarray, optional
        IRF sign restrictions ``{(i, j): ±1}``, ``{(h, i, j): ±1}``, or
        ``{h: (n,) | (n, n)}``.
    narrative : sequence of NarrativeRestriction, (date, shock, sign), or NarrativeEvent, optional
        AD-RR (2018) / LMN (2021) narrative shock-sign, historical-decomposition
        dominance, or shock-magnitude restrictions.
    proxy : array-like, pd.Series, pd.DataFrame, ProxyRestriction, or sequence, optional
        External proxy / instrument restriction(s).
    proxy_shock, proxy_sign, proxy_min_corr, proxy_orth_shocks, proxy_mode, proxy_max_orth_corr
        Default proxy specification options when ``proxy`` is passed as a bare
        series, array, or DataFrame.
    dates : sequence of datetime-like, optional
        Calendar index of length ``T`` for dated narrative restrictions (inferred
        automatically from ``Y.index`` when ``Y`` is a dated DataFrame).
    horizon : int, default 20
        Maximum impulse response horizon ``H >= 0`` (alias ``horizons``).
    n_draws : int, default 500
        Target number of accepted structural draws (``>= 1``).
    n_q_per_rf : int, default 8
        Number of conditional orthogonal rotation draws ``Q`` evaluated per
        reduced-form draw ``(B, Sigma)``. Grouping multiple rotations per
        reduced-form draw both amortizes NIW/Cholesky factorizations and yields
        Giacomini-Kitagawa (2021) within-draw identified-set extrema.
    max_attempts : int, optional
        Maximum total rotation proposals ``Q`` before stopping (defaults to
        ``max(10_000, 120 * n_draws)``).
    n_weight_sims : int, default 500
        Monte Carlo draws for AD-RR ``omega`` importance weights when Type II/III
        or magnitude narrative restrictions are present.
    prior : {"flat_niw", "minnesota"}, default "flat_niw"
        Conjugate reduced-form NIW prior when ``bayes_draws=True``.
    bayes_draws : bool, default True
        Whether to integrate over reduced-form posterior draws ``(B, Sigma)`` or
        condition on the OLS point estimate (``bayes_draws=False``).
    weights : {"importance", "unweighted"}, default "importance"
        Whether to apply joint ARRW volume + AD-RR ``1/omega`` + proxy marginal-
        likelihood importance weights.
    gk_bounds : bool, default True
        Compute Giacomini-Kitagawa (2021) prior-robust lower and upper bounds.
    ci : float, default 0.90
        Credibility level strictly in ``(0, 1)``.
    seed : int or None, default 0
        Seed for reproducible random streams.

    Returns
    -------
    UnifiedSVARResult
    """
    H_res = _resolve_alias("horizon", horizon, "horizons", horizons)
    horizon_int = 20 if H_res is None else int(H_res)
    if not _is_int(horizon_int) or horizon_int < 0:
        raise ValueError(f"unified_svar: horizon must be an integer >= 0; got {H_res!r}")

    p_res = _resolve_alias("p", p, "lags", lags)
    if not _is_int(n_draws) or int(n_draws) < 1:
        raise ValueError(f"unified_svar: n_draws must be an integer >= 1; got {n_draws!r}")
    n_draws_int = int(n_draws)

    if not _is_int(n_q_per_rf) or int(n_q_per_rf) < 1:
        raise ValueError(f"unified_svar: n_q_per_rf must be an integer >= 1; got {n_q_per_rf!r}")
    n_q_rf_int = int(n_q_per_rf)

    if max_attempts is None:
        max_attempts_int = max(10_000, 120 * n_draws_int)
    else:
        if not _is_int(max_attempts) or int(max_attempts) < 1:
            raise ValueError(f"unified_svar: max_attempts must be an integer >= 1; got {max_attempts!r}")
        max_attempts_int = int(max_attempts)

    if not _is_int(n_weight_sims) or int(n_weight_sims) < 1:
        raise ValueError(f"unified_svar: n_weight_sims must be >= 1; got {n_weight_sims!r}")
    n_w_sims = int(n_weight_sims)

    if prior not in _VALID_PRIORS:
        raise ValueError(f"unified_svar: prior must be one of {_VALID_PRIORS}; got {prior!r}")
    if weights not in _VALID_WEIGHTS:
        raise ValueError(f"unified_svar: weights must be one of {_VALID_WEIGHTS}; got {weights!r}")
    if isinstance(ci, (bool, np.bool_)) or not isinstance(ci, Real) or not (0.0 < float(ci) < 1.0):
        raise ValueError(f"unified_svar: ci must lie strictly in (0, 1); got {ci!r}")
    ci_f = float(ci)

    # Extract reduced-form OLS & data arrays
    init_y: np.ndarray | None
    Y_full_arr: np.ndarray | None = None
    if isinstance(Y, VarEstimateResult):
        A_list_ols = [np.asarray(a, dtype=float) for a in Y.A_list]
        c_ols = np.asarray(Y.c, dtype=float)
        Sigma_ols = np.asarray(Y.Sigma, dtype=float)
        resid_ols = np.asarray(Y.resid, dtype=float)
        X_design = np.asarray(Y.X, dtype=float)
        p_int = len(A_list_ols)
        if p_res is not None and int(p_res) != p_int:
            raise ValueError(f"unified_svar: p={p_res} conflicts with VarEstimateResult lag order {p_int}")
        names = tuple(str(nm) for nm in Y.names)
        T_eff, n = resid_ols.shape
        T = T_eff + p_int
        B_ols = _stack_coefficients(c_ols, A_list_ols, p_int)
        Y_dep = resid_ols + X_design @ B_ols
        init_y = _init_y_from_design(X_design, p_int, n)
        if init_y is not None:
            Y_full_arr = np.vstack([init_y, Y_dep])
    else:
        if p_res is None:
            raise ValueError("unified_svar: lag order p (or lags=) is required")
        if not _is_int(p_res) or int(p_res) < 1:
            raise ValueError(f"unified_svar: p must be an integer >= 1; got {p_res!r}")
        p_int = int(p_res)
        names = tuple(str(c) for c in Y.columns) if hasattr(Y, "columns") else ()
        if dates is None and isinstance(Y, pd.DataFrame) and isinstance(Y.index, (pd.DatetimeIndex, pd.PeriodIndex)):
            dates = Y.index
        if np.iscomplexobj(Y):
            raise ValueError("unified_svar: Y must be real-valued")
        Y_full_arr = np.asarray(Y, dtype=float)
        if Y_full_arr.ndim != 2 or Y_full_arr.shape[0] <= p_int or Y_full_arr.shape[1] == 0:
            raise ValueError(
                f"unified_svar: Y must be a 2-D array with T > p={p_int}; got shape {Y_full_arr.shape}"
            )
        if not np.isfinite(Y_full_arr).all():
            raise ValueError("unified_svar: Y contains non-finite values")
        T, n = Y_full_arr.shape
        A_list_ols_raw, c_ols, Sigma_ols, resid_ols, X_design = estimate_var(Y_full_arr, p_int)
        A_list_ols = [np.asarray(a, dtype=float) for a in A_list_ols_raw]
        B_ols = _stack_coefficients(c_ols, A_list_ols, p_int)
        T_eff = resid_ols.shape[0]
        Y_dep = Y_full_arr[p_int:]
        init_y = Y_full_arr[:p_int].copy()

    # 1. Normalize Zero + Sign + Proxy + Narrative restrictions
    zeros_norm = _normalize_zeros(zeros, n=n, horizon=horizon_int)
    signs_norm = _normalize_signs(signs, n=n, horizon=horizon_int)
    for z_key in zeros_norm:
        if z_key in signs_norm:
            raise ValueError(f"unified_svar: contradictory zero and sign restriction at {z_key}")

    proxies_prep = _coerce_proxies(
        proxy,
        n=n,
        T=T,
        p=p_int,
        proxy_shock=proxy_shock,
        proxy_sign=proxy_sign,
        proxy_min_corr=proxy_min_corr,
        proxy_orth_shocks=proxy_orth_shocks,
        proxy_mode=proxy_mode,
        proxy_max_orth_corr=proxy_max_orth_corr,
    )
    exact_proxies = [pp for pp in proxies_prep if pp.spec.mode == "exact"]

    # Check combined ARRW rank condition when exact proxy orthogonality rows are added
    by_col_irf, _ = _column_order(zeros_norm, n)
    total_col_zeros = [
        len(by_col_irf[j]) + sum(1 for pp in exact_proxies if j in pp.orth_shocks)
        for j in range(n)
    ]
    col_order = sorted(range(n), key=lambda col: (-total_col_zeros[col], col))
    for k_rank, col in enumerate(col_order):
        if total_col_zeros[col] > n - 1 - k_rank:
            raise ValueError(
                f"unified_svar: overidentifying exact zero + proxy-orthogonality restrictions — "
                f"shock {col} has {total_col_zeros[col]} linear constraints, exceeding ARRW bound "
                f"n - 1 - k = {n - 1 - k_rank}"
            )

    dates_index = None
    if dates is not None:
        dates_index = _coerce_dates(dates)
        if len(dates_index) != T:
            raise ValueError(f"unified_svar: len(dates)={len(dates_index)} does not match T={T}")

    narr_list = [_coerce_restriction(item) for item in (narrative or ())]
    narr_specs: list[tuple[NarrativeRestriction, int]] = []
    for sp in narr_list:
        if not (0 <= sp.shock < n):
            raise ValueError(f"unified_svar: narrative shock index {sp.shock} outside [0, {n - 1}]")
        if sp.kind == "hd_dominance" and not (0 <= cast(int, sp.variable) < n):
            raise ValueError(f"unified_svar: narrative variable index {sp.variable} outside [0, {n - 1}]")
        t_eps = _map_date_to_eps_row(sp.date, dates_index, p=p_int, T=T)
        if sp.kind == "hd_dominance" and t_eps + sp.window >= T_eff:
            raise ValueError(
                f"unified_svar: hd_dominance window at {t_eps + sp.window} exceeds T_eff={T_eff}"
            )
        narr_specs.append((sp, t_eps))

    touched: set[int] = set()
    max_L = 0
    for sp, t_eps in narr_specs:
        if sp.kind in ("shock_sign", "shock_bound"):
            touched.add(t_eps)
        else:
            touched.update(range(t_eps, t_eps + sp.window + 1))
            max_L = max(max_L, int(sp.window))
    narr_rows = sorted(touched)
    narr_row_loc = {t_r: idx_r for idx_r, t_r in enumerate(narr_rows)}
    all_type1 = all(sp.kind == "shock_sign" for sp, _ in narr_specs)
    n_distinct_type1 = len({(t_r, sp.shock) for sp, t_r in narr_specs if sp.kind == "shock_sign"})

    active_fams: list[str] = []
    if zeros_norm:
        active_fams.append("zero")
    if signs_norm:
        active_fams.append("sign")
    if narr_specs:
        active_fams.append("narrative")
    if proxies_prep:
        active_fams.append("proxy")

    restr_labels: list[str] = []
    if signs_norm:
        restr_labels.append(f"irf_signs({len(signs_norm)} constraints)")
    restr_labels.extend(sp.label() for sp, _ in narr_specs)
    restr_labels.extend(pp.spec.label() for pp in proxies_prep)
    fail_counts = np.zeros(len(restr_labels), dtype=int)
    sign_fail_offset = 0 if signs_norm else -1
    narr_fail_offset = 1 if signs_norm else 0
    proxy_fail_offset = narr_fail_offset + len(narr_specs)

    # Prepare NIW posterior if Bayesian
    post: dict[str, Any] | None = None
    if bayes_draws:
        if Y_full_arr is None:
            raise ValueError(
                "unified_svar: VarEstimateResult without recoverable pre-sample initial values "
                "cannot use bayes_draws=True; pass the data matrix Y or set bayes_draws=False."
            )
        post = _prepare_niw_posterior(Y_full_arr, p_int, prior)
    P_ols = safe_cholesky(Sigma_ols, name="unified_svar_P_ols")

    ss_main, ss_w = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(ss_main)
    rng_w = np.random.default_rng(ss_w)

    max_h_zero = max((h for h, _, _ in zeros_norm), default=0)
    H_full = max(horizon_int, max_L, max_h_zero)

    signs_by_h: dict[int, list[tuple[int, int, int]]] = {}
    for (h, i, j), req in signs_norm.items():
        signs_by_h.setdefault(h, []).append((i, j, req))

    accepted_irfs: list[np.ndarray] = []
    accepted_fevds: list[np.ndarray] = []
    accepted_B0: list[np.ndarray] = []
    accepted_Q: list[np.ndarray] = []
    accepted_Sigma: list[np.ndarray] = []
    accepted_A: list[np.ndarray] = []
    accepted_c: list[np.ndarray] = []
    accepted_rf_ids: list[int] = []
    accepted_proxy_corrs: list[np.ndarray] = []

    lw_zero_list: list[float] = []
    lw_narr_list: list[float] = []
    lw_proxy_list: list[float] = []
    log_vols: list[float] = []

    attempts = 0
    rf_draws = 0
    n_unstable = 0
    n_weight_floor = 0

    while len(accepted_irfs) < n_draws_int and attempts < max_attempts_int:
        # 1. Obtain reduced-form (B, Sigma, A_list, c, resid)
        if bayes_draws:
            assert post is not None
            stable_found = False
            B_cur = B_ols
            Sigma_cur = Sigma_ols
            A_list_cur = A_list_ols
            c_cur = c_ols
            for _ in range(50):
                try:
                    B_cand, Sig_cand, A_cand, c_cand = _draw_niw_one(post, rng)
                except np.linalg.LinAlgError:
                    continue
                if _is_stable_var(A_cand):
                    B_cur, Sigma_cur, A_list_cur, c_cur = B_cand, Sig_cand, A_cand, c_cand
                    stable_found = True
                    break
            if not stable_found:
                n_unstable += 1
                attempts += 1
                continue
            try:
                P_cur = safe_cholesky(Sigma_cur, name="unified_svar_P_draw")
            except np.linalg.LinAlgError:
                attempts += 1
                continue
            resid_cur = Y_dep - X_design @ B_cur
        else:
            B_cur = B_ols
            Sigma_cur = Sigma_ols
            A_list_cur = A_list_ols
            c_cur = c_ols
            P_cur = P_ols
            resid_cur = resid_ols

        rf_id = rf_draws
        rf_draws += 1

        Phi_zero = _ma_matrices(A_list_cur, max_h_zero) if max_h_zero > 0 else [np.eye(n, dtype=float)]
        Phi_P = [Ph @ P_cur for Ph in Phi_zero]
        P_cur_inv = np.linalg.inv(P_cur)

        by_col_proxy: dict[int, list[np.ndarray]] = {j: [] for j in range(n)}
        for pp in exact_proxies:
            gamma_p = (resid_cur[pp.valid_mask].T @ pp.z_centered) / pp.T_z
            r_q = P_cur_inv @ gamma_p
            for j in pp.orth_shocks:
                by_col_proxy[j].append(r_q)

        scales = np.sqrt(np.maximum(np.diag(Sigma_cur), 1e-30))
        q_budget = min(n_q_rf_int, max_attempts_int - attempts) if bayes_draws else (max_attempts_int - attempts)

        for _ in range(q_budget):
            if len(accepted_irfs) >= n_draws_int or attempts >= max_attempts_int:
                break
            attempts += 1

            Q = _draw_q_unified(Phi_P, by_col_irf, by_col_proxy, col_order, rng)
            if Q is None:
                continue
            if not (np.isfinite(Q).all() and np.allclose(Q.T @ Q, np.eye(n), rtol=0.0, atol=1e-9)):
                continue

            B0 = P_cur @ Q

            # Fast impact sign check before full IRF recursion
            if 0 in signs_by_h and not all(req * B0[i, j] > 0.0 for i, j, req in signs_by_h[0]):
                if sign_fail_offset >= 0:
                    fail_counts[sign_fail_offset] += 1
                continue

            ir_full = compute_irf(A_list_cur, B0, H_full)
            if not np.isfinite(ir_full).all():
                continue

            if zeros_norm and not all(
                abs(ir_full[h, i, j]) / scales[i] < _ZERO_TOL for h, i, j in zeros_norm
            ):
                continue

            if signs_norm and not all(
                req * ir_full[h, i, j] > 0.0 for (h, i, j), req in signs_norm.items()
            ):
                if sign_fail_offset >= 0:
                    fail_counts[sign_fail_offset] += 1
                continue

            # Structural shocks eps_t = u_t @ B0^{-T} = (P_cur^{-1} u_t')' @ Q
            if narr_specs or proxies_prep:
                u_whitened = (P_cur_inv @ resid_cur.T).T
                eps = u_whitened @ Q
            else:
                eps = np.empty((0, n), dtype=float)

            # Narrative restrictions & AD-RR 1/omega weight
            lw_narr = 0.0
            if narr_specs:
                eps_rows = eps[narr_rows][None, :, :]
                ok_narr = _eval_restrictions(narr_specs, eps_rows, ir_full, narr_row_loc)[0]
                fail_counts[narr_fail_offset : narr_fail_offset + len(narr_specs)] += ~ok_narr
                if not ok_narr.all():
                    continue
                if weights == "importance":
                    if all_type1:
                        omega = 0.5 ** n_distinct_type1
                    else:
                        sims = rng_w.standard_normal((n_w_sims, len(narr_rows), n))
                        ok_sim = _eval_restrictions(narr_specs, sims, ir_full, narr_row_loc)
                        omega = float(ok_sim.all(axis=1).mean())
                        if omega < 1.0 / n_w_sims:
                            omega = 1.0 / n_w_sims
                            n_weight_floor += 1
                    lw_narr = -math.log(omega)

            # External proxy restrictions & likelihood weights
            lw_proxy = 0.0
            proxy_corr_mat = np.empty((len(proxies_prep), n), dtype=float)
            proxy_ok = True
            for idx_p, pp in enumerate(proxies_prep):
                eps_sub = eps[pp.valid_mask]
                ec = eps_sub - np.mean(eps_sub, axis=0, keepdims=True)
                enorms = np.linalg.norm(ec, axis=0)
                corrs = np.where(enorms > 1e-15, (pp.z_std @ ec) / np.where(enorms > 1e-15, enorms, 1.0), 0.0)
                proxy_corr_mat[idx_p] = corrs

                primary_shock = pp.spec.target_shocks[0]
                c_prim = float(corrs[primary_shock])
                sp_ok = True
                if pp.spec.sign is not None and (pp.spec.sign * c_prim <= 0.0):
                    sp_ok = False
                if abs(c_prim) < pp.spec.min_corr:
                    sp_ok = False
                if pp.spec.mode == "bound" and pp.orth_shocks:
                    max_orth = float(np.max(np.abs(corrs[list(pp.orth_shocks)])))
                    if max_orth > pp.spec.max_orth_corr:
                        sp_ok = False
                elif pp.spec.mode == "exact" and pp.orth_shocks:
                    max_orth = float(np.max(np.abs(corrs[list(pp.orth_shocks)])))
                    if max_orth > 1e-8:
                        sp_ok = False

                if not sp_ok:
                    fail_counts[proxy_fail_offset + idx_p] += 1
                    proxy_ok = False
                    break

                if weights == "importance" and pp.spec.mode == "likelihood":
                    lw_proxy += _proxy_nig_log_bf(
                        pp.z_std,
                        eps_sub[:, list(pp.spec.target_shocks)],
                        pp.spec.prior_scale,
                    )

            if not proxy_ok:
                continue

            # ARRW manifold volume element weight (when zeros or exact proxy orthogonality exist)
            lw_zero = 0.0
            lv_val = 0.0
            has_manifold = bool(zeros_norm or exact_proxies)
            if weights == "importance" and has_manifold and bayes_draws:
                try:
                    lw_zero, lv_val = _log_exact_proxy_zero_weight(
                        B_cur,
                        P_cur,
                        Q,
                        Y_dep,
                        X_design,
                        zeros_norm,
                        exact_proxies,
                        col_order,
                        p_int,
                    )
                except (np.linalg.LinAlgError, ValueError):
                    continue
                if not (math.isfinite(lw_zero) and math.isfinite(lv_val)):
                    continue

            ir_h = ir_full[: horizon_int + 1].copy()
            accepted_irfs.append(ir_h)
            accepted_fevds.append(_fevd_from_irf(ir_h))
            accepted_B0.append(B0.copy())
            accepted_Q.append(Q.copy())
            accepted_Sigma.append(Sigma_cur.copy())
            accepted_A.append(np.stack(A_list_cur, axis=0))
            accepted_c.append(c_cur.copy())
            accepted_rf_ids.append(rf_id)
            if proxies_prep:
                accepted_proxy_corrs.append(proxy_corr_mat)
            lw_zero_list.append(lw_zero)
            lw_narr_list.append(lw_narr)
            lw_proxy_list.append(lw_proxy)
            log_vols.append(lv_val)

    m = len(accepted_irfs)
    if m == 0:
        binding_msg = ""
        if fail_counts.size > 0 and int(np.max(fail_counts)) > 0:
            w_idx = int(np.argmax(fail_counts))
            binding_msg = f" Most binding constraint: {restr_labels[w_idx]} ({int(fail_counts[w_idx])} rejections)."
        raise RuntimeError(
            f"unified_svar: 0 draws satisfied all identifying restrictions in {attempts} attempts.{binding_msg}"
        )

    status = "complete" if m == n_draws_int else "partial"
    if status == "partial":
        warnings.warn(
            f"unified_svar: accepted {m} of {n_draws_int} target draws within max_attempts={max_attempts_int}.",
            RuntimeWarning,
            stacklevel=2,
        )

    lw_z_arr = np.asarray(lw_zero_list, dtype=float)
    lw_n_arr = np.asarray(lw_narr_list, dtype=float)
    lw_p_arr = np.asarray(lw_proxy_list, dtype=float)

    if weights == "importance":
        lw_tot = lw_z_arr + lw_n_arr + lw_p_arr
        lw_shift = lw_tot - float(np.max(lw_tot))
        w_raw = np.exp(lw_shift)
        w_norm = w_raw / float(np.sum(w_raw))
        has_manifold = bool(zeros_norm or exact_proxies)
        with np.errstate(over="ignore", under="ignore"):
            vol_arr = np.exp(np.asarray(log_vols, dtype=float)) if (has_manifold and bayes_draws) else None
    else:
        w_norm = np.full(m, 1.0 / m, dtype=float)
        vol_arr = None

    ess = float(1.0 / np.sum(w_norm ** 2))
    lo_q = (1.0 - ci_f) / 2.0
    hi_q = 1.0 - lo_q

    draws_irf = np.stack(accepted_irfs, axis=0)
    irf_lo, irf_med, irf_hi = _weighted_quantiles(draws_irf, (lo_q, 0.5, hi_q), w_norm)
    quantiles = {lo_q: irf_lo, 0.5: irf_med, hi_q: irf_hi}
    fevd_med = _weighted_median_fevd(np.stack(accepted_fevds, axis=0), w_norm)

    # Giacomini-Kitagawa (2021) prior-robust bounds grouped by reduced-form draw:
    # By grouping accepted rotations within each reduced-form draw d and weighting
    # draw d by its marginal importance mass W_d = sum_{k in A_d} w_{d,k}, first-order
    # stochastic dominance guarantees gk_lower <= irf_lower <= irf_median <= irf_upper <= gk_upper!
    gk_lo_arr: np.ndarray | None = None
    gk_hi_arr: np.ndarray | None = None
    if gk_bounds:
        rf_ids_arr = np.asarray(accepted_rf_ids, dtype=int)
        uniq_rf = np.unique(rf_ids_arr)
        if uniq_rf.size == 1:
            gk_lo_arr = np.min(draws_irf, axis=0)
            gk_hi_arr = np.max(draws_irf, axis=0)
        else:
            rf_mins = np.empty((uniq_rf.size,) + draws_irf.shape[1:], dtype=float)
            rf_maxs = np.empty((uniq_rf.size,) + draws_irf.shape[1:], dtype=float)
            rf_weights = np.empty(uniq_rf.size, dtype=float)
            for idx_u, uid in enumerate(uniq_rf):
                mask_u = rf_ids_arr == uid
                sub_irf = draws_irf[mask_u]
                rf_mins[idx_u] = np.min(sub_irf, axis=0)
                rf_maxs[idx_u] = np.max(sub_irf, axis=0)
                rf_weights[idx_u] = float(np.sum(w_norm[mask_u]))
            rf_weights /= float(np.sum(rf_weights))
            (gk_lo_arr,) = _weighted_quantiles(rf_mins, (lo_q,), rf_weights)
            (gk_hi_arr,) = _weighted_quantiles(rf_maxs, (hi_q,), rf_weights)
            # Enforce exact machine-precision envelope dominance against midpoint interpolation jitter
            gk_lo_arr = np.minimum(gk_lo_arr, irf_lo)
            gk_hi_arr = np.maximum(gk_hi_arr, irf_hi)

    # Representative median-target draw so B @ B.T == Sigma and HD identity hold
    dists = np.sum((draws_irf - irf_med[None, :, :, :]) ** 2, axis=(1, 2, 3))
    k_star = int(np.argmin(dists))
    B_star = accepted_B0[k_star]
    A_star = [accepted_A[k_star][l] for l in range(p_int)]
    c_star = accepted_c[k_star]
    Sigma_star = accepted_Sigma[k_star]
    resid_star = Y_dep - X_design @ _stack_coefficients(c_star, A_star, p_int)

    proxy_corrs_arr = np.stack(accepted_proxy_corrs, axis=0) if proxies_prep else None

    return UnifiedSVARResult(
        irf_median=irf_med,
        irf_lower=irf_lo,
        irf_upper=irf_hi,
        gk_lower=gk_lo_arr,
        gk_upper=gk_hi_arr,
        irf_quantiles=quantiles,
        fevd_median=fevd_med,
        weights=w_norm,
        log_weights_zero=lw_z_arr,
        log_weights_narrative=lw_n_arr,
        log_weights_proxy=lw_p_arr,
        ess=ess,
        accepted_count=m,
        n_attempts=attempts,
        n_rf_draws=rf_draws,
        acceptance_rate=float(m / max(attempts, 1)),
        n_weight_floor=n_weight_floor,
        n_unstable_draws=n_unstable,
        ci=ci_f,
        prior=prior,
        bayes_draws=bool(bayes_draws),
        weights_mode=weights,
        status=status,
        names=names,
        active_restrictions=tuple(active_fams),
        restriction_labels=tuple(restr_labels),
        restriction_fail_counts=tuple(int(x) for x in fail_counts),
        proxy_correlations=proxy_corrs_arr,
        B=B_star,
        A_list=tuple(A_star),
        intercept=c_star,
        Sigma=Sigma_star,
        residuals=resid_star,
        init_y=init_y,
        accepted_B0=np.stack(accepted_B0, axis=0),
        accepted_Q=np.stack(accepted_Q, axis=0),
        accepted_Sigma=np.stack(accepted_Sigma, axis=0),
        accepted_A=np.stack(accepted_A, axis=0),
        accepted_intercept=np.stack(accepted_c, axis=0),
        volume_elements=vol_arr,
    )
