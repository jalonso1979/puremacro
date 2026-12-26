r"""Dynamic Spatial Migration Hat-Algebra (Caliendo, Dvorkin & Parro 2019).

Solves transitional and stationary spatial general equilibrium paths across $N$
regions and $S \ge 1$ sectors over horizon $T$ in exact relative changes
("hat algebra") without requiring calibration of unobserved level fundamentals
(level productivities, level amenities, level bilateral trade costs, or level
migration costs).

Supports both the canonical 1-sector regional specification and the full
$S$-sector Caliendo–Dvorkin–Parro (2019, *Econometrica*) model with:
- $(N \times N \times S)$ bilateral sectoral trade shares $\pi_{ij,0}^s$,
- $(S \times S)$ or $(N \times S \times S)$ intermediate input-output linkages
  $\gamma_n^{k, s}$ (cost share of input sector $k$ in producing sector $s$),
- final consumption expenditure shares $\alpha_n^s$, and
- forward-looking Type-I Extreme Value (EV1) dynamic labor mobility across all
  $(N \cdot S)$ region-sector labor markets with bilateral migration cost changes
  $\hat{m}_{(i, s), (j, s'), t}$.

References
----------
- Caliendo, L., Dvorkin, M., & Parro, F. (2019). Trade and Labor Market Dynamics:
  General Equilibrium Analysis of the China Trade Shock. *Econometrica*, 87(3), 741–835.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import matplotlib.figure

import numpy as np
import pandas as pd

from puremacro.reports import _df_to_latex, _df_to_markdown, _df_to_typst

__all__ = [
    "DynamicSpatialHatModel",
    "DynamicSpatialHatResult",
    "solve_dynamic_spatial_hat",
]


@dataclass(frozen=True)
class DynamicSpatialHatModel:
    """Baseline specification for a 1-sector or $S$-sector Dynamic Spatial Hat-Algebra economy.

    In multi-sector mode, ``io_matrix`` has shape ``(S, S)`` or ``(N, S, S)``
    where entry ``[..., k, s]`` is $\\gamma_n^{k, s} \\ge 0$, the cost share of
    intermediate input sector ``k`` in gross output of sector ``s`` (so
    $\\gamma_n^{L, s} = 1 - \\sum_k \\gamma_n^{k, s} \\in (0, 1]$ is the labor /
    value-added share).
    """

    initial_population: np.ndarray
    initial_trade_shares: np.ndarray
    initial_migration_shares: np.ndarray
    trade_elasticity: float | np.ndarray = 4.0
    migration_dispersion: float = 0.5
    beta: float = 0.96
    congestion_alpha: float = 0.10
    initial_wages: np.ndarray | None = None
    region_names: tuple[str, ...] | None = None
    io_matrix: np.ndarray | None = None
    final_consumption_shares: np.ndarray | None = None
    sector_names: tuple[str, ...] | None = None

    @property
    def is_multisector(self) -> bool:
        return (
            np.asarray(self.initial_population).ndim == 2
            or np.asarray(self.initial_trade_shares).ndim == 3
            or np.asarray(self.initial_migration_shares).ndim == 4
            or self.io_matrix is not None
            or self.final_consumption_shares is not None
            or self.sector_names is not None
            or np.asarray(self.trade_elasticity).ndim >= 1
        )

    def __post_init__(self) -> None:
        if float(self.migration_dispersion) <= 0.0:
            raise ValueError("trade_elasticity and migration_dispersion must be strictly positive.")
        if not (0.0 < float(self.beta) < 1.0):
            raise ValueError("beta must lie in (0, 1).")

        if not self.is_multisector:
            L0 = np.asarray(self.initial_population, dtype=np.float64).reshape(-1)
            n = L0.size
            if np.any(L0 <= 0.0):
                raise ValueError("initial_population must be strictly positive.")
            pi0 = np.asarray(self.initial_trade_shares, dtype=np.float64)
            mu0 = np.asarray(self.initial_migration_shares, dtype=np.float64)
            if pi0.shape != (n, n) or mu0.shape != (n, n):
                raise ValueError(f"initial_trade_shares and initial_migration_shares must have shape ({n}, {n}).")
            if not np.allclose(np.sum(pi0, axis=1), 1.0, atol=1e-6):
                raise ValueError("Rows of initial_trade_shares must sum to 1.0.")
            if not np.allclose(np.sum(mu0, axis=1), 1.0, atol=1e-6):
                raise ValueError("Rows of initial_migration_shares must sum to 1.0.")
            if float(self.trade_elasticity) <= 0.0:
                raise ValueError("trade_elasticity and migration_dispersion must be strictly positive.")
            return

        L0_raw = np.asarray(self.initial_population, dtype=np.float64)
        if np.any(~np.isfinite(L0_raw)) or np.any(L0_raw <= 0.0):
            raise ValueError("initial_population must be finite and strictly positive.")
        pi0_raw = np.asarray(self.initial_trade_shares, dtype=np.float64)
        if L0_raw.ndim == 2:
            n, s = L0_raw.shape
        elif L0_raw.ndim == 1:
            n = L0_raw.size
            if pi0_raw.ndim == 3:
                s = int(pi0_raw.shape[2])
            elif self.io_matrix is not None:
                s = int(np.asarray(self.io_matrix).shape[-1])
            elif self.sector_names is not None:
                s = len(self.sector_names)
            elif self.final_consumption_shares is not None:
                s = int(np.asarray(self.final_consumption_shares).shape[-1])
            elif np.asarray(self.trade_elasticity).ndim == 1:
                s = int(np.asarray(self.trade_elasticity).size)
            else:
                s = 1
        else:
            raise ValueError("initial_population must be 1D (N,) or 2D (N, S).")
        if n < 1 or s < 1:
            raise ValueError("Number of regions and sectors must be >= 1.")

        if pi0_raw.shape == (n, n):
            pi0_3d = np.repeat(pi0_raw[:, :, None], s, axis=2)
        elif pi0_raw.shape == (n, n, s):
            pi0_3d = pi0_raw
        else:
            raise ValueError(f"initial_trade_shares must have shape ({n}, {n}) or ({n}, {n}, {s}).")
        if np.any(pi0_3d < 0.0) or not np.allclose(np.sum(pi0_3d, axis=1), 1.0, atol=1e-6):
            raise ValueError("initial_trade_shares must be nonnegative and sum to 1.0 across origins (axis=1).")

        mu0_raw = np.asarray(self.initial_migration_shares, dtype=np.float64)
        ns = n * s
        if mu0_raw.shape == (ns, ns):
            mu0_2d = mu0_raw
        elif mu0_raw.shape == (n, s, n, s):
            mu0_2d = mu0_raw.reshape(ns, ns)
        elif mu0_raw.shape == (n, n):
            mu0_2d = np.asarray(np.kron(mu0_raw, np.eye(s, dtype=np.float64)), dtype=np.float64)
        else:
            raise ValueError(
                f"initial_migration_shares must have shape ({ns}, {ns}), ({n}, {s}, {n}, {s}), or ({n}, {n})."
            )
        if np.any(mu0_2d < 0.0) or not np.allclose(np.sum(mu0_2d, axis=1), 1.0, atol=1e-6):
            raise ValueError("Rows of initial_migration_shares must be nonnegative and sum to 1.0.")

        theta_arr = np.asarray(self.trade_elasticity, dtype=np.float64)
        if theta_arr.ndim == 0:
            if float(theta_arr) <= 0.0:
                raise ValueError("trade_elasticity must be strictly positive.")
        elif theta_arr.shape == (s,):
            if np.any(~np.isfinite(theta_arr)) or np.any(theta_arr <= 0.0):
                raise ValueError("All sectoral trade_elasticity entries must be finite and strictly positive.")
        else:
            raise ValueError(f"trade_elasticity must be scalar or shape ({s},).")

        if self.io_matrix is not None:
            io_arr = np.asarray(self.io_matrix, dtype=np.float64)
            if io_arr.shape not in ((s, s), (n, s, s)):
                raise ValueError(f"io_matrix must have shape ({s}, {s}) or ({n}, {s}, {s}).")
            if np.any(~np.isfinite(io_arr)) or np.any(io_arr < 0.0):
                raise ValueError("io_matrix entries must be finite and nonnegative.")
            col_sums = np.sum(io_arr, axis=-2)
            if np.any(col_sums >= 1.0 - 1e-12):
                raise ValueError(
                    "Column sums of io_matrix (intermediate input shares per sector) must be strictly < 1.0."
                )

        if self.final_consumption_shares is not None:
            fc_arr = np.asarray(self.final_consumption_shares, dtype=np.float64)
            if fc_arr.shape not in ((s,), (n, s)):
                raise ValueError(f"final_consumption_shares must have shape ({s},) or ({n}, {s}).")
            if np.any(~np.isfinite(fc_arr)) or np.any(fc_arr <= 0.0):
                raise ValueError("final_consumption_shares must be finite and strictly positive.")
            if not np.allclose(np.sum(fc_arr, axis=-1), 1.0, atol=1e-6):
                raise ValueError("final_consumption_shares must sum to 1.0 across sectors.")

        if self.region_names is not None and len(self.region_names) != n:
            raise ValueError(f"region_names must have length {n}.")
        if self.sector_names is not None and len(self.sector_names) != s:
            raise ValueError(f"sector_names must have length {s}.")


@dataclass(frozen=True)
class DynamicSpatialHatResult:
    """Result container for Dynamic Spatial Migration Hat-Algebra transition paths."""

    region_names: tuple[str, ...]
    population_path: np.ndarray
    population_hat_path: np.ndarray
    wage_hat_path: np.ndarray
    price_hat_path: np.ndarray
    real_wage_hat_path: np.ndarray
    value_hat_path: np.ndarray
    trade_shares_path: np.ndarray
    migration_shares_path: np.ndarray
    welfare_hat: np.ndarray
    converged: bool
    iterations: int
    max_bellman_residual: float
    population_conservation_error: float
    migration_row_stochastic_error: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self, period: int = -1) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "population": self.population_path[period],
                "population_hat": self.population_hat_path[period],
                "wage_hat": self.wage_hat_path[period],
                "price_hat": self.price_hat_path[period],
                "real_wage_hat": self.real_wage_hat_path[period],
                "value_hat": self.value_hat_path[period],
                "welfare_hat_t0": self.welfare_hat,
            },
            index=pd.Index(self.region_names, name="region"),
        )

    def to_sector_dataframe(self, period: int = -1) -> pd.DataFrame:
        """Return region-by-sector DataFrame at ``period`` (supports both 1-sector and $S$-sector results)."""
        sec_names = tuple(self.metadata.get("sector_names", ("Aggregate",)))
        if "sector_population_path" not in self.metadata:
            idx = pd.MultiIndex.from_product([self.region_names, sec_names], names=["region", "sector"])
            return pd.DataFrame(
                {
                    "population": self.population_path[period],
                    "population_hat": self.population_hat_path[period],
                    "wage_hat": self.wage_hat_path[period],
                    "sector_price_hat": self.price_hat_path[period],
                    "real_wage_hat": self.real_wage_hat_path[period],
                    "value_hat": self.value_hat_path[period],
                    "welfare_hat_t0": self.welfare_hat,
                },
                index=idx,
            )
        idx = pd.MultiIndex.from_product([self.region_names, sec_names], names=["region", "sector"])
        return pd.DataFrame(
            {
                "population": self.metadata["sector_population_path"][period].ravel(),
                "population_hat": self.metadata["sector_population_hat_path"][period].ravel(),
                "wage_hat": self.metadata["sector_wage_hat_path"][period].ravel(),
                "sector_price_hat": self.metadata["sector_price_hat_path"][period].ravel(),
                "real_wage_hat": self.metadata["sector_real_wage_hat_path"][period].ravel(),
                "value_hat": self.metadata["sector_value_hat_path"][period].ravel(),
                "gross_output": self.metadata["gross_output_path"][period].ravel(),
                "welfare_hat_t0": self.metadata["sector_welfare_hat"].ravel(),
            },
            index=idx,
        )

    def to_frame(self, period: int = -1) -> pd.DataFrame:
        return self.to_dataframe(period=period)

    def summary(self) -> pd.DataFrame:
        return self.to_dataframe(period=-1)

    def to_markdown(self, **kwargs: Any) -> str:
        return _df_to_markdown(self.summary(), **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        return _df_to_latex(self.summary(), **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        return _df_to_typst(self.summary(), **kwargs)

    def plot(self, figsize: tuple[float, float] = (10.5, 4.2)) -> matplotlib.figure.Figure:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        t_grid = np.arange(self.population_hat_path.shape[0])
        for i, r_name in enumerate(self.region_names):
            ax1.plot(t_grid, self.population_hat_path[:, i], lw=2.0, label=r_name)
            ax2.plot(t_grid, self.real_wage_hat_path[:, i], lw=2.0, label=r_name)
        ax1.axhline(1.0, color="0.5", ls=":", lw=0.8)
        ax2.axhline(1.0, color="0.5", ls=":", lw=0.8)
        ax1.set_title("Regional Population Path (L_hat)")
        ax1.set_xlabel("Period t")
        ax2.set_title("Regional Real Wage Path (omega_hat)")
        ax2.set_xlabel("Period t")
        ax1.legend(frameon=False)
        return fig


def _solve_within_period_trade(
    L_hat: np.ndarray,
    A_hat: np.ndarray,
    tau_hat: np.ndarray,
    pi0: np.ndarray,
    Y0: np.ndarray,
    theta: float,
    alpha: float,
    *,
    w_init: np.ndarray | None = None,
    tol: float = 1e-13,
    max_iter: int = 400,
    damping: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1-sector temporary trade equilibrium for (w_hat, P_hat, omega_hat, pi_t)."""
    n = L_hat.size
    w_hat = np.ones(n, dtype=np.float64) if w_init is None else w_init.copy()
    total_Y0 = float(np.sum(Y0))

    for _ in range(max_iter):
        cost_ratio = (tau_hat * (w_hat[None, :] / A_hat[None, :])) ** (-theta)
        numer = pi0 * cost_ratio
        denom = np.sum(numer, axis=1)
        pi_t = numer / denom[:, None]

        inc_i = w_hat * L_hat * Y0
        demand_j = pi_t.T @ inc_i
        w_new = w_hat * ((demand_j / inc_i) ** (1.0 / (1.0 + theta)))
        w_new = w_new * (total_Y0 / float(np.sum(w_new * L_hat * Y0)))
        if float(np.max(np.abs(w_new - w_hat))) < tol:
            w_hat = w_new
            break
        w_hat = w_new

    cost_ratio = (tau_hat * (w_hat[None, :] / A_hat[None, :])) ** (-theta)
    numer = pi0 * cost_ratio
    denom = np.sum(numer, axis=1)
    pi_t = numer / denom[:, None]
    P_hat = denom ** (-1.0 / theta)
    omega_hat = (w_hat / P_hat) * (L_hat ** (-alpha))
    return w_hat, P_hat, omega_hat, pi_t


def _stationary_multisector_value_added(
    pi0: np.ndarray,
    gamma_io: np.ndarray,
    gamma_L: np.ndarray,
    alpha_c: np.ndarray,
    total_mass: float,
) -> np.ndarray:
    """Compute stationary baseline cell value added ``Y0_va[n, s]`` implied by ``(pi0, gamma_io, alpha_c)``.

    Under balanced trade at unit hats, gross output ``R0`` satisfies the
    column-stochastic Perron-Frobenius system ``K0 @ R0 = R0`` where
    ``K0[(j, s), (i, k)] = pi0[i, j, s] * (alpha_c[i, s] * gamma_L[i, k] + gamma_io[i, s, k])``.
    """
    n, _, s = pi0.shape
    ns = n * s
    # Build K0 of shape (N, S, N, S) -> (NS, NS)
    # pi0[i, j, s] -> transpose to (j, s, i, 1)
    pi_jsi = np.transpose(pi0, (1, 2, 0))[:, :, :, None]  # (j, s, i, 1)
    spend_isk = alpha_c[:, :, None] * gamma_L[:, None, :] + gamma_io  # (i, s, k)
    spend_jsik = np.transpose(spend_isk, (1, 0, 2))[None, :, :, :]  # (1, s, i, k)
    K0 = (pi_jsi * spend_jsik).reshape(ns, ns)
    # Power iteration on strictly positive shifted column-stochastic operator (0.9 * K0 + 0.1 * I)
    r_vec = np.full(ns, 1.0 / ns, dtype=np.float64)
    for _ in range(500):
        r_next = K0 @ r_vec
        s_norm = float(np.sum(r_next))
        if s_norm <= 0.0:
            break
        r_next /= s_norm
        if float(np.max(np.abs(r_next - r_vec))) < 1e-15:
            r_vec = r_next
            break
        r_vec = r_next
    R0 = np.maximum(r_vec.reshape(n, s), 1e-14)
    va0 = gamma_L * R0
    va0 *= total_mass / float(np.sum(va0))
    return va0


def _solve_within_period_multisector_trade_path(
    L_cell_path: np.ndarray,
    L0_cell: np.ndarray,
    A_path: np.ndarray,
    tau_path: np.ndarray,
    pi0: np.ndarray,
    Y0_va: np.ndarray,
    gamma_io: np.ndarray,
    gamma_L: np.ndarray,
    alpha_c: np.ndarray,
    theta_s: np.ndarray,
    congestion_alpha: float,
    *,
    w_init: np.ndarray | None = None,
    P_init: np.ndarray | None = None,
    tol: float = 1e-13,
    max_iter: int = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched $T$-period $S$-sector IO temporary trade equilibrium (Caliendo–Dvorkin–Parro 2019)."""
    t_len, n, s = L_cell_path.shape
    ns = n * s
    L_hat = L_cell_path / L0_cell[None, :, :]
    L_reg = np.sum(L_cell_path, axis=2)
    L0_reg = np.sum(L0_cell, axis=1)
    L_reg_hat = L_reg / L0_reg[None, :]

    w_hat = np.ones((t_len, n, s), dtype=np.float64) if w_init is None else w_init.copy()
    P_sec = np.ones((t_len, n, s), dtype=np.float64) if P_init is None else P_init.copy()
    total_va0 = float(np.sum(Y0_va))
    eye_ns_batch = np.eye(ns, dtype=np.float64)[None, :, :]
    has_io = bool(np.any(gamma_io > 0.0))

    gamma_L_b = gamma_L[None, :, :]
    gamma_io_b = gamma_io[None, :, :, :]
    pi0_b = pi0[None, :, :, :]
    neg_theta_4d = -theta_s[None, None, None, :]
    neg_inv_theta_3d = -1.0 / theta_s[None, None, :]
    Y0_va_b = Y0_va[None, :, :]
    alpha_c_b = alpha_c[None, :, :]
    gio_sik_5d = np.transpose(gamma_io, (1, 0, 2))[None, None, :, :, :] if has_io else None
    step_exponents = (1.0 / (1.0 + theta_s))[None, None, :]

    def _price_step(
        w_cur: np.ndarray, P_cur: np.ndarray, steps: int = 2
    ) -> tuple[np.ndarray, np.ndarray, float]:
        P_work = P_cur
        log_w = np.log(np.maximum(w_cur, 1e-300))
        p_diff = 0.0
        n_steps = steps if has_io else 1
        for _ in range(n_steps):
            if has_io:
                log_P = np.log(np.maximum(P_work, 1e-300))
                io_term = np.sum(gamma_io_b * log_P[:, :, :, None], axis=2)
                c_hat = np.exp(gamma_L_b * log_w + io_term)
            else:
                c_hat = np.exp(gamma_L_b * log_w)
            unit_deliv = tau_path * (c_hat[:, None, :, :] / A_path[:, None, :, :])
            numer = pi0_b * (unit_deliv ** neg_theta_4d)
            denom = np.sum(numer, axis=2)
            P_next = denom ** neg_inv_theta_3d
            p_diff = float(np.max(np.abs(P_next - P_work)))
            P_work = P_next
            if not has_io or p_diff < 1e-14:
                break
        if has_io:
            log_P = np.log(np.maximum(P_work, 1e-300))
            c_hat = np.exp(gamma_L_b * log_w + np.sum(gamma_io_b * log_P[:, :, :, None], axis=2))
        else:
            c_hat = np.exp(gamma_L_b * log_w)
        unit_deliv = tau_path * (c_hat[:, None, :, :] / A_path[:, None, :, :])
        numer = pi0_b * (unit_deliv ** neg_theta_4d)
        denom = np.sum(numer, axis=2)
        pi_cur = numer / denom[:, :, None, :]
        return P_work, pi_cur, p_diff

    pi_t = np.repeat(pi0_b, t_len, axis=0)
    R_t = np.repeat((Y0_va / gamma_L)[None, :, :], t_len, axis=0)

    for _ in range(max_iter):
        P_sec, pi_t, p_diff = _price_step(w_hat, P_sec, steps=3)
        va_cell = w_hat * L_hat * Y0_va_b
        inc_reg = np.sum(va_cell, axis=2)
        final_exp = alpha_c_b * inc_reg[:, :, None]
        D_vec = np.sum(pi_t * final_exp[:, :, None, :], axis=1).reshape(t_len, ns)
        if has_io and gio_sik_5d is not None:
            pi_jsi = np.transpose(pi_t, (0, 2, 3, 1))[:, :, :, :, None]
            M_mat = (pi_jsi * gio_sik_5d).reshape(t_len, ns, ns)
            R_t = np.linalg.solve(eye_ns_batch - M_mat, D_vec[:, :, None])[:, :, 0].reshape(
                t_len, n, s
            )
        else:
            R_t = D_vec.reshape(t_len, n, s)

        va_demand = np.maximum(gamma_L_b * R_t, 1e-300)
        w_new = w_hat * ((va_demand / np.maximum(va_cell, 1e-300)) ** step_exponents)
        w_new *= total_va0 / np.sum(w_new * L_hat * Y0_va_b, axis=(1, 2), keepdims=True)
        if float(np.max(np.abs(w_new - w_hat))) < tol and p_diff < tol:
            w_hat = w_new
            break
        w_hat = w_new

    P_sec, pi_t, _ = _price_step(w_hat, P_sec, steps=20)
    va_cell = w_hat * L_hat * Y0_va_b
    inc_reg = np.sum(va_cell, axis=2)
    final_exp = alpha_c_b * inc_reg[:, :, None]
    D_vec = np.sum(pi_t * final_exp[:, :, None, :], axis=1).reshape(t_len, ns)
    if has_io and gio_sik_5d is not None:
        pi_jsi = np.transpose(pi_t, (0, 2, 3, 1))[:, :, :, :, None]
        R_t = np.linalg.solve(
            eye_ns_batch - (pi_jsi * gio_sik_5d).reshape(t_len, ns, ns), D_vec[:, :, None]
        )[:, :, 0].reshape(t_len, n, s)
    else:
        R_t = D_vec.reshape(t_len, n, s)

    P_reg = np.exp(np.sum(alpha_c_b * np.log(np.maximum(P_sec, 1e-300)), axis=2))
    omega_hat = (w_hat / P_reg[:, :, None]) * ((L_reg_hat ** (-congestion_alpha))[:, :, None])
    return w_hat, P_sec, P_reg, omega_hat, pi_t, R_t


def _solve_within_period_multisector_trade(
    L_cell: np.ndarray,
    L0_cell: np.ndarray,
    A_hat: np.ndarray,
    tau_hat: np.ndarray,
    pi0: np.ndarray,
    Y0_va: np.ndarray,
    gamma_io: np.ndarray,
    gamma_L: np.ndarray,
    alpha_c: np.ndarray,
    theta_s: np.ndarray,
    congestion_alpha: float,
    *,
    w_init: np.ndarray | None = None,
    P_init: np.ndarray | None = None,
    tol: float = 1e-13,
    max_iter: int = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-period $S$-sector IO temporary trade equilibrium wrapper."""
    w_b, Ps_b, Pr_b, om_b, pi_b, R_b = _solve_within_period_multisector_trade_path(
        L_cell[None, :, :],
        L0_cell,
        A_hat[None, :, :],
        tau_hat[None, :, :, :],
        pi0,
        Y0_va,
        gamma_io,
        gamma_L,
        alpha_c,
        theta_s,
        congestion_alpha,
        w_init=None if w_init is None else w_init[None, :, :],
        P_init=None if P_init is None else P_init[None, :, :],
        tol=tol,
        max_iter=max_iter,
    )
    return w_b[0], Ps_b[0], Pr_b[0], om_b[0], pi_b[0], R_b[0]


def _solve_multisector_dynamic_spatial_hat(
    model: DynamicSpatialHatModel,
    *,
    horizon: int,
    tfp_hat_path: np.ndarray | None,
    amenity_hat_path: np.ndarray | None,
    trade_cost_hat_path: np.ndarray | None,
    migration_cost_hat_path: np.ndarray | None,
    tol: float,
    max_iter: int,
    damping: float,
) -> DynamicSpatialHatResult:
    L0_raw = np.asarray(model.initial_population, dtype=np.float64)
    pi0_raw = np.asarray(model.initial_trade_shares, dtype=np.float64)
    if L0_raw.ndim == 2:
        n, s = L0_raw.shape
        L0_cell = L0_raw.copy()
    else:
        n = L0_raw.size
        if pi0_raw.ndim == 3:
            s = int(pi0_raw.shape[2])
        elif model.io_matrix is not None:
            s = int(np.asarray(model.io_matrix).shape[-1])
        elif model.sector_names is not None:
            s = len(model.sector_names)
        elif model.final_consumption_shares is not None:
            s = int(np.asarray(model.final_consumption_shares).shape[-1])
        else:
            s = int(np.asarray(model.trade_elasticity).size)
        L0_cell = np.repeat((L0_raw / s)[:, None], s, axis=1)

    ns = n * s
    pi0 = np.repeat(pi0_raw[:, :, None], s, axis=2) if pi0_raw.ndim == 2 else pi0_raw.copy()
    mu0_raw = np.asarray(model.initial_migration_shares, dtype=np.float64)
    if mu0_raw.shape == (ns, ns):
        mu0 = mu0_raw.copy()
    elif mu0_raw.shape == (n, s, n, s):
        mu0 = mu0_raw.reshape(ns, ns).copy()
    else:
        mu0 = np.asarray(np.kron(mu0_raw, np.eye(s, dtype=np.float64)), dtype=np.float64)

    theta_raw = np.asarray(model.trade_elasticity, dtype=np.float64)
    theta_s = np.full(s, float(theta_raw), dtype=np.float64) if theta_raw.ndim == 0 else theta_raw.copy()

    if model.io_matrix is None:
        gamma_io = np.zeros((n, s, s), dtype=np.float64)
    else:
        io_arr = np.asarray(model.io_matrix, dtype=np.float64)
        gamma_io = np.repeat(io_arr[None, :, :], n, axis=0) if io_arr.ndim == 2 else io_arr.copy()
    gamma_L = 1.0 - np.sum(gamma_io, axis=1)  # (N, S)

    if model.final_consumption_shares is None:
        alpha_c = np.full((n, s), 1.0 / s, dtype=np.float64)
    else:
        fc_arr = np.asarray(model.final_consumption_shares, dtype=np.float64)
        alpha_c = np.repeat(fc_arr[None, :], n, axis=0) if fc_arr.ndim == 1 else fc_arr.copy()

    if model.initial_wages is None:
        Y0_va = _stationary_multisector_value_added(
            pi0, gamma_io, gamma_L, alpha_c, float(np.sum(L0_cell))
        )
    else:
        w0_arr = np.asarray(model.initial_wages, dtype=np.float64)
        w0_cell = np.repeat(w0_arr[:, None], s, axis=1) if w0_arr.shape == (n,) else w0_arr.reshape(n, s)
        Y0_va = w0_cell * L0_cell

    reg_names = (
        tuple(model.region_names)
        if model.region_names is not None
        else tuple(f"Region_{i + 1}" for i in range(n))
    )
    sec_names = (
        tuple(model.sector_names)
        if model.sector_names is not None
        else tuple(f"Sector_{k + 1}" for k in range(s))
    )

    def _expand_cell_path(arr: np.ndarray | None) -> np.ndarray:
        out = np.ones((horizon, n, s), dtype=np.float64)
        if arr is None:
            return out
        a = np.asarray(arr, dtype=np.float64)
        if a.shape == (n,):
            out[:] = a[None, :, None]
        elif a.shape == (n, s):
            out[:] = a[None, :, :]
        elif a.ndim == 2 and a.shape[1] == n:
            tc = min(horizon, a.shape[0])
            out[:tc] = a[:tc, :, None]
            if tc < horizon:
                out[tc:] = a[tc - 1, :, None]
        elif a.ndim == 3 and a.shape[1:] == (n, s):
            tc = min(horizon, a.shape[0])
            out[:tc] = a[:tc]
            if tc < horizon:
                out[tc:] = a[tc - 1]
        else:
            raise ValueError(f"Cell path must have shape ({n},), ({n}, {s}), (T, {n}), or (T, {n}, {s}).")
        return out

    def _expand_tau_path(arr: np.ndarray | None) -> np.ndarray:
        out = np.ones((horizon, n, n, s), dtype=np.float64)
        if arr is None:
            return out
        a = np.asarray(arr, dtype=np.float64)
        if a.shape == (n, n):
            out[:] = a[None, :, :, None]
        elif a.shape == (n, n, s):
            out[:] = a[None, :, :, :]
        elif a.ndim == 3 and a.shape[1:] == (n, n):
            tc = min(horizon, a.shape[0])
            out[:tc] = a[:tc, :, :, None]
            if tc < horizon:
                out[tc:] = a[tc - 1, :, :, None]
        elif a.ndim == 4 and a.shape[1:] == (n, n, s):
            tc = min(horizon, a.shape[0])
            out[:tc] = a[:tc]
            if tc < horizon:
                out[tc:] = a[tc - 1]
        else:
            raise ValueError(
                f"trade_cost_hat_path must have shape ({n}, {n}), ({n}, {n}, {s}), (T, {n}, {n}), or (T, {n}, {n}, {s})."
            )
        return out

    def _expand_mig_path(arr: np.ndarray | None) -> np.ndarray:
        out = np.ones((horizon, ns, ns), dtype=np.float64)
        if arr is None:
            return out
        a = np.asarray(arr, dtype=np.float64)
        if a.shape == (ns, ns):
            out[:] = a[None, :, :]
        elif a.shape == (n, s, n, s):
            out[:] = a.reshape(ns, ns)[None, :, :]
        elif a.shape == (n, n):
            out[:] = np.repeat(np.repeat(a, s, axis=0), s, axis=1)[None, :, :]
        elif a.ndim == 3 and a.shape[1:] == (ns, ns):
            tc = min(horizon, a.shape[0])
            out[:tc] = a[:tc]
            if tc < horizon:
                out[tc:] = a[tc - 1]
        elif a.ndim == 5 and a.shape[1:] == (n, s, n, s):
            a_flat = a.reshape(a.shape[0], ns, ns)
            tc = min(horizon, a_flat.shape[0])
            out[:tc] = a_flat[:tc]
            if tc < horizon:
                out[tc:] = a_flat[tc - 1]
        elif a.ndim == 3 and a.shape[1:] == (n, n):
            a_rep = np.repeat(np.repeat(a, s, axis=1), s, axis=2)
            tc = min(horizon, a_rep.shape[0])
            out[:tc] = a_rep[:tc]
            if tc < horizon:
                out[tc:] = a_rep[tc - 1]
        else:
            raise ValueError(
                f"migration_cost_hat_path has incompatible shape {a.shape} for ({n} regions, {s} sectors)."
            )
        return out

    A_path = _expand_cell_path(tfp_hat_path)
    B_path = _expand_cell_path(amenity_hat_path)
    tau_path = _expand_tau_path(trade_cost_hat_path)
    m_path = _expand_mig_path(migration_cost_hat_path)

    nu = float(model.migration_dispersion)
    beta = float(model.beta)
    alpha_cong = float(model.congestion_alpha)

    L0_flat = L0_cell.reshape(ns)
    L_flat_path = np.repeat(L0_flat[None, :], horizon, axis=0)
    u_flat_path = np.ones((horizon, ns), dtype=np.float64)
    w_sec_path = np.ones((horizon, n, s), dtype=np.float64)
    P_sec_path = np.ones((horizon, n, s), dtype=np.float64)
    P_reg_path = np.ones((horizon, n), dtype=np.float64)
    omega_sec_path = np.ones((horizon, n, s), dtype=np.float64)
    pi_path = np.repeat(pi0[None, :, :, :], horizon, axis=0)
    mu_path = np.repeat(mu0[None, :, :], horizon, axis=0)
    R_path = np.ones((horizon, n, s), dtype=np.float64)

    converged = False
    max_bellman_res = 1.0
    it = 0
    eye_ns = np.eye(ns, dtype=np.float64)
    cur_damp = float(damping)
    max_damp = min(0.75, max(float(damping), 0.65))
    prev_du: np.ndarray | None = None
    prev_dL: np.ndarray | None = None

    for it in range(1, max_iter + 1):
        inner_tol = 1e-13 if it <= 1 else max(1e-13, min(1e-6, max_bellman_res * 1e-2))
        (
            w_sec_path,
            P_sec_path,
            P_reg_path,
            omega_sec_path,
            pi_path,
            R_path,
        ) = _solve_within_period_multisector_trade_path(
            L_flat_path.reshape(horizon, n, s),
            L0_cell,
            A_path,
            tau_path,
            pi0,
            Y0_va,
            gamma_io,
            gamma_L,
            alpha_c,
            theta_s,
            alpha_cong,
            tol=inner_tol,
            w_init=w_sec_path,
            P_init=P_sec_path,
        )

        B_flat = B_path.reshape(horizon, ns)
        omega_flat = omega_sec_path.reshape(horizon, ns)

        v_term = np.log(np.maximum(u_flat_path[-1], 1e-300))
        log_flow_term = (1.0 / nu) * np.log(np.maximum(B_flat[-1] * omega_flat[-1], 1e-300))
        m_term_pow = m_path[-1] ** (-1.0 / nu)
        for _ in range(30):
            bv = beta * v_term
            m_bv = float(np.max(bv))
            w_term = (mu0 * m_term_pow) * np.exp(bv - m_bv)[None, :]
            row_s = np.sum(w_term, axis=1)
            log_opt = m_bv + np.log(np.maximum(row_s, 1e-300))
            res_v = v_term - log_flow_term - log_opt
            if float(np.max(np.abs(res_v))) < 1e-14:
                break
            mu_term = w_term / row_s[:, None]
            step_v = np.linalg.solve(eye_ns - beta * mu_term, res_v)
            v_term = v_term - step_v
        u_term = np.exp(v_term)

        u_new = np.ones_like(u_flat_path)
        u_new[-1] = u_term
        for t in range(horizon - 1, -1, -1):
            u_next = u_new[t + 1] if t + 1 < horizon else u_term
            flow_t = (B_flat[t] * omega_flat[t]) ** (1.0 / nu)
            m_pow = m_path[t] ** (-1.0 / nu)
            weights_ik = mu0 * m_pow * ((u_next ** beta)[None, :])
            row_sum = np.sum(weights_ik, axis=1)
            mu_path[t] = weights_ik / row_sum[:, None]
            u_new[t] = flow_t * row_sum

        L_new = np.zeros_like(L_flat_path)
        L_new[0] = L0_flat
        for t in range(horizon - 1):
            L_new[t + 1] = mu_path[t].T @ L_new[t]

        du = u_new - u_flat_path
        dL = L_new - L_flat_path
        bellman_diff = float(np.max(np.abs(du) / np.maximum(np.abs(u_new), 1.0)))
        pop_diff = float(np.max(np.abs(dL) / L0_flat[None, :]))
        max_bellman_res = max(bellman_diff, pop_diff)

        if prev_du is not None and prev_dL is not None:
            if float(np.sum(du * prev_du)) >= 0.0 and float(np.sum(dL * prev_dL)) >= 0.0:
                cur_damp = min(max_damp, cur_damp * 1.12)
            else:
                cur_damp = max(float(damping) * 0.5, cur_damp * 0.55)
        prev_du = du
        prev_dL = dL

        u_flat_path = (1.0 - cur_damp) * u_flat_path + cur_damp * u_new
        L_flat_path = (1.0 - cur_damp) * L_flat_path + cur_damp * L_new

        if max_bellman_res < tol:
            u_flat_path = u_new
            L_flat_path = L_new
            (
                w_sec_path,
                P_sec_path,
                P_reg_path,
                omega_sec_path,
                pi_path,
                R_path,
            ) = _solve_within_period_multisector_trade_path(
                L_flat_path.reshape(horizon, n, s),
                L0_cell,
                A_path,
                tau_path,
                pi0,
                Y0_va,
                gamma_io,
                gamma_L,
                alpha_c,
                theta_s,
                alpha_cong,
                tol=1e-13,
                w_init=w_sec_path,
                P_init=P_sec_path,
            )
            converged = True
            break

    L_sec_path = L_flat_path.reshape(horizon, n, s)
    L_sec_hat_path = L_sec_path / L0_cell[None, :, :]
    u_sec_path = u_flat_path.reshape(horizon, n, s)
    sec_welfare_hat = u_sec_path[0] ** nu

    L_reg_path = np.sum(L_sec_path, axis=2)
    L0_reg = np.sum(L0_cell, axis=1)
    L_reg_hat_path = L_reg_path / L0_reg[None, :]
    cell_weights_t = L_sec_path / np.maximum(L_reg_path[:, :, None], 1e-300)
    cell_weights_0 = L0_cell / np.maximum(L0_reg[:, None], 1e-300)

    w_reg_hat_path = np.sum(cell_weights_t * w_sec_path, axis=2)
    omega_reg_hat_path = np.sum(cell_weights_t * omega_sec_path, axis=2)
    u_reg_hat_path = np.sum(cell_weights_t * u_sec_path, axis=2)
    reg_welfare_hat = np.sum(cell_weights_0 * sec_welfare_hat, axis=1)

    total_L0 = float(np.sum(L0_flat))
    pop_err = float(np.max(np.abs(np.sum(L_flat_path, axis=1) - total_L0)))
    stoch_err = float(np.max(np.abs(np.sum(mu_path, axis=2) - 1.0)))

    meta: dict[str, Any] = {
        "multisector": True,
        "n_regions": n,
        "n_sectors": s,
        "sector_names": sec_names,
        "io_matrix": gamma_io,
        "value_added_shares": gamma_L,
        "final_consumption_shares": alpha_c,
        "baseline_value_added": Y0_va,
        "sector_population_path": L_sec_path,
        "sector_population_hat_path": L_sec_hat_path,
        "sector_wage_hat_path": w_sec_path,
        "sector_price_hat_path": P_sec_path,
        "sector_real_wage_hat_path": omega_sec_path,
        "sector_value_hat_path": u_sec_path,
        "sector_welfare_hat": sec_welfare_hat,
        "gross_output_path": R_path,
    }

    return DynamicSpatialHatResult(
        region_names=reg_names,
        population_path=L_reg_path,
        population_hat_path=L_reg_hat_path,
        wage_hat_path=w_reg_hat_path,
        price_hat_path=P_reg_path,
        real_wage_hat_path=omega_reg_hat_path,
        value_hat_path=u_reg_hat_path,
        trade_shares_path=pi_path,
        migration_shares_path=mu_path,
        welfare_hat=reg_welfare_hat,
        converged=converged,
        iterations=it,
        max_bellman_residual=max_bellman_res,
        population_conservation_error=pop_err,
        migration_row_stochastic_error=stoch_err,
        metadata=meta,
    )


def solve_dynamic_spatial_hat(
    model: DynamicSpatialHatModel,
    *,
    horizon: int = 30,
    tfp_hat_path: np.ndarray | None = None,
    amenity_hat_path: np.ndarray | None = None,
    trade_cost_hat_path: np.ndarray | None = None,
    migration_cost_hat_path: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 200,
    damping: float = 0.3,
) -> DynamicSpatialHatResult:
    """Solve the dynamic spatial migration hat-algebra transition over ``horizon`` periods."""
    if horizon < 2:
        raise ValueError(f"horizon must be >= 2, got {horizon}")

    if model.is_multisector:
        return _solve_multisector_dynamic_spatial_hat(
            model,
            horizon=horizon,
            tfp_hat_path=tfp_hat_path,
            amenity_hat_path=amenity_hat_path,
            trade_cost_hat_path=trade_cost_hat_path,
            migration_cost_hat_path=migration_cost_hat_path,
            tol=tol,
            max_iter=max_iter,
            damping=damping,
        )

    L0 = np.asarray(model.initial_population, dtype=np.float64).reshape(-1)
    n = L0.size
    pi0 = np.asarray(model.initial_trade_shares, dtype=np.float64)
    mu0 = np.asarray(model.initial_migration_shares, dtype=np.float64)
    w0 = (
        np.ones(n, dtype=np.float64)
        if model.initial_wages is None
        else np.asarray(model.initial_wages, dtype=np.float64).reshape(n)
    )
    Y0 = w0 * L0
    names = (
        tuple(model.region_names)
        if model.region_names is not None
        else tuple(f"Region_{i + 1}" for i in range(n))
    )

    def _expand_path_2d(arr: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
        out = np.ones(shape, dtype=np.float64)
        if arr is None:
            return out
        a = np.asarray(arr, dtype=np.float64)
        if a.shape == shape[1:]:
            out[:] = a[None, ...]
            return out
        t_copy = min(horizon, a.shape[0])
        out[:t_copy] = a[:t_copy]
        if t_copy < horizon:
            out[t_copy:] = a[t_copy - 1]
        return out

    A_path = _expand_path_2d(tfp_hat_path, (horizon, n))
    B_path = _expand_path_2d(amenity_hat_path, (horizon, n))
    tau_path = _expand_path_2d(trade_cost_hat_path, (horizon, n, n))
    m_path = _expand_path_2d(migration_cost_hat_path, (horizon, n, n))

    theta = float(model.trade_elasticity)
    nu = float(model.migration_dispersion)
    beta = float(model.beta)
    alpha = float(model.congestion_alpha)

    L_path = np.repeat(L0[None, :], horizon, axis=0)
    u_path = np.ones((horizon, n), dtype=np.float64)
    w_hat_path = np.ones((horizon, n), dtype=np.float64)
    P_hat_path = np.ones((horizon, n), dtype=np.float64)
    omega_hat_path = np.ones((horizon, n), dtype=np.float64)
    pi_path = np.repeat(pi0[None, :, :], horizon, axis=0)
    mu_path = np.repeat(mu0[None, :, :], horizon, axis=0)

    converged = False
    max_bellman_res = 1.0
    it = 0

    for it in range(1, max_iter + 1):
        L_hat_curr = L_path / L0[None, :]
        for t in range(horizon):
            w_t, P_t, om_t, pi_t = _solve_within_period_trade(
                L_hat_curr[t],
                A_path[t],
                tau_path[t],
                pi0,
                Y0,
                theta,
                alpha,
                w_init=w_hat_path[t],
            )
            w_hat_path[t] = w_t
            P_hat_path[t] = P_t
            omega_hat_path[t] = om_t
            pi_path[t] = pi_t

        v_term = np.log(np.maximum(u_path[-1], 1e-300))
        log_flow_term = (1.0 / nu) * np.log(np.maximum(B_path[-1] * omega_hat_path[-1], 1e-300))
        m_term_pow = m_path[-1] ** (-1.0 / nu)
        eye_n = np.eye(n, dtype=np.float64)
        for _ in range(30):
            bv = beta * v_term
            m_bv = float(np.max(bv))
            w_term = (mu0 * m_term_pow) * np.exp(bv - m_bv)[None, :]
            row_s = np.sum(w_term, axis=1)
            log_opt = m_bv + np.log(np.maximum(row_s, 1e-300))
            res_v = v_term - log_flow_term - log_opt
            if float(np.max(np.abs(res_v))) < 1e-14:
                break
            mu_term = w_term / row_s[:, None]
            step_v = np.linalg.solve(eye_n - beta * mu_term, res_v)
            v_term = v_term - step_v
        u_term = np.exp(v_term)

        u_new = np.ones_like(u_path)
        u_new[-1] = u_term
        for t in range(horizon - 1, -1, -1):
            u_next = u_new[t + 1] if t + 1 < horizon else u_term
            flow_t = (B_path[t] * omega_hat_path[t]) ** (1.0 / nu)
            m_pow = m_path[t] ** (-1.0 / nu)
            weights_ik = mu0 * m_pow * ((u_next ** beta)[None, :])
            row_sum = np.sum(weights_ik, axis=1)
            mu_path[t] = weights_ik / row_sum[:, None]
            u_new[t] = flow_t * row_sum

        L_new = np.zeros_like(L_path)
        L_new[0] = L0
        for t in range(horizon - 1):
            L_new[t + 1] = mu_path[t].T @ L_new[t]

        bellman_diff = float(np.max(np.abs(u_new - u_path) / np.maximum(np.abs(u_new), 1.0)))
        pop_diff = float(np.max(np.abs(L_new - L_path) / L0[None, :]))
        max_bellman_res = max(bellman_diff, pop_diff)

        u_path = (1.0 - damping) * u_path + damping * u_new
        L_path = (1.0 - damping) * L_path + damping * L_new

        if max_bellman_res < tol:
            u_path = u_new
            L_path = L_new
            converged = True
            break

    L_hat_path = L_path / L0[None, :]
    total_L0 = float(np.sum(L0))
    pop_err = float(np.max(np.abs(np.sum(L_path, axis=1) - total_L0)))
    stoch_err = float(np.max(np.abs(np.sum(mu_path, axis=2) - 1.0)))
    welfare_hat = u_path[0] ** nu

    return DynamicSpatialHatResult(
        region_names=names,
        population_path=L_path,
        population_hat_path=L_hat_path,
        wage_hat_path=w_hat_path,
        price_hat_path=P_hat_path,
        real_wage_hat_path=omega_hat_path,
        value_hat_path=u_path,
        trade_shares_path=pi_path,
        migration_shares_path=mu_path,
        welfare_hat=welfare_hat,
        converged=converged,
        iterations=it,
        max_bellman_residual=max_bellman_res,
        population_conservation_error=pop_err,
        migration_row_stochastic_error=stoch_err,
    )
