"""Markov-Switching DSGE (MS-DSGE / Regime-Switching Perturbation).

Implements the first-order Minimal State Variable (MSV) perturbation solution
for Markov-switching rational expectations (MSRE) DSGE models following:
- Foerster, Rubio-Ramírez, Waggoner & Zha (2016), "Perturbation Methods for
  Markov-Switching DSGE Models", Quantitative Economics 7(2), 637-669.
- Farmer, Waggoner & Zha (2011), "Minimal State Variable Solutions to
  Markov-Switching Rational Expectations Models", Journal of Economic Dynamics
  and Control 35(12), 2150-2170.
- Farmer, Waggoner & Zha (2009), "Understanding Markov-switching rational
  expectations models", Journal of Economic Theory 144(5), 1849-1867, and
  Cho (2021), "Determinacy and classification of Markov-switching rational
  expectations models", Journal of Economic Dynamics and Control 127, 104115,
  for the uniqueness check.
- Costa, Fragoso & Marques (2005), "Discrete-Time Markov Jump Linear Systems",
  Springer Probability and Its Applications.
- Davig & Leeper (2007), "Generalizing the Taylor Principle", American
  Economic Review 97(3), 607-635.
- Leeper (1991), "Equilibria under 'Active' and 'Passive' Monetary and Fiscal
  Policies", Journal of Monetary Economics 27(1), 129-147.

Model representation:
    A(s_t) E_t [y_{t+1}] + B(s_t) y_t + C(s_t) y_{t-1} + K(s_t) + D(s_t) eps_t = 0
where s_t in {1, ..., S} is governed by a Markov transition matrix P = [p_ij],
with p_ij = Pr(s_{t+1} = j | s_t = i).

Minimal State Variable (MSV) decision rules:
    y_t = c(s_t) + T(s_t) y_{t-1} + R(s_t) eps_t
satisfying the coupled quadratic matrix equations:
    A_i (sum_{j=1}^S p_{ij} T_j) T_i + B_i T_i + C_i = 0
    R_i = - [A_i (sum_{j=1}^S p_{ij} T_j) + B_i]^{-1} D_i
    (A_i sum_{j=1}^S p_{ij} T_j + B_i) c_i + A_i sum_{j=1}^S p_{ij} c_j + K_i = 0
"""

from __future__ import annotations

import copy
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg

from puremacro._linalg import markov_stationary_gth
from puremacro.dsge._parser import ParsedModelDAG, parse_mod_to_dag


# ==============================================================================
# Presentation & Result Data Structure
# ==============================================================================

_DETERMINACY_TEXT = {
    "determinate": "determinate, the only mean-square-stable solution",
    "indeterminate": "INDETERMINATE, one of several mean-square-stable solutions",
    "no stable solution": "NO mean-square-stable solution exists",
    "not verified": "uniqueness not verified",
}

class _RegimeDict(dict):
    """Dictionary holding regime matrices indexed primarily by regime index (0..S-1).

    Also supports regime name lookup (e.g. dict['Hawkish']) transparently while keeping
    len(dict) == S, dict.keys() == [0..S-1], and direct integer indexing.
    """

    def __init__(self, items: dict[int, np.ndarray], regime_names: Sequence[str] | None = None):
        super().__init__(items)
        self._name_to_idx: dict[str, int] = {}
        if regime_names:
            for idx, name in enumerate(regime_names):
                self._name_to_idx[str(name)] = idx

    def __getitem__(self, key: Any) -> np.ndarray:
        if super().__contains__(key):
            return super().__getitem__(key)
        if isinstance(key, str) and key in self._name_to_idx:
            return super().__getitem__(self._name_to_idx[key])
        try:
            k_int = int(key)
            if super().__contains__(k_int):
                return super().__getitem__(k_int)
        except (ValueError, TypeError, Exception):
            pass
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        if isinstance(key, str) and key in self._name_to_idx:
            return True
        try:
            k_int = int(key)  # type: ignore
            if super().__contains__(k_int):
                return True
        except (ValueError, TypeError, Exception):
            pass
        return False

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


@dataclass(frozen=True)
class MSDSGEResult:
    """Frozen dataclass containing Markov-Switching DSGE equilibrium solutions.

    Attributes
    ----------
    T : dict[int | str, np.ndarray]
        Regime-dependent state transition matrices T(s_t).
    R : dict[int | str, np.ndarray]
        Regime-dependent shock loading matrices R(s_t).
    c : dict[int | str, np.ndarray]
        Regime-dependent intercept vectors c(s_t).
    transition_matrix : np.ndarray
        S x S Markov transition probability matrix P = [p_ij].
    ergodic_distribution : pd.Series
        Stationary distribution pi_infty satisfying pi_infty P = pi_infty.
    ergodic_mean : pd.Series
        Unconditional ergodic mean state vector bar{y}.
    ergodic_cov : pd.DataFrame
        Unconditional ergodic covariance matrix Var(y), including the part that
        comes from switching intercepts c(s_t). NaN when the solution is not
        mean-square stable.
    variables : tuple[str, ...]
        Names of endogenous variables.
    shocks : tuple[str, ...]
        Names of exogenous shocks.
    regime_names : tuple[str, ...]
        Labels for discrete Markov regimes.
    converged : bool
        Whether the coupled quadratic solver converged.
    iterations : int
        Number of iterations executed by the solver.
    diff : float
        Final solver residual norm ||F(T)||_infty (absolute, in the units of
        the structural equations).
    relative_residual : float
        Componentwise backward error of the returned ``T`` over the residual
        entries that miss the absolute tolerance: the largest ratio
        ``|F_i(T)| / W_i(T)`` over regimes and entries with ``|F_i| > tol``,
        where ``F_i(T) = (A_i sum_k p_ik T_k + B_i) T_i + C_i`` and
        ``W_i(T) = |A_i| (sum_k p_ik |T_k|) |T_i| + |B_i| |T_i| + |C_i|``
        are the magnitudes of the terms that cancel in each entry. It is the
        smallest ``rtol`` under which the entrywise gate of
        :func:`solve_ms_dsge` accepts ``T``, so ``converged`` equals
        ``relative_residual <= rtol`` (0.0 when every entry already meets
        ``tol``, i.e. when the 4.3.0 absolute gate alone certifies the
        solve). The ratio does not change when an equation (row) or a
        variable (column) is rescaled, so a value of a few machine epsilons
        means the entries above ``tol`` are floating-point noise relative to
        the terms that cancel in them. ``nan`` when not computed.
    mean_square_stable : bool
        Whether the MSRE system is Mean-Square Stable (MSS), rho(M_2) < 1.
    spectral_radius_mss : float
        Spectral radius rho(M_2) of the second-moment operator M_2.
    spectral_radius_mean : float
        Spectral radius rho(M_1) of the first-moment operator M_1.
    solver_method : str
        Algorithm utilized ('newton' or 'functional_iteration').
    determinacy : str
        How many mean-square-stable solutions the model has, as far as the
        returned one settles it:

        * ``"determinate"``: this is the only one;
        * ``"indeterminate"``: there are several, so the returned rules are one
          choice among them (``solve_ms_dsge`` also warns);
        * ``"no stable solution"``: none exists;
        * ``"not verified"``: undecided, because the solver did not converge, the
          returned solution is not mean-square stable and another one could be, or
          a spectral radius is within 1e-8 of one.
    spectral_radius_forward : float
        Spectral radius behind that verdict, of the second-moment operator of
        ``w_t = F(s_t) E_t w_{t+1}`` with
        ``F_i = -(A_i sum_j p_ij T_j + B_i)^{-1} A_i``: solutions other than the
        returned one exist when it exceeds one.

        Both refer to mean-square stability. A model with several mean-square
        stable solutions can still have a unique bounded one, the concept of
        Davig and Leeper (2007).
    shock_cov : np.ndarray or None
        Innovation covariance behind ``ergodic_cov``; :meth:`simulate` draws
        from it by default.
    M1 : np.ndarray
        Sn x Sn first-moment operator matrix M_1.
    M2 : np.ndarray
        Sn^2 x Sn^2 second-moment operator matrix M_2.
    """

    T: dict[int | str, np.ndarray]
    R: dict[int | str, np.ndarray]
    c: dict[int | str, np.ndarray]
    transition_matrix: np.ndarray
    ergodic_distribution: pd.Series
    ergodic_mean: pd.Series
    ergodic_cov: pd.DataFrame
    variables: tuple[str, ...]
    shocks: tuple[str, ...]
    regime_names: tuple[str, ...]
    converged: bool
    iterations: int
    diff: float
    mean_square_stable: bool
    spectral_radius_mss: float
    spectral_radius_mean: float
    solver_method: str
    M1: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    M2: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    relative_residual: float = float("nan")
    determinacy: str = "not verified"
    spectral_radius_forward: float = float("nan")
    shock_cov: np.ndarray | None = None

    @property
    def is_determinate(self) -> bool:
        """True when the solution was shown to be the only mean-square-stable one."""
        return self.determinacy == "determinate"

    def _resolve_regime_idx(self, regime: int | str) -> int:
        """Resolve integer index from regime name or integer."""
        if isinstance(regime, int):
            if 0 <= regime < len(self.regime_names):
                return regime
            raise IndexError(f"Regime index {regime} out of bounds for {len(self.regime_names)} regimes.")
        if str(regime) in self.regime_names:
            return self.regime_names.index(str(regime))
        # Check if regime is integer formatted as string
        try:
            r_int = int(regime)
            if 0 <= r_int < len(self.regime_names):
                return r_int
        except ValueError:
            pass
        raise KeyError(f"Regime '{regime}' not found in declared regime names: {self.regime_names}")

    def _resolve_regime_name(self, regime: int | str) -> str:
        """Resolve canonical string name from regime."""
        idx = self._resolve_regime_idx(regime)
        return self.regime_names[idx]

    def _resolve_shock_vector(self, shock: str | int | np.ndarray | None) -> np.ndarray:
        """Resolve innovation shock vector."""
        n_shk = len(self.shocks)
        eps = np.zeros(n_shk)
        if shock is None:
            if n_shk > 0:
                eps[0] = 1.0
            return eps
        if isinstance(shock, (np.ndarray, list, tuple)):
            arr = np.asarray(shock, dtype=float).ravel()
            if arr.shape[0] != n_shk:
                raise ValueError(f"Shock vector shape {arr.shape} does not match {n_shk} shocks.")
            return arr
        if isinstance(shock, int):
            if 0 <= shock < n_shk:
                eps[shock] = 1.0
                return eps
            raise IndexError(f"Shock index {shock} out of bounds for {n_shk} shocks.")
        if str(shock) in self.shocks:
            idx = self.shocks.index(str(shock))
            eps[idx] = 1.0
            return eps
        raise KeyError(f"Shock '{shock}' not found in declared shocks: {self.shocks}")

    def irf(
        self,
        regime: int | str,
        shock: str | int | np.ndarray | None = None,
        horizon: int = 20,
    ) -> pd.DataFrame:
        """Compute regime-conditional impulse response function (counterfactual).

        Evaluates the counterfactual trajectory under the assumption that the
        economy remains in the specified regime indefinitely:
            y_0 = R(s) eps
            y_h = T(s)^h R(s) eps = T(s) y_{h-1}

        Parameters
        ----------
        regime : int or str
            Regime index or regime name.
        shock : str, int, array-like, or None, default None
            Shock name or index for a unit impulse, or full innovation vector.
            If None, defaults to the first declared shock.
        horizon : int, default 20
            Number of periods ahead to compute responses.

        Returns
        -------
        pd.DataFrame
            Impulse responses indexed by horizon h = 0, ..., horizon.
        """
        r_idx = self._resolve_regime_idx(regime)
        eps = self._resolve_shock_vector(shock)
        T_s = self.T[r_idx]
        R_s = self.R[r_idx]

        n_vars = len(self.variables)
        irf_mat = np.zeros((horizon + 1, n_vars))
        y = R_s @ eps
        irf_mat[0, :] = y
        for h in range(1, horizon + 1):
            y = T_s @ y
            irf_mat[h, :] = y

        return pd.DataFrame(irf_mat, index=pd.RangeIndex(0, horizon + 1, name="horizon"), columns=list(self.variables))

    def girf(
        self,
        initial_regime: int | str,
        shock: str | int | np.ndarray | None = None,
        horizon: int = 20,
    ) -> pd.DataFrame:
        """Compute exact closed-form Generalized Impulse Response Function (GIRF).

        Accounts for all future stochastic regime transition paths via the
        first-moment operator M_1 = diag(T_1, ..., T_S) (P^T (x) I_n):
            GIRF_h = (1_S^T (x) I_n) M_1^h z_0
        where z_0 in R^{Sn} contains R(s_0) eps at block s_0 and 0 elsewhere.
        Evaluates analytically in < 1 ms without Monte Carlo sampling noise.

        Parameters
        ----------
        initial_regime : int or str
            Initial regime at date 0 when the innovation hits.
        shock : str, int, array-like, or None, default None
            Shock name or index for a unit impulse, or full innovation vector.
        horizon : int, default 20
            Number of periods ahead to compute responses.

        Returns
        -------
        pd.DataFrame
            Generalized impulse responses indexed by horizon h = 0, ..., horizon.
        """
        s0 = self._resolve_regime_idx(initial_regime)
        eps = self._resolve_shock_vector(shock)
        S = len(self.regime_names)
        n = len(self.variables)

        # Initial shock response in initial regime
        y0 = self.R[s0] @ eps

        # Stacked state vector in R^{Sn}
        z = np.zeros(S * n)
        z[s0 * n : (s0 + 1) * n] = y0

        girf_mat = np.zeros((horizon + 1, n))
        girf_mat[0, :] = y0

        M1 = self.M1
        if M1.shape != (S * n, S * n):
            # Fallback assemble M1 if not pre-assembled
            blk_T = np.zeros((S * n, S * n))
            for i in range(S):
                blk_T[i * n : (i + 1) * n, i * n : (i + 1) * n] = self.T[i]
            M1 = blk_T @ np.kron(self.transition_matrix.T, np.eye(n))

        for h in range(1, horizon + 1):
            z = M1 @ z
            # Sum across all regimes: (1_S^T (x) I_n) z
            total_y = np.zeros(n)
            for j in range(S):
                total_y += z[j * n : (j + 1) * n]
            girf_mat[h, :] = total_y

        return pd.DataFrame(girf_mat, index=pd.RangeIndex(0, horizon + 1, name="horizon"), columns=list(self.variables))

    def simulate(
        self,
        periods: int = 100,
        initial_regime: int | str = 0,
        seed: int | None = None,
        shock_cov: np.ndarray | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Simulate stochastic paths of the Markov-Switching DSGE system.

        Parameters
        ----------
        periods : int, default 100
            Number of periods to simulate.
        initial_regime : int or str, default 0
            Initial regime at t = 0.
        seed : int or None, default None
            Random seed for reproducibility.
        shock_cov : np.ndarray or None, default None
            Innovation covariance matrix Sigma_eps. Defaults to the one the
            model was solved with (``self.shock_cov``), so that the sample has
            the reported ergodic moments; pass ``np.eye(k)`` for unit shocks.

        Returns
        -------
        sim_df : pd.DataFrame
            Simulated endogenous variable trajectories.
        regimes : np.ndarray
            Simulated discrete regime trajectory of length periods.
        """
        rng = np.random.default_rng(seed)
        S = len(self.regime_names)
        n = len(self.variables)
        n_shk = len(self.shocks)
        s_curr = self._resolve_regime_idx(initial_regime)

        if shock_cov is None:
            shock_cov = self.shock_cov if self.shock_cov is not None else np.eye(n_shk)

        regimes = np.zeros(periods, dtype=int)
        y_mat = np.zeros((periods, n))

        # Date 0
        eps_0 = rng.multivariate_normal(np.zeros(n_shk), shock_cov)
        y_curr = self.c[s_curr] + self.R[s_curr] @ eps_0
        y_mat[0, :] = y_curr
        regimes[0] = s_curr

        P = self.transition_matrix
        for t in range(1, periods):
            # Markov transition
            probs = np.clip(P[s_curr, :], 0.0, 1.0)
            probs /= probs.sum()
            s_curr = int(rng.choice(S, p=probs))
            regimes[t] = s_curr

            eps_t = rng.multivariate_normal(np.zeros(n_shk), shock_cov)
            y_curr = self.c[s_curr] + self.T[s_curr] @ y_curr + self.R[s_curr] @ eps_t
            y_mat[t, :] = y_curr

        df_sim = pd.DataFrame(y_mat, index=pd.RangeIndex(0, periods, name="period"), columns=list(self.variables))
        return df_sim, regimes

    def to_frame(self) -> pd.DataFrame:
        """Construct a summary DataFrame of regime properties and stability."""
        data = []
        for name in self.regime_names:
            ti = self.T[name]
            rho_ti = float(np.max(np.abs(np.linalg.eigvals(ti)))) if ti.size > 0 else 0.0
            prob = float(self.ergodic_distribution.get(name, 0.0))
            data.append({
                "Regime": name,
                "Ergodic Probability": prob,
                "Spectral Radius T(s)": rho_ti,
                "Mean Stable": bool(self.spectral_radius_mean < 1.0),
                "Mean-Square Stable": bool(self.mean_square_stable),
            })
        return pd.DataFrame(data)

    def summary(self, as_dataframe: bool = False) -> str | pd.DataFrame:
        """Render publication-grade summary of MS-DSGE equilibrium solution."""
        if as_dataframe:
            return self.to_frame()

        lines = [
            "=" * 78,
            "MARKOV-SWITCHING DSGE EQUILIBRIUM (FOERSTER ET AL. 2016)",
            "=" * 78,
            f"Number of Regimes  : {len(self.regime_names)} ({', '.join(self.regime_names)})",
            f"Endogenous Vars (n): {len(self.variables)} ({', '.join(self.variables)})",
            f"Exogenous Shocks   : {len(self.shocks)} ({', '.join(self.shocks)})",
            f"Solver Algorithm   : {self.solver_method.capitalize()} "
            f"({'converged' if self.converged else 'DID NOT CONVERGE'} in {self.iterations} iter, "
            f"residual diff={self.diff:.2e}, relative={self.relative_residual:.2e})",
            "",
            "STABILITY DIAGNOSTICS:",
            f"  First-Moment Stability (Mean)      : {'PASS' if self.spectral_radius_mean < 1.0 else 'FAIL'} "
            f"(rho(M1) = {self.spectral_radius_mean:.6f} {'<' if self.spectral_radius_mean < 1.0 else '>='} 1.0)",
            f"  Second-Moment Stability (MSS)      : {'PASS' if self.mean_square_stable else 'FAIL'} "
            f"(rho(M2) = {self.spectral_radius_mss:.6f} {'<' if self.mean_square_stable else '>='} 1.0)",
            f"  Mean-Square Stable (MSS)           : {self.mean_square_stable}",
            f"  Uniqueness                         : {_DETERMINACY_TEXT.get(self.determinacy, self.determinacy)} "
            f"(rho(forward) = {self.spectral_radius_forward:.6f})",
            "",
            "ERGODIC REGIME DISTRIBUTION:",
        ]
        for name in self.regime_names:
            prob = float(self.ergodic_distribution.get(name, 0.0))
            lines.append(f"  {name:<18}: {prob:.6f}")

        lines.extend([
            "",
            "TRANSITION PROBABILITY MATRIX:",
            np.array2string(self.transition_matrix, precision=4, suppress_small=True, prefix="  "),
            "",
            "REGIME DYNAMICS (Spectral Radius of T(s)):",
        ])
        for name in self.regime_names:
            ti = self.T[name]
            rho_ti = float(np.max(np.abs(np.linalg.eigvals(ti)))) if ti.size > 0 else 0.0
            status = "stable in isolation" if rho_ti < 1.0 else "locally explosive/indeterminate in isolation"
            lines.append(f"  {name:<18}: rho(T) = {rho_ti:.6f} ({status})")

        lines.extend([
            "",
            "ERGODIC UNCONDITIONAL MOMENTS:",
            f"  {'Variable':<16} {'Mean':<14} {'Std. Dev.':<14}",
            "  " + "-" * 44,
        ])
        for v in self.variables:
            m_val = float(self.ergodic_mean.get(v, np.nan))
            var_val = float(self.ergodic_cov.loc[v, v]) if v in self.ergodic_cov.index else np.nan
            sd_val = np.sqrt(max(0.0, var_val)) if not np.isnan(var_val) else np.nan
            lines.append(f"  {v:<16} {m_val:<14.6f} {sd_val:<14.6f}")

        lines.append("=" * 78)
        return "\n".join(lines)

    def plot(
        self,
        regime: int | str | None = None,
        girf: bool = True,
        horizon: int = 20,
        shock: str | int | None = None,
        figsize: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot Generalized or Regime-Conditional Impulse Response Functions.

        Parameters
        ----------
        regime : int, str, or None, default None
            Specific regime to display. If None, overlays all regimes.
        girf : bool, default True
            If True, plots Generalized IRFs (GIRF). If False, plots regime-conditional IRFs.
        horizon : int, default 20
            Horizon in quarters / periods.
        shock : str, int, or None, default None
            Shock name or index. Defaults to first shock.
        figsize : tuple of float, optional
            Figure size in inches.

        Returns
        -------
        fig, axes : matplotlib.figure.Figure, np.ndarray
        """
        import matplotlib.pyplot as plt

        shock_name = shock if shock is not None else (self.shocks[0] if self.shocks else "shock_0")
        if isinstance(shock_name, int):
            shock_name = self.shocks[shock_name] if 0 <= shock_name < len(self.shocks) else f"shock_{shock_name}"

        n_vars = len(self.variables)
        n_cols = min(3, n_vars) if n_vars > 0 else 1
        n_rows = int(np.ceil(n_vars / n_cols)) if n_vars > 0 else 1

        if figsize is None:
            figsize = (4.0 * n_cols, 3.0 * n_rows)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
        axes_flat = axes.flatten()

        mode_str = "GIRF" if girf else "Regime-Conditional IRF"

        for idx, var in enumerate(self.variables):
            ax_i = axes_flat[idx]
            if regime is not None:
                r_name = self._resolve_regime_name(regime)
                df = self.girf(regime, shock=shock, horizon=horizon) if girf else self.irf(regime, shock=shock, horizon=horizon)
                ax_i.plot(df.index, df[var], label=f"{mode_str} ({r_name})", linewidth=2.0)
            else:
                for r_idx, r_name in enumerate(self.regime_names):
                    df = self.girf(r_idx, shock=shock, horizon=horizon) if girf else self.irf(r_idx, shock=shock, horizon=horizon)
                    ax_i.plot(df.index, df[var], label=f"{mode_str} ({r_name})", linewidth=1.8)

            ax_i.axhline(0, color="k", linestyle="--", linewidth=0.8, alpha=0.6)
            ax_i.set_title(var, fontsize=10, fontweight="bold")
            ax_i.set_xlabel("Horizon")
            ax_i.grid(True, linestyle=":", alpha=0.6)
            ax_i.legend(fontsize=8, loc="best")

        for idx in range(n_vars, len(axes_flat)):
            fig.delaxes(axes_flat[idx])

        fig.suptitle(f"{mode_str} following {shock_name} Shock", fontsize=12, fontweight="bold")
        fig.tight_layout()
        return fig, axes

    def to_markdown(self, **kwargs: Any) -> str:
        """Export summary table as Markdown."""
        from puremacro.reports import _df_to_markdown
        return _df_to_markdown(self.to_frame(), index=False, **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        """Export summary table as LaTeX tabular environment."""
        from puremacro.reports import _df_to_latex
        return _df_to_latex(self.to_frame(), index=False, **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        """Export summary table as Typst table markup."""
        from puremacro.reports import _df_to_typst
        return _df_to_typst(self.to_frame(), index=False, **kwargs)

    @property
    def states(self) -> tuple[str, ...]:
        """Predetermined / endogenous state names for linear model compatibility."""
        return self.variables

    @property
    def controls(self) -> tuple[str, ...]:
        """Control variable names (empty tuple for unified MS-DSGE representation)."""
        return ()

    @property
    def G(self) -> np.ndarray:
        """Ergodic-weighted average state transition matrix."""
        pi = self.ergodic_distribution.to_numpy()
        S = len(pi)
        return sum((pi[i] * self.T[i] for i in range(S)), start=np.zeros_like(self.T[0]))

    @property
    def N(self) -> np.ndarray:
        """Ergodic-weighted average shock impact matrix."""
        pi = self.ergodic_distribution.to_numpy()
        S = len(pi)
        return sum((pi[i] * self.R[i] for i in range(S)), start=np.zeros_like(self.R[0]))

    @property
    def F(self) -> np.ndarray:
        """Static control observation matrix (empty for unified state vector)."""
        return np.zeros((0, len(self.variables)))

    @property
    def L(self) -> np.ndarray:
        """Static shock observation matrix (empty for unified state vector)."""
        return np.zeros((0, len(self.shocks)))


# ==============================================================================
# Ergodic Distribution & Moments
# ==============================================================================

def _validate_transition_matrix(
    P: np.ndarray | Sequence[Sequence[float]],
    name: str = "Transition matrix P",
    atol: float = 1e-6,
) -> np.ndarray:
    """Validate that P is a square, row-stochastic Markov transition matrix.

    Checks:
    1. 2D square matrix.
    2. All elements lie in [0.0, 1.0] within numerical tolerance:
       -atol <= P_ij <= 1.0 + atol.
    3. Row sums equal 1.0 within numerical tolerance atol.

    Returns float ndarray with small negative/exceeding elements clamped to [0.0, 1.0].
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError(f"{name} must be square; got shape {P.shape}")
    if np.any(P < -atol) or np.any(P > 1.0 + atol):
        raise ValueError(
            f"{name} elements must be probabilities in [0, 1]; "
            f"got min element {np.min(P):.6g}, max element {np.max(P):.6g}"
        )
    row_sums = P.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=atol):
        raise ValueError(f"{name} rows must sum to 1; row sums: {row_sums}")
    return np.clip(P, 0.0, 1.0)


def markov_stationary(P: np.ndarray) -> np.ndarray:
    """Compute stationary probability distribution pi_infty of transition matrix P.

    pi_infty P = pi_infty,  sum_i pi_infty(i) = 1.
    """
    P = _validate_transition_matrix(P, name="Transition matrix P", atol=1e-6)
    # GTH elimination: exact for very persistent regimes, and raises instead of returning an
    # arbitrary vector when several closed classes make the distribution non-unique.
    return markov_stationary_gth(P / P.sum(axis=1, keepdims=True))


def _compute_mss_operators(
    T_list: Sequence[np.ndarray],
    P: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """First-moment operator M_1, second-moment operator M_2 and their spectral radii.

    M_1 = diag(T_1, ..., T_S) (P^T (x) I_n)
    M_2 = diag(T_1 (x) T_1, ..., T_S (x) T_S) (P^T (x) I_{n^2})
    """
    S = len(T_list)
    n = T_list[0].shape[0]
    M1 = scipy.linalg.block_diag(*T_list) @ np.kron(P.T, np.eye(n))
    M2 = scipy.linalg.block_diag(*(np.kron(Ti, Ti) for Ti in T_list)) @ np.kron(P.T, np.eye(n**2))
    assert M1.shape == (S * n, S * n)
    return M1, M2, _spectral_radius(M1), _spectral_radius(M2)


def _spectral_radius(M: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(M)))) if M.size > 0 else 0.0


#: Distance from one within which a spectral radius decides nothing.
_BOUNDARY_TOL = 1e-8


def _determinacy(
    A: Sequence[np.ndarray],
    B: Sequence[np.ndarray],
    T: Sequence[np.ndarray],
    P: np.ndarray,
    rho_M2: float,
) -> tuple[str, float]:
    """Number of mean-square-stable solutions, from one solution T.

    Any solution y of the model differs from the one with decision rules T by
    ``w_t = y_t - c(s_t) - T(s_t) y_{t-1} - R(s_t) eps_t``, and substituting it in
    the structural equations gives ``w_t = F(s_t) E_t w_{t+1}`` with
    ``F_i = -(A_i sum_j p_ij T_j + B_i)^{-1} A_i``. A mean-square-stable w other than
    zero exists if and only if the operator ``S_i -> F_i (sum_j p_ij S_j) F_i'`` has
    spectral radius above one (Farmer, Waggoner and Zha 2009, for the
    forward-looking system w). Hence, writing rho_F for that radius:

    * rho(M_2) < 1 and rho_F < 1: T is the only mean-square-stable solution;
    * rho(M_2) < 1 and rho_F > 1: there are several;
    * rho(M_2) >= 1 and rho(M_2) rho_F < 1: there is none, because every other
      solution T' has rho(M_2') >= 1/rho_F (Cho 2021);
    * otherwise T does not settle the question.

    With one regime these are the Blanchard-Kahn cases: the eigenvalues of T are the
    stable roots used, and those of F the inverses of the remaining ones.
    """
    S, n = len(A), A[0].shape[0]
    blocks = []
    for i in range(S):
        Omega = A[i] @ sum(P[i, k] * T[k] for k in range(S)) + B[i]
        if not np.linalg.cond(Omega) < 1e14:
            return "not verified", float("nan")
        F = -np.linalg.solve(Omega, A[i])
        blocks.append(np.kron(F, F))
    rho_F = _spectral_radius(scipy.linalg.block_diag(*blocks) @ np.kron(P, np.eye(n**2)))
    if rho_M2 < 1.0 - _BOUNDARY_TOL:
        if rho_F < 1.0 - _BOUNDARY_TOL:
            return "determinate", rho_F
        if rho_F > 1.0 + _BOUNDARY_TOL:
            return "indeterminate", rho_F
    elif rho_M2 >= 1.0 + _BOUNDARY_TOL and rho_M2 * rho_F < 1.0 - _BOUNDARY_TOL:
        return "no stable solution", rho_F
    return "not verified", rho_F


def _constant_parameter_solution(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray | None:
    """Solution of A T^2 + B T + C = 0 with the n smallest roots, or None."""
    from puremacro.dsge._qz import ordqz_sorted

    n = A.shape[0]
    lead = np.block([[A, np.zeros((n, n))], [np.zeros((n, n)), np.eye(n)]])
    lag = np.block([[-B, -C], [np.eye(n), np.zeros((n, n))]])
    try:
        roots = np.sort(np.abs(scipy.linalg.eigvals(lag, lead)))
        roots = np.where(np.isfinite(roots), roots, np.inf)
        cut = 0.5 * (roots[n - 1] + min(roots[n], 2.0 * roots[n - 1] + 2.0))
        if not roots[n - 1] < cut:
            return None
        *_, Z = ordqz_sorted(lead, lag, lambda a, b: np.abs(b) < cut * np.abs(a))
        if not np.linalg.cond(Z[n:, :n]) < 1e12:
            return None
        return np.real(np.linalg.solve(Z[n:, :n].T, Z[:n, :n].T).T)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None


def _compute_ergodic_moments(
    T_list: Sequence[np.ndarray],
    R_list: Sequence[np.ndarray],
    c_list: Sequence[np.ndarray],
    P: np.ndarray,
    pi_infty: np.ndarray,
    M1: np.ndarray,
    M2: np.ndarray,
    rho_M1: float,
    rho_M2: float,
    Sigma_eps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unconditional ergodic mean bar{y} and covariance Var(y).

    Both come from the joint moments with the regime indicator,
    ``mu_j = E[y_t 1{s_t = j}]`` and ``S_j = E[y_t y_t' 1{s_t = j}]``. With
    ``m_j = sum_i p_ij mu_i`` (the mean of y_{t-1} on arrival in regime j) and
    ``pi`` the stationary regime distribution,

        mu_j = T_j m_j + pi_j c_j
        S_j  = T_j (sum_i p_ij S_i) T_j' + pi_j (R_j Sigma R_j' + c_j c_j')
               + c_j (T_j m_j)' + (T_j m_j) c_j'

    and ``Var(y) = sum_j S_j - bar_y bar_y'``.
    """
    S = len(T_list)
    n = T_list[0].shape[0]

    # 1. Ergodic mean: (I - M_1) mu = c_stacked
    mu = np.full((S, n), np.nan)
    if rho_M1 < 1.0 - 1e-10:
        c_stacked = np.concatenate([pi_infty[i] * c_list[i] for i in range(S)])
        if not np.any(c_stacked):
            mu = np.zeros((S, n))
        else:
            try:
                mu = scipy.linalg.solve(np.eye(S * n) - M1, c_stacked).reshape(S, n)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                pass
    bar_y = mu.sum(axis=0)

    # 2. Ergodic covariance: (I - M_2) vec(S) = q
    if rho_M2 < 1.0 - 1e-10 and np.all(np.isfinite(mu)):
        m_arrival = P.T @ mu
        q_blocks = []
        for j in range(S):
            drift = T_list[j] @ m_arrival[j]
            Qj = pi_infty[j] * (R_list[j] @ Sigma_eps @ R_list[j].T + np.outer(c_list[j], c_list[j]))
            Qj = Qj + np.outer(c_list[j], drift) + np.outer(drift, c_list[j])
            q_blocks.append(Qj.flatten("F"))

        try:
            v = scipy.linalg.solve(np.eye(S * n**2) - M2, np.concatenate(q_blocks))
            sigma_total = np.zeros((n, n))
            for i in range(S):
                vi = v[i * n**2 : (i + 1) * n**2]
                sigma_total += vi.reshape((n, n), order="F")
            var_y = sigma_total - np.outer(bar_y, bar_y)

            # Symmetrize; the clip only removes rounding of a variance that is zero.
            var_y = 0.5 * (var_y + var_y.T)
            np.fill_diagonal(var_y, np.maximum(np.diag(var_y), 0.0))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            var_y = np.full((n, n), np.nan)
    else:
        var_y = np.full((n, n), np.nan)

    return bar_y, var_y


# ==============================================================================
# Coupled Quadratic Solvers
# ==============================================================================

#: Default relative tolerance of the MS-DSGE convergence gate: 64 machine
#: epsilons (about 1.4e-14). A residual entry within this fraction of the
#: magnitude of the terms that cancel in it is floating-point noise.
_MS_DEFAULT_RTOL = 64.0 * float(np.finfo(float).eps)


def _ms_residuals(
    A: Sequence[np.ndarray],
    B: Sequence[np.ndarray],
    C: Sequence[np.ndarray],
    P: np.ndarray,
    T: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Residual blocks ``F_i(T) = (A_i sum_k p_ik T_k + B_i) T_i + C_i``."""
    S = len(A)
    return [(A[i] @ sum(P[i, k] * T[k] for k in range(S)) + B[i]) @ T[i] + C[i] for i in range(S)]


def _ms_term_magnitudes(
    A: Sequence[np.ndarray],
    B: Sequence[np.ndarray],
    C: Sequence[np.ndarray],
    P: np.ndarray,
    T: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Entrywise magnitudes ``W_i = |A_i| (sum_k p_ik |T_k|) |T_i| + |B_i| |T_i| + |C_i|``.

    ``|F_i| <= W_i`` entrywise in exact arithmetic, and the rounding error of
    evaluating ``F_i`` is bounded by a small multiple of ``eps * W_i`` entry
    by entry, so ``|F_i| / W_i`` is the componentwise (Oettli-Prager-type)
    backward error of ``T``. Rescaling an equation (a row of ``A_i``,
    ``B_i``, ``C_i``) or a variable (``y = D x`` with ``D`` positive diagonal)
    rescales ``F_i`` and ``W_i`` by the same factors, so the ratio does not
    depend on the units the model is written in.
    """
    S = len(A)
    out = []
    for i in range(S):
        T_sum_abs = sum(P[i, k] * np.abs(T[k]) for k in range(S))
        abs_Ti = np.abs(T[i])
        out.append(np.abs(A[i]) @ T_sum_abs @ abs_Ti + np.abs(B[i]) @ abs_Ti + np.abs(C[i]))
    return out


def _ms_componentwise_error(F: Sequence[np.ndarray], W: Sequence[np.ndarray], tol: float) -> float:
    """Smallest ``rtol`` accepted by :func:`_ms_entrywise_ok`: ``max |F| / W`` over entries with ``|F| > tol``.

    0.0 when every entry meets ``tol``; ``inf`` for a non-finite residual or
    for an entry above ``tol`` whose term magnitude ``W`` is zero.
    """
    worst = 0.0
    for Fi, Wi in zip(F, W):
        a = np.abs(Fi)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(Wi))):
            return float("inf")
        miss = a > tol
        if not np.any(miss):
            continue
        a_m, w_m = a[miss], Wi[miss]
        if np.any(w_m <= 0.0):
            return float("inf")
        worst = max(worst, float(np.max(a_m / w_m)))
    return worst


def _ms_entrywise_ok(F: Sequence[np.ndarray], W: Sequence[np.ndarray], tol: float, rtol: float) -> bool:
    """Mixed entrywise gate: every entry satisfies ``|F| <= tol`` or ``|F| <= rtol * W``."""
    for Fi, Wi in zip(F, W):
        a = np.abs(Fi)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(Wi))):
            return False
        if not np.all((a <= tol) | (a <= rtol * Wi)):
            return False
    return True


def _ms_converged(
    A: Sequence[np.ndarray],
    B: Sequence[np.ndarray],
    C: Sequence[np.ndarray],
    P: np.ndarray,
    T: Sequence[np.ndarray],
    F: Sequence[np.ndarray],
    diff: float,
    tol: float,
    rtol: float,
) -> bool:
    """Convergence gate at ``T``: ``diff <= tol``, or (``rtol > 0``) the mixed entrywise test.

    The absolute branch is the 4.3.0 gate. The entrywise branch accepts a
    residual entry above ``tol`` only when it is within ``rtol`` of the
    magnitude of its own terms, so an O(1) equation is never accepted at a
    residual set by a large-unit equation elsewhere in the system.
    """
    if not np.isfinite(diff):
        return False
    if diff <= tol:
        return True
    if rtol <= 0.0:
        return False
    return _ms_entrywise_ok(F, _ms_term_magnitudes(A, B, C, P, T), tol, rtol)


def _solve_coupled_quadratic_newton(
    A: Sequence[np.ndarray],
    B: Sequence[np.ndarray],
    C: Sequence[np.ndarray],
    P: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 1000,
    initial_T: Sequence[np.ndarray] | None = None,
    rtol: float = 0.0,
) -> tuple[list[np.ndarray], bool, int, float]:
    """Solve coupled matrix quadratics via Block Newton-Raphson with exact Kronecker Jacobian.

    F_i(T) = A_i (sum_k p_{ik} T_k) T_i + B_i T_i + C_i = 0
    d vec(F_i) / d vec(T_k) = delta_{ik} (I_n (x) Omega_i(T)) + p_{ik} (T_i^T (x) A_i)

    Convergence: ``max_i ||F_i||_max < tol`` or, when ``rtol > 0``, every
    residual entry satisfies ``|F| <= tol`` or ``|F| <= rtol * W`` with ``W``
    the entrywise term magnitudes of :func:`_ms_term_magnitudes`.
    """
    S = len(A)
    n = A[0].shape[0]

    # Check for purely forward-looking model (C_i = 0)
    max_C = max(float(np.max(np.abs(Ci))) for Ci in C)
    if max_C < 1e-12:
        T_zero = [np.zeros((n, n)) for _ in range(S)]
        return T_zero, True, 0, 0.0

    def _run_newton(init_guess: Sequence[np.ndarray]) -> tuple[list[np.ndarray], bool, int, float]:
        T = [np.array(Ti, dtype=float, copy=True) for Ti in init_guess]
        converged = False
        diff = float("inf")
        iterations = 0
        # Negligible steps still applied when the entrywise gate is active (see step 3).
        polish_left = 2 if rtol > 0.0 else 0

        for it in range(1, max_iter + 1):
            iterations = it

            # 1. Evaluate residuals
            f_blocks = []
            F_mats = []
            max_res = 0.0
            Omega_list = []
            for i in range(S):
                T_sum = sum(P[i, k] * T[k] for k in range(S))
                Omega_i = A[i] @ T_sum + B[i]
                Omega_list.append(Omega_i)
                Fi = Omega_i @ T[i] + C[i]
                F_mats.append(Fi)
                f_blocks.append(Fi.flatten("F"))
                max_res = max(max_res, float(np.max(np.abs(Fi))))

            diff = max_res
            if max_res < tol or (
                rtol > 0.0 and np.isfinite(max_res)
                and _ms_entrywise_ok(F_mats, _ms_term_magnitudes(A, B, C, P, T), tol, rtol)
            ):
                converged = True
                break

            f_stacked = np.concatenate(f_blocks)

            # 2. Assemble exact analytical block-Kronecker Jacobian
            J = np.zeros((S * n**2, S * n**2))
            eye_n = np.eye(n)
            for i in range(S):
                Omega_i = Omega_list[i]
                row_start = i * n**2
                row_end = (i + 1) * n**2
                for k in range(S):
                    col_start = k * n**2
                    col_end = (k + 1) * n**2
                    if k == i:
                        J_ik = np.kron(eye_n, Omega_i) + P[i, i] * np.kron(T[i].T, A[i])
                    else:
                        J_ik = P[i, k] * np.kron(T[i].T, A[i])
                    J[row_start:row_end, col_start:col_end] = J_ik

            # 3. Newton step with regularization fallback
            try:
                delta = -scipy.linalg.solve(J, f_stacked, assume_a="gen")
            except scipy.linalg.LinAlgError:
                delta = -scipy.linalg.lstsq(J, f_stacked)[0]
            
            if np.max(np.abs(delta)) < 1e-12:
                # Stalled with negligible step direction. The residual is above
                # tol here (else the loop stopped at step 1). With the entrywise
                # gate active, apply up to two such steps (each moves T by less
                # than 1e-12) so that the iterate reaches the rounding floor of
                # its own residual before the gate is judged; with rtol == 0
                # this is the 4.3.0 stall exit.
                if polish_left > 0:
                    polish_left -= 1
                    for i in range(S):
                        T[i] = T[i] + delta[i * n**2 : (i + 1) * n**2].reshape((n, n), order="F")
                    continue
                break

            # 4. Backtracking line search
            step_accepted = False
            alpha = 1.0

            for _ in range(8):
                T_cand = []
                for i in range(S):
                    delta_i = delta[i * n**2 : (i + 1) * n**2].reshape((n, n), order="F")
                    T_cand.append(T[i] + alpha * delta_i)

                # Evaluate candidate residual norm
                cand_max_res = 0.0
                for i in range(S):
                    T_sum_cand = sum(P[i, k] * T_cand[k] for k in range(S))
                    Fi_cand = (A[i] @ T_sum_cand + B[i]) @ T_cand[i] + C[i]
                    cand_max_res = max(cand_max_res, float(np.max(np.abs(Fi_cand))))

                if cand_max_res < max_res:
                    T = T_cand
                    step_accepted = True
                    break
                alpha *= 0.5

            if not step_accepted:
                # Take small damped step
                for i in range(S):
                    delta_i = delta[i * n**2 : (i + 1) * n**2].reshape((n, n), order="F")
                    T[i] += 0.1 * delta_i

        F_fin = _ms_residuals(A, B, C, P, T)
        diff = max(float(np.max(np.abs(Fi))) for Fi in F_fin)
        converged = _ms_converged(A, B, C, P, T, F_fin, diff, tol, rtol)
        return T, converged, iterations, diff

    if initial_T is not None:
        return _run_newton(initial_T)

    # Multi-start candidate exploration for robust MSV selection
    cands = [[np.zeros((n, n)) for _ in range(S)]]
    max_A = max(float(np.max(np.abs(Ai))) for Ai in A)
    if max_C > 1e-12 and max_A > 1e-12:
        cands.append([np.full((n, n), 0.05) for _ in range(S)])

    best_T = None
    best_conv = False
    best_it = 0
    best_diff = float("inf")
    best_rho2 = float("inf")

    for init_guess in cands:
        T, conv, it, d = _run_newton(init_guess)
        if conv:
            blk_TT = np.zeros((S * n**2, S * n**2))
            for i in range(S):
                blk_TT[i * n**2 : (i + 1) * n**2, i * n**2 : (i + 1) * n**2] = np.kron(T[i], T[i])
            M2_mat = blk_TT @ np.kron(P.T, np.eye(n**2))
            e2 = np.linalg.eigvals(M2_mat)
            r2 = float(np.max(np.abs(e2))) if e2.size > 0 else 0.0

            if (not best_conv) or (r2 < best_rho2) or (abs(r2 - best_rho2) < 1e-8 and d < best_diff):
                best_T = T
                best_conv = conv
                best_it = it
                best_diff = d
                best_rho2 = r2
        elif not best_conv:
            if d < best_diff:
                best_T = T
                best_conv = conv
                best_it = it
                best_diff = d

    return best_T, best_conv, best_it, best_diff  # type: ignore


def _solve_coupled_quadratic_fp(
    A: Sequence[np.ndarray],
    B: Sequence[np.ndarray],
    C: Sequence[np.ndarray],
    P: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 1000,
    damping: float = 0.8,
    initial_T: Sequence[np.ndarray] | None = None,
    rtol: float = 0.0,
) -> tuple[list[np.ndarray], bool, int, float]:
    """Solve coupled matrix quadratics via damped functional iteration.

    Convergence: residual ``||F(T)||_max <= tol`` or, when ``rtol > 0``,
    every residual entry satisfies ``|F| <= tol`` or ``|F| <= rtol * W``
    (see :func:`_ms_converged`).
    """
    S = len(A)
    n = A[0].shape[0]

    max_C = max(float(np.max(np.abs(Ci))) for Ci in C)
    if max_C < 1e-12:
        T_zero = [np.zeros((n, n)) for _ in range(S)]
        return T_zero, True, 0, 0.0

    if initial_T is not None:
        T = [np.array(Ti, dtype=float, copy=True) for Ti in initial_T]
    else:
        T = [np.zeros((n, n)) for _ in range(S)]

    converged = False
    diff = float("inf")
    iterations = 0
    damping = float(np.clip(damping, 0.01, 1.0))

    for it in range(1, max_iter + 1):
        iterations = it
        max_diff = 0.0
        T_new = []

        for i in range(S):
            T_sum = sum(P[i, k] * T[k] for k in range(S))
            Omega_i = A[i] @ T_sum + B[i]
            try:
                T_cand = -scipy.linalg.solve(Omega_i, C[i])
            except scipy.linalg.LinAlgError:
                reg = 1e-8 * np.eye(n)
                T_cand = -scipy.linalg.solve(Omega_i + reg, C[i])

            T_up = (1.0 - damping) * T[i] + damping * T_cand
            max_diff = max(max_diff, float(np.max(np.abs(T_up - T[i]))))
            T_new.append(T_up)

        T = T_new
        F_it = _ms_residuals(A, B, C, P, T)
        diff = max(float(np.max(np.abs(Fi))) for Fi in F_it)
        if _ms_converged(A, B, C, P, T, F_it, diff, tol, rtol):
            converged = True
            break

    return T, converged, iterations, diff



def _solve_intercepts(
    A: Sequence[np.ndarray],
    B: Sequence[np.ndarray],
    T: Sequence[np.ndarray],
    K: Sequence[np.ndarray] | None,
    P: np.ndarray,
) -> list[np.ndarray]:
    """Solve linear stacked intercept system for c_1, ..., c_S."""
    S = len(A)
    n = A[0].shape[0]

    if K is None or all(np.max(np.abs(Ki)) < 1e-12 for Ki in K):
        return [np.zeros(n) for _ in range(S)]

    # (Omega_i(T) + P[i, i] A_i) c_i + sum_{k != i} P[i, k] A_i c_k = -K_i
    M_c = np.zeros((S * n, S * n))
    K_stacked = np.concatenate([K[i].ravel() for i in range(S)])

    for i in range(S):
        T_sum = sum(P[i, k] * T[k] for k in range(S))
        Omega_i = A[i] @ T_sum + B[i]
        for k in range(S):
            if k == i:
                M_c[i * n : (i + 1) * n, k * n : (k + 1) * n] = Omega_i + P[i, i] * A[i]
            else:
                M_c[i * n : (i + 1) * n, k * n : (k + 1) * n] = P[i, k] * A[i]

    try:
        c_stacked = -scipy.linalg.solve(M_c, K_stacked)
    except scipy.linalg.LinAlgError:
        c_stacked = -scipy.linalg.lstsq(M_c, K_stacked)[0]

    return [c_stacked[i * n : (i + 1) * n] for i in range(S)]


# ==============================================================================
# Model / Parser Extraction Helper
# ==============================================================================

def _regime_parameters(
    config: Mapping[str, Any], base: Mapping[str, float], S: int
) -> tuple[list[dict[str, float]], list[str]]:
    """Parameter values and label of each regime declared in a ``markov_switching`` block."""
    values = [dict(base) for _ in range(S)]
    names = [f"Regime {i + 1}" for i in range(S)]

    def check(key: str) -> None:
        if key not in base:
            raise ValueError(
                f"the markov_switching block gives values to '{key}', which is not a parameter of the "
                f"model, so nothing would switch. Parameters: {sorted(base)}."
            )

    for key, entry in (config.get("parameters") or {}).items():
        check(key)
        entries = np.atleast_1d(np.asarray(entry, dtype=float)).ravel()
        if len(entries) != S:
            raise ValueError(f"'{key}' has {len(entries)} value(s) in the markov_switching block for {S} regimes.")
        for s in range(S):
            values[s][key] = float(entries[s])

    blocks = config.get("regimes") or {}
    numbered = [k for k in blocks if isinstance(k, (int, np.integer))]
    offset = 0 if 0 in numbered else 1
    labels = [k for k in blocks if k not in numbered]
    free = [i for i in range(S) if i + offset not in numbered]
    for key, block in blocks.items():
        if key in numbered:
            index = int(key) - offset
        else:  # named regimes take the remaining positions in the order they are declared
            position = labels.index(key)
            index = free[position] if position < len(free) else S
            if index < S:
                names[index] = str(key)
        if not 0 <= index < S:
            raise ValueError(f"the markov_switching block declares regime '{key}', but there are only {S} regimes.")
        for name, value in block.items():
            check(name)
            values[index][name] = float(value)
    return values, names


def _extract_from_mod_or_dag(
    source: Any,
) -> tuple[
    list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray],
    np.ndarray, list[str], list[str], list[str], np.ndarray | None,
]:
    """Linearise a model file with a ``markov_switching`` block, regime by regime.

    Returns A, B, C, D, K, P, variables, shocks, regime names and the declared shock
    covariance. All regimes are linearised at the same point y*, and
    ``K(s) = f(y*; theta(s)) - [A(s) + B(s) + C(s)] y*`` keeps the constants, so that
    the system holds for the levels of the variables. A model that is linear in
    its variables gives the same system for any y*. Otherwise y* is the steady
    state at the ergodic mean of the parameters, the point used by Foerster,
    Rubio-Ramirez, Waggoner and Zha (2016).
    """
    from puremacro.dsge._symbolic import compile_derivatives
    from puremacro.dsge.build import ModelError, SteadyStateError
    from puremacro.dsge.steady import _steady_violation, steady

    if isinstance(source, Path):
        dag = parse_mod_to_dag(source.read_text(encoding="utf-8"))
    elif isinstance(source, str):
        if "\n" not in source and os.path.isfile(source):  # False, not an error, for a long text
            source = Path(source).read_text(encoding="utf-8")
        dag = parse_mod_to_dag(source)
    elif isinstance(source, ParsedModelDAG):
        dag = source
    elif getattr(source, "markov_switching_config", None) is not None:
        dag = source
    else:
        raise TypeError(f"Expected .mod text, Path, or ParsedModelDAG, got {type(source)}")

    config = dag.markov_switching_config
    if config is None:
        raise ValueError("Provided model has no 'markov_switching; ... end;' block defined.")

    P = config.get("transition_matrix")
    if P is None:
        raise ValueError("Markov switching configuration requires a transition matrix P.")
    P = _validate_transition_matrix(P, name="transition_matrix", atol=1e-5)
    S = int(P.shape[0])

    variables, shocks = list(dag.variables), list(dag.shocks)
    n_vars, n_shk = len(variables), len(shocks)
    if len(dag.equations) != n_vars:
        raise ModelError(f"the model has {len(dag.equations)} equations for {n_vars} variables.")
    regime_params, regime_names = _regime_parameters(config, dag.parameter_values, S)
    in_equations = set().union(*(equation.parameters() for equation in dag.equations))
    idle = [k for k in dag.parameter_values if k not in in_equations and len({p[k] for p in regime_params}) > 1]
    if idle:
        warnings.warn(
            f"solve_ms_dsge(): {', '.join(map(repr, idle))} is in no equation of the model, so its switching has "
            "no effect. Parameters that the file computes from it keep one value; list those in the "
            f"markov_switching block instead. Parameters in the equations: {sorted(in_equations)}.",
            RuntimeWarning,
            stacklevel=3,
        )
    compiled = compile_derivatives(dag)

    def residual(y: np.ndarray, params: Mapping[str, float]) -> np.ndarray:
        point: dict[tuple[str, int] | str, float] = dict.fromkeys(shocks, 0.0)
        point.update({v: float(x) for v, x in zip(variables, y)})
        out = np.full(n_vars, np.nan)
        for i, equation in enumerate(dag.equations):
            try:
                out[i] = float(equation.eval(point, params))
            except (ArithmeticError, ValueError, TypeError):
                pass
        return out

    if dag.is_linear or compiled.is_linear:
        center = np.zeros(n_vars)
    else:
        weights = markov_stationary(P)
        mean_params = {
            k: float(sum(w * p[k] for w, p in zip(weights, regime_params))) for k in dag.parameter_values
        }
        declared = dag.evaluate_steady_state(mean_params)
        start = declared or dag.evaluate_initval(mean_params) or {}
        center = np.array([float(start.get(v, 0.0)) for v in variables])
        if declared is None or not np.max(_steady_violation(
            lambda y: residual(y, mean_params), center, residual(center, mean_params), 1e-8
        )) <= 1e-8:
            try:
                with np.errstate(all="ignore"):
                    center = np.asarray(
                        steady(dag.compile_equations(), variables, center, mean_params, shocks=shocks)[0], dtype=float
                    )
            except (ArithmeticError, ValueError, TypeError) as exc:
                raise SteadyStateError(
                    "solve_ms_dsge(): the model is nonlinear and its steady state at the ergodic mean of the "
                    f"parameters was not found ({type(exc).__name__}: {str(exc)[:200]}). Add a "
                    "steady_state_model block, or an initval block with a starting point."
                ) from exc

    A_list: list[np.ndarray] = []
    B_list: list[np.ndarray] = []
    C_list: list[np.ndarray] = []
    D_list: list[np.ndarray] = []
    K_list: list[np.ndarray] = []
    for name, params in zip(regime_names, regime_params):
        with np.errstate(all="ignore"):
            blocks = [
                np.asarray(M, dtype=float)
                for M in compiled.eval_first_order(
                    lead=center, curr=center, lag=center, shocks=np.zeros(n_shk), params=params
                )
            ]
        constant = residual(center, params) - (blocks[0] + blocks[1] + blocks[2]) @ center
        if not all(np.all(np.isfinite(M)) for M in (*blocks, constant)):
            raise ModelError(
                f"solve_ms_dsge(): the equations of '{name}' cannot be linearised at "
                f"{ {v: round(float(x), 6) for v, x in zip(variables, center)} }."
            )
        for out, M in zip((A_list, B_list, C_list, D_list, K_list), (*blocks, constant)):
            out.append(M)

    return A_list, B_list, C_list, D_list, K_list, P, variables, shocks, regime_names, dag.shock_cov


# ==============================================================================
# Public API Entry Point
# ==============================================================================

def solve_ms_dsge(
    A: Mapping[int | str, np.ndarray] | Sequence[np.ndarray] | Any,
    B: Mapping[int | str, np.ndarray] | Sequence[np.ndarray] | None = None,
    C: Mapping[int | str, np.ndarray] | Sequence[np.ndarray] | None = None,
    D: Mapping[int | str, np.ndarray] | Sequence[np.ndarray] | None = None,
    transition_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
    *,
    K: Mapping[int | str, np.ndarray] | Sequence[np.ndarray] | None = None,
    regime_names: Sequence[str] | None = None,
    variable_names: Sequence[str] | None = None,
    shock_names: Sequence[str] | None = None,
    method: str = "newton",
    max_iter: int = 1000,
    tol: float = 1e-10,
    damping: float = 0.8,
    initial_T: Mapping[int | str, np.ndarray] | Sequence[np.ndarray] | None = None,
    shock_cov: np.ndarray | None = None,
    rtol: float = _MS_DEFAULT_RTOL,
) -> MSDSGEResult:
    """Solve a Markov-Switching DSGE (MS-DSGE) model in first-order perturbation form.

    Solves the Foerster, Rubio-Ramírez, Waggoner & Zha (2016) MSRE system:
        A(s_t) E_t [y_{t+1}] + B(s_t) y_t + C(s_t) y_{t-1} + K(s_t) + D(s_t) eps_t = 0
    for the Minimal State Variable (MSV) decision rules:
        y_t = c(s_t) + T(s_t) y_{t-1} + R(s_t) eps_t

    Parameters
    ----------
    A, B, C, D : Sequence[np.ndarray] or Mapping[Any, np.ndarray], or .mod string/DAG
        Structural system matrices per regime. If B is None, A is parsed as a
        Dynare .mod file or ParsedModelDAG containing a markov_switching block.
        The result then refers to the levels of the variables: constants, such
        as a switching inflation target, enter ``c`` and the ergodic mean. A
        model that is linear in its variables is solved exactly. A nonlinear one
        is linearised, in every regime, at the steady state for the ergodic
        mean of the parameters (from ``steady_state_model`` or solved from
        ``initval``), so effects of second order in the size of the switches
        are not captured.
    transition_matrix : np.ndarray or Sequence[Sequence[float]], optional
        S x S row-stochastic Markov transition probability matrix P = [p_ij].
    K : Sequence[np.ndarray] or Mapping[Any, np.ndarray], optional
        Regime constants / intercepts K(s_t). Defaults to zeros, or to the
        constants of the model file.
    regime_names : Sequence[str], optional
        Human-readable labels for regimes. Defaults to ("Regime 1", ...).
    variable_names : Sequence[str], optional
        Variable names. Defaults to ("y1", "y2", ...).
    shock_names : Sequence[str], optional
        Shock names. Defaults to ("e1", "e2", ...).
    method : {"newton", "functional_iteration"}, default "newton"
        Solution algorithm for coupled matrix quadratics.
    max_iter : int, default 1000
        Maximum solver iterations.
    tol : float, default 1e-10
        Absolute convergence tolerance on the sup-norm residual
        ``diff = max_i ||(A_i sum_k p_ik T_k + B_i) T_i + C_i||_max``, in the
        units of the structural equations.
    rtol : float, default 64 machine epsilons (``64 * np.finfo(float).eps``, about 1.42e-14)
        Relative tolerance of the entrywise (componentwise backward-error)
        branch of the convergence gate. Convergence is declared when
        ``diff <= tol`` or, entry by entry of every regime's residual
        ``F_i(T) = (A_i sum_k p_ik T_k + B_i) T_i + C_i``,
        ``|F_i| <= tol`` or ``|F_i| <= rtol * W_i`` with
        ``W_i = |A_i| (sum_k p_ik |T_k|) |T_i| + |B_i| |T_i| + |C_i|``, the
        magnitudes of the terms that cancel in that entry. Rescaling an
        equation or a variable leaves ``|F_i| / W_i`` unchanged but rescales
        ``diff``, so an equation written in large units (a level identity in
        currency, say) whose absolute residual is pure cancellation noise
        above ``tol`` is still certified, while every other entry must still
        meet ``tol`` or its own relative bound: an O(1) equation is never
        accepted at a residual set by a large-unit equation elsewhere. The
        default admits only residual entries at the floating-point floor of
        their own evaluation (functional iteration reaches about one machine
        epsilon). The relative bound exceeds ``tol`` only for an entry with
        ``W_i > tol / rtol`` (about 7e3 with the default ``tol``), so a
        model whose term magnitudes stay below that (coefficients of order
        one) is accepted exactly when ``diff <= tol``, as in 4.3.0, and a
        user-tightened ``tol`` is honoured down to about ``64 eps * max W``.
        When the Newton step falls below 1e-12 while the residual still
        exceeds ``tol`` (4.3.0 stopped there and reported failure), up to two
        such steps are applied before the gate is judged. The smallest
        ``rtol`` that certifies the returned ``T`` is reported as
        ``MSDSGEResult.relative_residual``. A failed solve still reports NaN
        impact matrices, moments and stability (see Returns). ``rtol=0.0``
        restores the purely absolute 4.3.0 gate, including the Newton stall
        exit.
    damping : float, default 0.8
        Damping parameter for functional iteration.
    initial_T : Sequence[np.ndarray] or Mapping[Any, np.ndarray], optional
        Warm-start matrices for T(s_t).
    shock_cov : np.ndarray, optional
        Innovation covariance matrix Sigma_eps. Defaults to the ``shocks`` block
        of the model file, if there is one, and to the identity otherwise.

    Returns
    -------
    MSDSGEResult
        Solved MS-DSGE equilibrium result dataclass. ``converged`` is decided
        at the returned ``T`` by the gate described under ``rtol``; when it is
        False, ``R``, ``c``, ``M1``, ``M2``, the spectral radii and the ergodic
        moments are NaN and ``mean_square_stable`` is False, because a
        non-solution has no equilibrium stability or moments.

    Warns
    -----
    RuntimeWarning
        When the model has several mean-square-stable solutions.
        ``MSDSGEResult.determinacy`` holds the verdict in every case;
        ``mean_square_stable`` alone says only that the returned solution is
        stable, not that it is unique.
    """
    # 1. Parse .mod text or DAG if passed as single source
    if B is None and C is None and D is None:
        (
            A_list, B_list, C_list, D_list, K_parsed, P,
            vars_parsed, shocks_parsed, reg_parsed, cov_parsed,
        ) = _extract_from_mod_or_dag(A)
        if K is None:
            K = K_parsed
        if shock_cov is None:
            shock_cov = cov_parsed
        if transition_matrix is None:
            transition_matrix = P
        if variable_names is None:
            variable_names = vars_parsed
        if shock_names is None:
            shock_names = shocks_parsed
        if regime_names is None:
            regime_names = reg_parsed
    else:
        # Standard matrix input normalization
        if isinstance(A, Mapping):
            keys = list(A.keys())
            A_list = [np.asarray(A[k], dtype=float) for k in keys]
            B_list = [np.asarray(B[k], dtype=float) for k in keys]  # type: ignore
            C_list = [np.asarray(C[k], dtype=float) for k in keys]  # type: ignore
            D_list = [np.asarray(D[k], dtype=float) for k in keys]  # type: ignore
            if regime_names is None:
                regime_names = [str(k) for k in keys]
        else:
            A_list = [np.asarray(a, dtype=float) for a in A]
            B_list = [np.asarray(b, dtype=float) for b in B]  # type: ignore
            C_list = [np.asarray(c, dtype=float) for c in C]  # type: ignore
            D_list = [np.asarray(d, dtype=float) for d in D]  # type: ignore

    if transition_matrix is None:
        raise ValueError("transition_matrix must be provided.")
    P = _validate_transition_matrix(transition_matrix, name="transition_matrix", atol=1e-5)
    S = len(A_list)
    if P.shape != (S, S):
        raise ValueError(f"transition_matrix shape {P.shape} must match number of regimes {S} x {S}.")

    n = A_list[0].shape[0]
    n_shk = D_list[0].shape[1]
    for label, matrices in (("A", A_list), ("B", B_list), ("C", C_list), ("D", D_list)):
        for i, M in enumerate(matrices):
            if not np.all(np.isfinite(M)):
                raise ValueError(f"{label} of regime {i} contains NaN or infinite entries.")

    # Label fallbacks
    if regime_names is None:
        reg_names_tuple = tuple(f"Regime {i + 1}" for i in range(S))
    else:
        reg_names_tuple = tuple(str(r) for r in regime_names)

    if variable_names is None:
        var_names_tuple = tuple(f"y_{i + 1}" for i in range(n))
    else:
        var_names_tuple = tuple(str(v) for v in variable_names)

    if shock_names is None:
        shk_names_tuple = tuple(f"e_{i + 1}" for i in range(n_shk))
    else:
        shk_names_tuple = tuple(str(s) for s in shock_names)

    # Normalize K
    if K is not None:
        if isinstance(K, Mapping):
            K_list = [np.asarray(K[k], dtype=float).ravel() for k in K.keys()]
        else:
            K_list = [np.asarray(k, dtype=float).ravel() for k in K]
    else:
        K_list = [np.zeros(n) for _ in range(S)]

    # Normalize initial_T
    init_T_list: list[np.ndarray] | None = None
    if initial_T is not None:
        if isinstance(initial_T, Mapping):
            init_T_list = [np.asarray(initial_T[k], dtype=float) for k in initial_T.keys()]
        else:
            init_T_list = [np.asarray(t, dtype=float) for t in initial_T]

    if shock_cov is None:
        Sigma_eps = np.eye(n_shk)
    else:
        Sigma_eps = np.asarray(shock_cov, dtype=float)

    # 2. Solve coupled quadratic equations for T_1, ..., T_S
    method_clean = method.lower().strip()
    rtol = float(rtol)
    if not (np.isfinite(rtol) and rtol >= 0.0):
        raise ValueError(f"rtol must be a finite non-negative float; got {rtol!r}")
    if method_clean in ("newton", "block_newton", "nr"):
        T_list, converged, iters, diff = _solve_coupled_quadratic_newton(
            A_list, B_list, C_list, P, tol=tol, max_iter=max_iter, initial_T=init_T_list, rtol=rtol
        )
        used_method = "newton"
    elif method_clean in ("functional_iteration", "fp", "fixed_point"):
        T_list, converged, iters, diff = _solve_coupled_quadratic_fp(
            A_list, B_list, C_list, P, tol=tol, max_iter=max_iter, damping=damping, initial_T=init_T_list,
            rtol=rtol,
        )
        used_method = "functional_iteration"
    else:
        raise ValueError(f"Unknown method '{method}'; expected 'newton' or 'functional_iteration'.")

    operators = _compute_mss_operators(T_list, P) if converged else None
    if used_method == "newton" and init_T_list is None and not (operators is not None and operators[3] < 1.0):
        # The default starting points missed a stable solution. Try the regimes'
        # own constant-parameter solutions before concluding anything.
        own = [_constant_parameter_solution(A_list[i], B_list[i], C_list[i]) for i in range(S)]
        starts = [[Ti] * S for Ti in own if Ti is not None]
        if all(Ti is not None for Ti in own):
            starts.append([Ti for Ti in own if Ti is not None])
        best = operators[3] if operators is not None else np.inf
        for start in starts:
            T_new, ok, extra_iters, diff_new = _solve_coupled_quadratic_newton(
                A_list, B_list, C_list, P, tol=tol, max_iter=max_iter, initial_T=start, rtol=rtol
            )
            if not ok:
                continue
            operators_new = _compute_mss_operators(T_new, P)
            if operators_new[3] < best:
                T_list, converged, iters, diff = T_new, ok, extra_iters, diff_new
                operators, best = operators_new, operators_new[3]

    F_final = _ms_residuals(A_list, B_list, C_list, P, T_list)
    diff = max(float(np.max(np.abs(Fi))) for Fi in F_final)
    converged = _ms_converged(A_list, B_list, C_list, P, T_list, F_final, diff, tol, rtol)
    relative_residual = _ms_componentwise_error(
        F_final, _ms_term_magnitudes(A_list, B_list, C_list, P, T_list), tol
    )
    pi_infty = markov_stationary(P)
    determinacy, rho_forward = "not verified", float("nan")
    if converged:
        # 3. Compute shock impact matrices R_1, ..., R_S
        # R_i = - [A_i (sum_k P[i, k] T_k) + B_i]^{-1} D_i
        R_list = []
        for i in range(S):
            T_sum = sum(P[i, k] * T_list[k] for k in range(S))
            Omega_i = A_list[i] @ T_sum + B_list[i]
            try:
                Ri = -scipy.linalg.solve(Omega_i, D_list[i])
            except scipy.linalg.LinAlgError:
                Ri = -scipy.linalg.lstsq(Omega_i, D_list[i])[0]
            R_list.append(Ri)

        # 4. Compute intercept vectors c_1, ..., c_S
        c_list = _solve_intercepts(A_list, B_list, T_list, K_list, P)

        # 5. Stability operators (M1, M2)
        M1, M2, rho_M1, rho_M2 = operators if operators is not None else _compute_mss_operators(T_list, P)
        mean_square_stable = bool(rho_M2 < 1.0)
        determinacy, rho_forward = _determinacy(A_list, B_list, T_list, P, rho_M2)
        if determinacy == "indeterminate":
            warnings.warn(
                "solve_ms_dsge(): the model is indeterminate. The returned solution is mean-square stable, but "
                f"so are others (spectral radius {rho_forward:.4g} > 1 for deviations from it), so its impulse "
                "responses and moments are one arbitrary choice. See MSDSGEResult.determinacy.",
                RuntimeWarning,
                stacklevel=2,
            )

        # 6. Ergodic distribution and unconditional moments
        bar_y, var_y = _compute_ergodic_moments(
            T_list, R_list, c_list, P, pi_infty, M1, M2, rho_M1, rho_M2, Sigma_eps
        )

    else:
        # A non-solution has no implied equilibrium stability or ergodic moments.
        R_list = [np.full((n, n_shk), np.nan) for _ in range(S)]
        c_list = [np.full(n, np.nan) for _ in range(S)]
        M1 = np.full((S * n, S * n), np.nan)
        M2 = np.full((S * n**2, S * n**2), np.nan)
        rho_M1 = rho_M2 = float("nan")
        mean_square_stable = False
        bar_y, var_y = np.full(n, np.nan), np.full((n, n), np.nan)

    ergodic_dist_series = pd.Series(pi_infty, index=list(reg_names_tuple), name="ergodic_probability")
    ergodic_mean_series = pd.Series(bar_y, index=list(var_names_tuple), name="ergodic_mean")
    ergodic_cov_df = pd.DataFrame(var_y, index=list(var_names_tuple), columns=list(var_names_tuple))

    # Construct dual-keyed dictionaries via _RegimeDict keeping len(dict) == S
    T_dict = _RegimeDict({i: T_list[i] for i in range(S)}, regime_names=reg_names_tuple)
    R_dict = _RegimeDict({i: R_list[i] for i in range(S)}, regime_names=reg_names_tuple)
    c_dict = _RegimeDict({i: c_list[i] for i in range(S)}, regime_names=reg_names_tuple)

    return MSDSGEResult(
        T=T_dict,
        R=R_dict,
        c=c_dict,
        transition_matrix=P,
        ergodic_distribution=ergodic_dist_series,
        ergodic_mean=ergodic_mean_series,
        ergodic_cov=ergodic_cov_df,
        variables=var_names_tuple,
        shocks=shk_names_tuple,
        regime_names=reg_names_tuple,
        converged=converged,
        iterations=iters,
        diff=diff,
        mean_square_stable=mean_square_stable,
        spectral_radius_mss=rho_M2,
        spectral_radius_mean=rho_M1,
        solver_method=used_method,
        M1=M1,
        M2=M2,
        relative_residual=relative_residual,
        determinacy=determinacy,
        spectral_radius_forward=rho_forward,
        shock_cov=Sigma_eps,
    )
