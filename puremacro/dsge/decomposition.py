"""Dynare-parity Forecast Error Variance Decomposition (FEVD) and Historical Shock Decomposition.

Companion state-space representation, in the timing the model *reports* its
variables (what ``irf()`` / ``simulate()`` / ``theoretical_moments()`` use):
    x_{t+1} = A @ x_t + B @ u_t
    y_t     = y_s + C @ x_t + D @ u_t

Under Dynare timing (``build_dynare`` / ``load_mod``) ``x_t`` is the lagged
state ``s_{t-1}`` and ``(C, D) = (ghx, ghu)``. Under Klein timing (``build``)
``x_t`` is the state itself and ``(C, D) = ([I; F], [0; L])``, so the state
rows are known one period ahead and carry no impact loading.

Vector Moving Average (VMA) representation:
    Psi_0 = D
    Psi_k = C @ (A^(k-1)) @ B   for k >= 1

Variance shares at finite horizon h (Dynare's conditional variance decomposition):
    V_{i, j}(h) = sum_{k=0}^{h-1} (Psi_k[i, j])^2 * sigma_j^2
    MSE_i(h)    = sum_j V_{i, j}(h)
    Share_{i, j}(h) = V_{i, j}(h) / MSE_i(h)

A row with MSE_i(h) = 0 has no defined shares: it is reported as NaN (with a
ZeroVarianceWarning), never padded with a uniform 1/n_shocks.

Asymptotic variance shares (horizon = None or np.inf) via discrete Lyapunov:
    Sigma_{s, j} = solve_discrete_lyapunov(A, sigma_j^2 * (B_{:, j} @ B_{:, j}^T))
    V_{i, j}(inf) = sigma_j^2 * (D[i, j]^2) + [C @ Sigma_{s, j} @ C^T]_{i, i}

Historical Shock Decomposition:
    Runs the Kalman smoother to extract smoothed states s_hat_t and shocks
    u_hat_t, then simulates the path of each individual shock, the initial
    state decay (C A^t x_0) and the steady state:
        recon_t = steady_state + C @ A^t @ x_0 + sum_{j} shock_j(t)
    ``recon_t`` is the model's own reconstruction. The column labelled
    'actual' always holds the caller's observed data, never the
    reconstruction, and a 'residual' column carries what the model cannot
    explain, so the adding-up identity

        steady_state + initial_condition + sum_j shock_j + residual == actual

    is checked against the data the user supplied. ``residual`` is the
    smoothed measurement error: it is at round-off level when the model can
    reproduce the data exactly (as many shocks as observables, no measurement
    error) and materially non-zero otherwise -- a warning is issued in that
    case rather than the mismatch being absorbed into 'actual'.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg

from puremacro._warnings import _caller_stacklevel
from puremacro.dsge._moments import (
    _ordered_impulses, conditional_fevd, roundoff_variance_floor,
)
from puremacro.dsge.build import _mapped_sigmas
from puremacro.reports import (
    _df_to_latex, _df_to_markdown, _df_to_typst, latex_escape, typst_escape,
)
from puremacro.state_space import StateSpaceModel

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class FEVDResult:
    """Forecast Error Variance Decomposition (FEVD) result container.

    Attributes
    ----------
    table : pd.DataFrame
        Multi-index DataFrame with index ('Variable', 'Horizon') and columns
        corresponding to structural shock names. Rows record the fraction of
        forecast error variance attributed to each shock.
    horizons : list[int]
        Evaluation horizons specified for the decomposition.
    variable_names : list[str]
        Names of endogenous variables included in the decomposition.
    shock_names : list[str]
        Names of structural innovations.
    orthogonalization : str or None
        ``"cholesky"`` when the innovations are correlated and the shares are
        those of the Cholesky factor in the order of ``shock_names``: each
        shock is credited with what it adds to the shocks before it, so another
        order gives other shares. None for uncorrelated innovations.
    """

    table: pd.DataFrame
    horizons: list[int | None]
    variable_names: list[str]
    shock_names: list[str]
    orthogonalization: str | None = None

    def __post_init__(self) -> None:
        if self.table is not None and not self.table.empty:
            block = self.table[self.shock_names]
            # Rows whose forecast-error variance is zero carry NaN shares
            # (undefined), so the invariant is checked on the defined rows.
            defined = block.notna().all(axis=1)
            if not bool(defined.any()):
                return
            row_sums = block[defined].sum(axis=1)
            # Check invariant: row sums must equal 1.0 (or 100.0) within machine precision
            diff_one = np.abs(row_sums - 1.0)
            diff_hundred = np.abs(row_sums - 100.0)
            if np.min([np.max(diff_one), np.max(diff_hundred)]) > 1e-5:
                raise ValueError(
                    f"FEVD invariant violated: variance shares across shocks must sum to 1.0 (or 100%). "
                    f"Max deviation: {np.min([np.max(diff_one), np.max(diff_hundred)]):.3e}"
                )

    def to_frame(self) -> pd.DataFrame:
        """Return the multi-index FEVD table as a DataFrame."""
        return self.table.copy()

    def _ordering_note(self) -> str:
        return (f"Correlated shocks, Cholesky order: {', '.join(self.shock_names)}. "
                "Another order gives other shares.")

    def summary(self) -> str:
        """Render a Dynare-style text summary of the variance decomposition."""
        lines = [
            "FORECAST ERROR VARIANCE DECOMPOSITION (Dynare Format)",
            "=" * 72,
            *([self._ordering_note()] if self.orthogonalization else []),
            self.table.round(6).to_string(),
            "=" * 72,
        ]
        return "\n".join(lines)

    def to_markdown(self, **kwargs) -> str:
        """Export FEVD table to Markdown format, with the Cholesky ordering
        below it when the shocks are correlated."""
        table = _df_to_markdown(self.table, **kwargs)
        return f"{table}\n\n{self._ordering_note()}" if self.orthogonalization else table

    def to_latex(self, **kwargs) -> str:
        """Export FEVD table to LaTeX tabular format, with the Cholesky
        ordering below it when the shocks are correlated."""
        table = _df_to_latex(self.table, **kwargs)
        if not self.orthogonalization:
            return table
        return f"{table}\n\n\\smallskip\n{latex_escape(self._ordering_note())}"

    def to_typst(self, **kwargs) -> str:
        """Export FEVD table to Typst table format, with the Cholesky ordering
        below it when the shocks are correlated."""
        table = _df_to_typst(self.table, **kwargs)
        return f"{table}\n\n{typst_escape(self._ordering_note())}" if self.orthogonalization else table

    def plot(
        self,
        variables: Sequence[str] | str | None = None,
        style: str = "publication",
    ) -> Figure:
        """Generate stacked-bar / stacked-area plots of variance shares across horizons.

        Parameters
        ----------
        variables : Sequence[str] | str, optional
            Subset of variables to plot. Defaults to all variables (up to 9).
        style : str, default 'publication'
            Visual styling theme.

        Returns
        -------
        matplotlib.figure.Figure
            Figure containing the FEVD plots.
        """
        import matplotlib.pyplot as plt
        from puremacro.plot import _palette

        if variables is None:
            vars_to_plot = list(self.variable_names[:9])
        elif isinstance(variables, str):
            vars_to_plot = [variables]
        else:
            vars_to_plot = list(variables)

        n_vars = len(vars_to_plot)
        if n_vars == 0:
            raise ValueError("No variables specified for plotting.")

        ncols = min(3, n_vars)
        nrows = int(np.ceil(n_vars / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.6 * ncols, 3.4 * nrows), squeeze=False
        )

        n_shocks = len(self.shock_names)
        colors = _palette(n_shocks)

        for idx, var in enumerate(vars_to_plot):
            ax = axes.flatten()[idx]
            if var not in self.table.index.levels[0]:
                continue
            sub = self.table.loc[var]
            h_labels = [
                r"$\infty$" if str(h) in ("None", "inf", "Infinity") else str(h)
                for h in sub.index
            ]
            x_pos = np.arange(len(h_labels))

            bottom = np.zeros(len(h_labels))
            for s_idx, shk in enumerate(self.shock_names):
                shares = np.nan_to_num(sub[shk].to_numpy(dtype=float), nan=0.0)
                ax.bar(
                    x_pos,
                    shares,
                    bottom=bottom,
                    label=shk,
                    color=colors[s_idx % len(colors)],
                    edgecolor="white",
                    linewidth=0.5,
                )
                bottom += shares

            ax.set_xticks(x_pos)
            ax.set_xticklabels(h_labels)
            ax.set_ylim(0.0, 1.0)
            ax.set_title(f"{var}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Horizon")
            ax.set_ylabel("Variance share")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle=":", alpha=0.5)

        # Hide any unused subplots
        for idx in range(n_vars, nrows * ncols):
            axes.flatten()[idx].set_visible(False)

        # Add single legend to top plot or figure
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=min(n_shocks, 7),
                frameon=False,
            )

        fig.tight_layout()
        return fig


@dataclass(frozen=True)
class ShockDecompResult:
    """Historical Shock Decomposition result container.

    Attributes
    ----------
    components : dict[str, pd.DataFrame]
        Dictionary mapping each endogenous variable name to a DataFrame with
        one column per structural shock plus 'initial_condition',
        'steady_state', 'residual' and 'actual'.

        'actual' is the caller's own observed series for every variable that
        appears in the data (and the model's reconstruction for the
        unobserved ones). 'residual' is what the smoothed model path cannot
        reproduce, so that

            steady_state + initial_condition + sum(shocks) + residual == actual

        holds period by period, to machine precision, against the *data*.
        A large 'residual' means the model cannot explain the observations
        with the shocks it has; :func:`compute_shock_decomposition` warns when
        that happens.
    variable_names : list[str]
        Names of endogenous variables decomposed.
    shock_names : list[str]
        Names of structural shocks.
    smoothed_shocks : pd.DataFrame
        DataFrame of recovered smoothed shocks u_hat_t (periods x shocks).

    Notes
    -----
    Periods whose 'actual' entry is missing (NaN) are excluded from the
    adding-up check -- there is no observation to check against. The Kalman
    smoother still interpolates the model path through them, and
    :meth:`summary` reports how many periods were excluded.
    """

    components: dict[str, pd.DataFrame]
    variable_names: list[str]
    shock_names: list[str]
    smoothed_shocks: pd.DataFrame

    def __post_init__(self) -> None:
        # Adding-up invariant, checked against the *observed* series:
        #   steady_state + initial_condition + sum(shocks) + residual == actual
        # The tolerance is relative to the level of the series, so it does not
        # become vacuous for data measured in large units.
        for var in self.variable_names:
            if var not in self.components:
                continue
            df = self.components[var]
            recon = (
                df["steady_state"]
                + df["initial_condition"]
                + df[self.shock_names].sum(axis=1)
            )
            if "residual" in df.columns:
                recon = recon + df["residual"]
            actual = df["actual"]
            gap = np.abs((recon - actual).to_numpy(dtype=float))
            finite = np.isfinite(gap)
            if not finite.any():
                continue
            err = float(np.max(gap[finite]))
            scale = float(np.max(np.abs(actual.to_numpy(dtype=float))[finite]))
            tol = 1e-10 * max(scale, 1.0)
            if err > tol:
                raise ValueError(
                    f"Historical shock decomposition invariant violated for '{var}': "
                    f"steady_state + initial_condition + sum(shocks) + residual "
                    f"differs from the observed series by max={err:.3e}, above the "
                    f"{tol:.3e} tolerance (1e-10 relative to a series level of {scale:.3e})."
                )

    def to_frame(self, variable: str) -> pd.DataFrame:
        """Return the decomposition table for a specific variable."""
        if variable not in self.components:
            raise KeyError(
                f"Variable {variable!r} not found in decomposition components. "
                f"Available: {self.variable_names}"
            )
        return self.components[variable].copy()

    def summary(self, variable: str | None = None) -> str:
        """Render text summary of the historical shock decomposition."""
        target_var = variable if variable is not None else self.variable_names[0]
        df = self.to_frame(target_var)
        lines = [
            f"HISTORICAL SHOCK DECOMPOSITION: {target_var}",
            "=" * 72,
            df.round(6).to_string(),
            "-" * 72,
        ]
        actual = df["actual"].to_numpy(dtype=float)
        n_missing = int(np.count_nonzero(~np.isfinite(actual)))
        if "residual" in df.columns:
            resid = np.abs(df["residual"].to_numpy(dtype=float))
            resid = resid[np.isfinite(resid)]
            max_resid = float(np.max(resid)) if resid.size else 0.0
            lines.append(
                f"unexplained residual (max |actual - reconstruction|): {max_resid:.3e}"
            )
        lines.append(
            f"periods excluded from the adding-up check (missing 'actual'): {n_missing}"
        )
        lines.append("=" * 72)
        return "\n".join(lines)

    def _named_table(self, variable: str | None, options: dict) -> tuple[pd.DataFrame, dict]:
        """The table of ``variable``, by default the first of the model, and its name as the title."""
        name = variable if variable is not None else self.variable_names[0]
        return self.to_frame(name), {"title": f"Shock decomposition: {name}", **options}

    def to_markdown(self, variable: str | None = None, **kwargs) -> str:
        """Export the table of ``variable`` to Markdown, under a line with its name.

        The default is the first variable of the model, observed or not.
        """
        table, kwargs = self._named_table(variable, kwargs)
        return _df_to_markdown(table, **kwargs)

    def to_latex(self, variable: str | None = None, **kwargs) -> str:
        """Export the table of ``variable`` to LaTeX tabular, with its name in the first row.

        The default is the first variable of the model, observed or not.
        """
        table, kwargs = self._named_table(variable, kwargs)
        return _df_to_latex(table, **kwargs)

    def to_typst(self, variable: str | None = None, **kwargs) -> str:
        """Export the table of ``variable`` to Typst table, with its name in the first row.

        The default is the first variable of the model, observed or not.
        """
        table, kwargs = self._named_table(variable, kwargs)
        return _df_to_typst(table, **kwargs)

    def plot(
        self,
        variable: str,
        style: str = "publication",
    ) -> Figure:
        """Stacked-bar chart of historical shock contributions overlaid with actual data.

        Parameters
        ----------
        variable : str
            Endogenous variable to plot.
        style : str, default 'publication'
            Visual styling theme.

        Returns
        -------
        matplotlib.figure.Figure
            Figure with the stacked historical shock decomposition.
        """
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        from puremacro.plot import _new_ax, _palette

        df = self.to_frame(variable)
        T = len(df)
        t = np.arange(T) if isinstance(df.index, pd.RangeIndex) else df.index

        # Bar width is in data units. On a date axis one data unit is one DAY,
        # so the matplotlib default of 0.8 draws a 0.8-day sliver for quarterly
        # or monthly data: scale it by the actual spacing of the index.
        width = 0.8
        if not isinstance(df.index, pd.RangeIndex) and T > 1:
            try:
                pos = mdates.date2num(pd.DatetimeIndex(df.index).to_pydatetime())
                spacing = float(np.median(np.diff(np.asarray(pos, dtype=float))))
                if np.isfinite(spacing) and spacing > 0.0:
                    width = 0.8 * spacing
            except (TypeError, ValueError, Exception):
                pass

        fig, ax = _new_ax(None, figsize=(8.0, 4.4))

        comp_names = list(self.shock_names) + ["initial_condition"]
        # The residual is only a component when it is visible; drawing it keeps
        # the stacked bars adding up to the black 'actual' line.
        if "residual" in df.columns:
            resid = np.abs(df["residual"].to_numpy(dtype=float))
            actual_scale = np.nanmax(np.abs(df["actual"].to_numpy(dtype=float)))
            ref = max(float(actual_scale) if np.isfinite(actual_scale) else 0.0, 1.0)
            if np.nanmax(resid) > 1e-8 * ref:
                comp_names.append("residual")
        colors = _palette(len(comp_names))

        pos_bottom = np.zeros(T)
        neg_bottom = np.zeros(T)

        for idx, comp in enumerate(comp_names):
            vals = df[comp].to_numpy()
            pos_vals = np.where(vals > 0, vals, 0.0)
            neg_vals = np.where(vals < 0, vals, 0.0)

            c = colors[idx % len(colors)]
            ax.bar(
                t,
                pos_vals,
                width=width,
                bottom=pos_bottom,
                label=comp,
                color=c,
                edgecolor="none",
                alpha=0.85,
            )
            pos_bottom += pos_vals

            ax.bar(
                t,
                neg_vals,
                width=width,
                bottom=neg_bottom,
                color=c,
                edgecolor="none",
                alpha=0.85,
            )
            neg_bottom += neg_vals

        # Actual deviation from steady state
        actual_dev = (df["actual"] - df["steady_state"]).to_numpy()
        ax.plot(
            t,
            actual_dev,
            color="black",
            linewidth=1.8,
            label=f"Actual ({variable} - SS)",
        )
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

        ax.set_title(
            f"Historical Shock Decomposition: {variable}",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Period")
        ax.set_ylabel("Deviation from Steady State")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

        fig.tight_layout()
        return fig


def _extract_companion_matrices(
    model: Any,
    sigma: float | Mapping[str, float] | Sequence[float] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    list[str],
    list[str],
    np.ndarray,
]:
    """Extract ``(A, B, C, D, ys, variables, shocks, states, sigma_u)``.

    ``(A, B, C, D)`` is the companion form of the reported vector *in the
    timing the model reports it*: ``x_{t+1} = A x_t + B u_t`` and
    ``v_t = ys + C x_t + D u_t``. For ``build_dynare`` / ``load_mod`` models
    that is Dynare's ``(ghx, ghu)``; for ``build`` (Klein timing) models it is
    ``([I; F], [0; L])``, matching ``irf()`` / ``simulate()`` /
    ``theoretical_moments()``. ``sigma_u`` is the full innovation covariance,
    correlations included.
    """
    # Case 1: SWResult (from puremacro.dsge.smets_wouters.solve_sw07)
    if hasattr(model, "Impact") and hasattr(model, "state_names") and hasattr(model, "control_names"):
        states = list(model.state_names)
        controls = list(model.control_names)
        variables = states + controls
        shocks = list(model.shock_names)
        n_s = len(states)
        A = np.asarray(model.G[:n_s, :n_s], dtype=float)
        B = np.asarray(model.Impact[:n_s, :], dtype=float)
        C = np.asarray(model.G[:, :n_s], dtype=float)
        D = np.asarray(model.Impact, dtype=float)
        ys = np.zeros(len(variables))

        from puremacro.dsge.smets_wouters import SW07_SHOCK_STDS

        if sigma is None:
            sigmas = np.array([SW07_SHOCK_STDS.get(s, 1.0) for s in shocks], dtype=float)
        elif isinstance(sigma, Mapping):
            sigmas = _mapped_sigmas(sigma, shocks, [SW07_SHOCK_STDS.get(s, 1.0) for s in shocks])
        elif isinstance(sigma, (int, float)):
            sigmas = np.full(len(shocks), float(sigma))
        else:
            sigmas = np.asarray(sigma, dtype=float)

        return A, B, C, D, ys, variables, shocks, states, np.diag(sigmas ** 2)

    # Case 2: LinearModel (from puremacro.dsge.build or load_mod) or DynareDR
    if hasattr(model, "decision_rules"):
        dr = model.decision_rules()
    elif hasattr(model, "dynare_dr") and model.dynare_dr is not None:
        dr = model.dynare_dr
    elif hasattr(model, "ghx") and hasattr(model, "ghu"):
        dr = model
    else:
        raise TypeError(
            f"Unsupported model type {type(model).__name__}: expected LinearModel, DynareDR, or SWResult."
        )

    states = list(dr.state_variables)
    variables = list(dr.variable_names)
    shocks = list(dr.shock_names)

    A = dr.ghx.loc[states, states].to_numpy(dtype=float)
    B = dr.ghu.loc[states, shocks].to_numpy(dtype=float)
    C = dr.ghx.loc[variables, states].to_numpy(dtype=float)
    D = dr.ghu.loc[variables, shocks].to_numpy(dtype=float)

    # ``decision_rules()`` is always Dynare-timed: its state rows are the
    # *end-of-period* state x_{t+1} = G x_t + N u_t. A model built with
    # ``build`` reports the state itself at t, so its loadings are
    # ([I; F], [0; L]) -- using ghx/ghu there would date every state row one
    # period later than the control rows and than the model's own moments.
    # For ``build_dynare`` / ``load_mod`` ``_reported_loadings()`` returns
    # exactly ([G; F], [N; L]) = (ghx, ghu), so those results are unchanged.
    if hasattr(model, "_reported_loadings") and hasattr(model, "controls"):
        M_x, M_u = model._reported_loadings()
        order_vars = list(model.states) + list(model.controls)
        try:
            idx = [order_vars.index(v) for v in variables]
        except ValueError:
            idx = None
        if idx is not None and np.shape(M_x)[0] == len(order_vars):
            C = np.asarray(M_x, dtype=float)[idx]
            D = np.asarray(M_u, dtype=float)[idx]

    if hasattr(dr, "ys") and dr.ys is not None:
        ys = dr.ys.loc[variables].to_numpy(dtype=float)
    else:
        ys = np.zeros(len(variables))

    # Innovation covariance. An explicit ``sigma=`` is always diagonal (it is
    # a set of standard deviations); a covariance declared with the model
    # (``shocks`` block / ``shock_cov=``) is carried through in full, including
    # the correlations that ``np.sqrt(np.diag(...))`` used to discard.
    n_u = len(shocks)
    declared = None
    for attr in ("_shock_cov", "shock_cov"):
        cov = getattr(model, attr, None)
        if cov is not None:
            cov = np.asarray(cov, dtype=float)
            if cov.shape == (n_u, n_u):
                declared = 0.5 * (cov + cov.T)
            break
    if sigma is not None:
        if isinstance(sigma, Mapping):
            # A mapping replaces the shocks it names, not the others' sizes.
            others = np.ones(n_u) if declared is None else np.sqrt(np.clip(np.diag(declared), 0.0, None))
            sigmas = _mapped_sigmas(sigma, shocks, others)
        elif isinstance(sigma, (int, float)):
            sigmas = np.full(n_u, float(sigma))
        else:
            sigmas = np.asarray(sigma, dtype=float)
        return A, B, C, D, ys, variables, shocks, states, np.diag(sigmas ** 2)
    if declared is not None:
        return A, B, C, D, ys, variables, shocks, states, declared

    if (
        hasattr(model, "_params")
        and isinstance(model._params, dict)
        and getattr(model, "_dag", None) is None
    ):
        p = model._params
        sig_list: list[float] = []
        for s in shocks:
            val = p.get(f"stderr_{s}", p.get(f"sigma_{s}", p.get(s, 1.0)))
            sig_list.append(float(val) if val is not None else 1.0)
        sigmas = np.array(sig_list, dtype=float)
    else:
        sigmas = np.ones(n_u, dtype=float)

    return A, B, C, D, ys, variables, shocks, states, np.diag(sigmas ** 2)


def compute_fevd(
    model: Any,
    horizons: Sequence[int | None] | None = None,
    *,
    sigma: float | Mapping[str, float] | Sequence[float] | None = None,
    orthogonalization: str | None = None,
) -> FEVDResult:
    """Compute Forecast Error Variance Decomposition (FEVD) matching Dynare parity.

    Parameters
    ----------
    model : LinearModel, DynareDR, or SWResult
        Solved DSGE model.
    horizons : Sequence[int | None], optional
        Forecast horizons to evaluate. None or np.inf indicates asymptotic
        unconditional variance shares computed via the discrete Lyapunov equation.
        Defaults to (1, 4, 8, 16, 32, None).
    sigma : float | Mapping[str, float] | Sequence[float], optional
        Shock standard deviations. Defaults to the shock covariance declared
        with the model (``shocks`` block / ``shock_cov=``) or 1.0. A mapping
        replaces the values of the shocks it names; the others keep theirs.
        The shocks are then uncorrelated, whatever the model declares.
    orthogonalization : {None, "cholesky"}, optional
        What to do with correlated innovations. None refuses them.
        ``"cholesky"`` uses the lower Cholesky factor in declaration order, the
        convention of :meth:`~puremacro.dsge.LinearModel.fevd` and of Dynare;
        the shares then depend on that order.

    Returns
    -------
    FEVDResult
        Frozen dataclass with multi-index DataFrame ('Variable', 'Horizon')
        and export / plotting methods. Shares are fractions summing to 1;
        a variable with zero forecast-error variance at a horizon has NaN
        shares there (and a ``ZeroVarianceWarning`` is issued).

    Raises
    ------
    ValueError
        If the model declares correlated innovations and no
        ``orthogonalization`` is given (a variance decomposition per shock is
        not defined without such a convention), if an asymptotic horizon is requested for a model with a
        unit or explosive root (the unconditional variance is infinite), or if
        a horizon is not a positive integer.

    Notes
    -----
    The decomposition is stated in the timing the model reports its variables
    in -- the same timing as :meth:`~puremacro.dsge.LinearModel.irf`,
    ``simulate`` and ``theoretical_moments``. For a Klein-timed model built
    with :func:`~puremacro.dsge.build`, the state rows are predetermined, so
    their one-step forecast error is exactly zero and their ``h = 1`` shares
    are undefined (NaN).
    """
    (
        A,
        B,
        C,
        D,
        ys,
        variables,
        shocks,
        states,
        sigma_u,
    ) = _extract_companion_matrices(model, sigma)

    if horizons is None:
        eval_horizons: list[int | None] = [1, 4, 8, 16, 32, None]
    else:
        eval_horizons = list(horizons)

    if orthogonalization not in (None, "cholesky"):
        raise ValueError(
            f"orthogonalization must be None or 'cholesky', got {orthogonalization!r}"
        )
    floor = roundoff_variance_floor(model, variables, sigma_u)
    correlated = bool(np.any(sigma_u != np.diag(np.diag(sigma_u))))
    if correlated and orthogonalization == "cholesky":
        impulses = _ordered_impulses(sigma_u)
        B, D, sigma_u = B @ impulses, D @ impulses, np.ones(len(shocks))
    df_fevd = conditional_fevd(
        A, B, C, D, sigma_u, eval_horizons, variables, shocks, floor=floor,
    )

    return FEVDResult(
        table=df_fevd,
        horizons=[h for h in eval_horizons],
        variable_names=list(variables),
        shock_names=list(shocks),
        orthogonalization="cholesky" if correlated else None,
    )


def _decompose_path(
    companion: tuple,
    observed: pd.DataFrame,
    *,
    intercept: np.ndarray,
    trend: Mapping[str, np.ndarray],
    x0: np.ndarray,
    u: np.ndarray,
    noisy: Sequence[str] = (),
) -> ShockDecompResult:
    """Split the model path generated by ``x0`` and ``u`` shock by shock.

    ``intercept`` holds the constant of the measurement equation for every
    model variable, in the model's units; ``trend`` the deterministic trend of
    the observables that have one. ``noisy`` names the observables with
    measurement error, whose residual is expected and not warned about.
    """
    A, B, C, D, _, variables, shocks, states, _ = companion
    n_s, n_t = len(states), len(observed)

    # C A^t x_0 and, for each shock j, sum_k Psi_k[:, j] u_{t-k,j}.
    y_init = np.zeros((n_t, len(variables)))
    x = np.asarray(x0, dtype=float).copy()
    for t in range(n_t):
        y_init[t] = C @ x
        x = A @ x
    y_shk: dict[str, np.ndarray] = {}
    for j, s in enumerate(shocks):
        path = np.zeros((n_t, len(variables)))
        x = np.zeros(n_s)
        for t in range(n_t):
            path[t] = C @ x + D[:, j] * u[t, j]
            x = A @ x + B[:, j] * u[t, j]
        y_shk[s] = path

    components: dict[str, pd.DataFrame] = {}
    unexplained: list[tuple[str, float, float]] = []
    for i, var in enumerate(variables):
        df_var = pd.DataFrame(index=observed.index)
        for s in shocks:
            df_var[s] = y_shk[s][:, i]
        df_var["initial_condition"] = y_init[:, i]
        constant = intercept[i] + trend.get(var, np.zeros(n_t))
        df_var["steady_state"] = constant

        recon = (
            df_var["steady_state"]
            + df_var["initial_condition"]
            + df_var[shocks].sum(axis=1)
        ).to_numpy(dtype=float)

        # The observed series goes into 'actual' unconditionally: replacing it
        # with the model's own reconstruction would make the adding-up
        # invariant an algebraic identity that could never fail.
        is_observed = var in observed.columns
        actual = np.asarray(observed[var], dtype=float) if is_observed else recon
        residual = actual - recon
        df_var["residual"] = residual
        df_var["actual"] = actual

        if is_observed and var not in noisy:
            finite = np.isfinite(residual)
            if finite.any():
                max_resid = float(np.max(np.abs(residual[finite])))
                scale = float(np.max(np.abs((actual - constant)[finite])))
                if max_resid > 1e-8 * max(scale, 1e-12):
                    unexplained.append((var, max_resid, scale))

        components[var] = df_var

    if unexplained:
        unexplained.sort(key=lambda item: -item[1])
        shown = ", ".join(
            f"{v} (max|residual|={r:.3e} vs series range {sc:.3e})"
            for v, r, sc in unexplained[:5]
        )
        more = "" if len(unexplained) <= 5 else f" (+{len(unexplained) - 5} more)"
        warnings.warn(
            "compute_shock_decomposition: the smoothed model path does not "
            f"reproduce the observed data for {shown}{more}. The shock "
            "contributions, the initial condition and the steady state "
            "therefore do not add up to 'actual' on their own; the gap is "
            "reported in the 'residual' column. This is expected when there "
            "are more observed series than structural shocks, and a sign of "
            "misspecification otherwise.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )

    return ShockDecompResult(
        components=components,
        variable_names=list(variables),
        shock_names=list(shocks),
        smoothed_shocks=pd.DataFrame(
            np.asarray(u, dtype=float), index=observed.index, columns=shocks
        ),
    )


def _measurement_constants(
    model: Any, companion: tuple, prefilter: bool,
) -> np.ndarray:
    """The measurement intercept of every model variable, in its own units:
    the steady state, its log for a log-unit variable, 0 under prefilter."""
    from puremacro.dsge.observation import make_state_space_from_varobs

    ssm = make_state_space_from_varobs(model, companion[5], prefilter=prefilter)
    assert ssm.d is not None
    return ssm.d


def _decompose_smoother_run(run: Any, *, initial_state=None, sigma=None) -> ShockDecompResult:
    """Decomposition of a :class:`SmootherResult` with that run's own shocks."""
    from puremacro.dsge.smoother import _run_compromise

    cfg = run._settings
    model, observed = run._model, run._data
    ssm = cfg["ssm"]
    companion = _extract_companion_matrices(model, sigma)
    n_s = len(companion[7])
    x0, u, names = cfg["x0"], cfg["u"], cfg["varobs"]
    if initial_state is not None or sigma is not None:
        Q = ssm.Q if sigma is None else np.asarray(companion[8], dtype=float)
        ssm = StateSpaceModel(T=ssm.T, Z=ssm.Z, Q=Q, H=ssm.H, R=ssm.R, c=ssm.c, d=ssm.d)
        a0, P0 = cfg["a0"], cfg["P0"]
        if initial_state is not None:
            a0, P0 = _known_initial_state(initial_state, companion, Q)
        y = observed.to_numpy(dtype=float) - cfg["trend"]
        a_smooth = _run_compromise(y, ssm, a0, P0)["a_smooth"]
        x0, u = a_smooth[0, :n_s], a_smooth[:, n_s:]
    return _decompose_path(
        companion, observed,
        intercept=_measurement_constants(model, companion, cfg["prefilter"]),
        trend={v: cfg["trend"][:, i] for i, v in enumerate(names)},
        x0=x0, u=u,
        noisy=[v for i, v in enumerate(names) if ssm.H[i, i] > 0.0],
    )


def _known_initial_state(initial_state, companion: tuple, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(a0, P0)`` of ``[x_0; u_0]`` when ``x_0`` is given, by position or by name."""
    from ._path_inputs import align_states

    variables, states = companion[5], companion[7]
    n_s = len(states)
    named = align_states(initial_state, states, variables, "initial_state")
    x0 = named if named is not None else np.asarray(initial_state, dtype=float).ravel()
    if x0.shape != (n_s,):
        raise ValueError(
            f"initial_state must have one entry per model state ({n_s}); got {x0.shape[0]}"
        )
    n_u = Q.shape[0]
    return (
        np.concatenate([x0, np.zeros(n_u)]),
        scipy.linalg.block_diag(np.zeros((n_s, n_s)), Q),
    )


def compute_shock_decomposition(
    model: Any,
    data: pd.DataFrame,
    initial_state: np.ndarray | None = None,
    *,
    sigma: float | Mapping[str, float] | Sequence[float] | None = None,
    varobs: Sequence[str] | None = None,
    shock_cov: np.ndarray | None = None,
    measurement_error: Mapping[str, float] | None = None,
    prefilter: bool = False,
    observation_trends: Mapping[str, float] | None = None,
) -> ShockDecompResult:
    """Compute Historical Shock Decomposition using the Kalman smoother.

    To decompose the output of a smoother you have already run, call
    ``SmootherResult.shock_decomposition()``: it reuses that run's shocks and
    initial state. This function runs the same smoother itself, with the
    settings given here.

    Parameters
    ----------
    model : LinearModel, DynareDR, or SWResult
        Solved DSGE model. A DynareDR dates its states at the end of the
        period, one period earlier than a :func:`~puremacro.dsge.build` model:
        pass that model itself when ``data`` contains one of its states.
    data : pd.DataFrame
        Observed time-series data with column names matching model variables,
        in the units of the measurement equation: levels for
        ``units[name] == "level"`` (``load_mod``, ``build_dynare``), logs for
        ``"log"`` (the default of :func:`~puremacro.dsge.build`).
    initial_state : np.ndarray, optional
        Initial state vector x_0 at t=0 (before the t=0 innovation), in
        deviations from the steady state, in the order of the model's states or
        labelled by variable name. If None, estimated via the Kalman
        smoother, which starts from the unconditional distribution, or from
        the exact diffuse prior along unit roots.
    sigma : float | Mapping[str, float] | Sequence[float], optional
        Shock standard deviations. Defaults to the covariance declared with
        the model (correlations included). A mapping replaces the values of
        the shocks it names; the others keep theirs, without correlations.
    varobs : Sequence[str], optional
        Columns of ``data`` that are observed. Defaults to every column that
        is a model variable.
    shock_cov, measurement_error, prefilter, observation_trends
        The measurement equation, as in
        :func:`~puremacro.dsge.smooth_model`. ``shock_cov`` and ``sigma`` are
        two ways to give the same covariance; pass one of them.

    Returns
    -------
    ShockDecompResult
        Frozen dataclass with per-variable decomposition components, smoothed
        shocks, and publication-ready export and plotting tools.

    Notes
    -----
    The shocks are the Kalman *smoother*'s estimates ``E[u_t | y_{1:T}]``,
    which weight each shock direction by its declared variance. There is no
    "exact projection" shortcut: solving ``D_obs u_t = y_t - ys - C_obs x_t``
    by least squares picks the minimum-norm solution whenever there are fewer
    observables than shocks, which is exact by construction (so the shortcut
    always fires) and splits every movement evenly across shock directions
    regardless of how large or small their declared standard deviations are.

    Contributions are attributed to the shocks as declared. When their
    innovations are correlated, a shock's contribution is that of its own
    smoothed innovation; it is not orthogonalised, unlike the Cholesky shares
    :meth:`~puremacro.dsge.LinearModel.fevd` reports for such a model.

    The ``steady_state`` column is the constant of the measurement equation:
    the steady state (its log for a log-unit variable, 0 under
    ``prefilter=True``) plus the declared observation trend.

    The decomposition is stated in the timing the model reports its variables
    in, so ``data`` must be in the same timing as :meth:`simulate` /
    :meth:`irf` output (plus that constant).

    Because the model reconstruction need not reproduce the observations
    exactly -- more observables than shocks, a mis-specified model, genuine
    measurement error -- the 'actual' column always holds the caller's data
    and the leftover goes into an explicit 'residual' column. Series that
    contradict an identity of the model share the disagreement in proportion
    to their own variance; :func:`~puremacro.dsge.smooth_model` refuses them. A residual that
    is large relative to the series triggers a ``UserWarning`` naming the
    variables concerned, except for the series declared in
    ``measurement_error``, where it is the smoothed measurement error: it
    means the shock contributions on their own do not account for the data.
    """
    from puremacro.dsge.observation import make_state_space_from_varobs
    from puremacro.dsge.smoother import (
        _run_compromise, _trend_matrix, _warn_levels_for_logs, _warn_not_demeaned,
    )

    if sigma is not None and shock_cov is not None:
        raise ValueError(
            "compute_shock_decomposition: pass sigma= (standard deviations) or "
            "shock_cov= (full covariance), not both."
        )
    companion = _extract_companion_matrices(model, sigma)
    variables = companion[5]
    if varobs is not None:
        obs_vars = [str(v) for v in varobs]
        missing = [v for v in obs_vars if v not in data.columns]
        if missing:
            raise ValueError(
                f"data is missing column(s) {missing} for observable(s) {obs_vars}; "
                f"it has {list(data.columns)}"
            )
    else:
        obs_vars = [v for v in variables if v in data.columns]
    if len(obs_vars) == 0:
        raise ValueError(
            f"None of model variables {variables} are found in data columns {list(data.columns)}."
        )
    n_s = len(companion[7])

    ssm = make_state_space_from_varobs(
        model, obs_vars,
        shock_cov=companion[8] if shock_cov is None else shock_cov,
        measurement_error=measurement_error, prefilter=prefilter,
    )
    observed = data[obs_vars]
    trend = _trend_matrix(observation_trends, obs_vars, len(observed))
    y = observed.to_numpy(dtype=float) - trend
    _warn_levels_for_logs("compute_shock_decomposition", model, obs_vars, y, prefilter)
    _warn_not_demeaned(
        "compute_shock_decomposition", obs_vars, y, prefilter, observation_trends)
    noisy = [v for i, v in enumerate(obs_vars) if ssm.H[i, i] > 0.0]

    a0 = P0 = None
    if initial_state is not None:
        a0, P0 = _known_initial_state(initial_state, companion, ssm.Q)
    a_smooth = _run_compromise(y, ssm, a0, P0)["a_smooth"]

    return _decompose_path(
        companion, observed,
        intercept=_measurement_constants(model, companion, prefilter),
        trend={v: trend[:, i] for i, v in enumerate(obs_vars)},
        x0=a_smooth[0, :n_s], u=a_smooth[:, n_s:],
        noisy=noisy,
    )


__all__ = [
    "FEVDResult",
    "ShockDecompResult",
    "compute_fevd",
    "compute_shock_decomposition",
]
