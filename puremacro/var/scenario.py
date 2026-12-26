"""VAR conditional forecasts and structural scenario analysis.

Implements Waggoner & Zha (1999) conditional forecasting on reduced-form and
structural VARs and Antolín-Díaz, Petrella & Rubio-Ramírez (2021, *Journal of
Monetary Economics*) structural scenario analysis with driving vs. non-driving
shocks, explicit shock paths, and Kullback–Leibler plausibility (modesty)
diagnostics calibrated to the APR binomial ``q`` scale.

References
----------
Antolín-Díaz, J., Petrella, I., & Rubio-Ramírez, J. F. (2021).
    Structural scenario analysis with SVARs. *Journal of Monetary Economics*,
    117, 798-815.
Leeper, E. M., & Zha, T. (2003). Modest policy interventions.
    *Journal of Monetary Economics*, 50(8), 1673-1700.
McCulloch, R. E. (1989). Local model influence.
    *Journal of the American Statistical Association*, 84(406), 473-478.
Waggoner, D. F., & Zha, T. (1999). Conditional forecasts in dynamic
    multivariate models. *Review of Economics and Statistics*, 81(4), 639-651.
"""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, qr, solve_triangular
from scipy.stats import norm

from puremacro._linalg import safe_cholesky
from puremacro.var._results import VarEstimateResult

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "LinearPathCondition",
    "ConditionalForecastResult",
    "var_forecast",
    "conditional_forecast",
    "structural_scenario",
]

_MODESTY_FORMULA = (
    "KL = 0.5 * ||eps*||_2^2 = D_KL(N(eps*, I_{nH}) || N(0, I_{nH})); "
    "q = 0.5 * (1 + sqrt(1 - exp(-2 * KL / (n * H)))) "
    "(Antolin-Diaz, Petrella & Rubio-Ramirez 2021, JME; McCulloch 1989)"
)
_RANK_RTOL = 1e-12
_CONS_RTOL = 1e-10
_VALID_STATUSES = frozenset({"exact", "rank_deficient", "infeasible"})
_VALID_NON_DRIVING = frozenset({"unconditional", "zero"})


@dataclass(frozen=True)
class LinearPathCondition:
    """Hard equality between a weighted sum of future observables and a target.

    Each key in ``weights`` is a (variable name or zero-based index, horizon)
    pair. Horizons start at one. For example, weights of 0.25 on the next
    four quarterly rates constrain their arithmetic average.
    """

    weights: Mapping[tuple[str | int, int], float]
    target: float


@dataclass(frozen=True)
class ConditionalForecastResult(_TabularResultMixin):
    """Result container for VAR conditional forecasts and structural scenarios.

    Attributes
    ----------
    conditional : pd.DataFrame
        Conditional forecast mean path of shape ``(horizon, n)``, indexed by
        ``horizon = 1..horizon``. Filled with ``NaN`` when ``status == "infeasible"``.
    unconditional : pd.DataFrame
        Unconditional baseline forecast path of shape ``(horizon, n)``.
    implied_shocks : pd.DataFrame
        Implied structural shock paths ``eps*`` of shape ``(horizon, n)``.
        Filled with ``NaN`` when ``status == "infeasible"``.
    conditional_cov : np.ndarray
        Stacked Gaussian conditional covariance matrix of future observables
        over ``(horizon * n, horizon * n)`` ordered by horizon major, variable
        minor. Filled with ``NaN`` when ``status == "infeasible"``.
    conditional_sd : pd.DataFrame
        Pointwise conditional forecast standard deviations of shape
        ``(horizon, n)``.
    bands : dict[str, pd.DataFrame] or None
        Central Gaussian forecast bands keyed by ``"lower_<pct>"``,
        ``"upper_<pct>"``, plus ``"lower"`` and ``"upper"`` for the primary
        band level. ``None`` when ``bands=None`` or ``status == "infeasible"``.
    modesty : dict[str, Any]
        Plausibility and modesty diagnostics containing:

        - ``"kl_divergence"``: ``0.5 * ||eps*||_2^2``, the KL divergence
          ``D_KL(N(eps*, I_{nH}) || N(0, I_{nH}))`` of the mean-shifted shock
          distribution (finite even under hard conditioning; equals ``0.0`` when
          conditions match the unconditional forecast).
        - ``"q"``: Antolín-Díaz, Petrella & Rubio-Ramírez (2021) / McCulloch
          (1989) binomial calibration ``0.5 * (1 + sqrt(1 - exp(-2 * KL / (n * H))))``
          in ``[0.5, 1.0]``.
        - ``"hard_kl_divergence"``: full-space Gaussian KL divergence including
          conditional covariance degeneracy (``inf`` whenever hard constraints or
          pinned shocks collapse covariance rank; equals ``kl_divergence`` when
          unconstrained).
        - ``"shock_l2_norm"``: Euclidean norm ``||eps*||_2``.
        - ``"max_abs_shock"``: largest absolute shock ``max |eps*|`` (Leeper &
          Zha 2003).
        - ``"dimension"``: total shock dimension ``n * horizon``.
        - ``"formula"``: citation and formula string.
    status : {"exact", "rank_deficient", "infeasible"}
        Solver feasibility and rank classification of the linear restriction
        system ``R_F eps_F = r_tilde``.
    condition_residual : float
        Maximum absolute constraint violation ``max |R_F eps_F* - r_tilde|``.
    conditions : tuple[tuple[str, int, float], ...]
        Normalized hard observable conditions ``(var_name, horizon, value)``.
    linear_conditions : tuple[LinearPathCondition, ...]
        Weighted path restrictions in the caller's units with resolved variable names.
    non_driving_residual : float
        Maximum absolute loading on a non-driving shock left in any restriction
        after the driving-shock adjustment, in the original restriction units.
        A material loading makes an unconditional non-driving scenario
        infeasible even when the conditional mean can meet its target.
    free_shocks : tuple[int, ...]
        Zero-based indices of structural shocks allowed to adjust freely.
    horizon : int
        Forecast horizon ``H >= 1``.
    var_names : tuple[str, ...]
        Endogenous variable names of length ``n``.
    B0 : np.ndarray
        Structural impact matrix of shape ``(n, n)``.
    rank : int
        Numerical rank of the free-shock restriction matrix ``R_F``.
    n_conditions : int
        Total number of imposed observable conditions ``k``.
    non_driving : {"unconditional", "zero"}
        Treatment of non-driving shocks not in ``free_shocks``.
    """

    conditional: pd.DataFrame
    unconditional: pd.DataFrame
    implied_shocks: pd.DataFrame
    conditional_cov: np.ndarray
    conditional_sd: pd.DataFrame
    bands: dict[str, pd.DataFrame] | None
    modesty: dict[str, Any]
    status: str
    condition_residual: float
    conditions: tuple[tuple[str, int, float], ...] = ()
    free_shocks: tuple[int, ...] = ()
    horizon: int = 0
    var_names: tuple[str, ...] = ()
    B0: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    rank: int = 0
    n_conditions: int = 0
    non_driving: str = "unconditional"
    linear_conditions: tuple[LinearPathCondition, ...] = ()
    non_driving_residual: float = 0.0

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(_VALID_STATUSES)}, got {self.status!r}"
            )
        if self.non_driving not in _VALID_NON_DRIVING:
            raise ValueError(
                f"non_driving must be one of {sorted(_VALID_NON_DRIVING)}, got {self.non_driving!r}"
            )

    @property
    def forecast(self) -> pd.DataFrame:
        """Alias for :attr:`conditional`."""
        return self.conditional

    @property
    def baseline(self) -> pd.DataFrame:
        """Alias for :attr:`unconditional`."""
        return self.unconditional

    @property
    def shocks(self) -> pd.DataFrame:
        """Alias for :attr:`implied_shocks`."""
        return self.implied_shocks

    @property
    def conditional_path(self) -> pd.DataFrame:
        """Alias for :attr:`conditional`."""
        return self.conditional

    @property
    def unconditional_path(self) -> pd.DataFrame:
        """Alias for :attr:`unconditional`."""
        return self.unconditional

    def to_frame(self) -> pd.DataFrame:
        """Return a tidy DataFrame of conditional, unconditional, and band paths."""
        rows: list[dict[str, Any]] = []
        band_tags: list[str] = []
        if self.bands:
            band_tags = [
                k[len("lower_") :]
                for k in self.bands
                if k.startswith("lower_") and f"upper_{k[len('lower_'):]}" in self.bands
            ]
        for h in self.conditional.index:
            for var in self.var_names:
                cond_val = float(self.conditional.loc[h, var])
                unc_val = float(self.unconditional.loc[h, var])
                row: dict[str, Any] = {
                    "horizon": int(h),
                    "variable": var,
                    "unconditional": unc_val,
                    "conditional": cond_val,
                    "deviation": cond_val - unc_val,
                    "sd": float(self.conditional_sd.loc[h, var]),
                }
                if self.bands:
                    for tag in band_tags:
                        row[f"lower_{tag}"] = float(self.bands[f"lower_{tag}"].loc[h, var])
                        row[f"upper_{tag}"] = float(self.bands[f"upper_{tag}"].loc[h, var])
                    if not band_tags and "lower" in self.bands and "upper" in self.bands:
                        row["lower"] = float(self.bands["lower"].loc[h, var])
                        row["upper"] = float(self.bands["upper"].loc[h, var])
                rows.append(row)
        return pd.DataFrame(rows)

    def to_markdown(self, **kwargs: Any) -> str:
        """Render conditional forecast table as GitHub-flavored Markdown."""
        from puremacro.reports import _df_to_markdown

        return _df_to_markdown(self.to_frame(), index=False, **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        """Render conditional forecast table as a LaTeX ``tabular``."""
        from puremacro.reports import _df_to_latex

        return _df_to_latex(self.to_frame(), index=False, **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        """Render conditional forecast table as a Typst ``#table``."""
        from puremacro.reports import _df_to_typst

        return _df_to_typst(self.to_frame(), index=False, **kwargs)

    def summary(self) -> str:
        """Render a human-readable summary of the conditional forecast or scenario."""
        free_labels = (
            ", ".join(self.var_names[j] for j in self.free_shocks)
            if self.free_shocks
            else "(none)"
        )
        kl = self.modesty.get("kl_divergence", float("nan"))
        q_val = self.modesty.get("q", float("nan"))
        l2_norm = self.modesty.get("shock_l2_norm", float("nan"))
        max_shock = self.modesty.get("max_abs_shock", float("nan"))

        lines = [
            "VAR Conditional Forecast / Structural Scenario (Waggoner & Zha 1999; APR 2021)",
            "=" * 78,
            f"Horizon             : {self.horizon} periods",
            f"Variables ({len(self.var_names)})       : {', '.join(self.var_names)}",
            f"Free shocks         : {free_labels}",
            f"Non-driving shocks  : {self.non_driving}",
            f"Status              : {self.status} (rank {self.rank} / {self.n_conditions} conditions)",
            f"Condition residual  : {self.condition_residual:.3e}",
            f"Non-driving residual: {self.non_driving_residual:.3e}",
            f"Modesty KL / APR q  : KL = {kl:.6f}, q = {q_val:.6f} "
            f"(||eps*||_2 = {l2_norm:.4f}, max |eps*| = {max_shock:.4f})",
            "-" * 78,
        ]
        if self.conditions or self.linear_conditions:
            lines.append("Conditions:")
            for var, h, target in self.conditions:
                realized = float(self.conditional.loc[h, var])
                lines.append(f"  ({var}, h={h}): target={target:.6g}, realized={realized:.6g}")
            for condition in self.linear_conditions:
                terms = [
                    f"{weight:g}*{var}[{h}]" for (var, h), weight in condition.weights.items()
                ]
                realized = sum(
                    weight * float(self.conditional.loc[h, var])
                    for (var, h), weight in condition.weights.items()
                )
                lines.append(f"  {' + '.join(terms)}: target={condition.target:.6g}, realized={realized:.6g}")
        else:
            lines.append("Conditions: (none)")

        if self.status == "infeasible":
            lines.append("Note: restriction system is infeasible; conditional paths are NaN.")
        elif self.status == "rank_deficient":
            lines.append("Note: restriction matrix is rank-deficient (redundant or collinear conditions).")

        lines.append("-" * 78)
        lines.append("Conditional Forecast Path:")
        lines.append(self.conditional.round(6).to_string())
        lines.append("=" * 78)
        return "\n".join(lines)

    def plot(
        self,
        variables: Sequence[str] | None = None,
        *,
        ax: Any = None,
        show_unconditional: bool = True,
        show_bands: bool = True,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        """Plot conditional and unconditional forecast paths with bands and targets."""
        import matplotlib.pyplot as plt

        if variables is not None:
            plot_vars = [str(v) for v in variables]
            bad = [v for v in plot_vars if v not in self.var_names]
            if bad:
                raise ValueError(f"Unknown variable(s) in plot: {bad}; expected subset of {self.var_names}")
        elif self.conditions or self.linear_conditions:
            named_vars = [v for v, _, _ in self.conditions]
            named_vars.extend(
                str(var) for cond in self.linear_conditions for var, _ in cond.weights
            )
            plot_vars = list(dict.fromkeys(named_vars))
        else:
            plot_vars = list(self.var_names[: min(4, len(self.var_names))])

        if not plot_vars:
            raise ValueError("No variables available to plot.")

        n_plots = len(plot_vars)
        axes: list[Any]
        if ax is None:
            if n_plots == 1:
                fig, ax_single = plt.subplots(figsize=figsize or (7.2, 4.0))
                axes = [ax_single]
            else:
                ncols = 2
                nrows = (n_plots + ncols - 1) // ncols
                fig, ax_grid = plt.subplots(
                    nrows, ncols, figsize=figsize or (9.6, 3.2 * nrows), squeeze=False
                )
                axes = list(ax_grid.ravel())
        else:
            axes_arr = np.atleast_1d(np.asarray(ax, dtype=object)).ravel()
            if len(axes_arr) < n_plots:
                raise ValueError(
                    f"plot: `ax` provides {len(axes_arr)} axes, need at least {n_plots}."
                )
            axes = list(axes_arr)
            fig = axes[0].figure

        cond_by_var: dict[str, list[tuple[int, float]]] = {}
        for var, h, val in self.conditions:
            cond_by_var.setdefault(var, []).append((h, val))

        h_idx = self.conditional.index.to_numpy()
        for i, var in enumerate(plot_vars):
            axi = axes[i]
            if show_bands and self.bands and "lower" in self.bands and "upper" in self.bands:
                axi.fill_between(
                    h_idx,
                    self.bands["lower"][var].to_numpy(dtype=float),
                    self.bands["upper"][var].to_numpy(dtype=float),
                    color="0.78",
                    alpha=0.5,
                    linewidth=0,
                    label="Band",
                )
            if show_unconditional:
                axi.plot(
                    h_idx,
                    self.unconditional[var].to_numpy(dtype=float),
                    color="0.45",
                    linestyle="--",
                    linewidth=1.3,
                    label="Unconditional",
                )
            if self.status != "infeasible":
                axi.plot(
                    h_idx,
                    self.conditional[var].to_numpy(dtype=float),
                    color="0.0",
                    linewidth=1.8,
                    label="Conditional",
                )
            if var in cond_by_var:
                hs = [pt[0] for pt in cond_by_var[var]]
                vals = [pt[1] for pt in cond_by_var[var]]
                axi.scatter(hs, vals, color="#b22222", marker="x", s=55, zorder=5, label="Condition")

            title = f"{var} ({self.status})" if self.status == "infeasible" else var
            axi.set_title(title, fontweight="bold")
            axi.set_xlabel("Horizon (h)")
            axi.grid(True, linestyle=":", alpha=0.5)
            axi.legend(loc="best", frameon=False, fontsize=8.5)

        if ax is None and n_plots < len(axes):
            for j in range(n_plots, len(axes)):
                fig.delaxes(axes[j])
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Validation and linear-algebra helpers
# ---------------------------------------------------------------------------

def _validate_horizon(horizon: int) -> int:
    """Validate forecast horizon is a positive integer (rejecting booleans)."""
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)):
        raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
    H = int(horizon)
    if H < 1:
        raise ValueError(f"horizon must be >= 1, got {H}")
    return H


def _validate_var_result(
    res: VarEstimateResult,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, int, int, tuple[str, ...]]:
    """Extract and validate VAR parameters (A_list, c, Sigma, p, n, names)."""
    if not hasattr(res, "A_list") or not hasattr(res, "c") or not hasattr(res, "Sigma"):
        raise ValueError(
            "res must be a VarEstimateResult (or compatible object with A_list, c, Sigma)."
        )

    A_raw = list(res.A_list)
    c_arr = np.asarray(res.c, dtype=float)
    Sigma_arr = np.asarray(res.Sigma, dtype=float)

    if c_arr.ndim != 1 or c_arr.size == 0:
        raise ValueError(f"res.c must be a non-empty 1D array, got shape {c_arr.shape}")
    n = int(c_arr.shape[0])

    if Sigma_arr.shape != (n, n):
        raise ValueError(f"res.Sigma must have shape ({n}, {n}), got {Sigma_arr.shape}")
    if not (np.isfinite(c_arr).all() and np.isfinite(Sigma_arr).all()):
        raise ValueError("res.c and res.Sigma must be finite.")

    A_list: list[np.ndarray] = []
    for lag_idx, A_l in enumerate(A_raw, start=1):
        A_mat = np.asarray(A_l, dtype=float)
        if A_mat.shape != (n, n):
            raise ValueError(
                f"res.A_list[{lag_idx - 1}] must have shape ({n}, {n}), got {A_mat.shape}"
            )
        if not np.isfinite(A_mat).all():
            raise ValueError(f"res.A_list[{lag_idx - 1}] contains non-finite values.")
        A_list.append(A_mat)

    raw_names = tuple(str(name) for name in getattr(res, "names", ()))
    if raw_names and len(raw_names) != n:
        raise ValueError(
            f"res.names has length {len(raw_names)}, expected {n} to match res.c/Sigma."
        )
    if raw_names and len(set(raw_names)) != len(raw_names):
        raise ValueError(f"res.names contains duplicate variable names: {raw_names}")

    return A_list, c_arr, Sigma_arr, len(A_list), n, raw_names


def _prepare_history(
    history: np.ndarray | pd.DataFrame,
    p: int,
    n: int,
    res_names: tuple[str, ...],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Validate and extract the last ``p`` rows of history plus resolved names."""
    var_names = res_names
    if isinstance(history, pd.DataFrame):
        if history.shape[1] != n:
            raise ValueError(
                f"history has {history.shape[1]} columns, expected {n}."
            )
        cols = tuple(str(col) for col in history.columns)
        if len(set(cols)) != len(cols):
            raise ValueError(f"history DataFrame contains duplicate column names: {cols}")
        if res_names:
            if set(cols) != set(res_names):
                raise ValueError(
                    f"history columns {cols} do not match model variable names {res_names}."
                )
            history = history[list(res_names)]
        else:
            var_names = cols
    elif not var_names:
        var_names = tuple(f"y_{i}" for i in range(n))

    hist_arr = np.asarray(history, dtype=float)
    if hist_arr.ndim != 2 or hist_arr.shape[1] != n:
        raise ValueError(
            f"history must be a 2D array with {n} columns, got shape {hist_arr.shape}"
        )
    if p > 0 and hist_arr.shape[0] < p:
        raise ValueError(
            f"history has {hist_arr.shape[0]} row(s), need at least lag order p={p}."
        )
    if not np.isfinite(hist_arr).all():
        raise ValueError("history contains non-finite (NaN/Inf) values.")

    tail = hist_arr[-p:].copy() if p > 0 else np.empty((0, n), dtype=float)
    return tail, var_names


def _resolve_var_index(
    key: str | int,
    var_names: tuple[str, ...],
    n: int,
    *,
    context: str,
) -> int:
    """Resolve a variable or shock selector (name or 0-based index) failing closed."""
    if isinstance(key, (bool, np.bool_)):
        raise ValueError(f"{context}: boolean index {key!r} is not valid.")
    if isinstance(key, (int, np.integer)):
        idx = int(key)
        if idx < 0 or idx >= n:
            raise ValueError(f"{context}: index {idx} out of bounds for n={n}.")
        return idx
    if isinstance(key, str):
        if key in var_names:
            return var_names.index(key)
        raise ValueError(
            f"{context}: unknown variable/shock name {key!r}; expected one of {var_names}."
        )
    raise ValueError(
        f"{context}: selector must be str or int, got {type(key).__name__} ({key!r})."
    )


def _unconditional_forecast_array(
    A_list: list[np.ndarray],
    c: np.ndarray,
    hist_tail: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Iterate the VAR(p) forward with zero shocks to produce ``(horizon, n)``."""
    p = len(A_list)
    n = c.shape[0]
    buf = [hist_tail[i].copy() for i in range(p)]
    out = np.empty((horizon, n), dtype=float)
    for h in range(horizon):
        y_next = c.copy()
        for lag in range(1, p + 1):
            y_next += A_list[lag - 1] @ buf[-lag]
        out[h] = y_next
        buf.append(y_next)
    return out


def _ma_matrices(A_list: list[np.ndarray], n: int, horizon: int) -> list[np.ndarray]:
    """Compute reduced-form Wold moving-average matrices ``Phi_0 .. Phi_{H-1}``."""
    p = len(A_list)
    Phi: list[np.ndarray] = [np.eye(n, dtype=float)]
    for h in range(1, horizon):
        Ph = np.zeros((n, n), dtype=float)
        for j in range(1, min(h, p) + 1):
            Ph += Phi[h - j] @ A_list[j - 1]
        Phi.append(Ph)
    return Phi


def _build_stacked_impact(
    Phi: list[np.ndarray],
    B0: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Build block lower-triangular stacked impact matrix ``M`` of shape ``(nH, nH)``."""
    n = B0.shape[0]
    M = np.zeros((horizon * n, horizon * n), dtype=float)
    irfs = [Ph @ B0 for Ph in Phi]
    for h in range(horizon):
        row_st = h * n
        row_en = (h + 1) * n
        for s in range(h + 1):
            col_st = s * n
            col_en = (s + 1) * n
            M[row_st:row_en, col_st:col_en] = irfs[h - s]
    return M


def _finite_value(raw: Any, label: str) -> float:
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{label} must be numeric, got bool.")
    if np.iscomplexobj(raw) or np.ndim(raw) != 0:
        raise ValueError(f"{label} must be a real scalar.")
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite float, got {raw!r}.") from exc
    if not np.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}.")
    return value


def _parse_conditions(
    conditions: Mapping[tuple[str | int, int], float],
    var_names: tuple[str, ...],
    n: int,
    horizon: int,
) -> tuple[list[tuple[int, int, float]], tuple[tuple[str, int, float], ...]]:
    """Validate and normalize observable conditions ``(var, h) -> target``."""
    if not isinstance(conditions, Mapping):
        raise ValueError(
            f"conditions must be a Mapping, got {type(conditions).__name__}."
        )
    parsed: list[tuple[int, int, float]] = []
    normalized: list[tuple[str, int, float]] = []
    for key, raw_val in conditions.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(
                f"Each condition key must be a (variable, horizon) 2-tuple, got {key!r}."
            )
        var_sel, h_raw = key
        var_idx = _resolve_var_index(var_sel, var_names, n, context="conditions")
        if isinstance(h_raw, (bool, np.bool_)) or not isinstance(h_raw, (int, np.integer)):
            raise ValueError(
                f"Condition horizon must be an integer in 1..{horizon}, got {h_raw!r}."
            )
        h_int = int(h_raw)
        if h_int < 1 or h_int > horizon:
            raise ValueError(
                f"Condition horizon {h_int} out of range 1..{horizon}."
            )
        val = _finite_value(raw_val, f"Condition value for {key!r}")
        parsed.append((var_idx, h_int, val))
        normalized.append((var_names[var_idx], h_int, val))
    return parsed, tuple(normalized)


def _restriction_system(
    conditions: Mapping[tuple[str | int, int], float] | None,
    linear_conditions: Sequence[LinearPathCondition],
    names: tuple[str, ...],
    horizon: int,
) -> tuple[
    np.ndarray, np.ndarray, tuple[tuple[str, int, float], ...], tuple[LinearPathCondition, ...]
]:
    """Build restriction rows in horizon-major order, retaining user units."""
    n = len(names)
    points, point_metadata = _parse_conditions({} if conditions is None else conditions, names, n, horizon)
    if not isinstance(linear_conditions, Sequence) or isinstance(linear_conditions, (str, bytes)):
        raise ValueError("linear_conditions must be a sequence of LinearPathCondition objects.")
    k = len(points) + len(linear_conditions)
    S = np.zeros((k, n * horizon))
    targets = np.empty(k)
    for row, (var, h, target) in enumerate(points):
        S[row, (h - 1) * n + var] = 1.0
        targets[row] = target

    linear_metadata: list[LinearPathCondition] = []
    for row, condition in enumerate(linear_conditions, start=len(points)):
        if not isinstance(condition, LinearPathCondition):
            raise ValueError("Each linear_conditions entry must be a LinearPathCondition.")
        terms, named = _parse_conditions(condition.weights, names, n, horizon)
        weights: dict[tuple[str | int, int], float] = {(v, h): w for v, h, w in named}
        if len(weights) != len(terms):
            raise ValueError("LinearPathCondition has duplicate terms for the same variable and horizon.")
        if not any(weights.values()):
            raise ValueError("LinearPathCondition must have at least one nonzero weight.")
        for var, h, weight in terms:
            S[row, (h - 1) * n + var] = weight
        targets[row] = _finite_value(condition.target, "LinearPathCondition target")
        linear_metadata.append(LinearPathCondition(weights, float(targets[row])))
    return S, targets, point_metadata, tuple(linear_metadata)


def _resolve_free_shocks(
    free_shocks: Sequence[str | int] | None,
    var_names: tuple[str, ...],
    n: int,
) -> tuple[int, ...]:
    """Resolve ``free_shocks`` selectors into validated unique 0-based indices."""
    if free_shocks is None:
        return tuple(range(n))
    if isinstance(free_shocks, (str, bytes)):
        raise ValueError(
            "free_shocks must be a sequence of shock names or indices, not a bare string."
        )
    indices: list[int] = []
    seen: set[int] = set()
    for item in free_shocks:
        idx = _resolve_var_index(item, var_names, n, context="free_shocks")
        if idx in seen:
            raise ValueError(
                f"free_shocks contains duplicate shock specification for index {idx} "
                f"({var_names[idx]!r})."
            )
        seen.add(idx)
        indices.append(idx)
    return tuple(indices)


def _parse_shock_paths(
    shock_paths: Any,
    var_names: tuple[str, ...],
    n: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``shock_paths`` into boolean pinned mask and float values ``(H, n)``."""
    mask = np.zeros((horizon, n), dtype=bool)
    values = np.zeros((horizon, n), dtype=float)
    if shock_paths is None:
        return mask, values

    def _assign(h_zero: int, s_idx: int, raw: Any, label: str) -> None:
        if raw is None:
            return
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"shock_paths entry {label} must be numeric, got bool.")
        try:
            fval = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"shock_paths entry {label} must be numeric, got {raw!r}."
            ) from exc
        if np.isnan(fval):
            return
        if not np.isfinite(fval):
            raise ValueError(
                f"shock_paths entry {label} must be finite (or NaN for unconstrained), got {fval!r}."
            )
        if mask[h_zero, s_idx]:
            raise ValueError(
                f"shock_paths specifies shock ({var_names[s_idx]!r}, h={h_zero + 1}) multiple times."
            )
        mask[h_zero, s_idx] = True
        values[h_zero, s_idx] = fval

    if isinstance(shock_paths, Mapping):
        if not shock_paths:
            return mask, values
        for key, val in shock_paths.items():
            if isinstance(key, tuple) and len(key) == 2:
                s_sel, h_raw = key
                s_idx = _resolve_var_index(s_sel, var_names, n, context="shock_paths")
                if isinstance(h_raw, (bool, np.bool_)) or not isinstance(h_raw, (int, np.integer)):
                    raise ValueError(
                        f"shock_paths horizon must be an integer in 1..{horizon}, got {h_raw!r}."
                    )
                h_int = int(h_raw)
                if h_int < 1 or h_int > horizon:
                    raise ValueError(
                        f"shock_paths horizon {h_int} out of range 1..{horizon}."
                    )
                if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
                    raise ValueError(
                        f"shock_paths value for {key!r} must be a finite scalar, got {val!r}."
                    )
                _assign(h_int - 1, s_idx, val, repr(key))
            else:
                s_idx = _resolve_var_index(key, var_names, n, context="shock_paths")
                if isinstance(val, (str, bytes)) or not isinstance(val, (Sequence, np.ndarray)):
                    raise ValueError(
                        f"shock_paths[{key!r}] must be a sequence of length {horizon}."
                    )
                seq = list(val)
                if len(seq) != horizon:
                    raise ValueError(
                        f"shock_paths[{key!r}] has length {len(seq)}, expected horizon={horizon}."
                    )
                for h_zero, item in enumerate(seq):
                    _assign(h_zero, s_idx, item, f"({key!r}, h={h_zero + 1})")
        return mask, values

    arr = np.asarray(shock_paths, dtype=float)
    if arr.shape != (horizon, n):
        raise ValueError(
            f"shock_paths array must have shape ({horizon}, {n}), got {arr.shape}."
        )
    if np.isinf(arr).any():
        raise ValueError("shock_paths array contains +/-Inf values.")
    finite_mask = np.isfinite(arr)
    mask[:, :] = finite_mask
    values[finite_mask] = arr[finite_mask]
    return mask, values


def _parse_bands(bands: float | Sequence[float] | None) -> tuple[float, ...]:
    """Validate central confidence band level(s) strictly in ``(0, 1)``."""
    if bands is None:
        return ()
    if isinstance(bands, (bool, np.bool_)):
        raise ValueError(f"bands must be a float in (0, 1) or sequence of floats, got {bands!r}")
    if isinstance(bands, (int, float, np.integer, np.floating)):
        raw_levels: Sequence[Any] = [bands]
    elif isinstance(bands, Sequence) and not isinstance(bands, (str, bytes)):
        if len(bands) == 0:
            raise ValueError("bands sequence must not be empty; pass bands=None to omit bands.")
        raw_levels = bands
    else:
        raise ValueError(f"bands: unsupported type {type(bands).__name__}.")

    levels: list[float] = []
    for raw in raw_levels:
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.integer, np.floating)):
            raise ValueError(f"bands: each level must be a float in (0, 1), got {raw!r}.")
        lvl = float(raw)
        if not np.isfinite(lvl) or not (0.0 < lvl < 1.0):
            raise ValueError(f"bands: each level must lie strictly in (0, 1), got {lvl!r}.")
        levels.append(lvl)
    return tuple(levels)


def _format_band_tag(level: float) -> str:
    """Format band level such as ``0.68 -> '68'`` or ``0.975 -> '97.5'``."""
    pct = level * 100.0
    if abs(pct - round(pct)) < 1e-6:
        return str(int(round(pct)))
    return f"{pct:g}"


def _compute_modesty(
    eps_flat: np.ndarray,
    *,
    n: int,
    horizon: int,
    has_degenerate_cov: bool,
    feasible: bool,
) -> dict[str, Any]:
    """Compute KL divergence vs N(0, I) and Antolín-Díaz–Petrella–Rubio-Ramírez (2021) q."""
    dim = n * horizon
    if not feasible:
        return {
            "kl_divergence": float("nan"),
            "q": float("nan"),
            "hard_kl_divergence": float("nan"),
            "shock_l2_norm": float("nan"),
            "max_abs_shock": float("nan"),
            "dimension": dim,
            "formula": _MODESTY_FORMULA,
        }

    l2_norm = float(np.linalg.norm(eps_flat))
    kl = 0.5 * float(np.dot(eps_flat, eps_flat))
    # -expm1(-x) avoids catastrophic cancellation near kl = 0.
    one_minus_exp = max(0.0, float(-np.expm1(-2.0 * kl / dim))) if dim > 0 else 0.0
    q_val = 0.5 * (1.0 + float(np.sqrt(one_minus_exp)))
    max_abs = float(np.max(np.abs(eps_flat))) if eps_flat.size else 0.0
    hard_kl = float("inf") if has_degenerate_cov else kl
    return {
        "kl_divergence": kl,
        "q": q_val,
        "hard_kl_divergence": hard_kl,
        "shock_l2_norm": l2_norm,
        "max_abs_shock": max_abs,
        "dimension": dim,
        "formula": _MODESTY_FORMULA,
    }


def _compatible_scenario_rhs(
    driving: np.ndarray,
    row_space: np.ndarray,
    rhs: np.ndarray,
    target_roundoff: np.ndarray,
) -> bool:
    """Test the redundant equations in restriction coordinates, independently of shock units."""
    n_rows, rank = driving.shape[0], row_space.shape[0]
    if rank == n_rows:
        return True
    if rank == 0:
        return bool(np.all(np.abs(rhs[:, 0]) <= target_roundoff) and not np.any(rhs[:, 1:]))

    # Select independent columns, then pivot within those columns to express
    # each remaining row as a combination of the independent rows. Compute
    # the relations from the original coefficients to retain structural zeros.
    _, columns = qr(row_space, pivoting=True, mode="r")
    factors, pivots = lu_factor(driving[:, columns[:rank]])
    order = np.arange(n_rows)
    for i, pivot in enumerate(pivots):
        order[i], order[pivot] = order[pivot], order[i]
    # P * driving[:, columns[:rank]] = L * U. The relations between rows
    # are identical in L, so the upper factor cancels from the calculation.
    basis, other = order[:rank], order[rank:]
    relations = solve_triangular(
        factors[:rank].T, factors[rank:].T, lower=False, unit_diagonal=True,
    ).T
    difference = rhs[other] - relations @ rhs[basis]
    tolerance = _CONS_RTOL * np.abs(rhs[other]) + np.abs(relations) @ (_CONS_RTOL * np.abs(rhs[basis]))
    tolerance[:, 0] += target_roundoff[other] + np.abs(relations) @ target_roundoff[basis]
    return bool(np.all(np.abs(difference) <= tolerance))


def _solve_scenario(
    res: VarEstimateResult,
    history: np.ndarray | pd.DataFrame,
    horizon: int,
    conditions: Mapping[tuple[str | int, int], float] | None,
    *,
    linear_conditions: Sequence[LinearPathCondition],
    B0: np.ndarray | None,
    free_shocks: Sequence[str | int] | None,
    shock_paths: Any,
    bands: float | Sequence[float] | None,
    non_driving: str,
    caller_name: str,
) -> ConditionalForecastResult:
    """Core linear-Gaussian conditional forecast and structural scenario solver."""
    A_list, c, Sigma, p, n, res_names = _validate_var_result(res)
    H = _validate_horizon(horizon)
    hist_tail, var_names = _prepare_history(history, p, n, res_names)

    if non_driving not in _VALID_NON_DRIVING:
        raise ValueError(
            f"non_driving must be one of {sorted(_VALID_NON_DRIVING)}, got {non_driving!r}"
        )

    if B0 is None:
        B0_arr = safe_cholesky(Sigma, name=caller_name)
    else:
        B0_arr = np.asarray(B0, dtype=float)
        if B0_arr.shape != (n, n):
            raise ValueError(f"B0 must have shape ({n}, {n}), got {B0_arr.shape}")
        if not np.isfinite(B0_arr).all():
            raise ValueError("B0 contains non-finite values.")

    S, f_vec, norm_conds, norm_linear = _restriction_system(conditions, linear_conditions, var_names, H)
    free_idx = _resolve_free_shocks(free_shocks, var_names, n)
    pinned_mask, pinned_vals = _parse_shock_paths(shock_paths, var_names, n, H)
    band_levels = _parse_bands(bands)

    mu = _unconditional_forecast_array(A_list, c, hist_tail, H)
    Phi = _ma_matrices(A_list, n, H)
    M = _build_stacked_impact(Phi, B0_arr, H)

    # Partition stacked shock coordinates (h * n + j) into:
    # P: pinned via shock_paths; F: free driving shocks; N: non-driving shocks.
    free_set = set(free_idx)
    pinned_cols: list[int] = []
    free_cols: list[int] = []
    nondriving_cols: list[int] = []
    for h_zero in range(H):
        for j in range(n):
            col = h_zero * n + j
            if pinned_mask[h_zero, j]:
                pinned_cols.append(col)
            elif j in free_set:
                free_cols.append(col)
            else:
                nondriving_cols.append(col)

    pinned_arr = np.asarray(pinned_cols, dtype=int)
    free_arr = np.asarray(free_cols, dtype=int)
    nondriving_arr = np.asarray(nondriving_cols, dtype=int)
    eps_pinned = pinned_vals.ravel()[pinned_arr] if pinned_arr.size else np.empty(0, dtype=float)

    y_base = mu.ravel() + (M[:, pinned_arr] @ eps_pinned if pinned_arr.size else np.zeros(H * n, dtype=float))

    # Normalize complete equations, including targets, so changing the units
    # of an average or spread cannot alter the SVD rank or feasibility gate.
    row_scale = np.max(np.abs(S), axis=1)
    S = S / row_scale[:, None]
    f_vec = f_vec / row_scale
    R = S @ M
    if norm_linear:
        # A spread can cancel a structural loading exactly. Discard dot-product
        # roundoff there before an SVD interprets it as the only driving direction.
        weighted_rows = S[len(norm_conds):]
        loadings = R[len(norm_conds):]
        terms_per_row = np.count_nonzero(weighted_rows, axis=1)[:, None]
        dot_error = terms_per_row * np.finfo(float).eps * (np.abs(weighted_rows) @ np.abs(M))
        loadings[np.abs(loadings) <= dot_error] = 0.0
    R_F, R_N = R[:, free_arr], R[:, nondriving_arr]
    k, m_F = R_F.shape
    m_N = nondriving_arr.size
    r_tilde = f_vec - S @ y_base
    if not np.isfinite(R).all() or not np.isfinite(r_tilde).all():
        raise ValueError("Normalized restriction matrix and targets must be finite.")

    # Put each restriction in units of its largest driving-shock loading.
    # Otherwise a GDP target in dollars can erase an independent yield target
    # in the SVD rank test. Keep diagnostics in the original restriction units.
    driving_scale = np.max(np.abs(R_F), axis=1, initial=0.0)
    driving_scale[driving_scale == 0.0] = 1.0
    scaled_driving = R_F / driving_scale[:, None]
    U, sv, Vt = np.linalg.svd(scaled_driving, full_matrices=False)
    rank_rtol = max(_RANK_RTOL, max(k, m_F) * np.finfo(float).eps)
    rank = int(np.sum(sv > rank_rtol * sv.max(initial=0.0)))
    Vt_r = Vt[:rank]
    # The first right-hand side sets the mean. Under APR each further column
    # asks the driving shocks to offset one unrestricted non-driving shock.
    # Feasibility must hold for every column, including when the mean is zero.
    random_non_driving = non_driving == "unconditional" and m_N > 0
    rhs = np.column_stack((r_tilde, R_N)) if random_non_driving else r_tilde[:, None]

    def solve_rhs(b: np.ndarray) -> np.ndarray:
        projected = U[:, :rank].T @ (b / driving_scale[:, None])
        return Vt_r.T @ (projected / sv[:rank, None])

    solution = solve_rhs(rhs)
    if not np.isfinite(solution).all():
        raise ValueError("Implied shock means or non-driving adjustments exceed the finite numerical range.")

    residual = rhs - R_F @ solution
    # Measure accuracy in each equation's target and innovation units. An
    # arbitrarily large, unrelated shock supplies no tolerance.
    row_norm = np.max(np.abs(R_F), axis=1, initial=0.0)
    tolerance = _CONS_RTOL * np.abs(rhs) + (max(k, m_F) * np.finfo(float).eps * row_norm[:, None])
    eps = np.finfo(float).eps
    target_roundoff = eps * np.abs(f_vec) + np.abs(S) @ (eps * np.abs(y_base))
    target_roundoff *= np.count_nonzero(S, axis=1) + 1
    tolerance[:, 0] += target_roundoff
    for _ in range(2):
        if np.all(np.abs(residual) <= tolerance):
            break
        # Refine in the retained row space. The SVD can otherwise give a
        # numerically nonzero coordinate for a feasible zero target.
        solution += solve_rhs(residual)
        residual = rhs - R_F @ solution
    if not np.isfinite(solution).all() or not np.isfinite(residual).all():
        raise ValueError("Conditional restriction solve exceeds the finite numerical range.")
    feasible = _compatible_scenario_rhs(
        scaled_driving, Vt_r, rhs / driving_scale[:, None], target_roundoff / driving_scale,
    )
    if feasible and np.any(np.abs(residual) > tolerance):
        raise ValueError("Feasible restrictions cannot be enforced at the requested numerical precision.")
    eps_F = solution[:, 0]
    adjustment = solution[:, 1:]
    condition_residual = float(np.max(row_scale * np.abs(residual[:, 0]), initial=0.0))
    non_driving_residual = float(np.max(row_scale[:, None] * np.abs(residual[:, 1:]), initial=0.0))

    status = "exact" if rank == k else "rank_deficient"
    if not feasible:
        status = "infeasible"

    h_index = pd.RangeIndex(1, H + 1, name="horizon")
    uncond_df = pd.DataFrame(mu, index=h_index, columns=list(var_names))

    if status == "infeasible":
        nan_mat = np.full((H, n), np.nan, dtype=float)
        nan_cov = np.full((H * n, H * n), np.nan, dtype=float)
        cond_df = pd.DataFrame(nan_mat, index=h_index, columns=list(var_names))
        shocks_df = pd.DataFrame(nan_mat.copy(), index=h_index, columns=list(var_names))
        sd_df = pd.DataFrame(nan_mat.copy(), index=h_index, columns=list(var_names))
        modesty = _compute_modesty(
            np.empty(0, dtype=float),
            n=n,
            horizon=H,
            has_degenerate_cov=True,
            feasible=False,
        )
        return ConditionalForecastResult(
            conditional=cond_df,
            unconditional=uncond_df,
            implied_shocks=shocks_df,
            conditional_cov=nan_cov,
            conditional_sd=sd_df,
            bands=None,
            modesty=modesty,
            status=status,
            condition_residual=condition_residual,
            conditions=norm_conds,
            linear_conditions=norm_linear,
            non_driving_residual=non_driving_residual,
            free_shocks=free_idx,
            horizon=H,
            var_names=var_names,
            B0=B0_arr.copy(),
            rank=rank,
            n_conditions=k,
            non_driving=non_driving,
        )

    eps_flat = np.zeros(H * n, dtype=float)
    if pinned_arr.size:
        eps_flat[pinned_arr] = eps_pinned
    if free_arr.size:
        eps_flat[free_arr] = eps_F

    M_F = M[:, free_arr] if m_F > 0 else np.zeros((H * n, 0), dtype=float)
    y_cond = (y_base + (M_F @ eps_F if m_F > 0 else np.zeros(H * n, dtype=float))).reshape(H, n)

    # Conditional covariance:
    # - Driving shocks contribute M_F (I - V_r V_r') M_F'
    # - Under APR (2021) non_driving="unconditional", non-driving shocks retain N(0, I_N)
    #   and driving shocks adjust by -R_F^+ R_N eps_N, giving A_N A_N' with
    #   A_N = M_N - M_F R_F^+ R_N.
    # Project in the (usually much smaller) retained row space. Applying
    # the projection before forming the covariance avoids subtracting two
    # nearly identical variances for a hard target.
    # Both terms are symmetric Gram matrices. Adding a transpose before
    # dividing by two would overflow for some representable variances.
    with np.errstate(over="ignore", invalid="ignore"):
        if rank == m_F:
            # All driving shock coordinates are determined by the restrictions.
            cov_y = np.zeros((H * n, H * n))
        else:
            MQ = M_F - (M_F @ Vt_r.T) @ Vt_r
            cov_y = MQ @ MQ.T
        if random_non_driving:
            M_N = M[:, nondriving_arr]
            A_N = M_N - M_F @ adjustment
            cov_y = cov_y + A_N @ A_N.T

    # A single-observable equality fixes that coordinate exactly. Remove its
    # projection roundoff from the covariance itself so reported SDs and bands
    # agree with it, even when a pinned shock dwarfs the remaining uncertainty.
    single_term_rows = S[np.count_nonzero(S, axis=1) == 1]
    fixed_coords = np.nonzero(single_term_rows)[1]
    cov_y[fixed_coords, :] = 0.0
    cov_y[:, fixed_coords] = 0.0
    if not np.isfinite(y_cond).all() or not np.isfinite(cov_y).all():
        raise ValueError("Conditional forecast mean or covariance exceeds the finite numerical range.")
    sd_arr = np.sqrt(np.diag(cov_y)).reshape(H, n)
    cond_df = pd.DataFrame(y_cond, index=h_index, columns=list(var_names))
    shocks_df = pd.DataFrame(eps_flat.reshape(H, n), index=h_index, columns=list(var_names))
    sd_df = pd.DataFrame(sd_arr, index=h_index, columns=list(var_names))

    bands_dict: dict[str, pd.DataFrame] | None = None
    if band_levels:
        bands_dict = {}
        for idx_lvl, lvl in enumerate(band_levels):
            z_crit = float(norm.isf(0.5 * (1.0 - lvl)))
            tag = _format_band_tag(lvl)
            lo_df = pd.DataFrame(y_cond - z_crit * sd_arr, index=h_index, columns=list(var_names))
            hi_df = pd.DataFrame(y_cond + z_crit * sd_arr, index=h_index, columns=list(var_names))
            bands_dict[f"lower_{tag}"] = lo_df
            bands_dict[f"upper_{tag}"] = hi_df
            if idx_lvl == 0:
                bands_dict["lower"] = lo_df
                bands_dict["upper"] = hi_df

    has_degenerate_cov = (rank > 0) or (pinned_arr.size > 0) or (
        non_driving == "zero" and m_N > 0
    )
    modesty = _compute_modesty(
        eps_flat,
        n=n,
        horizon=H,
        has_degenerate_cov=has_degenerate_cov,
        feasible=True,
    )

    return ConditionalForecastResult(
        conditional=cond_df,
        unconditional=uncond_df,
        implied_shocks=shocks_df,
        conditional_cov=cov_y,
        conditional_sd=sd_df,
        bands=bands_dict,
        modesty=modesty,
        status=status,
        condition_residual=condition_residual,
        conditions=norm_conds,
        linear_conditions=norm_linear,
        non_driving_residual=non_driving_residual,
        free_shocks=free_idx,
        horizon=H,
        var_names=var_names,
        B0=B0_arr.copy(),
        rank=rank,
        n_conditions=k,
        non_driving=non_driving,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def var_forecast(
    res: VarEstimateResult,
    history: np.ndarray | pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Compute the multi-step unconditional VAR(p) point forecast.

    Iterates :math:`y_{T+h} = c + \\sum_{l=1}^p A_l y_{T+h-l}` forward for
    ``h = 1, ..., horizon`` with zero future innovations.

    Parameters
    ----------
    res : VarEstimateResult
        Estimated VAR(p) result from :func:`puremacro.var.estimate.estimate_var`.
    history : array-like of shape (T_hist, n) or pd.DataFrame
        Historical sample ending at ``T``. Must contain at least ``p`` rows.
    horizon : int
        Number of forecast steps ahead (``>= 1``).

    Returns
    -------
    pd.DataFrame
        Point forecast of shape ``(horizon, n)``, indexed by ``1..horizon``
        (``name="horizon"``) with columns matching the VAR variables.
    """
    A_list, c, _, p, n, res_names = _validate_var_result(res)
    H = _validate_horizon(horizon)
    hist_tail, var_names = _prepare_history(history, p, n, res_names)
    fc = _unconditional_forecast_array(A_list, c, hist_tail, H)
    return pd.DataFrame(
        fc,
        index=pd.RangeIndex(1, H + 1, name="horizon"),
        columns=list(var_names),
    )


def conditional_forecast(
    res: VarEstimateResult,
    history: np.ndarray | pd.DataFrame,
    horizon: int,
    conditions: Mapping[tuple[str | int, int], float] | None = None,
    *,
    linear_conditions: Sequence[LinearPathCondition] = (),
    B0: np.ndarray | None = None,
    free_shocks: Sequence[str | int] | None = None,
    bands: float | Sequence[float] | None = 0.68,
    non_driving: str = "unconditional",
) -> ConditionalForecastResult:
    """Compute a Waggoner & Zha (1999) Gaussian conditional VAR forecast.

    Stacks future observables as :math:`y = \\mu + M \\varepsilon` with
    :math:`\\varepsilon \\sim \\mathcal{N}(0, I_{nH})`, writes hard observable
    conditions as :math:`R \\varepsilon = r`, and solves for the minimum-norm
    structural shock vector :math:`\\varepsilon^* = R'(R R')^{-1} r` and the
    exact Gaussian conditional covariance :math:`M (I - R'(R R')^{-1} R) M'`.

    Parameters
    ----------
    res : VarEstimateResult
        Estimated VAR(p) result.
    history : array-like of shape (T_hist, n) or pd.DataFrame
        Historical sample ending at ``T`` with at least ``p`` rows.
    horizon : int
        Forecast horizon ``H >= 1``.
    conditions : Mapping[tuple[str | int, int], float]
        Hard target conditions mapping ``(variable, h)`` with ``1 <= h <= horizon``
        to target values.
    linear_conditions : sequence of LinearPathCondition, optional
        Additional exact weighted sums of future levels, including spreads and
        averages across horizons. May be supplied without point conditions.
    B0 : np.ndarray, optional
        Structural impact matrix of shape ``(n, n)``. Defaults to the
        lower-triangular Cholesky factor of ``res.Sigma``.
    free_shocks : sequence of str or int, optional
        Subset of structural shocks allowed to move to satisfy ``conditions``
        (Antolín-Díaz, Petrella & Rubio-Ramírez 2021). Defaults to all ``n``
        shocks.
    bands : float, sequence of float, or None, default 0.68
        Central Gaussian forecast band level(s) strictly in ``(0, 1)``.
    non_driving : {"unconditional", "zero"}, default "unconditional"
        How shocks outside ``free_shocks`` behave in the conditional covariance:
        ``"unconditional"`` retains ``N(0, I)`` per Antolín-Díaz, Petrella &
        Rubio-Ramírez (2021); ``"zero"`` pins non-driving shocks deterministically
        to zero in both mean and variance.

    Returns
    -------
    ConditionalForecastResult
    """
    return _solve_scenario(
        res,
        history,
        horizon,
        conditions,
        linear_conditions=linear_conditions,
        B0=B0,
        free_shocks=free_shocks,
        shock_paths=None,
        bands=bands,
        non_driving=non_driving,
        caller_name="conditional_forecast",
    )


def structural_scenario(
    res: VarEstimateResult,
    history: np.ndarray | pd.DataFrame,
    horizon: int,
    conditions: Mapping[tuple[str | int, int], float] | None = None,
    *,
    linear_conditions: Sequence[LinearPathCondition] = (),
    B0: np.ndarray,
    free_shocks: Sequence[str | int],
    shock_paths: Any = None,
    bands: float | Sequence[float] | None = 0.68,
    non_driving: str = "unconditional",
) -> ConditionalForecastResult:
    """Compute an Antolín-Díaz, Petrella & Rubio-Ramírez (2021) structural scenario.

    Combines an identified structural impact matrix ``B0``, a designated subset
    of driving shocks ``free_shocks``, hard observable path ``conditions``, and
    optional directly pinned ``shock_paths``.

    Parameters
    ----------
    res : VarEstimateResult
        Estimated VAR(p) result.
    history : array-like of shape (T_hist, n) or pd.DataFrame
        Historical sample ending at ``T`` with at least ``p`` rows.
    horizon : int
        Forecast horizon ``H >= 1``.
    conditions : Mapping[tuple[str | int, int], float]
        Hard target conditions mapping ``(variable, h)`` with ``1 <= h <= horizon``
        to target values. May be empty ``{}`` when specifying pure ``shock_paths``.
    linear_conditions : sequence of LinearPathCondition, optional
        Weighted path equalities imposed jointly with point targets and shock pins.
    B0 : np.ndarray
        Identified structural impact matrix of shape ``(n, n)``.
    free_shocks : sequence of str or int
        Indices or names of structural shocks allowed to adjust freely to
        satisfy ``conditions``.
    shock_paths : array-like or Mapping, optional
        Direct shock-path pins. Accepted formats:
        - ``(horizon, n)`` array (finite values pin shocks; ``NaN`` leaves free),
        - ``Mapping[shock, sequence]`` of length ``horizon`` (``None``/``NaN`` free),
        - ``Mapping[(shock, h), float]`` for individual ``1 <= h <= horizon`` pins.
    bands : float, sequence of float, or None, default 0.68
        Central Gaussian forecast band level(s) strictly in ``(0, 1)``.
    non_driving : {"unconditional", "zero"}, default "unconditional"
        Distribution of unpinned shocks outside ``free_shocks``.

    Returns
    -------
    ConditionalForecastResult
    """
    return _solve_scenario(
        res,
        history,
        horizon,
        conditions,
        linear_conditions=linear_conditions,
        B0=B0,
        free_shocks=free_shocks,
        shock_paths=shock_paths,
        bands=bands,
        non_driving=non_driving,
        caller_name="structural_scenario",
    )
