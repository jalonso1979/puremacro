r"""Deterministic Non-Linear Simulation / Perfect Foresight & MCP Solver for DSGE models.

Implements:
1. The stacked Newton-Raphson relaxation algorithm (Boucekkine 1995, Juillard 1996;
   also known as the Laffargue-Boucekkine-Juillard / LBJ algorithm) for solving
   non-linear dynamic rational-expectations models under perfect foresight.
2. Two-point boundary transitions across distinct steady states (histval -> endval)
   with permanent exogenous shocks and anticipated paths (varexo_det).
3. Rolling unanticipated surprise shock sequence simulation (simulate_surprise_shocks).
4. Mixed Complementarity Problem (MCP) solver using Semismooth Newton with the
   Fischer-Burmeister complementarity function:
       Phi(a, b) = a + b - sqrt(a^2 + b^2) = 0
   directly embedded into the sparse block-tridiagonal stacked Jacobian without
   destroying its O(T) sparse structure or violating the Pyodide 4-package contract.

Solves the stacked non-linear system:
    f(y_{t+1}, y_t, y_{t-1}, \epsilon_t) = 0,   t = 1, ..., T
subject to boundary conditions:
    y_0 = y_init
    y_{T+1} = y_end
and optional complementarity constraints y_{j, t} >= lb_j perp f_{i, t} >= 0.

Exploits the sparse block-tridiagonal structure of the stacked Jacobian using
scipy.sparse and SuperLU sparse direct linear solvers (scipy.sparse.linalg.spsolve)
for fast, memory-efficient O(T) performance without dense O(T^3) complexity.
"""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.sparse as sp
import scipy.sparse.linalg as spla


from ._equations import _steady_state_adapter
from ._path_inputs import (
    align_path,
    align_shocks,
    align_vector,
    check_shock_columns,
    fit_shock_dates,
    mcp_pair,
    model_auxiliaries,
    normalize_mcp_bounds,
    resolve_mcp_equations,
    unpaired_mcp_bounds,
    warn_if_not_at_rest,
    _variable_index,
)


# Relative tolerance on the Newton STEP.
_STEP_TOL = 1e-10
# Armijo sufficient-decrease constant for backtracking line search.
_ARMIJO_C = 1e-4
# Dates of a path, and of every plan of a rolling simulation, when none are given.
_DEFAULT_PERIODS = 100


def _mcp_from_tags(model):
    """Resolve simple Dynare MCP tags without guessing a residual orientation.

    Tags use ``variable > parameter_expression`` or ``variable < expression``.
    The model equation itself must have Dynare's LHS-minus-RHS sign convention:
    nonnegative at a lower bound, nonpositive at an upper bound.
    """
    from ._parser import Parser, Tokenizer
    dag = getattr(model, "_dag", model)
    names = tuple(getattr(model, "variables", ()))
    params = dict(getattr(model, "_params", None) or getattr(model, "parameter_values", {}))
    bounds, equations = {}, {}
    for row, tags in getattr(dag, "equation_tags", {}).items():
        if "mcp" not in tags:
            continue
        match = re.fullmatch(r"\s*([A-Za-z_]\w*)\s*(>=|<=|>|<)\s*(.+?)\s*", tags["mcp"])
        if match is None or match[1] not in names:
            raise ValueError("Supported MCP tags have the form 'variable > bound' or 'variable < bound'")
        name, relation, expression = match.groups()
        if name in bounds:
            raise ValueError(f"Repeated MCP variable {name!r}; combine bounds through the Python API")
        parser = Parser(Tokenizer(expression).tokenize())
        parser.parameters = list(params)
        node = parser.parse_expression()
        if node.variables() or node.parameters() - params.keys() or parser._curr().type != "EOF":
            raise ValueError("MCP bound expressions may depend only on calibrated parameters")
        bound = float(node.eval({}, params))
        if not np.isfinite(bound):
            raise ValueError("MCP bounds must be finite")
        bounds[name] = (bound, None) if relation.startswith(">") else (None, bound)
        equations[name] = (int(row), 1.0)
    return bounds, equations


def _mcp_tag_rows(model) -> dict[str, tuple[int, float]]:
    """Rows of the equations tagged for a variable, for bounds given in Python."""
    try:
        return _mcp_from_tags(model)[1]
    except ValueError:
        return {}


def _declared_exogenous(model, endval: Mapping[str, float] | None, *, terminal: bool = True) -> dict[str, float]:
    """Exogenous values declared by ``initval`` and, unless ``terminal=False``, over them ``endval``."""
    names = tuple(getattr(model, "shocks", None) or ())
    dag = getattr(model, "_dag", None) or model
    params = getattr(model, "_params", None) or getattr(model, "parameter_values", None) or {}
    declared: dict[str, float] = {}
    for name, node in dict(getattr(dag, "initval", None) or {}).items():
        if name in names and hasattr(node, "eval"):
            try:
                declared[name] = float(node.eval({}, params))
            except (KeyError, ValueError, ArithmeticError):
                continue
    if terminal:
        final = endval or getattr(model, "endval_values", None) or getattr(dag, "endval_values", None) or {}
        declared.update({str(name): float(value) for name, value in dict(final).items() if name in names})
    return declared


_NOTHING_TO_ENFORCE = ("mcp=True requires explicit mcp_bounds or supported model MCP tags: without either "
                       "there is no bound to enforce and the path would be unconstrained")


def _validate_linear_solver(linear_solver: str, krylov_options: Mapping[str, Any] | None,
                            mcp: bool, mcp_bounds: Mapping | None) -> dict[str, Any]:
    """Reject unsupported backend combinations before evaluating the model."""
    if linear_solver not in ("direct", "krylov"):
        raise ValueError("linear_solver must be 'direct' or 'krylov'")
    if linear_solver == "direct":
        if krylov_options is not None:
            raise ValueError("krylov_options requires linear_solver='krylov'")
        return {}
    if krylov_options is not None and not isinstance(krylov_options, Mapping):
        raise TypeError("krylov_options must be a mapping or None")
    options = dict(krylov_options or {})
    allowed = {"preconditioner", "forcing", "krylov_method", "inner_m", "outer_k",
               "krylov_maxiter", "side", "max_log_move", "time_block", "progress", "checkpoint"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unsupported krylov_options: {sorted(map(str, unknown))}")
    from .stacked_newton import _check_positive_int, _check_positive_float, _PRECONDITIONER_NAMES

    for name in ("inner_m", "outer_k", "krylov_maxiter", "time_block"):
        if name in options and not (name == "time_block" and options[name] is None):
            _check_positive_int(options[name], name, minimum=0 if name == "outer_k" else 1)
    if options.get("max_log_move") is not None:
        _check_positive_float(options["max_log_move"], "max_log_move")
    if options.get("krylov_method", "lgmres") not in ("lgmres", "gmres"):
        raise ValueError("krylov_method must be 'lgmres' or 'gmres'")
    if options.get("side", "right") not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    pre = options.get("preconditioner")
    if isinstance(pre, str) and pre != "none" and pre not in _PRECONDITIONER_NAMES:
        raise ValueError(f"unknown preconditioner {pre!r}")
    if pre is not None and not (isinstance(pre, (str, np.ndarray, spla.LinearOperator))
                               or sp.issparse(pre) or callable(pre)
                               or hasattr(pre, "as_linear_operator")):
        raise TypeError("preconditioner must be a name, operator, array, callable or None")
    if "forcing" in options:
        try:
            lo, hi = options["forcing"]
            valid = 0.0 < float(lo) <= float(hi) < 1.0
        except (ValueError, TypeError) as exc:
            raise ValueError("forcing must be a pair with 0 < eta_min <= eta_max < 1") from exc
        if not valid:
            raise ValueError("forcing must satisfy 0 < eta_min <= eta_max < 1")
    for name in ("progress", "checkpoint"):
        if options.get(name) is not None and not callable(options[name]):
            raise TypeError(f"{name} must be callable")
    return options


@dataclass(frozen=True)
class PerfectForesightResult:
    """Result of deterministic non-linear perfect foresight simulation.

    Attributes
    ----------
    path : pd.DataFrame, shape (T, n_vars)
        Simulated trajectory of endogenous variables from t=1 to t=T.
    converged : bool
        Whether the stacked Newton-Raphson solver converged. Convergence
        requires BOTH a small residual and a negligible Newton step.
    iterations : int
        Number of Newton systems solved.
    residual_norm : float
        Maximum absolute equation residual across all periods and equations.
    terminal_error : float
        Maximum absolute distance between terminal state y_T and steady state y_ss.
    variable_names : tuple[str, ...]
        Names of endogenous variables.
    initial_residual_norm : float
        Residual infinity norm of the initial guess, before any Newton step.
    """

    path: pd.DataFrame
    converged: bool
    iterations: int
    residual_norm: float
    terminal_error: float
    variable_names: tuple[str, ...] = ()
    initial_residual_norm: float = float("nan")
    linear_solver: str = "direct"
    solver_diagnostics: Mapping[str, Any] = field(default_factory=dict)
    _audit_context: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)

    def to_frame(self) -> pd.DataFrame:
        """Return the simulated trajectory as a DataFrame."""
        return self.path.copy()

    def __getitem__(self, key: str) -> pd.Series:
        """Access a variable's simulated path by column name."""
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.path.columns:
            return self.path[key]
        raise KeyError(f"Variable or attribute {key!r} not found in PerfectForesightResult.")

    def summary(self, as_dataframe: bool = False) -> str | pd.DataFrame:
        """Render summary of convergence and variable trajectory statistics.

        Parameters
        ----------
        as_dataframe : bool, default False
            If True, returns a pandas DataFrame with summary statistics.
            If False, returns a publication-formatted string report.
        """
        stats = self.path.describe().T[["mean", "std", "min", "max"]].copy()
        if not self.path.empty:
            stats["initial"] = self.path.iloc[0].values
            stats["terminal"] = self.path.iloc[-1].values
        if as_dataframe:
            return stats

        lines = [
            "PERFECT FORESIGHT SIMULATION RESULT",
            "=" * 72,
            f"Convergence status  : {'CONVERGED' if self.converged else 'FAILED'}",
            f"Linear solver       : {self.linear_solver}",
            f"Iterations          : {self.iterations}",
            f"Residual norm       : {self.residual_norm:.4e}"
            + (
                f"  (initial guess: {self.initial_residual_norm:.4e})"
                if np.isfinite(self.initial_residual_norm)
                else ""
            ),
            f"Terminal error      : {self.terminal_error:.4e}",
            f"Simulation horizon  : {len(self.path)} periods",
            f"Endogenous variables: {', '.join(map(str, self.path.columns))}",
            "-" * 72,
            "TRAJECTORY SUMMARY (t=1..T):",
            stats.round(6).to_string(),
            "=" * 72,
        ]
        return "\n".join(lines)

    def to_markdown(self, *, head: int | None = None, index: bool = True, **kwargs) -> str:
        """Render simulation path as a Markdown table."""
        from puremacro.reports import _df_to_markdown

        df = self.path.head(head) if head is not None else self.path
        return _df_to_markdown(df, index=index)

    def to_latex(self, *, head: int | None = None, index: bool = True, **kwargs) -> str:
        """Render simulation path as a LaTeX tabular environment."""
        from puremacro.reports import _df_to_latex

        df = self.path.head(head) if head is not None else self.path
        return _df_to_latex(df, index=index)

    def to_typst(self, *, head: int | None = None, index: bool = True, **kwargs) -> str:
        """Render simulation path as a Typst table."""
        from puremacro.reports import _df_to_typst

        df = self.path.head(head) if head is not None else self.path
        return _df_to_typst(df, index=index)

    def plot(
        self,
        variables: Sequence[str] | None = None,
        style: str = "publication",
        *,
        ax=None,
        title: str | None = None,
        xlabel: str = "Period (t)",
        ylabel: str = "Level",
        **kwargs,
    ):
        """Plot simulated variable trajectories."""
        from puremacro.plot import _new_ax

        if variables is not None:
            cols = [v for v in variables if v in self.path.columns]
            if not cols:
                raise ValueError(
                    f"None of requested variables {variables} found in {list(self.path.columns)}"
                )
        else:
            cols = list(self.path.columns)

        fig, ax = _new_ax(ax)

        if style == "publication":
            from puremacro.plotting.bw_style import bw_colors, bw_linestyles

            colors = bw_colors(len(cols))
            linestyles = bw_linestyles(len(cols))
            for i, col in enumerate(cols):
                ax.plot(
                    self.path.index,
                    self.path[col],
                    label=str(col),
                    color=colors[i],
                    linestyle=linestyles[i],
                    linewidth=1.3,
                    **kwargs,
                )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle=":", linewidth=0.5, color="0.7", alpha=0.7)
        else:
            for col in cols:
                ax.plot(
                    self.path.index,
                    self.path[col],
                    label=str(col),
                    linewidth=1.3,
                    **kwargs,
                )
            ax.grid(True, alpha=0.3)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title is not None:
            ax.set_title(title)
        else:
            ax.set_title("Deterministic Simulation (Perfect Foresight)")
        ax.legend(loc="best", frameon=False)
        return fig


@dataclass(frozen=True)
class MCPResult:
    """Result of Mixed Complementarity Problem (MCP) non-linear simulation.

    Attributes
    ----------
    converged : bool
        Whether the Semismooth Newton solver converged.
    iterations : int
        Number of Newton iterations executed.
    residuals : np.ndarray
        Array of equation residuals at the solution.
    binding_periods : dict[str, list[int]]
        Dictionary mapping constrained variable names to lists of 1-based period
        indices where the bound is active.
    path : pd.DataFrame
        Simulated trajectory of endogenous variables from t=1 to t=T.
    residual_norm : float
        Maximum absolute Fischer-Burmeister residual across all periods and equations.
    terminal_error : float
        Maximum absolute distance between terminal state y_T and terminal steady state.
    complementarity_residual : float
        Maximum complementarity violation max_{t, k} |(y_{k, t} - bound) * f_k|.
    variable_names : tuple[str, ...]
        Names of endogenous variables.
    initial_residual_norm : float
        Residual infinity norm of the initial guess.
    """

    converged: bool = True
    iterations: int = 0
    residuals: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    binding_periods: dict[str, list[int]] = field(default_factory=dict)
    path: pd.DataFrame = field(default_factory=pd.DataFrame)
    residual_norm: float = 0.0
    terminal_error: float = 0.0
    complementarity_residual: float = 0.0
    variable_names: tuple[str, ...] = ()
    initial_residual_norm: float = float("nan")
    physical_mcp_feasibility: float = 0.0
    physical_complementarity_residual: float = 0.0
    physical_residual_norm: float = 0.0
    linear_solver: str = "direct"
    solver_diagnostics: Mapping[str, Any] = field(default_factory=dict)
    _audit_context: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if not self.variable_names and not self.path.empty:
            object.__setattr__(self, "variable_names", tuple(map(str, self.path.columns)))
        if self.residual_norm == 0.0 and self.residuals.size > 0:
            object.__setattr__(self, "residual_norm", float(np.max(np.abs(self.residuals))))
        if self.physical_residual_norm == 0.0 and self.residual_norm != 0.0:
            object.__setattr__(self, "physical_residual_norm", float(self.residual_norm))
        if self.physical_complementarity_residual == 0.0 and self.complementarity_residual != 0.0:
            object.__setattr__(self, "physical_complementarity_residual", float(self.complementarity_residual))

    def to_frame(self) -> pd.DataFrame:
        """Return the simulated trajectory as a DataFrame."""
        return self.path.copy()

    def __getitem__(self, key: str) -> pd.Series:
        """Access a variable's simulated path by column name."""
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.path.columns:
            return self.path[key]
        raise KeyError(f"Variable or attribute {key!r} not found in MCPResult.")

    def summary(self, as_dataframe: bool = False) -> str | pd.DataFrame:
        """Render summary of MCP convergence and constraint regimes."""
        stats = self.path.describe().T[["mean", "std", "min", "max"]].copy()
        if not self.path.empty:
            stats["initial"] = self.path.iloc[0].values
            stats["terminal"] = self.path.iloc[-1].values
        if as_dataframe:
            return stats

        binding_lines = []
        if self.binding_periods:
            for v, p_list in self.binding_periods.items():
                if p_list:
                    sample_p = p_list[:10]
                    suffix = "..." if len(p_list) > 10 else ""
                    binding_lines.append(f"  {v}: {len(p_list)} periods (periods {sample_p}{suffix})")
                else:
                    binding_lines.append(f"  {v}: never binding (0 periods)")
        else:
            binding_lines.append("  (None)")

        lines = [
            "MIXED COMPLEMENTARITY PROBLEM (MCP) SIMULATION RESULT",
            "=" * 72,
            f"Convergence status      : {'CONVERGED' if self.converged else 'FAILED'}",
            f"Semismooth Newton iter  : {self.iterations}",
            f"Residual norm (FB MCP)  : {self.residual_norm:.4e}"
            + (
                f"  (initial guess: {self.initial_residual_norm:.4e})"
                if np.isfinite(self.initial_residual_norm)
                else ""
            ),
            f"Complementarity error   : {self.complementarity_residual:.4e}",
            f"Terminal error          : {self.terminal_error:.4e}",
            f"Simulation horizon      : {len(self.path)} periods",
            f"Endogenous variables    : {', '.join(map(str, self.path.columns))}",
            "Active constraint periods:",
            *binding_lines,
            "-" * 72,
            "TRAJECTORY SUMMARY (t=1..T):",
            stats.round(6).to_string(),
            "=" * 72,
        ]
        return "\n".join(lines)

    def to_markdown(self, *, head: int | None = None, index: bool = True, **kwargs) -> str:
        """Render simulation path as a Markdown table."""
        from puremacro.reports import _df_to_markdown

        df = self.path.head(head) if head is not None else self.path
        return _df_to_markdown(df, index=index)

    def to_latex(self, *, head: int | None = None, index: bool = True, **kwargs) -> str:
        """Render simulation path as a LaTeX tabular environment."""
        from puremacro.reports import _df_to_latex

        df = self.path.head(head) if head is not None else self.path
        return _df_to_latex(df, index=index)

    def to_typst(self, *, head: int | None = None, index: bool = True, **kwargs) -> str:
        """Render simulation path as a Typst table."""
        from puremacro.reports import _df_to_typst

        df = self.path.head(head) if head is not None else self.path
        return _df_to_typst(df, index=index)

    def plot(
        self,
        variables: Sequence[str] | None = None,
        style: str = "publication",
        *,
        ax=None,
        title: str | None = None,
        xlabel: str = "Period (t)",
        ylabel: str = "Level",
        **kwargs,
    ):
        """Plot simulated variable trajectories with shaded constraint binding spans."""
        from puremacro.plot import _new_ax

        if variables is not None:
            cols = [v for v in variables if v in self.path.columns]
            if not cols:
                raise ValueError(
                    f"None of requested variables {variables} found in {list(self.path.columns)}"
                )
        else:
            cols = list(self.path.columns)

        fig, ax = _new_ax(ax)

        # Shade binding periods
        if self.binding_periods:
            all_bound_t = set()
            for v in cols:
                if v in self.binding_periods:
                    all_bound_t.update(self.binding_periods[v])
            for t_idx in sorted(all_bound_t):
                ax.axvspan(t_idx - 0.45, t_idx + 0.45, color="0.88", alpha=0.4, zorder=-1)

        if style == "publication":
            from puremacro.plotting.bw_style import bw_colors, bw_linestyles

            colors = bw_colors(len(cols))
            linestyles = bw_linestyles(len(cols))
            for i, col in enumerate(cols):
                ax.plot(
                    self.path.index,
                    self.path[col],
                    label=str(col),
                    color=colors[i],
                    linestyle=linestyles[i],
                    linewidth=1.3,
                    **kwargs,
                )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle=":", linewidth=0.5, color="0.7", alpha=0.7)
        else:
            for col in cols:
                ax.plot(
                    self.path.index,
                    self.path[col],
                    label=str(col),
                    linewidth=1.3,
                    **kwargs,
                )
            ax.grid(True, alpha=0.3)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title is not None:
            ax.set_title(title)
        else:
            ax.set_title("Mixed Complementarity Problem Simulation (MCP)")
        ax.legend(loc="best", frameon=False)
        return fig


def find_steady_state(
    model_or_equations: Any,
    *,
    variables: Sequence[str] | None = None,
    shocks: Sequence[str] | None = None,
    params: Mapping[str, float] | None = None,
    exo_values: Mapping[str, float] | Sequence[float] | None = None,
    guess: Mapping[str, float] | Sequence[float] | None = None,
    tol: float = 1e-10,
    solve_algo: str = "block",
) -> np.ndarray:
    """Statically compute steady state under permanent exogenous shocks or parameter values.

    Where the model has a unit root, the variable that carries it keeps the level of ``guess``
    (by default the model's own ``steady_state`` or ``initval``), and a
    :class:`~puremacro.dsge.StructuralSingularityWarning` names it.
    """
    from puremacro.dsge.build import _Vec
    from puremacro.dsge.steady import (
        _keep_free_levels, _settle_small_terms, _singular_policy, _solve_in_own_units,
        _steady_violation, _warn_if_singular,
    )

    if hasattr(model_or_equations, "_dynare_equations") and model_or_equations._dynare_equations is not None:
        eqs = model_or_equations._dynare_equations
        v_list = list(variables or model_or_equations.variables)
        s_list = list(shocks or model_or_equations.shocks)
        p_dict = dict(model_or_equations._params or {})
        if params:
            p_dict.update(params)
    elif hasattr(model_or_equations, "compile_equations") and hasattr(model_or_equations, "variables"):
        eqs = model_or_equations.compile_equations()
        v_list = list(variables or model_or_equations.variables)
        s_list = list(shocks or model_or_equations.shocks)
        p_dict = dict(getattr(model_or_equations, "parameter_values", {}))
        if params:
            p_dict.update(params)
    elif callable(model_or_equations):
        eqs = model_or_equations
        v_list = list(variables) if variables is not None else []
        s_list = list(shocks) if shocks is not None else []
        p_dict = dict(params or {})
    else:
        raise TypeError(f"Unsupported model_or_equations type: {type(model_or_equations)}")
    if params and getattr(model_or_equations, "calibrated_parameters", None):
        # What the steady_state_model block computes follows the parameters given here.
        model_or_equations._dag.validate_overrides(params)
        p_dict = model_or_equations._dag.evaluate_calibration(p_dict)[0]

    # Exogenous values
    if isinstance(exo_values, Mapping):
        unknown = [str(name) for name in exo_values if name not in s_list and name not in v_list]
        if unknown:
            raise ValueError(f"exo_values names {unknown}, which the model does not declare; "
                             f"declared shocks: {s_list}")
        exo_arr = np.array([float(exo_values.get(s, 0.0)) for s in s_list], dtype=float)
    elif exo_values is not None:
        exo_arr = np.asarray(exo_values, dtype=float).ravel()
    else:
        exo_arr = np.zeros(len(s_list), dtype=float)

    # Initial guess
    from_ones = False
    if isinstance(guess, Mapping):
        guess_arr = np.array([float(guess.get(v, 0.0)) for v in v_list], dtype=float)
    elif guess is not None:
        guess_arr = np.asarray(guess, dtype=float).ravel()
    elif hasattr(model_or_equations, "steady_state") and model_or_equations.steady_state is not None:
        guess_arr = np.array([float(model_or_equations.steady_state[v]) for v in v_list], dtype=float)
    elif isinstance(getattr(model_or_equations, "guess", None), Mapping):
        guess_arr = np.array([float(model_or_equations.guess.get(v, 0.0)) for v in v_list], dtype=float)
    else:
        guess_arr = np.ones(len(v_list), dtype=float)
        from_ones = True
    # A .mod file without initval starts at zero, so that is where a level left free stays.
    rest = np.zeros(len(v_list)) if from_ones and getattr(
        model_or_equations, "_dag", None) is not None else guess_arr

    p_vec = _Vec(list(p_dict.keys()), list(p_dict.values()), what="parameter")
    e_vec = _Vec(s_list, exo_arr, what="shock")

    def dated_fn(levels: np.ndarray) -> np.ndarray:
        """Residuals at the lead, current and lagged levels, one after the other."""
        dates = np.reshape(levels, (3, -1))
        try:
            out = eqs(*(_Vec(v_list, y_val, what="variable") for y_val in dates), e_vec, p_vec)
        except TypeError:
            eps_val = exo_arr if len(s_list) > 1 else (exo_arr[0] if len(exo_arr) else 0.0)
            out = eqs(*dates, eps_val)
        return np.asarray(out, dtype=float).ravel()

    def static_fn(y_val: np.ndarray) -> np.ndarray:
        return dated_fn(np.tile(y_val, 3))

    # Try hybr, then lm, then df-sane
    sol = scipy.optimize.root(static_fn, guess_arr, method="hybr", tol=tol)
    if not sol.success or np.max(np.abs(static_fn(sol.x))) > max(tol, 1e-6):
        sol_lm = scipy.optimize.root(static_fn, guess_arr, method="lm", tol=tol)
        if sol_lm.success and np.max(np.abs(static_fn(sol_lm.x))) < np.max(np.abs(static_fn(sol.x))):
            sol = sol_lm
    if not sol.success or np.max(np.abs(static_fn(sol.x))) > max(tol, 1e-6):
        sol_df = scipy.optimize.root(static_fn, guess_arr, method="df-sane", tol=tol)
        if sol_df.success and np.max(np.abs(static_fn(sol_df.x))) < np.max(np.abs(static_fn(sol.x))):
            sol = sol_df

    found = np.asarray(sol.x, dtype=float)
    left = np.abs(static_fn(found))
    accept = max(tol, 1e-6)
    if left.shape == found.shape == guess_arr.shape and np.isfinite(found).all():
        # The absolute residual says little where levels are large or terms are small.
        if np.max(_steady_violation(static_fn, found, left, tol), initial=0.0) > tol:
            scaled = _solve_in_own_units(static_fn, (found, guess_arr), tol)
            found = found if scaled is None else scaled
        else:
            found = _settle_small_terms(static_fn, found, tol)
        left = _steady_violation(static_fn, found, static_fn(found), accept)
        if np.max(left, initial=0.0) <= accept:
            names = getattr(model_or_equations, "equation_names", None) or [
                f"eq_{i + 1}" for i in range(len(v_list))]
            found, info = _keep_free_levels(
                static_fn, found, rest, dated_fn, v_list, names, max(tol, 1e-8),
                _singular_policy(getattr(model_or_equations, "_allow_singular", None)))
            _warn_if_singular(info)
            left = _steady_violation(static_fn, found, static_fn(found), accept)
    residual = float(np.max(left, initial=0.0))
    if not residual <= accept:
        tiny = float(np.max(np.abs(static_fn(found)), initial=0.0)) <= accept
        warnings.warn(
            f"find_steady_state: no steady state was found from this guess; the returned point leaves a "
            f"static residual of {residual:.3g}" + (" of the size of its terms" if tiny else "")
            + ". Give a better guess.",
            RuntimeWarning, stacklevel=2)
    return found


def _static_residual(model: Any, names: Sequence[str],
                     exogenous: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The model's static equations at fixed exogenous values, in ``names`` order."""
    from puremacro.dsge.build import _Vec

    equations = getattr(model, "_dynare_equations", None)
    if equations is None:
        equations = model.compile_equations()
    evaluate = _steady_state_adapter(equations)
    params = getattr(model, "_params", None) or getattr(model, "parameter_values", {}) or {}
    p_vec = _Vec(list(params), list(params.values()), what="parameter")
    e_vec = _Vec(list(model.shocks), exogenous, what="shock")

    def residual(values: np.ndarray) -> np.ndarray:
        point = _Vec(list(names), values, what="variable")
        return np.asarray(evaluate(point, point, point, e_vec, p_vec, steady_state=point), dtype=float)

    return residual


def _rolling_boundaries(
    model: Any,
    names: Sequence[str],
    expected: np.ndarray,
    residual_at: Callable[[np.ndarray], Callable[[np.ndarray], np.ndarray]],
    *,
    remedy: str | None = None,
    stacklevel: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Default initial state and terminal boundary of a solver that renews its plan.

    The terminal boundary is the steady state at ``expected``, the exogenous
    values at the last date of every plan. The initial state is the steady state
    before the experiment, at the exogenous values that ``initval`` declares
    (zero when it gives none). ``residual_at(exogenous)`` returns the static
    equations. A declared steady state is kept where it satisfies them, and
    solved from otherwise. When it does not hold at zero and ``initval`` gives no
    other values, it stays the initial state: it belongs to exogenous values that
    are not declared anywhere. ``remedy`` is given when the caller did not choose
    ``expected``, which is then zero; it completes the warning that some
    exogenous variable has another level at rest.
    """
    from .steady import _steady_violation

    declared = getattr(model, "steady_state", None)
    values = declared if declared is not None else getattr(model, "guess", None)
    if values is None:
        start = np.ones(len(names))
    elif isinstance(values, (Mapping, pd.Series)):
        start = np.array([float(values.get(name, 0.0)) for name in names], dtype=float)
    else:
        start = np.asarray(values, dtype=float).ravel()
    solved_model = getattr(model, "_dynare_equations", None) is not None or not hasattr(model, "compile_equations")
    auxiliaries = model_auxiliaries(model)
    own = np.array([name not in auxiliaries for name in names], dtype=bool)

    def gap(residual: Callable[[np.ndarray], np.ndarray], candidate: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            try:
                left = np.asarray(residual(candidate), dtype=float)
                if left.shape == candidate.shape:
                    left = _steady_violation(residual, candidate, left, 1e-6)
                worst = float(np.max(np.abs(left)))
            except (ArithmeticError, ValueError):
                return float("inf")
        return worst if np.isfinite(worst) else float("inf")

    def rest_point(exogenous: np.ndarray) -> tuple[np.ndarray, str, float]:
        residual = residual_at(exogenous)
        if declared is not None:
            if gap(residual, start) <= 1e-6:
                return start, "declared", 0.0
            # The equations of a solved model may be written in deviations; they
            # rest at zero whatever levels are declared.
            if solved_model and gap(residual, np.zeros(len(names))) <= 1e-6:
                return np.zeros(len(names)), "zero", 0.0
        try:
            with np.errstate(all="ignore"):
                solved = find_steady_state(model, variables=names, exo_values=exogenous.tolist(),
                                           guess=start.tolist())
        except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            solved = start
        left = gap(residual, solved)
        found = solved.shape == start.shape and np.isfinite(solved).all() and left <= 1e-6
        return solved, "solved" if found else "none", left

    def near_declared(point: np.ndarray) -> bool:
        # A rounded declaration, or one that leaves out an auxiliary variable.
        distance = np.abs(point - start) / np.maximum(1.0, np.abs(start))
        return bool(np.all(distance[own] <= 1e-3))

    shocks = tuple(str(name) for name in getattr(model, "shocks", ()) or ())
    end, kind, left = rest_point(expected)
    if kind == "none":
        at = {name: float(value) for name, value in zip(shocks, expected)}
        raise ValueError(
            f"No steady state was found from the model's declared values with the exogenous variables at {at} "
            f"(static residual {left:.3g}). {'' if remedy is None else remedy + ' '}Give better initval values, "
            "declare a steady_state_model block, or pass y_ss explicitly")
    levels = {name: value for name, value in _declared_exogenous(model, None, terminal=False).items() if value != 0.0}
    if remedy is not None and levels:
        warnings.warn(f"initval gives {levels} for exogenous variables. {remedy}", UserWarning, stacklevel=stacklevel)
    elif remedy is not None and declared is not None and kind == "solved" and not near_declared(end):
        warnings.warn("The declared steady state does not satisfy the equations with every exogenous variable at "
                      f"zero, so the plans end at another one. {remedy}", UserWarning, stacklevel=stacklevel)

    before = np.array([levels.get(name, 0.0) for name in shocks], dtype=float)
    begin = end
    if not np.array_equal(before, expected):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            begin, kind, left = rest_point(before)
    if declared is not None and (kind == "none" or (
            kind == "solved" and not levels and not near_declared(begin))):
        begin = start
    elif kind == "none":
        raise ValueError(f"No steady state was found at the exogenous values {levels} that initval declares "
                         f"(static residual {left:.3g}). Give better initval values or pass y_init explicitly")
    return begin.copy(), end


def simulate_surprise_shocks(
    model_or_equations: Any,
    surprise_shocks: np.ndarray | Sequence[Any] | Mapping[str, Sequence[float]],
    *,
    horizon: int = 100,
    y_init: np.ndarray | None = None,
    y_ss: np.ndarray | None = None,
    baseline_shocks: np.ndarray | Sequence[Any] | None = None,
    mcp: bool = False,
    mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None = None,
    tol: float = 1e-8,
    max_iter: int = 50,
    variable_names: Sequence[str] | None = None,
    mcp_equations: Mapping[str | int, int | tuple[int, float]] | None = None,
    **kwargs,
) -> PerfectForesightResult | MCPResult:
    """Solve a rolling sequence of unanticipated shocks (MIT shocks).

    At each date the shock of that date becomes known, the plan over ``horizon``
    dates is solved again from the state reached, and its first date is kept.

    Parameters
    ----------
    model_or_equations : model or callable
        As in :func:`solve_perfect_foresight`.
    surprise_shocks : array, DataFrame or mapping
        One row per simulated date. A DataFrame or a mapping ``{shock: path}``
        is read by name for a model with declared shocks; unknown names raise.
    horizon : int
        Dates in each plan.
    y_init, y_ss : optional
        State before the first date and terminal boundary of every plan. When
        omitted, ``y_ss`` is the steady state at the exogenous values of the last
        date of the plans (the last row of ``baseline_shocks``): the one the model
        declares if it satisfies the equations there, and otherwise a solution
        found from it. ``y_init`` is then the steady state before the experiment,
        declared by the model or solved for at the exogenous values of ``initval``.
        When ``y_ss`` is given, ``y_init`` equals it by default.
    baseline_shocks : array, DataFrame or mapping, optional
        Exogenous values expected in every plan after its first date; the last
        row is repeated up to ``horizon``. The default is zero, with a warning if
        the model declares another level at rest, such as productivity equal to 1.
    mcp, mcp_bounds, mcp_equations
        Complementarity bounds, as in :func:`solve_perfect_foresight`. With
        bounds, each plan starts from the previous one shifted by one date.
    **kwargs
        Other options of :func:`solve_perfect_foresight`.
    """
    is_mcp = bool(mcp or mcp_bounds)
    shock_labels = getattr(model_or_equations, "shocks", None)
    s_arr = align_shocks(surprise_shocks, shock_labels, "surprise_shocks",
                         reference=_declared_exogenous(model_or_equations, None))
    if shock_labels is not None:
        s_arr = check_shock_columns(s_arr, tuple(shock_labels), "surprise_shocks")
    if s_arr.ndim == 1:
        s_arr = s_arr.reshape(-1, 1)
    T_surprise, n_shocks = s_arr.shape

    if baseline_shocks is not None:
        base_exo = align_shocks(baseline_shocks, shock_labels, "baseline_shocks",
                                reference=_declared_exogenous(model_or_equations, None))
        if shock_labels is not None:
            base_exo = check_shock_columns(base_exo, tuple(shock_labels), "baseline_shocks")
        if base_exo.ndim == 1 and n_shocks == 1:
            base_exo = base_exo.reshape(-1, 1)
        if base_exo.ndim != 2 or base_exo.shape[1] != n_shocks or not len(base_exo):
            raise ValueError(f"baseline_shocks has shape {base_exo.shape}, expected one row per date and "
                             f"{n_shocks} column(s)")
        if base_exo.shape[0] < horizon:
            last_row = base_exo[-1:, :]
            pad = np.repeat(last_row, horizon - base_exo.shape[0], axis=0)
            base_exo = np.vstack([base_exo, pad])
        else:
            base_exo = base_exo[:horizon].copy()
    else:
        base_exo = np.zeros((horizon, n_shocks), dtype=float)

    start_val: np.ndarray | None = None
    if hasattr(model_or_equations, "variables"):
        v_list = list(variable_names or model_or_equations.variables)
        if y_ss is not None:
            ss_val = align_vector(y_ss, v_list, "y_ss", model_auxiliaries(model_or_equations))
        else:
            remedy = None if baseline_shocks is not None else (
                "Every plan expects each exogenous variable at zero after its first date, because baseline_shocks "
                "was not given; pass their values at rest in baseline_shocks.")
            start_val, ss_val = _rolling_boundaries(
                model_or_equations, v_list, base_exo[-1],
                lambda exogenous: _static_residual(model_or_equations, v_list, exogenous), remedy=remedy)
    else:
        ss_val = align_vector(y_ss, variable_names, "y_ss") if y_ss is not None else np.zeros(1)
        v_list = list(variable_names or [f"y_{i}" for i in range(len(ss_val))])

    if y_init is not None:
        current_state = align_vector(y_init, v_list, "y_init", model_auxiliaries(model_or_equations))
    else:
        current_state = ss_val.copy() if start_val is None else start_val
    n_vars = len(current_state)

    realized_path = np.zeros((T_surprise, n_vars), dtype=float)
    total_iter = 0
    max_res = 0.0
    all_binding: dict[str, list[int]] = {}
    all_converged = True
    rolling_diagnostics = []
    previous_plan: np.ndarray | None = None

    for t in range(T_surprise):
        exo_path_t = base_exo.copy()
        exo_path_t[0, :] = s_arr[t, :]

        def solve_plan(start: Any, state=current_state, exogenous=exo_path_t, first=t == 0):
            options = dict(kwargs)
            options["check_terminal"] = bool(first and kwargs.get("check_terminal", True))
            if start is not None:
                options["initial_path"] = start
            return solve_perfect_foresight(
                model_or_equations,
                y_init=state,
                y_ss=ss_val,
                exogenous_path=exogenous,
                n_periods=horizon,
                mcp=mcp,
                mcp_bounds=mcp_bounds,
                mcp_equations=mcp_equations,
                tol=tol,
                max_iter=max_iter,
                variable_names=v_list,
                **options,
            )

        if is_mcp and previous_plan is not None:
            # The previous plan already carries the binding dates; the default
            # start is the fallback when the new shock moves them too far.
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                res_t = solve_plan(np.vstack([previous_plan[1:], ss_val]))
            if not res_t.converged:
                res_t = solve_plan(None)
        else:
            res_t = solve_plan(None)
        previous_plan = res_t.path.to_numpy()
        if mcp_bounds:
            mcp_equations = res_t.solver_diagnostics.get("mcp_equations", mcp_equations)

        current_state = res_t.path.iloc[0].to_numpy()
        realized_path[t, :] = current_state
        total_iter += res_t.iterations
        max_res = max(max_res, getattr(res_t, "residual_norm", 0.0))
        all_converged = all_converged and res_t.converged
        rolling_diagnostics.append(getattr(res_t, "solver_diagnostics", {}))

        if hasattr(res_t, "binding_periods"):
            for v_name, b_periods in res_t.binding_periods.items():
                if 1 in b_periods:
                    all_binding.setdefault(v_name, []).append(t + 1)

    path_df = pd.DataFrame(
        realized_path,
        index=pd.RangeIndex(1, T_surprise + 1, name="t"),
        columns=v_list,
    )

    if is_mcp:
        return MCPResult(
            path=path_df,
            converged=all_converged,
            iterations=total_iter,
            residuals=np.zeros((T_surprise, n_vars)),
            binding_periods=all_binding,
            residual_norm=max_res,
            terminal_error=float(np.max(np.abs(realized_path[-1] - ss_val))),
            variable_names=tuple(v_list),
            linear_solver=kwargs.get("linear_solver", "direct"),
            solver_diagnostics={"mode": "surprise", "rolling_solves": tuple(rolling_diagnostics)},
        )

    return PerfectForesightResult(
        path=path_df,
        converged=all_converged,
        iterations=total_iter,
        residual_norm=max_res,
        terminal_error=float(np.max(np.abs(realized_path[-1] - ss_val))),
        variable_names=tuple(v_list),
        linear_solver=kwargs.get("linear_solver", "direct"),
        solver_diagnostics={"mode": "surprise", "rolling_solves": tuple(rolling_diagnostics)},
    )


def solve_perfect_foresight(
    model_or_equations: Any = None,
    y_init: np.ndarray | None = None,
    y_ss: np.ndarray | None = None,
    exogenous_path: np.ndarray | None = None,
    n_periods: int | None = None,
    tol: float = 1e-8,
    max_iter: int = 50,
    dampening: float = 1.0,
    *,
    periods: int | None = None,
    shocks: Any | None = None,
    y_end: np.ndarray | None = None,
    mcp: bool = False,
    mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None = None,
    variable_names: Sequence[str] | None = None,
    initial_path: np.ndarray | None = None,
    method: str = "auto",
    verbose: bool = False,
    equations_fn: Callable | None = None,
    surprise: bool = False,
    histval: Mapping[str, float] | None = None,
    endval: Mapping[str, float] | None = None,
    linear_solver: str = "direct",
    krylov_options: Mapping[str, Any] | None = None,
    jacobian_fn: Callable | None = None,
    mcp_equations: Mapping[str | int, int | tuple[int, float]] | None = None,
    terminal_policy: Callable | None = None,
    terminal_jacobian: Callable | None = None,
    check_terminal: bool = True,
) -> PerfectForesightResult | MCPResult:
    r"""Solve a nonlinear perfect-foresight path, optionally with MCP bounds.

    ``y_end`` (or ``y_ss``) supplies the terminal boundary and the fixed
    ``STEADY_STATE()`` reference. A parsed ``endval`` supplies literal terminal
    values unless followed by ``steady`` or ``endval_steady``. For the Python
    ``endval`` argument, endogenous values are literal; an exogenous-only
    mapping requests a terminal steady-state solve. Residual callables may
    explicitly declare a ``steady_state`` argument to receive this reference.
    A terminal boundary that is not a rest point at the terminal exogenous
    values, such as the old steady state after a permanent change, warns; pass
    ``check_terminal=False`` when a literal boundary is intended. The check runs
    when the exogenous path ends in zeros or in a repeated row, and only for
    models in which a lead carries the boundary into the path.

    ``shocks`` (or ``exogenous_path``) holds one row per date: row 0 is date 1.
    ``periods`` is the horizon, after which the terminal boundary holds. It
    defaults to 100, or to the number of rows of a longer array. An array with
    fewer rows than the horizon raises. Rows after ``periods`` are ignored, with a
    warning when they are not zero. An array of ``periods + 2`` rows whose first
    and last rows are zero is read with one boundary row at each end, with a
    warning; if either is not zero the call raises. For a model, a DataFrame with
    text columns or a mapping ``{shock: path}`` is read by name: unknown names
    raise, omitted shocks are zero, and the paths of a mapping are completed with
    zeros up to the horizon. ``y_init`` and ``y_end`` accept mappings and labelled
    Series, also read by name; arrays follow the declared order.

    ``surprise=True`` runs :func:`simulate_surprise_shocks`: each row of
    ``shocks`` becomes known only at its own date. Without ``periods`` every row
    is simulated and each plan covers 100 dates. ``periods`` sets both the number
    of simulated dates and the length of the plans; call
    :func:`simulate_surprise_shocks` to choose them separately.

    ``linear_solver='direct'`` retains the sparse Newton engine. ``'krylov'``
    uses the matrix-free stacked Newton-Krylov engine with the same prepared
    equations, boundaries and shocks. Its convergence requires both a small
    residual (scaled by the terminal Jacobian blocks) and a small full Newton
    direction. Numerical failures warn and return ``converged=False`` with
    ``solver_diagnostics``; there is no silent direct fallback. Semismooth MCP
    complementarity bounds and ``terminal_policy`` are supported on both
    ``direct`` and ``krylov``.
    ``krylov_options`` accepts preconditioner, forcing, krylov_method, inner_m,
    outer_k, krylov_maxiter, side, max_log_move, time_block, progress and checkpoint.
    Tolerances and ``dampening`` remain the named arguments above. ``dampening``
    is the fraction of the Newton step tried first. With the direct engine it
    doubles, up to one, after each step taken without backtracking; with
    ``'krylov'`` it caps every step.

    ``method='auto'`` uses sparse symbolic date derivatives for parsed models.
    ``jacobian_fn(lead,current,lag,shocks)`` may instead return ``(A,B,C)``.

    ``mcp=True`` enforces the ``[mcp='...']`` tags of the model, or
    ``mcp_bounds={variable: (lower, upper)}`` when given (``None`` or an infinite
    value for an absent bound), and raises when there is neither. Each bound
    relaxes one equation, and which one is part of the model: the policy rule for
    a policy rate, the Euler equation for a borrowing limit. ``mcp_equations``
    states it, as a row index or a ``(row, sign)`` pair; a positive sign means
    the residual is nonnegative at a lower bound. A variable may be left out when
    an equation is tagged for it, or when only one row can be relaxed
    without leaving another variable undetermined. Any other case raises and
    lists the candidates; the order of the variables plays no role. The pairing
    used is in ``solver_diagnostics["mcp_equations"]``.

    ``terminal_policy(last_state)`` replaces the last lead boundary, while
    ``y_end`` remains the fixed STEADY_STATE reference; its chain rule is
    included in both sparse direct and matrix-free Krylov Jacobian operators.
    """
    from puremacro.dsge.build import _Vec

    krylov_settings = _validate_linear_solver(linear_solver, krylov_options, mcp, mcp_bounds)
    for name, value in (("jacobian_fn", jacobian_fn), ("terminal_policy", terminal_policy),
                        ("terminal_jacobian", terminal_jacobian)):
        if value is not None and not callable(value):
            raise TypeError(f"{name} must be callable")
    if terminal_jacobian is not None and terminal_policy is None:
        raise ValueError("terminal_jacobian requires terminal_policy")
    if mcp_equations is not None and not mcp_bounds:
        raise ValueError("mcp_equations requires mcp_bounds")
    if mcp and mcp_bounds is None:
        mcp_bounds, tag_equations = _mcp_from_tags(model_or_equations)
        if mcp_equations is None:
            mcp_equations = tag_equations
    if mcp and not mcp_bounds:
        raise ValueError(_NOTHING_TO_ENFORCE)
    if mcp_bounds:
        mcp_bounds = normalize_mcp_bounds(mcp_bounds)
    if mcp_equations is not None:
        extra = [key for key in mcp_equations if key not in (mcp_bounds or {})]
        if extra:
            raise ValueError(f"mcp_equations must map exactly variables that mcp_bounds limits; it names {extra}, "
                             f"and the bounds are on {list(mcp_bounds or {})}")

    # 1. Resolve horizon
    raw_shocks = shocks if shocks is not None else exogenous_path
    shock_label = "shocks" if shocks is not None else "exogenous_path"
    given_periods = periods if periods is not None else n_periods
    exo_arr: np.ndarray | None = None
    if raw_shocks is not None:
        source = model_or_equations if equations_fn is None else None
        source_shocks = getattr(source, "shocks", None)
        # Surprises are the dates to simulate; any other path has to cover the horizon.
        dates = given_periods if given_periods is not None or surprise else _DEFAULT_PERIODS
        exo_arr = align_shocks(raw_shocks, source_shocks, shock_label, dates=dates,
                               reference=_declared_exogenous(source, endval))
        if source_shocks is not None:
            exo_arr = check_shock_columns(exo_arr, tuple(source_shocks), shock_label)
        if exo_arr.ndim == 0 or exo_arr.shape[0] == 0:
            raise ValueError(f"{shock_label} must have at least one row")
    eff_periods = _DEFAULT_PERIODS if given_periods is None else int(given_periods)
    if given_periods is None and exo_arr is not None:
        given_rows = int(exo_arr.shape[0])
        if (given_rows == _DEFAULT_PERIODS + 2 and not np.any(exo_arr[0]) and not np.any(exo_arr[-1])
                and not np.array_equal(exo_arr[:-2], exo_arr[1:-1])):
            warnings.warn(
                f"{shock_label} has {given_rows} rows and periods was not given: it is read as {given_rows} dates, "
                f"with row 0 for date 1. Pass periods={_DEFAULT_PERIODS} if the first and last rows are boundary rows.",
                UserWarning, stacklevel=2)
        if not surprise:
            if given_rows < _DEFAULT_PERIODS:
                raise ValueError(
                    f"{shock_label} length ({given_rows}) must be at least n_periods ({_DEFAULT_PERIODS}), the horizon "
                    f"used when periods is not given. Pass periods={given_rows} to impose the terminal boundary after date "
                    f"{given_rows}, or a longer path: a horizon that is too short changes the early dates too"
                    + ("" if source_shocks is None else ". A mapping {shock: path} is completed with zeros"))
            eff_periods = given_rows

    if eff_periods < 1:
        raise ValueError(f"n_periods must be at least 1, got {eff_periods}")
    if krylov_settings.get("time_block") is not None and krylov_settings["time_block"] > eff_periods:
        raise ValueError("time_block cannot exceed n_periods")
    if not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"solve_perfect_foresight: max_iter must be an integer >= 1, got {max_iter!r}")
    max_iter = int(max_iter)
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"solve_perfect_foresight: tol must be a finite positive number, got {tol!r}")
    dampening = float(dampening)
    if not np.isfinite(dampening) or not (0.0 < dampening <= 1.0):
        raise ValueError(f"solve_perfect_foresight: dampening must lie in (0, 1], got {dampening!r}")

    if method not in ("auto", "central", "complex", "analytic"):
        raise ValueError(
            f"solve_perfect_foresight: unknown method {method!r}; "
            "expected one of 'auto', 'central', 'complex', 'analytic'"
        )

    # 2. Resolve Model vs Equations
    model = None
    if equations_fn is not None:
        eq_fn = equations_fn
    elif hasattr(model_or_equations, "_dynare_equations") and model_or_equations._dynare_equations is not None:
        model = model_or_equations
    elif hasattr(model_or_equations, "compile_equations") and hasattr(model_or_equations, "variables"):
        model = model_or_equations
    elif callable(model_or_equations):
        eq_fn = model_or_equations
    else:
        raise ValueError("Must provide model or equations_fn to solve_perfect_foresight")

    if model is not None:
        if variable_names is None:
            from .model import _deterministic_levels, _deterministic_view

            view = _deterministic_view(model)
            if view is not None:
                solved_names = list(model.variables)

                def restate(values):
                    row = np.asarray(values, dtype=float)
                    if row.shape[-1] != len(solved_names):
                        return row
                    rows = [
                        [_deterministic_levels(dict(zip(solved_names, line)), view._dag)[v]
                         for v in view.variables]
                        for line in np.atleast_2d(row)
                    ]
                    return np.array(rows).reshape(row.shape[:-1] + (len(view.variables),))

                y_init, y_end, y_ss, initial_path = (
                    None if value is None else restate(value)
                    for value in (y_init, y_end, y_ss, initial_path)
                )
                model = view
        v_names_list = list(variable_names or model.variables)
        s_names_list = list(model.shocks)
        p_dict = getattr(model, "_params", None) or getattr(model, "parameter_values", {}) or {}
        p_vec = _Vec(list(p_dict.keys()), list(p_dict.values()), what="parameter")

        dyn_eqs = getattr(model, "_dynare_equations", None)
        if dyn_eqs is None and hasattr(model, "compile_equations"):
            dyn_eqs = model.compile_equations()

        ss_source = getattr(model, "steady_state", None)
        if ss_source is None:
            ss_source = getattr(model, "guess", None)
        ss_dict = ss_source.to_dict() if ss_source is not None and hasattr(ss_source, "to_dict") else dict(ss_source or {})
        base_ss = np.array([float(ss_dict.get(v, 0.0)) for v in v_names_list], dtype=float)

        # Handle histval override
        eff_histval = histval
        if eff_histval is None:
            eff_histval = getattr(model, "_histval", None)
            if eff_histval is None:
                eff_histval = getattr(model, "histval_values", None)
            if eff_histval is None:
                # The parsed builder exposes DAG declarations via this property.
                eff_histval = getattr(model, "histval", None)
        if y_init is None:
            y_init_arr = base_ss.copy()
            if eff_histval:
                for v, val in eff_histval.items():
                    if v in v_names_list:
                        y_init_arr[v_names_list.index(v)] = float(val)
        else:
            y_init_arr = align_vector(y_init, v_names_list, "y_init", model_auxiliaries(model))

        # Handle endval override / terminal steady state solve
        eff_endval = endval
        if eff_endval is None:
            eff_endval = getattr(model, "_endval", None)
            if eff_endval is None:
                eff_endval = getattr(model, "endval_values", None)
            if eff_endval is None:
                # parse_mod -> build_dynare retains declarations on the DAG;
                # LinearModel.endval exposes them without a copied _endval.
                eff_endval = getattr(model, "endval", None)
        if y_end is not None:
            y_ss_arr = align_vector(y_end, v_names_list, "y_end", model_auxiliaries(model))
        elif y_ss is not None:
            y_ss_arr = align_vector(y_ss, v_names_list, "y_ss", model_auxiliaries(model))
        elif eff_endval:
            terminal_guess = np.array([
                float(eff_endval.get(v, base_ss[i])) for i, v in enumerate(v_names_list)
            ], dtype=float)
            solve_terminal = not any(v in eff_endval for v in v_names_list)
            if endval is None:
                # A bare .mod endval is a boundary assignment, not a request
                # to silently replace that assignment by a static solution.
                dag = getattr(model, "_dag", model)
                solve_terminal = False
                after_endval = False
                for command in getattr(dag, "commands", ()):
                    name = command.get("command")
                    if name == "endval":
                        after_endval = True
                        solve_terminal = False
                    elif after_endval and name == "steady":
                        solve_terminal = True
                    elif after_endval and name in ("perfect_foresight_setup", "perfect_foresight_solver", "simul"):
                        solve_terminal |= bool(command.get("options", {}).get("endval_steady", False))
            if solve_terminal:
                y_ss_arr = find_steady_state(model, exo_values=eff_endval,
                                            guess=terminal_guess.tolist(), tol=tol)
            else:
                y_ss_arr = terminal_guess
        else:
            y_ss_arr = base_ss.copy()

        # Shocks
        exo_sim: np.ndarray
        if exo_arr is None:
            if eff_endval:
                end_exo = np.array([float(eff_endval.get(s, 0.0)) for s in s_names_list], dtype=float)
                exo_sim = np.tile(end_exo, (eff_periods, 1))
            else:
                exo_sim = np.zeros((eff_periods, len(s_names_list)), dtype=float)
                levels = {name: value for name, value in _declared_exogenous(model, None).items() if value != 0.0}
                if levels:
                    warnings.warn(
                        f"initval gives {levels} for exogenous variables, but no shocks were passed, so they are "
                        "zero at every date. Pass their paths in shocks.", UserWarning, stacklevel=2)
        else:
            exo_sim = exo_arr if surprise and given_periods is None else fit_shock_dates(
                exo_arr, eff_periods, shock_label)

        if dyn_eqs is None:
            raise ValueError("Model has no dynamic residual equations")
        evaluate_model = _steady_state_adapter(dyn_eqs)
        y_ss_arr = y_ss_arr.copy()
        ss_vec = _Vec(v_names_list, y_ss_arr, what="variable")

        def eq_wrapper(yp, yc, yl, eps):
            yp_v = _Vec(v_names_list, yp, what="variable")
            yc_v = _Vec(v_names_list, yc, what="variable")
            yl_v = _Vec(v_names_list, yl, what="variable")
            eps_v = _Vec(s_names_list, np.atleast_1d(eps), what="shock")
            return evaluate_model(yp_v, yc_v, yl_v, eps_v, p_vec, steady_state=ss_vec)

        eq_fn = eq_wrapper
        v_names = tuple(v_names_list)
    else:
        # Pure callable path
        y_init_arr = align_vector(y_init, variable_names, "y_init")
        y_end_target = y_end if y_end is not None else y_ss
        y_ss_arr = align_vector(y_end_target, variable_names, "y_end").copy()
        if exo_arr is None:
            exo_sim = np.zeros(eff_periods, dtype=float)
        else:
            exo_sim = exo_arr if surprise and given_periods is None else fit_shock_dates(
                exo_arr, eff_periods, shock_label)

        if variable_names is not None:
            v_names = tuple(str(v) for v in variable_names)
        else:
            v_names = tuple(f"y_{i}" for i in range(len(y_init_arr)))

        evaluate_callable = _steady_state_adapter(eq_fn)

        def eq_wrapper_callable(yp, yc, yl, eps):
            return evaluate_callable(yp, yc, yl, eps, steady_state=y_ss_arr)

        eq_fn = eq_wrapper_callable

    n_vars = len(y_init_arr)
    if len(y_ss_arr) != n_vars:
        raise ValueError(f"Dimension mismatch: len(y_ss)={len(y_ss_arr)} != len(y_init)={n_vars}")

    if surprise:
        return simulate_surprise_shocks(
            model_or_equations=model if model is not None else eq_fn,
            surprise_shocks=exo_sim,
            horizon=eff_periods,
            y_init=y_init_arr,
            y_ss=y_ss_arr,
            mcp=mcp,
            mcp_bounds=mcp_bounds,
            tol=tol,
            max_iter=max_iter,
            variable_names=v_names,
            linear_solver=linear_solver,
            krylov_options=krylov_options,
            method=method,
            dampening=dampening,
            jacobian_fn=jacobian_fn,
            mcp_equations=mcp_equations,
            terminal_policy=terminal_policy,
            terminal_jacobian=terminal_jacobian,
            check_terminal=check_terminal,
        )

    # Setup MCP constraints if mcp is True or mcp_bounds provided
    is_mcp = bool(mcp or mcp_bounds)
    mcp_specs: list[tuple[int, int, float, str, Any, Any, str]] = []
    unbounded: list[str] = []
    resolved_equations: dict[Any, tuple[int, float]] = {}
    if mcp_bounds:
        if mcp_equations is None or unpaired_mcp_bounds(mcp_bounds, mcp_equations):
            mcp_equations = resolve_mcp_equations(
                model, eq_fn, v_names, y_ss_arr, exo_sim[0], mcp_bounds,
                tagged=_mcp_tag_rows(model), stated=mcp_equations, start=y_init_arr)
        for k, (lb_val, ub_val) in mcp_bounds.items():
            v_idx = _variable_index(k, v_names)
            if lb_val is None and ub_val is None:
                unbounded.append(str(k))
                continue
            e_idx, s_sign = mcp_pair(mcp_equations[k], n_vars)
            if any(spec[1] == e_idx for spec in mcp_specs):
                raise ValueError("Each MCP condition must map to a distinct equation")
            if lb_val is not None and ub_val is not None:
                kind = "PINNED" if abs(lb_val - ub_val) < 1e-12 else "TWO_SIDED"
            else:
                kind = "LOWER" if ub_val is None else "UPPER"
            resolved_equations[k] = (e_idx, s_sign)
            mcp_specs.append((v_idx, e_idx, s_sign, kind, lb_val, ub_val, str(k)))

    if check_terminal and terminal_policy is None and np.isfinite(y_ss_arr).all():
        hint = ("After a permanent change, solve for the new steady state (model.steady(exo_values=...) or "
                "find_steady_state) and pass it as y_end; in a .mod file, put steady; after the endval block. ")
        if (model is not None and y_end is None and y_ss is None and not eff_endval
                and getattr(model, "steady_state", None) is None):
            hint = ("The model declares starting values but no steady state, so they were used as they stand; "
                    "pass y_init and y_end from model.steady(). ")
        warn_if_not_at_rest(eq_fn, y_ss_arr, exo_sim, v_names, mcp_specs=mcp_specs, hint=hint)

    if mcp_specs and initial_path is None and not np.array_equal(y_init_arr, y_ss_arr):
        # A straight line from a state on the bound keeps most dates near the
        # kink, where the first Newton direction is useless. Start from the
        # terminal value at every date and keep the line as the second choice.
        weights = np.arange(1, eff_periods + 1)[:, None] / (eff_periods + 1.0)
        starts = (np.tile(y_ss_arr, (eff_periods, 1)), (1.0 - weights) * y_init_arr + weights * y_ss_arr)
        kept: tuple[Any, list] | None = None
        error: Exception | None = None
        for start in starts:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    trial = solve_perfect_foresight(
                        model_or_equations, y_init=y_init_arr, y_end=y_ss_arr, shocks=exo_sim,
                        periods=eff_periods, tol=tol, max_iter=max_iter, dampening=dampening,
                        mcp=True, mcp_bounds=mcp_bounds, mcp_equations=mcp_equations,
                        variable_names=v_names, initial_path=start, method=method, verbose=verbose,
                        equations_fn=equations_fn, linear_solver=linear_solver, krylov_options=krylov_options,
                        jacobian_fn=jacobian_fn, terminal_policy=terminal_policy,
                        terminal_jacobian=terminal_jacobian, check_terminal=False)
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    # The Krylov engine raises RuntimeError without a last path.
                    error = error or exc
                    continue
            if kept is None or trial.converged or trial.residual_norm < kept[0].residual_norm:
                kept = (trial, list(caught))
            if trial.converged:
                break
        if kept is None:
            assert error is not None
            raise error
        for warning in kept[1]:
            warnings.warn(warning.message, warning.category, stacklevel=2)
        return kept[0]

    # Initial guess for Y (T x n_vars) via linear interpolation
    if initial_path is not None:
        Y = align_path(initial_path, v_names, "initial_path").copy()
        if Y.shape != (eff_periods, n_vars):
            raise ValueError(f"initial_path shape {Y.shape} does not match ({eff_periods}, {n_vars})")
    else:
        Y = np.zeros((eff_periods, n_vars), dtype=float)
        for t in range(eff_periods):
            w = (t + 1.0) / (eff_periods + 1.0)
            Y[t] = (1.0 - w) * y_init_arr + w * y_ss_arr

    if not np.isfinite(Y).all() or not np.isfinite(y_init_arr).all() or not np.isfinite(y_ss_arr).all():
        raise ValueError("initial path and boundary values must be finite")

    symbolic = getattr(jacobian_fn, "_symbolic_jacobian", None)
    if symbolic is None:
        symbolic = getattr(getattr(jacobian_fn, "__self__", None), "_symbolic_jacobian", None)
    analytic_blocks = jacobian_fn
    dag = getattr(model, "_dag", model)
    if analytic_blocks is None and method in ("auto", "analytic") and hasattr(dag, "equations"):
        if tuple(getattr(dag, "variables", ())) == v_names:
            from ._transition_derivatives import TrajectoryJacobian
            symbolic = TrajectoryJacobian(dag, dict(p_dict), y_ss_arr)
            analytic_blocks = symbolic.blocks
    if method == "analytic" and analytic_blocks is None:
        raise ValueError("method='analytic' requires a parsed model or jacobian_fn")

    def terminal_value(last):
        if terminal_policy is None:
            return y_ss_arr
        value = np.asarray(terminal_policy(np.asarray(last).copy())).ravel()
        if value.size != n_vars or not np.isfinite(value).all():
            raise ValueError("terminal_policy must return one finite value per variable")
        return value

    def terminal_derivative(last):
        if terminal_jacobian is not None:
            derivative = np.asarray(terminal_jacobian(np.asarray(last).copy()), dtype=float)
        else:
            derivative = np.empty((n_vars, n_vars))
            for j in range(n_vars):
                step = 1e-6 * max(1.0, abs(last[j]))
                plus, minus = last.copy(), last.copy()
                plus[j] += step
                minus[j] -= step
                derivative[:, j] = (terminal_value(plus) - terminal_value(minus)) / (2 * step)
        if derivative.shape != (n_vars, n_vars) or not np.isfinite(derivative).all():
            raise ValueError("terminal_jacobian must be a finite square variable matrix")
        return derivative

    # Auto-detect differentiation method
    step_fd = 1e-7
    use_complex = False
    if method == "complex":
        use_complex = True
    elif method == "auto" and analytic_blocks is None:
        try:
            pert = y_init_arr.astype(complex)
            pert[0] += 1j * 1e-20
            out = np.asarray(eq_fn(y_ss_arr.astype(complex), pert, y_init_arr.astype(complex), exo_sim[0]), dtype=complex)
            if not np.all(out.imag == 0) and not np.isnan(out.imag).any():
                use_complex = True
        except Exception:
            use_complex = False

    audit_context = {
        "mode": "perfect_foresight", "y_init": y_init_arr.copy(),
        "y_end": y_ss_arr.copy(), "exogenous_path": exo_sim.copy(),
        "variable_names": v_names, "equations": eq_fn,
        "terminal_policy": terminal_policy,
    }

    if linear_solver == "krylov":
        from .stacked_newton import StackedNewtonError, StackedProblem, solve_stacked_newton_krylov

        def analytic_jvp(yp, yc, yl, eps, vp, vc, vl):
            A, B, C = analytic_blocks(yp, yc, yl, eps)
            return A @ vp + B @ vc + C @ vl

        problem = StackedProblem(
            eq_fn, y_init_arr, y_ss_arr, exo_sim,
            variable_names=v_names,
            blocks_fn=(symbolic.steady_or_date_blocks if symbolic is not None else analytic_blocks),
            jvp_fn=(symbolic.jvp if symbolic is not None else analytic_jvp)
            if (analytic_blocks is not None and symbolic is None) else None,
            stacked_jvp_factory=(
                symbolic.make_stacked_jvp_factory(
                    y_init_arr, y_ss_arr, exo_sim,
                    terminal_policy=terminal_value if terminal_policy is not None else None,
                    terminal_derivative=terminal_derivative if terminal_policy is not None else None,
                )
                if symbolic is not None else None
            ),
            jvp_method="complex" if use_complex else "central",
            terminal_policy=terminal_value if terminal_policy is not None else None,
            terminal_jacobian=terminal_derivative if terminal_policy is not None else None,
            mcp_specs=mcp_specs if (is_mcp and mcp_specs) else None,
        )
        try:
            krylov_result = solve_stacked_newton_krylov(
                problem, Y0=Y, tol=tol, max_iter=max_iter, dampening=dampening,
                jacobian_scale=1.0 if (is_mcp or terminal_policy is not None) else None,
                **krylov_settings,
            )
        except StackedNewtonError as exc:
            if exc.result is None:
                raise
            krylov_result = exc.result
            warnings.warn(f"solve_perfect_foresight (krylov): {exc}", RuntimeWarning, stacklevel=2)
        diagnostics = dict(krylov_result.metadata)
        diagnostics.update(
            preconditioner=krylov_result.preconditioner,
            linear_history=krylov_result.linear_history,
            terminal_policy=terminal_policy is not None,
        )
        if symbolic is not None:
            diagnostics["jvp_method"] = "analytic"
            diagnostics["jvp_backend"] = "stacked_factory"
            diagnostics.update(
                derivative_value_evaluations=int(symbolic.value_evaluations),
                jvp_value_evaluations=int(symbolic.jvp_value_evaluations),
                preconditioner_value_evaluations=int(symbolic.preconditioner_value_evaluations),
                operator_builds=int(symbolic.operator_builds),
                operator_reuses=int(symbolic.operator_reuses),
                jvp_products=int(symbolic.jvp_products),
                dense_jvp_blocks=int(symbolic.dense_blocks_allocated),
                jvp_cache_bytes=int(symbolic.cache_bytes),
                stage_key=symbolic.stage_key,
            )
        Y = krylov_result.to_numpy().copy()
        converged = bool(krylov_result.converged)
        iterations = int(krylov_result.iterations)
        initial_res_norm = float(krylov_result.initial_residual_norm)
        R = problem.residual(Y)
        res_norm = float(krylov_result.residual_norm)
        solver_diagnostics = diagnostics
    else:
        def _eval_stacked(Y_curr: np.ndarray) -> np.ndarray:
            R = np.zeros(n_vars * eff_periods, dtype=float)
            for t in range(eff_periods):
                yl = y_init_arr if t == 0 else Y_curr[t - 1]
                yc = Y_curr[t]
                yp = terminal_value(yc) if t == eff_periods - 1 else Y_curr[t + 1]
                eps = exo_sim[t]
                f_val = np.asarray(eq_fn(yp, yc, yl, eps), dtype=float).ravel()
                if len(f_val) != n_vars:
                    raise ValueError(f"equations_fn returned {len(f_val)} equations at t={t+1}, expected {n_vars}")

                if is_mcp and mcp_specs:
                    f_mcp = f_val.copy()
                    for (v_idx, e_idx, s_sign, kind, lb_val, ub_val, _) in mcp_specs:
                        if kind == "PINNED":
                            f_mcp[e_idx] = yc[v_idx] - lb_val
                        elif kind == "LOWER":
                            a = yc[v_idx] - lb_val
                            b = s_sign * f_val[e_idx]
                            f_mcp[e_idx] = a + b - math.hypot(a, b)
                        elif kind == "UPPER":
                            a = ub_val - yc[v_idx]
                            b = -s_sign * f_val[e_idx]
                            f_mcp[e_idx] = a + b - math.hypot(a, b)
                        elif kind == "TWO_SIDED":
                            a_u = ub_val - yc[v_idx]
                            b_u = -s_sign * f_val[e_idx]
                            phi_u = a_u + b_u - math.hypot(a_u, b_u)
                            a_l = yc[v_idx] - lb_val
                            b_l = -phi_u
                            f_mcp[e_idx] = a_l + b_l - math.hypot(a_l, b_l)
                    R[t * n_vars : (t + 1) * n_vars] = f_mcp
                else:
                    R[t * n_vars : (t + 1) * n_vars] = f_val
            return R

        # Compile the stacked sparsity once. Analytic date blocks need storage only
        # for their DAG incidence; callbacks retain the historical dense blocks.
        dense_i, dense_j = np.indices((n_vars, n_vars))
        full_pattern = (dense_i.ravel(), dense_j.ravel())
        patterns = list(symbolic.pattern) if symbolic is not None else [full_pattern] * 3
        if mcp_specs or terminal_policy is not None:
            # Complementarity contributes a variable derivative on constrained rows;
            # a terminal policy can fill the whole final current block.
            patterns[1] = full_pattern
        row_parts, col_parts = [], []
        for t in range(eff_periods):
            for block, offset in ((1, 0), (0, 1), (2, -1)):
                if not 0 <= t + offset < eff_periods:
                    continue
                ii, jj = patterns[block]
                row_parts.append(t * n_vars + ii)
                col_parts.append((t + offset) * n_vars + jj)
        rows = np.concatenate(row_parts).astype(np.int32)
        cols = np.concatenate(col_parts).astype(np.int32)
        data = np.zeros(len(rows), dtype=float)

        R = _eval_stacked(Y)
        res_norm = float(np.max(np.abs(R)))
        initial_res_norm = res_norm

        converged = False
        iterations = 0
        res_ok = False
        step_ok = False
        step_norm = float("inf")
        jac_scale = 1.0
        stalled = False
        damping = float(dampening)

        for it in range(max_iter):
            iterations = it + 1

            # Populate Jacobian entries
            data_idx = 0
            for t in range(eff_periods):
                y_l = y_init_arr if t == 0 else Y[t - 1]
                y_c = Y[t]
                y_p = terminal_value(y_c) if t == eff_periods - 1 else Y[t + 1]
                eps = exo_sim[t]

                if symbolic is not None and not mcp_specs and terminal_policy is None:
                    vals_a, vals_b, vals_c = symbolic.values_triplet(y_p, y_c, y_l, eps, role="direct")
                    if not (np.isfinite(vals_a).all() and np.isfinite(vals_b).all() and np.isfinite(vals_c).all()):
                        raise ValueError("jacobian_fn must return three finite square variable matrices")
                    vals_triplet = (vals_a, vals_b, vals_c)
                    for block, offset in ((1, 0), (0, 1), (2, -1)):
                        if not 0 <= t + offset < eff_periods:
                            continue
                        v_block = vals_triplet[block]
                        count = len(v_block)
                        data[data_idx:data_idx + count] = v_block
                        data_idx += count
                    continue

                if analytic_blocks is not None:
                    A_t, B_t, C_t = (np.asarray(block, dtype=float).copy()
                                       for block in analytic_blocks(y_p, y_c, y_l, eps))
                    if any(block.shape != (n_vars, n_vars) or not np.isfinite(block).all()
                           for block in (A_t, B_t, C_t)):
                        raise ValueError("jacobian_fn must return three finite square variable matrices")
                else:
                    # B_t: w.r.t y_curr
                    B_t = np.zeros((n_vars, n_vars), dtype=float)
                    for j in range(n_vars):
                        if use_complex:
                            pert = y_c.astype(complex)
                            pert[j] += 1j * 1e-20
                            df = np.asarray(eq_fn(y_p.astype(complex), pert, y_l.astype(complex), eps), dtype=complex).imag / 1e-20
                        else:
                            h = step_fd * max(1.0, abs(y_c[j]))
                            yp_c = y_c.copy(); yp_c[j] += h
                            ym_c = y_c.copy(); ym_c[j] -= h
                            fp = np.asarray(eq_fn(y_p, yp_c, y_l, eps), dtype=float).ravel()
                            fm = np.asarray(eq_fn(y_p, ym_c, y_l, eps), dtype=float).ravel()
                            df = (fp - fm) / (2.0 * h)
                        B_t[:, j] = df

                    # A_t: w.r.t y_plus
                    A_t = np.zeros((n_vars, n_vars), dtype=float)
                    if t < eff_periods - 1 or terminal_policy is not None:
                        for j in range(n_vars):
                            if use_complex:
                                pert = y_p.astype(complex)
                                pert[j] += 1j * 1e-20
                                df = np.asarray(eq_fn(pert, y_c.astype(complex), y_l.astype(complex), eps), dtype=complex).imag / 1e-20
                            else:
                                h = step_fd * max(1.0, abs(y_p[j]))
                                yp_p = y_p.copy(); yp_p[j] += h
                                ym_p = y_p.copy(); ym_p[j] -= h
                                fp = np.asarray(eq_fn(yp_p, y_c, y_l, eps), dtype=float).ravel()
                                fm = np.asarray(eq_fn(ym_p, y_c, y_l, eps), dtype=float).ravel()
                                df = (fp - fm) / (2.0 * h)
                            A_t[:, j] = df

                    # C_t: w.r.t y_lag
                    C_t = np.zeros((n_vars, n_vars), dtype=float)
                    if t > 0:
                        for j in range(n_vars):
                            if use_complex:
                                pert = y_l.astype(complex)
                                pert[j] += 1j * 1e-20
                                df = np.asarray(eq_fn(y_p.astype(complex), y_c.astype(complex), pert, eps), dtype=complex).imag / 1e-20
                            else:
                                h = step_fd * max(1.0, abs(y_l[j]))
                                yp_l = y_l.copy(); yp_l[j] += h
                                ym_l = y_l.copy(); ym_l[j] -= h
                                fp = np.asarray(eq_fn(y_p, y_c, yp_l, eps), dtype=float).ravel()
                                fm = np.asarray(eq_fn(y_p, y_c, ym_l, eps), dtype=float).ravel()
                                df = (fp - fm) / (2.0 * h)
                            C_t[:, j] = df


                if t == eff_periods - 1 and terminal_policy is not None:
                    B_t += A_t @ terminal_derivative(y_c)

                # Apply MCP chain rule updates to constrained rows
                if is_mcp and mcp_specs:
                    f_val = np.asarray(eq_fn(y_p, y_c, y_l, eps), dtype=float).ravel()
                    for (v_idx, e_idx, s_sign, kind, lb_val, ub_val, _) in mcp_specs:
                        if kind == "PINNED":
                            B_t[e_idx, :] = 0.0
                            B_t[e_idx, v_idx] = 1.0
                            if t < eff_periods - 1:
                                A_t[e_idx, :] = 0.0
                            if t > 0:
                                C_t[e_idx, :] = 0.0
                        elif kind == "LOWER":
                            a = y_c[v_idx] - lb_val
                            b = s_sign * f_val[e_idx]
                            hyp = math.hypot(a, b)
                            da = 1.0 - a / hyp if hyp >= 1e-15 else 1.0 - 1.0 / math.sqrt(2.0)
                            db = 1.0 - b / hyp if hyp >= 1e-15 else 1.0 - 1.0 / math.sqrt(2.0)
                            B_t[e_idx, :] = db * s_sign * B_t[e_idx, :]
                            B_t[e_idx, v_idx] += da
                            if t < eff_periods - 1:
                                A_t[e_idx, :] = db * s_sign * A_t[e_idx, :]
                            if t > 0:
                                C_t[e_idx, :] = db * s_sign * C_t[e_idx, :]
                        elif kind == "UPPER":
                            a = ub_val - y_c[v_idx]
                            b = -s_sign * f_val[e_idx]
                            hyp = math.hypot(a, b)
                            da = 1.0 - a / hyp if hyp >= 1e-15 else 1.0 - 1.0 / math.sqrt(2.0)
                            db = 1.0 - b / hyp if hyp >= 1e-15 else 1.0 - 1.0 / math.sqrt(2.0)
                            B_t[e_idx, :] = -db * s_sign * B_t[e_idx, :]
                            B_t[e_idx, v_idx] -= da
                            if t < eff_periods - 1:
                                A_t[e_idx, :] = -db * s_sign * A_t[e_idx, :]
                            if t > 0:
                                C_t[e_idx, :] = -db * s_sign * C_t[e_idx, :]
                        elif kind == "TWO_SIDED":
                            a_u = ub_val - y_c[v_idx]
                            b_u = -s_sign * f_val[e_idx]
                            hyp_u = math.hypot(a_u, b_u)
                            dau = 1.0 - a_u / hyp_u if hyp_u >= 1e-15 else 1.0 - 1.0 / math.sqrt(2.0)
                            dbu = 1.0 - b_u / hyp_u if hyp_u >= 1e-15 else 1.0 - 1.0 / math.sqrt(2.0)
                            phi_u = a_u + b_u - hyp_u
                            a_l = y_c[v_idx] - lb_val
                            b_l = -phi_u
                            hyp_l = math.hypot(a_l, b_l)
                            dal = 1.0 - a_l / hyp_l if hyp_l >= 1e-15 else 1.0 - 1.0 / math.sqrt(2.0)
                            dbl = 1.0 - b_l / hyp_l if hyp_l >= 1e-15 else 1.0 - 1.0 / math.sqrt(2.0)
                            c_f = dbl * dbu * s_sign
                            c_v = dal + dbl * dau
                            B_t[e_idx, :] = c_f * B_t[e_idx, :]
                            B_t[e_idx, v_idx] += c_v
                            if t < eff_periods - 1:
                                A_t[e_idx, :] = c_f * A_t[e_idx, :]
                            if t > 0:
                                C_t[e_idx, :] = c_f * C_t[e_idx, :]

                blocks = (A_t, B_t, C_t)
                for block, offset in ((1, 0), (0, 1), (2, -1)):
                    if not 0 <= t + offset < eff_periods:
                        continue
                    ii, jj = patterns[block]
                    count = len(ii)
                    data[data_idx:data_idx + count] = blocks[block][ii, jj]
                    data_idx += count

            J = sp.csc_matrix((data, (rows, cols)), shape=(n_vars * eff_periods, n_vars * eff_periods))
            jac_scale = max(1.0, float(np.max(np.abs(data), initial=0.0)))

            try:
                dY_flat = spla.spsolve(J, -R)
            except Exception as exc:
                warnings.warn(f"Singular Jacobian encountered at iteration {it+1}: {exc}")
                break

            dY = dY_flat.reshape(eff_periods, n_vars)

            y_scale = max(1.0, float(np.max(np.abs(Y))))
            step_norm = float(np.max(np.abs(dY))) if np.all(np.isfinite(dY)) else float("inf")
            res_ok = res_norm < tol * jac_scale
            step_ok = step_norm <= _STEP_TOL * y_scale
            if res_ok and step_ok:
                converged = True
                break

            # Armijo line search on merit function Psi = 0.5 * ||R||_2^2
            psi_curr = 0.5 * float(np.sum(R**2))
            step_scale = damping
            accepted = False
            saw_finite_trial = False

            for halving in range(15):
                Y_trial = Y + step_scale * dY
                try:
                    R_trial = _eval_stacked(Y_trial)
                    trial_res_norm = float(np.max(np.abs(R_trial)))
                    trial_psi = 0.5 * float(np.sum(R_trial**2))
                    if np.isfinite(trial_res_norm) and trial_res_norm < 1e12:
                        saw_finite_trial = True
                        # Check both merit decrease and infinity-norm decrease
                        if (trial_psi <= (1.0 - 2.0 * _ARMIJO_C * step_scale) * psi_curr) or (
                            trial_res_norm <= (1.0 - _ARMIJO_C * step_scale) * res_norm
                        ):
                            Y = Y_trial
                            R = R_trial
                            res_norm = trial_res_norm
                            accepted = True
                            # The factor limits the first steps only: once a step
                            # is accepted without backtracking it relaxes to one.
                            if halving == 0:
                                damping = min(1.0, 2.0 * damping)
                            break
                except Exception:
                    pass
                step_scale *= 0.5

            if not accepted:
                if saw_finite_trial:
                    stalled = True
                    warnings.warn(
                        f"solve_perfect_foresight: the Newton line search found no step that "
                        f"reduces the residual at iteration {it+1}; stalled at {res_norm:.4e}.",
                        stacklevel=2,
                    )
                    break
                warnings.warn(f"Newton-Raphson line search failed at iteration {it+1}")
                break

            step_norm = float(np.max(np.abs(step_scale * dY)))
            if verbose:
                print(f"Iter {iterations}: max residual = {res_norm:.4e}, step = {step_norm:.4e}")

        if not converged and not stalled:
            if res_ok and step_norm <= _STEP_TOL * y_scale:
                converged = True
            elif res_norm < tol:
                converged = True
            else:
                warnings.warn(
                    f"solve_perfect_foresight did not converge in {max_iter} iterations "
                    f"(residual norm {res_norm:.4e}, step norm {step_norm:.4e})"
                )

        direct_diagnostics: dict[str, Any] = {
            "derivatives": "analytic" if analytic_blocks is not None else ("complex" if use_complex else "central"),
            "jacobian_nnz": int(len(data)),
            "terminal_policy": terminal_policy is not None,
        }
        if symbolic is not None:
            direct_diagnostics.update(
                derivative_value_evaluations=int(symbolic.value_evaluations),
                direct_value_evaluations=int(symbolic.direct_value_evaluations),
                dense_jvp_blocks=int(symbolic.dense_blocks_allocated),
                stage_key=symbolic.stage_key,
            )
        solver_diagnostics = direct_diagnostics

    if resolved_equations:
        solver_diagnostics = dict(solver_diagnostics, mcp_equations=dict(resolved_equations))

    # Clean up machine-precision numerical noise on active bounds for MCP
    binding_dict: dict[str, list[int]] = {name: [] for name in unbounded}
    comp_residual = 0.0
    mcp_feasibility = 0.0
    snap_tol = max(tol, 1e-6)
    if is_mcp and mcp_specs:
        for (v_idx, e_idx, s_sign, kind, lb_val, ub_val, k_name) in mcp_specs:
            bound_periods = []
            for t in range(eff_periods):
                val = float(Y[t, v_idx])
                if kind == "PINNED":
                    assert lb_val is not None
                    mcp_feasibility = max(mcp_feasibility, abs(val - lb_val))
                    if converged and abs(val - lb_val) <= snap_tol:
                        Y[t, v_idx] = lb_val
                    bound_periods.append(t + 1)
                elif kind == "LOWER":
                    assert lb_val is not None
                    mcp_feasibility = max(mcp_feasibility, max(0.0, lb_val - val))
                    if val <= lb_val + 1e-6:
                        bound_periods.append(t + 1)
                    if converged and lb_val - snap_tol <= val < lb_val:
                        Y[t, v_idx] = lb_val
                elif kind == "UPPER":
                    assert ub_val is not None
                    mcp_feasibility = max(mcp_feasibility, max(0.0, val - ub_val))
                    if val >= ub_val - 1e-6:
                        bound_periods.append(t + 1)
                    if converged and ub_val < val <= ub_val + snap_tol:
                        Y[t, v_idx] = ub_val
                elif kind == "TWO_SIDED":
                    assert lb_val is not None and ub_val is not None
                    mcp_feasibility = max(mcp_feasibility, max(0.0, lb_val - val, val - ub_val))
                    if val <= lb_val + 1e-6 or val >= ub_val - 1e-6:
                        bound_periods.append(t + 1)
                    if converged and lb_val - snap_tol <= val < lb_val:
                        Y[t, v_idx] = lb_val
                    elif converged and ub_val < val <= ub_val + snap_tol:
                        Y[t, v_idx] = ub_val

            binding_dict[k_name] = bound_periods
            # Complementarity violation and dual sign feasibility
            for t in range(eff_periods):
                yl = y_init_arr if t == 0 else Y[t - 1]
                yc = Y[t]
                yp = terminal_value(yc) if t == eff_periods - 1 else Y[t + 1]
                eps = exo_sim[t]
                f_v = np.asarray(eq_fn(yp, yc, yl, eps), dtype=float).ravel()
                if kind == "LOWER":
                    assert lb_val is not None
                    mcp_feasibility = max(mcp_feasibility, max(0.0, -s_sign * f_v[e_idx]))
                    comp_residual = max(comp_residual, abs((yc[v_idx] - lb_val) * f_v[e_idx]))
                elif kind == "UPPER":
                    assert ub_val is not None
                    mcp_feasibility = max(mcp_feasibility, max(0.0, s_sign * f_v[e_idx]))
                    comp_residual = max(comp_residual, abs((ub_val - yc[v_idx]) * f_v[e_idx]))
                elif kind == "TWO_SIDED":
                    assert lb_val is not None and ub_val is not None
                    slack = min(abs(yc[v_idx] - lb_val), abs(ub_val - yc[v_idx]))
                    comp_residual = max(comp_residual, slack * abs(f_v[e_idx]))
                    if yc[v_idx] <= lb_val + 1e-6:
                        mcp_feasibility = max(mcp_feasibility, max(0.0, -s_sign * f_v[e_idx]))
                    elif yc[v_idx] >= ub_val - 1e-6:
                        mcp_feasibility = max(mcp_feasibility, max(0.0, s_sign * f_v[e_idx]))
                elif kind == "PINNED":
                    assert lb_val is not None
                    comp_residual = max(comp_residual, abs(yc[v_idx] - lb_val))

    term_err = float(np.max(np.abs(Y[-1] - y_ss_arr)))
    if terminal_policy is not None:
        audit_context["terminal_policy_input"] = Y[-1].copy()
        audit_context["terminal_policy_output"] = terminal_value(Y[-1]).copy()
    path_df = pd.DataFrame(
        Y,
        index=pd.RangeIndex(1, eff_periods + 1, name="t"),
        columns=list(v_names),
    )

    residuals_out = R.reshape(eff_periods, n_vars)

    if is_mcp:
        return MCPResult(
            path=path_df,
            converged=converged,
            iterations=iterations,
            residuals=residuals_out,
            binding_periods=binding_dict,
            residual_norm=res_norm,
            terminal_error=term_err,
            complementarity_residual=comp_residual,
            variable_names=v_names,
            initial_residual_norm=initial_res_norm,
            physical_mcp_feasibility=mcp_feasibility,
            physical_complementarity_residual=comp_residual,
            physical_residual_norm=res_norm,
            linear_solver=linear_solver,
            solver_diagnostics=solver_diagnostics,
            _audit_context=audit_context,
        )

    return PerfectForesightResult(
        path=path_df,
        converged=converged,
        iterations=iterations,
        residual_norm=res_norm,
        terminal_error=term_err,
        variable_names=v_names,
        initial_residual_norm=initial_res_norm,
        linear_solver=linear_solver,
        solver_diagnostics=solver_diagnostics,
        _audit_context=audit_context,
    )


__all__ = [
    "PerfectForesightResult",
    "MCPResult",
    "find_steady_state",
    "simulate_surprise_shocks",
    "solve_perfect_foresight",
]
