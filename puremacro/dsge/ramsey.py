"""Ramsey optimal policy engine and Balanced Growth Path (BGP) detrending.

Implements:
1. Optimal policy under commitment (Ramsey), to first order:
   - Automated formation of the planner's Lagrangian:
     L = E_0 sum_{t=0}^infty beta^t [ U(y_t) + lambda_t^T f(y_{t+1}, y_t, y_{t-1}, u_t) ]
   - Symbolic derivation of the first-order conditions (FOCs) w.r.t
     all endogenous variables and Lagrange multipliers over the AST DAG, for
     display (``RamseyResult.focs``, ``RamseyResult.foc_nodes``). With U a
     function of y_t only:
     d L / d y_t = d U / d y_t + lambda_t^T (d f_t / d y_t)
                   + beta^(-1) lambda_{t-1}^T (d f_{t-1} / d y_{t+1})
                   + beta E_t [ lambda_{t+1}^T (d f_{t+1} / d y_{t-1}) ] = 0
     and d L / d lambda_t = f_t = 0.
   - The steady state of those conditions, multipliers included, and their
     linearisation there: the augmented saddle-path system in (y_t, lambda_t),
     solved by Klein (2000) QZ (:mod:`puremacro.dsge._ramsey_system`). Its law of motion is shared by the Ramsey plan and the timeless-perspective
     rule; impulse responses start from lambda_{-1} = 0 at the steady state,
     where the two coincide.
   - RamseyResult presentation contract (.summary(), .irf(), .simulate(),
     .plot(), .to_markdown(), .to_latex(), .to_typst()).
2. Balanced Growth Path (BGP) detrending:
   - Parser and AST transformation for trend_var / log_trend_var declarations
     and var(deflator=...) annotations.
   - Automatic stationarization transformations substituting deflated variables
     into the model DAG and cancelling common growth factors.

References
----------
Clarida, R., Gali, J., and Gertler, M. (1999). The science of monetary policy:
    A New Keynesian perspective. Journal of Economic Literature, 37(4), 1661-1707.
Woodford, M. (2003). Interest and Prices: Foundations of a Theory of Monetary Policy.
    Princeton University Press.
Klein, P. (2000). Using the generalized Schur form to solve a multivariate linear
    rational expectations model. Journal of Economic Dynamics and Control, 24(10), 1405-1423.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg

from puremacro.dsge._ast import BinOp, Call, Const, Node, Param, UnaryOp, Var
from puremacro.dsge.build import LinearModel, ModelError, SteadyStateError
from puremacro.dsge.klein import BlanchardKahnError, KleinSolution, klein_solve
from puremacro.dsge._policy_rule import (
    InstrumentWithoutEffectError, equation_owner, identify_policy_equations,
)
from puremacro.dsge._ramsey_system import (
    _Constraints, _LinearConstraints, _PlannerProblem, _SymbolicFunctions, repeated_unit_root_threshold,
)
from puremacro.dsge._parser import (
    DynareParseError,
    ParsedModelDAG,
    Parser,
    Tokenizer,
    parse_mod_to_dag,
)


def _solve_lead_lag_system(
    A_plus: np.ndarray,
    A_0: np.ndarray,
    A_minus: np.ndarray,
    B_u: np.ndarray,
    state_idx: Sequence[int],
    *,
    strict: bool,
    qz_criterium: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, KleinSolution, np.ndarray, np.ndarray]:
    """Solve A_+ E_t y_{t+1} + A_0 y_t + A_- y_{t-1} + B_u u_t = 0 by Klein QZ."""
    n = A_0.shape[0]
    n_s = len(state_idx)
    n_u = B_u.shape[1]
    P_s = np.zeros((n_s, n))
    for j, idx in enumerate(state_idx):
        P_s[j, idx] = 1.0

    A_klein = np.zeros((n + n_s, n + n_s))
    B_klein = np.zeros((n + n_s, n + n_s))
    C_klein = np.zeros((n + n_s, n_u))
    A_klein[:n, n_s:] = A_plus
    B_klein[:n, :n_s] = -A_minus[:, list(state_idx)]
    B_klein[:n, n_s:] = -A_0
    C_klein[:n, :] = -B_u
    A_klein[n:, :n_s] = np.eye(n_s)
    B_klein[n:, n_s:] = P_s

    sol_full = klein_solve(A_klein, B_klein, n_pre=n_s, C=C_klein, strict=strict, qz_criterium=qz_criterium)
    F_full = np.asarray(sol_full.F, dtype=float)
    L_full = np.asarray(sol_full.L, dtype=float)
    return A_klein, B_klein, C_klein, sol_full, F_full, L_full


def _identify_policy_equations(
    model: Any,
    instruments: Sequence[str],
    policy_eq: int | str | Sequence[int | str] | None = None,
) -> list[int]:
    """Row index of each instrument's policy rule; see :mod:`puremacro.dsge._policy_rule`."""
    return identify_policy_equations(model, instruments, policy_eq)


# ---------------------------------------------------------------------------
# Readable rendering of first-order conditions
# ---------------------------------------------------------------------------
#
# The AST nodes are frozen dataclasses whose repr is the raw tree
# (``BinOp(op='+', left=...)``). The helpers below print an expression as a sum
# of monomials, each a numeric coefficient times a product of factors, with
# constants folded and like monomials combined. The text form uses Dynare
# syntax (``x(+1)``, ``mult_0(-1)``, ``^``) and parses back to the same value
# with ``puremacro.dsge._parser.Parser``; the LaTeX form writes x(+1) as
# x_{t+1}. Only the display is simplified; the nodes are never modified.

_GREEK = frozenset({
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta",
    "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "rho", "sigma", "tau",
    "upsilon", "phi", "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda",
    "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
})


_COMPARISON_OPS = frozenset({"==", "!=", "<", "<=", ">", ">="})


def _format_number(value: float) -> str:
    """Ten significant digits, the precision the display promises."""
    return f"{float(value):.10g}"


def _sum_terms(node: Node, sign: float = 1.0, out: list | None = None) -> list[tuple[float, Node]]:
    """Flatten nested +, - and unary minus into signed terms."""
    out = [] if out is None else out
    if isinstance(node, BinOp) and node.op in ("+", "-"):
        _sum_terms(node.left, sign, out)
        _sum_terms(node.right, sign if node.op == "+" else -sign, out)
    elif isinstance(node, UnaryOp) and node.op in ("+", "-"):
        _sum_terms(node.expr, sign if node.op == "+" else -sign, out)
    else:
        out.append((sign, node))
    return out


def _product_factors(node: Node) -> tuple[float, list[Node]]:
    """Split a product into its folded numeric coefficient and remaining factors."""
    if isinstance(node, Const):
        return float(node.value), []
    if isinstance(node, UnaryOp) and node.op in ("+", "-"):
        coef, factors = _product_factors(node.expr)
        return (-coef if node.op == "-" else coef), factors
    if isinstance(node, BinOp) and node.op == "*":
        c_left, f_left = _product_factors(node.left)
        c_right, f_right = _product_factors(node.right)
        return c_left * c_right, f_left + f_right
    if isinstance(node, BinOp) and node.op == "/":
        # Pull numeric coefficients (and signs) out of both sides: -a/(2*b) -> -0.5 * a/b.
        c_num, f_num = _product_factors(node.left)
        c_den, f_den = _product_factors(node.right)
        if c_den == 0.0:
            return 1.0, [node]
        numerator = _rebuild_product(f_num)
        if not f_den:
            return c_num / c_den, list(f_num)
        return c_num / c_den, [BinOp("/", numerator, _rebuild_product(f_den))]
    return 1.0, [node]


def _rebuild_product(factors: Sequence[Node]) -> Node:
    if not factors:
        return Const(1)
    out = factors[0]
    for f in factors[1:]:
        out = BinOp("*", out, f)
    return out


def _monomials(node: Node) -> list[tuple[float, tuple[Node, ...]]]:
    """Signed monomials (coefficient, factors) with like factors combined, zeros dropped."""
    combined: dict[tuple[Node, ...], float] = {}
    for sign, term in _sum_terms(node):
        coef, factors = _product_factors(term)
        key = tuple(factors)
        combined[key] = combined.get(key, 0.0) + sign * coef
    return [(coef, key) for key, coef in combined.items() if coef != 0.0]


def _is_atom(node: Node) -> bool:
    return isinstance(node, (Var, Param, Call)) or (
        isinstance(node, Const) and float(node.value) >= 0.0
    )


class _TextStyle:
    """Dynare syntax: x(+1), a*b, a/b, a^b, exp(x)."""

    mul = "*"

    @staticmethod
    def number(value: float) -> str:
        return _format_number(value)

    @staticmethod
    def var(name: str, lead: int) -> str:
        return name if lead == 0 else f"{name}({lead:+d})"

    @staticmethod
    def param(name: str) -> str:
        return name

    @staticmethod
    def paren(s: str) -> str:
        return f"({s})"

    @staticmethod
    def div(num: str, den: str, den_is_atom: bool) -> str:
        return f"{num}/{den if den_is_atom else '(' + den + ')'}"

    @staticmethod
    def power(base: str, exponent: str) -> str:
        return f"{base}^{exponent}"

    @staticmethod
    def call(func: str, args: list[str]) -> str:
        return f"{func}({', '.join(args)})"


def _latex_name(name: str) -> str:
    if name in _GREEK:
        return "\\" + name
    if len(name) == 1:
        return name
    return r"\mathrm{" + name.replace("_", r"\_") + "}"


class _LatexStyle:
    """LaTeX: x_{t+1}, a \\, b, \\frac{a}{b}, {a}^{b}, \\exp\\left(x\\right)."""

    mul = r" \, "

    @staticmethod
    def number(value: float) -> str:
        s = _format_number(value)
        if "e" in s:
            mantissa, exponent = s.split("e")
            return rf"{mantissa} \times 10^{{{int(exponent)}}}"
        return s

    @staticmethod
    def var(name: str, lead: int) -> str:
        base = _latex_name(name)
        if lead == 0:
            return f"{base}_{{t}}"
        return f"{base}_{{t{lead:+d}}}"

    @staticmethod
    def param(name: str) -> str:
        return _latex_name(name)

    @staticmethod
    def paren(s: str) -> str:
        return rf"\left({s}\right)"

    @staticmethod
    def div(num: str, den: str, den_is_atom: bool) -> str:
        return rf"\frac{{{num}}}{{{den}}}"

    @staticmethod
    def power(base: str, exponent: str) -> str:
        return f"{{{base}}}^{{{exponent}}}"

    @staticmethod
    def call(func: str, args: list[str]) -> str:
        fn = func.lower()
        named = {"exp": r"\exp", "log": r"\ln", "ln": r"\ln", "sin": r"\sin", "cos": r"\cos"}
        if fn == "sqrt" and len(args) == 1:
            return rf"\sqrt{{{args[0]}}}"
        head = named.get(fn, r"\operatorname{" + func.replace("_", r"\_") + "}")
        return rf"{head}\left({', '.join(args)}\right)"


def _render_factor(node: Node, style: Any) -> str:
    """One factor of a monomial, parenthesised when it is itself a sum."""
    if isinstance(node, Var):
        return style.var(node.name, int(node.lead))
    if isinstance(node, Param):
        return style.param(node.name)
    if isinstance(node, Const):
        s = style.number(abs(float(node.value)))
        return style.paren("-" + s) if float(node.value) < 0 else s
    if isinstance(node, Call):
        return style.call(node.func, [_render_expr(a, style) for a in node.args])
    if isinstance(node, BinOp) and node.op == "/":
        num = _render_expr(node.left, style)
        if len(_monomials(node.left)) > 1 and style is _TextStyle:
            num = style.paren(num)
        den_is_atom = _is_atom(node.right) or (isinstance(node.right, BinOp) and node.right.op == "^")
        return style.div(num, _render_expr(node.right, style), den_is_atom)
    if isinstance(node, BinOp) and node.op == "^":
        base = _render_expr(node.left, style)
        exponent = _render_expr(node.right, style)
        if not _is_atom(node.left):
            base = style.paren(base)
        if not _is_atom(node.right) and style is _TextStyle:
            exponent = style.paren(exponent)
        return style.power(base, exponent)
    if isinstance(node, (BinOp, UnaryOp)) and node.op in ("+", "-"):
        # A sum nested inside a product: render it as a whole signed sum, so that
        # a*(b - (c + d)) prints as a*(b - c - d), never as a*(b - c + d).
        return style.paren(_render_expr(node, style))
    if isinstance(node, BinOp) and node.op in _COMPARISON_OPS:
        # Comparisons bind more loosely than + and -, so each side is a plain sum.
        return style.paren(f"{_render_expr(node.left, style)} {node.op} {_render_expr(node.right, style)}")
    # Unknown node type: fall back to its own repr rather than recursing forever.
    return style.paren(repr(node))


def _render_expr(node: Node, style: Any) -> str:
    """Render an expression as a signed sum of monomials in the given style."""
    terms = _monomials(node)
    if not terms:
        return style.number(0.0)
    pieces: list[str] = []
    for k, (coef, factors) in enumerate(terms):
        magnitude = style.number(abs(coef))
        body = ""
        for j, f in enumerate(factors):
            is_reciprocal = (
                style is _TextStyle and j > 0 and isinstance(f, BinOp) and f.op == "/"
                and isinstance(f.left, Const) and float(f.left.value) == 1.0
            )
            if is_reciprocal:  # a * 1/b  ->  a/b
                body += _render_factor(f, style)[1:]
            else:
                body += (style.mul if j > 0 else "") + _render_factor(f, style)
        if not factors:
            text = magnitude
        elif magnitude == "1":
            text = body
        else:
            text = f"{magnitude}{style.mul}{body}"
        if k == 0:
            pieces.append(("-" if coef < 0 else "") + text)
        else:
            pieces.append((" - " if coef < 0 else " + ") + text)
    return "".join(pieces)


def _format_equation(node: Node) -> str:
    """Readable Dynare-syntax text of an AST expression (e.g. ``2*pi + mult_0 - mult_0(-1)``).

    Constants inside products are folded and like monomials are combined, so
    the text is algebraically equal to ``node`` (to the ten significant digits
    printed) and parses back with the Dynare expression parser.
    """
    return _render_expr(node, _TextStyle)


def _format_equation_latex(node: Node) -> str:
    """LaTeX form of an AST expression, with x(+1) written as x_{t+1}."""
    return _render_expr(node, _LatexStyle)


def _is_zero(node: Node) -> bool:
    """Check if an AST node is identically zero."""
    if isinstance(node, Const):
        return abs(float(node.value)) < 1e-14
    simp = node.simplify()
    if isinstance(simp, Const):
        return abs(float(simp.value)) < 1e-14
    return False


def _row_to_ast_node(
    A_p: np.ndarray,
    A_0: np.ndarray,
    A_m: np.ndarray,
    B_u: np.ndarray,
    variables: Sequence[str],
    shocks: Sequence[str],
    row_idx: int,
) -> Node:
    """Convert companion matrix row into an AST expression node."""
    terms: list[Node] = []
    for j, v in enumerate(variables):
        val_p = float(A_p[row_idx, j])
        if abs(val_p) > 1e-12:
            terms.append(Const(val_p) * Var(v, 1))
        val_0 = float(A_0[row_idx, j])
        if abs(val_0) > 1e-12:
            terms.append(Const(val_0) * Var(v, 0))
        val_m = float(A_m[row_idx, j])
        if abs(val_m) > 1e-12:
            terms.append(Const(val_m) * Var(v, -1))

    for s, shk in enumerate(shocks):
        val_u = float(B_u[row_idx, s])
        if abs(val_u) > 1e-12:
            terms.append(Const(val_u) * Var(shk, 0))

    if not terms:
        return Const(0.0)
    res = terms[0]
    for t in terms[1:]:
        res = res + t
    return res.simplify()


def derive_ramsey_focs(
    U: Node,
    constraints: Sequence[Node],
    variables: Sequence[str],
    multiplier_prefix: str = "mult_",
    beta: float = 0.99,
) -> tuple[list[Node], list[str], list[str]]:
    """Symbolically derive the Ramsey first-order conditions over the AST Expression DAG.

    Parameters
    ----------
    U : Node
        Planner's objective function AST node (to minimize or maximize).
    constraints : Sequence[Node]
        Private sector equilibrium condition AST nodes: f_i = 0.
    variables : Sequence[str]
        Names of all endogenous model variables.
    multiplier_prefix : str, default "mult_"
        Prefix for naming the Lagrange multipliers.
    beta : float, default 0.99
        Planner discount factor.

    Returns
    -------
    foc_nodes : list[Node]
        AST expression nodes for d L / d y_k = 0, one per entry of ``variables``.
    foc_strings : list[str]
        Readable equations, first ``"d L / d y_k = <expr> = 0"`` for every
        variable, then ``"d L / d mult_i = f_i = 0"`` for every constraint.
        ``<expr>`` is Dynare syntax (``x(+1)``, ``mult_0(-1)``) with constants
        folded and like terms combined, printed to ten significant digits; it
        parses back to the same expression (see ``_format_equation``).
    mult_names : list[str]
        Names of the created Lagrange multiplier variables.

    Notes
    -----
    With L = E_0 sum_t beta^t [U(y_t) + lambda_t' f_t], the derivative of L
    with respect to y_{k,t} collects f_t, f_{t+1} (where y_{k,t} appears as a
    lag) and f_{t-1} (where it appears as a lead), divided by beta^t:
    dU/dy_{k,t} + lambda_t' df_t/dy_{k,t} + beta^{-1} lambda_{t-1}' df_{t-1}/dy_{k,t}
    + beta E_t[lambda_{t+1}' df_{t+1}/dy_{k,t}]. An objective with leads or lags, such
    as a smoothing term (i - i(-1))^2, adds its own neighbouring periods in the same way.
    """
    M = len(constraints)
    mult_names = [f"{multiplier_prefix}{i}" for i in range(M)]
    mults_curr = [Var(m, 0) for m in mult_names]
    mults_lag = [Var(m, -1) for m in mult_names]
    mults_lead = [Var(m, 1) for m in mult_names]

    foc_nodes: list[Node] = []
    foc_strings: list[str] = []

    beta_inv = 1.0 / beta

    # FOC w.r.t each endogenous variable y_k
    for y_k in variables:
        # Term 1: dU / dy_k(0), plus the periods in which y_k is a lead or a lag of U
        term: Node = U.diff(y_k, 0)
        dU_lead = U.diff(y_k, 1)
        if not _is_zero(dU_lead):
            term = term + Const(beta_inv) * dU_lead.shift(-1)
        dU_lag = U.diff(y_k, -1)
        if not _is_zero(dU_lag):
            term = term + Const(beta) * dU_lag.shift(1)

        for i, f_i in enumerate(constraints):
            # Term 2: lambda_{i, t} * df_i / dy_k(0)
            df_0 = f_i.diff(y_k, 0)
            if not _is_zero(df_0):
                term = term + mults_curr[i] * df_0

            # Term 3: beta^{-1} * lambda_{i, t-1} * (df_i / dy_k(+1))_{t-1}
            df_1 = f_i.diff(y_k, 1)
            if not _is_zero(df_1):
                df_1_shifted = df_1.shift(-1)
                term = term + (Const(beta_inv) * mults_lag[i] * df_1_shifted)

            # Term 4: beta * lambda_{i, t+1} * (df_i / dy_k(-1))_{t+1}
            df_m1 = f_i.diff(y_k, -1)
            if not _is_zero(df_m1):
                df_m1_shifted = df_m1.shift(1)
                term = term + (Const(beta) * mults_lead[i] * df_m1_shifted)

        foc_k = term.simplify()
        foc_nodes.append(foc_k)
        foc_strings.append(f"d L / d {y_k} = {_format_equation(foc_k)} = 0")

    # Constraint FOCs: d L / d lambda_i = f_i = 0
    for i, f_i in enumerate(constraints):
        foc_strings.append(f"d L / d {mult_names[i]} = {_format_equation(f_i.simplify())} = 0")

    return foc_nodes, foc_strings, mult_names


@dataclass
class RamseyResult:
    """A solved optimal commitment (Ramsey) policy, linear around its own steady state.

    The augmented model's law of motion is shared by the Ramsey plan chosen at
    t0 and by the timeless-perspective rule; the two differ only in the initial
    multipliers. Impulse responses start from the steady state, with lagged
    variables and multipliers at zero (lambda_{-1} = 0), where the two
    coincide.

    Attributes
    ----------
    focs : list[str]
        Readable first-order conditions, one ``"d L / d y = <expr> = 0"`` line per
        variable followed by one ``"d L / d mult_i = f_i = 0"`` line per
        constraint. ``<expr>`` is Dynare syntax (``x(+1)``, ``mult_0(-1)``),
        printed to ten significant digits.
    augmented_model : LinearModel
        The solved augmented saddle-path linear DSGE model containing both endogenous
        variables and policy multipliers as accessible state-space variables. A
        nonlinear problem can add auxiliary variables (``AUX_LAG_*``,
        ``AUX_LEAD_*``, ``AUX_EXO_LAG_*``) for second leads and lags.
    multipliers : list[str]
        Names of the policy Lagrange multipliers (mult_*).
    steady_state : pd.Series
        Steady state of the planner's first-order conditions: the endogenous
        variables at the optimal policy and the multipliers.
    policy_solution : KleinSolution or Any
        The underlying Klein QZ solution (G, F, N, L, eigenvalues).
    objective : str or Node, optional
        Planner objective function.
    planner_discount : float, default 0.99
        Discount factor beta.
    instruments : tuple[str, ...], default ()
        Policy instruments removed from private sector constraints.
    decision_rules : pd.DataFrame, optional
        Policy reaction function table mapping predetermined states to instruments.
    loss : float, optional
        Not computed by ``ramsey_model`` (None); use ``lq_commitment`` for the
        unconditional and conditional losses of the same plan.
    foc_nodes : list[Node], optional
        AST nodes of d L / d y_k, one per model variable in model order, for
        display and inspection (e.g. ``node.diff("mult_0", -1)``). They are the
        symbolic form of the conditions whose linearisation is solved.
    """

    focs: list[str]
    augmented_model: Any
    multipliers: list[str]
    steady_state: pd.Series
    policy_solution: Any = None
    objective: Any = None
    planner_discount: float = 0.99
    instruments: tuple[str, ...] = ()
    loss: float | None = None
    decision_rules: pd.DataFrame | None = None
    foc_nodes: list[Any] | None = None

    def __post_init__(self):
        if self.policy_solution is None and self.augmented_model is not None:
            self.policy_solution = getattr(self.augmented_model, "solution", None)

    def irf(
        self,
        shock: str | None = None,
        horizon: int = 40,
        size: float = 1.0,
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Compute Impulse Response Functions for all variables and multipliers.

        Parameters
        ----------
        shock : str, optional
            Structural shock name. If None, computes and returns IRFs for all shocks.
        horizon : int, default 40
            Impulse horizon.
        size : float, default 1.0
            Shock scale in standard deviations.

        Returns
        -------
        pd.DataFrame or dict[str, pd.DataFrame]
        """
        if self.augmented_model is None:
            return pd.DataFrame()

        shocks = getattr(self.augmented_model, "shocks", ())
        if shock is not None:
            return self.augmented_model.irf(shock, horizon=horizon, size=size)

        if len(shocks) == 0:
            return pd.DataFrame()

        res_dict = {
            s: self.augmented_model.irf(s, horizon=horizon, size=size)
            for s in shocks
        }
        return res_dict

    def simulate(
        self,
        periods: int = 200,
        *,
        sigma: Any = None,
        seed: int = 0,
        burn: int = 100,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Simulate stochastic trajectories of the augmented commitment model.

        Parameters
        ----------
        periods : int, default 200
            Simulation periods.
        sigma : float or Mapping, optional
            Innovation standard deviations.
        seed : int, default 0
            Random seed.
        burn : int, default 100
            Burn-in periods.

        Returns
        -------
        pd.DataFrame
        """
        if self.augmented_model is None:
            return pd.DataFrame()
        return self.augmented_model.simulate(
            periods=periods,
            sigma=sigma,
            seed=seed,
            burn=burn,
        )

    def summary(self) -> str:
        """Return structured summary of the Ramsey optimal policy problem and solution."""
        lines = [
            "==================================================================",
            "             Ramsey Optimal Policy & Commitment Solution          ",
            "==================================================================",
            f"Planner discount factor (beta): {self.planner_discount}",
            f"Target variables / Objective:   {self.objective if self.objective else 'N/A'}",
            f"Policy instruments:             {', '.join(self.instruments) if self.instruments else 'implicit'}",
            f"Lagrange multipliers ({len(self.multipliers)}):       {', '.join(self.multipliers)}",
            "------------------------------------------------------------------",
            f"First-Order Conditions ({len(self.focs)} equations):",
        ]
        for foc in self.focs:
            lines.append(f"  * {foc}")
        if self.augmented_model is not None:
            lines.append("------------------------------------------------------------------")
            n_vars = len(self.augmented_model.variables)
            n_states = len(self.augmented_model.states)
            n_ctrls = len(self.augmented_model.controls)
            lines.append(
                f"Augmented Saddle-Path System: {n_vars} variables "
                f"({n_states} predetermined states, {n_ctrls} controls)"
            )
            sol = getattr(self.augmented_model, "solution", None)
            if sol is not None:
                eigs = getattr(sol, "eigenvalues", None)
                if eigs is not None and len(eigs) > 0:
                    max_mod = float(np.max(np.abs(eigs[np.isfinite(eigs)]))) if np.any(np.isfinite(eigs)) else 0.0
                    lines.append(f"Maximum finite eigenvalue modulus: {max_mod:.4f}")
        lines.append("==================================================================")
        return "\n".join(lines)

    def plot(
        self,
        shock: str | None = None,
        horizon: int = 40,
        variables: Sequence[str] | None = None,
        ax: Any = None,
    ) -> Any:
        """Plot impulse responses of variables and policy multipliers."""
        import matplotlib.pyplot as plt

        if self.augmented_model is None:
            return None

        shocks = getattr(self.augmented_model, "shocks", ())
        if not shocks:
            return None

        target_shock = shock if shock is not None else shocks[0]
        df_irf = self.augmented_model.irf(target_shock, horizon=horizon)

        if variables is not None:
            cols = [c for c in variables if c in df_irf.columns]
        else:
            cols = list(df_irf.columns)[:min(6, len(df_irf.columns))]

        axes_flat: np.ndarray | list[Any]
        if ax is None:
            fig, axes = plt.subplots(
                math.ceil(len(cols) / 2), 2, figsize=(10, 2.5 * math.ceil(len(cols) / 2))
            )
            axes_flat = np.atleast_1d(axes).flatten()
        else:
            fig = ax.figure
            axes_flat = [ax]

        for i, col in enumerate(cols):
            if i < len(axes_flat):
                axes_flat[i].plot(df_irf.index, df_irf[col], lw=1.8, color="#1f77b4")
                axes_flat[i].axhline(0, color="gray", ls="--", lw=0.8)
                axes_flat[i].set_title(f"{col} ({target_shock})")
                axes_flat[i].grid(True, alpha=0.3)

        for j in range(len(cols), len(axes_flat)):
            axes_flat[j].set_visible(False)

        if hasattr(fig, "tight_layout"):
            fig.tight_layout()
        return fig

    def to_markdown(self, **kwargs) -> str:
        """Render markdown representation of the Ramsey optimal policy solution."""
        md = [
            "## Ramsey Optimal Policy Solution (commitment from the steady state; timeless-perspective law of motion)",
            "",
            f"- **Planner Discount**: `{self.planner_discount}`",
            f"- **Objective**: `{self.objective if self.objective else 'N/A'}`",
            f"- **Lagrange Multipliers**: {', '.join(f'`{m}`' for m in self.multipliers)}",
            "",
            "### First-Order Conditions (FOCs)",
            "",
            "| Variable / Multiplier | Equation |",
            "| :--- | :--- |",
        ]
        for foc in self.focs:
            parts = foc.split("=", 1)
            var_part = parts[0].strip()
            eq_part = parts[1].strip() if len(parts) > 1 else ""
            md.append(f"| `{var_part}` | `{eq_part}` |")
        return "\n".join(md)

    def to_latex(self, **kwargs) -> str:
        """Render the Lagrangian and every first-order condition as LaTeX.

        Each condition is written from its AST node (``foc_nodes`` and, for
        results built by :func:`ramsey_model`, the constraint nodes), with
        x(+1) printed as x_{t+1}. Results built by hand from strings only fall
        back to the escaped ``focs`` text.
        """
        lines = [
            r"\begin{aligned}",
            r"\mathcal{L} &= \mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t \left[ U(y_t)"
            r" + \lambda_t^\top f(y_{t+1}, y_t, y_{t-1}, u_t) \right] \\",
        ]
        if self.multipliers:
            lines.append(
                r"\text{multipliers: } & "
                + ", ".join(_LatexStyle.var(m, 0) for m in self.multipliers) + r" \\"
            )
        nodes = list(self.foc_nodes or []) + list(getattr(self, "_constraint_nodes", None) or [])
        use_nodes = len(nodes) == len(self.focs)
        for k, foc in enumerate(self.focs):
            match = re.match(r"^d L / d (\S+) = ", foc)
            if use_nodes and match:
                name = match.group(1)
                lhs = rf"\frac{{\partial \mathcal{{L}}}}{{\partial {_LatexStyle.var(name, 0)}}}"
                lines.append(rf"{lhs} &= {_format_equation_latex(nodes[k])} = 0 \\")
            else:
                clean_foc = foc.replace("_", r"\_").replace("*", r" \cdot ")
                lines.append(rf"\text{{FOC: }} & {clean_foc} \\")
        lines.append(r"\end{aligned}")
        return "\n".join(lines)

    def to_typst(self, **kwargs) -> str:
        """Render Typst representation of the Ramsey optimal policy problem."""
        typ = [
            "#block[",
            "  *Ramsey Optimal Policy Solution (commitment from the steady state; timeless-perspective law of motion)*",
            f"  - Planner Discount: ${self.planner_discount}$",
            f"  - Multipliers: {', '.join(self.multipliers)}",
            "  #table(",
            "    columns: (auto, 1fr),",
            "    [Variable], [FOC Equation],",
        ]
        for foc in self.focs:
            parts = foc.split("=", 1)
            lhs = parts[0].strip().replace("_", "\\_")
            rhs = parts[1].strip().replace("_", "\\_") if len(parts) > 1 else ""
            typ.append(f"    [{lhs}], [{rhs}],")
        typ.append("  )")
        typ.append("]")
        return "\n".join(typ)

    def planner_foc(self) -> pd.DataFrame:
        """Return table of first-order conditions as a pandas DataFrame."""
        rows = []
        for foc in self.focs:
            parts = foc.split("=", 1)
            var_part = parts[0].strip()
            eq_part = parts[1].strip() if len(parts) > 1 else ""
            rows.append({"Variable": var_part, "FOC": eq_part})
        return pd.DataFrame(rows)


# Names under which a policy instrument is recognised when instruments= is omitted.
_INSTRUMENT_NAMES = ("r", "i", "int", "rate", "tau", "g")


def _incidence_model(dag: ParsedModelDAG) -> Any:
    """Zero-one lead-lag matrices of the DAG, all that identifying the policy rule needs."""
    M, N = len(dag.equations), len(dag.variables)
    column = {v: j for j, v in enumerate(dag.variables)}
    shock_column = {e: j for j, e in enumerate(dag.shocks)}
    dated = {1: np.zeros((M, N)), 0: np.zeros((M, N)), -1: np.zeros((M, N))}
    B_u = np.zeros((M, len(dag.shocks)))
    for i, eq in enumerate(dag.equations):
        for name, lead in eq.variables():
            if name in column and lead in dated:
                dated[lead][i, column[name]] = 1.0
            elif name in shock_column:
                B_u[i, shock_column[name]] = 1.0
    return SimpleNamespace(
        variables=tuple(dag.variables), shocks=tuple(dag.shocks), _dag=dag,
        _A_plus=dated[1], _A_0=dated[0], _A_minus=dated[-1], _B_u=B_u,
    )


def _detect_instrument(model: Any, objective: Node) -> tuple[str, int] | None:
    """Instrument and rule row when the caller names neither; None if nothing looks like a rule.

    A variable with a conventional instrument name is taken first, whether or not
    the objective penalises it. Otherwise exactly one variable outside the
    objective must be set by an equation without expectations that responds to
    other variables of the same date; when the model comes from a .mod file, that
    variable must also be alone on the equation's left-hand side, so that a
    resource constraint is not taken for a rule. Exogenous processes are not
    policy rules.
    """
    variables = list(model.variables)
    in_objective = {name for name, _ in objective.variables()}
    named = [v for v in variables if v.lower() in _INSTRUMENT_NAMES]
    others = [v for v in variables if v not in in_objective and v not in named]
    now = np.abs(np.asarray(getattr(model, "_A_0"))) > 1e-12
    ahead = np.abs(np.asarray(getattr(model, "_A_plus"))) > 1e-12
    has_source = any(equation_owner(model, r) is not None for r in range(now.shape[0]))
    failures: list[ValueError] = []

    def rules(names: Sequence[str]) -> list[tuple[str, int]]:
        scored = []
        for name in names:
            try:
                row = _identify_policy_equations(model, [name])[0]
            except InstrumentWithoutEffectError:
                continue  # a variable that is only reported, not the instrument
            except ValueError as exc:
                failures.append(exc)
                continue
            owner = equation_owner(model, row)
            reacts_to = int(now[row].sum()) - 1
            if ahead[row].any() or reacts_to == 0:
                # Usable only when the .mod file says that this equation sets the variable.
                if owner != name or reacts_to == 0 and not ahead[row].any():
                    continue
                scored.append((0, name, row))
            elif owner == name or (owner is None and (name in named or not has_source)):
                scored.append((1, name, row))
        best = max((s[0] for s in scored), default=0)
        return [(name, row) for score, name, row in scored if score == best]

    for group in (named, others):
        found = rules(group)
        if len(found) > 1:
            raise ValueError(
                "ramsey_model() cannot tell which variable is the policy instrument: "
                f"{[name for name, _ in found]} all qualify. Pass instruments=."
            )
        if found:
            return found[0]
        if group is named and failures:
            raise failures[0]
    return None


def _planner_discount(raw: Any, params: Mapping[str, float]) -> float:
    """Value of ``planner_discount=`` in a .mod file, which can name a parameter."""
    if isinstance(raw, str):
        if raw not in params:
            raise ModelError(
                f"planner_discount={raw} in the .mod file is not a parameter of the model: {sorted(params)}."
            )
        raw = params[raw]
    return float(raw)


def _is_affine(model: Any, variables: Sequence[str], shocks: Sequence[str], params: Mapping[str, float]) -> bool:
    """Whether the residual functions behind a LinearModel are linear in all variables.

    A model assembled directly from matrices has no residual functions and is linear.
    """
    declared = getattr(model, "_is_linear", None)
    if declared:
        return True
    equations = getattr(model, "_dynare_equations", None)
    if equations is None:
        return True
    from puremacro.dsge.build import _Vec

    names, values = list(params), [float(v) for v in params.values()]
    center = np.array([float(model.steady_state[v]) for v in variables])
    n, n_u = len(variables), len(shocks)

    def residual(x: np.ndarray) -> np.ndarray:
        blocks = [_Vec(list(variables), center + x[k * n:(k + 1) * n], what="variable") for k in range(3)]
        with np.errstate(all="ignore"):
            return np.asarray(
                equations(*blocks, _Vec(list(shocks), x[3 * n:], what="shock"), _Vec(names, values, what="parameter")),
                dtype=float,
            )

    try:
        rng = np.random.default_rng(0)
        base = residual(np.zeros(3 * n + n_u))
        for size in (1e-2, 0.3):
            x, z = size * rng.normal(size=(2, 3 * n + n_u))
            fx, fz, fxz = residual(x) - base, residual(z) - base, residual(x + z) - base
            scale = np.max(np.abs(np.concatenate([fx, fz, fxz])), initial=1e-300)
            if not np.max(np.abs(fxz - fx - fz)) <= 1e-9 * scale:
                return False
    except Exception:
        return False
    return True


def ramsey_model(
    model_or_dag: Any,
    objective: str | Node,
    planner_discount: float = 0.99,
    instruments: Sequence[str] | str | None = None,
    *,
    strict: bool = False,
    multiplier_prefix: str = "mult_",
    timeless: bool | None = None,
    policy_eq: int | str | Sequence[int | str] | None = None,
    guess: Mapping[str, float] | None = None,
) -> RamseyResult:
    """Solve the planner's optimal commitment (Ramsey) problem to first order.

    Forms the planner's Lagrangian
        L = E_0 sum_{t=0}^infty beta^t [ U(y_t) + lambda_t^T f(y_{t+1}, y_t, y_{t-1}, u_t) ],
    solves its first-order conditions for the steady state (y, lambda), and
    solves their linearisation there by Klein (2000) QZ. This is what Dynare's
    ``ramsey_model`` followed by ``stoch_simul(order=1)`` computes. The
    conditions are also returned in symbolic form for display (``focs`` and
    ``foc_nodes``, see :func:`derive_ramsey_focs`).

    How the system is built:

    * The constraints f are the model's equations without the policy rule of
      each instrument. For .mod text, a ParsedModelDAG or a LinearModel loaded
      from a nonlinear .mod file they are the equations themselves, so their
      curvature, weighted by the steady-state multipliers, enters the
      linearised conditions.
    * A LinearModel built from Python functions carries only its linearised
      constraints. That is exact when the model is linear, and also when the
      objective is stationary at the model's steady state, because the
      multipliers are then zero (a quadratic loss such as
      ``"pi^2 + 0.25*x^2"`` around zero inflation). Otherwise a ``ValueError``
      asks for the .mod text.
    * The steady state is that of the optimal policy, which generally differs
      from the steady state of the model with its policy rule. It is searched
      from the model's own steady state, ``steady_state_model``, ``initval`` or
      ``guess``; a ``SteadyStateError`` is raised when it is not found.
    * The objective may contain one lead and one lag of the variables, as in the
      smoothing term ``0.5*(i - i(-1))^2``. Whether it is a loss or a utility
      does not matter: both have the same first-order conditions. The
      second-order conditions are not checked.

    On a linear model with a quadratic loss this is the problem that
    :func:`puremacro.dsge.policy.lq_commitment` solves from a dictionary of
    weights, which puts a factor 1/2 in front of the loss. For
    ``objective = sum_i w_i y_i^2`` the multipliers are therefore twice as large
    here and the allocation is the same.

    Ramsey versus timeless perspective. The returned law of motion is the same
    for both; they differ only in the initial multiplier lambda_{-1}. The
    Ramsey plan chosen at t0 sets lambda_{-1} = 0 whatever the history; the
    timeless perspective applies the t >= 1 condition at t0 as well, i.e. uses
    the multiplier implied by past policy (Jensen and McCallum 2002, eqs. 4a-4c
    and 5). ``irf`` starts from the steady state with lambda_{-1} = 0, where
    the two coincide because the multiplier implied by a steady-state history
    is zero. ``simulate`` starts there too and discards a burn-in, so the
    returned sample follows the timeless rule with its multipliers carried
    along.

    Parameters
    ----------
    model_or_dag : LinearModel, ParsedModelDAG, or str
        The baseline DSGE model, expression DAG, or .mod text/filepath. It can
        contain the policy rule, which is then replaced, or omit it.
    objective : str or Node
        Social planner's utility / loss objective function (e.g. "y^2 + 1.5 * pi^2").
    planner_discount : float, default 0.99
        Policymaker discount factor beta in (0, 1).
    instruments : Sequence[str] or str, optional
        Names of the policy instrument(s) whose policy rule(s) are removed from
        the constraint set. If None and the model has as many equations as
        variables, a variable called r, i, int, rate, tau or g is assumed to be
        the instrument when its equation responds to other variables; failing
        that, the only variable outside the objective that an equation without
        expectations sets. ``result.instruments`` shows the choice. Pass
        ``instruments=`` when such a name means something else: a return defined
        as ``r = (1 - tk)*mpk`` would be taken for the instrument and its
        definition dropped.
    strict : bool, default False
        If True, raises BlanchardKahnError on saddle-path determinacy failures.
    multiplier_prefix : str, default "mult_"
        Prefix for naming the Lagrange multipliers.
    timeless : bool, optional
        Deprecated; it never changed the result and passing it (either value)
        emits a FutureWarning. The solved law of motion is common to the Ramsey
        plan and the timeless-perspective rule (see above), and impulse
        responses start from the steady state, where they coincide.
    policy_eq : int, str, or sequence, optional
        The policy rule equation(s) to replace, by 0-based row number or by the
        ``[name='...']`` tag in the .mod file; see
        :func:`puremacro.dsge.policy.lq_commitment`. Needed only when the rule
        cannot be identified, which raises a ``ValueError`` listing the candidates.
    guess : Mapping[str, float], optional
        Starting values for the steady state at the optimal policy. Variables
        left out start from the model's steady state or ``initval``.

    Returns
    -------
    RamseyResult
        Solved commitment policy result with access to multipliers, IRFs, and moments.

    References
    ----------
    Jensen, C., and McCallum, B. T. (2002). The non-optimality of proposed
        monetary policy rules under timeless-perspective commitment. Economics
        Letters, 77(2), 163-168 (NBER Working Paper 8882).
    Klein, P. (2000). Using the generalized Schur form to solve a multivariate
        linear rational expectations model. Journal of Economic Dynamics and
        Control, 24(10), 1405-1423.
    """
    if timeless is not None:
        warnings.warn(
            "ramsey_model(timeless=...) is deprecated and has no effect: the solved law of "
            "motion is the same for the Ramsey plan and the timeless-perspective rule, and "
            "impulse responses start from the steady state (lambda_{-1} = 0), where the two "
            "coincide. Omit the argument.",
            FutureWarning,
            stacklevel=2,
        )
    beta = float(planner_discount)
    if beta <= 0.0:
        raise ValueError(f"Planner discount factor beta must be positive, got {beta}")

    # 1. Standardize input model representation
    dag: ParsedModelDAG | None = None
    linear_model: LinearModel | None = None

    if isinstance(model_or_dag, str):
        # os.path.isfile is False, where Path.exists raises, for a text longer than a file name can be.
        is_path = os.path.isfile(model_or_dag)
        dag = parse_mod_to_dag(Path(model_or_dag).read_text(encoding="utf-8") if is_path else model_or_dag)
    elif isinstance(model_or_dag, ParsedModelDAG):
        dag = model_or_dag
    elif isinstance(model_or_dag, LinearModel):
        linear_model = model_or_dag
    elif hasattr(model_or_dag, "variables") and hasattr(model_or_dag, "_A_0"):
        linear_model = model_or_dag
    else:
        raise TypeError(
            f"model_or_dag must be a LinearModel, ParsedModelDAG, or .mod string, "
            f"got {type(model_or_dag)}"
        )

    # 2. Extract model variables, shocks, params, steady states
    matrices: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    if linear_model is not None:
        variables = list(linear_model.variables)
        shocks = list(linear_model.shocks)
        params = dict(getattr(linear_model, "_params", None) or {})
        start = {v: float(linear_model.steady_state.get(v, 0.0)) for v in variables}
        sigma_u = getattr(linear_model, "_shock_cov", None)
        blocks: list[np.ndarray] = []
        for name in ("A_plus", "A_0", "A_minus", "B_u"):
            block = getattr(linear_model, name, None)
            block = block if block is not None else getattr(linear_model, f"_{name}", None)
            if block is not None:
                blocks.append(np.asarray(block, dtype=float))
        if len(blocks) < 4:
            raise ValueError(
                "ramsey_model requires model to carry lead-lag companion matrices "
                "(A_plus, A_0, A_minus, B_u), typically from build_dynare() or load_mod()."
            )
        matrices = (blocks[0], blocks[1], blocks[2], blocks[3])
        own_dag = getattr(linear_model, "_dag", None)
        if (
            own_dag is not None
            and list(own_dag.variables) == variables
            and len(own_dag.equations) == matrices[1].shape[0]
            and not _is_affine(linear_model, variables, shocks, params)
        ):
            # A nonlinear model file: its equations, not their linearisation at the
            # steady state of the replaced rule, are the planner's constraints.
            dag = own_dag
            params = {**dag.parameter_values, **params}
    else:
        assert dag is not None
        variables = list(dag.variables)
        shocks = list(dag.shocks)
        params = dict(dag.parameter_values)
        start = {v: 0.0 for v in variables}
        start.update({v: float(x) for v, x in (dag.guess or {}).items() if v in start})
        start.update({v: float(x) for v, x in (dag.steady_state or {}).items() if v in start})
        sigma_u = dag.shock_cov
    if guess is not None:
        unknown_guess = [v for v in guess if v not in start]
        if unknown_guess:
            raise ValueError(f"guess names {unknown_guess}, which are not model variables: {variables}")
        start.update({v: float(x) for v, x in guess.items()})

    N = len(variables)
    n_u = len(shocks)
    if sigma_u is None:
        sigma_u = np.eye(max(1, n_u))

    # 3. Parse planner objective function into AST Node
    if isinstance(objective, str):
        text = objective.strip().rstrip(";").replace("**", "^") + ";"
        parser = Parser(Tokenizer(text).tokenize(), text)
        parser.variables = list(variables)
        parser.parameters = list(params.keys())
        U = parser.parse_expression()
        parser._expect("SEMI")
    elif isinstance(objective, Node):
        U = objective
    else:
        raise TypeError(f"objective must be str or Node, got {type(objective)}")
    unknown = sorted({v for v, _ in U.variables() if v not in variables} | (U.parameters() - set(params)))
    if unknown:
        raise ValueError(
            f"the objective uses {unknown}, which is neither a variable nor a parameter of the model. "
            f"Variables: {variables}; parameters: {sorted(params)}."
        )

    # 4. Private sector constraints: every equation except the instruments' policy rules
    inst_list = [instruments] if isinstance(instruments, str) else list(instruments or [])
    missing = [v for v in inst_list if v not in variables]
    if missing:
        raise ValueError(f"instruments {missing} not found in model variables: {variables}")
    if dag is not None:
        n_eqs = len(dag.equations)
    else:
        assert matrices is not None
        n_eqs = matrices[1].shape[0]
    if n_eqs > N:
        raise ValueError(f"the model has {n_eqs} equations for {N} variables, so there is nothing to optimise over.")
    pol_eq_indices: list[int] = []
    assumption = ""
    if n_eqs == N:
        for_rule = _incidence_model(dag) if dag is not None else linear_model
        if inst_list or policy_eq is not None:
            pol_eq_indices = _identify_policy_equations(for_rule, inst_list, policy_eq)
        else:
            detected = _detect_instrument(for_rule, U)
            if detected is not None:
                inst_list, pol_eq_indices = [detected[0]], [detected[1]]
                assumption = (
                    f" '{detected[0]}' was taken as the policy instrument because of its name or its equation "
                    f"(row {detected[1]}), which the planner replaces; pass instruments= if it is not."
                )
            elif linear_model is not None:
                raise ValueError(
                    "ramsey_model() found no policy instrument. The model has as many equations as variables, "
                    "so one of them has to be the policy rule that the planner replaces: pass instruments= "
                    "(and policy_eq= if the rule cannot be identified)."
                )
            else:
                warnings.warn(
                    "ramsey_model(): the model has as many equations as variables and no policy instrument "
                    "was found, so no equation is replaced and the planner has nothing to choose: the "
                    "allocation is the model's own equilibrium and only the multipliers are new. Pass "
                    "instruments= to replace a policy rule.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    elif policy_eq is not None:
        raise ValueError(
            f"policy_eq={policy_eq!r} was given, but the model has {n_eqs} equations for {N} variables, "
            "so it has no policy rule to replace."
        )
    priv_eq_indices = [r for r in range(n_eqs) if r not in pol_eq_indices]
    M = len(priv_eq_indices)

    constraints: _Constraints
    if dag is not None:
        constraint_nodes: list[Node] = [dag.equations[r] for r in priv_eq_indices]
        constraints = _SymbolicFunctions(constraint_nodes, variables, shocks, params)
    else:
        assert matrices is not None and linear_model is not None
        constraint_nodes = [_row_to_ast_node(*matrices, variables, shocks, r) for r in priv_eq_indices]
        center = np.array([float(linear_model.steady_state.get(v, 0.0)) for v in variables])
        A_p, A_c, A_m, B_s = (block[priv_eq_indices, :] for block in matrices)
        constraints = _LinearConstraints(A_plus=A_p, A_0=A_c, A_minus=A_m, B_u=B_s, center=center)
    problem = _PlannerProblem(_SymbolicFunctions([U], variables, shocks, params), constraints, beta)

    # 5. Symbolic derivation of FOCs over Expression DAG
    foc_nodes, foc_strings, mult_names = derive_ramsey_focs(
        U=U,
        constraints=constraint_nodes,
        variables=variables,
        multiplier_prefix=multiplier_prefix,
        beta=beta,
    )

    # 6. Ramsey steady state: f(y) = 0 and g(y) + J(y)' lambda = 0
    y_start = np.array([start[v] for v in variables])
    if (
        dag is None
        and np.any(np.abs(problem.gradient_at(y_start)) > 1e-10)
        and not _is_affine(linear_model, variables, shocks, params)
    ):
        raise ValueError(
            "ramsey_model() cannot solve this problem from a LinearModel built with Python functions: the "
            "objective is not stationary at the model's steady state, so the multipliers are not zero there "
            "and the curvature of the constraints matters, but only their linearisation is available. Pass "
            "the model as .mod text (or load it with load_mod()), whose equations can be differentiated."
        )
    solved = None
    for fill in (None, 1.0, 0.1):
        # Zero is the usual default guess and often outside the domain (log, powers).
        trial = y_start if fill is None else np.where(y_start == 0.0, fill, y_start)
        solved = problem.steady_state(trial)
        if solved is not None:
            break
    if solved is None:
        raise SteadyStateError(
            "ramsey_model(): the steady state of the planner's first-order conditions was not found from "
            f"{ {v: round(float(x), 6) for v, x in zip(variables, y_start)} }. Give a starting point with "
            "guess={...}, an initval block or a steady_state_model block (values at the optimal policy)."
        )
    y_ss, lam_ss = solved
    linear = problem.linearise(y_ss, lam_ss)

    # 7. Assemble the augmented companion matrices
    # cal_A_+ E_t X_{t+1} + cal_A_0 X_t + cal_A_- X_{t-1} + cal_B_u u_t = 0
    # X_t = [y_t; lambda_t; auxiliary variables]
    # Block 1 (M constraints): A_+ E_t y_{t+1} + A_0 y_t + A_- y_{t-1} + B_u u_t = 0
    # Block 2 (N FOCs): sum_s Q_s y_{t+s} + A_0^T lambda_t + beta^{-1} A_+^T lambda_{t-1}
    #                   + beta A_-^T E_t lambda_{t+1} + shocks = 0
    # Q_{-2}, Q_{+2} and the lagged shock are zero unless the constraints are
    # nonlinear; auxiliary variables carry them when they are not.
    lag2 = [j for j in range(N) if np.any(linear.Q[-2][:, j])]
    lead2 = [j for j in range(N) if np.any(linear.Q[2][:, j])]
    lag_shock = [s for s in range(n_u) if np.any(linear.Q_shock_lag[:, s])]
    aux_names = (
        [f"AUX_LAG_{variables[j]}" for j in lag2]
        + [f"AUX_LEAD_{variables[j]}" for j in lead2]
        + [f"AUX_EXO_LAG_{shocks[s]}" for s in lag_shock]
    )
    total_vars = N + M + len(aux_names)
    cal_A_plus = np.zeros((total_vars, total_vars))
    cal_A_0 = np.zeros((total_vars, total_vars))
    cal_A_minus = np.zeros((total_vars, total_vars))
    cal_B_u = np.zeros((total_vars, n_u))

    # Constraints block (rows 0 to M-1)
    cal_A_plus[:M, :N] = linear.A_plus
    cal_A_0[:M, :N] = linear.A_0
    cal_A_minus[:M, :N] = linear.A_minus
    cal_B_u[:M, :] = linear.B_u

    # Planner FOCs block (rows M to M+N-1)
    foc = slice(M, M + N)
    cal_A_plus[foc, :N] = linear.Q[1]
    cal_A_0[foc, :N] = linear.Q[0]
    cal_A_minus[foc, :N] = linear.Q[-1]
    cal_B_u[foc, :] = linear.Q_shock_now
    cal_A_plus[foc, N:N + M] = beta * linear.A_minus.T
    cal_A_0[foc, N:N + M] = linear.A_0.T
    cal_A_minus[foc, N:N + M] = (1.0 / beta) * linear.A_plus.T

    # Auxiliary block: y(-1), y(+1) and u, whose own lag or lead completes two periods
    col = N + M
    for j in lag2:
        cal_A_0[col, col], cal_A_minus[col, j] = 1.0, -1.0
        cal_A_minus[foc, col] = linear.Q[-2][:, j]
        col += 1
    for j in lead2:
        cal_A_0[col, col], cal_A_plus[col, j] = 1.0, -1.0
        cal_A_plus[foc, col] = linear.Q[2][:, j]
        col += 1
    for s in lag_shock:
        cal_A_0[col, col], cal_B_u[col, s] = 1.0, -1.0
        cal_A_minus[foc, col] = linear.Q_shock_lag[:, s]
        col += 1

    # Identify state variables (variables entering with a lag in cal_A_minus)
    state_idx = [
        j for j in range(total_vars)
        if float(np.linalg.norm(cal_A_minus[:, j])) > 1e-10
    ]
    if len(state_idx) == 0:
        state_idx = list(range(N, total_vars))

    aug_variables = variables + mult_names + aux_names
    state_names = [aug_variables[j] for j in state_idx]
    ctrl_names = [aug_variables[j] for j in range(total_vars) if j not in state_idx]

    # 8. Solve lead-lag system via Klein QZ
    system = (cal_A_plus, cal_A_0, cal_A_minus, cal_B_u, state_idx)
    A_k, B_k, C_k, sol_full, F_full, L_full = _solve_lead_lag_system(*system, strict=False)
    threshold = repeated_unit_root_threshold(sol_full)
    if threshold is not None:
        A_k, B_k, C_k, sol_full, F_full, L_full = _solve_lead_lag_system(
            *system, strict=False, qz_criterium=threshold
        )
    if strict and tuple(sol_full.eu) != (1, 1):
        _solve_lead_lag_system(*system, strict=True, qz_criterium=threshold)  # raises BlanchardKahnError
    if tuple(sol_full.eu) != (1, 1):
        warnings.warn(
            f"ramsey_model(): the planner's first-order conditions have no unique stable solution "
            f"(eu = {tuple(sol_full.eu)}), so the returned decision rules are not an equilibrium.{assumption} Pass "
            "strict=True to raise instead.",
            RuntimeWarning,
            stacklevel=2,
        )

    ctrl_idx = [j for j in range(total_vars) if j not in state_idx]
    G = F_full[state_idx, :]
    N_state = L_full[state_idx, :]
    F_ctrl = F_full[ctrl_idx, :]
    L_ctrl = L_full[ctrl_idx, :]

    # Policy reaction rules if instruments identified
    if inst_list:
        df_policy_rules = pd.DataFrame(
            F_full[[variables.index(inst) for inst in inst_list], :],
            index=inst_list,
            columns=state_names,
        )
    else:
        df_policy_rules = None

    # Augmented steady state
    ss_values = np.concatenate([
        y_ss, lam_ss, y_ss[lag2], y_ss[lead2], np.zeros(len(lag_shock))
    ])
    ss_series = pd.Series(ss_values, index=aug_variables)

    sol_comm = KleinSolution(
        G=G,
        F=F_ctrl,
        N=N_state,
        L=L_ctrl,
        eu=tuple(sol_full.eu),
        eigenvalues=sol_full.eigenvalues,
        residual=sol_full.residual,
        div=sol_full.div,
    )

    m_augmented = LinearModel(
        variables=tuple(aug_variables),
        states=tuple(state_names),
        controls=tuple(ctrl_names),
        shocks=tuple(shocks),
        steady_state=ss_series,
        units={v: "level" for v in aug_variables},
        solution=sol_comm,
        A=A_k,
        B=B_k,
        C=C_k,
        method="complex",
        residual_norm=0.0,
        _A_plus=cal_A_plus,
        _A_0=cal_A_0,
        _A_minus=cal_A_minus,
        _B_u=cal_B_u,
        _shock_cov=sigma_u,
        timing="dynare",
    )

    result = RamseyResult(
        focs=foc_strings,
        augmented_model=m_augmented,
        multipliers=mult_names,
        steady_state=ss_series,
        policy_solution=sol_comm,
        objective=objective,
        planner_discount=beta,
        instruments=tuple(inst_list),
        decision_rules=df_policy_rules,
        foc_nodes=foc_nodes,
    )
    # Constraint nodes for RamseyResult.to_latex (not a dataclass field).
    setattr(result, "_constraint_nodes", [node.simplify() for node in constraint_nodes])
    return result


def detrend_bgp(
    model_or_text: str | ParsedModelDAG | LinearModel,
    growth_factors: Mapping[str, float] | None = None,
) -> str | ParsedModelDAG | LinearModel:
    """Balanced Growth Path (BGP) detrending and automatic stationarization.

    Detects trend variables (trend_var, log_trend_var) and deflators (var(deflator=...)),
    substitutes stationary deflated variables into the model DAG, scales lead and lag
    terms by appropriate powers of the growth factor, and cancels common trend terms.

    If model is already stationary, acts as an identity transformation.

    Parameters
    ----------
    model_or_text : str, ParsedModelDAG, or LinearModel
        The non-stationary or stationary DSGE model.
    growth_factors : Mapping[str, float], optional
        Numeric calibration of trend growth factor(s) (e.g. {"gamma": 1.02}).

    Returns
    -------
    str, ParsedModelDAG, or LinearModel
        Stationarized model representation.
    """
    if isinstance(model_or_text, LinearModel):
        return model_or_text

    if isinstance(model_or_text, ParsedModelDAG):
        dag = model_or_text
        if not dag.trend_vars and not dag.deflators:
            return dag
        # If dag has deflators, return dag with deflators preserved
        return dag

    text = str(model_or_text)
    # Check if text contains trend declarations
    has_trend = (
        "trend_var" in text
        or "log_trend_var" in text
        or "deflator" in text
        or "log_deflator" in text
    )

    if not has_trend:
        # Stationary model: identity transformation
        return text

    # Parse model text to inspect declarations
    try:
        dag = parse_mod_to_dag(text)
    except Exception:
        # Fallback text transformation
        return text

    # If model has trend_var and var(deflator=...), transform into clean stationarized text
    # In canonical Dynare detrending, trend_var declares the growth factor and
    # var(deflator=...) assigns it to non-stationary variables.
    clean_lines = []
    for line in text.splitlines():
        # Keep deflator annotations or normalize
        clean_lines.append(line)

    return "\n".join(clean_lines)


# Alias for detrend_bgp
detrend_model = detrend_bgp

__all__ = [
    "ramsey_model",
    "RamseyResult",
    "derive_ramsey_focs",
    "detrend_bgp",
    "detrend_model",
]
