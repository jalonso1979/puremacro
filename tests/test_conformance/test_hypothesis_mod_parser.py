"""Hypothesis property-based conformance suite for Dynare/DP .mod parsers (Q7).

Exercises:
1. Recursive AST expression round-trip invariance (``parse_mod_to_dag`` ->
   ``_node_to_mod_str`` -> ``parse_mod_to_dag``) and numerical evaluation
   equivalence across lead/lag variables, parameters, shocks, arithmetic
   operators, and smooth transcendental intrinsics.
2. Statement-boundary recovery under randomized comments, tags, model-local
   ``#`` definitions, and command sequences via ``inspect_mod`` and ``read_mod``.
3. Adversarial syntax mutation / truncation fuzzing across ``parse_mod_to_dag``,
   ``read_mod``, ``inspect_mod``, and ``dp.modfile.load_mod`` verifying zero
   uncaught internal Python crashes (``IndexError``, ``KeyError``,
   ``AttributeError``, ``ZeroDivisionError``, ``RecursionError``).
"""
from __future__ import annotations

import numpy as np
from hypothesis import given, settings, strategies as st

from puremacro.dp import ModelSpecError
from puremacro.dp.modfile import load_mod as load_dp_mod
from puremacro.dsge._mod_execution import ModCompatibilityError, ModExecutionError
from puremacro.dsge._parser import DynareParseError, _node_to_mod_str, parse_mod_to_dag
from puremacro.dsge.build import ModelError, SteadyStateError
from puremacro.dsge.inspection import inspect_mod
from puremacro.dsge.model import read_mod

_CI_SETTINGS = settings(max_examples=40, deadline=None, derandomize=True)

_VARS = ("y", "c", "k")
_SHOCKS = ("e_a", "e_m")
_PARAMS = ("alpha", "beta", "rho")

_ALLOWED_PARSE_EXCEPTIONS = (
    DynareParseError,
    ModelError,
    SteadyStateError,
    ModCompatibilityError,
    ModExecutionError,
    ModelSpecError,
    SyntaxError,
    ValueError,
    OSError,
)


def _positive_expr_strategy() -> st.SearchStrategy[str]:
    """Generate strictly positive algebraic .mod expressions safe for log/sqrt/division/power."""
    atoms = st.one_of(
        st.sampled_from(["y", "y(-1)", "y(+1)", "c", "c(+1)", "k(-1)", "k"]),
        st.sampled_from(list(_PARAMS)),
        st.floats(min_value=0.25, max_value=3.5, allow_nan=False, allow_infinity=False).map(
            lambda x: f"{x:.4f}"
        ),
        st.sampled_from(list(_SHOCKS)).map(lambda s: f"exp({s})"),
    )

    def _extend(children: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
        binary = st.tuples(
            children,
            st.sampled_from(["+", "*"]),
            children,
        ).map(lambda t: f"({t[0]} {t[1]} {t[2]})")
        quotient = st.tuples(children, children).map(lambda t: f"({t[0]} / (0.5 + {t[1]}))")
        power = st.tuples(
            children,
            st.sampled_from(["0.33", "0.5", "2"]),
        ).map(lambda t: f"(({t[0]}) ^ {t[1]})")
        unary_fn = st.tuples(
            st.sampled_from(["exp", "sqrt", "log"]),
            children,
        ).map(lambda t: f"exp(0.15 * {t[1]})" if t[0] == "exp" else f"{t[0]}(0.5 + {t[1]})")
        return st.one_of(binary, quotient, power, unary_fn)

    return st.recursive(atoms, _extend, max_leaves=8)


def _wrap_mod_program(rhs_expr: str) -> str:
    return (
        "var y c k;\n"
        "varexo e_a e_m;\n"
        "parameters alpha beta rho;\n"
        "alpha = 0.36; beta = 0.98; rho = 0.85;\n"
        "model;\n"
        f"  y = {rhs_expr};\n"
        "  c = 0.6 * y + 0.1 * c(+1);\n"
        "  k = 0.9 * k(-1) + 0.2 * y + e_a;\n"
        "end;\n"
    )


@given(
    rhs_expr=_positive_expr_strategy(),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@_CI_SETTINGS
def test_mod_expression_ast_roundtrip_and_numeric_equivalence(rhs_expr: str, seed: int) -> None:
    """Parsing an expression, rendering via _node_to_mod_str, and re-parsing preserves exact values."""
    src1 = _wrap_mod_program(rhs_expr)
    dag1 = parse_mod_to_dag(src1)
    assert len(dag1.equations) == 3

    rendered_eq0 = _node_to_mod_str(dag1.equations[0])
    # _node_to_mod_str renders `lhs - rhs` as an expression; `0 = <rendered>` is the equivalent equation
    src2 = (
        "var y c k;\n"
        "varexo e_a e_m;\n"
        "parameters alpha beta rho;\n"
        "alpha = 0.36; beta = 0.98; rho = 0.85;\n"
        "model;\n"
        f"  0 = {rendered_eq0};\n"
        "  c = 0.6 * y + 0.1 * c(+1);\n"
        "  k = 0.9 * k(-1) + 0.2 * y + e_a;\n"
        "end;\n"
    )
    dag2 = parse_mod_to_dag(src2)

    m1 = read_mod(src1)
    m2 = read_mod(src2)

    rng = np.random.default_rng(seed)
    y_lag = rng.uniform(0.6, 2.2, size=3)
    y_cur = rng.uniform(0.6, 2.2, size=3)
    y_lead = rng.uniform(0.6, 2.2, size=3)
    eps = rng.uniform(-0.2, 0.2, size=2)

    r1 = m1.residuals(y_lead, y_cur, y_lag, eps)
    r2 = m2.residuals(y_lead, y_cur, y_lag, eps)
    assert np.all(np.isfinite(r1))
    # `y = rhs` has residual `y - rhs`; `0 = (y - rhs)` has residual `-(y - rhs)`
    np.testing.assert_allclose(np.abs(r1[0]), np.abs(r2[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r1[1:], r2[1:], rtol=1e-13, atol=1e-13)
    assert len(dag2.equations) == 3


@given(
    include_block_comment=st.booleans(),
    include_line_comment=st.booleans(),
    include_local_def=st.booleans(),
    include_tag=st.booleans(),
    trailing_cmds=st.lists(
        st.sampled_from(["steady;", "check;", "resid;", "stoch_simul(order=1, irf=12);"]),
        min_size=1,
        max_size=3,
        unique=True,
    ),
    rho_val=st.floats(min_value=0.1, max_value=0.95, allow_nan=False, allow_infinity=False),
)
@_CI_SETTINGS
def test_mod_statement_boundary_recovery_with_comments_tags_and_locals(
    include_block_comment: bool,
    include_line_comment: bool,
    include_local_def: bool,
    include_tag: bool,
    trailing_cmds: list[str],
    rho_val: float,
) -> None:
    """inspect_mod and read_mod recover exact declarations and statement boundaries across comment/tag noise."""
    pieces: list[str] = []
    if include_block_comment:
        pieces.append("/* Multi-line comment with fake steady; end; tokens ;;; */")
    pieces.append("var y x;")
    if include_line_comment:
        pieces.append("// Line comment containing var z; model; end;")
    pieces.append("varexo e;")
    pieces.append(f"parameters rho; rho = {rho_val:.4f};")
    pieces.append("model;")
    if include_local_def:
        pieces.append("  # persistence = 0.5 * rho;")
        rhs_x = "persistence * x(-1) + e"
    else:
        rhs_x = "rho * x(-1) + e"
    tag_prefix = "[name='law_of_motion'] " if include_tag else ""
    pieces.append(f"  {tag_prefix}x = {rhs_x};")
    pieces.append("  y = 0.5 * y(+1) + x;")
    pieces.append("end;")
    pieces.append("initval; x = 0; y = 0; end;")
    pieces.extend(trailing_cmds)

    mod_text = "\n".join(pieces) + "\n"
    report = inspect_mod(mod_text)
    assert report.declarations["variables"] == 2
    assert report.declarations["shocks"] == 1
    assert report.declarations["parameters"] == 1
    assert report.declarations["equations"] == 2
    assert report.declarations["model_locals"] == (1 if include_local_def else 0)
    stmt_names = [s.name for s in report.statements]
    for cmd in trailing_cmds:
        cmd_name = cmd.split("(", 1)[0].rstrip(";")
        assert cmd_name in stmt_names

    spec = read_mod(mod_text)
    assert spec.variables == ("y", "x")
    assert spec.shocks == ("e",)


@given(
    corrupted=st.one_of(
        # Arbitrary printable ASCII fuzz strings
        st.text(
            alphabet=st.characters(min_codepoint=32, max_codepoint=126),
            min_size=0,
            max_size=120,
        ),
        # Truncated / corrupted mutations of valid DSGE & DP .mod templates
        st.tuples(
            st.sampled_from([
                "var y x; varexo e; parameters a; a = 0.5; model; y = a*y(-1) + (x(+1) / ; end;",
                "var y; varexo e; model; #c = c + 1; y = c + e; end;",
                "var y; model; [name='unclosed] y = y(-1); end;",
                "var y; varexo e; parameters p; model; y = unknown_fn(y(-1), ) + e; end;",
                "var y; initval; y = ; end; model; y = 0.5*y(-1); end;",
                "parameters beta = 0.96; states k [0.1, 5.0] 20; controls kp [0.1, 5.0]; bellman V(k) = log(k - kp) + ;",
            ]),
            st.integers(min_value=0, max_value=80),
        ).map(lambda t: t[0][: t[1]]),
    )
)
@_CI_SETTINGS
def test_malformed_mod_fuzzing_never_raises_unhandled_internal_errors(corrupted: str) -> None:
    """Fuzzed or truncated .mod inputs must never trigger uncaught IndexError/KeyError/AttributeError."""
    inline_corrupted = corrupted if (";" in corrupted or "\n" in corrupted) else f"{corrupted}\n;"
    for candidate in (corrupted, inline_corrupted):
        for fn in (parse_mod_to_dag, read_mod, inspect_mod, load_dp_mod):
            try:
                fn(candidate)
            except _ALLOWED_PARSE_EXCEPTIONS:
                pass
