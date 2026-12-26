"""Structural analysis of DSGE model files, without constructing a solution."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from itertools import permutations, product
import json
from pathlib import Path

import pytest

from puremacro.dsge._ast import BinOp, Call, Const, Param, UnaryOp, Var
from puremacro.dsge import ModelStructure, NonlinearModel, model_structure, read_mod


SOURCE = """
var k c y;
varexo e;
parameters beta;
beta=.95;
model;
    # available = y - c;
    [name='Production'] y = exp(k(-1)) + e;
    [name='Budget'] k = available;
    [name='Euler'] c = beta * c(+1) + STEADY_STATE(k) - STEADY_STATE(c);
end;
"""


def test_provenance_and_timing_without_solving_or_differentiating(monkeypatch, tmp_path):
    include = tmp_path / "equations.mod"
    include.write_text(SOURCE)
    source = tmp_path / "main.mod"
    source.write_text('@#include "equations.mod"\n')
    spec = read_mod(source)

    def forbidden(*args, **kwargs):
        raise AssertionError("Structural inspection entered a numerical method")

    for cls in (BinOp, Call, Const, Param, UnaryOp, Var):
        monkeypatch.setattr(cls, "eval", forbidden)
        monkeypatch.setattr(cls, "diff", forbidden)
    for name in ("residuals", "solve", "steady", "compile_equations"):
        monkeypatch.setattr(NonlinearModel, name, forbidden)
    include.write_text("unreadable;")  # Existing specification owns the source snapshot.
    info = model_structure(spec)
    assert isinstance(info, ModelStructure)
    assert info.structural_rank == 3
    assert info.blocks == (("c",), ("y",), ("k",))
    assert not info.unmatched_equations and not info.unmatched_variables
    output, budget, euler = info.equations
    assert (output.number, output.name, output.source, output.line) == (1, "Production", str(include), 8)
    assert output.shocks == ("e",) and output.lagged == ("k",)
    assert budget.current == ("k", "c", "y") and budget.matched == "k"
    assert euler.current == euler.forward == ("c",)
    assert euler.steady == ("k", "c")
    frame = info.to_frame()
    assert frame.index.tolist() == ["k", "c", "y"]
    assert frame.timing.tolist() == ["lagged", "forward", "static"]
    assert frame.current.all() and not frame.auxiliary.any()
    assert frame.block.tolist() == [3, 1, 2]
    assert frame.equation.tolist() == ["Budget", "Euler", "Production"]


def test_matching_and_topological_order_allow_simultaneous_blocks():
    # Equation order is deliberately unrelated to dependency order.
    spec = read_mod("""
        var out a b fundamental;
        model;
            out = a + b;
            b = .2*a + fundamental;
            fundamental = 2;
            a = .4*b;
        end;
    """)
    info = model_structure(spec)
    assert info.blocks == (("fundamental",), ("a", "b"), ("out",))
    assert len({row.matched for row in info.equations}) == 4
    assert all(row.matched in row.current for row in info.equations)
    assert info == model_structure(spec)


def test_rank_deficiency_despite_current_occurrence_of_every_variable():
    spec = read_mod("""
        var x y z;
        model;
            [name='first'] x = y(-1);
            [name='second'] x = z(+1);
            [name='third'] z = y;
        end;
    """)
    info = model_structure(spec)
    assert info.structural_rank == 2
    assert len(info.unmatched_equations) == len(info.unmatched_variables) == 1
    assert info.unmatched_equations[0] in {"first", "second"}
    assert info.unmatched_variables[0] in {"y", "z"}
    assert info.to_frame().current.all()
    assert not info.blocks and info.to_frame().block.isna().all()
    assert info.unmatched_equations[0] in info.summary()


def test_only_steady_references_and_dated_terms_do_not_match():
    info = model_structure(read_mod("""
        var x y;
        model;
            x(+1) = x(-1);
            STEADY_STATE(y) = 2;
        end;
    """))
    assert info.structural_rank == 0
    assert info.unmatched_variables == ("x", "y")
    assert info.unmatched_equations == ("equation_1", "equation_2")
    assert info.to_frame().timing.tolist() == ["mixed", "absent"]
    assert not info.to_frame().current.any()
    assert info.equations[1].steady == ("y",)


def test_auxiliary_rows_do_not_claim_original_source_lines():
    spec = read_mod("""
        var k y;
        predetermined_variables k;
        varexo e;
        model;
            k(+1) = .9*k + e(-1);
            y = k(-1);
        end;
    """)
    info = model_structure(spec)
    assert info.structural_rank == 4
    assert info.equations[0].lagged == ("k", "AUX_EXO_LAG_e_1")
    assert info.equations[1].lagged == ("AUX_LAG_k_1",)
    assert info.equations[3].shocks == ("e",)
    assert all(row.source is None and row.line is None for row in info.equations[2:])
    assert info.to_frame().auxiliary.tolist() == [False, False, True, True]


def test_structural_bound_reports_complete_matching_even_for_dependent_rows():
    info = model_structure(read_mod("var x y; model; x=y; 2*x=2*y; end;"))
    assert info.structural_rank == 2 and info.blocks == (("x", "y"),)
    assert "cannot establish numerical rank" in info.summary()


def test_frozen_report_and_portable_formats():
    info = model_structure(read_mod(SOURCE))
    with pytest.raises(FrozenInstanceError):
        info.structural_rank = 100
    snapshot = json.loads(json.dumps(info.to_dict(), allow_nan=False))
    assert snapshot["equations"][1]["current"] == ["k", "c", "y"]
    assert snapshot["blocks"][-1] == ["k"]
    assert "Budget" in info.to_markdown()
    assert r"\begin{tabular}" in info.to_latex()
    assert "#table(" in info.to_typst()
    frame = info.to_frame()
    frame.loc["k", "timing"] = "changed"
    assert info.to_frame().loc["k", "timing"] == "lagged"


def test_python_callback_cannot_supply_source_incidence():
    spec = NonlinearModel.from_equations(lambda lead, curr, lag, shocks: curr, variables=("x",))
    with pytest.raises(TypeError, match="read_mod"):
        model_structure(spec)


def test_sw07_equations_and_blocks_respect_all_contemporaneous_dependencies():
    path = Path(__file__).resolve().parents[2] / "puremacro/dsge/_references/sw07_pfeifer.mod"
    info = model_structure(read_mod(path))
    assert info.structural_rank == 40
    assert sorted(map(len, info.blocks)) == [1] * 18 + [10, 12]
    assignments = info.to_frame()
    assert assignments.loc["robs", "equation"] == "Observation equation interest rate"
    for row in info.equations:
        assert row.matched in row.current
        assert row.line is not None
        for reference in row.current:
            assert assignments.loc[reference, "block"] <= assignments.loc[row.matched, "block"]


def test_every_three_by_three_incidence_pattern_against_exhaustive_assignment():
    """Check all 512 patterns against permutation search and transitive closure."""
    names = ("x", "y", "z")
    for pattern in product((0, 1), repeat=9):
        rows = [pattern[i:i+3] for i in (0, 3, 6)]
        equations = ["+".join(v for v, used in zip(names, row) if used) or "0" for row in rows]
        info = model_structure(read_mod("var x y z; model;" + ";".join(equations) + ";end;"))
        rank = max(sum(row[j] for row, j in zip(rows, perm)) for perm in permutations(range(3)))
        assert info.structural_rank == rank
        assert len(info.unmatched_equations) == len(info.unmatched_variables) == 3 - rank
        if rank < 3:
            assert info.blocks == ()
            continue
        order = {v: i for i, block in enumerate(info.blocks) for v in block}
        reach = {(v, eq.matched) for eq in info.equations for v in eq.current}
        for via in names:
            reach |= {(a, b) for a in names for b in names if (a, via) in reach and (via, b) in reach}
        for a, b in reach:
            assert order[a] <= order[b]
            assert (order[a] == order[b]) == ((b, a) in reach)
