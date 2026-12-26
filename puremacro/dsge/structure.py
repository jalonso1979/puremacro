"""Incidence and recursive blocks of a compiled DSGE specification."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from graphlib import TopologicalSorter
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

from ._ast import BinOp, Call, Node, UnaryOp, Var
from .model import NonlinearModel

__all__ = ["ModelStructure", "model_structure"]


@dataclass(frozen=True)
class EquationIncidence:
    """One compiled equation. Generated auxiliary rows lack a source location."""

    number: int
    name: str
    source: str | None
    line: int | None
    lagged: tuple[str, ...]
    current: tuple[str, ...]
    forward: tuple[str, ...]
    shocks: tuple[str, ...]
    steady: tuple[str, ...]
    matched: str | None = None


@dataclass(frozen=True)
class VariableTiming:
    """Timing after local expansion, stock dating and auxiliary creation."""

    variable: str
    timing: str
    current: bool
    auxiliary: bool
    equation: str | None
    block: int | None


@dataclass(frozen=True)
class ModelStructure:
    """Structural matching of current endogenous variables to equations.

    Equation numbers and block numbers start at one. A maximum matching can
    have multiple valid assignments. The unmatched names refer to the one
    reported here. A complete matching supplies an upper bound on numerical
    rank. Cancellations or parameter restrictions can reduce the actual rank.
    """

    variables: tuple[VariableTiming, ...]
    equations: tuple[EquationIncidence, ...]
    structural_rank: int
    unmatched_equations: tuple[str, ...]
    unmatched_variables: tuple[str, ...]
    blocks: tuple[tuple[str, ...], ...]
    system: str = "dynamic"

    all_dates: bool = False

    def incidence(self, date: int = 0) -> pd.DataFrame:
        """Equation-by-variable incidence at date -1, 0 or 1 in declaration order."""
        if isinstance(date, bool) or date not in (-1, 0, 1):
            raise ValueError("date must be -1, 0 or 1")
        attr = {-1: "lagged", 0: "current", 1: "forward"}[date]
        return pd.DataFrame([[v.variable in getattr(eq, attr) for v in self.variables] for eq in self.equations],
                            index=[eq.name for eq in self.equations],
                            columns=[v.variable for v in self.variables], dtype=bool)

    def to_frame(self) -> pd.DataFrame:
        """Show each variable's timing, assigned equation and recursive block."""
        return pd.DataFrame([asdict(v) for v in self.variables]).set_index("variable")

    def to_markdown(self, **kwargs: Any) -> str:
        """Render the timing table as Markdown."""
        from puremacro.reports import _df_to_markdown
        return _df_to_markdown(self.to_frame(), **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        """Render the timing table as a LaTeX tabular environment."""
        from puremacro.reports import _df_to_latex
        return _df_to_latex(self.to_frame(), **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        """Render the timing table as a Typst table."""
        from puremacro.reports import _df_to_typst
        return _df_to_typst(self.to_frame(), **kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible copy of the complete structural report."""
        return asdict(self)

    def summary(self) -> str:
        """Display timing groups and dependency order or unmatched names."""
        lines = [
            f"Current-date structural rank {self.structural_rank}/{len(self.variables)}",
            "Incidence alone cannot establish numerical rank or determinacy.",
        ]
        for timing in ("static", "lagged", "forward", "mixed", "absent"):
            names = [v.variable for v in self.variables if v.timing == timing]
            if names:
                lines.append(f"{timing.capitalize()}  " + ", ".join(names))
        if self.blocks:
            lines.append("Dynamic blocks across all dates" if self.all_dates
                         else "Current-date blocks in dependency order")
            lines.extend(f"  {i}. {', '.join(block)}" for i, block in enumerate(self.blocks, 1))
        else:
            lines.append("Unmatched equations  " + ", ".join(self.unmatched_equations))
            lines.append("Unmatched variables  " + ", ".join(self.unmatched_variables))
        return "\n".join(lines)


def _incidence(spec: NonlinearModel, i: int, equation: Node,
               columns: dict[str, int], shocks: dict[str, int]) -> EquationIncidence:
    # A name may occur both inside a steady-state reference and at a dynamic
    # date. Subtracting the reference's names from equation.variables() would
    # incorrectly erase that second occurrence.
    dates: dict[int, set[str]] = {-1: set(), 0: set(), 1: set()}
    steady: set[str] = set()
    pending = [equation]
    seen: set[int] = set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Var):
            dates[node.lead].add(node.name)
        elif isinstance(node, Call):
            if node.func.lower() == "steady_state":
                steady.update(name for name, _ in node.variables())
            else:
                pending.extend(node.args)
        elif isinstance(node, BinOp):
            pending.extend((node.left, node.right))
        elif isinstance(node, UnaryOp):
            pending.append(node.expr)

    def ordered(names: set[str], index: dict[str, int]) -> tuple[str, ...]:
        return tuple(sorted((name for name in names if name in index), key=index.__getitem__))

    location = spec.equation_sources[i] if i < len(spec.equation_sources) else None
    return EquationIncidence(
        number=i + 1, name=spec.equation_names[i],
        source=location.source if location else None, line=location.line if location else None,
        lagged=ordered(dates[-1], columns), current=ordered(dates[0], columns),
        forward=ordered(dates[1], columns), shocks=ordered(dates[0], shocks),
        steady=ordered(steady, columns),
    )


def _blocks(incidence: csr_matrix, match: np.ndarray,
            names: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    # Reindex equations by their matched variable. Row i now lists the
    # current inputs to i. Collapse cycles before ordering the dependencies.
    graph = incidence[np.argsort(match)]
    _, labels = connected_components(graph, directed=True, connection="strong")
    groups: dict[int, list[str]] = {}
    for name, label in zip(names, labels):
        groups.setdefault(int(label), []).append(name)
    order: TopologicalSorter[int] = TopologicalSorter()
    for group in groups:
        order.add(group)
    for i, j in zip(*graph.nonzero()):
        if labels[i] != labels[j]:
            order.add(int(labels[i]), int(labels[j]))
    return tuple(tuple(groups[group]) for group in order.static_order())


def model_structure(spec: NonlinearModel, *, static: bool = False,
                    all_dates: bool = False) -> ModelStructure:
    """Inspect a specification returned by :func:`read_mod` without solving it.

    Collect occurrences in the compiled equation tree, holding steady-state
    references, leads, lags and shocks fixed for current-date matching. Timing
    is static (only today), lagged, forward, mixed (both lag and lead) or
    absent. The separate current flag records any occurrence today.

    The structural rank counts matched current variables. A complete matching
    gives a block order with inputs before dependents and simultaneous groups
    together. If matching is incomplete, the report lists unmatched rows and
    columns and leaves the block order empty. No residuals or derivatives are
    evaluated. With all_dates=True the dependency graph also includes
    leads and lags after matching. With static=True the steady-state system
    replaces the dynamic equations and collapses all dates.
    """
    if not isinstance(static, bool) or not isinstance(all_dates, bool) or (static and all_dates):
        raise ValueError("static and all_dates must be mutually exclusive boolean options")
    if not isinstance(spec, NonlinearModel) or spec._dag is None:
        raise TypeError("model_structure requires a compiled specification from read_mod")
    names = spec.variables
    columns = {v: j for j, v in enumerate(names)}
    shocks = {v: j for j, v in enumerate(spec.shocks)}
    equations = spec._dag.equations
    if static and spec._dag.static_equations is not None:
        equations = spec._dag.static_equations
        spec = replace(spec, equation_sources=spec._static_sources,
                       equation_names=tuple(spec._dag.static_tags.get(i, {}).get("name", name)
                                            for i, name in enumerate(spec.equation_names)))
    rows = tuple(_incidence(spec, i, eq, columns, shocks) for i, eq in enumerate(equations))
    if static:
        # Every endogenous coordinate, including STEADY_STATE, moves together.
        rows = tuple(replace(row, lagged=(), forward=(), steady=(),
                             current=tuple(sorted(set(row.current + row.lagged + row.forward + row.steady),
                                                  key=columns.__getitem__))) for row in rows)
    indices = [columns[v] for row in rows for v in row.current]
    offsets = np.cumsum([0] + [len(row.current) for row in rows])
    incidence = csr_matrix((np.ones(len(indices), dtype=bool), indices, offsets),
                           shape=(len(rows), len(names)))
    match = maximum_bipartite_matching(incidence, perm_type="column")
    rows = tuple(replace(row, matched=names[j]) if j >= 0 else row for row, j in zip(rows, match))
    assigned = {row.matched: row.name for row in rows if row.matched is not None}
    rank = len(assigned)
    if all_dates:
        edges = [(i, columns[v]) for i, row in enumerate(rows) for v in row.lagged + row.forward]
        if edges:
            rr, cc = zip(*edges)
            incidence = incidence.maximum(csr_matrix(
                (np.ones(len(edges), dtype=bool), (rr, cc)), shape=incidence.shape))
    blocks = _blocks(incidence, match, names) if rank == len(names) == len(rows) else ()
    block_ids = {v: i for i, block in enumerate(blocks, 1) for v in block}
    lagged = {v for row in rows for v in row.lagged}
    forward = {v for row in rows for v in row.forward}
    current = {v for row in rows for v in row.current}

    def timing(v: str) -> str:
        if v in lagged:
            return "mixed" if v in forward else "lagged"
        if v in forward:
            return "forward"
        return "static" if v in current else "absent"

    variables = tuple(VariableTiming(v, timing(v), v in current, v in spec._dag.auxiliary_variables,
                                     assigned.get(v), block_ids.get(v)) for v in names)
    return ModelStructure(
        variables=variables, equations=rows, structural_rank=rank, blocks=blocks,
        system="static" if static else "dynamic", all_dates=all_dates,
        unmatched_equations=tuple(row.name for row in rows if row.matched is None),
        unmatched_variables=tuple(v for v in names if v not in assigned),
    )
