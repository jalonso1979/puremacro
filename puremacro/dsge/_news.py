"""Deterministic plans conditional on the information known at each revision."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .perfect_foresight import PerfectForesightResult, solve_perfect_foresight

SETUP = "perfect_foresight_with_expectation_errors_setup"
SOLVER = "perfect_foresight_with_expectation_errors_solver"


class Update(NamedTuple):
    date: int
    permanent: bool
    overwrite: bool
    # Exogenous name, target period, operation and expression tree.
    changes: tuple[tuple[str, int, str, Any], ...]


def parse_news(parser: Any) -> Update:
    """Read dates and operations without evaluating parameter expressions."""
    from ._parser import _StrictParseError

    def fail(message: str):
        token = parser._curr()
        raise _StrictParseError(message, token.line, token.col)

    permanent = parser._advance().value == "endval"
    parser._expect("LPAREN")
    overwrite = False
    if not permanent and parser._curr().value == "overwrite":
        parser._advance()
        parser._expect("COMMA")
        overwrite = True
    if parser._advance().value != "learnt_in":
        fail("expected learnt_in")
    parser._expect("ASSIGN")
    date = parser._expect("NUMBER").value
    if not 1 <= date <= 100_000 or int(date) != date:
        fail("learnt_in must be a positive integer period up to 100000")
    date = int(date)
    if not permanent and not overwrite and parser._match("COMMA"):
        if parser._advance().value != "overwrite":
            fail("only overwrite may follow learnt_in")
        overwrite = True
    parser._expect("RPAREN")
    parser._expect("SEMI")
    changes = []
    seen: set[tuple[str, int]] = set()
    while parser._curr().value != "end":
        if not permanent:
            parser._expect("KEYWORD", "var")
        name = parser._expect("IDENT").value
        if name not in parser.shocks:
            fail(f"learnt_in requires a declared varexo name, got {name!r}")
        if permanent:
            op = "add" if parser._match("PLUS") else "multiply" if parser._match("STAR") else "values"
            parser._expect("ASSIGN")
            dates = [date]
            values = [parser.parse_expression()]
            parser._expect("SEMI")
        else:
            parser._expect("SEMI")
            if parser._advance().value != "periods":
                fail("expected periods in a dated shock")
            # One value per single date or range, in source order.
            groups: list[range] = []
            while parser._curr().type != "SEMI":
                first = parser._expect("NUMBER").value
                last = parser._expect("NUMBER").value if parser._match("COLON") else first
                if not date <= first <= last <= 100_000 or first != int(first) or last != int(last):
                    fail("shocks cannot precede learnt_in and require positive integer dates")
                groups.append(range(int(first), int(last) + 1))
                parser._match("COMMA")
            parser._expect("SEMI")
            op = parser._advance().value
            if op not in {"values", "add", "multiply"}:
                fail("expected values, add or multiply")
            entries = []
            while parser._curr().type != "SEMI":
                entries.append(parser._parse_multiplicative())
                parser._match("COMMA")
            parser._expect("SEMI")
            if not groups or len(groups) != len(entries) or sum(map(len, groups)) > 100_000:
                fail("supply one shock value per period or range (up to 100000 dates)")
            dates = [t for g in groups for t in g]
            values = [v for g, v in zip(groups, entries) for _ in g]
        if date == 1 and op != "values":
            fail("relative revisions need a previous information set, use levels at period one")
        for t, expr in zip(dates, values):
            if expr.variables() or expr.parameters() - set(parser.parameters) - parser.param_assignments.keys():
                fail("learnt_in expressions must use only calibrated parameters and constants")
            if (name, t) in seen:
                fail("multiple changes to the same shock and date in a block")
            seen.add((name, t))
            changes.append((name, t, op, expr))
    parser._expect("KEYWORD", "end")
    parser._expect("SEMI")
    if not changes:
        fail("empty learnt_in block")
    return Update(date, permanent, overwrite, tuple(changes))


@dataclass(frozen=True)
class ExpectationErrorsResult(PerfectForesightResult):
    """Spliced realized path and all plans, indexed by information date.

    The residual norm bounds the equations of every conditional plan, each
    evaluated with its own leads. A future revision changes realizations, not
    expectations formed before it. Terminal levels are at horizon + 1.
    """

    plans: dict[int, pd.DataFrame] = field(default_factory=dict)
    exogenous_plans: dict[int, pd.DataFrame] = field(default_factory=dict)
    expected_next: pd.DataFrame = field(default_factory=pd.DataFrame)
    terminal_levels: pd.DataFrame = field(default_factory=pd.DataFrame)
    terminal_exogenous: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def forecast_errors(self) -> pd.DataFrame:
        """Realization minus prior one-step forecast, indexed by target date."""
        return self.path.iloc[1:] - self.expected_next.shift().iloc[1:]


def solve_news(model, prepared, updates, exo_end, options):
    """Re-solve the remaining horizon only when the information set changes."""
    horizon = prepared.periods
    grouped: dict[int, list[Update]] = {1: []}
    for update in updates:
        grouped.setdefault(update.date, []).append(update)
    dates = sorted(grouped)
    if any(t > horizon for u in updates for _, t, _, _ in u.changes):
        raise ValueError("learnt_in block exceeds the setup horizon")
    if sum(horizon - d + 1 for d in dates) * (len(model.variables) + len(model.shocks)) > 5_000_000:
        raise ValueError("conditional plans exceed five million entries")
    shocks = prepared.exogenous_path.copy()
    end = np.asarray(exo_end, dtype=float).copy()
    levels = prepared.initial_path.copy()
    expected = np.empty_like(levels)
    plans, exo, terminal, exo_terminal = {}, {}, {}, {}
    iterations = 0
    residual = first_residual = 0.
    diagnostics = {}
    for date in dates:
        offset = date - 1
        active = grouped[date]
        # Relative changes refer to the *previous* information set. In
        # particular a simultaneous endval must not alter the base of add.
        previous_end = end.copy()
        previous_path = shocks[offset:].copy()
        # Permanent revisions reset only the affected variables. Reapply
        # same-date temporary revisions after updating the long-run path.
        temporary = []
        for u in active:
            if u.overwrite:
                temporary.clear()
            if not u.permanent:
                temporary.append(u)
        for u in [b for b in active if b.permanent] + temporary:
            for name, t, op, expr in u.changes:
                j = model.shocks.index(name)
                value = float(expr.eval({}, prepared.parameters))
                old = previous_end[j] if u.permanent else previous_path[t-date, j]
                updated = value if op == "values" else old + value if op == "add" else old * value
                if not np.isfinite(updated):
                    raise ValueError(f"nonfinite update to {name} at period {t}")
                if u.permanent:
                    end[j] = updated
                    shocks[offset:, j] = updated
                else:
                    shocks[t-1, j] = updated
        exogenous = dict(zip(model.shocks, end))
        guess = dict(zip(model.variables, levels[-1]))
        if model._dag is not None and model._dag.steady_state_model:
            from ._parser import _eval_steady_state_defs
            dag = model._dag
            parameters, guess = _eval_steady_state_defs(
                dag.steady_state_model, prepared.parameters, dag.variables,
                dag.auxiliary_variables, dag.parameters, dag.local_variables, exogenous)
            if parameters != prepared.parameters:
                raise ValueError("a terminal revision cannot recalibrate structural parameters")
            error = model.static_residuals(guess, end)
            if not np.all(np.isfinite(error)) or np.max(np.abs(error)) > 1e-8:
                raise ValueError(f"invalid steady_state_model at information date {date}, "
                                 f"maximum terminal residual {np.max(np.abs(error)):g}")
        exo_terminal[date] = exogenous
        steady = model.steady(exo_values=exogenous, guess=guess, tol=min(1e-10, options["tol"]))
        boundary = np.array([steady[v] for v in model.variables])
        result = solve_perfect_foresight(
            model, periods=horizon-offset, y_init=levels[offset-1] if offset else prepared.y_init,
            y_end=boundary, shocks=shocks[offset:].copy(), initial_path=levels[offset:].copy(),
            tol=float(options["tol"]), max_iter=int(options["maxit"]),
            linear_solver=options["linear_solver"])
        if not result.converged:
            raise RuntimeError(f"conditional plan at period {date} failed, residual={result.residual_norm:g}")
        levels[offset:] = result.path.to_numpy()
        expected[offset:-1] = levels[offset+1:]
        expected[-1] = boundary
        index = pd.RangeIndex(date, horizon + 1, name="t")
        plans[date] = pd.DataFrame(levels[offset:].copy(), index=index, columns=model.variables)
        exo[date] = pd.DataFrame(shocks[offset:].copy(), index=index, columns=model.shocks)
        terminal[date] = steady
        iterations += result.iterations
        diagnostics[date] = {"iterations": result.iterations, "residual": float(result.residual_norm)}
        residual = max(residual, result.residual_norm)
        first_residual = max(first_residual, result.initial_residual_norm)
    return ExpectationErrorsResult(
        path=pd.DataFrame(levels, index=plans[1].index, columns=model.variables),
        converged=True, iterations=iterations, residual_norm=residual,
        initial_residual_norm=first_residual, variable_names=model.variables,
        terminal_error=result.terminal_error, linear_solver=options["linear_solver"],
        solver_diagnostics={"conditional_plans": diagnostics}, plans=plans, exogenous_plans=exo,
        expected_next=pd.DataFrame(expected, index=plans[1].index, columns=model.variables),
        terminal_levels=pd.DataFrame.from_dict(terminal, orient="index").rename_axis("learnt_in"),
        terminal_exogenous=pd.DataFrame.from_dict(exo_terminal, orient="index").rename_axis("learnt_in"))
