"""Structural matching and signed residuals for one-asset market equations."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import _expr
from ._expr import ModelSpecError


class _EquationError(ModelSpecError):
    """Carry a deferred compilation error back to the original statement."""

    def __init__(self, line, message):
        super().__init__(message)
        self.line = line


def _dependencies(unknowns, macro, income, net_wage, totals):
    """Propagate structural incidence through prices, policy and the asset law."""
    graph = {key: {key} for key in unknowns}

    def resolve(fn):
        # A lead or lag enters the same column in the stationary system.
        return set().union(*(graph.get(k, ()) for k, _ in fn._node.variables()))

    for name, (_, fn) in macro.items():
        graph[name] = resolve(fn)
    graph["income"] = resolve(income)
    policy = graph["r"] | graph["income"]
    if net_wage is not None:
        graph["transfer"] = graph["income"]
        graph["net_wage"] = resolve(net_wage)
        policy |= graph["net_wage"]
        graph["hours"] = graph["income"] = policy
    # a(+1) is the saving policy, a is integrated against the induced asset
    # distribution. Shock and permanent type marginals are fixed.
    graph["a"] = graph["c"] = policy
    for name, fn in totals.items():
        graph[name] = resolve(fn)
    return resolve


_TAG = re.compile(r"""\[\s*name\s*=\s*(?:'([^'\n]*)'|"([^"\n]*)")\s*\]\s*""")


def _parse(text, line):
    name = ""
    if text.startswith("["):
        tag = _TAG.match(text)
        if tag:
            name = (tag[1] or tag[2] or "").strip()
        if not tag or not name:
            raise _EquationError(line, "expected a nonempty market tag, e.g. [name='capital']")
        text = text[tag.end():]
    left, equal, right = text.partition("=")
    if (not equal or not left.strip() or not right.strip() or "=" in right
            or re.search(r"[<>!]", text)):
        raise _EquationError(
            line, f"expected a single market equality, expression = expression, got {text!r}"
        )
    return name, left.strip(), right.strip()


def _terms(node, sign):
    """Flatten additive terms to recognize swapped sides and residual = 0."""
    if isinstance(node, _expr.BinOp) and node.op in ("+", "-"):
        yield from _terms(node.left, sign)
        yield from _terms(node.right, sign if node.op == "+" else -sign)
    elif isinstance(node, _expr.UnaryOp) and node.op == "-":
        yield from _terms(node.expr, -sign)
    elif not isinstance(node, _expr.Const) or node.value != 0:
        yield node, sign


@dataclass(frozen=True)
class _Market:
    name: str
    line: int
    equation: str
    direct: tuple[str, ...]
    dependencies: tuple[str, ...]
    left: Any
    right: Any
    sign: int = 1

    @property
    def _uses_timing(self):
        return self.left._uses_timing or self.right._uses_timing

    def __call__(self, env):
        left, right = self.left(env), self.right(env)
        return left - right if self.sign == 1 else right - left

    def _incidence(self, unknowns):
        """Return a canonical row key and the preferred matching edges.

        Cardinality comes first. Subsequent priorities retain old assignments,
        then prefer bare RHS, additive, other current, dated and indirect terms.
        The base exceeds the maximum number of matches, so a lower priority
        cannot outweigh one higher-priority edge.
        """
        lhs, rhs = self.left._node, self.right._node
        terms = [*_terms(lhs, 1), *_terms(rhs, -1)]
        positive = tuple(sorted(repr(t) for t, s in terms if s == 1))
        negative = tuple(sorted(repr(t) for t, s in terms if s == -1))
        key = tuple(sorted((positive, negative)))
        base = len(unknowns) + 1
        edges = {}
        left_vars, right_vars = lhs.variables(), rhs.variables()
        for name in self.dependencies:
            var = _expr.Var(name, 0)
            coefficient = sum(s for t, s in terms if t == var)
            on_left = (name, 0) in left_vars
            on_right = (name, 0) in right_vars
            if lhs == var:
                priority, sign = 5, 1
            elif rhs == var:
                priority, sign = 4, -1
            elif coefficient:
                priority, sign = 3, 1 if coefficient > 0 else -1
            else:
                priority = 2 if on_left or on_right else int(name in self.direct)
                # A deterministic convention even for a purely indirect match.
                prefer_left = on_left if on_left != on_right else positive <= negative
                sign = 1 if prefer_left else -1
            edges[name] = (base**6 + base**priority, sign)
        return key, edges


def _match(rows, unknowns, lines):
    """Find a maximum structural matching independent of equation order."""
    ordered = sorted(rows.items())
    scores = np.zeros((len(ordered), len(unknowns)), dtype=np.int64)
    for i, (_, (_, edges)) in enumerate(ordered):
        for j, key in enumerate(unknowns):
            if key in edges:
                scores[i, j] = edges[key][0]
    row_ids, cols = linear_sum_assignment(scores, maximize=True)
    matches = {j: i for i, j in zip(row_ids, cols) if scores[i, j]}
    if len(matches) != len(ordered) or len(matches) != len(unknowns):
        missing = [f"{k} (line {lines['unknowns', k]})" for j, k in enumerate(unknowns)
                   if j not in matches]
        extra = [f"{row.name or row.equation} (line {row.line})"
                 for i, (_, (row, _)) in enumerate(ordered) if i not in matches.values()]
        detail = []
        if missing:
            detail.append(f"missing market for {', '.join(missing)}")
        if extra:
            detail.append(f"unmatched equations {', '.join(extra)}")
        line = lines.get(("equilibrium", None), lines["unknowns", next(iter(unknowns))])
        raise _EquationError(
            line, f"equilibrium matching failed. Structural rank {len(matches)} for "
            f"{len(ordered)} equations and {len(unknowns)} unknowns. "
            + ". ".join(detail) + ". Keep independent accounting identities in checks"
        )
    markets = {}
    labels = {}
    for j, key in enumerate(unknowns):
        row, edges = ordered[matches[j]][1]
        label = row.name or key
        if label in labels:
            raise _EquationError(
                row.line, f"duplicate market name {label!r}, also used at line {labels[label]}"
            )
        labels[label] = row.line
        markets[key] = replace(row, name=label, sign=edges[key][1])
    return markets


def compile_markets(statements, lines, unknowns, macro, income, net_wage, totals, compile_side):
    """Compile both sides before solving or differentiating any household."""
    resolve = _dependencies(unknowns, macro, income, net_wage, totals)
    rows = {}
    tags = {}
    for key, text in statements.items():
        line = lines["equilibrium", key]
        name, lhs, rhs = _parse(text, line)
        if name:
            if name in tags:
                raise _EquationError(
                    line, f"duplicate market name {name!r}, also used at line {tags[name]}"
                )
            tags[name] = line
        try:
            left = compile_side(lhs, rhs if rhs in unknowns else None)
            right = compile_side(rhs, lhs if lhs in unknowns else None)
        except ModelSpecError as exc:
            raise _EquationError(
                line, f"equilibrium matching failed for {name or text!r}. {exc}"
            ) from exc
        direct = {k for k, _ in left._node.variables() | right._node.variables()}
        deps = resolve(left) | resolve(right)
        row = _Market(
            name, line, f"{lhs} = {rhs}", tuple(k for k in unknowns if k in direct),
            tuple(k for k in unknowns if k in deps), left, right,
        )
        signature, edges = row._incidence(unknowns)
        if signature in rows:
            other = rows[signature][0]
            raise _EquationError(
                line, f"duplicate equilibrium equation {name or text!r}, "
                f"also {other.name or other.equation!r} at line {other.line}"
            )
        rows[signature] = (row, edges)
    return _match(rows, unknowns, lines)
