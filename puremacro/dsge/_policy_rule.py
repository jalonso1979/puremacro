"""Find the equation that sets a policy instrument.

An optimal-policy solve replaces the instrument's rule with the planner's
first-order condition, so removing the wrong equation gives a wrong answer that
looks converged. The rule cannot be told from coefficient sizes: an identity
such as ``i_ann = 4*i`` or a pass-through ``rl = i`` also contains the instrument
and no expectations.

Two kinds of equation are set aside first: one that is needed to determine
another variable (without it, and with the instrument free, the remaining
equations no longer determine every other variable), and one that claims another
variable, by its left-hand side in the .mod file (``rl = i``) or by a
``[name='rl']`` tag. If more than one equation is left, three pieces of evidence
are read:

* the ``[name='...']`` tag. ``Taylor rule``, ``Monetary policy`` and similar names
  settle the matter; a tag that merely contains a word such as "policy" or
  "rule" (``Policy rate pass-through``) does not;
* the left-hand side in the .mod file: ``i = ...`` sets ``i``;
* timing: the only equation without expectations, when every other one relates
  some variable to its own expected value (an Euler equation, a parity condition).

An equation is accepted when the evidence points to it alone and nothing
contradicts it. It is contradicted when the equation has to determine another
variable (``i = rl`` where ``rl`` is otherwise only in the IS curve, whose
expectations are those of output), or when another equation could equally well be
the rule. Everything else raises, with the candidates listed.

What remains undetected is a combination: a rule that reacts to expected
variables and has no telling tag or left-hand side, next to an equation without
expectations that contains the instrument and other variables, in a model whose
demand has no expectations either. ``policy_eq`` settles it.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import structural_rank

from puremacro.dsge._ast import BinOp, Node

_ZERO = 1e-12
_RULE_WORDS = ("policy", "monetary", "rule", "instrument", "regla", "politica", "política")
# Tags that name the rule itself, as opposed to tags that only mention the policy rate.
_RULE_TAG = re.compile(
    r"taylor"
    r"|^(the )?((monetary|nominal) )?(policy|rate|(policy|interest) rate) (rule|reaction function)\b"
    r"|^(the )?(monetary policy|(monetary |policy )?rule|reaction function)$"
    r"|^(la )?regla de (la )?(pol[ií]tica|tasa|tipos?)\b"
    r"|^(la )?pol[ií]tica monetaria$"
)


class InstrumentWithoutEffectError(ValueError):
    """The instrument is in no equation but the one that would be replaced."""


def _matrix(model: Any, name: str) -> np.ndarray | None:
    value = getattr(model, name, None)
    return value if value is not None else getattr(model, f"_{name}", None)


def _equation_nodes(model: Any, n_eq: int) -> list[Node] | None:
    equations = getattr(getattr(model, "_dag", None), "equations", None)
    return list(equations) if equations is not None and len(equations) == n_eq else None


def equation_tags(model: Any, n_eq: int) -> list[dict[str, str]]:
    """Tags of each equation, ``{}`` for an untagged one, in model order."""
    names = getattr(model, "_equation_tags", None)
    if names:
        tags: list[dict[str, str]] = [
            dict(t) if isinstance(t, Mapping) else {"name": str(t)} for t in names
        ]
        return (tags + [{} for _ in range(n_eq)])[:n_eq]
    declared = getattr(getattr(model, "_dag", None), "equation_tags", None) or {}
    return [dict(declared.get(r, {})) for r in range(n_eq)]


def _owner(equation: Node) -> str | None:
    """The variable an equation written ``lhs = rhs`` defines: the only one dated t on its left."""
    if not (isinstance(equation, BinOp) and equation.op == "-"):
        return None
    coords = equation.left.variables()
    names = {name for name, _ in coords}
    return names.pop() if len(names) == 1 and {lead for _, lead in coords} <= {-1, 0} and any(
        lead == 0 for _, lead in coords
    ) else None


def equation_owner(model: Any, row: int) -> str | None:
    """Variable that equation ``row`` defines by its left-hand side in the .mod file, if known."""
    A_0 = _matrix(model, "A_0")
    nodes = _equation_nodes(model, A_0.shape[0]) if A_0 is not None else None
    return _owner(nodes[row]) if nodes is not None else None


def _describe(model: Any, rows: Sequence[int]) -> str:
    from puremacro.dsge.ramsey import _format_equation, _row_to_ast_node

    A_plus, A_0, A_minus, B_u = (_matrix(model, m) for m in ("A_plus", "A_0", "A_minus", "B_u"))
    assert A_plus is not None and A_0 is not None and A_minus is not None and B_u is not None
    nodes = _equation_nodes(model, A_0.shape[0])
    tags = equation_tags(model, A_0.shape[0])
    out = []
    for r in rows:
        node = nodes[r] if nodes is not None else _row_to_ast_node(
            A_plus, A_0, A_minus, B_u, list(model.variables), list(model.shocks), r
        )
        name = tags[r].get("name")
        text = _format_equation(node)
        out.append(f"  row {r}" + (f" [name='{name}']" if name else "") + f": {text[:160]} = 0")
    return "\n".join(out)


def _ambiguous(model: Any, instrument: str, rows: Sequence[int]) -> ValueError:
    return ValueError(
        f"cannot tell which equation is the policy rule for instrument '{instrument}'; it could be any of:\n"
        f"{_describe(model, rows)}\n"
        "Pass policy_eq= with the row number (0-based) or the [name='...'] tag of the rule, or tag the rule "
        "[name='Policy rule'] in the .mod file."
    )


def _claimed_variable(tag: str, owner: str | None, variables: Sequence[str]) -> str | None:
    """Variable an equation says it determines: its tag when that is a variable name, else its left-hand side."""
    return tag if tag in variables else owner


class _Determination:
    """Which equations could determine which variables, once the instrument is free.

    An equation that relates variables to their own expected values determines one
    of those (or a variable that it contains only in expectation); any other
    equation can determine each variable it contains. The instrument's column is left out.
    """

    def __init__(self, now: np.ndarray, ahead: np.ndarray, behind: np.ndarray, instrument: int) -> None:
        now, ahead = now.copy(), ahead.copy()
        now[:, instrument] = ahead[:, instrument] = False
        own_expectation = now & ahead
        self.own_expectation = own_expectation.any(axis=1)
        self._can = np.where(self.own_expectation[:, None], own_expectation, now) | (ahead & ~now)
        # Variables without dynamics of their own: a lending rate, a real rate, hours.
        self._static: np.ndarray = np.asarray(~(now & (ahead | behind)).any(axis=0))
        self._static[instrument] = False
        self._never_expected: np.ndarray = np.asarray(~ahead.any(axis=0))
        self._now = now
        self._dated: np.ndarray = np.asarray(ahead.any(axis=1) | behind.any(axis=1))

    def _covered(self, rows: np.ndarray) -> int:
        block = self._can[np.ix_(rows, self._static)]
        return int(structural_rank(csr_matrix(block))) if block.any() else 0

    def needed_elsewhere(self, row: int) -> bool:
        """Whether ``row`` has to determine a variable that it contains, and so is not the rule."""
        n_eq = self._can.shape[0]
        rest = np.arange(n_eq) != row
        if np.any(self._now[row] & ~self._can[rest].any(axis=0)):
            return True
        # Several variables can depend on the same few equations (i = rd, rl = rd + spread). The
        # count is restricted to variables without dynamics because two Euler equations for
        # consumption, one of which really determines capital, would distort it.
        if self._covered(np.ones(n_eq, dtype=bool)) > self._covered(rest):
            return True
        # ``i = rl``: a relabelling of the instrument, whatever else contains rl.
        contents = np.flatnonzero(self._now[row])
        return (
            len(contents) == 1 and not self._dated[row]
            and bool(self._static[contents[0]] and self._never_expected[contents[0]])
        )


def _identify_rule(model: Any, instrument: str, exclude: Sequence[int]) -> int:
    variables = list(model.variables)
    if instrument not in variables:
        raise ValueError(f"Instrument '{instrument}' not found in model variables: {variables}")
    A_0, A_plus, A_minus = (_matrix(model, m) for m in ("A_0", "A_plus", "A_minus"))
    if A_0 is None or A_plus is None or A_minus is None:
        raise ValueError(
            "identifying the policy rule needs the model's lead-lag matrices (A_plus, A_0, A_minus)"
        )
    n_eq, col = A_0.shape[0], variables.index(instrument)
    now, ahead, behind = (np.abs(m) > _ZERO for m in (A_0, A_plus, A_minus))
    rows = [r for r in range(n_eq) if now[r, col] and r not in exclude]
    if not rows:
        raise ValueError(
            f"instrument '{instrument}' is in no equation at date t, so there is no policy rule to "
            "replace; check instruments= or pass policy_eq= with the row number of the rule."
        )
    row = _choose_rule(model, instrument, rows, now, ahead, behind)
    if not np.any((now | ahead | behind)[np.arange(n_eq) != row, col]):
        raise InstrumentWithoutEffectError(
            f"without its rule, instrument '{instrument}' is in no equation, so the planner could not affect "
            f"the economy with it. The equation that contains it is:\n{_describe(model, [row])}\n"
            "The policy rule probably sets another variable: pass that variable as instruments=, or "
            "policy_eq= with the row number (0-based) or the [name='...'] tag of the rule."
        )
    return row


def _choose_rule(
    model: Any, instrument: str, rows: list[int], now: np.ndarray, ahead: np.ndarray, behind: np.ndarray
) -> int:
    """The rule among ``rows``, the equations with the instrument at date t; see the module docstring."""
    variables = list(model.variables)
    n_eq, col = now.shape[0], variables.index(instrument)

    # Drop equations whose removal leaves another variable without an equation.
    pattern = now | ahead | behind
    others = np.arange(len(variables)) != col
    removable = [
        r for r in rows
        if structural_rank(csr_matrix(pattern[np.arange(n_eq) != r][:, others])) == n_eq - 1
    ]
    rows = removable or rows
    if len(rows) == 1:
        return rows[0]

    tags = [str(t.get("name", "")).strip() for t in equation_tags(model, n_eq)]
    words = [re.sub(r"[-_\s]+", " ", t.lower()) for t in tags]

    # Drop equations that claim another variable, if no other equation claims it too.
    nodes = _equation_nodes(model, n_eq)
    owners = [_owner(node) for node in nodes] if nodes is not None else [None] * n_eq
    claims = [_claimed_variable(tag, owner, variables) for tag, owner in zip(tags, owners)]

    def claims_other(r: int) -> bool:
        return claims[r] not in (None, instrument) and not any(
            claims[r] in (claims[q], owners[q]) for q in range(n_eq) if q != r
        )

    candidates = [r for r in rows if not claims_other(r)] or rows
    if len(candidates) == 1:
        return candidates[0]
    named_rule = [r for r in candidates if _RULE_TAG.search(words[r])]
    if len(named_rule) == 1:
        return named_rule[0]

    determination = _Determination(now, ahead, behind, col)
    has_lead = {r: bool(ahead[r].any()) for r in candidates}
    static = [r for r in candidates if not has_lead[r]]

    votes: set[int] = set()
    tagged = [
        r for r in candidates
        if words[r] == instrument.lower() or any(w in words[r] for w in _RULE_WORDS)
    ]
    if len(tagged) == 1:
        votes.add(tagged[0])
    # A Fisher or parity condition can also be written ``i = ...``, so an equation
    # without expectations comes first.
    mine = [r for r in candidates if claims[r] == instrument]
    mine = [r for r in mine if not has_lead[r]] or mine
    if len(mine) == 1:
        votes.add(mine[0])
    if (
        len(static) == 1
        and all(determination.own_expectation[r] for r in candidates if r != static[0])
        and not determination.needed_elsewhere(static[0])
    ):
        votes.add(static[0])

    def uncontested_lead(rule: int) -> bool:
        # An IS curve can be written ``i = pi(+1) + x(+1) - x``; next to another
        # equation with expectations, its left-hand side alone does not make it the rule.
        rivals = [r for r in candidates if r != rule and has_lead[r]]
        return not rivals or (
            not determination.own_expectation[rule] and all(determination.own_expectation[r] for r in rivals)
        )

    if len(votes) == 1:
        rule = votes.pop()
        if (
            (not tagged or rule in tagged)
            and not determination.needed_elsewhere(rule)
            and all(determination.needed_elsewhere(r) for r in static if r != rule)
            and (rule in tagged or not has_lead[rule] or uncontested_lead(rule))
        ):
            return rule
    raise _ambiguous(model, instrument, candidates)


def identify_policy_equations(
    model: Any,
    instruments: Sequence[str],
    policy_eq: int | str | Sequence[int | str] | None = None,
) -> list[int]:
    """Row index of the rule of each instrument.

    ``policy_eq`` names the rule(s) explicitly: a 0-based row number, the
    ``[name='...']`` tag of an equation (or the value of any of its tags), or an
    instrument name, which means "the equation that sets this variable". Without it the rule is
    identified as described in the module docstring.

    Raises
    ------
    ValueError
        No equation, or more than one, qualifies (the message lists them), or
        ``policy_eq`` matches nothing.
    """
    if policy_eq is None:
        found: list[int] = []
        for instrument in instruments:
            found.append(_identify_rule(model, instrument, found))
        return found

    variables = list(model.variables)
    A_0 = _matrix(model, "A_0")
    n_eq = A_0.shape[0] if A_0 is not None else len(variables)
    tags = equation_tags(model, n_eq)
    requested = [policy_eq] if isinstance(policy_eq, (int, np.integer, str)) else list(policy_eq)
    rows: list[int] = []
    for eq in requested:
        if isinstance(eq, (int, np.integer)):
            if not 0 <= int(eq) < n_eq:
                raise ValueError(f"policy_eq={int(eq)} is out of range: the model has rows 0 to {n_eq - 1}.")
            rows.append(int(eq))
        elif isinstance(eq, str):
            wanted = eq.strip()
            match = [r for r in range(n_eq) if tags[r].get("name") == wanted]
            match = match or [r for r in range(n_eq) if wanted in tags[r].values()]
            match = match or [r for r in range(n_eq) if str(tags[r].get("name", "")).lower() == wanted.lower()]
            if len(match) > 1:
                raise ValueError(f"policy_eq={eq!r} matches several equations:\n{_describe(model, match)}")
            if match:
                rows.append(match[0])
            elif wanted in variables:
                rows.append(_identify_rule(model, wanted, rows))
            else:
                known = [t["name"] for t in tags if t.get("name")]
                raise ValueError(
                    f"Unknown policy equation identifier: {eq}. Pass a row number (0 to {n_eq - 1}) or an "
                    f"equation tag; this model's tags are {known if known else 'none'}."
                )
        else:
            raise TypeError(f"Invalid policy equation identifier type: {type(eq)}")
    if len(set(rows)) != len(rows):
        raise ValueError(f"policy_eq={policy_eq!r} names the same equation twice (rows {rows}).")
    return rows
