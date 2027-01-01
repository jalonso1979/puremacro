"""Strict, non-evaluating reader for polynomial adjustment costs (PAC)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Mapping

from ._ast import BinOp, Call, Const, Node, Param, UnaryOp, Var
from ._mod_text import _MacroTrace, _preprocess_with_provenance
from ._parser import DynareParseError, Parser, Tokenizer, _integer_date
from .inspection import ModInspectionReport, ModIssue, ModStatement, _read_source, _span


# Preserve differenced coordinates until the companion VAR has been formed.
# The ordinary parser expands diff(x) immediately, losing this distinction.
CONSTANT = ("", 0)
EXPECTATION = ("@expectation", 0)
TARGET = ("@target", 0)
Row = dict[tuple[str, int], Node]


def undiff(name: str) -> str:
    """Remove one difference, retaining any inner difference or logarithm."""
    return name[5:-1] if name.startswith("diff(") else name


def level(name: str) -> str:
    while name.startswith("diff("):
        name = undiff(name)
    return name


def raw(name: str) -> str:
    name = level(name)
    return name[4:-1] if name.startswith("log(") else name


def _scalar(node: Node) -> None:
    if node.variables():
        raise ValueError("A calibrated scalar cannot depend on model variables")


def _affine(expr: Node) -> Row:
    """Collect symbolic coefficients without simplification or numerical probes."""
    if isinstance(expr, Var):
        return {(expr.name, -expr.lead): Const(1)}
    if not expr.variables():
        return {CONSTANT: expr}
    if isinstance(expr, UnaryOp):
        return {key: UnaryOp(expr.op, value) for key, value in _affine(expr.expr).items()}
    if isinstance(expr, BinOp):
        left, right = expr.left, expr.right
        if expr.op in ("+", "-"):
            row = _affine(left)
            for key, term in _affine(right).items():
                if key in row:
                    row[key] = BinOp(expr.op, row[key], term)
                else:
                    row[key] = term if expr.op == "+" else UnaryOp("-", term)
            return row
        if expr.op == "*" and not left.variables():
            left, right = right, left
        if expr.op in ("*", "/") and not right.variables():
            return {key: BinOp(expr.op, coef, right) for key, coef in _affine(left).items()}
    raise ValueError("PAC requires affine equations in levels, log levels or differences")


@dataclass(frozen=True)
class Component:
    name: str
    kind: str
    auxname: str
    coefficient: Node
    growth: Row


@dataclass(frozen=True)
class PACTargetComponent:
    """Public target component metadata from a ``pac_target_info`` block."""

    name: str
    kind: str
    auxname: str
    weight: float
    has_growth: bool = False


@dataclass(frozen=True)
class PACTargetInfo:
    """Resolved ``pac_target_info`` composite target decomposition."""

    model_name: str
    target: str | None
    auxname_target_nonstationary: str | None
    offset: float
    components: tuple[PACTargetComponent, ...]


def _terms(expr, *, unsigned=False):
    # For structural pattern checks only. The affine row carries all signs.
    if isinstance(expr, BinOp) and (expr.op == "+" or unsigned and expr.op == "-"):
        yield from _terms(expr.left, unsigned=unsigned)
        yield from _terms(expr.right, unsigned=unsigned)
    else:
        yield expr


def _split_share(lhs: str, rhs: Node):
    """Separate the optimizing bracket while retaining the full equation for reduction."""
    terms = list(_terms(rhs))
    group = terms[0]
    if not (
        isinstance(group, BinOp)
        and group.op == "*"
        and isinstance(group.left, Param)
        and EXPECTATION in group.right.variables()
    ):
        return None, terms
    share = group.left
    rule = terms[1] if len(terms) > 1 else None
    if not (
        isinstance(rule, BinOp)
        and rule.op == "*"
        and rule.left == BinOp("-", Const(1), share)
        and rule.right.variables()
    ):
        raise ValueError("Pair the optimizing share with a (1-share) rule")
    for other in terms[1:]:
        if any(name.startswith("@") or level(name) == level(lhs) for name, _ in other.variables()):
            raise ValueError("Keep the PAC dynamics inside the optimizing bracket")
    return share.name, list(_terms(group.right))


def _adjustment(lhs: str, rhs: Node, shocks: list[str], trend: bool):
    """Identify the structural parameters before reducing the equation."""
    if level(lhs) == lhs or undiff(lhs) != level(lhs):
        raise ValueError("The PAC equation must define a first difference")
    dep = level(lhs)
    expect = 0
    error = shock = target = None
    ar = {}
    share, terms = _split_share(lhs, rhs) if trend else (None, list(_terms(rhs)))
    for term in terms:
        if term == Var(*EXPECTATION):
            expect += 1
            continue
        if isinstance(term, Var) and term.name in shocks and shock is None:
            shock = term.name
            continue
        if isinstance(term, BinOp) and term.op == "*" and isinstance(term.left, Param):
            expr = term.right
            if (
                isinstance(expr, BinOp)
                and expr.op == "-"
                and expr.right == Var(dep, -1)
                and isinstance(expr.left, Var)
                and error is None
                and (expr.left == Var(*TARGET) or expr.left.lead == -1)
            ):
                error, target = term.left.name, expr.left.name
                continue
            if (
                isinstance(expr, Var)
                and expr.name == lhs
                and expr.lead < 0
                and -expr.lead not in ar
            ):
                ar[-expr.lead] = term.left.name
                continue
        if share and term.variables() and not any(
            v.startswith("@") or level(v) == dep for v, _ in term.variables()
        ):
            # The full affine row keeps additive controls with their original timing.
            continue
        raise ValueError(
            "Use k*(target(-1)-z(-1)), named lags of diff(z), "
            "one pac_expectation and at most one additive innovation"
        )
    if expect != 1 or error is None or set(ar) != set(range(1, len(ar) + 1)):
        raise ValueError("PAC requires one error correction, consecutive lags and one expectation")
    names = (error, *(ar[k] for k in sorted(ar)))
    if len(set(names)) != len(names):
        raise ValueError("Use distinct parameters for error correction and each lag")
    if share:
        if share in names:
            raise ValueError("The optimizing share must be separate from the PAC coefficients")
        innovations = {v for v, _ in rhs.variables() if v in shocks}
        if len(innovations) > 1:
            raise ValueError("Use at most one PAC innovation")
        shock = next(iter(innovations), None)
    return target, names, shock, share


def _check_trend(series, trends, records, shocks):
    """Recognize lagged error corrections and random-walk targets before calibration."""
    equations = {r["expr"].left.name: r for r in records if r["category"] == "equation"}

    def problem(name, reason):
        row = equations[name]
        return DynareParseError(reason, row["line"], row["col"])

    changes = [s for s in series if s not in trends]
    levels = {undiff(s) for s in changes}
    if not changes or levels.intersection(changes) or any(undiff(t) != level(t) for t in trends):
        raise ValueError("Trend models need differenced series and level or growth target equations")
    used = set()
    for name in sorted(trends):
        row = _affine(equations[name]["expr"].right)
        if {k: v for k, v in row.items() if k[0] not in shocks} != {(name, 1): Const(1)}:
            raise problem(name, f"Trend target {name!r} must be a random walk without drift")
    for name in changes:
        corrected = False
        for term in _terms(equations[name]["expr"].right, unsigned=True):
            if (
                isinstance(term, BinOp)
                and term.op == "*"
                and not term.left.variables()
                and isinstance(term.right, BinOp)
                and term.right.op == "-"
            ):
                x, trend = term.right.left, term.right.right
                if (
                    isinstance(x, Var)
                    and x.name in levels
                    and x.lead == -1
                    and isinstance(trend, Var)
                    and trend.name in trends
                    and trend.lead == -1
                ):
                    used.add(trend.name)
                    corrected = True
                    continue
            if any(v not in shocks and (v not in changes or lag < 1) for v, lag in _affine(term)):
                raise problem(name, "Use lagged differences and k*(x(-1)-trend(-1)) in trend equations")
        if not corrected:
            raise problem(name, f"Missing error correction for {name}")
    if used != trends:
        raise problem(min(trends - used), "Each trend target must occur in an error correction")


class PACParser(Parser):
    """One auxiliary VAR or trend-component system and one PAC equation."""

    def _parse_primary(self):
        t = self._curr()
        if t.type == "IDENT" and self._peek_token().type == "LPAREN":
            if t.value in {"pac_expectation", "pac_target_nonstationary"}:
                if not self.pac:
                    raise ValueError("Declare the PAC model before referring to its expectation")
                self._advance()
                self._expect("LPAREN")
                self._expect("IDENT", self.pac["model_name"])
                self._expect("RPAREN")
                return Var(*(EXPECTATION if t.value == "pac_expectation" else TARGET))
            if t.value in {"diff", "log"}:
                self._advance()
                self._expect("LPAREN")
                arg = self.parse_expression()
                self._expect("RPAREN")
                if not isinstance(arg, Var) or raw(arg.name) not in self.variables:
                    raise ValueError("Apply diff or log to one declared endogenous variable")
                if t.value == "log" and raw(arg.name) != arg.name:
                    raise ValueError("Apply log before differencing a PAC variable")
                if t.value == "diff" and arg.name.count("diff(") >= (2 if self.trend else 1):
                    raise ValueError("Use at most one difference (two for a trend series)")
                return Var(f"{t.value}({arg.name})", arg.lead)
        result = super()._parse_primary()
        if isinstance(result, Call):
            raise ValueError(f"Unsupported function {result.func!r} in PAC model")
        if isinstance(result, Param) and result.name not in self.parameters:
            raise ValueError(f"Undeclared PAC parameter {result.name!r}")
        if isinstance(result, Const) and not math.isfinite(result.value):
            raise ValueError("PAC literals must be finite")
        if isinstance(result, Var):
            if result.name not in self.variables + self.shocks:
                raise ValueError(f"Undeclared PAC variable {result.name!r}")
            if not -100 <= result.lead <= 0 or result.name in self.shocks and result.lead:
                raise ValueError("PAC requires at most 100 lags, no leads and current shocks")
        return result

    def _parse_pac_decl_list(self) -> list[str]:
        """Parse PAC var/varexo/parameters declaration lists with optional $TeX$ and (...) metadata."""
        ids: list[str] = []
        seen: set[str] = set()
        while self._curr().type != "SEMI" and self._curr().type != "EOF":
            self._match("COMMA")
            if self._curr().type == "SEMI":
                break
            tok = self._curr()
            if tok.type not in ("IDENT", "KEYWORD"):
                raise ValueError(f"Expected identifier in PAC declaration, got {tok.value!r}")
            name = str(self._advance().value)
            if name in seen:
                raise ValueError(f"Repeated PAC declaration {name!r}")
            seen.add(name)
            ids.append(name)
            for _ in range(2):
                if self._curr().type == "TEX":
                    tex_tok = self._advance()
                    self.tex_labels[name] = str(tex_tok.value).strip("$").strip()
                elif self._curr().type == "LPAREN":
                    self._advance()
                    while self._curr().type not in ("RPAREN", "EOF"):
                        attr_key = self._expect("IDENT").value
                        self._expect("ASSIGN")
                        if self._curr().type in ("STRING", "IDENT", "NUMBER"):
                            val_tok = self._advance()
                            if attr_key == "long_name" and val_tok.type == "STRING":
                                self.long_names[name] = str(val_tok.value)
                        else:
                            raise ValueError(f"Invalid PAC declaration attribute {attr_key!r}")
                        if not self._match("COMMA"):
                            break
                    self._expect("RPAREN")
        self._expect("SEMI")
        return ids

    def _options(self, allowed):
        self._advance()
        self._expect("LPAREN")
        opts: dict[str, Any] = {}
        while True:
            key = self._expect("IDENT").value
            if key not in allowed or key in opts:
                raise ValueError(f"Unsupported or repeated PAC option {key!r}")
            if key == "structural":
                opts[key] = True
            else:
                self._expect("ASSIGN")
                if key in {"eqtags", "targets"}:
                    self._expect("LBRACKET")
                    tags = [self._expect("STRING").value]
                    while self._match("COMMA"):
                        tags.append(self._expect("STRING").value)
                    self._expect("RBRACKET")
                    if len(tags) != len(set(tags)):
                        raise ValueError("Duplicate VAR equation tag")
                    opts[key] = tuple(tags)
                elif key in {"discount", "growth"}:
                    opts[key] = self.parse_expression()
                else:
                    opts[key] = self._expect("IDENT").value
            if not self._match("COMMA"):
                break
        self._expect("RPAREN")
        self._expect("SEMI")
        if "model_name" not in opts:
            raise ValueError("Specify model_name")
        return opts

    def _components(self):
        self._advance()
        self._expect("LPAREN")
        self._expect("IDENT", self.pac["model_name"])
        self._expect("RPAREN")
        self._expect("SEMI")
        self._expect("IDENT", "target")
        self.target = self._expect("IDENT").value
        self._expect("SEMI")
        self._expect("IDENT", "auxname_target_nonstationary")
        self.nonstationary = self._expect("IDENT").value
        self._expect("SEMI")
        while self._match("IDENT", "component"):
            node = self.parse_expression()
            self._expect("SEMI")
            if (
                not isinstance(node, Var)
                or node.lead
                or level(node.name) != node.name
                or node.name in self.parts
            ):
                raise ValueError("Use distinct contemporaneous component variables")
            opts = {}
            while self._curr().value in {"kind", "auxname", "growth"}:
                key = self._expect("IDENT").value
                if key in opts:
                    raise ValueError(f"Duplicate component option {key!r}")
                opts[key] = (
                    self.parse_expression() if key == "growth" else self._expect("IDENT").value
                )
                self._expect("SEMI")
            if not {"kind", "auxname"} <= opts.keys():
                raise ValueError("Each component needs kind and auxname")
            self.parts[node.name] = opts
        self._expect("KEYWORD", "end")
        self._expect("SEMI")
        if not self.parts or {"growth", "auxname", "kind"} & self.pac.keys():
            raise ValueError("Supply kind, auxname and optional growth on individual components")

    def _parse_equation_tags(self):
        if not self._match("LBRACKET"):
            return {}
        self._expect("IDENT", "name")
        self._expect("ASSIGN")
        name = self._expect("STRING").value
        self._expect("RBRACKET")
        if not name:
            raise ValueError("Use nonempty equation tags")
        return {"name": name}

    def _validate(self):
        if not self.pac or not self.equations:
            raise ValueError("An auxiliary pac_model and model block are required")
        if self.local_var_defs:
            raise ValueError("Inline model-local definitions in PAC equations")
        rows: dict[str, Row] = {}
        tags = {}
        bases = {}
        pac_eq = None
        for i, eq in enumerate(self.equations):
            if not (
                isinstance(eq, BinOp)
                and eq.op == "-"
                and isinstance(eq.left, Var)
                and not eq.left.lead
                and raw(eq.left.name) in self.variables
            ):
                raise ValueError("Use a single current dependent variable on each left-hand side")
            variable = eq.left.name
            if raw(variable) in bases:
                raise ValueError(f"Duplicate PAC dependent variable {variable}")
            bases[raw(variable)] = level(variable)
            tag = self.equation_tags.get(i, {}).get("name")
            if tag:
                if tag in tags:
                    raise ValueError(f"Duplicate equation tag {tag!r}")
                tags[tag] = variable
            row = rows[variable] = _affine(eq.right)
            if EXPECTATION in row:
                if pac_eq is not None or not tag:
                    raise ValueError("Use one tagged PAC equation")
                pac_eq, self.tag = variable, tag
                target, self.adjustments, self.residual, self.share = _adjustment(
                    variable, eq.right, self.shocks, self.trend
                )
            elif TARGET in row:
                raise ValueError("pac_target_nonstationary must occur in the PAC error correction")
        if pac_eq is None or set(bases) != set(self.variables):
            raise ValueError("Define every variable and include a tagged PAC equation")
        self.rows, self.dep = rows, pac_eq
        self.levels = tuple(bases[name] for name in self.variables)
        if not set(self.var["eqtags"]) <= tags.keys():
            raise ValueError("Unknown equation tag in PAC auxiliary model")
        self.series = tuple(tags[tag] for tag in self.var["eqtags"])
        if self.dep in self.series or self.target in self.series:
            raise ValueError("The VAR cannot contain the PAC equation or composite target")
        self.order = max((lag for x in self.series for _, lag in rows[x]), default=0)
        self.companion_series = self.series
        self.forecast_names = {}
        if self.trend:
            if self.parts or self.pac.get("kind", "dd") not in {"dd", "dl"}:
                raise ValueError("Use a single nonstationary PAC target with trend_component_model")
            if self.share and "growth" in self.pac:
                raise ValueError("Growth corrections with mixed PAC agents are unsupported")
            if not set(self.var["targets"]) <= set(self.var["eqtags"]):
                raise ValueError("Trend targets must be a subset of eqtags")
            trends = {tags[tag] for tag in self.var["targets"]}
            _check_trend(self.series, trends, self.source_statements, self.shocks)
            # Each difference at lag p needs levels at p and p+1.
            self.order += 1
            self.forecast_names = {level(s): undiff(s) for s in self.series if s not in trends}
            self.companion_series = tuple(s if s in trends else undiff(s) for s in self.series)
        else:
            for name in self.series:
                for variable, lag in rows[name]:
                    if variable and variable not in self.shocks and (
                        variable not in self.series
                        or not lag
                        and not self.var.get("structural")
                    ):
                        raise ValueError(
                            "VAR terms must match its declared series and be lagged "
                            "unless structural is specified"
                        )
        self.intercept = any(CONSTANT in rows[x] for x in self.series)
        if self.order < 1 or len(self.series) * self.order > 512:
            raise ValueError("The VAR needs positive lag order and at most 512 companion coordinates")
        if self.target:
            if target != TARGET[0] or self.target not in rows:
                raise ValueError(
                    "Composite targets require pac_target_nonstationary and a target identity"
                )
            identity = rows[self.target]
            if set(identity) - {CONSTANT} != {(name, 0) for name in self.parts}:
                raise ValueError("Composite target terms must match declared components exactly")
        else:
            identity = {(target, 0): Const(1)}
            self.parts[target] = self.pac
        self.offset = identity.get(CONSTANT, Const(0))
        self.components: list[Component] = []
        names = set(self.variables + self.parameters + self.shocks)
        if self.nonstationary in names:
            raise ValueError("The nonstationary target auxiliary name conflicts with a declaration")
        names.add(self.nonstationary)
        for name, opts in self.parts.items():
            aux = opts.get("auxname", "pac_expectation_" + self.pac["model_name"])
            if aux in names:
                raise ValueError(f"Conflicting PAC auxiliary name {aux!r}")
            names.add(aux)
            kind = opts.get("kind", "ll" if name in self.series and not self.trend else "dd")
            variable = f"diff({name})" if kind == "dd" else name
            valid = name in self.forecast_names if self.trend else variable in self.series
            if kind not in {"dd", "dl", "ll"} or not valid:
                raise ValueError(f"PAC target {name!r} and kind {kind!r} must match the auxiliary model")
            growth = _affine(opts["growth"]) if "growth" in opts else {}
            if growth and (
                kind == "ll"
                or any(
                    x
                    and level(x) not in self.levels
                    and not (self.trend and x in self.shocks and x != self.residual)
                    for x, _ in growth
                )
            ):
                raise ValueError("Growth needs a nonstationary target and declared growth series")
            self.components.append(Component(name, kind, aux, identity[name, 0], growth))
        for row in rows.values():
            if any(
                x
                and not x.startswith("@")
                and x not in self.shocks
                and level(x) not in self.levels
                for x, _ in row
            ):
                raise ValueError("Use a consistent log or level transformation for each PAC variable")
        for key in ("variances", "stderrs", "covariances", "correlations"):
            for names_pair, expr in self.shocks_config[key].items():
                pair = (names_pair,) if isinstance(names_pair, str) else names_pair
                if len(set(pair)) != len(pair) or set(pair) - set(self.shocks):
                    raise ValueError(f"Invalid shock declaration for {names_pair!r}")
                _scalar(expr)

    def _command(self, expected):
        start = self.pos
        for i, field in enumerate(expected.split(".")):
            if i:
                self._expect("DOT")
            self._expect("IDENT", field)
        self._expect("LPAREN")
        name = self._expect("STRING", self.pac["model_name"]).value
        if expected == "pac.print":
            self._expect("COMMA")
            self._expect("STRING", self.tag)
        self._expect("RPAREN")
        self._expect("SEMI")
        self._record_statement(start, "command", options={"model_name": name})
        self.source_statements[-1]["name"] = expected

    def _date(self):
        token = self._expect("NUMBER")
        year = token.value
        q = self._expect("IDENT")
        quarter = q.value
        if (
            type(year) is not int
            or not 1000 <= year <= 9999
            or q.line != token.line
            or q.col != token.col + 4
            or not re.fullmatch(r"[Qq][1-4]", quarter)
        ):
            raise ValueError("PAC samples need quarterly dates such as 2001Q3")
        date = 4 * year + int(quarter[1]) - 1
        if self._match("PLUS"):
            date += _integer_date(self._expect("NUMBER"))
        if date >= 40000:
            raise ValueError("Quarterly date out of range")
        return f"{date // 4}Q{date % 4 + 1}"

    def _fresh(self, *, consume=True, allow_pac_struct: bool = False):
        name = self._expect("IDENT").value if consume else self._curr().value
        reserved = self.reserved if not allow_pac_struct else (self.reserved - {"pac"})
        if name in reserved:
            raise ValueError(f"Use distinct, unassigned PAC workspace names, got {name!r}")
        if name != "pac":
            self.reserved.add(name)
        return name

    def _sequence(self, *words):
        for word in words:
            self._expect(
                {
                    "(": "LPAREN",
                    ")": "RPAREN",
                    "=": "ASSIGN",
                    ".": "DOT",
                    ";": "SEMI",
                    ",": "COMMA",
                    "+": "PLUS",
                }.get(word, "IDENT"),
                word,
            )

    def _has_estimate_command_ahead(self, *, observed_binding: bool = False) -> bool:
        """Check whether the next estimation belongs to the supported input grammar."""
        rem = self.tokens[self.pos :]
        for idx in range(max(0, len(rem) - 5)):
            # The scalar dseries(NaN, date) mask can apply to caller data.
            # A constructed NaN array can depend on simulation output, so
            # leave that whole script unexecuted, including its initializers.
            if (
                observed_binding
                and rem[idx].type == "IDENT"
                and rem[idx].value == "dseries"
                and rem[idx + 1].type == "LPAREN"
                and rem[idx + 2].value == "NaN"
                and rem[idx + 3].type == "LPAREN"
            ):
                return False
            if (
                rem[idx].value == "pac"
                and rem[idx + 1].type == "DOT"
                and rem[idx + 2].value == "estimate"
                and rem[idx + 3].type == "DOT"
                and rem[idx + 4].value in {"nls", "iterative_ols"}
            ):
                return True
        return False

    def _observed_binding(self):
        """Recognize a generator only to replace its output with caller data.

        No initial conditions are constructed. The two original assignments
        stay in the inventory as replaced inputs, never as executed commands.
        """
        start = self.pos
        conditions = self._fresh()
        self._sequence("=", "dseries", "(", "zeros", "(")
        rows = _integer_date(self._expect("NUMBER"))
        self._sequence(",", "M_", ".", "endo_nbr", "+", "M_", ".", "exo_nbr", ")", ",")
        first = self._date()
        self._sequence(
            ",", "vertcat", "(", "M_", ".", "endo_names", ",", "M_", ".", "exo_names", ")", ")", ";"
        )
        self._record_statement(start, "data source", options=dict(rows=rows, first=first))
        start = self.pos
        dataset = self._fresh()
        self._sequence("=", "simul_backward_model", "(", conditions, ",")
        periods = _integer_date(self._expect("NUMBER"))
        self._sequence(")", ";")
        if min(rows, periods) < 1:
            raise ValueError("Expected positive initial and simulation lengths")
        self.binding = dict(dataset=dataset, periods=periods, first=first, rows=rows)
        self._record_statement(
            start, "data source", options=dict(dataset=dataset, initial=conditions, periods=periods)
        )
        self.source_statements[-1]["name"] = "simul_backward_model"

    def _alias(self):
        start = self.pos
        alias = self._fresh()
        self._sequence("=", self.binding["dataset"], ";")
        self._record_statement(start, "declaration", options=dict(source=self.binding["dataset"]))
        start = self.pos
        if not self.residual or self.residual in {"name", "ops", "data", "tex", "init", "dates"}:
            raise ValueError("A dseries missing-value assignment needs one named PAC innovation")
        self._sequence(alias, ".", self.residual, "=", "dseries", "(", "NaN", ",")
        if self._date() != self.binding["first"]:
            raise ValueError("Mark the PAC innovation missing at the initial dseries date")
        self._sequence(")", ";")
        self._record_statement(start, "declaration", options=dict(missing=self.residual))
        self.source_statements[-1]["name"] = f"{alias}.{self.residual}"
        return alias

    def _estimation(self):
        # No workspace interpreter. Accept only named scalar starts, and
        # either an external panel or an explicitly recognized data alias.
        start = self.pos
        if self._match("IDENT", "clear"):
            struct = self._fresh(allow_pac_struct=True)
            if not self._match("SEMI") and self._curr().line == self.tokens[self.pos - 1].line:
                raise ValueError("Terminate clear with a semicolon or a line break")
            self._record_statement(start, "declaration")
        else:
            struct = self._fresh(consume=False, allow_pac_struct=True)
        initial = {}
        while self._curr().value == struct and not (
            struct == "pac"
            and self._peek_token(1).type == "DOT"
            and self._peek_token(2).value == "estimate"
        ):
            start = self.pos
            self._expect("IDENT", struct)
            self._expect("DOT")
            key = self._expect("IDENT").value
            if key not in self.adjustments or key in initial:
                raise ValueError(f"Unknown or duplicate PAC starting parameter {key!r}")
            self._expect("ASSIGN")
            sign = -1 if self._match("MINUS") else 1
            value = sign * float(self._expect("NUMBER").value)
            if not math.isfinite(value) or key == self.adjustments[0] and not 0 <= value <= 1:
                raise ValueError("Use finite starts with error correction in [0, 1]")
            initial[key] = value
            self._expect("SEMI")
            self._record_statement(start, "declaration")
            self.source_statements[-1]["name"] = f"{struct}.{key}"
        if not initial:
            raise ValueError("Provide named initial values for PAC estimation")
        alias = self._alias() if self.binding else None
        start = self.pos
        self._expect("IDENT", "pac")
        self._expect("DOT")
        self._expect("IDENT", "estimate")
        self._expect("DOT")
        est_method_tok = self._expect("IDENT")
        if est_method_tok.value not in {"nls", "iterative_ols"}:
            raise ValueError(f"Unsupported PAC estimation method {est_method_tok.value!r}")
        est_method = str(est_method_tok.value)
        cmd_name = f"pac.estimate.{est_method}"
        self._expect("LPAREN")
        self._expect("STRING", self.tag)
        self._expect("COMMA")
        self._expect("IDENT", struct)
        self._expect("COMMA")
        dataset = self._expect("IDENT", alias).value if alias else self._fresh()
        self._expect("COMMA")
        first = self._date()
        self._expect("COLON")
        last = self._date()
        if last < first:
            raise ValueError("PAC sample dates must be ordered")
        optimizer = "lsqnonlin" if est_method == "nls" else "ols"
        if self._match("COMMA"):
            optimizer = self._expect("STRING").value
            if est_method == "nls" and optimizer not in {"fmincon", "lsqnonlin", "fminunc", "simplex"}:
                raise ValueError("PAC supports the bounded fmincon and lsqnonlin specifications")
        self._expect("RPAREN")
        self._expect("SEMI")
        self.fit_options = dict(initial=initial, first=first, last=last, method=est_method)
        self._record_statement(
            start,
            "command",
            options=dict(
                equation=self.tag,
                dataset=dataset,
                optimizer=optimizer,
                initial=initial,
                first=first,
                last=last,
            ),
        )
        self.source_statements[-1]["name"] = cmd_name

    def _consume_host_flag_settings(self) -> None:
        """Consume top-level scalar boolean/numeric script flags such as ``PLOTS = false;``."""
        while (
            self._curr().type == "IDENT"
            and self._curr().value not in (self.variables + self.shocks + self.parameters + ["pac"])
            and self._peek_token(1).type == "ASSIGN"
            and (
                self._peek_token(2).value in {"true", "false"}
                or (self._peek_token(2).type == "NUMBER" and self._peek_token(3).type == "SEMI")
            )
            and (self._peek_token(3).type == "SEMI")
        ):
            start = self.pos
            flag_name = self._advance().value
            self._expect("ASSIGN")
            self._advance()
            self._expect("SEMI")
            self._record_statement(start, "declaration")
            self.source_statements[-1]["name"] = str(flag_name)

    def collect(self):
        self.fit_options = None
        self.binding = None
        self.var, self.pac, self.parts = {}, {}, {}
        self.trend = False
        self.target = self.nonstationary = None
        while self._curr().type != "EOF":
            self._consume_host_flag_settings()
            if self._curr().type == "EOF":
                break
            start = self.pos
            key = self._curr().value
            category = "declaration"
            if key in {"var", "varexo", "parameters"} and not self.equations:
                if self._peek_token(1).type == "LPAREN":
                    raise ValueError(f"Unsupported block options on {key} declaration for PAC")
                self._advance()
                ids = self._parse_pac_decl_list()
                if not ids:
                    raise ValueError("Empty PAC symbol declaration")
                if set(ids).intersection(self.variables + self.shocks + self.parameters):
                    raise ValueError("Repeated PAC declaration")
                {"var": self.variables, "varexo": self.shocks, "parameters": self.parameters}[
                    key
                ].extend(ids)
            elif key in self.parameters and self._peek_token().type == "ASSIGN":
                self._advance()
                self._expect("ASSIGN")
                expr = self.parse_expression()
                self._expect("SEMI")
                if key in self.param_assignments or expr.parameters() - self.param_assignments.keys():
                    raise ValueError(f"Set {key} only once and after its inputs")
                _scalar(expr)
                self.param_assignments[key] = expr
                category = "calibration assignment"
            elif key in {"var_model", "trend_component_model"} and not self.var and not self.equations:
                self.trend = key == "trend_component_model"
                self.var = self._options(
                    {"eqtags", "model_name", "targets" if self.trend else "structural"}
                )
                if "eqtags" not in self.var or self.trend and "targets" not in self.var:
                    raise ValueError("Specify auxiliary eqtags and, for a trend model, its targets")
            elif key == "pac_model" and not self.pac and not self.equations:
                self.pac = self._options(
                    {"model_name", "auxiliary_model_name", "discount", "growth", "kind", "auxname"}
                )
                if (
                    not self.var
                    or self.pac.get("auxiliary_model_name") != self.var["model_name"]
                    or "discount" not in self.pac
                ):
                    raise ValueError(
                        "PAC requires discount and auxiliary_model_name referencing its auxiliary model"
                    )
                _scalar(self.pac["discount"])
            elif key == "pac_target_info" and self.pac and not self.parts and not self.equations:
                self._components()
            elif key == "model" and self.pac and not self.equations:
                self._parse_model_block()
            elif key == "shocks" and not self.has_shocks_block and self._peek_token().type == "SEMI":
                self._parse_shocks_block()
                if self.tokens[self.pos - 2].value != "end" or self.shocks_config["anticipated"]:
                    raise ValueError("Use a closed shocks block with stochastic moments only")
            elif key == "pac" and self.equations:
                break
            else:
                raise ValueError(f"Unsupported or misplaced declaration in PAC program: {key!r}")
            self._record_statement(start, category)
            if key == "trend_component_model":
                self.source_statements[-1]["options"] = self.var.copy()
        self._validate()
        self._consume_host_flag_settings()
        if self._curr().type == "EOF":
            return
        self._command("pac.initialize")
        self._consume_host_flag_settings()
        if (
            self._curr().value == "pac"
            and self._peek_token(1).type == "DOT"
            and self._peek_token(2).value == "update"
        ):
            self._command("pac.update.expectation")
        elif (
            self._curr().value == "pac"
            and self._peek_token(1).type == "DOT"
            and self._peek_token(2).value in {"print", "estimate"}
        ):
            # pac.print and pac.estimate require expectation weights to be updated first
            self._command("pac.update.expectation")
        while self._curr().value == "pac" and self._peek_token(2).value == "print":
            self._command("pac.print")
        self._consume_host_flag_settings()
        self.reserved = set(self.parameters + self.variables + self.shocks) | {
            "pac",
            "dseries",
            "M_",
            "zeros",
            "NaN",
            "vertcat",
            "simul_backward_model",
            "clear",
        }
        if (
            self._curr().type == "IDENT"
            and self._peek_token(1).type == "ASSIGN"
            and self._peek_token(2).value == "dseries"
            and self._peek_token(8).value == "M_"
        ):
            if not self._has_estimate_command_ahead(observed_binding=True):
                return
            self._observed_binding()
            self._estimation()
        elif self._has_estimate_command_ahead() and (
            self._curr().value == "clear"
            or (
                self._curr().type == "IDENT"
                and self._peek_token(1).type == "DOT"
                and self._peek_token(2).value in self.adjustments
                and self._peek_token(3).type == "ASSIGN"
            )
        ):
            self._estimation()
        elif (
            self._curr().value == "clear"
            or (
                self._curr().type == "IDENT"
                and self._curr().value != "pac"
                and self._peek_token(1).type == "DOT"
                and self._peek_token(3).type == "ASSIGN"
            )
        ):
            self._estimation()


def inspect_pac(
    text_or_expanded: str | Path,
    trace: Any = None,
    tokenizer: Any = None,
    tokens: Any = None,
    defines: Mapping[str, Any] | None = None,
    data: Any = None,
    sidecar: Any = None,
    *,
    path: str | Path | None = None,
) -> ModInspectionReport:
    """Inventory a PAC program.

    Supports both the internal 7-argument dispatch from ``inspect_mod`` and the
    standalone Stage-2 Contract C3 signature:
    ``inspect_pac(text, *, path=None, defines=None, data=None) -> ModInspectionReport``.
    """
    if trace is None:
        target = (
            path
            if path is not None
            and not isinstance(text_or_expanded, Path)
            and ("\n" not in str(text_or_expanded) and ";" not in str(text_or_expanded))
            else text_or_expanded
        )
        raw_src, source, base = _read_source(target)
        if path is not None and source == "<text>":
            resolved = Path(path).expanduser().resolve()
            source = str(resolved)
            base = resolved.parent
        trace = _MacroTrace(source)
        trace.source(source, raw_src)
        expanded, trace = _preprocess_with_provenance(
            raw_src, source=source, base_dir=base, defines=defines
        )
        from ._steady_file import discover

        sidecar = discover(source)
        if sidecar:
            trace.source(str(sidecar[0]), sidecar[1])
        tokenizer = Tokenizer(expanded, strict=True, host_transpose=True)
        tokens = tokenizer.tokenize()
    else:
        expanded = str(text_or_expanded)

    reader = PACParser(tokens, raw_text=expanded, collect_only=True)
    issues: list[ModIssue] = []
    statements: list[ModStatement] = []
    coverage = "complete"
    data_check = "not supplied"
    try:
        reader.collect()
    except (ValueError, DynareParseError, ArithmeticError, RecursionError) as exc:
        token = reader._curr()
        line, col = getattr(exc, "line", token.line), getattr(exc, "col", token.col)
        loc = _span(dict(line=line, col=col, end_line=line, end_col=col + 1), expanded, trace)[0]
        issues.append(
            ModIssue(
                "PAC_INPUT",
                "unsupported",
                str(exc),
                "Use one tagged VAR or trend system and one backward PAC equation.",
                loc,
            )
        )
        coverage = "incomplete"
    records = sorted(reader.source_statements + tokenizer.comments, key=lambda r: (r["line"], r["col"]))
    for record in records:
        loc, excerpt = _span(record, expanded, trace)
        opts = record.get("options", {})
        effective = dict(opts)
        status = "supported"
        if record["category"] == "data source":
            status = "requires caller input" if data is None else "replaced by caller data"
            effective = {"executed": False, "source": "data="}
        elif record["name"] == "pac.estimate.nls":
            effective["optimizer"] = "scipy.optimize.least_squares (trf)"
            if reader.binding:
                effective.update(
                    observed_binding=reader.binding["dataset"],
                    masked_innovation=reader.residual,
                    simulated=False,
                )
        elif record["name"] == "pac.estimate.iterative_ols":
            effective["optimizer"] = "iterative_ols (fixed-point OLS)"
            if reader.binding:
                effective.update(
                    observed_binding=reader.binding["dataset"],
                    masked_innovation=reader.residual,
                    simulated=False,
                )
        statements.append(
            ModStatement(
                len(statements),
                record["name"],
                record["category"],
                status,
                loc,
                excerpt,
                options=opts,
                effective_options=effective,
            )
        )
    if coverage == "complete":
        if reader._curr().type != "EOF":
            token = reader._curr()
            loc = _span(
                dict(
                    line=token.line,
                    col=token.col,
                    end_line=token.line,
                    end_col=token.col + len(str(token.value)),
                ),
                expanded,
                trace,
            )[0]
            issues.append(
                ModIssue(
                    "PAC_SCRIPT",
                    "unsupported",
                    f"Unexecuted script beginning at {token.value!r}. PAC does not run host code, "
                    "generate artificial observations or fit a simulated dataset.",
                    "Use read_pac(path) for the structural solution and .fit(data, initial=...) "
                    "for supplied observations.",
                    loc,
                )
            )
        elif not any(s.category == "command" for s in statements):
            issues.append(
                ModIssue(
                    "PAC_COMMANDS",
                    "unsupported",
                    "No PAC commands were supplied.",
                    "Use read_pac(path) or append pac.initialize and pac.update.expectation.",
                )
            )
        if sidecar:
            issues.append(
                ModIssue(
                    "PAC_SIDECAR",
                    "unsupported",
                    "PAC has no steady-state file hook.",
                    "Supply the calibration in the model file.",
                )
            )
        if reader.fit_options and coverage == "complete":
            from ._pac import _check_data, _requirements

            estimate = next(
                s for s in statements if s.name in {"pac.estimate.nls", "pac.estimate.iterative_ols"}
            )
            required = _requirements(reader)
            if data is None:
                action = "Supply a quarterly DataFrame with data=."
                if reader.binding:
                    action += (
                        f" It replaces {reader.binding['dataset']}. Initial conditions and "
                        "simul_backward_model are never run."
                    )
                issues.append(
                    ModIssue(
                        "DATA_REQUIRED",
                        "requires caller input",
                        required,
                        action,
                        estimate.location,
                        estimate.index,
                    )
                )
            else:
                try:
                    _check_data(reader, data)
                    data_check = "PAC sample checked; least squares not evaluated"
                    if reader.binding:
                        data_check += (
                            f". Observations replace {reader.binding['dataset']}. "
                            f"Masked {reader.residual}. No simulation."
                        )
                except ValueError as exc:
                    data_check = str(exc)
                    issues.append(
                        ModIssue(
                            "DATA_SCHEMA",
                            "requires caller input",
                            data_check,
                            required,
                            estimate.location,
                            estimate.index,
                        )
                    )
        elif data is not None:
            issues.append(
                ModIssue(
                    "PAC_DATA",
                    "unsupported",
                    "PAC initialization takes no data.",
                    "Fit observations with read_pac(path).fit(data, initial=...).",
                )
            )
    report = ModInspectionReport(
        trace.hashes(),
        "pac",
        True,
        coverage,
        dict(
            variables=len(reader.variables),
            shocks=len(reader.shocks),
            parameters=len(reader.parameters),
            equations=len(reader.equations),
        ),
        tuple(statements),
        tuple(issues),
        defines=dict(defines or {}),
        data_check=data_check,
    )
    object.__setattr__(report, "_expanded_source", expanded)
    object.__setattr__(report, "_pac_reader", reader)
    return report
