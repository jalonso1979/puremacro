"""Fixed-calibration, first-order Ramsey program reader. No host evaluation."""
from __future__ import annotations

import math
import re

import numpy as np

from . import _steady_file
from ._ast import BinOp, Call, Const, Param, UnaryOp, Var
from ._mod_text import _preprocess_with_provenance
from ._parser import DynareParseError, Parser, Tokenizer
from .inspection import ModInspectionReport, ModIssue, ModStatement, _read_source, _span
from .model import _evaluate_covariance


_COMMITMENT_DISPLAY_FLAGS = frozenset({
    "nograph", "noprint", "nodisplay", "nomoments", "nofunctions",
    "nocorr", "nodecomposition", "tex",
})
_COMMITMENT_HOST_HEADS = frozenset({
    "if", "for", "while", "switch", "try", "verbatim",
    "figure", "subplot", "plot", "title", "legend", "xlabel", "ylabel",
    "xlim", "ylim", "hold", "box", "grid", "disp", "fprintf", "close", "saveas", "print",
})


class _RamseyParser(Parser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.host_tokens = bytearray(len(self.tokens))

    def _parse_id_list(self):
        # The shared parser allows arbitrary parenthesized metadata. Only
        # accept a literal long_name on this narrower structural route.
        start = self.pos
        names = super()._parse_id_list()
        for i in range(start, self.pos):
            if self.tokens[i].type == "LPAREN":
                key = self.tokens[i+1]
                if (key.type != "IDENT" or key.value != "long_name"
                        or [t.type for t in self.tokens[i+2:i+5]] != ["ASSIGN", "STRING", "RPAREN"]):
                    raise DynareParseError("Use literal long_name metadata", key.line, key.col)
        if not names or set(names).intersection(self.variables + self.shocks + self.parameters):
            raise ValueError("Use nonempty lists of distinct Ramsey declarations")
        return names

    def _parse_ramsey_policy(self, kw="ramsey_policy"):
        self._expect("KEYWORD", kw)
        opts = dict(self.ramsey_policy_options)
        if self._match("LPAREN"):
            seen_here = set()
            while True:
                key = self._expect("IDENT").value
                if key in seen_here:
                    raise ValueError(f"Repeated Ramsey option {key}")
                seen_here.add(key)
                if key == "noprint":
                    opts[key] = True
                else:
                    self._expect("ASSIGN")
                    if key == "instruments":
                        self._expect("LPAREN")
                        instruments = [self._expect("IDENT").value]
                        while self._match("COMMA"):
                            instruments.append(self._expect("IDENT").value)
                        self._expect("RPAREN")
                        opts[key] = tuple(instruments)
                    elif key == "planner_discount":
                        start = self.pos
                        opts[key] = self.parse_expression()
                        self.discount_text = "".join(str(t.value) for t in self.tokens[start:self.pos])
                    elif key == "planner_discount_latex_name":
                        opts[key] = self._expect("TEX").value
                    else:
                        raise ValueError(f"Unsupported Ramsey option {key}")
                if not self._match("COMMA"):
                    break
            self._expect("RPAREN")
        var_list = []
        while self._curr().type in {"IDENT", "KEYWORD"} and self._curr().type != "SEMI":
            var_list.append(str(self._advance().value))
            self._match("COMMA")
        self._expect("SEMI")
        self.ramsey_policy_options.update(opts)
        self.commands.append({"command": "ramsey_model", "options": dict(opts), "variables": var_list})
        if kw == "ramsey_policy":
            st_opts = {"order": 1, "irf": 40, "periods": 0}
            self.commands.append({"command": "stoch_simul", "options": st_opts, "variables": var_list})

    def _parse_stoch_simul(self):
        self._expect("KEYWORD", "stoch_simul")
        opts = {}
        if self._match("LPAREN"):
            while self._curr().type != "RPAREN":
                raw_key = str(self._curr().value)
                if self._curr().type not in {"KEYWORD", "IDENT"}:
                    raise ValueError("Expected stoch_simul option name")
                self._advance()
                key = "tex" if raw_key.lower() == "tex" else raw_key
                if key in opts:
                    raise ValueError(f"Repeated option {raw_key}")
                if key in _COMMITMENT_DISPLAY_FLAGS:
                    if self._match("ASSIGN"):
                        val = self._expect("NUMBER").value
                        if val not in (0, 1):
                            raise ValueError(f"Invalid boolean flag {raw_key}={val}")
                        opts[key] = bool(val)
                    else:
                        opts[key] = True
                elif key == "graph_format":
                    self._expect("ASSIGN")
                    if self._match("LPAREN"):
                        fmts = []
                        while self._curr().type != "RPAREN":
                            self._match("COMMA")
                            fmts.append(str(self._advance().value))
                        self._expect("RPAREN")
                        opts[key] = fmts
                    else:
                        opts[key] = str(self._advance().value)
                elif key in {"order", "periods", "irf", "ar"}:
                    self._expect("ASSIGN")
                    sign = -1 if self._match("MINUS") else 1
                    opts[key] = sign * self._expect("NUMBER").value
                else:
                    raise ValueError(f"Unsupported Ramsey stoch_simul option {raw_key}")
                if not self._match("COMMA"):
                    break
            self._expect("RPAREN")
        outputs = []
        while self._curr().type == "IDENT":
            outputs.append(self._advance().value)
            self._match("COMMA")
        self._expect("SEMI")
        self.commands.append({"command": "stoch_simul", "options": opts, "variables": outputs})

    def _parse_equation_tags(self):
        if not self._match("LBRACKET"):
            return {}
        self._expect("IDENT", "name")
        self._expect("ASSIGN")
        name = self._expect("STRING").value
        self._expect("RBRACKET")
        return {"name": name}

    def _skip_unrecognised_statement(self):
        cur = self._curr()
        if cur.type == "IDENT" and cur.value == "evaluate_planner_objective":
            self._advance()
            self._expect("SEMI")
            self._pending_command = ({}, [])
            return
        if cur.type == "IDENT" and cur.value == "set_param_value" and self._peek_token(1).type == "LPAREN":
            self._advance()
            self._expect("LPAREN")
            pname = str(self._expect("STRING").value)
            self._expect("COMMA")
            expr = self.parse_expression()
            self._expect("RPAREN")
            self._expect("SEMI")
            if not self.commands:
                self.param_assignments[pname] = expr
            self.commands.append({
                "command": "set_param_value",
                "options": {"parameter": pname},
                "variables": [],
                "ast_expr": expr,
            })
            self._pending_command = ({"parameter": pname, "ast_expr": expr}, [])
            return
        # Allow end-balanced host control blocks & MATLAB plotting after policy commands
        if self.commands and (
            (cur.type in {"IDENT", "KEYWORD"} and cur.value in _COMMITMENT_HOST_HEADS)
            or (
                cur.type == "IDENT"
                and cur.value not in self.parameters
                and self._peek_token(1).type in {"DOT", "LBRACKET", "LBRACE"}
            )
            or (
                cur.type == "IDENT"
                and cur.value not in self.parameters
                and self._peek_token(1).type == "ASSIGN"
            )
        ):
            # Only recover if this looks like a host script/workspace assignment, not raw calibration of a declared parameter
            if cur.type == "IDENT" and self._peek_token(1).type == "ASSIGN" and cur.value in self.parameters:
                raise ValueError(f"Complete all declarations and assignments before ramsey_model ({cur.value})")
            from ._inspection_scripts import _script_end

            stop = _script_end(self.tokens, self.pos)
            self.host_tokens[self.pos : stop] = bytes([1]) * (stop - self.pos)
            self._skipped = True
            self.pos = stop
            return
        raise ValueError(f"Unsupported Ramsey statement {cur.value!r}")

    def _parse_assignment_block(self, block_name):
        # Guard against dropped dates, repeated assignments or missing ends.
        start = self.pos
        defs = super()._parse_assignment_block(block_name)
        block = self.tokens[start:self.pos]
        if (block[-2].value != "end" or sum(t.type == "ASSIGN" for t in block) != len(defs)
                or any(block[i-1].type != "IDENT" for i,t in enumerate(block) if t.type == "ASSIGN")):
            raise ValueError(f"Use a closed {block_name} block of unique scalar assignments")
        if block_name == "initval" and self.initval_defs:
            merged = dict(self.initval_defs)
            merged.update(defs)
            return merged
        return defs


def _validate_expression(node):
    if isinstance(node, (Var, Param)):
        return
    if isinstance(node, Const) and math.isfinite(node.value):
        return
    if isinstance(node, Call) and len(node.args) == 1 and node.func.lower() in {
            "exp", "log", "ln", "sqrt", "sin", "cos", "tan"}:
        return _validate_expression(node.args[0])
    if isinstance(node, UnaryOp) and node.op in {"+", "-"}:
        return _validate_expression(node.expr)
    if isinstance(node, BinOp) and node.op in {"+", "-", "*", "/", "^"}:
        _validate_expression(node.left)
        return _validate_expression(node.right)
    raise ValueError(f"Unsupported Ramsey expression {node!r}. Use smooth scalar equations")


def _validate(parser):
    statements = [r for r in parser.source_statements if r["category"] not in {"equation", "empty statement"}]
    declarations = {"var", "varexo", "parameters", "initval", "steady_state_model",
                    "shocks", "model", "planner_objective"}
    seen = set()
    commands = []
    assigned = set()
    for row in statements:
        name = row["name"]
        cat = row["category"]
        if cat == "external/script statement":
            if not commands:
                raise ValueError(f"Unsupported Ramsey statement {name!r}")
            continue
        if cat == "command":
            if name == "set_param_value":
                pname = row.get("options", {}).get("parameter", "")
                ast_expr = row.get("options", {}).get("ast_expr") or next(
                    (c.get("ast_expr") for c in parser.commands if c.get("command") == "set_param_value" and c.get("options", {}).get("parameter") == pname),
                    None,
                )
                if pname not in parser.parameters:
                    raise ValueError(f"Unknown parameter {pname!r} in set_param_value")
                if ast_expr is not None:
                    _validate_expression(ast_expr)
                    if ast_expr.variables() or ast_expr.parameters() - set(parser.parameters):
                        raise ValueError(f"Invalid expression in set_param_value({pname!r})")
                assigned.add(pname)
                if commands:
                    commands.append(name)
                continue
            commands.append(name)
        elif commands:
            if cat == "declaration" and name == "initval":
                continue
            raise ValueError("Complete all declarations and assignments before ramsey_model")
        elif cat == "calibration assignment":
            if name not in parser.parameters or name in assigned:
                raise ValueError(f"Unknown or repeated calibration {name!r}")
            assigned.add(name)
        elif cat != "declaration" or name not in declarations:
            raise ValueError(f"Unsupported Ramsey statement {name!r}")
        elif name in seen and name not in {"var", "parameters", "varexo", "initval"}:
            raise ValueError(f"Repeated declaration {name!r}")
        seen.add(name)

    # Validate sequence of policy commands: starts with ramsey_model -> stoch_simul [-> evaluate_planner_objective],
    # optionally followed by (set_param_value+ -> [ramsey_model ->] stoch_simul [-> evaluate_planner_objective])*
    if not commands or commands[0] != "ramsey_model" or parser.planner_objective is None:
        raise ValueError("Expected planner_objective, ramsey_model and one first-order stoch_simul")
    idx_c = 0
    saw_stoch = False
    while idx_c < len(commands):
        if idx_c == 0:
            idx_c += 1
            if idx_c >= len(commands) or commands[idx_c] != "stoch_simul":
                raise ValueError("Expected planner_objective, ramsey_model and one first-order stoch_simul")
            idx_c += 1
            saw_stoch = True
            if idx_c < len(commands) and commands[idx_c] == "evaluate_planner_objective":
                idx_c += 1
        else:
            if commands[idx_c] != "set_param_value":
                raise ValueError("Expected planner_objective, ramsey_model and one first-order stoch_simul")
            while idx_c < len(commands) and commands[idx_c] == "set_param_value":
                idx_c += 1
            if idx_c < len(commands) and commands[idx_c] == "ramsey_model":
                idx_c += 1
            if idx_c < len(commands) and commands[idx_c] == "stoch_simul":
                idx_c += 1
                if idx_c < len(commands) and commands[idx_c] == "evaluate_planner_objective":
                    idx_c += 1
    if not saw_stoch:
        raise ValueError("Expected planner_objective, ramsey_model and one first-order stoch_simul")
    if any(t.type == "KEYWORD" and t.value in {"var", "varexo", "parameters"}
           and parser.tokens[i+1].type == "LPAREN" for i,t in enumerate(parser.tokens)):
        raise ValueError("Use untransformed Ramsey declarations")
    if parser.is_linear:
        from ._ordered_policy import _degree
        if any(_degree(eq) > 1 for eq in parser.equations):
            raise ValueError("Use model without the linear flag for nonlinear constraints")
    if parser.local_var_defs:
        raise ValueError("Use inline private constraints and optional name tags")
    names = set(parser.variables)
    params = set(parser.parameters)
    shocks = set(parser.shocks)
    if any(n.startswith("MULT_") for n in names | params | shocks):
        raise ValueError("MULT_ names are reserved for Ramsey multipliers")
    instruments = parser.ramsey_policy_options.get("instruments", ())
    if (not instruments or len(set(instruments)) != len(instruments) or set(instruments)-names
            or len(parser.equations) + len(instruments) != len(names)):
        raise ValueError("Specify one distinct endogenous instrument per omitted policy equation")
    if not parser.equations or len(names) > 256:
        raise ValueError("Expected private constraints with at most 256 declared variables")
    for row in [parser.planner_objective, *parser.equations]:
        _validate_expression(row)
        if row.parameters() - params:
            raise ValueError(f"Undeclared Ramsey parameters: {sorted(row.parameters()-params)}")
        if any(v not in names | shocks or abs(t) > 1 or v in shocks and t
               for v, t in row.variables()):
            raise ValueError("Use at most one lead and lag, and current declared shocks")
    if any(t or v not in names for v,t in parser.planner_objective.variables()):
        raise ValueError("The planner objective must depend only on current endogenous variables")
    if (not parser.shocks or parser.shocks_config.get("type") or parser.shocks_config["anticipated"]
            or not parser.has_shocks_block):
        raise ValueError("Specify stochastic innovation variances in one shocks block")
    cfg = parser.shocks_config
    if set(cfg["variances"]) | set(cfg["stderrs"]) != shocks:
        raise ValueError("Specify the variance of every declared innovation")
    for key in ("variances", "stderrs", "covariances", "correlations"):
        for target, expr in cfg[key].items():
            pair = (target,) if isinstance(target, str) else target
            if len(set(pair)) != len(pair) or set(pair) - shocks:
                raise ValueError(f"Invalid shock declaration {target!r}")
            _validate_expression(expr)
            if expr.variables() or expr.parameters() - params:
                raise ValueError("Ramsey shock moments require declared parameters or constants")
    discount = parser.ramsey_policy_options.get("planner_discount")
    if discount is None:
        raise ValueError("Specify planner_discount")
    _validate_expression(discount)
    if (discount.variables() or discount.parameters() - params
            or isinstance(discount, Const) and not 0 < discount.value < 1):
        raise ValueError("Specify a scalar planner_discount strictly between zero and one")
    for name, expr in parser.param_assignments.items():
        _validate_expression(expr)
        if expr.variables() or expr.parameters() - params:
            raise ValueError(f"Unknown input in Ramsey calibration {name}")
    stoch_cmds = [c for c in parser.commands if c["command"] == "stoch_simul"]
    allowed_stoch_opts = {"irf", "order", "periods", "ar", "graph_format"} | _COMMITMENT_DISPLAY_FLAGS
    for command in stoch_cmds:
        c_opts = command["options"]
        ord_val = c_opts.get("order", 1)
        if (isinstance(ord_val, bool) or ord_val != 1
                or set(c_opts) - allowed_stoch_opts):
            raise ValueError("Ramsey theory requires stoch_simul(order=1) with standard impulse responses")
        c_outputs = command["variables"] or parser.variables
        if len(set(c_outputs)) != len(c_outputs) or set(c_outputs) - names:
            raise ValueError("Select distinct, declared endogenous variables for impulse responses")
        for label, value in (("periods", c_opts.get("periods", 0)), ("irf", c_opts.get("irf", 40))):
            if type(value) is not int or value < 0:
                raise ValueError(f"{label} must be a nonnegative integer")
        if max(1, c_opts.get("irf", 40)) * len(names) * len(shocks) > 2_000_000:
            raise ValueError("Too many requested Ramsey responses")
    command = stoch_cmds[0]
    opts = dict(command["options"])
    opts.setdefault("order", 1)
    outputs = command["variables"] or parser.variables
    if len({f"{v}_{e}" for v in names for e in shocks}) != len(names)*len(shocks):
        raise ValueError("Ambiguous variable_shock response identifiers")
    return instruments, tuple(outputs), opts


def _sidecar_equations(sidecar, parser):
    """Recognize literal parameter/instrument transfers around a scalar block."""
    path, text = sidecar
    if parser.steady_state_defs or _steady_file._RESERVED.intersection(parser.variables + parser.parameters):
        raise ValueError("Conflicting external steady state or reserved metadata name")
    lines = list(_steady_file._lines(text))

    def consume(pattern, tail=False):
        part = slice(-len(pattern), None) if tail else slice(len(pattern))
        if list(map(_steady_file._compact, lines[part])) != list(map(_steady_file._compact, pattern)):
            raise ValueError(f"Unsupported conditional steady-state metadata at {pattern[0]!r}")
        del lines[part]

    consume([f"function[ys,params,check]={path.stem}(ys,exo,M_,options_)"])
    while lines and (m := re.fullmatch(r"([a-zA-Z]\w*)\s*=\s*NaN;", lines[0])) and m[1] in parser.parameters:
        lines.pop(0)
    consume([*_steady_file._BIND[:-1],
        "for ii = 1:size(options_.instruments,1)",
        "eval([options_.instruments{ii} ' = ys(strmatch(options_.instruments{ii},M_.endo_names,''exact'')) ;']);",
        "end", "check=0;"])
    consume([*_steady_file._UPDATE, *_steady_file._EXPORT], tail=True)
    defs = {}
    for line in lines:
        match = re.fullmatch(r"([a-zA-Z]\w*)\s*=\s*(.+);", line)
        if not match or match[1] in defs:
            raise ValueError(f"Unsupported conditional steady-state statement: {line!r}")
        defs[match[1]] = _steady_file._scalar(match[2])
    return defs


def _initial_expressions(parser, instruments, sidecar):
    defs = _sidecar_equations(sidecar, parser) if sidecar else parser.steady_state_defs
    if defs and set(defs) != set(parser.variables) - set(instruments):
        raise ValueError("Conditional steady state must assign all non-instrument variables exactly once")
    if set(parser.initval_defs) - (set(instruments) if defs else set(parser.variables)):
        raise ValueError("Use initval to supply the instrument guesses for conditional steady states")
    ordered = [*parser.initval_defs.items(), *defs.items()]
    available = set(parser.parameters)
    for name, expr in ordered:
        _validate_expression(expr)
        if any(t for v,t in expr.variables()) or (expr.parameters() | {v for v,t in expr.variables()}) - available:
            raise ValueError(f"Unknown, dated or forward reference in steady-state guess {name}")
        available.add(name)
    return ordered


def _initial(parser, params, ordered):
    levels = {}
    for name, expr in ordered:
        levels[name] = float(expr.eval(levels, {**params, **levels}))
    return np.array([levels.get(name, 0.) for name in parser.variables])


def _scalar(expr, params):
    _validate_expression(expr)
    if expr.variables() or expr.parameters() - params.keys():
        raise ValueError("Expected a scalar in previously assigned parameters")
    value = float(expr.eval({}, params))
    if not math.isfinite(value):
        raise ValueError("Nonfinite Ramsey calibration")
    return value


def _factor(parser, params):
    cfg = parser.shocks_config
    for key in ("stderrs", "variances", "covariances", "correlations"):
        for target, expr in cfg[key].items():
            value = _scalar(expr, params)
            if (key == "stderrs" and value < 0) or (key == "correlations" and abs(value) > 1):
                raise ValueError(f"Invalid shock moment {target!r}")
    covariance = _evaluate_covariance(cfg, parser.shocks, params)
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Ramsey shocks must have a positive definite covariance") from exc


def is_commitment(tokens):
    """Leave the existing linear-quadratic policy route intact."""
    for i, token in enumerate(tokens[:-1]):
        if i and tokens[i-1].type != "SEMI":
            continue
        if token.type != "KEYWORD" or token.value not in {"stoch_simul", "ramsey_model", "ramsey_policy"}:
            continue
        if token.value == "stoch_simul":
            return False
        if token.value == "ramsey_policy":
            return any(t.type == "KEYWORD" and t.value == "model" and tokens[j+1].type == "SEMI"
                       for j, t in enumerate(tokens[:i]))
        if tokens[i+1].type != "LPAREN":
            return False
        for option in tokens[i+2:]:
            if option.type == "SEMI":
                return False
            if option.type == "IDENT" and option.value == "instruments":
                return (any(t.type == "KEYWORD" and t.value == "model" and tokens[j+1].type == "SEMI"
                            for j, t in enumerate(tokens[:i]))
                        or any(t.type == "IDENT" and t.value == "evaluate_planner_objective"
                               and tokens[j-1].type == "SEMI" for j, t in enumerate(tokens) if j))
    return False


def _after_objective(tokens):
    # The estimation switch in the NK example appends a sample export and
    # estimation. Only the explicit theoretical route may omit that suffix.
    for i in range(3, len(tokens)-1):
        if (tokens[i].type == "IDENT" and tokens[i].value == "datatomfile"
                and tokens[i+1].type == "LPAREN" and tokens[i-1].type == "SEMI"
                and tokens[i-2].type == "IDENT" and tokens[i-2].value == "evaluate_planner_objective"
                and tokens[i-3].type == "SEMI"):
            return i
    return None


def inspect_commitment(expanded, trace, tokenizer, tokens, defines, data, sidecar):
    """Describe the original commands without calibrating or running them."""
    tail = _after_objective(tokens)
    prefix = tokens if tail is None else [*tokens[:tail], tokens[-1]]
    parser = _RamseyParser(prefix, raw_text=expanded, collect_only=True)
    statements, issues = [], []
    coverage = "complete"
    try:
        parser.parse()
        instruments, outputs, opts = _validate(parser)
        initial = _initial_expressions(parser, instruments, sidecar)
    except (DynareParseError, ArithmeticError, TypeError, ValueError, RecursionError) as exc:
        token = parser._curr()
        row = next((r for r in reversed(parser.source_statements)
                    if r["name"] == "ramsey_model"), None)
        if token.type == "EOF" and row:
            if any(key in str(exc) for key in ("stoch_simul", "irf", "periods", "responses")):
                row = next((r for r in parser.source_statements if r["name"] == "stoch_simul"), row)
            loc = _span(row, expanded, trace)[0]
        else:
            line, col = getattr(exc, "line", token.line), getattr(exc, "col", token.col)
            loc = _span(dict(line=line, col=col, end_line=line, end_col=col+1), expanded, trace)[0]
        issues.append(ModIssue("COMMITMENT_INPUT", "unsupported", str(exc),
            "Use one instrument per free equation and a single first-order stoch_simul.", loc))
        coverage = "incomplete"

    records = sorted(parser.source_statements + tokenizer.comments,
                     key=lambda r: (r["line"], r["col"], -r["end_line"], -r["end_col"]))
    for record in records:
        loc, excerpt = _span(record, expanded, trace)
        name = record["name"]
        raw_opts = dict(record.get("options", {}))
        ast_expr = record.get("ast_expr") or raw_opts.pop("ast_expr", None)
        options = dict(raw_opts)
        if name == "ramsey_model" and "planner_discount" in options:
            expr = options["planner_discount"]
            options["planner_discount"] = expr.value if isinstance(expr, Const) else getattr(parser, "discount_text", str(expr))
        status, effective = "supported", dict(options)
        if record["category"] == "external/script statement":
            status = "unsupported"
            issues.append(ModIssue(
                "HOST_SCRIPT",
                status,
                "Host-language syntax after Ramsey commands. Inspection resumed with complete coverage.",
                "Move post-processing host scripts or figures into Python.",
                loc,
                len(statements),
            ))
        elif record["category"] == "command" and name == "stoch_simul":
            effective = {"periods": 0, "irf": 40, **options}
            if effective["periods"]:
                status = "unsupported"
                issues.append(ModIssue("COMMITMENT_SAMPLE", status,
                    f"stoch_simul requests {effective['periods']} simulated periods.",
                    "Use pm.dynare.theoretical(path) for analytical moments, responses and "
                    "declared welfare commands without sample generation.", loc, len(statements)))
        stmt = ModStatement(len(statements), name, record["category"], status, loc,
            excerpt, options=options, variables=tuple(record.get("variables", ())),
            effective_options=effective)
        if ast_expr is not None:
            object.__setattr__(stmt, "_ast_expr", ast_expr)
        statements.append(stmt)

    if tail is not None:
        first, end = tokens[tail], tokens[-1]
        loc, excerpt = _span(dict(line=first.line, col=first.col, end_line=end.line,
                                  end_col=end.col), expanded, trace)
        issues.append(ModIssue("COMMITMENT_TAIL", "unsupported",
            "Sample export and all following statements are outside the commitment solver.",
            "Use pm.dynare.theoretical(path) to stop after evaluate_planner_objective.",
            loc, len(statements)))
        statements.append(ModStatement(len(statements), "datatomfile", "external/script statement",
                                       "unsupported", loc, excerpt))
        coverage = "incomplete"
    if data is not None:
        issues.append(ModIssue("COMMITMENT_DATA", "unsupported",
            "No observed-data estimation is supported under commitment.",
            "Omit data= when requesting the analytical solution."))
    report = ModInspectionReport(
        trace.hashes(),
        "commitment", True, coverage, dict(variables=len(parser.variables), shocks=len(parser.shocks),
            parameters=len(parser.parameters), equations=len(parser.equations)),
        tuple(statements), tuple(issues), defines=dict(defines or {}))
    object.__setattr__(report, "_expanded_source", expanded)
    if not any(i.code == "COMMITMENT_INPUT" for i in issues):
        object.__setattr__(report, "_commitment_inputs", (parser, initial, instruments, outputs, opts))
    return report


def inspect_source(path, defines):
    text, source, root = _read_source(path)
    expanded, trace = _preprocess_with_provenance(text, source=source, base_dir=root, defines=defines)
    sidecar = _steady_file.discover(source)
    if sidecar:
        trace.source(str(sidecar[0]), sidecar[1])
    tokenizer = Tokenizer(expanded, strict=True, host_transpose=True)
    return inspect_commitment(expanded, trace, tokenizer, tokenizer.tokenize(), defines, None, sidecar)


def read_inputs(report, params):
    parser, initial, instruments, requested, opts = report._commitment_inputs
    try:
        values = {}
        overrides = {name: float(val) for name, val in (params or {}).items()}
        if set(overrides) - set(parser.parameters) or not np.isfinite(list(overrides.values())).all():
            raise ValueError("Override finite declared Ramsey parameters only")
        for name, expr in parser.param_assignments.items():
            _validate_expression(expr)
            values[name] = overrides[name] if name in overrides else _scalar(expr, values)
        values.update(overrides)
        if values.keys() != set(parser.parameters):
            raise ValueError("Supply values for all Ramsey parameters")
        discount = parser.ramsey_policy_options.get("planner_discount")
        if discount is None or not 0 < (beta := _scalar(discount, values)) < 1:
            raise ValueError("Specify planner_discount strictly between zero and one")
        start = _initial(parser, values, initial)
        factor = _factor(parser, values)
    except (DynareParseError, ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Ramsey model: {exc}") from exc
    return parser, values, beta, start, factor, instruments, requested, opts, report.source_hashes
