"""First-order policy commands. Keep validation separate from numerical work."""
from __future__ import annotations

import math

import numpy as np

from ._ast import BinOp, Const, Param, UnaryOp, Var

OSR_DECLARATIONS = {"optim_weights", "osr_params", "osr_params_bounds"}


def _degree(node) -> int:
    """Polynomial degree in endogenous/exogenous variables, 3 for unsupported syntax."""
    if isinstance(node, (Param, Const)):
        return 0
    if isinstance(node, Var):
        return 1
    if isinstance(node, UnaryOp):
        return _degree(node.expr)
    if isinstance(node, BinOp):
        a, b = _degree(node.left), _degree(node.right)
        if node.op in {"+", "-"}:
            return max(a, b)
        if node.op == "*":
            return a + b
        if node.op == "/" and b == 0:
            return a
        if node.op == "^" and node.right == Const(2):
            return 2 * a
    return 3


def validate_policy(parser, records, name, options, variables):
    """Reject ambiguous source order, omitted policy inputs and unsupported economics."""
    commands = [r for r in records if r["category"] == "command"]
    declarations = [r["name"] for r in records if r["category"] == "declaration"]
    if any("var_list" in r.get("options", {}) for r in commands):
        raise ValueError("Select policy outputs after the command, outside the options list.")
    params = set(parser.parameters)
    endo = set(parser.variables)
    if not parser.shocks or not (parser.shocks_config["variances"] or parser.shocks_config["stderrs"]):
        raise ValueError("Specify innovation variances for a policy study.")
    if name == "osr":
        if commands[-1]["name"] != name or any(
            r["name"] not in {"steady", "check", "resid", "model_info", "model_diagnostics", "stoch_simul"}
            for r in commands[:-1]
        ):
            raise ValueError("Use a single final osr, optionally after diagnostics or a baseline stoch_simul.")
        if any("periods" in r.get("options", {}) and r["options"]["periods"] != 0
               or "hp_filter" in r.get("options", {}) for r in commands[:-1]):
            raise ValueError("Use unfiltered analytical moments before osr.")
        if len(parser.variables) != len(parser.equations):
            raise ValueError("Include the rule equation in the OSR model.")
        rules = parser.osr_params
        if (not rules or len(rules) != len(set(rules)) or set(rules) - params
                or set(rules) & parser.steady_state_defs.keys()):
            raise ValueError("osr_params must list distinct, independently calibrated parameters.")
        if not parser.optim_weights or parser.planner_objective is not None:
            raise ValueError("First-order osr needs optim_weights without a planner_objective.")
        if any(declarations.count(key) > 1 for key in OSR_DECLARATIONS):
            raise ValueError("Use one declaration per OSR block.")
        if set(parser.optim_weights) - endo:
            raise ValueError("OSR supports diagonal weights on declared endogenous variables only.")
        bounds = parser.osr_params_bounds
        if set(bounds) - set(rules):
            raise ValueError("Every bounded parameter must be declared in osr_params.")
        for node in [*parser.optim_weights.values(), *(n for row in bounds.values() for n in row)]:
            if _degree(node) or node.parameters() - params or node.parameters() & set(rules):
                raise ValueError("OSR weights and bounds require arithmetic in fixed parameters or numbers.")
        if options["order"] != 1:
            raise ValueError("Only first-order variance minimization is supported by ordered osr.")
        algo = options["opt_algo"]
        if isinstance(algo, bool) or algo not in (None, 1, 7):
            raise ValueError("Use osr with the native default, opt_algo=7 or constrained opt_algo=1.")
        if bounds and algo != 1:
            raise ValueError("Use opt_algo=1 with osr_params_bounds.")
        return

    if commands[0]["name"] != name or any(
            r["name"] != "stoch_simul" or r["options"].get("order") != 1
            for r in commands[1:]):
        raise ValueError("Follow ramsey_model only with first-order stoch_simul(order=1,...) commands.")
    if len(parser.equations) >= len(parser.variables) or variables:
        raise ValueError("Omit policy rule equations and select output variables on stoch_simul.")
    if not parser.is_linear or any(_degree(eq) > 1 for eq in parser.equations):
        raise ValueError("Ordered Ramsey policy requires linear private constraints in model(linear).")
    if parser.steady_state_defs or parser.initval_defs or any(v.startswith("mult_") for v in endo):
        raise ValueError("Use zero-centered deviations without initval, steady_state_model or mult_ names.")
    obj = parser.planner_objective
    if (obj is None or declarations.count("planner_objective") != 1 or _degree(obj) != 2
            or any(v not in endo or t for v, t in obj.variables()) or obj.parameters() - params):
        raise ValueError("Supply one quadratic planner_objective in current endogenous variables.")
    beta = options["planner_discount"]
    if isinstance(beta, str):
        if beta not in params:
            raise ValueError("Reference a declared planner_discount parameter.")
    elif isinstance(beta, bool) or not isinstance(beta, (int, float)) or not 0 < beta <= 1:
        raise ValueError("planner_discount must be in (0,1].")


def solve_ramsey(dag, options):
    """Check the LQ assumptions at the actual calibration and solve with commitment."""
    from .ramsey import ramsey_model

    params = dag.parameter_values
    raw = options["planner_discount"]
    beta = float(params[raw] if isinstance(raw, str) else raw)
    if not 0 < beta <= 1:
        raise ValueError("planner_discount must be in (0,1].")
    zero = dict.fromkeys([*dag.variables, *dag.shocks], 0.0)
    obj = dag.planner_objective
    gradient = [obj.diff(v, 0) for v in dag.variables]
    residual = np.array([expr.eval(zero, params) for expr in [*dag.equations, *gradient]])
    if not np.isfinite(residual).all() or np.max(np.abs(residual)) > 1e-12:
        raise ValueError("Ramsey constraints and objective gradient must vanish at zero.")
    hessian = np.array([[g.diff(v, 0).eval(zero, params) for v in dag.variables] for g in gradient])
    if not np.isfinite(hessian).all() or np.linalg.eigvalsh(hessian)[-1] > 1e-12 or not np.any(hessian):
        raise ValueError("Maximize a nonconstant concave quadratic, such as minus the policy loss.")
    plan = ramsey_model(dag, objective=obj, planner_discount=beta, strict=True)
    linear = plan.augmented_model
    object.__setattr__(linear, "_params", dict(params))
    object.__setattr__(linear, "_ramsey_result", plan)
    return linear


def optimize_rule(local, base, report, options):
    """Resolve weights and bound expressions at current calibration, including overrides."""
    from ._deterministic_execution import _block_parser
    from .policy import osr

    params = base.parameter_values
    dag = base._dag
    weights = dag.evaluate_optim_weights(params)
    if not all(math.isfinite(w) and w >= 0 for w in weights.values()) or not any(weights.values()):
        raise ValueError("Provide finite nonnegative weights, including one strictly positive weight.")
    bounds = {}
    for statement in report.statements:
        if statement.name == "osr_params_bounds" and statement.category == "declaration":
            parser = _block_parser(statement.excerpt, base, {})
            parser._parse_osr_params_bounds_block()
            for key, (a, b) in parser.osr_params_bounds.items():
                low, high = float(a.eval({}, params)), float(b.eval({}, params))
                if not (math.isfinite(low) and math.isfinite(high) and low < high
                        and low <= params[key] <= high):
                    raise ValueError(f"{key}: finite increasing bounds must contain the initial rule.")
                bounds[key] = (low, high)
    constrained = options["opt_algo"] == 1
    result = osr(local, dag.osr_params, weights, bounds=bounds or None,
                 optimizer="SLSQP" if constrained else "Nelder-Mead",
                 options={"ftol": 1e-14} if constrained else None)
    if not result.converged or not np.isfinite([result.loss_initial, result.loss_opt]).all():
        raise RuntimeError(f"OSR failed to find a verified determinate solution: {result.message}")
    if result.loss_opt > result.loss_initial + 1e-12 * max(1., abs(result.loss_initial)):
        raise RuntimeError("OSR increased the loss relative to the initial feasible rule.")
    sim = result.optimal_model.stoch_simul(order=1, irf=int(options["irf"]), ar=int(options["ar"]))
    return result, sim
