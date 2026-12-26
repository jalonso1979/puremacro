"""Conservative algebraic symmetry checks for the IRF minimum-distance estimator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._ast import BinOp, Call, Const, Param, UnaryOp, Var
from ._ordered_sampling import _convergence, _summaries


def _symmetric_pairs(dag, names):
    """Find disjoint pairs entering solely via symmetric sums and products.

    Inspect the inlined expressions, including initial/steady-state inputs.
    A naked use anywhere disqualifies the pair. No name or near-equality
    heuristic can establish a permutation symmetry. Failure to find a pair
    does not establish global identification.
    """
    if dag is None:
        return []
    eligible = set(names)
    partners: dict[str, set[str]] = {k: set() for k in names}
    pending = [*dag.equations, *(dag.steady_state_model or {}).values(),
               *(dag.initval or {}).values()]
    seen = set()
    while pending:
        expr = pending.pop()
        if id(expr) in seen:
            continue
        seen.add(id(expr))
        if isinstance(expr, Param):
            eligible.discard(expr.name)
        elif isinstance(expr, BinOp):
            left, right = expr.left, expr.right
            # (-a)*b and a*(-b) are both invariant under exchange.
            if expr.op == "*":
                if isinstance(left, UnaryOp) and left.op == "-":
                    left = left.expr
                if isinstance(right, UnaryOp) and right.op == "-":
                    right = right.expr
            if (expr.op in {"+", "*"} and isinstance(left, Param) and isinstance(right, Param)
                    and left.name != right.name):
                if left.name in partners:
                    partners[left.name].add(right.name)
                if right.name in partners:
                    partners[right.name].add(left.name)
            else:
                pending.extend([expr.left, expr.right])
        elif isinstance(expr, UnaryOp):
            pending.append(expr.expr)
        elif isinstance(expr, Call):
            pending.extend(expr.args)
        elif not isinstance(expr, (Const, Var)):
            return []
    pairs = []
    for key in names:
        if key not in eligible or len(partners[key]) != 1:
            continue
        other, = partners[key]
        if other in eligible and partners[other] == {key}:
            pairs.append((key, other))
            eligible.discard(other)
    return pairs


def _exchange_diagnostics(base, specs, point, responses, targets, posterior, sensitivity):
    """Report label-invariant estimates alongside the original command result."""
    names = list(specs.names())
    by_name = {s.name: s for s in specs}
    draws = posterior.get("posterior_draws")
    chains = posterior.get("chain_diagnostics")
    restrictions = []
    if sensitivity["status"] == "weak":
        restrictions.append("Nearly collinear weighted response sensitivities")
    report = dict(sensitivity=sensitivity, exchangeable_pairs=[], global_identification="untested")
    pairs = []
    for a, b in _symmetric_pairs(getattr(base, "_dag", None), names):
        x, y = by_name[a], by_name[b]
        # Different bounds may deliberately identify an ordering.
        if (x.lb, x.ub) != (y.lb, y.ub):
            continue
        i, j = names.index(a), names.index(b)
        swapped = point.copy()
        swapped[[i, j]] = swapped[[j, i]]
        alternate = responses(swapped)
        if not np.allclose(alternate, targets.model, rtol=1e-9, atol=1e-11):
            raise RuntimeError("algebraic exchange disagrees with the evaluated model response")
        equal = x.prior is None or (x.prior.mean, x.prior.std) == (y.prior.mean, y.prior.std)
        pair = dict(parameters=[a, b], same_prior=equal,
                    maximum_swap_error=float(np.max(np.abs(alternate - targets.model.to_numpy()))))
        report["exchangeable_pairs"].append(pair)
        pairs.append((a, b, pair))
    if pairs:
        report["global_identification"] = "label_ambiguity"
    if draws is not None and pairs:
        # The diagnostics below preserve iteration and chain. Sorting draws
        # here neither moves nor duplicates a single sampler transition.
        invariant = draws.drop(columns=[n for a, b, _ in pairs for n in (a, b)]).copy()
        ordered_point = point.copy()
        count = len(chains)
        for a, b, pair in pairs:
            prefix = "" if len(names) == 2 else f"{a},{b}:"
            first = draws[a].to_numpy()
            second = draws[b].to_numpy()
            smaller, larger = np.minimum(first, second), np.maximum(first, second)
            invariant[prefix + "smaller"] = smaller
            invariant[prefix + "larger"] = larger
            invariant[prefix + "sum"] = first + second
            invariant[prefix + "negative_product"] = -first * second
            order = np.sign(first - second).reshape(count, -1)
            chains[prefix + "first_larger_share"] = (order > 0).mean(axis=1)
            chains[prefix + "label_changes"] = [
                int(np.count_nonzero(np.diff(s[s != 0]))) for s in order
            ]
            ordered_point[names.index(a)] = larger.mean()
            ordered_point[names.index(b)] = smaller.mean()
            if pair["same_prior"]:
                # Conditional on an unordered pair, both labelings have
                # probability 1/2. Average analytically, without pretending
                # the two assignments are independent draws.
                pair["symmetry_averaged_mean_per_label"] = float(((first + second) / 2).mean())
        posterior["invariant_draws"] = invariant
        posterior["invariant_summary"] = _summaries(
            invariant.to_numpy().reshape(count, -1, len(invariant.columns)), invariant.columns,
        )
        posterior["invariant_convergence"] = _convergence(
            posterior["invariant_summary"], chains, restrictions,
        )
        targets["model_at_ordered_means"] = responses(ordered_point)
        diff = targets.model_at_ordered_means - targets.empirical
        report["ordered_means"] = dict(zip(names, map(float, ordered_point)))
        report["ordered_mean_sse"] = float(np.sum(targets.weight.to_numpy() * diff.to_numpy()**2))
        if not np.isfinite(report["ordered_mean_sse"]):
            raise ValueError("nonfinite weighted criterion at ordered means")
        restrictions.append("The data do not identify the parameter labels")
    posterior["identification"] = report
    posterior["convergence"] = _convergence(
        posterior.get("posterior_summary", pd.DataFrame()), chains if draws is not None else (),
        restrictions,
    )
