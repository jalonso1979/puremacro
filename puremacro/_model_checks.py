"""Economic checks on a parsed dynamic model before policy iteration."""

from __future__ import annotations

import numpy as np

from ._quality import Check, _inputs, _report


def diagnose(model, method, parameters, moments):
    spec = model.spec
    checks = []

    def add(code, status, detail):
        checks.append(Check(code, status, detail))

    if model.kind != "dp" and (method is not None or parameters or moments):
        raise ValueError("method and moment design checks require a DP model")
    if model.kind == "dynare":
        from .dsge._preflight import diagnose_dynare

        diagnose_dynare(model, add)
    elif model.kind == "dp":
        from .dp._preflight import diagnose_dp

        diagnose_dp(model, add, method=method)
        if parameters or moments:
            if (
                isinstance(parameters, str)
                or isinstance(moments, str)
                or not parameters
                or not moments
            ):
                raise ValueError("supply sequences of both parameters and moments")
            unknown = (set(parameters) - spec._params.keys()) | (
                set(moments) - spec._aggregates.keys()
            )
            if unknown:
                add("identification", "fail", f"Unknown names: {sorted(unknown)}")
            elif len(set(parameters)) != len(parameters) or len(set(moments)) != len(
                moments
            ):
                add(
                    "identification",
                    "fail",
                    "Each parameter and moment must be distinct",
                )
            elif len(moments) < len(parameters):
                add(
                    "identification",
                    "fail",
                    "Fewer moments than parameters. Add independent targets.",
                )
            else:
                add(
                    "identification",
                    "info",
                    "Order condition met. Check the fitted Jacobian rank.",
                )
    elif model.kind == "olg":
        ages = len(spec.survival)
        add(
            "cohorts",
            "pass",
            f"{ages} ages, retirement eligibility at age {spec.eligibility}",
        )
        if spec.periods < spec.start + ages:
            add(
                "horizon",
                "warning",
                "Extend the path to follow a full cohort after the reform.",
            )
        else:
            add("horizon", "pass", "The path spans a full cohort after the reform.")
    else:
        a = spec.assets
        add(
            "grid",
            "pass",
            f"{len(a)} assets in [{a[0]:g}, {a[-1]:g}], "
            f"{len(spec.efficiency)} income states. Inspect upper mass after solving.",
        )
        if model.kind == "ha":
            floor, ceiling = spec._bounds
            bound = 1 / spec.beta - 1
            add(
                "impatience",
                "fail" if floor >= bound else "warning" if ceiling >= bound else "pass",
                f"Stationary EGM needs r < {bound:.6g}. The search interval is [{floor:g}, {ceiling:g}].",
            )
        else:
            try:
                _, inputs = spec._schedule(1, {}, {})
                env, _ = spec._prices(np.array([list(spec.unknowns.values())]), inputs)
                if spec.beta * (1 + env["r"][0]) >= 1:
                    raise ValueError(
                        "beta*(1+r) must be below one at the stationary guess"
                    )
            except (ValueError, ArithmeticError) as exc:
                add("initial_guess", "fail", f"Inspect the unknowns block. {exc}")
            else:
                add(
                    "initial_guess",
                    "pass",
                    "Positive resources at the debt limit and beta*(1+r) < 1",
                )
            add(
                "accounts",
                "info" if spec._checks else "warning",
                f"{len(spec._checks)} independent checks. Use signed residuals for accounting identities.",
            )
    return _report(f"{model.kind} preflight", checks, _inputs(model))
