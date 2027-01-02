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
    if model.kind == "occbin":
        ok = spec.shock in spec.shocks and spec.horizon >= 1 and np.isfinite(spec.shock_size)
        add("constraint", "pass" if ok else "fail", f"One linear constraint {spec.constraint_name} over {spec.horizon} periods.")
        add("surprise", "info", f"Declared first-period surprise {spec.shock} = {spec.shock_size:g}.")
        add("scope", "info", "Run the program to check convergence and binding dates.")
    elif model.kind == "dynare":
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
    elif model.kind in ("two_asset_economy", "lifecycle", "pension_ge"):
        spec._diagnose(add)
    elif model.kind == "risk_ha":
        add("types", "pass", spec.explain())
        add("grid", "pass", f"{len(spec.model.assets)} assets. Inspect the ceiling for each group.")
        add("scope", "info", "Permanent ownership and patience. Independent mean-zero return shocks.")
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
            fit = getattr(spec, "calibration", None)
            if fit is not None:
                add("calibration", "pass" if fit.fitted else "info", fit.summary())
            markets = spec.market_structure()
            matches = ", ".join(
                f"{row.name} (line {row.line}) -> {row.Index}" for row in markets.itertuples()
            )
            add(
                "markets",
                "pass",
                f"Structural rank {markets.attrs['structural_rank']}/{len(spec.unknowns)}. "
                f"{matches}. Numerical rank is checked during the stationary solve.",
            )
            try:
                _, inputs = spec._schedule(1, {}, {})
                env, _ = spec._prices(np.array([list(spec.unknowns.values())]), inputs)
                spec._check_stationary_rate(env["r"][0])
            except (ValueError, ArithmeticError) as exc:
                add("initial_guess", "fail", f"Inspect the unknowns block. {exc}")
            else:
                add(
                    "initial_guess",
                    "pass",
                    "Positive resources at the debt limit and beta*(1+r) < 1",
                )
            if spec.types:
                details = ", ".join(
                    f"{name} (share {w:g}, beta {b:g})" for name, (w, b) in spec.types.items()
                )
                add("types", "info", f"Permanent household types: {details}")
            add(
                "accounts",
                "info" if spec._checks else "warning",
                f"{len(spec._checks)} independent checks. Use signed residuals for accounting identities.",
            )
    return _report(f"{model.kind} preflight", checks, _inputs(model))
