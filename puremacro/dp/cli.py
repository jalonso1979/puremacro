"""Command-line entry point for Puremacro dynamic-programming .mod files."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .modfile import _read_source, _statements, explain_mod, load_mod, solve_mod
from .model import _METHODS


def _fit_json(fit) -> str:
    """Strict JSON. An infinite condition number has no finite representation."""
    return json.dumps({
        "method": fit.method,
        "params": fit.params.to_dict(),
        "moments": fit.moments.to_dict(orient="index"),
        "objective": fit.objective,
        "n_evals": fit.n_evals,
        "equilibrium": fit.equilibrium,
        "rank": fit.rank,
        "n_parameters": len(fit.params),
        "full_rank": fit.rank == len(fit.params),
        "condition_number": fit.condition_number if math.isfinite(fit.condition_number) else None,
        "singular_values": fit.singular_values.tolist(),
        "active_bounds": fit.active_bounds,
        "stderr": None if fit.stderr is None else fit.stderr.to_dict(),
        "j_stat": fit.j_stat,
        "j_pvalue": fit.j_pvalue,
        "diagnostics": fit.diagnostics,
    }, allow_nan=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check, solve or estimate a PureMacro DP, HA or OLG model.")
    parser.add_argument("file", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate declarations without solving.")
    mode.add_argument("--explain", action="store_true", help="Show decisions, timing, payoff and solver without solving.")
    mode.add_argument("--wrt", metavar="PARAMS", help="Differentiate a stationary policy in comma-separated parameters.")
    mode.add_argument("--fit", type=Path, metavar="FILE", help="JSON with moment targets and parameter bounds.")
    parser.add_argument("--require-identified", action="store_true",
                        help="With --fit, exit 2 if the moment Jacobian lacks full column rank.")
    parser.add_argument("--format", choices=("text", "json"), help="Output format for --fit (default text).")
    parser.add_argument("--equilibrium", type=int, help="Zero-based price-sorted branch for --wrt or --fit.")
    parser.add_argument("--method", choices=_METHODS, help="Override the file's solver method.")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="Override a numeric calibration or OLG flag. May be repeated.")
    args = parser.parse_args(argv)
    params: dict[str, float | bool] = {}
    try:
        if args.fit is None and (args.require_identified or args.format is not None):
            raise ValueError("--require-identified and --format apply only to --fit")
        if args.equilibrium is not None and args.wrt is None and args.fit is None:
            raise ValueError("--equilibrium requires --wrt or --fit")
        source, label, _ = _read_source(args.file)
        commands = {stmt.text for stmt in _statements(source, label)}
        olg = "olg" in commands
        ha = "household" in commands
        coupled_file = "unknowns" in commands
        for item in args.param:
            name, value = item.split("=", 1)
            if name in params:
                raise ValueError(f"duplicate parameter override {name!r}")
            params[name] = value == "true" if olg and value in ("true", "false") else float(value)
        if args.fit is not None:
            from .estimation import estimate_mod
            if olg or ha or coupled_file or args.method:
                raise ValueError("--fit requires a stationary Bellman file with its own solver")
            design = json.loads(args.fit.read_text(encoding="utf-8"))
            allowed = {"targets", "bounds", "start", "weight", "covariance", "max_evals"}
            if (not isinstance(design, dict) or set(design) - allowed
                    or not all(isinstance(design.get(k), dict) for k in ("targets", "bounds"))):
                raise ValueError("provide a JSON object with targets, bounds and optional start, "
                                 "weight, covariance or max_evals")
            fit = estimate_mod(args.file, params=params, equilibrium=args.equilibrium, **design)
            print(_fit_json(fit) if args.format == "json" else fit.summary())
            return 2 if args.require_identified and fit.rank < len(fit.params) else 0
        if coupled_file:
            from ._economy_spec import read_economy
            if args.method or args.wrt is not None:
                raise ValueError("coupled markets use EGM. Omit --method and --wrt.")
            coupled = read_economy(args.file, params, validate_only=args.check or args.explain)
            if args.check:
                print("Validated the household and aggregate equations without solving.")
            elif args.explain:
                print(coupled.explain())
                if "targets" in commands:
                    print("Calibration targets declared. Prices and parameters are starting values.")
            else:
                if coupled.calibration is not None:
                    print(coupled.calibration.summary())
                print(coupled.solve().summary())
            return 0
        if ha:
            from .ha import load_ha
            if args.method or args.wrt is not None:
                raise ValueError("HA uses a dedicated solver. Omit --method and --wrt.")
            economy_ha = load_ha(args.file, params=params)
            if args.check:
                print("Validated HA declarations. No numerical solve was performed.")
            elif args.explain:
                print(economy_ha.explain())
            else:
                print(economy_ha.solve().summary())
            return 0
        if olg:
            from .olg import load_olg
            if args.method or args.wrt is not None:
                raise ValueError("OLG has a dedicated transition solver. Omit --method and --wrt.")
            economy = load_olg(source, params=params)
            if args.check:
                print("Validated OLG declarations. No numerical solve was performed.")
            elif args.explain:
                print(f"OLG with {len(economy.efficiency)} ages and {economy.prices} prices\n"
                      f"Choices: savings and irreversible retirement from age {economy.eligibility}\n"
                      f"Pension rate {economy.pension:g} -> {economy.new_pension:g} at date {economy.start}\n"
                      f"Protect existing retirees: {economy.protect}")
            else:
                print(economy.solve().summary())
            return 0
        if args.wrt is not None:
            from .sensitivity import differentiate_mod
            if args.method:
                raise ValueError("use the solver declared in the file with --wrt")
            derivative = differentiate_mod(source, wrt=[n.strip() for n in args.wrt.split(",")],
                                           params=params, equilibrium=args.equilibrium)
            print(derivative.jacobian.to_string())
            print(f"Condition number {derivative.condition_number:.6g}, residual {derivative.residual:.6g}")
            return 0
        if args.explain:
            if args.method:
                raise ValueError("--method applies to a solve; omit it with --explain")
            print(explain_mod(args.file, params=params))
        elif args.check:
            if args.method:
                raise ValueError("--method applies to a solve; omit it with --check")
            model = load_mod(args.file, params=params)
            print(f"Validated declarations: {model!r}\nNo numerical solve was performed.")
        else:
            options = {"method": args.method} if args.method else {}
            result = solve_mod(args.file, params=params, **options)
            print(result.summary())
    except (ValueError, OSError, RuntimeError, TypeError, NotImplementedError) as exc:
        print(f"puremacro-dp: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
