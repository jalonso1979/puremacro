"""Command-line entry point for Puremacro dynamic-programming .mod files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .modfile import _read_source, _statements, explain_mod, load_mod, solve_mod
from .model import _METHODS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or solve a PureMacro DP or OLG .mod file.")
    parser.add_argument("file", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate declarations without solving.")
    mode.add_argument("--explain", action="store_true", help="Show decisions, timing, payoff and solver without solving.")
    mode.add_argument("--wrt", metavar="PARAMS", help="Differentiate a stationary policy in comma-separated parameters.")
    parser.add_argument("--equilibrium", type=int, help="Zero-based price-sorted branch for --wrt.")
    parser.add_argument("--method", choices=_METHODS, help="Override the file's solver method.")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="Override a numeric calibration or OLG flag. May be repeated.")
    args = parser.parse_args(argv)
    params: dict[str, float | bool] = {}
    try:
        if args.equilibrium is not None and args.wrt is None:
            raise ValueError("--equilibrium requires --wrt")
        source, label, _ = _read_source(args.file)
        olg = any(stmt.text == "olg" for stmt in _statements(source, label))
        for item in args.param:
            name, value = item.split("=", 1)
            if name in params:
                raise ValueError(f"duplicate parameter override {name!r}")
            params[name] = value == "true" if olg and value in ("true", "false") else float(value)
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
