"""Run the reviewed first-order course models under Dynare and PureMacro.

From the repository root use PYTHONPATH=. and set DYNARE_MATLAB to the
installed MATLAB directory of Dynare. The --trusted option authorizes host
code. Review all source files before passing it. Outputs go in a new directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from puremacro import load
from puremacro.dsge import run_dynare

STUDIES = (
    "a4_capital_intangible", "a4_home_prod_ces", "a4_rbc_cia", "a4_rbc_miu",
    "b1_cap_adj", "b1_cho_cooley", "b1_home_prod_ces", "b1_inv_adj",
    "b1_labor_hoarding", "b1_soe_ag", "b1_soe_completo", "b1_soe_gov",
    "b1_soe_sgu", "b1_soe_wkcap", "b1_var_util", "merz_andolfatto",
    "neoclasico_prevision_perfecta", "new_keynesian_3eq", "rbc_canonico",
    "rbc_mexico_dual",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted", action="store_true", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--engine", choices=["octave", "matlab"], default="octave")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=False)
    rows = {}
    for case in STUDIES:
        path = Path("curso/modelos") / f"{case}.mod"
        try:
            model = load(path)
            result = run_dynare(path, trusted=args.trusted, engine=args.engine,
                                outdir=args.outdir / case)
            table = result.compare(model)
            rows[case] = dict(sha256=model.source_hashes["model"], dynare=result.dynare_version,
                              engine=result.engine, version=result.version,
                              comparison=json.loads(table.to_json(orient="index", double_precision=15)))
            print(case, table.loc["irfs", "max_abs_error"], flush=True)
        except Exception as exc:
            rows[case] = dict(error=str(exc))
            print(case, exc, flush=True)
        (args.outdir / "comparison.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any("error" in row for row in rows.values()):
        raise SystemExit(1)
    for key in ("steady", "irfs"):
        items = [r["comparison"][key] for r in rows.values()]
        print(key, sum(i["count"] for i in items), max(i["max_abs_error"] for i in items))


if __name__ == "__main__":
    main()
