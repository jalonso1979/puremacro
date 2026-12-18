"""Regenerate the bilingual tax experiment from the installed PureMacro source.

Run python tools/build_redistribution_lab.py from a development installation.
Use --check to recompute all economies and compare with the shipped data.
"""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path
import re

import numpy as np

from puremacro.dp import load_economy

DEST = Path(__file__).resolve().parents[1] / "docs/assets/redistribution.html"
TEMPLATE = Path(__file__).with_name("redistribution_lab.html")
DATA = r'<script id="solutions" type="application/json">(.+?)</script>'


def solve_scenarios():
    """Compute announcements with the same baseline and three-stage phase-in."""
    model = load_economy(files("puremacro.dp").joinpath("_examples/redistribution.mod"))
    initial_tax = model.inputs["tau"]
    rows = []
    for pct in range(21):
        target = pct / 100
        phase = initial_tax + (target - initial_tax) * 3 / 7
        x = model.transition(
            periods=model.periods, paths={"tau": [initial_tax, phase]}, terminal={"tau": target}
        )
        base = x.initial.levels
        mu = x.initial.distribution
        gains = (mu * x.cev_percent).sum(axis=0) / mu.sum(axis=0)
        winning = float(mu[x.cev_percent > 1.0e-6].sum())
        losing = float(mu[x.cev_percent < -1.0e-6].sum())

        def relative(col):
            return [round(float(v), 7) for v in 100 * (x.path[col].to_numpy() / base[col] - 1.0)]

        result = dict(
            tax=pct,
            welfare=round(x.welfare_percent, 7),
            winners=round(100 * winning, 6),
            losers=round(100 * losing, 6),
            groups=gains.round(7).tolist(),
            capital=relative("K"),
            consumption=relative("C"),
            error=float(max(x.path.market_residual.max(), x.path.check_residual.max())),
            gap=x.terminal_asset_gap,
            tv=x.terminal_total_variation,
        )
        rows.append(result)
        print(pct, result["welfare"], result["winners"], result["error"], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = solve_scenarios()
    template = TEMPLATE.read_text(encoding="utf-8")
    if args.check:
        html = DEST.read_text(encoding="utf-8")
        match = re.search(DATA, html)
        assert match and html == template.replace("@SOLUTIONS@", match[1])
        expected = json.loads(match[1])
        assert len(rows) == len(expected)
        for row, ref in zip(rows, expected):
            assert row.keys() == ref.keys()
            for k in row:
                np.testing.assert_allclose(row[k], ref[k], rtol=1e-5, atol=1e-7, err_msg=k)
    else:
        data = json.dumps(rows, allow_nan=False, separators=(",", ":"))
        DEST.write_text(template.replace("@SOLUTIONS@", data), encoding="utf-8")


if __name__ == "__main__":
    main()
