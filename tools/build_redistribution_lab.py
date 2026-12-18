"""Regenerate the bilingual tax experiment from the installed PureMacro source.

Run python tools/build_redistribution_lab.py from a development installation.
Use --check to recompute all economies and compare with the shipped data.
"""

from __future__ import annotations

import argparse
import json
import re
from importlib.resources import files
from pathlib import Path

import numpy as np

from puremacro.dp import load_economy

DEST = Path(__file__).resolve().parents[1] / "docs/assets/redistribution.html"
TEMPLATE = Path(__file__).with_name("redistribution_lab.html")
DATA = r'<script id="solutions" type="application/json">(.+?)</script>'


def _relative(x, col):
    change = 100 * (x.path[col].to_numpy() / x.initial.levels[col] - 1.0)
    return [round(float(v), 7) for v in change]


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
        mu = x.initial.distribution
        gains = (mu * x.cev_percent).sum(axis=0) / mu.sum(axis=0)
        shares = x.welfare_shares()

        result = {
            "tax": pct,
            "welfare": round(x.welfare_percent, 7),
            "winners": round(100 * shares["winners"], 6),
            "losers": round(100 * shares["losers"], 6),
            "unresolved": round(100 * shares["unresolved"], 6),
            "threshold_percent": x.welfare_threshold_percent,
            "groups": gains.round(7).tolist(),
            "capital": _relative(x, "K"),
            "consumption": _relative(x, "C"),
            "error": float(max(x.path.market_residual.max(), x.path.check_residual.max())),
            "gap": x.terminal_asset_gap,
            "tv": x.terminal_total_variation,
        }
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
