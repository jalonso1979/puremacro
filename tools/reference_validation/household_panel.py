"""Rebuild the 2007–09 SCF family panel aggregates from official archives.

python tools/reference_validation/household_panel.py --raw RAW_DIRECTORY

See puremacro/models/_observed/card_panel_sources.json for the five URLs.
Use --out to write a verified aggregate copy. --record requires --out and
still authenticates every input. No microdata or reconstructed IDs are saved.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

PACKAGED = Path(__file__).resolve().parents[2] / "puremacro/models/_observed"
RECEIPT = "card_panel_sources.json"
ROOT = "https://www.federalreserve.gov/econres/"
SHA = {
    "scf2009ps.zip": "0a11df19c2747f2b10ceb7f18f53e701f2eff21483c068cdd6c972670214ee00",
    "scf2009prw1s.zip": "a02be2f04630e8f2f16647cc984ab424b94ab3616aed0ef3633ec6aadd507120",
    "codebk2009p.txt": "f6e724a114d0315d09e3296ffeff295fde118817fd96b9449939cca5dddc8711",
    "codebk2007.txt": "38af0fcb3a316936581673a58311c89bcf35b26f51ef8e233d1db1042acee3a8",
    "createpanel.zip": "b73eb49626a52bd24efaf9181fc9853ab28def1e7535bb70fbb77341c38d5326",
}
STATES = ("no_card", "zero_charges", "positive")
N = 3857


def _stata(data, name, cols=None):
    with ZipFile(io.BytesIO(data)) as z, z.open(name) as stream:
        return pd.read_stata(stream, columns=cols, convert_categoricals=False)


def _select(frame):
    f = frame.sort_values("Y1")
    families = np.unique(f.YY1)
    if (len(families) != N or not np.array_equal(f.YY1, np.repeat(families, 5))
            or not np.array_equal(f.Y1, f.YY1.astype("int64") * 10 + np.tile(np.arange(1, 6), N))):
        raise ValueError("expected five linked records per public panel family")
    weights = f.P42001.to_numpy(dtype=float).reshape(N, 5)
    if not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("invalid panel weight")
    mask = np.ones(N, dtype=bool)
    stages = []

    def require(stage, good, items):
        before = int(mask.sum())
        mask[:] &= np.asarray(good, dtype=bool).reshape(N, 5).all(axis=1)
        flagged = before - int(mask.sum())
        # Require the same public amount in all five records, even with flag zero.
        stable = int(mask.sum())
        for var in items:
            values = f[var].to_numpy(dtype=float).reshape(N, 5)
            mask[:] &= np.isfinite(values).all(axis=1) & (values == values[:, :1]).all(axis=1)
        stages.append(dict(stage=stage, invalid_or_flagged=flagged,
                           inconsistent=stable-int(mask.sum()), retained=int(mask.sum()),
                           weight_share=round(float((weights[mask].sum(0)/weights.sum(0)).mean()), 12)))

    def screen(stage, wave, status, count, amount):
        tag = "J" if wave == "X" else "K"
        h, n, v = [f[wave + var] for var in (status, count, amount)]
        j, k, a = [f[tag + var] for var in (status, count, amount)]
        none = (h == 5) & (n == 0) & (v == 0) & (k == 1) & (a == 1)
        owned = ((h == 1) & n.between(1, 10) & (k == 0) & (a == 0)
                 & ((v > 0) | (v == -1)))
        require(stage, (j == 0) & (none | owned), [wave + var for var in (status, count, amount)])

    screen("checking_2007", "X", "3501", "3504", "091001")
    screen("cards_2007", "X", "410", "09204", "09205")
    screen("cards_2009", "P", "410", "09204", "09205")
    require("spending_vs_income", (f.J7510 == 0) & (f.K7510 == 0)
            & f.X7510.isin([1, 2, 3]) & f.P7510.isin([1, 2, 3]), ["X7510", "P7510"])
    return f.iloc[::5].reset_index(drop=True), weights, mask, stages


def _replicates(raw, families):
    # Match by family, never by file order. The Stata file stores MM in reverse.
    r = raw.sort_values("YY1")
    if not np.array_equal(r.YY1, families) or not np.array_equal(r.Y1, r.YY1.astype("int64") * 10 + 1):
        raise ValueError("replicate-weight family mismatch")
    w, m = [r[[f"{p}{j}" for j in range(1, 1000)]].to_numpy(dtype=float)
            for p in ("WT1B", "MM")]
    if not np.array_equal(np.isnan(w), np.isnan(m)):
        raise ValueError("incomplete replicate multiplicity pairs")
    present = ~np.isnan(m)
    if (not np.isfinite(w[present]).all() or (w[present] <= 0).any()
            or not np.isin(m[present], range(1, 10)).all()):
        raise ValueError("invalid replicate weight or multiplicity")
    return np.where(present, w*m, 0.0)


def _error(values):
    # SCF sampling variance plus the between-implicate term, computed on
    # each paired difference or contrast *before* calculating the variance.
    sampling = np.std(values[5:], ddof=1)
    between = np.std(values[:5], ddof=1)
    return np.hypot(sampling, np.sqrt(6/5)*between)


def _estimate(family, weights, mask, replicates):
    active = family.loc[mask]
    weights = np.column_stack([weights[mask], replicates[mask]])
    # 0 is a validated skip. -1 is a reported zero, including no bill last month.
    x = active.X09205.to_numpy(dtype=float).clip(min=0)
    y = active.P09205.to_numpy(dtype=float).clip(min=0)
    b = active.X091001.to_numpy(dtype=float).clip(min=0)
    old = (active.X410.to_numpy() == 1).astype(int) + (x > 0)
    new = (active.P410.to_numpy() == 1).astype(int) + (y > 0)
    panel, transitions, changes = [], [], []
    for key, members in (("below_1000", b < 1000), ("at_least_1000", b >= 1000),
                         ("all", np.ones(len(b), dtype=bool))):
        w = weights[members]
        total = w.sum(0)
        if (total <= 0).any():
            raise ValueError("empty group in a panel weight replicate")
        normalized = w / total
        # Arithmetic mean of five weighted ratios. Stable outcomes are held
        # fixed, but the official weights differ across the five implicates.
        share = normalized[:, :5].mean(axis=1)

        def avg(v):
            return share @ np.asarray(v)[members]

        paired = (y - x)[members] @ normalized
        changes.append(paired)
        panel.append(dict(
            checking=key, families=int(members.sum()),
            weight_share=(total[:5]/weights[:, :5].sum(0)).mean(),
            charges_2007=avg(x), charges_2009=avg(y),
            change=paired[:5].mean(), change_se=_error(paired),
            card_2007=avg(old > 0), card_2009=avg(new > 0),
            positive_2007=avg(x > 0), positive_2009=avg(y > 0),
            exceeds_income_2007=avg(active.X7510 == 1), exceeds_income_2009=avg(active.P7510 == 1),
            smaller=avg(y < x), unchanged=avg(y == x), larger=avg(y > x),
        ))
        for i, start in enumerate(STATES):
            for j, end in enumerate(STATES):
                cell = (old == i) & (new == j)
                transitions.append(dict(
                    checking=key, from_state=start, to_state=end,
                    families=int((members & cell).sum()), share=avg(cell),
                    contribution=avg((y-x)*cell),
                ))
    gap = changes[0]-changes[1]
    contrast = dict(order="below_1000 minus at_least_1000",
                    change=round(float(gap[:5].mean()), 10), se=round(float(_error(gap)), 10))
    return panel, transitions, contrast


def rebuild(raw: Path) -> dict[str, bytes]:
    data = {name: (raw/name).read_bytes() for name in SHA}
    if any(hashlib.sha256(value).hexdigest() != SHA[name] for name, value in data.items()):
        raise ValueError("different SCF panel source vintage or altered files")
    columns = ["YY1", "Y1", "P42001"]
    columns += [s + v for s in "XJPK" for v in ("410", "09204", "09205", "7510")]
    columns += [s + v for s in "XJ" for v in ("3501", "3504", "091001")]
    frame = _stata(data["scf2009ps.zip"], "p09pi6.dta", columns)
    f, weights, mask, stages = _select(frame)
    rep = _replicates(_stata(data["scf2009prw1s.zip"], "p09p_rw1.dta"), f.YY1)
    panel, transitions, gap = _estimate(f, weights, mask, rep)
    tables = {
        name + ".csv": pd.DataFrame(rows).to_csv(
            index=False, lineterminator="\n", float_format="%.10f").encode()
        for name, rows in (("card_panel", panel), ("card_transitions", transitions))
    }
    receipt = dict(
        provider="Federal Reserve Board, 2007–09 Panel Survey of Consumer Finances",
        page=ROOT+"scf_2009p.htm", urls={n: ROOT+"files/"+n for n in SHA}, sha256=SHA,
        csv_sha256={n: hashlib.sha256(v).hexdigest() for n, v in tables.items()},
        public_families=N, records=len(frame), stages=stages,
        weights="Mean of five P42001 ratio estimates. Sampling variance uses "
                "999 published WT1B times MM vectors, plus 6/5 times between-implicate variance.",
        screening="All five values stable. Shadow zero, except valid nonholder skips. "
                  "2007 aggregated amounts can include edits or moves. Disclosure treatment "
                  "can obscure original response status even for stable values.",
        fields={"X091001": "2007 checking balance", "X/P09205": "new charges on last card bills",
                "X/P7510": "spending relative to income over prior year"},
        units="Nominal survey-year dollars per family. No adjustment for changing prices.",
        contrast=gap,
    )
    tables[RECEIPT] = (json.dumps(receipt, ensure_ascii=False, indent=2)+"\n").encode()
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.record and not args.out:
        parser.error("supply --out for recording")
    output = rebuild(args.raw)
    if not args.record and any((PACKAGED/k).read_bytes() != v for k, v in output.items()):
        raise ValueError("SCF panel reconstruction differs from packaged results")
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        for name, payload in output.items():
            (args.out / name).write_bytes(payload)
    print("Verified 2007–09 SCF panel and replicate weights", json.loads(output[RECEIPT])["contrast"])
