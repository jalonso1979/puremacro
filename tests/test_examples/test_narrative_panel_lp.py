"""The narrative panel example removes country and quarter effects exactly.

It removed the country means and then the quarter means once, which equals the regression
with country and quarter dummies only in a balanced panel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from puremacro.examples import narrative_panel_lp as example


def _panel(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Twelve countries that enter the sample in different quarters."""
    rng = np.random.default_rng(seed)
    quarters = pd.period_range("1990Q1", periods=60, freq="Q").to_timestamp()
    shocks, output = {}, []
    for c in range(12):
        z = np.where(rng.random(60) < 0.10, rng.normal(0.0, 1.0, 60), 0.0)
        growth = 0.005 + 0.004 * z + 0.01 * rng.standard_normal(60) + 0.002 * np.sin(np.arange(60))
        shocks[f"C{c:02d}"] = z
        first = int(rng.integers(0, 30))
        output.append(pd.DataFrame({
            "code": f"C{c:02d}", "date": quarters[first:],
            "RGDP": np.exp(np.cumsum(growth))[first:],
        }))
    return pd.DataFrame(shocks, index=pd.Index(quarters, name="date")).reset_index(), pd.concat(output)


def test_the_estimates_are_those_of_the_regression_with_dummies(tmp_path, monkeypatch, capsys):
    narrative, wedges = _panel(0)
    narrative.to_csv(tmp_path / "narrative.csv", index=False)
    wedges.to_csv(tmp_path / "wedges.csv", index=False)
    monkeypatch.setattr(example, "NAR", tmp_path / "narrative.csv")
    monkeypatch.setattr(example, "WEDGES", tmp_path / "wedges.csv")
    monkeypatch.setattr(example, "HERE", tmp_path)          # no figure is written
    example.main()
    table = capsys.readouterr().out.split("narrative shock)\n")[1].strip().splitlines()[2:]
    printed = {int(row.split()[0]): float(row.split()[1]) for row in table}
    assert sorted(printed) == list(range(17))

    df = wedges.merge(narrative.melt(id_vars="date", var_name="code", value_name="z"),
                      on=["code", "date"]).sort_values(["code", "date"])
    df["log_y"] = 100.0 * np.log(df["RGDP"])
    worst = 0.0
    for h in (0, 4, 16):
        df["lhs"] = df.groupby("code")["log_y"].shift(-h) - df.groupby("code")["log_y"].shift(1)
        sub = df.dropna(subset=["lhs"])
        dummies = np.column_stack([pd.get_dummies(sub["code"]).to_numpy(float),
                                   pd.get_dummies(sub["date"]).to_numpy(float)])
        design = np.column_stack([sub["z"].to_numpy(), dummies])
        beta = np.linalg.lstsq(design, sub["lhs"].to_numpy(), rcond=None)[0][0]
        worst = max(worst, abs(printed[h] - beta))
    assert worst < 6e-5                                     # the table has four decimals
