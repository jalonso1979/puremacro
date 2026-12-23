"""The package runs on pandas 2.0, whose offsets have no names "QE", "ME" and "YE"."""
from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd
import pytest

import puremacro
from puremacro import datasets
from puremacro.fetch import bls_state_panel, state_industry_panel
from puremacro.narrative.indices.cross_source import consensus_disagreement


@pytest.fixture
def old_pandas(monkeypatch):
    """Resampling refuses the names that pandas added in 2.2, as 2.0 and 2.1 do."""
    from pandas.core.generic import NDFrame

    resample = NDFrame.resample

    def refuse(self, rule, *args, **kwargs):
        if isinstance(rule, str) and re.match(r"\d*(QE|ME|YE)\b", rule):
            raise ValueError(f"Invalid frequency: {rule}")
        return resample(self, rule, *args, **kwargs)

    monkeypatch.setattr(NDFrame, "resample", refuse)


def _monthly(n=7):
    return pd.Series(np.arange(1.0, n + 1), index=pd.date_range("2000-01-01", periods=n, freq="MS"))


def test_quarterly_panel_loads(old_pandas):
    df = datasets.load_macro_quarterly()
    assert df.index.freqstr == "Q-DEC"
    monthly = datasets.load_macro_monthly()["fed_funds"]
    quarter = monthly[monthly.index.asfreq("Q") == pd.Period("2008Q4")]
    assert len(quarter) == 3
    assert df.loc["2008Q4", "fed_funds"] == pytest.approx(quarter.mean(), abs=1e-12)


@pytest.mark.parametrize("average", [
    state_industry_panel._monthly_to_quarterly, bls_state_panel._monthly_series_to_quarterly])
def test_fetchers_average_the_months_of_a_quarter(old_pandas, average):
    assert average(_monthly()) == {
        pd.Timestamp("2000-03-31"): 2.0, pd.Timestamp("2000-06-30"): 5.0,
        pd.Timestamp("2000-09-30"): 7.0}


@pytest.mark.parametrize("freq, last", [("ME", "2000-07-31"), ("QE", "2000-09-30"), ("YE", "2000-12-31")])
def test_consensus_accepts_the_new_names(old_pandas, freq, last):
    kwargs = {} if freq == "ME" else {"freq": freq}      # "ME" is the default
    s = _monthly()
    out = consensus_disagreement({"a": s, "b": s ** 2}, min_active=0, **kwargs)
    assert out.index[-1] == pd.Timestamp(last)


def test_no_module_passes_the_new_names_to_pandas():
    root = pathlib.Path(puremacro.__file__).parent
    pattern = re.compile(r"""(resample|asfreq|Grouper)\(\s*(freq=)?["']\d*(QE|ME|YE)\b|\bfreq=["']\d*(QE|ME|YE)\b""")
    found = [f"{path.relative_to(root)}:{i}" for path in sorted(root.rglob("*.py"))
             for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if pattern.search(line)]
    assert found == []
