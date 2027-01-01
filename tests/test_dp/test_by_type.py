"""Conditional means in .mod files, including shocks to equilibrium prices."""
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import puremacro as pm
from puremacro import dp

ROOT = Path(str(files("puremacro.dp"))) / "_examples"
SOURCE = (ROOT / "redistribution_types.mod").read_text().replace(
    "C=c;", "C=by_type(c); D=by_type(income-c); S=by_type(a(+1));"
).replace("checks;", "checks; split=C-share*C_impatient-(1-share)*C_patient;")


@pytest.mark.pyodide_smoke
def test_conditional_levels_and_individual_assets_with_overridden_shares():
    m = dp.load_economy(SOURCE, params={"nodes": 80, "T": 5, "share": .27, "reform_tax": .0501})
    x = m.solve()
    for i, (kind, (share, _)) in enumerate(m.types.items()):
        assert_allclose(x.initial.levels[f"C_{kind}"], x.initial.type_levels.loc[kind, "consumption"])
        assert_allclose(x.path[f"C_{kind}"],
                        (x.distributions[:-1, i] * x.consumption[:, i]).sum((1, 2)) / share)
        assert_allclose(x.path[f"S_{kind}"],
                        (x.distributions[1:, i].sum(2) @ m.assets) / share)
    for key in ["C", "S", "D"]:
        assert_allclose(x.path[key], .27*x.path[key+"_impatient"] + .73*x.path[key+"_patient"])
    assert x.checks.split.abs().max() < 1e-12


def test_conditional_markets_and_sequence_responses(tmp_path):
    f = tmp_path / "types.mod"
    f.write_text(SOURCE.replace("revenue=tau*w*exp(z);", "revenue=by_type(tau*w*exp(z));")
                 .replace("rebate=revenue;", "rebate=share*revenue_impatient+(1-share)*revenue_patient;"))
    model = pm.load(f, params={"nodes": 80, "T": 4, "reform_tax": .05})
    options = dict(inputs=["tau"], outputs=["C", "C_impatient", "C_patient"])
    seq = model.sequence_jacobian(periods=4, **options)
    dense = model.jacobian(dates=list(range(4)), **options)
    assert seq.passed and dense.passed
    assert_allclose(seq.jacobian, dense.jacobian, atol=2e-7)
    by_kind = sum(share * seq.jacobian.xs("C_"+k, level="output")
                  for k, (share, _) in model.spec.types.items())
    assert_allclose(seq.jacobian.xs("C", level="output"), by_kind, atol=1e-8)


@pytest.mark.parametrize("expr,match", [
    ("by_type(c); C_patient=c", "repeated by_type name C_patient"),
    ("by_type(yesterday)", "yesterday"),
    ("by_type(c(+1))", "unsupported timing"),
    ("by_type(c)+by_type(a)", "aggregates.C"),
    ("by_type(by_type(c))", "aggregates.C"),
])
def test_errors_at_declaration(expr, match):
    line = next(i for i, s in enumerate(SOURCE.splitlines(), 1) if "C=by_type" in s)
    with pytest.raises(ValueError, match=rf":{line}: .*{match}"):
        dp.load_economy(SOURCE.replace("C=by_type(c)", "C="+expr))


def test_types_required():
    text = (ROOT / "redistribution.mod").read_text().replace("C=c;", "C=by_type(c);")
    with pytest.raises(ValueError, match="requires a types block"):
        dp.load_economy(text)


def test_type_label_is_not_reparsed_as_a_numeric_literal():
    source = SOURCE.replace("patient=[1-share", "Inf=[1-share").replace(
        "patient_assets=patient*a;", "").replace("C_patient", "C_Inf")
    m = dp.load_economy(source, params={"T": 4, "nodes": 80, "reform_tax": .05})
    x = m.solve()
    assert_allclose(x.path.C_Inf, x.initial.type_levels.loc["Inf", "consumption"], atol=1e-8)
