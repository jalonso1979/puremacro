"""Stage-3 verification suite for Initiatives Q3, Q5, and Q6 (`arch-protocols`).

Covers:
1. Q3: PEP 562 lazy subpackage hubs (`<= 25` cold-import module budget across all 9
   subpackages, zero eager `matplotlib` imports, `var` severed from `lp.counterfactual`,
   and submodule-vs-callable collision preservation).
2. Q5: `TabularResultProtocol`, `_TabularResultMixin` (auto-derived Export Quintet +
   detached `.to_json_dict()` via `_numeric_contracts.thaw()`), `attach_tabular_methods`,
   lossless bridges `SolverDiagnosticRecord` <-> `QualityReport` <-> `AuditReport` +
   unified `.diagnostics_record()` + `DiagnosticEnvelope`, and
   `DynamicModelDifferentiableAdapter` (`wrap_differentiable_model(pm.load(...))`).
3. Q6: `_optional.py` v2 (`MissingOptionalDependencyError(MissingEngineError)` across
   `io`, `narrative`, `data`, `accel`, `torch`, `cuda`, `llm`, `embeddings`,
   `local-llm`, `workstation`) and `puremacro.stat_tests` de-collision (`0` `test_*.py`
   files in `puremacro/`, `DeprecationWarning` shims in `puremacro.tests`).
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import puremacro
from puremacro import _optional
from puremacro._numeric_contracts import freeze, readonly_array
from puremacro._quality import Check, QualityReport
from puremacro.core import (
    DiagnosticEnvelope,
    DifferentiableModel,
    DynamicModelDifferentiableAdapter,
    TabularResultProtocol,
    _TabularResultMixin,
    attach_tabular_methods,
    wrap_differentiable_model,
)
from puremacro.solvers.diagnostics import SolverDiagnosticRecord, make_solver_diagnostic_record
from puremacro.validation import audit_result


# ===========================================================================
# 1. Q3: PEP 562 Lazy Subpackages & Collision Safety
# ===========================================================================

_NINE_LAZY_SUBPACKAGES = (
    "dsge",
    "dp",
    "models",
    "trade",
    "fetch",
    "vfi",
    "lp",
    "var",
    "sovereign",
)


@pytest.mark.parametrize("pkg_name", _NINE_LAZY_SUBPACKAGES)
def test_q3_nine_subpackages_bare_import_budget(pkg_name: str):
    """Importing `puremacro.<subpkg>` in a clean subprocess loads <= 25 `puremacro.*`
    modules (typically 3) and keeps `matplotlib` out of `sys.modules`."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        f"import puremacro.{pkg_name} as pkg\n"
        "import json, sys\n"
        "pm = sorted(m for m in sys.modules if m == 'puremacro' or m.startswith('puremacro.'))\n"
        "print(json.dumps({'n': len(pm), 'mpl': 'matplotlib' in sys.modules, 'dir_len': len(dir(pkg))}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["n"] <= 25, f"puremacro.{pkg_name} loaded {info['n']} modules"
    assert not info["mpl"]
    assert info["dir_len"] > 20


def test_q3_var_lazy_counterfactual_severed_until_requested():
    """`import puremacro.var` does not import `puremacro.lp`, while lazy attribute
    access to `puremacro.var.mckay_wolf_counterfactual` still resolves cleanly."""
    repo_root = Path(__file__).resolve().parents[1]
    code = "\n".join([
        "import sys, puremacro.var as v",
        "assert not any(m == 'puremacro.lp' or m.startswith('puremacro.lp.') for m in sys.modules)",
        "fn = v.mckay_wolf_counterfactual",
        "assert callable(fn)",
        "assert 'puremacro.lp.counterfactual' in sys.modules",
        "print('OK')",
    ])
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(repo_root))
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", proc.stderr


def test_q3_submodule_callable_collision_preservation():
    """Importing same-named submodules (`puremacro.var.irf`, `puremacro.vfi.aggregate`,
    `puremacro.lp.lp_did`) must not overwrite the package-level callable re-export."""
    import puremacro.lp as lp_pkg
    import puremacro.var as var_pkg
    import puremacro.vfi as vfi_pkg

    from puremacro.lp.lp_did import LPDiDResult  # noqa: F401
    from puremacro.var.irf import fevd  # noqa: F401
    from puremacro.vfi.aggregate import lorenz_and_gini  # noqa: F401

    assert callable(var_pkg.irf)
    assert callable(vfi_pkg.aggregate)
    assert callable(lp_pkg.lp_did)


def test_q3_models_exports_audit_hank_subspace_determinacy():
    import puremacro.models as models_pkg

    assert "audit_hank_subspace_determinacy" in models_pkg.__all__
    assert callable(models_pkg.audit_hank_subspace_determinacy)


# ===========================================================================
# 2. Q6: `_optional.py` v2 & `puremacro.stat_tests` De-Collision
# ===========================================================================

@pytest.mark.parametrize(
    "extra,expected_extra",
    [
        ("io", "io"),
        ("narrative", "narrative"),
        ("data", "data"),
        ("accel", "accel"),
        ("backend", "accel"),
        ("torch", "torch"),
        ("cuda", "cuda"),
        ("llm", "llm"),
        ("embeddings", "embeddings"),
        ("local-llm", "local-llm"),
        ("workstation", "workstation"),
    ],
)
def test_q6a_optional_extras_raise_uniform_error(monkeypatch, extra: str, expected_extra: str):
    monkeypatch.setattr(_optional, "_find_spec", lambda name, *a, **k: None)
    assert not _optional.has_extra(extra)
    with pytest.raises(_optional.MissingOptionalDependencyError) as exc_info:
        _optional.require_extra(extra, feature="my_feature")
    err = exc_info.value
    assert isinstance(err, _optional.MissingEngineError)
    assert isinstance(err, ImportError)
    assert err.extra == expected_extra
    assert err.install_hint == f'pip install "puremacro[{expected_extra}]"'
    assert err.install_hint in str(err)
    assert "my_feature" in str(err)
    assert len(err.missing) >= 1


def test_q6b_zero_test_files_inside_puremacro_package():
    pkg_root = Path(puremacro.__file__).resolve().parent
    stray = sorted(str(p.relative_to(pkg_root)) for p in pkg_root.rglob("test_*.py"))
    assert stray == [], f"Found stray pytest files inside puremacro/: {stray}"


def test_q6b_stat_tests_and_deprecated_tests_shims():
    from puremacro import stat_tests
    from puremacro.stat_tests import BaiPerronResult, UnitRootTestResult, adf_test, bai_perron

    rng = np.random.default_rng(42)
    series = np.concatenate([rng.normal(0.0, 0.3, 60), rng.normal(3.0, 0.3, 60)])

    bp_dict = bai_perron(series, max_breaks=2, trim=0.2)
    assert isinstance(bp_dict, dict)
    assert bp_dict["selected_m"] >= 1

    bp_res = bai_perron(series, max_breaks=2, trim=0.2, return_result=True)
    assert isinstance(bp_res, BaiPerronResult)
    assert isinstance(bp_res, TabularResultProtocol)
    assert bp_res["selected_m"] == bp_dict["selected_m"]
    assert "#table(" in bp_res.to_typst()

    ur_res = adf_test(rng.standard_normal(120), return_result=True)
    assert isinstance(ur_res, UnitRootTestResult)
    assert isinstance(ur_res, TabularResultProtocol)
    assert ur_res["decision"] == "reject"
    assert "\\begin{tabular}" in ur_res.to_latex()
    assert callable(stat_tests.ng_perron_test)

    # Reload shims to verify DeprecationWarning emission explicitly
    for mod_name in ("puremacro.tests.breaks", "puremacro.tests.unit_root", "puremacro.tests"):
        sys.modules.pop(mod_name, None)

    with pytest.warns(DeprecationWarning, match="puremacro.stat_tests"):
        shim_breaks = importlib.import_module("puremacro.tests.breaks")
    assert shim_breaks.bai_perron is stat_tests.bai_perron

    with pytest.warns(DeprecationWarning, match="puremacro.stat_tests"):
        shim_ur = importlib.import_module("puremacro.tests.unit_root")
    assert shim_ur.dfgls_test is stat_tests.dfgls_test


def test_q6b_runtime_uses_stat_tests_without_deprecated_shims():
    # A fresh process catches initial imports even when pytest has already
    # imported the compatibility modules during collection.
    code = """
import sys
import pandas as pd
from puremacro import stat_tests
from puremacro.examples import regime_workflow
from puremacro.inference import quandt_andrews
from puremacro.teaching import integration_checks
from puremacro.uncertainty import diagnostics, regimes
from puremacro.validation.cases_unit_root import CASES

for module in (regime_workflow, quandt_andrews):
    assert module.bai_perron_regression is stat_tests.bai_perron_regression
for module in (integration_checks, diagnostics):
    assert module.adf_test is stat_tests.adf_test
    assert module.kpss_test is stat_tests.kpss_test
regimes.bai_perron_breaks(pd.Series(range(60)), max_breaks=1)
for case in CASES:
    case.compute()
assert "puremacro.tests" not in sys.modules
assert "puremacro._tests_unit_root" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-W", "error:puremacro.tests:DeprecationWarning", "-c", code],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


# ===========================================================================
# 3. Q5: `_TabularResultMixin`, Diagnostic Bridges & `DynamicModel` Adapter
# ===========================================================================

def test_q5_tabular_result_mixin_and_detached_thaw_json():
    @dataclass(frozen=True)
    class _DemoResult(_TabularResultMixin):
        params: np.ndarray
        se: np.ndarray
        param_names: tuple[str, ...]
        meta: object
        converged: bool = True

    arr = readonly_array([0.5, -0.25])
    se = readonly_array([0.05, 0.04])
    meta = freeze({"nested": [1.0, 2.0], "tag": "baseline"})
    res = _DemoResult(params=arr, se=se, param_names=("alpha", "beta"), meta=meta)

    assert isinstance(res, TabularResultProtocol)
    df = res.to_frame()
    assert list(df.index) == ["alpha", "beta"]
    assert list(df.columns) == ["params", "se"]
    assert df.equals(res.to_dataframe())
    assert "alpha" in res.to_markdown()
    assert "\\begin{tabular}" in res.to_latex()
    assert "#table(" in res.to_typst()
    assert "_DemoResult" in res.summary()

    jd = res.to_json_dict()
    assert json.loads(json.dumps(jd))["params"] == [0.5, -0.25]
    # Mutating the thawed JSON dict must not affect the frozen result
    jd["params"][0] = 999.0
    jd["meta"]["nested"].append(3.0)
    assert float(res.params[0]) == 0.5
    assert tuple(res.meta["nested"]) == (1.0, 2.0)


def test_q5_attach_tabular_methods_non_invasive():
    @dataclass(frozen=True)
    class _PlainResult:
        score: float
        n_obs: int

    attach_tabular_methods(_PlainResult)
    r = _PlainResult(score=0.98, n_obs=120)
    assert isinstance(r, TabularResultProtocol)
    assert len(r.to_dataframe()) == 2
    assert "#table(" in r.to_typst()


def test_q5_diagnostic_bridges_roundtrip_across_model_families():
    # 1. QualityReport -> SolverDiagnosticRecord -> QualityReport across all 4 states
    qr_pass = QualityReport(
        subject="RBC",
        checks=(
            Check("converged", "pass", "Newton converged"),
            Check("domain", "pass", "Interior policy"),
            Check("euler", "pass", "Max Euler error", value=1e-7, limit=1e-4),
        ),
        metadata={"family": "dsge"},
    )
    rec_pass = SolverDiagnosticRecord.from_quality_report(qr_pass)
    assert rec_pass.overall_status == "PASS"
    assert rec_pass.to_quality_report().passed is True
    assert qr_pass.diagnostics_record().overall_status == "PASS"

    qr_inacc = QualityReport(
        subject="CoarseDP",
        checks=(
            Check("converged", "pass", "Bellman converged"),
            Check("domain", "pass", "Interior saving"),
            Check("euler", "fail", "Euler error above limit", value=0.05, limit=0.01),
        ),
        metadata={"family": "dp"},
    )
    rec_inacc = SolverDiagnosticRecord.from_quality_report(qr_inacc)
    assert rec_inacc.overall_status == "CONVERGED_INACCURATE"
    assert rec_inacc.to_quality_report().passed is False

    qr_unsupp = QualityReport(
        subject="SaturatedGrid",
        checks=(
            Check("converged", "pass", "Converged"),
            Check("boundary_mass", "fail", "Upper grid bound saturated", value=0.15, limit=0.001),
        ),
        metadata={"family": "dp"},
    )
    assert SolverDiagnosticRecord.from_quality_report(qr_unsupp).overall_status == "UNSUPPORTED_REGIME"

    qr_fail = QualityReport(
        subject="DivergedNewton",
        checks=(Check("converged", "fail", "Max iterations exhausted"),),
        metadata={"family": "dsge"},
    )
    assert SolverDiagnosticRecord.from_quality_report(qr_fail).overall_status == "FAILED"

    # 2. AuditReport <-> SolverDiagnosticRecord across DSGE, DP, HANK, Sovereign, Trade, VAR
    from puremacro import dp
    from puremacro.dsge import build as dsge_build
    from puremacro.models import calibrate_one_asset_hank, solve_one_asset_hank
    from puremacro.sovereign import solve_sovereign_default
    from puremacro.trade import TradeEquilibriumResult
    from puremacro.var._results import VarEstimateResult

    # DSGE
    def _ar1_eqs(xp, x, e, p):
        return [xp.z - p.rho * x.z - e.eps]

    lin_dsge = dsge_build(
        _ar1_eqs,
        variables=["z"],
        states=["z"],
        shocks=["eps"],
        params={"rho": 0.8},
        steady_state={"z": 0.0},
    )
    dsge_ar = audit_result(lin_dsge)
    assert dsge_ar.diagnostics_record().overall_status == "PASS"
    assert len(dsge_ar.diagnostics_record().to_audit_report().records) == len(dsge_ar.records)

    # DP
    dp_mod = dp.Model("cake")
    dp_mod.parameters(beta=0.95, gamma=1.0, r=0.03)
    dp_mod.exogenous("z", dp.AR1(rho=0.8, sigma=0.1, n=3))
    dp_mod.state("a", np.linspace(0.1, 10.0, 40))
    dp_mod.local("c = exp(z) + (1 + r)*a - a(+1)")
    dp_mod.reward("crra(c, gamma)")
    dp_mod.subject_to("c > 0")
    dp_sol = dp_mod.solve(method="egm", tol=1e-9)
    dp_rec = DiagnosticEnvelope.from_any(audit_result(dp_sol)).diagnostics_record()
    assert dp_rec.convergence.converged is True
    assert dp_rec.overall_status in ("PASS", "CONVERGED_INACCURATE")

    # HANK (1-asset)
    hank_ss = calibrate_one_asset_hank(n_a=30, n_e=3)
    hank_res = solve_one_asset_hank(hank_ss, horizon=16)
    hank_rec = audit_result(hank_res).diagnostics_record()
    assert hank_rec.convergence.converged is True

    # Sovereign
    sov_res = solve_sovereign_default(n_b=25, n_y=5, max_iter=200, tol=1e-5)
    sov_rec = audit_result(sov_res).diagnostics_record()
    assert sov_rec.overall_status == sov_res.solver_diagnostics.overall_status

    # Trade
    tr_eq = TradeEquilibriumResult(
        x_sol=np.zeros(13),
        p_sol=np.ones((1, 2, 2)),
        y_sol=np.ones((1, 2, 2)) * 20.0,
        r_sol=np.ones((1, 1, 2)),
        w_sol=np.ones((1, 1, 2)),
        T_sol=np.zeros((1, 1, 2)),
        XN_sol=np.array([1.0]),
        c_sol=np.ones((1, 3, 2)) * 10.0,
        pfd_sol=np.ones((1, 3, 2)),
        terms_of_trade=np.ones(2),
        country_codes=("C01", "C02"),
        sector_codes=("S01", "S02"),
    )
    assert audit_result(tr_eq).diagnostics_record().overall_status == "PASS"

    # VAR (stationary PASS vs explosive UNSUPPORTED_REGIME)
    var_stat = VarEstimateResult([np.array([[0.5]])], np.zeros(1), np.eye(1), np.zeros((20, 1)), np.ones((20, 2)))
    var_expl = VarEstimateResult([np.array([[1.15]])], np.zeros(1), np.eye(1), np.zeros((20, 1)), np.ones((20, 2)))
    assert audit_result(var_stat).diagnostics_record().overall_status == "PASS"
    assert audit_result(var_expl).diagnostics_record().overall_status == "UNSUPPORTED_REGIME"


def test_q5_dynamic_model_differentiable_adapter_end_to_end(tmp_path: Path):
    mod_src = """
    var y z;
    varexo eps;
    parameters rho alpha;
    rho = 0.75;
    alpha = 0.50;

    model;
        y = alpha * y(+1) + z;
        z = rho * z(-1) + eps;
    end;

    initval;
        y = 0;
        z = 0;
    end;

    shocks;
        var eps = 0.01;
    end;
    """
    mod_file = tmp_path / "nk_toy.mod"
    mod_file.write_text(mod_src, encoding="utf-8")

    dyn_model = puremacro.load(mod_file)
    wrapped = wrap_differentiable_model(dyn_model, param_names=("rho",))
    assert isinstance(wrapped, DynamicModelDifferentiableAdapter)
    assert isinstance(wrapped, DifferentiableModel)

    # Diagnostics bridge on DynamicModel adapter
    diag = wrapped.diagnostics_record()
    assert isinstance(diag, SolverDiagnosticRecord)
    assert diag.overall_status == "PASS"

    # 1. IRF
    irf_df = wrapped.impulse_response("eps", horizon=12, size=1.0)
    assert isinstance(irf_df, pd.DataFrame)
    assert irf_df.shape == (13, 2)
    assert list(irf_df.columns) == ["y", "z"]
    assert irf_df.index.name == "h"

    # 2. Simulate
    sim_df = wrapped.simulate(periods=50, seed=123)
    assert isinstance(sim_df, pd.DataFrame)
    assert sim_df.shape == (50, 2)

    # 3. Native loglik_and_grad vs central difference
    obs = sim_df[["y"]]
    ll, grad = wrapped.loglik_and_grad(params={"rho": 0.75}, data=obs, observables=["y"])
    assert np.isfinite(ll)
    assert grad.shape == (1,) and np.isfinite(grad[0])
    eps_fd = 1e-5
    ll_hi, _ = wrapped.loglik_and_grad(params={"rho": 0.75 + eps_fd}, data=obs, observables=["y"])
    ll_lo, _ = wrapped.loglik_and_grad(params={"rho": 0.75 - eps_fd}, data=obs, observables=["y"])
    fd_grad = (ll_hi - ll_lo) / (2.0 * eps_fd)
    assert grad[0] == pytest.approx(fd_grad, rel=1e-3, abs=1e-3)

    # 4. Counterfactual
    cf_path = wrapped.counterfactual({
        "param_override": {"rho": 0.4},
        "shock_sequence": {"eps": np.array([0.1, 0.0, 0.0, 0.0, 0.0])},
    })
    assert isinstance(cf_path, pd.DataFrame)
    assert len(cf_path) == 5

    # 5. Interactive HTML with embedded diagnostic badge
    html = wrapped.to_interactive_html(irf_df, title="DynamicModel Toy Explorer")
    assert "<svg" in html
    assert "PASS" in html
