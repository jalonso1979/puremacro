"""Stage-2 Native Pure-Python Dynare CLI, Order-3 Parity, Replay, and Heterogeneity tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge import (
    Dynare3rdDR,
    compare_model_to_dynare,
    load_dynare_dr,
    read_mod,
    replay_dynare,
    run_dynare,
    run_parity_suite,
    verify_dynare_parity,
)
from puremacro.dsge._irf_reference import compare_irf_reference
from puremacro.dsge.cli import run_cli
from puremacro.dsge.dynare_results import export_reference_bundle, load_reference_bundle
from puremacro.dsge.inspection import inspect_mod


NONLINEAR_UNDERSCORE_MOD = """
var y_out c_cons k_stock a_tfp;
varexo eps_tfp eps_pref;
parameters alpha beta delta gamma rho_a sigma_a sigma_p;

alpha   = 0.33;
beta    = 0.985;
delta   = 0.025;
@#ifdef HIGH_RISK
gamma   = 2.5;
@#else
gamma   = 1.5;
@#endif
rho_a   = 0.90;
sigma_a = 0.015;
sigma_p = 0.008;

model;
  exp(eps_pref) * c_cons^(-gamma) = beta * c_cons(+1)^(-gamma)
      * (alpha * exp(a_tfp(+1)) * k_stock^(alpha - 1) + 1 - delta);
  y_out = exp(a_tfp) * k_stock(-1)^alpha;
  k_stock = y_out - c_cons + (1 - delta) * k_stock(-1);
  a_tfp = rho_a * a_tfp(-1) + eps_tfp;
end;

steady_state_model;
  a_tfp = 0;
  k_stock = ((1 / beta - 1 + delta) / alpha)^(1 / (alpha - 1));
  y_out = k_stock^alpha;
  c_cons = y_out - delta * k_stock;
end;

shocks;
  var eps_tfp;  stderr sigma_a;
  var eps_pref; stderr sigma_p;
end;

steady;
check;
stoch_simul(order=3, pruning, irf=12, nograph);
"""

SMOOTHER_MOD = """
var y x;
varexo e_y e_x;
parameters rho;
rho = 0.75;

model(linear);
  x = rho * x(-1) + e_x;
  y = x + e_y;
end;

shocks;
  var e_x; stderr 0.02;
  var e_y; stderr 0.01;
end;

varobs y;
calib_smoother;
"""


@pytest.fixture(scope="module")
def subprocess_audit_guard():
    """Install a Python audit hook verifying zero subprocess.Popen / os.system spawns."""
    active = {"enabled": False}
    violations: list[tuple[str, Any]] = []

    def _hook(event: str, args: Any) -> None:
        if active["enabled"] and event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.fork"}:
            violations.append((event, args))

    sys.addaudithook(_hook)
    return active, violations


def test_zero_subprocess_across_native_dynare_parity_and_cli(
    tmp_path: Path, subprocess_audit_guard
) -> None:
    guard_state, violations = subprocess_audit_guard
    mod_path = tmp_path / "rbc_o3.mod"
    mod_path.write_text(NONLINEAR_UNDERSCORE_MOD, encoding="utf-8")

    ref_json = tmp_path / "ref_o3.json"
    nl = read_mod(mod_path, defines={"HIGH_RISK": 1})
    sol3 = nl.solve(order=3)
    export_reference_bundle(sol3, order=3, path=ref_json, irf_periods=10)

    violations.clear()
    guard_state["enabled"] = True
    try:
        # 1. run_dynare pure-Python + offline reference loading
        native_run = run_dynare(mod_path, macros={"HIGH_RISK": 1})
        assert native_run.engine == "native"
        assert native_run.returncode == 0
        assert set(native_run.steady_state.index) == {"y_out", "c_cons", "k_stock", "a_tfp"}

        loaded_run = run_dynare(mod_path, reference=ref_json)
        assert loaded_run.engine == "reference"
        np.testing.assert_allclose(loaded_run.steady_state, native_run.steady_state, atol=1e-12)

        # 2. verify_dynare_parity & compare_model_to_dynare at order=3
        p_res = verify_dynare_parity(mod_path, ref_json, order=3, tol=1e-10, defines={"HIGH_RISK": 1})
        assert p_res.passed and p_res.max_dev_dr < 1e-10

        # 3. CLI solve (--order 3 -D HIGH_RISK=1), CLI parity --reference, and CLI parity --self-check
        out_solve = tmp_path / "cli_solve_o3"
        rc_solve = run_cli([
            str(mod_path),
            "--order",
            "3",
            "-D",
            "HIGH_RISK=1",
            "--outdir",
            str(out_solve),
            "--quiet",
        ])
        assert rc_solve == 0
        assert (out_solve / "ghxxx.csv").is_file()
        assert (out_solve / "ghxss.csv").is_file()
        assert (out_solve / "ghuss.csv").is_file()

        rc_parity_ref = run_cli([
            "parity",
            str(mod_path),
            "--reference",
            str(ref_json),
            "--order",
            "3",
            "-D",
            "HIGH_RISK=1",
            "--quiet",
        ])
        assert rc_parity_ref == 0

        out_self = tmp_path / "self_check.json"
        rc_self = run_cli([
            "parity",
            str(mod_path),
            "--self-check",
            "--order",
            "3",
            "-D",
            "HIGH_RISK=1",
            "--out",
            str(out_self),
            "--quiet",
        ])
        assert rc_self == 0
        self_report = json.loads(out_self.read_text(encoding="utf-8"))
        assert self_report["passed"] is True
        assert self_report["order"] == 3
    finally:
        guard_state["enabled"] = False

    assert violations == [], f"Unexpected subprocess/OS spawns detected: {violations}"


def test_contract_c1_pm_dynare_forwards_data_to_inspect_mod(tmp_path: Path) -> None:
    mod_file = tmp_path / "smooth.mod"
    mod_file.write_text(SMOOTHER_MOD, encoding="utf-8")

    # Without data, inspect_mod reports DATA_REQUIRED; with data, pm.dynare runs end-to-end!
    rng = np.random.default_rng(123)
    df = pd.DataFrame({"y": rng.normal(0.0, 0.02, size=32)})
    res = pm.dynare(mod_file, data=df)
    assert "calib_smoother" in res.commands_executed
    assert res.smoother is not None


def test_order3_dynare3rddr_round_trip_json_npz_and_mat(tmp_path: Path) -> None:
    from scipy.io import savemat

    mod_path = tmp_path / "rbc_o3_formats.mod"
    mod_path.write_text(NONLINEAR_UNDERSCORE_MOD, encoding="utf-8")
    nl = read_mod(mod_path, defines={"HIGH_RISK": 1})
    sol3 = nl.solve(order=3)
    dr_orig = sol3.decision_rules()
    assert isinstance(dr_orig, Dynare3rdDR)

    # 1. JSON bundle round-trip
    json_path = tmp_path / "bundle_o3.json"
    payload = export_reference_bundle(sol3, order=3, path=json_path, irf_periods=8)
    dr_json = load_dynare_dr(json_path, order=3)
    assert isinstance(dr_json, Dynare3rdDR)
    for field in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"):
        np.testing.assert_allclose(getattr(dr_json, field), getattr(dr_orig, field), atol=1e-12)
    np.testing.assert_allclose(dr_json.ghs2, dr_orig.ghs2, atol=1e-12)

    # 2. NPZ bundle round-trip (allow_pickle=False)
    npz_path = tmp_path / "bundle_o3.npz"
    export_reference_bundle(sol3, order=3, path=npz_path, irf_periods=8)
    loaded_npz = load_reference_bundle(npz_path, order=3)
    assert isinstance(loaded_npz["dr"], Dynare3rdDR)
    cmp_npz = compare_model_to_dynare(nl, npz_path, order=3, tol=1e-10)
    assert cmp_npz.passed and cmp_npz.max_dev_dr < 1e-10

    # 3. SciPy .mat bundle round-trip with permuted order_var (testing 3rd-order tensor unpermuting!)
    n_v = len(dr_orig.variable_names)
    perm = np.array([2, 0, 3, 1], dtype=int)  # non-identity permutation of [y_out, c_cons, k_stock, a_tfp]
    # Permute state indices correspondingly:
    orig_states = list(dr_orig.state_variables)
    perm_var_names = [dr_orig.variable_names[i] for i in perm]
    perm_states = [v for v in perm_var_names if v in orig_states]
    s_perm = [orig_states.index(s) for s in perm_states]
    n_s = len(orig_states)
    n_e = len(dr_orig.shock_names)

    ghxxx_t = dr_orig.ghxxx.to_numpy().reshape(n_v, n_s, n_s, n_s)
    ghxxx_perm = ghxxx_t[np.ix_(perm, s_perm, s_perm, s_perm)].reshape(n_v, n_s**3)
    ghxxu_t = dr_orig.ghxxu.to_numpy().reshape(n_v, n_s, n_s, n_e)
    ghxxu_perm = ghxxu_t[np.ix_(perm, s_perm, s_perm, list(range(n_e)))].reshape(n_v, n_s * n_s * n_e)
    ghxuu_t = dr_orig.ghxuu.to_numpy().reshape(n_v, n_s, n_e, n_e)
    ghxuu_perm = ghxuu_t[np.ix_(perm, s_perm, list(range(n_e)), list(range(n_e)))].reshape(n_v, n_s * n_e * n_e)
    ghxx_t = dr_orig.ghxx.to_numpy().reshape(n_v, n_s, n_s)
    ghxx_perm = ghxx_t[np.ix_(perm, s_perm, s_perm)].reshape(n_v, n_s**2)
    ghxu_t = dr_orig.ghxu.to_numpy().reshape(n_v, n_s, n_e)
    ghxu_perm = ghxu_t[np.ix_(perm, s_perm, list(range(n_e)))].reshape(n_v, n_s * n_e)

    mat_path = tmp_path / "dynare_o3.mat"
    savemat(
        str(mat_path),
        {
            "endo_names": np.array(dr_orig.variable_names, dtype=object),
            "exo_names": np.array(dr_orig.shock_names, dtype=object),
            "ys": dr_orig.ys.to_numpy(),
            "order_var": perm + 1,  # 1-based MATLAB indexing
            "state_var": np.array([dr_orig.variable_names.index(s) + 1 for s in perm_states]),
            "kstate": np.array([[perm.tolist().index(dr_orig.variable_names.index(s)) + 1, 1] for s in perm_states]),
            "ghx": dr_orig.ghx.to_numpy()[np.ix_(perm, s_perm)],
            "ghu": dr_orig.ghu.to_numpy()[perm, :],
            "ghxx": ghxx_perm,
            "ghxu": ghxu_perm,
            "ghuu": dr_orig.ghuu.to_numpy()[perm, :],
            "ghs2": dr_orig.ghs2.to_numpy()[perm],
            "ghxxx": ghxxx_perm,
            "ghxxu": ghxxu_perm,
            "ghxuu": ghxuu_perm,
            "ghuuu": dr_orig.ghuuu.to_numpy()[perm, :],
            "ghxss": dr_orig.ghxss.to_numpy()[np.ix_(perm, s_perm)],
            "ghuss": dr_orig.ghuss.to_numpy()[perm, :],
            "mean": payload["oo_"]["mean"],
            "var": payload["oo_"]["var"],
        },
    )
    parity_mat = verify_dynare_parity(nl, mat_path, order=3, tol=1e-10)
    assert parity_mat.passed, parity_mat.summary()
    assert parity_mat.max_dev_dr < 1e-10

    # 4. Parity suite dashboard at order=3
    dash = run_parity_suite(
        [{"name": "rbc_o3", "mod_path": mod_path, "reference": npz_path, "order": 3, "defines": {"HIGH_RISK": 1}}],
        tol=1e-10,
    )
    assert dash.passed and dash.passed_models == 1

    # 5. Replay & IRF reference at order=3
    sha_mod = hashlib.sha256(mod_path.read_bytes()).hexdigest()
    rng_replay = np.random.default_rng(2026)
    periods_rep, burn_rep = 24, 4
    innov = rng_replay.normal(0.0, 0.01, size=(periods_rep, len(dr_orig.shock_names)))
    innov_csv_path = tmp_path / "rbc_o3_formats_innovations.csv"
    np.savetxt(innov_csv_path, innov, delimiter=",")
    sha_innov = hashlib.sha256(innov_csv_path.read_bytes()).hexdigest()

    sim_rep = sol3.simulate(periods=periods_rep, burn=0, shocks=innov)
    sim_path_arr = (
        pd.concat([sim_rep.states, sim_rep.controls], axis=1)[list(dr_orig.variable_names)].to_numpy()
        + dr_orig.ys.loc[list(dr_orig.variable_names)].to_numpy()
    )
    replay_npz_path = tmp_path / "rbc_o3_formats_order3.npz"
    np.savez_compressed(
        replay_npz_path,
        variable_names=np.asarray(dr_orig.variable_names, dtype="U"),
        state_names=np.asarray(dr_orig.state_variables, dtype="U"),
        shock_names=np.asarray(dr_orig.shock_names, dtype="U"),
        innovations=innov,
        ys=dr_orig.ys.to_numpy(dtype=float),
        shock_cov=np.asarray(nl.shock_cov, dtype=float),
        path=sim_path_arr,
        ghx=dr_orig.ghx.to_numpy(dtype=float),
        ghu=dr_orig.ghu.to_numpy(dtype=float),
        ghxx=dr_orig.ghxx.to_numpy(dtype=float),
        ghxu=dr_orig.ghxu.to_numpy(dtype=float),
        ghuu=dr_orig.ghuu.to_numpy(dtype=float),
        ghs2=dr_orig.ghs2.to_numpy(dtype=float)[:, None],
        ghxxx=dr_orig.ghxxx.to_numpy(dtype=float),
        ghxxu=dr_orig.ghxxu.to_numpy(dtype=float),
        ghxuu=dr_orig.ghxuu.to_numpy(dtype=float),
        ghuuu=dr_orig.ghuuu.to_numpy(dtype=float),
        ghxss=dr_orig.ghxss.to_numpy(dtype=float),
        ghuss=dr_orig.ghuss.to_numpy(dtype=float),
    )
    sha_ref_npz = hashlib.sha256(replay_npz_path.read_bytes()).hexdigest()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_id": "stage2-order3-replay",
                "periods": periods_rep,
                "burn": burn_rep,
                "cases": {
                    "rbc_o3_formats_order3": {
                        "order": 3,
                        "model": "rbc_o3_formats.mod",
                        "dynare_version": "6.2",
                        "matlab_version": "puremacro-native",
                        "model_sha256": sha_mod,
                        "innovations_sha256": sha_innov,
                        "reference_sha256": sha_ref_npz,
                        "reference_file": "rbc_o3_formats_order3.npz",
                        "defines": {"HIGH_RISK": 1},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    replay_res = replay_dynare("rbc_o3_formats_order3", directory=tmp_path, atol=1e-10)
    assert replay_res.passed, replay_res.summary()

    # Single-shock order-3 model for puremacro.dynare.irf.v1 comparison
    irf_mod_path = tmp_path / "rbc_o3_1shock.mod"
    irf_mod_text = NONLINEAR_UNDERSCORE_MOD.replace(
        "varexo eps_tfp eps_pref;", "varexo eps_tfp;"
    ).replace(
        "exp(eps_pref) * c_cons^(-gamma)", "c_cons^(-gamma)"
    ).replace(
        "  var eps_pref; stderr sigma_p;\n", ""
    )
    irf_mod_path.write_text(irf_mod_text, encoding="utf-8")
    sha_irf_mod = hashlib.sha256(irf_mod_path.read_bytes()).hexdigest()
    nl_1s = read_mod(irf_mod_path, defines={"HIGH_RISK": 1})
    exec_o3 = nl_1s.execute_mod_commands().stoch_simul
    shock_name = "eps_tfp"
    shock_sd = float(np.sqrt(nl_1s.shock_cov[0, 0]))
    irfs_expected = {
        v: np.asarray(exec_o3.irfs[f"{v}_{shock_name}"].loc[range(12)], dtype=float).tolist()
        for v in nl_1s.variables
    }
    irf_ref_json = tmp_path / "irf_o3_ref.json"
    irf_ref_json.write_text(
        json.dumps(
            {
                "format": "puremacro.dynare.irf.v1",
                "dynare_version": "puremacro-native",
                "source_sha256": sha_irf_mod,
                "order": 3,
                "impact": 0,
                "periods": 12,
                "shock": shock_name,
                "shock_size": shock_sd,
                "steady_state": {v: float(exec_o3.dr.ys[v]) for v in nl_1s.variables},
                "irfs": irfs_expected,
            }
        ),
        encoding="utf-8",
    )
    irf_cmp = compare_irf_reference(irf_mod_path, irf_ref_json, tol=1e-10, order=3, defines={"HIGH_RISK": 1})
    assert irf_cmp["status"] == "PASS"


def test_pickled_npz_and_legacy_external_subprocess_flags_rejected(tmp_path: Path) -> None:
    mod_path = tmp_path / "simple.mod"
    mod_path.write_text(NONLINEAR_UNDERSCORE_MOD, encoding="utf-8")

    # Object-dtype pickled .npz must be refused by allow_pickle=False
    evil_npz = tmp_path / "pickled.npz"
    np.savez(evil_npz, payload=np.array([{"arbitrary": object()}], dtype=object))
    with pytest.raises(ValueError, match="pickle|Object arrays"):
        load_reference_bundle(evil_npz)
    with pytest.raises(ValueError, match="pickle|Object arrays"):
        run_dynare(mod_path, reference=evil_npz)

    # Legacy Octave/MATLAB flags rejected cleanly
    for bad_kw in (
        {"engine": "octave"},
        {"engine": "matlab"},
        {"executable": "/usr/local/bin/octave"},
        {"dynare_path": "/opt/dynare/matlab"},
    ):
        with pytest.raises(ValueError, match="removed|pure-Python"):
            run_dynare(mod_path, **bad_kw)

    # CLI external without --reference fails fast with code 2 without creating outdir
    untouched_out = tmp_path / "never_created"
    assert run_cli(["external", str(mod_path), "--outdir", str(untouched_out)]) == 2
    assert not untouched_out.exists()

    # CLI external WITH --reference AND --engine octave still fails with code 2
    good_npz = tmp_path / "good_ref.npz"
    export_reference_bundle(read_mod(mod_path).solve(order=1), order=1, path=good_npz)
    assert run_cli([
        "external",
        str(mod_path),
        "--reference",
        str(good_npz),
        "--engine",
        "octave",
        "--outdir",
        str(untouched_out),
    ]) == 2
    assert not untouched_out.exists()

    # CLI external WITH offline --reference alone exports pure-Python CSV summary cleanly
    offline_out = tmp_path / "offline_exported"
    assert run_cli([
        "external",
        str(mod_path),
        "--reference",
        str(good_npz),
        "--outdir",
        str(offline_out),
        "--quiet",
    ]) == 0
    assert (offline_out / "run.json").is_file()


def test_heterogeneity_json_npz_sidecars_and_complete_coverage_inspection(tmp_path: Path) -> None:
    het_mod = tmp_path / "hank_load.mod"
    het_mod.write_text(
        """
        heterogeneity_dimension households;
        var(heterogeneity=households) c a;
        varexo(heterogeneity=households) e;
        var Y R;
        varexo eps_r;
        parameters beta r_ss;
        beta = 0.98;
        r_ss = 0.02;
        load 'hh_steady_state.mat';
        model(heterogeneity=households);
          c + a = (1 + R) * a(-1) + e;
          c^(-1) - beta * (1 + R(+1)) * c(+1)^(-1) = 0 ⟂ a >= 0;
        end;
        model;
          R = r_ss + eps_r;
          Y = SUM(c);
        end;
        shocks;
          var eps_r; stderr 0.01;
        end;
        heterogeneity_solve;
        """,
        encoding="utf-8",
    )
    rep = inspect_mod(het_mod, ordered=True)
    assert rep.entry_point == "heterogeneity"
    assert rep.coverage == "complete"
    assert any(iss.code == "DATA_REQUIRED" for iss in rep.issues)
