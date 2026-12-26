"""Stage-2 PEP 562 lazy loading, DP modfile farmer_toda/backend, MCP Native Dynare, and Lab 03 tests."""
from __future__ import annotations

import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

import pytest

from tests._timing import budget
from puremacro.dp.modfile import ModelSpecError, explain_mod, solve_mod
from puremacro.mcp_server import (
    MCP_PROTOCOL_VERSION,
    PUREMACRO_MCP_PROMPTS,
    PUREMACRO_MCP_RESOURCES,
    PUREMACRO_MCP_TOOLS,
    call_tool,
    get_prompt,
    list_prompts,
    list_resources,
    read_resource,
    serve_stdio,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _probe_python(code: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


def test_pep562_lazy_import_budget_and_no_matplotlib_for_dsge_and_dp() -> None:
    dsge_probe = _probe_python(
        "import json, sys, puremacro.dsge as d; "
        "pm_mods = sorted(m for m in sys.modules if m == 'puremacro' or m.startswith('puremacro.')); "
        "print(json.dumps({'count': len(pm_mods), 'pm_mods': pm_mods, "
        "'has_mpl': 'matplotlib' in sys.modules, 'has_sio': 'scipy.io' in sys.modules}))"
    )
    assert dsge_probe["count"] <= 25, f"Too many modules on import puremacro.dsge: {dsge_probe['pm_mods']}"
    assert dsge_probe["has_mpl"] is False
    assert dsge_probe["has_sio"] is False

    dp_probe = _probe_python(
        "import json, sys, puremacro.dp as dp; "
        "pm_mods = sorted(m for m in sys.modules if m == 'puremacro' or m.startswith('puremacro.')); "
        "print(json.dumps({'count': len(pm_mods), 'pm_mods': pm_mods, "
        "'has_mpl': 'matplotlib' in sys.modules, 'has_sio': 'scipy.io' in sys.modules}))"
    )
    assert dp_probe["count"] <= 25, f"Too many modules on import puremacro.dp: {dp_probe['pm_mods']}"
    assert dp_probe["has_mpl"] is False
    assert dp_probe["has_sio"] is False


def test_all_lazy_exports_resolve_and_preserve_callable_exports() -> None:
    import puremacro.dp as dp
    import puremacro.dsge as dsge

    for sym in dsge.__all__:
        val = getattr(dsge, sym)
        assert val is not None, f"puremacro.dsge.{sym} resolved to None"

    for sym in dp.__all__:
        val = getattr(dp, sym)
        assert val is not None, f"puremacro.dp.{sym} resolved to None"

    # Submodule import must not clobber same-named callable package exports
    from puremacro.dp.economy_jacobian import economy_jacobian as _ej_fn
    from puremacro.dsge.build import LinearModel as _LM

    assert _LM is not None and callable(dsge.build)
    assert callable(dsge.steady)
    assert callable(dsge.estimate) and hasattr(dsge.estimate, "estimate_dsge")
    assert callable(dsge.particle_filter) and hasattr(dsge.particle_filter, "ParticleFilterResult")
    assert callable(dp.economy_jacobian) and dp.economy_jacobian is _ej_fn


def test_dp_modfile_farmer_toda_and_jax_backend_rejection() -> None:
    dp_src = """
    parameters beta gamma r;
    beta = 0.96;
    gamma = 2.0;
    r = 0.03;

    state a = linspace(0.05, 8.0, 20);
    exogenous y = farmer_toda(rho=0.85, sigma=0.08, n=5, mean=0.0);

    model(name='Consumption-Savings with Farmer-Toda AR(1)');
      c = (1 + r) * a + exp(y) - a(+1);
      reward = crra(c, gamma);
    end;
    constraints; c > 0; end;
    discount beta;
    solve(method=policy_iteration, backend=auto, tol=1e-8);
    """
    exp_text = explain_mod(dp_src)
    assert "Consumption-Savings with Farmer-Toda AR(1)" in exp_text
    sol = solve_mod(dp_src)
    assert sol.V.shape == (20, 5) and sol.raw.bellman_residual < 1e-8

    # Also verify ar1(..., method=farmer_toda) keyword spelling
    dp_src_kw = dp_src.replace(
        "farmer_toda(rho=0.85, sigma=0.08, n=5, mean=0.0)",
        "ar1(rho=0.85, sigma=0.08, n=5, method=farmer_toda)",
    )
    sol_kw = solve_mod(dp_src_kw)
    assert sol_kw.V.shape == (20, 5) and sol_kw.raw.bellman_residual < 1e-8

    # Legacy backend=jax must be cleanly rejected
    with pytest.raises(ModelSpecError):
        solve_mod(dp_src.replace("backend=auto", "backend=jax"))


def test_mcp_server_stdlib_only_cold_import() -> None:
    probe = _probe_python(
        "import json, sys, time; "
        "t0 = time.perf_counter(); "
        "import puremacro.mcp_server as m; "
        "dt_ms = (time.perf_counter() - t0) * 1000.0; "
        "third_party = [pkg for pkg in ('numpy', 'scipy', 'pandas', 'matplotlib') if pkg in sys.modules]; "
        "pm_sub = [k for k in sys.modules if k.startswith('puremacro.') and k != 'puremacro.mcp_server']; "
        "print(json.dumps({'dt_ms': dt_ms, 'third_party': third_party, 'pm_sub': pm_sub, 'n_tools': len(m.list_tools())}))"
    )
    assert probe["third_party"] == [], f"Third-party packages loaded on cold mcp_server import: {probe['third_party']}"
    assert probe["pm_sub"] == [], f"puremacro submodules loaded eagerly: {probe['pm_sub']}"
    assert probe["n_tools"] == 22


def test_mcp_native_dynare_dp_tools_resources_and_prompts_jsonrpc(tmp_path: Path) -> None:
    assert {"dsge_inspect_mod", "dsge_solve_and_audit", "dp_solve_mod"} <= set(PUREMACRO_MCP_TOOLS)
    assert set(PUREMACRO_MCP_RESOURCES) == {
        "puremacro://dsge/references",
        "puremacro://registry/sources",
        "puremacro://datasets/catalog",
        "puremacro://docs/signal_contract",
    }
    assert set(PUREMACRO_MCP_PROMPTS) == {
        "dynare_migration_audit",
        "empirical_to_structural_bridge",
        "empirical_to_hank_validation",
        "proxy_svar_weak_iv_audit",
        "latam_realtime_nowcast_brief",
    }

    rbc_mod = """
    var y c k a;
    varexo e;
    parameters alpha beta delta rho;
    alpha = 0.33; beta = 0.98; delta = 0.025; rho = 0.90;
    model;
      1 / c = beta * (1 / c(+1)) * (alpha * exp(a(+1)) * k^(alpha - 1) + 1 - delta);
      y = exp(a) * k(-1)^alpha;
      k = y - c + (1 - delta) * k(-1);
      a = rho * a(-1) + e;
    end;
    steady_state_model;
      a = 0;
      k = ((1 / beta - 1 + delta) / alpha)^(1 / (alpha - 1));
      y = k^alpha;
      c = y - delta * k;
    end;
    shocks; var e; stderr 0.01; end;
    """
    mod_file = tmp_path / "rbc.mod"
    mod_file.write_text(rbc_mod, encoding="utf-8")

    # 1. Direct Python MCP calls: dsge_inspect_mod, dsge_solve_and_audit (order 3, OccBin, PAC), dp_solve_mod
    insp = call_tool("dsge_inspect_mod", {"mod_path": "rbc.mod", "ordered": True}, allowed_root=tmp_path)
    assert insp["coverage"] == "complete" and insp["exit_code"] == 0

    solved_o3 = call_tool(
        "dsge_solve_and_audit",
        {"mod_text": rbc_mod, "order": 3, "irf_periods": 8, "audit": True},
    )
    assert solved_o3["route"] == "dsge" and solved_o3["order"] == 3
    assert "ghxxx" in solved_o3["decision_rules"]
    assert solved_o3["audit"]["passed"] is True

    occ_text = """
    var x r r_not;
    varexo e;
    parameters rho r_ss;
    rho = 0.7; r_ss = 0.02;
    model(linear);
      x = rho * x(-1) + e;
      r_not = r_ss + x;
      [name='tr', relax='ZLB'] r = r_not;
      [name='tr', bind='ZLB']  r = 0.0;
    end;
    steady_state_model; x = 0; r_not = r_ss; r = r_ss; end;
    occbin_constraints; name 'ZLB'; bind r < -1e-9; relax r_not > 1e-9; end;
    shocks(surprise); var e; periods 1; values (-0.04); end;
    steady; occbin_setup; occbin_solver(simul_periods=12);
    """
    occ_solved = call_tool("dsge_solve_and_audit", {"mod_text": occ_text})
    assert occ_solved["route"] == "occbin"
    assert occ_solved["converged"] is True and occ_solved["binding_periods"] >= 1
    assert occ_solved["audit"]["passed"] is True

    dp_text = """
    parameters beta r;
    beta = 0.95; r = 0.03;
    state a = linspace(0.1, 5.0, 15);
    exogenous y = farmer_toda(rho=0.8, sigma=0.05, n=3);
    model(name='mcp_dp_test');
      c = (1 + r) * a + exp(y) - a(+1);
      reward = log(c);
    end;
    constraints; c > 0; end;
    discount beta;
    solve(method=policy_iteration, tol=1e-8);
    """
    dp_res = call_tool("dp_solve_mod", {"mod_text": dp_text, "simulate_periods": 10, "seed": 7})
    assert dp_res["converged"] is True
    assert len(dp_res["simulation"]) == 10

    # 2. Resources & Prompts direct + JSON-RPC stdio framing check
    assert len(list_resources()) == 4
    for uri in PUREMACRO_MCP_RESOURCES:
        res_body = read_resource(uri)
        assert res_body["contents"][0]["uri"] == uri
        assert len(res_body["contents"][0]["text"]) > 20

    assert len(list_prompts()) == 5
    p1 = get_prompt("dynare_migration_audit", {"mod_text": rbc_mod})
    assert "dsge_inspect_mod" in p1["messages"][0]["content"]["text"]
    p2 = get_prompt("empirical_to_structural_bridge", {"shock": "mp", "target_vars": "gdp, cpi"})
    assert "score_irf_against_targets" in p2["messages"][0]["content"]["text"]

    rpc_in = "\n".join(
        json.dumps(req)
        for req in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": MCP_PROTOCOL_VERSION}},
            {"jsonrpc": "2.0", "id": 2, "method": "resources/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "puremacro://dsge/references"}},
            {"jsonrpc": "2.0", "id": 4, "method": "prompts/list"},
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "prompts/get",
                "params": {"name": "empirical_to_structural_bridge", "arguments": {"shock": "tax", "target_vars": "gdp"}},
            },
        )
    ) + "\n"
    out_buf = io.StringIO()
    assert serve_stdio(stdin=io.StringIO(rpc_in), stdout=out_buf) == 0
    rpc_out = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert [r["id"] for r in rpc_out] == [1, 2, 3, 4, 5]
    caps = rpc_out[0]["result"]["capabilities"]
    assert "tools" in caps and "resources" in caps and "prompts" in caps
    assert len(rpc_out[1]["result"]["resources"]) == 4
    refs_json = json.loads(rpc_out[2]["result"]["contents"][0]["text"])
    assert refs_json["n_references"] >= 4
    assert len(rpc_out[3]["result"]["prompts"]) == 5
    assert rpc_out[4]["result"]["messages"][0]["role"] == "user"


def test_playground_03_dynamic_dynare_lab_executes_under_10s_headless() -> None:
    lab_path = REPO_ROOT / "playground" / "03_dynamic_dynare_lab.py"
    assert lab_path.is_file()

    t0 = time.perf_counter()
    ns = runpy.run_path(str(lab_path))
    elapsed = time.perf_counter() - t0
    assert elapsed < budget(10.0), f"Lab 03 took {elapsed:.2f}s (> 10.0s budget)"
    summary = ns["LAB_SUMMARY"]
    assert summary["order3_parity_max_abs_diff"] < 1e-10
    assert summary["occbin_3constraint_binding_periods"] >= 1
    assert summary["global_euler_max_error"] < 1e-4
