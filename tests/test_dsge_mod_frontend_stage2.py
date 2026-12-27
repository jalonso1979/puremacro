"""Stage-2 Native Dynare .mod frontend, inspection, and pure-Python execution tests (Partition 1)."""
from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import (
    ModCompatibilityError,
    ModExecutionError,
    inspect_mod,
    load_mod,
    read_mod,
)
from puremacro.dsge._commitment import run_commitment
from puremacro.dsge._mod_execution import execute_mod
from puremacro.dsge._mod_text import decode_mod, source_bytes, source_hash
from puremacro.dsge._parser import parse_mod_to_dag


PARTITION_1_PRODUCTION_FILES = (
    "puremacro/dsge/_mod_text.py",
    "puremacro/dsge/_parser.py",
    "puremacro/dsge/_inspection_scripts.py",
    "puremacro/dsge/inspection.py",
    "puremacro/dsge/_mod_execution.py",
    "puremacro/dsge/_deterministic_execution.py",
    "puremacro/dsge/_reporting.py",
    "puremacro/dsge/_steady_file.py",
    "puremacro/dsge/_steady_checks.py",
    "puremacro/dsge/_steady_fsolve.py",
    "puremacro/dsge/_steady_linear.py",
    "puremacro/dsge/_steady_system.py",
    "puremacro/dsge/_external_scalar.py",
    "puremacro/dsge/_commitment.py",
    "puremacro/dsge/_commitment_parse.py",
    "puremacro/dsge/_static_commands.py",
    "puremacro/dsge/_mod_latex.py",
)

ROOT = Path(__file__).resolve().parents[1]


def test_cp1252_comments_with_quotes_and_transposes(tmp_path: Path) -> None:
    """CP1252 bytes inside %, //, /*...*/, and %{...%} comments decode cleanly even with quotes/transposes."""
    # 0x96 is CP1252 en-dash '–', 0x92 is CP1252 right single quote ’
    raw = (
        b"% Chari, Kehoe & McGrattan (2007) \x96 author's calibration note\n"
        b"var y k;\n"
        b"varexo e;\n"
        b"parameters rho alpha;\n"
        b"rho = 0.9; // persistence \x96 'baseline' value\n"
        b"alpha = 0.33; /* capital's share \x96 1959\x962004 */\n"
        b"%{\n"
        b"   Block comment with CP1252 \x96 and unmatched 'quote\n"
        b"%}\n"
        b"model;\n"
        b"  [name='Output''s law'] y = rho * y(-1) + alpha * k(-1) + e; % inline 'quote' \x96 ok\n"
        b"  k = 0.5 * k(-1) + e;\n"
        b"end;\n"
        b"shocks; var e; stderr 0.01; end;\n"
        b"M_tmp = [1, 2; 3, 4]'; % matrix transpose before CP1252 \x96 comment!\n"
        b"stoch_simul(order=1, irf=8);\n"
    )
    decoded = decode_mod(raw)
    assert "\u2013" in decoded
    assert source_bytes(decoded) == raw
    assert source_hash(decoded) == sha256(raw).hexdigest()

    mod_path = tmp_path / "cp1252_quotes.mod"
    mod_path.write_bytes(raw)
    report = inspect_mod(mod_path, ordered=True)
    assert report.coverage == "complete"
    assert report.source_hashes[str(mod_path.resolve())] == sha256(raw).hexdigest()
    assert {i.code for i in report.issues} == {"HOST_SCRIPT"}

    # Execute numerical commands natively while skipping trailing host transpose line
    res = execute_mod(mod_path, ordered=True, allow_unsupported_scripts=True)
    assert res.commands_executed == ("stoch_simul",)
    assert res.stoch_simul.irfs["y_e"].iloc[0] == pytest.approx(0.01, abs=1e-14)

    # Invalid UTF-8 inside executable code tokens or string literals MUST still raise UnicodeDecodeError
    with pytest.raises(UnicodeDecodeError):
        decode_mod(b"var y\x96bad;\nmodel; y = 0; end;\n")
    with pytest.raises(UnicodeDecodeError):
        decode_mod(b"var y;\nmodel;\n [name='bad\x96tag'] y = 0;\nend;\n")
    with pytest.raises(UnicodeDecodeError):
        decode_mod(b'var y;\n@#define msg = "bad\x96macro"\nmodel; y = 0; end;\n')


def test_sequential_steady_state_model_reassignment_and_param_update() -> None:
    """Sequential imperative reassignments and parameter updates in steady_state_model evaluate in SSA order."""
    src = """
    var y z c;
    varexo e;
    parameters rho target_z psi;
    rho = 0.8;
    target_z = 5.0;
    psi = 0.0;

    model;
      y = (1 - rho) * 2.0 + rho * y(-1) + e;
      z = psi + 0.5 * (z(-1) - psi) + 0.5 * (y - 2.0);
      c = z - 1.0;
    end;

    steady_state_model;
      A = 1.0;
      y = A + 1.0;
      A = 2.0 * A;
      unused_helper = 10.0;
      unused_helper = unused_helper + 5.0;
      z = A + y + 1.0;
      psi = target_z;
      c = psi - 1.0;
    end;

    shocks; var e; stderr 0.01; end;
    stoch_simul(order=1, irf=6);
    """
    report = inspect_mod(src, ordered=True)
    assert report.coverage == "complete"
    assert report.exit_code == 0, report.summary()

    dag = parse_mod_to_dag(src)
    assert len(dag.steady_state_steps) == 8
    assert "psi" in dag.steady_state_param_updates
    assert "psi" in dag.calibrated_parameters

    ss_map, updated_params = dag.evaluate_steady_program()
    assert ss_map["y"] == pytest.approx(2.0, abs=1e-14)
    assert ss_map["z"] == pytest.approx(5.0, abs=1e-14)
    assert ss_map["c"] == pytest.approx(4.0, abs=1e-14)
    assert updated_params["psi"] == pytest.approx(5.0, abs=1e-14)

    res = execute_mod(src, ordered=True)
    assert res.stoch_simul.dr.ys["y"] == pytest.approx(2.0, abs=1e-13)
    assert res.stoch_simul.dr.ys["z"] == pytest.approx(5.0, abs=1e-13)
    assert res.stoch_simul.dr.ys["c"] == pytest.approx(4.0, abs=1e-13)

    # Parameter override on target_z dynamically recalibrates psi and c!
    spec_override = read_mod(src, params={"target_z": 7.5})
    assert spec_override.parameter_values["psi"] == pytest.approx(7.5, abs=1e-14)
    assert spec_override.steady_state["c"] == pytest.approx(6.5, abs=1e-14)


def test_estimated_params_init_use_calibration_and_overwrite() -> None:
    """estimated_params*(use_calibration, overwrite) header options parse cleanly and backfill calibration."""
    src = """
    var y pi;
    varexo e_y e_pi;
    parameters rho kappa;
    rho = 0.75;
    kappa = 0.25;

    model(linear);
      y = rho * y(-1) + e_y;
      pi = kappa * y + 0.5 * pi(-1) + e_pi;
    end;

    shocks;
      var e_y; stderr 0.02;
      var e_pi; stderr 0.01;
    end;

    varobs y pi;

    estimated_params(overwrite);
      rho, beta_pdf, 0.7, 0.1;
      kappa, normal_pdf, 0.3, 0.05;
      stderr e_y, inv_gamma_pdf, 0.02, inf;
    end;

    estimated_params_bounds(overwrite);
      rho, 0.01, 0.99;
      kappa, 0.01, 1.50;
    end;

    estimated_params_init(use_calibration, overwrite);
      kappa, 0.28;
    end;

    stoch_simul(order=1, irf=5);
    """
    report = inspect_mod(src, ordered=True)
    assert report.coverage == "complete"
    # Parsed-only declarations emit PARSED_ONLY_DECLARATION when no estimation command runs,
    # and zero syntax/incomplete errors occur.
    assert "INSPECTION_INCOMPLETE" not in {i.code for i in report.issues}

    dag = parse_mod_to_dag(src)
    assert dag.estimated_params_init_use_calibration is True
    specs_by_name = {s.name: s for s in dag.estimated_params}
    # kappa had explicit init 0.28 in estimated_params_init; rho backfilled from calibration 0.75;
    # stderr e_y backfilled from shocks stderr 0.02!
    assert specs_by_name["kappa"].init == pytest.approx(0.28, abs=1e-14)
    assert specs_by_name["rho"].init == pytest.approx(0.75, abs=1e-14)
    assert specs_by_name["SE_e_y"].init == pytest.approx(0.02, abs=1e-14)


def test_model_backend_flags_and_perp_operator() -> None:
    """model(use_dll, bytecode, block, mfs=1) emits informational MODEL_BACKEND_IGNORED and ⟂ solves as MCP."""
    src_backend = """
    var y k;
    varexo e;
    parameters rho alpha;
    rho = 0.80;
    alpha = 0.25;

    model(use_dll, bytecode, block, mfs=1, cutoff=1e-14, kronecker);
      y = rho * y(-1) + alpha * k(-1) + e;
      k = 0.6 * k(-1) + 0.2 * y(-1) + e;
    end;

    initval; y = 0; k = 0; end;
    shocks; var e; stderr 0.01; end;
    stoch_simul(order=1, irf=10);
    """
    report = inspect_mod(src_backend, ordered=True)
    assert report.coverage == "complete"
    assert report.exit_code == 0
    assert report.compatibility()["status"] == "clear"
    info_issues = [i for i in report.issues if i.code == "MODEL_BACKEND_IGNORED"]
    assert len(info_issues) == 1
    assert info_issues[0].status == "info"
    assert info_issues[0].severity == "info"

    dag = parse_mod_to_dag(src_backend)
    assert dag.model_options["use_dll"] is True
    assert dag.model_options["bytecode"] is True
    assert dag.model_options["block"] is True
    assert dag.model_options["mfs"] == 1

    res = execute_mod(src_backend, ordered=True)
    assert res.commands_executed == ("stoch_simul",)
    assert res.stoch_simul.irfs["y_e"].iloc[0] == pytest.approx(0.01, abs=1e-14)

    # Complementarity operator ⟂ (and ASCII _|_) compiled to MCP tags and solved with perfect_foresight_solver(lmmcp)
    src_mcp = """
    var r y;
    varexo e;
    parameters rho phi;
    rho = 0.6;
    phi = 1.5;

    model;
      y = rho * y(-1) - 0.5 * r + e;
      r >= 0 \u22a5 r - phi * y = 0;
    end;

    initval; y = 0; r = 0; e = 0; end;
    steady;
    shocks;
      var e;
      periods 1 2;
      values -0.4 -0.2;
    end;
    perfect_foresight_setup(periods=15);
    perfect_foresight_solver(lmmcp, tolf=1e-10, noprint);
    """
    mcp_report = inspect_mod(src_mcp, ordered=True)
    assert mcp_report.coverage == "complete"
    assert mcp_report.exit_code == 0, mcp_report.summary()

    mcp_dag = parse_mod_to_dag(src_mcp)
    assert mcp_dag.equation_tags[1]["mcp"] == "r >= 0"

    pf_res = execute_mod(src_mcp, ordered=True)
    assert pf_res.perfect_foresight.converged
    r_path = pf_res.perfect_foresight.path["r"].to_numpy()
    y_path = pf_res.perfect_foresight.path["y"].to_numpy()
    # In periods 1-2, negative demand shock pushes desired rate phi*y < 0, so ZLB binds at r = 0!
    assert np.min(r_path) >= -1e-10
    assert abs(r_path[0]) < 1e-10
    assert y_path[0] < -0.3
    # U+27C2 (⟂ PERPENDICULAR, used across Dynare 7.2 lmmcp/ep/lcp .mod files) and ASCII _|_ produce identical tags & solutions
    src_u27c2 = src_mcp.replace("\u22a5", "\u27c2")
    assert inspect_mod(src_u27c2, ordered=True).exit_code == 0
    u27c2_dag = parse_mod_to_dag(src_u27c2)
    assert u27c2_dag.equation_tags[1]["mcp"] == "r >= 0"
    u27c2_res = execute_mod(src_u27c2, ordered=True)
    np.testing.assert_allclose(u27c2_res.perfect_foresight.path["r"].to_numpy(), r_path, rtol=0, atol=1e-13)
    ascii_dag = parse_mod_to_dag(src_mcp.replace("\u22a5", "_|_"))
    assert ascii_dag.equation_tags[1]["mcp"] == "r >= 0"


def test_display_flags_loglinear_lmmcp_and_options_underscore(tmp_path: Path) -> None:
    """Display flags, stoch_simul(loglinear), options_., set_param_value, write_equation_tags, and multi-line report."""
    src = """
    var y k z;
    varexo e;
    parameters alpha beta delta rho;
    alpha = 0.33;
    beta = 0.96;
    delta = 0.10;
    rho = 0.80;

    model;
      [name='Euler'] 1 / (y - k + (1 - delta) * k(-1)) = beta * (1 / (y(+1) - k(+1) + (1 - delta) * k)) * (alpha * exp(z(+1)) * k^(alpha - 1) + 1 - delta);
      [name='Production'] y = exp(z) * k(-1)^alpha;
      [name='TFP'] z = rho * z(-1) + e;
    end;

    steady_state_model;
      z = 0.001; // strictly positive steady state for all variables to test exact Jacobian scaling
      k = ((1 / beta - (1 - delta)) / (alpha * exp(z)))^(1 / (alpha - 1));
      y = exp(z) * k^alpha;
    end;

    shocks; var e; stderr 0.01; end;

    options_.qz_criterium = 1 + 1e-6;
    options_.TeX = 1;
    options_.noprint = 1;
    options_.irf = 12;
    options_.order = 1;

    set_dynare_seed('default');
    steady(solve_algo=2, maxit=200, HomotopySteps=4, noprint);
    check(noprint);
    write_latex_dynamic_model(write_equation_tags);
    write_latex_original_model(write_equation_tags);

    stoch_simul(irf=12, nograph, nodisplay, noprint, tex, graph_format=(eps, pdf), contemporaneous_correlation) y k;
    stoch_simul(order=1, loglinear, irf=12, nograph, nodisplay, noprint, nomoments, nofunctions, nocorr, nodecomposition) y k;
    set_param_value('rho', 0.50);
    stoch_simul(order=1, loglinear, irf=12, nograph) y k;
    """
    report = inspect_mod(src, ordered=True)
    assert report.coverage == "complete"
    assert report.exit_code == 0, report.summary()

    opt_stmts = [s for s in report.statements if s.category == "options_assignment"]
    assert [s.name for s in opt_stmts] == [
        "options_.qz_criterium",
        "options_.TeX",
        "options_.noprint",
        "options_.irf",
        "options_.order",
    ]

    res = execute_mod(src, ordered=True)
    assert res.commands_executed == (
        "steady",
        "check",
        "write_latex_dynamic_model",
        "write_latex_original_model",
        "stoch_simul",
        "stoch_simul",
        "set_param_value",
        "stoch_simul",
    )

    # Verify LaTeX equation tags
    tex_dyn = res.invocations[2].result
    tex_orig = res.invocations[3].result
    assert "[name='Euler']" in tex_dyn and r"\tag{Euler}" in tex_dyn
    assert "[name='Production']" in tex_orig and r"\tag{Production}" in tex_orig

    # Verify exact steady-state ratio Jacobian scaling for stoch_simul(loglinear) vs level stoch_simul
    level_sim = res.invocations[4].result
    log_sim = res.invocations[5].result
    log_sim_rho05 = res.invocations[7].result

    y_bar = float(level_sim.dr.ys["y"])
    k_bar = float(level_sim.dr.ys["k"])
    assert log_sim.dr.ys["y"] == pytest.approx(np.log(y_bar), abs=1e-13)
    assert log_sim.dr.ys["k"] == pytest.approx(np.log(k_bar), abs=1e-13)

    # Impact IRF in loglinear mode equals level impact IRF divided by steady state!
    np.testing.assert_allclose(
        log_sim.irfs["y_e"].to_numpy(),
        level_sim.irfs["y_e"].to_numpy() / y_bar,
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        log_sim.irfs["k_e"].to_numpy(),
        level_sim.irfs["k_e"].to_numpy() / k_bar,
        rtol=0,
        atol=1e-12,
    )
    # ghx_log[y, k] == ghx_level[y, k] * (k_bar / y_bar)
    assert log_sim.dr.ghx.loc["y", "k"] == pytest.approx(
        level_sim.dr.ghx.loc["y", "k"] * (k_bar / y_bar), abs=1e-12
    )
    assert log_sim.dr.ghu.loc["y", "e"] == pytest.approx(
        level_sim.dr.ghu.loc["y", "e"] / y_bar, abs=1e-12
    )
    # Contemporaneous correlation matrix is present
    assert level_sim.theoretical_moments.correlation is not None
    # After set_param_value('rho', 0.50), persistence of y_e response drops sharply at h=3
    assert abs(log_sim_rho05.irfs["y_e"].iloc[3]) < abs(log_sim.irfs["y_e"].iloc[3])

    # Requesting loglinear on a non-positive variable raises ModExecutionError
    bad_log = src.replace("y k;", "y k z;")
    with pytest.raises(ModExecutionError, match="strictly positive steady-state"):
        execute_mod(bad_log, ordered=True)

    # Unknown options_. assignment emits UNSUPPORTED_OPTIONS_ASSIGNMENT
    bad_opt_rep = inspect_mod(
        "var y; varexo e; model; y = 0.5*y(-1) + e; end; options_.nonexistent_knob = 1; stoch_simul(order=1);",
        ordered=True,
    )
    assert "UNSUPPORTED_OPTIONS_ASSIGNMENT" in {i.code for i in bad_opt_rep.issues}

    # Multi-line dseries & extended addGraph kwargs in _reporting.py + kinked lmmcp without [mcp] tags
    src_report = """
    var y x;
    varexo e;
    parameters rho;
    rho = 0.7;
    model;
      y = rho * y(-1) + e;
      x = 0.5 * y;
    end;
    initval; y = 0; x = 0; end;
    shocks; var e; stderr 0.01; end;
    stoch_simul(order=1, irf=8);
    send_irfs_to_workspace;
    s_both = dseries();
    s_both = [s_both ...
              dseries(100*y_e, 1990Q1, 'y_pct'),
              dseries(100*x_e, 1990Q1, 'x_pct')];
    r = report();
    r = r.addPage('title', 'Quarterly Responses');
    r = r.addSection('cols', 1);
    r = r.addGraph('data', s_both, 'title', 'Scaled IRFs', 'showGrid', true, 'zeroLine', true, 'lineWidth', 1.5, 'xrange', '1990Q1:1991Q4');
    r = r.addSection('cols', 1);
    r = r.addTable('title', 'IRF Table', 'precision', 3, 'range', 1990Q1:1990Q4);
    r = r.addSeries('data', s_both.y_pct);
    r = r.addSeries('data', s_both.x_pct);
    r.write();
    r.compile();
    """
    rep_report = inspect_mod(src_report, ordered=True)
    assert rep_report.coverage == "complete"
    assert rep_report.exit_code == 0, rep_report.summary()
    rep_res = execute_mod(src_report, ordered=True)
    assert rep_res.report is not None
    assert rep_res.report.pages == 1
    assert set(rep_res.report.series) == {"s_both.y_pct", "s_both.x_pct"}
    assert list(rep_res.report.tables[0].columns) == ["y_pct", "x_pct"]
    assert rep_res.report.pdf[:4] == b"%PDF"

    # Kinked max() model with perfect_foresight_solver(lmmcp) and no [mcp] tags (Stock_SIR_2020 pattern)
    src_sir = """
    var y;
    varexo e;
    model; y = max(0, 0.5 * y(-1) + e); end;
    initval; y = 0; e = 0; end;
    shocks; var e; periods 1 2; values -0.2 0.4; end;
    perfect_foresight_setup(periods=6);
    perfect_foresight_solver(lmmcp, noprint);
    """
    assert inspect_mod(src_sir, ordered=True).exit_code == 0
    sir_res = execute_mod(src_sir, ordered=True)
    assert sir_res.perfect_foresight.converged
    assert sir_res.perfect_foresight.path["y"].iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert sir_res.perfect_foresight.path["y"].iloc[1] == pytest.approx(0.4, abs=1e-12)


def test_inspection_complete_coverage_on_host_scripts_and_block_errors() -> None:
    """Complete-coverage inspection across command-form MATLAB lines, control blocks, commitment tails, and block errors."""
    src_host = """
    var y pi R;
    varexo e;
    parameters rho phi;
    rho = 0.8;
    phi = 1.5;

    model(linear);
      y = rho * y(-1) - 0.2 * (R - pi(+1)) + e;
      pi = 0.5 * pi(+1) + 0.3 * y;
      R = phi * pi;
    end;

    shocks;
      var e; stderr 0.01;
      skew e = 0.25;
    end;

    steady_state_model;
      [y, pi] = deal_pair(0);
      R = 0;
    end;

    stoch_simul(order=1, irf=10);

    disp 'Completed simulation'
    R
    figure('Name', 'IRFs')
    subplot(2, 1, 1)
    title 'Output and Inflation'
    legend 'y' 'pi'
    if rho > 0.5
      for jj = 1:3
        optim_weights;
          y 1;
          pi 1;
        end;
      end
    end
    try
      saveas(gcf, 'out.pdf')
    catch
      warning 'no figure'
    end
    """
    report = inspect_mod(src_host, ordered=True)
    assert report.coverage == "complete"
    issue_codes = {i.code for i in report.issues}
    assert "BLOCK_STATEMENT_UNSUPPORTED" in issue_codes
    assert "HOST_SCRIPT" in issue_codes
    assert "INSPECTION_INCOMPLETE" not in issue_codes

    # Duplicate symbol declarations and duplicate OSR weights recover with complete coverage
    src_dup = """
    var y x y;
    varexo e;
    parameters rho phi;
    rho = 0.7;
    phi = 1.5;
    model(linear);
      y = rho * y(-1) - 0.2 * x + e;
      x = phi * y;
    end;
    shocks; var e; stderr 1; end;
    optim_weights;
      y 1;
      y 2;
    end;
    osr_params phi;
    osr;
    """
    dup_rep = inspect_mod(src_dup, ordered=True)
    assert dup_rep.coverage == "complete"
    assert {"DUPLICATE_DECLARATION", "DUPLICATE_OSR_WEIGHT"} <= {i.code for i in dup_rep.issues}

    # Ramsey commitment with set_param_value, repeated initval, display flags, and trailing if...end host script
    src_commit = """
    var pi x i;
    varexo e;
    parameters beta kappa sigma rho;
    beta = 0.99;
    kappa = 0.125;
    sigma = 1.0;
    rho = 0.8;

    model;
      pi = beta * pi(+1) + kappa * x + e;
      x = x(+1) - (1 / sigma) * (i - pi(+1));
    end;

    initval; pi = 0; x = 0; end;
    initval; i = 0; end;

    shocks; var e; stderr 0.01; end;

    planner_objective(pi^2 + 0.25 * x^2);
    ramsey_model(instruments=(i), planner_discount=beta);
    stoch_simul(order=1, irf=12, nograph, noprint, nodisplay, TeX, graph_format=(eps, pdf));
    evaluate_planner_objective;
    set_param_value('kappa', 0.25);
    stoch_simul(order=1, irf=12, nograph, noprint);
    if beta < 1
      figure;
      title 'Ramsey IRFs'
    end
    """
    commit_rep = inspect_mod(src_commit, ordered=True)
    assert commit_rep.entry_point == "commitment"
    assert commit_rep.coverage == "complete"
    assert {i.code for i in commit_rep.issues} == {"HOST_SCRIPT"}

    # Execute the multi-run commitment program natively via theoretical_only / allow_unsupported_scripts
    commit_res = run_commitment(commit_rep, theoretical_only=True)
    assert commit_res.commands_executed == (
        "ramsey_model",
        "stoch_simul",
        "evaluate_planner_objective",
        "set_param_value",
        "stoch_simul",
    )
    irf_k1 = commit_res.invocations[1].result.irfs["pi_e"].iloc[0]
    irf_k2 = commit_res.invocations[4].result.irfs["pi_e"].iloc[0]
    assert irf_k1 != pytest.approx(irf_k2)


def test_zero_subprocess_and_lazy_matplotlib_contract() -> None:
    """Zero subprocess imports exist in Partition-1 files and cold execution loads zero matplotlib modules."""
    for rel in PARTITION_1_PRODUCTION_FILES:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"Forbidden subprocess import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", f"Forbidden from subprocess import in {rel}"

    probe = (
        # CPython 3.11 on Windows may run "ver" on the first platform
        # lookup (including pandas import). Cache only the OS identity
        # before the audit hook. PureMacro imports and solves stay guarded.
        "import sys\n"
        "if sys.platform == 'win32':\n"
        "    import platform\n"
        "    platform.machine()\n"
        "def _guard(event, args):\n"
        "    if event in {'subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.spawn', 'os.exec'}:\n"
        "        raise RuntimeError(f'Forbidden process spawn: {event}')\n"
        "sys.addaudithook(_guard)\n"
        "from puremacro.dsge._mod_execution import execute_mod\n"
        "res = execute_mod("
        "'var y; varexo e; parameters r; r=0.8; model; y=r*y(-1)+e; end; "
        "initval; y=0; end; shocks; var e; stderr 0.01; end; stoch_simul(order=1, irf=5);', "
        "ordered=True)\n"
        "assert res.commands_executed == ('stoch_simul',)\n"
        "assert not any(m == 'matplotlib' or m.startswith('matplotlib.') for m in sys.modules)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
