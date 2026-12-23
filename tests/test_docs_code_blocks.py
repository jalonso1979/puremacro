"""Every fenced ``python`` block on the front-door pages and the 2.3.0 feature
pages runs verbatim.

The 2.3.0 audit found that the first code block on four of the six new feature
pages, and three of the four README quickstart sections, raised on the first
statement (wrong keyword names, attributes that did not exist, a broken
import).  This test executes the blocks exactly as a reader would copy them:
in file order, sharing one namespace per page, from a scratch working
directory so that pages which write files do not touch the repository.

Blocks whose first line starts with ``# requires:`` (Google Colab, Pyodide, a
network connection, a local LLM engine) are skipped; a fenced block that is
not valid Python is a failure -- API listings belong in ```text fences.
"""
from __future__ import annotations

import contextlib
import os
import re
import signal
import sys
from pathlib import Path

import matplotlib
import pytest

from _timing import budget

matplotlib.use("Agg")

REPO = Path(__file__).resolve().parents[1]

PAGES = [
    "docs/research_api.md",
    "docs/es/research_api.md",
    "docs/hank_second_order.md",
    "docs/es/hank_second_order.md",
    "docs/sovereign_adaptation.md",
    "docs/es/sovereign_adaptation.md",
    "docs/sovereign_banking.md",
    "docs/es/sovereign_banking.md",
    "docs/heterogeneous_expectations.md",
    "docs/es/heterogeneous_expectations.md",
    "docs/first_brief_tariffs.md",
    "docs/es/first_brief_tariffs.md",
    "docs/first_brief_fiscal.md",
    "docs/es/first_brief_fiscal.md",
    "docs/dsge_nonlinear.md",
    "docs/es/dsge_nonlinear.md",
    "docs/dsge_workbench.md",
    "docs/es/dsge_workbench.md",
    "docs/dsge_transitions.md",
    "docs/es/dsge_transitions.md",
    "docs/dsge_global.md",
    "docs/es/dsge_global.md",
    "docs/dp_decisions.md",
    "docs/es/dp_decisions.md",
    "docs/dp_modfiles.md",
    "docs/es/dp_modfiles.md",
    "docs/dynamic_models.md",
    "docs/es/dynamic_models.md",
    "docs/course_growth.md",
    "docs/es/course_growth.md",
    "docs/course_stochastic.md",
    "docs/es/course_stochastic.md",
    "docs/course_consumption.md",
    "docs/es/course_consumption.md",
    "docs/dp_categorical.md",
    "docs/es/dp_categorical.md",
    "docs/course_rbc.md",
    "docs/es/course_rbc.md",
    "docs/dsge_adaptive.md",
    "docs/es/dsge_adaptive.md",
    "docs/dp_ha.md",
    "docs/es/dp_ha.md",
    "docs/olg_reform.md",
    "docs/es/olg_reform.md",
    "docs/course_hank.md",
    "docs/es/course_hank.md",
    "docs/dp_estimation.md",
    "docs/es/dp_estimation.md",
    "docs/dp_sensitivity.md",
    "docs/es/dp_sensitivity.md",
    "docs/dsge_paths.md",
    "docs/es/dsge_paths.md",
    "docs/dp_economy.md",
    "docs/es/dp_economy.md",
    "docs/dsge_local_global.md",
    "docs/es/dsge_local_global.md",
    "docs/dp_portfolio.md",
    "docs/es/dp_portfolio.md",
    "docs/methods_lab.md",
    "docs/es/methods_lab.md",
    "docs/model_validation.md",
    "docs/es/model_validation.md",
    "docs/dsge_recursive_mod.md",
    "docs/es/dsge_recursive_mod.md",
    "docs/studies.md",
    "docs/es/studies.md",
    "docs/study_workflows.md",
    "docs/es/study_workflows.md",
    "docs/performance_scaling.md",
    "docs/es/performance_scaling.md",
    "docs/mcmc_diagnostics.md",
    "docs/es/mcmc_diagnostics.md",

    "docs/empirical_research.md",
    "docs/es/empirical_research.md",
    "docs/research_workflows.md",
    "docs/research_benchmarks.md",
    "docs/structural_bridge.md",
    "docs/es/research_workflows.md",
    "docs/es/research_benchmarks.md",
    "docs/es/structural_bridge.md",
    "README.md",
    "docs/quickstart.md",
    "docs/narrative_sign_svar.md",
    "docs/honest_did.md",
    "docs/spatial.md",
    "docs/smooth_lp.md",
    "docs/hank_nonlinear.md",
    "docs/gertler_karadi.md",
    "docs/bvar_sv.md",
    "docs/gvar.md",
    "docs/dsge_estimation.md",
    "docs/dsge_higher_order.md",
    "docs/es/dsge_higher_order.md",
    "docs/did.md",
    "docs/es/narrative_sign_svar.md",
    "docs/es/honest_did.md",
    "docs/es/spatial.md",
    # puremacro.trade guides (English and Spanish, identical code).
    "docs/trade_accounting.md",
    "docs/trade_continuation.md",
    "docs/trade_stability.md",
    "docs/es/trade_accounting.md",
    "docs/es/trade_continuation.md",
    "docs/es/trade_stability.md",
    "docs/trade_household.md",
    "docs/trade_distributional.md",
    "docs/trade_ces_newton.md",
    "docs/trade_condensed.md",
    "docs/trade_mrio.md",
    "docs/trade_dynamic.md",
    "docs/trade_reallocation.md",
    "docs/es/trade_household.md",
    "docs/es/trade_distributional.md",
    "docs/es/trade_ces_newton.md",
    "docs/es/trade_condensed.md",
    "docs/es/trade_mrio.md",
    "docs/es/trade_dynamic.md",
    "docs/es/trade_reallocation.md",
    # Caliendo-Parro, Allen-Arkolakis and the bundled OECD table (English and Spanish, identical code).
    "docs/spatial_and_trade_ge.md",
    "docs/es/spatial_and_trade_ge.md",
    "docs/policy_simulators.md",
    "docs/es/policy_simulators.md",
    "docs/es/smooth_lp.md",
    "docs/es/hank_nonlinear.md",
    "docs/es/gertler_karadi.md",
    "docs/es/bvar_sv.md",
    "docs/es/gvar.md",
    "docs/es/dsge_estimation.md",
    "docs/es/did.md",
    # The stacked Newton-Krylov (English and Spanish, identical code).
    "docs/dsge_stacked_newton.md",
    "docs/es/dsge_stacked_newton.md",
    # Declarative DP, survey microdata and text as data (English and Spanish, identical code).
    "docs/dp.md",
    "docs/micro_data.md",
    "docs/text_analysis.md",
    "docs/es/dp.md",
    "docs/es/micro_data.md",
    "docs/es/text_analysis.md",
    # The monetary transmission simulator (English and Spanish, the same calls).
    "docs/monetary_transmission.md",
    "docs/es/monetary_transmission.md",
    # Local language models: the blocks that need no model (cache mode, report) run here.
    "docs/local_llm.md",
    "docs/es/local_llm.md",
    # Macro-finance (English and Spanish, identical code).
    "docs/asset_pricing.md",
    "docs/es/asset_pricing.md",
    "docs/investment_research.md",
    "docs/es/investment_research.md",
    # The sovereign fiscal block (English and Spanish, identical code).
    "docs/sovereign_fiscal_rules.md",
    "docs/es/sovereign_fiscal_rules.md",
    # 6.7.0 guides (English and Spanish).
    "docs/local_ci.md",
    "docs/es/local_ci.md",
    "docs/var_scenarios.md",
    "docs/es/var_scenarios.md",
    "docs/var_arrw.md",
    "docs/es/var_arrw.md",
    "docs/proxy_svar_robust.md",
    "docs/es/proxy_svar_robust.md",
    "docs/bayesian_lp.md",
    "docs/es/bayesian_lp.md",
    "docs/yield_curve.md",
    "docs/es/yield_curve.md",
    # Portfolio construction (English and Spanish, identical calls).
    "docs/portfolio_and_macro_allocation.md",
    "docs/es/portfolio_and_macro_allocation.md",
    # The SVAR suite and policy counterfactuals (English and Spanish).
    "docs/svar_and_policy_counterfactuals.md",
    "docs/es/svar_and_policy_counterfactuals.md",
]

_FENCE = re.compile(r"```python\n(.*?)```", re.S)
#: Hang watchdog per block, scaled by PUREMACRO_TIMING_SCALE (SIGALRM takes whole seconds).
_PER_BLOCK_SECONDS = max(1, int(budget(120)))


def _blocks(page: str) -> list[str]:
    return _FENCE.findall((REPO / page).read_text(encoding="utf-8"))


class _Timeout(Exception):
    pass


def _alarm(signum, frame):  # pragma: no cover - only fires on a hang
    raise _Timeout("code block exceeded the per-block time budget")


@contextlib.contextmanager
def _block_timeout(seconds: int):
    """SIGALRM watchdog where the platform has one; Windows has no SIGALRM, so
    there the block simply runs without a budget (CI's job timeout still applies)."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


@pytest.mark.parametrize("page", PAGES)
def test_page_code_blocks_run_verbatim(page, tmp_path, monkeypatch):
    blocks = _blocks(page)
    assert blocks, f"{page} has no python blocks"
    monkeypatch.chdir(tmp_path)          # pages that write files write here
    namespace: dict = {"__name__": "__doc__"}
    failures = []
    for i, block in enumerate(blocks):
        first = block.strip().splitlines()[0] if block.strip() else ""
        if first.startswith("# requires:"):
            continue
        try:
            code = compile(block, f"{page}:block{i}", "exec")
        except SyntaxError as exc:  # API listings must live in ```text fences
            failures.append(f"block {i}: not valid Python ({exc.msg} at line {exc.lineno})")
            continue
        try:
            with _block_timeout(_PER_BLOCK_SECONDS):
                exec(code, namespace)
        except _Timeout as exc:
            failures.append(f"block {i}: {exc}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failures.append(f"block {i}: {type(exc).__name__}: {exc}")
        finally:
            # Close figures only when a block imported pyplot (pages without plots never do).
            pyplot = sys.modules.get("matplotlib.pyplot")
            if pyplot is not None:
                pyplot.close("all")
    assert not failures, f"{page}:\n  " + "\n  ".join(failures)
