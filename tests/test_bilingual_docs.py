"""Auto-discovered bilingual documentation, Rosetta prose-symbol, and ARCHITECTURE.md guards (Q4).

Enforces:
1. Bijective 100% auto-discovered parity across `docs/*.md`, `docs/es/*.md`,
   and the English & Spanish sections of `mkdocs.yml` (`>= 146` user guides).
2. Language switchers, `#` / `##` heading structure parity, and fenced
   ` ```python ` code-block count parity across English/Spanish doc twins
   (with frozen ratchets for pre-7.2 legacy pages so zero new drift can land).
3. Synchronized release/version banners across `README.md`, `README.es.md`,
   `docs/index.md`, and `docs/es/index.md` matching `pyproject.toml`.
4. Live symbol resolution of every `puremacro` API expression in the Rosetta
   Stone comparison tables of `README.md` and `README.es.md`.
5. Complete top-level subpackage documentation coverage in `ARCHITECTURE.md`.
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import re
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
ES_DOCS_DIR = DOCS_DIR / "es"

# Legacy literal retained for AST `literal_eval` inspection by
# `tests/test_docs_hygiene_audit_fixes.py::test_new_trade_docs_are_in_the_bilingual_allowlist`.
# All parity assertions below auto-discover `docs/*.md` dynamically.
_USER_DOCS = [
    "1.0_path.md",
    "ADVISORY.md",
    "ANNOUNCEMENTS_2_0.md",
    "CACHE_DB.md",
    "CONNECTOR_HEALTH.md",
    "CREDENTIALS.md",
    "SIGNAL_CONTRACT.md",
    "STRUCTURAL_VALIDATION_STATUS.md",
    "VALIDATION.md",
    "arellano_replication.md",
    "asset_pricing.md",
    "autodiff_and_protocol.md",
    "bayesian_lp.md",
    "benchmarks.md",
    "bounded_moments.md",
    "brief_sovereign_risk.md",
    "business_risk.md",
    "bvar_sv.md",
    "causal_dml.md",
    "climate.md",
    "course_consumption.md",
    "course_growth.md",
    "course_hank.md",
    "course_rbc.md",
    "course_stochastic.md",
    "cross_country_panels.md",
    "data_ecosystem.md",
    "dcegm.md",
    "deep_macro.md",
    "dependence_bootstrap.md",
    "did.md",
    "distributional_lp.md",
    "dml_irm_iv.md",
    "dp.md",
    "dp_categorical.md",
    "dp_decisions.md",
    "dp_economy.md",
    "dp_estimation.md",
    "dp_ha.md",
    "dp_household_types.md",
    "dp_jacobians.md",
    "dp_labor.md",
    "dp_modfiles.md",
    "dp_portfolio.md",
    "dp_robustness.md",
    "dp_sensitivity.md",
    "dp_two_asset_economy.md",
    "dp_unified.md",
    "dsge_adaptive.md",
    "dsge_band_variance.md",
    "dsge_build.md",
    "dsge_estimation.md",
    "dsge_global.md",
    "dsge_higher_order.md",
    "dsge_language.md",
    "dsge_local_global.md",
    "dsge_methods.md",
    "dsge_mod_inspection.md",
    "dsge_nonlinear.md",
    "dsge_parity_surface.md",
    "dsge_paths.md",
    "dsge_phase_c.md",
    "dsge_phase_d.md",
    "dsge_recursive_mod.md",
    "dsge_stacked_newton.md",
    "dsge_transitions.md",
    "dsge_v3.md",
    "dsge_workbench.md",
    "dsge_workflows.md",
    "dynamic_models.md",
    "dynare_commitment.md",
    "dynare_comparison.md",
    "dynare_estimation_workflow.md",
    "dynare_examples.md",
    "dynare_heterogeneity.md",
    "dynare_irf_studies.md",
    "dynare_migration.md",
    "dynare_native.md",
    "dynare_pac.md",
    "dynare_policy.md",
    "dynare_port.md",
    "dynare_posterior.md",
    "dynare_reporting.md",
    "dynare_trends.md",
    "empirical_research.md",
    "equilibrium_continuation.md",
    "equilibrium_linearization.md",
    "examples_gallery.md",
    "first_brief_fiscal.md",
    "first_brief_tariffs.md",
    "forecast.md",
    "forecast_evaluation.md",
    "forecast_rankings.md",
    "gertler_karadi.md",
    "gvar.md",
    "ha_estimation.md",
    "hank_adjoint.md",
    "hank_capital.md",
    "hank_distributional_bridge.md",
    "hank_equilibrium.md",
    "hank_identification.md",
    "hank_model_closure.md",
    "hank_nonlinear.md",
    "hank_nonlinear_continuation.md",
    "hank_optimized.md",
    "hank_recursive.md",
    "hank_reduction.md",
    "hank_scenario_tree.md",
    "hank_second_order.md",
    "hank_ssj_and_aggregate_risk.md",
    "heterogeneous_expectations.md",
    "honest_did.md",
    "household_liquidity.md",
    "household_panel.md",
    "household_policy_studies.md",
    "identification_robust_inference.md",
    "incidence_comparison.md",
    "index.md",
    "investment_research.md",
    "investment_research_milestones.md",
    "investment_research_validation.md",
    "lexicon_review.md",
    "lifecycle.md",
    "local_ci.md",
    "local_llm.md",
    "long_panel.md",
    "lp.md",
    "macro_monitor.md",
    "mcmc_diagnostics.md",
    "mcp_server.md",
    "method_comparison.md",
    "methods_lab.md",
    "micro_data.md",
    "model_validation.md",
    "models.md",
    "monetary_events.md",
    "monetary_transmission.md",
    "narrative_sign_svar.md",
    "national_accounts.md",
    "network_spatial_climate_iam.md",
    "notebooks.md",
    "nowcast.md",
    "nowcast_latam_news.md",
    "occbin_mod.md",
    "olg_reform.md",
    "pension_budget.md",
    "pension_ge.md",
    "pension_refinement.md",
    "pension_reform.md",
    "pension_transition.md",
    "performance_scaling.md",
    "policy_simulators.md",
    "portfolio_and_macro_allocation.md",
    "proxy_svar_robust.md",
    "quickstart.md",
    "real_time_data.md",
    "real_time_latam.md",
    "replication.md",
    "reporting.md",
    "research_api.md",
    "research_benchmarks.md",
    "research_reliability.md",
    "research_workflows.md",
    "result_audits.md",
    "result_audits_extended.md",
    "simulation_aware_smm.md",
    "smc_inference.md",
    "smooth_lp.md",
    "sovereign_adaptation.md",
    "sovereign_banking.md",
    "sovereign_default.md",
    "sovereign_extensions_validation.md",
    "sovereign_fiscal_rules.md",
    "spatial.md",
    "spatial_and_trade_ge.md",
    "stacked_adjoint.md",
    "structural_bridge.md",
    "structural_posterior.md",
    "studies.md",
    "study_workflows.md",
    "svar_and_policy_counterfactuals.md",
    "tablet.md",
    "tariff_validation.md",
    "text_analysis.md",
    "trade_accounting.md",
    "trade_adjustment.md",
    "trade_ces_newton.md",
    "trade_condensed.md",
    "trade_continuation.md",
    "trade_distributional.md",
    "trade_dynamic.md",
    "trade_gpu.md",
    "trade_household.md",
    "trade_mrio.md",
    "trade_policy.md",
    "trade_reallocation.md",
    "trade_reallocation_incidence.md",
    "trade_stability.md",
    "trade_welfare.md",
    "two_asset_transition.md",
    "var.md",
    "var_arrw.md",
    "var_scenarios.md",
    "vfi_analytic_gradients.md",
    "vfi_continuous_equilibrium.md",
    "vfi_continuous_projection.md",
    "vfi_continuous_transition.md",
    "vfi_hjb_continuous.md",
    "vfi_splines_and_sparse_grids.md",
    "workbench_and_scorecards.md",
    "yield_curve.md",
]

# Frozen pre-7.2 ratchets: existing historical pages that predate strict inline
# switcher or 1:1 heading/code-fence parity. No newly added page may join these sets.
_LEGACY_NO_EN_SWITCHER = frozenset({
    "arellano_replication.md",
    "dsge_mod_inspection.md",
    "hank_nonlinear_continuation.md",
    "hank_optimized.md",
    "hank_reduction.md",
    "identification_robust_inference.md",
    "investment_research_milestones.md",
    "research_reliability.md",
    "result_audits.md",
    "simulation_aware_smm.md",
})
_LEGACY_NO_ES_SWITCHER = _LEGACY_NO_EN_SWITCHER - {"investment_research_milestones.md"}

_LEGACY_HEADING_DRIFT = frozenset({
    "climate.md",
    "hank_optimized.md",
    "long_panel.md",
    "lp.md",
    "mcmc_diagnostics.md",
    "models.md",
    "national_accounts.md",
    "nowcast.md",
    "real_time_data.md",
    "tablet.md",
    "var.md",
})

_LEGACY_PYTHON_FENCE_DRIFT = frozenset({
    "climate.md",
    "household_policy_studies.md",
    "long_panel.md",
    "lp.md",
    "models.md",
    "national_accounts.md",
    "nowcast.md",
    "real_time_data.md",
    "research_benchmarks.md",
    "tablet.md",
    "var.md",
})

_NAV_ENTRY_RE = re.compile(r":\s*([A-Za-z0-9_./-]+\.md)\s*$", re.MULTILINE)


def _discover_en_docs() -> set[str]:
    return {p.name for p in DOCS_DIR.glob("*.md") if p.is_file()}


def _discover_es_docs() -> set[str]:
    return {p.name for p in ES_DOCS_DIR.glob("*.md") if p.is_file()}


def _discover_mkdocs_nav_sets() -> tuple[set[str], set[str]]:
    mk_text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "\nnav:\n" in mk_text, "mkdocs.yml missing top-level `nav:` block"
    nav_body = mk_text.split("\nnav:\n", 1)[1]
    assert "English Documentation:" in nav_body
    assert "Documentación en Español:" in nav_body
    en_sec, es_sec = nav_body.split("Documentación en Español:", 1)
    en_targets = set(_NAV_ENTRY_RE.findall(en_sec))
    es_raw = set(_NAV_ENTRY_RE.findall(es_sec))
    assert all(p.startswith("es/") for p in es_raw), (
        f"Spanish mkdocs nav contains non-`es/` entry: {sorted(p for p in es_raw if not p.startswith('es/'))}"
    )
    es_targets = {p.removeprefix("es/") for p in es_raw}
    return en_targets, es_targets


def _parse_markdown_structure(text: str) -> tuple[int, int, int]:
    """Return `(h1_count, h2_count, python_fence_count)` outside fenced code blocks."""
    in_fence = False
    h1 = 0
    h2 = 0
    py_fences = 0
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                if stripped.startswith("```python"):
                    py_fences += 1
            else:
                in_fence = False
            continue
        if not in_fence:
            if line.startswith("# "):
                h1 += 1
            elif line.startswith("## "):
                h2 += 1
    return h1, h2, py_fences


def test_readme_es_exists():
    assert (ROOT / "README.es.md").is_file(), "README.es.md missing"


def test_auto_discovered_bijective_docs_and_mkdocs_nav():
    """Every `docs/*.md` has a `docs/es/*.md` twin and symmetric `mkdocs.yml` nav entries."""
    en_docs = _discover_en_docs()
    es_docs = _discover_es_docs()
    en_nav, es_nav = _discover_mkdocs_nav_sets()

    assert len(en_docs) >= 146, f"expected >= 146 user docs, discovered {len(en_docs)}"
    assert en_docs == es_docs, (
        f"EN/ES docs directory mismatch:\n"
        f"  only in docs/   : {sorted(en_docs - es_docs)}\n"
        f"  only in docs/es/: {sorted(es_docs - en_docs)}"
    )
    assert en_docs == en_nav, (
        f"docs/*.md vs mkdocs.yml English nav mismatch:\n"
        f"  unnavigated in docs/: {sorted(en_docs - en_nav)}\n"
        f"  missing on disk     : {sorted(en_nav - en_docs)}"
    )
    assert en_nav == es_nav, (
        f"mkdocs.yml English vs Spanish nav mismatch:\n"
        f"  only in EN nav: {sorted(en_nav - es_nav)}\n"
        f"  only in ES nav: {sorted(es_nav - en_nav)}"
    )


def test_auto_discovered_docs_have_language_switchers():
    en_missing = []
    es_missing = []
    for doc in sorted(_discover_en_docs()):
        en_txt = (DOCS_DIR / doc).read_text(encoding="utf-8")
        if doc not in _LEGACY_NO_EN_SWITCHER and "Español" not in en_txt[:600]:
            en_missing.append(doc)
        es_path = ES_DOCS_DIR / doc
        if es_path.is_file():
            es_txt = es_path.read_text(encoding="utf-8")
            if doc not in _LEGACY_NO_ES_SWITCHER and "English" not in es_txt[:600]:
                es_missing.append(doc)
    assert not en_missing, f"Language switcher missing in docs/: {en_missing}"
    assert not es_missing, f"Language switcher missing in docs/es/: {es_missing}"


def test_auto_discovered_docs_structural_heading_and_code_fence_parity():
    """Every EN/ES doc twin (outside the frozen legacy ratchet) matches `#`, `##`, and ```python counts."""
    heading_mismatches = []
    fence_mismatches = []
    for doc in sorted(_discover_en_docs()):
        es_path = ES_DOCS_DIR / doc
        if not es_path.is_file():
            continue
        eh1, eh2, epy = _parse_markdown_structure((DOCS_DIR / doc).read_text(encoding="utf-8"))
        sh1, sh2, spy = _parse_markdown_structure(es_path.read_text(encoding="utf-8"))
        if doc not in _LEGACY_HEADING_DRIFT and (eh1, eh2) != (sh1, sh2):
            heading_mismatches.append(f"{doc}: EN (#={eh1}, ##={eh2}) != ES (#={sh1}, ##={sh2})")
        if doc not in _LEGACY_PYTHON_FENCE_DRIFT and epy != spy:
            fence_mismatches.append(f"{doc}: EN python fences={epy} != ES python fences={spy}")

    assert not heading_mismatches, "Bilingual `#`/`##` heading drift:\n  " + "\n  ".join(heading_mismatches)
    assert not fence_mismatches, "Bilingual ```python code-fence drift:\n  " + "\n  ".join(fence_mismatches)


def test_notebooks_have_spanish_sibling():
    nb = ROOT / "notebooks"
    english = [
        p for p in list(nb.glob("*.py")) + list((nb / "course").glob("*.py"))
        if not p.name.startswith("_") and not p.stem.endswith("_es")
    ]
    assert english, "no English notebook sources found"
    missing = [p.name for p in english if not (p.parent / f"{p.stem}_es.py").is_file()]
    assert not missing, f"notebooks lacking an _es sibling: {missing}"


def test_language_switcher_in_english_readme():
    txt = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Español" in txt[:600], "language switcher missing from the top of README.md"


def test_language_switcher_in_spanish_readme():
    txt = (ROOT / "README.es.md").read_text(encoding="utf-8")
    assert "English" in txt[:600], "language switcher missing from the top of README.es.md"


def test_frontdoor_version_and_citation_banners_match_pyproject():
    """All 4 landing pages must reference the active `pyproject.toml` version with no stale 6.7.0 citation banner."""
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = cfg["project"]["version"]
    for rel in ("README.md", "README.es.md", "docs/index.md", "docs/es/index.md"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert f"**{version}**" in txt, f"{rel} missing bold active version **{version}**"
        assert f"v{version}/CITATION.cff" in txt, f"{rel} citation link not synced to v{version}/CITATION.cff"
        assert "(Version 6.7.0)" not in txt and "(versión 6.7.0)" not in txt, (
            f"{rel} still displays stale 6.7.0 primary citation block"
        )


def _resolve_puremacro_chain(parts: list[str]) -> object:
    """Resolve `['var', 'identify', 'cholesky_svar']` against `puremacro` modules & attributes."""
    obj: object = importlib.import_module(f"puremacro.{parts[0]}")
    mod_prefix = f"puremacro.{parts[0]}"
    for seg in parts[1:]:
        if hasattr(obj, seg):
            obj = getattr(obj, seg)
            mod_prefix = f"{mod_prefix}.{seg}"
        else:
            mod_prefix = f"{mod_prefix}.{seg}"
            obj = importlib.import_module(mod_prefix)
    return obj


def _extract_rosetta_code_snippets(readme_path: Path, heading_prefix: str) -> list[str]:
    text = readme_path.read_text(encoding="utf-8")
    assert heading_prefix in text, f"{readme_path.name} missing {heading_prefix!r}"
    sec = text.split(heading_prefix, 1)[1].split("\n## ", 1)[0]
    snippets: list[str] = []
    for line in sec.splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 5 or "puremacro" in cols[4].lower() and "**" in cols[4]:
            continue
        snippets.extend(re.findall(r"`([^`]+)`", cols[4]))
    assert len(snippets) >= 20, f"expected >=20 Rosetta API snippets in {readme_path.name}, got {len(snippets)}"
    return snippets


@pytest.mark.parametrize(
    ("readme_name", "heading"),
    [
        ("README.md", "## Rosetta Stone"),
        ("README.es.md", "## Piedra de Rosetta"),
    ],
)
def test_readme_rosetta_table_symbols_resolve(readme_name: str, heading: str):
    """Every `puremacro` call or CLI entry point in README Rosetta Stone tables must resolve live."""
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    console_scripts: dict[str, str] = cfg.get("project", {}).get("scripts", {})
    snippets = _extract_rosetta_code_snippets(ROOT / readme_name, heading)

    # Known local-variable receiver aliases in Rosetta examples (e.g. `m = dsge.load_mod(...)`).
    receiver_types = {
        "m": ("dsge", "LinearModel"),
    }

    unresolved: list[str] = []
    for snippet in snippets:
        first_tok = snippet.strip().split()[0]
        if first_tok in console_scripts:
            mod_name, _, func_name = console_scripts[first_tok].partition(":")
            mod = importlib.import_module(mod_name)
            if not callable(getattr(mod, func_name, None)):
                unresolved.append(f"{snippet} -> script target {console_scripts[first_tok]} not callable")
            continue

        try:
            expr = ast.parse(snippet, mode="eval").body
        except SyntaxError as exc:
            unresolved.append(f"{snippet} -> invalid Python expression: {exc}")
            continue

        # Unwrap chained calls: e.g. `vfi.VFIProblem(...).solve()` -> outer method `solve` on `vfi.VFIProblem`.
        trailing_methods: list[str] = []
        cur = expr
        while isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Attribute) and isinstance(cur.func.value, ast.Call):
                trailing_methods.insert(0, cur.func.attr)
                cur = cur.func.value
            else:
                cur = cur.func
                break

        chain: list[str] = []
        while isinstance(cur, ast.Attribute):
            chain.insert(0, cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            chain.insert(0, cur.id)
        else:
            unresolved.append(f"{snippet} -> unsupported AST root {ast.dump(cur)}")
            continue

        try:
            if chain[0] in receiver_types:
                base_cls = _resolve_puremacro_chain(list(receiver_types[chain[0]]))
                target = base_cls
                for attr in chain[1:]:
                    target = getattr(target, attr)
            else:
                target = _resolve_puremacro_chain(chain)
            if not callable(target):
                unresolved.append(f"{snippet} -> resolved {target!r} is not callable")
                continue
            for meth in trailing_methods:
                if not callable(getattr(target, meth, None)):
                    unresolved.append(f"{snippet} -> method .{meth} missing on {target!r}")
        except Exception as exc:
            unresolved.append(f"{snippet} -> {type(exc).__name__}: {exc}")

    assert not unresolved, (
        f"Unresolved API symbol(s) in {readme_name} Rosetta Stone table:\n  "
        + "\n  ".join(unresolved)
    )


def test_architecture_md_documents_all_subpackages():
    """Every top-level subpackage directory under `puremacro/` must appear in `ARCHITECTURE.md`."""
    arch_text = (ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    pkg_root = ROOT / "puremacro"
    subpackages = sorted(
        p.name
        for p in pkg_root.iterdir()
        if p.is_dir() and (p / "__init__.py").is_file() and not p.name.startswith("__")
    )
    assert len(subpackages) >= 49, f"expected >= 49 subpackages, found {len(subpackages)}"

    missing = [
        sp for sp in subpackages
        if not re.search(rf"(?:`|\b){re.escape(sp)}(?:/|`|\b)", arch_text)
    ]
    assert not missing, (
        f"Top-level puremacro subpackage(s) missing from ARCHITECTURE.md: {missing}. "
        "Document every subpackage in ARCHITECTURE.md's module tree and stability tiers."
    )
    assert "stat_tests" in arch_text, "ARCHITECTURE.md must document `puremacro.stat_tests`"
