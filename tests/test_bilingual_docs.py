"""Bilingual parity: every English user-facing doc / showcase notebook has a
Spanish counterpart, and the English entry points carry the language switcher.

Pure file-existence + a header check — fast, no imports of the package, no network.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # package root (README.md, docs/, notebooks/)

# User-facing docs that get a docs/es/<same-name> Spanish version (exact case).
_USER_DOCS = [
    "research_api.md",
    "hank_second_order.md",
    "sovereign_adaptation.md",
    "sovereign_banking.md",
    "heterogeneous_expectations.md",
    "brief_sovereign_risk.md",
    "first_brief_tariffs.md",
    "dp_modfiles.md",
    "dp_decisions.md",
    "dynamic_models.md",
    "course_growth.md",
    "course_stochastic.md",
    "course_consumption.md",
    "dp_categorical.md",
    "course_rbc.md",
    "dsge_adaptive.md",
    "dp_ha.md",
    "olg_reform.md",
    "course_hank.md",
    "dp_estimation.md",
    "dp_sensitivity.md",
    "dsge_paths.md",
    "dp_economy.md",
    "dsge_local_global.md",
    "dp_portfolio.md",
    "methods_lab.md",
    "model_validation.md",
    "pension_reform.md",
    "studies.md",
    "study_workflows.md",
    "hank_model_closure.md",
    "mcmc_diagnostics.md",
    "performance_scaling.md",
    "result_audits_extended.md",
    "dependence_bootstrap.md",

    "empirical_research.md",
    "research_workflows.md",
    "research_benchmarks.md",
    "structural_bridge.md",
    "index.md",
    "quickstart.md",
    "dsge_build.md",
    "dsge_workflows.md",
    "dsge_workbench.md",
    "dsge_nonlinear.md",
    "dsge_transitions.md",
    "dsge_global.md",
    "dsge_recursive_mod.md",
    "models.md",
    "reporting.md",
    "var.md",
    "lp.md",
    "did.md",
    "nowcast.md",
    "climate.md",
    "forecast.md",
    "tablet.md",
    "benchmarks.md",
    "national_accounts.md",
    "real_time_data.md",
    "long_panel.md",
    "CREDENTIALS.md",
    "CACHE_DB.md",
    "CONNECTOR_HEALTH.md",
    "SIGNAL_CONTRACT.md",
    "examples_gallery.md",
    "1.0_path.md",
    "lexicon_review.md",
    "VALIDATION.md",
    "ADVISORY.md",
    "narrative_sign_svar.md",
    "honest_did.md",
    "spatial.md",
    "smooth_lp.md",
    "hank_nonlinear.md",
    # puremacro.trade guides.
    "policy_simulators.md",
    "trade_accounting.md",
    "trade_welfare.md",
    "trade_policy.md",
    "trade_continuation.md",
    "trade_stability.md",
    "trade_household.md",
    "trade_distributional.md",
    "trade_ces_newton.md",
    "trade_condensed.md",
    "trade_mrio.md",
    "trade_dynamic.md",
    "trade_reallocation.md",
    "trade_gpu.md",
    "gertler_karadi.md",
    "bvar_sv.md",
    "gvar.md",
    "dsge_estimation.md",
    "dsge_higher_order.md",
    "dsge_parity_surface.md",
    "dsge_v3.md",
    "dsge_phase_c.md",
    "dsge_phase_d.md",
    "data_ecosystem.md",
    "cross_country_panels.md",
    "notebooks.md",
    "replication.md",
    "vfi_continuous_projection.md",
    "vfi_splines_and_sparse_grids.md",
    "dcegm.md",
    "vfi_continuous_equilibrium.md",
    "vfi_continuous_transition.md",
    "vfi_analytic_gradients.md",
    "deep_macro.md",
    "spatial_and_trade_ge.md",
    "causal_dml.md",
    "vfi_hjb_continuous.md",
    "real_time_latam.md",
    # The validation status page (Spanish mirror added 2026-09-22).
    "STRUCTURAL_VALIDATION_STATUS.md",
    # The stacked Newton-Krylov.
    "dsge_stacked_newton.md",
    # Guides added 2026-10-12: declarative DP, survey microdata and the registry, text as data.
    "dp.md",
    "micro_data.md",
    "text_analysis.md",
    # The monetary transmission simulator (HANK vs. RANK) and its browser lab.
    "monetary_transmission.md",
    # Local language models (puremacro.llm), added with the package.
    "local_llm.md",
    # Release announcements kit (2.0.0).
    "ANNOUNCEMENTS_2_0.md",
    # puremacro v6.0.0 flagship guides.
    "autodiff_and_protocol.md",
    "smc_inference.md",
    "hank_ssj_and_aggregate_risk.md",
    "sovereign_default.md",
    "sovereign_fiscal_rules.md",
    "distributional_lp.md",
    "network_spatial_climate_iam.md",
    # Macro-finance: returns, risk and asset-pricing tests.
    "asset_pricing.md",
    "investment_research.md",
    "investment_research_validation.md",
    "svar_and_policy_counterfactuals.md",
    "portfolio_and_macro_allocation.md",
    "macro_monitor.md",
    "hank_distributional_bridge.md",
    "trade_reallocation_incidence.md",
    "local_ci.md",
    "var_scenarios.md",
    "var_arrw.md",
    "proxy_svar_robust.md",
    "bayesian_lp.md",
    "yield_curve.md",
]



def test_readme_es_exists():
    assert (ROOT / "README.es.md").is_file(), "README.es.md missing"


def test_user_docs_have_spanish():
    missing = [d for d in _USER_DOCS if not (ROOT / "docs" / "es" / d).is_file()]
    assert not missing, f"missing docs/es/ counterparts: {missing}"


def test_user_docs_have_language_switchers():
    for doc in _USER_DOCS:
        en_file = ROOT / "docs" / doc
        if en_file.is_file():
            en_txt = en_file.read_text(encoding="utf-8")
            assert "Español" in en_txt[:600], f"Language switcher missing in docs/{doc}"

        es_file = ROOT / "docs" / "es" / doc
        if es_file.is_file():
            es_txt = es_file.read_text(encoding="utf-8")
            assert "English" in es_txt[:600], f"Language switcher missing in docs/es/{doc}"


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
