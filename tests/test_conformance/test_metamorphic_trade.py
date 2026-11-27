"""Metamorphic and accounting conformance tests for ``puremacro.trade``.

Covers exact mathematical invariants:
1. Hicksian EV% invariance to common price / numeraire rescaling:
   - Currency/table unit rescaling (``c * data``): Hicksian ``ev_pct_consumption``,
     ``ev_pct_gdp``, ``utility_ratio``, and ``price_index`` are strictly invariant
     while nominal value levels scale linearly by ``c``.
   - Numeraire choice invariance via country-ordering permutation under
     ``foreign_saving_units="world_income"`` (changing which country/sector
     pins the price numeraire ``p[0] = 1``).
   - Degree-zero homogeneity of real quantities and zero physical residuals
     under common price/income rescaling ``(p, r, w, T, XN) -> scale * (...)``
     in ``puremacro.trade._accounting.evaluate`` with ``world_income`` closure.
   - Zero-shock identity and baseline/counterfactual reversal symmetry.
2. Resource and national-account identities across Leontief (``sigma=0``) and
   CES (``sigma=1.5``) production and both foreign-saving closures:
   - Full goods market clearing (including sector 0 omitted from solver residuals
     via Walras' law);
   - Factor market clearing (labour and capital) and Cobb-Douglas cost shares;
   - Global foreign-balance sum-to-zero, country net exports == foreign saving,
     and world trade balance sum;
   - Government budget balance (production taxes + final-use taxes + bilateral
     producer-price duties);
   - Household budget identity and GDP income-expenditure-output equality;
   - Hicksian Shapley attribution and fiscal-transfer decomposition identities.
3. Known Geary-Khamis (GK) welfare metric defect kept as ``xfail(strict=True)``:
   - Without an explicit fixed ``base_equilibrium``, default
     ``evaluate_national_welfare(..., metric="geary_khamis")`` scales linearly
     with a uniform nominal price/income rescale (1.05x) instead of being
     homogeneous of degree zero.
"""
from __future__ import annotations

import numpy as np
import pytest

from puremacro.trade import (
    TariffScenario,
    calibrate_trade_model,
    combine_scenarios,
    compute_hicksian_welfare,
    evaluate_national_welfare,
    pack_equilibrium_vector,
    run_scenario,
    solve_trade_equilibrium,
)
from puremacro.trade._accounting import evaluate as evaluate_consistent
from puremacro.trade.data import synthetic_codes, synthetic_icio_table


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_3x2_scenario_pair():
    """Balanced 3-country, 2-sector ICIO table with asymmetric tariff shock."""
    nc, ns, nfd = 3, 2, 3
    countries, sectors = synthetic_codes(nc, ns)
    data = synthetic_icio_table(nc, ns, nfd=nfd, seed=42)
    scen = combine_scenarios(
        [
            TariffScenario("C01", {("C02", "*"): 0.15, ("C03", "S01"): 0.10}, name="c01"),
            TariffScenario("C02", {("C01", "*"): 0.25, ("C03", "*"): 0.20}, name="c02"),
        ],
        name="asymmetric_tariffs",
    )
    return data, nc, ns, nfd, countries, sectors, scen


# ---------------------------------------------------------------------------
# 1. Hicksian EV% Invariance to Common Price / Numeraire Rescaling
# ---------------------------------------------------------------------------


class TestTradeHicksianEVScaleAndNumeraireInvariance:
    """Hicksian EV% is invariant under unit-of-account and numeraire rescaling."""

    @pytest.mark.parametrize("sigma", [0.0, 1.5])
    @pytest.mark.parametrize("foreign_saving_units", ["numeraire", "world_income"])
    @pytest.mark.parametrize("scale", [0.01, 250.0])
    def test_hicksian_ev_pct_invariant_to_table_currency_rescale(
        self,
        sigma: float,
        foreign_saving_units: str,
        scale: float,
    ) -> None:
        data, nc, ns, nfd, countries, sectors, scen = _build_3x2_scenario_pair()

        calib_base = calibrate_trade_model(
            data, ns=ns, nc=nc, nfd=nfd, country_codes=countries, sector_codes=sectors
        )
        base_0 = solve_trade_equilibrium(
            calib_base,
            sigma=sigma,
            foreign_saving_units=foreign_saving_units,
            tol=1e-10,
        )
        cf_0 = run_scenario(
            calib_base,
            scen,
            sigma=sigma,
            foreign_saving_units=foreign_saving_units,
            tol=1e-10,
        )
        assert base_0.converged and cf_0.converged

        calib_sc = calibrate_trade_model(
            data * scale,
            ns=ns,
            nc=nc,
            nfd=nfd,
            country_codes=countries,
            sector_codes=sectors,
        )
        tol_sc = 1e-10 * scale
        base_sc = solve_trade_equilibrium(
            calib_sc,
            sigma=sigma,
            foreign_saving_units=foreign_saving_units,
            tol=tol_sc,
        )
        cf_sc = run_scenario(
            calib_sc,
            scen,
            sigma=sigma,
            foreign_saving_units=foreign_saving_units,
            tol=tol_sc,
        )
        assert base_sc.converged and cf_sc.converged

        for cats in ((0,), (0, 2)):
            for c_code in countries:
                w0 = compute_hicksian_welfare(
                    calib_base,
                    cf_0,
                    base_result=base_0,
                    target_country=c_code,
                    consumption_categories=cats,
                    tol=1e-8,
                )
                w_sc = compute_hicksian_welfare(
                    calib_sc,
                    cf_sc,
                    base_result=base_sc,
                    target_country=c_code,
                    consumption_categories=cats,
                    tol=1e-8,
                )

                # Scale-free percentages and dimensionless indices must be invariant
                assert w_sc.ev_pct_consumption == pytest.approx(
                    w0.ev_pct_consumption, rel=1e-8, abs=1e-8
                )
                assert w_sc.ev_pct_gdp == pytest.approx(w0.ev_pct_gdp, rel=1e-8, abs=1e-8)
                assert w_sc.utility_ratio == pytest.approx(
                    w0.utility_ratio, rel=1e-9, abs=1e-9
                )
                assert w_sc.price_index == pytest.approx(
                    w0.price_index, rel=1e-9, abs=1e-9
                )

                # Money-metric levels scale linearly with the unit of account
                for field in (
                    "ev",
                    "cv",
                    "consumption_base",
                    "consumption_counterfactual",
                    "price_effect",
                    "factor_income_effect",
                    "fiscal_transfer_effect",
                    "tariff_rebate_effect",
                    "domestic_tax_rebate_effect",
                ):
                    assert getattr(w_sc, field) == pytest.approx(
                        getattr(w0, field) * scale,
                        rel=1e-8,
                        abs=1e-8 * max(1.0, scale),
                    )

                # evaluate_national_welfare(..., metric="hicksian_ev") / base consumption == ev_pct
                ev_eval = evaluate_national_welfare(
                    calib_sc,
                    cf_sc,
                    country_idx=c_code,
                    metric="hicksian_ev",
                    base_equilibrium=base_sc,
                    consumption_categories=cats,
                )
                assert 100.0 * ev_eval / w_sc.consumption_base == pytest.approx(
                    w0.ev_pct_consumption, rel=1e-8, abs=1e-8
                )

    @pytest.mark.parametrize("sigma", [0.0, 1.5])
    def test_hicksian_ev_pct_invariant_to_numeraire_switch_under_world_income(
        self, sigma: float
    ) -> None:
        """Permuting countries shifts the numeraire p[0] = 1 across countries/sectors;
        under foreign_saving_units='world_income', EV% and real allocations are invariant."""
        data, nc, ns, nfd, countries, sectors, scen = _build_3x2_scenario_pair()
        calib = calibrate_trade_model(
            data, ns=ns, nc=nc, nfd=nfd, country_codes=countries, sector_codes=sectors
        )
        assert np.max(np.abs(calib.invforT)) > 1e-2  # nontrivial foreign saving

        perm_c = [1, 2, 0]
        row_idx = [c * ns + s for c in perm_c for s in range(ns)] + [
            nc * ns,
            nc * ns + 1,
            nc * ns + 2,
        ]
        col_idx = [c * ns + s for c in perm_c for s in range(ns)] + [
            nc * ns + c * nfd + f for c in perm_c for f in range(nfd)
        ]
        data_perm = data[np.ix_(row_idx, col_idx)]
        countries_perm = [countries[i] for i in perm_c]
        calib_perm = calibrate_trade_model(
            data_perm,
            ns=ns,
            nc=nc,
            nfd=nfd,
            country_codes=countries_perm,
            sector_codes=sectors,
        )

        base_0 = solve_trade_equilibrium(
            calib, sigma=sigma, foreign_saving_units="world_income", tol=1e-11
        )
        cf_0 = run_scenario(
            calib, scen, sigma=sigma, foreign_saving_units="world_income", tol=1e-11
        )
        base_p = solve_trade_equilibrium(
            calib_perm, sigma=sigma, foreign_saving_units="world_income", tol=1e-11
        )
        cf_p = run_scenario(
            calib_perm, scen, sigma=sigma, foreign_saving_units="world_income", tol=1e-11
        )
        assert base_0.converged and cf_0.converged and base_p.converged and cf_p.converged

        # Real outputs permuted match across numeraire choices
        np.testing.assert_allclose(
            cf_p.y_sol[0], cf_0.y_sol[0][:, perm_c], rtol=1e-9, atol=1e-9
        )
        np.testing.assert_allclose(
            cf_p.c_fd[0], cf_0.c_fd[0][:, perm_c], rtol=1e-9, atol=1e-9
        )

        # EV% and utility ratios match for every country
        for c_code in countries:
            w0 = compute_hicksian_welfare(
                calib, cf_0, base_result=base_0, target_country=c_code
            )
            wp = compute_hicksian_welfare(
                calib_perm, cf_p, base_result=base_p, target_country=c_code
            )
            assert wp.ev_pct_consumption == pytest.approx(
                w0.ev_pct_consumption, rel=1e-8, abs=1e-8
            )
            assert wp.ev_pct_gdp == pytest.approx(w0.ev_pct_gdp, rel=1e-8, abs=1e-8)
            assert wp.utility_ratio == pytest.approx(w0.utility_ratio, rel=1e-9, abs=1e-9)

    @pytest.mark.parametrize("sigma", [0.0, 1.5])
    @pytest.mark.parametrize("price_scale", [0.37, 4.5])
    def test_consistent_accounting_homogeneity_under_common_price_rescale(
        self, sigma: float, price_scale: float
    ) -> None:
        """Scaling (p, r, w, T, XN) by lambda with real y fixed preserves real allocations
        and leaves all physical equilibrium residuals zero under world_income closure."""
        data, nc, ns, nfd, countries, sectors, scen = _build_3x2_scenario_pair()
        calib = calibrate_trade_model(
            data, ns=ns, nc=nc, nfd=nfd, country_codes=countries, sector_codes=sectors
        )
        cf = run_scenario(
            calib, scen, sigma=sigma, foreign_saving_units="world_income", tol=1e-11
        )
        assert cf.converged

        ta = cf.metadata["intermediate_tariff_multipliers"]
        tf = cf.metadata["final_tariff_multipliers"]
        base_block = evaluate_consistent(
            cf.x_sol,
            calib,
            ta,
            tf,
            None,
            None,
            sigma=sigma,
            foreign_saving_units="world_income",
        )
        x_rescaled = pack_equilibrium_vector(
            cf.p_sol * price_scale,
            cf.y_sol,
            cf.r_sol * price_scale,
            cf.w_sol * price_scale,
            cf.T_sol * price_scale,
            cf.XN_sol * price_scale,
        )
        scaled_block = evaluate_consistent(
            x_rescaled,
            calib,
            ta,
            tf,
            None,
            None,
            sigma=sigma,
            foreign_saving_units="world_income",
        )

        # Real allocations are homogeneous of degree zero in nominal prices/incomes
        for real_key in ("Z", "F", "c", "labor", "capital"):
            np.testing.assert_allclose(
                scaled_block[real_key], base_block[real_key], rtol=1e-10, atol=1e-10
            )
        # Nominal prices, incomes, and revenues scale linearly by price_scale
        for nom_key in ("p", "pp", "Q", "P", "income", "expenditure", "tariffs", "government"):
            np.testing.assert_allclose(
                scaled_block[nom_key],
                base_block[nom_key] * price_scale,
                rtol=1e-10,
                atol=1e-10,
            )
        # All physical market-clearing and budget equations remain satisfied
        assert float(np.max(np.abs(scaled_block["physical_residuals"]))) < 1e-9

    def test_hicksian_zero_shock_and_state_reversal_symmetries(self) -> None:
        data, nc, ns, nfd, countries, sectors, scen = _build_3x2_scenario_pair()
        calib = calibrate_trade_model(
            data, ns=ns, nc=nc, nfd=nfd, country_codes=countries, sector_codes=sectors
        )
        base = solve_trade_equilibrium(calib, tol=1e-11)
        cf = run_scenario(calib, scen, tol=1e-11)

        for c_code in countries:
            zero_w = compute_hicksian_welfare(
                calib, base, base_result=base, target_country=c_code
            )
            assert zero_w.ev == 0.0
            assert zero_w.cv == 0.0
            assert zero_w.ev_pct_consumption == 0.0
            assert zero_w.utility_ratio == pytest.approx(1.0, abs=1e-14)

            fwd = compute_hicksian_welfare(
                calib, cf, base_result=base, target_country=c_code
            )
            rev = compute_hicksian_welfare(
                calib, base, base_result=cf, target_country=c_code
            )
            assert rev.ev == pytest.approx(-fwd.cv, rel=1e-10, abs=1e-10)
            assert rev.cv == pytest.approx(-fwd.ev, rel=1e-10, abs=1e-10)
            assert rev.utility_ratio == pytest.approx(
                1.0 / fwd.utility_ratio, rel=1e-10, abs=1e-10
            )


# ---------------------------------------------------------------------------
# 2. Resource & National-Account Identities
# ---------------------------------------------------------------------------


class TestTradeResourceAccountIdentities:
    """Exact conservation and national-account identities on solved equilibria."""

    @pytest.mark.parametrize("sigma", [0.0, 1.5])
    @pytest.mark.parametrize("foreign_saving_units", ["numeraire", "world_income"])
    def test_full_resource_and_national_account_identities(
        self, sigma: float, foreign_saving_units: str
    ) -> None:
        data, nc, ns, nfd, countries, sectors, scen = _build_3x2_scenario_pair()
        calib = calibrate_trade_model(
            data, ns=ns, nc=nc, nfd=nfd, country_codes=countries, sector_codes=sectors
        )
        base = solve_trade_equilibrium(
            calib, sigma=sigma, foreign_saving_units=foreign_saving_units, tol=1e-11
        )
        cf = run_scenario(
            calib, scen, sigma=sigma, foreign_saving_units=foreign_saving_units, tol=1e-11
        )
        assert base.converged and cf.converged

        for res in (base, cf):
            n = nc * ns
            p_vec = res.p_sol.ravel(order="F")
            y_vec = res.y_sol.ravel(order="F")
            Z_mat = res.intermediate_flows.reshape(n, n, order="F")
            F_mat = res.final_demand_flows.reshape(n, nfd * nc, order="F")

            # 1. Goods market clearing for EVERY good (including numeraire index 0)
            goods_balance = y_vec - Z_mat.sum(axis=1) - F_mat.sum(axis=1)
            np.testing.assert_allclose(goods_balance, 0.0, atol=1e-9)

            # 2. Re-evaluated accounting block checks factors, cost shares, and budgets
            ta = res.metadata["intermediate_tariff_multipliers"]
            tf = res.metadata["final_tariff_multipliers"]
            blk = evaluate_consistent(
                res.x_sol,
                calib,
                ta,
                tf,
                None,
                None,
                sigma=sigma,
                foreign_saving_units=foreign_saving_units,
            )

            # Factor market clearing per country
            np.testing.assert_allclose(
                blk["labor"].sum(axis=1).ravel(), calib.l_endow.ravel(), atol=1e-9
            )
            np.testing.assert_allclose(
                blk["capital"].sum(axis=1).ravel(), calib.k_endow.ravel(), atol=1e-9
            )

            # Cobb-Douglas factor-share first-order condition: (r K_sc) / (w L_sc) = alpha / (1 - alpha)
            factor_ratio = (res.r_sol * blk["capital"]) / (res.w_sol * blk["labor"])
            expected_ratio = calib.alpha / (1.0 - calib.alpha)
            np.testing.assert_allclose(factor_ratio, expected_ratio, rtol=1e-9, atol=1e-9)

            # 3. Global foreign balance sum-to-zero and bilateral trade identity
            B = blk["B"].ravel()
            assert float(np.sum(B)) == pytest.approx(0.0, abs=1e-11)
            np.testing.assert_allclose(res.exports - res.imports, B, atol=1e-9)
            assert float(np.sum(res.exports)) == pytest.approx(
                float(np.sum(res.imports)), abs=1e-9
            )

            # 4. Government budget identity: T == production_tax + final_tax + tariffs
            prod_tax = blk["production_tax"].sum(axis=1).ravel()
            final_tax = blk["final_tax"].sum(axis=1).ravel()
            duties_i = ((ta - 1.0) * p_vec[:, None, None] * Z_mat.reshape(n, ns, nc, order="F")).sum(
                axis=(0, 1)
            )
            duties_f = ((tf - 1.0) * p_vec[:, None, None] * F_mat.reshape(n, nfd, nc, order="F")).sum(
                axis=(0, 1)
            )
            np.testing.assert_allclose(res.tariffs, duties_i + duties_f, atol=1e-9)
            np.testing.assert_allclose(
                res.T_sol.ravel(), prod_tax + final_tax + res.tariffs, atol=1e-9
            )

            # 5. Household budget & triple GDP identity (income == expenditure == output - inter + taxes + duties)
            factor_income = (
                res.w_sol.ravel() * calib.l_endow.ravel()
                + res.r_sol.ravel() * calib.k_endow.ravel()
            )
            income = factor_income + res.T_sol.ravel()
            purchaser_final = res.metadata["purchaser_final_values"].sum(axis=0).reshape(nc, nfd).sum(axis=1)
            np.testing.assert_allclose(purchaser_final + B, income, atol=1e-9)
            np.testing.assert_allclose(res.gdp, income, atol=1e-9)
            np.testing.assert_allclose(
                res.gdp, purchaser_final + res.exports - res.imports, atol=1e-9
            )
            assert max(res.metadata["account_residuals"].values()) < 1e-9

        # 6. Hicksian welfare attribution & fiscal-transfer identities
        for c_code in countries:
            hw = compute_hicksian_welfare(
                calib, cf, base_result=base, target_country=c_code
            )
            assert hw.ev == pytest.approx(
                hw.price_effect + hw.factor_income_effect + hw.fiscal_transfer_effect,
                rel=1e-9,
                abs=1e-9,
            )
            assert hw.fiscal_transfer_effect == pytest.approx(
                hw.tariff_rebate_effect + hw.domestic_tax_rebate_effect,
                rel=1e-9,
                abs=1e-9,
            )


# ---------------------------------------------------------------------------
# 3. Known Geary-Khamis Metric Issue (xfail strict)
# ---------------------------------------------------------------------------


class TestTradeGearyKhamisKnownDefect:
    """Record the unanchored Geary-Khamis price-scale sensitivity as strict xfail."""

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "Default evaluate_national_welfare(..., metric='geary_khamis') without an "
            "explicit base_equilibrium uses normalize='none' on counterfactual nominal "
            "expenditure, so scaling all prices and incomes by 1.05 with fixed real "
            "quantities raises the GK metric by 5% instead of being invariant."
        ),
    )
    def test_default_geary_khamis_welfare_invariant_to_common_price_rescale(self) -> None:
        nc, ns, nfd = 3, 2, 3
        countries, sectors = synthetic_codes(nc, ns)
        calib = calibrate_trade_model(
            synthetic_icio_table(nc, ns, nfd=nfd, seed=42),
            ns=ns,
            nc=nc,
            nfd=nfd,
            country_codes=countries,
            sector_codes=sectors,
        )
        scen = TariffScenario("C02", {("C01", "*"): 0.30, ("C03", "*"): 0.30}, name="c02_30")
        cf = run_scenario(calib, scen, tol=1e-10)
        ta = cf.metadata["intermediate_tariff_multipliers"]
        tf = cf.metadata["final_tariff_multipliers"]

        scale = 1.05
        w_base = evaluate_national_welfare(
            calib,
            p_sol=cf.p_sol,
            y_sol=cf.y_sol,
            r_sol=cf.r_sol,
            w_sol=cf.w_sol,
            T_sol=cf.T_sol,
            XN_sol=cf.XN_sol,
            tau=ta,
            tau_fd=tf,
            country_idx="C02",
            metric="geary_khamis",
        )
        w_scaled = evaluate_national_welfare(
            calib,
            p_sol=cf.p_sol * scale,
            y_sol=cf.y_sol,
            r_sol=cf.r_sol * scale,
            w_sol=cf.w_sol * scale,
            T_sol=cf.T_sol * scale,
            XN_sol=cf.XN_sol * scale,
            tau=ta,
            tau_fd=tf,
            country_idx="C02",
            metric="geary_khamis",
        )
        assert w_scaled == pytest.approx(w_base, rel=1e-9, abs=1e-9)
