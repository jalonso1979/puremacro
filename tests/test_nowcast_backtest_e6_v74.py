"""Initiative E6 verification suite (v7.4.0):
Multivariate Mixed-Frequency Real-Time Ragged-Edge Nowcast Backtester
(``puremacro.nowcast.backtest``) & Forecast/Nowcast Scoring Deduplication.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro.forecast as pm_fc
import puremacro.nowcast as pm_nc
from puremacro.fetch.realtime import (
    VINTAGE_COLUMNS,
    VintagePanel,
    pack_realtime_cartridge,
)
from puremacro.nowcast import (
    DynamicFactorModel,
    PITUniformityResult,
    RealtimeNowcastBacktestResult,
    backtest_realtime_nowcast,
    banbura_modugno_news,
)


# ---------------------------------------------------------------------------
# Synthetic mixed-frequency real-time ragged-edge VintagePanel builder
# ---------------------------------------------------------------------------
def _make_mixed_freq_vintage_panel(
    *,
    n_quarters: int = 20,
    provider: str = "alfred",
    country: str = "USA",
    add_seasonality: bool = False,
    seed: int = 2026,
) -> tuple[VintagePanel, list[pd.Timestamp]]:
    """Build a realistic monthly + quarterly real-time VintagePanel with revisions.

    - Monthly indicators ``ip`` and ``cpi`` (units='index') published with a 15-day lag
      and revised once 1 month later.
    - Quarterly target ``gdp_real`` (units='level') stamped at quarter-end months
      (Mar/Jun/Sep/Dec) and first published 28 days after quarter-end, then revised
      at +2 months and +5 months.
    """
    rng = np.random.default_rng(seed)
    n_months = 3 * n_quarters
    m_dates = pd.date_range("2018-01-31", periods=n_months, freq="ME")

    # Latent monthly factor driving growth rates
    factor = np.zeros(n_months, dtype=float)
    for t in range(1, n_months):
        factor[t] = 0.65 * factor[t - 1] + rng.normal(0.0, 0.45)

    ip_growth = 0.25 + 0.85 * factor + rng.normal(0.0, 0.15, size=n_months)
    cpi_growth = 0.20 + 0.40 * factor + rng.normal(0.0, 0.12, size=n_months)
    if add_seasonality:
        m_cycle = np.array([0.8, -0.5, 0.3, -0.2, 0.4, -0.6, 0.5, -0.4, 0.2, -0.3, 0.6, -0.8])
        ip_growth = ip_growth + np.resize(m_cycle, n_months)

    ip_true_lvl = 100.0 * np.exp(np.cumsum(ip_growth) / 100.0)
    cpi_true_lvl = 100.0 * np.exp(np.cumsum(cpi_growth) / 100.0)

    # Quarterly true GDP level from 3-month factor average
    q_indices = list(range(2, n_months, 3))
    q_dates = m_dates[q_indices]
    q_fac = np.array([np.mean(factor[idx - 2 : idx + 1]) for idx in q_indices])
    gdp_q_growth = 0.55 + 0.90 * q_fac + rng.normal(0.0, 0.12, size=n_quarters)
    if add_seasonality:
        q_cycle = np.array([0.6, -0.4, 0.3, -0.5])
        gdp_q_growth = gdp_q_growth + np.resize(q_cycle, n_quarters)
    gdp_true_lvl = 1000.0 * np.exp(np.cumsum(gdp_q_growth) / 100.0)

    rows: list[dict[str, object]] = []

    # Monthly indicator releases + 1-month revisions
    for t_m, dt_m in enumerate(m_dates):
        v1 = dt_m + pd.Timedelta(days=14)
        v2 = dt_m + pd.Timedelta(days=45)
        ip_noise = float(rng.normal(0.0, 0.18))
        cpi_noise = float(rng.normal(0.0, 0.10))
        rows.extend(
            [
                {
                    "country": country,
                    "variable": "ip",
                    "date": dt_m,
                    "vintage": v1,
                    "value": float(ip_true_lvl[t_m] * (1.0 + ip_noise / 100.0)),
                    "provider": provider,
                    "series_id": "INDPRO",
                    "units": "index",
                },
                {
                    "country": country,
                    "variable": "ip",
                    "date": dt_m,
                    "vintage": v2,
                    "value": float(ip_true_lvl[t_m]),
                    "provider": provider,
                    "series_id": "INDPRO",
                    "units": "index",
                },
                {
                    "country": country,
                    "variable": "cpi",
                    "date": dt_m,
                    "vintage": v1,
                    "value": float(cpi_true_lvl[t_m] * (1.0 + cpi_noise / 100.0)),
                    "provider": provider,
                    "series_id": "CPIAUCSL",
                    "units": "index",
                },
                {
                    "country": country,
                    "variable": "cpi",
                    "date": dt_m,
                    "vintage": v2,
                    "value": float(cpi_true_lvl[t_m]),
                    "provider": provider,
                    "series_id": "CPIAUCSL",
                    "units": "index",
                },
            ]
        )

    # Quarterly GDP releases: advance (+28d), second (+62d), final (+150d)
    eval_cutoffs: list[pd.Timestamp] = []
    for q_i, dt_q in enumerate(q_dates):
        v_adv = dt_q + pd.Timedelta(days=28)
        v_sec = dt_q + pd.Timedelta(days=62)
        v_fin = dt_q + pd.Timedelta(days=150)
        adv_err = float(rng.normal(0.0, 0.28))
        sec_err = float(rng.normal(0.0, 0.10))
        rows.extend(
            [
                {
                    "country": country,
                    "variable": "gdp_real",
                    "date": dt_q,
                    "vintage": v_adv,
                    "value": float(gdp_true_lvl[q_i] * (1.0 + adv_err / 100.0)),
                    "provider": provider,
                    "series_id": "GDPC1",
                    "units": "level",
                },
                {
                    "country": country,
                    "variable": "gdp_real",
                    "date": dt_q,
                    "vintage": v_sec,
                    "value": float(gdp_true_lvl[q_i] * (1.0 + sec_err / 100.0)),
                    "provider": provider,
                    "series_id": "GDPC1",
                    "units": "level",
                },
                {
                    "country": country,
                    "variable": "gdp_real",
                    "date": dt_q,
                    "vintage": v_fin,
                    "value": float(gdp_true_lvl[q_i]),
                    "provider": provider,
                    "series_id": "GDPC1",
                    "units": "level",
                },
            ]
        )
        # Collect two intra-quarter ragged-edge nowcast cutoffs for the last 5 quarters:
        # cutoff A (after Month 2 IP/CPI release, ~12 days before quarter-end)
        # cutoff B (after Month 3 IP/CPI release, +18 days after quarter-end, before +28d GDP advance!)
        if q_i >= n_quarters - 5:
            eval_cutoffs.append(dt_q - pd.Timedelta(days=10))
            eval_cutoffs.append(dt_q + pd.Timedelta(days=18))

    df_panel = pd.DataFrame(rows, columns=VINTAGE_COLUMNS)
    return VintagePanel(df=df_panel), sorted(eval_cutoffs)


# ---------------------------------------------------------------------------
# 1. Bitwise No-Lookahead Vintage Mutation Property Test (All 5 Model Families)
# ---------------------------------------------------------------------------
class TestBitwiseNoLookaheadProperty:
    def test_future_vintage_corruption_leaves_past_predictions_bitwise_identical(self) -> None:
        """Mutating every row with ``vintage > v_split`` (plus injecting huge future
        revisions and future observations) must leave issued predictions, forecast SDs,
        quantile fans, and news attributions for ``origin <= v_split`` BITWISE IDENTICAL
        across all 5 built-in model engines, within-vintage transforms, and seasonal_adjust!
        """
        panel, cutoffs = _make_mixed_freq_vintage_panel(
            n_quarters=18, add_seasonality=True, seed=777
        )
        selected_cutoffs = cutoffs[:6]  # 3 target quarters x 2 ragged-edge cutoffs each
        v_split = selected_cutoffs[3]   # split after 4th cutoff

        models = {
            "dfm": DynamicFactorModel(n_factors=1, p=1),
            "mf_var": {"type": "mf_var", "p": 3},
            "bvar_sv": {
                "type": "bvar_sv",
                "lags": 1,
                "n_draws": 40,
                "n_burn": 20,
                "n_chains": 2,
                "seed": 101,
            },
            "bayesian_lp": {"type": "bayesian_lp", "lags": 1},
            "penalized": {"type": "forecast_penalized", "lags": 1, "n_lambdas": 20},
        }

        res_clean = backtest_realtime_nowcast(
            panel,
            target_variable="gdp_real",
            vintages=selected_cutoffs,
            models=models,
            transforms="auto",
            seasonal_adjust=True,
            seed=555,
        )

        # Corrupt EVERY row with vintage > v_split by 50x + inject extreme new revisions
        df_mut = panel.df.copy()
        future_mask = df_mut["vintage"] > v_split
        assert int(future_mask.sum()) > 20
        df_mut.loc[future_mask, "value"] = df_mut.loc[future_mask, "value"] * 47.5 + 9999.0
        panel_mut = VintagePanel(df=df_mut)

        res_mut = backtest_realtime_nowcast(
            panel_mut,
            target_variable="gdp_real",
            vintages=selected_cutoffs,
            models=models,
            transforms="auto",
            seasonal_adjust=True,
            seed=555,
        )

        # Filter both results to origins <= v_split
        orig_clean = res_clean.details.index.get_level_values("origin") <= v_split
        orig_mut = res_mut.details.index.get_level_values("origin") <= v_split

        d_clean = res_clean.details.loc[orig_clean]
        d_mut = res_mut.details.loc[orig_mut]
        q_clean = res_clean.quantiles.loc[orig_clean]
        q_mut = res_mut.quantiles.loc[orig_mut]

        assert len(d_clean) == 4 * len(models)
        # Bitwise equality (np.array_equal, zero tolerance!) on every issued forecast quantity
        for col in ("prediction", "forecast_mean", "forecast_sd", "n_train"):
            assert np.array_equal(
                d_clean[col].to_numpy(), d_mut[col].to_numpy()
            ), f"Lookahead detected in column {col!r}!"
        assert np.array_equal(
            q_clean.to_numpy(), q_mut.to_numpy()
        ), "Lookahead detected in predictive quantile fan!"

        # Sequential news ledger for updates up to v_split must also be bitwise identical
        nl_clean = res_clean.news_ledger.loc[res_clean.news_ledger["origin_curr"] <= v_split]
        nl_mut = res_mut.news_ledger.loc[res_mut.news_ledger["origin_curr"] <= v_split]
        assert len(nl_clean) == 2
        for col in (
            "forecast_prev",
            "forecast_curr",
            "release_impact",
            "data_revision_impact",
            "total_data_impact",
            "param_reestimation_impact",
        ):
            assert np.array_equal(nl_clean[col].to_numpy(), nl_mut[col].to_numpy())

        # Sanity check: post-split latest truth DID change, proving mutation hit active targets
        assert not np.allclose(
            res_clean.details["latest"].to_numpy(), res_mut.details["latest"].to_numpy()
        )


# ---------------------------------------------------------------------------
# 2. Analytical Kalman News Parity (< 1e-10) & Full Ragged-Edge Horse Race
# ---------------------------------------------------------------------------
class TestKalmanNewsParityAndHorseRace:
    def test_sequential_banbura_modugno_news_identity_under_fixed_and_reestimated_params(
        self,
    ) -> None:
        panel, cutoffs = _make_mixed_freq_vintage_panel(n_quarters=18, seed=901)

        # Fixed parameters within target: total_revision == total_data_impact to < 1e-10!
        res_fixed_p = backtest_realtime_nowcast(
            panel,
            target_variable="gdp_real",
            vintages=cutoffs,
            models={"dfm": DynamicFactorModel(n_factors=1, p=1)},
            transforms="auto",
            fix_params_within_target=True,
            compute_news=True,
        )
        nl = res_fixed_p.news_ledger
        assert len(nl) == 5  # 5 target quarters, each updated from cutoff A -> cutoff B
        assert np.all(nl["decomposition_error"].to_numpy() < 1e-10)
        np.testing.assert_allclose(nl["param_reestimation_impact"].to_numpy(), 0.0, atol=1e-11)
        np.testing.assert_allclose(
            nl["total_revision"].to_numpy(),
            nl["release_impact"].to_numpy() + nl["data_revision_impact"].to_numpy(),
            atol=1e-10,
        )
        assert (nl["n_releases"] > 0).all()

        # Re-estimated parameters: exact 3-way accounting identity
        res_reest = backtest_realtime_nowcast(
            panel,
            target_variable="gdp_real",
            vintages=cutoffs,
            models={"dfm": DynamicFactorModel(n_factors=1, p=1)},
            transforms="auto",
            fix_params_within_target=False,
            compute_news=True,
        )
        nl2 = res_reest.news_ledger
        assert np.all(nl2["decomposition_error"].to_numpy() < 1e-10)
        np.testing.assert_allclose(
            nl2["total_revision"].to_numpy(),
            nl2["total_data_impact"].to_numpy() + nl2["param_reestimation_impact"].to_numpy(),
            atol=1e-10,
        )
        assert len(res_reest.news_decompositions) == 5
        assert not res_reest.news_details.empty

    def test_cartridge_roundtrip_fixed_edition_censoring_rankings_mcs_and_calibration(
        self, tmp_path: Path
    ) -> None:
        panel, cutoffs = _make_mixed_freq_vintage_panel(n_quarters=20, seed=1337)
        pmz_path = pack_realtime_cartridge(panel, tmp_path / "usa_realtime.pmz")

        # Set revision_months=6 (> +150d final vintage lag on the last quarter) so the
        # final target is fixed_censored=True while earlier targets are uncensored!
        max_v = panel.df["vintage"].max()
        res = backtest_realtime_nowcast(
            pmz_path,
            target_variable="B1GQ",  # test SDMX alias resolution via VintagePanel!
            vintages=cutoffs,
            models={
                "dfm": DynamicFactorModel(n_factors=1, p=1),
                "mf_var": {"type": "mf_var", "p": 3},
                "bayesian_lp": {"type": "bayesian_lp", "lags": 1},
                "penalized": {"type": "forecast_penalized", "lags": 1, "alpha": 0.0},
            },
            transforms="auto",
            revision_months=6,
            archive_end=max_v,
            window="rolling",
            rolling_window=42,
        )
        assert isinstance(res, RealtimeNowcastBacktestResult)
        assert res.target_variable == "gdp_real"
        assert set(res.scores.index.get_level_values("vintage")) == {"first", "fixed", "latest"}
        assert "fixed_censored" in res.details.columns
        assert bool(res.details["fixed_censored"].any())
        assert bool((~res.details["fixed_censored"]).any())

        # Rankings, MCS, DM/GW comparison, QuantileScores & PIT calibration
        ranking = res.rank(metric="crps", vintage="latest", block_length=1, n_boot=399, seed=7)
        assert set(ranking.ranks.index) == {"dfm", "mf_var", "bayesian_lp", "penalized"}

        mcs_out = res.mcs(metric="wis", vintage="first", alpha=0.10, n_boot=300, seed=11)
        assert len(mcs_out["included_models"]) >= 1
        assert set(mcs_out["pvalues_by_model"].keys()) == set(res.models)

        dm_out = res.compare("dfm", "penalized", metric="crps", vintage="latest", method="dm")
        assert "stat" in dm_out and "p_value" in dm_out
        gw_out = res.compare("dfm", "mf_var", metric="mse", vintage="first", method="gw")
        assert "stat" in gw_out and gw_out["df"] == 1

        cal_all = res.calibration(vintage="latest")
        assert isinstance(cal_all, dict) and isinstance(cal_all["dfm"], PITUniformityResult)
        qs_dfm = res.quantile_scores("dfm", vintage="first")
        assert len(qs_dfm.wis) == len(cutoffs)

        # Export Parity Quintet + frozen immutability + plot
        assert "Real-Time Ragged-Edge Nowcast Backtest" in res.summary()
        assert not res.to_frame().empty
        assert len(res.to_markdown()) > 20
        assert "tabular" in res.to_latex()
        assert "#table" in res.to_typst()

        with pytest.raises(FrozenInstanceError):
            res.country = "MEX"  # type: ignore[misc]

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = res.plot(metric="crps")
        assert fig is not None
        plt.close("all")


# ---------------------------------------------------------------------------
# 3. Fail-Closed VINTAGE_SEMANTICS Guards & Forecast/Nowcast Scoring Dedup
# ---------------------------------------------------------------------------
class TestVintageSemanticsGuardsAndScoringDedup:
    @pytest.mark.parametrize("snap_provider", ["banxico", "bcb", "inegi", "bcch", "banrep"])
    def test_snapshot_providers_fail_closed_unless_opted_in(self, snap_provider: str) -> None:
        panel, cutoffs = _make_mixed_freq_vintage_panel(
            n_quarters=14, provider=snap_provider, country="MEX", seed=88
        )
        with pytest.raises(ValueError, match="snapshot"):
            backtest_realtime_nowcast(
                panel,
                target_variable="gdp_real",
                vintages=cutoffs[:2],
                models={"dfm": "dfm"},
            )

        # Succeeds when allow_snapshot_ordering=True is explicitly granted (and refused if require_release_dates=True)
        res_ok = backtest_realtime_nowcast(
            panel,
            target_variable="gdp_real",
            vintages=cutoffs[:2],
            models={"dfm": "dfm"},
            allow_snapshot_ordering=True,
        )
        assert len(res_ok.details) == 2

        with pytest.raises(ValueError, match="require_release_dates=True"):
            backtest_realtime_nowcast(
                panel,
                target_variable="gdp_real",
                vintages=cutoffs[:2],
                models={"dfm": "dfm"},
                allow_snapshot_ordering=True,
                require_release_dates=True,
            )

    @pytest.mark.parametrize("archive_provider", ["oecd_stes", "ons", "ecb_rtd"])
    def test_non_release_day_archives_rejected_when_require_release_dates_true(
        self, archive_provider: str
    ) -> None:
        panel, cutoffs = _make_mixed_freq_vintage_panel(
            n_quarters=14, provider=archive_provider, country="GBR", seed=92
        )
        with pytest.raises(ValueError, match="require_release_dates=True"):
            backtest_realtime_nowcast(
                panel,
                target_variable="gdp_real",
                vintages=cutoffs[:2],
                models={"dfm": "dfm"},
                require_release_dates=True,
            )

    def test_already_published_target_in_schedule_raises(self) -> None:
        panel, _ = _make_mixed_freq_vintage_panel(n_quarters=14, seed=93)
        t_rows = panel.df.loc[panel.df["variable"] == "gdp_real"].sort_values(["date", "vintage"])
        last_t = pd.Timestamp(t_rows["date"].iloc[-1])
        first_pub = pd.Timestamp(t_rows.loc[t_rows["date"] == last_t, "vintage"].min())
        with pytest.raises(ValueError, match="already observed"):
            backtest_realtime_nowcast(
                panel,
                target_variable="gdp_real",
                schedule=[(first_pub + pd.Timedelta(days=1), last_t)],
                models={"dfm": "dfm"},
            )

    def test_scoring_deduplication_parity_across_forecast_and_nowcast(self) -> None:
        rng = np.random.default_rng(404)
        T, M = 80, 120
        mu = rng.normal(0.0, 1.0, size=T)
        sigma = rng.uniform(0.6, 1.4, size=T)
        y = mu + sigma * rng.normal(0.0, 1.0, size=T)
        ens = mu[:, None] + sigma[:, None] * rng.normal(0.0, 1.0, size=(T, M))

        # 1. crps_gaussian bitwise parity on 1-D inputs
        cg_fc = pm_fc.crps_gaussian(y, mu, sigma)
        cg_nc = pm_nc.crps_gaussian(y, mu, sigma)
        assert np.array_equal(cg_fc, cg_nc)

        # 2. crps_ensemble bitwise parity when fair= matches
        ce_fc_fair = pm_fc.crps_ensemble(y, ens, fair=True)
        ce_nc_fair = pm_nc.crps_ensemble(y, ens, fair=True)
        assert np.array_equal(ce_fc_fair, ce_nc_fair)

        ce_fc_emp = pm_fc.crps_ensemble(y, ens, fair=False)
        ce_nc_emp = pm_nc.crps_ensemble(y, ens, fair=False)
        assert np.array_equal(ce_fc_emp, ce_nc_emp)

        # 3. pit_uniformity_test KS dict + full PITUniformityResult parity
        pits = pm_fc.pit(y, lambda yt, idx: float(pm_nc.scoring.norm.cdf(yt, mu[idx], sigma[idx])))
        ks_dict = pm_fc.pit_uniformity_test(pits)
        full_fc = pm_fc.pit_uniformity_test(y, mu=mu, sigma=sigma)
        full_nc = pm_nc.pit_uniformity_test(y, mu=mu, sigma=sigma)
        assert isinstance(full_fc, PITUniformityResult)
        assert np.isclose(ks_dict["stat"], full_nc.ks_stat, atol=1e-6)
        assert np.isclose(full_fc.lr_stat, full_nc.lr_stat, atol=1e-12)

        # 4. model_confidence_set: combination mode vs HLN bootstrap elimination mode
        F_mat = np.column_stack(
            [y + 0.1 * rng.standard_normal(T), y + 0.6 * rng.standard_normal(T), y + 2.5 * rng.standard_normal(T)]
        )
        comb_nc = pm_nc.model_confidence_set(F_mat, y, alpha=0.20)
        assert "combined" in comb_nc and "weights" in comb_nc

        losses = pm_fc.losses_from_forecasts(F_mat, y, loss="mse")
        mcs_fc = pm_fc.model_confidence_set(losses, alpha=0.10, n_boot=400, seed=17)
        mcs_nc = pm_nc.model_confidence_set(losses, alpha=0.10, n_boot=400, seed=17)
        assert np.array_equal(mcs_fc["pvalues"], mcs_nc["pvalues"])
        assert np.array_equal(mcs_fc["included"], mcs_nc["included"])
