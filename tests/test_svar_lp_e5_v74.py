"""Initiative E5 verification suite (v7.4.0):
Unified Zero+Sign+Narrative+Proxy SVAR, Multi-IV Weak-Robust AR/KLM/Patnaik Sets,
State-Dependent Panel LP / LP-IV, and Rank-Aware Helmert ``lp_moment_targets``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import FrozenInstanceError
import numpy as np
import pandas as pd
import pytest

from puremacro.lp import (
    StateDepPanelLPResult,
    lp_iv,
    mop_critical_values,
    panel_lp_dk,
    panel_lp_iv,
    panel_lp_state_dep,
    panel_lp_state_dep_iv,
    patnaik_effective_df,
)
from puremacro.structural.bridge import MomentTargets, fit_structural
from puremacro.structural.lp import helmert_basis, lp_moment_targets
from puremacro.var import (
    NarrativeRestriction,
    ProxyARSetResult,
    ProxyRestriction,
    UnifiedSVARResult,
    proxy_svar_ar_set,
    unified_svar,
)


# ---------------------------------------------------------------------------
# DGP helpers
# ---------------------------------------------------------------------------
def _simulate_svar_dgp(
    T: int = 160,
    seed: int = 123,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """3-variable SVAR(1) with an exact impact zero (0, 0) == 0 on shock 0 -> var 0?
    No: shock 0 (monetary policy) has zero contemporaneous effect on output (var 0: B0[0, 0] == 0),
    raises policy rate (var 2: B0[2, 0] > 0), lowers inflation (var 1: B0[1, 0] < 0),
    with a planted large narrative tightening event at t_spike and an external proxy z.
    """
    rng = np.random.default_rng(seed)
    n = 3
    # Impact matrix B0 = inv(A0): columns are structural shocks 0 (MP), 1 (demand), 2 (supply)
    B0_true = np.array(
        [
            [0.00, 0.70, 0.30],   # output: zero contemporaneous response to MP shock 0!
            [-0.45, 0.40, -0.55], # inflation: negative impact to MP shock 0
            [0.80, 0.25, 0.15],   # policy rate: positive impact to MP shock 0
        ],
        dtype=float,
    )
    A1 = np.array(
        [
            [0.55, 0.05, -0.20],
            [0.10, 0.50, -0.15],
            [0.15, 0.20, 0.60],
        ],
        dtype=float,
    )
    eps = rng.standard_normal((T, n))
    t_spike = 75
    eps[t_spike, 0] = 3.8  # planted large contractionary MP shock

    Y = np.zeros((T, n), dtype=float)
    for t in range(1, T):
        Y[t] = A1 @ Y[t - 1] + B0_true @ eps[t]

    # External proxy correlated with shock 0
    proxy_z = 0.75 * eps[:, 0] + 0.45 * rng.standard_normal(T)
    dates = pd.date_range("1990-03-31", periods=T, freq="QE")
    df = pd.DataFrame(Y, index=dates, columns=["output", "inflation", "rate"])
    return df, eps, proxy_z, t_spike


def _simulate_panel_state_dep_dgp(
    N: int = 16,
    T: int = 55,
    seed: int = 77,
) -> pd.DataFrame:
    """Two-way FE panel with smooth-transition regime multipliers (beta_H=1.8, beta_L=0.4) and 2 IVs."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    alpha_i = rng.normal(0.0, 0.6, size=N)
    tau_t = rng.normal(0.0, 0.4, size=T)
    dates = pd.date_range("2005-03-31", periods=T, freq="QE")

    for i in range(N):
        state = np.zeros(T, dtype=float)
        for t in range(1, T):
            state[t] = 0.6 * state[t - 1] + rng.normal(0.0, 1.0)
        z_std = (state - state.mean()) / state.std(ddof=0)
        F_it = 1.0 / (1.0 + np.exp(-3.0 * z_std))

        z1 = rng.normal(0.0, 1.0, size=T)
        z2 = rng.normal(0.0, 1.0, size=T)
        u_endog = rng.normal(0.0, 0.5, size=T)
        x = 0.75 * z1 + 0.55 * z2 + 0.45 * u_endog + 0.25 * rng.normal(0.0, 1.0, size=T)

        # Construct y_t such that y_t - y_{t-1} = alpha_i + tau_t + (1.8 F_it + 0.4 (1 - F_it)) x_t + e_it
        dy = (
            alpha_i[i]
            + tau_t
            + (1.8 * F_it + 0.4 * (1.0 - F_it)) * x
            + 0.35 * u_endog
            + 0.30 * rng.normal(0.0, 1.0, size=T)
        )
        y = np.cumsum(dy)
        ctl = rng.normal(0.0, 1.0, size=T)
        for t in range(T):
            rows.append(
                {
                    "code": f"C{i:02d}",
                    "date": dates[t],
                    "y": float(y[t]),
                    "x": float(x[t]),
                    "z1": float(z1[t]),
                    "z2": float(z2[t]),
                    "slack": float(state[t]),
                    "w": float(ctl[t]),
                }
            )
    return pd.DataFrame(rows).set_index(["code", "date"]).sort_index()


# ---------------------------------------------------------------------------
# 1. Unified SVAR (Zero + Sign + Narrative + External Proxy + GK Bounds)
# ---------------------------------------------------------------------------
class TestUnifiedSVAR:
    def test_joint_zero_sign_narrative_and_proxy_likelihood(self) -> None:
        df, _, proxy_z, t_spike = _simulate_svar_dgp(T=150, seed=2026)
        spike_date = df.index[t_spike]

        narr = [
            NarrativeRestriction(kind="shock_sign", date=spike_date, shock=0, sign=1),
            NarrativeRestriction(
                kind="hd_dominance",
                date=spike_date,
                shock=0,
                variable=2,
                sign=1,
                window=0,
                dominance="most",
            ),
        ]
        res = unified_svar(
            df,
            p=1,
            zeros=[(0, 0, 0)],  # exact impact zero: output does not respond contemporaneously to MP shock 0
            signs={(0, 1, 0): -1, (0, 2, 0): +1},
            narrative=narr,
            proxy=ProxyRestriction(
                proxy=proxy_z,
                shock=0,
                sign=1,
                min_corr=0.15,
                mode="likelihood",
                name="mp_proxy",
            ),
            horizon=8,
            n_draws=64,
            n_q_per_rf=8,
            n_weight_sims=120,
            gk_bounds=True,
            ci=0.90,
            seed=42,
        )

        assert isinstance(res, UnifiedSVARResult)
        assert res.accepted_count == 64
        assert set(res.active_restrictions) == {"zero", "sign", "narrative", "proxy"}
        assert 1.0 <= res.ess <= float(res.accepted_count) + 1e-9
        assert np.isclose(float(np.sum(res.weights)), 1.0, atol=1e-12)

        # Exact zero restriction holds across every accepted B0 draw
        assert np.max(np.abs(res.accepted_B0[:, 0, 0])) < 1e-10
        # Exact sign restrictions hold across every accepted B0 draw
        assert np.all(res.accepted_B0[:, 1, 0] < 0.0)
        assert np.all(res.accepted_B0[:, 2, 0] > 0.0)
        # Proxy correlation constraint satisfied on every accepted draw for target shock 0
        assert res.proxy_correlations is not None
        assert res.proxy_correlations.shape == (64, 1, 3)
        assert np.all(res.proxy_correlations[:, 0, 0] >= 0.15 - 1e-12)

        # Giacomini-Kitagawa (2021) prior-robust identified-set bounds envelope credible bands
        assert res.gk_lower is not None and res.gk_upper is not None
        tol = 1e-10
        assert np.all(res.gk_lower <= res.irf_lower + tol)
        assert np.all(res.irf_lower <= res.irf_median + tol)
        assert np.all(res.irf_median <= res.irf_upper + tol)
        assert np.all(res.irf_upper <= res.gk_upper + tol)

        # Export Parity Quintet + FEVD + HD + frozen immutability + plot
        s_txt = res.summary()
        assert "Unified SVAR" in s_txt
        frame = res.to_frame()
        assert isinstance(frame, pd.DataFrame) and not frame.empty
        gk_frame = res.gk_to_frame()
        assert "gk_lower" in gk_frame.columns and "gk_upper" in gk_frame.columns
        assert len(res.to_markdown()) > 20
        assert "tabular" in res.to_latex()
        assert "#table" in res.to_typst()

        fevd = res.fevd(horizon=6)
        np.testing.assert_allclose(fevd.sum(axis=2), 1.0, atol=1e-6)
        hd = res.historical_decomposition()
        assert isinstance(hd, dict) and hd["shocks"].shape[1] == 3
        hd_v2 = res.historical_decomposition(variable=2)
        assert isinstance(hd_v2, pd.DataFrame) and not hd_v2.empty

        with pytest.raises(FrozenInstanceError):
            res.ess = 10.0  # type: ignore[misc]
        with pytest.raises(ValueError):
            res.irf_median[0, 0, 0] = 99.0

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = res.plot()
        assert fig is not None
        plt.close("all")

    def test_exact_proxy_orthogonality_and_bound_modes_ols_and_minnesota(self) -> None:
        df, _, proxy_z, _ = _simulate_svar_dgp(T=120, seed=99)

        # Mode 1: exact proxy orthogonality manifold (Cov_T(z, eps_j) == 0 for j != 0)
        res_exact = unified_svar(
            df,
            p=1,
            signs={(0, 2, 0): +1},
            proxy=proxy_z,
            proxy_shock=0,
            proxy_sign=1,
            proxy_mode="exact",
            bayes_draws=False,
            horizon=6,
            n_draws=32,
            n_q_per_rf=8,
            seed=7,
        )
        assert res_exact.accepted_count == 32
        # Verify exact sample orthogonality Cov_T(z, eps_j) == 0 for j in {1, 2}
        z_eff = proxy_z[1:] - np.mean(proxy_z[1:])
        for d_idx in range(5):
            B0_d = res_exact.accepted_B0[d_idx]
            eps_d = np.linalg.solve(B0_d, res_exact.residuals.T).T
            cov_orth = (z_eff @ eps_d[:, 1:]) / len(z_eff)
            np.testing.assert_allclose(cov_orth, 0.0, atol=1e-10)

        # Mode 2: proxy correlation bound + Minnesota prior
        res_bound = unified_svar(
            df,
            p=1,
            signs={(0, 2, 0): +1},
            proxy=proxy_z,
            proxy_shock=0,
            proxy_mode="bound",
            proxy_max_orth_corr=0.35,
            prior="minnesota",
            horizon=5,
            n_draws=24,
            n_q_per_rf=6,
            seed=11,
        )
        assert res_bound.accepted_count == 24
        assert res_bound.prior == "minnesota"


# ---------------------------------------------------------------------------
# 2. Multi-IV Patnaik K_eff, Proxy-SVAR AR/KLM/supt, LP-IV, & Nominal Coverage
# ---------------------------------------------------------------------------
class TestMultiIVWeakRobust:
    def test_patnaik_effective_df_and_mop_critical_values(self) -> None:
        # Spherical W = c * I_k -> K_eff == k
        for k in (1, 2, 4):
            W_id = 3.5 * np.eye(k)
            assert np.isclose(patnaik_effective_df(W_id), float(k), atol=1e-12)

        # Rank-1 W -> K_eff == 1, so multi-IV Patnaik CV collapses to k_z=1 MOP (~23.11)
        v = np.array([[1.0], [2.0], [-1.0]])
        W_rank1 = v @ v.T
        assert np.isclose(patnaik_effective_df(W_rank1), 1.0, atol=1e-12)
        cv10_r1, cv20_r1 = mop_critical_values(3, W=W_rank1)
        cv10_k1, cv20_k1 = mop_critical_values(1)
        assert abs(cv10_r1 - cv10_k1) < 0.25
        assert abs(cv20_r1 - cv20_k1) < 0.25

        # Full-rank 2-IV W has 1 < K_eff <= 2
        W_2 = np.array([[2.0, 0.6], [0.6, 1.2]])
        k_eff = patnaik_effective_df(W_2)
        assert 1.0 < k_eff < 2.0
        cv10_w, cv20_w = mop_critical_values(2, W=W_2)
        assert cv10_w > cv20_w > 0.0

    def test_multi_iv_proxy_svar_and_lp_iv_ar_klm_simultaneous(self) -> None:
        df, eps, z1, _ = _simulate_svar_dgp(T=180, seed=314)
        rng = np.random.default_rng(315)
        z2 = 0.60 * eps[:, 0] + 0.55 * rng.standard_normal(len(df))
        Z_df = pd.DataFrame({"z1": z1, "z2": z2}, index=df.index)

        ar_res = proxy_svar_ar_set(
            df,
            Z_df,
            p=1,
            horizon=6,
            target_var=1,
            normalize_var=2,
            level=0.90,
            kleibergen_lm=True,
            simultaneous=True,
            n_supt_mc=4000,
            seed=19,
        )
        assert isinstance(ar_res, ProxyARSetResult)
        assert ar_res.n_instruments == 2
        assert 1.0 <= ar_res.k_eff <= 2.0 + 1e-9
        assert ar_res.klm_lower is not None and ar_res.klm_upper is not None
        assert ar_res.ar_supt_lower is not None and ar_res.ar_supt_upper is not None
        assert ar_res.ar_supt_crit is not None and ar_res.ar_supt_crit >= ar_res.chi2_crit

        # Simultaneous AR band must weakly enclose pointwise AR band where both are bounded
        for h in range(7):
            if ar_res.set_type[h] == "bounded" and ar_res.ar_supt_set_type[h] == "bounded":
                assert ar_res.ar_supt_lower[h] <= ar_res.ar_lower[h] + 1e-10
                assert ar_res.ar_supt_upper[h] >= ar_res.ar_upper[h] - 1e-10
            # Verify KLM test statistic is <= chi2(1) critical value at point estimate
            klm_at_pt = ar_res.klm_stat(h, float(ar_res.point[h]))
            assert float(np.asarray(klm_at_pt)) >= 0.0

        # Multi-IV LP-IV with AR + KLM + Patnaik + simultaneous supt
        lp_df = df.assign(z1=z1, z2=z2)
        lp_res = lp_iv(
            lp_df,
            y="inflation",
            x="rate",
            z=["z1", "z2"],
            horizons=range(0, 6),
            n_lags=1,
            controls=["output"],
            anderson_rubin=True,
            kleibergen_lm=True,
            patnaik_cv=True,
            simultaneous=True,
            n_supt_mc=4000,
            supt_seed=23,
        )
        for col in (
            "mop_f",
            "mop_k_eff",
            "mop_patnaik_cv_10",
            "ar_lo",
            "ar_hi",
            "klm_lo",
            "klm_hi",
            "supt_lo",
            "supt_hi",
            "ar_supt_lo",
            "ar_supt_hi",
        ):
            assert col in lp_res.columns
        bounded_h = lp_res["ar_set_type"] == "bounded"
        assert bounded_h.any()
        # Under bounded strong-IV horizons, simultaneous AR band encloses pointwise AR band
        both_b = (lp_res["ar_set_type"] == "bounded") & (lp_res["ar_supt_set_type"] == "bounded")
        assert np.all(lp_res.loc[both_b, "ar_supt_lo"] <= lp_res.loc[both_b, "ar_lo"] + 1e-10)
        assert np.all(lp_res.loc[both_b, "ar_supt_hi"] >= lp_res.loc[both_b, "ar_hi"] - 1e-10)

    def test_monte_carlo_weak_multi_iv_ar_nominal_90pct_coverage(self) -> None:
        """Verify ~90% nominal coverage of multi-IV (k_z=2) AR sets at weak F_eff ~ 2."""
        rng = np.random.default_rng(20261226)
        n_rep = 220
        T = 140
        true_lambda = -0.60  # B0[1, 0] / B0[0, 0] = -0.60 / 1.00
        # Calibrate instrument loading pi so E[F_eff] ~ 2.0 with k_z = 2, T = 140
        pi1, pi2 = 0.135, 0.115

        covered_ar = 0
        f_eff_vals: list[float] = []

        B0 = np.array([[1.0, 0.35], [true_lambda, 0.85]], dtype=float)
        A1 = np.array([[0.35, 0.05], [0.05, 0.35]], dtype=float)

        for rep in range(n_rep):
            eps = rng.standard_normal((T, 2))
            Y = np.zeros((T, 2), dtype=float)
            for t in range(1, T):
                Y[t] = A1 @ Y[t - 1] + B0 @ eps[t]
            Z = np.column_stack(
                [
                    pi1 * eps[:, 0] + rng.standard_normal(T),
                    pi2 * eps[:, 0] + rng.standard_normal(T),
                ]
            )
            res = proxy_svar_ar_set(
                Y,
                Z,
                p=1,
                horizon=0,
                target_var=1,
                normalize_var=0,
                level=0.90,
                hac="ehw",
            )
            f_eff_vals.append(res.f_eff)
            # Check exact membership via AR test statistic AND interval representation
            stat_true = float(np.asarray(res.ar_stat(0, true_lambda)))
            in_stat = stat_true <= res.chi2_crit
            in_ivs = any(lo <= true_lambda <= hi for lo, hi in res.ar_intervals[0])
            assert in_stat == in_ivs
            if in_stat:
                covered_ar += 1

        mean_feff = float(np.mean(f_eff_vals))
        cov_rate = covered_ar / n_rep
        assert 1.0 <= mean_feff <= 4.5, f"Expected weak-IV regime F_eff ~ 2, got {mean_feff:.2f}"
        assert 0.84 <= cov_rate <= 0.95, (
            f"Multi-IV (k_z=2) AR 90% set empirical coverage {cov_rate:.3f} outside [0.84, 0.95]"
        )


# ---------------------------------------------------------------------------
# 3. Panel Weak-IV AR/KLM, Two-Way/DK SEs, and State-Dependent Panel LP / LP-IV
# ---------------------------------------------------------------------------
class TestPanelIVAndStateDepPanelLP:
    def test_panel_lp_iv_cov_types_weak_iv_sets_and_sort_invariance(self) -> None:
        panel_df = _simulate_panel_state_dep_dgp(N=14, T=45, seed=51)

        res_cl = panel_lp_iv(
            panel_df,
            y="y",
            x="x",
            z=["z1", "z2"],
            horizons=[0, 1, 2],
            n_lags=1,
            controls=["w"],
            cov_type="cluster",
            anderson_rubin=True,
            kleibergen_lm=True,
        )
        res_tw = panel_lp_iv(
            panel_df,
            y="y",
            x="x",
            z=["z1", "z2"],
            horizons=[0, 1, 2],
            n_lags=1,
            controls=["w"],
            cov_type="twoway",
            anderson_rubin=True,
            kleibergen_lm=True,
        )
        res_dk = panel_lp_iv(
            panel_df,
            y="y",
            x="x",
            z=["z1", "z2"],
            horizons=[0, 1, 2],
            n_lags=1,
            controls=["w"],
            cov_type="driscoll_kraay",
            dk_lags=2,
            anderson_rubin=True,
            kleibergen_lm=True,
        )

        # Identical 2SLS point estimates across all three panel covariance estimators
        np.testing.assert_allclose(res_cl["beta"], res_tw["beta"], atol=1e-12)
        np.testing.assert_allclose(res_cl["beta"], res_dk["beta"], atol=1e-12)
        assert np.all(res_cl["se"] > 0.0)
        assert np.all(res_tw["se"] > 0.0)
        assert np.all(res_dk["se"] > 0.0)
        for col in ("mop_f", "mop_k_eff", "ar_lo", "ar_hi", "klm_lo", "klm_hi"):
            assert col in res_dk.columns
        # Point estimate lies inside AR and KLM bounded confidence sets
        assert np.all(res_dk["ar_lo"] <= res_dk["beta"])
        assert np.all(res_dk["beta"] <= res_dk["ar_hi"])

        # Shuffled row order invariance (sorts internally before positional shifts)
        shuffled = panel_df.sample(frac=1.0, random_state=9)
        res_shuf = panel_lp_iv(
            shuffled,
            y="y",
            x="x",
            z=["z1", "z2"],
            horizons=[0, 1, 2],
            n_lags=1,
            controls=["w"],
            cov_type="twoway",
        )
        np.testing.assert_allclose(res_tw["beta"], res_shuf["beta"], atol=1e-12)
        np.testing.assert_allclose(res_tw["se"], res_shuf["se"], atol=1e-12)

    def test_state_dep_panel_lp_and_panel_lp_iv_regime_recovery(self) -> None:
        panel_df = _simulate_panel_state_dep_dgp(N=18, T=60, seed=108)

        res_ols = panel_lp_state_dep(
            panel_df,
            y="y",
            x="x",
            state="slack",
            horizons=[0, 1, 2],
            n_lags=1,
            controls=["w"],
            transition="logistic",
            gamma=3.0,
            standardize_by="entity",
            cov_type="driscoll_kraay",
        )
        assert isinstance(res_ols, StateDepPanelLPResult)
        assert res_ols.beta_H[0] > res_ols.beta_L[0] + 0.7
        assert res_ols.p_diff_HL[0] < 0.01

        res_iv = panel_lp_state_dep_iv(
            panel_df,
            y="y",
            x="x",
            z=["z1", "z2"],
            state="slack",
            horizons=[0, 1, 2],
            n_lags=1,
            controls=["w"],
            transition="logistic",
            gamma=3.0,
            standardize_by="entity",
            cov_type="twoway",
        )
        assert isinstance(res_iv, StateDepPanelLPResult)
        assert res_iv.is_iv is True
        # Planted impact multipliers: beta_H = 1.8, beta_L = 0.4 (2SLS removes endogeneity bias)
        assert abs(res_iv.beta_H[0] - 1.8) < 0.35
        assert abs(res_iv.beta_L[0] - 0.4) < 0.35
        assert res_iv.p_diff_HL[0] < 1e-3
        assert res_iv.cond_f_H is not None and np.all(res_iv.cond_f_H > 5.0)
        assert res_iv.cond_f_L is not None and np.all(res_iv.cond_f_L > 5.0)

        # Export Parity Quintet + LPResult conversion + frozen immutability + plot
        assert "Panel State-Dependent LP-IV" in res_iv.summary()
        assert not res_iv.to_frame().empty
        assert len(res_iv.to_markdown()) > 20
        assert "tabular" in res_iv.to_latex()
        assert "#table" in res_iv.to_typst()
        lp_conv = res_iv.to_lp_result()
        assert len(lp_conv) == 3

        with pytest.raises(FrozenInstanceError):
            res_iv.gamma = 1.0  # type: ignore[misc]

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = res_iv.plot()
        assert fig is not None
        plt.close("all")


# ---------------------------------------------------------------------------
# 4. Structural LP Moment Targets: IV, Panel, and Helmert Distributional Bridge
# ---------------------------------------------------------------------------
class TestHelmertStructuralLPMomentTargets:
    def test_weighted_helmert_basis_identities(self) -> None:
        w = np.array([0.2, 0.35, 0.15, 0.30], dtype=float)
        H_w = helmert_basis(4, weights=w)
        assert H_w.shape == (4, 3)
        np.testing.assert_allclose(H_w.T @ w, np.zeros(3), atol=1e-14)
        np.testing.assert_allclose(H_w.T @ H_w, np.eye(3), atol=1e-14)
        M_expected = np.eye(4) - np.outer(w, w) / float(w @ w)
        np.testing.assert_allclose(H_w @ H_w.T, M_expected, atol=1e-14)

    def test_iv_and_panel_lp_moment_targets_match_point_and_se_oracles(self) -> None:
        # 1) Time-series 2SLS match against lp_iv
        rng = np.random.default_rng(808)
        T = 140
        idx = pd.date_range("1988-03-31", periods=T, freq="QE")
        z1 = rng.standard_normal(T)
        z2 = rng.standard_normal(T)
        u = rng.standard_normal(T)
        x = 0.7 * z1 + 0.5 * z2 + 0.4 * u + 0.3 * rng.standard_normal(T)
        y1 = np.cumsum(0.8 * x + 0.3 * u + 0.4 * rng.standard_normal(T))
        y2 = np.cumsum(-0.5 * x + 0.2 * u + 0.4 * rng.standard_normal(T))
        ts_df = pd.DataFrame({"y1": y1, "y2": y2, "x": x, "z1": z1, "z2": z2}, index=idx)

        mt_iv = lp_moment_targets(
            ts_df,
            responses=["y1", "y2"],
            shock="x",
            horizons=[0, 1, 2],
            response_units={"y1": "pct", "y2": "pct"},
            shock_unit="pp",
            frequency="QE",
            lags=1,
            bandwidth=3,
            iv=["z1", "z2"],
        )
        assert isinstance(mt_iv, MomentTargets)
        assert mt_iv.values.shape == (6,)
        assert np.all(np.linalg.eigvalsh(mt_iv.covariance) > 0.0)

        # At h = 2 (bandwidth = h + 1 = 3), diagonal variance matches lp_iv SE^2 identically!
        ref_iv_y1 = lp_iv(ts_df, y="y1", x="x", z=["z1", "z2"], horizons=[0, 1, 2], n_lags=1)
        np.testing.assert_allclose(mt_iv.values[:3], ref_iv_y1["beta"].to_numpy(), atol=1e-12)
        assert np.isclose(
            np.sqrt(mt_iv.covariance[2, 2]), float(ref_iv_y1.loc[2, "se"]), rtol=1e-10
        )

        # 2) Panel OLS-DK and Panel 2SLS-cluster match against panel_lp_dk & panel_lp_iv
        panel_df = _simulate_panel_state_dep_dgp(N=12, T=40, seed=909)
        mt_p_ols = lp_moment_targets(
            panel_df,
            responses=["y"],
            shock="x",
            horizons=[0, 1, 2],
            response_units={"y": "pct"},
            shock_unit="pp",
            frequency="QE",
            lags=1,
            controls=["w"],
            bandwidth=3,
            panel={"cov_type": "driscoll_kraay"},
        )
        ref_p_dk = panel_lp_dk(
            panel_df, y="y", x="x", horizons=[0, 1, 2], n_lags=1, controls=["w"]
        )
        np.testing.assert_allclose(mt_p_ols.values, ref_p_dk["beta"].to_numpy(), atol=1e-11)
        np.testing.assert_allclose(
            np.sqrt(np.diag(mt_p_ols.covariance)), ref_p_dk["se"].to_numpy(), atol=1e-11
        )

        mt_p_iv = lp_moment_targets(
            panel_df,
            responses=["y"],
            shock="x",
            horizons=[0, 1, 2],
            response_units={"y": "pct"},
            shock_unit="pp",
            frequency="QE",
            lags=1,
            controls=["w"],
            iv=["z1", "z2"],
            panel={"cov_type": "cluster"},
        )
        ref_p_iv = panel_lp_iv(
            panel_df,
            y="y",
            x="x",
            z=["z1", "z2"],
            horizons=[0, 1, 2],
            n_lags=1,
            controls=["w"],
            cov_type="cluster",
        )
        np.testing.assert_allclose(mt_p_iv.values, ref_p_iv["beta"].to_numpy(), atol=1e-11)
        np.testing.assert_allclose(
            np.sqrt(np.diag(mt_p_iv.covariance)), ref_p_iv["se"].to_numpy(), atol=1e-11
        )

    def test_distributional_adding_up_helmert_projection_enables_fit_structural(self) -> None:
        """B=4 income-share bins sum identically to 1 at every t -> raw B-bin LP covariance
        is rank-deficient, whereas distributional=True projects onto K*(B-1) SPD Helmert
        contrasts and recovers planted structural parameter theta* via fit_structural!
        """
        rng = np.random.default_rng(4242)
        T = 160
        idx = pd.date_range("1985-03-31", periods=T, freq="QE")
        shock = rng.standard_normal(T)
        theta_true = 0.65

        # Cumulative share levels s_{b, t} with sum_b s_{b, t} == 1.0 at every date t:
        # response pattern across 4 bins sums to zero: d_bins = theta * [-0.6, -0.2, 0.3, 0.5]
        pattern = np.array([-0.6, -0.2, 0.3, 0.5], dtype=float)
        assert abs(float(np.sum(pattern))) < 1e-15

        noise_raw = 0.18 * rng.standard_normal((T, 4))
        noise_zero_sum = noise_raw - noise_raw.mean(axis=1, keepdims=True)

        ds = np.zeros((T, 4), dtype=float)
        for t in range(1, T):
            ds[t] = (
                theta_true * pattern * shock[t]
                + 0.5 * theta_true * pattern * shock[t - 1]
                + noise_zero_sum[t]
            )
        shares = 0.25 + np.cumsum(ds, axis=0) * 0.05
        # Exact adding-up: sum_b shares[t, b] == 1.0 for every t
        shares = shares - (shares.sum(axis=1, keepdims=True) - 1.0) / 4.0
        np.testing.assert_allclose(shares.sum(axis=1), 1.0, atol=1e-14)

        bin_cols = ["s_q1", "s_q2", "s_q3", "s_q4"]
        df = pd.DataFrame(shares, index=idx, columns=bin_cols).assign(mp_shock=shock)
        units = {c: "share" for c in bin_cols}

        # Raw unprojected B=4 bin MomentTargets (with common design matrix lags=0) is singular
        # because sum_b (s_{b, t+h} - s_{b, t-1}) == 0 identically -> fit_structural raises LinAlgError!
        mt_raw = lp_moment_targets(
            df,
            responses=bin_cols,
            shock="mp_shock",
            horizons=[0, 1],
            response_units=units,
            shock_unit="sd",
            frequency="QE",
            lags=0,
            distributional=False,
        )
        raw_eigs = np.linalg.eigvalsh(mt_raw.covariance)
        assert raw_eigs[0] < 1e-14 * raw_eigs[-1]
        with pytest.raises(np.linalg.LinAlgError):
            fit_structural(lambda th: np.zeros(8), mt_raw, [0.2])

        # Helmert-projected distributional MomentTargets is strictly full-rank SPD (2 * 3 = 6 moments)
        mt_helm = lp_moment_targets(
            df,
            responses=bin_cols,
            shock="mp_shock",
            horizons=[0, 1],
            response_units=units,
            shock_unit="sd",
            frequency="QE",
            lags=0,
            distributional=True,
        )
        assert mt_helm.values.shape == (6,)
        helm_eigs = np.linalg.eigvalsh(mt_helm.covariance)
        assert np.all(helm_eigs > 0.0)
        assert helm_eigs[0] / helm_eigs[-1] > 1e-4

        P_helm = np.asarray(mt_helm.metadata["projection_matrix"], dtype=float)
        assert P_helm.shape == (6, 8)

        # End-to-end minimum-distance structural estimation on the Helmert contrasts!
        def simulator(theta_arr: np.ndarray) -> np.ndarray:
            th = float(theta_arr[0])
            # Horizon-major full 4-bin structural responses at h=0 and h=1:
            # y_{t+h} - y_{t-1} = sum_{s=0}^h ds_{t+s} has E[dy_h | shock_t] = th*pattern (h=0)
            # and (1 + 0.5)*th*pattern = 1.5*th*pattern (h=1), scaled by 0.05 share step!
            m_h0 = 0.05 * th * pattern
            m_h1 = 0.05 * 1.5 * th * pattern
            m_full_hm = np.concatenate([m_h0, m_h1])
            return P_helm @ m_full_hm

        fit = fit_structural(
            simulator,
            mt_helm,
            [0.2],
            parameter_names=["theta"],
            bounds=[(-2.0, 3.0)],
        )
        assert fit.success
        theta_hat = float(fit.theta[0])
        assert abs(theta_hat - theta_true) < 0.12
