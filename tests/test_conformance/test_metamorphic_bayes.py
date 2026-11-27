"""Metamorphic conformance tests for Bayesian VAR (Minnesota) and SMC priors.

Covers exact mathematical invariants and regression checks:
1. ``puremacro.var.bvar``:
   - Uniform scalar scaling equivariance (A_list invariant, intercept and
     residuals scale by c, Sigma scales by c^2, correlation invariant).
   - Per-variable diagonal scaling equivariance Y -> Y D (with univariate
     sigma_i estimated from data: A_k -> D A_k D^{-1}, Sigma -> D Sigma D).
   - Conjugate NIW Gibbs posterior mean/draws equivariance, marginal
     log-likelihood Jacobian shift -(T - p) sum(log d_i), and GLP optimal
     hyperparameter selection invariance under moderate scaling.
   - Variable ordering permutation equivariance.
   - Strict xfail documenting small-scale breakdown of the NIW marginal
     likelihood and inverse-Wishart sampler due to unscaled additive ridges.
2. ``puremacro.inference.smc`` & ``puremacro.dsge.priors``:
   - Stage-0 and posterior draws stay strictly inside declared prior support
     with finite log-prior densities and zero boundary atoms (regression for
     the inverse-gamma and truncated-normal finding in the 2026-11-10
     econometrics review).
   - Strict xfails documenting the remaining unpatched duplicate prior
     initializer ``puremacro.dsge.smc._draw_prior_particles`` / ``smc_estimate``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge.priors import (
    BetaPrior,
    GammaPrior,
    InvGammaPrior,
    NormalPrior,
    UniformPrior,
    WeibullPrior,
    ensure_prior,
    log_prior,
)
from puremacro.dsge.smc import _draw_prior_particles, smc_estimate
from puremacro.inference.smc import _sample_from_prior, smc_sample
from puremacro.var.bvar import (
    _minnesota_log_marginal_likelihood,
    minnesota_gibbs,
    minnesota_optimal_lambda,
    minnesota_posterior,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_var_panel(T: int = 120, n: int = 3, seed: int = 42) -> pd.DataFrame:
    """Deterministic stationary VAR(2) panel with unequal scales and intercepts."""
    rng = np.random.default_rng(seed)
    A1 = np.array([[0.50, 0.12, -0.04], [0.05, 0.42, 0.10], [-0.03, 0.08, 0.38]])
    A2 = np.array([[0.10, 0.00, 0.02], [-0.02, 0.08, 0.00], [0.00, -0.03, 0.09]])
    intercept = np.array([0.25, -0.60, 0.12])
    scales = np.array([0.5, 2.2, 0.15])
    Y = np.zeros((T, n), dtype=float)
    for t in range(2, T):
        Y[t] = (
            intercept
            + A1 @ Y[t - 1]
            + A2 @ Y[t - 2]
            + scales * rng.standard_normal(n)
        )
    return pd.DataFrame(Y, columns=[f"y{i}" for i in range(n)])


def _cov2corr(S: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


# ---------------------------------------------------------------------------
# 1. Minnesota BVAR Scale & Permutation Equivariance
# ---------------------------------------------------------------------------


class TestMinnesotaScaleEquivariance:
    """Scale and permutation equivariance for ``puremacro.var.bvar``."""

    @pytest.mark.parametrize("scale", [0.05, 3.7, 25.0])
    @pytest.mark.parametrize("lambda2", [0.5, 1.0])
    def test_minnesota_posterior_uniform_scale_equivariance(
        self, scale: float, lambda2: float
    ) -> None:
        df = _make_var_panel(T=120, n=3, seed=42)
        df_scaled = df * scale

        res_base = minnesota_posterior(
            df, p=2, lambda1=0.2, lambda2=lambda2, lambda3=1.0
        )
        res_scaled = minnesota_posterior(
            df_scaled, p=2, lambda1=0.2, lambda2=lambda2, lambda3=1.0
        )

        for A_base, A_sc in zip(res_base["A_list"], res_scaled["A_list"]):
            np.testing.assert_allclose(A_sc, A_base, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            res_scaled["intercept"], scale * res_base["intercept"], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            res_scaled["residuals"], scale * res_base["residuals"], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            res_scaled["Sigma"], (scale ** 2) * res_base["Sigma"], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            _cov2corr(res_scaled["Sigma"]),
            _cov2corr(res_base["Sigma"]),
            rtol=1e-11,
            atol=1e-11,
        )

    def test_minnesota_posterior_diagonal_scale_equivariance(self) -> None:
        """Per-variable scaling Y -> Y D relies on data-estimated sigma_i scaling as d_i."""
        df = _make_var_panel(T=120, n=3, seed=7)
        diag_scales = np.array([2.5, 0.3, 10.0])
        D = np.diag(diag_scales)
        D_inv = np.diag(1.0 / diag_scales)
        df_scaled = pd.DataFrame(df.to_numpy() @ D, columns=df.columns)

        res_base = minnesota_posterior(df, p=2, lambda1=0.2, lambda2=0.35, lambda3=1.5)
        res_scaled = minnesota_posterior(
            df_scaled, p=2, lambda1=0.2, lambda2=0.35, lambda3=1.5
        )

        for A_base, A_sc in zip(res_base["A_list"], res_scaled["A_list"]):
            np.testing.assert_allclose(
                A_sc, D @ A_base @ D_inv, rtol=1e-11, atol=1e-11
            )
        np.testing.assert_allclose(
            res_scaled["intercept"], D @ res_base["intercept"], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            res_scaled["residuals"], res_base["residuals"] @ D, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            res_scaled["Sigma"], D @ res_base["Sigma"] @ D, rtol=1e-11, atol=1e-11
        )

    @pytest.mark.parametrize("scale", [1e-5, 1e5])
    def test_minnesota_posterior_extreme_scale_equivariance(self, scale: float) -> None:
        """minnesota_posterior uses unridged lstsq so equivariance holds across 10 orders of magnitude."""
        df = _make_var_panel(T=100, n=3, seed=13)
        res_base = minnesota_posterior(df, p=2, lambda1=0.2, lambda2=0.5, lambda3=1.0)
        res_scaled = minnesota_posterior(
            df * scale, p=2, lambda1=0.2, lambda2=0.5, lambda3=1.0
        )

        for A_base, A_sc in zip(res_base["A_list"], res_scaled["A_list"]):
            np.testing.assert_allclose(A_sc, A_base, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            res_scaled["intercept"],
            scale * res_base["intercept"],
            rtol=1e-11,
            atol=1e-11 * scale,
        )
        np.testing.assert_allclose(
            res_scaled["Sigma"],
            (scale ** 2) * res_base["Sigma"],
            rtol=1e-11,
            atol=1e-11 * (scale ** 2),
        )

    def test_minnesota_gibbs_and_optimal_lambda_moderate_diagonal_scale_equivariance(
        self,
    ) -> None:
        """Under moderate per-variable scaling, NIW Gibbs and marginal likelihood stay equivariant."""
        df = _make_var_panel(T=100, n=3, seed=21)
        p = 2
        diag_scales = np.array([2.5, 0.3, 10.0])
        D = np.diag(diag_scales)
        D_inv = np.diag(1.0 / diag_scales)
        df_scaled = pd.DataFrame(df.to_numpy() @ D, columns=df.columns)

        g_base = minnesota_gibbs(
            df, p=p, n_draws=30, burn=0, lambda1=0.2, rng=np.random.default_rng(11)
        )
        g_scaled = minnesota_gibbs(
            df_scaled, p=p, n_draws=30, burn=0, lambda1=0.2, rng=np.random.default_rng(11)
        )

        assert g_scaled["nu_post"] == g_base["nu_post"]
        np.testing.assert_allclose(
            g_scaled["intercept_mean"],
            D @ g_base["intercept_mean"],
            rtol=1e-11,
            atol=1e-11,
        )
        for k in range(p):
            np.testing.assert_allclose(
                g_scaled["A_mean"][k],
                D @ g_base["A_mean"][k] @ D_inv,
                rtol=1e-11,
                atol=1e-11,
            )
            np.testing.assert_allclose(
                g_scaled["A_draws"][:, k],
                D @ g_base["A_draws"][:, k] @ D_inv,
                rtol=1e-9,
                atol=1e-9,
            )
        np.testing.assert_allclose(
            g_scaled["Sigma_draws"],
            D @ g_base["Sigma_draws"] @ D,
            rtol=1e-9,
            atol=1e-9,
        )

        # Log marginal likelihood shifts by exact data-transformation Jacobian:
        # -(T - p) * sum_i log(d_i).
        Y_arr = df.to_numpy()
        Y_scaled_arr = df_scaled.to_numpy()
        ml_base = _minnesota_log_marginal_likelihood(Y_arr, p, 0.2)
        ml_scaled = _minnesota_log_marginal_likelihood(Y_scaled_arr, p, 0.2)
        expected_shift = -(len(Y_arr) - p) * float(np.sum(np.log(diag_scales)))
        assert (ml_scaled - ml_base) == pytest.approx(expected_shift, rel=1e-6, abs=1e-5)

        opt_base = minnesota_optimal_lambda(df, p=p)
        opt_scaled = minnesota_optimal_lambda(df_scaled, p=p)
        assert opt_scaled["lambda1"] == opt_base["lambda1"]
        assert opt_scaled["lambda3"] == opt_base["lambda3"]

    def test_minnesota_permutation_equivariance(self) -> None:
        """Permuting panel variable columns permutes posterior coefficients and Sigma."""
        df = _make_var_panel(T=100, n=3, seed=31)
        perm = [2, 0, 1]
        P_mat = np.eye(3)[perm]
        df_perm = df.iloc[:, perm]

        mp_base = minnesota_posterior(df, p=2, lambda1=0.2, lambda2=0.4, lambda3=1.0)
        mp_perm = minnesota_posterior(df_perm, p=2, lambda1=0.2, lambda2=0.4, lambda3=1.0)

        for A_b, A_p in zip(mp_base["A_list"], mp_perm["A_list"]):
            np.testing.assert_allclose(A_p, P_mat @ A_b @ P_mat.T, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            mp_perm["intercept"], P_mat @ mp_base["intercept"], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            mp_perm["Sigma"], P_mat @ mp_base["Sigma"] @ P_mat.T, rtol=1e-11, atol=1e-11
        )

        g_base = minnesota_gibbs(
            df, p=2, n_draws=10, burn=0, lambda1=0.2, rng=np.random.default_rng(5)
        )
        g_perm = minnesota_gibbs(
            df_perm, p=2, n_draws=10, burn=0, lambda1=0.2, rng=np.random.default_rng(5)
        )
        for k in range(2):
            np.testing.assert_allclose(
                g_perm["A_mean"][k],
                P_mat @ g_base["A_mean"][k] @ P_mat.T,
                rtol=1e-11,
                atol=1e-11,
            )

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "puremacro.var.bvar._minnesota_log_marginal_likelihood adds unscaled "
            "1e-8 * I / 1e-12 * I ridges and _inv_wishart adds unscaled 1e-12 * I, "
            "breaking scale equivariance of log_ml, optimal lambda selection, and "
            "Sigma_draws when data scale is ~1e-5."
        ),
    )
    def test_minnesota_niw_small_scale_equivariance_unscaled_ridge(self) -> None:
        df = _make_var_panel(T=80, n=3, seed=42)
        c = 1e-5
        df_small = df * c

        opt_base = minnesota_optimal_lambda(df, p=2)
        opt_small = minnesota_optimal_lambda(df_small, p=2)
        assert (opt_small["lambda1"], opt_small["lambda3"]) == (
            opt_base["lambda1"],
            opt_base["lambda3"],
        )

        ml_base = _minnesota_log_marginal_likelihood(df.to_numpy(), 2, 0.2)
        ml_small = _minnesota_log_marginal_likelihood(df_small.to_numpy(), 2, 0.2)
        expected_shift = -(len(df) - 2) * 3 * math.log(c)
        assert (ml_small - ml_base) == pytest.approx(expected_shift, abs=1e-4)

        g_base = minnesota_gibbs(df, p=2, n_draws=20, burn=0, rng=np.random.default_rng(1))
        g_small = minnesota_gibbs(
            df_small, p=2, n_draws=20, burn=0, rng=np.random.default_rng(1)
        )
        np.testing.assert_allclose(
            g_small["Sigma_draws"],
            (c ** 2) * g_base["Sigma_draws"],
            rtol=1e-8,
            atol=0.0,
        )


# ---------------------------------------------------------------------------
# 2. SMC Prior Support & Boundary-Atom Regression Conformance
# ---------------------------------------------------------------------------


class TestSMCPriorSupportConformance:
    """Initial and posterior SMC particle draws stay strictly inside prior support."""

    def test_inference_smc_invgamma_and_truncated_normal_stay_in_support(self) -> None:
        """Regression for the 2026-11-10 econometrics-review inverse-gamma & boundary-atom findings."""
        rng = np.random.default_rng(7)
        n = 4096

        ig_spec = {"dist": "invgamma", "mean": 0.1, "std": 2.0}
        ig_prior = ensure_prior(ig_spec)
        ig_draws = _sample_from_prior(ig_prior, n, rng)
        assert np.all(ig_draws > 0.0)
        assert np.all((ig_draws > ig_prior.lb) & (ig_draws < ig_prior.ub))
        assert np.sum(ig_draws == ig_prior.lb) == 0
        assert np.all(np.isfinite(ig_prior.logpdf(ig_draws)))

        # Bounded inverse-gamma (type1 and type2)
        ig_bnd = InvGammaPrior(mean=0.1, std=2.0, lb=0.05, ub=0.5)
        ig_bnd_draws = _sample_from_prior(ig_bnd, n, rng)
        assert np.all((ig_bnd_draws > 0.05) & (ig_bnd_draws < 0.5))
        assert np.all(np.isfinite(ig_bnd.logpdf(ig_bnd_draws)))

        ig2_bnd = InvGammaPrior(s=0.5, nu=5.0, kind="type2", lb=0.05, ub=2.0)
        ig2_draws = _sample_from_prior(ig2_bnd, n, rng)
        assert np.all((ig2_draws > 0.05) & (ig2_draws < 2.0))
        assert np.all(np.isfinite(ig2_bnd.logpdf(ig2_draws)))

        # Truncated normal must produce zero boundary point-mass atoms
        tn_half = NormalPrior(mean=0.0, std=1.0, lb=0.0, ub=math.inf)
        tn_half_draws = _sample_from_prior(tn_half, n, rng)
        assert np.sum(tn_half_draws == 0.0) == 0
        assert np.all(tn_half_draws > 0.0)
        assert np.all(np.isfinite(tn_half.logpdf(tn_half_draws)))

        # Extreme-tail truncation where naive 50-step rejection falls back to clipping
        tn_tail = NormalPrior(mean=-5.0, std=1.0, lb=0.0, ub=5.0)
        tn_tail_draws = _sample_from_prior(tn_tail, n, rng)
        assert np.sum(tn_tail_draws == 0.0) == 0
        assert np.all((tn_tail_draws > 0.0) & (tn_tail_draws < 5.0))
        assert np.all(np.isfinite(tn_tail.logpdf(tn_tail_draws)))

    def test_inference_smc_all_six_prior_families_stay_in_strict_support(self) -> None:
        rng = np.random.default_rng(2026)
        specs = [
            InvGammaPrior(mean=0.2, std=0.5, lb=0.02, ub=1.5),
            {"dist": "invgamma", "mean": 0.15, "std": 0.8, "lb": 0.01, "ub": 3.0},
            NormalPrior(mean=0.5, std=0.4, lb=0.1, ub=1.2),
            BetaPrior(mean=0.5, std=0.1, lb=0.35, ub=0.65),
            BetaPrior(mean=0.5, std=0.4, shift=-1.0, scale=3.0, lb=-0.5, ub=1.5),
            GammaPrior(mean=1.5, std=0.6, shift=0.2, lb=0.6, ub=2.8),
            WeibullPrior(mean=1.2, std=0.5, shift=0.1, lb=0.4, ub=2.5),
            UniformPrior(lb=-0.75, ub=1.25),
        ]
        for spec in specs:
            prior = ensure_prior(spec)
            draws = _sample_from_prior(spec, 2048, rng)
            assert np.all((draws > prior.lb) & (draws < prior.ub))
            assert np.all(np.isfinite(prior.logpdf(draws)))

    def test_smc_sample_end_to_end_respects_prior_support(self) -> None:
        """All posterior particles returned by smc_sample stay strictly inside prior support."""
        priors = {
            "sig_ig": InvGammaPrior(mean=0.2, std=0.8, lb=0.05, ub=0.8),
            "rho_beta": BetaPrior(mean=0.5, std=0.1, lb=0.35, ub=0.75),
            "mu_norm": NormalPrior(mean=-2.0, std=1.0, lb=0.0, ub=2.0),
            "gam": GammaPrior(mean=1.2, std=0.5, lb=0.5, ub=2.5),
            "wei": WeibullPrior(mean=1.0, std=0.4, lb=0.3, ub=2.0),
        }
        target_center = np.array([0.25, 0.55, 0.30, 1.10, 0.90])

        def _ll_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            diff = theta - target_center
            return float(-0.5 * np.sum((diff / 0.3) ** 2)), -diff / (0.3 ** 2)

        res = smc_sample(
            _ll_grad,
            priors,
            n_particles=150,
            mutation="rw",
            n_steps=2,
            seed=19,
        )
        for j, name in enumerate(res.param_names):
            pr = priors[name]
            col = res.particles[:, j]
            assert np.all((col > pr.lb) & (col < pr.ub))
            assert np.all(np.isfinite(pr.logpdf(col)))
        for row in res.particles:
            p_dict = {nm: float(row[j]) for j, nm in enumerate(res.param_names)}
            assert math.isfinite(log_prior(p_dict, priors))

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "puremacro.dsge.smc._draw_prior_particles ignores [lb, ub] truncation on "
            "invgamma/beta/gamma priors and clips extreme-tail truncated normal draws "
            "onto the boundary atom, leaving out-of-support particles with -inf log_prior "
            "even in smc_estimate outputs."
        ),
    )
    def test_dsge_smc_draw_prior_particles_respects_bounded_support(self) -> None:
        priors = {
            "sig": InvGammaPrior(mean=0.1, std=2.0, lb=0.05, ub=0.5),
            "rho": BetaPrior(mean=0.5, std=0.1, lb=0.4, ub=0.6),
            "gam": GammaPrior(mean=1.0, std=0.5, lb=0.8, ub=2.0),
            "tn": NormalPrior(mean=-5.0, std=1.0, lb=0.0, ub=5.0),
        }
        particles, names = _draw_prior_particles(priors, 1024, np.random.default_rng(7))
        for j, name in enumerate(names):
            pr = priors[name]
            col = particles[:, j]
            assert np.sum(col == pr.lb) == 0
            assert np.all((col > pr.lb) & (col < pr.ub))
            assert np.all(np.isfinite(pr.logpdf(col)))

        res = smc_estimate(
            lambda _p: 0.0,
            {"sig": priors["sig"], "rho": priors["rho"]},
            n_particles=200,
            n_stages=2,
            adaptive_tempering=False,
            seed=7,
        )
        for row in res.particles:
            assert math.isfinite(
                log_prior({"sig": float(row[0]), "rho": float(row[1])}, priors)
            )

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "puremacro.dsge.smc._draw_prior_particles ignores (mean, std) on dict "
            "invgamma specs (defaulting to s=0.1, nu=2.0) and has no weibull branch "
            "(falling back to Normal and drawing non-positive values)."
        ),
    )
    def test_dsge_smc_draw_prior_particles_respects_invgamma_moments_and_weibull_support(
        self,
    ) -> None:
        rng = np.random.default_rng(11)
        ig_dict = {"sig": {"dist": "invgamma", "mean": 2.0, "std": 0.5}}
        ig_draws, _ = _draw_prior_particles(ig_dict, 4096, rng)
        # Declared mean is 2.0 (SE ~ 0.5 / sqrt(4096) ~ 0.008); buggy fallback s=0.1, nu=2 gives ~0.39.
        assert abs(float(np.mean(ig_draws[:, 0])) - 2.0) < 0.1

        weib_dict = {"w": {"dist": "weibull", "mean": 1.2, "std": 0.4}}
        weib_draws, _ = _draw_prior_particles(weib_dict, 2048, rng)
        assert np.all(weib_draws[:, 0] > 0.0)
