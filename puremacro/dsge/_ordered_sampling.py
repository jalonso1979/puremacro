"""Reproducible Dynare-style random-walk chains for ordered estimation."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from puremacro import _backend
from puremacro.mcmc import (
    mcse_mean, multichain_ess, random_walk_metropolis, rank_normalized_rhat,
)


@_backend.njit_fallback
def _kalman_scores(y, transition, observation, noise, process, intercept, mean, cov):
    """Full-observation Gaussian filter for repeated proposals, without a ridge.

    The ordered observation equation augments the state with innovations,
    has zero transition intercept and has already rejected missing rows.
    Whiten the innovation and the state/observation covariance together.
    """
    scores = np.empty(len(y))
    n = y.shape[1]
    for t in range(len(y)):
        cross = observation @ cov
        error = y[t] - observation @ mean - intercept
        forecast = cross @ observation.T + noise
        # Same near-singularity rule as the reference filter.
        eigen = np.linalg.eigvalsh((forecast + forecast.T) * .5)
        if eigen[0] <= np.finfo(np.float64).eps * n * eigen[-1]:
            raise ValueError("singular forecast covariance at proposal")
        chol = np.linalg.cholesky(forecast)
        for i in range(n):
            for j in range(i):
                error[i] -= chol[i, j] * error[j]
                cross[i] -= chol[i, j] * cross[j]
            error[i] /= chol[i, i]
            cross[i] /= chol[i, i]
        gain = transition @ cross.T
        mean = transition @ mean + gain @ error
        cov = transition @ cov @ transition.T + process - gain @ gain.T
        cov = (cov + cov.T) * .5
        scores[t] = -.5 * (n * math.log(2 * math.pi) + error @ error
                           + 2 * np.log(np.diag(chol)).sum())
    return scores


def _proposal_scores(ssm, y, mean, cov):
    return _kalman_scores(
        y, ssm.T, ssm.Z, ssm.H, ssm.R @ ssm.Q @ ssm.R.T, ssm.d, mean, cov,
    )


def _check_proposal_filter(work, scores, evaluate):
    """The full filter is authoritative. Check each date before using compiled scores."""
    if work < 100_000 or not _backend.backend_available("numba"):
        return False
    try:
        from numba.core.errors import NumbaError
    except ImportError:
        return False
    try:
        trial = evaluate()
    except NumbaError as exc:
        warnings.warn(f"Using the full proposal filter after a Numba error: {exc}",
                      RuntimeWarning, stacklevel=2)
        return False
    if not np.allclose(trial, scores, rtol=1e-9, atol=1e-9):
        raise RuntimeError("accelerated proposal scores disagree with the full Kalman filter")
    return True


def _sample_chains(
    log_joint,
    mode,
    local_cov,
    names,
    options,
    *,
    priors=None,
    log_likelihood_only=None,
    grad_log_joint=None,
):
    """Posterior sampling for ordered estimation ('rwmh', 'nuts', or 'smc')."""
    method_raw = options.get("posterior_sampling_method") or options.get("sampler") or "random_walk_metropolis_hastings"
    method = str(method_raw).strip().lower()

    n = int(options["mh_replic"])
    count = int(options["mh_nblocks"])
    skipped = math.floor(n * options["mh_drop"])
    retained = max(1, n - skipped)

    if method in ("nuts", "hmc"):
        from .bayesian import _build_unconstrained_bijector
        from .nuts import _numerical_gradient, nuts_sample

        if priors:
            supports = [(float(p["lb"]), float(p["ub"])) for p in priors]
        else:
            supports = [(-math.inf, math.inf) for _ in names]

        fwd_bij, inv_bij, batch_fwd_bij = _build_unconstrained_bijector(supports)

        def _u_target_and_grad(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
            th_vec, dtheta_du, log_jac, d_log_jac_du = fwd_bij(u_vec)
            if grad_log_joint is not None:
                lp_th, g_th = grad_log_joint(th_vec)
            else:
                lp_th = float(log_joint(th_vec))
                if not math.isfinite(lp_th):
                    return -math.inf, np.zeros(len(names), dtype=float)
                g_th = _numerical_gradient(
                    log_joint, th_vec, eps=1e-5, fx=lp_th, method="central", bounds=supports,
                )
            if not math.isfinite(lp_th) or not np.all(np.isfinite(g_th)):
                return -math.inf, np.zeros(len(names), dtype=float)
            tot_lp = float(lp_th + log_jac)
            tot_g = np.asarray(g_th, dtype=float) * dtheta_du + d_log_jac_du
            if not math.isfinite(tot_lp) or not np.all(np.isfinite(tot_g)):
                return -math.inf, np.zeros(len(names), dtype=float)
            return tot_lp, tot_g

        u_mode = inv_bij(mode)
        _, jac_m, _, _ = fwd_bij(u_mode)
        u_var = np.clip(np.diag(local_cov) / np.maximum(jac_m ** 2, 1e-8), 1e-4, 1e4)
        warmup = max(skipped, 30)
        nuts_res = nuts_sample(
            _u_target_and_grad,
            init_params=u_mode,
            n_draws=retained,
            n_chains=count,
            warmup=warmup,
            target_accept=float(options.get("nuts_target_accept", 0.80)),
            max_tree_depth=int(options.get("nuts_max_tree_depth", 8)),
            mass_matrix_diag=u_var,
            param_names=names,
            seed=int(options.get("seed", 0)),
        )
        chains = batch_fwd_bij(nuts_res.draws)
        diagnostics = []
        for i in range(count):
            acc = float(nuts_res.accept_rates[i]) if i < len(nuts_res.accept_rates) else 0.0
            diagnostics.append(dict(
                chain=i + 1, initial_attempts=1, proposals=retained + warmup,
                discarded=skipped, retained=retained, acceptance_rate=acc,
                retained_moves=int(np.count_nonzero(np.any(np.diff(chains[i], axis=0) != 0, axis=1))),
            ))
        out = _chain_tables(chains, diagnostics, names, skipped)
        out["_sampler_label"] = "No-U-Turn Sampler (unconstrained HMC)"
        return out

    if method == "smc":
        from .priors import ensure_prior
        from .smc import smc_estimate, systematic_resample

        if not priors or log_likelihood_only is None:
            raise ValueError("posterior_sampling_method='smc' requires Bayesian priors and likelihood")
        prior_objs = {nm: ensure_prior(dict(p)) for nm, p in zip(names, priors)}
        n_part = max(int(options.get("smc_particles") or max(n, 120)), 20)
        n_stg = max(int(options.get("smc_stages") or 25), 4)
        smc_res = smc_estimate(
            log_likelihood_only,
            prior_objs,
            n_particles=n_part,
            n_stages=n_stg,
            adaptive_tempering=True,
            seed=int(options.get("seed", 0)),
        )
        w_final = np.asarray(smc_res.weights, dtype=float)
        w_final = w_final / np.sum(w_final)
        chains = np.empty((count, retained, len(names)), dtype=float)
        diagnostics = []
        mean_acc = float(np.mean(smc_res.acceptance_rates)) if len(smc_res.acceptance_rates) > 0 else 0.0
        for i in range(count):
            rng_c = np.random.default_rng(int(options.get("seed", 0)) + 1009 + i)
            if retained <= len(w_final):
                idx_all = systematic_resample(w_final, rng_c)
                perm = rng_c.permutation(len(idx_all))[:retained]
                chains[i] = smc_res.particles[idx_all[perm]]
            else:
                chosen = rng_c.choice(len(w_final), size=retained, replace=True, p=w_final)
                chains[i] = smc_res.particles[chosen]
            diagnostics.append(dict(
                chain=i + 1, initial_attempts=1, proposals=n_part * len(smc_res.stage_tempering),
                discarded=skipped, retained=retained, acceptance_rate=mean_acc,
                retained_moves=int(np.count_nonzero(np.any(np.diff(chains[i], axis=0) != 0, axis=1))),
            ))
        out = _chain_tables(chains, diagnostics, names, skipped)
        out["_sampler_label"] = "Sequential Monte Carlo (tempered SMC)"
        out["_smc_mdd"] = float(smc_res.mdd)
        out["_smc_mdd_se"] = float(smc_res.mdd_se)
        return out

    if method not in ("random_walk_metropolis_hastings", "rwmh"):
        raise ValueError(
            f"Unsupported posterior_sampling_method={method_raw!r}; "
            "expected 'random_walk_metropolis_hastings', 'rwmh', 'nuts', or 'smc'"
        )

    scale = float(options["mh_jscale"])
    proposal = local_cov * scale**2
    # Require a valid Cholesky factor before dispatch. No jitter, adaptation
    # or hidden fallback to independent priors for a degenerate proposal.
    root = np.linalg.cholesky(proposal)
    seeds = np.random.SeedSequence(int(options["seed"])).spawn(count)
    chains = np.empty((count, n-skipped, len(names)))
    diagnostics = []
    for i, seed in enumerate(seeds):
        start, walk = seed.spawn(2)
        rng = np.random.default_rng(start)
        for attempt in range(1, 101):
            initial = mode + 2 * (root @ rng.standard_normal(len(mode)))
            if np.isfinite(log_joint(initial)):
                break
        else:
            raise RuntimeError(f"no feasible starting point in 100 attempts for chain {i+1}")
        sample = random_walk_metropolis(
            log_joint, initial, proposal, n, seed=int(walk.generate_state(1, dtype=np.uint64)[0]),
        )
        chains[i] = sample["chain"][skipped:]
        diagnostics.append(dict(
            chain=i+1, initial_attempts=attempt, proposals=n, discarded=skipped,
            retained=n-skipped, acceptance_rate=sample["accept_rate"],
            retained_moves=int(np.count_nonzero(np.any(np.diff(chains[i], axis=0) != 0, axis=1))),
        ))
    return _chain_tables(chains, diagnostics, names, skipped)


def _chain_tables(chains, diagnostics, names, skipped):
    """Summarize independent chains in original units after burn-in."""
    count, retained, _ = chains.shape
    n = retained + skipped
    index = pd.MultiIndex.from_product(
        [range(1, count+1), range(skipped+1, n+1)], names=("chain", "iteration"),
    )
    draws = pd.DataFrame(chains.reshape(-1, len(names)), index=index, columns=names)
    return dict(
        posterior_draws=draws,
        chain_diagnostics=pd.DataFrame(diagnostics).set_index("chain"),
        posterior_summary=_summaries(chains, names),
    )


def _summaries(chains, names):
    table = []
    for j, name in enumerate(names):
        values = chains[:, :, j]
        lo, median, hi = np.quantile(values, [.025, .5, .975])
        table.append(dict(
            parameter=name, mean=values.mean(), sd=values.std(ddof=1) if values.size > 1 else np.nan,
            q025=lo, median=median, q975=hi,
            stuck_chains=int(np.all(values == values[:, :1], axis=1).sum()),
            rhat=rank_normalized_rhat(values), ess_bulk=multichain_ess(values),
            ess_tail=multichain_ess(values, method="tail"), mcse_mean=mcse_mean(values),
        ))
    return pd.DataFrame(table).set_index("parameter")


def _convergence(summary, chains, restrictions=()):
    """Screen empirical mixing separately from model-specific inference limits.

    The thresholds are conservative reporting conventions, not a test of
    stationarity. In particular a finite bulk ESS cannot clear a stuck chain.
    Keep unavailable entries JSON-safe instead of dropping them from extrema.
    """
    count = len(chains)
    limits = dict(rhat_below=1.01, min_ess=400, min_chains=2)
    report = dict(
        status="not_sampled", screen_passed=False, chains=count, thresholds=limits,
        reasons=list(restrictions), failed_parameters=[],
    )
    if summary.empty:
        return report
    issues = []
    failed = set()
    if count < limits["min_chains"]:
        issues.append("Need at least two independent chains")
    for key, label in (("rhat", "R-hat"), ("ess_bulk", "bulk ESS"), ("ess_tail", "tail ESS")):
        values = summary[key]
        finite = np.isfinite(values)
        largest = key == "rhat"
        extreme = values.max() if largest else values.min()
        report[("max_" if largest else "min_") + key] = float(extreme) if finite.all() else None
        bad = ~finite | (values >= limits["rhat_below"] if largest else values < limits["min_ess"])
        if bad.any():
            rule = "below 1.01" if largest else "of at least 400"
            issues.append(f"Need a finite {label} {rule} for each quantity")
            failed.update(summary.index[bad])
    stuck = summary["stuck_chains"] > 0
    if stuck.any():
        issues.append("No retained movement in at least one chain")
        failed.update(summary.index[stuck])
    report.update(
        status="withheld" if issues or restrictions else "passed",
        screen_passed=not issues, retained=int(chains.retained.sum()),
        failed_parameters=[str(k) for k in summary.index if k in failed],
        reasons=[*issues, *restrictions],
    )
    return report


def _mixing_message(report):
    if not report or report["status"] == "not_sampled":
        return ""
    if report["status"] == "passed":
        return "Mixing screen passed. Convergence is not guaranteed."
    return "Convergence claim withheld. " + ". ".join(report["reasons"]) + "."


def _sensitivity_screen(jac, relative_tolerance):
    """Check angular separation of local, data-only sensitivity columns."""
    if not np.isfinite(jac).all():
        raise ValueError("nonfinite local sensitivity")
    # Rescale first to avoid underflow or overflow in squared column norms.
    maxima = np.max(np.abs(jac), axis=0)
    columns = jac / np.where(maxima > 0, maxima, 1.)
    norms = np.linalg.norm(columns, axis=0)
    normalized = columns / np.where(norms > 0, norms, 1.)
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0] * relative_tolerance))
    ratio = float(singular[-1] / singular[0]) if singular[0] and len(singular) == len(norms) else 0.
    status = "rank_deficient" if rank < len(norms) else "weak" if ratio < 1e-4 else "full_local_rank"
    return dict(status=status, rank=rank, dimension=len(norms), min_relative_singular=ratio,
                rank_tolerance=relative_tolerance, weak_threshold=1e-4)
