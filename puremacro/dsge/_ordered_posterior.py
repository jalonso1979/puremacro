"""Interior posterior modes and checked local curvature for ordered estimation."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from ._estimated_params import _SHAPES, _UNSUPPORTED_SHAPES, _split_target
from .marginal import laplace_mdd
from .priors import _beta_ab, _logpdf_for_spec, _weibull_shape_scale


def _posterior_declarations(body: str, options: dict) -> bool:
    """Check prior grammar before constructing prior objects."""
    statements = [s.strip() for s in body.split(";") if s.strip()]
    has_pdf = [bool(re.search(r"\b\w+_pdf\b", s, flags=re.I)) for s in statements]
    if not any(has_pdf):
        if options["cova_compute"] != 0:
            raise ValueError("ordered maximum likelihood requires cova_compute=0")
        return False

    mc = options["mode_compute"]
    mh_rep = int(options.get("mh_replic") or 0)
    has_mode_file = bool(options.get("mode_file"))

    if mc not in (0, 1, 3, 4, 5, 6, 8):
        raise ValueError("ordered posterior estimation requires mode_compute in (0, 1, 3, 4, 5, 6, 8)")
    if mc == 0 and options["cova_compute"] == 1 and not mh_rep and not has_mode_file:
        raise ValueError(
            "ordered posterior mode_compute=0 with cova_compute=1 requires mh_replic > 0 or mode_file"
        )
    if options["cova_compute"] != 1 and not (mc == 0 and not mh_rep):
        raise ValueError("ordered posterior modes require cova_compute=1")

    strict_laplace_8 = (
        mc == 8
        and not mh_rep
        and options.get("lik_init", 1) == 1
        and not options.get("diffuse_filter")
        and not has_mode_file
        and not options.get("prefilter")
    )

    for statement in statements:
        kind, targets, remainder = _split_target(statement)
        fields = [x.strip() for x in remainder.split(",")] if remainder.strip() else []
        fields_low = [x.lower() for x in fields]
        name = targets[0] if len(targets) == 1 else f"CORR_{targets[0]}_{targets[1]}"

        shape_at = next((i for i, f in enumerate(fields_low) if f in _SHAPES), None)
        if shape_at is None:
            raise ValueError(f"{name} needs a prior in a Bayesian estimated_params block")

        family = fields_low[shape_at]
        if family in _UNSUPPORTED_SHAPES:
            raise ValueError(f"{name} uses unsupported prior family {family!r}")

        if strict_laplace_8 and kind != "corr":
            if len(fields_low) not in (3, 4) or shape_at not in (0, 1) or len(fields_low) - shape_at != 3:
                raise ValueError(
                    f"{name} needs a prior for ordered posterior modes. "
                    "Use an optional initial value, family, mean and standard deviation only. "
                    "Search bounds, prior shifts, proposal scales and correlations are unsupported."
                )
            if family not in {"normal_pdf", "beta_pdf", "gamma_pdf", "inv_gamma_pdf", "inv_gamma1_pdf"}:
                raise ValueError(f"{name} needs a supported independent prior on every target")

        if family == "normal_pdf" and kind == "stderr":
            raise ValueError(f"{name} needs a prior with strictly positive support")

        tail = fields_low[shape_at + 1:]
        if family == "uniform_pdf":
            if len(tail) < 2:
                raise ValueError(f"{name} uniform_pdf needs moments or bounds")
            continue

        if len(tail) < 2 or not tail[0] or not tail[1]:
            raise ValueError(f"{name} needs explicit numeric prior moments")
        first, second = tail[0], tail[1]
        try:
            mean, std = float(first), float(second)
        except ValueError as exc:
            raise ValueError(f"{name} needs explicit numeric prior moments") from exc
        if (family in {"inv_gamma_pdf", "inv_gamma1_pdf"} and std == math.inf
                and second in ("inf", "+inf") and mean > 0 and math.isfinite(mean)):
            continue
        if not (math.isfinite(mean) and math.isfinite(std) and std > 0):
            raise ValueError(f"{name} needs finite prior moments with positive standard deviation")
        if mean + std == mean or not 0 < std * std < math.inf:
            raise ValueError(f"{name} prior scale is outside numerical precision")

        p3_val = float(tail[2]) if len(tail) >= 3 and tail[2] else None
        p4_val = float(tail[3]) if len(tail) >= 4 and tail[3] else None

        if family == "beta_pdf":
            shift = 0.0 if p3_val is None else p3_val
            scale = (1.0 if p4_val is None else p4_val) - shift
            if scale <= 0:
                raise ValueError(f"{name} beta_pdf requires upper bound > shift")
            least = min(_beta_ab((mean - shift) / scale, std / scale))
            if strict_laplace_8 and (least == 1 or (least < 1 and not mh_rep)):
                raise ValueError("both beta shapes must exceed one for an interior posterior study")
        elif family == "gamma_pdf":
            shift = 0.0 if p3_val is None else p3_val
            if mean - shift <= 0:
                raise ValueError(f"{name} gamma_pdf requires mean > shift")
            if strict_laplace_8 and (mean - shift) <= std:
                raise ValueError("gamma shape must exceed one for an interior posterior study")
    return True


def _posterior_inputs(specs):
    """Use full prior supports, honouring generalised shifts/scales and boundary poles."""
    priors = []
    for spec in specs:
        prior = spec.prior.to_dict()
        dist = prior["dist"]
        shift = float(prior.get("shift") or 0.0)
        scale = float(prior.get("scale") or 1.0)

        if dist == "beta":
            a_b, b_b = _beta_ab((prior["mean"] - shift) / scale, prior["std"] / scale)
            if min(a_b, b_b) <= 1.0:
                prior["boundary_pole"] = True
            nat_lo, nat_hi = shift, shift + scale
        elif dist == "gamma":
            if ((prior["mean"] - shift) / prior["std"]) ** 2 <= 1.0:
                prior["boundary_pole"] = True
            nat_lo, nat_hi = shift, math.inf
        elif dist == "weibull":
            w_shape = prior.get("shape")
            if w_shape is None:
                w_shape, _ = _weibull_shape_scale(prior["mean"] - shift, prior["std"])
            if float(w_shape) <= 1.0:
                prior["boundary_pole"] = True
            nat_lo, nat_hi = shift, math.inf
        elif dist == "invgamma":
            nat_lo, nat_hi = 0.0, math.inf
        elif dist == "uniform":
            nat_lo, nat_hi = float(spec.lb), float(spec.ub)
        else:
            nat_lo, nat_hi = -math.inf, math.inf

        if spec.kind in ("corr_shock", "corr_obs"):
            nat_lo = max(nat_lo, -1.0)
            nat_hi = min(nat_hi, 1.0)

        # Apply explicit non-default truncation bounds if declared in estimated_params / bounds
        lo = nat_lo
        hi = nat_hi
        if math.isfinite(spec.lb) and not (dist in ("beta", "gamma", "invgamma") and abs(spec.lb - 1e-4) < 1e-12):
            lo = max(lo, float(spec.lb))
        if math.isfinite(spec.ub) and not (dist == "beta" and abs(spec.ub - 0.9999) < 1e-12):
            hi = min(hi, float(spec.ub))

        prior["lb"] = lo
        prior["ub"] = hi
        if not prior["lb"] < spec.start < prior["ub"] or not math.isfinite(spec.start):
            raise ValueError(f"{spec.name} needs a finite start strictly inside prior support")
        priors.append(prior)
    return priors


def _log_prior(priors, point):
    return math.fsum(float(_logpdf_for_spec(prior, value))
                     for prior, value in zip(priors, point))


def _derivatives(objective, point, delta, center):
    """Central differences in original parameter units, including cross terms."""
    directions = np.diag(delta)
    grad = np.empty_like(point)
    hess = np.empty((len(point), len(point)))
    for i, step in enumerate(directions):
        for sign in (-1, 1):
            if (point + sign * step)[i] == point[i]:
                raise RuntimeError("unresolved numerical step at posterior mode")
        left = objective(point - step)
        right = objective(point + step)
        grad[i] = (right - left) / (2 * delta[i])
        hess[i, i] = ((left - center) + (right - center)) / delta[i]**2
        for j in range(i):
            other = directions[j]
            cross = ((objective(point + step + other) - objective(point + step - other))
                     - (objective(point - step + other) - objective(point - step - other)))
            hess[i, j] = hess[j, i] = cross / (4 * delta[i] * delta[j])
    if not np.isfinite(hess).all() or not np.isfinite(grad).all():
        raise RuntimeError("nonfinite numerical derivatives at posterior mode")
    return grad, hess


def _curvature(objective, point, scales, distance, joint, names, *,
               sampling=False, local_steps=False, strict_clearance=True):
    """Refuse unstable or boundary approximations instead of adding a ridge."""
    delta = np.minimum(scales * .001, distance * .01)
    if np.any(delta <= 0):
        raise RuntimeError("posterior mode lies on the boundary")
    coarse_g, coarse_h = _derivatives(objective, point, delta, -joint)
    if local_steps:
        # Infinite-variance priors have no finite standard deviation. A
        # pilot Hessian estimates local scales before two independent
        # finite differences, with the same stability checks as usual.
        try:
            root = np.linalg.cholesky(coarse_h)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("pilot posterior curvature is not positive definite") from exc
        local_sd = np.linalg.norm(np.linalg.inv(root), axis=0)
        delta = np.minimum(.01 * local_sd, distance * .01)
        coarse_g, coarse_h = _derivatives(objective, point, delta, -joint)
    fine_g, fine_h = _derivatives(objective, point, .5 * delta, -joint)
    # Compare curvature in all directions, including low-curvature ones.
    # The generalized eigenvalues are invariant to parameter units.
    try:
        relative = eigh(coarse_h, fine_h, eigvals_only=True)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("posterior curvature is not positive definite") from exc
    change = float(np.max(np.abs(relative - 1.)))
    if not math.isfinite(change) or change > .001:
        raise RuntimeError("unstable posterior curvature under step halving")
    hess = (4 * fine_h - coarse_h) / 3
    gradient = (4 * fine_g - coarse_g) / 3
    diag = np.sqrt(np.diag(hess))
    correlation = hess / diag[:, None] / diag[None, :]
    if not np.isfinite(correlation).all() or np.linalg.cond(correlation) > 1e10:
        raise RuntimeError("ill-conditioned posterior curvature")
    inv = np.linalg.inv(np.linalg.cholesky(hess))
    covariance = inv.T @ inv
    if not np.isfinite(covariance).all():
        raise RuntimeError("nonfinite inverse posterior curvature")
    norm = float(np.linalg.norm(inv @ gradient))
    if not math.isfinite(norm) or norm > 1e-4:
        raise RuntimeError("posterior gradient too large for a local mode")
    sd = np.sqrt(np.diag(covariance))
    clearance = float(np.min(distance / sd))
    if clearance < 3. and not sampling and strict_clearance:
        raise RuntimeError("posterior mode within three local standard deviations of prior support boundary")
    labels = pd.Index(names, name="parameter")
    diagnostic = {
        "curvature_relative_change": change,
        "curvature_step_scale": "pilot local sd" if local_steps else "prior sd",
        "scaled_gradient_norm": norm,
        "support_distance_sd": clearance if np.isfinite(clearance) else None,
        "approximation": ("Laplace at an interior posterior mode" if clearance >= 3.
                          else "MH proposal covariance only, Laplace evidence withheld"),
    }
    return dict(
        curvature=pd.DataFrame(hess, index=labels, columns=labels),
        local_covariance=pd.DataFrame(covariance, index=labels, columns=labels),
        laplace_log_marginal_likelihood=laplace_mdd(joint, covariance) if clearance >= 3. else None,
    ), diagnostic


def _fallback_proposal_curvature(
    objective,
    point: np.ndarray,
    scales: np.ndarray,
    distance: np.ndarray,
    joint: float,
    names: list[str],
    *,
    loaded_hh: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """Build a strictly PD proposal covariance when Laplace curvature is unavailable/withheld."""
    labels = pd.Index(names, name="parameter")
    d = len(point)
    eff_scales = np.where(np.isfinite(scales) & (scales > 0.0), scales, 0.1)

    if loaded_hh is not None:
        cov = 0.5 * (loaded_hh + loaded_hh.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-8)
        cov = eigvecs @ np.diag(eigvals) @ eigvecs.T
        cov = 0.5 * (cov + cov.T)
        hess = np.linalg.inv(cov)
        hess = 0.5 * (hess + hess.T)
    else:
        delta = np.minimum(eff_scales * 1e-3, np.maximum(distance * 0.05, 1e-7))
        try:
            _, raw_h = _derivatives(objective, point, delta, -joint)
            raw_h = 0.5 * (raw_h + raw_h.T)
            eigvals, eigvecs = np.linalg.eigh(raw_h)
            floor = 1.0 / max(float(np.max(eff_scales ** 2)), 1e-8)
            eigvals_pd = np.maximum(eigvals, max(floor, 1e-6))
            hess = eigvecs @ np.diag(eigvals_pd) @ eigvecs.T
            hess = 0.5 * (hess + hess.T)
            cov = eigvecs @ np.diag(1.0 / eigvals_pd) @ eigvecs.T
            cov = 0.5 * (cov + cov.T)
        except Exception:
            cov = np.diag(eff_scales ** 2)
            hess = np.diag(1.0 / np.maximum(eff_scales ** 2, 1e-12))

    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    clearance = float(np.min(distance / sd))
    diagnostic = {
        "curvature_relative_change": None,
        "curvature_step_scale": "mode_file hh" if loaded_hh is not None else "regularized proposal scale",
        "scaled_gradient_norm": None,
        "support_distance_sd": clearance if np.isfinite(clearance) else None,
        "approximation": "Proposal covariance only, Laplace evidence withheld",
    }
    return dict(
        curvature=pd.DataFrame(hess, index=labels, columns=labels),
        local_covariance=pd.DataFrame(cov, index=labels, columns=labels),
        laplace_log_marginal_likelihood=None,
    ), diagnostic
