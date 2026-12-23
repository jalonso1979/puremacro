"""Model-agnostic prior framework for Bayesian DSGE estimation.

A `priors` dict has the shape:
    {param_name: {"dist": str, "mean": float, "std": float, "lb": float, "ub": float}}

Supported distributions: ``"beta"``, ``"gamma"``, ``"normal"``, ``"invgamma"``,
``"uniform"``, ``"weibull"``.

Optional per-family fields, added in 2.6.0 so a Dynare ``estimated_params``
block round-trips in full:

===========  ==================  ===================================================
family       extra keys          meaning
===========  ==================  ===================================================
beta         ``shift``,          generalised beta on ``[shift, shift + scale]``
             ``scale``           (``PRIOR_P3``, ``PRIOR_P4 - PRIOR_P3``)
gamma        ``shift``           lower bound (``PRIOR_P3``)
weibull      ``shape``,          the internal pair, as an alternative to mean/std;
             ``scale``,          ``shift`` is the lower bound
             ``shift``
invgamma     ``s``, ``nu``,      internal pair; ``kind`` selects Dynare's
             ``kind``,           ``inv_gamma1_pdf`` (default, a prior on a standard
             ``shift``           deviation) or ``inv_gamma2_pdf`` (on a variance);
                                 ``shift`` is the lower bound (``PRIOR_P3``), so that
                                 ``x - shift`` has the inverse-gamma density
===========  ==================  ===================================================

In every case ``mean``/``std`` remain the mean and standard deviation of the
**actual** variable, shift and scale included — this is Dynare's
``beta_specification`` / ``gamma_specification`` convention, not a reading of
the standardised variable. Reversing it silently re-specifies a whole block.

Parameterisation
----------------
Every spec is read the way Dynare's ``estimated_params`` block reads
``PRIOR_P1, PRIOR_P2``: **``"mean"`` and ``"std"`` are the mean and the
standard deviation of the prior itself**, not internal shape parameters.
That holds for ``invgamma`` too — the entry
``{"dist": "invgamma", "mean": 0.1, "std": 2.0}`` is Dynare's
``INV_GAMMA_PDF, 0.1, 2`` and denotes the type-1 inverse gamma whose mean
is 0.1 and whose standard deviation is 2.  The internal Dynare pair
``(s, nu)`` is recovered by :func:`_invgamma_s_nu` (Dynare's
``inverse_gamma_specification``); an ``invgamma`` spec may also carry an
explicit ``{"s": ..., "nu": ...}``, which then takes precedence.

The inverse-gamma *family* is Dynare's ``lpdfig1``: if ``x`` has this
prior then ``x**2 ~ InvGamma(shape=nu/2, scale=s/2)``.  It is the prior a
DSGE puts on a shock **standard deviation**.  Before 2.4.1 this module
evaluated ``scipy.stats.invgamma(a=nu/2, scale=s**2*nu/2)`` on ``x``
directly and read ``("mean", "std")`` as ``(s, nu)``; both were wrong and
both are fixed here (see CHANGELOG).

Truncation
----------
``lb``/``ub`` cut the support and leave the density as it is: inside the
bounds every family except the uniform is evaluated at its untruncated
density, so a truncated prior integrates to its mass inside the bounds, not
to one. Dynare does the same with ``LB, UB`` in ``estimated_params``. It
does not matter for a posterior distribution, where the constant cancels,
but it enters a marginal likelihood one for one: see
:func:`log_prior_mass` and the ``normalize_prior`` argument of
``DSGEPosteriorResult.log_mdd``.

This module is the engine-side complement to model-specific prior dicts
like ``puremacro.dsge.sw07_priors.PRIORS``.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import gammaln


def _beta_ab(mean: float, std: float) -> tuple[float, float]:
    """(a, b) of the Beta whose mean/std are ``mean``/``std``.

    Raises ``ValueError`` when no such Beta exists — the feasibility
    condition is ``0 < mean < 1`` and ``std**2 < mean * (1 - mean)``.
    Without this check scipy silently returns NaN for a negative shape,
    and the NaN then propagates into the log-posterior as a bogus -inf.
    """
    if not (math.isfinite(mean) and math.isfinite(std)):
        raise ValueError(
            f"beta prior: mean={mean!r} and std={std!r} must both be finite"
        )
    if not (0.0 < mean < 1.0):
        raise ValueError(
            f"beta prior: mean must lie strictly inside (0, 1), got {mean!r}"
        )
    if std <= 0.0:
        raise ValueError(f"beta prior: std must be > 0, got {std!r}")
    var_max = mean * (1.0 - mean)
    if std ** 2 >= var_max:
        raise ValueError(
            f"beta prior with mean={mean!r} admits no std >= "
            f"sqrt(mean*(1-mean)) = {math.sqrt(var_max):.6g}; got std={std!r}. "
            "No Beta distribution has that mean and standard deviation "
            "(the implied shape parameter a would be <= 0)."
        )
    a = mean * (var_max / std ** 2 - 1.0)
    b = a * (1.0 - mean) / mean
    return a, b


def _logpdf_beta(
    x: float, mean: float, std: float,
    shift: float = 0.0, scale: float = 1.0,
) -> float:
    """log-pdf of the (generalised) Beta parameterised by mean/std.

    ``shift``/``scale`` are Dynare's ``PRIOR_P3``/``PRIOR_P4 - PRIOR_P3``: the
    variable lives on ``[shift, shift + scale]`` and ``mean``/``std`` are the
    mean and standard deviation **of that variable**, not of the standardised
    one (this is Dynare's ``beta_specification``, which forms
    ``(mu - lb) / (ub - lb)`` and ``sigma / (ub - lb)`` internally).  The
    ``1 / scale`` Jacobian is applied here, so the density integrates to 1 on
    the shifted support.

    The defaults ``shift=0, scale=1`` reproduce the plain Beta exactly.
    """
    if scale <= 0.0:
        raise ValueError(f"beta prior: scale must be > 0, got {scale!r}")
    a, b = _beta_ab((mean - shift) / scale, std / scale)
    z = (x - shift) / scale
    if not (0.0 < z < 1.0):
        return -math.inf
    return float(stats.beta.logpdf(z, a, b)) - math.log(scale)


def _logpdf_gamma(
    x: float, mean: float, std: float, shift: float = 0.0,
) -> float:
    """log-pdf of Gamma(k, theta) parameterised by mean/std.

    ``shift`` is Dynare's ``PRIOR_P3`` (the lower bound).  Following Dynare's
    ``gamma_specification``, ``mean`` is the mean of ``x`` itself, so the
    shifted variable ``x - shift`` has mean ``mean - shift`` and standard
    deviation ``std``.  ``shift=0`` reproduces the plain Gamma exactly.
    """
    if not (math.isfinite(mean) and math.isfinite(std)):
        raise ValueError(
            f"gamma prior: mean={mean!r} and std={std!r} must both be finite"
        )
    if mean <= 0.0 or std <= 0.0:
        raise ValueError(
            f"gamma prior requires mean > 0 and std > 0, got "
            f"mean={mean!r}, std={std!r}"
        )
    if mean - shift <= 0.0:
        raise ValueError(
            f"gamma prior: shift={shift!r} must be strictly below the prior "
            f"mean {mean!r}; the shifted variable x - shift would otherwise "
            "have a non-positive mean and no Gamma has that."
        )
    if x <= shift:
        return -math.inf
    k = ((mean - shift) / std) ** 2
    theta = std ** 2 / (mean - shift)
    return float(stats.gamma.logpdf(x - shift, a=k, scale=theta))


def _logpdf_normal(x: float, mean: float, std: float) -> float:
    """log-pdf of Normal(mean, std)."""
    if not (math.isfinite(mean) and math.isfinite(std)) or std <= 0.0:
        raise ValueError(
            f"normal prior requires a finite mean and a finite std > 0, got "
            f"mean={mean!r}, std={std!r}"
        )
    return float(stats.norm.logpdf(x, loc=mean, scale=std))


@lru_cache(maxsize=512)
def _invgamma_s_nu(mean: float, std: float) -> tuple[float, float]:
    """Dynare's ``inverse_gamma_specification`` for the type-1 inverse gamma.

    Returns the ``(s, nu)`` for which ``x**2 ~ InvGamma(nu/2, s/2)`` has
    ``E[x] = mean`` and ``sd(x) = std``.  The two moment conditions are

        E[x]   = sqrt(s/2) * Gamma((nu-1)/2) / Gamma(nu/2) = mean
        E[x^2] = s / (nu - 2)                              = mean^2 + std^2

    so ``s = (nu - 2) * (mean^2 + std^2)`` and ``nu`` solves a single
    monotone scalar equation on ``(2, inf)``, done here with ``brentq``.
    """
    if not (math.isfinite(mean) and math.isfinite(std)):
        raise ValueError(
            f"invgamma prior: mean={mean!r} and std={std!r} must both be finite"
        )
    if mean <= 0.0 or std <= 0.0:
        raise ValueError(
            f"invgamma prior requires mean > 0 and std > 0, got "
            f"mean={mean!r}, std={std!r}"
        )
    second_moment = mean * mean + std * std

    def _gap(nu: float) -> float:
        s = (nu - 2.0) * second_moment
        return (
            math.sqrt(s / 2.0)
            * math.exp(gammaln((nu - 1.0) / 2.0) - gammaln(nu / 2.0))
            - mean
        )

    lo, hi = 2.0 + 1e-12, 4.0
    for _ in range(200):
        if _gap(hi) > 0.0:
            break
        hi *= 2.0
    else:  # pragma: no cover - unreachable for finite mean/std
        raise ValueError(
            f"invgamma prior: could not bracket nu for mean={mean!r}, std={std!r}"
        )
    nu = brentq(_gap, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=200)
    return (nu - 2.0) * second_moment, nu


def _logpdf_invgamma_s_nu(x: float, s: float, nu: float) -> float:
    """Dynare ``lpdfig1(x, s, nu)`` — the type-1 inverse gamma log-density.

    ``x`` has this density iff ``x**2 ~ InvGamma(shape=nu/2, scale=s/2)``.
    """
    if not (s > 0.0 and nu > 0.0):
        raise ValueError(
            f"invgamma prior requires s > 0 and nu > 0, got s={s!r}, nu={nu!r}"
        )
    if x <= 0.0:
        return -math.inf
    return float(
        math.log(2.0)
        - gammaln(nu / 2.0)
        + (nu / 2.0) * math.log(s / 2.0)
        - (nu + 1.0) * math.log(x)
        - s / (2.0 * x * x)
    )


def _logpdf_invgamma(x: float, mean: float, std: float) -> float:
    """log-pdf of the type-1 inverse gamma with mean ``mean`` and std ``std``.

    This is Dynare's ``INV_GAMMA_PDF`` in full: ``(mean, std)`` are the
    ``PRIOR_P1, PRIOR_P2`` an ``estimated_params`` line carries, they are
    mapped to Dynare's internal ``(s, nu)`` by :func:`_invgamma_s_nu`, and
    the density evaluated is Dynare's ``lpdfig1`` — i.e. ``x**2`` is
    inverse-gamma, so ``x`` is a standard deviation, not a variance.
    """
    s, nu = _invgamma_s_nu(float(mean), float(std))
    return _logpdf_invgamma_s_nu(x, s, nu)


def _invgamma_mean_std(s: float, nu: float) -> tuple[float, float]:
    """Inverse of :func:`_invgamma_s_nu`: mean and std implied by ``(s, nu)``."""
    if not (s > 0.0 and nu > 2.0):
        raise ValueError(
            "invgamma prior given as (s, nu) needs s > 0 and nu > 2 for the "
            f"standard deviation to exist; got s={s!r}, nu={nu!r}"
        )
    mean = math.sqrt(s / 2.0) * math.exp(
        gammaln((nu - 1.0) / 2.0) - gammaln(nu / 2.0)
    )
    var = s / (nu - 2.0) - mean * mean
    return mean, math.sqrt(max(var, 0.0))


def _logpdf_invgamma2_s_nu(x: float, s: float, nu: float) -> float:
    """Dynare ``lpdfig2(x, s, nu)`` — the type-2 inverse gamma log-density.

    Type 2 puts the inverse gamma on ``x`` itself: ``x ~ InvGamma(nu/2, s/2)``.
    It is the prior a DSGE puts on a **variance**, where type 1 (``lpdfig1``,
    :func:`_logpdf_invgamma_s_nu`) is the prior on a standard deviation.  The
    two are different densities and the ``estimated_params`` shapes
    ``inv_gamma1_pdf`` / ``inv_gamma2_pdf`` name them apart.
    """
    if not (s > 0.0 and nu > 0.0):
        raise ValueError(
            f"invgamma prior requires s > 0 and nu > 0, got s={s!r}, nu={nu!r}"
        )
    if x <= 0.0:
        return -math.inf
    return float(
        -gammaln(nu / 2.0)
        + (nu / 2.0) * math.log(s / 2.0)
        - 0.5 * (nu + 2.0) * math.log(x)
        - s / (2.0 * x)
    )


def _invgamma2_s_nu(mean: float, std: float) -> tuple[float, float]:
    """``(s, nu)`` of the type-2 inverse gamma with this mean and std.

    Closed form, unlike type 1: for ``x ~ InvGamma(nu/2, s/2)``,
    ``E[x] = s / (nu - 2)`` and ``Var[x] = 2 s^2 / ((nu - 2)^2 (nu - 4))``, so
    ``mean^2 / var = (nu - 4) / 2``.
    """
    if not (math.isfinite(mean) and math.isfinite(std)):
        raise ValueError(
            f"invgamma prior: mean={mean!r} and std={std!r} must both be finite"
        )
    if mean <= 0.0 or std <= 0.0:
        raise ValueError(
            f"invgamma prior requires mean > 0 and std > 0, got "
            f"mean={mean!r}, std={std!r}"
        )
    nu = 2.0 * (mean / std) ** 2 + 4.0
    return mean * (nu - 2.0), nu


def _invgamma2_mean_std(s: float, nu: float) -> tuple[float, float]:
    """Inverse of :func:`_invgamma2_s_nu`."""
    if not (s > 0.0 and nu > 0.0):
        raise ValueError(
            f"type-2 invgamma requires s > 0 and nu > 0, got s={s!r}, nu={nu!r}"
        )
    # The density exists for every (s, nu) > 0; its moments do not. Refusing to
    # build a perfectly good prior because its variance is infinite would be
    # wrong, so the missing moments are reported as inf and _validate_priors
    # warns about the consequence (a non-finite MH proposal scale).
    if nu <= 2.0:
        return math.inf, math.inf
    mean = s / (nu - 2.0)
    if nu <= 4.0:
        return mean, math.inf
    var = 2.0 * s * s / ((nu - 2.0) ** 2 * (nu - 4.0))
    return mean, math.sqrt(var)


@lru_cache(maxsize=512)
def _weibull_shape_scale(mean: float, std: float) -> tuple[float, float]:
    """``(shape k, scale lambda)`` of the Weibull with this mean and std.

    ``E[x] = lambda * Gamma(1 + 1/k)`` and
    ``Var[x] = lambda^2 (Gamma(1 + 2/k) - Gamma(1 + 1/k)^2)``, so the squared
    coefficient of variation ``(std/mean)^2`` pins ``k`` alone through a
    strictly decreasing function of ``k``; ``lambda`` then follows from the
    mean.  Same shape of solve as :func:`_invgamma_s_nu`.
    """
    if not (math.isfinite(mean) and math.isfinite(std)):
        raise ValueError(
            f"weibull prior: mean={mean!r} and std={std!r} must both be finite"
        )
    if mean <= 0.0 or std <= 0.0:
        raise ValueError(
            f"weibull prior requires mean > 0 and std > 0, got "
            f"mean={mean!r}, std={std!r}"
        )
    cv2 = (std / mean) ** 2

    def _gap(k: float) -> float:
        return math.exp(gammaln(1.0 + 2.0 / k) - 2.0 * gammaln(1.0 + 1.0 / k)) - 1.0 - cv2

    lo, hi = 0.05, 1.0
    for _ in range(200):
        if _gap(hi) < 0.0:
            break
        hi *= 2.0
    else:  # pragma: no cover - unreachable for finite mean/std
        raise ValueError(
            f"weibull prior: could not bracket the shape for mean={mean!r}, std={std!r}"
        )
    while _gap(lo) < 0.0 and lo > 1e-8:  # pragma: no cover - extreme cv only
        lo /= 2.0
    k = brentq(_gap, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=200)
    return k, mean / math.exp(gammaln(1.0 + 1.0 / k))


def _weibull_mean_std(shape: float, scale: float) -> tuple[float, float]:
    """Inverse of :func:`_weibull_shape_scale`."""
    if not (shape > 0.0 and scale > 0.0):
        raise ValueError(
            f"weibull prior requires shape > 0 and scale > 0, got "
            f"shape={shape!r}, scale={scale!r}"
        )
    g1 = math.exp(gammaln(1.0 + 1.0 / shape))
    g2 = math.exp(gammaln(1.0 + 2.0 / shape))
    mean = scale * g1
    var = scale * scale * (g2 - g1 * g1)
    return mean, math.sqrt(max(var, 0.0))


def _logpdf_weibull(
    x: float, shape: float, scale: float, shift: float = 0.0,
) -> float:
    """log-pdf of the Weibull, Dynare's ``WEIBULL_PDF``."""
    if not (shape > 0.0 and scale > 0.0):
        raise ValueError(
            f"weibull prior requires shape > 0 and scale > 0, got "
            f"shape={shape!r}, scale={scale!r}"
        )
    if x <= shift:
        return -math.inf
    return float(stats.weibull_min.logpdf(x - shift, c=shape, scale=scale))


def _logpdf_weibull_mean_std(
    x: float, mean: float, std: float, shift: float = 0.0,
) -> float:
    """``_logpdf_weibull`` reached through the (mean, std) parameterisation."""
    shape, scale = _weibull_shape_scale(float(mean - shift), float(std))
    return _logpdf_weibull(x, shape, scale, shift)


def _logpdf_uniform(x: float, mean: float, std: float) -> float:
    """log-pdf of Uniform distribution parameterized by mean and std."""
    width = math.sqrt(12.0) * std
    return -math.log(max(width, 1e-12))


_DIST_LOGPDF = {
    "beta":     _logpdf_beta,
    "gamma":    _logpdf_gamma,
    "normal":   _logpdf_normal,
    "invgamma": _logpdf_invgamma,
    "uniform":  _logpdf_uniform,
    "weibull":  _logpdf_weibull_mean_std,
}

# Dynare's inverse-gamma variants. "type1" is lpdfig1 (a prior on a standard
# deviation, x**2 inverse gamma); "type2" is lpdfig2 (a prior on a variance).
_INVGAMMA_KINDS = ("type1", "type2")


def _logpdf_for_spec(spec: dict | Prior, x: float) -> float:
    """Dispatch to the correct log-pdf given a single param spec and a value."""
    lb = spec["lb"]
    ub = spec["ub"]
    if not (lb <= x <= ub):
        return -math.inf
    dist = spec["dist"]
    if dist == "uniform":
        return -math.log(max(ub - lb, 1e-12))

    shift = float(spec.get("shift") or 0.0)

    if dist == "invgamma":
        kind = spec.get("kind") or "type1"
        if kind not in _INVGAMMA_KINDS:
            raise ValueError(
                f"unknown inverse-gamma kind {kind!r}; expected one of "
                f"{list(_INVGAMMA_KINDS)}"
            )
        s_val, nu_val = spec.get("s"), spec.get("nu")
        if s_val is None or nu_val is None:
            solve = _invgamma2_s_nu if kind == "type2" else _invgamma_s_nu
            s_val, nu_val = solve(float(spec["mean"]) - shift, float(spec["std"]))
        density = (
            _logpdf_invgamma2_s_nu if kind == "type2" else _logpdf_invgamma_s_nu
        )
        return density(x - shift, float(s_val), float(nu_val))

    if dist == "beta":
        scale_val = spec.get("scale")
        scale = float(scale_val) if scale_val is not None else 1.0
        return _logpdf_beta(
            x, float(spec["mean"]), float(spec["std"]),
            shift, scale,
        )

    if dist == "gamma":
        return _logpdf_gamma(x, float(spec["mean"]), float(spec["std"]), shift)

    if dist == "weibull":
        w_shape, w_scale = spec.get("shape"), spec.get("scale")
        if w_shape is None or w_scale is None:
            w_shape, w_scale = _weibull_shape_scale(
                float(spec["mean"]) - shift, float(spec["std"])
            )
        return _logpdf_weibull(x, float(w_shape), float(w_scale), shift)

    try:
        fn = _DIST_LOGPDF[dist]
    except KeyError as exc:
        raise ValueError(f"unknown distribution {dist!r} for prior spec") from exc
    return fn(x, spec["mean"], spec["std"])


class Prior:
    """Base class for Bayesian prior distributions in DSGE models."""

    #: Optional per-family fields a subclass may carry alongside the five
    #: canonical ones (``shift``/``scale`` for a generalised beta or gamma,
    #: ``s``/``nu``/``kind`` for an inverse gamma, ``shape``/``scale`` for a
    #: Weibull).  They reach :func:`_logpdf_for_spec` through ``__getitem__``
    #: and ``to_dict`` exactly as a plain dict spec's keys would.
    _EXTRA_DEFAULTS: dict = {}

    def __init__(
        self,
        dist: str,
        mean: float,
        std: float,
        lb: float = -math.inf,
        ub: float = math.inf,
        **extra,
    ) -> None:
        self.dist = dist
        self.mean = float(mean)
        self.std = float(std)
        self.lb = float(lb)
        self.ub = float(ub)
        self._extra = {**self._EXTRA_DEFAULTS, **extra}

    def logpdf(self, x: float | np.ndarray) -> float | np.ndarray:
        if isinstance(x, (int, float, np.floating)):
            return _logpdf_for_spec(self, float(x))
        arr = np.asarray(x, dtype=float)
        out = np.empty_like(arr)
        for idx, val in np.ndenumerate(arr):
            out[idx] = _logpdf_for_spec(self, float(val))
        return out

    def pdf(self, x: float | np.ndarray) -> float | np.ndarray:
        return np.exp(self.logpdf(x))

    def __getitem__(self, key: str):
        if key == "dist":
            return self.dist
        if key == "mean":
            return self.mean
        if key == "std":
            return self.std
        if key == "lb":
            return self.lb
        if key == "ub":
            return self.ub
        if key in self._extra:
            return self._extra[key]
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return key in ("dist", "mean", "std", "lb", "ub") or key in self._extra

    def __getattr__(self, name: str):
        # Per-family fields (`shift`, `scale`, `shape`, `s`, `nu`, `kind`) read
        # as attributes too. Only reached when normal lookup fails, so it never
        # shadows a real attribute.
        try:
            return self.__dict__["_extra"][name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            ) from None

    def get(self, key: str, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def to_dict(self) -> dict:
        return {
            "dist": self.dist,
            "mean": self.mean,
            "std": self.std,
            "lb": self.lb,
            "ub": self.ub,
            **self._extra,
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(mean={self.mean}, std={self.std}, "
            f"lb={self.lb}, ub={self.ub})"
        )


class BetaPrior(Prior):
    """Beta prior parameterized by mean and std (Dynare/Pfeifer convention).

    ``shift`` and ``scale`` give Dynare's *generalised* beta: the variable
    lives on ``[shift, shift + scale]`` (``PRIOR_P3`` and ``PRIOR_P4 -
    PRIOR_P3``) and ``mean``/``std`` describe **that** variable.  With the
    defaults ``shift=0, scale=1`` this is the plain Beta, bit-for-bit.

    ``lb``/``ub`` default to the support: ``(1e-4, 0.9999)`` for the plain
    Beta, ``(shift, shift + scale)`` for a generalised one.
    """

    _EXTRA_DEFAULTS = {"shift": 0.0, "scale": 1.0}

    def __init__(
        self,
        mean: float = 0.5,
        std: float = 0.1,
        lb: float | None = None,
        ub: float | None = None,
        *,
        shift: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        shift = float(shift)
        scale = float(scale)
        if scale <= 0.0:
            raise ValueError(f"beta prior: scale must be > 0, got {scale!r}")
        generalised = shift != 0.0 or scale != 1.0
        if lb is None:
            lb = shift if generalised else 1e-4
        if ub is None:
            ub = shift + scale if generalised else 0.9999
        super().__init__("beta", mean, std, lb, ub, shift=shift, scale=scale)


class InvGammaPrior(Prior):
    """Type-1 inverse-gamma prior, Dynare's ``INV_GAMMA_PDF``.

    ``mean`` and ``std`` are the **mean and standard deviation of the prior
    itself** (Dynare's ``PRIOR_P1, PRIOR_P2``), matching every other prior
    class here.  The distribution is the one a DSGE puts on a shock
    standard deviation: if ``x`` has this prior then
    ``x**2 ~ InvGamma(shape=nu/2, scale=s/2)``, and the internal Dynare
    pair ``(s, nu)`` is exposed on the ``.s`` / ``.nu`` attributes.

    Passing ``s=`` and ``nu=`` instead gives that internal pair directly;
    ``nu > 2`` is then required for the standard deviation to exist.

    ``shift`` is Dynare's ``PRIOR_P3``, the lower bound of the support: ``x - shift``
    has the inverse-gamma density, and ``mean`` stays the mean of ``x`` itself.  It
    moves the density, unlike ``lb``, which cuts it.  ``lb`` defaults to ``1e-4``,
    or to ``shift`` when there is one.

    .. versionchanged:: 2.4.1
       ``mean``/``std`` used to be stored verbatim as ``(s, nu)`` and the
       density evaluated was ``invgamma(a=nu/2, scale=s**2*nu/2)`` applied
       to ``x`` rather than ``x**2``.  Neither matched Dynare; both are
       fixed, so log-densities from this class have changed.
    """

    _EXTRA_DEFAULTS = {"kind": "type1", "shift": 0.0}

    def __init__(
        self,
        mean: float | None = None,
        std: float | None = None,
        lb: float | None = None,
        ub: float = math.inf,
        *,
        s: float | None = None,
        nu: float | None = None,
        kind: str = "type1",
        shift: float = 0.0,
    ) -> None:
        shift = float(shift)
        if lb is None:
            lb = shift if shift != 0.0 else 1e-4
        if kind not in _INVGAMMA_KINDS:
            raise ValueError(
                f"InvGammaPrior: unknown kind {kind!r}; expected one of "
                f"{list(_INVGAMMA_KINDS)} (Dynare's inv_gamma1_pdf / "
                "inv_gamma2_pdf)."
            )
        if s is not None or nu is not None:
            if s is None or nu is None:
                raise ValueError(
                    "InvGammaPrior: pass s and nu together, or neither "
                    "(use mean= and std= for Dynare's PRIOR_P1/PRIOR_P2)."
                )
            if mean is not None or std is not None:
                raise ValueError(
                    "InvGammaPrior: give either (mean, std) or (s, nu), "
                    "not both."
                )
            moments = _invgamma2_mean_std if kind == "type2" else _invgamma_mean_std
            base_mean, val_std = moments(float(s), float(nu))
            val_mean = base_mean + shift
            val_s, val_nu = float(s), float(nu)
        else:
            val_mean = 0.1 if mean is None else float(mean)
            val_std = 2.0 if std is None else float(std)
            solve = _invgamma2_s_nu if kind == "type2" else _invgamma_s_nu
            val_s, val_nu = solve(val_mean - shift, val_std)
        super().__init__(
            "invgamma", val_mean, val_std, lb, ub,
            s=float(val_s), nu=float(val_nu), kind=kind, shift=shift,
        )

    @property
    def s(self) -> float:
        """Dynare's internal scale parameter ``s``."""
        return self._extra["s"]

    @property
    def nu(self) -> float:
        """Dynare's internal degrees-of-freedom parameter ``nu``."""
        return self._extra["nu"]


class NormalPrior(Prior):
    """Normal prior parameterized by mean and std."""

    def __init__(
        self,
        mean: float = 0.0,
        std: float = 1.0,
        lb: float = -math.inf,
        ub: float = math.inf,
    ) -> None:
        super().__init__("normal", mean, std, lb, ub)


class GammaPrior(Prior):
    """Gamma prior parameterized by mean and std.

    ``shift`` is Dynare's ``PRIOR_P3`` (the lower bound).  ``mean`` is the
    mean of the variable itself, so ``x - shift`` has mean ``mean - shift``
    and standard deviation ``std``.  ``shift=0`` is the plain Gamma.
    """

    _EXTRA_DEFAULTS = {"shift": 0.0}

    def __init__(
        self,
        mean: float = 1.0,
        std: float = 0.5,
        lb: float | None = None,
        ub: float = math.inf,
        *,
        shift: float = 0.0,
    ) -> None:
        shift = float(shift)
        if lb is None:
            lb = shift if shift != 0.0 else 1e-4
        super().__init__("gamma", mean, std, lb, ub, shift=shift)


class WeibullPrior(Prior):
    """Weibull prior, Dynare's ``WEIBULL_PDF``.

    ``mean``/``std`` are Dynare's ``PRIOR_P1, PRIOR_P2`` as in every other
    family here, with ``shift`` the optional lower bound ``PRIOR_P3``; the
    internal ``(shape, scale)`` pair is solved for by
    :func:`_weibull_shape_scale` and exposed on ``.shape`` / ``.scale``.
    Passing ``shape=`` and ``scale=`` instead gives that pair directly.
    """

    _EXTRA_DEFAULTS = {"shift": 0.0}

    def __init__(
        self,
        mean: float | None = None,
        std: float | None = None,
        lb: float | None = None,
        ub: float = math.inf,
        *,
        shape: float | None = None,
        scale: float | None = None,
        shift: float = 0.0,
    ) -> None:
        shift = float(shift)
        if shape is not None or scale is not None:
            if shape is None or scale is None:
                raise ValueError(
                    "WeibullPrior: pass shape and scale together, or neither "
                    "(use mean= and std= for Dynare's PRIOR_P1/PRIOR_P2)."
                )
            if mean is not None or std is not None:
                raise ValueError(
                    "WeibullPrior: give either (mean, std) or (shape, scale), "
                    "not both."
                )
            val_shape, val_scale = float(shape), float(scale)
            base_mean, val_std = _weibull_mean_std(val_shape, val_scale)
            val_mean = base_mean + shift
        else:
            val_mean = 1.0 if mean is None else float(mean)
            val_std = 0.5 if std is None else float(std)
            val_shape, val_scale = _weibull_shape_scale(val_mean - shift, val_std)
        if lb is None:
            lb = shift
        super().__init__(
            "weibull", val_mean, val_std, lb, ub,
            shape=val_shape, scale=val_scale, shift=shift,
        )


class UniformPrior(Prior):
    """Uniform prior on [lb, ub]."""

    def __init__(self, lb: float = 0.0, ub: float = 1.0) -> None:
        mean = (lb + ub) / 2.0
        std = (ub - lb) / math.sqrt(12.0)
        super().__init__("uniform", mean, std, lb, ub)


def ensure_prior(spec: dict | Prior) -> Prior:
    """Convert dict prior spec or return Prior instance."""
    if isinstance(spec, Prior):
        return spec
    dist = spec["dist"].lower()
    mean = spec.get("mean", 0.0)
    std = spec.get("std", 1.0)
    lb = spec.get("lb", -math.inf)
    ub = spec.get("ub", math.inf)
    shift = spec.get("shift")
    if dist == "beta":
        scale = spec.get("scale")
        # A generalised beta with no declared truncation takes its support as
        # the bounds; a plain one keeps the +/-inf a bare dict spec implies,
        # so param_bounds() is unchanged for every pre-2.6.0 spec.
        if (shift or scale) and "lb" not in spec and "ub" not in spec:
            lb = ub = None
        return BetaPrior(
            mean=mean, std=std, lb=lb, ub=ub,
            shift=0.0 if shift is None else shift,
            scale=1.0 if scale is None else scale,
        )
    elif dist in ("invgamma", "inv_gamma"):
        s_val = spec.get("s")
        nu_val = spec.get("nu")
        kind = spec.get("kind") or "type1"
        if shift and "lb" not in spec:
            lb = None
        shift = 0.0 if shift is None else shift
        if s_val is not None and nu_val is not None:
            return InvGammaPrior(lb=lb, ub=ub, s=s_val, nu=nu_val, kind=kind, shift=shift)
        return InvGammaPrior(mean=mean, std=std, lb=lb, ub=ub, kind=kind, shift=shift)
    elif dist == "normal":
        return NormalPrior(mean=mean, std=std, lb=lb, ub=ub)
    elif dist == "gamma":
        if shift and "lb" not in spec:
            lb = None
        return GammaPrior(
            mean=mean, std=std, lb=lb, ub=ub,
            shift=0.0 if shift is None else shift,
        )
    elif dist == "weibull":
        shape_val = spec.get("shape")
        scale_val = spec.get("scale")
        kw = dict(ub=ub, shift=0.0 if shift is None else shift)
        if "lb" in spec:
            kw["lb"] = lb
        if shape_val is not None and scale_val is not None:
            return WeibullPrior(shape=shape_val, scale=scale_val, **kw)
        return WeibullPrior(mean=spec["mean"], std=spec["std"], **kw)
    elif dist == "uniform":
        return UniformPrior(lb=lb, ub=ub)
    return Prior(dist, mean, std, lb, ub)


def _validate_priors(priors: dict, *, caller: str = "estimate_dsge") -> None:
    """Fail fast on a prior spec that no distribution can satisfy.

    Catches, per parameter: an unknown ``dist``; ``lb >= ub``; a
    ``mean``/``std`` pair outside the family's feasible set (a Beta with
    ``std**2 >= mean*(1-mean)``, a Gamma/InvGamma with a non-positive mean
    or std, a Normal with a non-positive std).  Without it these surface
    as a NaN log-prior that the driver turns into ``-inf``, and the user
    is told to "pick a better starting point" for a prior that is simply
    impossible.

    Raises ``ValueError`` naming ``caller`` and the offending parameter.
    Emits a ``UserWarning`` (not an error) when the prior mean falls
    outside the declared ``[lb, ub]`` truncation, which is legal but is
    almost always a transcription slip.
    """
    if not priors:
        raise ValueError(f"{caller}: priors is empty; nothing to estimate")
    for name, spec in priors.items():
        try:
            dist = spec["dist"]
            lb = float(spec["lb"])
            ub = float(spec["ub"])
            mean = float(spec["mean"])
            std = float(spec["std"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{caller}: prior spec for {name!r} is malformed "
                f"({type(exc).__name__}: {exc}); it needs "
                "'dist', 'mean', 'std', 'lb' and 'ub'."
            ) from exc
        if dist not in _DIST_LOGPDF:
            raise ValueError(
                f"{caller}: unknown distribution {dist!r} for prior "
                f"{name!r}; supported: {sorted(_DIST_LOGPDF)}"
            )
        if not (lb < ub):
            raise ValueError(
                f"{caller}: prior {name!r} has lb={lb!r} >= ub={ub!r}; "
                "the support is empty."
            )
        shift = float(spec.get("shift") or 0.0)
        try:
            if dist == "beta":
                scale = spec.get("scale")
                scale = 1.0 if scale is None else float(scale)
                if scale <= 0.0:
                    raise ValueError(f"beta prior: scale must be > 0, got {scale!r}")
                _beta_ab((mean - shift) / scale, std / scale)
            elif dist == "gamma":
                _logpdf_gamma(max(mean, 1e-12), mean, std, shift)
            elif dist == "weibull":
                _weibull_shape_scale(mean - shift, std)
            elif dist == "invgamma":
                kind = spec.get("kind") or "type1"
                if kind not in _INVGAMMA_KINDS:
                    raise ValueError(
                        f"unknown inverse-gamma kind {kind!r}; expected one of "
                        f"{list(_INVGAMMA_KINDS)}"
                    )
                if spec.get("s") is not None and spec.get("nu") is not None:
                    density = (
                        _logpdf_invgamma2_s_nu if kind == "type2"
                        else _logpdf_invgamma_s_nu
                    )
                    density(max(mean - shift, 1e-12), float(spec["s"]), float(spec["nu"]))
                else:
                    solve = _invgamma2_s_nu if kind == "type2" else _invgamma_s_nu
                    solve(mean - shift, std)
            elif dist == "normal":
                _logpdf_normal(mean, mean, std)
        except ValueError as exc:
            raise ValueError(f"{caller}: prior {name!r}: {exc}") from exc
        if not math.isfinite(std):
            warnings.warn(
                f"{caller}: prior {name!r} has a non-finite standard deviation "
                f"({std!r}). The density is well defined, but the Metropolis "
                "proposal falls back to diag(prior_stds**2) when the Hessian "
                "is not usable, and that fallback would be infinite. Give the "
                "prior a finite std, or supply a proposal covariance.",
                UserWarning,
                stacklevel=2,
            )
        if dist != "uniform" and not (lb <= mean <= ub):
            warnings.warn(
                f"{caller}: prior {name!r} has mean={mean!r} outside its "
                f"declared support [{lb!r}, {ub!r}]; the truncated prior "
                "will have a very different mean from the one you wrote.",
                UserWarning,
                stacklevel=2,
            )


def log_prior(params: dict, priors: dict) -> float:
    """Sum of log-prior densities across all parameters in ``priors``.

    Returns -inf if any parameter value is missing, non-finite, or outside
    its declared ``[lb, ub]`` support. Raises ``ValueError`` if any spec
    declares an unsupported ``dist``.
    """
    total = 0.0
    for name, spec in priors.items():
        if name not in params:
            return -math.inf
        x = params[name]
        if not math.isfinite(x):
            return -math.inf
        contrib = _logpdf_for_spec(spec, x)
        if contrib == -math.inf:
            return -math.inf
        total += contrib
    return total


def _log_prior_mass_for_spec(spec: dict | Prior) -> float:
    """Log of the probability the untruncated prior puts on ``[lb, ub]``."""
    prior = ensure_prior(spec)
    dist, lb, ub = prior.dist, prior.lb, prior.ub
    if dist == "uniform":
        return 0.0                       # evaluated as 1 / (ub - lb)
    shift = float(prior.get("shift") or 0.0)
    law = None
    if dist == "normal":
        law = stats.norm(prior.mean, prior.std)
    elif dist == "beta":
        scale = float(prior.get("scale") or 1.0)
        a, b = _beta_ab((prior.mean - shift) / scale, prior.std / scale)
        law = stats.beta(a, b, loc=shift, scale=scale)
    elif dist == "gamma":
        excess = prior.mean - shift
        law = stats.gamma((excess / prior.std) ** 2, loc=shift, scale=prior.std ** 2 / excess)
    elif dist == "weibull":
        law = stats.weibull_min(prior.shape, loc=shift, scale=prior.scale)
    elif dist == "invgamma":
        # x**power ~ InvGamma(nu/2, s/2), power 2 for type 1 and 1 for type 2.
        power = 1.0 if prior.get("kind") == "type2" else 2.0
        law = stats.invgamma(prior.nu / 2.0, scale=prior.s / 2.0)
        lb = max(lb - shift, 0.0) ** power
        ub = math.inf if math.isinf(ub) else max(ub - shift, 0.0) ** power
    if law is None:
        raise ValueError(f"unknown distribution {dist!r} for prior spec")
    below, above = float(law.cdf(lb)), float(law.sf(ub))
    if below + above < 0.5:
        return math.log1p(-(below + above))
    # Difference on the side of the smaller tail, which keeps its relative accuracy.
    inside = float(law.cdf(ub)) - below if below < above else float(law.sf(lb)) - above
    return math.log(inside) if inside > 0.0 else -math.inf


def log_prior_mass(priors: Mapping) -> dict[str, float]:
    """Log of the prior mass inside ``[lb, ub]``, for every parameter in ``priors``.

    Zero for a prior whose bounds cut nothing off. The sum over parameters is the
    amount by which a marginal likelihood computed with the untruncated densities
    (Dynare's convention, and the default of ``DSGEPosteriorResult.log_mdd``) falls
    short of the one under the truncated and renormalised prior.
    """
    return {str(name): _log_prior_mass_for_spec(spec) for name, spec in priors.items()}


def _grad_logpdf_for_spec(spec: dict | Prior, x: float) -> float:
    """Analytical derivative d ln p(x) / dx for a single prior specification."""
    lb = spec["lb"]
    ub = spec["ub"]
    if not (lb <= x <= ub):
        return -math.inf
    dist = spec["dist"]
    if dist == "uniform":
        return 0.0

    shift = float(spec.get("shift") or 0.0)

    if dist == "normal":
        mean = float(spec["mean"])
        std = float(spec["std"])
        return -(x - mean) / (std ** 2)

    if dist == "beta":
        scale = spec.get("scale")
        scale = 1.0 if scale is None else float(scale)
        z = (x - shift) / scale
        if not (0.0 < z < 1.0):
            return -math.inf
        mean_std_a, mean_std_b = _beta_ab(
            (float(spec["mean"]) - shift) / scale, float(spec["std"]) / scale
        )
        return (1.0 / scale) * (
            (mean_std_a - 1.0) / z - (mean_std_b - 1.0) / (1.0 - z)
        )

    if dist == "gamma":
        z = x - shift
        if z <= 0.0:
            return -math.inf
        mean = float(spec["mean"]) - shift
        std = float(spec["std"])
        k = (mean / std) ** 2
        theta = (std ** 2) / mean
        return (k - 1.0) / z - 1.0 / theta

    if dist == "invgamma":
        kind = spec.get("kind") or "type1"
        s_val, nu_val = spec.get("s"), spec.get("nu")
        if s_val is None or nu_val is None:
            solve = _invgamma2_s_nu if kind == "type2" else _invgamma_s_nu
            s_val, nu_val = solve(float(spec["mean"]) - shift, float(spec["std"]))
        s, nu = float(s_val), float(nu_val)
        x = x - shift
        if x <= 0.0:
            return -math.inf
        if kind == "type2":
            return -(nu / 2.0 + 1.0) / x + s / (2.0 * x * x)
        else:
            return -(nu + 1.0) / x + s / (x ** 3)

    if dist == "weibull":
        z = x - shift
        if z <= 0.0:
            return -math.inf
        shape, scale = _weibull_shape_scale(
            float(spec["mean"]) - shift, float(spec["std"])
        )
        return (shape - 1.0) / z - (shape / scale) * ((z / scale) ** (shape - 1.0))

    raise ValueError(f"grad_log_prior: unsupported prior distribution {dist!r}")


def grad_log_prior(
    params: dict | Sequence[float] | np.ndarray,
    priors: dict,
    names: Sequence[str] | None = None,
) -> np.ndarray:
    """Exact analytical gradient vector of log-prior density with respect to parameters.

    Parameters
    ----------
    params : dict or array-like
        Parameter values (either a mapping {name: val} or vector aligned with names/priors).
    priors : dict
        Prior specifications dict {name: spec}.
    names : Sequence[str], optional
        Parameter ordering if params is an array or to select subset. Defaults to priors.keys().

    Returns
    -------
    grad : np.ndarray of shape (len(names),)
        Analytical gradient vector d ln p(theta) / d theta.
    """
    if names is None:
        names = tuple(priors.keys())
    if isinstance(params, (Sequence, np.ndarray)):
        p_dict = {nm: float(val) for nm, val in zip(names, params)}
    else:
        p_dict = dict(params)

    grad = np.zeros(len(names), dtype=float)
    for i, nm in enumerate(names):
        if nm not in priors or nm not in p_dict:
            grad[i] = 0.0
            continue
        val = p_dict[nm]
        if not math.isfinite(val):
            grad[i] = 0.0
            continue
        g = _grad_logpdf_for_spec(priors[nm], val)
        grad[i] = g if math.isfinite(g) else 0.0
    return grad


def prior_means(priors: dict) -> dict[str, float]:
    """Return ``{name: mean}`` in priors-dict insertion order."""
    return {name: spec["mean"] for name, spec in priors.items()}


def prior_stds(priors: dict) -> dict[str, float]:
    """Return ``{name: std}`` in priors-dict insertion order."""
    return {name: spec["std"] for name, spec in priors.items()}


def param_bounds(priors: dict) -> list[tuple[float, float]]:
    """Return ``[(lb, ub), ...]`` in priors-dict insertion order.

    Matches the shape scipy.optimize.minimize expects for ``bounds``.
    """
    return [(spec["lb"], spec["ub"]) for spec in priors.values()]


def param_names(priors: dict) -> tuple[str, ...]:
    """Return parameter names in priors-dict insertion order."""
    return tuple(priors.keys())


def _nudge_open_interval(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Ensure floating-point inversion never lands outside or on boundary atoms of (lo, hi)."""
    out = np.asarray(x, dtype=float)
    if math.isfinite(lo):
        out = np.maximum(out, np.nextafter(lo, math.inf))
    if math.isfinite(hi):
        out = np.minimum(out, np.nextafter(hi, -math.inf))
    return out


def _sample_truncated_gamma(
    a_shape: float,
    theta_scale: float,
    z_lo: float,
    z_hi: float,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact inverse-CDF sampling from Gamma(a_shape, scale=theta_scale) truncated to (z_lo, z_hi)."""
    if z_lo == 0.0 and not math.isfinite(z_hi):
        raw = stats.gamma.rvs(a=a_shape, scale=theta_scale, size=size, random_state=rng)
        return np.maximum(np.asarray(raw, dtype=float), 1e-300)

    u = np.clip(rng.random(size), 1e-16, 1.0 - 1e-16)
    c_lo = float(stats.gamma.cdf(z_lo, a=a_shape, scale=theta_scale))
    c_hi = 1.0 if not math.isfinite(z_hi) else float(stats.gamma.cdf(z_hi, a=a_shape, scale=theta_scale))

    if c_lo < 0.5 and (c_hi - c_lo) > 1e-15:
        p = c_lo + (c_hi - c_lo) * u
        z = np.asarray(stats.gamma.ppf(p, a=a_shape, scale=theta_scale), dtype=float)
    else:
        s_hi = float(stats.gamma.sf(z_lo, a=a_shape, scale=theta_scale))
        s_lo = 0.0 if not math.isfinite(z_hi) else float(stats.gamma.sf(z_hi, a=a_shape, scale=theta_scale))
        if (s_hi - s_lo) > 1e-300:
            p = s_lo + (s_hi - s_lo) * u
            z = np.asarray(stats.gamma.isf(p, a=a_shape, scale=theta_scale), dtype=float)
        else:
            span = z_hi - z_lo
            if math.isfinite(span):
                z = z_lo - theta_scale * np.log1p(u * math.expm1(-span / theta_scale))
            else:
                z = z_lo - theta_scale * np.log1p(-u)

    lo_guard = z_lo if z_lo > 0.0 else 1e-300
    return _nudge_open_interval(z, lo_guard if z_lo > 0.0 else -math.inf, z_hi)


def _sample_prior(
    spec: Prior | Mapping,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact truncated samples from any supported DSGE Prior or dict spec."""
    n = int(size)
    if n < 0:
        raise ValueError(f"_sample_prior: size must be >= 0, got {size!r}")
    if n == 0:
        return np.empty(0, dtype=float)

    if isinstance(spec, Prior):
        prior = spec
    elif isinstance(spec, Mapping):
        if "dist" not in spec or not isinstance(spec["dist"], str):
            raise ValueError(f"_sample_prior: prior spec must declare string 'dist', got {spec!r}")
        dist_raw = spec["dist"].strip().lower()
        if dist_raw == "uniform":
            lb_raw = float(spec.get("lb", -math.inf))
            ub_raw = float(spec.get("ub", math.inf))
            if not (math.isfinite(lb_raw) and math.isfinite(ub_raw)):
                mean_raw = float(spec.get("mean", math.nan))
                std_raw = float(spec.get("std", math.nan))
                if math.isfinite(mean_raw) and math.isfinite(std_raw) and std_raw > 0.0:
                    half = math.sqrt(3.0) * std_raw
                    spec = {**spec, "lb": mean_raw - half, "ub": mean_raw + half}
                else:
                    raise ValueError(
                        f"_sample_prior: uniform prior requires finite lb < ub, got lb={lb_raw!r}, ub={ub_raw!r}"
                    )
        prior = ensure_prior(dict(spec))
    else:
        raise TypeError(f"_sample_prior: expected Prior or Mapping, got {type(spec).__name__}")

    dist = prior.dist.lower()
    if dist not in _DIST_LOGPDF:
        raise ValueError(
            f"_sample_prior: unknown distribution {prior.dist!r}; supported: {sorted(_DIST_LOGPDF)}"
        )
    if not (prior.lb < prior.ub):
        raise ValueError(f"_sample_prior: empty bounds lb={prior.lb!r} >= ub={prior.ub!r}")

    if dist == "uniform":
        if not (math.isfinite(prior.lb) and math.isfinite(prior.ub)):
            raise ValueError(
                f"_sample_prior: uniform prior requires finite lb < ub, got lb={prior.lb!r}, ub={prior.ub!r}"
            )
        u = np.clip(rng.random(n), 1e-16, 1.0 - 1e-16)
        return _nudge_open_interval(prior.lb + (prior.ub - prior.lb) * u, prior.lb, prior.ub)

    if dist == "normal":
        mean, std = prior.mean, prior.std
        if not (math.isfinite(mean) and math.isfinite(std)) or std <= 0.0:
            raise ValueError(f"_sample_prior: normal prior requires finite mean and std > 0, got ({mean!r}, {std!r})")
        if not math.isfinite(prior.lb) and not math.isfinite(prior.ub):
            return rng.normal(mean, std, size=n)
        a_std = (prior.lb - mean) / std if math.isfinite(prior.lb) else -math.inf
        b_std = (prior.ub - mean) / std if math.isfinite(prior.ub) else math.inf
        draws = np.asarray(
            stats.truncnorm.rvs(a_std, b_std, loc=mean, scale=std, size=n, random_state=rng),
            dtype=float,
        )
        return _nudge_open_interval(draws, prior.lb, prior.ub)

    if dist == "beta":
        shift = float(prior.get("shift") or 0.0)
        scale = float(prior.get("scale") or 1.0)
        if scale <= 0.0:
            raise ValueError(f"_sample_prior: beta scale must be > 0, got {scale!r}")
        a_b, b_b = _beta_ab((prior.mean - shift) / scale, prior.std / scale)
        lo = max(shift, prior.lb)
        hi = min(shift + scale, prior.ub)
        if not (lo < hi):
            raise ValueError(f"_sample_prior: empty truncated beta support [{lo!r}, {hi!r}]")
        u_lo = max(0.0, (lo - shift) / scale)
        u_hi = min(1.0, (hi - shift) / scale)
        if u_lo <= 0.0 and u_hi >= 1.0:
            unit = np.asarray(stats.beta.rvs(a_b, b_b, size=n, random_state=rng), dtype=float)
        else:
            u = np.clip(rng.random(n), 1e-16, 1.0 - 1e-16)
            c_lo = float(stats.beta.cdf(u_lo, a_b, b_b))
            c_hi = float(stats.beta.cdf(u_hi, a_b, b_b))
            if c_lo < 0.5 and (c_hi - c_lo) > 1e-15:
                unit = np.asarray(stats.beta.ppf(c_lo + (c_hi - c_lo) * u, a_b, b_b), dtype=float)
            else:
                s_hi = float(stats.beta.sf(u_lo, a_b, b_b))
                s_lo = float(stats.beta.sf(u_hi, a_b, b_b))
                unit = np.asarray(stats.beta.isf(s_lo + (s_hi - s_lo) * u, a_b, b_b), dtype=float)
        draws = shift + scale * unit
        return _nudge_open_interval(draws, lo, hi)

    if dist == "gamma":
        shift = float(prior.get("shift") or 0.0)
        adj_mean = prior.mean - shift
        std = prior.std
        if not (math.isfinite(adj_mean) and math.isfinite(std)) or adj_mean <= 0.0 or std <= 0.0:
            raise ValueError(f"_sample_prior: invalid gamma moments mean={prior.mean!r}, std={std!r}, shift={shift!r}")
        k_shape = (adj_mean / std) ** 2
        theta_scale = (std ** 2) / adj_mean
        lo = max(shift, prior.lb)
        hi = prior.ub
        if not (lo < hi):
            raise ValueError(f"_sample_prior: empty truncated gamma support [{lo!r}, {hi!r}]")
        z_lo = max(0.0, lo - shift)
        z_hi = hi - shift if math.isfinite(hi) else math.inf
        z = _sample_truncated_gamma(k_shape, theta_scale, z_lo, z_hi, n, rng)
        return _nudge_open_interval(shift + z, lo, hi)

    if dist == "invgamma":
        kind = prior.get("kind") or "type1"
        if kind not in _INVGAMMA_KINDS:
            raise ValueError(f"_sample_prior: unknown invgamma kind {kind!r}")
        s_val = prior.get("s")
        nu_val = prior.get("nu")
        if s_val is None or nu_val is None:
            solve = _invgamma2_s_nu if kind == "type2" else _invgamma_s_nu
            s_val, nu_val = solve(prior.mean - float(prior.get("shift") or 0.0), prior.std)
        s, nu = float(s_val), float(nu_val)
        if not (s > 0.0 and nu > 0.0):
            raise ValueError(f"_sample_prior: invgamma requires s > 0 and nu > 0, got ({s!r}, {nu!r})")
        shift = float(prior.get("shift") or 0.0)
        lo = max(0.0, prior.lb - shift)
        hi = prior.ub - shift
        if not (lo < hi):
            raise ValueError(
                f"_sample_prior: empty truncated invgamma support "
                f"[{lo + shift!r}, {hi + shift!r}]"
            )
        power = 1.0 if kind == "type2" else 2.0
        y_lo = 0.0 if not math.isfinite(hi) else (hi ** (-power))
        y_hi = math.inf if lo <= 0.0 else (lo ** (-power))
        y = _sample_truncated_gamma(nu / 2.0, 2.0 / s, y_lo, y_hi, n, rng)
        draws = shift + np.power(y, -1.0 / power)
        return _nudge_open_interval(draws, shift + lo, shift + hi)

    # dist == "weibull"
    shift = float(prior.get("shift") or 0.0)
    w_shape = prior.get("shape")
    w_scale = prior.get("scale")
    if w_shape is None or w_scale is None:
        w_shape, w_scale = _weibull_shape_scale(prior.mean - shift, prior.std)
    shape, scale = float(w_shape), float(w_scale)
    lo = max(shift, prior.lb)
    hi = prior.ub
    if not (lo < hi):
        raise ValueError(f"_sample_prior: empty truncated weibull support [{lo!r}, {hi!r}]")
    z_lo = max(0.0, lo - shift)
    z_hi = hi - shift if math.isfinite(hi) else math.inf
    e_lo = (z_lo / scale) ** shape if z_lo > 0.0 else 0.0
    e_hi = (z_hi / scale) ** shape if math.isfinite(z_hi) else math.inf
    u = np.clip(rng.random(n), 1e-16, 1.0 - 1e-16)
    if not math.isfinite(e_hi):
        e_draws = e_lo - np.log1p(-u)
    else:
        e_draws = e_lo - np.log1p(u * math.expm1(-(e_hi - e_lo)))
    draws = shift + scale * np.power(np.maximum(e_draws, 1e-300), 1.0 / shape)
    return _nudge_open_interval(draws, lo, hi)


__all__ = [
    "Prior",
    "BetaPrior",
    "InvGammaPrior",
    "NormalPrior",
    "GammaPrior",
    "UniformPrior",
    "ensure_prior",
    "log_prior",
    "log_prior_mass",
    "grad_log_prior",
    "prior_means",
    "prior_stds",
    "param_bounds",
    "param_names",
]
