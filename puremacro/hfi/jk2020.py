"""Jarociński-Karadi (2020) monetary-vs-information decomposition.

The high-frequency surprise around a central-bank announcement reflects two
shocks: a "monetary policy" shock (Taylor-rule innovation) and a "central bank
information" shock (the central bank revealing private information about the
economy). JK 2020 separate them via sign restrictions on the joint reaction of
the policy rate and a broad asset price (typically S&P 500).

Two variants are shipped in 0.4.0:
    - :func:`jk_poor_man`        — sign-of-comovement attribution.
    - :func:`jk_median_target`   — median rotation of the two surprises that
                                    satisfies the sign restrictions.

The full Bayesian sign-restriction variant is deferred to 0.5.0+.
"""
from __future__ import annotations

import numpy as np

from ._results import JKResult


def jk_poor_man(
    rate_surprise: np.ndarray,
    asset_surprise: np.ndarray,
) -> JKResult:
    """Jarociński-Karadi (2020) "poor-man's" decomposition.

    Attributes each announcement to either a monetary-policy shock or a
    central-bank-information shock based on the sign comovement of the rate
    and asset surprises:

    - Opposite-sign (rate up + asset down, or rate down + asset up) → MP shock.
    - Same-sign (both up or both down) → information shock.

    Within each category, the rate surprise carries through; the other category
    is zero at that announcement. An announcement with a missing rate or asset
    surprise cannot be classified and is NaN in both series.

    Parameters
    ----------
    rate_surprise : ndarray, shape (T,)
        High-frequency interest-rate surprise.
    asset_surprise : ndarray, shape (T,)
        High-frequency broad-asset (e.g., S&P 500) surprise in the same window.

    Returns
    -------
    JKResult with ``method="poor_man"`` and ``rotation=None``, ``n_admissible=None``.
    """
    rate = np.asarray(rate_surprise, dtype=float)
    asset = np.asarray(asset_surprise, dtype=float)
    if rate.shape != asset.shape:
        raise ValueError(
            f"jk_poor_man: rate {rate.shape} and asset {asset.shape} must match"
        )
    same_sign = (rate * asset) > 0
    opp_sign = (rate * asset) < 0
    mp = np.where(opp_sign, rate, 0.0)
    info = np.where(same_sign, rate, 0.0)
    unknown = np.isnan(rate) | np.isnan(asset)
    mp[unknown] = info[unknown] = np.nan
    return JKResult(
        mp_shock=mp,
        info_shock=info,
        rotation=None,
        n_admissible=None,
        method="poor_man",
    )


def _admissible_arc(r12: float, r22: float) -> tuple[float, float]:
    """Rotation angles whose impact matrix satisfies the sign restrictions.

    With ``R = [[r11, r12], [0, r22]]`` and columns ``(cos a, -sin a)`` and
    ``(sin a, cos a)``, both shocks raise the rate for ``0 < a < pi/2``; the
    first lowers the asset price when ``tan a > r12 / r22`` and the second
    raises it when ``tan a < -r22 / r12`` or ``r12 >= 0``.
    """
    low = float(np.arctan2(max(r12, 0.0), r22))
    high = 0.5 * np.pi if r12 >= 0.0 else float(np.arctan2(r22, -r12))
    return low, high


def jk_median_target(
    rate_surprise: np.ndarray,
    asset_surprise: np.ndarray,
    n_rotations: int = 10_000,
    seed: int | None = None,
) -> JKResult:
    """Jarociński-Karadi (2020) median-rotation sign-restriction decomposition.

    Splits the interest-rate surprise ``i`` into two components,

    .. math::

        i_t = u^{MP}_t + u^{CBI}_t, \\qquad
        s_t = c_{MP}\\,u^{MP}_t + c_{CBI}\\,u^{CBI}_t,
        \\qquad c_{MP} < 0 < c_{CBI},

    that are orthogonal in the sample (``u_mp @ u_cbi = 0``) and add up to the
    rate surprise, where ``s`` is the asset-price surprise. A monetary-policy
    tightening lowers the asset price and a favourable information shock raises
    it.

    These conditions leave a set of decompositions, one for each rotation of the
    orthogonal factors of ``[i, s]`` in an arc of angles. The function returns
    the median one, which for angles drawn uniformly is the middle of the arc.

    Parameters
    ----------
    rate_surprise : ndarray, shape (T,)
        High-frequency interest-rate surprise.
    asset_surprise : ndarray, shape (T,)
        High-frequency asset-price (e.g., S&P 500) surprise in the same window.
        Its units do not matter.
    n_rotations : int, default 10_000
        Number of angles drawn uniformly on [0, 2π) to count ``n_admissible``.
    seed : int or None
        RNG seed for those draws. Neither argument affects the shocks, which use
        the exact midpoint of the arc.

    Returns
    -------
    JKResult with ``method="median_target"``. ``mp_shock`` and ``info_shock`` are
    in the units of ``rate_surprise``. ``rotation`` is the orthogonal matrix
    ``P`` in ``U = Q P D``, where ``[i, s] = Q R`` is the QR factorization with a
    positive diagonal and ``D`` scales the columns so that they add up to ``i``.
    ``n_admissible`` counts the drawn angles inside the arc; it is close to zero
    when the two surprises are nearly collinear, a case in which the data leave
    almost no freedom and the decomposition is still well defined.

    Raises
    ------
    ValueError
        If the inputs differ in shape, hold missing values, or are identically
        zero.

    Notes
    -----
    Surprises are not demeaned: orthogonality refers to the raw cross product, as
    in the shock series published by the authors, which this function reproduces.
    The decomposition uses the whole sample, so adding announcements changes the
    shocks already computed.

    References
    ----------
    Jarociński, M. and Karadi, P. (2020). Deconstructing monetary policy
        surprises: the role of information shocks. AEJ: Macroeconomics 12(2),
        1-43. The authors' updated shock series are at
        https://github.com/marekjarocinski/jkshocks_update_fed.
    Fry, R. and Pagan, A. (2011). Sign restrictions in structural vector
        autoregressions: a critical review. JEL 49(4), 938-960.
    """
    rate = np.asarray(rate_surprise, dtype=float)
    asset = np.asarray(asset_surprise, dtype=float)
    if rate.shape != asset.shape:
        raise ValueError(
            f"jk_median_target: rate {rate.shape} and asset {asset.shape} must match"
        )
    if rate.ndim != 1 or rate.size < 2:
        raise ValueError(
            f"jk_median_target: expected two 1-D series with at least 2 announcements; got {rate.shape}"
        )
    missing = ~(np.isfinite(rate) & np.isfinite(asset))
    if missing.any():
        raise ValueError(
            f"jk_median_target: {int(missing.sum())} announcement(s) have a missing rate or asset "
            f"surprise (first at position {int(np.flatnonzero(missing)[0])}). Drop them first: the "
            "rotation is estimated on the whole sample."
        )
    # QR factorization of [rate, asset] with positive diagonal, by Gram-Schmidt.
    r11 = float(np.linalg.norm(rate))
    if r11 == 0.0 or not asset.any():
        raise ValueError(
            "jk_median_target: the rate or the asset surprise is zero at every announcement, so "
            "the sign restrictions identify nothing."
        )
    q1 = rate / r11
    r12 = float(q1 @ asset)
    residual = asset - r12 * q1
    r22 = float(np.linalg.norm(residual))
    if r22 <= 1e-12 * float(np.linalg.norm(asset)):  # collinear series
        r22, q2 = 0.0, np.zeros_like(rate)
    else:
        q2 = residual / r22

    low, high = _admissible_arc(r12, r22)
    angle = 0.5 * (low + high)
    c, s = float(np.cos(angle)), float(np.sin(angle))
    rotation = np.array([[c, s], [-s, c]])

    draws = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, size=n_rotations)
    return JKResult(
        mp_shock=r11 * c * (c * q1 - s * q2),
        info_shock=r11 * s * (s * q1 + c * q2),
        rotation=rotation,
        n_admissible=int(np.sum((draws > low) & (draws < high))),
        method="median_target",
    )
