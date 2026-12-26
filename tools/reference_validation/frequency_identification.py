"""Two calibrations, the same output variances, opposite shock rankings.

Run from the repository root with
python -m tools.reference_validation.frequency_identification

This is a deterministic identification example. Targets and their SPD
covariance are constructed, so the ellipsoids illustrate finite measurement
precision and provide no empirical sampling evidence. The bounded inversion
takes the closed form as exact up to ordinary floating-point arithmetic.
"""
from __future__ import annotations

from math import atan, pi, sqrt, tan

import numpy as np
from scipy.optimize import brentq

from puremacro import dsge
from puremacro.structural import MomentTargets

DOMAIN = (0., .97)
TARGET = .30
WIDTH = 2/6 - 2/32
UPPER, LOWER = tan(pi / 6), tan(pi / 32)
MASS_PEAK = (1 - sqrt(UPPER * LOWER)) / (1 + sqrt(UPPER * LOWER))
SD = np.array([.01, .001, .01])  # artificial target SDs, in squared output units
CORRELATION = np.array([[1., .25, .15], [.25, 1., -.20], [.15, -.20, 1.]])
COVARIANCE = SD[:, None] * CORRELATION * SD[None, :]
LABELS = ("total", "business", "lag_one")
MODEL = """
var output trend;
varexo supply demand;
model(linear);
    output = trend + demand;
    trend = {rho} * trend(-1) + supply;
end;
shocks;
    var supply; stderr {supply};
    var demand; stderr {demand};
end;
"""


def q(rho):
    """Unconditional supply share when supply SD is half demand SD.

    At demand variance d, supply contributes d/[4(1-rho²)]. Setting their
    sum to one fixes d=1-q. The lag-one covariance then equals rho*q.
    """
    return 1 / (5 - 4*rho**2)


def mass(rho):
    """Fraction of the AR(1) variance at periods 6–32.

    Substituting t=tan(omega/2) in the integral of the normalized spectrum
    (1-rho²) / [pi (1+rho²-2 rho cos(omega))] gives this phase difference.
    """
    k = (1 + rho)/(1 - rho)
    return (2/pi) * (atan(k * UPPER) - atan(k * LOWER))


def moments(rho):
    """Total variance normalized to one, business variance and lag-one covariance."""
    return np.array([1., WIDTH + q(rho)*(mass(rho)-WIDTH), rho*q(rho)])


def supply_share(weight, fraction):
    """Supply share in the business band. Increasing in both arguments."""
    return weight * fraction / (weight * fraction + (1-weight) * WIDTH)


def _mass_range(a, b):
    # The sign of the phase difference derivative is that of
    # 1 - k² UPPER LOWER, so the only interior extremum is a maximum.
    left, right = mass(a), mass(b)
    return min(left, right), mass(MASS_PEAK) if a < MASS_PEAK < b else max(left, right)


def share_enclosure(a, b):
    """Conservative range over the entire rho interval, including unresolved edges."""
    lo, hi = _mass_range(a, b)
    return supply_share(q(a), lo), supply_share(q(b), hi)


def roots():
    """Find both exact matches for total=1 and business=.30.

    F=mass rises from WIDTH to its maximum at MASS_PEAK. Thus the business
    variance B=WIDTH+q*(F-WIDTH) increases on [0,MASS_PEAK]. On [MASS_PEAK,.8],
    B >= WIDTH + q(MASS_PEAK)*(mass(.8)-WIDTH) > .312. For rho >= .8 the
    sign of B-c is the sign of
    mass-WIDTH-(c-WIDTH)*(5-4*rho²). Its derivative is negative for
    .297 <= c <= .303 because the first phase derivative decreases and
    the second increases on [.8,.97], giving mass'(rho) <= mass'(.8) < -1.09.
    The two-target ellipsoid requires |B-.30| <= sqrt(chi2(.95,2)) /
    ||W[:,1]|| < .003 (W is the inverse Cholesky factor). Its boundaries
    therefore have one crossing on each branch as well.
    """
    def residual(rho):
        return moments(rho)[1] - TARGET
    return (brentq(residual, DOMAIN[0], MASS_PEAK, xtol=1e-14),
            brentq(residual, .8, DOMAIN[1], xtol=1e-14))


def solved(rho):
    """Reproduce the moments and shock attribution through the solved model."""
    demand = 1 / sqrt(1 + .25/(1-rho**2))
    source = MODEL.format(rho=rho, demand=demand, supply=demand/2)
    model = dsge.load_mod(source, states=["trend"])
    result = model.band_variance_decomposition()
    stats = model.theoretical_moments(lags=1)
    total = float(stats.moments.loc["output", "Variance"])
    lag = float(stats.autocorr.loc["output", "Lag 1"]) * total
    short, business, long = (float(result.band_variance.loc["output", label])
                             for label in ("short", "business", "long"))
    share = float(result.shares.loc[("output", "business"), "supply"])
    np.testing.assert_allclose([total, business, lag], moments(rho), atol=1e-11, rtol=0)
    np.testing.assert_allclose([short+business+long, share],
                               [1., supply_share(q(rho), mass(rho))], atol=1e-11, rtol=0)
    return dict(rho=rho, demand_sd=demand, total=total, business=business,
                supply_share=share, short=short, long=long, lag_one=lag)


def targets(lag=None):
    """Construct the two-target experiment or append a specified lag covariance."""
    values = [1., TARGET] if lag is None else [1., TARGET, lag]
    n = len(values)
    return MomentTargets(values, COVARIANCE[:n, :n], LABELS[:n],
                         units="squared output", metadata={"constructed": True})


def _phase_derivative(t, rho):
    return (4/pi) * t / ((1-rho)**2 + (1+rho)**2*t*t)


def _phase_range(t, a, b):
    # Each positive phase derivative peaks at the quadratic denominator's
    # minimum. This vertex is .5 for UPPER and cos(pi/16) for LOWER.
    vertex = min(b, max(a, (1-t*t)/(1+t*t)))
    return min(_phase_derivative(t, a), _phase_derivative(t, b)), _phase_derivative(t, vertex)


def lipschitz(target):
    """Bound the derivative in the norm induced by the FULL covariance.

    For W = inverse Cholesky factor, ||W m'|| <= sum_j ||W[:,j]|| |m'_j|.
    The total has zero derivative. The two remaining derivatives are
    B'=q'(F-w)+q F' and G'=q+rho q', where F=mass, w=WIDTH. On [a,b]
    q and q'=8 rho q² are increasing. Subtracting the phase derivative
    intervals encloses F'. This bound uses no fitted grid slopes.
    """
    factor = np.linalg.cholesky(target.covariance)
    weights = np.linalg.norm(np.linalg.solve(factor, np.eye(len(factor))), axis=0)

    def bound(a, b):
        lo, hi = _mass_range(a, b)
        u_min, u_max = _phase_range(UPPER, a, b)
        l_min, l_max = _phase_range(LOWER, a, b)
        max_change = max(abs(u_max - l_min), abs(u_min - l_max))
        dq = 8*b*q(b)**2
        business = dq*max(abs(lo-WIDTH), abs(hi-WIDTH)) + q(b)*max_change
        lag = q(b) + b*dq
        return weights[1]*business + (weights[2]*lag if len(weights) == 3 else 0.)

    return bound


def invert(target):
    """Enclose all accepted persistence values at the illustrative precision."""
    from puremacro.structural import invert_bounded_moments

    return invert_bounded_moments(
        target, lambda rho: moments(rho)[:len(target.values)], DOMAIN,
        lipschitz=lipschitz(target), radius=0., kind="bound",
        source="Analytic AR(1) derivative bounds. Zero radius assumes closed forms "
               "are exact up to floating-point arithmetic.",
        parameter_name="rho", calibration="gaussian_known", alpha=.05,
        xtol=1e-6, max_evaluations=20_000,
    )


def main():
    print("Constructed moment targets. Artificial covariance, no sampling claims.")
    print("The first two moments are total and 6–32-quarter variance.")
    print("Calibrations from independent solved DSGE checks")
    low, high = map(solved, roots())
    print(" ".join(low))
    for row in (low, high):
        print(" ".join(f"{v:.10f}" for v in row.values()))
    print("The SD ratio is fixed at 1/2. Total variance fixes the overall scale.")
    print("Assumed target SDs", SD)
    print("Assumed covariance (use the leading block for the first pair)")
    print(COVARIANCE)
    print("Ellipsoid cutoff at the 0.95 chi-square quantile with 2 or 3 degrees of freedom.")
    print("Zero numerical radius assumes the analytic moments up to floating-point precision.")
    for label, lag in (("variance pair", None), ("add low-root lag", low["lag_one"]),
                       ("add high-root lag", high["lag_one"])):
        result = invert(targets(lag))
        print(f"{label}, evaluations={result.n_evaluations}, budget_exhausted={result.budget_exhausted}")
        for key in ("inner", "outer", "unresolved"):
            intervals = getattr(result, key)
            print(f"  {key}", " ".join(f"[{a:.10f}, {b:.10f}]" for a, b in intervals))
        for a, b in result.outer:
            left, right = share_enclosure(a, b)
            print(f"  rho [{a:.10f}, {b:.10f}] implies supply share within [{left:.10f}, {right:.10f}]")


if __name__ == "__main__":
    main()
