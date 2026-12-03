"""Dynamic Nelson-Siegel and Svensson yield-curve models.

Implements static factor loadings (Nelson & Siegel 1987; Svensson 1994),
two-step cross-sectional OLS + VAR(1) factor dynamics (Diebold & Li 2006),
one-step state-space maximum likelihood via the Kalman filter
(Diebold, Rudebusch & Aruoba 2006), and multi-horizon yield-curve forecasts.

References
----------
Nelson, C.R. and Siegel, A.F. (1987). Parsimonious modeling of yield curves.
    Journal of Business 60(4), 473-489.
Svensson, L.E.O. (1994). Estimating and interpreting forward interest rates:
    Sweden 1992-1994. NBER Working Paper No. 4871.
Diebold, F.X. and Li, C. (2006). Forecasting the term structure of government
    bond yields. Journal of Econometrics 130(2), 337-364.
Diebold, F.X., Rudebusch, G.D. and Aruoba, S.B. (2006). The macroeconomy and
    the yield curve: a dynamic latent factor approach. Journal of Econometrics
    131(1-2), 309-338.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erfinv

from ..inference._results import _ReportMixin
from ..state_space import StateSpaceModel, kalman_filter, kalman_smoother
from ..var.estimate import estimate_var
from ._results import _finish, _new_ax

__all__ = [
    "DNSResult",
    "DNSForecastResult",
    "DNSForecastContrastResult",
    "nelson_siegel_loadings",
    "svensson_loadings",
    "fit_dns",
    "forecast_dns",
    "forecast_dns_contrast",
]

_DEFAULT_LAMBDA = 0.0609
_TAYLOR_CUTOFF = 1e-2
_STATIONARITY_BOUND = 0.999
_BOUNDARY_RHO = 0.9985


# ---------------------------------------------------------------------------
# Input validation and loading basis
# ---------------------------------------------------------------------------


def _freeze_array(value: Any) -> np.ndarray:
    """Return a deeply read-only float64 view whose write flag cannot be re-enabled."""
    base = np.array(value, dtype=np.float64, copy=True)
    base.setflags(write=False)
    view = base.view()
    view.setflags(write=False)
    return view


def _validate_positive_scalar(value: Any, name: str) -> float:
    """Validate a finite strictly positive real scalar, rejecting bools/strings."""
    if isinstance(value, (bool, np.bool_, str, bytes)) or np.ndim(value) != 0:
        raise ValueError(f"{name} must be a finite positive scalar; got {value!r}")
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real-valued; got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive scalar; got {value!r}") from exc
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive; got {value!r}")
    return out


def _validate_positive_int(value: Any, name: str, minimum: int = 1) -> int:
    """Validate an integer >= minimum, rejecting bools and floats."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {out}")
    return out


def _validate_maturities(maturities: Any, *, require_distinct: bool = False) -> np.ndarray:
    """Validate 1-D finite strictly positive maturities."""
    if isinstance(maturities, (bool, np.bool_, str, bytes)) or np.ndim(maturities) == 0:
        raise ValueError("maturities must be a non-empty 1-D sequence of positive numbers")
    if isinstance(maturities, pd.DataFrame):
        raise ValueError("maturities must be 1-D, not a DataFrame")
    if isinstance(maturities, (list, tuple)) and any(
        isinstance(v, (bool, np.bool_, str, bytes, complex)) for v in maturities
    ):
        raise ValueError("maturities must contain real numeric values, not booleans or strings")
    try:
        raw = np.asarray(maturities)
    except Exception as exc:
        raise ValueError("maturities could not be converted to a 1-D numeric array") from exc
    if raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError("maturities must contain real numeric values, not booleans, strings, or complex numbers")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"maturities must be a non-empty 1-D sequence; got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("maturities must contain only finite values")
    if np.any(arr <= 0.0):
        raise ValueError("maturities must be strictly positive (> 0)")
    if require_distinct and np.unique(arr).size != arr.size:
        raise ValueError("maturities must not contain duplicate values")
    return arr


def _validate_yields(
    yields: Any,
    maturities: np.ndarray,
    *,
    min_maturities: int,
    min_obs: int,
) -> pd.DataFrame:
    """Validate observed yield panel without dropping rows or distorting units."""
    if isinstance(yields, pd.DataFrame):
        if yields.empty:
            raise ValueError("yields must be a non-empty 2-D DataFrame or array")
        names = pd.Index([str(c) for c in yields.columns])
        if names.has_duplicates:
            raise ValueError("yields must have unique column names")
        if isinstance(yields.index, pd.DatetimeIndex):
            if yields.index.hasnans:
                raise ValueError("yields DatetimeIndex contains NaT values")
            if yields.index.has_duplicates:
                raise ValueError("yields DatetimeIndex contains duplicate dates")
            if not yields.index.is_monotonic_increasing:
                raise ValueError("yields DatetimeIndex must be sorted in increasing order")
        try:
            arr = yields.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("yields must contain numeric real values") from exc
        if np.iscomplexobj(arr):
            raise ValueError("yields must be real-valued")
        df = pd.DataFrame(
            arr.copy(),
            index=yields.index.copy(),
            columns=names,
        )
    else:
        if isinstance(yields, pd.Series):
            raise ValueError("yields must be a 2-D panel of yields across maturities, not a 1-D Series")
        try:
            raw = np.asarray(yields)
        except Exception as exc:
            raise ValueError("yields could not be converted to a 2-D numeric array") from exc
        if np.iscomplexobj(raw) or raw.dtype == bool or np.issubdtype(raw.dtype, np.bool_):
            raise ValueError("yields must be real numeric values")
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("yields must contain numeric real values") from exc
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"yields must be a non-empty 2-D array; got shape {arr.shape}")
        cols = [f"tau_{t:g}" for t in maturities] if arr.shape[1] == maturities.size else [
            f"y{j}" for j in range(arr.shape[1])
        ]
        df = pd.DataFrame(arr.copy(), index=pd.RangeIndex(arr.shape[0], name="period"), columns=cols)

    bad_cols = [str(c) for c in df.columns if not np.isfinite(df[c].to_numpy()).all()]
    if bad_cols:
        raise ValueError(
            f"yields contains NaN or infinite values in column(s) {bad_cols}; "
            "impute or remove missing entries explicitly"
        )
    m = maturities.size
    if m < min_maturities:
        raise ValueError(
            f"at least {min_maturities} distinct maturities are required; got {m}"
        )
    if df.shape[1] != m:
        raise ValueError(
            f"number of yield columns ({df.shape[1]}) must equal number of maturities ({m})"
        )
    if df.shape[0] < min_obs:
        raise ValueError(
            f"at least {min_obs} time observations are required; got T = {df.shape[0]}"
        )
    return df


def _slope_loading(x: np.ndarray) -> np.ndarray:
    """Compute (1 - exp(-x)) / x stably across all x > 0."""
    small = x < _TAYLOR_CUTOFF
    xs = np.where(small, x, 0.0)
    xl = np.where(small, 1.0, x)
    taylor = 1.0 - xs / 2.0 + xs ** 2 / 6.0 - xs ** 3 / 24.0 + xs ** 4 / 120.0 - xs ** 5 / 720.0
    exact = -np.expm1(-xl) / xl
    return np.where(small, taylor, exact)


def _curvature_loading(x: np.ndarray) -> np.ndarray:
    """Compute (1 - exp(-x)) / x - exp(-x) stably without cancellation near x = 0."""
    small = x < _TAYLOR_CUTOFF
    xs = np.where(small, x, 0.0)
    xl = np.where(small, 1.0, x)
    taylor = (
        xs / 2.0
        - xs ** 2 / 3.0
        + xs ** 3 / 8.0
        - xs ** 4 / 30.0
        + xs ** 5 / 144.0
        - xs ** 6 / 840.0
    )
    exact = -np.expm1(-xl) / xl - np.exp(-xl)
    return np.where(small, taylor, exact)


def nelson_siegel_loadings(
    maturities: Sequence[float] | np.ndarray | pd.Index | pd.Series,
    lam: float = _DEFAULT_LAMBDA,
) -> np.ndarray:
    """Compute the (m, 3) Nelson-Siegel factor loading matrix.

    For maturity :math:`\\tau > 0` and decay rate :math:`\\lambda > 0`:

    .. math::

        \\Lambda(\\tau; \\lambda) = \\left[
            1, \\;
            \\frac{1 - e^{-\\lambda \\tau}}{\\lambda \\tau}, \\;
            \\frac{1 - e^{-\\lambda \\tau}}{\\lambda \\tau} - e^{-\\lambda \\tau}
        \\right].

    Parameters
    ----------
    maturities : sequence of float, ndarray, Index, or Series
        Strictly positive maturities of length ``m`` (in consistent time units,
        typically months when ``lam = 0.0609``).
    lam : float, default 0.0609
        Exponential decay rate :math:`\\lambda > 0`. Under Diebold & Li (2006),
        ``lam = 0.0609`` places the peak curvature loading at 30 months on the
        standard 3-to-120 month schedule (continuous peak is at
        ``x* / lam`` where ``exp(x*) = 1 + x* + x*^2``, ``x* ~= 1.793282``).

    Returns
    -------
    ndarray of shape (m, 3)
        Columns correspond to ``(level, slope, curvature)``.

    References
    ----------
    Nelson, C.R. and Siegel, A.F. (1987). Journal of Business 60(4), 473-489.
    Diebold, F.X. and Li, C. (2006). Journal of Econometrics 130(2), 337-364.
    """
    taus = _validate_maturities(maturities, require_distinct=False)
    lam_val = _validate_positive_scalar(lam, "lam")
    x = lam_val * taus
    return np.column_stack([np.ones_like(taus), _slope_loading(x), _curvature_loading(x)])


def svensson_loadings(
    maturities: Sequence[float] | np.ndarray | pd.Index | pd.Series,
    lam1: float,
    lam2: float,
) -> np.ndarray:
    """Compute the (m, 4) Nelson-Siegel-Svensson factor loading matrix.

    Adds a second curvature loading governed by decay rate :math:`\\lambda_2 > 0`:

    .. math::

        \\Lambda(\\tau; \\lambda_1, \\lambda_2) = \\left[
            1, \\;
            \\frac{1 - e^{-\\lambda_1 \\tau}}{\\lambda_1 \\tau}, \\;
            \\frac{1 - e^{-\\lambda_1 \\tau}}{\\lambda_1 \\tau} - e^{-\\lambda_1 \\tau}, \\;
            \\frac{1 - e^{-\\lambda_2 \\tau}}{\\lambda_2 \\tau} - e^{-\\lambda_2 \\tau}
        \\right].

    Parameters
    ----------
    maturities : sequence of float, ndarray, Index, or Series
        Strictly positive maturities of length ``m``.
    lam1 : float
        First decay rate :math:`\\lambda_1 > 0`.
    lam2 : float
        Second decay rate :math:`\\lambda_2 > 0`.

    Returns
    -------
    ndarray of shape (m, 4)
        Columns correspond to ``(level, slope, curvature1, curvature2)``.

    References
    ----------
    Svensson, L.E.O. (1994). NBER Working Paper No. 4871.
    """
    taus = _validate_maturities(maturities, require_distinct=False)
    l1 = _validate_positive_scalar(lam1, "lam1")
    l2 = _validate_positive_scalar(lam2, "lam2")
    x1 = l1 * taus
    x2 = l2 * taus
    return np.column_stack(
        [
            np.ones_like(taus),
            _slope_loading(x1),
            _curvature_loading(x1),
            _curvature_loading(x2),
        ]
    )


def _build_loadings(
    maturities: np.ndarray, lam: float, lam2: float | None
) -> np.ndarray:
    if lam2 is None:
        return nelson_siegel_loadings(maturities, lam)
    return svensson_loadings(maturities, lam, lam2)


def _check_factor_identification(loadings: np.ndarray) -> None:
    # All factors are in yield units. Recovering Q from the yield panel can
    # amplify roundoff by cond(loadings)**2. Require eps * cond**2 <= eps**(1/3)
    # before propagating that covariance through the factor dynamics.
    singular = np.linalg.svd(loadings, compute_uv=False)
    if singular[-1] <= np.cbrt(np.finfo(float).eps) * singular[0]:
        raise ValueError(
            "yield-curve factors are numerically unidentified on these maturities; "
            "check the maturity range and decay rates"
        )


def _factor_names(lam2: float | None) -> tuple[str, ...]:
    if lam2 is None:
        return ("level", "slope", "curvature")
    return ("level", "slope", "curvature1", "curvature2")


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DNSForecastContrastResult(_ReportMixin):
    """Gaussian prediction interval for a weighted sum of future yields.

    The three variance contributions are in squared units of the contrast.
    The status is inherited from the fit. All moments condition on its parameters.
    """

    mean: float
    std: float
    lower: float
    upper: float
    level: float
    initial_state_variance: float
    innovation_variance: float
    measurement_variance: float
    observed: bool
    status: str

    def to_dataframe(self) -> pd.DataFrame:
        """Return the prediction and its variance decomposition as one row."""
        return pd.DataFrame([asdict(self)])

    def summary(self) -> str:
        """Return a labeled prediction interval in the units of the contrast."""
        target = "observed" if self.observed else "latent"
        return (f"{target.capitalize()} yield contrast {self.mean:.6g}, "
                f"{self.level:.1%} prediction interval [{self.lower:.6g}, {self.upper:.6g}] "
                f"(fit status {self.status})")


@dataclass(frozen=True)
class DNSForecastResult(_ReportMixin):
    """Multi-horizon forecast from :func:`forecast_dns`.

    Attributes
    ----------
    yields : DataFrame, shape (horizon, m)
        Forecasted yields indexed by horizon ``1 .. horizon``.
    factors : DataFrame, shape (horizon, K)
        Iterated factor forecasts :math:`\\hat{f}_{T+h|T}`.
    factor_cov : ndarray, shape (horizon, K, K)
        Forecast-error covariance matrices for the latent factors.
    yield_std : DataFrame, shape (horizon, m)
        Forecast-error standard deviations for each maturity.
    horizon : int
        Maximum forecast horizon.
    maturities : ndarray, shape (m,)
        Maturities corresponding to yield columns.
    lam : float
        Decay rate parameter.
    lam2 : float or None
        Second decay rate parameter if Svensson, else ``None``.
    method : str
        Estimation method of the fitted model (``"two_step"`` or ``"kalman"``).
    factor_dynamics : str
        Factor dynamics specification (``"var1"`` or ``"ar1"``).
    status : str
        Diagnostic status inherited from the fitted model.
    """

    yields: pd.DataFrame
    factors: pd.DataFrame
    factor_cov: np.ndarray
    yield_std: pd.DataFrame
    horizon: int
    maturities: np.ndarray
    lam: float
    lam2: float | None
    method: str
    factor_dynamics: str
    status: str

    def to_dataframe(self, kind: str = "yields") -> pd.DataFrame:
        """Return forecasted yields, factors, or forecast standard deviations."""
        if kind == "yields":
            return self.yields.copy()
        if kind == "factors":
            return self.factors.copy()
        if kind == "std":
            return self.yield_std.copy()
        raise ValueError(f"kind must be 'yields', 'factors', or 'std'; got {kind!r}")

    def summary(self) -> str:
        """Text summary of forecasted yield curves."""
        lines = [
            f"DNS yield-curve forecast (H = {self.horizon}, method = {self.method}, "
            f"dynamics = {self.factor_dynamics}, lambda = {self.lam:.6g}, status = {self.status})",
            "",
            self.yields.round(4).to_string(),
        ]
        return "\n".join(lines)

    def plot(
        self,
        *,
        kind: str = "curve",
        horizons: Sequence[int] | None = None,
        ax: Any = None,
        show: bool = False,
    ) -> Any:
        """Plot forecasted yield curves across horizons or factor trajectories.

        Parameters
        ----------
        kind : {'curve', 'factors'}, default 'curve'
            ``'curve'`` plots yields against sorted maturities for selected horizons;
            ``'factors'`` plots factor paths across horizons ``1 .. H``.
        horizons : sequence of int, optional
            Subset of horizons ``1 .. H`` to plot when ``kind='curve'``.
        ax : matplotlib Axes, optional
            Target axes; creates a new figure when omitted.
        show : bool, default False
            Call ``plt.show()`` when ``True``.
        """
        if kind not in ("curve", "factors"):
            raise ValueError(f"kind must be 'curve' or 'factors'; got {kind!r}")
        fig, ax_use, given = _new_ax(ax)
        if kind == "curve":
            order = np.argsort(self.maturities)
            taus = self.maturities[order]
            if horizons is None:
                if self.horizon <= 3:
                    sel = list(range(1, self.horizon + 1))
                else:
                    sel = sorted({1, max(2, self.horizon // 2), self.horizon})
            else:
                sel = [_validate_positive_int(h, "horizon") for h in horizons]
                for h in sel:
                    if h > self.horizon:
                        raise ValueError(f"requested horizon {h} exceeds forecast horizon {self.horizon}")
            y_vals = self.yields.to_numpy(dtype=float)
            for h in sel:
                ax_use.plot(taus, y_vals[h - 1, order], marker="o", ms=3.5, lw=1.4, label=f"h = {h}")
            ax_use.set_xlabel("maturity")
            ax_use.set_ylabel("forecast yield")
            ax_use.set_title("DNS yield-curve forecasts")
            ax_use.legend(frameon=False, fontsize=8)
        else:
            h_grid = self.factors.index.to_numpy()
            for col in self.factors.columns:
                ax_use.plot(h_grid, self.factors[col].to_numpy(dtype=float), lw=1.4, label=str(col))
            ax_use.set_xlabel("horizon")
            ax_use.set_ylabel("factor forecast")
            ax_use.set_title("DNS factor forecasts")
            ax_use.legend(frameon=False, fontsize=8)
        return _finish(fig, ax_use, given, show)


@dataclass(frozen=True)
class DNSResult(_ReportMixin):
    """Result of :func:`fit_dns`.

    Attributes
    ----------
    factors : DataFrame, shape (T, K)
        Extracted latent factors (cross-sectional OLS for ``"two_step"``,
        Kalman-smoothed states for ``"kalman"``).
    filtered_factors : DataFrame, shape (T, K)
        One-sided filtered factors (equals ``factors`` for ``"two_step"``,
        Kalman-filtered ``a_filt`` for ``"kalman"``).
    loadings : ndarray, shape (m, K)
        Factor loading matrix :math:`\\Lambda(\\hat{\\lambda})`.
    maturities : ndarray, shape (m,)
        Maturities aligned with columns of ``yields``.
    maturity_names : tuple of str
        Yield column names.
    factor_names : tuple of str
        Names of the latent factors.
    yields : DataFrame, shape (T, m)
        Observed yields used in estimation.
    fitted_yields : DataFrame, shape (T, m)
        In-sample fitted yields :math:`\\hat{f}_t \\Lambda'`.
    residuals : DataFrame, shape (T, m)
        Yield fitting errors ``yields - fitted_yields``.
    lam : float
        Decay rate parameter (fixed or estimated).
    lam2 : float or None
        Second decay rate parameter when Svensson is fitted, else ``None``.
    A : ndarray, shape (K, K)
        Factor transition matrix in :math:`f_t = c + A f_{t-1} + \\eta_t`.
    c : ndarray, shape (K,)
        Factor transition intercept vector.
    mu : ndarray, shape (K,)
        Implied unconditional factor mean :math:`(I - A)^{-1} c` when
        stationary (``spectral_radius < 1``), else ``NaN``.
    Q : ndarray, shape (K, K)
        Factor innovation covariance matrix.
    H : ndarray, shape (m, m)
        Diagonal yield measurement-error covariance matrix.
    a0 : ndarray, shape (K,)
        Initial state mean used by the state-space representation.
    P0 : ndarray, shape (K, K)
        Initial state covariance used by the state-space representation.
    P_last : ndarray, shape (K, K)
        Terminal state covariance used to initialize forecast uncertainty
        (zeros for ``"two_step"``, ``P_filt[-1]`` for ``"kalman"``).
    loglik : float
        Gaussian Kalman log-likelihood evaluated at ``(A, c, Q, loadings, H, a0, P0)``
        (``NaN`` if measurement/state covariance is degenerate in ``"two_step"``).
    spectral_radius : float
        Spectral radius :math:`\\max_i |\\lambda_i(A)|`.
    rmse : float
        Overall root mean squared yield fitting error.
    rmse_by_maturity : Series
        Root mean squared yield fitting error per maturity column.
    method : str
        ``"two_step"`` or ``"kalman"``.
    factor_dynamics : str
        ``"var1"`` or ``"ar1"``.
    estimate_lambda : bool
        Whether :math:`\\lambda` was estimated by optimization.
    n_obs : int
        Number of time periods ``T``.
    n_maturities : int
        Number of maturities ``m``.
    converged : bool
        Convergence flag for estimation.
    status : str
        Explicit model status: ``"ok"``, ``"nonstationary_factors"``,
        ``"boundary_stationarity"``, or ``"not_converged"``.
    var_result : Any or None
        Underlying :class:`~puremacro.var._results.VarEstimateResult` from
        :func:`puremacro.var.estimate.estimate_var` when ``method="two_step"``
        and ``factor_dynamics="var1"``.
    ssm : StateSpaceModel or None
        Underlying :class:`~puremacro.state_space.StateSpaceModel` instance.
    """

    factors: pd.DataFrame
    filtered_factors: pd.DataFrame
    loadings: np.ndarray
    maturities: np.ndarray
    maturity_names: tuple[str, ...]
    factor_names: tuple[str, ...]
    yields: pd.DataFrame
    fitted_yields: pd.DataFrame
    residuals: pd.DataFrame
    lam: float
    lam2: float | None
    A: np.ndarray
    c: np.ndarray
    mu: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    a0: np.ndarray
    P0: np.ndarray
    P_last: np.ndarray
    loglik: float
    spectral_radius: float
    rmse: float
    rmse_by_maturity: pd.Series
    method: str
    factor_dynamics: str
    estimate_lambda: bool
    n_obs: int
    n_maturities: int
    converged: bool
    status: str
    var_result: Any = None
    ssm: StateSpaceModel | None = None

    def forecast(self, horizon: int) -> DNSForecastResult:
        """Forecast factors and yield curves ``1 .. horizon`` steps ahead."""
        return forecast_dns(self, horizon)

    def forecast_contrast(
        self, weights: pd.DataFrame, *, level: float = 0.90, observed: bool = True
    ) -> DNSForecastContrastResult:
        """Forecast a weighted sum over maturities and dates with its prediction interval."""
        return forecast_dns_contrast(self, weights, level=level, observed=observed)

    def to_dataframe(self, kind: str = "factors") -> pd.DataFrame:
        """Return tidy DataFrame view: ``'factors'``, ``'loadings'``, ``'fitted'``, ``'residuals'``, or ``'summary'``."""
        if kind == "factors":
            return self.factors.copy()
        if kind == "loadings":
            return pd.DataFrame(
                self.loadings.copy(),
                index=pd.Index(self.maturity_names, name="maturity"),
                columns=list(self.factor_names),
            )
        if kind == "fitted":
            return self.fitted_yields.copy()
        if kind == "residuals":
            return self.residuals.copy()
        if kind == "summary":
            return pd.DataFrame(
                {
                    "maturity": list(self.maturity_names),
                    "tau": self.maturities.copy(),
                    "rmse": self.rmse_by_maturity.to_numpy(dtype=float),
                    "meas_std": np.sqrt(np.maximum(np.diag(self.H), 0.0)),
                }
            )
        raise ValueError(
            f"kind must be 'factors', 'loadings', 'fitted', 'residuals', or 'summary'; got {kind!r}"
        )

    def summary(self) -> str:
        """Text summary of the fitted Dynamic Nelson-Siegel model."""
        model_label = "Svensson (4-factor)" if self.lam2 is not None else "Nelson-Siegel (3-factor)"
        lam_str = (
            f"lam1 = {self.lam:.6g}, lam2 = {self.lam2:.6g}"
            if self.lam2 is not None
            else f"lam = {self.lam:.6g}"
        )
        lines = [
            f"Dynamic {model_label} ({self.method}, dynamics = {self.factor_dynamics})",
            f"  observations (T) : {self.n_obs}   maturities (m) : {self.n_maturities}   {lam_str}",
            f"  status           : {self.status}   converged : {self.converged}",
            f"  spectral radius  : {self.spectral_radius:.6f}   RMSE : {self.rmse:.6g}   loglik : {self.loglik:.4f}",
            "  Transition A and intercept c:",
        ]
        for i, name in enumerate(self.factor_names):
            row_a = " ".join(f"{self.A[i, j]:8.4f}" for j in range(len(self.factor_names)))
            lines.append(f"    {name:<11} [{row_a}]  c = {self.c[i]:8.4f}  mu = {self.mu[i]:8.4f}")
        lines.append("  Maturity fit:")
        lines.append(f"    {'maturity':<12}{'tau':>8}{'RMSE':>12}{'meas_std':>12}")
        h_std = np.sqrt(np.maximum(np.diag(self.H), 0.0))
        for j, name in enumerate(self.maturity_names):
            lines.append(
                f"    {name:<12}{self.maturities[j]:>8g}"
                f"{float(self.rmse_by_maturity.iloc[j]):>12.6g}{float(h_std[j]):>12.6g}"
            )
        return "\n".join(lines)

    def plot(
        self,
        *,
        kind: str = "factors",
        date: Any = -1,
        ax: Any = None,
        show: bool = False,
    ) -> Any:
        """Plot extracted factors, fitted yield curve at ``date``, or loadings.

        Parameters
        ----------
        kind : {'factors', 'curve', 'loadings'}, default 'factors'
            Plot type.
        date : int or timestamp-like, default -1
            Observation position (int) or index label when ``kind='curve'``.
        ax : matplotlib Axes, optional
            Target axes; creates a new figure when omitted.
        show : bool, default False
            Call ``plt.show()`` when ``True``.
        """
        if kind not in ("factors", "curve", "loadings"):
            raise ValueError(f"kind must be 'factors', 'curve', or 'loadings'; got {kind!r}")
        fig, ax_use, given = _new_ax(ax)
        if kind == "factors":
            x_idx = self.factors.index
            for col in self.factors.columns:
                ax_use.plot(x_idx, self.factors[col].to_numpy(dtype=float), lw=1.3, label=str(col))
            ax_use.set_xlabel("date" if isinstance(x_idx, pd.DatetimeIndex) else "period")
            ax_use.set_ylabel("factor value")
            ax_use.set_title(f"DNS latent factors ({self.method})")
            ax_use.legend(frameon=False, fontsize=8)
        elif kind == "curve":
            if isinstance(date, (int, np.integer)) and not isinstance(date, (bool, np.bool_)):
                pos = int(date)
                obs_row = self.yields.iloc[pos].to_numpy(dtype=float)
                fit_row = self.fitted_yields.iloc[pos].to_numpy(dtype=float)
                label = str(self.yields.index[pos])
            else:
                if date not in self.yields.index:
                    raise ValueError(f"date {date!r} not found in yields index")
                obs_row = self.yields.loc[date].to_numpy(dtype=float)
                fit_row = self.fitted_yields.loc[date].to_numpy(dtype=float)
                label = str(date)
            order = np.argsort(self.maturities)
            taus = self.maturities[order]
            ax_use.scatter(taus, obs_row[order], color="0.2", s=22, label="observed")
            ax_use.plot(taus, fit_row[order], color="0.1", lw=1.5, label="fitted")
            ax_use.set_xlabel("maturity")
            ax_use.set_ylabel("yield")
            ax_use.set_title(f"Yield curve fit ({label})")
            ax_use.legend(frameon=False, fontsize=8)
        else:
            order = np.argsort(self.maturities)
            taus = self.maturities[order]
            for j, name in enumerate(self.factor_names):
                ax_use.plot(taus, self.loadings[order, j], lw=1.4, label=name)
            ax_use.set_xlabel("maturity")
            ax_use.set_ylabel("loading")
            ax_use.set_title(f"Factor loadings (lambda = {self.lam:.4g})")
            ax_use.legend(frameon=False, fontsize=8)
        return _finish(fig, ax_use, given, show)


# ---------------------------------------------------------------------------
# Internal estimation helpers
# ---------------------------------------------------------------------------


def _spectral_radius(A: np.ndarray) -> float:
    """Spectral radius of square matrix A, or NaN on failure."""
    try:
        eigs = np.linalg.eigvals(A)
        rho = float(np.max(np.abs(eigs)))
        return rho if np.isfinite(rho) else float("nan")
    except np.linalg.LinAlgError:
        return float("nan")


def _stationary_moments(
    A: np.ndarray, c: np.ndarray, Q: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Solve stationary (mu, P0) when rho(A) < _STATIONARITY_BOUND."""
    K = A.shape[0]
    rho = _spectral_radius(A)
    if not np.isfinite(rho) or rho >= _STATIONARITY_BOUND:
        return None, None
    try:
        P0 = solve_discrete_lyapunov(A, Q)
        P0 = 0.5 * (P0 + P0.T)
        if not np.isfinite(P0).all():
            return None, None
        eig_min = float(np.linalg.eigvalsh(P0).min())
        if eig_min <= 0.0:
            return None, None
        mu = np.linalg.solve(np.eye(K) - A, c)
        if not np.isfinite(mu).all():
            return None, None
        return mu, P0
    except (np.linalg.LinAlgError, ValueError):
        return None, None


def _fit_factor_dynamics_ols(
    factors: np.ndarray, factor_dynamics: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """Fit VAR(1) or per-factor AR(1) via puremacro.var.estimate.estimate_var."""
    K = factors.shape[1]
    if factor_dynamics == "var1":
        var_res = estimate_var(factors, p=1)
        A = np.asarray(var_res.A_list[0], dtype=np.float64)
        c = np.asarray(var_res.c, dtype=np.float64)
        Q = 0.5 * (np.asarray(var_res.Sigma, dtype=np.float64) + np.asarray(var_res.Sigma, dtype=np.float64).T)
        return A, c, Q, var_res
    A = np.zeros((K, K), dtype=np.float64)
    c = np.zeros(K, dtype=np.float64)
    Q = np.zeros((K, K), dtype=np.float64)
    for j in range(K):
        vj = estimate_var(factors[:, [j]], p=1)
        A[j, j] = float(vj.A_list[0][0, 0])
        c[j] = float(vj.c[0])
        Q[j, j] = float(vj.Sigma[0, 0])
    return A, c, Q, None


def _optimize_cs_lambda(
    y: np.ndarray, maturities: np.ndarray
) -> float:
    """1-D cross-sectional RSS minimization for initial Nelson-Siegel lambda."""
    lo = 0.05 / float(np.max(maturities))
    hi = 20.0 / float(np.min(maturities))

    def rss(log_lam: float) -> float:
        Z = nelson_siegel_loadings(maturities, float(np.exp(log_lam)))
        try:
            _check_factor_identification(Z)
        except ValueError:
            return np.inf
        f = np.linalg.lstsq(Z, y.T, rcond=None)[0].T
        diff = y - f @ Z.T
        return float(np.sum(diff * diff))

    res = minimize_scalar(rss, bounds=(float(np.log(lo)), float(np.log(hi))), method="bounded")
    return float(np.exp(res.x))


def _eval_stationary_ll(
    y: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    Q: np.ndarray,
    Z: np.ndarray,
    h: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, StateSpaceModel] | None:
    """Evaluate exact stationary Kalman log-likelihood using puremacro.state_space."""
    mu, P0 = _stationary_moments(A, c, Q)
    if mu is None or P0 is None:
        return None
    try:
        ssm = StateSpaceModel(T=A, Z=Z, Q=Q, H=np.diag(h), c=c)
        kf = kalman_filter(y, ssm, a0=mu, P0=P0)
        ll = float(kf["loglik"])
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite(ll):
        return None
    return ll, mu, P0, ssm


def _em_warm_start(
    y: np.ndarray,
    Z: np.ndarray,
    A_init: np.ndarray,
    c_init: np.ndarray,
    Q_init: np.ndarray,
    h_init: np.ndarray,
    ll_init: float,
    *,
    factor_dynamics: str,
    y_scale: float,
    max_em_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Run up to ``max_em_iter`` EM iterations via ``kalman_smoother``."""
    T_obs, K = y.shape[0], Z.shape[1]
    A_em = A_init.copy()
    c_em = c_init.copy()
    Q_em = Q_init.copy()
    h_em = h_init.copy()
    ll_em = ll_init

    for _ in range(max_em_iter):
        mu_em, P0_em = _stationary_moments(A_em, c_em, Q_em)
        if mu_em is None or P0_em is None:
            break
        try:
            ssm = StateSpaceModel(T=A_em, Z=Z, Q=Q_em, H=np.diag(h_em), c=c_em)
            sm = kalman_smoother(y, ssm, a0=mu_em, P0=P0_em)
        except (np.linalg.LinAlgError, ValueError):
            break

        a_sm = sm["a_smooth"]
        P_sm = sm["P_smooth"]
        P_filt = sm["P_filt"]
        P_pred = sm["P_pred"]

        S11 = np.sum(P_sm[1:], axis=0) + a_sm[1:].T @ a_sm[1:]
        S00 = np.sum(P_sm[:-1], axis=0) + a_sm[:-1].T @ a_sm[:-1]
        S10 = a_sm[1:].T @ a_sm[:-1]
        try:
            for t in range(T_obs - 1):
                Jt = np.linalg.solve(P_pred[t + 1], A_em @ P_filt[t]).T
                S10 += P_sm[t + 1] @ Jt.T
        except np.linalg.LinAlgError:
            break

        s0 = a_sm[:-1].sum(axis=0)
        s1 = a_sm[1:].sum(axis=0)
        try:
            if factor_dynamics == "var1":
                W = np.block([[S00, s0[:, None]], [s0[None, :], np.array([[float(T_obs - 1)]])]])
                M = np.column_stack([S10, s1])
                B = np.linalg.solve(W, M.T).T
                A_new = B[:, :K]
                c_new = B[:, K]
                Q_new = (S11 - B @ M.T) / float(T_obs - 1)
                Q_new = 0.5 * (Q_new + Q_new.T)
            else:
                A_new = np.zeros((K, K), dtype=np.float64)
                c_new = np.zeros(K, dtype=np.float64)
                Q_new = np.zeros((K, K), dtype=np.float64)
                for j in range(K):
                    Wj = np.array([[S00[j, j], s0[j]], [s0[j], float(T_obs - 1)]])
                    Mj = np.array([S10[j, j], s1[j]])
                    bj = np.linalg.solve(Wj, Mj)
                    A_new[j, j] = bj[0]
                    c_new[j] = bj[1]
                    Q_new[j, j] = max((S11[j, j] - float(bj @ Mj)) / float(T_obs - 1), 1e-12 * y_scale)
        except np.linalg.LinAlgError:
            break

        res_y = y - a_sm @ Z.T
        h_new = np.maximum(
            np.mean(res_y * res_y, axis=0) + np.einsum("ij,tjk,ik->i", Z, P_sm, Z) / float(T_obs),
            1e-12 * y_scale,
        )
        rho_new = _spectral_radius(A_new)
        if not np.isfinite(rho_new) or rho_new >= _BOUNDARY_RHO:
            break
        if float(np.linalg.eigvalsh(Q_new).min()) <= 1e-13 * y_scale:
            break
        evaluated = _eval_stationary_ll(y, A_new, c_new, Q_new, Z, h_new)
        if evaluated is None:
            break
        ll_new = evaluated[0]
        if ll_new > ll_em + 1e-4:
            A_em, c_em, Q_em, h_em, ll_em = A_new, c_new, Q_new, h_new, ll_new
        else:
            break

    return A_em, c_em, Q_em, h_em, ll_em


def _fit_two_step_core(
    y: np.ndarray,
    maturities: np.ndarray,
    lam: float,
    lam2: float | None,
    factor_dynamics: str,
    estimate_lam: bool,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Run Diebold-Li (2006) cross-sectional OLS + VAR(1)/AR(1)."""
    lam_use = lam
    if estimate_lam:
        if lam2 is not None:
            raise ValueError("estimate_lambda=True with method='two_step' is only supported for 3-factor DNS")
        lam_use = _optimize_cs_lambda(y, maturities)

    Z = _build_loadings(maturities, lam_use, lam2)
    _check_factor_identification(Z)
    f_ols = np.linalg.lstsq(Z, y.T, rcond=None)[0].T
    A, c, Q, var_res = _fit_factor_dynamics_ols(f_ols, factor_dynamics)
    resid = y - f_ols @ Z.T
    h_diag = np.var(resid, axis=0, ddof=0)
    H = np.diag(h_diag)
    return lam_use, Z, f_ols, A, c, Q, H, var_res


def _fit_kalman_ml(
    y: np.ndarray,
    maturities: np.ndarray,
    lam_init: float,
    lam2: float | None,
    factor_dynamics: str,
    estimate_lam: bool,
    maxiter: int,
) -> tuple[
    float,
    float | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    StateSpaceModel,
    bool,
    str,
]:
    """Run Diebold-Rudebusch-Aruoba (2006) Kalman ML optimization."""
    T_obs, m = y.shape
    y_scale = max(float(np.var(y)), 1e-12)

    def _init_at(lam_cand: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        Z_c = _build_loadings(maturities, lam_cand, lam2)
        K_c = Z_c.shape[1]
        _check_factor_identification(Z_c)
        f_c = np.linalg.lstsq(Z_c, y.T, rcond=None)[0].T
        A_c, c_c, Q_c, _ = _fit_factor_dynamics_ols(f_c, factor_dynamics)
        rho_c = _spectral_radius(A_c)
        if not np.isfinite(rho_c) or rho_c >= 0.995:
            scale_r = 0.985 / max(rho_c if np.isfinite(rho_c) else 1.0, 1.0)
            A_c = A_c * scale_r
            c_c = (np.eye(K_c) - A_c) @ f_c.mean(axis=0)
        q_floor = max(float(np.trace(Q_c)) / K_c, y_scale)
        Q_c = Q_c + 1e-12 * q_floor * np.eye(K_c)
        e_c = y - f_c @ Z_c.T
        h_c = np.maximum(np.var(e_c, axis=0, ddof=0), 1e-12 * y_scale)
        evaluated = _eval_stationary_ll(y, A_c, c_c, Q_c, Z_c, h_c)
        if evaluated is None:
            raise ValueError("unable to initialize stationary Kalman state-space model")
        return Z_c, f_c, A_c, c_c, Q_c, h_c, evaluated[0]

    lam0 = lam_init
    Z0, f0, A0, c0, Q0, h0, ll0 = _init_at(lam0)
    K = Z0.shape[1]

    if estimate_lam and lam2 is None:
        lam_cs = _optimize_cs_lambda(y, maturities)
        try:
            Zc, fc, Ac, cc, Qc, hc, llc = _init_at(lam_cs)
            if llc > ll0:
                lam0, Z0, f0, A0, c0, Q0, h0, ll0 = lam_cs, Zc, fc, Ac, cc, Qc, hc, llc
        except ValueError:
            pass

    A_em, c_em, Q_em, h_em, ll_em = _em_warm_start(
        y, Z0, A0, c0, Q0, h0, ll0, factor_dynamics=factor_dynamics, y_scale=y_scale
    )

    mu0 = np.linalg.solve(np.eye(K) - A_em, c_em)
    mu_scale = np.maximum(np.std(f0, axis=0), 1e-4 * np.sqrt(y_scale))
    f_scale = max(float(np.mean(np.std(f0, axis=0))), 1e-6)
    Q_chol = np.linalg.cholesky(Q_em + 1e-14 * (f_scale ** 2) * np.eye(K))
    q_scale = max(float(np.mean(np.diag(Q_chol))), 1e-6 * f_scale)
    tril_idx = np.tril_indices(K, k=-1)
    diag_idx = np.diag_indices(K)

    lo_lam = 0.01 / float(np.max(maturities))
    hi_lam = 50.0 / float(np.min(maturities))

    parts: list[np.ndarray] = [np.zeros(K)]
    bounds: list[tuple[float, float]] = [(-10.0, 10.0)] * K
    if factor_dynamics == "var1":
        parts.extend(
            [
                A_em.ravel(),
                np.log(np.maximum(np.diag(Q_chol), 1e-10 * f_scale)),
                Q_chol[tril_idx] / q_scale,
            ]
        )
        bounds.extend(
            [(-2.0, 2.0)] * (K * K)
            + [(float(np.log(1e-10 * f_scale)), float(np.log(1e3 * f_scale)))] * K
            + [(-20.0, 20.0)] * len(tril_idx[0])
        )
    else:
        a_diag = np.clip(np.diag(A_em) / _STATIONARITY_BOUND, -0.9999, 0.9999)
        parts.extend(
            [
                np.arctanh(a_diag),
                np.log(np.maximum(np.diag(Q_em), 1e-14 * (f_scale ** 2))),
            ]
        )
        bounds.extend(
            [(-8.0, 8.0)] * K
            + [(float(np.log(1e-16 * (f_scale ** 2))), float(np.log(1e4 * (f_scale ** 2))))] * K
        )
    parts.append(np.log(h_em))
    bounds.extend([(float(np.log(1e-12 * y_scale)), float(np.log(1e4 * y_scale)))] * m)
    lam_scale = min(1.0, max(float(np.sqrt(np.mean(h_em))) / f_scale, 1e-6))
    log_lam0 = float(np.log(lam0))
    log_lam2_0 = float(np.log(lam2)) if lam2 is not None else 0.0
    if estimate_lam:
        parts.append(np.array([0.0]))
        bounds.append(
            (
                (float(np.log(lo_lam)) - log_lam0) / lam_scale,
                (float(np.log(hi_lam)) - log_lam0) / lam_scale,
            )
        )
        if lam2 is not None:
            parts.append(np.array([0.0]))
            bounds.append(
                (
                    (float(np.log(lo_lam)) - log_lam2_0) / lam_scale,
                    (float(np.log(hi_lam)) - log_lam2_0) / lam_scale,
                )
            )
    x_init = np.concatenate(parts)

    def _unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float | None]:
        pos = 0
        mu_v = mu0 + mu_scale * theta[pos : pos + K]
        pos += K
        if factor_dynamics == "var1":
            A_v = theta[pos : pos + K * K].reshape(K, K)
            pos += K * K
            L_v = np.zeros((K, K), dtype=np.float64)
            L_v[diag_idx] = np.exp(theta[pos : pos + K])
            pos += K
            n_tril = len(tril_idx[0])
            L_v[tril_idx] = theta[pos : pos + n_tril] * q_scale
            pos += n_tril
            Q_v = L_v @ L_v.T
        else:
            A_v = np.diag(_STATIONARITY_BOUND * np.tanh(theta[pos : pos + K]))
            pos += K
            Q_v = np.diag(np.exp(theta[pos : pos + K]))
            pos += K
        h_v = np.exp(theta[pos : pos + m])
        pos += m
        if estimate_lam:
            lam_v = float(np.exp(log_lam0 + lam_scale * theta[pos]))
            pos += 1
            lam2_v = float(np.exp(log_lam2_0 + lam_scale * theta[pos])) if lam2 is not None else None
        else:
            lam_v = lam0
            lam2_v = lam2
        return mu_v, A_v, Q_v, h_v, lam_v, lam2_v

    scale_ll = float(T_obs * m)

    def _neg_mean_ll(theta: np.ndarray) -> float:
        mu_v, A_v, Q_v, h_v, lam_v, lam2_v = _unpack(theta)
        rho_v = _spectral_radius(A_v)
        if not np.isfinite(rho_v) or rho_v >= _STATIONARITY_BOUND:
            excess = (rho_v - _STATIONARITY_BOUND) if np.isfinite(rho_v) else 10.0
            return 1e8 + 1e4 * (excess ** 2)
        Z_v = Z0
        if estimate_lam:
            Z_v = _build_loadings(maturities, lam_v, lam2_v)
            try:
                _check_factor_identification(Z_v)
            except ValueError:
                return 1e8 + 1e4
        c_v = (np.eye(K) - A_v) @ mu_v
        evaluated = _eval_stationary_ll(y, A_v, c_v, Q_v, Z_v, h_v)
        if evaluated is None:
            return 1e8
        return -evaluated[0] / scale_ll

    opt = minimize(
        _neg_mean_ll,
        x_init,
        method="L-BFGS-B",
        jac="3-point",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-9, "gtol": 1e-5},
    )

    mu_f, A_f, Q_f, h_f, lam_f, lam2_f = _unpack(opt.x)
    c_f = (np.eye(K) - A_f) @ mu_f
    Z_f = _build_loadings(maturities, lam_f, lam2_f)
    try:
        _check_factor_identification(Z_f)
    except ValueError:
        eval_f = None
    else:
        eval_f = _eval_stationary_ll(y, A_f, c_f, Q_f, Z_f, h_f)
    converged = bool(opt.success and eval_f is not None)

    if eval_f is None or eval_f[0] < ll_em:
        # Retain strictly better EM solution if line search exited early, while
        # reporting convergence honestly from optimizer flag when optimization stalled.
        if eval_f is None:
            A_f, c_f, Q_f, h_f, lam_f, lam2_f = A_em, c_em, Q_em, h_em, lam0, lam2
            Z_f = Z0
            eval_f = _eval_stationary_ll(y, A_f, c_f, Q_f, Z_f, h_f)
            assert eval_f is not None
        elif eval_f[0] < ll_em - 1e-6:
            A_f, c_f, Q_f, h_f, lam_f, lam2_f = A_em, c_em, Q_em, h_em, lam0, lam2
            Z_f = Z0
            eval_f = _eval_stationary_ll(y, A_f, c_f, Q_f, Z_f, h_f)
            assert eval_f is not None

    ll_f, a0_f, P0_f, ssm_f = eval_f
    sm = kalman_smoother(y, ssm_f, a0=a0_f, P0=P0_f)
    f_smooth = np.asarray(sm["a_smooth"], dtype=np.float64)
    f_filt = np.asarray(sm["a_filt"], dtype=np.float64)
    P_last = np.asarray(sm["P_filt"][-1], dtype=np.float64)
    P_last = 0.5 * (P_last + P_last.T)

    rho_f = _spectral_radius(A_f)
    if not converged:
        status = "not_converged"
    elif not np.isfinite(rho_f) or rho_f >= 1.0:
        status = "nonstationary_factors"
    elif rho_f >= _BOUNDARY_RHO:
        status = "boundary_stationarity"
    else:
        status = "ok"

    return (
        lam_f,
        lam2_f,
        Z_f,
        f_smooth,
        f_filt,
        A_f,
        c_f,
        a0_f,
        Q_f,
        np.diag(h_f),
        P0_f,
        P_last,
        ll_f,
        ssm_f,
        converged,
        status,
    )


# ---------------------------------------------------------------------------
# Public estimation and forecasting entry points
# ---------------------------------------------------------------------------


def fit_dns(
    yields: pd.DataFrame | np.ndarray,
    maturities: Sequence[float] | np.ndarray | pd.Index | pd.Series,
    *,
    lam: float = _DEFAULT_LAMBDA,
    method: str = "two_step",
    factor_dynamics: str = "var1",
    lam2: float | None = None,
    estimate_lambda: bool | None = None,
    maxiter: int = 200,
) -> DNSResult:
    """Fit a Dynamic Nelson-Siegel (or Svensson) yield-curve model.

    Parameters
    ----------
    yields : DataFrame or 2-D ndarray, shape (T, m)
        Observed zero-coupon yields across ``m`` maturities. Must contain only
        finite real values (rows are never dropped silently).
    maturities : sequence of float, ndarray, Index, or Series
        Distinct strictly positive maturities of length ``m`` matching the
        columns of ``yields``.
    lam : float, default 0.0609
        Exponential decay rate :math:`\\lambda > 0` (initial value when
        ``estimate_lambda=True``).
    method : {'two_step', 'kalman'}, default 'two_step'
        ``'two_step'`` estimates cross-sectional OLS factors period-by-period
        at fixed ``lam`` followed by VAR(1)/AR(1) factor dynamics via
        :func:`puremacro.var.estimate.estimate_var` (Diebold & Li 2006).
        ``'kalman'`` estimates the joint state-space model by Gaussian maximum
        likelihood using :func:`puremacro.state_space.kalman_filter`
        (Diebold, Rudebusch & Aruoba 2006).
    factor_dynamics : {'var1', 'ar1'}, default 'var1'
        Unrestricted ``VAR(1)`` transition or independent per-factor ``AR(1)``.
    lam2 : float, optional
        Optional second decay rate :math:`\\lambda_2 > 0` for a 4-factor
        Dynamic Nelson-Siegel-Svensson model. Must differ from ``lam``.
    estimate_lambda : bool, optional
        Whether to estimate :math:`\\lambda` jointly. Defaults to ``False``
        for ``method='two_step'`` and ``True`` for ``method='kalman'``.
    maxiter : int, default 200
        Maximum L-BFGS-B iterations when ``method='kalman'``.

    Returns
    -------
    DNSResult
        Frozen dataclass containing extracted factors, loadings, state-space
        transition/covariance matrices, diagnostics, and presentation methods.

    Raises
    ------
    ValueError
        If the maturity schedule and decay rates make the factor loading
        matrix too ill-conditioned for reliable covariance calculations.

    References
    ----------
    Diebold, F.X. and Li, C. (2006). Journal of Econometrics 130(2), 337-364.
    Diebold, F.X., Rudebusch, G.D. and Aruoba, S.B. (2006). Journal of
        Econometrics 131(1-2), 309-338.
    """
    if method not in ("two_step", "kalman"):
        raise ValueError(f"method must be 'two_step' or 'kalman'; got {method!r}")
    if factor_dynamics not in ("var1", "ar1"):
        raise ValueError(f"factor_dynamics must be 'var1' or 'ar1'; got {factor_dynamics!r}")
    if estimate_lambda is not None and not isinstance(estimate_lambda, (bool, np.bool_)):
        raise ValueError(f"estimate_lambda must be a bool or None; got {estimate_lambda!r}")
    maxiter_int = _validate_positive_int(maxiter, "maxiter", minimum=1)

    taus = _validate_maturities(maturities, require_distinct=True)
    lam_val = _validate_positive_scalar(lam, "lam")
    lam2_val: float | None = None
    if lam2 is not None:
        lam2_val = _validate_positive_scalar(lam2, "lam2")
        if abs(lam_val - lam2_val) <= 1e-8 * max(lam_val, lam2_val):
            raise ValueError("lam and lam2 must be distinct for Svensson identification")

    n_factors = 4 if lam2_val is not None else 3
    min_obs = (n_factors + 3) if factor_dynamics == "var1" else 4
    y_df = _validate_yields(yields, taus, min_maturities=n_factors, min_obs=min_obs)
    y = y_df.to_numpy(dtype=np.float64)
    T_obs, m = y.shape
    y_scale = max(float(np.var(y)), 1e-12)
    f_names = _factor_names(lam2_val)
    m_names = tuple(str(c) for c in y_df.columns)

    est_lam = (method == "kalman") if estimate_lambda is None else bool(estimate_lambda)

    if method == "two_step":
        lam_out, Z_out, f_arr, A_out, c_out, Q_out, H_out, var_res = _fit_two_step_core(
            y, taus, lam_val, lam2_val, factor_dynamics, est_lam
        )
        lam2_out = lam2_val
        f_filt_arr = f_arr
        rho = _spectral_radius(A_out)
        mu_opt, P0_opt = _stationary_moments(A_out, c_out, Q_out)
        h_diag = np.diag(H_out)
        q_scale = max(float(np.trace(Q_out)) / n_factors, y_scale)
        non_degenerate = (
            float(np.min(h_diag)) > 1e-12 * y_scale
            and float(np.linalg.eigvalsh(Q_out).min()) > 1e-12 * q_scale
        )
        ssm_out: StateSpaceModel | None = None
        if mu_opt is not None and P0_opt is not None:
            a0_out = mu_opt
            P0_out = P0_opt
            mu_out = mu_opt
            if non_degenerate:
                ssm_model = StateSpaceModel(T=A_out, Z=Z_out, Q=Q_out, H=H_out, c=c_out)
                kf = kalman_filter(y, ssm_model, a0=a0_out, P0=P0_out)
                ssm_out = ssm_model
                loglik_out = float(kf["loglik"])
            else:
                loglik_out = float("nan")
        else:
            a0_out = f_arr[0].copy()
            P0_out = np.eye(n_factors, dtype=np.float64) * max(y_scale, 1.0)
            mu_out = np.full(n_factors, np.nan, dtype=np.float64)
            loglik_out = float("nan")
        P_last_out = np.zeros((n_factors, n_factors), dtype=np.float64)
        converged = True
        status = "ok" if (np.isfinite(rho) and rho < 1.0) else "nonstationary_factors"
    else:
        (
            lam_out,
            lam2_out,
            Z_out,
            f_arr,
            f_filt_arr,
            A_out,
            c_out,
            mu_out,
            Q_out,
            H_out,
            P0_out,
            P_last_out,
            loglik_out,
            ssm_out,
            converged,
            status,
        ) = _fit_kalman_ml(
            y, taus, lam_val, lam2_val, factor_dynamics, est_lam, maxiter_int
        )
        a0_out = mu_out
        rho = _spectral_radius(A_out)
        var_res = None

    factors_df = pd.DataFrame(f_arr.copy(), index=y_df.index.copy(), columns=list(f_names))
    filt_df = pd.DataFrame(f_filt_arr.copy(), index=y_df.index.copy(), columns=list(f_names))
    fitted_arr = f_arr @ Z_out.T
    resid_arr = y - fitted_arr
    fitted_df = pd.DataFrame(fitted_arr, index=y_df.index.copy(), columns=list(m_names))
    resid_df = pd.DataFrame(resid_arr, index=y_df.index.copy(), columns=list(m_names))
    rmse_overall = float(np.sqrt(np.mean(resid_arr * resid_arr)))
    rmse_mat = pd.Series(
        np.sqrt(np.mean(resid_arr * resid_arr, axis=0)),
        index=pd.Index(m_names, name="maturity"),
        name="rmse",
    )

    return DNSResult(
        factors=factors_df,
        filtered_factors=filt_df,
        loadings=_freeze_array(Z_out),
        maturities=_freeze_array(taus),
        maturity_names=m_names,
        factor_names=f_names,
        yields=y_df.copy(),
        fitted_yields=fitted_df,
        residuals=resid_df,
        lam=float(lam_out),
        lam2=float(lam2_out) if lam2_out is not None else None,
        A=_freeze_array(A_out),
        c=_freeze_array(c_out),
        mu=_freeze_array(mu_out),
        Q=_freeze_array(Q_out),
        H=_freeze_array(H_out),
        a0=_freeze_array(a0_out),
        P0=_freeze_array(P0_out),
        P_last=_freeze_array(P_last_out),
        loglik=float(loglik_out),
        spectral_radius=float(rho),
        rmse=rmse_overall,
        rmse_by_maturity=rmse_mat,
        method=method,
        factor_dynamics=factor_dynamics,
        estimate_lambda=est_lam,
        n_obs=T_obs,
        n_maturities=m,
        converged=converged,
        status=status,
        var_result=var_res,
        ssm=ssm_out,
    )


def forecast_dns(res: DNSResult, horizon: int) -> DNSForecastResult:
    """Iterate the fitted factor VAR(1)/AR(1) and map to yield-curve forecasts.

    Computes multi-step factor forecasts :math:`\\hat{f}_{T+h|T} = c + A \\hat{f}_{T+h-1|T}`
    initialized from the end-of-sample factor vector ``res.factors.iloc[-1]``
    (which equals the terminal filtered state in Kalman mode), and maps them to
    yields via :math:`\\hat{y}_{T+h|T} = \\Lambda(\\hat{\\lambda}) \\hat{f}_{T+h|T}`.

    Parameters
    ----------
    res : DNSResult
        Fitted Dynamic Nelson-Siegel / Svensson model from :func:`fit_dns`.
    horizon : int
        Positive integer forecast horizon ``H >= 1``.

    Returns
    -------
    DNSForecastResult
        Forecasted yields, factors, factor covariances, and yield standard deviations.
    """
    if not isinstance(res, DNSResult):
        raise ValueError(f"res must be a DNSResult instance; got {type(res).__name__}")
    h_max = _validate_positive_int(horizon, "horizon", minimum=1)
    _check_factor_identification(res.loadings)

    K = len(res.factor_names)
    m = len(res.maturity_names)
    Z = np.asarray(res.loadings, dtype=np.float64)
    A = np.asarray(res.A, dtype=np.float64)
    c = np.asarray(res.c, dtype=np.float64)
    Q = np.asarray(res.Q, dtype=np.float64)
    H_mat = np.asarray(res.H, dtype=np.float64)

    f_curr = res.factors.iloc[-1].to_numpy(dtype=np.float64).copy()
    P_curr = np.asarray(res.P_last, dtype=np.float64).copy()

    f_fore = np.empty((h_max, K), dtype=np.float64)
    P_fore = np.empty((h_max, K, K), dtype=np.float64)
    y_fore = np.empty((h_max, m), dtype=np.float64)
    y_std = np.empty((h_max, m), dtype=np.float64)

    for step in range(h_max):
        f_curr = c + A @ f_curr
        P_curr = A @ P_curr @ A.T + Q
        P_curr = 0.5 * (P_curr + P_curr.T)
        y_curr = Z @ f_curr
        cov_y = Z @ P_curr @ Z.T + H_mat
        f_fore[step] = f_curr
        P_fore[step] = P_curr
        y_fore[step] = y_curr
        y_std[step] = np.sqrt(np.maximum(np.diag(cov_y), 0.0))

    h_idx = pd.RangeIndex(1, h_max + 1, name="horizon")
    return DNSForecastResult(
        yields=pd.DataFrame(y_fore, index=h_idx, columns=list(res.maturity_names)),
        factors=pd.DataFrame(f_fore, index=h_idx, columns=list(res.factor_names)),
        factor_cov=_freeze_array(P_fore),
        yield_std=pd.DataFrame(y_std, index=h_idx, columns=list(res.maturity_names)),
        horizon=h_max,
        maturities=_freeze_array(res.maturities),
        lam=res.lam,
        lam2=res.lam2,
        method=res.method,
        factor_dynamics=res.factor_dynamics,
        status=res.status,
    )


def forecast_dns_contrast(
    res: DNSResult, weights: pd.DataFrame, *, level: float = 0.90, observed: bool = True
) -> DNSForecastContrastResult:
    """Forecast the sum of future yields times their signed weights.

    Rows of ``weights`` are distinct, one-based integer forecast horizons and
    columns are maturity labels from the fitted panel. Omitted dates and
    maturities have weight zero. Weights need not sum to one. Set
    ``observed=False`` for the latent curve. The central Gaussian prediction
    interval conditions on the estimated parameters. Two-step fits also treat
    the terminal cross-sectional factor estimate as known.

    Shared factor innovations induce dependence across maturities and dates.
    The backward recursion aggregates exposure to each innovation before
    computing its variance, without constructing a joint yield covariance.
    """
    if not isinstance(res, DNSResult):
        raise ValueError("res must be a DNSResult")
    if not isinstance(observed, (bool, np.bool_)):
        raise ValueError("observed must be a boolean")
    level = _validate_positive_scalar(level, "level")
    if level >= 1:
        raise ValueError("level must lie strictly between zero and one")
    if not isinstance(weights, pd.DataFrame) or weights.empty:
        raise ValueError("weights must be a non-empty DataFrame")
    labels = pd.Index([str(c) for c in weights.columns])
    if not weights.index.is_unique or not labels.is_unique:
        raise ValueError("weights must have unique horizons and maturity labels")
    horizons = [_validate_positive_int(h, "horizon") for h in weights.index]
    if not labels.isin(res.maturity_names).all():
        raise ValueError(f"unknown maturity in weights; expected labels from {res.maturity_names}")
    if any(dtype.kind not in "iuf" for dtype in weights.dtypes):
        raise ValueError("weights must be real numeric values")
    values = weights.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("weights must be finite")
    _check_factor_identification(res.loadings)

    # Integrate out each gap between successive requested dates. A block of
    # length d maps f to B f + b + u, where Var(u) = V. Doubling gives the
    # same transition for 2d even when I - A is singular.
    rows = sorted(np.flatnonzero(values.any(axis=1)).tolist(), key=horizons.__getitem__)
    previous = [0] + [horizons[i] for i in rows[:-1]]
    gaps = [horizons[i] - start for i, start in zip(rows, previous)]
    blocks = [(res.A, res.c, res.Q)]
    for _ in range(1, max(gaps, default=0).bit_length()):
        B, b, V = blocks[-1]
        blocks.append((B @ B, b + B @ b, V + B @ V @ B.T))

    columns = pd.Index(res.maturity_names).get_indexer(labels)
    factor_weights = values @ res.loadings[columns]
    measurement_variance = 0.0
    if observed:
        noise = res.H[np.ix_(columns, columns)]
        measurement_variance = float(np.sum((values @ noise) * values))
    exposure = np.zeros(len(res.factor_names))
    mean = innovation_variance = 0.0
    for row, gap in zip(reversed(rows), reversed(gaps)):
        exposure += factor_weights[row]
        for power in range(gap.bit_length()):
            if gap & (1 << power):
                B, b, V = blocks[power]
                mean += float(exposure @ b)
                innovation_variance += float(exposure @ V @ exposure)
                exposure = B.T @ exposure
    mean += float(exposure @ res.filtered_factors.iloc[-1].to_numpy())
    initial_variance = float(exposure @ res.P_last @ exposure)
    if not np.isfinite([mean, innovation_variance, measurement_variance, initial_variance]).all():
        raise ValueError("forecast contrast exceeds the numerical range of the fitted dynamics")
    # Fitted covariance matrices can be singular. Remove negative roundoff.
    initial_variance = max(0.0, initial_variance)
    innovation_variance = max(0.0, innovation_variance)
    measurement_variance = max(0.0, measurement_variance)
    std = float(np.sqrt(initial_variance + innovation_variance + measurement_variance))
    radius = float(np.sqrt(2.0) * erfinv(level) * std)
    if not np.isfinite([mean - radius, mean + radius]).all():
        raise ValueError("forecast interval exceeds the numerical range")
    return DNSForecastContrastResult(
        mean=mean, std=std, lower=mean - radius, upper=mean + radius, level=level,
        initial_state_variance=initial_variance, innovation_variance=innovation_variance,
        measurement_variance=measurement_variance, observed=bool(observed), status=res.status,
    )
