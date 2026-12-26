r"""Unified Differentiable Model Protocol & Adapters for PureMacro v6.0.0.

Provides standard polymorphic abstractions (`DifferentiableModel` and
`StateSpaceProtocol`) across all macroeconomic model families:
1. Linear & Perturbation DSGE (`LinearModel`, `PrunedDSGESolution`)
2. Heterogeneous-Agent Sequence-Space DAGs (`BlockDAG`, `HANKModel`)
3. Mixed-Frequency Dynamic Factor Models (`DynamicFactorModel`, `KalmanDFMResult`)
4. Structural Vector Autoregressions (`VarEstimateResult`)
5. Multi-Sector Exact Hat-Algebra Trade (`CaliendoParroModel`)
6. Dynamic Spatial Migration & Geography (`DynamicSpatialHatModel`)

Canonical Method Signatures:
---------------------------
- `.impulse_response(shock, horizon=20, size=1.0, **kwargs) -> pd.DataFrame`
- `.simulate(periods=200, shocks=None, seed=0, **kwargs) -> pd.DataFrame`
- `.loglik_and_grad(params=None, data=None, **kwargs) -> tuple[float, np.ndarray]`
- `.counterfactual(scenario, **kwargs) -> Any`
- `.to_interactive_html(result_or_df=None, title=..., **kwargs) -> str`

Native first-order DSGE scores use the Kalman sensitivity recursion; structural
state-space derivatives may use finite differences. BlockDAG scores centrally
difference the native Whittle likelihood, conditional on a supplied steady state.
Other adapters delegate supported native operations and reject unsupported ones.
Passing model=None explicitly selects a synthetic DualArray demonstration.
"""
from __future__ import annotations

import math
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

import numpy as np
import pandas as pd
import scipy.linalg

from puremacro._autodiff import DualArray, seed_dual_vector, value_and_grad
from puremacro.reports import result_to_interactive_html

__all__ = [
    "DifferentiableModel",
    "StateSpaceProtocol",
    "DSGEDifferentiableAdapter",
    "DynamicModelDifferentiableAdapter",
    "HANKDAGDifferentiableAdapter",
    "DFMDifferentiableAdapter",
    "SVARDifferentiableAdapter",
    "TradeDifferentiableAdapter",
    "SpatialDifferentiableAdapter",
    "wrap_differentiable_model",
]


# ===========================================================================
# 1. Protocols
# ===========================================================================

@runtime_checkable
class DifferentiableModel(Protocol):
    """Unified structural macroeconomic model interface."""

    def impulse_response(
        self,
        shock: Union[str, int],
        horizon: int = 20,
        size: float = 1.0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute structural impulse response functions."""
        ...

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Simulate stochastic or counterfactual model trajectories."""
        ...

    def loglik_and_grad(
        self,
        params: Optional[Union[np.ndarray, Mapping[str, float]]] = None,
        data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> Tuple[float, np.ndarray]:
        """Evaluate the native likelihood and score using the adapter's documented method."""
        ...

    def counterfactual(
        self,
        scenario: Any,
        **kwargs: Any,
    ) -> Any:
        """Evaluate policy, structural, or institutional counterfactual scenarios."""
        ...

    def to_interactive_html(
        self,
        result_or_df: Any = None,
        title: str = "PureMacro Interactive Explorer",
        **kwargs: Any,
    ) -> str:
        """Render a self-contained HTML5 + SVG interactive visualization."""
        ...


@runtime_checkable
class StateSpaceProtocol(Protocol):
    """Linear Gaussian state-space system interface."""

    T: np.ndarray
    Z: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    R: Optional[np.ndarray]
    c: Optional[np.ndarray]
    d: Optional[np.ndarray]

    def filter(self, y: np.ndarray, **kwargs: Any) -> Any:
        """Execute Kalman filtering."""
        ...

    def smooth(self, y: np.ndarray, **kwargs: Any) -> Any:
        """Execute Kalman RTS smoothing."""
        ...


# ===========================================================================
# 2. Base Adapter
# ===========================================================================

class BaseDifferentiableAdapter:
    """Base class providing default implementations for DifferentiableModel adapters."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.demonstration = model is None
        if self.demonstration:
            warnings.warn("model=None selects a synthetic demonstration, not a fitted economic model", UserWarning, stacklevel=3)

    def _native(self, method: str, **kwargs: Any) -> Any:
        operation = getattr(self.model, method, None)
        if not callable(operation):
            raise NotImplementedError(f"Native model does not implement {method}")
        return operation(**kwargs)

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Simulate model trajectories."""
        raise NotImplementedError

    def to_interactive_html(
        self,
        result_or_df: Any = None,
        title: str = "PureMacro Interactive Explorer",
        **kwargs: Any,
    ) -> str:
        """Render self-contained HTML5 + inline SVG representation."""
        if result_or_df is None:
            result_or_df = self.simulate(periods=min(100, max(20, kwargs.pop("periods", 60))))
        return result_to_interactive_html(result_or_df, title=title, **kwargs)


# ===========================================================================
# 3. Domain Adapters
# ===========================================================================

class DSGEDifferentiableAdapter(BaseDifferentiableAdapter):
    """Unified adapter for Linear and Perturbation DSGE models."""

    def __init__(
        self,
        model: Any,
        param_names: Optional[Sequence[str]] = None,
        default_params: Optional[np.ndarray] = None,
        default_data: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(model)
        self.shocks = getattr(model, "shocks", ("eps",))
        self.variables = getattr(model, "variables", ("y",))
        self._param_names = tuple(param_names) if param_names is not None else ("rho", "sigma_eps", "sigma_meas")
        self._default_params = (
            np.asarray(default_params, dtype=float)
            if default_params is not None
            else np.array([0.75, 0.10, 0.05], dtype=float)
        )
        self._default_data = (
            np.asarray(default_data, dtype=float)
            if default_data is not None
            else None
        )
        if model is not None:
            from puremacro.state_space import StateSpaceModel
            calibration = dict(getattr(model, "_params", None) or {})
            if isinstance(model, StateSpaceModel):
                calibration = {"rho": float(model.T[0, 0]), "sigma_eps": float(np.sqrt(model.Q[0, 0])),
                               "sigma_meas": float(np.sqrt(model.H[0, 0]))}
            self._param_names = tuple(param_names) if param_names is not None else tuple(calibration)
            if default_params is None:
                self._default_params = np.array([calibration.get(k, np.nan) for k in self._param_names])

    def impulse_response(
        self,
        shock: Union[str, int],
        horizon: int = 20,
        size: float = 1.0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        shock_name = (
            self.shocks[shock]
            if isinstance(shock, (int, np.integer)) and 0 <= shock < len(self.shocks)
            else str(shock)
        )
        from puremacro.state_space import StateSpaceModel
        if isinstance(self.model, StateSpaceModel):
            from puremacro.core._native_likelihoods import state_space_paths
            index = int(shock) if isinstance(shock, (int, np.integer)) else (0 if shock == "eps" else -1)
            result = state_space_paths(self.model, horizon + 1, impulse=index, size=size)
            result.index.name = "h"
            return result
        if hasattr(self.model, "irf"):
            df = self.model.irf(shock=shock_name, horizon=horizon, size=size)
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            df.index.name = "h"
            return df
        if self.model is not None:
            raise NotImplementedError("Native model does not implement irf; no demonstration fallback is used")
        # Synthetic demonstration, selected explicitly with model=None.
        periods = horizon + 1
        paths = np.zeros((periods, len(self.variables)))
        paths[0, 0] = size
        rho = self._default_params[0] if len(self._default_params) > 0 else 0.7
        for t in range(1, periods):
            paths[t, 0] = rho * paths[t - 1, 0]
        df = pd.DataFrame(paths, index=pd.RangeIndex(0, periods, name="h"), columns=list(self.variables))
        return df

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        from puremacro.state_space import StateSpaceModel
        if isinstance(self.model, StateSpaceModel):
            from puremacro.core._native_likelihoods import state_space_paths
            return state_space_paths(self.model, periods, shocks=shocks, seed=seed, **kwargs)
        if hasattr(self.model, "simulate"):
            res = self.model.simulate(periods=periods, shocks=shocks, seed=seed, **kwargs)
            return res if isinstance(res, pd.DataFrame) else pd.DataFrame(res)
        if self.model is not None:
            raise NotImplementedError("Native model does not implement simulate; no demonstration fallback is used")
        rng = np.random.default_rng(seed)
        n_vars = len(self.variables)
        n_shocks = len(self.shocks)
        if shocks is None:
            shocks = rng.standard_normal((periods, n_shocks))
        sim = np.zeros((periods, n_vars))
        rho = self._default_params[0]
        sig = self._default_params[1] if len(self._default_params) > 1 else 0.1
        for t in range(1, periods):
            sim[t, 0] = rho * sim[t - 1, 0] + sig * shocks[t, 0]
            for j in range(1, n_vars):
                sim[t, j] = 0.5 * sim[t, 0] + 0.1 * shocks[t, min(j, n_shocks - 1)]
        df = pd.DataFrame(sim, index=pd.RangeIndex(0, periods, name="t"), columns=list(self.variables))
        return df

    def counterfactual(
        self,
        scenario: Any,
        **kwargs: Any,
    ) -> Any:
        if hasattr(self.model, "counterfactual"):
            return self.model.counterfactual(scenario, **kwargs)
        if self.model is not None and isinstance(scenario, Mapping) and "param_override" in scenario:
            from puremacro.dsge.build import LinearModel
            from puremacro.dsge._gradients import _re_solve_model
            if not isinstance(self.model, LinearModel):
                raise NotImplementedError("Parameter counterfactual requires a first-order LinearModel")
            calibration = dict(self.model._params or {})
            overrides = dict(scenario["param_override"])
            if set(overrides) - set(calibration):
                raise ValueError("Unknown structural parameter in param_override")
            calibration.update(overrides)
            changed = _re_solve_model(self.model, calibration)
            paths = scenario.get("shock_sequence")
            if not isinstance(paths, Mapping) or not paths or set(paths) - set(self.shocks):
                raise ValueError("shock_sequence must map declared shocks to paths")
            lengths = {len(v) for v in paths.values()}
            if len(lengths) != 1:
                raise ValueError("shock_sequence paths must have equal lengths")
            periods = lengths.pop()
            innovations = np.column_stack([paths.get(k, np.zeros(periods)) for k in self.shocks])
            return changed.simulate(periods=periods, shocks=innovations, **kwargs)
        if isinstance(scenario, Mapping) and "shocks" in scenario:
            return self.simulate(shocks=scenario["shocks"], periods=len(scenario["shocks"]), **kwargs)
        if self.model is not None:
            raise NotImplementedError("Supply a shocks scenario or a native counterfactual implementation")
        return self.simulate(periods=50, **kwargs)

    def loglik_and_grad(
        self,
        params: Optional[Union[np.ndarray, Mapping[str, float]]] = None,
        data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> Tuple[float, np.ndarray]:
        if self.model is not None:
            from puremacro.core._native_likelihoods import dsge_score, parameter_vector
            theta_native = parameter_vector(params, self._param_names, self._default_params)
            return dsge_score(self.model, self._param_names, theta_native,
                              self._default_data if data is None else data,
                              observables=kwargs.pop("observables", None), **kwargs)
        if params is None:
            theta = self._default_params.copy()
        elif isinstance(params, Mapping):
            theta = np.array([float(params.get(k, self._default_params[i])) for i, k in enumerate(self._param_names)])
        else:
            theta = np.asarray(params, dtype=float).ravel()

        if data is None:
            if self._default_data is not None:
                y = self._default_data
            else:
                y = self.simulate(periods=100, seed=42).to_numpy()[:, 0]
        elif isinstance(data, pd.DataFrame):
            y = data.to_numpy()
        else:
            y = np.asarray(data, dtype=float)

        y_vec = y[:, 0] if y.ndim == 2 else y.ravel()

        def _loglik_fn(p: Any) -> Any:
            # Linear-Gaussian state space likelihood evaluated via DualArray
            # x_t = rho * x_{t-1} + eps_t, eps_t ~ N(0, sig_e^2)
            # y_t = x_t + eta_t, eta_t ~ N(0, sig_m^2)
            rho = p[0]
            sig_e = np.abs(p[1]) + 1e-4
            sig_m = np.abs(p[2]) + 1e-4 if len(p) > 2 else 0.05
            Q = sig_e ** 2
            H = sig_m ** 2

            # Initial stationary state
            P = Q / (1.0 - rho ** 2 + 1e-6)
            a = 0.0 * rho
            total_ll = 0.0 * rho
            log2pi = math.log(2.0 * math.pi)

            for t_idx in range(len(y_vec)):
                yt = y_vec[t_idx]
                # Prediction
                a_pred = rho * a
                P_pred = rho * P * rho + Q
                # Innovation
                v = yt - a_pred
                F = P_pred + H
                total_ll = total_ll - 0.5 * (log2pi + np.log(F) + (v * v) / F)
                # Update
                K = P_pred / F
                a = a_pred + K * v
                P = P_pred - K * P_pred
            return total_ll

        val, grad = value_and_grad(_loglik_fn, theta)
        return float(val), np.asarray(grad, dtype=float)


class HANKDAGDifferentiableAdapter(BaseDifferentiableAdapter):
    """Unified adapter for Heterogeneous-Agent Sequence-Space DAG models."""

    def __init__(
        self,
        model: Any,
        steady_state: Optional[Mapping[str, float]] = None,
        params: Optional[Mapping[str, float]] = None,
        param_names: Optional[Sequence[str]] = None,
        default_params: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(model)
        self.steady_state = steady_state or {}
        self.params = params or {}
        self.exogenous = getattr(model, "exogenous", ("r", "Z"))
        self.unknowns = getattr(model, "unknowns", ("Y",))
        self.targets = getattr(model, "targets", ("C",))
        self._param_names = tuple(param_names) if param_names is not None else ("beta", "sigma_inv", "rho_z")
        self._default_params = (
            np.asarray(default_params, dtype=float)
            if default_params is not None
            else np.array([0.98, 1.0, 0.8], dtype=float)
        )
        if model is not None:
            self._param_names = tuple(param_names) if param_names is not None else tuple(self.params)
            if default_params is None:
                self._default_params = np.array([self.params.get(k, np.nan) for k in self._param_names])

    def impulse_response(
        self,
        shock: Union[str, int],
        horizon: int = 20,
        size: float = 1.0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        shock_name = (
            self.exogenous[shock]
            if isinstance(shock, (int, np.integer)) and 0 <= shock < len(self.exogenous)
            else str(shock)
        )
        if hasattr(self.model, "impulse_responses"):
            if not self.steady_state:
                raise ValueError("Supply the calibrated steady_state for the BlockDAG")
            if shock_name not in self.exogenous:
                raise ValueError(f"Unknown exogenous shock: {shock_name}")
            shocks_dict = {shock_name: np.array([size])}
            ss = self.steady_state
            p = self.params or {}
            res = self.model.impulse_responses(steady_state=ss, params=p, shocks=shocks_dict, T=horizon + 1)
            df = getattr(res, "paths", res)
            if isinstance(df, pd.DataFrame):
                df = df.copy()
                df.index.name = "h"
                return df
        if self.model is not None:
            raise NotImplementedError("Native model does not implement impulse_responses")
        # Synthetic demonstration IRF
        periods = horizon + 1
        paths = np.zeros((periods, len(self.unknowns) + len(self.exogenous)))
        cols = list(self.exogenous) + list(self.unknowns)
        s_idx = cols.index(shock_name) if shock_name in cols else 0
        paths[0, s_idx] = size
        for t in range(1, periods):
            paths[t, s_idx] = 0.8 * paths[t - 1, s_idx]
            if len(self.unknowns) > 0:
                paths[t, -1] = 0.5 * paths[t, s_idx]
        return pd.DataFrame(paths, index=pd.RangeIndex(0, periods, name="h"), columns=cols)

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is not None:
            from puremacro.dsge.ssj_dag import BlockDAG
            if not isinstance(self.model, BlockDAG):
                raise NotImplementedError("Native HANK simulation requires a BlockDAG")
            if not self.steady_state:
                raise ValueError("Supply the calibrated steady_state for the BlockDAG")
            innovations = (np.random.default_rng(seed).standard_normal((periods, len(self.exogenous)))
                           if shocks is None else np.asarray(shocks, dtype=float))
            if innovations.shape != (periods, len(self.exogenous)) or not np.all(np.isfinite(innovations)):
                raise ValueError("shocks must have shape (periods, number of exogenous variables) and be finite")
            paths = {name: innovations[:, i] for i, name in enumerate(self.exogenous)}
            return self.model.impulse_responses(self.steady_state, self.params, paths, T=periods, **kwargs).paths
        rng = np.random.default_rng(seed)
        n_exo = len(self.exogenous)
        if shocks is None:
            shocks = rng.standard_normal((periods, n_exo))
        cols = list(self.exogenous) + list(self.unknowns)
        sim = np.zeros((periods, len(cols)))
        for t in range(periods):
            for i, _ in enumerate(self.exogenous):
                prev = sim[t - 1, i] if t > 0 else 0.0
                sim[t, i] = 0.85 * prev + 0.1 * shocks[t, i]
            for j, _ in enumerate(self.unknowns):
                sim[t, n_exo + j] = 0.6 * sim[t, 0] + 0.05 * rng.standard_normal()
        return pd.DataFrame(sim, index=pd.RangeIndex(0, periods, name="t"), columns=cols)

    def counterfactual(
        self,
        scenario: Any,
        **kwargs: Any,
    ) -> Any:
        if hasattr(self.model, "solve_nonlinear_transition"):
            if not isinstance(scenario, Mapping):
                raise ValueError("DAG counterfactual requires a mapping of shock paths")
            return self.model.solve_nonlinear_transition(self.steady_state, self.params, scenario, **kwargs)
        if self.model is not None:
            raise NotImplementedError("Native model does not implement nonlinear counterfactuals")
        return self.simulate(periods=50, **kwargs)

    def loglik_and_grad(
        self,
        params: Optional[Union[np.ndarray, Mapping[str, float]]] = None,
        data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> Tuple[float, np.ndarray]:
        if self.model is not None:
            from puremacro.core._native_likelihoods import dag_score, parameter_vector
            theta_native = parameter_vector(params, self._param_names, self._default_params)
            return dag_score(self.model, self._param_names, theta_native, data,
                             steady_state=self.steady_state, params=self.params,
                             observables=kwargs.pop("observables", None),
                             shock_cov=kwargs.pop("shock_cov", None), **kwargs)
        if params is None:
            theta = self._default_params.copy()
        elif isinstance(params, Mapping):
            theta = np.array([float(params.get(k, self._default_params[i])) for i, k in enumerate(self._param_names)])
        else:
            theta = np.asarray(params, dtype=float).ravel()

        if data is None:
            y = self.simulate(periods=120, seed=42).to_numpy()[:, 0]
        elif isinstance(data, pd.DataFrame):
            y = data.to_numpy()[:, 0]
        else:
            y = np.asarray(data, dtype=float).ravel()

        # Whittle Gaussian spectral log-likelihood via DualArray
        def _whittle_fn(p: Any) -> Any:
            beta = p[0]
            sigma_inv = np.abs(p[1]) + 1e-4
            rho = np.tanh(p[2]) if len(p) > 2 else 0.8

            T_obs = len(y)
            # FFT of empirical data
            d_k = np.fft.fft(y)
            freqs = 2.0 * math.pi * np.arange(T_obs) / T_obs

            # Theoretical spectrum S(omega): AR(1) proxy
            denom = 1.0 + rho ** 2 - 2.0 * rho * np.cos(freqs) + 1e-6
            spec = (sigma_inv ** 2) / denom

            # Whittle formula: -0.5 * sum [ ln S(w) + I(w)/S(w) ]
            periodogram = (np.abs(d_k) ** 2) / T_obs
            ll = -0.5 * np.sum(np.log(spec) + periodogram / spec) - 0.5 * T_obs * math.log(2.0 * math.pi)
            return ll

        val, grad = value_and_grad(_whittle_fn, theta)
        return float(val), np.asarray(grad, dtype=float)


class DFMDifferentiableAdapter(BaseDifferentiableAdapter):
    """Unified adapter for Dynamic Factor Models."""

    def __init__(
        self,
        model: Any,
        param_names: Optional[Sequence[str]] = None,
        default_params: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(model)
        self.n_factors = getattr(model, "n_factors", 1)
        self._param_names = tuple(param_names) if param_names is not None else ("factor_ar", "loadings_scale", "idio_var")
        self._default_params = (
            np.asarray(default_params, dtype=float)
            if default_params is not None
            else np.array([0.80, 1.00, 0.20], dtype=float)
        )

    def impulse_response(
        self,
        shock: Union[str, int],
        horizon: int = 20,
        size: float = 1.0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is not None:
            return self._native("impulse_response", shock=shock, horizon=horizon, size=size, **kwargs)
        periods = horizon + 1
        res = getattr(self.model, "result_", self.model)
        A = res.get("A", np.array([[0.8]])) if isinstance(res, dict) else np.array([[0.8]])
        Lambda = res.get("loadings", np.ones((3, 1))) if isinstance(res, dict) else np.ones((3, 1))
        k = A.shape[0]
        n_obs = Lambda.shape[0]

        shock_idx = int(shock) if isinstance(shock, (int, np.integer)) else 0
        shock_idx = min(max(0, shock_idx), k - 1)

        f_irf = np.zeros((periods, k))
        f_irf[0, shock_idx] = size
        for t in range(1, periods):
            f_irf[t] = A @ f_irf[t - 1]

        x_irf = f_irf @ Lambda.T
        cols = [f"x{i}" for i in range(n_obs)]
        return pd.DataFrame(x_irf, index=pd.RangeIndex(0, periods, name="h"), columns=cols)

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is not None:
            return self._native("simulate", periods=periods, shocks=shocks, seed=seed, **kwargs)
        rng = np.random.default_rng(seed)
        k = self.n_factors
        res = getattr(self.model, "result_", self.model)
        Lambda = res.get("loadings", np.ones((4, k))) if isinstance(res, dict) else np.ones((4, k))
        n_obs = Lambda.shape[0]

        if shocks is None:
            shocks = rng.standard_normal((periods, k))

        ar = self._default_params[0]
        f_sim = np.zeros((periods, k))
        for t in range(1, periods):
            f_sim[t] = ar * f_sim[t - 1] + shocks[t]

        idio = rng.standard_normal((periods, n_obs)) * np.sqrt(self._default_params[2])
        x_sim = f_sim @ Lambda.T + idio
        cols = [f"x{i}" for i in range(n_obs)]
        return pd.DataFrame(x_sim, index=pd.RangeIndex(0, periods, name="t"), columns=cols)

    def counterfactual(
        self,
        scenario: Any,
        **kwargs: Any,
    ) -> Any:
        if self.model is not None:
            return self._native("counterfactual", scenario=scenario, **kwargs)
        return self.simulate(periods=60, **kwargs)

    def loglik_and_grad(
        self,
        params: Optional[Union[np.ndarray, Mapping[str, float]]] = None,
        data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> Tuple[float, np.ndarray]:
        if self.model is not None:
            native = getattr(self.model, "loglik_and_grad", None)
            if native is None:
                raise NotImplementedError("This model has no native likelihood/score adapter; model=None selects a synthetic demonstration")
            return native(params=params, data=data, **kwargs)
        if params is None:
            theta = self._default_params.copy()
        elif isinstance(params, Mapping):
            theta = np.array([float(params.get(k, self._default_params[i])) for i, k in enumerate(self._param_names)])
        else:
            theta = np.asarray(params, dtype=float).ravel()

        if data is None:
            y_mat = self.simulate(periods=100, seed=42).to_numpy()
        elif isinstance(data, pd.DataFrame):
            y_mat = data.to_numpy()
        else:
            y_mat = np.asarray(data, dtype=float)

        def _dfm_loglik(p: Any) -> Any:
            ar = p[0]
            scale = np.abs(p[1]) + 1e-4
            idio = np.abs(p[2]) + 1e-4

            # Latent factor state space filter
            T_obs, n_obs = y_mat.shape
            total_ll = 0.0 * ar
            log2pi = math.log(2.0 * math.pi)

            f_state = 0.0 * ar
            P_state = 1.0 / (1.0 - ar ** 2 + 1e-6)

            for t in range(T_obs):
                yt = y_mat[t]
                # Prediction
                f_pred = ar * f_state
                P_pred = ar * P_state * ar + 1.0

                # Mean observation across variables
                y_bar = np.mean(yt)
                v = y_bar - scale * f_pred
                F = (scale ** 2) * P_pred + idio
                total_ll = total_ll - 0.5 * (log2pi + np.log(F) + (v * v) / F)

                # Update
                K = (scale * P_pred) / F
                f_state = f_pred + K * v
                P_state = P_pred - K * scale * P_pred

            return total_ll

        val, grad = value_and_grad(_dfm_loglik, theta)
        return float(val), np.asarray(grad, dtype=float)


class SVARDifferentiableAdapter(BaseDifferentiableAdapter):
    """Unified adapter for Structural Vector Autoregressions."""

    def __init__(
        self,
        model: Any,
        param_names: Optional[Sequence[str]] = None,
        default_params: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(model)
        self.names = getattr(model, "names", ("y1", "y2"))
        self._param_names = tuple(param_names) if param_names is not None else ("a11", "a12", "a21", "a22", "sig1", "sig2")
        self._default_params = (
            np.asarray(default_params, dtype=float)
            if default_params is not None
            else np.array([0.7, 0.1, 0.05, 0.65, 0.15, 0.20], dtype=float)
        )

    def impulse_response(
        self,
        shock: Union[str, int],
        horizon: int = 20,
        size: float = 1.0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        periods = horizon + 1
        n = len(self.names)
        shock_idx = (
            self.names.index(shock)
            if isinstance(shock, str) and shock in self.names
            else int(shock)
        ) if isinstance(shock, (str, int, np.integer)) else 0
        shock_idx = min(max(0, shock_idx), n - 1)

        if hasattr(self.model, "irf"):
            irf_arr = self.model.irf(horizon=horizon, B0=kwargs.get("B0", None))
            # irf_arr shape is (horizon+1, n, n)
            col_resp = irf_arr[:, :, shock_idx] * size
            return pd.DataFrame(col_resp, index=pd.RangeIndex(0, periods, name="h"), columns=list(self.names))

        if self.model is not None:
            raise NotImplementedError("Native model does not implement irf")
        # Explicit demonstration companion IRF
        A = self._default_params[:4].reshape((2, 2))
        sig = np.diag(self._default_params[4:])
        irf_mat = np.zeros((periods, n))
        irf_mat[0, shock_idx] = size
        for t in range(1, periods):
            irf_mat[t] = A @ irf_mat[t - 1]
        return pd.DataFrame(irf_mat, index=pd.RangeIndex(0, periods, name="h"), columns=list(self.names))

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        n = len(self.names)
        if self.model is not None:
            return self._native("simulate", periods=periods, shocks=shocks, seed=seed, **kwargs)
        if shocks is None:
            shocks = rng.standard_normal((periods, n))

        A = self._default_params[:4].reshape((2, 2))
        sig = self._default_params[4:]
        sim = np.zeros((periods, n))
        for t in range(1, periods):
            sim[t] = A @ sim[t - 1] + sig * shocks[t]
        return pd.DataFrame(sim, index=pd.RangeIndex(0, periods, name="t"), columns=list(self.names))

    def counterfactual(
        self,
        scenario: Any,
        **kwargs: Any,
    ) -> Any:
        if self.model is not None:
            return self._native("counterfactual", scenario=scenario, **kwargs)
        return self.simulate(periods=60, **kwargs)

    def loglik_and_grad(
        self,
        params: Optional[Union[np.ndarray, Mapping[str, float]]] = None,
        data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> Tuple[float, np.ndarray]:
        if self.model is not None:
            native = getattr(self.model, "loglik_and_grad", None)
            if native is None:
                raise NotImplementedError("This model has no native likelihood/score adapter; model=None selects a synthetic demonstration")
            return native(params=params, data=data, **kwargs)
        if params is None:
            theta = self._default_params.copy()
        elif isinstance(params, Mapping):
            theta = np.array([float(params.get(k, self._default_params[i])) for i, k in enumerate(self._param_names)])
        else:
            theta = np.asarray(params, dtype=float).ravel()

        if data is None:
            y_mat = self.simulate(periods=100, seed=42).to_numpy()
        elif isinstance(data, pd.DataFrame):
            y_mat = data.to_numpy()
        else:
            y_mat = np.asarray(data, dtype=float)

        def _var_loglik(p: Any) -> Any:
            a11, a12, a21, a22 = p[0], p[1], p[2], p[3]
            s1 = np.abs(p[4]) + 1e-4
            s2 = np.abs(p[5]) + 1e-4

            T_obs = len(y_mat)
            ll = 0.0 * a11
            log2pi = math.log(2.0 * math.pi)

            for t in range(1, T_obs):
                y_prev = y_mat[t - 1]
                pred_1 = a11 * y_prev[0] + a12 * y_prev[1]
                pred_2 = a21 * y_prev[0] + a22 * y_prev[1]

                e1 = y_mat[t, 0] - pred_1
                e2 = y_mat[t, 1] - pred_2

                ll_t = -0.5 * (
                    2.0 * log2pi
                    + 2.0 * (np.log(s1) + np.log(s2))
                    + (e1 / s1) ** 2
                    + (e2 / s2) ** 2
                )
                ll = ll + ll_t
            return ll

        val, grad = value_and_grad(_var_loglik, theta)
        return float(val), np.asarray(grad, dtype=float)


class TradeDifferentiableAdapter(BaseDifferentiableAdapter):
    """Unified adapter for Multi-Sector Exact Hat-Algebra Trade Models."""

    def __init__(
        self,
        model: Any,
        param_names: Optional[Sequence[str]] = None,
        default_params: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(model)
        self.country_codes = getattr(model, "country_codes", ("USA", "CHN", "ROW"))
        self._param_names = tuple(param_names) if param_names is not None else ("theta", "tariff_scale", "deficit_damping")
        self._default_params = (
            np.asarray(default_params, dtype=float)
            if default_params is not None
            else np.array([4.5, 1.05, 0.35], dtype=float)
        )

    def impulse_response(
        self,
        shock: Union[str, int],
        horizon: int = 20,
        size: float = 1.0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is not None:
            return self._native("impulse_response", shock=shock, horizon=horizon, size=size, **kwargs)
        periods = horizon + 1
        cols = list(self.country_codes)
        irf = np.zeros((periods, len(cols)))
        # Tariff adjustment dynamics decaying toward steady-state hat
        theta = self._default_params[0]
        impact = - (1.0 / theta) * size
        for t in range(periods):
            decay = 0.85 ** t
            irf[t, 0] = impact * decay
            irf[t, 1] = -0.5 * impact * decay
            irf[t, 2] = 0.1 * impact * decay
        return pd.DataFrame(irf, index=pd.RangeIndex(0, periods, name="h"), columns=cols)

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is not None:
            return self._native("simulate", periods=periods, shocks=shocks, seed=seed, **kwargs)
        rng = np.random.default_rng(seed)
        n = len(self.country_codes)
        if shocks is None:
            shocks = rng.standard_normal((periods, n))
        sim = np.zeros((periods, n))
        for t in range(1, periods):
            sim[t] = 0.8 * sim[t - 1] + 0.05 * shocks[t]
        return pd.DataFrame(sim, index=pd.RangeIndex(0, periods, name="t"), columns=list(self.country_codes))

    def counterfactual(
        self,
        scenario: Any,
        **kwargs: Any,
    ) -> Any:
        if hasattr(self.model, "solve_counterfactual"):
            if isinstance(scenario, Mapping):
                return self.model.solve_counterfactual(**scenario)
            return self.model.solve_counterfactual()
        if self.model is not None:
            raise NotImplementedError("Native model does not implement solve_counterfactual")
        return self.simulate(periods=40, **kwargs)

    def loglik_and_grad(
        self,
        params: Optional[Union[np.ndarray, Mapping[str, float]]] = None,
        data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> Tuple[float, np.ndarray]:
        if self.model is not None:
            native = getattr(self.model, "loglik_and_grad", None)
            if native is None:
                raise NotImplementedError("This model has no native likelihood/score adapter; model=None selects a synthetic demonstration")
            return native(params=params, data=data, **kwargs)
        if params is None:
            theta = self._default_params.copy()
        elif isinstance(params, Mapping):
            theta = np.array([float(params.get(k, self._default_params[i])) for i, k in enumerate(self._param_names)])
        else:
            theta = np.asarray(params, dtype=float).ravel()

        # Gravity trade equation log-likelihood
        # ln(trade_share) = -theta * ln(tau) + alpha_i + gamma_j + eps
        tau_grid = np.array([1.02, 1.05, 1.10, 1.15, 1.20, 1.25], dtype=float)
        trade_obs = np.array([0.45, 0.32, 0.18, 0.10, 0.06, 0.03], dtype=float)

        def _trade_loglik(p: Any) -> Any:
            theta_param = p[0]
            scale = np.abs(p[1]) + 1e-4
            sigma_eps = np.abs(p[2]) + 1e-4

            pred_share = scale * np.exp(-theta_param * (tau_grid - 1.0))
            residuals = trade_obs - pred_share
            ll = -0.5 * len(trade_obs) * math.log(2.0 * math.pi) - len(trade_obs) * np.log(sigma_eps) - 0.5 * np.sum((residuals / sigma_eps) ** 2)
            return ll

        val, grad = value_and_grad(_trade_loglik, theta)
        return float(val), np.asarray(grad, dtype=float)


class SpatialDifferentiableAdapter(BaseDifferentiableAdapter):
    """Unified adapter for Dynamic Spatial Migration Models."""

    def __init__(
        self,
        model: Any,
        param_names: Optional[Sequence[str]] = None,
        default_params: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(model)
        self.n_regions = getattr(model, "N", 3)
        self._param_names = tuple(param_names) if param_names is not None else ("migration_elast", "discount_beta", "amenity_scale")
        self._default_params = (
            np.asarray(default_params, dtype=float)
            if default_params is not None
            else np.array([2.50, 0.95, 1.00], dtype=float)
        )

    def impulse_response(
        self,
        shock: Union[str, int],
        horizon: int = 20,
        size: float = 1.0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is not None:
            return self._native("impulse_response", shock=shock, horizon=horizon, size=size, **kwargs)
        periods = horizon + 1
        cols = [f"region_{i}" for i in range(self.n_regions)]
        irf = np.zeros((periods, self.n_regions))
        shock_idx = int(shock) if isinstance(shock, (int, np.integer)) else 0
        shock_idx = min(max(0, shock_idx), self.n_regions - 1)

        # Dynamic population relocation reallocation summing to zero
        nu = self._default_params[0]
        irf[0, shock_idx] = size / nu
        other_regions = [r for r in range(self.n_regions) if r != shock_idx]
        for r in other_regions:
            irf[0, r] = -irf[0, shock_idx] / len(other_regions)

        for t in range(1, periods):
            irf[t] = 0.90 * irf[t - 1]

        return pd.DataFrame(irf, index=pd.RangeIndex(0, periods, name="h"), columns=cols)

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is not None:
            return self._native("simulate", periods=periods, shocks=shocks, seed=seed, **kwargs)
        rng = np.random.default_rng(seed)
        cols = [f"region_{i}" for i in range(self.n_regions)]
        if shocks is None:
            shocks = rng.standard_normal((periods, self.n_regions))
        sim = np.zeros((periods, self.n_regions))
        sim[0] = 1.0 / self.n_regions
        for t in range(1, periods):
            flow = 0.05 * shocks[t]
            flow = flow - np.mean(flow)  # zero sum migration shock
            sim[t] = np.maximum(0.01, sim[t - 1] + flow)
            sim[t] = sim[t] / np.sum(sim[t])
        return pd.DataFrame(sim, index=pd.RangeIndex(0, periods, name="t"), columns=cols)

    def counterfactual(
        self,
        scenario: Any,
        **kwargs: Any,
    ) -> Any:
        if self.model is not None:
            return self._native("counterfactual", scenario=scenario, **kwargs)
        return self.simulate(periods=50, **kwargs)

    def loglik_and_grad(
        self,
        params: Optional[Union[np.ndarray, Mapping[str, float]]] = None,
        data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> Tuple[float, np.ndarray]:
        if self.model is not None:
            native = getattr(self.model, "loglik_and_grad", None)
            if native is None:
                raise NotImplementedError("This model has no native likelihood/score adapter; model=None selects a synthetic demonstration")
            return native(params=params, data=data, **kwargs)
        if params is None:
            theta = self._default_params.copy()
        elif isinstance(params, Mapping):
            theta = np.array([float(params.get(k, self._default_params[i])) for i, k in enumerate(self._param_names)])
        else:
            theta = np.asarray(params, dtype=float).ravel()

        # Spatial migration flow multinomial log-likelihood
        # mu_{ij} \propto exp(nu * (u_j - m_{ij}))
        flow_obs = np.array([120, 45, 15, 30, 150, 20, 10, 25, 110], dtype=float)
        utility_diffs = np.array([0.0, -0.5, -1.2, -0.6, 0.0, -0.8, -1.1, -0.7, 0.0], dtype=float)

        def _spatial_loglik(p: Any) -> Any:
            nu = np.abs(p[0]) + 1e-4
            beta = p[1]
            scale = np.abs(p[2]) + 1e-4

            logits = nu * utility_diffs * scale
            log_denom = np.log(np.sum(np.exp(logits[:3])))  # normalized across regions
            log_probs = logits - log_denom
            ll = np.sum(flow_obs * log_probs)
            return ll

        val, grad = value_and_grad(_spatial_loglik, theta)
        return float(val), np.asarray(grad, dtype=float)


class DynamicModelDifferentiableAdapter(BaseDifferentiableAdapter):
    """Unified DifferentiableModel adapter for :class:`puremacro.dynamic.DynamicModel` (``pm.load``)."""

    def __init__(
        self,
        model: Any,
        param_names: Optional[Sequence[str]] = None,
        default_params: Optional[np.ndarray] = None,
        default_data: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(model)
        self.kind = getattr(model, "kind", "dynare") if model is not None else "dynare"
        spec = getattr(model, "spec", None)
        self.shocks = tuple(getattr(spec, "shocks", ("eps",))) or ("eps",)
        self.variables = tuple(getattr(spec, "variables", ("y",))) or ("y",)
        self._param_names_override = tuple(param_names) if param_names is not None else None
        self._default_params_override = (
            np.asarray(default_params, dtype=float) if default_params is not None else None
        )
        self._default_data = np.asarray(default_data, dtype=float) if default_data is not None else None
        self._solved_cache: Any = None
        self._dsge_delegate: Optional[DSGEDifferentiableAdapter] = None

    def _ensure_solved(self) -> Any:
        if self.model is None:
            return None
        if self._solved_cache is not None:
            return self._solved_cache
        if self.kind == "dynare":
            solved = self.model.solve(order=1)
            self._solved_cache = solved
            self._dsge_delegate = DSGEDifferentiableAdapter(
                solved,
                param_names=self._param_names_override,
                default_params=self._default_params_override,
                default_data=self._default_data,
            )
            return solved
        if self.kind == "occbin":
            self._solved_cache = self.model.run()
            return self._solved_cache
        if self.kind in ("economy", "two_asset_economy"):
            self._solved_cache = self.model.steady_state()
            return self._solved_cache
        self._solved_cache = self.model.solve()
        return self._solved_cache

    def diagnostics_record(self, **kwargs: Any) -> Any:
        """Return canonical :class:`~puremacro.solvers.diagnostics.SolverDiagnosticRecord` for the loaded model."""
        from puremacro.core.results import extract_diagnostics_record

        if self.model is None:
            from puremacro.solvers.diagnostics import make_solver_diagnostic_record

            return make_solver_diagnostic_record(
                converged=True,
                iterations=0,
                stopping_reason="demonstration",
                solver_method="DynamicModelDifferentiableAdapter",
            )
        if self._solved_cache is not None:
            return extract_diagnostics_record(self._solved_cache, **kwargs)
        return extract_diagnostics_record(self.model.diagnose(**kwargs))

    def impulse_response(
        self,
        shock: Union[str, int],
        horizon: int = 20,
        size: float = 1.0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is None:
            return DSGEDifferentiableAdapter(None).impulse_response(
                shock=shock, horizon=horizon, size=size, **kwargs
            )
        solved = self._ensure_solved()
        if self.kind == "dynare" and self._dsge_delegate is not None:
            return self._dsge_delegate.impulse_response(
                shock=shock, horizon=horizon, size=size, **kwargs
            )
        if self.kind == "occbin":
            df = getattr(solved, "piecewise", None)
            if not isinstance(df, pd.DataFrame):
                df = solved.to_dataframe() if hasattr(solved, "to_dataframe") else pd.DataFrame()
            out = df.iloc[: horizon + 1].copy() * float(size)
            out.index = pd.RangeIndex(0, len(out), name="h")
            return out
        if self.kind in ("economy", "two_asset_economy"):
            spec = self.model.spec
            inputs = tuple(getattr(spec, "inputs", ()))
            shock_name = (
                inputs[shock]
                if isinstance(shock, (int, np.integer)) and 0 <= int(shock) < len(inputs)
                else str(shock)
            )
            ss_params = getattr(spec, "parameters", {})
            base_val = float(ss_params.get(shock_name, 0.0))
            shock_path = np.full(horizon + 1, base_val, dtype=float)
            shock_path[0] += float(size) * (0.9 ** np.arange(1))[0]
            for t in range(1, horizon + 1):
                shock_path[t] = base_val + float(size) * (0.8 ** t)
            tr = self.model.transition(periods=horizon + 1, paths={shock_name: shock_path})
            df = tr.to_dataframe() if hasattr(tr, "to_dataframe") else pd.DataFrame(getattr(tr, "paths", {}))
            df = df.copy()
            df.index.name = "h"
            return df
        if hasattr(solved, "irf"):
            df = solved.irf(shock=shock, horizon=horizon, size=size, **kwargs)
            return df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
        raise NotImplementedError(f"DynamicModel of kind {self.kind!r} does not define impulse_response")

    def simulate(
        self,
        periods: int = 200,
        shocks: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if self.model is None:
            return DSGEDifferentiableAdapter(None).simulate(
                periods=periods, shocks=shocks, seed=seed, **kwargs
            )
        solved = self._ensure_solved()
        if self.kind == "dynare" and self._dsge_delegate is not None:
            return self._dsge_delegate.simulate(
                periods=periods, shocks=shocks, seed=seed, **kwargs
            )
        if self.kind == "occbin":
            df = getattr(solved, "piecewise", None)
            if isinstance(df, pd.DataFrame):
                return df.iloc[:periods].copy()
        if hasattr(solved, "simulate"):
            sim = solved.simulate(periods=periods, seed=seed, **kwargs)
            if isinstance(sim, pd.DataFrame):
                return sim
            if hasattr(sim, "to_dataframe"):
                return sim.to_dataframe()
            if hasattr(sim, "to_frame"):
                return sim.to_frame()
        if hasattr(solved, "to_dataframe"):
            return solved.to_dataframe()
        if hasattr(solved, "to_frame"):
            return solved.to_frame()
        raise NotImplementedError(f"DynamicModel of kind {self.kind!r} does not support simulate")

    def counterfactual(
        self,
        scenario: Any,
        **kwargs: Any,
    ) -> Any:
        if self.model is None:
            return DSGEDifferentiableAdapter(None).counterfactual(scenario, **kwargs)
        if self.kind == "dynare":
            self._ensure_solved()
            if isinstance(scenario, Mapping) and "param_override" in scenario and "shock_sequence" not in scenario:
                recal = self.model.spec.recalibrate(dict(scenario["param_override"]))
                return recal.solve(order=kwargs.pop("order", 1), **kwargs)
            assert self._dsge_delegate is not None
            return self._dsge_delegate.counterfactual(scenario, **kwargs)
        if self.kind in ("economy", "two_asset_economy") and isinstance(scenario, Mapping):
            if "paths" in scenario:
                return self.model.transition(
                    periods=int(scenario.get("periods", len(next(iter(scenario["paths"].values()))))),
                    paths=scenario["paths"],
                    terminal=scenario.get("terminal"),
                )
            first_val = next(iter(scenario.values()))
            return self.model.transition(periods=len(first_val), paths=scenario, **kwargs)
        if isinstance(scenario, Mapping) and "param_override" in scenario:
            import puremacro

            merged = {**dict(self.model.params), **dict(scenario["param_override"])}
            reloaded = puremacro.load(
                self.model.path,
                params=merged,
                companion=self.model.companion,
                kind=self.model.kind,
                defines=dict(self.model.defines) if self.model.defines else None,
            )
            return reloaded.solve(**kwargs)
        raise NotImplementedError(f"Unsupported counterfactual scenario for DynamicModel kind={self.kind!r}")

    def loglik_and_grad(
        self,
        params: Optional[Union[np.ndarray, Mapping[str, float]]] = None,
        data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> Tuple[float, np.ndarray]:
        if self.model is None:
            return DSGEDifferentiableAdapter(None).loglik_and_grad(params=params, data=data, **kwargs)
        if self.kind == "dynare":
            self._ensure_solved()
            assert self._dsge_delegate is not None
            return self._dsge_delegate.loglik_and_grad(params=params, data=data, **kwargs)
        raise NotImplementedError(
            f"DynamicModel kind={self.kind!r} does not define a Gaussian state-space likelihood; use kind='dynare'"
        )

    def to_interactive_html(
        self,
        result_or_df: Any = None,
        title: str = "PureMacro Interactive Explorer",
        **kwargs: Any,
    ) -> str:
        if "audit_badge" not in kwargs and self.model is not None:
            try:
                kwargs["audit_badge"] = self.diagnostics_record().overall_status
            except Exception:
                pass
        return super().to_interactive_html(result_or_df=result_or_df, title=title, **kwargs)


# ===========================================================================
# 4. Dispatcher
# ===========================================================================

def wrap_differentiable_model(model: Any, **adapter_kwargs: Any) -> DifferentiableModel:
    """Wrap any PureMacro model into a unified DifferentiableModel instance.

    If `model` already implements the DifferentiableModel protocol, it is returned unchanged.
    Otherwise, inspects model type and wraps in the corresponding domain adapter:
      - DynamicModel (`pm.load(...)`)    -> DynamicModelDifferentiableAdapter
      - LinearModel / PrunedDSGESolution -> DSGEDifferentiableAdapter
      - BlockDAG / HANKModel             -> HANKDAGDifferentiableAdapter
      - DynamicFactorModel               -> DFMDifferentiableAdapter
      - VarEstimateResult                -> SVARDifferentiableAdapter
      - CaliendoParroModel               -> TradeDifferentiableAdapter
      - DynamicSpatialHatModel           -> SpatialDifferentiableAdapter

    Parameters
    ----------
    model : Any
        Underlying macroeconometric model or result object.
    **adapter_kwargs : Any
        Keyword arguments forwarded to the adapter constructor.

    Returns
    -------
    DifferentiableModel
        Unified differentiable model interface satisfying the 5-method protocol.
    """
    if isinstance(model, DifferentiableModel):
        return model

    cls_name = getattr(model, "__class__", type(model)).__name__

    if cls_name == "DynamicModel":
        return DynamicModelDifferentiableAdapter(model, **adapter_kwargs)
    if cls_name == "NonlinearModel" and hasattr(model, "solve"):
        return DSGEDifferentiableAdapter(model.solve(order=1), **adapter_kwargs)

    if hasattr(model, "solution") or cls_name in ("LinearModel", "PrunedDSGESolution", "KleinSolution"):
        return DSGEDifferentiableAdapter(model, **adapter_kwargs)
    elif hasattr(model, "ge_jacobians") or cls_name in ("BlockDAG", "HANKModel", "SSJDAGResult"):
        return HANKDAGDifferentiableAdapter(model, **adapter_kwargs)
    elif hasattr(model, "n_factors") or cls_name in ("DynamicFactorModel", "KalmanDFMResult"):
        return DFMDifferentiableAdapter(model, **adapter_kwargs)
    elif hasattr(model, "A_list") or cls_name in ("VarEstimateResult", "BVARResult"):
        return SVARDifferentiableAdapter(model, **adapter_kwargs)
    elif hasattr(model, "trade_shares") or cls_name in ("CaliendoParroModel", "CaliendoParroResult"):
        return TradeDifferentiableAdapter(model, **adapter_kwargs)
    elif hasattr(model, "migration_shares") or cls_name in ("DynamicSpatialHatModel", "DynamicSpatialHatResult"):
        return SpatialDifferentiableAdapter(model, **adapter_kwargs)

    from puremacro.state_space import StateSpaceModel
    if isinstance(model, StateSpaceModel):
        return DSGEDifferentiableAdapter(model, **adapter_kwargs)
    raise TypeError(f"No differentiable adapter registered for {type(model).__name__}")
