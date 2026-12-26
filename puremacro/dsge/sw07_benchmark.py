"""Smets–Wouters historical forecasts and attribution against Dynare.

Only the two bundled U.S. historical panels enter this exercise. Independent
reference values come from tools/reference_validation/export_sw07_observed.py.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.resources import files
import json
import re
from typing import Any

import numpy as np
import pandas as pd

from ._irf_reference import _unique
from .smets_wouters import SHOCK_NAMES
from .sw07_data import SW07_DATASETS, load_sw07_data
from .sw07_observation import OBSERVED_VARS, make_state_space

_DYNARE_NAMES = ("dy", "dc", "dinve", "dw", "labobs", "pinfobs", "robs")
_COMPONENTS = (*SHOCK_NAMES, "initial_condition")
_DATES = tuple(f"{y}Q{q}" for y in range(1966, 2005) for q in range(1, 5))


@dataclass(frozen=True)
class SW07Benchmark:
    """Historical results, with one-step forecasts indexed by target date.

    Each components[observable] table has the seven accumulated structural
    contributions, initial_condition, steady_state, residual and actual.
    Smoothed shocks condition on the entire sample. log_scores are joint
    Gaussian predictive log densities at the archived fixed parameter vector.
    forecast_covariance.loc[quarter] contains the full predictive covariance
    in observation order. The first date uses unconditional stationary moments.
    """

    dataset: str
    observations: pd.DataFrame
    forecasts: pd.DataFrame
    forecast_covariance: pd.DataFrame
    log_scores: pd.Series
    smoothed_shocks: pd.DataFrame
    components: dict[str, pd.DataFrame]
    checks: pd.DataFrame
    metadata: dict[str, Any]

    @property
    def passed(self) -> bool:
        """Whether every checked entry met the requested absolute tolerance."""
        return bool(self.checks["passed"].all())

    @property
    def log_likelihood(self) -> float:
        """Sum over 1966Q1 through 2004Q4, with stationary initialization."""
        return float(self.log_scores.sum())

    @property
    def forecast_errors(self) -> pd.DataFrame:
        """Actual less one-step forecast in the units of each observed series."""
        return self.observations - self.forecasts

    @property
    def standardized_errors(self) -> pd.DataFrame:
        """Marginal one-step errors scaled by their own predictive standard deviations."""
        n, k = self.observations.shape
        variances = self.forecast_covariance.to_numpy().reshape(n, k, k).diagonal(axis1=1, axis2=2)
        return self.forecast_errors / np.sqrt(variances)

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"SW07 | {self.dataset} | Dynare {self.metadata['dynare']} | {status}\n"
            f"{len(self.observations)} quarters, log likelihood {self.log_likelihood:.6f}, "
            f"lowest joint score {self.log_scores.idxmin()}\n"
            f"{self.checks.to_string()}"
        )


def _inputs(dataset):
    root = files("puremacro.dsge")
    refs = root.joinpath("_references")
    blob = refs.joinpath("sw07_observed.json").read_bytes()
    ref = json.loads(blob.decode("utf-8"), object_pairs_hook=_unique)
    expected = dict(
        dates=list(_DATES), observables=list(OBSERVED_VARS), shocks=list(SHOCK_NAMES),
        order=1, lik_init=1, presample=0, measurement_variance=0,
    )
    for key, value in expected.items():
        if ref.get(key) != value:
            raise ValueError(f"Inconsistent {key} in SW07 reference")
    case = {**ref["cases"][dataset], "covariance": ref["covariance"]}
    metadata = {
        **{key: ref[key] for key in expected if key != "dates"},
        "reference_sha256": sha256(blob).hexdigest(),
        "program_sha256": ref["program_sha256"],
        "exporter_sha256": ref["exporter_sha256"],
        "dynare": case["dynare"], "octave": case["octave"],
    }
    model = refs.joinpath("sw07_pfeifer.mod").read_bytes()
    mode = refs.joinpath("sw07_usmodel_mode.json").read_bytes()
    data = root.joinpath(SW07_DATASETS[dataset]).read_bytes()
    for key, contents, manifest in [
        ("model_sha256", model, ref), ("mode_sha256", mode, ref), ("data_sha256", data, case)
    ]:
        if sha256(contents).hexdigest() != manifest[key]:
            raise ValueError(f"SW07 {key} mismatch. Restore the inputs matching the reference.")
        metadata[key] = manifest[key]
    observed = load_sw07_data(dataset, first_obs=_DATES[0], last_obs=_DATES[-1])
    if (tuple(observed.index) != _DATES or tuple(observed.columns) != OBSERVED_VARS
            or not np.isfinite(observed.to_numpy()).all()):
        raise ValueError("Expected a complete, ordered SW07 panel for 1966Q1 through 2004Q4")
    return observed, model.decode("utf-8"), json.loads(mode)["mode"], case, metadata


def _forecasts(observed, mode):
    from .estimate import _stationary_init
    from .sw07_estimate import _FIXED_PARAMS

    # The estimation wrapper adds a small numerical variance. Here the seven
    # observations have no measurement error in the Dynare specification.
    ssm = replace(make_state_space({**_FIXED_PARAMS, **mode}), H=np.zeros((7, 7)))
    a0, P0 = _stationary_init(ssm)
    if a0 is None or P0 is None:
        raise ValueError("The SW07 benchmark requires stationary initialization")
    out = ssm.filter(observed.to_numpy(), a0=a0, P0=P0)
    forecast = observed.to_numpy() - out["innov"]
    chol = np.linalg.cholesky(out["F"])
    residual = np.linalg.solve(chol, out["innov"][..., None])[..., 0]
    log_det = 2 * np.log(chol.diagonal(axis1=-2, axis2=-1)).sum(1)
    scores = -0.5 * (7 * np.log(2 * np.pi) + log_det + (residual ** 2).sum(1))
    if not np.isclose(scores.sum(), out["loglik"], rtol=0, atol=1e-9):
        raise RuntimeError("Quarterly scores disagree with the Kalman log likelihood")
    return forecast, scores, out["F"]


def _decompose(observed, source, mode):
    from .decomposition import compute_shock_decomposition
    from .dynare import load_mod

    # Re-read the authored equations with the archived values in the calibration
    # block so all model-local parameter expressions use the same values.
    body = source.split("\nshocks;", 1)[0]
    for key, val in mode.items():
        if key not in SHOCK_NAMES:
            body, n = re.subn(
                rf"^\s*{re.escape(key)}\s*=\s*[^;]*;", f"{key}={val:.17g};",
                body, flags=re.M,
            )
            if n != 1:
                raise ValueError(f"SW07 .mod expected one assignment for {key}")
    stds = "\n".join(f"var {k}; stderr {mode[k]:.17g};" for k in SHOCK_NAMES)
    model = load_mod(f"{body}\nshocks;\n{stds}\nend;", order=1)
    names = dict(zip(OBSERVED_VARS, _DYNARE_NAMES))
    result = compute_shock_decomposition(model, observed.rename(columns=names))
    components = {k: result.components[v] for k, v in names.items()}
    return result.smoothed_shocks[list(SHOCK_NAMES)], components


def _checks(case, forecast, scores, cov, disturbances, components, atol):
    rows = []
    attribution = np.stack(
        [components[k][list(_COMPONENTS)].to_numpy() for k in OBSERVED_VARS], axis=1,
    )
    residual = np.column_stack([components[k]["residual"] for k in OBSERVED_VARS])
    for name, values, axes in (
        ("predicted", forecast, (OBSERVED_VARS,)),
        ("log_score", scores, ()),
        ("covariance", cov, (OBSERVED_VARS, OBSERVED_VARS)),
        ("disturbances", disturbances.to_numpy(), (SHOCK_NAMES,)),
        ("contributions", attribution, (OBSERVED_VARS, _COMPONENTS)),
        ("reconstruction", residual, (OBSERVED_VARS,)),
    ):
        ref = np.zeros_like(values) if name == "reconstruction" else np.asarray(case[name])
        shape = (len(_DATES), *(len(axis) for axis in axes))
        if ref.shape != shape or ref.dtype.kind not in "fiu" or not np.isfinite(ref).all():
            raise ValueError(f"Invalid SW07 {name} reference. Expected finite values of shape {shape}")
        if values.shape != shape or not np.isfinite(values).all():
            raise RuntimeError(f"Invalid SW07 {name} result")
        diff = abs(values - ref)
        worst = np.unravel_index(diff.argmax(), shape)
        rows.append(dict(
            quantity=name, passed=bool(diff.max() <= atol), count=diff.size,
            max_abs_error=diff.max(), quarter=_DATES[worst[0]],
            series="/".join(axis[i] for axis, i in zip(axes, worst[1:])),
        ))
    return pd.DataFrame(rows).set_index("quantity")


def benchmark_sw07(dataset: str = "authors", *, atol: float = 1e-8) -> SW07Benchmark:
    """Compare the Smets–Wouters model on observed U.S. data with Dynare 7.2.

    Select the authors' replication data ("authors") or the bundled "fred"
    reconstruction. Hold the archived mode fixed, use the stationary prior
    and include every quarter from 1966Q1 through 2004Q4. Forecasts and
    densities use the native SW07 state space. The general .mod solver and
    smoother attribute observed movements to seven structural shocks and
    the initial condition. All checks are absolute in the reported units.

    The archived vector uses full-sample information. These are in-sample
    diagnostics, distinct from an out-of-sample test or marginal likelihood.
    """
    if dataset not in ("authors", "fred"):
        raise ValueError("Use 'authors' or 'fred' for the observed SW07 panel")
    if (isinstance(atol, (bool, np.bool_)) or not isinstance(atol, (float, int, np.floating))
            or not np.isfinite(atol) or atol < 0):
        raise ValueError("atol must be a finite nonnegative number")
    observed, source, mode, case, meta = _inputs(dataset)
    forecast, scores, cov = _forecasts(observed, mode)
    shocks, components = _decompose(observed, source, mode)
    checks = _checks(case, forecast, scores, cov, shocks, components, atol)
    return SW07Benchmark(
        dataset=dataset, observations=observed,
        forecasts=pd.DataFrame(forecast, index=observed.index, columns=observed.columns),
        forecast_covariance=pd.DataFrame(
            cov.reshape(-1, len(OBSERVED_VARS)), columns=observed.columns,
            index=pd.MultiIndex.from_product(
                [observed.index, observed.columns], names=["quarter", "observable"]
            ),
        ),
        log_scores=pd.Series(scores, index=observed.index, name="log_score"),
        smoothed_shocks=shocks, components=components, checks=checks,
        metadata={**meta, "atol": float(atol), "decomposition_ridge": 1e-15},
    )
