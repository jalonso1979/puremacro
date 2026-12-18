"""File-oriented entry point for dynamic models. Import solver families lazily."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence


def load(
    path: str | Path,
    *,
    params: Mapping[str, Any] | None = None,
    companion: str | Path | None = None,
    kind: str = "auto",
) -> DynamicModel:
    """Read a PureMacro DP, HA, OLG or Dynare file without running its commands.

    Use a .pm recursive companion or a .mod source with a matching .pm for
    local/global comparisons. A standalone Dynare model supports local solves.
    The direct submodule readers also accept source strings. This convenience
    interface takes a file path and rejects changes to the primary inputs after
    loading. Supply kind='dynare', 'dp', 'economy', 'olg' or 'ha' to override detection.
    """
    return DynamicModel(path, params=params, companion=companion, kind=kind)


def _kind(text: str) -> str:
    import re

    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"(?m)(?://|%).*$", "", text)
    commands = [line.strip() for line in text.split(";")]
    if "unknowns" in commands:
        return "economy"
    if "household" in commands:
        return "ha"
    if "olg" in commands:
        return "olg"
    if any(re.match(r"(?:state\s+\w+\s*=|bellman\b)", line) for line in commands):
        return "dp"
    return "dynare"


def _audit_grid(problem):
    """Deterministic space-filling test points and boundary checks."""
    import numpy as np
    from scipy.stats import qmc

    domain = np.asarray(problem.domain)
    d = len(domain)
    unit = qmc.Halton(d=d, scramble=True, seed=146).random(192)
    faces = np.repeat(np.full((1, d), 0.5), 2 * d, axis=0)
    faces[np.arange(2 * d), np.arange(2 * d) // 2] = np.arange(2 * d) % 2
    unit = np.concatenate([unit, faces])
    return domain[:, 0] * (1.0 - unit) + domain[:, 1] * unit


class DynamicModel:
    """Validated file, its underlying specification and reproducible solve options."""

    def __init__(self, path, *, params, companion, kind):
        from .dp.modfile import _read_source

        self.path = Path(path).expanduser().resolve()
        self.params = dict(params or {})
        self.companion = None
        self.spec: Any
        self._sources: dict[Path, str] = {}
        if self.path.suffix.lower() == ".pm":
            if companion is not None or kind not in ("auto", "dynare"):
                raise ValueError("a .pm is itself a recursive Dynare companion")
            from .dsge.recursive_mod import _parse
            from .dsge.inspection import _read_source as read_companion

            companion = self.path
            self.path = (companion.parent / _parse(read_companion(companion)[0]).source).resolve()
            kind = "dynare"
        if self.path.suffix.lower() != ".mod":
            raise ValueError("expected a .mod model or .pm companion")
        text, _, digest = _read_source(self.path)
        self._sources[self.path] = digest
        self.kind = _kind(text) if kind == "auto" else kind
        if self.kind != "dynare" and companion is not None:
            raise ValueError("a recursive companion requires a Dynare model")
        if self.kind == "dynare":
            from .dsge import read_mod
            from .dsge.recursive_mod import _parse
            from .dsge.inspection import _read_source as read_companion

            self.spec = read_mod(self.path, params=self.params)
            candidate = (
                self.path.with_suffix(".pm")
                if companion is None
                else Path(companion).expanduser().resolve()
            )
            if companion is not None or candidate.is_file():
                from hashlib import sha256

                raw = read_companion(candidate)[0]
                if (candidate.parent / _parse(raw).source).resolve() != self.path:
                    raise ValueError("companion refers to another source model")
                self.companion = candidate
                self._sources[candidate] = sha256(raw.encode("utf8")).hexdigest()
        elif self.kind in ("dp", "ha", "olg", "economy"):
            from . import dp

            self.spec = {
                "economy": dp.load_economy,
                "dp": dp.load_mod,
                "ha": dp.load_ha,
                "olg": dp.load_olg,
            }[self.kind](self.path, params=self.params)
        else:
            raise ValueError("kind must be auto, dynare, dp, economy, ha or olg")

    def _unchanged(self):
        from hashlib import sha256

        for p, digest in self._sources.items():
            with p.open("rb") as f:
                if sha256(f.read(4_000_001)).hexdigest() != digest:
                    raise ValueError(f"{p.name} changed since load, reload the model")

    def solve(self, **options: Any) -> Any:
        """Solve a household, an economy, or a local Dynare approximation."""
        self._unchanged()
        if self.kind == "dp":
            from .dp import solve_mod

            return solve_mod(self.path, params=self.params, **options)
        return self.spec.solve(**options)

    def steady_state(self, **options: Any) -> Any:
        """Solve a stationary HA, OLG or named-market economy before its intervention."""
        self._unchanged()
        if self.kind not in ("ha", "olg", "economy"):
            raise ValueError("steady_state needs an HA, OLG or named-market economy")
        return self.spec.steady_state(**options)

    def transition(
        self, *, periods: int, paths: Mapping[str, Any], terminal: Mapping[str, float] | None = None
    ) -> Any:
        """Replace a named-market economy's file paths with a new announced intervention."""
        self._unchanged()
        if self.kind != "economy":
            raise ValueError("transition overrides require an economy with named inputs and unknowns")
        return self.spec.transition(periods=periods, paths=paths, terminal=terminal)

    def estimate(
        self,
        *,
        bounds: Mapping[str, tuple[float, float]],
        targets=None,
        data=None,
        method: str | None = None,
        parameters: Sequence[str] | None = None,
        **options: Any,
    ) -> Any:
        """Fit a stationary DP to named targets, or to means of named data columns.

        Data columns must match moment names. No sampling covariance is
        assumed. For panels supply the appropriate covariance of the estimates.
        A simulated fit also needs a DPSimulation experiment.
        """
        from .dp import DPSimulation, estimate_mod
        import numpy as np
        import pandas as pd

        self._unchanged()
        if self.kind != "dp":
            raise ValueError("moment estimation requires a stationary Bellman model")
        if (data is None) == (targets is None):
            raise ValueError("specify exactly one of data or targets")
        if data is not None:
            if not isinstance(data, pd.DataFrame) or data.empty or data.columns.has_duplicates:
                raise ValueError("data must be a nonempty DataFrame of named moment observations")
            if (
                not all(
                    pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype)
                    for dtype in data.dtypes
                )
                or not np.isfinite(data.to_numpy(dtype=float)).all()
            ):
                raise ValueError("all moment columns must be finite and numeric")
            targets = data.mean().to_dict()
        if parameters is not None and tuple(parameters) != tuple(bounds):
            raise ValueError("parameter names and order must match bounds")
        simulation = options.get("simulation")
        if simulation is not None and not isinstance(simulation, DPSimulation):
            raise ValueError("simulation must be a DPSimulation experiment")
        if "params" in options:
            raise ValueError("set fixed parameters when calling load")
        inferred = (
            "exact"
            if simulation is None
            else ("indirect" if simulation.statistics is not None else "smm")
        )
        if method is not None and method != inferred:
            raise ValueError(f"requested method does not match {inferred} design")
        return estimate_mod(self.path, params=self.params, targets=targets, bounds=bounds, **options)

    def compare(
        self,
        *,
        methods: Sequence[str] = ("perturbation1", "global"),
        shocks: Any = None,
        periods: int | None = None,
        points: Any = None,
        baseline: Any = None,
        initial_lags: Mapping[str, float] | None = None,
        adaptive: bool | None = None,
        strict: bool = False,
        **options: Any,
    ) -> Any:
        """Compare local and global policies, optionally replaying the same innovations.

        Set shocks to a mapping from innovation names to impact sizes or
        sequences, or a dated DataFrame. Zero-fill unspecified innovations
        and any remaining dates. Baseline mappings use the same dates. Units are those of the source declarations.
        Omitting shocks returns the policy comparison. The default grid uses
        192 deterministic Halton draws and face midpoints. With no explicit
        method for the grid, select adaptive refinement for complementarity
        and Chebyshev time iteration for smooth systems.
        """
        import numpy as np
        import pandas as pd
        from .dsge import solve_local_global, simulate_local_global, read_recursive_mod

        self._unchanged()
        if self.companion is None:
            raise ValueError(
                "comparison needs a .pm companion with explicit observations, domains and controls"
            )
        if tuple(methods) not in (
            ("perturbation1", "global"),
            ("perturbation1", "perturbation2", "global"),
        ):
            raise ValueError("use perturbation1, optionally perturbation2, then global")
        if not isinstance(strict, bool) or adaptive is not None and not isinstance(adaptive, bool):
            raise ValueError("strict and adaptive must be boolean")
        if shocks is None and (periods is not None or initial_lags is not None or baseline is not None):
            raise ValueError("periods, initial_lags and baseline require shocks")

        def shock_table(shocks, periods, dates=None):
            if not shocks or set(shocks) - set(self.spec.shocks):
                raise ValueError(f"specify source innovations from {tuple(self.spec.shocks)}")
            arrays = {name: np.atleast_1d(value) for name, value in shocks.items()}
            if any(
                x.ndim != 1 or not len(x) or x.dtype.kind not in "ifu" or not np.isfinite(x).all()
                for x in arrays.values()
            ):
                raise ValueError("shock sizes must be finite numeric scalars or sequences")
            longest = max(map(len, arrays.values()))
            if periods is None:
                periods = longest
            if (
                isinstance(periods, bool)
                or not isinstance(periods, (int, np.integer))
                or periods < longest
            ):
                raise ValueError("periods must be an integer covering each supplied innovation sequence")
            table = pd.DataFrame(0.0, index=pd.RangeIndex(periods), columns=self.spec.shocks)
            for name, x in arrays.items():
                table.loc[: len(x) - 1, name] = x.astype(float)
            if dates is not None:
                table.index = dates
            return table

        if isinstance(shocks, Mapping):
            shocks = shock_table(shocks, periods)
        elif periods is not None:
            raise ValueError("for a dated matrix the row count supplies periods")
        if isinstance(baseline, Mapping):
            from .dsge.paths import _innovations

            shocks = _innovations(shocks, tuple(self.spec.shocks), "innovations")
            baseline = shock_table(baseline, len(shocks), shocks.index)
        problem = read_recursive_mod(
            self.companion, params=self.params, quadrature_order=options.get("quadrature_order", 3)
        )
        if adaptive is None:
            adaptive = bool(problem.complementarity) and not ({"orders", "basis"} & options.keys())
        if problem.complementarity:
            options.setdefault("project_bounds", True)
        if points is None:
            points = _audit_grid(problem)
        result = solve_local_global(
            self.companion,
            local_order=len(methods) - 1,
            points=points,
            adaptive=adaptive,
            params=self.params,
            strict=strict,
            **options,
        )
        if shocks is None:
            return result
        return simulate_local_global(
            result, shocks, baseline=baseline, initial_lags=initial_lags, strict=strict
        )
