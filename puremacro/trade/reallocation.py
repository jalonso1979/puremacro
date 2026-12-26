"""Joint sourcing, capital and sector-labor dynamic trade reallocation ($N$ countries $\\times$ $S$ sectors).

Supports general $N \\ge 2$ countries and $S \\ge 2$ sectors with competitive
production, national financial autarky, pooled household income, reversible
sector-specific capital with quadratic Tobin-$q$ adjustment costs, quadratic
intersectoral labor-reallocation costs, and quadratic bilateral foreign-sourcing
adjustment costs. All adjustment costs use real national final goods.
The finite perfect-foresight boundary problem has an explicit approximate
terminal value; inspect the horizon ladder before interpreting approximate-tail
welfare.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import ordqz, solve
from scipy.optimize import least_squares

from puremacro._numeric_contracts import freeze as _freeze_metadata, readonly_array, real_scalar, thaw as _thaw
from puremacro.core.results import _TabularResultMixin
from puremacro.reports import _df_to_latex, _df_to_markdown, _df_to_typst
from .dynamic.welfare import consumption_equivalent_welfare

__all__ = [
    "ReallocationEconomy",
    "ReallocationSteadyState",
    "ReallocationTransitionResult",
    "ReallocationHorizonResult",
    "ReallocationSolveError",
    "audit_reallocation",
    "solve_reallocation_steady_state",
    "solve_reallocation_transition",
    "run_reallocation_horizon_ladder",
    "reallocation_stability",
]

_FOREIGN = (np.arange(2)[:, None] != np.arange(2)[None, :])[:, None, :]
_SIZE = 16
_BOUND = 30.0


def _array(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    try:
        out = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric array") from exc
    if not np.isfinite(out).all() or (shape is not None and out.shape != shape):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return readonly_array(out)


def _number(value: Any, name: str) -> float:
    return real_scalar(value, name)


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _foreign_indices(n_countries: int) -> np.ndarray:
    """Return ``(N, N - 1)`` integer indices of foreign origins ``o != c`` for each importer ``c``."""
    rows = [[o for o in range(n_countries) if o != c] for c in range(n_countries)]
    return np.asarray(rows, dtype=int)


def _foreign_mask(n_countries: int) -> np.ndarray:
    """Boolean ``(N, 1, N)`` mask with True on ``origin != importer``."""
    return (np.arange(n_countries)[:, None] != np.arange(n_countries)[None, :])[:, None, :]


@dataclass(frozen=True)
class ReallocationEconomy:
    """$N$-country $\\times$ $S$-sector dynamic trade-reallocation primitives with owned array copies.

    Array axes are ``(country, sector)``, except ``labor_supply`` ``(country,)``
    and optional ``origin_weights`` ``(importer, sector, exporter)``.
    Home shares (and ``origin_weights``) are positive CES weights, not fixed
    realized purchase shares. When ``origin_weights`` is omitted, domestic CES
    weight is ``home_shares[c, s]`` and each foreign origin receives
    ``(1 - home_shares[c, s]) / (N - 1)``.
    """

    countries: tuple[str, ...] = ("AAA", "BBB")
    sectors: tuple[str, ...] = ("S01", "S02")
    beta: float = 0.96
    delta: float = 0.08
    capital_share: float = 0.3
    risk_aversion: float = 2.0
    trade_elasticity: float = 4.0
    capital_cost: float = 4.0
    labor_cost: float = 5.0
    sourcing_cost: float = 0.1
    productivity: np.ndarray | None = None
    sector_weights: np.ndarray | None = None
    home_shares: np.ndarray | None = None
    labor_supply: np.ndarray | None = None
    origin_weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in ("countries", "sectors"):
            labels = getattr(self, name)
            if (
                not isinstance(labels, (tuple, list))
                or len(labels) < 2
                or any(not isinstance(v, str) or not v.strip() for v in labels)
                or len(set(labels)) != len(labels)
            ):
                raise ValueError(f"{name} must contain at least two distinct nonempty labels")
            object.__setattr__(self, name, tuple(labels))
        n_c = len(self.countries)
        n_s = len(self.sectors)
        for name in (
            "beta",
            "delta",
            "capital_share",
            "risk_aversion",
            "trade_elasticity",
            "capital_cost",
            "labor_cost",
            "sourcing_cost",
        ):
            value = _number(getattr(self, name), name)
            if (
                (name in ("beta", "delta", "capital_share") and not 0 < value < 1)
                or (name in ("risk_aversion", "trade_elasticity") and value <= 0)
                or (name.endswith("_cost") and value < 0)
            ):
                raise ValueError(f"invalid {name}")
            object.__setattr__(self, name, value)

        prod_raw = np.ones((n_c, n_s)) if self.productivity is None else self.productivity
        sw_raw = np.full((n_c, n_s), 1.0 / n_s) if self.sector_weights is None else self.sector_weights
        ls_raw = np.ones(n_c) if self.labor_supply is None else self.labor_supply

        ow_arr: np.ndarray | None = None
        if self.origin_weights is not None:
            ow_arr = _array(self.origin_weights, "origin_weights", (n_c, n_s, n_c))
            if np.min(ow_arr) <= 0:
                raise ValueError("origin_weights must be positive")
            if not np.allclose(ow_arr.sum(axis=-1), 1.0, atol=1e-12, rtol=0):
                raise ValueError("origin_weights must sum to one across origins for each (country, sector)")
            diag_home = ow_arr[np.arange(n_c), :, np.arange(n_c)]
            if self.home_shares is not None:
                hs_explicit = _array(self.home_shares, "home_shares", (n_c, n_s))
                if not np.allclose(hs_explicit, diag_home, atol=1e-12, rtol=0):
                    raise ValueError("home_shares must match the domestic diagonal of origin_weights")
            hs_raw: Any = diag_home
        else:
            hs_raw = np.full((n_c, n_s), 0.75) if self.home_shares is None else self.home_shares

        for name, raw_val, target_shape in (
            ("productivity", prod_raw, (n_c, n_s)),
            ("sector_weights", sw_raw, (n_c, n_s)),
            ("home_shares", hs_raw, (n_c, n_s)),
            ("labor_supply", ls_raw, (n_c,)),
        ):
            array = _array(raw_val, name, target_shape)
            if np.min(array) <= 0:
                raise ValueError(f"{name} must be positive")
            if name == "sector_weights" and not np.allclose(array.sum(axis=1), 1.0, atol=1e-12, rtol=0):
                raise ValueError("sector_weights must sum to one in each country")
            if name == "home_shares" and np.max(array) >= 1:
                raise ValueError("home_shares must be strictly between zero and one")
            object.__setattr__(self, name, array)
        object.__setattr__(self, "origin_weights", ow_arr)

    @property
    def n_countries(self) -> int:
        return len(self.countries)

    @property
    def n_sectors(self) -> int:
        return len(self.sectors)

    @property
    def state_size(self) -> int:
        n_c, n_s = self.n_countries, self.n_sectors
        return n_c * n_s * (n_c + 2)

    @property
    def is_legacy_2x2(self) -> bool:
        return self.n_countries == 2 and self.n_sectors == 2 and self.origin_weights is None

    @property
    def fingerprint(self) -> str:
        data: dict[str, Any] = {}
        for name, value in vars(self).items():
            if name == "origin_weights" and value is None:
                continue
            data[name] = value.tolist() if isinstance(value, np.ndarray) else value
        return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_trade_calibration(
        cls,
        calib: Any,
        *,
        beta: float = 0.96,
        delta: float = 0.08,
        risk_aversion: float = 2.0,
        trade_elasticity: float = 4.0,
        capital_cost: float = 4.0,
        labor_cost: float = 5.0,
        sourcing_cost: float = 0.1,
    ) -> "ReallocationEconomy":
        """Build an $N\\times S$ :class:`ReallocationEconomy` from a :class:`TradeCalibrationResult`."""
        n_c = int(calib.n_countries)
        n_s = int(calib.n_sectors)
        c_codes = tuple(calib.country_codes) if getattr(calib, "country_codes", None) else tuple(
            f"C{i:02d}" for i in range(n_c)
        )
        s_codes = tuple(calib.sector_codes) if getattr(calib, "sector_codes", None) else tuple(
            f"S{j:02d}" for j in range(n_s)
        )
        alpha_cap = float(np.clip(np.mean(np.asarray(calib.alpha, dtype=float)), 0.05, 0.95))
        l_sup = np.maximum(np.asarray(calib.l_endow, dtype=float).ravel(), 1e-6)
        afd = np.asarray(calib.afd, dtype=float)[:, 0, :].reshape(n_c, n_s, n_c)  # [origin, sector, dest]
        ow = np.transpose(afd, (2, 1, 0)).copy()  # [importer, sector, origin]
        ow = np.maximum(ow, 1e-4)
        sec_tot = ow.sum(axis=-1)
        sw = sec_tot / np.sum(sec_tot, axis=1, keepdims=True)
        ow = ow / np.sum(ow, axis=-1, keepdims=True)
        return cls(
            countries=c_codes,
            sectors=s_codes,
            beta=beta,
            delta=delta,
            capital_share=alpha_cap,
            risk_aversion=risk_aversion,
            trade_elasticity=trade_elasticity,
            capital_cost=capital_cost,
            labor_cost=labor_cost,
            sourcing_cost=sourcing_cost,
            sector_weights=sw,
            origin_weights=ow,
            labor_supply=l_sup,
        )


class ReallocationSolveError(RuntimeError):
    """An unaccepted numerical attempt, with diagnostics and final coordinates."""

    def __init__(self, message: str, diagnostics: Mapping[str, Any], coordinates: np.ndarray | None = None):
        super().__init__(message)
        self.diagnostics = _freeze_metadata(diagnostics)
        self.coordinates = None if coordinates is None else _array(coordinates, "failed coordinates")


class _Report:
    def to_frame(self) -> pd.DataFrame:
        raise NotImplementedError

    def to_markdown(self) -> str:
        return _df_to_markdown(self.to_frame())

    def to_latex(self) -> str:
        return _df_to_latex(self.to_frame())

    def to_typst(self) -> str:
        return _df_to_typst(self.to_frame())


def _freeze(values: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
    return _freeze_metadata({name: _array(value, name) for name, value in values.items()})


def _validate_tariff_shape(economy: ReallocationEconomy, arr: np.ndarray, *, path: bool) -> np.ndarray:
    n_c, n_s = economy.n_countries, economy.n_sectors
    if np.any(arr < 0):
        raise ValueError("tariffs require nonnegative rates")
    if path:
        if arr.ndim not in (3, 4) or not (2 <= len(arr) <= 2000):
            raise ValueError(
                "tariffs require nonnegative (time, country, sector) or (time, country, sector, origin) rates; horizon 2..2000"
            )
        if arr.ndim == 3 and arr.shape[1:] != (n_c, n_s):
            raise ValueError(f"tariffs must have shape (T, {n_c}, {n_s}) or (T, {n_c}, {n_s}, {n_c})")
        if arr.ndim == 4:
            if arr.shape[1:] != (n_c, n_s, n_c):
                raise ValueError(f"bilateral tariffs must have shape (T, {n_c}, {n_s}, {n_c})")
            if not np.all(arr[:, np.arange(n_c), :, np.arange(n_c)] == 0.0):
                raise ValueError("domestic tariff diagonal tariffs[:, c, :, c] must be zero")
    else:
        if arr.ndim not in (2, 3):
            raise ValueError(
                f"stationary tariffs must have shape ({n_c}, {n_s}) or ({n_c}, {n_s}, {n_c})"
            )
        if arr.ndim == 2 and arr.shape != (n_c, n_s):
            raise ValueError(f"stationary tariffs must have shape ({n_c}, {n_s})")
        if arr.ndim == 3:
            if arr.shape != (n_c, n_s, n_c):
                raise ValueError(f"bilateral stationary tariffs must have shape ({n_c}, {n_s}, {n_c})")
            if not np.all(arr[np.arange(n_c), :, np.arange(n_c)] == 0.0):
                raise ValueError("domestic tariff diagonal tariffs[c, :, c] must be zero")
    return arr


@dataclass(frozen=True)
class ReallocationSteadyState(_Report):
    economy: ReallocationEconomy
    tariffs: np.ndarray
    coordinates: np.ndarray
    values: Mapping[str, np.ndarray]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        raw_t = _array(self.tariffs, "tariffs")
        _validate_tariff_shape(self.economy, raw_t, path=False)
        object.__setattr__(self, "tariffs", raw_t)
        object.__setattr__(self, "coordinates", _array(self.coordinates, "coordinates", (self.economy.state_size,)))
        object.__setattr__(self, "values", _freeze(self.values))
        object.__setattr__(self, "diagnostics", _freeze_metadata(self.diagnostics))

    @property
    def converged(self) -> bool:
        return bool(self.diagnostics.get("accepted", False))

    def to_frame(self) -> pd.DataFrame:
        return _country_frame(self.economy, {k: v[None] for k, v in self.values.items()}).droplevel("date")


@dataclass(frozen=True)
class ReallocationTransitionResult(_Report, _TabularResultMixin):
    economy: ReallocationEconomy
    initial: ReallocationSteadyState
    terminal: ReallocationSteadyState
    tariffs: np.ndarray
    coordinates: np.ndarray
    paths: Mapping[str, np.ndarray]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "tariffs", _array(self.tariffs, "tariffs"))
        object.__setattr__(self, "coordinates", _array(self.coordinates, "coordinates"))
        object.__setattr__(self, "paths", _freeze(self.paths))
        object.__setattr__(self, "diagnostics", _freeze_metadata(self.diagnostics))

    @property
    def converged(self) -> bool:
        """Finite equations and accounting only; inspect the horizon ladder."""
        return bool(self.diagnostics.get("accepted", False))

    @property
    def capital_path(self) -> np.ndarray:
        return _array(
            np.concatenate([self.initial.values["capital"][None], self.paths["capital_next"]]),
            "capital path",
        )

    @property
    def welfare(self) -> pd.DataFrame:
        return _welfare(self)

    def to_frame(self) -> pd.DataFrame:
        return _country_frame(self.economy, self.paths)

    def sector_frame(self) -> pd.DataFrame:
        T = len(self.tariffs)
        index = pd.MultiIndex.from_product(
            [range(T), self.economy.countries, self.economy.sectors],
            names=["date", "country", "sector"],
        )
        names = (
            "producer_prices",
            "output",
            "capital",
            "capital_next",
            "investment",
            "labor",
            "wages",
            "rentals",
            "capital_costs",
            "sourcing_costs",
            "import_shares",
        )
        cols: dict[str, np.ndarray] = {name: self.paths[name].ravel() for name in names}
        slr = self.paths["supplier_log_ratio"]
        cols["supplier_log_ratio"] = (slr.mean(axis=-1) if slr.ndim == 4 else slr).ravel()
        ordered = (
            "producer_prices",
            "output",
            "capital",
            "capital_next",
            "investment",
            "labor",
            "wages",
            "rentals",
            "supplier_log_ratio",
            "capital_costs",
            "sourcing_costs",
            "import_shares",
        )
        frame = pd.DataFrame({k: cols[k] for k in ordered}, index=index)
        frame["real_wage"] = (self.paths["wages"] / self.paths["price_index"][..., None]).ravel()
        frame["labor_income"] = (self.paths["wages"] * self.paths["labor"]).ravel()
        return frame


def _country_frame(model: ReallocationEconomy, paths: Mapping[str, np.ndarray]) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [range(len(paths["consumption"])), model.countries],
        names=["date", "country"],
    )
    frame = pd.DataFrame(
        {
            name: paths[name].ravel()
            for name in (
                "consumption",
                "price_index",
                "gross_absorption",
                "tariff_revenue",
                "rebates",
                "labor_costs",
            )
        },
        index=index,
    )
    for name in ("investment", "capital_costs", "sourcing_costs"):
        frame[name] = paths[name].sum(axis=-1).ravel()
    frame["real_gdp"] = (
        np.sum(paths["producer_prices"] * paths["output"], axis=-1) / paths["price_index"]
    ).ravel()
    return frame


def _baseline_origin_weights(model: ReallocationEconomy) -> np.ndarray:
    """Return ``(N, S, N)`` positive CES origin weights summing to one over ``axis=-1``."""
    if model.origin_weights is not None:
        return model.origin_weights
    assert model.home_shares is not None
    n_c, n_s = model.n_countries, model.n_sectors
    f_mask = _foreign_mask(n_c)  # (N, 1, N)
    hs = model.home_shares[..., None]  # (N, S, 1)
    return np.where(f_mask, (1.0 - hs) / (n_c - 1), hs)


def _expand_tariffs(model: ReallocationEconomy, tariffs_t: np.ndarray) -> np.ndarray:
    """Return ``(T, N, S, N)`` bilateral foreign tariff rates ``[time, importer, sector, exporter]``."""
    n_c = model.n_countries
    if tariffs_t.ndim == 4:
        return tariffs_t
    return tariffs_t[..., None] * _foreign_mask(n_c)[None, ...]


def _recipes_general(model: ReallocationEconomy, r_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(q, weights)`` of shape ``(T, N, S, N)`` from ``r_raw`` of shape ``(T, N, S, N - 1)``."""
    T = r_raw.shape[0]
    n_c, n_s = model.n_countries, model.n_sectors
    f_idx = _foreign_indices(n_c)
    r_full = np.zeros((T, n_c, n_s, n_c), dtype=r_raw.dtype)
    for c in range(n_c):
        for k_f, o_idx in enumerate(f_idx[c]):
            r_full[:, c, :, int(o_idx)] = r_raw[:, c, :, k_f]
    alpha = _baseline_origin_weights(model)
    rho = (model.trade_elasticity - 1.0) / model.trade_elasticity
    if rho == 0.0:
        normalizer = np.sum(alpha[None, ...] * r_full, axis=-1)
        weights = np.broadcast_to(alpha[None, ...], (T, n_c, n_s, n_c))
    else:
        terms = np.log(alpha)[None, ...] + rho * r_full
        if abs(rho) < 1e-5:
            log_sum = np.log1p(np.sum(alpha[None, ...] * np.expm1(rho * r_full), axis=-1))
        else:
            shift = terms.real.max(axis=-1)
            log_sum = shift + np.log(np.exp(terms - shift[..., None]).sum(axis=-1))
        normalizer = log_sum / rho
        weights = np.exp(terms - log_sum[..., None])
    q = alpha[None, ...] * np.exp(r_full - normalizer[..., None])
    return q, weights


def _state(
    model: ReallocationEconomy,
    z: np.ndarray,
    tariffs: np.ndarray,
    initial: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    assert model.productivity is not None
    assert model.sector_weights is not None
    assert model.labor_supply is not None
    T = len(z)
    n_c, n_s = model.n_countries, model.n_sectors
    ns = n_c * n_s
    i_p1 = ns
    i_c1 = i_p1 + n_c
    i_k1 = i_c1 + ns
    i_l1 = i_k1 + n_c * (n_s - 1)

    p = np.exp(z[:, :i_p1]).reshape(T, n_c, n_s)
    C = np.exp(z[:, i_p1:i_c1])
    Knext = np.exp(z[:, i_c1:i_k1]).reshape(T, n_c, n_s)

    eta = z[:, i_k1:i_l1].reshape(T, n_c, n_s - 1)
    if n_s == 2:
        share0 = 1.0 / (1.0 + np.exp(-eta[:, :, 0]))
        L = model.labor_supply[None, :, None] * np.stack([share0, 1.0 - share0], axis=-1)
    else:
        eta_full = np.concatenate([eta, np.zeros((T, n_c, 1), dtype=z.dtype)], axis=-1)
        shift_l = eta_full.real.max(axis=-1, keepdims=True)
        exp_l = np.exp(eta_full - shift_l)
        L = model.labor_supply[None, :, None] * (exp_l / np.sum(exp_l, axis=-1, keepdims=True))

    r_raw = z[:, i_l1:].reshape(T, n_c, n_s, n_c - 1)
    K = Knext if initial is None else np.concatenate([initial["capital"][None], Knext[:-1]])
    Lprev = L if initial is None else np.concatenate([initial["labor"][None], L[:-1]])
    if initial is None:
        r_prev_raw = r_raw
    else:
        r_init = np.asarray(initial["supplier_log_ratio"]).reshape(1, n_c, n_s, n_c - 1)
        r_prev_raw = np.concatenate([r_init, r_raw[:-1]])

    g = Knext / K - 1.0
    I = Knext - (1.0 - model.delta) * K
    costK = (model.capital_cost / 2.0) * K * (g ** 2)
    costL = (model.labor_cost / 2.0) * np.sum((L - Lprev) ** 2, axis=-1) / model.labor_supply
    costQ = (
        (model.sourcing_cost / 2.0)
        * model.labor_supply[:, None]
        * model.sector_weights
        * np.sum((r_raw - r_prev_raw) ** 2, axis=-1)
    )
    A = C + np.sum(I + costK + costQ, axis=-1) + costL
    Y = model.productivity * (K ** model.capital_share) * (L ** (1.0 - model.capital_share))
    wage = (1.0 - model.capital_share) * p * Y / L
    rental = model.capital_share * p * Y / K

    q, weights = _recipes_general(model, r_raw)
    tariffs_4d = _expand_tariffs(model, tariffs)  # (T, N, S, N)
    f_mask = _foreign_mask(n_c)[None, ...]  # (1, N, 1, N)
    origin_prices = p.transpose(0, 2, 1)[:, None, :, :]  # (T, 1, S, N)
    delivered = origin_prices * (1.0 + tariffs_4d)
    Ps = np.sum(delivered * q, axis=-1)
    Pc = np.exp(np.sum(model.sector_weights * np.log(Ps), axis=-1))
    X = model.sector_weights * Pc[..., None] * A[..., None] / Ps
    bilateral = X[..., None] * q
    revenue = np.sum(tariffs_4d * origin_prices * bilateral, axis=(2, 3))
    imports = np.sum(delivered * q * f_mask, axis=-1) / Ps

    f_idx = _foreign_indices(n_c)
    deliv_share = (delivered * q) / Ps[..., None] - weights
    price_deriv = np.empty((T, n_c, n_s, n_c - 1), dtype=z.dtype)
    for c in range(n_c):
        for k_f, o_idx in enumerate(f_idx[c]):
            price_deriv[:, c, :, k_f] = deliv_share[:, c, :, int(o_idx)]

    r_out = r_raw[:, :, :, 0] if n_c == 2 else r_raw
    return dict(
        producer_prices=p,
        consumption=C,
        capital=K,
        capital_next=Knext,
        labor=L,
        supplier_log_ratio=r_out,
        output=Y,
        wages=wage,
        rentals=rental,
        investment=I,
        capital_costs=costK,
        labor_costs=costL,
        sourcing_costs=costQ,
        gross_absorption=A,
        recipes=q,
        sector_absorption=X,
        bilateral_quantities=bilateral,
        sector_prices=Ps,
        price_index=Pc,
        tariff_revenue=revenue,
        rebates=revenue.copy(),
        import_shares=imports,
        capital_q=1.0 + model.capital_cost * g,
        _price_derivative=price_deriv,
        _r_raw=r_raw,
    )


def _scales(model: ReallocationEconomy, v: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    assert model.labor_supply is not None
    return dict(
        goods=v["output"],
        budget=v["price_index"] * v["gross_absorption"],
        labor=np.mean(v["wages"], axis=-1) / v["price_index"],
        source=v["gross_absorption"] / model.labor_supply,
    )


def _equations(
    model: ReallocationEconomy,
    flat: np.ndarray,
    tariffs: np.ndarray,
    scales: Mapping[str, np.ndarray],
    initial: Mapping[str, np.ndarray] | None = None,
    terminal: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    assert model.labor_supply is not None
    n_c, n_s = model.n_countries, model.n_sectors
    ns = n_c * n_s
    size = model.state_size
    z = flat.reshape(-1, size)
    v = _state(model, z, tariffs, initial)
    C, Pc, L, r_raw = v["consumption"], v["price_index"], v["labor"], v["_r_raw"]

    labor = (v["wages"][:, :, :-1] - v["wages"][:, :, -1:]) / Pc[:, :, None]
    source = (v["gross_absorption"][:, :, None, None] / model.labor_supply[None, :, None, None]) * v["_price_derivative"]
    if initial is None:
        capital = 1.0 - model.beta * (v["rentals"] / Pc[..., None] + 1.0 - model.delta)
    else:
        assert terminal is not None
        m = model.beta * (C[1:] / C[:-1]) ** (-model.risk_aversion)
        g = v["capital_next"] / v["capital"] - 1.0
        capital = np.empty_like(g)
        capital[:-1] = v["capital_q"][:-1] - m[..., None] * (
            v["rentals"][1:] / Pc[1:, :, None]
            + 1.0
            - model.delta
            + model.capital_cost * (g[1:] + (g[1:] ** 2) / 2.0)
        )
        capital[-1] = v["capital_q"][-1] - (terminal["consumption"] / C[-1])[:, None] ** (-model.risk_aversion)

        L_prev = np.concatenate([initial["labor"][None], L[:-1]], axis=0)
        dl_all = (L - L_prev) / model.labor_supply[None, :, None]
        dl_rel = dl_all[:, :, :-1] - dl_all[:, :, -1:]
        labor = labor - model.labor_cost * dl_rel
        labor[:-1] = labor[:-1] + m[:, :, None] * model.labor_cost * dl_rel[1:]

        r_init = np.asarray(initial["supplier_log_ratio"]).reshape(1, n_c, n_s, n_c - 1)
        dr = r_raw - np.concatenate([r_init, r_raw[:-1]], axis=0)
        source = source + model.sourcing_cost * dr
        source[:-1] = source[:-1] - m[:, :, None, None] * model.sourcing_cost * dr[1:]

    goods = v["output"] - v["bilateral_quantities"].sum(axis=1).transpose(0, 2, 1)
    budgets = (
        Pc * v["gross_absorption"]
        - np.sum(v["wages"] * L + v["rentals"] * v["capital"], axis=-1)
        - v["rebates"]
    )
    i_p1 = ns
    i_c1 = i_p1 + n_c
    i_k1 = i_c1 + ns
    i_l1 = i_k1 + n_c * (n_s - 1)

    residual = np.empty_like(z)
    residual[:, :i_p1] = (goods / scales["goods"]).reshape(-1, ns)
    residual[:, i_p1:i_c1] = budgets / scales["budget"]
    residual[:, i_c1 - 1] = z[:, i_p1 - 1]  # Redundant country (N-1) Walras budget replaced by numeraire log p[N-1, S-1] = 0.
    residual[:, i_c1:i_k1] = capital.reshape(-1, ns)
    residual[:, i_k1:i_l1] = (labor / scales["labor"][None, :, None]).reshape(-1, n_c * (n_s - 1))
    residual[:, i_l1:] = (source / scales["source"][None, :, None, None]).reshape(-1, ns * (n_c - 1))
    return residual.ravel()


def _jacobian(fun: Callable[[np.ndarray], np.ndarray], horizon: int, size: int | None = None) -> Callable[[np.ndarray], sparse.csr_matrix]:
    """Disjoint complex-step colors for three adjacent ``size``-column blocks."""
    cache: dict[int, tuple[sparse.csr_matrix, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {}

    def _compile(block_size: int) -> tuple[sparse.csr_matrix, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        if block_size in cache:
            return cache[block_size]
        bands = sparse.diags(
            [np.ones(horizon - 1), np.ones(horizon), np.ones(horizon - 1)],
            [-1, 0, 1],
            shape=(horizon, horizon),
            format="csr",
        )
        pattern = sparse.kron(bands, np.ones((block_size, block_size)), format="csr")
        rows = np.repeat(np.arange(horizon * block_size), np.diff(pattern.indptr))
        groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for phase in range(min(horizon, 3)):
            for j in range(block_size):
                columns = np.arange(phase, horizon, 3) * block_size + j
                locations = np.flatnonzero(
                    (pattern.indices % block_size == j) & ((pattern.indices // block_size) % 3 == phase)
                )
                groups.append((columns, locations, rows[locations]))
        cache[block_size] = (pattern, groups)
        return pattern, groups

    if size is not None:
        _compile(size)

    def jac(x: np.ndarray) -> sparse.csr_matrix:
        b_size = int(size) if size is not None else (int(np.asarray(x).size) // horizon)
        pattern, groups = _compile(b_size)
        matrix = pattern.copy()
        for columns, locations, affected_rows in groups:
            direction = np.array(x, dtype=complex)
            direction[columns] += 1e-25j
            matrix.data[locations] = np.imag(fun(direction))[affected_rows] / 1e-25
        return matrix

    return jac


def _guess(model: ReallocationEconomy) -> np.ndarray:
    assert model.productivity is not None
    assert model.sector_weights is not None
    assert model.labor_supply is not None
    n_c, n_s = model.n_countries, model.n_sectors
    ns = n_c * n_s
    a = model.capital_share
    rental = 1.0 / model.beta - 1.0 + model.delta
    productivity = float(np.exp(np.mean(np.log(model.productivity))))
    wage = (1.0 - a) * (productivity * (a / rental) ** a) ** (1.0 / (1.0 - a))
    output = wage * model.labor_supply / (1.0 - a)
    capital = a * output[:, None] * model.sector_weights / rental
    consumption = output - model.delta * capital.sum(axis=-1)
    labor_ratios = np.log(model.sector_weights[:, :-1] / model.sector_weights[:, -1:]).ravel()
    return np.r_[
        np.zeros(ns),
        np.log(consumption),
        np.log(capital).ravel(),
        labor_ratios,
        np.zeros(ns * (n_c - 1)),
    ]


def _options(tolerance: float, max_evaluations: int) -> tuple[float, int]:
    tol = _number(tolerance, "tolerance")
    if not 0 < tol <= 1e-5:
        raise ValueError("tolerance must lie in (0, 1e-5]")
    return tol, _integer(max_evaluations, "max_evaluations")


def _optimize(
    fun: Callable[[np.ndarray], np.ndarray],
    start: np.ndarray,
    tolerance: float,
    max_evaluations: int,
    *,
    state_size: int = _SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not np.isfinite(start).all() or np.max(abs(start)) >= _BOUND:
        raise ValueError("initial coordinates exceed the numerical domain (-30, 30)")
    T = start.size // state_size
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            solution = least_squares(
                fun,
                start.ravel(),
                jac=_jacobian(fun, T, size=state_size),
                bounds=(-_BOUND, _BOUND),
                x_scale="jac",
                tr_solver="lsmr",
                tr_options=dict(atol=1e-12, btol=1e-12),
                ftol=1e-13,
                xtol=1e-13,
                gtol=min(1e-11, tolerance * 0.01),
                max_nfev=max_evaluations,
            )
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ReallocationSolveError(
            f"trade solver numerical failure: {exc}",
            dict(
                accepted=False,
                stage="numerical_solve",
                error_type=type(exc).__name__,
                error=str(exc),
                max_evaluations=max_evaluations,
            ),
            start,
        ) from exc
    norm = float(np.max(abs(fun(solution.x))))
    near_bound = bool(np.max(abs(solution.x)) > _BOUND - 0.01)
    report: dict[str, Any] = dict(
        accepted=bool(solution.success and np.isfinite(norm) and norm <= tolerance and not near_bound),
        solver_success=bool(solution.success),
        solver_message=str(solution.message),
        solver_status=int(solution.status),
        evaluations=int(solution.nfev),
        residual_max_abs=norm,
        tolerance=tolerance,
        numerical_bound_active=near_bound,
        jacobian="block-tridiagonal complex-step",
        max_evaluations=max_evaluations,
    )
    if not report["accepted"]:
        raise ReallocationSolveError(
            f"trade reallocation solve not accepted: {solution.message}; residual={norm:.3g}",
            report,
            solution.x,
        )
    return solution.x.reshape(T, state_size), report


def _tariffs(economy: ReallocationEconomy, value: Any, *, path: bool) -> np.ndarray:
    out = _array(value, "tariffs")
    return _validate_tariff_shape(economy, out, path=path)


def _audit_general(
    result: ReallocationSteadyState | ReallocationTransitionResult,
    *,
    tolerance: float,
) -> dict[str, Any]:
    """Independent physical, accounting, external-balance and FOC certificate for general $N\\times S$."""
    try:
        if not isinstance(result.economy, ReallocationEconomy):
            raise ValueError("invalid economy")
        model = result.economy
        assert model.productivity is not None
        assert model.sector_weights is not None
        assert model.labor_supply is not None
        n_c, n_s = model.n_countries, model.n_sectors
        size = model.state_size
        rates_raw, coordinates_raw = result.tariffs, result.coordinates
        prefix: tuple[int, ...]
        if isinstance(result, ReallocationSteadyState):
            stationary = True
            prefix, values_map = (), result.values
            init_values: Mapping[str, np.ndarray] | None = None
            term_values: Mapping[str, np.ndarray] | None = None
            _validate_tariff_shape(model, rates_raw, path=False)
        else:
            stationary = False
            _validate_tariff_shape(model, rates_raw, path=True)
            prefix, values_map = (len(rates_raw),), result.paths
            init_values = result.initial.values
            term_values = result.terminal.values
        if coordinates_raw.shape != (*prefix, size) or not np.isfinite(coordinates_raw).all():
            raise ValueError("invalid or nonfinite coordinates")
        if not np.isfinite(rates_raw).all():
            raise ValueError("nonfinite tariffs")

        country_keys = ("consumption", "labor_costs", "gross_absorption", "price_index", "tariff_revenue", "rebates")
        sector_keys = (
            "producer_prices",
            "capital",
            "capital_next",
            "labor",
            "output",
            "wages",
            "rentals",
            "investment",
            "capital_costs",
            "sourcing_costs",
            "sector_absorption",
            "sector_prices",
            "import_shares",
            "capital_q",
        )
        slr_shape = (2, 2) if n_c == 2 and n_s == 2 else ((n_c, n_s) if n_c == 2 else (n_c, n_s, n_c - 1))
        for names, shp in (
            (country_keys, (n_c,)),
            (sector_keys, (n_c, n_s)),
            (("supplier_log_ratio",), slr_shape),
            (("recipes", "bilateral_quantities"), (n_c, n_s, n_c)),
        ):
            for name in names:
                if (
                    name not in values_map
                    or values_map[name].shape != (*prefix, *shp)
                    or not np.isfinite(values_map[name]).all()
                ):
                    raise ValueError(f"missing, malformed or nonfinite retained flow: {name}")

        if isinstance(result, ReallocationTransitionResult):
            for b_name in ("initial", "terminal"):
                boundary = getattr(result, b_name)
                if (
                    not isinstance(boundary, ReallocationSteadyState)
                    or not isinstance(boundary.economy, ReallocationEconomy)
                    or boundary.economy.fingerprint != model.fingerprint
                    or not audit_reallocation(boundary, tolerance=tolerance)["accepted"]
                ):
                    raise ValueError(f"invalid {b_name} boundary or economy")
            if not np.array_equal(result.terminal.tariffs, rates_raw[-1]):
                raise ValueError("terminal tariffs do not match final policy")

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            v = {k: x[None] for k, x in values_map.items()} if stationary else values_map
            rates = rates_raw[None] if stationary else rates_raw
            coordinates = coordinates_raw[None] if stationary else coordinates_raw
            T = len(rates)
            p, C, K, Knext, L = (
                v[k] for k in ("producer_prices", "consumption", "capital", "capital_next", "labor")
            )
            r_raw = v["supplier_log_ratio"].reshape(T, n_c, n_s, n_c - 1)
            P, Ps, q, X, Q, Y = (
                v[k]
                for k in (
                    "price_index",
                    "sector_prices",
                    "recipes",
                    "sector_absorption",
                    "bilateral_quantities",
                    "output",
                )
            )
            positive = (p, C, K, Knext, L, P, Ps, q, X, Q, Y, v["wages"], v["rentals"], v["capital_q"])
            if (
                any(not np.isfinite(x).all() or np.min(x) <= 0 for x in positive)
                or np.min(rates) < 0
                or np.min(v["gross_absorption"]) <= 0
            ):
                return dict(
                    accepted=False,
                    max_error=None,
                    checks={"positive_domain": False},
                    reason="nonpositive price, quantity, marginal capital value, or negative tariff",
                )

            errors: dict[str, np.ndarray] = {}

            def check(name: str, left: Any, right: Any = 0.0) -> None:
                a_arr, b_arr = np.asarray(left), np.asarray(right)
                delta = abs(a_arr - b_arr) / (1.0 + abs(a_arr) + abs(b_arr))
                errors[name] = np.max(
                    np.broadcast_to(delta, (T, *delta.shape[1:])).reshape(T, -1),
                    axis=1,
                )

            check("numeraire", p[:, n_c - 1, n_s - 1], 1.0)
            check("labor_mass", L.sum(axis=-1), model.labor_supply)
            check("production", Y, model.productivity * (K ** model.capital_share) * (L ** (1.0 - model.capital_share)))
            check("wage_marginal_product", v["wages"] * L, (1.0 - model.capital_share) * p * Y)
            check("capital_marginal_product", v["rentals"] * K, model.capital_share * p * Y)
            check("factor_payments", v["wages"] * L + v["rentals"] * K, p * Y)

            alpha = _baseline_origin_weights(model)
            log_ratio = np.log(q / alpha[None, ...])
            rho = (model.trade_elasticity - 1.0) / model.trade_elasticity
            if rho == 0.0:
                log_output = np.sum(alpha[None, ...] * log_ratio, axis=-1)
                weights = np.broadcast_to(alpha[None, ...], q.shape)
            else:
                terms = np.log(alpha)[None, ...] + rho * log_ratio
                shift = terms.max(axis=-1)
                log_sum = shift + np.log(np.exp(terms - shift[..., None]).sum(axis=-1))
                if abs(rho) < 1e-5:
                    log_sum = np.log1p(np.sum(alpha[None, ...] * np.expm1(rho * log_ratio), axis=-1))
                log_output = log_sum / rho
                weights = np.exp(terms - log_sum[..., None])
            check("ces_unit_output", log_output)

            f_idx = _foreign_indices(n_c)
            rebuilt_r = np.empty((T, n_c, n_s, n_c - 1), dtype=float)
            for c in range(n_c):
                for k_f, o_idx in enumerate(f_idx[c]):
                    rebuilt_r[:, c, :, k_f] = log_ratio[:, c, :, int(o_idx)] - log_ratio[:, c, :, c]
            check("supplier_ratio", rebuilt_r, r_raw)

            rates_4d = _expand_tariffs(model, rates)
            f_mask = _foreign_mask(n_c)[None, ...]
            origin_p = p.transpose(0, 2, 1)[:, None, :, :]
            delivered = origin_p * (1.0 + rates_4d)
            check("sector_price", Ps, np.sum(delivered * q, axis=-1))
            check("composite_price", np.log(P), np.sum(model.sector_weights * np.log(Ps), axis=-1))
            check("sector_expenditure", Ps * X, model.sector_weights * P[..., None] * v["gross_absorption"][..., None])
            check("bilateral_deliveries", Q, X[..., None] * q)
            check("goods_markets", Y, Q.sum(axis=1).transpose(0, 2, 1))
            check("import_share", v["import_shares"], np.sum(delivered * Q * f_mask, axis=-1) / (Ps * X))

            if init_values is None:
                Lprev = L
                rprev = r_raw
                inherited = Knext
            else:
                Lprev = np.concatenate([init_values["labor"][None], L[:-1]])
                rprev = np.concatenate(
                    [init_values["supplier_log_ratio"].reshape(1, n_c, n_s, n_c - 1), r_raw[:-1]]
                )
                inherited = np.concatenate([init_values["capital"][None], Knext[:-1]])
            check("inherited_capital", K, inherited)
            investment = Knext - (1.0 - model.delta) * K
            growth = Knext / K - 1.0
            costK = 0.5 * model.capital_cost * ((Knext - K) ** 2) / K
            costL = 0.5 * model.labor_cost * np.sum(((L - Lprev) / model.labor_supply[:, None]) ** 2, axis=-1) * model.labor_supply
            costQ = (
                0.5
                * model.sourcing_cost
                * model.labor_supply[:, None]
                * model.sector_weights
                * np.sum((r_raw - rprev) ** 2, axis=-1)
            )
            check("capital_law", Knext, (1.0 - model.delta) * K + v["investment"])
            check("capital_adjustment_resources", v["capital_costs"], costK)
            check("labor_adjustment_resources", v["labor_costs"], costL)
            check("sourcing_adjustment_resources", v["sourcing_costs"], costQ)

            absorption = C + np.sum(investment + costK + costQ, axis=-1) + costL
            composite = np.exp(np.sum(model.sector_weights * np.log(X / model.sector_weights), axis=-1))
            check("physical_resources", composite, absorption)
            check("recorded_absorption", v["gross_absorption"], absorption)

            receipts = np.sum(rates_4d * Q * origin_p, axis=(2, 3))
            check("tariff_receipts", v["tariff_revenue"], receipts)
            check("government_budget", v["rebates"], receipts)
            income = np.sum(v["wages"] * L + v["rentals"] * K, axis=-1) + receipts
            check("all_household_budgets", income, P * absorption)
            for c in range(n_c):
                imports_c = np.zeros(T, dtype=float)
                exports_c = np.zeros(T, dtype=float)
                for o_idx in f_idx[c]:
                    o_i = int(o_idx)
                    imports_c += np.sum(Q[:, c, :, o_i] * p[:, o_i, :], axis=1)
                    exports_c += np.sum(Q[:, o_i, :, c] * p[:, c, :], axis=1)
                check(f"external_balance_{c}", imports_c, exports_c)

            qK = 1.0 + model.capital_cost * growth
            check("capital_marginal_cost", v["capital_q"], qK)
            wage_gain = (v["wages"][:, :, :-1] - v["wages"][:, :, -1:]) / P[:, :, None]
            deliv_share = (delivered * q) / Ps[..., None] - weights
            dlogP = np.empty((T, n_c, n_s, n_c - 1), dtype=float)
            for c in range(n_c):
                for k_f, o_idx in enumerate(f_idx[c]):
                    dlogP[:, c, :, k_f] = deliv_share[:, c, :, int(o_idx)]
            sourcing_gain = (absorption[:, :, None, None] / model.labor_supply[None, :, None, None]) * dlogP
            if term_values is None:
                check("capital_euler", qK, model.beta * (v["rentals"] / P[..., None] + 1.0 - model.delta))
                check("labor_optimality", wage_gain)
                check("sourcing_optimality", sourcing_gain)
            else:
                discount = model.beta * (C[1:] / C[:-1]) ** (-model.risk_aversion)
                marginal_return = (
                    v["rentals"][1:] / P[1:, :, None]
                    + 1.0
                    - model.delta
                    + (model.capital_cost / 2.0) * ((Knext[1:] / K[1:]) ** 2 - 1.0)
                )
                future_value = np.concatenate(
                    [
                        discount[..., None] * marginal_return,
                        np.broadcast_to(
                            (term_values["consumption"] / C[-1])[:, None] ** (-model.risk_aversion),
                            (n_c, n_s),
                        )[None],
                    ]
                )
                check("capital_euler_and_boundary", qK, future_value)

                dl_all = (L - Lprev) / model.labor_supply[None, :, None]
                labor_charge = model.labor_cost * (dl_all[:, :, :-1] - dl_all[:, :, -1:])
                labor_credit = np.concatenate(
                    [discount[:, :, None] * labor_charge[1:], np.zeros((1, n_c, n_s - 1))]
                )
                check("labor_optimality", wage_gain + labor_credit, labor_charge)

                source_charge = model.sourcing_cost * (r_raw - rprev)
                source_credit = np.concatenate(
                    [discount[:, :, None, None] * source_charge[1:], np.zeros((1, n_c, n_s, n_c - 1))]
                )
                check("sourcing_optimality", sourcing_gain + source_charge, source_credit)

            ns = n_c * n_s
            rebuilt = np.column_stack(
                [
                    np.log(p).reshape(T, ns),
                    np.log(C),
                    np.log(Knext).reshape(T, ns),
                    np.log(L[:, :, :-1] / L[:, :, -1:]).reshape(T, n_c * (n_s - 1)),
                    r_raw.reshape(T, ns * (n_c - 1)),
                ]
            )
            check("coordinate_consistency", coordinates, rebuilt)
            table = np.column_stack(list(errors.values()))
            maxima = {name: float(np.max(value)) for name, value in errors.items()}
            maximum = float(np.max(table))
            accepted = bool(np.isfinite(table).all() and maximum <= tolerance)
            return dict(
                accepted=accepted,
                max_error=maximum,
                checks=maxima,
                check_names=tuple(errors),
                period_errors=table,
                tolerance=tolerance,
                minimum_investment=float(np.min(investment)),
                investment_is_reversible=True,
                scope="retained physical quantities, all budgets, fiscal accounts and local FOCs",
            )
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, FloatingPointError, OverflowError) as exc:
        return dict(accepted=False, max_error=None, checks={}, reason=str(exc), tolerance=tolerance)


def audit_reallocation(
    result: ReallocationSteadyState | ReallocationTransitionResult,
    *,
    tolerance: float = 1e-8,
) -> dict[str, Any]:
    """Reconstruct quantities, factor/budget/fiscal accounts and each FOC.

    This uses the retained economic arrays, not the solver's residual vector.
    The omitted national budget and all external balances are included.
    """
    tol = _options(tolerance, 1)[0]
    if isinstance(result, (ReallocationSteadyState, ReallocationTransitionResult)):
        econ = getattr(result, "economy", None)
        t_arr = getattr(result, "tariffs", None)
        expected_ndim = 2 if isinstance(result, ReallocationSteadyState) else 3
        if (
            isinstance(econ, ReallocationEconomy)
            and econ.is_legacy_2x2
            and isinstance(t_arr, np.ndarray)
            and t_arr.ndim == expected_ndim
        ):
            from ._reallocation_audit import audit

            return audit(result, tolerance=tol)
    return _audit_general(result, tolerance=tol)


def solve_reallocation_steady_state(
    economy: ReallocationEconomy,
    tariffs: Any = None,
    *,
    tolerance: float = 1e-8,
    max_evaluations: int = 200,
    start: np.ndarray | None = None,
) -> ReallocationSteadyState:
    """Solve a stationary competitive equilibrium and independently audit it."""
    tol, budget = _options(tolerance, max_evaluations)
    n_c, n_s = economy.n_countries, economy.n_sectors
    size = economy.state_size
    rates = _tariffs(economy, np.zeros((n_c, n_s)) if tariffs is None else tariffs, path=False)
    z0 = _guess(economy) if start is None else _array(start, "start", (size,))
    reference = {k: v[0] for k, v in _state(economy, _guess(economy)[None], np.zeros((1, n_c, n_s))).items()}
    scales = _scales(economy, reference)
    fun = lambda z: _equations(economy, z, rates[None], scales)
    coordinates, report = _optimize(fun, z0, tol, budget, state_size=size)
    values = {k: v[0] for k, v in _state(economy, coordinates, rates[None]).items() if not k.startswith("_")}
    provisional = ReallocationSteadyState(economy, rates, coordinates[0], values, report)
    certificate = audit_reallocation(provisional, tolerance=tol)
    report.update(
        audit_max_abs=certificate["max_error"],
        audit_checks=certificate["checks"],
        accepted=certificate["accepted"],
        scope="local stationary equations and accounting",
    )
    if not certificate["accepted"]:
        raise ReallocationSolveError("stationary trade accounting or domain audit failed", report, coordinates[0])
    return ReallocationSteadyState(economy, rates, coordinates[0], values, report)


def _boundary(economy: ReallocationEconomy, value: ReallocationSteadyState, name: str, tol: float) -> None:
    if not isinstance(value, ReallocationSteadyState) or value.economy.fingerprint != economy.fingerprint:
        raise ValueError(f"{name} must use the same economy")
    if not value.converged or not audit_reallocation(value, tolerance=tol)["accepted"]:
        raise ValueError(f"{name} must pass the stationary audit")


def reallocation_stability(steady: ReallocationSteadyState) -> dict[str, Any]:
    """Local stable graph for the stationary second-order equation pencil.

    ``A dz[t-1] + B dz[t] + C dz[t+1] = 0`` gives a ``2 * state_size`` companion
    pencil. A valid graph requires ``state_size`` stable roots, including
    algebraic zero modes for variables without lags.
    """
    _boundary(steady.economy, steady, "steady state", 1e-8)
    model = steady.economy
    n = model.state_size
    tariffs = np.broadcast_to(steady.tariffs, (3, *steady.tariffs.shape))
    fun = lambda z: _equations(model, z, tariffs, _scales(model, steady.values), steady.values, steady.values)
    J = _jacobian(fun, 3, size=n)(np.tile(steady.coordinates, 3)).toarray()
    A, B, C = np.split(J[n : 2 * n], 3, axis=1)
    left = np.block([[-B, -A], [np.eye(n), np.zeros((n, n))]])
    right = np.block([[C, np.zeros((n, n))], [np.zeros((n, n)), np.eye(n)]])
    _, _, alpha, beta, _, Z = ordqz(left, right, sort="iuc", output="real")
    with np.errstate(divide="ignore", invalid="ignore"):
        modulus = abs(alpha / beta)
    stable = int(np.sum(modulus < 1 - 1e-8))
    near_unit = int(np.sum(abs(modulus - 1) < 1e-8))
    singular = bool(np.isnan(modulus).any())
    report: dict[str, Any] = dict(
        stable_graph=False,
        stable_roots=stable,
        required_stable_roots=n,
        near_unit_roots=near_unit,
        singular_pencil=singular,
        lag_rank=int(np.linalg.matrix_rank(A)),
        lead_rank=int(np.linalg.matrix_rank(C)),
        finite_root_moduli=sorted(modulus[np.isfinite(modulus)].tolist()),
        infinite_roots=int(np.isinf(modulus).sum()),
        projection_condition=None,
        quadratic_residual_max_abs=None,
        scope="local stationary stable graph only",
    )
    if stable == n and not near_unit and not singular:
        lower = Z[n:, :n]
        condition = float(np.linalg.cond(lower))
        report["projection_condition"] = condition if np.isfinite(condition) else None
        if np.isfinite(condition) and condition < 1e12:
            H = solve(lower.T, Z[:n, :n].T).T
            error = float(np.max(abs(A + B @ H + C @ H @ H)))
            report["quadratic_residual_max_abs"] = error
            report["stable_graph"] = bool(np.isfinite(error) and error < 1e-8)
    return report


def solve_reallocation_transition(
    economy: ReallocationEconomy,
    tariffs: Any,
    *,
    initial: ReallocationSteadyState | None = None,
    terminal: ReallocationSteadyState | None = None,
    tolerance: float = 1e-8,
    max_evaluations: int = 200,
    start: np.ndarray | None = None,
    require_stable_terminal: bool = True,
) -> ReallocationTransitionResult:
    """Joint $N\\times S$ perfect-foresight path with a linearized stationary terminal value."""
    tol, budget = _options(tolerance, max_evaluations)
    rates = _tariffs(economy, tariffs, path=True)
    zero_t = np.zeros(rates.shape[1:], dtype=float)
    first = solve_reallocation_steady_state(economy, zero_t, tolerance=tol) if initial is None else initial
    last = solve_reallocation_steady_state(economy, rates[-1], tolerance=tol) if terminal is None else terminal
    _boundary(economy, first, "initial", tol)
    _boundary(economy, last, "terminal", tol)
    if not np.array_equal(_expand_tariffs(economy, last.tariffs[None]), _expand_tariffs(economy, rates[-1:])):
        raise ValueError("terminal tariffs must equal the final path policy")
    if last.tariffs.shape != rates[-1].shape:
        last = solve_reallocation_steady_state(economy, rates[-1], tolerance=tol, start=last.coordinates)
    if not isinstance(require_stable_terminal, (bool, np.bool_)):
        raise ValueError("require_stable_terminal must be boolean")
    stability = reallocation_stability(last)
    if require_stable_terminal and not stability["stable_graph"]:
        raise ReallocationSolveError(
            "terminal equilibrium does not identify a local stable graph",
            dict(accepted=False, stage="terminal_stability", terminal_stability=stability),
            last.coordinates,
        )
    T = len(rates)
    size = economy.state_size
    z0 = np.broadcast_to(last.coordinates, (T, size)).copy() if start is None else _array(start, "start", (T, size))
    scales = _scales(economy, first.values)
    fun = lambda z: _equations(economy, z, rates, scales, first.values, last.values)
    coordinates, report = _optimize(fun, z0, tol, budget, state_size=size)
    paths = {k: v for k, v in _state(economy, coordinates, rates, first.values).items() if not k.startswith("_")}
    report.update(
        terminal_gap=float(np.max(abs(coordinates[-1] - last.coordinates))),
        scope="local finite perfect-foresight equations and accounting; horizon accuracy separate",
        terminal_value="first-order stationary continuation in capital; zero lagged labor/sourcing derivatives",
        initial_fingerprint=first.economy.fingerprint,
        terminal_stability=stability,
        stable_terminal_required=bool(require_stable_terminal),
    )
    provisional = ReallocationTransitionResult(economy, first, last, rates, coordinates, paths, report)
    certificate = audit_reallocation(provisional, tolerance=tol)
    report.update(
        audit_max_abs=certificate["max_error"],
        audit_checks=certificate["checks"],
        accepted=certificate["accepted"],
    )
    if not certificate["accepted"]:
        raise ReallocationSolveError("trade transition accounting or domain audit failed", report, coordinates)
    return ReallocationTransitionResult(economy, first, last, rates, coordinates, paths, report)


def _welfare(run: ReallocationTransitionResult) -> pd.DataFrame:
    model, C0, CT = run.economy, run.initial.values["consumption"], run.terminal.values["consumption"]
    T = len(run.tariffs)
    constant_tail = consumption_equivalent_welfare(
        run.paths["consumption"],
        baseline_consumption=C0,
        beta=model.beta,
        risk_aversion=model.risk_aversion,
        terminal_consumption=CT,
    )
    correction = (
        (model.beta ** (T - 1))
        * ((CT / C0) ** (-model.risk_aversion))
        * np.sum(run.paths["capital_next"][-1] - run.terminal.values["capital"], axis=-1)
        / C0
    )
    utility = constant_tail.normalized_lifetime_utility + correction
    average = (1.0 - model.beta) * utility
    power = 1.0 - model.risk_aversion
    if power == 0:
        log_equivalent = average
    else:
        if np.any(1.0 + power * average <= 0):
            raise ValueError("linear terminal value leaves the CRRA welfare domain")
        log_equivalent = np.log1p(power * average) / power
    with np.errstate(over="raise", invalid="raise"):
        equivalent = 100.0 * np.expm1(log_equivalent)
    return pd.DataFrame(
        dict(
            consumption_equivalent_pct=equivalent,
            normalized_lifetime_utility=utility,
            terminal_capital_utility_correction=correction,
            tail_is_approximation=True,
        ),
        index=pd.Index(model.countries, name="country"),
    )


@dataclass(frozen=True)
class ReallocationHorizonResult(_Report, _TabularResultMixin):
    runs: tuple[ReallocationTransitionResult, ...]
    attempts: tuple[Mapping[str, Any], ...]
    status: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "runs", tuple(self.runs))
        object.__setattr__(self, "attempts", tuple(_freeze_metadata(a) for a in self.attempts))

    @property
    def converged(self) -> bool:
        return self.status == "verified"

    @property
    def accepted(self) -> ReallocationTransitionResult | None:
        return self.runs[-1] if self.converged else None

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([_thaw(a) for a in self.attempts])


def run_reallocation_horizon_ladder(
    economy: ReallocationEconomy,
    policy_factory: Callable[[int], np.ndarray],
    *,
    horizons: tuple[int, ...] = (40, 80, 160),
    initial: ReallocationSteadyState | None = None,
    terminal: ReallocationSteadyState | None = None,
    window: int = 20,
    path_tolerance: float = 1e-6,
    welfare_tolerance: float = 1e-4,
    terminal_tolerance: float = 1e-5,
    tolerance: float = 1e-8,
    max_evaluations: int = 200,
) -> ReallocationHorizonResult:
    """Retain failed solves/refinements; verify a common policy and endpoint."""
    grid = tuple(_integer(T, "horizon", 2) for T in horizons)
    window = _integer(window, "window")
    if len(grid) < 2 or any(b <= a for a, b in zip(grid, grid[1:])) or window > grid[0]:
        raise ValueError("require increasing horizons and window <= first horizon")
    limits = [
        _number(v, n)
        for v, n in (
            (path_tolerance, "path_tolerance"),
            (welfare_tolerance, "welfare_tolerance"),
            (terminal_tolerance, "terminal_tolerance"),
        )
    ]
    if min(limits) <= 0:
        raise ValueError("refinement tolerances must be positive")
    policies = [_tariffs(economy, policy_factory(T), path=True) for T in grid]
    for T, rates in zip(grid, policies):
        if len(rates) != T:
            raise ValueError("policy_factory returned an incorrect horizon")
    if any(
        not np.array_equal(a, b[: len(a)]) or not np.array_equal(a[-1], b[-1])
        for a, b in zip(policies, policies[1:])
    ):
        raise ValueError("horizon policies must share identical prefixes and terminal policies")
    if any(
        not np.array_equal(b[len(a) :], np.broadcast_to(a[-1], b[len(a) :].shape))
        for a, b in zip(policies, policies[1:])
    ):
        raise ValueError("horizon extensions must keep the terminal policy; later policy events change the problem")
    zero_t = np.zeros(policies[-1].shape[1:], dtype=float)
    first = solve_reallocation_steady_state(economy, zero_t, tolerance=tolerance) if initial is None else initial
    last = (
        solve_reallocation_steady_state(economy, policies[-1][-1], tolerance=tolerance)
        if terminal is None
        else terminal
    )
    runs: list[ReallocationTransitionResult] = []
    attempts: list[Mapping[str, Any]] = []
    previous = None
    for T, rates in zip(grid, policies):
        try:
            run = solve_reallocation_transition(
                economy,
                rates,
                initial=first,
                terminal=last,
                tolerance=tolerance,
                max_evaluations=max_evaluations,
            )
        except ReallocationSolveError as exc:
            attempts.append(
                dict(horizon=T, solved=False, verified=False, error=str(exc), diagnostics=exc.diagnostics)
            )
            previous = None
            continue
        runs.append(run)
        row: dict[str, Any] = dict(
            horizon=T,
            solved=True,
            verified=False,
            terminal_gap=run.diagnostics["terminal_gap"],
        )
        try:
            welfare = run.welfare.consumption_equivalent_pct.to_numpy()
            if not np.isfinite(welfare).all():
                raise ValueError("nonfinite consumption equivalent")
        except (ValueError, FloatingPointError, OverflowError) as exc:
            row.update(error=str(exc), stage="terminal_welfare")
            attempts.append(row)
            previous = None
            continue
        if previous is not None:
            path_gap = float(np.max(abs(run.coordinates[:window] - previous.coordinates[:window])))
            welfare_gap = float(
                np.max(abs(welfare - previous.welfare.consumption_equivalent_pct.to_numpy()))
            )
            row.update(path_gap=path_gap, welfare_gap_pp=welfare_gap)
            row["verified"] = bool(
                path_gap <= path_tolerance
                and welfare_gap <= welfare_tolerance
                and row["terminal_gap"] <= terminal_tolerance
            )
        attempts.append(row)
        if row["verified"]:
            return ReallocationHorizonResult(tuple(runs), tuple(attempts), "verified")
        previous = run
    return ReallocationHorizonResult(tuple(runs), tuple(attempts), "unresolved")
