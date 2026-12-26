"""Baruník & Křehlík (2018) Frequency-Domain Connectedness Index."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Sequence, Tuple

import numpy as np
import pandas as pd

from ..reports import df_to_latex, df_to_markdown, df_to_typst
from ..var.estimate import estimate_var

__all__ = ["BKConnectednessResult", "barunik_krehlik"]


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=float, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class BKConnectednessResult:
    """Frequency-domain connectedness result (Baruník & Křehlík 2018).

    Conforms to the PureMacro Result-Object Presentation Standard 2.0+
    (Export Quintet ``.summary()``, ``.to_frame()``, ``.to_dataframe()``,
    ``.to_markdown()``, ``.to_latex()``, ``.to_typst()``, plus lazy ``.plot()``)
    while retaining backward-compatible mapping subscripting (``res["total_spillover"]``,
    ``res["band_matrix"]``).

    Attributes
    ----------
    total_spillover : float
        Within-band total connectedness index (% in ``[0, 100]``).
    band_matrix : np.ndarray
        Row-normalized ``(n, n)`` frequency-band connectedness matrix.
    directional_to : np.ndarray
        Directional spillover transmitted *to* others per variable (%).
    directional_from : np.ndarray
        Directional spillover received *from* others per variable (%).
    net : np.ndarray
        Net directional spillover ``directional_to - directional_from`` (%).
    freq_bounds : tuple[float, float]
        Frequency integration interval ``(omega_low, omega_high)`` in radians.
    var_lags : int
        Reduced-form VAR lag order ``p``.
    fevd_horizon : int
        Horizon metadata parameter.
    var_names : tuple[str, ...]
        Variable names of length ``n``.
    """

    total_spillover: float
    band_matrix: np.ndarray
    directional_to: np.ndarray
    directional_from: np.ndarray
    net: np.ndarray
    freq_bounds: Tuple[float, float]
    var_lags: int = 4
    fevd_horizon: int = 100
    var_names: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        n = np.asarray(self.band_matrix).shape[0]
        object.__setattr__(self, "total_spillover", float(self.total_spillover))
        object.__setattr__(self, "band_matrix", _freeze_array(self.band_matrix))
        object.__setattr__(self, "directional_to", _freeze_array(self.directional_to))
        object.__setattr__(self, "directional_from", _freeze_array(self.directional_from))
        object.__setattr__(self, "net", _freeze_array(self.net))
        object.__setattr__(
            self,
            "freq_bounds",
            (float(self.freq_bounds[0]), float(self.freq_bounds[1])),
        )
        if not self.var_names:
            object.__setattr__(self, "var_names", tuple(f"y{i}" for i in range(n)))
        else:
            object.__setattr__(self, "var_names", tuple(str(v) for v in self.var_names))

    def to_frame(self) -> pd.DataFrame:
        """Return a tidy DataFrame of directional and pairwise band connectedness."""
        n = len(self.var_names)
        data: dict[str, Any] = {
            "variable": list(self.var_names),
            "own_share_pct": np.diag(self.band_matrix) * 100.0,
            "from_others_pct": np.array(self.directional_from, copy=True),
            "to_others_pct": np.array(self.directional_to, copy=True),
            "net_pct": np.array(self.net, copy=True),
        }
        for j in range(n):
            data[f"from_{self.var_names[j]}_pct"] = self.band_matrix[:, j] * 100.0
        return pd.DataFrame(data)

    def to_dataframe(self) -> pd.DataFrame:
        """Alias for :meth:`to_frame`."""
        return self.to_frame()

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame of frequency-band connectedness metrics."""
        df = self.to_frame()
        df.attrs["total_spillover"] = self.total_spillover
        df.attrs["freq_bounds"] = self.freq_bounds
        return df

    def to_markdown(self, **kwargs: Any) -> str:
        """Render the connectedness table as GitHub-flavored Markdown."""
        return df_to_markdown(self.to_frame(), index=False, **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        """Render the connectedness table as a LaTeX ``tabular``."""
        return df_to_latex(self.to_frame(), index=False, **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        """Render the connectedness table as a Typst ``#table``."""
        return df_to_typst(self.to_frame(), index=False, **kwargs)

    def plot(self, ax: Any = None, show: bool = False, **kwargs: Any) -> Any:
        """Plot net directional frequency-band connectedness per variable."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=kwargs.get("figsize", (6.2, 3.6)))
        else:
            fig = ax.figure

        x = np.arange(len(self.var_names))
        ax.bar(x, self.net, color="#1f77b4", alpha=0.85)
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(self.var_names)
        ax.set_ylabel("Net Spillover (%)")
        ax.set_title(
            f"Baruník-Křehlík Connectedness [{self.freq_bounds[0]:.2f}, {self.freq_bounds[1]:.2f}] "
            f"(Total = {self.total_spillover:.1f}%)"
        )
        if show:
            plt.show()
        return fig

    # -- Backward-compatible mapping interface -----------------------------

    def _as_mapping(self) -> dict[str, Any]:
        return {
            "total_spillover": self.total_spillover,
            "band_matrix": self.band_matrix,
            "directional_to": self.directional_to,
            "directional_from": self.directional_from,
            "net": self.net,
            "freq_bounds": self.freq_bounds,
        }

    def keys(self) -> tuple[str, ...]:
        return (
            "total_spillover",
            "band_matrix",
            "directional_to",
            "directional_from",
            "net",
            "freq_bounds",
        )

    def values(self) -> tuple[Any, ...]:
        m = self._as_mapping()
        return tuple(m[k] for k in self.keys())

    def items(self) -> tuple[tuple[str, Any], ...]:
        m = self._as_mapping()
        return tuple((k, m[k]) for k in self.keys())

    def get(self, key: str, default: Any = None) -> Any:
        return self._as_mapping().get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def __getitem__(self, key: str) -> Any:
        m = self._as_mapping()
        if key in m:
            return m[key]
        raise KeyError(key)


def barunik_krehlik(
    returns_panel: np.ndarray | pd.DataFrame,
    var_lags: int = 4,
    fevd_horizon: int = 100,
    freq_bounds: Tuple[float, float] = (np.pi / 4, np.pi),
    *,
    var_names: Sequence[str] | None = None,
) -> BKConnectednessResult:
    """Frequency-domain spillover index decomposition (Baruník & Křehlík 2018)."""
    if isinstance(returns_panel, pd.DataFrame):
        clean_df = returns_panel.dropna()
        inferred_names = tuple(str(c) for c in clean_df.columns)
        Y_arr = clean_df.to_numpy(dtype=float)
    else:
        Y_arr = np.asarray(returns_panel, dtype=float)
        if Y_arr.ndim != 2:
            raise ValueError(f"returns_panel must be 2-D of shape (T, n); got {Y_arr.shape}.")
        inferred_names = tuple(f"y{i}" for i in range(Y_arr.shape[1]))

    names = tuple(str(v) for v in var_names) if var_names is not None else inferred_names
    A_list, _c, Sigma, _resid, _ = estimate_var(Y_arr, var_lags)

    n = Sigma.shape[0]
    if len(names) != n:
        raise ValueError(f"len(var_names)={len(names)} does not match n={n} variables.")
    sigma_jj = np.maximum(np.diag(Sigma), 1e-12)

    n_freq = 300
    w_grid = np.linspace(float(freq_bounds[0]), float(freq_bounds[1]), n_freq)
    dw = float(w_grid[1] - w_grid[0])

    # Vectorized transfer function Psi(omega) = (I - sum_{l=1}^p A_l e^{-i omega l})^{-1}
    lags = np.arange(1, var_lags + 1, dtype=float)
    A_stack = np.stack([np.asarray(A_l, dtype=float) for A_l in A_list], axis=0)  # (p, n, n)
    exp_factors = np.exp(-1j * w_grid[:, None] * lags[None, :])                  # (F, p)
    A_w = np.einsum("fl,lij->fij", exp_factors, A_stack)                         # (F, n, n)
    eye_b = np.broadcast_to(np.eye(n, dtype=complex), (n_freq, n, n))
    Psi_w = np.linalg.inv(eye_b - A_w)                                           # (F, n, n)
    PS_w = np.matmul(Psi_w, Sigma)                                               # (F, n, n)

    num_int = np.sum((np.abs(PS_w) ** 2) / sigma_jj[None, None, :], axis=0) * dw
    den_int = np.sum(np.real(np.einsum("fij,fij->fi", PS_w, np.conj(Psi_w))), axis=0) * dw

    theta_w = num_int / np.maximum(den_int[:, None], 1e-12)
    row_sums = np.sum(theta_w, axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
    theta_w = theta_w / row_sums

    off_diag_sum = float(np.sum(theta_w) - np.sum(np.diag(theta_w)))
    total_spillover = float(100.0 * off_diag_sum / n)
    dir_to = 100.0 * (np.sum(theta_w, axis=0) - np.diag(theta_w)) / n
    dir_from = 100.0 * (np.sum(theta_w, axis=1) - np.diag(theta_w)) / n
    net = dir_to - dir_from

    return BKConnectednessResult(
        total_spillover=total_spillover,
        band_matrix=theta_w,
        directional_to=dir_to,
        directional_from=dir_from,
        net=net,
        freq_bounds=(float(freq_bounds[0]), float(freq_bounds[1])),
        var_lags=int(var_lags),
        fevd_horizon=int(fevd_horizon),
        var_names=names,
    )
