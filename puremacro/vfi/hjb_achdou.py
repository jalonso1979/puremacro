"""Achdou, Han, Lasry, Lions & Moll (2022) Continuous-Time HJB Finite-Difference & Adjoint KFE Solvers."""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, ClassVar

from puremacro._warnings import _caller_stacklevel

import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from puremacro.reports import df_to_latex, df_to_markdown, df_to_typst


def _result_fields_equal(left: Any, right: Any) -> bool:
    """Array-aware field-by-field equality for the frozen result containers."""
    for field in fields(left):
        a = getattr(left, field.name)
        b = getattr(right, field.name)
        if a is b:
            continue
        if sp.issparse(a) or sp.issparse(b):
            if not (sp.issparse(a) and sp.issparse(b)) or a.shape != b.shape or (a != b).nnz != 0:
                return False
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if not np.array_equal(np.asarray(a), np.asarray(b)):
                return False
        elif not bool(a == b):
            return False
    return True


@dataclass(frozen=True, eq=False)
class HJBSolution(Mapping, _TabularResultMixin):
    """Continuous-time HJB Upwind Finite-Difference solution container.

    Mapping protocol
    ----------------
    ``keys()``, iteration, ``len()``, ``dict(sol)`` and ``**sol`` expose the twelve
    legacy keys of the v3.3.0 dict return (``V``, ``c_policy``, ``s_drift``,
    ``a_grid``, ``e_grid``, ``n_iter``, ``elapsed``, ``r_rate``, ``w_rate``,
    ``rho_val``, ``gamma_r``, ``converged``) so legacy consumers keep working.
    Subscripting, ``in`` and ``get`` accept every dataclass field, i.e. the twelve
    legacy keys plus ``g_dist``, ``A_generator`` and ``mass_residual``; methods and
    private attributes are never reachable through the mapping interface.
    ``==`` compares field by field (array-aware), instances are unhashable like a
    dict, and the object is frozen: attribute and item assignment both raise.
    """

    V: np.ndarray
    c_policy: np.ndarray
    s_drift: np.ndarray
    a_grid: np.ndarray
    e_grid: np.ndarray
    n_iter: int
    elapsed: float
    r_rate: float = 0.03
    w_rate: float = 1.0
    rho_val: float = 0.05
    gamma_r: float = 2.0
    converged: bool = True
    g_dist: np.ndarray | None = None
    A_generator: Any = None
    mass_residual: float = 0.0

    # Dictionary mapping protocol for backward compatibility with the v3.3.0 dict
    def __getitem__(self, key: str) -> Any:
        if key not in self:
            raise KeyError(key)
        return getattr(self, key)

    _LEGACY_KEYS: ClassVar[tuple[str, ...]] = (
        "V",
        "c_policy",
        "s_drift",
        "a_grid",
        "e_grid",
        "n_iter",
        "elapsed",
        "r_rate",
        "w_rate",
        "rho_val",
        "gamma_r",
        "converged",
    )

    def __iter__(self):
        return iter(self._LEGACY_KEYS)

    def __len__(self) -> int:
        return len(self._LEGACY_KEYS)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and any(field.name == key for field in fields(self))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HJBSolution):
            return NotImplemented
        return _result_fields_equal(self, other)

    __hash__ = None  # type: ignore[assignment]

    # Preserve the historical list-returning API rather than Mapping's views.
    def keys(self) -> list[str]:  # type: ignore[override]
        return list(self._LEGACY_KEYS)

    def values(self) -> list[Any]:  # type: ignore[override]
        return [getattr(self, key) for key in self._LEGACY_KEYS]

    def items(self) -> list[tuple[str, Any]]:  # type: ignore[override]
        return [(key, getattr(self, key)) for key in self._LEGACY_KEYS]

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in self else default

    def summary(self) -> pd.DataFrame:
        """Produce summary DataFrame of HJB convergence diagnostics and calibrated parameters."""
        records = [
            {"Metric": "Asset Grid Points (Na)", "Value": str(len(self.a_grid))},
            {"Metric": "Income Shock States (Ne)", "Value": str(len(self.e_grid))},
            {"Metric": "Total State Space", "Value": str(len(self.a_grid) * len(self.e_grid))},
            {"Metric": "Iterations", "Value": str(self.n_iter)},
            {"Metric": "Converged", "Value": str(self.converged)},
            {"Metric": "Elapsed Time (s)", "Value": f"{self.elapsed:.4f}"},
            {"Metric": "Interest Rate (r)", "Value": f"{self.r_rate:.4f}"},
            {"Metric": "Wage Rate (w)", "Value": f"{self.w_rate:.4f}"},
            {"Metric": "Discount Rate (rho)", "Value": f"{self.rho_val:.4f}"},
            {"Metric": "Relative Risk Aversion (gamma)", "Value": f"{self.gamma_r:.4f}"},
            {"Metric": "Mean Value (V)", "Value": f"{float(np.mean(self.V)):.6f}"},
            {"Metric": "Min Consumption (c)", "Value": f"{float(np.min(self.c_policy)):.6f}"},
            {"Metric": "Max Consumption (c)", "Value": f"{float(np.max(self.c_policy)):.6f}"},
            {"Metric": "KFE Mass Conservation Error", "Value": f"{self.mass_residual:.2e}"},
        ]
        return pd.DataFrame(records).set_index("Metric")

    def to_frame(self) -> pd.DataFrame:
        """Tabulate state grid points, value function, consumption, savings drift, and distribution."""
        na, ne = self.V.shape
        a_idx, e_idx = np.meshgrid(np.arange(na), np.arange(ne), indexing="ij")
        data: dict[str, Any] = {
            "a_idx": a_idx.ravel(),
            "e_idx": e_idx.ravel(),
            "asset_a": self.a_grid[a_idx.ravel()],
            "prod_e": self.e_grid[e_idx.ravel()],
            "value_V": self.V.ravel(),
            "consumption_c": self.c_policy.ravel(),
            "savings_drift_s": self.s_drift.ravel(),
        }
        if self.g_dist is not None:
            data["density_g"] = self.g_dist.ravel()
        return pd.DataFrame(data)

    def to_markdown(self, **kwargs: Any) -> str:
        """Render summary table as GitHub-flavored Markdown."""
        return df_to_markdown(self.summary(), **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        """Render summary table as LaTeX tabular."""
        return df_to_latex(self.summary(), **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        """Render summary table as Typst table."""
        return df_to_typst(self.summary(), **kwargs)

    def plot(
        self,
        *,
        ax: Any = None,
        figsize: tuple[float, float] | None = None,
        show: bool = False,
    ) -> Any:
        """Headless and WASM-safe plot: Value Function, Consumption Rule, and Savings Drift."""
        import matplotlib.pyplot as plt

        na, ne = self.V.shape
        created_fig = False
        if ax is None:
            fig, (ax_v, ax_c, ax_s) = plt.subplots(1, 3, figsize=figsize or (14, 4))
            created_fig = True
        elif isinstance(ax, (list, tuple, np.ndarray)) and len(ax) >= 3:
            ax_v, ax_c, ax_s = ax[0], ax[1], ax[2]
            fig = ax_v.get_figure()
        else:
            ax_v = ax
            ax_c = None
            ax_s = None
            fig = ax_v.get_figure()

        # Panel 1: Value Function
        for k in range(ne):
            label = f"e = {self.e_grid[k]:.2f}"
            ax_v.plot(self.a_grid, self.V[:, k], label=label)
        ax_v.set_title("Value Function V(a, e)")
        ax_v.set_xlabel("Wealth / Asset (a)")
        ax_v.set_ylabel("V")
        ax_v.grid(True, alpha=0.3)
        ax_v.legend(frameon=False)

        # Panel 2: Consumption Policy
        if ax_c is not None:
            for k in range(ne):
                label = f"e = {self.e_grid[k]:.2f}"
                ax_c.plot(self.a_grid, self.c_policy[:, k], label=label)
            ax_c.set_title("Consumption Policy c(a, e)")
            ax_c.set_xlabel("Wealth / Asset (a)")
            ax_c.set_ylabel("c")
            ax_c.grid(True, alpha=0.3)
            ax_c.legend(frameon=False)

        # Panel 3: Savings Drift
        if ax_s is not None:
            for k in range(ne):
                label = f"e = {self.e_grid[k]:.2f}"
                ax_s.plot(self.a_grid, self.s_drift[:, k], label=label)
            ax_s.axhline(0.0, color="k", linestyle="--", alpha=0.5, label="s = 0")
            ax_s.set_title("Savings Drift s(a, e)")
            ax_s.set_xlabel("Wealth / Asset (a)")
            ax_s.set_ylabel("s = r a + w e - c")
            ax_s.grid(True, alpha=0.3)
            ax_s.legend(frameon=False)

        if show:
            plt.show()

        return fig if created_fig else ax


@dataclass(frozen=True, eq=False)
class AiyagariContinuousHJBResult(Mapping, _TabularResultMixin):
    """Continuous Aiyagari General Equilibrium solution container.

    Follows the same mapping protocol as :class:`HJBSolution`: ``keys()`` lists all
    thirteen fields, subscripting/``in``/``get`` are restricted to those fields,
    ``==`` is array-aware field equality and instances are unhashable and frozen.
    ``converged`` is True iff the market-clearing residual at ``r_star`` satisfies
    ``|K^s - K^d| < tol_ge`` (``excess_capital`` is that residual); it does not
    depend on whether Brent's method exhausted ``max_iter_ge``, which ``n_iter_ge``
    reports.
    """

    r_star: float
    w_star: float
    K_star: float
    Kd_star: float
    Ks_star: float
    L_star: float
    Y_star: float
    excess_capital: float
    hjb_solution: HJBSolution
    g_dist: np.ndarray
    converged: bool
    n_iter_ge: int = 1
    elapsed: float = 0.0

    def __getitem__(self, key: str) -> Any:
        if key not in self:
            raise KeyError(key)
        return getattr(self, key)

    _LEGACY_KEYS: ClassVar[tuple[str, ...]] = (
        "r_star",
        "w_star",
        "K_star",
        "Kd_star",
        "Ks_star",
        "L_star",
        "Y_star",
        "excess_capital",
        "hjb_solution",
        "g_dist",
        "converged",
        "n_iter_ge",
        "elapsed",
    )

    def __iter__(self):
        return iter(self._LEGACY_KEYS)

    def __len__(self) -> int:
        return len(self._LEGACY_KEYS)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and any(field.name == key for field in fields(self))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AiyagariContinuousHJBResult):
            return NotImplemented
        return _result_fields_equal(self, other)

    __hash__ = None  # type: ignore[assignment]

    # Preserve the historical list-returning API rather than Mapping's views.
    def keys(self) -> list[str]:  # type: ignore[override]
        return list(self._LEGACY_KEYS)

    def values(self) -> list[Any]:  # type: ignore[override]
        return [getattr(self, key) for key in self._LEGACY_KEYS]

    def items(self) -> list[tuple[str, Any]]:  # type: ignore[override]
        return [(key, getattr(self, key)) for key in self._LEGACY_KEYS]

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in self else default

    def summary(self) -> pd.DataFrame:
        """Produce summary DataFrame of continuous Aiyagari GE metrics."""
        records = [
            {"Metric": "Equilibrium Interest Rate (r*)", "Value": f"{self.r_star:.6f}"},
            {"Metric": "Equilibrium Wage (w*)", "Value": f"{self.w_star:.6f}"},
            {"Metric": "Aggregate Capital (K*)", "Value": f"{self.K_star:.6f}"},
            {"Metric": "Capital Supply (Ks)", "Value": f"{self.Ks_star:.6f}"},
            {"Metric": "Capital Demand (Kd)", "Value": f"{self.Kd_star:.6f}"},
            {"Metric": "Capital Market Clearing Error", "Value": f"{self.excess_capital:.2e}"},
            {"Metric": "Aggregate Labor (L*)", "Value": f"{self.L_star:.6f}"},
            {"Metric": "Aggregate Output (Y*)", "Value": f"{self.Y_star:.6f}"},
            {"Metric": "GE Root-finding Converged", "Value": str(self.converged)},
            {"Metric": "GE Iterations", "Value": str(self.n_iter_ge)},
            {"Metric": "Elapsed Time (s)", "Value": f"{self.elapsed:.4f}"},
        ]
        return pd.DataFrame(records).set_index("Metric")

    def to_frame(self) -> pd.DataFrame:
        """Tabulate household policies and wealth distribution at general equilibrium."""
        return self.hjb_solution.to_frame()

    def to_markdown(self, **kwargs: Any) -> str:
        """Render summary table as GitHub-flavored Markdown."""
        return df_to_markdown(self.summary(), **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        """Render summary table as LaTeX tabular."""
        return df_to_latex(self.summary(), **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        """Render summary table as Typst table."""
        return df_to_typst(self.summary(), **kwargs)

    def plot(
        self,
        *,
        ax: Any = None,
        figsize: tuple[float, float] | None = None,
        show: bool = False,
    ) -> Any:
        """Plot general equilibrium policies and stationary distribution."""
        return self.hjb_solution.plot(ax=ax, figsize=figsize, show=show)


def _quadrature_weights(a_grid: np.ndarray) -> np.ndarray:
    """Cell-width quadrature weights ``w`` on ``a_grid`` (uniform or not).

    ``w_i = (Delta a_{i-1} + Delta a_i) / 2`` with the first and last spacing
    repeated at the two ends, so that ``w == Delta a`` on a uniform grid and
    ``sum_i g_i w_i`` integrates a density ``g`` on any grid. The same weights are
    used by ``solve_kfe_achdou`` (normalisation) and by
    ``solve_aiyagari_continuous_hjb`` (capital supply integral).
    """
    a_grid = np.asarray(a_grid, dtype=float)
    Na = len(a_grid)
    if Na < 2:
        return np.ones(Na)
    da = np.diff(a_grid)
    return 0.5 * (np.insert(da, 0, da[0]) + np.append(da, da[-1]))


def _default_generator(Ne: int) -> np.ndarray:
    """Default Poisson income generator: no jumps (Ne=1), symmetric lambda=0.1 (Ne=2), exit rate 0.2 otherwise."""
    if Ne == 1:
        return np.zeros((1, 1))
    if Ne == 2:
        return np.array([[-0.1, 0.1], [0.1, -0.1]])
    rate = 0.2 / (Ne - 1)
    A_z = np.full((Ne, Ne), rate)
    np.fill_diagonal(A_z, -0.2)
    return A_z


def _validate_generator(A_z: Any, Ne: int, *, tol: float = 1e-10) -> np.ndarray:
    """Coerce and validate a continuous-time income generator of shape (Ne, Ne)."""
    A_z = np.asarray(A_z, dtype=float)
    if A_z.shape != (Ne, Ne):
        raise ValueError(
            f"A_z must have shape ({Ne}, {Ne}) to match e_grid of length {Ne}; got {A_z.shape}"
        )
    if not np.all(np.isfinite(A_z)):
        raise ValueError("A_z must contain only finite entries")
    off_diag = A_z - np.diag(np.diag(A_z))
    if np.any(off_diag < -tol):
        raise ValueError("A_z off-diagonal entries (jump intensities) must be non-negative")
    row_sums = A_z.sum(axis=1)
    if np.max(np.abs(row_sums)) > tol * max(1.0, float(np.max(np.abs(A_z)))):
        hint = ""
        if np.all(A_z >= -tol) and np.allclose(row_sums, 1.0, atol=1e-8):
            hint = (
                " A_z looks like a transition-probability matrix P; the solver expects a "
                "continuous-time generator with zero row sums, e.g. (P - I) / dt."
            )
        raise ValueError(
            f"A_z rows must sum to zero (continuous-time generator); got row sums {row_sums}.{hint}"
        )
    return A_z


def _n_closed_classes(A: sp.spmatrix) -> int:
    """Number of closed communicating classes of the CTMC generator ``A`` (structural).

    A finite chain has a unique stationary distribution iff exactly one class of its
    transition graph is closed (no transition leaves it), so this is the exact test for
    the KFE null space being one-dimensional; a numerically singular solve cannot
    detect a reducible generator whose blocks each carry a valid null vector.
    """
    coo = sp.coo_matrix(A)
    mask = (coo.row != coo.col) & (coo.data != 0.0)
    off = sp.csr_matrix(
        (np.ones(int(mask.sum())), (coo.row[mask], coo.col[mask])), shape=A.shape
    )
    n_comp, labels = connected_components(off, directed=True, connection="strong")
    src, dst = off.nonzero()
    open_classes = np.unique(labels[src[labels[src] != labels[dst]]])
    return int(n_comp - open_classes.size)


def solve_kfe_achdou(
    A: sp.spmatrix,
    a_grid: np.ndarray,
    e_grid: np.ndarray,
    return_residual: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Solve the continuous-time Kolmogorov Forward Equation (KFE) A^T g = 0.

    Computes the stationary asset-productivity density g(a, e). The generator
    ``A`` acts on grid nodes, so the null vector of ``A^T`` is the stationary node
    mass ``pi``; the density is ``g_i = pi_i / w_i`` with the cell-width quadrature
    weights ``w`` of the grid (``w == Delta a`` on a uniform grid,
    ``(Delta a_{i-1} + Delta a_i) / 2`` otherwise). ``g`` is normalised so that
    |\\sum_{i,j} g_{i,j} w_i - 1.0| \\le 10^{-12} and g \\ge 0 on any grid, and the
    weighted marginal \\sum_i g_{i,j} w_i equals the stationary distribution of the
    income generator.

    Parameters
    ----------
    A : scipy.sparse.spmatrix
        Infinitesimal generator matrix of shape (Na*Ne, Na*Ne) from HJB solver.
    a_grid : np.ndarray
        Asset grid of shape (Na,), strictly increasing, uniform or not.
    e_grid : np.ndarray
        Income productivity grid of shape (Ne,).
    return_residual : bool, default False
        If True, returns (g, mass_residual). Otherwise returns g.

    Returns
    -------
    g : np.ndarray of shape (Na, Ne)
        Stationary density (mass per unit of ``a``).
    mass_residual : float, optional
        Deviation from unit mass: |\\sum g_{i,j} w_i - 1.0|.

    Raises
    ------
    ValueError
        If ``A`` has the wrong shape, ``a_grid`` is not strictly increasing, or ``A``
        admits no unique stationary distribution: its transition graph must have
        exactly one closed communicating class (a reducible income generator with no
        switching between blocks, or a policy with zero drift at isolated grid nodes,
        gives several), and the normalised system must be numerically non-singular.
    """
    a_grid = np.asarray(a_grid, dtype=float)
    Na = len(a_grid)
    Ne = len(e_grid)
    N = Na * Ne
    if tuple(A.shape) != (N, N):
        raise ValueError(f"A must have shape ({N}, {N}) for Na={Na}, Ne={Ne}; got {A.shape}")
    if Na > 1 and not np.all(np.diff(a_grid) > 0):
        raise ValueError("a_grid must be strictly increasing")

    n_closed = _n_closed_classes(A)
    if n_closed != 1:
        raise ValueError(
            f"KFE has no unique stationary distribution: the generator has {n_closed} closed "
            "communicating classes (exactly one is required). Typical causes are a reducible "
            "income generator A_z with no switching between blocks, or a policy with zero "
            "drift at isolated grid nodes. Pass an irreducible A_z or use compute_kfe=False."
        )

    w_a = _quadrature_weights(a_grid)
    quad_weights = np.tile(w_a, Ne)

    # Stationary node mass: A^T pi = 0 with row 0 replaced by the normalisation
    # sum(pi) = 1 (the rows of A^T sum to zero, so dropping one loses nothing).
    M = A.T.tolil()
    M[0, :] = 1.0
    M = M.tocsc()

    b = np.zeros(N)
    b[0] = 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", spla.MatrixRankWarning)
        pi = spla.spsolve(M, b)
    if not np.all(np.isfinite(pi)):
        raise ValueError(
            "KFE has no unique stationary distribution: the generator is numerically "
            "singular after normalisation. Check the drift policy (e.g. nodes with "
            "vanishing outflow) or use compute_kfe=False."
        )
    # Strict non-negativity and exact normalisation of the node mass
    pi = np.maximum(pi, 0.0)
    total_mass = float(np.sum(pi))
    if total_mass > 0:
        pi = pi / total_mass

    # Density = mass per unit of a, so that sum(g * w) == 1 on any grid
    g_vec = pi / quad_weights
    mass_residual = float(abs(np.sum(g_vec * quad_weights) - 1.0))
    g = g_vec.reshape((Na, Ne), order="F")

    if return_residual:
        return g, mass_residual
    return g


def solve_hjb_achdou(
    r_rate: float = 0.03,
    w_rate: float = 1.0,
    rho_val: float = 0.05,
    gamma_r: float = 2.0,
    Na: int = 100,
    max_iter: int = 100,
    tol: float = 1e-8,
    *,
    a_min: float = 0.0,
    a_max: float = 30.0,
    a_grid: np.ndarray | None = None,
    e_grid: np.ndarray | None = None,
    A_z: np.ndarray | None = None,
    Delta: float = 1e4,
    compute_kfe: bool = True,
    v_prime_boundary: tuple[float | None, float | None] | None = None,
    income: np.ndarray | None = None,
    utility: Any = None,
    u_prime: Any = None,
    u_prime_inv: Any = None,
) -> HJBSolution:
    """Continuous-time HJB implicit upwind finite-difference solver (Achdou et al. 2022).

    Solves the stationary HJB equation for the continuous-time consumption-saving problem:
    \\rho v_j(a) = \\max_{c} { u(c) + v_j'(a) s_j(a) } + \\sum_{k \\ne j} \\lambda_{jk} [v_k(a) - v_j(a)]
    via the canonical implicit upwind finite-difference scheme. Formulates the
    transition matrix A^n as a diagonally dominant M-matrix and solves:
    [(\\rho + 1/\\Delta) I - A^n] v^{n+1} = u(c^n) + (1/\\Delta) v^n
    using scipy.sparse.linalg.spsolve, converging unconditionally in 10-20 iterations.

    .. note::
       Since 3.4.0 the income process switches between the states of ``e_grid``
       through the Poisson generator ``A_z`` (default two-state symmetric
       ``lambda = 0.1``). The v3.3.0 explicit solver had no switching term, so its
       productivity states were independent deterministic-income problems; value
       and consumption for identical arguments therefore differ materially from
       3.3.0. Pass ``A_z=np.zeros((Ne, Ne))`` and ``compute_kfe=False`` to reproduce
       the 3.3.0 economics (a generator without switching has no unique stationary
       distribution, so the KFE cannot be computed for it).

    Parameters
    ----------
    r_rate : float, default 0.03
        Real interest rate on assets.
    w_rate : float, default 1.0
        Real wage rate per effective labor unit.
    rho_val : float, default 0.05
        Subjective discount rate.
    gamma_r : float, default 2.0
        Coefficient of relative risk aversion (CRRA).
    Na : int, default 100
        Number of asset grid points (if a_grid is not provided).
    max_iter : int, default 100
        Maximum policy iterations (must be >= 1).
    tol : float, default 1e-8
        Convergence tolerance on sup-norm of value function updates.
    a_min : float, default 0.0
        Lower asset boundary (borrowing limit).
    a_max : float, default 30.0
        Upper asset boundary.
    a_grid : np.ndarray, optional
        Custom asset grid of shape (Na,), strictly increasing; may be non-uniform.
    e_grid : np.ndarray, optional
        Productivity states of shape (Ne,). Default [0.2, 1.0].
    A_z : np.ndarray, optional
        Income jump generator matrix of shape (Ne, Ne): non-negative off-diagonal
        intensities and zero row sums. Default 2-state Poisson jumps with
        lambda_1 = lambda_2 = 0.1 (Ne = 1: no jumps; Ne > 2: uniform exit rate 0.2).
    Delta : float, default 1e4
        Implicit time step / policy iteration acceleration parameter.
    compute_kfe : bool, default True
        Whether to compute the stationary wealth distribution via adjoint KFE.
    v_prime_boundary : tuple[float | None, float | None], optional
        Prescribed boundary marginal utilities (derivatives) (v_prime_min, v_prime_max).
        If specified, provides Neumann boundary conditions at a_min and/or a_max.
        When w_rate == 0.0 (unconstrained cake-eating / asset-only benchmark), defaults
        to exact analytical CRRA marginal utilities; that mode requires a_grid[0] > 0
        because the closed form (mu a)^(-gamma) is singular at a = 0. The benchmark
        has no income risk, so its stationary distribution is degenerate: with
        r < rho all mass sits at a_min, with r > rho at a_max, and at r == rho every
        node is absorbing. The KFE is therefore only computable when the discretised
        drift leaves exactly one absorbing node (typically a_min >= 0.5 with r < rho);
        otherwise ``compute_kfe=True`` raises ValueError and ``compute_kfe=False``
        returns the HJB solution alone, which is what the benchmark is for.
    income : np.ndarray, optional
        The drift of assets before consumption, s(a, e) + c, shape (Na, Ne).
        Default ``r_rate * a + w_rate * e``. Any array works (taxes, transfers,
        non-linear returns); the budget must be linear in consumption with slope -1.
    utility, u_prime, u_prime_inv : callable, optional
        Felicity u(c), marginal utility u'(c) and its inverse, vectorised. Pass all
        three or none; the default is CRRA with ``gamma_r`` (without the constant
        shift). ``puremacro.dp`` derives them from a symbolic reward.

    Returns
    -------
    HJBSolution
        Frozen dataclass with value function, consumption policy, savings drift,
        stationary distribution, and infinitesimal generator.

    Raises
    ------
    ValueError
        If ``max_iter < 1``, ``a_grid`` is not strictly increasing with at least two
        points, ``A_z`` is not a valid (Ne, Ne) generator, ``w_rate == 0`` with
        ``a_grid[0] <= 0``, or (with ``compute_kfe=True``) the generator admits no
        unique stationary distribution (a reducible ``A_z``, or the degenerate
        ``w_rate == 0`` benchmark; pass ``compute_kfe=False`` for the HJB alone).

    Warns
    -----
    RuntimeWarning
        If ``max_iter`` is exhausted before the sup-norm falls below ``tol``. The
        returned ``HJBSolution`` then holds the last iterate with ``converged=False``;
        the solver does not raise.
    """
    t_start = time.time()

    max_iter = int(max_iter)
    if max_iter < 1:
        raise ValueError(f"solve_hjb_achdou: max_iter must be an integer >= 1, got {max_iter}")

    if a_grid is None:
        a_grid = np.linspace(a_min, a_max, Na)
    else:
        a_grid = np.asarray(a_grid, dtype=float)
    if a_grid.ndim != 1 or a_grid.size < 2 or not np.all(np.diff(a_grid) > 0):
        raise ValueError(
            "a_grid must be a finite, strictly increasing 1-D array with at least two points"
        )
    Na = len(a_grid)

    if e_grid is None:
        e_grid = np.array([0.2, 1.0])
    else:
        e_grid = np.asarray(e_grid, dtype=float)
    Ne = len(e_grid)

    A_z = _default_generator(Ne) if A_z is None else _validate_generator(A_z, Ne)

    custom_u = utility is not None or u_prime is not None or u_prime_inv is not None
    if custom_u and (utility is None or u_prime is None or u_prime_inv is None):
        raise ValueError("pass utility, u_prime and u_prime_inv together, or none of them (CRRA)")
    if not custom_u:
        def utility(c):
            if abs(gamma_r - 1.0) < 1e-7:
                return np.log(c)
            return (c ** (1.0 - gamma_r)) / (1.0 - gamma_r)

        def u_prime(c):
            return c ** (-gamma_r)

        def u_prime_inv(x):
            return x ** (-1.0 / gamma_r)
    if income is None:
        s0 = r_rate * a_grid[:, None] + w_rate * e_grid[None, :]
    else:
        s0 = np.asarray(income, dtype=float)
        if s0.shape != (Na, Ne) or not np.all(np.isfinite(s0)):
            raise ValueError(f"income must be a finite ({Na}, {Ne}) array; got shape {s0.shape}")
    cake = w_rate == 0.0 and income is None and not custom_u

    if cake and a_grid[0] <= 0.0:
        raise ValueError(
            "w_rate == 0.0 selects the analytic CRRA cake-eating mode, whose closed-form "
            "guess c(a) = mu * a and marginal utility (mu * a)**(-gamma) are singular at "
            f"a <= 0; got a_grid[0] = {a_grid[0]}. Pass a_min > 0 (e.g. a_min=1.0)."
        )

    da = np.diff(a_grid)
    da_fwd = np.append(da, da[-1])
    da_bwd = np.insert(da, 0, da[0])

    # Initial Value Function guess
    is_unconstrained = cake or (v_prime_boundary is not None)

    if cake:
        mu_rate = max((rho_val - (1.0 - gamma_r) * r_rate) / gamma_r, 1e-6)
        c_init = mu_rate * a_grid
        if abs(gamma_r - 1.0) < 1e-7:
            V = np.tile(np.log(c_init)[:, None] / rho_val, (1, Ne))
        else:
            V = np.tile(((c_init ** (1.0 - gamma_r)) / ((1.0 - gamma_r) * rho_val))[:, None], (1, Ne))
    elif custom_u or income is not None:
        V = utility(np.maximum(s0, 1e-6)) / rho_val
    else:
        V = np.zeros((Na, Ne))
        for k in range(Ne):
            flow_inc = np.maximum(r_rate * a_grid + w_rate * e_grid[k], 1e-6)
            if abs(gamma_r - 1.0) < 1e-7:
                V[:, k] = np.log(flow_inc) / rho_val
            else:
                V[:, k] = (flow_inc ** (1.0 - gamma_r)) / ((1.0 - gamma_r) * rho_val)

    c_policy = np.zeros((Na, Ne))
    s_drift = np.zeros((Na, Ne))
    dist = 1.0
    A = None

    for iter_count in range(1, max_iter + 1):
        V_old = V.copy()

        # Upwind finite differences
        V_forward = np.zeros((Na, Ne))
        V_backward = np.zeros((Na, Ne))

        for k in range(Ne):
            if v_prime_boundary is not None and v_prime_boundary[1] is not None:
                v_fwd_bound = float(v_prime_boundary[1])
            elif cake:
                mu_rate = max((rho_val - (1.0 - gamma_r) * r_rate) / gamma_r, 1e-6)
                v_fwd_bound = float((mu_rate * a_grid[-1]) ** (-gamma_r))
            else:
                v_fwd_bound = float(u_prime(max(s0[-1, k], 1e-6)))

            if v_prime_boundary is not None and v_prime_boundary[0] is not None:
                v_bwd_bound = float(v_prime_boundary[0])
            elif cake:
                mu_rate = max((rho_val - (1.0 - gamma_r) * r_rate) / gamma_r, 1e-6)
                v_bwd_bound = float((mu_rate * a_grid[0]) ** (-gamma_r))
            else:
                v_bwd_bound = float(u_prime(max(s0[0, k], 1e-6)))

            V_forward[:-1, k] = (V[1:, k] - V[:-1, k]) / da
            V_forward[-1, k] = v_fwd_bound

            V_backward[1:, k] = (V[1:, k] - V[:-1, k]) / da
            V_backward[0, k] = v_bwd_bound

        c_forward = np.maximum(u_prime_inv(np.maximum(V_forward, 1e-12)), 1e-8)
        s_forward = s0 - c_forward

        c_backward = np.maximum(u_prime_inv(np.maximum(V_backward, 1e-12)), 1e-8)
        # On a fine grid an intermediate value iterate can have a flat or
        # decreasing segment. Inverting a clipped slope there would put an
        # enormous exit rate in the generator and erase the next value
        # difference in floating point. Take a finite policy step instead.
        # A positive slope always uses the original first-order condition.
        if not is_unconstrained and np.any(V_backward <= 0.0):
            fallback = 2.0 * np.maximum(c_policy, np.maximum(s0, 1e-6))
            c_backward = np.where(V_backward <= 0.0, fallback, c_backward)
        s_backward = s0 - c_backward

        if cake:
            mu_rate = max((rho_val - (1.0 - gamma_r) * r_rate) / gamma_r, 1e-6)
            c_zero = np.maximum(mu_rate * a_grid[:, None], 1e-8)
        else:
            c_zero = np.maximum(s0, 1e-8)

        use_fwd = (s_forward > 0)
        if not is_unconstrained:
            use_fwd[-1, :] = False  # Boundary condition at a_max

        use_bwd = (s_backward < 0) & (~use_fwd)
        if not is_unconstrained:
            use_bwd[0, :] = False   # Borrowing constraint at a_min

        use_zero = (~use_fwd) & (~use_bwd)

        c_policy = c_forward * use_fwd + c_backward * use_bwd + c_zero * use_zero
        s_drift = s_forward * use_fwd + s_backward * use_bwd

        u_val = utility(c_policy)

        # Assemble infinitesimal generator matrix A^n
        row_idx = []
        col_idx = []
        data = []
        b_boundary = np.zeros(Na * Ne)

        for k in range(Ne):
            offset = k * Na
            for i in range(Na):
                row = offset + i
                if i > 0:
                    X = max(-s_drift[i, k], 0.0) / da_bwd[i]
                else:
                    X = 0.0
                    if s_drift[0, k] < 0:
                        b_boundary[row] += s_drift[0, k] * V_backward[0, k]

                if i < Na - 1:
                    Z = max(s_drift[i, k], 0.0) / da_fwd[i]
                else:
                    Z = 0.0
                    if s_drift[Na - 1, k] > 0:
                        b_boundary[row] += s_drift[Na - 1, k] * V_forward[-1, k]

                Y = -X - Z

                if i > 0 and X > 0:
                    row_idx.append(row)
                    col_idx.append(offset + i - 1)
                    data.append(X)
                if i < Na - 1 and Z > 0:
                    row_idx.append(row)
                    col_idx.append(offset + i + 1)
                    data.append(Z)

                for l in range(Ne):
                    jump_rate = A_z[k, l]
                    if l == k:
                        jump_rate += Y
                    if jump_rate != 0:
                        row_idx.append(row)
                        col_idx.append(l * Na + i)
                        data.append(jump_rate)

        A = sp.csr_matrix((data, (row_idx, col_idx)), shape=(Na * Ne, Na * Ne))

        # Solve implicit M-matrix system: [(\rho + 1/\Delta)I - A] v^{n+1} = u(c^n) + b_boundary + (1/\Delta) v^n
        B = (rho_val + 1.0 / Delta) * sp.eye(Na * Ne, format="csr") - A
        rhs = u_val.ravel(order="F") + b_boundary + (1.0 / Delta) * V_old.ravel(order="F")

        v_new = spla.spsolve(sp.csc_matrix(B), rhs)
        V = v_new.reshape((Na, Ne), order="F")

        dist = float(np.max(np.abs(V - V_old)))
        if dist < tol:
            break

    elapsed = time.time() - t_start
    converged = bool(dist < tol)
    if not converged:
        warnings.warn(
            f"solve_hjb_achdou did not converge in {max_iter} iterations "
            f"(sup-norm {dist:.3e} > tol {tol:.1e}); the returned HJBSolution has converged=False",
            RuntimeWarning, stacklevel=_caller_stacklevel(),
        )

    g_dist = None
    mass_residual = 0.0
    if compute_kfe and A is not None:
        try:
            g_dist, mass_residual = solve_kfe_achdou(A, a_grid, e_grid, return_residual=True)
        except ValueError as exc:
            if not cake:
                raise
            raise ValueError(
                f"{exc} The w_rate == 0 cake-eating benchmark has no income risk, so its "
                "stationary distribution is degenerate (all mass at a_min for r < rho, at "
                "a_max for r > rho, arbitrary at r == rho) and the discretised drift "
                "vanishes at several nodes; pass compute_kfe=False to obtain the HJB "
                "solution alone."
            ) from exc

    return HJBSolution(
        V=V,
        c_policy=c_policy,
        s_drift=s_drift,
        a_grid=a_grid,
        e_grid=e_grid,
        n_iter=iter_count,
        elapsed=elapsed,
        r_rate=r_rate,
        w_rate=w_rate,
        rho_val=rho_val,
        gamma_r=gamma_r,
        converged=converged,
        g_dist=g_dist,
        A_generator=A,
        mass_residual=mass_residual,
    )


def _stationary_markov_distribution(A_z: np.ndarray) -> np.ndarray:
    """Compute stationary distribution of continuous-time generator A_z."""
    Ne = A_z.shape[0]
    if Ne == 1:
        return np.array([1.0])
    M = A_z.T.copy()
    M[0, :] = 1.0
    rhs = np.zeros(Ne)
    rhs[0] = 1.0
    try:
        p = np.linalg.solve(M, rhs)
        p = np.maximum(p, 0.0)
        return p / np.sum(p)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
        return np.full(Ne, 1.0 / Ne)


def solve_aiyagari_continuous_hjb(
    alpha: float = 0.33,
    delta: float = 0.05,
    rho_val: float = 0.05,
    gamma_r: float = 2.0,
    Na: int = 100,
    a_min: float = 0.0,
    a_max: float = 30.0,
    a_grid: np.ndarray | None = None,
    e_grid: np.ndarray | None = None,
    A_z: np.ndarray | None = None,
    r_min: float = 0.005,
    r_max: float | None = None,
    tol_ge: float = 1e-4,
    max_iter_ge: int = 40,
    max_iter_hjb: int = 100,
    tol_hjb: float = 1e-8,
    Delta: float = 1e4,
) -> AiyagariContinuousHJBResult:
    """Solve continuous-time Aiyagari general equilibrium via HJB and adjoint KFE.

    Finds the market-clearing interest rate r* in ``[r_min, r_max]`` (``r_max`` must
    lie below the discount rate ``rho_val``, above which households have no
    stationary wealth distribution) balancing aggregate capital supply
    K^s(r) = \\int a g(a, z) da and firm capital demand K^d(r) from Cobb-Douglas FOCs.
    Brent's method runs with an x-tolerance derived from ``tol_ge`` and the
    bracket's secant slope, and the bracket is tightened from the cached
    evaluations (up to three further passes) until |K^s(r*) - K^d(r*)| < tol_ge.
    ``converged`` is True iff that residual criterion holds at the returned
    ``r_star``, whether or not a Brent pass ran out of ``max_iter_ge`` iterations
    (``n_iter_ge`` counts the iterations actually used).

    Parameters
    ----------
    alpha : float, default 0.33
        Capital share in production function Y = K^alpha L^{1-alpha}.
    delta : float, default 0.05
        Capital depreciation rate.
    rho_val : float, default 0.05
        Household discount rate.
    gamma_r : float, default 2.0
        CRRA risk aversion coefficient.
    Na : int, default 100
        Number of asset grid points.
    a_min : float, default 0.0
        Borrowing limit.
    a_max : float, default 30.0
        Upper asset boundary.
    a_grid : np.ndarray, optional
        Custom asset grid of shape (Na,).
    e_grid : np.ndarray, optional
        Income states of shape (Ne,).
    A_z : np.ndarray, optional
        Income generator matrix of shape (Ne, Ne).
    r_min : float, default 0.005
        Lower bound on interest rate search bracket (must exceed ``-delta``).
    r_max : float, optional
        Upper bound on interest rate search bracket (defaults to rho_val - 0.002;
        must satisfy ``r_min < r_max < rho_val``).
    tol_ge : float, default 1e-4
        Equilibrium market clearing tolerance |K^s - K^d| < tol_ge. Drives the
        root-finding tolerance and the ``converged`` flag of the result.
    max_iter_ge : int, default 40
        Maximum Brent iterations per bracket pass.
    max_iter_hjb : int, default 100
        Maximum HJB policy iterations.
    tol_hjb : float, default 1e-8
        HJB policy iteration convergence tolerance.
    Delta : float, default 1e4
        Implicit time step for HJB solver.

    Returns
    -------
    AiyagariContinuousHJBResult
        Container with equilibrium prices (r*, w*), aggregate allocations (K*, L*, Y*),
        household solution, stationary distribution, and market clearing diagnostics.

    Raises
    ------
    ValueError
        If the bracket is invalid (``r_min >= r_max``, ``r_max >= rho_val`` or
        ``r_min <= -delta``) or ``A_z`` is not a valid (Ne, Ne) generator.
    """
    t_start = time.time()

    if a_grid is None:
        a_grid = np.linspace(a_min, a_max, Na)
    else:
        a_grid = np.asarray(a_grid, dtype=float)
        Na = len(a_grid)

    if e_grid is None:
        e_grid = np.array([0.2, 1.0])
    else:
        e_grid = np.asarray(e_grid, dtype=float)
    Ne = len(e_grid)

    A_z = _default_generator(Ne) if A_z is None else _validate_generator(A_z, Ne)

    if r_max is None:
        r_max = rho_val - 0.002
    if r_max >= rho_val:
        raise ValueError(
            f"r_max ({r_max}) must be below rho_val ({rho_val}): households have no "
            "stationary wealth distribution at r >= rho."
        )
    if r_min >= r_max:
        raise ValueError(f"r_min ({r_min}) must be < r_max ({r_max}).")
    if r_min <= -delta:
        raise ValueError(f"r_min ({r_min}) must exceed -delta ({-delta}) for the firm FOC to be defined.")

    # Stationary distribution of productivity and aggregate labor supply L
    p_z = _stationary_markov_distribution(A_z)
    L_star = float(np.sum(e_grid * p_z))

    # Grid quadrature integration weights (identical to the KFE normalisation weights)
    w_a = _quadrature_weights(a_grid)

    eval_cache: dict[float, tuple[float, float, float, HJBSolution]] = {}

    def _eval_r(r_trial: float) -> float:
        if r_trial in eval_cache:
            return eval_cache[r_trial][0]

        # Firm first-order conditions
        k_over_l = (alpha / (r_trial + delta)) ** (1.0 / (1.0 - alpha))
        Kd = float(L_star * k_over_l)
        w = float((1.0 - alpha) * (k_over_l ** alpha))

        sol = solve_hjb_achdou(
            r_rate=r_trial,
            w_rate=w,
            rho_val=rho_val,
            gamma_r=gamma_r,
            Na=Na,
            a_min=a_min,
            a_max=a_max,
            a_grid=a_grid,
            e_grid=e_grid,
            A_z=A_z,
            Delta=Delta,
            max_iter=max_iter_hjb,
            tol=tol_hjb,
            compute_kfe=True,
        )

        g = sol.g_dist
        if g is None:
            raise RuntimeError("KFE distribution was not computed in HJB solve.")

        Ks = float(np.sum(a_grid[:, None] * g * w_a[:, None]))
        excess = Ks - Kd
        eval_cache[r_trial] = (excess, Ks, Kd, sol)
        return excess

    # Check / adapt brackets for Brent's method
    f_low = _eval_r(r_min)
    f_high = _eval_r(r_max)

    r_low_adj = r_min
    r_high_adj = r_max

    # Expand lower bound if needed
    attempts = 0
    while f_low > 0 and r_low_adj > 0.001 and attempts < 5:
        r_low_adj = max(0.001, r_low_adj / 2.0)
        f_low = _eval_r(r_low_adj)
        attempts += 1

    # Expand upper bound if needed
    attempts = 0
    while f_high < 0 and r_high_adj < rho_val - 1e-4 and attempts < 5:
        r_high_adj = (r_high_adj + rho_val) / 2.0
        f_high = _eval_r(r_high_adj)
        attempts += 1

    n_iter_brent = 1

    if f_low * f_high > 0:
        # Fallback: pick the best candidate among cached evaluations
        r_star = min(eval_cache.keys(), key=lambda r: abs(eval_cache[r][0]))
    else:
        # x-tolerance implied by tol_ge through the bracket's secant slope (f_low < 0 < f_high)
        slope = (f_high - f_low) / (r_high_adj - r_low_adj)
        xtol = min(1e-5, max(0.5 * tol_ge / max(slope, 1e-8), 1e-12))
        rtol = max(4.0 * np.finfo(float).eps, min(1e-5, xtol))
        res = opt.root_scalar(
            _eval_r,
            bracket=[r_low_adj, r_high_adj],
            method="brentq",
            xtol=xtol,
            rtol=rtol,
            maxiter=max_iter_ge,
        )
        r_star = float(res.root)
        n_iter_brent = int(res.iterations)

        # Tighten the bracket from the cached evaluations until |K^s - K^d| < tol_ge.
        # Each pass gets max_iter_ge Brent iterations, whether or not the previous
        # pass shrank its x-interval below xtol: the target is the residual, not xtol.
        for _ in range(3):
            if abs(_eval_r(r_star)) < tol_ge:
                break
            r_lo = max((r for r, v in eval_cache.items() if v[0] < 0.0), default=None)
            r_hi = min((r for r, v in eval_cache.items() if v[0] > 0.0), default=None)
            if r_lo is None or r_hi is None or r_hi <= r_lo:
                break
            xtol = max(xtol * 1e-2, 1e-14)
            rtol = max(4.0 * np.finfo(float).eps, min(rtol, xtol))
            res = opt.root_scalar(
                _eval_r,
                bracket=[r_lo, r_hi],
                method="brentq",
                xtol=xtol,
                rtol=rtol,
                maxiter=max_iter_ge,
            )
            r_star = float(res.root)
            n_iter_brent += int(res.iterations)

    _eval_r(r_star)
    excess_cap, Ks_star, Kd_star, sol_star = eval_cache[r_star]
    # The documented criterion: converged iff the market clears to tol_ge at r_star.
    # Brent's own x-interval flag is deliberately not consulted: an iteration-starved
    # pass whose last iterate already clears the market has found the equilibrium,
    # and a pass that shrank the interval without clearing it has not.
    converged_ge = bool(abs(excess_cap) < tol_ge)

    k_over_l_star = (alpha / (r_star + delta)) ** (1.0 / (1.0 - alpha))
    w_star = float((1.0 - alpha) * (k_over_l_star ** alpha))
    Y_star = float((Kd_star ** alpha) * (L_star ** (1.0 - alpha)))
    K_star = float(Ks_star)

    elapsed = time.time() - t_start

    return AiyagariContinuousHJBResult(
        r_star=r_star,
        w_star=w_star,
        K_star=K_star,
        Kd_star=Kd_star,
        Ks_star=Ks_star,
        L_star=L_star,
        Y_star=Y_star,
        excess_capital=excess_cap,
        hjb_solution=sol_star,
        g_dist=sol_star.g_dist,  # type: ignore[arg-type]
        converged=converged_ge,
        n_iter_ge=n_iter_brent,
        elapsed=elapsed,
    )


# ---------------------------------------------------------------------------
# Two-Asset Continuous-Time HJB & Adjoint 2D KFE Engine (Kaplan, Moll & Violante 2018)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TwoAssetHJBSolution(Mapping, _TabularResultMixin):
    """Kaplan, Moll & Violante (2018) Two-Asset Continuous-Time HJB & Adjoint 2D KFE container."""

    V: np.ndarray
    c_policy: np.ndarray
    d_policy: np.ndarray
    s_b_drift: np.ndarray
    s_a_drift: np.ndarray
    chi_cost: np.ndarray
    b_grid: np.ndarray
    a_grid: np.ndarray
    e_grid: np.ndarray
    n_iter: int
    elapsed: float
    r_b: float = 0.01
    r_a: float = 0.04
    w_rate: float = 1.0
    rho_val: float = 0.05
    gamma_r: float = 2.0
    converged: bool = True
    g_dist: np.ndarray | None = None
    mass_dist: np.ndarray | None = None
    A_generator: Any = None
    mass_residual: float = 0.0
    htm_shares: dict[str, float] = None  # type: ignore[assignment]
    solver_diagnostics: Any = None

    def __post_init__(self) -> None:
        if self.htm_shares is None:
            object.__setattr__(self, "htm_shares", {})

    _MAPPING_KEYS: ClassVar[tuple[str, ...]] = (
        "V",
        "c_policy",
        "d_policy",
        "s_b_drift",
        "s_a_drift",
        "chi_cost",
        "b_grid",
        "a_grid",
        "e_grid",
        "n_iter",
        "elapsed",
        "r_b",
        "r_a",
        "w_rate",
        "rho_val",
        "gamma_r",
        "converged",
        "g_dist",
        "mass_dist",
        "mass_residual",
        "htm_shares",
    )

    def __getitem__(self, key: str) -> Any:
        if key not in self:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self):
        return iter(self._MAPPING_KEYS)

    def __len__(self) -> int:
        return len(self._MAPPING_KEYS)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and any(field.name == key for field in fields(self))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TwoAssetHJBSolution):
            return NotImplemented
        return _result_fields_equal(self, other)

    __hash__ = None  # type: ignore[assignment]

    def summary(self) -> pd.DataFrame:
        records = [
            {"Metric": "Liquid Bond Grid Points (Nb)", "Value": str(len(self.b_grid))},
            {"Metric": "Illiquid Asset Grid Points (Na)", "Value": str(len(self.a_grid))},
            {"Metric": "Income Shock States (Ne)", "Value": str(len(self.e_grid))},
            {"Metric": "Total State Space", "Value": str(len(self.b_grid) * len(self.a_grid) * len(self.e_grid))},
            {"Metric": "Iterations", "Value": str(self.n_iter)},
            {"Metric": "Converged", "Value": str(self.converged)},
            {"Metric": "Liquid Return (r_b)", "Value": f"{self.r_b:.4f}"},
            {"Metric": "Illiquid Return (r_a)", "Value": f"{self.r_a:.4f}"},
            {"Metric": "Wage Rate (w)", "Value": f"{self.w_rate:.4f}"},
            {"Metric": "Discount Rate (rho)", "Value": f"{self.rho_val:.4f}"},
            {"Metric": "Risk Aversion (gamma)", "Value": f"{self.gamma_r:.4f}"},
            {"Metric": "KFE Mass Conservation Error", "Value": f"{self.mass_residual:.2e}"},
        ]
        for k, v in self.htm_shares.items():
            records.append({"Metric": k, "Value": f"{float(v):.6f}"})
        return pd.DataFrame(records).set_index("Metric")

    def to_frame(self) -> pd.DataFrame:
        nb, na, ne = self.V.shape
        b_idx, a_idx, e_idx = np.meshgrid(
            np.arange(nb), np.arange(na), np.arange(ne), indexing="ij"
        )
        data: dict[str, Any] = {
            "b_idx": b_idx.ravel(),
            "a_idx": a_idx.ravel(),
            "e_idx": e_idx.ravel(),
            "liquid_b": self.b_grid[b_idx.ravel()],
            "illiquid_a": self.a_grid[a_idx.ravel()],
            "prod_e": self.e_grid[e_idx.ravel()],
            "value_V": self.V.ravel(),
            "consumption_c": self.c_policy.ravel(),
            "deposit_d": self.d_policy.ravel(),
            "drift_b": self.s_b_drift.ravel(),
            "drift_a": self.s_a_drift.ravel(),
            "adjust_cost_chi": self.chi_cost.ravel(),
        }
        if self.g_dist is not None:
            data["density_g"] = self.g_dist.ravel()
        if self.mass_dist is not None:
            data["mass_pi"] = self.mass_dist.ravel()
        return pd.DataFrame(data)


def solve_two_asset_kfe_achdou(
    A: sp.spmatrix,
    b_grid: np.ndarray,
    a_grid: np.ndarray,
    e_grid: np.ndarray,
    return_residual: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Solve the 2D continuous-time Kolmogorov Forward Equation ``A^T pi = 0``.

    Returns the stationary density ``g(b, a, e)`` of shape ``(Nb, Na, Ne)``
    normalised so that ``sum_{i,j,k} g_{i,j,k} w_{b,i} w_{a,j} == 1`` on any
    uniform or non-uniform 2D grid, using Fortran column-major state ordering
    ``idx = i + Nb * j + (Nb * Na) * k``.
    """
    b_arr = np.asarray(b_grid, dtype=float)
    a_arr = np.asarray(a_grid, dtype=float)
    e_arr = np.asarray(e_grid, dtype=float)
    Nb, Na, Ne = len(b_arr), len(a_arr), len(e_arr)
    N = Nb * Na * Ne
    if tuple(A.shape) != (N, N):
        raise ValueError(f"A must have shape ({N}, {N}) for Nb={Nb}, Na={Na}, Ne={Ne}; got {A.shape}")
    if Nb < 2 or not np.all(np.diff(b_arr) > 0):
        raise ValueError("b_grid must be strictly increasing with >= 2 nodes")
    if Na < 2 or not np.all(np.diff(a_arr) > 0):
        raise ValueError("a_grid must be strictly increasing with >= 2 nodes")

    w_b = _quadrature_weights(b_arr)
    w_a = _quadrature_weights(a_arr)
    w_3d = np.broadcast_to(w_b[:, None, None] * w_a[None, :, None], (Nb, Na, Ne))
    quad_flat = w_3d.ravel(order="F")

    # Closed communicating classes on the occupied state graph: restrict solve to
    # the unique recurrent closed class (or pin one accessible node per closed class
    # if only one closed class exists, handling transient unreachable corners cleanly!)
    coo = sp.coo_matrix(A)
    mask = (coo.row != coo.col) & (coo.data > 0.0)
    off = sp.csr_matrix(
        (np.ones(int(mask.sum())), (coo.row[mask], coo.col[mask])), shape=(N, N)
    )
    n_comp, labels = connected_components(off, directed=True, connection="strong")
    src, dst = off.nonzero()
    open_classes = np.unique(labels[src[labels[src] != labels[dst]]])
    closed_ids = np.setdiff1d(np.arange(n_comp), open_classes)
    if closed_ids.size != 1:
        raise ValueError(
            f"2D KFE has no unique stationary distribution: generator has {closed_ids.size} "
            "closed communicating classes (exactly 1 required)."
        )

    keep = np.flatnonzero(labels == closed_ids[0])
    A_sub = A.tocsc()[keep][:, keep]
    n_sub = len(keep)
    # Pin node 0 of the recurrent closed class with positive diagonal shift
    M_sub = A_sub.T.tocsc() + sp.csc_matrix(([1.0], ([0], [0])), shape=(n_sub, n_sub))
    rhs_sub = np.zeros(n_sub, dtype=float)
    rhs_sub[0] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", spla.MatrixRankWarning)
        p_sub = np.asarray(spla.spsolve(M_sub, rhs_sub), dtype=float)

    if not np.all(np.isfinite(p_sub)) or float(np.max(p_sub)) <= 0.0:
        raise ValueError("2D KFE linear solve failed to produce a finite positive mass vector")

    pi = np.zeros(N, dtype=float)
    pi[keep] = np.maximum(p_sub, 0.0)
    pi_sum = float(np.sum(pi))
    if pi_sum <= 0.0:
        raise ValueError("2D KFE produced zero total mass")
    pi = pi / pi_sum

    g_flat = pi / quad_flat
    mass_res = float(abs(np.sum(g_flat * quad_flat) - 1.0))
    g_3d = g_flat.reshape((Nb, Na, Ne), order="F")
    if return_residual:
        return g_3d, mass_res
    return g_3d


def _kmv_cost_and_optimal_deposit(
    Vb: np.ndarray,
    Va: np.ndarray,
    a_3d: np.ndarray,
    chi_0: float,
    chi_1: float,
    chi_2: float,
    a_bar: float,
    *,
    sign_mode: str,
    d_cap_pos: float = 50.0,
    custom_cost_fn: Any = None,
    custom_cost_deriv_fn: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute directional optimal deposit ``d`` (``sign_mode='pos'`` or ``'neg'``) and cost ``chi(d, a)``.

    Guarantees ``-d - chi(d, a) >= 0`` for all negative withdrawals ``d < 0`` so
    every off-diagonal entry of the 2D upwind generator ``A`` is strictly ``>= 0``
    (M-matrix property).
    """
    valid_marg = np.isfinite(Vb) & np.isfinite(Va) & (Vb > 1e-8) & (Va > 0.0)
    Vb_safe = np.where(valid_marg, Vb, 1.0)
    Va_safe = np.where(valid_marg, Va, 1.0)
    q = np.where(valid_marg, np.clip(Va_safe / Vb_safe - 1.0, -10.0, 10.0), 0.0)

    if custom_cost_fn is None:
        scale_a = a_3d + float(a_bar)
        inv_exp = 1.0 / (float(chi_2) - 1.0)
        if sign_mode == "pos":
            excess = np.maximum(q - float(chi_0), 0.0)
            d_opt = np.minimum(scale_a * ((excess / float(chi_1)) ** inv_exp), float(d_cap_pos))
        else:
            excess = np.maximum(-q - float(chi_0), 0.0)
            d_raw = -scale_a * ((excess / float(chi_1)) ** inv_exp)
            # Maximum economically admissible withdrawal where marginal cost |chi_d| == 1
            if float(chi_0) >= 1.0:
                d_opt = np.zeros_like(d_raw)
            else:
                d_max_w = np.minimum(
                    scale_a * (((1.0 - float(chi_0)) / float(chi_1)) ** inv_exp),
                    float(d_cap_pos),
                )
                d_opt = np.maximum(d_raw, -d_max_w)
        abs_d = np.abs(d_opt)
        chi_val = float(chi_0) * abs_d + (float(chi_1) / float(chi_2)) * scale_a * ((abs_d / scale_a) ** float(chi_2))
        return d_opt, chi_val

    # General convex symbolic cost_fn(d) & cost_deriv_fn(d) via bracketed vector bisection
    if sign_mode == "pos":
        c_hi = np.full_like(q, 50.0)
        d_lo = np.zeros_like(q)
        d_hi = c_hi.copy()
        # Active where q > lim_{d->0+} chi_d(d)
        slope_0 = np.asarray(custom_cost_deriv_fn(np.full_like(q, 1e-10)), dtype=float)
        active = q > slope_0
        if not np.any(active):
            z = np.zeros_like(q)
            return z, z
        for _ in range(46):
            mid = 0.5 * (d_lo + d_hi)
            cd = np.asarray(custom_cost_deriv_fn(mid), dtype=float)
            d_lo = np.where(cd < q, mid, d_lo)
            d_hi = np.where(cd >= q, mid, d_hi)
        d_opt = np.where(active, 0.5 * (d_lo + d_hi), 0.0)
    else:
        slope_0n = np.asarray(custom_cost_deriv_fn(np.full_like(q, -1e-10)), dtype=float)
        active_n = (q < slope_0n) & (slope_0n > -1.0)
        if not np.any(active_n):
            z = np.zeros_like(q)
            return z, z
        # Target chi_d(d) = max(q, -1 + 1e-10) so 1 + chi_d >= 0 => -d - chi(d) >= 0
        q_target = np.maximum(q, -1.0 + 1e-9)
        d_lo_n = np.full_like(q, -50.0)
        d_hi_n = np.zeros_like(q)
        for _ in range(46):
            mid = 0.5 * (d_lo_n + d_hi_n)
            cd = np.asarray(custom_cost_deriv_fn(mid), dtype=float)
            d_lo_n = np.where(cd > q_target, mid, d_lo_n)
            d_hi_n = np.where(cd <= q_target, mid, d_hi_n)
        d_opt = np.where(active_n, 0.5 * (d_lo_n + d_hi_n), 0.0)

    chi_val = np.where(d_opt != 0.0, np.maximum(np.asarray(custom_cost_fn(d_opt), dtype=float), 0.0), 0.0)
    return d_opt, chi_val


def solve_two_asset_hjb_achdou(
    r_b: float = 0.01,
    r_a: float = 0.04,
    w_rate: float = 1.0,
    rho_val: float = 0.05,
    gamma_r: float = 2.0,
    Nb: int = 35,
    Na: int = 35,
    *,
    b_min: float = 0.0,
    b_max: float = 15.0,
    a_min: float = 0.0,
    a_max: float = 40.0,
    b_grid: np.ndarray | None = None,
    a_grid: np.ndarray | None = None,
    e_grid: np.ndarray | None = None,
    A_z: np.ndarray | None = None,
    chi_0: float = 0.01,
    chi_1: float = 1.0,
    chi_2: float = 2.0,
    a_bar: float = 0.5,
    r_b_borrow: float | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
    Delta: float = 1e4,
    compute_kfe: bool = True,
    htm_b_tol: float | None = None,
    htm_a_tol: float | None = None,
    income_b: np.ndarray | None = None,
    drift_a0: np.ndarray | None = None,
    utility: Any = None,
    u_prime: Any = None,
    u_prime_inv: Any = None,
    custom_cost_fn: Any = None,
    custom_cost_deriv_fn: Any = None,
) -> TwoAssetHJBSolution:
    """Solve the Kaplan, Moll & Violante (2018) Two-Asset Continuous-Time HJB & Adjoint 2D KFE.

    Liquid bond ``b`` earns ``r_b`` (or ``r_b_borrow`` when ``b < 0``) and illiquid
    asset ``a >= 0`` earns ``r_a > r_b`` subject to convex/kinked deposit cost
    ``chi(d, a) = chi_0 |d| + (chi_1 / chi_2) (a + a_bar) (|d| / (a + a_bar))^{chi_2}``.
    Assembles a 2D upwind sparse CSC M-matrix ``[(rho + 1/Delta) I - A^n]`` with
    strictly non-negative off-diagonals and zero row sums, solving the stationary
    value function in ~10-20 implicit iterations and the adjoint 2D KFE stationary
    density ``g(b, a, e)``.
    """
    from puremacro.solvers.diagnostics import make_solver_diagnostic_record

    t_start = time.time()
    max_iter = int(max_iter)
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1; got {max_iter}")

    if b_grid is None:
        x_b = np.linspace(0.0, 1.0, int(Nb))
        b_arr = float(b_min) + (float(b_max) - float(b_min)) * (x_b ** 1.5)
    else:
        b_arr = np.asarray(b_grid, dtype=float)
    if b_arr.ndim != 1 or b_arr.size < 2 or not np.all(np.diff(b_arr) > 0):
        raise ValueError("b_grid must be strictly increasing 1-D array with >= 2 points")
    Nb = len(b_arr)

    if a_grid is None:
        x_a = np.linspace(0.0, 1.0, int(Na))
        a_arr = float(a_min) + (float(a_max) - float(a_min)) * (x_a ** 1.8)
    else:
        a_arr = np.asarray(a_grid, dtype=float)
    if a_arr.ndim != 1 or a_arr.size < 2 or not np.all(np.diff(a_arr) > 0) or a_arr[0] < 0.0:
        raise ValueError("a_grid must be non-negative, strictly increasing 1-D array with >= 2 points")
    Na = len(a_arr)

    if custom_cost_fn is None:
        if float(chi_0) < 0.0 or float(chi_1) <= 0.0 or float(chi_2) <= 1.0 or float(a_bar) <= 0.0:
            raise ValueError("Require chi_0 >= 0, chi_1 > 0, chi_2 > 1, and a_bar > 0")

    e_arr = np.array([0.4, 1.4], dtype=float) if e_grid is None else np.asarray(e_grid, dtype=float)
    Ne = len(e_arr)
    Az_mat = _default_generator(Ne) if A_z is None else _validate_generator(A_z, Ne)

    custom_u = utility is not None or u_prime is not None or u_prime_inv is not None
    if custom_u and (utility is None or u_prime is None or u_prime_inv is None):
        raise ValueError("pass utility, u_prime and u_prime_inv together, or none of them")
    if not custom_u:
        def utility(c: np.ndarray) -> np.ndarray:
            if abs(gamma_r - 1.0) < 1e-7:
                return np.log(c)
            return (c ** (1.0 - gamma_r)) / (1.0 - gamma_r)

        def u_prime(c: np.ndarray) -> np.ndarray:
            return c ** (-gamma_r)

        def u_prime_inv(x: np.ndarray) -> np.ndarray:
            return x ** (-1.0 / gamma_r)

    rb_borrow_val = float(r_b) if r_b_borrow is None else float(r_b_borrow)
    rb_vec = np.where(b_arr >= 0.0, float(r_b), rb_borrow_val)

    b_3d = np.broadcast_to(b_arr[:, None, None], (Nb, Na, Ne))
    a_3d = np.broadcast_to(a_arr[None, :, None], (Nb, Na, Ne))
    e_3d = np.broadcast_to(e_arr[None, None, :], (Nb, Na, Ne))

    if income_b is None:
        yb_0 = rb_vec[:, None, None] * b_3d + float(w_rate) * e_3d
    else:
        yb_0 = np.asarray(income_b, dtype=float)
        if yb_0.shape != (Nb, Na, Ne) or not np.all(np.isfinite(yb_0)):
            raise ValueError(f"income_b must be finite with shape ({Nb}, {Na}, {Ne})")

    if drift_a0 is None:
        sa_0 = float(r_a) * a_3d
    else:
        sa_0 = np.asarray(drift_a0, dtype=float)
        if sa_0.shape != (Nb, Na, Ne) or not np.all(np.isfinite(sa_0)):
            raise ValueError(f"drift_a0 must be finite with shape ({Nb}, {Na}, {Ne})")

    db = np.diff(b_arr)
    db_fwd = np.append(db, db[-1])[:, None, None]
    db_bwd = np.insert(db, 0, db[0])[:, None, None]
    da = np.diff(a_arr)
    da_fwd = np.append(da, da[-1])[None, :, None]
    da_bwd = np.insert(da, 0, da[0])[None, :, None]

    # Initial guess V^0 on equal-marginal-value manifold (Va = Vb => d^0 = 0)
    r_init_eff = max(float(r_b), 0.005)
    flow_guess = np.maximum(yb_0 + r_init_eff * a_3d, 1e-3)
    V = utility(flow_guess) / float(rho_val)
    d_cap_val = max(2.0 * float(a_arr[-1] - a_arr[0]), 25.0)

    N = Nb * Na * Ne
    idx_3d = np.arange(N).reshape((Nb, Na, Ne), order="F")
    eye_N = sp.eye(N, format="csc")

    c_policy = np.zeros((Nb, Na, Ne), dtype=float)
    d_policy = np.zeros((Nb, Na, Ne), dtype=float)
    chi_cost = np.zeros((Nb, Na, Ne), dtype=float)
    s_b_drift = np.zeros((Nb, Na, Ne), dtype=float)
    s_a_drift = np.zeros((Nb, Na, Ne), dtype=float)
    A_csc: sp.csc_matrix | None = None
    dist = 1.0

    for iter_count in range(1, max_iter + 1):
        V_old = V.copy()
        # Ramp implicit pseudo-timestep Delta smoothly during first 6 policy updates (KMV §B.2.3)
        delta_eff = min(float(Delta), 2.0 * (3.0 ** min(iter_count, 10)))

        # 1. Partial derivatives V_b (forward/backward) and V_a (forward/backward)
        Vb_F = np.empty_like(V)
        Vb_B = np.empty_like(V)
        Vb_F[:-1, :, :] = (V[1:, :, :] - V[:-1, :, :]) / db[:, None, None]
        Vb_F[-1, :, :] = u_prime(np.maximum(yb_0[-1, :, :], 1e-8))
        Vb_B[1:, :, :] = (V[1:, :, :] - V[:-1, :, :]) / db[:, None, None]
        Vb_B[0, :, :] = u_prime(np.maximum(yb_0[0, :, :], 1e-8))

        Va_F = np.empty_like(V)
        Va_B = np.empty_like(V)
        Va_F[:, :-1, :] = (V[:, 1:, :] - V[:, :-1, :]) / da[None, :, None]
        Va_F[:, -1, :] = 0.0  # state cap at a_max: no upward drift allowed at j = Na - 1
        Va_B[:, 1:, :] = (V[:, 1:, :] - V[:, :-1, :]) / da[None, :, None]
        Va_B[:, 0, :] = 1e12  # state constraint at a_min: no withdrawal allowed at j = 0

        # 2. Consumption upwind selection on s^c_b = yb_0 - c
        c_F = np.maximum(u_prime_inv(np.maximum(Vb_F, 1e-12)), 1e-10)
        sc_F = yb_0 - c_F
        c_B = np.maximum(u_prime_inv(np.maximum(Vb_B, 1e-12)), 1e-10)
        sc_B = yb_0 - c_B
        c_0 = np.maximum(yb_0, 1e-10)

        valid_F = sc_F > 0.0
        valid_F[-1, :, :] = False
        valid_B = sc_B < 0.0
        valid_B[0, :, :] = False

        Hc_F = np.where(valid_F, utility(c_F) + sc_F * Vb_F, -np.inf)
        Hc_B = np.where(valid_B, utility(c_B) + sc_B * Vb_B, -np.inf)
        Hc_0 = utility(c_0)

        pick_F = valid_F & (Hc_F >= Hc_B) & (Hc_F >= Hc_0)
        pick_B = valid_B & (~pick_F) & (Hc_B >= Hc_0)
        pick_0 = (~pick_F) & (~pick_B)

        c_policy = c_F * pick_F + c_B * pick_B + c_0 * pick_0
        sc_b = sc_F * pick_F + sc_B * pick_B

        # 3. Deposit upwind selection (KMV §B.2.2):
        #    - Depositing (d > 0): moves a UP (Va_F) and b DOWN (Vb_B); forbidden at i == 0 or j == Na - 1
        #    - Withdrawing (d < 0): moves a DOWN (Va_B) and b UP (Vb_F); forbidden at j == 0 or i == Nb - 1
        d_BF, chi_BF = _kmv_cost_and_optimal_deposit(
            Vb_B, Va_F, a_3d, chi_0, chi_1, chi_2, a_bar,
            sign_mode="pos", d_cap_pos=d_cap_val, custom_cost_fn=custom_cost_fn, custom_cost_deriv_fn=custom_cost_deriv_fn,
        )
        d_BF[0, :, :] = 0.0
        chi_BF[0, :, :] = 0.0
        d_BF[:, -1, :] = 0.0
        chi_BF[:, -1, :] = 0.0
        Hd_BF = d_BF * Va_F - (d_BF + chi_BF) * Vb_B

        d_FB, chi_FB = _kmv_cost_and_optimal_deposit(
            Vb_F, Va_B, a_3d, chi_0, chi_1, chi_2, a_bar,
            sign_mode="neg", d_cap_pos=d_cap_val, custom_cost_fn=custom_cost_fn, custom_cost_deriv_fn=custom_cost_deriv_fn,
        )
        d_FB[:, 0, :] = 0.0
        chi_FB[:, 0, :] = 0.0
        d_FB[-1, :, :] = 0.0
        chi_FB[-1, :, :] = 0.0
        Hd_FB = d_FB * Va_B + (-d_FB - chi_FB) * Vb_F

        use_dep = (d_BF > 0.0) & (Hd_BF >= Hd_FB) & (Hd_BF > 0.0)
        use_wit = (d_FB < 0.0) & (~use_dep) & (Hd_FB > 0.0)

        d_policy = d_BF * use_dep + d_FB * use_wit
        chi_cost = chi_BF * use_dep + chi_FB * use_wit

        # Passive illiquid drift capped at boundaries j = 0 (if negative) and j = Na - 1 (if positive)
        sa_pass_up = np.maximum(sa_0, 0.0)
        sa_pass_up[:, -1, :] = 0.0
        sa_pass_dn = np.maximum(-sa_0, 0.0)
        sa_pass_dn[:, 0, :] = 0.0

        s_b_drift = sc_b - d_policy - chi_cost
        s_a_drift = (sa_pass_up - sa_pass_dn) + d_policy

        # 4. Vectorized 2D sparse CSC M-matrix generator A assembly (all off-diagonals >= 0!)
        X_b = (np.maximum(-sc_b, 0.0) + np.where(use_dep, d_BF + chi_BF, 0.0)) / db_bwd
        X_b[0, :, :] = 0.0
        Z_b = (np.maximum(sc_b, 0.0) + np.where(use_wit, np.maximum(-d_FB - chi_FB, 0.0), 0.0)) / db_fwd
        Z_b[-1, :, :] = 0.0

        D_a = (sa_pass_dn + np.where(use_wit, -d_FB, 0.0)) / da_bwd
        D_a[:, 0, :] = 0.0
        U_a = (sa_pass_up + np.where(use_dep, d_BF, 0.0)) / da_fwd
        U_a[:, -1, :] = 0.0

        Y_diag = -(X_b + Z_b + D_a + U_a)

        rows_l: list[np.ndarray] = []
        cols_l: list[np.ndarray] = []
        vals_l: list[np.ndarray] = []

        # b-left (i - 1, j, k)
        mx = X_b[1:, :, :] > 0.0
        if np.any(mx):
            rows_l.append(idx_3d[1:, :, :][mx])
            cols_l.append(idx_3d[:-1, :, :][mx])
            vals_l.append(X_b[1:, :, :][mx])

        # b-right (i + 1, j, k)
        mz = Z_b[:-1, :, :] > 0.0
        if np.any(mz):
            rows_l.append(idx_3d[:-1, :, :][mz])
            cols_l.append(idx_3d[1:, :, :][mz])
            vals_l.append(Z_b[:-1, :, :][mz])

        # a-down (i, j - 1, k)
        md = D_a[:, 1:, :] > 0.0
        if np.any(md):
            rows_l.append(idx_3d[:, 1:, :][md])
            cols_l.append(idx_3d[:, :-1, :][md])
            vals_l.append(D_a[:, 1:, :][md])

        # a-up (i, j + 1, k)
        mu = U_a[:, :-1, :] > 0.0
        if np.any(mu):
            rows_l.append(idx_3d[:, :-1, :][mu])
            cols_l.append(idx_3d[:, 1:, :][mu])
            vals_l.append(U_a[:, :-1, :][mu])

        # Diagonal & Poisson productivity jumps
        n_ba = Nb * Na
        for k in range(Ne):
            blk_k = idx_3d[:, :, k].ravel(order="F")
            for l in range(Ne):
                if l == k:
                    rows_l.append(blk_k)
                    cols_l.append(blk_k)
                    vals_l.append(Y_diag[:, :, k].ravel(order="F") + float(Az_mat[k, k]))
                elif Az_mat[k, l] != 0.0:
                    rows_l.append(blk_k)
                    cols_l.append(idx_3d[:, :, l].ravel(order="F"))
                    vals_l.append(np.full(n_ba, float(Az_mat[k, l]), dtype=float))

        A_csc = sp.csc_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(N, N),
        )

        # Flow payoff includes adjustment cost only through liquid drift, u(c) is pure consumption felicity
        u_val = utility(c_policy).ravel(order="F")
        B_mat = (float(rho_val) + 1.0 / delta_eff) * eye_N - A_csc
        rhs = u_val + (1.0 / delta_eff) * V_old.ravel(order="F")
        V = np.asarray(spla.spsolve(B_mat, rhs), dtype=float).reshape((Nb, Na, Ne), order="F")

        dist = float(np.max(np.abs(V - V_old)))
        if dist < tol:
            break

    elapsed = time.time() - t_start
    converged = bool(dist < tol)
    if not converged:
        warnings.warn(
            f"solve_two_asset_hjb_achdou did not converge in {max_iter} iterations "
            f"(sup-norm {dist:.3e} > tol {tol:.1e})",
            RuntimeWarning,
            stacklevel=_caller_stacklevel(),
        )

    g_dist: np.ndarray | None = None
    mass_dist: np.ndarray | None = None
    mass_res = 0.0
    htm_dict: dict[str, float] = {}

    if compute_kfe and A_csc is not None:
        g_dist, mass_res = solve_two_asset_kfe_achdou(A_csc, b_arr, a_arr, e_arr, return_residual=True)
        w_b = _quadrature_weights(b_arr)
        w_a = _quadrature_weights(a_arr)
        mass_dist = g_dist * (w_b[:, None, None] * w_a[None, :, None])

        # Kaplan-Moll-Violante (2018) hand-to-mouth classification
        b_thresh = b_arr[0] + (
            float(htm_b_tol) if htm_b_tol is not None else max(float(b_arr[1] - b_arr[0]), 0.02 * float(w_rate))
        )
        a_thresh = a_arr[0] + (
            float(htm_a_tol) if htm_a_tol is not None else max(float(a_arr[1] - a_arr[0]), 0.05 * float(w_rate))
        )
        htm_b_mask = b_arr[:, None, None] <= b_thresh
        illiquid_pos_mask = a_arr[None, :, None] > a_thresh

        poor_htm = float(np.sum(mass_dist * (htm_b_mask & (~illiquid_pos_mask))))
        wealthy_htm = float(np.sum(mass_dist * (htm_b_mask & illiquid_pos_mask)))
        htm_dict = {
            "poor_htm_share": poor_htm,
            "wealthy_htm_share": wealthy_htm,
            "total_htm_share": poor_htm + wealthy_htm,
            "mean_liquid": float(np.sum(mass_dist * b_3d)),
            "mean_illiquid": float(np.sum(mass_dist * a_3d)),
            "mean_consumption": float(np.sum(mass_dist * c_policy)),
            "mean_adjust_cost": float(np.sum(mass_dist * chi_cost)),
        }

    diag = make_solver_diagnostic_record(
        converged=converged,
        iterations=iter_count,
        stopping_reason="tolerance_met" if converged else "max_iterations",
        solver_method="two_asset_hjb_upwind_csc",
        tolerance=float(tol),
        is_accurate=bool(converged and (not compute_kfe or mass_res <= 1e-10)),
        max_residual=max(float(dist), float(mass_res)),
        residual_norm=float(dist),
        residual_type="hjb_sup_norm_and_2d_kfe_mass",
        accuracy_tolerance=max(float(tol), 1e-10),
        residuals={"hjb_sup_norm": float(dist), "kfe_mass_residual": float(mass_res)},
        is_supported=True,
        regime="interior",
        evidence={"Nb": Nb, "Na": Na, "Ne": Ne, "htm_shares": htm_dict},
    )

    return TwoAssetHJBSolution(
        V=V,
        c_policy=c_policy,
        d_policy=d_policy,
        s_b_drift=s_b_drift,
        s_a_drift=s_a_drift,
        chi_cost=chi_cost,
        b_grid=b_arr,
        a_grid=a_arr,
        e_grid=e_arr,
        n_iter=iter_count,
        elapsed=elapsed,
        r_b=float(r_b),
        r_a=float(r_a),
        w_rate=float(w_rate),
        rho_val=float(rho_val),
        gamma_r=float(gamma_r),
        converged=converged,
        g_dist=g_dist,
        mass_dist=mass_dist,
        A_generator=A_csc,
        mass_residual=mass_res,
        htm_shares=htm_dict,
        solver_diagnostics=diag,
    )
