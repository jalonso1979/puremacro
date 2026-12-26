"""Validate monetary consumption gradients. Run from the repository root with

    python -m tools.reference_validation.validate_hank_adjoint

The direct comparison shares the household Jacobians. The nonlinear comparison
uses the separate finite-history equilibrium solver on a deterministic chain.
Only the geometric shock projection has a frozen external author reference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from puremacro.models import HANKEquilibriumWorkspace, monetary_scenario_tree
from puremacro.models.hank_adjoint import hank_consumption_gradient
from puremacro.models.one_asset_hank import _linear_system, calibrate_one_asset_hank

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures/hank_equilibrium"


def validate() -> dict:
    """Run small-grid numerical checks and raise on any failed comparison."""
    ss = calibrate_one_asset_hank(n_a=100, n_e=3)
    weights = np.r_[np.full(4, 0.25), np.zeros(36)]
    result = hank_consumption_gradient(ss, weights)
    A, B, outcomes, external, *_ = _linear_system(ss, len(weights))
    dx = np.linalg.solve(A, -B)
    direct = weights @ (outcomes["C"] @ dx + external["C"])
    np.testing.assert_allclose(result.gradient, direct, atol=1e-12, rtol=0)
    np.testing.assert_allclose(A @ dx + B, 0, atol=1e-12, rtol=0)
    if result.gradient[0] >= 0 or result.gradient[-1] != 0:
        raise AssertionError("unexpected sign or terminal effect")

    reference = FIXTURES / "hank_equilibrium_100_3_40.npz"
    checksum = hashlib.sha256(reference.read_bytes()).hexdigest()
    metadata = json.loads(reference.with_suffix(".json").read_text(encoding="utf-8"))
    if checksum != metadata["fixture_sha256"]:
        raise AssertionError("frozen equilibrium fixture checksum mismatch")
    with np.load(reference) as data:
        author = float(weights @ data["linear_C"])
    estimate = float(result.gradient @ (-0.0025 * 0.61 ** np.arange(40)))
    np.testing.assert_allclose(estimate, author, atol=2.5e-9, rtol=0)
    if estimate <= 0:
        raise AssertionError("unexpected easing response")

    # This solver re-evaluates policies and distribution paths at each step.
    t = 10
    tree = monetary_scenario_tree(horizon=t, innovations=(0.,), probabilities=(1.,), branch_date=0)
    workspace = HANKEquilibriumWorkspace(ss, tree)
    w = weights[:t]
    gradient = hank_consumption_gradient(ss, w).gradient
    directions = {"impact": np.eye(t)[0], "middle": np.eye(t)[4],
                  "mixed": np.random.default_rng(123).normal(size=t), "terminal": np.eye(t)[-1]}
    checks = []
    for name, direction in directions.items():
        predicted = float(gradient @ direction)
        for step in (3e-5, 1e-5, 3e-6):
            paths = []
            residuals = []
            for sign in (1., -1.):
                solution = workspace.solve(monetary_shocks=sign * step * direction, tolerance=1e-9)
                residual = float(solution.diagnostics["market_residual_max_abs"])
                if not solution.converged or not residual <= 1e-9:
                    raise AssertionError((name, sign, step, solution.diagnostics))
                paths.append(solution.paths["C"].to_numpy())
                residuals.append(residual)
            measured = float(w @ (paths[0] - paths[1]) / (2 * step))
            np.testing.assert_allclose(predicted, measured, atol=5e-6, rtol=0)
            checks.append(dict(direction=name, step=step, adjoint=predicted, nonlinear=measured,
                               abs_error=abs(predicted - measured), market_error=max(residuals)))
    return dict(n_a=100, n_e=3, horizon=40, objective="mean of first four consumption deviations",
                residual_norm=result.residual_norm, backward_error=result.backward_error,
                reciprocal_condition=result.reciprocal_condition,
                direct_max_abs_error=float(np.max(abs(result.gradient - direct))),
                impact=float(result.gradient[0]), terminal=float(result.gradient[-1]),
                author_sha256=checksum, author=author, estimate=estimate,
                author_abs_error=abs(estimate - author), nonlinear_horizon=t,
                nonlinear_max_abs_error=max(c["abs_error"] for c in checks), checks=checks)


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2, allow_nan=False))
