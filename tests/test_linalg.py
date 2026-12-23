"""Least squares that does not depend on the units of the regressors."""
import numpy as np
import pytest

from puremacro._linalg import dependent_column, scaled_inv_xtx, scaled_lstsq


@pytest.mark.parametrize("columns", [None, 3])
def test_scaled_lstsq_recovers_the_coefficients_in_any_units(columns):
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(80), 20.0 + rng.standard_normal(80), rng.standard_normal(80)])
    beta = rng.standard_normal(3 if columns is None else (3, columns))
    Y = X @ beta
    np.testing.assert_allclose(scaled_lstsq(X, Y), np.linalg.lstsq(X, Y, rcond=None)[0], rtol=1e-10)
    unit = np.array([1.0, 1e15, 1e-15])
    back = scaled_lstsq(X * unit, Y) * (unit if columns is None else unit[:, None])
    np.testing.assert_allclose(back, beta, rtol=1e-10)


def test_scaled_lstsq_gives_zero_to_an_empty_column():
    X = np.column_stack([np.ones(10), np.zeros(10)])
    np.testing.assert_allclose(scaled_lstsq(X, np.full(10, 3.0)), [3.0, 0.0], atol=1e-14)


def test_dependent_column_is_the_first_one_that_adds_nothing():
    x = np.random.default_rng(0).standard_normal((50, 2))
    one = np.ones(50)
    assert dependent_column(np.column_stack([one, 1e12 * x[:, 0], x[:, 1]])) is None
    assert dependent_column(np.column_stack([one, x[:, 0], 5.0 * one])) == 2
    assert dependent_column(np.column_stack([one, x, 1e9 * (x[:, 0] - x[:, 1]), one])) == 3
    assert dependent_column(np.column_stack([np.zeros(50), x])) == 0


@pytest.mark.parametrize("unit", [1.0, 1e6, 1e13, 1e-13])
def test_scaled_inv_xtx_in_any_units(unit):
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(80), 20.0 + rng.standard_normal(80), rng.standard_normal(80)])
    scale = np.array([1.0, unit, 1.0])
    inverse = scaled_inv_xtx(X * scale, name="here") * np.outer(scale, scale)
    np.testing.assert_allclose(inverse, np.linalg.inv(X.T @ X), rtol=1e-9)


def test_scaled_inv_xtx_names_the_redundant_columns_in_any_units():
    x = np.random.default_rng(2).standard_normal((60, 2)) * [1e13, 1.0]
    X = np.column_stack([np.ones(60), x, 3.0 * x[:, 1]])
    with pytest.raises(np.linalg.LinAlgError, match=r"here: X'X is singular \(rank 3 of 4\).*\[[23]\]"):
        scaled_inv_xtx(X, name="here")
