"""The Butcher and Rosenbrock tableaus against their order conditions.

An explicit Runge-Kutta method has order ``p`` exactly when
``b^T \\Phi(t) = 1 / \\gamma(t)`` for every rooted tree ``t`` with at most
``p`` vertices (Butcher's order conditions). Every catalogue tableau is
checked against the conditions of its stated order and shown to fail one
condition of the next order, and each embedded solution ``b - error`` is
checked to its stated order. The continuous extensions must reproduce
the solution at ``theta = 1`` and the first stage's slope at ``theta = 0``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from quivers.ode.tableaus import (
    EXPLICIT_TABLEAUS,
    ROSENBROCK_TABLEAUS,
    TableauError,
    explicit_tableau,
)

type Tree = tuple["Tree", ...]


@cache
def _trees(order: int) -> tuple[Tree, ...]:
    """Every rooted tree with ``order`` vertices, children sorted."""
    if order == 1:
        return ((),)
    found: set[Tree] = set()

    def forests(remaining: int, smallest: int) -> list[tuple[Tree, ...]]:
        if remaining == 0:
            return [()]
        result = []
        for size in range(smallest, remaining + 1):
            for child in _trees(size):
                for rest in forests(remaining - size, size):
                    result.append((child, *rest))
        return result

    for forest in forests(order - 1, 1):
        found.add(tuple(sorted(forest)))
    return tuple(sorted(found))


def _size(tree: Tree) -> int:
    return 1 + sum(_size(child) for child in tree)


def _density(tree: Tree) -> int:
    product = _size(tree)
    for child in tree:
        product *= _density(child)
    return product


def _weights(a: np.ndarray, tree: Tree) -> np.ndarray:
    """``\\Phi_i(t)``: the stage-wise elementary weights."""
    result = np.ones(a.shape[0])
    for child in tree:
        result = result * (a @ _weights(a, child))
    return result


def _residual(a: np.ndarray, b: np.ndarray, order: int) -> float:
    """The largest violation of the order conditions of exactly ``order``."""
    return max(
        abs(float(b @ _weights(a, tree)) - 1.0 / _density(tree))
        for tree in _trees(order)
    )


def test_tree_counts_are_the_known_sequence() -> None:
    # 1, 1, 2, 4, 9, 20 rooted trees with 1..6 vertices (OEIS A000081).
    assert [len(_trees(order)) for order in range(1, 7)] == [1, 1, 2, 4, 9, 20]


@pytest.mark.parametrize("name", sorted(EXPLICIT_TABLEAUS))
def test_explicit_tableau_meets_exactly_its_order(name: str) -> None:
    tableau = EXPLICIT_TABLEAUS[name]
    a = np.array(tableau.a)
    b = np.array(tableau.b)
    for order in range(1, tableau.order + 1):
        assert _residual(a, b, order) < 1e-13, (name, order)
    assert _residual(a, b, tableau.order + 1) > 1e-4
    np.testing.assert_allclose(a.sum(axis=1), tableau.c, atol=1e-15)


@pytest.mark.parametrize(
    "name", sorted(name for name, item in EXPLICIT_TABLEAUS.items() if item.adaptive)
)
def test_embedded_solution_meets_its_order(name: str) -> None:
    tableau = EXPLICIT_TABLEAUS[name]
    a = np.array(tableau.a)
    embedded = np.array(tableau.b) - np.array(tableau.error)
    for order in range(1, tableau.error_order + 1):
        assert _residual(a, embedded, order) < 1e-13, (name, order)
    assert _residual(a, embedded, tableau.error_order + 1) > 1e-5


@pytest.mark.parametrize(
    "name", sorted(name for name, item in EXPLICIT_TABLEAUS.items() if item.interpolant)
)
def test_interpolant_spans_the_step(name: str) -> None:
    tableau = EXPLICIT_TABLEAUS[name]
    rows = np.array(tableau.interpolant)
    # b(theta) = sum_j rows[:, j] theta^(j+1): b(1) = b, b'(0) = e_1.
    np.testing.assert_allclose(rows.sum(axis=1), tableau.b, atol=5e-15)
    np.testing.assert_allclose(rows[:, 0], np.eye(tableau.stages)[0], atol=1e-15)


def test_first_same_as_last_is_detected() -> None:
    assert {
        name for name, item in EXPLICIT_TABLEAUS.items() if item.last_stage_is_solution
    } == {
        "bosh3",
        "dopri5",
        "tsit5",
    }


def _rosenbrock_residuals(name: str, embedded: bool) -> list[float]:
    """The order conditions of a Rosenbrock method up to order 4.

    The catalogue stores the transformed coefficients ``a = \alpha
    \Gamma^{-1}``, ``C = I/\gamma - \Gamma^{-1}`` and ``m = b \Gamma^{-1}``;
    the classical ones are recovered with ``\Gamma = (I/\gamma - C)^{-1}``
    and checked against the conditions of Hairer & Wanner (Table IV.7.1),
    with ``\beta_{ij} = \alpha_{ij} + \gamma_{ij}``.
    """
    tableau = ROSENBROCK_TABLEAUS[name]
    stages = len(tableau.c)
    gamma = tableau.gamma
    big = np.linalg.inv(np.eye(stages) / gamma - np.array(tableau.C))
    alpha = np.array(tableau.a) @ big
    weights = np.array(tableau.b)
    if embedded:
        weights = weights - np.array(tableau.error)
    b = weights @ big
    beta = alpha + big - gamma * np.eye(stages)
    c = alpha.sum(axis=1)
    row = beta.sum(axis=1)
    return [
        b.sum() - 1.0,
        b @ row - (0.5 - gamma),
        b @ c**2 - 1 / 3,
        b @ (beta @ row) - (1 / 6 - gamma + gamma**2),
        b @ c**3 - 1 / 4,
        b @ (c * (alpha @ row)) - (1 / 8 - gamma / 3),
        b @ (beta @ c**2) - (1 / 12 - gamma / 3),
        b @ (beta @ (beta @ row)) - (1 / 24 - gamma / 2 + 1.5 * gamma**2 - gamma**3),
    ]


# The number of the conditions above that bound each order: 1, 2, 4, 8.
_CONDITIONS = {1: 1, 2: 2, 3: 4, 4: 8}


@pytest.mark.parametrize("name", sorted(ROSENBROCK_TABLEAUS))
def test_rosenbrock_tableau_meets_its_order(name: str) -> None:
    tableau = ROSENBROCK_TABLEAUS[name]
    stages = len(tableau.c)
    big = np.linalg.inv(np.eye(stages) / tableau.gamma - np.array(tableau.C))
    np.testing.assert_allclose(np.diag(big), tableau.gamma, rtol=1e-13)
    np.testing.assert_allclose(
        (np.array(tableau.a) @ big).sum(axis=1), tableau.c, atol=1e-13
    )
    np.testing.assert_allclose(big.sum(axis=1), tableau.d, atol=1e-13)
    solution = _rosenbrock_residuals(name, embedded=False)
    assert (
        max(abs(value) for value in solution[: _CONDITIONS[min(tableau.order, 4)]])
        < 1e-12
    )
    embedded = _rosenbrock_residuals(name, embedded=True)
    assert (
        max(abs(value) for value in embedded[: _CONDITIONS[tableau.error_order]])
        < 1e-12
    )
    assert max(abs(value) for value in embedded) > 1e-3 or tableau.error_order >= 4


def test_ros34pw3_has_order_four_with_the_exact_jacobian() -> None:
    # Declared order 3 is the W-method order (any Jacobian approximation);
    # with the exact Jacobian it meets every condition of order 4.
    assert max(abs(value) for value in _rosenbrock_residuals("ros34pw3", False)) < 1e-12
    assert ROSENBROCK_TABLEAUS["ros34pw3"].order == 3


def test_dopri5_interpolant_meets_shampines_midpoint() -> None:
    # Shampine's quartic is fixed by the published weights at theta = 1/2
    # (the coefficients of the dense output of MATLAB's ode45).
    midpoint = [
        6025192743 / 30085553152 / 2,
        0.0,
        51252292925 / 65400821598 / 2,
        -2691868925 / 45128329728 / 2,
        187940372067 / 1594534317056 / 2,
        -1776094331 / 19743644256 / 2,
        11237099 / 235043384 / 2,
    ]
    rows = np.array(EXPLICIT_TABLEAUS["dopri5"].interpolant)
    at_half = rows @ (0.5 ** np.arange(1, rows.shape[1] + 1))
    np.testing.assert_allclose(at_half, midpoint, atol=1e-15)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((["x", [], [], []], {"order": 1}), "at least one stage"),
        ((["x", [[0.0]], [1.0], [0.0, 1.0]], {"order": 1}), "count the stages"),
        (
            (["x", [[0.0, 1.0], [0.0]], [0.5, 0.5], [0.0, 1.0]], {"order": 1}),
            "strictly lower",
        ),
        ((["x", [[0.0]], [1.0], [0.0]], {"order": 0}), "order is positive"),
        (
            (["x", [[0.0]], [1.0], [0.0]], {"order": 1, "error": [1.0, 0.0]}),
            "error weights",
        ),
        (
            (
                ["x", [[0.0]], [1.0], [0.0]],
                {"order": 1, "error": [0.5], "error_order": 1},
            ),
            "below",
        ),
        (
            (["x", [[0.0]], [1.0], [0.0]], {"order": 1, "interpolant": [[1.0], [0.0]]}),
            "interpolant",
        ),
    ],
)
def test_explicit_tableau_rejects_inconsistent_coefficients(
    arguments: tuple[list[object], dict[str, object]], message: str
) -> None:
    positional, keywords = arguments
    with pytest.raises(TableauError, match=message):
        explicit_tableau(*positional, **keywords)  # type: ignore[arg-type]
