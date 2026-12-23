"""Gauss rules by Golub-Welsch against NumPy, SciPy and exactness.

A rule of order ``n`` integrates every polynomial of degree below ``2 n``
exactly against its weight: the tests integrate products of the weight's
orthonormal polynomials and require the identity matrix to ``1e-12``.
"""

from __future__ import annotations

import inspect
import math

import mpmath as mp
import numpy as np
import pytest
import scipy.special as sc
import torch
from scipy.integrate import quad

from quivers.continuous import declared_checks, declared_laws
from quivers.special import gauss_hermite, gauss_jacobi, gauss_laguerre, gauss_legendre

_ORTHOGONALITY = 1e-12


@pytest.mark.parametrize("order", [1, 2, 7, 20, 64])
def test_fixed_rules_match_numpy(order: int) -> None:
    nodes, weights = gauss_legendre(order, dtype=torch.float64)
    reference_nodes, reference_weights = np.polynomial.legendre.leggauss(order)
    np.testing.assert_allclose(nodes.numpy(), reference_nodes, rtol=0, atol=2e-15)
    # NumPy's own weights lose about 1e-12 relative at order 64.
    np.testing.assert_allclose(weights.numpy(), reference_weights, rtol=2e-12)
    nodes, weights = gauss_hermite(order, dtype=torch.float64)
    reference_nodes, reference_weights = np.polynomial.hermite.hermgauss(order)
    np.testing.assert_allclose(nodes.numpy(), reference_nodes, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(weights.numpy(), reference_weights, rtol=1e-12)
    nodes, weights = gauss_hermite(order, "probabilists", dtype=torch.float64)
    reference_nodes, reference_weights = np.polynomial.hermite_e.hermegauss(order)
    np.testing.assert_allclose(nodes.numpy(), reference_nodes, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(weights.numpy(), reference_weights, rtol=1e-12)


def test_legendre_weights_match_mpmath_at_high_order() -> None:
    order = 64
    nodes, weights = gauss_legendre(order, dtype=torch.float64)
    with mp.workdps(40):
        for k in (0, 1, 2, order // 2):
            root = mp.findroot(lambda t: mp.legendre(order, t), mp.mpf(nodes[k].item()))
            slope = mp.diff(lambda t: mp.legendre(order, t), root)
            weight = 2 / ((1 - root**2) * slope**2)
            assert abs(nodes[k].item() - float(root)) <= 2e-16
            assert abs(weights[k].item() - float(weight)) <= 1e-13 * float(weight)


@pytest.mark.parametrize("alpha", [-0.5, 0.0, 1.5, 7.0])
def test_laguerre_rules_match_scipy(alpha: float) -> None:
    nodes, weights = gauss_laguerre(12, torch.tensor(alpha, dtype=torch.float64))
    reference_nodes, reference_weights = sc.roots_genlaguerre(12, alpha)
    np.testing.assert_allclose(nodes.numpy(), reference_nodes, rtol=1e-13)
    np.testing.assert_allclose(weights.numpy(), reference_weights, rtol=1e-12)


@pytest.mark.parametrize(
    ("alpha", "beta"), [(-0.5, -0.5), (0.0, 0.0), (1.5, -0.25), (4.0, 2.0)]
)
def test_jacobi_rules_match_scipy(alpha: float, beta: float) -> None:
    nodes, weights = gauss_jacobi(
        10,
        torch.tensor(alpha, dtype=torch.float64),
        torch.tensor(beta, dtype=torch.float64),
    )
    reference_nodes, reference_weights = sc.roots_jacobi(10, alpha, beta)
    np.testing.assert_allclose(nodes.numpy(), reference_nodes, rtol=0, atol=1e-14)
    np.testing.assert_allclose(weights.numpy(), reference_weights, rtol=1e-12)


def test_rules_are_exact_for_products_of_orthonormal_polynomials() -> None:
    order = 12
    nodes, weights = gauss_legendre(order, dtype=torch.float64)
    x, w = nodes.numpy(), weights.numpy()
    columns = np.stack(
        [sc.eval_legendre(k, x) * math.sqrt((2 * k + 1) / 2.0) for k in range(order)],
        -1,
    )
    gram = columns.T @ (w[:, None] * columns)
    np.testing.assert_allclose(gram, np.eye(order), rtol=0, atol=_ORTHOGONALITY)
    nodes, weights = gauss_hermite(order, "probabilists", dtype=torch.float64)
    x, w = nodes.numpy(), weights.numpy()
    columns = np.stack(
        [
            sc.eval_hermitenorm(k, x)
            / math.sqrt(math.factorial(k) * math.sqrt(2 * math.pi))
            for k in range(order)
        ],
        -1,
    )
    gram = columns.T @ (w[:, None] * columns)
    np.testing.assert_allclose(gram, np.eye(order), rtol=0, atol=_ORTHOGONALITY)
    nodes, weights = gauss_laguerre(order, torch.tensor(0.0, dtype=torch.float64))
    x, w = nodes.numpy(), weights.numpy()
    columns = np.stack([sc.eval_laguerre(k, x) for k in range(order)], -1)
    gram = columns.T @ (w[:, None] * columns)
    np.testing.assert_allclose(gram, np.eye(order), rtol=0, atol=_ORTHOGONALITY)


def test_the_orthogonality_tolerance_rejects_a_perturbed_rule() -> None:
    nodes, weights = gauss_legendre(6, dtype=torch.float64)
    x = nodes.numpy()
    w = weights.numpy() * (1.0 + 1e-11)
    columns = np.stack(
        [sc.eval_legendre(k, x) * math.sqrt((2 * k + 1) / 2.0) for k in range(6)], -1
    )
    gram = columns.T @ (w[:, None] * columns)
    assert np.abs(gram - np.eye(6)).max() > _ORTHOGONALITY


def test_the_nine_node_logistic_normal_average() -> None:
    # The oracle: NumPy's nine-node rule, and adaptive quadrature for the
    # rule's own error.
    mean, scale = 0.4, 1.3
    nodes, weights = gauss_hermite(9, "probabilists", dtype=torch.float64)
    average = float(
        (weights * torch.sigmoid(mean + scale * nodes)).sum() / math.sqrt(2.0 * math.pi)
    )
    reference_nodes, reference_weights = np.polynomial.hermite_e.hermegauss(9)
    oracle = float(
        np.sum(reference_weights * sc.expit(mean + scale * reference_nodes))
        / math.sqrt(2.0 * math.pi)
    )
    assert abs(average - oracle) <= 1e-15
    # Nine nodes are accurate to about 1.5e-5 for this integrand.
    exact, _ = quad(
        lambda t: (
            sc.expit(mean + scale * t) * math.exp(-t * t / 2) / math.sqrt(2 * math.pi)
        ),
        -40.0,
        40.0,
        epsabs=1e-15,
        epsrel=1e-14,
    )
    assert abs(average - exact) <= 2e-5


def test_rules_are_differentiable_in_their_exponents() -> None:
    alpha = torch.tensor([0.5, 2.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: gauss_laguerre(5, a)[1], (alpha,))
    beta = torch.tensor([-0.3, 1.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: gauss_jacobi(5, a, b)[0], (alpha, beta)
    )


def _legendre_reference(order: int, start: float) -> tuple[float, float]:
    """A Gauss-Legendre node and its weight, rounded from 40 digits.

    Newton's method on the three-term recurrence for ``P_order``, started at
    ``start``, runs at 40 digits; the weight is ``2 / ((1 - x^2) P'(x)^2)``.
    """
    with mp.workdps(40):
        root, slope = mp.mpf(start), mp.mpf(1)
        for step in range(7):
            previous, current = mp.mpf(1), root
            for degree in range(2, order + 1):
                previous, current = (
                    current,
                    ((2 * degree - 1) * root * current - (degree - 1) * previous)
                    / degree,
                )
            slope = order * (root * current - previous) / (root * root - 1)
            if step < 6:
                root -= current / slope
        return float(root), float(2 / ((1 - root**2) * slope**2))


@pytest.mark.parametrize(
    "order",
    [
        declared_laws.INTERVAL_NODES,
        declared_checks.TAIL_NODES,
        inspect.signature(declared_checks.check_declared_family)
        .parameters["nodes"]
        .default,
    ],
)
def test_the_declared_family_rules_are_exact_in_binary64(order: int) -> None:
    # the declared-law interval mass and the declaration checks integrate
    # with these rules; each node and weight is the correctly rounded value
    # to within one unit in the last place of a 40-digit reference, and the
    # nodes are SciPy's. SciPy's own weights differ from the reference by up
    # to 1e-13 at these orders, the reason the weights are pinned to the
    # reference rather than to SciPy.
    nodes, weights = gauss_legendre(order, dtype=torch.float64)
    reference_nodes, _ = sc.roots_legendre(order)
    np.testing.assert_allclose(nodes.numpy(), reference_nodes, rtol=0, atol=3e-16)
    for k in (0, 1, order // 4, order // 2 - 1, order - 1):
        root, weight = _legendre_reference(order, nodes[k].item())
        assert abs(nodes[k].item() - root) <= 1e-16
        assert abs(weights[k].item() - weight) <= 1e-16
    assert abs(weights.sum().item() - 2.0) <= 1e-14
