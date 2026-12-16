"""Gauss rules by Golub-Welsch against NumPy, SciPy and exactness.

A rule of order ``n`` integrates every polynomial of degree below ``2 n``
exactly against its weight: the tests integrate products of the weight's
orthonormal polynomials and require the identity matrix to ``1e-12``.
"""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
import scipy.special as sc
import torch
from scipy.integrate import quad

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
