"""Learned-parameter kernels of the sparse Gaussian field and the series laws.

Each kernel is checked against a dense Gaussian built here from the raw
outputs of its parameter source, so the decoding of every head is pinned.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from quivers.continuous import sparse as sp
from quivers.continuous._structured_conditionals import (
    ConditionalArmaSeries,
    ConditionalCovarianceSeries,
    ConditionalGaussianMarkov,
    ConditionalSarSeries,
)
from quivers.continuous.spaces import Euclidean
from quivers.core._util import EPS

D = torch.float64
N = 5


def _kernel(cls, n: int = N):
    torch.manual_seed(3)
    kernel = cls(Euclidean(name="x", dim=2), Euclidean(name="y", dim=n))
    return kernel.to(D)


def _dense_gaussian(loc: torch.Tensor, covariance: torch.Tensor):
    return torch.distributions.MultivariateNormal(loc, covariance_matrix=covariance)


def _ar1_covariance(scale: torch.Tensor, phi: torch.Tensor, n: int) -> torch.Tensor:
    lags = (torch.arange(n)[:, None] - torch.arange(n)[None, :]).abs()
    return (scale**2 / (1 - phi**2))[..., None, None] * phi[..., None, None] ** lags


@pytest.mark.parametrize(
    "cls",
    [
        ConditionalGaussianMarkov,
        ConditionalArmaSeries,
        ConditionalCovarianceSeries,
        ConditionalSarSeries,
    ],
)
def test_kernel_scores_its_decoded_dense_gaussian_with_gradients(cls):
    kernel = _kernel(cls)
    x = torch.randn(3, 2, dtype=D)
    raw = kernel.param_source(x)
    loc = raw[..., :N]
    if cls is ConditionalGaussianMarkov:
        diagonal = F.softplus(raw[..., N : 2 * N]) + EPS
        factor = torch.diag_embed(diagonal) + torch.diag_embed(raw[..., 2 * N :], -1)
        covariance = torch.linalg.inv(factor @ factor.transpose(-1, -2))
    elif cls is ConditionalArmaSeries:
        scale = F.softplus(raw[..., N]) + EPS
        covariance = _ar1_covariance(scale, torch.tanh(raw[..., N + 1]), N)
    elif cls is ConditionalCovarianceSeries:
        factor = torch.zeros(3, N, N, dtype=D)
        rows, cols = torch.tril_indices(N, N)
        factor[:, rows, cols] = raw[..., N:]
        diagonal = torch.diagonal(factor, dim1=-2, dim2=-1)
        factor = factor - torch.diag_embed(diagonal)
        factor = factor + torch.diag_embed(F.softplus(diagonal) + EPS)
        covariance = factor @ factor.transpose(-1, -2)
    else:
        weights = torch.diag(torch.ones(N - 1, dtype=D), 1) + torch.diag(
            torch.ones(N - 1, dtype=D), -1
        )
        weights = weights / weights.sum(-1, keepdim=True)
        rho = torch.tanh(raw[..., N])
        scale = F.softplus(raw[..., N + 1]) + EPS
        inverse = torch.linalg.inv(torch.eye(N, dtype=D) - rho[:, None, None] * weights)
        covariance = scale[:, None, None] ** 2 * inverse @ inverse.transpose(-1, -2)
    y = torch.randn(3, N, dtype=D)
    expected = _dense_gaussian(loc, covariance).log_prob(y)
    actual = kernel.log_prob(x, y)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    weights = [p for p in kernel.parameters() if p.requires_grad]
    assert weights
    grads = torch.autograd.grad(actual.sum(), weights)
    expected_grads = torch.autograd.grad(expected.sum(), weights)
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected_grad, rtol=1e-8, atol=1e-8)
    draws = kernel.rsample(x)
    assert draws.shape == (3, N)
    assert bool(torch.isfinite(draws).all())


def test_markov_kernel_precision_is_positive_definite_tridiagonal():
    kernel = _kernel(ConditionalGaussianMarkov)
    law = kernel._get_dist(torch.randn(4, 2, dtype=D))
    dense = sp.to_dense(law.precision)
    band = (torch.arange(N)[:, None] - torch.arange(N)[None, :]).abs() <= 1
    assert bool((dense[:, ~band] == 0).all())
    assert bool((torch.linalg.eigvalsh(dense) > 0).all())


def test_sar_kernel_refuses_a_single_site():
    with pytest.raises(ValueError, match="two sites"):
        ConditionalSarSeries(Euclidean(name="x", dim=2), Euclidean(name="y", dim=1))
