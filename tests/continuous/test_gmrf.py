"""GaussianMarkov: densities, gradients, intrinsic fields, constraints and samplers."""

import math

import numpy as np
import pytest
import torch

from quivers.continuous import sparse as sp
from quivers.continuous._sparse_factor import NotPositiveDefinite
from quivers.continuous.gmrf import GaussianMarkov

DTYPE = torch.float64


def _grid_adjacency(rows, cols):
    index = np.arange(rows * cols).reshape(rows, cols)
    left = np.concatenate([index[:, :-1].ravel(), index[:-1, :].ravel()])
    right = np.concatenate([index[:, 1:].ravel(), index[1:, :].ravel()])
    return sp.sparse_coo(
        np.concatenate([left, right]),
        np.concatenate([right, left]),
        torch.ones(2 * left.size, dtype=DTYPE),
        rows * cols,
        rows * cols,
    )


def _proper_car(rows, cols, tau=2.0, alpha=0.9):
    """tau (D - alpha W): positive definite for |alpha| < 1."""
    adjacency = _grid_adjacency(rows, cols)
    degree = sp.diagonal(sp.add_diagonal(sp.laplacian(adjacency), 0.0))
    return sp.scale(sp.add_diagonal(sp.scale(adjacency, -alpha), degree), tau)


def test_proper_density_equals_dense_multivariate_normal_at_n200():
    precision = _proper_car(10, 20)
    loc = torch.randn(200, dtype=DTYPE)
    value = torch.randn(3, 200, dtype=DTYPE)
    field = GaussianMarkov(loc, precision)
    reference = torch.distributions.MultivariateNormal(
        loc, precision_matrix=sp.to_dense(precision)
    )
    torch.testing.assert_close(
        field.log_prob(value), reference.log_prob(value), rtol=1e-12, atol=1e-9
    )
    torch.testing.assert_close(
        field.entropy(), reference.entropy(), rtol=1e-12, atol=1e-9
    )


def test_gradients_match_dense_autograd():
    precision = _proper_car(4, 5)
    values = precision.values.clone().requires_grad_(True)
    loc = torch.randn(20, dtype=DTYPE, requires_grad=True)
    point = torch.randn(20, dtype=DTYPE)
    score = GaussianMarkov(loc, precision.with_values(values)).log_prob(point)
    gradients = torch.autograd.grad(score, (values, loc))
    dense_values = precision.values.clone().requires_grad_(True)
    dense_loc = loc.detach().clone().requires_grad_(True)
    reference = torch.distributions.MultivariateNormal(
        dense_loc, precision_matrix=sp.to_dense(precision.with_values(dense_values))
    ).log_prob(point)
    expected = torch.autograd.grad(reference, (dense_values, dense_loc))
    for got, want in zip(gradients, expected):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-11)


def test_canonical_parameterization_has_mean_q_inverse_b():
    precision = _proper_car(3, 4)
    shift = torch.randn(12, dtype=DTYPE)
    field = GaussianMarkov.from_canonical(shift, precision)
    torch.testing.assert_close(
        field.mean,
        torch.linalg.solve(sp.to_dense(precision), shift),
        rtol=1e-12,
        atol=1e-12,
    )


def test_rw1_intrinsic_density_matches_closed_form():
    # The path Laplacian on n points has pseudo-determinant n (matrix-tree theorem).
    n, kappa = 30, 3.5
    structure = sp.scale(sp.random_walk_precision(n, 1, dtype=DTYPE), kappa)
    field = GaussianMarkov(
        torch.zeros(n, dtype=DTYPE),
        structure,
        null_space=sp.polynomial_null_space(n, 1, dtype=DTYPE),
    )
    x = torch.randn(n, dtype=DTYPE)
    closed = (
        -0.5 * (n - 1) * math.log(2 * math.pi)
        + 0.5 * ((n - 1) * math.log(kappa) + math.log(n))
        - 0.5 * kappa * (x.diff() ** 2).sum()
    )
    torch.testing.assert_close(field.log_prob(x), closed, rtol=1e-12, atol=1e-10)
    # The intrinsic density is constant along the null space.
    torch.testing.assert_close(
        field.log_prob(x + 4.0), field.log_prob(x), rtol=1e-12, atol=1e-10
    )


@pytest.mark.parametrize("order", [2, 3])
def test_higher_order_walk_pseudo_determinant_matches_eigenvalues(order):
    n = 25
    structure = sp.random_walk_precision(n, order, dtype=DTYPE)
    field = GaussianMarkov(
        torch.zeros(n, dtype=DTYPE),
        structure,
        null_space=sp.polynomial_null_space(n, order, dtype=DTYPE),
    )
    eigenvalues = np.linalg.eigvalsh(sp.to_dense(structure).numpy())
    expected = np.log(np.sort(eigenvalues)[order:]).sum()
    torch.testing.assert_close(
        field.log_determinant(),
        torch.tensor(expected, dtype=DTYPE),
        rtol=1e-10,
        atol=1e-9,
    )
    assert field.rank == n - order


def test_icar_on_disconnected_graph_uses_component_null_space():
    rows = np.array([0, 1, 1, 2, 3, 4, 4, 5])
    cols = np.array([1, 0, 2, 1, 4, 3, 5, 4])
    adjacency = sp.sparse_coo(rows, cols, torch.ones(8, dtype=DTYPE), 6, 6)
    structure = sp.laplacian(adjacency)
    basis = sp.component_null_space(adjacency.pattern, dtype=DTYPE)
    field = GaussianMarkov(
        torch.zeros(6, dtype=DTYPE), structure, null_space=basis, validate_args=True
    )
    eigenvalues = np.linalg.eigvalsh(sp.to_dense(structure).numpy())
    expected = np.log(np.sort(eigenvalues)[2:]).sum()
    torch.testing.assert_close(
        field.log_determinant(),
        torch.tensor(expected, dtype=DTYPE),
        rtol=1e-12,
        atol=1e-12,
    )


def test_intrinsic_gradient_matches_dense_pseudo_determinant():
    n = 12
    kappa = torch.tensor(1.7, dtype=DTYPE, requires_grad=True)
    structure = sp.random_walk_precision(n, 2, dtype=DTYPE)
    basis = sp.polynomial_null_space(n, 2, dtype=DTYPE)
    x = torch.randn(n, dtype=DTYPE)
    score = GaussianMarkov(
        torch.zeros(n, dtype=DTYPE), sp.scale(structure, kappa), null_space=basis
    ).log_prob(x)
    (gradient,) = torch.autograd.grad(score, kappa)
    # d/dkappa [ (n-2)/2 log kappa - kappa/2 x'Rx ].
    expected = 0.5 * (n - 2) / kappa.detach() - 0.5 * sp.quadratic_form(structure, x)
    torch.testing.assert_close(gradient, expected, rtol=1e-11, atol=1e-11)


def test_proper_sampler_reproduces_covariance():
    torch.manual_seed(0)
    precision = _proper_car(3, 3)
    loc = torch.arange(9, dtype=DTYPE)
    draws = GaussianMarkov(loc, precision).sample((40000,))
    assert draws.shape == (40000, 9)
    covariance = torch.linalg.inv(sp.to_dense(precision))
    empirical = torch.cov(draws.T)
    torch.testing.assert_close(draws.mean(0), loc, rtol=0, atol=0.02)
    torch.testing.assert_close(empirical, covariance, rtol=0, atol=0.01)


def test_intrinsic_sampler_satisfies_constraint_and_matches_pseudo_inverse():
    torch.manual_seed(1)
    n = 8
    structure = sp.add_diagonal(sp.random_walk_precision(n, 1, dtype=DTYPE), 0.0)
    basis = sp.polynomial_null_space(n, 1, dtype=DTYPE)
    loc = torch.linspace(-1, 1, n, dtype=DTYPE)
    draws = GaussianMarkov(loc, structure, null_space=basis).sample((40000,))
    constraint = (draws - loc) @ basis
    assert constraint.abs().max() < 1e-10
    pseudo_inverse = torch.linalg.pinv(sp.to_dense(structure))
    torch.testing.assert_close(torch.cov(draws.T), pseudo_inverse, rtol=0, atol=0.05)


def test_linear_constraint_density_and_kriged_draws():
    torch.manual_seed(2)
    precision = _proper_car(2, 3)
    n = 6
    loc = torch.randn(n, dtype=DTYPE)
    matrix = torch.tensor([[1.0, 1, 1, 1, 1, 1], [1.0, -1, 0, 0, 0, 0]], dtype=DTYPE)
    value = torch.tensor([0.5, 0.2], dtype=DTYPE)
    field = GaussianMarkov(
        loc, precision, constraint_matrix=matrix, constraint_value=value
    )
    draws = field.sample((20000,))
    torch.testing.assert_close(
        draws @ matrix.T, value.expand(20000, 2), rtol=0, atol=1e-10
    )
    # Independent reference: the conditional Gaussian in orthonormal coordinates of the subspace.
    covariance = torch.linalg.inv(sp.to_dense(precision))
    gain = covariance @ matrix.T @ torch.linalg.inv(matrix @ covariance @ matrix.T)
    mean = loc + gain @ (value - matrix @ loc)
    conditional = covariance - gain @ matrix @ covariance
    _, _, vh = torch.linalg.svd(matrix)
    basis = vh[2:].T  # orthonormal basis of null(A)
    reduced = torch.distributions.MultivariateNormal(
        torch.zeros(n - 2, dtype=DTYPE), covariance_matrix=basis.T @ conditional @ basis
    )
    point = mean + basis @ torch.randn(n - 2, dtype=DTYPE)
    torch.testing.assert_close(
        field.log_prob(point),
        reduced.log_prob(basis.T @ (point - mean)),
        rtol=1e-11,
        atol=1e-11,
    )
    torch.testing.assert_close(
        field.entropy(), reduced.entropy(), rtol=1e-11, atol=1e-11
    )
    torch.testing.assert_close(draws.mean(0), mean, rtol=0, atol=0.02)
    torch.testing.assert_close(field.mean, mean, rtol=1e-12, atol=1e-12)


def test_refusals():
    n = 6
    structure = sp.random_walk_precision(n, 1, dtype=DTYPE)
    basis = sp.polynomial_null_space(n, 1, dtype=DTYPE)
    with pytest.raises(ValueError, match="fixed structure"):
        GaussianMarkov(
            torch.zeros(n, dtype=DTYPE),
            structure,
            null_space=basis.requires_grad_(True),
        )
    # The basis is checked against the precision on first use, where the
    # pivots are read on the host.
    wrong_basis = GaussianMarkov(
        torch.zeros(n, dtype=DTYPE),
        structure,
        null_space=sp.polynomial_null_space(n, 2, dtype=DTYPE)[:, 1:],
        validate_args=True,
    )
    with pytest.raises(ValueError, match="not annihilated"):
        wrong_basis.log_prob(torch.zeros(n, dtype=DTYPE))
    with pytest.raises(ValueError, match="not annihilated"):
        wrong_basis.sample()
    with pytest.raises(ValueError, match="full column rank"):
        GaussianMarkov(
            torch.zeros(n, dtype=DTYPE),
            structure,
            null_space=torch.ones(n, 2, dtype=DTYPE),
        ).log_prob(torch.zeros(n, dtype=DTYPE))
    with pytest.raises(ValueError, match="proper fields"):
        GaussianMarkov(
            torch.zeros(n, dtype=DTYPE),
            structure,
            null_space=sp.polynomial_null_space(n, 1, dtype=DTYPE),
            constraint_matrix=torch.ones(1, n, dtype=DTYPE),
            constraint_value=torch.zeros(1, dtype=DTYPE),
        )
    with pytest.raises(sp.SparseStructureError):
        GaussianMarkov(torch.zeros(n + 1, dtype=DTYPE), structure)
    with pytest.raises(NotPositiveDefinite):
        GaussianMarkov(torch.zeros(n, dtype=DTYPE), structure).log_prob(
            torch.zeros(n, dtype=DTYPE)
        )


def test_coordinate_triples_equal_the_sparse_precision():
    torch.manual_seed(20)
    precision = _proper_car(3, 4)
    pattern = precision.pattern
    loc = torch.randn(12, dtype=DTYPE)
    value = torch.randn(2, 12, dtype=DTYPE)
    # Whole-number floating indices, the form integer data takes in a program.
    rows = torch.as_tensor(pattern.rows, dtype=DTYPE)
    cols = torch.as_tensor(pattern.cols, dtype=DTYPE)
    field = GaussianMarkov(loc, rows=rows, cols=cols, values=precision.values)
    torch.testing.assert_close(
        field.log_prob(value),
        GaussianMarkov(loc, precision).log_prob(value),
        rtol=0,
        atol=0,
    )
    # Members with different coordinates share the union pattern.
    other = sp.add_diagonal(sp.identity(12, dtype=DTYPE), 1.0)
    padding = pattern.nnz - other.pattern.nnz
    batch_rows = torch.stack(
        [
            rows,
            torch.as_tensor(np.r_[other.pattern.rows, np.zeros(padding)], dtype=DTYPE),
        ]
    )
    batch_cols = torch.stack(
        [
            cols,
            torch.as_tensor(np.r_[other.pattern.cols, np.zeros(padding)], dtype=DTYPE),
        ]
    )
    batch_values = torch.stack(
        [precision.values, torch.cat([other.values, torch.zeros(padding, dtype=DTYPE)])]
    )
    batched = GaussianMarkov(
        loc, rows=batch_rows, cols=batch_cols, values=batch_values
    ).log_prob(value)
    expected = torch.stack(
        [
            GaussianMarkov(loc, precision).log_prob(value[0]),
            GaussianMarkov(loc, other).log_prob(value[1]),
        ]
    )
    torch.testing.assert_close(batched, expected, rtol=1e-12, atol=1e-12)


def test_null_space_copies_along_the_batch():
    n = 8
    precision = sp.random_walk_precision(n, 1, dtype=DTYPE)
    basis = sp.polynomial_null_space(n, 1, dtype=DTYPE)
    value = torch.randn(3, n, dtype=DTYPE)
    loc = torch.zeros(3, n, dtype=DTYPE)
    single = GaussianMarkov(loc, precision, null_space=basis).log_prob(value)
    copies = GaussianMarkov(loc, precision, null_space=basis.expand(3, n, 1)).log_prob(
        value
    )
    torch.testing.assert_close(single, copies, rtol=0, atol=0)
    different = basis.expand(3, n, 1).clone()
    different[1] = -different[1]
    with pytest.raises(ValueError, match="copies differ"):
        GaussianMarkov(loc, precision, null_space=different)
    with pytest.raises(ValueError, match="given once"):
        GaussianMarkov(loc, precision, rows=torch.zeros(1))
    with pytest.raises(ValueError, match="rows, cols and values"):
        GaussianMarkov(loc, rows=torch.zeros(1))
