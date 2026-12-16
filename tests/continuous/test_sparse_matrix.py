"""Sparse matrices: construction, operations and structured constructors against dense references."""

import didactic.api as dx
import numpy as np
import pytest
import torch

from quivers.continuous import sparse as sp
from quivers.continuous._sparse_factor import (
    NotPositiveDefinite,
    SingularSparseSystem,
    logdet,
    selected_inverse,
    solve,
    solve_columns,
)

DTYPE = torch.float64


def _random_sparse(n_rows, n_cols, density, seed, batch=()):
    generator = np.random.default_rng(seed)
    mask = generator.random((n_rows, n_cols)) < density
    rows, cols = np.nonzero(mask)
    values = torch.as_tensor(
        generator.standard_normal((*batch, rows.size)), dtype=DTYPE
    )
    return sp.sparse_coo(rows, cols, values, n_rows, n_cols)


def _random_spd(n, density, seed):
    """A sparse SPD matrix: A A^T plus a diagonal shift, symmetric pattern."""
    a = _random_sparse(n, n, density, seed)
    product = sp.sparse_product(a, sp.transpose(a))
    return sp.add_diagonal(product, 1.0 + 0.1 * torch.arange(n, dtype=DTYPE) / n)


def test_construction_sums_repeated_positions():
    matrix = sp.sparse_coo(
        torch.tensor([0, 1, 0, 2]),
        torch.tensor([1, 2, 1, 0]),
        torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=DTYPE),
        3,
        3,
    )
    assert matrix.pattern.nnz == 3
    expected = torch.zeros(3, 3, dtype=DTYPE)
    expected[0, 1], expected[1, 2], expected[2, 0] = 4.0, 2.0, 4.0
    torch.testing.assert_close(sp.to_dense(matrix), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("rows", "cols", "message"),
    [
        ([0, 3], [0, 0], "out of range"),
        ([0, 1], [0, -1], "out of range"),
        ([0, 1, 2], [0, 1], "row indices"),
    ],
)
def test_construction_refuses_bad_indices(rows, cols, message):
    values = torch.ones(len(rows), dtype=DTYPE)
    with pytest.raises(sp.SparseStructureError, match=message):
        sp.sparse_coo(torch.tensor(rows), torch.tensor(cols), values, 3, 3)


def test_construction_refuses_real_indices_and_value_length():
    with pytest.raises(TypeError, match="whole numbers"):
        sp.sparse_coo(torch.tensor([0.5]), torch.tensor([0]), torch.ones(1), 2, 2)
    with pytest.raises(TypeError, match="integers"):
        sp.sparse_coo(np.array(["a"]), torch.tensor([0]), torch.ones(1), 2, 2)
    whole = sp.sparse_coo(torch.tensor([1.0]), torch.tensor([0]), torch.ones(1), 2, 2)
    assert whole.pattern.rows.tolist() == [1] and whole.pattern.cols.tolist() == [0]
    with pytest.raises(sp.SparseStructureError, match="positions"):
        sp.sparse_coo(torch.tensor([0, 1]), torch.tensor([0, 1]), torch.ones(3), 2, 2)


def test_pattern_refuses_noncanonical_order():
    with pytest.raises(dx.ValidationError, match="row-major"):
        sp.SparsePattern(
            n_rows=2, n_cols=2, rows=np.array([1, 0]), cols=np.array([0, 0])
        )
    with pytest.raises(dx.ValidationError, match="row-major"):
        sp.SparsePattern(
            n_rows=2, n_cols=2, rows=np.array([0, 0]), cols=np.array([1, 1])
        )
    with pytest.raises(dx.ValidationError, match="out of range"):
        sp.SparsePattern(n_rows=2, n_cols=2, rows=np.array([2]), cols=np.array([0]))


def test_values_must_match_pattern():
    pattern = sp.SparsePattern(
        n_rows=2, n_cols=2, rows=np.array([0]), cols=np.array([0])
    )
    with pytest.raises(dx.ValidationError, match="trailing extent"):
        sp.SparseMatrix(pattern=pattern, values=torch.ones(2, dtype=DTYPE))
    with pytest.raises(dx.ValidationError, match="floating"):
        sp.SparseMatrix(pattern=pattern, values=torch.ones(1, dtype=torch.int64))


def test_products_match_dense_with_batch_broadcasting():
    matrix = _random_sparse(7, 5, 0.4, 0, batch=(3, 1))
    dense = sp.to_dense(matrix)
    vector = torch.randn(4, 5, dtype=DTYPE)
    torch.testing.assert_close(
        sp.matvec(matrix, vector),
        (dense @ vector[..., None])[..., 0],
        rtol=1e-13,
        atol=1e-13,
    )
    columns = torch.randn(4, 5, 2, dtype=DTYPE)
    torch.testing.assert_close(
        sp.matmul(matrix, columns), dense @ columns, rtol=1e-13, atol=1e-13
    )
    square = _random_sparse(5, 5, 0.5, 1)
    x = torch.randn(5, dtype=DTYPE)
    torch.testing.assert_close(
        sp.quadratic_form(square, x),
        x @ sp.to_dense(square) @ x,
        rtol=1e-13,
        atol=1e-13,
    )


def test_products_refuse_mismatched_extents():
    matrix = _random_sparse(4, 3, 0.5, 2)
    with pytest.raises(sp.SparseStructureError):
        sp.matvec(matrix, torch.ones(4, dtype=DTYPE))
    with pytest.raises(sp.SparseStructureError):
        sp.matmul(matrix, torch.ones(4, 2, dtype=DTYPE))
    with pytest.raises(sp.SparseStructureError):
        sp.sparse_product(matrix, matrix)
    with pytest.raises(sp.SparseStructureError):
        sp.add(matrix, sp.transpose(matrix))
    with pytest.raises(sp.SparseStructureError):
        sp.diagonal(matrix)


def test_matvec_gradients_against_gradcheck():
    matrix = _random_sparse(6, 4, 0.5, 3)
    values = matrix.values.clone().requires_grad_(True)
    vector = torch.randn(4, dtype=DTYPE, requires_grad=True)

    def product(v, x):
        return sp.matvec(matrix.with_values(v), x)

    assert torch.autograd.gradcheck(product, (values, vector))


def test_structural_operations_match_dense():
    a = _random_sparse(5, 5, 0.4, 4, batch=(2,))
    b = _random_sparse(5, 5, 0.3, 5, batch=(2,))
    da, db = sp.to_dense(a), sp.to_dense(b)
    tol = {"rtol": 1e-13, "atol": 1e-13}
    torch.testing.assert_close(
        sp.to_dense(sp.transpose(a)), da.transpose(-1, -2), **tol
    )
    torch.testing.assert_close(sp.to_dense(sp.add(a, b)), da + db, **tol)
    factor = torch.tensor([2.0, -0.5], dtype=DTYPE)
    torch.testing.assert_close(
        sp.to_dense(sp.scale(a, factor)), factor[:, None, None] * da, **tol
    )
    torch.testing.assert_close(
        sp.diagonal(a), torch.diagonal(da, dim1=-2, dim2=-1), **tol
    )
    shift = torch.randn(2, 5, dtype=DTYPE)
    torch.testing.assert_close(
        sp.to_dense(sp.add_diagonal(a, shift)), da + torch.diag_embed(shift), **tol
    )
    torch.testing.assert_close(sp.to_dense(sp.sparse_product(a, b)), da @ db, **tol)
    keep = (0, 2, 3)
    torch.testing.assert_close(
        sp.to_dense(sp.principal_submatrix(a, keep)), da[:, keep][:, :, keep], **tol
    )


def test_kronecker_product_and_sum_match_dense():
    a = _random_sparse(3, 3, 0.6, 6)
    b = _random_sparse(4, 4, 0.5, 7)
    da, db = sp.to_dense(a), sp.to_dense(b)
    tol = {"rtol": 1e-13, "atol": 1e-13}
    torch.testing.assert_close(sp.to_dense(sp.kron(a, b)), torch.kron(da, db), **tol)
    expected = torch.kron(da, torch.eye(4, dtype=DTYPE)) + torch.kron(
        torch.eye(3, dtype=DTYPE), db
    )
    torch.testing.assert_close(sp.to_dense(sp.kron_sum(a, b)), expected, **tol)
    with pytest.raises(sp.SparseStructureError):
        sp.kron_sum(_random_sparse(3, 2, 0.5, 8), b)


def test_laplacian_and_null_spaces():
    # Two components: a path 0-1-2 and an edge 3-4.
    rows = np.array([0, 1, 1, 2, 3, 4])
    cols = np.array([1, 0, 2, 1, 4, 3])
    weights = torch.tensor([1.0, 1.0, 2.0, 2.0, 0.5, 0.5], dtype=DTYPE)
    adjacency = sp.sparse_coo(rows, cols, weights, 5, 5)
    lap = sp.laplacian(adjacency)
    dense = sp.to_dense(lap)
    torch.testing.assert_close(
        dense.sum(-1), torch.zeros(5, dtype=DTYPE), rtol=0, atol=1e-15
    )
    torch.testing.assert_close(
        dense, torch.diag(sp.to_dense(adjacency).sum(-1)) - sp.to_dense(adjacency)
    )
    basis = sp.component_null_space(adjacency.pattern, dtype=DTYPE)
    assert basis.shape == (5, 2)
    torch.testing.assert_close(
        dense @ basis, torch.zeros(5, 2, dtype=DTYPE), rtol=0, atol=1e-14
    )
    torch.testing.assert_close(basis.T @ basis, torch.eye(2, dtype=DTYPE))


@pytest.mark.parametrize("order", [1, 2, 3])
def test_random_walk_structure_and_polynomial_null_space(order):
    n = 9
    difference = sp.difference_operator(n, order, dtype=DTYPE)
    dense_difference = torch.as_tensor(np.diff(np.eye(n), n=order, axis=0), dtype=DTYPE)
    torch.testing.assert_close(
        sp.to_dense(difference), dense_difference, rtol=0, atol=0
    )
    structure = sp.to_dense(sp.random_walk_precision(n, order, dtype=DTYPE))
    torch.testing.assert_close(
        structure, dense_difference.T @ dense_difference, rtol=0, atol=1e-12
    )
    basis = sp.polynomial_null_space(n, order, dtype=DTYPE)
    torch.testing.assert_close(
        structure @ basis, torch.zeros(n, order, dtype=DTYPE), rtol=0, atol=1e-11
    )
    with pytest.raises(ValueError):
        sp.difference_operator(n, n)


def test_logdet_and_gradient_match_dense_at_n200():
    matrix = _random_spd(200, 0.01, 9)
    values = matrix.values.clone().requires_grad_(True)
    value = logdet(matrix.with_values(values))
    dense_values = matrix.values.clone().requires_grad_(True)
    reference = torch.logdet(sp.to_dense(matrix.with_values(dense_values)))
    torch.testing.assert_close(value, reference, rtol=1e-12, atol=1e-10)
    (gradient,) = torch.autograd.grad(value, values)
    (expected,) = torch.autograd.grad(reference, dense_values)
    torch.testing.assert_close(gradient, expected, rtol=1e-10, atol=1e-12)


def test_logdet_gradcheck_and_batching():
    matrix = _random_spd(12, 0.15, 10)
    values = torch.stack([matrix.values, 1.5 * matrix.values]).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda v: logdet(matrix.with_values(v)), (values,))
    batched = logdet(matrix.with_values(values.detach()))
    torch.testing.assert_close(
        batched[1] - batched[0], torch.tensor(12 * np.log(1.5), dtype=DTYPE)
    )


def test_logdet_refuses_indefinite_and_singular():
    indefinite = sp.sparse_coo(
        np.array([0, 1]), np.array([0, 1]), torch.tensor([1.0, -1.0], dtype=DTYPE), 2, 2
    )
    with pytest.raises(NotPositiveDefinite):
        logdet(indefinite)
    path = sp.laplacian(
        sp.sparse_coo(
            np.array([0, 1]), np.array([1, 0]), torch.ones(2, dtype=DTYPE), 2, 2
        )
    )
    with pytest.raises(NotPositiveDefinite):
        logdet(path)


@pytest.mark.parametrize("positive_definite", [True, False])
def test_solves_and_gradients_match_dense(positive_definite):
    matrix = (
        _random_spd(30, 0.1, 11)
        if positive_definite
        else sp.add_diagonal(_random_sparse(30, 30, 0.1, 12), 4.0)
    )
    values = matrix.values.clone().requires_grad_(True)
    rhs = torch.randn(30, 3, dtype=DTYPE, requires_grad=True)
    solution = solve_columns(
        matrix.with_values(values), rhs, positive_definite=positive_definite
    )
    dense_values = matrix.values.clone().requires_grad_(True)
    dense_rhs = rhs.detach().clone().requires_grad_(True)
    reference = torch.linalg.solve(
        sp.to_dense(matrix.with_values(dense_values)), dense_rhs
    )
    torch.testing.assert_close(solution, reference, rtol=1e-11, atol=1e-12)
    weights = torch.randn(30, 3, dtype=DTYPE)
    gradients = torch.autograd.grad((solution * weights).sum(), (values, rhs))
    expected = torch.autograd.grad(
        (reference * weights).sum(), (dense_values, dense_rhs)
    )
    for got, want in zip(gradients, expected):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-11)
    vector = solve(matrix, rhs.detach()[:, 0], positive_definite=positive_definite)
    torch.testing.assert_close(vector, reference.detach()[:, 0], rtol=1e-11, atol=1e-12)


def test_symmetric_solve_reuses_ordering_at_changed_values():
    matrix = _random_spd(30, 0.15, 15)
    direction = torch.arange(1, 31, dtype=DTYPE) / 30
    initial = solve(matrix, direction, positive_definite=True)
    repeated = solve(matrix, direction, positive_definite=True)
    assert torch.equal(initial, repeated)

    scaled = matrix.with_values(1.25 * matrix.values)
    actual = solve(scaled, direction, positive_definite=True)
    expected = torch.linalg.solve(sp.to_dense(scaled), direction)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
    assert not torch.equal(actual, initial)

    indefinite = matrix.with_values(-matrix.values)
    with pytest.raises(NotPositiveDefinite, match="nonpositive pivot"):
        solve(indefinite, direction, positive_definite=True)


def test_general_solve_refuses_singular():
    singular = sp.sparse_coo(
        np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), torch.ones(4, dtype=DTYPE), 2, 2
    )
    with pytest.raises(SingularSparseSystem):
        solve(singular, torch.ones(2, dtype=DTYPE), positive_definite=False)


def test_selected_inverse_matches_dense_and_refuses_gradients():
    matrix = _random_spd(40, 0.08, 13)
    inverse = torch.linalg.inv(sp.to_dense(matrix))
    selected = selected_inverse(matrix)
    rows = torch.as_tensor(np.asarray(matrix.pattern.rows))
    cols = torch.as_tensor(np.asarray(matrix.pattern.cols))
    torch.testing.assert_close(
        selected.values, inverse[rows, cols], rtol=1e-11, atol=1e-13
    )
    with pytest.raises(ValueError, match="not differentiable"):
        selected_inverse(matrix.with_values(matrix.values.clone().requires_grad_(True)))
