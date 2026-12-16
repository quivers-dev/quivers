# Sparse Matrices

A [`SparseMatrix`][quivers.continuous.sparse.SparseMatrix] is a static coordinate pattern with a
tensor of values over its nonzeros, batched over leading axes. Products, transposes, sums,
Kronecker products and sums, graph Laplacians and random-walk structure matrices act on the
values with ordinary Torch operations, so they are differentiable in the values. The
[guide on structured Gaussian laws](../../guides/structured-gaussian-laws.md) shows them in use.

::: quivers.continuous.sparse

## Sparse factorization

Log determinants and solves of sparse matrices run on a fill-reducing sparse factorization, with
derivatives computed by the selected inverse.

::: quivers.continuous._sparse_factor
    options:
      members:
        - NotPositiveDefinite
        - SingularSparseSystem
        - SymmetricFactor
        - factor_symmetric
        - logdet
        - solve
        - solve_columns
        - selected_inverse
