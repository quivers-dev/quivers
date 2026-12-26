"""Sparse symmetric factorization, log determinants, solves, and selected inverses.

A symmetric positive-definite sparse matrix ``A`` is factored by SciPy's
SuperLU in symmetric mode: a fill-reducing ordering of ``A + A^T`` (multiple
minimum degree) applied to rows and columns alike, and no pivoting, so that
``P A P^T = L D L^T`` with ``L`` unit lower triangular and ``D`` the diagonal
of the upper factor. A matrix that needs pivoting, or whose ``D`` has an entry
that is not positive, is not positive definite and is refused.

The derivative of ``log det A`` with respect to the stored entry ``A_ij`` is
``(A^{-1})_ji``, so its gradient needs the inverse only on the pattern of
``A``. The Takahashi equations, in the form of
[Erisman and Tinney (1975)](https://doi.org/10.1145/360680.360704),
compute the inverse ``Σ`` on the pattern of ``L + L^T``, which contains it:

$$\\Sigma_{ji} = -\\sum_{k \\in S_i} L_{ki} \\Sigma_{kj} \\quad (j \\in S_i),
\\qquad \\Sigma_{ii} = D_i^{-1} - \\sum_{k \\in S_i} L_{ki} \\Sigma_{ki},$$

where ``S_i`` is the set of rows below the diagonal stored in column ``i``.
Every ``Σ_kj`` read for column ``i`` belongs to columns that are ancestors of
``i`` in the elimination tree. The recursion runs over supernodes (runs of
columns sharing the rows below them) in blocks, so that each step is a
batched dense product over every supernode at one depth of the supernodal
elimination tree, from the root down. The index plan is built once per factor
structure and cached. No dense inverse of the matrix is formed.

A general square matrix is solved by SuperLU with partial pivoting; the
adjoint of a solve is the transposed solve with the same factor.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

import didactic.api as dx
import numpy as np
import scipy.linalg as scipy_dense
import scipy.sparse as scipy_sparse
import scipy.sparse.linalg as scipy_linalg
import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx
from typing import Literal, Protocol, cast

from quivers._numpy_indices import _indices
from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.sparse import SparseMatrix, SparsePattern, SparseStructureError


class NotPositiveDefinite(ValueError):
    """A matrix required to be symmetric positive definite is not."""


class SingularSparseSystem(ValueError):
    """A sparse linear system has no unique solution."""


class SelectedInversePlan(ValueModel):
    """The index plan of the supernodal Takahashi recursion for one structure.

    Columns ``f .. f + w - 1`` form a supernode when each column's
    below-diagonal rows are the next column followed by that column's rows,
    so the supernode's block ``L_{RJ}`` below it shares one row set ``R``.
    Supernodes at one depth of the supernodal elimination tree are
    independent; each batch holds supernodes of one depth padded to common
    block sizes, as gather indices into the stored factor values and the
    stored inverse.

    Parameters
    ----------
    n : int
        The matrix order.
    nnz : int
        The number of stored lower-factor entries.
    keys : numpy.ndarray
        Column-major keys ``col * n + row`` of the stored lower-factor entries.
    batches : tuple[tuple[numpy.ndarray, ...], ...]
        Per batch, root depth first, the gather and scatter indices
        ``(l_jj, l_rj, pivots, sigma_rr, out_rj, out_jj)``. Factor-value
        indices use ``nnz`` for zero and ``nnz + 1`` for one; inverse indices
        use ``nnz`` for zero and ``nnz + 1`` for a discarded write; pivot
        indices use ``n`` for one.
    """

    n: int
    nnz: int
    keys: np.ndarray = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    batches: tuple[tuple[np.ndarray, ...], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def lookup(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Positions of lower-triangle entries in the factor's pattern.

        Parameters
        ----------
        rows, cols : numpy.ndarray
            Permuted coordinates with ``rows >= cols``.

        Returns
        -------
        numpy.ndarray
            Stored positions.

        Raises
        ------
        SparseStructureError
            If a position is not stored, which means the factor's pattern is
            not closed under the elimination and the recursion is undefined.
        """
        return _lookup(self.keys, self.n, rows, cols)


def _lookup(keys: np.ndarray, n: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Positions of lower-triangle entries among column-major keys.

    Parameters
    ----------
    keys : numpy.ndarray
        Sorted column-major keys of the stored entries.
    n : int
        The order.
    rows, cols : numpy.ndarray
        Coordinates with ``rows >= cols``.

    Returns
    -------
    numpy.ndarray
        Stored positions.

    Raises
    ------
    SparseStructureError
        If a position is not stored.
    """
    wanted = cols.astype(np.int64) * n + rows.astype(np.int64)
    if not wanted.size:
        return np.zeros(wanted.shape, dtype=np.int64)
    positions = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
    if not np.array_equal(keys[positions], wanted):
        raise SparseStructureError(
            "the sparse factor's pattern is not closed under elimination"
        )
    return positions.astype(np.int64)


def _bucket(size: int) -> int:
    """Round a block size up to a power of two, for batching.

    Parameters
    ----------
    size : int
        A nonnegative block size.

    Returns
    -------
    int
        The bucket size.
    """
    return 0 if size == 0 else 1 << (size - 1).bit_length()


def _build_plan(indptr: np.ndarray, indices: np.ndarray, n: int) -> SelectedInversePlan:
    """Build the supernodal index plan of the Takahashi recursion.

    Parameters
    ----------
    indptr, indices : numpy.ndarray
        CSC structure of the unit lower factor, rows sorted in each column
        with the diagonal first.
    n : int
        The order.

    Returns
    -------
    SelectedInversePlan
        The plan.

    Raises
    ------
    SparseStructureError
        If a column does not store its diagonal first, or a supernode's
        columns do not share the rows below it.
    """
    nnz = int(indptr[-1])
    if n and not np.array_equal(indices[indptr[:-1]], np.arange(n)):
        raise SparseStructureError(
            "the sparse factor does not store its diagonal first"
        )
    # Repeat counts index an allocated array and fit in intp. The flattened
    # keys below can exceed that range on wasm32 and still need int64.
    lengths = np.diff(indptr).astype(np.intp, copy=False)
    columns = np.repeat(np.arange(n, dtype=np.int64), lengths)
    keys = columns * n + indices.astype(np.int64)
    counts = lengths.astype(np.int64, copy=False) - 1
    parent = np.full(n, -1, dtype=np.int64)
    has_parent = counts > 0
    parent[has_parent] = indices[indptr[:-1][has_parent] + 1]
    continues = np.zeros(n, dtype=bool)
    if n > 1:
        continues[1:] = (parent[:-1] == np.arange(1, n)) & (
            counts[:-1] == counts[1:] + 1
        )
    firsts = np.flatnonzero(~continues)
    lasts = np.append(firsts[1:], np.intp(n)) - 1
    supernode_of = np.repeat(np.arange(firsts.size), lasts - firsts + 1)
    supernode_parent = np.where(
        parent[lasts] >= 0, supernode_of[np.maximum(parent[lasts], 0)], -1
    )
    depth = np.zeros(firsts.size, dtype=np.int64)
    for node in range(firsts.size - 1, -1, -1):
        if supernode_parent[node] >= 0:
            depth[node] = depth[supernode_parent[node]] + 1

    zero_value, one_value = nnz, nnz + 1
    zero_sigma, dump_sigma = nnz, nnz + 1
    groups: dict[tuple[int, int, int], list[int]] = {}
    for node in np.argsort(depth, kind="stable"):
        width = int(lasts[node] - firsts[node] + 1)
        below = int(counts[lasts[node]])
        key = (int(depth[node]), _bucket(width), _bucket(below))
        groups.setdefault(key, []).append(int(node))

    batches: list[tuple[np.ndarray, ...]] = []
    for (_, w_pad, r_pad), nodes in sorted(groups.items()):
        count = len(nodes)
        l_jj = np.full((count, w_pad, w_pad), zero_value, dtype=np.int64)
        l_jj[:, np.arange(w_pad), np.arange(w_pad)] = one_value
        l_rj = np.full((count, r_pad, w_pad), zero_value, dtype=np.int64)
        pivots = np.full((count, w_pad), n, dtype=np.int64)
        sigma_rr = np.full((count, r_pad, r_pad), zero_sigma, dtype=np.int64)
        out_rj = np.full((count, r_pad, w_pad), dump_sigma, dtype=np.int64)
        out_jj = np.full((count, w_pad, w_pad), dump_sigma, dtype=np.int64)
        for slot, node in enumerate(nodes):
            first, last = int(firsts[node]), int(lasts[node])
            width = last - first + 1
            below_rows = indices[indptr[last] + 1 : indptr[last + 1]].astype(np.int64)
            below = below_rows.size
            pivots[slot, :width] = np.arange(first, last + 1)
            for t in range(width):
                column = first + t
                start = int(indptr[column])
                rows_here = indices[start : int(indptr[column + 1])]
                if rows_here.size != width - t + below or not np.array_equal(
                    rows_here[width - t :], below_rows
                ):
                    raise SparseStructureError(
                        "a supernode's columns do not share the rows below it"
                    )
                within = np.arange(start, start + width - t)
                l_jj[slot, t + 1 : width, t] = within[1:]
                out_jj[slot, t:width, t] = within
                l_rj[slot, :below, t] = np.arange(
                    start + width - t, start + width - t + below
                )
                out_rj[slot, :below, t] = l_rj[slot, :below, t]
            if below:
                p, q = np.tril_indices(below)
                positions = _lookup(keys, n, below_rows[p], below_rows[q])
                sigma_rr[slot, p, q] = positions
                sigma_rr[slot, q, p] = positions
        batches.append((l_jj, l_rj, pivots, sigma_rr, out_rj, out_jj))
    return SelectedInversePlan(n=n, nnz=nnz, keys=keys, batches=tuple(batches))


_PLAN_CACHE: OrderedDict[bytes, SelectedInversePlan] = OrderedDict()
_PLAN_CACHE_SIZE = 32


def _plan_for(lower: scipy_sparse.csc_matrix, n: int) -> SelectedInversePlan:
    """The cached plan of a factor structure.

    Parameters
    ----------
    lower : scipy.sparse.csc_matrix
        The unit lower factor with sorted indices.
    n : int
        The order.

    Returns
    -------
    SelectedInversePlan
        The plan for that structure.
    """
    digest = hashlib.blake2b(digest_size=20)
    digest.update(lower.indptr.astype(np.int64).tobytes())
    digest.update(lower.indices.astype(np.int64).tobytes())
    key = digest.digest()
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        plan = _build_plan(
            lower.indptr.astype(np.int64), lower.indices.astype(np.int64), n
        )
        _PLAN_CACHE[key] = plan
        if len(_PLAN_CACHE) > _PLAN_CACHE_SIZE:
            _PLAN_CACHE.popitem(last=False)
    else:
        _PLAN_CACHE.move_to_end(key)
    return plan


class SymmetricFactor(ValueModel):
    """A sparse ``P A P^T = L D L^T`` factorization of one SPD matrix.

    Parameters
    ----------
    lu : scipy.sparse.linalg.SuperLU
        The SuperLU object, used for solves.
    lower : scipy.sparse.csc_matrix
        The unit lower factor ``L`` with sorted indices.
    diagonal : numpy.ndarray
        The positive pivots ``D``.
    permutation : numpy.ndarray
        ``permutation[i]`` is the factor coordinate of matrix index ``i``.
    """

    lu: scipy_linalg.SuperLU = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    lower: scipy_sparse.csc_matrix = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    diagonal: np.ndarray = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    permutation: np.ndarray = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    @property
    def logdet(self) -> float:
        """``log det A``.

        Returns
        -------
        float
            The sum of the log pivots.
        """
        return float(np.log(self.diagonal).sum())

    def solve(self, rhs: np.ndarray, trans: Literal["N", "T"] = "N") -> np.ndarray:
        """Solve ``A x = b`` (``A`` is symmetric, so ``A^T x = b`` is the same).

        Parameters
        ----------
        rhs : numpy.ndarray
            Right-hand sides of shape ``(n,)`` or ``(n, k)``.
        trans : {"N", "T"}
            Whether the transposed system is meant; both are one system.

        Returns
        -------
        numpy.ndarray
            Solutions of the same shape.
        """
        del trans
        return self.lu.solve(np.ascontiguousarray(rhs))

    def selected_inverse(self, pattern: SparsePattern) -> np.ndarray:
        """``(A^{-1})_ji`` at every stored entry ``(i, j)`` of a pattern.

        Parameters
        ----------
        pattern : SparsePattern
            A pattern contained in the pattern of ``A``.

        Returns
        -------
        numpy.ndarray
            One value per stored entry.
        """
        plan = _plan_for(self.lower, self.diagonal.size)
        sigma = _takahashi(plan, self.lower.data, self.diagonal)
        rows = self.permutation[np.asarray(pattern.rows)]
        cols = self.permutation[np.asarray(pattern.cols)]
        positions = plan.lookup(np.maximum(rows, cols), np.minimum(rows, cols))
        return sigma[positions]

    def precision_factor_product(self, noise: np.ndarray) -> np.ndarray:
        """``W z`` for a factor ``W`` of ``A = W W^T``, in matrix coordinates.

        ``W = P^T L D^{1/2}``, so ``A^{-1} W z`` has covariance ``A^{-1}``.

        Parameters
        ----------
        noise : numpy.ndarray
            Standard normal draws of shape ``(n,)`` or ``(n, k)``.

        Returns
        -------
        numpy.ndarray
            The product, of the same shape.
        """
        scaled = np.sqrt(self.diagonal).reshape((-1,) + (1,) * (noise.ndim - 1)) * noise
        permuted = self.lower @ scaled
        return permuted[self.permutation]


def _takahashi(
    plan: SelectedInversePlan, lower_values: np.ndarray, diagonal: np.ndarray
) -> np.ndarray:
    """Run the supernodal Takahashi recursion, root depth first.

    For a supernode with unit lower block ``L_JJ``, block ``L_RJ`` below
    it, and pivots ``D_J``, let ``M = L_RJ L_JJ^{-1}``; then
    ``Σ_RJ = -Σ_RR M`` and
    ``Σ_JJ = L_JJ^{-T} D_J^{-1} L_JJ^{-1} + M^T Σ_RR M``.

    Parameters
    ----------
    plan : SelectedInversePlan
        The index plan of the factor structure.
    lower_values : numpy.ndarray
        Stored values of the unit lower factor, aligned with the plan.
    diagonal : numpy.ndarray
        The pivots.

    Returns
    -------
    numpy.ndarray
        The inverse on the lower factor's pattern.
    """
    values = np.concatenate([lower_values, [0.0, 1.0]])
    pivots_ext = np.concatenate([diagonal, [1.0]])
    sigma = np.zeros(plan.nnz + 2)
    for (
        l_jj_index,
        l_rj_index,
        pivot_index,
        sigma_rr_index,
        out_rj,
        out_jj,
    ) in plan.batches:
        l_jj = values[l_jj_index]
        width = l_jj.shape[-1]
        identity_block = np.broadcast_to(np.eye(width), l_jj.shape)
        l_jj_inverse = np.linalg.solve(l_jj, identity_block)
        inverse_pivots = 1.0 / pivots_ext[pivot_index]
        block_jj = np.einsum(
            "bki,bk,bkj->bij", l_jj_inverse, inverse_pivots, l_jj_inverse
        )
        if l_rj_index.shape[1]:
            mapped = values[l_rj_index] @ l_jj_inverse
            sigma_rr = sigma[sigma_rr_index]
            sigma_rj = -(sigma_rr @ mapped)
            block_jj = block_jj - np.swapaxes(mapped, -1, -2) @ sigma_rj
            sigma[out_rj] = sigma_rj
        sigma[out_jj] = block_jj
        sigma[plan.nnz] = 0.0
    return sigma[: plan.nnz]


_COLUMN_CACHE: OrderedDict[
    tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
] = OrderedDict()
_COLUMN_CACHE_SIZE = 64


def _column_structure(
    pattern: SparsePattern,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The CSC structure of a pattern and the gather that orders its values.

    A pattern stores its entries uniquely in row-major order, so its CSC form
    is one stable reordering by column. The reordering is computed once per
    pair of index arrays and cached by their identity; the cache holds the
    arrays, so an identity cannot be reused while its entry lives.

    Parameters
    ----------
    pattern : SparsePattern
        The pattern.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The gather from row-major to column-major order, the row index of each
        column-major entry, and the column pointers.
    """
    rows, cols = np.asarray(pattern.rows), np.asarray(pattern.cols)
    key = (id(rows), id(cols))
    entry = _COLUMN_CACHE.get(key)
    if entry is not None and entry[0] is rows and entry[1] is cols:
        _COLUMN_CACHE.move_to_end(key)
        return entry[2], entry[3], entry[4]
    order = np.argsort(cols, kind="stable")
    indices = np.ascontiguousarray(rows[order], dtype=np.int32)
    indptr = np.zeros(pattern.n_cols + 1, dtype=np.int32)
    np.cumsum(np.bincount(_indices(cols), minlength=pattern.n_cols), out=indptr[1:])
    _COLUMN_CACHE[key] = (rows, cols, order, indices, indptr)
    if len(_COLUMN_CACHE) > _COLUMN_CACHE_SIZE:
        _COLUMN_CACHE.popitem(last=False)
    return order, indices, indptr


def _scipy_matrix(
    pattern: SparsePattern, values: np.ndarray
) -> scipy_sparse.csc_matrix:
    """One batch member as a SciPy CSC matrix.

    Parameters
    ----------
    pattern : SparsePattern
        The pattern.
    values : numpy.ndarray
        Values aligned with the pattern.

    Returns
    -------
    scipy.sparse.csc_matrix
        The matrix, with sorted indices and no duplicate entries.
    """
    order, indices, indptr = _column_structure(pattern)
    matrix = scipy_sparse.csc_matrix(
        (values[order], indices, indptr), shape=pattern.shape, copy=False
    )
    # The checked pattern is unique in row-major order. The stable column
    # permutation retains sorted row indices within every column.
    matrix.has_canonical_format = True
    return matrix


def _symmetric_lu(pattern: SparsePattern, values: np.ndarray) -> scipy_linalg.SuperLU:
    """Factor one symmetric positive-definite sparse matrix, for solves.

    Parameters
    ----------
    pattern : SparsePattern
        A square pattern.
    values : numpy.ndarray
        Values aligned with the pattern. Only symmetric matrices are
        meaningful; the factorization reads both triangles.

    Returns
    -------
    scipy.sparse.linalg.SuperLU
        The symmetric-mode factorization, without pivoting off the diagonal.

    Raises
    ------
    SparseStructureError
        If the pattern is not square.
    NotPositiveDefinite
        If the matrix is not numerically symmetric positive definite.
    """
    n, n_cols = pattern.shape
    if n != n_cols:
        raise SparseStructureError(
            f"symmetric factorization of a {pattern.shape} matrix"
        )
    if not np.all(np.isfinite(values)):
        raise NotPositiveDefinite("sparse matrix has non-finite entries")
    return _positive_factor(_scipy_matrix(pattern, values), "MMD_AT_PLUS_A")


def _positive_factor(
    matrix: scipy_sparse.csc_matrix, ordering: Literal["MMD_AT_PLUS_A", "NATURAL"]
) -> scipy_linalg.SuperLU:
    """Factor a finite SPD candidate and check the actual numeric pivots."""
    try:
        lu = scipy_linalg.splu(
            matrix,
            permc_spec=ordering,
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
    except RuntimeError as error:
        raise NotPositiveDefinite(f"sparse matrix is singular: {error}") from error
    if not np.array_equal(lu.perm_r, lu.perm_c):
        raise NotPositiveDefinite(
            "sparse matrix needed pivoting: not positive definite"
        )
    if not np.all(lu.U.diagonal() > 0):
        raise NotPositiveDefinite(
            "sparse matrix has a nonpositive pivot: not positive definite"
        )
    return lu


def factor_symmetric(pattern: SparsePattern, values: np.ndarray) -> SymmetricFactor:
    """Factor one symmetric positive-definite sparse matrix.

    Parameters
    ----------
    pattern : SparsePattern
        A square pattern.
    values : numpy.ndarray
        Values aligned with the pattern. Only symmetric matrices are
        meaningful; the factorization reads both triangles.

    Returns
    -------
    SymmetricFactor
        The factorization.

    Raises
    ------
    SparseStructureError
        If the pattern is not square.
    NotPositiveDefinite
        If the matrix is not numerically symmetric positive definite.
    """
    lu = _symmetric_lu(pattern, values)
    lower = lu.L.tocsc()
    lower.sort_indices()
    return SymmetricFactor(
        lu=lu,
        lower=lower,
        diagonal=lu.U.diagonal(),
        permutation=lu.perm_c.astype(np.int64),
    )


def _general_lu(pattern: SparsePattern, values: np.ndarray) -> scipy_linalg.SuperLU:
    """Factor one general square sparse matrix with partial pivoting.

    Parameters
    ----------
    pattern : SparsePattern
        A square pattern.
    values : numpy.ndarray
        Values aligned with the pattern.

    Returns
    -------
    scipy.sparse.linalg.SuperLU
        The factorization.

    Raises
    ------
    SparseStructureError
        If the pattern is not square.
    SingularSparseSystem
        If the matrix is singular.
    """
    if pattern.n_rows != pattern.n_cols:
        raise SparseStructureError(f"sparse solve with a {pattern.shape} matrix")
    try:
        return scipy_linalg.splu(_scipy_matrix(pattern, values))
    except RuntimeError as error:
        raise SingularSparseSystem(f"sparse system is singular: {error}") from error


def _batch_values(values: Tensor) -> tuple[np.ndarray, torch.Size]:
    """Flatten the batch axes of a value tensor into float64 numpy rows.

    Parameters
    ----------
    values : torch.Tensor
        Values of shape ``(*batch, nnz)``.

    Returns
    -------
    tuple[numpy.ndarray, torch.Size]
        Rows of shape ``(prod(batch), nnz)`` and the batch shape.
    """
    batch = values.shape[:-1]
    array = values.detach().to(device="cpu", dtype=torch.float64).numpy()
    return array.reshape(-1, values.shape[-1]), batch


class _Solver(Protocol):
    """A factorization that solves a system or its transpose."""

    def solve(self, rhs: np.ndarray, trans: Literal["N", "T"] = "N") -> np.ndarray:
        """Solve the factored system.

        Parameters
        ----------
        rhs : numpy.ndarray
            Right-hand sides.
        trans : {"N", "T"}
            Solve the transposed system when ``"T"``.

        Returns
        -------
        numpy.ndarray
            Solutions.
        """
        ...


@dataclass(frozen=True)
class _SparseSolveOrdering:
    """A symmetric ordering of one checked coordinate pattern in CSC form."""

    pattern: SparsePattern
    permutation: np.ndarray
    inverse: np.ndarray
    order: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray

    @classmethod
    def from_pattern(cls, pattern: SparsePattern) -> _SparseSolveOrdering:
        """Order the pattern using an identity with the same stored coordinates."""
        rows, columns = np.asarray(pattern.rows), np.asarray(pattern.cols)
        diagonal = (rows == columns).astype(np.float64)
        # Explicit zero off-diagonal entries still participate in symbolic
        # ordering. The identity makes the order independent of any caller's
        # values and lets failed numeric solves share the same symbolic plan.
        factor = _positive_factor(_scipy_matrix(pattern, diagonal), "MMD_AT_PLUS_A")
        permutation = factor.perm_c.copy()
        inverse = np.argsort(permutation)
        rows = permutation[rows]
        columns = permutation[columns]
        order = np.lexsort((rows, columns))
        indptr = np.empty(pattern.n_cols + 1, dtype=rows.dtype)
        indptr[0] = 0
        np.cumsum(np.bincount(columns, minlength=pattern.n_cols), out=indptr[1:])
        return cls(pattern, permutation, inverse, order, rows[order], indptr)

    def factor(self, values: np.ndarray) -> _PermutedSparseSolve:
        """Factor fresh coordinate values in the symbolic ordering."""
        matrix = scipy_sparse.csc_matrix(
            (values[self.order], self.indices, self.indptr),
            shape=self.pattern.shape,
            copy=False,
        )
        matrix.has_canonical_format = True
        return _PermutedSparseSolve(
            _positive_factor(matrix, "NATURAL"), self.permutation, self.inverse
        )


@dataclass(frozen=True)
class _PermutedSparseSolve:
    """A numeric factor whose right-hand sides and results use the input order."""

    factor: scipy_linalg.SuperLU
    permutation: np.ndarray
    inverse: np.ndarray

    def solve(self, rhs: np.ndarray, trans: Literal["N", "T"] = "N") -> np.ndarray:
        """Solve the original system or its transpose."""
        return self.factor.solve(rhs[self.inverse], trans=trans)[self.permutation]


@dataclass(frozen=True)
class _DenseSymmetricSolve:
    """A small symmetric factor whose transpose uses the same solve."""

    factor: np.ndarray

    def solve(self, rhs: np.ndarray, trans: Literal["N", "T"] = "N") -> np.ndarray:
        """Solve against the positive-definite matrix in either orientation."""
        solution, info = scipy_dense.lapack.dpotrs(self.factor, rhs, lower=True)
        if info:
            raise NotPositiveDefinite(f"Cholesky solve rejected argument {-info}")
        return solution


# At this order a float64 dense matrix fits in eight KiB. Direct LAPACK
# factorization avoids constructing sparse metadata and extracting pivots.
_DENSE_SOLVE_ORDER = 32


_SOLVE_ORDERINGS: OrderedDict[int, _SparseSolveOrdering] = OrderedDict()
_SOLVE_ORDERINGS_LOCK = RLock()


def _symmetric_solve_factor(pattern: SparsePattern, values: np.ndarray) -> _Solver:
    """Reuse the symbolic ordering while factoring each numeric matrix anew."""
    if not np.all(np.isfinite(values)):
        raise NotPositiveDefinite("sparse matrix has non-finite entries")
    n = pattern.n_rows
    if 0 < n <= _DENSE_SOLVE_ORDER:
        dense = np.zeros((n, n), dtype=np.float64, order="F")
        dense[np.asarray(pattern.rows), np.asarray(pattern.cols)] = values
        # A Cholesky factor reads one triangle. Use it only when the two
        # triangles agree, and preserve the sparse diagnostic on failure.
        if np.array_equal(dense, dense.T):
            factor, info = scipy_dense.lapack.dpotrf(
                dense, lower=True, clean=False, overwrite_a=True
            )
            if not info:
                return _DenseSymmetricSolve(factor)
    key = id(pattern)
    with _SOLVE_ORDERINGS_LOCK:
        ordering = _SOLVE_ORDERINGS.get(key)
        if ordering is not None:
            _SOLVE_ORDERINGS.move_to_end(key)
    if ordering is None:
        ordering = _SparseSolveOrdering.from_pattern(pattern)
        with _SOLVE_ORDERINGS_LOCK:
            _SOLVE_ORDERINGS[key] = ordering
            if len(_SOLVE_ORDERINGS) > _COLUMN_CACHE_SIZE:
                _SOLVE_ORDERINGS.popitem(last=False)
    return ordering.factor(values)


class _LogDetState(Protocol):
    """The autograd context of a log determinant."""

    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None:
        """Keep tensors for the backward pass.

        Parameters
        ----------
        *tensors : torch.Tensor
            The tensors.
        """
        ...


class _SolveState(_LogDetState, Protocol):
    """The autograd context of a sparse solve."""

    factors: list[_Solver]
    pattern: SparsePattern
    needs_input_grad: tuple[bool, ...]


class _SymmetricLogDet(torch.autograd.Function):
    """``log det A`` of SPD sparse matrices, differentiable in the values."""

    @staticmethod
    def forward(
        ctx: FunctionCtx, values: Tensor, pattern_box: tuple[SparsePattern]
    ) -> Tensor:
        """Factor every batch member and sum its log pivots.

        Parameters
        ----------
        ctx : FunctionCtx
            Autograd context.
        values : torch.Tensor
            Values of shape ``(*batch, nnz)``.
        pattern_box : tuple[SparsePattern]
            The pattern, boxed so autograd treats it as a constant.

        Returns
        -------
        torch.Tensor
            Log determinants of shape ``batch``.
        """
        (pattern,) = pattern_box
        rows, batch = _batch_values(values)
        logdets = np.empty(rows.shape[0])
        gradients = np.empty_like(rows) if values.requires_grad else None
        for member, row in enumerate(rows):
            factor = factor_symmetric(pattern, row)
            logdets[member] = factor.logdet
            if gradients is not None:
                gradients[member] = factor.selected_inverse(pattern)
        if gradients is not None:
            cast("_LogDetState", ctx).save_for_backward(
                torch.as_tensor(
                    gradients, dtype=values.dtype, device=values.device
                ).reshape(values.shape)
            )
        return torch.as_tensor(
            logdets, dtype=values.dtype, device=values.device
        ).reshape(batch)

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> tuple[Tensor, None]:
        """Multiply the selected inverse by the incoming gradient.

        Parameters
        ----------
        ctx : FunctionCtx
            Autograd context.
        *grad_outputs : torch.Tensor
            The gradient with respect to the log determinants.

        Returns
        -------
        tuple[torch.Tensor, None]
            Gradient with respect to the values; none for the pattern.
        """
        (grad,) = grad_outputs
        (inverse,) = cast("_LogDetState", ctx).saved_tensors
        return grad[..., None] * inverse, None


def _solve_member(
    factor: _Solver, rhs: np.ndarray, positive_definite: bool
) -> np.ndarray:
    """Solve one system and reject a nonfinite general solution.

    Parameters
    ----------
    factor : _Solver
        The factorization of this member.
    rhs : numpy.ndarray
        Its right-hand sides.
    positive_definite : bool
        Whether the factor was checked as positive definite.

    Returns
    -------
    numpy.ndarray
        The solved right-hand sides.

    Raises
    ------
    SingularSparseSystem
        If the pivoting solver gives a nonfinite solution.
    """
    result = factor.solve(np.ascontiguousarray(rhs))
    if not positive_definite and not np.all(np.isfinite(result)):
        raise SingularSparseSystem("sparse system is numerically singular")
    return result


class _SparseSolve(torch.autograd.Function):
    """``A^{-1} b`` for sparse ``A``, differentiable in its values and ``b``."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        values: Tensor,
        rhs: Tensor,
        pattern_box: tuple[SparsePattern],
        positive_definite: bool,
    ) -> Tensor:
        """Factor every batch member and solve its right-hand sides.

        Parameters
        ----------
        ctx : FunctionCtx
            Autograd context.
        values : torch.Tensor
            Values of shape ``(*batch, nnz)``.
        rhs : torch.Tensor
            Right-hand sides of shape ``(*batch, n, k)``.
        pattern_box : tuple[SparsePattern]
            The pattern, boxed so autograd treats it as a constant.
        positive_definite : bool
            Factor symmetrically (the matrix is declared SPD) rather than by
            pivoted LU.

        Returns
        -------
        torch.Tensor
            Solutions of shape ``(*batch, n, k)``.
        """
        (pattern,) = pattern_box
        rows, _ = _batch_values(values)
        right = rhs.detach().to(device="cpu", dtype=torch.float64).numpy()
        right = right.reshape(-1, *rhs.shape[-2:])
        factorize = _symmetric_solve_factor if positive_definite else _general_lu
        factors: list[_Solver] = []
        if rhs.ndim == 2 and rhs.shape[-1] == 1:
            # Both solvers already allocate a vector for a single right-hand
            # side. Pass that result through directly to the adjoint state.
            factor = factorize(pattern, rows[0])
            solutions = _solve_member(factor, right[0], positive_definite)
            factors.append(factor)
        else:
            solutions = np.empty_like(right)
            for member, row in enumerate(rows):
                factor = factorize(pattern, row)
                solutions[member] = _solve_member(
                    factor, right[member], positive_definite
                )
                factors.append(factor)
        result = torch.as_tensor(solutions, dtype=rhs.dtype, device=rhs.device).reshape(
            rhs.shape
        )
        state = cast("_SolveState", ctx)
        state.factors = factors
        state.pattern = pattern
        state.save_for_backward(result)
        return result

    @staticmethod
    def backward(
        ctx: FunctionCtx, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None]:
        """Solve the adjoint system and form the value gradient.

        With ``x = A^{-1} b`` and incoming ``g``, the adjoint ``u = A^{-T} g``
        is the gradient in ``b``, and ``-u_r x_c`` summed over right-hand
        sides is the gradient in the stored entry ``(r, c)``.

        Parameters
        ----------
        ctx : FunctionCtx
            Autograd context.
        *grad_outputs : torch.Tensor
            The gradient with respect to the solutions.

        Returns
        -------
        tuple
            Gradients with respect to the values and the right-hand sides.
        """
        (grad,) = grad_outputs
        state = cast("_SolveState", ctx)
        (solution,) = state.saved_tensors
        incoming = grad.detach().to(device="cpu", dtype=torch.float64).numpy()
        incoming = incoming.reshape(-1, *grad.shape[-2:])
        adjoint = np.empty_like(incoming)
        for member, factor in enumerate(state.factors):
            adjoint[member] = factor.solve(
                np.ascontiguousarray(incoming[member]), trans="T"
            )
        adjoint_tensor = torch.as_tensor(
            adjoint, dtype=grad.dtype, device=grad.device
        ).reshape(grad.shape)
        values_grad = None
        if state.needs_input_grad[0]:
            device = grad.device
            rows = torch.as_tensor(np.asarray(state.pattern.rows), device=device)
            cols = torch.as_tensor(np.asarray(state.pattern.cols), device=device)
            values_grad = -(adjoint_tensor[..., rows, :] * solution[..., cols, :]).sum(
                -1
            )
        rhs_grad = adjoint_tensor if state.needs_input_grad[1] else None
        return values_grad, rhs_grad, None, None


def logdet(matrix: SparseMatrix) -> Tensor:
    """``log det A`` of symmetric positive-definite sparse matrices.

    The gradient with respect to the stored values is the inverse read on
    the pattern, computed by the Takahashi recursion.

    Parameters
    ----------
    matrix : SparseMatrix
        Symmetric positive-definite matrices.

    Returns
    -------
    torch.Tensor
        Log determinants of shape ``matrix.batch_shape``.

    Raises
    ------
    NotPositiveDefinite
        If a batch member is not symmetric positive definite.
    """
    return cast(Tensor, _SymmetricLogDet.apply(matrix.values, (matrix.pattern,)))


def _solve(matrix: SparseMatrix, right: Tensor, positive_definite: bool) -> Tensor:
    """Solve against right-hand-side matrices ``(*batch, n, k)``.

    Parameters
    ----------
    matrix : SparseMatrix
        Square matrices.
    right : torch.Tensor
        Right-hand sides of shape ``(*batch, n, k)``.
    positive_definite : bool
        Use the symmetric factorization.

    Returns
    -------
    torch.Tensor
        Solutions of the broadcast shape.

    Raises
    ------
    SparseStructureError
        If the shapes do not conform.
    """
    n, n_cols = matrix.shape
    if n != n_cols:
        raise SparseStructureError(f"sparse solve with a {matrix.shape} matrix")
    if right.dim() < 2 or right.shape[-2] != n:
        raise SparseStructureError(
            f"sparse solve of an order-{n} system with right-hand sides of shape "
            f"{tuple(right.shape)}"
        )
    values = matrix.values
    if values.shape[:-1] != right.shape[:-2]:
        batch = torch.broadcast_shapes(values.shape[:-1], right.shape[:-2])
        values = values.expand(*batch, values.shape[-1])
        right = right.expand(*batch, *right.shape[-2:])
    return cast(
        Tensor, _SparseSolve.apply(values, right, (matrix.pattern,), positive_definite)
    )


def solve(matrix: SparseMatrix, vector: Tensor, *, positive_definite: bool) -> Tensor:
    """Solve ``A x = b`` for sparse ``A`` and vectors ``b``.

    Parameters
    ----------
    matrix : SparseMatrix
        Square matrices of order ``n``.
    vector : torch.Tensor
        Right-hand sides of shape ``(*batch, n)``; batches broadcast.
    positive_definite : bool
        Whether ``A`` is declared symmetric positive definite, in which case
        the symmetric factorization is used and indefinite input is refused;
        otherwise a pivoted LU factorization is used.

    Returns
    -------
    torch.Tensor
        Solutions of shape ``(*batch, n)``.

    Raises
    ------
    SparseStructureError
        If the shapes do not conform.
    NotPositiveDefinite
        If ``positive_definite`` and a batch member is not.
    SingularSparseSystem
        If a general batch member is singular.
    """
    if vector.dim() < 1:
        raise SparseStructureError("sparse solve needs a vector right-hand side")
    return _solve(matrix, vector[..., None], positive_definite)[..., 0]


def solve_columns(
    matrix: SparseMatrix, rhs: Tensor, *, positive_definite: bool
) -> Tensor:
    """Solve ``A X = B`` for sparse ``A`` and dense matrices ``B``.

    Parameters
    ----------
    matrix : SparseMatrix
        Square matrices of order ``n``.
    rhs : torch.Tensor
        Right-hand sides of shape ``(*batch, n, k)``; batches broadcast.
    positive_definite : bool
        As in `solve`.

    Returns
    -------
    torch.Tensor
        Solutions of shape ``(*batch, n, k)``.
    """
    return _solve(matrix, rhs, positive_definite)


def selected_inverse(matrix: SparseMatrix) -> SparseMatrix:
    """The inverse of SPD sparse matrices read on their own pattern.

    The result is a value, not a differentiable function of the matrix: the
    derivative of the selected inverse needs inverse entries outside the
    pattern, which the recursion does not compute.

    Parameters
    ----------
    matrix : SparseMatrix
        Symmetric positive-definite matrices.

    Returns
    -------
    SparseMatrix
        ``(A^{-1})_ij`` at every stored ``(i, j)``.

    Raises
    ------
    ValueError
        If the values require a gradient.
    NotPositiveDefinite
        If a batch member is not symmetric positive definite.
    """
    if matrix.values.requires_grad:
        raise ValueError(
            "the selected inverse is not differentiable in the matrix; "
            "detach the values or use logdet and solve, whose gradients are exact"
        )
    rows, _ = _batch_values(matrix.values)
    result = (
        np.stack(
            [
                factor_symmetric(matrix.pattern, row).selected_inverse(matrix.pattern)
                for row in rows
            ]
        )
        if rows.shape[0]
        else np.empty_like(rows)
    )
    return matrix.with_values(
        torch.as_tensor(
            result, dtype=matrix.values.dtype, device=matrix.values.device
        ).reshape(matrix.values.shape)
    )


__all__ = [
    "NotPositiveDefinite",
    "SelectedInversePlan",
    "SingularSparseSystem",
    "SymmetricFactor",
    "factor_symmetric",
    "logdet",
    "selected_inverse",
    "solve",
    "solve_columns",
]
