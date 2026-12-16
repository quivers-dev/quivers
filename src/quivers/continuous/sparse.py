"""Sparse matrices with a static pattern and differentiable values.

A [sparse matrix](https://en.wikipedia.org/wiki/Sparse_matrix) here is a
pair of a `SparsePattern`, the positions of its stored entries, and a value
tensor holding one number per stored entry. The pattern is static: it is
fixed by data (an adjacency, a mesh, a difference stencil), compared and
hashed by content, and shared by every batch member, while the values are
an ordinary tensor of shape ``(*batch, nnz)`` through which gradients flow.

Entries are stored in coordinate (COO) form in canonical row-major order,
without duplicates. Building a matrix from index and value tensors sums the
values given at a repeated position, which is the assembly rule of finite
element and graph constructions. Every operation is one batched gather and
one batched scatter over the stored entries, with no per-entry Python work;
the index plans that relate the patterns of operands and results are built
once per pattern and cached.

The structured constructors cover the precisions that spatial and temporal
smoothness priors use: the [graph Laplacian](https://en.wikipedia.org/wiki/Laplacian_matrix)
$D - W$ of a weighted adjacency, the difference operators whose Gram
matrices are the random-walk precisions, the
[Kronecker product](https://en.wikipedia.org/wiki/Kronecker_product), and the
Kronecker sum $A \\oplus B = A \\otimes I + I \\otimes B$ of separable
space-time precisions.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from functools import lru_cache
from typing import TYPE_CHECKING

import didactic.api as dx
import numpy as np
import torch
from torch import Tensor

from quivers._lazy import lazy_module
from quivers._values import (
    OPAQUE_BY_IDENTITY,
    OPAQUE_BY_VALUE,
    ValueModel,
    opaque_by_value,
)
from quivers.core.relations.engine.interchange import array_freezer

if TYPE_CHECKING:
    import scipy.sparse as scipy_sparse
else:
    scipy_sparse = lazy_module("scipy.sparse")


class SparseStructureError(ValueError):
    """A sparse operation was given operands whose patterns do not fit."""


class SparsePattern(ValueModel):
    """The positions of the stored entries of a sparse matrix.

    Parameters
    ----------
    n_rows, n_cols : int
        The matrix dimensions.
    rows, cols : numpy.ndarray
        Row and column index of each stored entry, as read-only ``int64``
        arrays of equal length, in strictly increasing row-major order
        (no position appears twice).
    """

    n_rows: int
    n_cols: int
    rows: np.ndarray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    cols: np.ndarray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )

    @dx.model_validator()
    def _validate_pattern(self) -> None:
        """Check dimensions, index ranges, and canonical order.

        Raises
        ------
        ValueError
            If a dimension is negative, the index arrays differ in length or
            rank, an index is out of range, or the entries are not in
            strictly increasing row-major order.
        """
        if self.n_rows < 0 or self.n_cols < 0:
            raise ValueError("sparse dimensions must be nonnegative")
        rows, cols = np.asarray(self.rows), np.asarray(self.cols)
        if rows.ndim != 1 or cols.ndim != 1 or rows.shape != cols.shape:
            raise ValueError(
                "sparse row and column indices must be equal-length vectors"
            )
        if rows.size:
            if rows.min() < 0 or rows.max() >= self.n_rows:
                raise ValueError("sparse row index out of range")
            if cols.min() < 0 or cols.max() >= self.n_cols:
                raise ValueError("sparse column index out of range")
            keys = rows * max(self.n_cols, 1) + cols
            if np.any(np.diff(keys) <= 0):
                raise ValueError(
                    "sparse pattern entries must be in strictly increasing row-major order"
                )

    @property
    def nnz(self) -> int:
        """The number of stored entries.

        Returns
        -------
        int
            The length of the index arrays.
        """
        return int(np.asarray(self.rows).shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        """The matrix dimensions.

        Returns
        -------
        tuple[int, int]
            ``(n_rows, n_cols)``.
        """
        return (self.n_rows, self.n_cols)

    def keys(self) -> np.ndarray:
        """Row-major linear positions of the stored entries.

        Returns
        -------
        numpy.ndarray
            ``rows * n_cols + cols``, strictly increasing.
        """
        return _pattern_keys(self)

    def to_scipy(self) -> scipy_sparse.csr_matrix:
        """The pattern as a SciPy CSR matrix whose data are entry positions.

        Returns
        -------
        scipy.sparse.csr_matrix
            Data ``k`` at the position of stored entry ``k``, offset by one so
            that no stored entry reads as an explicit zero.
        """
        return scipy_sparse.csr_matrix(
            (
                np.arange(1, self.nnz + 1, dtype=np.int64),
                (np.asarray(self.rows), np.asarray(self.cols)),
            ),
            shape=self.shape,
        )


@lru_cache(maxsize=1024)
def _pattern_keys(pattern: SparsePattern) -> np.ndarray:
    """Cache the linear keys of a pattern.

    Parameters
    ----------
    pattern : SparsePattern
        The pattern.

    Returns
    -------
    numpy.ndarray
        Read-only row-major keys.
    """
    keys = np.asarray(pattern.rows) * max(pattern.n_cols, 1) + np.asarray(pattern.cols)
    keys.setflags(write=False)
    return keys


class SparseMatrix(ValueModel):
    """A sparse matrix: a static pattern and a batch of value vectors.

    Parameters
    ----------
    pattern : SparsePattern
        The stored positions, shared by every batch member.
    values : torch.Tensor
        Floating values of shape ``(*batch, nnz)``, aligned with the
        pattern's entries.
    """

    pattern: SparsePattern = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    values: Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    @dx.model_validator()
    def _validate_values(self) -> None:
        """Check that the values align with the pattern.

        Raises
        ------
        TypeError
            If the values are not a floating tensor.
        ValueError
            If the trailing value axis differs from the pattern's entry count.
        """
        values = self.values
        if not isinstance(values, Tensor) or not values.is_floating_point():
            raise TypeError("sparse values must be a floating tensor")
        if values.dim() < 1 or values.shape[-1] != self.pattern.nnz:
            raise ValueError(
                f"sparse values have trailing extent "
                f"{values.shape[-1] if values.dim() else 'none'}, "
                f"pattern stores {self.pattern.nnz} entries"
            )

    @property
    def shape(self) -> tuple[int, int]:
        """The matrix dimensions.

        Returns
        -------
        tuple[int, int]
            ``(n_rows, n_cols)``.
        """
        return self.pattern.shape

    @property
    def batch_shape(self) -> torch.Size:
        """The batch axes of the values.

        Returns
        -------
        torch.Size
            Every axis of the values but the last.
        """
        return self.values.shape[:-1]

    def with_values(self, values: Tensor) -> SparseMatrix:
        """The matrix with the same pattern and other values.

        Parameters
        ----------
        values : torch.Tensor
            New values of shape ``(*batch, nnz)``.

        Returns
        -------
        SparseMatrix
            The rebuilt matrix.
        """
        return SparseMatrix(pattern=self.pattern, values=values)


# ---------------------------------------------------------------------------
# Pattern plans
# ---------------------------------------------------------------------------


def _canonical(
    rows: np.ndarray, cols: np.ndarray, n_rows: int, n_cols: int
) -> tuple[SparsePattern, np.ndarray]:
    """Sort and merge index pairs into a pattern and an entry-to-slot map.

    Parameters
    ----------
    rows, cols : numpy.ndarray
        Integer index vectors of equal length, possibly with repeats.
    n_rows, n_cols : int
        The matrix dimensions.

    Returns
    -------
    tuple[SparsePattern, numpy.ndarray]
        The canonical pattern, and for every input entry the position of the
        stored entry it contributes to.

    Raises
    ------
    SparseStructureError
        If an index is out of range.
    """
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    cols = np.asarray(cols, dtype=np.int64).reshape(-1)
    if rows.shape != cols.shape:
        raise SparseStructureError(
            f"sparse construction has {rows.size} row indices and {cols.size} column indices"
        )
    if rows.size and (
        rows.min() < 0 or rows.max() >= n_rows or cols.min() < 0 or cols.max() >= n_cols
    ):
        raise SparseStructureError(
            f"sparse construction index out of range for a {n_rows} x {n_cols} matrix"
        )
    keys = rows * max(n_cols, 1) + cols
    unique, slot = np.unique(keys, return_inverse=True)
    width = max(n_cols, 1)
    pattern = SparsePattern(
        n_rows=n_rows, n_cols=n_cols, rows=unique // width, cols=unique % width
    )
    return pattern, slot.astype(np.int64)


_ASSEMBLY_CACHE: OrderedDict[bytes, tuple[SparsePattern, Tensor]] = OrderedDict()
_ASSEMBLY_CACHE_SIZE = 256


def _assembly(
    rows: np.ndarray, cols: np.ndarray, n_rows: int, n_cols: int
) -> tuple[SparsePattern, Tensor]:
    """Cache the canonical pattern of index vectors by their content.

    Parameters
    ----------
    rows, cols : numpy.ndarray
        Integer index vectors.
    n_rows, n_cols : int
        The matrix dimensions.

    Returns
    -------
    tuple[SparsePattern, torch.Tensor]
        The pattern and the slot of every input entry as a long tensor.
    """
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    cols = np.ascontiguousarray(cols, dtype=np.int64)
    digest = hashlib.blake2b(digest_size=20)
    digest.update(np.array([n_rows, n_cols, rows.size], dtype=np.int64).tobytes())
    digest.update(rows.tobytes())
    digest.update(cols.tobytes())
    key = digest.digest()
    hit = _ASSEMBLY_CACHE.get(key)
    if hit is not None:
        _ASSEMBLY_CACHE.move_to_end(key)
        return hit
    pattern, slot = _canonical(rows, cols, n_rows, n_cols)
    entry = (pattern, torch.from_numpy(slot))
    _ASSEMBLY_CACHE[key] = entry
    if len(_ASSEMBLY_CACHE) > _ASSEMBLY_CACHE_SIZE:
        _ASSEMBLY_CACHE.popitem(last=False)
    return entry


_COORDINATE_CACHE: OrderedDict[bytes, tuple[SparsePattern, Tensor]] = OrderedDict()
_COORDINATE_CACHE_SIZE = 256


def _coordinate_assembly(
    rows: np.ndarray, cols: np.ndarray, n_rows: int, n_cols: int
) -> tuple[SparsePattern, Tensor]:
    """Cache the pattern and entry slots of a batch of coordinate triples.

    The members of an index batch share the union of their positions;
    each entry's slot is its position's place in that pattern. Both are
    functions of the indices' content alone, so repeated assembly from
    the same indices, as every evaluation of a program does, reads them
    from the cache.

    Parameters
    ----------
    rows, cols : numpy.ndarray
        ``int64`` indices of shape ``(*index_batch, m)``.
    n_rows, n_cols : int
        The matrix dimensions.

    Returns
    -------
    tuple[SparsePattern, torch.Tensor]
        The pattern and, for every entry, its slot, of shape
        ``(*index_batch, m)``.
    """
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    cols = np.ascontiguousarray(cols, dtype=np.int64)
    digest = hashlib.blake2b(digest_size=20)
    digest.update(
        np.array([n_rows, n_cols, rows.ndim, *rows.shape], dtype=np.int64).tobytes()
    )
    digest.update(rows.tobytes())
    digest.update(cols.tobytes())
    key = digest.digest()
    hit = _COORDINATE_CACHE.get(key)
    if hit is not None:
        _COORDINATE_CACHE.move_to_end(key)
        return hit
    count = rows.shape[-1]
    coordinates = np.concatenate(
        [rows.reshape(-1, count), cols.reshape(-1, count)], axis=1
    )
    distinct, member = np.unique(coordinates, axis=0, return_inverse=True)
    pattern, slot = _assembly(
        distinct[:, :count].reshape(-1),
        distinct[:, count:].reshape(-1),
        n_rows,
        n_cols,
    )
    slots = slot.reshape(len(distinct), count)[
        torch.from_numpy(member.reshape(-1).astype(np.int64))
    ].reshape(*rows.shape)
    entry = (pattern, slots)
    _COORDINATE_CACHE[key] = entry
    if len(_COORDINATE_CACHE) > _COORDINATE_CACHE_SIZE:
        _COORDINATE_CACHE.popitem(last=False)
    return entry


_INDEX_CACHE: OrderedDict[tuple[int, str], tuple[np.ndarray, Tensor]] = OrderedDict()
_INDEX_CACHE_SIZE = 4096


def _index(array: np.ndarray, device: torch.device) -> Tensor:
    """A cached long tensor of an index array on a device.

    The index arrays of patterns and plans are immutable and live in the
    plan caches, so their tensors are converted once per device.

    Parameters
    ----------
    array : numpy.ndarray
        Integer indices.
    device : torch.device
        Target device.

    Returns
    -------
    torch.Tensor
        The indices as ``int64``.
    """
    key = (id(array), str(device))
    hit = _INDEX_CACHE.get(key)
    if hit is not None and hit[0] is array:
        _INDEX_CACHE.move_to_end(key)
        return hit[1]
    tensor = torch.from_numpy(np.array(array, dtype=np.int64, copy=True)).to(device)
    _INDEX_CACHE[key] = (array, tensor)
    if len(_INDEX_CACHE) > _INDEX_CACHE_SIZE:
        _INDEX_CACHE.popitem(last=False)
    return tensor


@lru_cache(maxsize=1024)
def _transpose_plan(pattern: SparsePattern) -> tuple[SparsePattern, np.ndarray]:
    """The transposed pattern and the source entry of each of its entries.

    Parameters
    ----------
    pattern : SparsePattern
        The pattern to transpose.

    Returns
    -------
    tuple[SparsePattern, numpy.ndarray]
        The transposed pattern and a gather index into the source values.
    """
    rows, cols = np.asarray(pattern.rows), np.asarray(pattern.cols)
    order = np.lexsort((rows, cols))
    transposed = SparsePattern(
        n_rows=pattern.n_cols, n_cols=pattern.n_rows, rows=cols[order], cols=rows[order]
    )
    return transposed, order.astype(np.int64)


@lru_cache(maxsize=1024)
def _union_plan(
    left: SparsePattern, right: SparsePattern
) -> tuple[SparsePattern, np.ndarray, np.ndarray]:
    """The union of two equal-shape patterns and where each operand lands.

    Parameters
    ----------
    left, right : SparsePattern
        Patterns of the same dimensions.

    Returns
    -------
    tuple[SparsePattern, numpy.ndarray, numpy.ndarray]
        The union pattern and the slot of every entry of each operand.

    Raises
    ------
    SparseStructureError
        If the dimensions differ.
    """
    if left.shape != right.shape:
        raise SparseStructureError(
            f"sparse sum of a {left.shape} and a {right.shape} matrix"
        )
    rows = np.concatenate([np.asarray(left.rows), np.asarray(right.rows)])
    cols = np.concatenate([np.asarray(left.cols), np.asarray(right.cols)])
    pattern, slot = _canonical(rows, cols, left.n_rows, left.n_cols)
    return pattern, slot[: left.nnz], slot[left.nnz :]


@lru_cache(maxsize=1024)
def _diagonal_pattern(n: int) -> SparsePattern:
    """The pattern of the diagonal of an ``n``-by-``n`` matrix.

    Parameters
    ----------
    n : int
        The dimension.

    Returns
    -------
    SparsePattern
        Entries ``(i, i)``.
    """
    index = np.arange(n, dtype=np.int64)
    return SparsePattern(n_rows=n, n_cols=n, rows=index, cols=index)


@lru_cache(maxsize=1024)
def _diagonal_entries(pattern: SparsePattern) -> tuple[np.ndarray, np.ndarray]:
    """The stored diagonal entries of a pattern.

    Parameters
    ----------
    pattern : SparsePattern
        The pattern.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Entry positions on the diagonal and their row indices.
    """
    rows, cols = np.asarray(pattern.rows), np.asarray(pattern.cols)
    positions = np.flatnonzero(rows == cols).astype(np.int64)
    return positions, rows[positions]


@lru_cache(maxsize=512)
def _product_plan(
    left: SparsePattern, right: SparsePattern
) -> tuple[SparsePattern, np.ndarray, np.ndarray, np.ndarray]:
    """The pattern of a sparse product and its multiply-accumulate triples.

    Parameters
    ----------
    left, right : SparsePattern
        Patterns of conforming dimensions.

    Returns
    -------
    tuple[SparsePattern, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The product pattern, and for every pair ``(i, k)``, ``(k, j)`` of
        stored entries the left position, the right position, and the
        output slot.

    Raises
    ------
    SparseStructureError
        If the inner dimensions differ.
    """
    if left.n_cols != right.n_rows:
        raise SparseStructureError(
            f"sparse product of a {left.shape} and a {right.shape} matrix"
        )
    right_rows = np.asarray(right.rows)
    starts = np.searchsorted(right_rows, np.arange(right.n_rows), side="left")
    stops = np.searchsorted(right_rows, np.arange(right.n_rows), side="right")
    left_cols = np.asarray(left.cols)
    counts = stops[left_cols] - starts[left_cols]
    left_positions = np.repeat(np.arange(left.nnz, dtype=np.int64), counts)
    offsets = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    right_positions = np.repeat(starts[left_cols], counts) + offsets
    rows = np.asarray(left.rows)[left_positions]
    cols = np.asarray(right.cols)[right_positions]
    pattern, slot = _canonical(rows, cols, left.n_rows, right.n_cols)
    return pattern, left_positions, right_positions.astype(np.int64), slot


@lru_cache(maxsize=512)
def _kron_plan(
    left: SparsePattern, right: SparsePattern
) -> tuple[SparsePattern, np.ndarray]:
    """The Kronecker-product pattern and the order of the outer products.

    Parameters
    ----------
    left, right : SparsePattern
        Any two patterns.

    Returns
    -------
    tuple[SparsePattern, numpy.ndarray]
        The product pattern and, for each of its entries, the flat position
        in the ``(nnz_left, nnz_right)`` outer product of values.
    """
    rows = (
        np.asarray(left.rows)[:, None] * right.n_rows + np.asarray(right.rows)[None, :]
    ).reshape(-1)
    cols = (
        np.asarray(left.cols)[:, None] * right.n_cols + np.asarray(right.cols)[None, :]
    ).reshape(-1)
    n_rows, n_cols = left.n_rows * right.n_rows, left.n_cols * right.n_cols
    keys = rows * max(n_cols, 1) + cols
    order = np.argsort(keys, kind="stable")
    pattern = SparsePattern(
        n_rows=n_rows, n_cols=n_cols, rows=rows[order], cols=cols[order]
    )
    return pattern, order.astype(np.int64)


@lru_cache(maxsize=512)
def _restriction_plan(
    pattern: SparsePattern, keep: tuple[int, ...]
) -> tuple[SparsePattern, np.ndarray]:
    """The principal submatrix pattern on the kept indices of a square pattern.

    Parameters
    ----------
    pattern : SparsePattern
        A square pattern.
    keep : tuple[int, ...]
        The kept indices, strictly increasing.

    Returns
    -------
    tuple[SparsePattern, numpy.ndarray]
        The submatrix pattern (renumbered) and the source entry of each of
        its entries.
    """
    n = pattern.n_rows
    renumber = np.full(n, -1, dtype=np.int64)
    kept = np.asarray(keep, dtype=np.int64)
    renumber[kept] = np.arange(kept.size, dtype=np.int64)
    rows = renumber[np.asarray(pattern.rows)]
    cols = renumber[np.asarray(pattern.cols)]
    inside = np.flatnonzero((rows >= 0) & (cols >= 0)).astype(np.int64)
    sub = SparsePattern(
        n_rows=kept.size, n_cols=kept.size, rows=rows[inside], cols=cols[inside]
    )
    return sub, inside


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def _static_indices(indices: Tensor | np.ndarray, name: str) -> np.ndarray:
    """Read static integer indices.

    Parameters
    ----------
    indices : torch.Tensor or numpy.ndarray
        Indices of shape ``(*batch, m)``: integers, or floating values that
        are whole numbers, the form integer data takes in a program.
    name : str
        The argument name, for diagnostics.

    Returns
    -------
    numpy.ndarray
        The indices as ``int64`` of shape ``(*batch, m)``.

    Raises
    ------
    TypeError
        If the indices are neither integers nor whole floating values, or
        have no index axis.
    """
    array = (
        indices.detach().cpu().numpy()
        if isinstance(indices, Tensor)
        else np.asarray(indices)
    )
    if array.ndim < 1:
        raise TypeError(f"sparse {name} indices need an index axis")
    if np.issubdtype(array.dtype, np.floating):
        if not np.all(np.isfinite(array)) or np.any(array != np.round(array)):
            raise TypeError(f"sparse {name} indices must be whole numbers")
    elif not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"sparse {name} indices must be integers, got {array.dtype}")
    return array.astype(np.int64)


_TENSOR_COORDINATES: OrderedDict[
    tuple[int, int, int, int],
    tuple[Tensor, int, Tensor, int, SparsePattern, Tensor],
] = OrderedDict()
_TENSOR_COORDINATES_SIZE = 256


def _tensor_coordinates(
    rows: Tensor | np.ndarray, cols: Tensor | np.ndarray, n_rows: int, n_cols: int
) -> tuple[SparsePattern, Tensor]:
    """The pattern and entry slots of coordinate indices, read once per tensor.

    Index tensors are keyed by identity and version, so the same unmodified
    tensors, as a program passes at every evaluation, skip the conversion,
    the checks and the content hash of :func:`_coordinate_assembly`. The
    cache holds the tensors, so an identity cannot be reused while its entry
    lives. Arrays have no version and always take the content path.

    Parameters
    ----------
    rows, cols : torch.Tensor or numpy.ndarray
        Indices of shape ``(*index_batch, m)``.
    n_rows, n_cols : int
        The matrix dimensions.

    Returns
    -------
    tuple[SparsePattern, torch.Tensor]
        The pattern and, for every entry, its slot, of shape
        ``(*index_batch, m)``.

    Raises
    ------
    SparseStructureError
        If the row and column indices differ in shape or an index is out of
        range.
    TypeError
        If the indices are neither integers nor whole floating values, or
        have no index axis.
    """
    if isinstance(rows, Tensor) and isinstance(cols, Tensor):
        key = (id(rows), id(cols), n_rows, n_cols)
        hit = _TENSOR_COORDINATES.get(key)
        if (
            hit is not None
            and hit[0] is rows
            and hit[1] == rows._version
            and hit[2] is cols
            and hit[3] == cols._version
        ):
            _TENSOR_COORDINATES.move_to_end(key)
            return hit[4], hit[5]
    row_array = _static_indices(rows, "row")
    col_array = _static_indices(cols, "column")
    if row_array.shape != col_array.shape:
        raise SparseStructureError(
            f"sparse row indices of shape {row_array.shape} and column indices "
            f"of shape {col_array.shape}"
        )
    pattern, slot = _coordinate_assembly(row_array, col_array, n_rows, n_cols)
    if isinstance(rows, Tensor) and isinstance(cols, Tensor):
        _TENSOR_COORDINATES[(id(rows), id(cols), n_rows, n_cols)] = (
            rows,
            rows._version,
            cols,
            cols._version,
            pattern,
            slot,
        )
        if len(_TENSOR_COORDINATES) > _TENSOR_COORDINATES_SIZE:
            _TENSOR_COORDINATES.popitem(last=False)
    return pattern, slot


def sparse_coo(
    rows: Tensor | np.ndarray,
    cols: Tensor | np.ndarray,
    values: Tensor,
    n_rows: int,
    n_cols: int,
) -> SparseMatrix:
    """Assemble a sparse matrix from coordinate triples, summing repeats.

    Coordinates may differ across a batch. The pattern is then the union of
    every member's positions, and each member stores an explicit zero where
    it has no entry; the matrices are unchanged by those zeros.

    Parameters
    ----------
    rows, cols : torch.Tensor or numpy.ndarray
        Integer indices of shape ``(m,)`` or ``(*index_batch, m)``. They are
        static data: the pattern is computed from their content and cached.
    values : torch.Tensor
        Floating values of shape ``(*batch, m)``, broadcastable with the
        indices' batch axes.
    n_rows, n_cols : int
        The matrix dimensions.

    Returns
    -------
    SparseMatrix
        The matrix whose stored entries are the distinct positions, each
        holding the sum of the values given there.

    Raises
    ------
    SparseStructureError
        If the index and value lengths differ or an index is out of range.
    """
    pattern, slot = _tensor_coordinates(rows, cols, n_rows, n_cols)
    count = slot.shape[-1]
    if values.dim() < 1 or values.shape[-1] != count:
        raise SparseStructureError(
            f"sparse construction has {count} positions and values of "
            f"shape {tuple(values.shape)}"
        )
    index_batch = slot.shape[:-1]
    slot = slot.to(values.device)
    if slot.ndim == values.ndim == 1:
        assembled = values.new_zeros((pattern.nnz,)).scatter_add(0, slot, values)
        return SparseMatrix(pattern=pattern, values=assembled)
    batch = torch.broadcast_shapes(index_batch, values.shape[:-1])
    slot = slot.reshape(*index_batch, count).expand(*batch, count)
    assembled = values.new_zeros((*batch, pattern.nnz)).scatter_add(
        -1, slot, values.expand(*batch, count)
    )
    return SparseMatrix(pattern=pattern, values=assembled)


def sparse_from_dense(dense: Tensor, pattern: SparsePattern) -> SparseMatrix:
    """Read the entries of dense matrices at a given pattern.

    Parameters
    ----------
    dense : torch.Tensor
        Matrices of shape ``(*batch, n_rows, n_cols)``.
    pattern : SparsePattern
        The positions to keep; entries elsewhere are dropped.

    Returns
    -------
    SparseMatrix
        The matrix at the pattern.

    Raises
    ------
    SparseStructureError
        If the dense shape differs from the pattern's.
    """
    if tuple(dense.shape[-2:]) != pattern.shape:
        raise SparseStructureError(
            f"dense matrix of shape {tuple(dense.shape[-2:])} read at a "
            f"{pattern.shape} pattern"
        )
    flat = dense.reshape(*dense.shape[:-2], -1)
    return SparseMatrix(
        pattern=pattern, values=flat[..., _index(pattern.keys(), dense.device)]
    )


def identity(
    n: int, *, dtype: torch.dtype | None = None, device: torch.device | None = None
) -> SparseMatrix:
    """The ``n``-by-``n`` identity.

    Parameters
    ----------
    n : int
        The dimension.
    dtype : torch.dtype or None
        Value dtype, the default floating dtype when None.
    device : torch.device or None
        Value device, the default device when None.

    Returns
    -------
    SparseMatrix
        The identity with ``n`` stored entries.
    """
    return SparseMatrix(
        pattern=_diagonal_pattern(n),
        values=torch.ones(n, dtype=dtype or torch.get_default_dtype(), device=device),
    )


def diagonal_matrix(diagonal: Tensor) -> SparseMatrix:
    """The diagonal matrix with the given diagonal.

    Parameters
    ----------
    diagonal : torch.Tensor
        Diagonals of shape ``(*batch, n)``.

    Returns
    -------
    SparseMatrix
        The diagonal matrices.
    """
    return SparseMatrix(pattern=_diagonal_pattern(diagonal.shape[-1]), values=diagonal)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def to_dense(matrix: SparseMatrix) -> Tensor:
    """The dense matrices of a sparse matrix.

    Parameters
    ----------
    matrix : SparseMatrix
        The sparse matrix.

    Returns
    -------
    torch.Tensor
        Dense matrices of shape ``(*batch, n_rows, n_cols)``.
    """
    values = matrix.values
    n_rows, n_cols = matrix.shape
    keys = _index(matrix.pattern.keys(), values.device)
    flat = values.new_zeros((*values.shape[:-1], n_rows * n_cols)).index_add(
        -1, keys, values
    )
    return flat.reshape(*values.shape[:-1], n_rows, n_cols)


def matvec(matrix: SparseMatrix, vector: Tensor) -> Tensor:
    """Multiply a sparse matrix by vectors.

    Parameters
    ----------
    matrix : SparseMatrix
        Matrices of shape ``(n_rows, n_cols)`` with batch ``B1``.
    vector : torch.Tensor
        Vectors of shape ``(*B2, n_cols)``; ``B1`` and ``B2`` broadcast.

    Returns
    -------
    torch.Tensor
        Products of shape ``(*broadcast(B1, B2), n_rows)``.

    Raises
    ------
    SparseStructureError
        If the vector length differs from the column count.
    """
    n_rows, n_cols = matrix.shape
    if vector.dim() < 1 or vector.shape[-1] != n_cols:
        raise SparseStructureError(
            f"sparse product of a {matrix.shape} matrix with a vector of length "
            f"{vector.shape[-1] if vector.dim() else 'none'}"
        )
    device = matrix.values.device
    rows = _index(matrix.pattern.rows, device)
    cols = _index(matrix.pattern.cols, device)
    products = matrix.values * vector[..., cols]
    return products.new_zeros((*products.shape[:-1], n_rows)).index_add(
        -1, rows, products
    )


def matmul(matrix: SparseMatrix, dense: Tensor) -> Tensor:
    """Multiply a sparse matrix by dense matrices.

    Parameters
    ----------
    matrix : SparseMatrix
        Matrices of shape ``(n_rows, n_cols)`` with batch ``B1``.
    dense : torch.Tensor
        Matrices of shape ``(*B2, n_cols, k)``; ``B1`` and ``B2`` broadcast.

    Returns
    -------
    torch.Tensor
        Products of shape ``(*broadcast(B1, B2), n_rows, k)``.

    Raises
    ------
    SparseStructureError
        If the inner dimensions differ.
    """
    n_rows, n_cols = matrix.shape
    if dense.dim() < 2 or dense.shape[-2] != n_cols:
        raise SparseStructureError(
            f"sparse product of a {matrix.shape} matrix with a dense "
            f"{tuple(dense.shape[-2:])} matrix"
        )
    device = matrix.values.device
    rows = _index(matrix.pattern.rows, device)
    cols = _index(matrix.pattern.cols, device)
    products = matrix.values[..., :, None] * dense[..., cols, :]
    return products.new_zeros(
        (*products.shape[:-2], n_rows, dense.shape[-1])
    ).index_add(-2, rows, products)


def quadratic_form(matrix: SparseMatrix, vector: Tensor) -> Tensor:
    """The quadratic form ``x^T A x`` of square sparse matrices.

    Parameters
    ----------
    matrix : SparseMatrix
        Square matrices.
    vector : torch.Tensor
        Vectors of shape ``(*batch, n)``.

    Returns
    -------
    torch.Tensor
        Forms of the broadcast batch shape.
    """
    device = matrix.values.device
    rows = _index(matrix.pattern.rows, device)
    cols = _index(matrix.pattern.cols, device)
    return (matrix.values * vector[..., rows] * vector[..., cols]).sum(-1)


def transpose(matrix: SparseMatrix) -> SparseMatrix:
    """The transpose of a sparse matrix.

    Parameters
    ----------
    matrix : SparseMatrix
        The matrix.

    Returns
    -------
    SparseMatrix
        Its transpose, in canonical order.
    """
    pattern, order = _transpose_plan(matrix.pattern)
    return SparseMatrix(
        pattern=pattern, values=matrix.values[..., _index(order, matrix.values.device)]
    )


def _broadcast_values(left: Tensor, right: Tensor) -> tuple[Tensor, Tensor]:
    """Broadcast the batch axes of two value tensors.

    Parameters
    ----------
    left, right : torch.Tensor
        Value tensors with their own trailing entry axes.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Both expanded to the common batch shape.
    """
    batch = torch.broadcast_shapes(left.shape[:-1], right.shape[:-1])
    return (
        left.expand(*batch, left.shape[-1]),
        right.expand(*batch, right.shape[-1]),
    )


def add(left: SparseMatrix, right: SparseMatrix) -> SparseMatrix:
    """The sum of two sparse matrices of the same shape.

    Parameters
    ----------
    left, right : SparseMatrix
        The summands; their batch axes broadcast.

    Returns
    -------
    SparseMatrix
        The sum on the union of the two patterns.
    """
    pattern, left_slot, right_slot = _union_plan(left.pattern, right.pattern)
    a, b = _broadcast_values(left.values, right.values)
    device = a.device
    total = a.new_zeros((*a.shape[:-1], pattern.nnz))
    total = total.index_add(-1, _index(left_slot, device), a)
    total = total.index_add(-1, _index(right_slot, device), b)
    return SparseMatrix(pattern=pattern, values=total)


def scale(matrix: SparseMatrix, factor: Tensor | float) -> SparseMatrix:
    """A sparse matrix times a scalar per batch member.

    Parameters
    ----------
    matrix : SparseMatrix
        The matrix.
    factor : torch.Tensor or float
        A scalar, or a tensor broadcasting over the batch axes.

    Returns
    -------
    SparseMatrix
        The scaled matrix on the same pattern.
    """
    factor = torch.as_tensor(
        factor, dtype=matrix.values.dtype, device=matrix.values.device
    )
    return matrix.with_values(matrix.values * factor[..., None])


def diagonal(matrix: SparseMatrix) -> Tensor:
    """The diagonal of square sparse matrices.

    Parameters
    ----------
    matrix : SparseMatrix
        Square matrices.

    Returns
    -------
    torch.Tensor
        Diagonals of shape ``(*batch, n)``, zero where nothing is stored.

    Raises
    ------
    SparseStructureError
        If the matrix is not square.
    """
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        raise SparseStructureError(f"diagonal of a non-square {matrix.shape} matrix")
    positions, rows = _diagonal_entries(matrix.pattern)
    device = matrix.values.device
    values = matrix.values[..., _index(positions, device)]
    return values.new_zeros((*values.shape[:-1], n_rows)).index_add(
        -1, _index(rows, device), values
    )


def add_diagonal(matrix: SparseMatrix, diagonal_values: Tensor | float) -> SparseMatrix:
    """Add a diagonal to square sparse matrices.

    Parameters
    ----------
    matrix : SparseMatrix
        Square matrices.
    diagonal_values : torch.Tensor or float
        A scalar or diagonals of shape ``(*batch, n)``.

    Returns
    -------
    SparseMatrix
        The sum on the union of the pattern and the diagonal.

    Raises
    ------
    SparseStructureError
        If the matrix is not square.
    """
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        raise SparseStructureError(
            f"diagonal added to a non-square {matrix.shape} matrix"
        )
    values = torch.as_tensor(
        diagonal_values, dtype=matrix.values.dtype, device=matrix.values.device
    )
    if values.dim() == 0:
        values = values.expand(n_rows)
    return add(matrix, diagonal_matrix(values))


def sparse_product(left: SparseMatrix, right: SparseMatrix) -> SparseMatrix:
    """The product of two sparse matrices, itself sparse.

    Parameters
    ----------
    left, right : SparseMatrix
        Conforming matrices; their batch axes broadcast.

    Returns
    -------
    SparseMatrix
        The product on the symbolic product pattern.
    """
    pattern, left_positions, right_positions, slot = _product_plan(
        left.pattern, right.pattern
    )
    device = left.values.device
    batch = torch.broadcast_shapes(left.values.shape[:-1], right.values.shape[:-1])
    products = (
        left.values[..., _index(left_positions, device)]
        * right.values[..., _index(right_positions, device)]
    )
    products = products.expand(*batch, products.shape[-1])
    total = products.new_zeros((*batch, pattern.nnz)).index_add(
        -1, _index(slot, device), products
    )
    return SparseMatrix(pattern=pattern, values=total)


def kron(left: SparseMatrix, right: SparseMatrix) -> SparseMatrix:
    """The Kronecker product of two sparse matrices.

    Parameters
    ----------
    left, right : SparseMatrix
        Any two matrices; their batch axes broadcast.

    Returns
    -------
    SparseMatrix
        ``left ⊗ right``, of shape ``(m p, n q)`` for ``(m, n)`` and
        ``(p, q)`` operands; row ``i p + k`` and column ``j q + l`` hold
        ``left[i, j] right[k, l]``.
    """
    pattern, order = _kron_plan(left.pattern, right.pattern)
    outer = left.values[..., :, None] * right.values[..., None, :]
    flat = outer.reshape(*outer.shape[:-2], -1)
    return SparseMatrix(pattern=pattern, values=flat[..., _index(order, flat.device)])


def kron_sum(left: SparseMatrix, right: SparseMatrix) -> SparseMatrix:
    """The Kronecker sum ``A ⊕ B = A ⊗ I + I ⊗ B`` of square matrices.

    Parameters
    ----------
    left, right : SparseMatrix
        Square matrices of orders ``m`` and ``p``.

    Returns
    -------
    SparseMatrix
        The Kronecker sum of order ``m p``.

    Raises
    ------
    SparseStructureError
        If an operand is not square.
    """
    for operand in (left, right):
        if operand.shape[0] != operand.shape[1]:
            raise SparseStructureError(
                f"Kronecker sum of a non-square {operand.shape} matrix"
            )
    dtype = torch.promote_types(left.values.dtype, right.values.dtype)
    device = left.values.device
    return add(
        kron(left, identity(right.shape[0], dtype=dtype, device=device)),
        kron(identity(left.shape[0], dtype=dtype, device=device), right),
    )


def principal_submatrix(matrix: SparseMatrix, keep: tuple[int, ...]) -> SparseMatrix:
    """The principal submatrix of square sparse matrices on kept indices.

    Parameters
    ----------
    matrix : SparseMatrix
        Square matrices.
    keep : tuple[int, ...]
        Strictly increasing indices to keep.

    Returns
    -------
    SparseMatrix
        The submatrix, renumbered ``0 .. len(keep) - 1``.

    Raises
    ------
    SparseStructureError
        If the matrix is not square or the indices are not strictly
        increasing and in range.
    """
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        raise SparseStructureError(f"principal submatrix of a {matrix.shape} matrix")
    if any(b <= a for a, b in zip(keep, keep[1:])) or (
        keep and (keep[0] < 0 or keep[-1] >= n_rows)
    ):
        raise SparseStructureError(
            "principal submatrix indices must be strictly increasing and in range"
        )
    pattern, inside = _restriction_plan(matrix.pattern, tuple(keep))
    return SparseMatrix(
        pattern=pattern, values=matrix.values[..., _index(inside, matrix.values.device)]
    )


# ---------------------------------------------------------------------------
# Structured constructors
# ---------------------------------------------------------------------------


def laplacian(adjacency: SparseMatrix) -> SparseMatrix:
    """The graph Laplacian ``D - W`` of a weighted adjacency.

    Parameters
    ----------
    adjacency : SparseMatrix
        Square weights ``W``; ``D`` is the diagonal of its row sums.

    Returns
    -------
    SparseMatrix
        ``D - W``, whose rows sum to zero.

    Raises
    ------
    SparseStructureError
        If the adjacency is not square.
    """
    n_rows, n_cols = adjacency.shape
    if n_rows != n_cols:
        raise SparseStructureError(
            f"Laplacian of a non-square {adjacency.shape} matrix"
        )
    device = adjacency.values.device
    degree = adjacency.values.new_zeros(
        (*adjacency.values.shape[:-1], n_rows)
    ).index_add(-1, _index(adjacency.pattern.rows, device), adjacency.values)
    return add_diagonal(scale(adjacency, -1.0), degree)


def difference_operator(
    n: int, order: int, *, dtype: torch.dtype | None = None
) -> SparseMatrix:
    """The ``order``-th forward difference operator on ``n`` points.

    Row ``i`` of the ``(n - order)``-by-``n`` result holds
    ``(-1)^(order - j) binom(order, j)`` at column ``i + j``, so that
    ``(D x)_i`` is the ``order``-th difference of ``x`` starting at ``i``.
    Its Gram matrix ``D^T D`` is the random-walk precision of that order,
    whose null space is the polynomials of degree below ``order``.

    Parameters
    ----------
    n : int
        The number of points.
    order : int
        The difference order, at least one and below ``n``.
    dtype : torch.dtype or None
        Value dtype, the default floating dtype when None.

    Returns
    -------
    SparseMatrix
        The difference operator.

    Raises
    ------
    ValueError
        If the order is not in ``1 .. n - 1``.
    """
    if order < 1 or order >= n:
        raise ValueError(f"difference order must be in 1 .. {n - 1}, got {order}")
    stencil = np.array(
        [(-1) ** (order - j) * math.comb(order, j) for j in range(order + 1)],
        dtype=np.float64,
    )
    count = n - order
    rows = np.repeat(np.arange(count, dtype=np.int64), order + 1)
    cols = (np.arange(count, dtype=np.int64)[:, None] + np.arange(order + 1)).reshape(
        -1
    )
    pattern = SparsePattern(n_rows=count, n_cols=n, rows=rows, cols=cols)
    values = torch.as_tensor(
        np.tile(stencil, count), dtype=dtype or torch.get_default_dtype()
    )
    return SparseMatrix(pattern=pattern, values=values)


def random_walk_precision(
    n: int, order: int, *, dtype: torch.dtype | None = None
) -> SparseMatrix:
    """The structure matrix ``D_k^T D_k`` of a random walk of order ``k``.

    Parameters
    ----------
    n : int
        The number of points.
    order : int
        The walk order (one for RW1, two for RW2).
    dtype : torch.dtype or None
        Value dtype.

    Returns
    -------
    SparseMatrix
        The banded structure matrix of bandwidth ``order``.
    """
    difference = difference_operator(n, order, dtype=dtype)
    return sparse_product(transpose(difference), difference)


def polynomial_null_space(
    n: int, order: int, *, dtype: torch.dtype | None = None
) -> Tensor:
    """An orthonormal basis of the polynomials of degree below ``order``.

    This is the null space of the random-walk structure matrix of that
    order on ``n`` equally spaced points.

    Parameters
    ----------
    n : int
        The number of points.
    order : int
        The number of basis vectors.
    dtype : torch.dtype or None
        Result dtype.

    Returns
    -------
    torch.Tensor
        A ``(n, order)`` matrix with orthonormal columns.
    """
    grid = np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)
    vandermonde = np.stack([grid**power for power in range(order)], axis=1)
    basis, _ = np.linalg.qr(vandermonde)
    return torch.as_tensor(basis, dtype=dtype or torch.get_default_dtype())


def component_null_space(
    adjacency: SparsePattern, *, dtype: torch.dtype | None = None
) -> Tensor:
    """An orthonormal basis of the null space of a connected-graph Laplacian.

    The null space of ``D - W`` for positive weights is spanned by the
    indicators of the connected components of the graph.

    Parameters
    ----------
    adjacency : SparsePattern
        The pattern of a square adjacency.
    dtype : torch.dtype or None
        Result dtype.

    Returns
    -------
    torch.Tensor
        A ``(n, components)`` matrix whose column ``c`` is the normalized
        indicator of component ``c``.
    """
    count, labels = scipy_sparse.csgraph.connected_components(
        adjacency.to_scipy(), directed=False
    )
    basis = np.zeros((adjacency.n_rows, count))
    basis[np.arange(adjacency.n_rows), labels] = 1.0
    basis /= np.sqrt(basis.sum(axis=0, keepdims=True))
    return torch.as_tensor(basis, dtype=dtype or torch.get_default_dtype())


__all__ = [
    "SparseMatrix",
    "SparsePattern",
    "SparseStructureError",
    "add",
    "add_diagonal",
    "component_null_space",
    "diagonal",
    "diagonal_matrix",
    "difference_operator",
    "identity",
    "kron",
    "kron_sum",
    "laplacian",
    "matmul",
    "matvec",
    "polynomial_null_space",
    "principal_submatrix",
    "quadratic_form",
    "random_walk_precision",
    "scale",
    "sparse_coo",
    "sparse_from_dense",
    "sparse_product",
    "to_dense",
    "transpose",
]
