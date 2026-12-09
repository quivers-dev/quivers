"""Recognize dense runtime operands for checked tensor operations."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from quivers._positions import depends_on_position
from quivers.core.exact import RationalTensor
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.numbers import static_shape
from quivers.qiec.terms import (
    Comprehension,
    Gather,
    Local,
    Reduction,
    ReductionOperator,
    Var,
)
from quivers.qiec.types import INT, REAL


def dense_floating_tensor(value: object, shape: tuple[int, ...]) -> torch.Tensor | None:
    """Select a dense floating-point tensor of the required shape.

    Parameters
    ----------
    value : object
        The value bound to an operand variable.
    shape : tuple[int, ...]
        The concrete extents of the checked operand type.

    Returns
    -------
    torch.Tensor or None
        The tensor if it can participate in a dense Torch operation.
    """
    if (
        isinstance(value, torch.Tensor)
        and not isinstance(value, RationalTensor)
        and not value.is_nested
        and value.layout == torch.strided
        and value.is_floating_point()
        and tuple(value.shape) == shape
    ):
        return value
    return None


def dense_row_reduction_operand(
    term: Comprehension, environment: Mapping[Local, object]
) -> tuple[ReductionOperator, torch.Tensor] | None:
    """Find the runtime operand of a last-axis matrix reduction.

    Parameters
    ----------
    term : Comprehension
        The checked term considered for an axis reduction.
    environment : Mapping[Local, object]
        Bindings of the checked locals.

    Returns
    -------
    tuple of (ReductionOperator, torch.Tensor) or None
        The operator and its dense real matrix if the checked tabulation
        reads the entire leading axis in order and both axes are nonempty.
    """
    body = term.body
    if not isinstance(body, Reduction) or body.operator == "projective_tree_partition":
        return None
    row = body.value
    if (
        not isinstance(row, Gather)
        or not isinstance(row.index, Var)
        or row.index.local != term.binder
        or not isinstance(row.value, Var)
    ):
        return None
    local = row.value.local
    split = tensor_shape(local.type)
    if (
        split is None
        or split[0] != REAL
        or len(split[1]) != 2
        or split[1][0] != term.extent
    ):
        return None
    shape = static_shape(local.type)
    if shape is None or 0 in shape:
        return None
    matrix = dense_floating_tensor(environment.get(local), shape)
    if matrix is None:
        return None
    return body.operator, matrix


def dense_row_gather_operands(
    term: Comprehension, environment: Mapping[Local, object]
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Find the bound operands of ``for i. matrix[i, columns[i]]``.

    Parameters
    ----------
    term : Comprehension
        A checked tabulation of matrix entries.
    environment : Mapping[Local, object]
        Bindings of the checked locals.

    Returns
    -------
    tuple of (torch.Tensor, torch.Tensor) or None
        The dense real matrix and integer column vector when the tabulation
        reads the entire leading axis of both operands in order and its
        column bounds can be checked immediately.
    """
    entry = term.body
    if not isinstance(entry, Gather):
        return None
    row, column = entry.value, entry.index
    if (
        not isinstance(row, Gather)
        or not isinstance(column, Gather)
        or not isinstance(row.value, Var)
        or not isinstance(column.value, Var)
        or not isinstance(row.index, Var)
        or not isinstance(column.index, Var)
        or row.index.local != term.binder
        or column.index.local != term.binder
    ):
        return None
    source = row.value.local
    indices = column.value.local
    source_type = tensor_shape(source.type)
    if (
        source_type is None
        or source_type[0] != REAL
        or len(source_type[1]) != 2
        or source_type[1][0] != term.extent
        or tensor_shape(indices.type) != (INT, (term.extent,))
    ):
        return None
    shape = static_shape(source.type)
    if shape is None or 0 in shape:
        return None
    matrix = dense_floating_tensor(environment.get(source), shape)
    columns = environment.get(indices)
    if (
        matrix is None
        or not isinstance(columns, torch.Tensor)
        or columns.is_nested
        or columns.layout != torch.strided
        or columns.dtype != torch.int64
        or columns.device != matrix.device
        or tuple(columns.shape) != (shape[0],)
        # Position-dependent errors are deferred. Torch gather rejects
        # negative indices immediately, unlike the scalar indexing path.
        or depends_on_position(columns)
    ):
        return None
    return matrix, columns
