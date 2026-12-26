"""Recognize dense runtime operands for checked tensor operations."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import cast

import torch

from quivers._positions import depends_on_position
from quivers.core.exact import RationalTensor
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.numbers import static_shape
from quivers.qiec.terms import (
    Comprehension,
    Gather,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Reduction,
    ReductionOperator,
    TensorKernel,
    TensorValue,
    Value,
    Var,
)
from quivers.qiec.types import COMPLEX, INT, REAL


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


def _tabulation(term: Comprehension) -> tuple[list[Comprehension], Value]:
    """Unpack nested comprehensions.

    Parameters
    ----------
    term : Comprehension
        The outermost comprehension.

    Returns
    -------
    tuple of (list of Comprehension, Value)
        The axes in order and the innermost body.
    """
    axes = [term]
    body = term.body
    while isinstance(body, Comprehension):
        axes.append(body)
        body = body.body
    return axes, body


def _gather_chain(value: Value) -> tuple[Value, tuple[Value, ...]]:
    """Unpack successive gathers.

    Parameters
    ----------
    value : Value
        The term being inspected.

    Returns
    -------
    tuple of (Value, tuple of Value)
        The source and the indices in source-axis order.
    """
    indices = []
    while isinstance(value, Gather):
        indices.append(value.index)
        value = value.value
    return value, tuple(reversed(indices))


@lru_cache(maxsize=256)
def _slice_operands(
    term: Comprehension | TensorValue,
) -> tuple[Local, tuple[int, ...], int, int] | None:
    """Find a contiguous interval across full leading axes.

    Parameters
    ----------
    term : Comprehension or TensorValue
        A checked tensor assembly that may be a literal slice.

    Returns
    -------
    tuple or None
        The bound source, its shape, and the interval's start and length.
    """
    axes, body = _tabulation(term) if isinstance(term, Comprehension) else ([], term)
    if not isinstance(body, TensorValue) or not body.items:
        return None
    head = body.items[0]
    if not isinstance(head, Gather) or not isinstance(head.index, LiteralValue):
        return None
    source, indices = _gather_chain(head.value)
    if not isinstance(source, Var) or indices != tuple(
        Var(local=axis.binder) for axis in axes
    ):
        return None
    split = tensor_shape(source.local.type)
    shape = static_shape(source.local.type)
    if (
        split is None
        or split[0] not in (REAL, COMPLEX)
        or split[1][:-1] != tuple(axis.extent for axis in axes)
        or shape is None
        or not shape
        or 0 in shape
    ):
        return None
    start = head.index.value
    length = len(body.items)
    if type(start) is not int or not 0 <= start <= shape[-1] - length:
        return None
    if any(
        not isinstance(item, Gather)
        or item.value != head.value
        or not isinstance(item.index, LiteralValue)
        or item.index.type != INT
        or type(item.index.value) is not int
        or item.index.value != start + offset
        for offset, item in enumerate(body.items)
    ):
        return None
    return source.local, shape, start, length


def dense_rdft_slice(
    source: Local,
    kernel: TensorKernel,
    body: Comprehension | TensorValue,
    environment: Mapping[Local, object],
) -> torch.Tensor | None:
    """Read a band only when the whole body is a slice of this binding.

    A single variable operand is already evaluated. All other expressions
    retain ordinary kernel evaluation, including its diagnostics.

    Parameters
    ----------
    source : Local
        The local bound to the transform.
    kernel : TensorKernel
        The checked application that computes the transform.
    body : Comprehension or TensorValue
        The expression that selects frequencies from the transform.
    environment : Mapping[Local, object]
        Values in scope before the binding.

    Returns
    -------
    torch.Tensor or None
        The selected frequencies, or None to evaluate the binding as usual.
    """
    from quivers.core import signal

    if signal._RFFT_SCRATCH is None or kernel.kernel != "rdft":
        return None
    operand = kernel.arguments[0]
    if not isinstance(operand, Var):
        return None
    value = environment.get(operand.local)
    if type(value) is not torch.Tensor or value.ndim < 2 or value.is_nested:
        return None
    options = {option.name: option.value for option in kernel.options}
    if options.get("axis") != -1:
        return None
    size, norm = options["n"], options["norm"]
    if type(size) is not int or norm not in ("backward", "forward", "ortho"):
        return None
    width = size or value.size(-1)
    operands = _slice_operands(body)
    if operands is None:
        return None
    local, shape, start, length = operands
    if local != source or shape != (*value.shape[:-1], width // 2 + 1):
        return None
    return signal._rdft_band(value, width, cast("signal.Norm", norm), start, length)


def dense_slice(
    term: Comprehension | TensorValue, environment: Mapping[Local, object]
) -> torch.Tensor | None:
    """Read a checked literal slice with one differentiable selection.

    Parameters
    ----------
    term : Comprehension or TensorValue
        The checked tensor assembly.
    environment : Mapping[Local, object]
        Bindings of the checked locals.

    Returns
    -------
    torch.Tensor or None
        A dense copy of the selected entries, or None for scalar evaluation.
    """
    operands = _slice_operands(term)
    if operands is None:
        return None
    source, shape, start, length = operands
    tensor = environment.get(source)
    if (
        isinstance(tensor, torch.Tensor)
        and not isinstance(tensor, RationalTensor)
        and not tensor.is_nested
        and tensor.layout == torch.strided
        and (tensor.is_floating_point() or tensor.is_complex())
        and tuple(tensor.shape) == shape
    ):
        try:
            return tensor.narrow(-1, start, length).clone(
                memory_format=torch.contiguous_format
            )
        except NotImplementedError:
            pass
    return None


_ARITHMETIC = frozenset(
    {
        "add_real",
        "sub_real",
        "mul_real",
        "div_real",
        "neg_real",
        "min_real",
        "max_real",
        "exp",
        "log",
        "sqrt",
        "abs_real",
    }
)


def _bound_arithmetic(value: Value, binders: set[Local]) -> bool:
    """Check whether a real expression can be evaluated outside a loop.

    Parameters
    ----------
    value : Value
        The candidate expression.
    binders : set of Local
        Locals bound by the comprehension.

    Returns
    -------
    bool
        Whether the expression uses only bound inputs and known arithmetic.
    """
    if isinstance(value, Var):
        return value.local not in binders
    if isinstance(value, LiteralValue):
        return True
    return (
        isinstance(value, PrimitiveApplication)
        and value.name in _ARITHMETIC
        and all(_bound_arithmetic(argument, binders) for argument in value.arguments)
    )


@lru_cache(maxsize=256)
def dense_axis_reduction(
    term: Comprehension,
) -> tuple[ReductionOperator, Value, tuple[int, ...]] | None:
    """Find a bound dense operand of a checked last-axis reduction.

    Parameters
    ----------
    term : Comprehension
        The checked term considered for an axis reduction.
    Returns
    -------
    tuple of (ReductionOperator, Value, tuple[int, ...]) or None
        The operator, bound real expression and full expected shape.
    """
    axes, body = _tabulation(term)
    if not isinstance(body, Reduction) or body.operator == "projective_tree_partition":
        return None
    row = body.value
    if not isinstance(row, Gather):
        return None
    split = tensor_shape(row.result_type)
    source, indices = _gather_chain(row)
    binders = tuple(axis.binder for axis in axes)
    if (
        split is None
        or split[0] != REAL
        or len(split[1]) != 1
        or indices != tuple(Var(local=binder) for binder in binders)
        or not _bound_arithmetic(source, set(binders))
    ):
        return None
    source_type = tensor_type(REAL, (*(axis.extent for axis in axes), *split[1]))
    # An authored prefix has the same term pattern but a smaller extent.
    if isinstance(source, Var):
        if source.local.type != source_type:
            return None
    elif (
        not isinstance(source, PrimitiveApplication)
        or source.result_type != source_type
    ):
        return None
    shape = static_shape(source_type)
    if shape is None or 0 in shape:
        return None
    return body.operator, source, shape


@lru_cache(maxsize=256)
def _pointwise_operands(
    term: Comprehension,
) -> tuple[Local, tuple[int, ...], tuple[int, ...], tuple[Local | int, ...]] | None:
    """Recognize pointwise selection from a checked dense tensor.

    Parameters
    ----------
    term : Comprehension
        The checked tabulation of selected values.

    Returns
    -------
    tuple or None
        The source, its shape, the index shape, and the selectors. An
        integer selector names its corresponding comprehension axis.
    """
    axes, body = _tabulation(term)
    source, indices = _gather_chain(body)
    if not isinstance(source, Var) or len(indices) < 2:
        return None
    split = tensor_shape(source.local.type)
    shape = static_shape(source.local.type)
    dimensions = tuple(axis.extent for axis in axes)
    positions = static_shape(tensor_type(INT, dimensions))
    if (
        split is None
        or split[0] != REAL
        or shape is None
        or positions is None
        or 0 in (*shape, *positions)
        or len(indices) > len(shape)
    ):
        return None
    binders = tuple(Var(local=axis.binder) for axis in axes)
    selectors: list[Local | int] = []
    for width, index in zip(shape, indices, strict=False):
        if index in binders:
            axis = binders.index(index)
            if positions[axis] != width:
                return None
            selectors.append(axis)
            continue
        argument, subscripts = _gather_chain(index)
        if (
            not isinstance(argument, Var)
            or subscripts != binders
            or tensor_shape(argument.local.type) != (INT, dimensions)
        ):
            return None
        selectors.append(argument.local)
    return source.local, shape, positions, tuple(selectors)


def dense_pointwise_gather(
    term: Comprehension, environment: Mapping[Local, object]
) -> torch.Tensor | int | None:
    """Select entries with one dense indexing operation when possible.

    Parameters
    ----------
    term : Comprehension
        The checked pointwise selection.
    environment : Mapping[Local, object]
        Bindings of the checked locals.

    Returns
    -------
    torch.Tensor or int or None
        The selected values, the extent of the axis that fails at the
        first invalid position, or None for the ordinary evaluator.
    """
    operands = _pointwise_operands(term)
    if operands is None:
        return None
    source, shape, positions, selectors = operands
    tensor = dense_floating_tensor(environment.get(source), shape)
    if tensor is None:
        return None
    indices = []
    first_invalid: tuple[int, int] | None = None
    for width, selector in zip(shape, selectors, strict=False):
        if isinstance(selector, int):
            extent = positions[selector]
            broadcast = [1] * len(positions)
            broadcast[selector] = extent
            grid = torch.arange(extent, device=tensor.device).reshape(broadcast)
            indices.append(grid.expand(positions))
            continue
        index = environment.get(selector)
        if (
            not isinstance(index, torch.Tensor)
            or index.is_nested
            or index.layout != torch.strided
            or index.dtype != torch.int64
            or index.device != tensor.device
            or tuple(index.shape) != positions
            or depends_on_position(index)
        ):
            return None
        valid = (0 <= index) & (index < width)
        if not bool(valid.all()):
            position = int((~valid).reshape(-1).nonzero()[0, 0])
            if first_invalid is None or position < first_invalid[0]:
                first_invalid = position, width
        indices.append(index)
    if first_invalid is not None:
        return first_invalid[1]
    try:
        return tensor[tuple(indices)]
    except NotImplementedError:
        return None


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
