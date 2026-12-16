"""Recognize finite sums of scalar products for the Torch evaluator."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

import torch

from quivers.qiec._tensor_operands import dense_floating_tensor
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.numbers import static_shape
from quivers.qiec.terms import (
    Comprehension,
    Gather,
    LetValue,
    Local,
    PrimitiveApplication,
    Reduction,
    Value,
    Var,
)
from quivers.qiec.types import COMPLEX, REAL


def _indexed_local(value: Value) -> tuple[Local, tuple[Local, ...]] | None:
    """Read the source and ordered indices of successive scalar gathers.

    Parameters
    ----------
    value : Value
        A candidate variable or chain of gathers indexed by variables.

    Returns
    -------
    tuple[Local, tuple[Local, ...]] or None
        The source and indices in axis order, if they can be read directly.
    """
    indices: list[Local] = []
    while isinstance(value, Gather) and isinstance(value.index, Var):
        indices.append(value.index.local)
        value = value.value
    if not isinstance(value, Var):
        return None
    return value.local, tuple(reversed(indices))


type _Operand = tuple[Local, tuple[int, ...]]


@lru_cache(maxsize=256)
def _operands(
    term: Reduction | Comprehension,
) -> tuple[_Operand, _Operand, bool] | None:
    """Recognize the checked batch, row, shared, and optional column axes.

    Matching the full type extents prevents a contraction over a prefix,
    diagonal, or different axis from becoming a full matrix product.

    Parameters
    ----------
    term : Reduction or Comprehension
        A checked term considered for a dense contraction.

    Returns
    -------
    tuple[_Operand, _Operand, bool] or None
        The two source variables, their expected shapes, and whether
        the contraction multiplies Complex values.
    """
    axes: list[Comprehension] = []
    aliases: dict[Local, tuple[Local, tuple[Local, ...]]] = {}
    body: Value = term
    while isinstance(body, Comprehension | LetValue):
        if isinstance(body, Comprehension):
            axes.append(body)
        else:
            for binding in body.bindings:
                operand = _indexed_local(binding.value)
                if operand is None or binding.binder in aliases:
                    return None
                aliases[binding.binder] = operand
        body = body.body
    if (
        not isinstance(body, Reduction)
        or body.operator != "sum"
        or not isinstance(body.value, Comprehension)
    ):
        return None
    shared = body.value
    product = shared.body
    if (
        not isinstance(product, PrimitiveApplication)
        or product.name not in ("mul_real", "mul_complex")
        or len(product.arguments) != 2
    ):
        return None

    left = _indexed_local(product.arguments[0])
    right = _indexed_local(product.arguments[1])
    if left is None or right is None:
        return None
    left_local, left_indices = left
    right_local, right_indices = right
    # Only elide bindings that are checked by the two full-axis operand
    # matches below. Unused bindings may still raise an evaluation error.
    if not aliases.keys() <= {left_local, right_local}:
        return None
    left_local, left_prefix = aliases.get(left_local, (left_local, ()))
    right_local, right_prefix = aliases.get(right_local, (right_local, ()))
    if left_local in aliases or right_local in aliases:
        return None
    left_indices = (*left_prefix, *left_indices)
    right_indices = (*right_prefix, *right_indices)
    complex_ = product.name == "mul_complex"
    field = COMPLEX if complex_ else REAL
    left_type = tensor_shape(left_local.type)
    right_type = tensor_shape(right_local.type)
    if (
        left_type is None
        or left_type[0] != field
        or not left_type[1]
        or right_type is None
        or right_type[0] != field
        or not right_type[1]
    ):
        return None
    left_extents = left_type[1]
    right_extents = right_type[1]
    right_batch = right_extents[:-2]
    left_batch = left_extents[:-2] if right_batch else ()
    batch = max((left_batch, right_batch), key=len)
    if any(
        group and group != batch[-len(group) :] for group in (left_batch, right_batch)
    ):
        return None
    leading = (*batch, *left_extents[len(left_batch) : -1])
    binders = tuple(axis.binder for axis in axes)
    left_start = len(batch) - len(left_batch)
    right_start = len(batch) - len(right_batch)
    if (
        tuple(axis.extent for axis in axes)
        != (*leading, *right_extents[len(right_batch) + 1 :])
        or shared.extent != left_extents[-1]
        or shared.extent != right_extents[len(right_batch)]
        or left_indices != (*binders[left_start : len(leading)], shared.binder)
        or right_indices
        != (*binders[right_start : len(batch)], shared.binder, *binders[len(leading) :])
    ):
        return None

    left_shape = static_shape(left_local.type)
    right_shape = static_shape(right_local.type)
    # Empty comprehensions have their own scalar-evaluator gradient behavior.
    if left_shape is None or right_shape is None or 0 in (*left_shape, *right_shape):
        return None
    return (left_local, left_shape), (right_local, right_shape), complex_


def _dense_operand(
    value: object, shape: tuple[int, ...], *, complex_: bool
) -> torch.Tensor | None:
    """Find a dense contraction operand of the checked shape and numeric field.

    Parameters
    ----------
    value : object
        The value bound to the operand variable.
    shape : tuple[int, ...]
        The extents of its checked type.
    complex_ : bool
        Whether the operand is Complex.

    Returns
    -------
    torch.Tensor or None
        The tensor when native matmul can read it, else None.
    """
    if not complex_:
        return dense_floating_tensor(value, shape)
    if (
        isinstance(value, torch.Tensor)
        and value.is_complex()
        and not value.is_nested
        and value.layout == torch.strided
        and tuple(value.shape) == shape
    ):
        return value
    return None


def dense_contraction(
    term: Reduction | Comprehension,
    environment: Mapping[Local, object],
) -> torch.Tensor | None:
    """Run a matched dense contraction, or leave it to scalar evaluation.

    Parameters
    ----------
    term : Reduction or Comprehension
        The checked term under evaluation.
    environment : Mapping[Local, object]
        Bindings for the operand variables.

    Returns
    -------
    torch.Tensor or None
        The native result when available, or None to use scalar evaluation.
    """
    operands = _operands(term)
    if operands is None:
        return None
    (left_local, left_shape), (right_local, right_shape), complex_ = operands
    left = _dense_operand(environment.get(left_local), left_shape, complex_=complex_)
    right = _dense_operand(environment.get(right_local), right_shape, complex_=complex_)
    if (
        left is None
        or right is None
        or left.device != right.device
        or left.dtype != right.dtype
        or (
            left.dtype in (torch.float32, torch.complex64)
            and torch.get_float32_matmul_precision() != "highest"
        )
    ):
        return None
    try:
        device = left.device.type
        # The scalar products do not autocast. Keep the checked run's dtype.
        if torch.amp.autocast_mode.is_autocast_available(
            device
        ) and torch.is_autocast_enabled(device):
            with torch.autocast(device_type=device, enabled=False):
                return torch.matmul(left, right)
        return torch.matmul(left, right)
    except NotImplementedError:
        return None
