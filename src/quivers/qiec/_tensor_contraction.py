"""Recognize finite sums of scalar products for the Torch evaluator."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

import torch

from quivers.core.exact import RationalTensor
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.numbers import static_shape
from quivers.qiec.terms import (
    Comprehension,
    Gather,
    Local,
    PrimitiveApplication,
    Reduction,
    Value,
    Var,
)
from quivers.qiec.types import REAL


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
) -> tuple[_Operand, _Operand] | None:
    """Recognize exactly the checked row, shared, and optional column axes.

    Matching the full type extents prevents a contraction over a prefix,
    diagonal, or different axis from becoming a full matrix product.

    Parameters
    ----------
    term : Reduction or Comprehension
        A checked term considered for a dense contraction.

    Returns
    -------
    tuple[_Operand, _Operand] or None
        The two source variables and their required shapes if the term matches.
    """
    axes: list[Comprehension] = []
    body: Value = term
    while isinstance(body, Comprehension):
        axes.append(body)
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
        or product.name != "mul_real"
        or len(product.arguments) != 2
    ):
        return None

    left = _indexed_local(product.arguments[0])
    right = _indexed_local(product.arguments[1])
    if left is None or right is None:
        return None
    left_local, left_indices = left
    right_local, right_indices = right
    left_type = tensor_shape(left_local.type)
    right_type = tensor_shape(right_local.type)
    if (
        left_type is None
        or left_type[0] != REAL
        or not left_type[1]
        or right_type is None
        or right_type[0] != REAL
        or len(right_type[1]) not in (1, 2)
    ):
        return None
    left_extents = left_type[1]
    right_extents = right_type[1]
    lead = len(left_extents) - 1
    binders = tuple(axis.binder for axis in axes)
    if (
        tuple(axis.extent for axis in axes) != (*left_extents[:-1], *right_extents[1:])
        or shared.extent != left_extents[-1]
        or shared.extent != right_extents[0]
        or left_indices != (*binders[:lead], shared.binder)
        or right_indices != (shared.binder, *binders[lead:])
    ):
        return None

    left_shape = static_shape(left_local.type)
    right_shape = static_shape(right_local.type)
    # Empty comprehensions have their own scalar-evaluator gradient behavior.
    if left_shape is None or right_shape is None or 0 in (*left_shape, *right_shape):
        return None
    return (left_local, left_shape), (right_local, right_shape)


def _dense_tensor(value: object, shape: tuple[int, ...]) -> torch.Tensor | None:
    """Select a floating-point dense tensor of the required shape.

    Parameters
    ----------
    value : object
        The value bound to an operand variable.
    shape : tuple[int, ...]
        The concrete extents of the checked operand type.

    Returns
    -------
    torch.Tensor or None
        The tensor if it can participate in the native contraction.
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
    (left_local, left_shape), (right_local, right_shape) = operands
    left = _dense_tensor(environment.get(left_local), left_shape)
    right = _dense_tensor(environment.get(right_local), right_shape)
    if (
        left is None
        or right is None
        or left.device != right.device
        or left.dtype != right.dtype
        or (
            left.dtype == torch.float32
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
