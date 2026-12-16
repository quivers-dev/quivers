"""Tensor kernels of no operand as the literals they compute.

A tensor kernel applied to no operand, such as the sample frequencies of
a transform or a window taper, depends on its static options alone, so
its value is a constant of the module. `closed_kernel_literals` writes
each such application a reader does not compute itself as a tensor
literal of the values the kernel's implementation gives.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.elimination import rewrite
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.module import QiecModule
from quivers.qiec.tensor_kernels import KernelCall
from quivers.qiec.terms import LiteralValue, TensorKernel, TensorValue, Value
from quivers.qiec.types import BOOL, INT, IndexLiteral, IndexTerm, TypeExpr


def closed_kernel_literals(
    module: QiecModule, computed: Callable[[str], bool]
) -> QiecModule:
    """A module whose closed kernel applications a reader lacks are literals.

    Parameters
    ----------
    module : QiecModule
        A checked module.
    computed : Callable[[str], bool]
        Whether the reader computes a kernel, by name, itself.

    Returns
    -------
    QiecModule
        The module with every application of no operand to a kernel the
        reader does not compute replaced by its value.
    """

    def rule(original: object, rebuilt: object) -> object:
        """Fold a closed constant kernel to its literal.

        Parameters
        ----------
        original : object
            The source value before rewriting.
        rebuilt : object
            The value after rewriting its children.

        Returns
        -------
        object
            The folded literal or the rebuilt value.
        """
        if (
            isinstance(original, TensorKernel)
            and not original.arguments
            and not computed(original.kernel)
        ):
            return _literal(original)
        return rebuilt

    return module.with_(
        computations=tuple(rewrite(c, rule) for c in module.computations)
    )


def _literal(application: TensorKernel) -> Value:
    """The value of a closed kernel application, as a tensor literal.

    Parameters
    ----------
    application : TensorKernel
        The application.

    Returns
    -------
    Value
        The literal.
    """
    spec = TENSOR_KERNELS[application.kernel]
    options = {
        option.name: option.value.value
        if isinstance(option.value, IndexLiteral)
        else option.value
        for option in application.options
    }
    value = spec.implementation(KernelCall(operands=(), options=options))
    assert isinstance(value, torch.Tensor)
    split = tensor_shape(application.result_type)
    assert split is not None
    element, dimensions = split
    return _entries(value, element, tuple(dimensions))


def _entries(
    value: torch.Tensor, element: TypeExpr, dimensions: tuple[IndexTerm, ...]
) -> Value:
    """A tensor's entries as nested literals of its element type.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.
    element : TypeExpr
        The element type the literals state.
    dimensions : tuple[IndexTerm, ...]
        The tensor's dimensions, outermost first.

    Returns
    -------
    Value
        A literal for a scalar, else a tensor literal of the slices.
    """
    if not dimensions:
        item = value.item()
        if element == BOOL:
            return LiteralValue(value=bool(item), type=element)
        if element == INT:
            return LiteralValue(value=int(item), type=element)
        return LiteralValue(value=float(item), type=element)
    return TensorValue(
        items=tuple(_entries(entry, element, dimensions[1:]) for entry in value),
        result_type=tensor_type(element, dimensions),
    )


__all__ = ["closed_kernel_literals"]
