"""Autograd functions whose backward pass is the next derivative order.

A special function ``f(theta_1, ..., theta_n)`` is computed on the interior of
its domain by a *kernel*, a function of flat binary64 tensors built from
differentiable Torch operations, and at the boundary of its domain (an
endpoint, an argument outside the domain) by a *boundary rule* that gives
each partial derivative's value or limit there. The two are joined in one
[`torch.autograd.Function`][torch.autograd.Function] per partial derivative
``partial^alpha f``, whose backward pass multiplies the incoming gradient by
the functions for ``alpha + e_i``, which are differentiable in the same
way, so reverse mode differentiates to any order (Hessians for Laplace
approximations, Hessian-vector products) and the boundary is respected at
every order.

The interior derivatives come from autograd through the kernel: the forward
pass of the function for ``alpha`` evaluates the kernel once with the graph
kept and differentiates it to every ``alpha + e_i`` an argument that
requires a gradient asks for, so a value and its gradient cost one forward
and one backward pass of the kernel, not one pass per argument.

Two declarations make the common cases cheaper without changing a value:

* a *closed partial* gives ``partial^beta f`` by a formula (the density, for
  the derivative of a distribution function in its point), which is used
  in place of autograd for ``beta`` and differentiated by autograd for the
  derivatives above it;
* a *value evaluator* gives ``f`` without a graph (a native routine where
  it is accurate), which is used whenever every wanted derivative is a
  closed partial or the value itself, so no graph of the kernel is built.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch

type MultiIndex = tuple[int, ...]
"""Orders of differentiation, one per argument."""

#: A kernel: flat binary64 interior arguments to the function's values,
#: elementwise, through differentiable Torch operations.
type Kernel = Callable[[tuple[torch.Tensor, ...]], torch.Tensor]

#: A closed partial: flat binary64 interior arguments and the function's
#: value there to one partial derivative, through differentiable Torch
#: operations.
type ClosedPartial = Callable[[tuple[torch.Tensor, ...], torch.Tensor], torch.Tensor]

_NO_CLOSED: Mapping[MultiIndex, ClosedPartial] = MappingProxyType({})

#: A boundary rule: given the flattened binary64 arguments and a derivative
#: multi-index, a mask of the elements the kernel does not evaluate
#: (boundary points and arguments outside the domain) and the derivative's
#: value at every element of that mask.
type BoundaryRule = Callable[
    [tuple[torch.Tensor, ...], MultiIndex], tuple[torch.Tensor, torch.Tensor]
]

type NativeEvaluation = Callable[
    [tuple[torch.Tensor, ...], bool], tuple[torch.Tensor, torch.Tensor | None]
]
"""A native value evaluator, optionally returning the first point derivative."""


type Derivative = Callable[
    [MultiIndex, tuple[torch.Tensor, ...], torch.Tensor | None], torch.Tensor
]


def _successor(index: MultiIndex, position: int) -> MultiIndex:
    """The multi-index one order higher in one argument.

    Parameters
    ----------
    index : MultiIndex
        The multi-index.
    position : int
        The argument.

    Returns
    -------
    MultiIndex
        ``index + e_position``.
    """
    return tuple(
        part + 1 if axis == position else part for axis, part in enumerate(index)
    )


def _parent(index: MultiIndex) -> tuple[int, MultiIndex]:
    """The argument of the first nonzero order and the index one order below in it.

    Parameters
    ----------
    index : MultiIndex
        A nonzero multi-index.

    Returns
    -------
    tuple[int, MultiIndex]
        The argument and the lower multi-index.
    """
    axis = next(position for position, part in enumerate(index) if part)
    return axis, tuple(
        part - 1 if position == axis else part for position, part in enumerate(index)
    )


def _interior_derivatives(
    kernel: Kernel,
    indices: tuple[MultiIndex, ...],
    arguments: tuple[torch.Tensor, ...],
    value: Kernel | None = None,
    closed: Mapping[MultiIndex, ClosedPartial] = _NO_CLOSED,
) -> dict[MultiIndex, torch.Tensor]:
    """Partial derivatives of an elementwise kernel by nested autograd.

    Parameters
    ----------
    kernel : Kernel
        The kernel, elementwise in its arguments.
    indices : tuple[MultiIndex, ...]
        The derivatives wanted.
    arguments : tuple[torch.Tensor, ...]
        Flat binary64 interior arguments.
    value : Kernel | None
        An evaluator of the function without a graph, used when no
        derivative needs the kernel's graph; the kernel when ``None``.
    closed : Mapping[MultiIndex, ClosedPartial]
        The partial derivatives given by formulas.

    Returns
    -------
    dict[MultiIndex, torch.Tensor]
        Each wanted derivative, detached.
    """
    arity = len(arguments)
    # Every wanted index and the chain of parents below it, down to the
    # nearest closed partial.
    needed: set[MultiIndex] = set()
    for index in indices:
        current = index
        while any(current):
            needed.add(current)
            if current in closed:
                break
            _, current = _parent(current)
    # The arguments autograd differentiates in: the axis of each derivative
    # not given by a formula.
    differentiated = {_parent(index)[0] for index in needed if index not in closed}
    zero = (0,) * arity
    if not differentiated:
        with torch.no_grad():
            base = (value or kernel)(arguments)
            known: dict[MultiIndex, torch.Tensor] = {zero: base}
            for index in needed:
                known[index] = closed[index](arguments, base)
        return {index: known[index].detach() for index in indices}
    leaves = tuple(
        argument.detach().requires_grad_(axis in differentiated)
        for axis, argument in enumerate(arguments)
    )
    deepest = max((sum(index) for index in needed), default=0)
    with torch.enable_grad():
        known = {zero: kernel(leaves)}
        for index in needed:
            if index in closed:
                known[index] = closed[index](leaves, known[zero])
        for depth in range(1, deepest + 1):
            # The children of one parent are differentiated in one pass.
            groups: dict[MultiIndex, list[tuple[int, MultiIndex]]] = {}
            for index in sorted(needed):
                if sum(index) == depth and index not in closed:
                    axis, parent = _parent(index)
                    groups.setdefault(parent, []).append((axis, index))
            for parent, children in groups.items():
                parent_value = known[parent]
                if parent_value.requires_grad:
                    gradients = torch.autograd.grad(
                        parent_value.sum(),
                        [leaves[axis] for axis, _ in children],
                        create_graph=depth < deepest,
                        retain_graph=True,
                        allow_unused=True,
                        materialize_grads=True,
                    )
                else:
                    gradients = tuple(torch.zeros_like(parent_value) for _ in children)
                for (_, index), gradient in zip(children, gradients, strict=True):
                    known[index] = gradient
    return {index: known[index].detach() for index in indices}


def evaluate_derivatives(
    kernel: Kernel,
    boundary: BoundaryRule,
    indices: tuple[MultiIndex, ...],
    arguments: tuple[torch.Tensor, ...],
    value: Kernel | None = None,
    closed: Mapping[MultiIndex, ClosedPartial] = _NO_CLOSED,
) -> tuple[torch.Tensor, ...]:
    """Evaluate several partial derivatives of a kernel function in one pass.

    Parameters
    ----------
    kernel : Kernel
        The kernel, defined on the interior of the domain.
    boundary : BoundaryRule
        The boundary and domain rule.
    indices : tuple[MultiIndex, ...]
        The derivatives' multi-indices.
    arguments : tuple[torch.Tensor, ...]
        Arguments of one broadcast shape.
    value : Kernel | None
        An evaluator of the function on the interior without a graph; the
        kernel when ``None``.
    closed : Mapping[MultiIndex, ClosedPartial]
        The partial derivatives given by formulas on the interior.

    Returns
    -------
    tuple[torch.Tensor, ...]
        One derivative per index, in the arguments' dtype and shape.
    """
    shape = arguments[0].shape
    dtype = arguments[0].dtype
    flat = tuple(
        argument.detach().reshape(-1).to(torch.float64) for argument in arguments
    )
    mask, _ = boundary(flat, indices[0])
    if not bool(mask.any()):
        # Every argument is interior: no gather and no scatter.
        inside = _interior_derivatives(kernel, indices, flat, value, closed)
        return tuple(inside[index].reshape(shape).to(dtype) for index in indices)
    interior = torch.nonzero(~mask).squeeze(-1)
    inside = {}
    if interior.numel():
        inside = _interior_derivatives(
            kernel,
            indices,
            tuple(argument[interior] for argument in flat),
            value,
            closed,
        )
    results: list[torch.Tensor] = []
    for index in indices:
        _, edge = boundary(flat, index)
        result = torch.where(mask, edge, torch.zeros_like(edge))
        if interior.numel():
            result = result.index_put((interior,), inside[index])
        results.append(result.reshape(shape).to(dtype))
    return tuple(results)


def make_derivative_function(
    name: str,
    kernel: Kernel,
    boundary: BoundaryRule,
    arity: int,
    *,
    value: Kernel | None = None,
    closed: Mapping[MultiIndex, ClosedPartial] = _NO_CLOSED,
    native_cpu: NativeEvaluation | None = None,
) -> Derivative:
    """Build the differentiable evaluator of every partial derivative.

    Parameters
    ----------
    name : str
        The function's name, for the autograd node.
    kernel : Kernel
        The interior kernel.
    boundary : BoundaryRule
        The boundary and domain rule. Its mask must not depend on the
        multi-index.
    arity : int
        The number of differentiable arguments.
    value : Kernel | None
        An evaluator of the function on the interior without a graph, used
        whenever no wanted derivative needs the kernel's graph; the kernel
        when ``None``.
    closed : Mapping[MultiIndex, ClosedPartial]
        The partial derivatives given by formulas on the interior.

    Returns
    -------
    Derivative
        ``derivative(index, arguments, known)`` evaluates ``partial^index f``
        with a backward pass of every order. The arguments must already share
        one broadcast shape; ``known``, when given, is the derivative's value,
        already computed.
    """

    zero = (0,) * arity
    point = (*zero[:-1], 1)

    def evaluate(
        indices: tuple[MultiIndex, ...], arguments: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Evaluate one or more derivatives on the arguments' device.

        Parameters
        ----------
        indices : tuple[MultiIndex, ...]
            The derivative orders.
        arguments : tuple[torch.Tensor, ...]
            The broadcast arguments.

        Returns
        -------
        tuple[torch.Tensor, ...]
            One value for each requested order.
        """
        if (
            native_cpu is not None
            and arguments[0].device.type == "cpu"
            and (indices == (zero,) or indices == (zero, point))
        ):
            # The native op runs in the custom forward or with no
            # differentiable inputs. The custom backward handles its outputs.
            dtype = arguments[0].dtype
            arguments64 = (
                arguments
                if dtype == torch.float64
                else tuple(argument.to(torch.float64) for argument in arguments)
            )
            result, slope = native_cpu(arguments64, len(indices) == 2)
            results = (result,) if slope is None else (result, slope)
            if dtype != torch.float64:
                return tuple(value.to(dtype) for value in results)
            return results
        return evaluate_derivatives(kernel, boundary, indices, arguments, value, closed)

    def derivative(
        index: MultiIndex,
        arguments: tuple[torch.Tensor, ...],
        known: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not torch.is_grad_enabled() or not any(
            argument.requires_grad for argument in arguments
        ):
            if known is not None:
                return known
            return evaluate((index,), arguments)[0]
        result: torch.Tensor = _Derivative.apply(index, known, *arguments)  # pyright: ignore[reportAssignmentType]
        return result

    class _Derivative(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx: torch.autograd.function.FunctionCtx,
            index: MultiIndex,
            known: torch.Tensor | None,
            *arguments: torch.Tensor,
        ) -> torch.Tensor:
            needed = tuple(
                position
                for position in range(arity)
                if ctx.needs_input_grad[position + 2]  # type: ignore[attr-defined]
            )
            if known is not None and not needed:
                result = known
                following: dict[int, torch.Tensor] = {}
            else:
                requested = (index,) + tuple(
                    _successor(index, position) for position in needed
                )
                values = evaluate(requested, arguments)
                result = values[0] if known is None else known
                following = dict(zip(needed, values[1:], strict=True))
            ctx.index = index  # type: ignore[attr-defined]
            ctx.following = following  # type: ignore[attr-defined]
            ctx.save_for_backward(*arguments)
            return result

        @staticmethod
        def backward(  # type: ignore[override]
            ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor
        ) -> tuple[torch.Tensor | None, ...]:
            arguments = ctx.saved_tensors  # type: ignore[attr-defined]
            index: MultiIndex = ctx.index  # type: ignore[attr-defined]
            following: dict[int, torch.Tensor] = ctx.following  # type: ignore[attr-defined]
            gradients: list[torch.Tensor | None] = [None, None]
            for position in range(arity):
                if not ctx.needs_input_grad[position + 2]:  # type: ignore[attr-defined]
                    gradients.append(None)
                    continue
                gradients.append(
                    gradient
                    * derivative(
                        _successor(index, position),
                        tuple(arguments),
                        following.get(position),
                    )
                )
            return tuple(gradients)

    _Derivative.__name__ = f"{name}Derivative"
    _Derivative.__qualname__ = f"{name}Derivative"
    return derivative


__all__ = [
    "BoundaryRule",
    "ClosedPartial",
    "Derivative",
    "Kernel",
    "MultiIndex",
    "evaluate_derivatives",
    "make_derivative_function",
]
