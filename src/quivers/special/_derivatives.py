"""Autograd functions whose backward pass is the next derivative order.

A special function ``f(theta_1, ..., theta_n)`` computed by a jet kernel is
exposed as one [`torch.autograd.Function`][torch.autograd.Function] per
partial derivative ``partial^alpha f``. The backward pass of the function for
``alpha`` multiplies the incoming gradient by the functions for
``alpha + e_i``, which are themselves differentiable in the same way, so
reverse mode differentiates to any order (Hessians for Laplace
approximations, Hessian-vector products) without a hand-written formula per
order.

The forward pass evaluates one jet whose order bound covers ``alpha`` and
every ``alpha + e_i`` an argument that requires a gradient asks for, so a
value and its gradient cost one pass of the kernel's series, not one pass
per argument; the backward pass reuses those derivatives as the values of
the next-order functions.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from quivers.special._jets import Jet, MultiIndex

#: A jet kernel: the order bound and the flattened float64 arguments give
#: the jet of the function at every element.
type JetKernel = Callable[[MultiIndex, tuple[torch.Tensor, ...]], Jet]

#: A boundary rule: given the flattened float64 arguments and a derivative
#: multi-index, a mask of the elements the kernel does not evaluate
#: (boundary points and arguments outside the domain) and the derivative's
#: value at every element of that mask.
type BoundaryRule = Callable[
    [tuple[torch.Tensor, ...], MultiIndex], tuple[torch.Tensor, torch.Tensor]
]

type Derivative = Callable[
    [MultiIndex, tuple[torch.Tensor, ...], torch.Tensor | None], torch.Tensor
]


def _successor(index: MultiIndex, position: int) -> MultiIndex:
    return tuple(
        part + 1 if axis == position else part for axis, part in enumerate(index)
    )


def evaluate_derivatives(
    kernel: JetKernel,
    boundary: BoundaryRule,
    indices: tuple[MultiIndex, ...],
    arguments: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Evaluate several partial derivatives of a jet-kernel function in one pass.

    Parameters
    ----------
    kernel : JetKernel
        The jet kernel, defined on the interior of the domain.
    boundary : BoundaryRule
        The boundary and domain rule.
    indices : tuple[MultiIndex, ...]
        The derivatives' multi-indices.
    arguments : tuple[torch.Tensor, ...]
        Arguments of one broadcast shape.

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
    order = tuple(max(index[axis] for index in indices) for axis in range(len(flat)))
    interior: torch.Tensor | None = None
    jet: Jet | None = None
    results: list[torch.Tensor] = []
    for index in indices:
        mask, edge = boundary(flat, index)
        result = torch.empty_like(flat[0])
        result[mask] = edge[mask]
        if interior is None:
            interior = torch.where(~mask)[0]
            if interior.numel():
                jet = kernel(order, tuple(argument[interior] for argument in flat))
        if jet is not None:
            result[interior] = jet.derivative(index)
        results.append(result.reshape(shape).to(dtype))
    return tuple(results)


def make_derivative_function(
    name: str, kernel: JetKernel, boundary: BoundaryRule, arity: int
) -> Derivative:
    """Build the differentiable evaluator of every partial derivative.

    Parameters
    ----------
    name : str
        The function's name, for the autograd node.
    kernel : JetKernel
        The jet kernel.
    boundary : BoundaryRule
        The boundary and domain rule. Its mask must not depend on the
        multi-index.
    arity : int
        The number of differentiable arguments.

    Returns
    -------
    Derivative
        ``derivative(index, arguments, known)`` evaluates ``partial^index f``
        with a backward pass of every order. The arguments must already share
        one broadcast shape; ``known``, when given, is the derivative's value,
        already computed.
    """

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
            return evaluate_derivatives(kernel, boundary, (index,), arguments)[0]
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
                value = known
                following: dict[int, torch.Tensor] = {}
            else:
                requested = (index,) + tuple(
                    _successor(index, position) for position in needed
                )
                values = evaluate_derivatives(kernel, boundary, requested, arguments)
                value = values[0] if known is None else known
                following = dict(zip(needed, values[1:], strict=True))
            ctx.index = index  # type: ignore[attr-defined]
            ctx.following = following  # type: ignore[attr-defined]
            ctx.save_for_backward(*arguments)
            return value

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
    "Derivative",
    "JetKernel",
    "evaluate_derivatives",
    "make_derivative_function",
]
