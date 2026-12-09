"""First-order path sums whose autograd graph is one node.

A path sum evaluated with ordinary reverse mode keeps every intermediate
tensor of the recursion until the backward pass: a fit that scores many
observations before one backward step holds all of their graphs at once.
`first_order` evaluates the path sum and its gradient with respect to the
slot weights together, in the forward call (forward-backward is reverse
mode, Eisner 2016), keeps only the gradient, and returns the value as one
autograd node whose backward multiplies the upstream gradient by it. The
memory a call leaves behind is one vector per slot vector, whatever the
size of the plan.

A second derivative stays exact: when the backward pass itself records a
graph (``create_graph=True``), the node evaluates the path sum again with
the differentiable evaluator from its saved inputs and differentiates
that, so a derivative of a derivative never sees a constant.

The rule that selects the fused node is `use_fused`; a switch in the
engine options forces either path, and the tests compare them.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

type PathSum = Callable[[torch.Tensor], torch.Tensor]


class _FirstOrder(torch.autograd.Function):
    """A scalar function of one tensor, with its gradient computed in the forward call."""

    @staticmethod
    def forward(ctx, function, eager, inputs):  # type: ignore[override]
        value, gradient = eager(inputs)
        ctx.function = function
        ctx.save_for_backward(inputs, gradient)
        return value

    @staticmethod
    def backward(ctx, upstream):  # type: ignore[override]
        inputs, gradient = ctx.saved_tensors
        if torch.is_grad_enabled():
            # a graph of the backward pass is requested: differentiate a
            # fresh differentiable evaluation, so higher derivatives are exact
            value = ctx.function(inputs)
            (gradient,) = torch.autograd.grad(
                value, inputs, create_graph=True, allow_unused=True
            )
            if gradient is None:
                gradient = torch.zeros_like(inputs)
        return None, None, upstream * gradient


def eager_gradient(function: PathSum) -> Callable[[torch.Tensor], tuple]:
    """Evaluate a function and its gradient by reverse mode on a detached copy.

    Parameters
    ----------
    function : callable
        A scalar function of one tensor, differentiable by autograd.

    Returns
    -------
    callable
        A function of the inputs returning the detached value and gradient.
    """

    def eager(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            leaf = inputs.detach().requires_grad_(True)
            value = function(leaf)
            if not value.requires_grad:
                return value.detach(), torch.zeros_like(leaf)
            (gradient,) = torch.autograd.grad(value, leaf, allow_unused=True)
        if gradient is None:
            gradient = torch.zeros_like(leaf)
        return value.detach(), gradient.detach()

    return eager


def use_fused(inputs: torch.Tensor, setting: bool | None) -> bool:
    """Whether a path sum is evaluated as one first-order node.

    The rule: the fused node serves a call whose inputs carry derivatives
    and are float64 or float32 tensors on any device, unless the switch
    forces the plain differentiable evaluation (``False``) or forces the
    fused node (``True``). Without derivatives nothing is recorded, so the
    plain evaluation is used. A second derivative is exact either way.

    Parameters
    ----------
    inputs : torch.Tensor
        The slot weights.
    setting : bool or None
        The engine switch; None applies the rule.

    Returns
    -------
    bool
        Whether to use the fused node.
    """
    tracked = torch.is_grad_enabled() and inputs.requires_grad
    if setting is False or not tracked:
        return False
    return True


def first_order(
    function: PathSum,
    inputs: torch.Tensor,
    setting: bool | None = None,
    eager: Callable[[torch.Tensor], tuple] | None = None,
) -> torch.Tensor:
    """Evaluate a scalar path sum, as one first-order node when the rule selects it.

    Parameters
    ----------
    function : callable
        The differentiable evaluation, a scalar function of `inputs`.
    inputs : torch.Tensor
        The slot weights.
    setting : bool or None
        The engine switch (see `use_fused`).
    eager : callable or None
        A kernel returning the value and gradient at once (the ArcWeight
        evaluation); by default reverse mode over `function`.

    Returns
    -------
    torch.Tensor
        The path sum, differentiable in `inputs`.
    """
    if not use_fused(inputs, setting):
        return function(inputs)
    kernel = eager if eager is not None else eager_gradient(function)
    return _FirstOrder.apply(function, kernel, inputs)


__all__ = ["eager_gradient", "first_order", "use_fused"]
