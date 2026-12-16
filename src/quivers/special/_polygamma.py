"""Polygamma functions of every order, accurate to binary64 precision.

``psi^{(n)}(x)`` is the ``(n+1)``-th derivative of ``log Gamma(x)``. The
argument is raised by the recurrence

.. math::

    \\psi^{(n)}(x) = \\psi^{(n)}(x + m) - (-1)^n n! \\sum_{j=0}^{m-1} (x + j)^{-(n+1)}

until ``x + m >= 20 + n``, where the asymptotic expansion (DLMF 5.15.8)

.. math::

    \\psi^{(n)}(z) \\sim (-1)^{n+1} \\Big[ \\frac{(n-1)!}{z^n} + \\frac{n!}{2 z^{n+1}}
    + \\sum_{k \\ge 1} \\frac{B_{2k} (2k + n - 1)!}{(2k)!\\, z^{2k+n}} \\Big]

(with ``log z - 1/(2z) - sum B_{2k} / (2k z^{2k})`` for ``n = 0``) is exact to
binary64 precision with twelve Bernoulli terms. Torch's own ``polygamma`` loses
up to ten digits for ``n >= 1``, which is why the special-function kernels do
not use it.
"""

from __future__ import annotations

import math

import torch

#: The Bernoulli numbers ``B_2, B_4, ..., B_24``.
_BERNOULLI = (
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
    7.0 / 6.0,
    -3617.0 / 510.0,
    43867.0 / 798.0,
    -174611.0 / 330.0,
    854513.0 / 138.0,
    -236364091.0 / 2730.0,
)


def _asymptotic(n: int, z: torch.Tensor) -> torch.Tensor:
    """The asymptotic expansion of ``psi^{(n)}`` at large ``z``.

    Parameters
    ----------
    n : int
        The order.
    z : torch.Tensor
        Arguments of at least ``20 + n``.

    Returns
    -------
    torch.Tensor
        The expansion's value.
    """
    inverse = 1.0 / z
    if n == 0:
        total = torch.log(z) - 0.5 * inverse
        power = inverse * inverse
        square = power
        for k, bernoulli in enumerate(_BERNOULLI, start=1):
            total = total - bernoulli / (2 * k) * power
            power = power * square
        return total
    sign = (-1.0) ** (n + 1)
    power = inverse**n
    total = (
        float(math.factorial(n - 1)) * power
        + 0.5 * float(math.factorial(n)) * power * inverse
    )
    power = power * inverse * inverse
    square = inverse * inverse
    for k, bernoulli in enumerate(_BERNOULLI, start=1):
        coefficient = bernoulli * math.exp(
            math.lgamma(2 * k + n) - math.lgamma(2 * k + 1)
        )
        total = total + coefficient * power
        power = power * square
    return sign * total


def _polygamma_order(n: int, x: torch.Tensor) -> torch.Tensor:
    """``psi^{(n)}`` at every element for one order.

    Parameters
    ----------
    n : int
        The nonnegative order.
    x : torch.Tensor
        Arguments other than nonpositive integers.

    Returns
    -------
    torch.Tensor
        The polygamma values; NaN at the poles.
    """
    threshold = 20.0 + n
    steps = torch.clamp(torch.ceil(threshold - x), min=0.0)
    count = int(steps.max().item()) if steps.numel() else 0
    correction = torch.zeros_like(x)
    for j in range(count):
        point = x + j
        active = steps > j
        safe = torch.where(active, point, torch.ones_like(point))
        correction = correction + torch.where(
            active, safe ** (-(n + 1)), torch.zeros_like(point)
        )
    value = (
        _asymptotic(n, x + steps) - (-1.0) ** n * float(math.factorial(n)) * correction
    )
    pole = (x <= 0) & (x == torch.floor(x))
    return torch.where(pole | x.isnan(), torch.full_like(x, math.nan), value)


class _Polygamma(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, order: int, x: torch.Tensor
    ) -> torch.Tensor:
        ctx.order = order  # type: ignore[attr-defined]
        ctx.save_for_backward(x)
        values = _polygamma_order(order, x.detach().to(torch.float64))
        return values.to(x.dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor
    ) -> tuple[None, torch.Tensor]:
        (x,) = ctx.saved_tensors  # type: ignore[attr-defined]
        return None, gradient * _Polygamma.apply(ctx.order + 1, x)  # type: ignore[attr-defined]


def polygamma_scalar_order(n: int, x: torch.Tensor) -> torch.Tensor:
    """``psi^{(n)}(x)`` for one order, differentiable to every order in ``x``.

    Parameters
    ----------
    n : int
        The nonnegative order.
    x : torch.Tensor
        Floating arguments.

    Returns
    -------
    torch.Tensor
        The values, NaN at the nonpositive integers.

    Raises
    ------
    ValueError
        If ``n`` is negative.
    """
    if n < 0:
        raise ValueError(f"polygamma order must be nonnegative, got {n}")
    result: torch.Tensor = _Polygamma.apply(n, x)  # pyright: ignore[reportAssignmentType]
    return result


def polygamma(n: torch.Tensor | int, x: torch.Tensor | float) -> torch.Tensor:
    """``psi^{(n)}(x)`` with an integer order per element.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer orders, broadcast against ``x``.
    x : torch.Tensor | float
        Real arguments.

    Returns
    -------
    torch.Tensor
        The values: NaN at the poles (nonpositive integers) and for a
        negative order.
    """
    order = torch.as_tensor(n)
    point = (
        x
        if isinstance(x, torch.Tensor) and x.is_floating_point()
        else torch.as_tensor(x, dtype=torch.get_default_dtype())
    )
    order, point = torch.broadcast_tensors(order.to(point.device), point)
    result = torch.full_like(point, math.nan)
    for value in torch.unique(order).tolist():
        if value < 0:
            continue
        selected = order == value
        result = torch.where(
            selected, polygamma_scalar_order(int(value), point), result
        )
    return result


__all__ = ["polygamma", "polygamma_scalar_order"]
