r"""The exponentially scaled exponential integral, on the log scale.

For :math:`u \ge 0` the exponential integral is
:math:`E_1(u) = \int_u^\infty e^{-t} t^{-1}\,dt`, and this module
evaluates :math:`\log\bigl(e^u E_1(u)\bigr)`, which is finite for every
positive :math:`u` (it tends to :math:`-\log u` as :math:`u \to \infty`)
and tends to :math:`+\infty` as :math:`u \to 0`.

Two representations cover the half-line:

- for :math:`u \le 1`, the convergent series
  :math:`E_1(u) = -\gamma - \log u + \sum_{k \ge 1} (-1)^{k+1} u^k / (k\,k!)`,
  truncated where the next term is below the working precision;
- for :math:`u > 1`, the continued fraction
  :math:`e^u E_1(u) = 1 / (u + 1 - 1^2 / (u + 3 - 2^2 / (u + 5 - \cdots)))`,
  evaluated backward from a fixed depth at which it has converged to
  the working precision for every :math:`u > 1`.

The derivative is :math:`\frac{d}{du} \log(e^u E_1(u)) = 1 - 1 / (u\,e^u E_1(u))`.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

#: The Euler-Mascheroni constant.
_EULER = 0.5772156649015329

#: Series terms for u <= 1: 1 / (k k!) is below 2**-60 from k = 22 on.
_SERIES_TERMS = 24

#: Continued-fraction depth: converged to Float64 for every u > 1.
_FRACTION_DEPTH = 100


def log_scaled_exp1_float(u: float) -> float:
    """``log(exp(u) * E1(u))`` of one nonnegative float.

    Parameters
    ----------
    u : float
        A nonnegative argument.

    Returns
    -------
    float
        The value; ``inf`` at zero.

    Raises
    ------
    ValueError
        If ``u`` is negative or NaN.
    """
    if not u >= 0.0:
        raise ValueError(f"the scaled exponential integral needs u >= 0, got {u!r}")
    if u == 0.0:
        return math.inf
    if u <= 1.0:
        term = 1.0
        partial = 0.0
        for k in range(1, _SERIES_TERMS + 1):
            term *= -u / k
            partial -= term / k
        return u + math.log(partial - _EULER - math.log(u))
    if math.isinf(u):
        return -math.inf
    tail = 0.0
    for k in range(_FRACTION_DEPTH, 0, -1):
        tail = k * k / (u + (2 * k + 1) - tail)
    return -math.log(u + 1.0 - tail)


def _log_scaled_exp1_value(u: Tensor) -> Tensor:
    """Evaluate ``log(exp(u) * E1(u))`` elementwise without a graph.

    Parameters
    ----------
    u : Tensor
        Nonnegative arguments.

    Returns
    -------
    Tensor
        The values; ``inf`` at zero.
    """
    small = u <= 1.0
    near = torch.where(small, u, torch.ones_like(u))
    term = torch.ones_like(near)
    partial = torch.zeros_like(near)
    for k in range(1, _SERIES_TERMS + 1):
        term = term * (-near / k)
        partial = partial - term / k
    series = near + torch.log(partial - _EULER - torch.log(near))
    far = torch.where(small, torch.full_like(u, 2.0), u)
    tail = torch.zeros_like(far)
    for k in range(_FRACTION_DEPTH, 0, -1):
        tail = (k * k) / (far + (2 * k + 1) - tail)
    fraction = -torch.log(far + 1.0 - tail)
    return torch.where(small, series, fraction)


class _LogScaledExp1(torch.autograd.Function):
    """``log(exp(u) E1(u))`` with its analytic derivative."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, u: Tensor) -> Tensor:
        """Evaluate the function.

        Parameters
        ----------
        ctx : FunctionCtx
            Autograd context.
        u : Tensor
            Nonnegative arguments.

        Returns
        -------
        Tensor
            ``log(exp(u) E1(u))``.
        """
        value = _log_scaled_exp1_value(u)
        ctx.save_for_backward(u, value)
        return value

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, grad: Tensor
    ) -> Tensor:
        """Propagate ``1 - 1 / (u exp(u) E1(u))``.

        Parameters
        ----------
        ctx : FunctionCtx
            Autograd context holding the argument and the value.
        grad : Tensor
            Incoming gradient.

        Returns
        -------
        Tensor
            Gradient with respect to ``u``; differentiable again, since
            it is written in tensor operations on the saved value.
        """
        u, value = ctx.saved_tensors  # type: ignore[attr-defined]
        positive = u > 0
        safe = torch.where(positive, u, torch.ones_like(u))
        derivative = 1.0 - torch.exp(-value) / safe
        return grad * torch.where(positive, derivative, torch.zeros_like(u))


def log_scaled_exp1(u: Tensor) -> Tensor:
    r"""``log(exp(u) * E1(u))`` elementwise, differentiable.

    Parameters
    ----------
    u : Tensor
        Nonnegative floating arguments.

    Returns
    -------
    Tensor
        :math:`\log(e^u E_1(u))` at the dtype of ``u``; ``inf`` at zero,
        where the derivative is taken as zero, as for the other infinite
        values of the special functions.
    """
    value = _LogScaledExp1.apply(u)
    assert isinstance(value, Tensor)
    return value


#: Below this ``u``, ``exp(u) E1(u) = -gamma - log(u)`` to Float64 rounding,
#: and ``u`` itself may be subnormal or zero, so ``log u`` is taken from ``z``.
_TINY_U = 1e-300


def log_scaled_exp1_half_square_float(z: float) -> float:
    """``log(exp(u) * E1(u))`` at ``u = z**2 / 2`` of one finite float.

    Parameters
    ----------
    z : float
        A finite real number.

    Returns
    -------
    float
        The value; ``inf`` at zero. Where ``u`` would underflow, the
        value is ``log(-gamma - log u)`` with ``log u = 2 log|z| - log 2``.

    Raises
    ------
    ValueError
        If ``z`` is not finite.
    """
    if not math.isfinite(z):
        raise ValueError(f"the scaled exponential integral needs a finite z, got {z!r}")
    if z == 0.0:
        return math.inf
    u = 0.5 * z * z
    if u < _TINY_U:
        return math.log(-_EULER - (2.0 * math.log(abs(z)) - math.log(2.0)))
    return log_scaled_exp1_float(u)


def log_scaled_exp1_half_square(z: Tensor) -> Tensor:
    """``log(exp(u) * E1(u))`` at ``u = z**2 / 2`` elementwise, differentiable.

    Parameters
    ----------
    z : Tensor
        Floating values.

    Returns
    -------
    Tensor
        The values; ``inf`` at zero. Where ``u`` would underflow, the
        value is ``log(-gamma - log u)`` with ``log u = 2 log|z| - log 2``,
        so every nonzero ``z`` has a finite value.
    """
    u = 0.5 * z * z
    tiny = (u < _TINY_U) & (z != 0)
    regular = log_scaled_exp1(torch.where(tiny, torch.ones_like(u), u))
    safe = torch.where(tiny, z, torch.ones_like(z))
    log_u = 2.0 * torch.log(torch.abs(safe)) - math.log(2.0)
    small = torch.log(-_EULER - log_u)
    return torch.where(tiny, small, regular)
