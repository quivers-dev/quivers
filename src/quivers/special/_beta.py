"""The regularized incomplete beta function, evaluated with Torch operations.

The regularized incomplete beta function is

.. math::

    I_x(a, b) = \\frac{1}{B(a, b)} \\int_0^x t^{a-1} (1 - t)^{b-1}\\,dt,
    \\qquad a, b > 0, \\quad 0 \\le x \\le 1,

with ``1 - I_x(a, b) = I_{1-x}(b, a)``. Both orientations are evaluated by
the continued fraction of Abramowitz and Stegun 26.5.8,

.. math::

    I_x(a, b) = \\frac{x^a (1 - x)^b}{a B(a, b)}
    \\cfrac{1}{1 + \\cfrac{d_1}{1 + \\cfrac{d_2}{1 + \\cdots}}},

evaluated from a fixed depth outward for the whole batch at once, beside a
copy a few levels shallower that confirms the depth suffices. The depth is
chosen once per batch from the shapes, so the evaluation is a fixed
sequence of whole-tensor operations with one check. The orientation chosen is the one in which
the fraction converges fastest (``x < (a + 1) / (a + b + 2)``); where that
gives a value above one half and the shape is at most one, the value may be
arbitrarily near one, and its complement is summed directly by the power
series of TOMS 708's ``bpser``, so that neither ``I`` nor ``1 - I`` is ever
obtained by cancellation.

The prefactor ``x^a (1-x)^b / B(a, b)`` is computed from Stirling's series
when a shape is large, so that ``lgamma`` terms of large magnitude do not
cancel (the device of TOMS 708's ``brcomp``). Every operation is a
differentiable Torch operation, so autograd gives the derivatives of every
order in all three arguments.
"""

from __future__ import annotations

import math

import torch

from quivers.special._gamma import log1pmx, stirling_correction
from quivers.special._iterate import EPSILON, NonConvergence
from quivers.special._elementary import lgamma1p

_STIRLING_SHAPE = 10.0
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)

#: The bound on continued-fraction depth; the slowest case, ``x`` near the
#: mean with both shapes large, needs a few times ``sqrt(b x)`` levels.
FRACTION_LIMIT = 100_000

#: Levels by which the checking evaluation of the continued fraction is
#: shallower than the evaluation returned.
FRACTION_CHECK = 4

#: The relative difference between the two depths at which a fraction counts
#: as settled.
SETTLED = 4.0 * EPSILON

#: The depths a batch is evaluated at: each about half again the last, so a
#: batch evaluates at most half again the depth its slowest element needs
#: and a traced graph has few distinct depths.
_DEPTHS = (12, 16, 24, 32, 48, 64, 96, 128, 192, 256)

#: Steps of the power series of the complement between convergence checks.
SERIES_STEPS = 64


def _both_large(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """The log prefactor when both shapes are at least ten.

    Parameters
    ----------
    a, b : torch.Tensor
        Shapes of at least ten.
    x, y : torch.Tensor
        The point and its complement.

    Returns
    -------
    torch.Tensor
        ``a log(x/x0) + b log(y/y0) + log(a b / (a + b)) / 2 - log(2 pi) / 2
        - omega(a) - omega(b) + omega(a + b)``, with ``x0 = a / (a + b)``.
    """
    total = a + b
    centre = a / total
    complement = b / total
    near = (x >= 0.5 * centre) & (y >= 0.5 * complement)
    # x - x0 = y0 - y; take the side whose operands are small, where the
    # subtraction is exact to the operands' own rounding.
    shift = torch.where(x <= 0.5, x - centre, complement - y)
    shift = torch.where(near, shift, torch.zeros_like(shift))
    close = a * log1pmx(shift / centre) + b * log1pmx(-shift / complement)
    safe_x = torch.where(near, centre, x)
    safe_y = torch.where(near, complement, y)
    far = a * (torch.log(safe_x) - torch.log(centre)) + b * (
        torch.log(safe_y) - torch.log(complement)
    )
    return (
        torch.where(near, close, far)
        + 0.5 * torch.log(a * b / total)
        - _HALF_LOG_TWO_PI
        - stirling_correction(a)
        - stirling_correction(b)
        + stirling_correction(total)
    )


def _one_large(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """The log prefactor when ``a`` is at least ten.

    Parameters
    ----------
    a, b : torch.Tensor
        A shape of at least ten and a positive shape.
    x, y : torch.Tensor
        The point and its complement.

    Returns
    -------
    torch.Tensor
        The log prefactor, with ``lgamma(a) - lgamma(a + b)`` from Stirling's
        series as ``-(a + b - 1/2) log1p(b / a) - b log a + b + omega(a) - omega(a + b)``.
    """
    difference = (
        -(a + b - 0.5) * torch.log1p(b / a)
        - b * torch.log(a)
        + b
        + stirling_correction(a)
        - stirling_correction(a + b)
    )
    return a * torch.log(x) + b * torch.log(y) - torch.lgamma(b) - difference


def log_prefactor(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``log(x^a y^b / B(a, b))`` with ``y = 1 - x``, without cancellation.

    Parameters
    ----------
    a, b : torch.Tensor
        Positive shapes.
    x, y : torch.Tensor
        The point and its complement, both in ``(0, 1)``.

    Returns
    -------
    torch.Tensor
        The log prefactor.
    """
    large_a = a >= _STIRLING_SHAPE
    large_b = b >= _STIRLING_SHAPE
    ten = torch.full_like(a, _STIRLING_SHAPE)
    both_mask = large_a & large_b
    both = _both_large(
        torch.where(both_mask, a, ten), torch.where(both_mask, b, ten), x, y
    )
    only_a = large_a & ~large_b
    only_b = large_b & ~large_a
    first = _one_large(
        torch.where(only_a, a, ten), torch.where(only_a, b, torch.ones_like(b)), x, y
    )
    second = _one_large(
        torch.where(only_b, b, ten), torch.where(only_b, a, torch.ones_like(a)), y, x
    )
    neither = ~(large_a | large_b)
    small_a = torch.where(neither, a, torch.ones_like(a))
    small_b = torch.where(neither, b, torch.ones_like(b))
    direct = (
        small_a * torch.log(x)
        + small_b * torch.log(y)
        - torch.lgamma(small_a)
        - torch.lgamma(small_b)
        + torch.lgamma(small_a + small_b)
    )
    return torch.where(
        both_mask,
        both,
        torch.where(only_a, first, torch.where(only_b, second, direct)),
    )


def _depth(b: torch.Tensor, x: torch.Tensor) -> int:
    """The depth at which to evaluate a batch of continued fractions first.

    Parameters
    ----------
    b : torch.Tensor
        The second shapes, in the orientation evaluated.
    x : torch.Tensor
        The points, below the mean ``(a + 1) / (a + b + 2)``.

    Returns
    -------
    int
        A depth from ``_DEPTHS``, or a power of two beyond them: the
        fraction needs about ``12 + 2.5 sqrt(b x)`` levels to binary64
        precision (fitted over shapes from ``1e-5`` to ``3e4``), and the
        batch is evaluated at the largest element's need.
    """
    need = 12.0 + 2.5 * math.sqrt(float((b * x).detach().max()))
    for depth in _DEPTHS:
        if depth >= need:
            return depth
    return 1 << math.ceil(math.log2(need))


def _backward(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, depth: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The continued fraction at a depth and ``FRACTION_CHECK`` levels shallower.

    Parameters
    ----------
    a, b : torch.Tensor
        Positive shapes.
    x : torch.Tensor
        Points below the mean ``(a + 1) / (a + b + 2)``.
    depth : int
        The number of pairs of partial numerators ``d_{2m}, d_{2m+1}``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``1 / (1 + d_1 / (1 + d_2 / (1 + ...)))`` truncated after ``depth``
        pairs, and the same truncated ``FRACTION_CHECK`` pairs earlier, each
        evaluated from its innermost level outward, which is stable for a
        fraction whose tails converge.
    """
    m = torch.arange(1, depth + 1, dtype=x.dtype, device=x.device)
    shape, other, point, both = (
        a.unsqueeze(-1),
        b.unsqueeze(-1),
        x.unsqueeze(-1),
        (a + b).unsqueeze(-1),
    )
    twice = shape + 2.0 * m
    even = (other - m) * m * point / ((twice - 1.0) * twice)
    odd = -(shape + m) * (both + m) * point / (twice * (twice + 1.0))
    # Row 0 is the fraction to `depth`; row 1 drops its last levels.
    kept = (m <= depth - FRACTION_CHECK).to(x.dtype)
    evens = torch.stack((even, even * kept)).unbind(-1)
    odds = torch.stack((odd, odd * kept)).unbind(-1)
    tail = torch.zeros((2, *x.shape), dtype=x.dtype, device=x.device)
    for level in range(depth - 1, -1, -1):
        tail = odds[level] / (1.0 + tail)
        tail = evens[level] / (1.0 + tail)
    first = -(a + b) * x / (a + 1.0)
    fraction = 1.0 / (1.0 + first / (1.0 + tail))
    return fraction[0], fraction[1]


def _fraction(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``log I_x(a, b)`` by the continued fraction.

    Parameters
    ----------
    a, b : torch.Tensor
        Positive shapes.
    x, y : torch.Tensor
        The point and ``1 - x``, both in ``(0, 1)``, with
        ``x <= (a + 1) / (a + b + 2)``.

    Returns
    -------
    torch.Tensor
        ``log I_x(a, b)``.

    Raises
    ------
    NonConvergence
        If the fraction at some element does not settle to binary64
        precision by depth ``FRACTION_LIMIT``.
    """
    depth = _depth(b, x)
    while True:
        value, check = _backward(a, b, x, depth)
        # Two depths whose roundings differ agree to a few units in the
        # last place once the fraction has settled.
        settled = (
            value.detach() - check.detach()
        ).abs() <= SETTLED * value.detach().abs()
        if bool(settled.all()):
            break
        if depth >= FRACTION_LIMIT:
            raise NonConvergence(
                f"the incomplete beta continued fraction did not settle by "
                f"depth {FRACTION_LIMIT} at {int((~settled).sum())} of "
                f"{settled.numel()} arguments"
            )
        depth = min(2 * depth, FRACTION_LIMIT)
    return log_prefactor(a, b, x, y) - torch.log(a) + torch.log(value)


def lgamma_shift(b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """``lgamma(b + a) - lgamma(b)`` for ``0 < a <= 1``, without cancellation.

    Parameters
    ----------
    b : torch.Tensor
        Positive arguments.
    a : torch.Tensor
        Shifts in ``(0, 1]``.

    Returns
    -------
    torch.Tensor
        The difference: ``b`` is raised to at least ten by
        ``lgamma(z + a) - lgamma(z) = D(z + 1) - log1p(a / z)``, and at
        ``z >= 10`` Stirling's series gives
        ``D(z) = (z + a - 1/2) log1p(a / z) + a log z - a + omega(z + a) - omega(z)``.
    """
    lowest = float(b.detach().min()) if b.numel() else _STIRLING_SHAPE
    steps = int(math.ceil(max(_STIRLING_SHAPE - lowest, 0.0)))
    z = b
    total = torch.zeros_like(b)
    for _ in range(steps):
        below = z < _STIRLING_SHAPE
        total = total - torch.where(below, torch.log1p(a / z), torch.zeros_like(z))
        z = torch.where(below, z + 1.0, z)
    return (
        total
        + (z + a - 0.5) * torch.log1p(a / z)
        + a * torch.log(z)
        - a
        + stirling_correction(z + a)
        - stirling_correction(z)
    )


def _complement_small_shape(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """``log(1 - I_x(a, b))`` for ``a <= 1`` where ``I_x`` is near one.

    Parameters
    ----------
    a : torch.Tensor
        Shapes in ``(0, 1]``.
    b : torch.Tensor
        Positive shapes.
    x : torch.Tensor
        Points below ``(a + 1) / (a + b + 2)``, hence below ``2/3``.

    Returns
    -------
    torch.Tensor
        The complement's logarithm, from the power series
        ``I_x(a, b) = e^E (1 + T)`` with
        ``E = a log x - lgamma(a + 1) - lgamma(b) + lgamma(a + b)`` and
        ``T = a sum_{j>=1} (1 - b)_j x^j / (j! (a + j))`` (TOMS 708, ``bpser``),
        as ``1 - I = -expm1(E) - e^E T``.

    Raises
    ------
    NonConvergence
        If the series has not converged in ``FRACTION_LIMIT`` steps.
    """
    coefficient = torch.ones_like(x)
    series = torch.zeros_like(x)
    term = series
    j = 1
    while True:
        for _ in range(SERIES_STEPS):
            coefficient = coefficient * (float(j) - b) * x * (1.0 / j)
            term = coefficient / (a + float(j))
            series = series + term
            j += 1
        converged = term.detach().abs() <= EPSILON * series.detach().abs()
        if bool(converged.all()):
            break
        if j > FRACTION_LIMIT:
            raise NonConvergence(
                f"the incomplete beta power series did not converge at "
                f"{int((~converged).sum())} of {converged.numel()} arguments"
            )
    exponent = a * torch.log(x) - lgamma1p(a) + lgamma_shift(b, a)
    return torch.log(-torch.expm1(exponent) - torch.exp(exponent) * a * series)


def log_incomplete_beta(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The logarithm of ``I_x(a, b)`` or of its complement, whichever is computed directly.

    Parameters
    ----------
    a, b, x : torch.Tensor
        One-dimensional tensors of equal length with positive finite shapes
        and ``0 < x < 1``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The log value and a Boolean tensor that is true where it is
        ``log(1 - I_x(a, b))`` and false where it is ``log I_x(a, b)``.

    Raises
    ------
    NonConvergence
        If an evaluation does not converge.
    """
    y = 1.0 - x
    swapped = x > (a + 1.0) / (a + b + 2.0)
    sa = torch.where(swapped, b, a)
    sb = torch.where(swapped, a, b)
    sx = torch.where(swapped, y, x)
    sy = torch.where(swapped, x, y)
    native = _fraction(sa, sb, sx, sy)
    redo = (native.detach() > math.log(0.5)) & (sa <= 1.0)
    value = native
    complemented = swapped
    if bool(redo.any()):
        positions = torch.nonzero(redo).squeeze(-1)
        other = _complement_small_shape(sa[positions], sb[positions], sx[positions])
        value = value.index_put((positions,), other)
        complemented = complemented ^ redo
    return value, complemented


__all__ = [
    "FRACTION_CHECK",
    "FRACTION_LIMIT",
    "SERIES_STEPS",
    "lgamma_shift",
    "log_incomplete_beta",
    "log_prefactor",
]
