"""Regularized incomplete gamma functions by region, with fixed work per region.

The regularized lower and upper incomplete gamma functions are

.. math::

    P(a, x) = \\frac{1}{\\Gamma(a)} \\int_0^x t^{a-1} e^{-t}\\,dt, \\qquad
    Q(a, x) = 1 - P(a, x),

for a shape ``a > 0`` and ``x > 0``. Each argument pair falls in one of four
regions, and each region computes the logarithm of whichever of ``P`` and
``Q`` is the smaller there, so that neither loses precision to cancellation:

* *uniform*, ``a >= 20`` and ``|x - a| < 0.4 a``: Temme's uniform asymptotic
  expansion in ``1/a`` (twelve terms, each a polynomial of degree 23 in
  ``eta``), which is where the series and the continued fraction need a
  number of steps growing like ``sqrt(a)``;
* *small shape*, ``a < 1``, ``x < 1.5`` and ``x < a + 1``: ``Q`` by the series
  ``Q = -expm1(a log x - lgamma(a + 1)) - x^a/Gamma(a+1) * a sum_{n>=1} (-x)^n / (n! (a + n))``,
  and ``P`` by the power series, keeping the smaller;
* *series*, ``x < a + 1`` otherwise: the power series
  ``P = x^a e^{-x} / Gamma(a + 1) * sum_n prod_{k=1}^n x / (a + k)``
  (Abramowitz and Stegun 6.5.29);
* *fraction*, ``x >= a + 1`` otherwise: the continued fraction for ``Q``
  (A&S 6.5.31) by the modified Lentz method.

Outside the uniform region the series and the fraction converge
geometrically at a rate bounded away from one, so each region runs a fixed
number of steps over all of its elements at once, with no data-dependent
loop; the last increment is checked once, and an element that has not
converged raises [`NonConvergence`][quivers.special._iterate.NonConvergence]
rather than returning an imprecise value.

For a large shape the prefactor ``x^a e^{-x} / Gamma(a + 1)`` is written as
``exp(a log1pmx((x - a)/a)) / sqrt(2 pi a) * exp(-omega(a))``, with
``log1pmx(u) = log(1 + u) - u`` and ``omega`` the Stirling correction of
``lgamma``, which avoids the cancellation of ``a log x`` against
``lgamma(a + 1)``.

Every operation is a differentiable Torch operation, so autograd gives the
derivatives of every order in both arguments, the shape included, from the
same region-wise expansions.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from quivers.special._iterate import EPSILON, NonConvergence
from quivers.special._elementary import lgamma1p
from quivers.special._fractions import (
    continued_fraction,
    fraction_start,
    running_product_sum,
)
from quivers.special._temme import TEMME

#: The shape above which the prefactor uses the Stirling form.
_STIRLING_SHAPE = 10.0

#: The Bernoulli terms ``B_{2k} / (2k (2k - 1))`` of the Stirling correction.
_STIRLING = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360360.0,
    1.0 / 156.0,
    -3617.0 / 122400.0,
)

_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)

#: The least shape of the uniform region.
UNIFORM_SHAPE = 20.0

#: The greatest ``|x - a| / a`` of the uniform region.
UNIFORM_WIDTH = 0.4

#: Terms of the power series. Outside the uniform region the term ratio
#: ``x / (a + n)`` is at most ``0.6``, and the slowest case, ``x = 0.6 a``,
#: converges in 69 terms.
SERIES_STEPS = 88

#: Steps of the small-shape series for ``Q``, whose terms are
#: ``1.5^n / n!`` at most.
SMALL_STEPS = 40

#: Terms of the continued fraction by the least ``x`` they serve, largest
#: first, each a power of two whose three quarters exceed the terms the
#: fraction needs there: at most 22 from ``x = 6``, 44 from ``x = 2.5``, and
#: 93 at its slowest, ``x = a + 1`` with a small shape.
FRACTION_TIERS: tuple[tuple[float, int], ...] = ((6.0, 32), (2.5, 64), (0.0, 128))

#: The most elements one region evaluates at once, which bounds the
#: ``(elements, steps)`` working tensors.
BLOCK = 32768

#: The bound on the Taylor series of ``log1pmx(u) / u^2``, used for ``|u|`` below it.
_RATIO_CUT = 0.25

#: Terms of that Taylor series: ``0.25^n / n`` is below binary64 precision.
_RATIO_TERMS = 30


def stirling_correction(shape: torch.Tensor) -> torch.Tensor:
    """The Stirling correction ``omega(z) = lgamma(z) - (z - 1/2) log z + z - log(2 pi)/2``.

    Parameters
    ----------
    shape : torch.Tensor
        Arguments of at least ``10``, where the asymptotic series is exact to
        binary64 precision.

    Returns
    -------
    torch.Tensor
        The correction.
    """
    inverse = 1.0 / shape
    square = inverse * inverse
    total = torch.full_like(shape, _STIRLING[-1])
    for coefficient in reversed(_STIRLING[:-1]):
        total = total * square + coefficient
    return total * inverse


def log1pmx_ratio(value: torch.Tensor) -> torch.Tensor:
    """``(log(1 + u) - u) / u^2``, smooth through ``u = 0``.

    Parameters
    ----------
    value : torch.Tensor
        Arguments greater than ``-1``.

    Returns
    -------
    torch.Tensor
        The ratio; for ``|u| < 0.25`` its Taylor series
        ``-1/2 + u/3 - u^2/4 + ...``, whose derivatives are exact at zero.
    """
    small = value.abs() < _RATIO_CUT
    some = bool(small.any())
    every = some and bool(small.all())
    series = direct = value
    if some:
        safe_small = (
            value if every else torch.where(small, value, torch.zeros_like(value))
        )
        series = torch.full_like(value, ((-1.0) ** (_RATIO_TERMS + 1)) / _RATIO_TERMS)
        for k in range(_RATIO_TERMS - 1, 1, -1):
            series = series * safe_small + ((-1.0) ** (k + 1)) / k
        if every:
            return series
    safe_large = torch.where(small, torch.ones_like(value), value) if some else value
    direct = (torch.log1p(safe_large) - safe_large) / (safe_large * safe_large)
    return torch.where(small, series, direct) if some else direct


def log1pmx(value: torch.Tensor) -> torch.Tensor:
    """``log(1 + u) - u``, accurate near ``u = 0``.

    Parameters
    ----------
    value : torch.Tensor
        Arguments greater than ``-1``.

    Returns
    -------
    torch.Tensor
        ``u^2 * log1pmx_ratio(u)``.
    """
    return value * value * log1pmx_ratio(value)


def log_prefactor(shape: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """``log(x^a e^{-x} / Gamma(a + 1))`` without cancellation.

    Parameters
    ----------
    shape, point : torch.Tensor
        Shapes ``a > 0`` and points ``x > 0``.

    Returns
    -------
    torch.Tensor
        The log prefactor: by the Stirling form for ``a >= 10``, written
        through ``log1pmx`` when ``x >= a/2`` and through the logarithms
        otherwise, and directly with an accurate ``lgamma(1 + a)`` below.
    """
    large = shape >= _STIRLING_SHAPE
    some = bool(large.any())
    every = some and bool(large.all())
    stirling = direct = shape
    if some:
        big = (
            shape
            if every
            else torch.where(large, shape, torch.full_like(shape, _STIRLING_SHAPE))
        )
        near = point >= 0.5 * big
        relative = torch.where(near, (point - big) / big, torch.zeros_like(point))
        close = big * log1pmx(relative)
        safe_point = torch.where(near, big, point)
        far = big * (torch.log(safe_point) - torch.log(big)) - (safe_point - big)
        stirling = (
            torch.where(near, close, far)
            - 0.5 * torch.log(big)
            - _HALF_LOG_TWO_PI
            - stirling_correction(big)
        )
        if every:
            return stirling
    small = torch.where(large, torch.ones_like(shape), shape) if some else shape
    direct = small * torch.log(point) - point - lgamma1p(small)
    return torch.where(large, stirling, direct) if some else direct


def _check(converged: torch.Tensor, name: str) -> None:
    """Raise unless every element of a fixed-step evaluation converged.

    Parameters
    ----------
    converged : torch.Tensor
        A Boolean tensor.
    name : str
        The evaluation, for the message.

    Raises
    ------
    NonConvergence
        If an element has not converged.
    """
    if not bool(converged.all()):
        raise NonConvergence(
            f"{name} did not converge at {int((~converged).sum())} of "
            f"{converged.numel()} arguments"
        )


def _series_log_p(shape: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """``log P`` by the power series.

    Parameters
    ----------
    shape, point : torch.Tensor
        Arguments of the series or small-shape region.

    Returns
    -------
    torch.Tensor
        ``log P(a, x)``.

    Raises
    ------
    NonConvergence
        If ``SERIES_STEPS`` terms do not reach binary64 precision.
    """
    steps = torch.arange(1, SERIES_STEPS + 1, dtype=point.dtype, device=point.device)
    ratios = point.unsqueeze(-1) / (shape.unsqueeze(-1) + steps)
    total, last = running_product_sum(ratios)
    _check(last.detach() <= EPSILON * total.detach(), "the incomplete gamma series")
    return log_prefactor(shape, point) + torch.log(total)


def _small_log_q(shape: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """``log Q`` for a shape below one and ``x`` below ``1.5``.

    Parameters
    ----------
    shape, point : torch.Tensor
        Arguments of the small-shape region.

    Returns
    -------
    torch.Tensor
        ``log Q(a, x)``.

    Raises
    ------
    NonConvergence
        If ``SMALL_STEPS`` terms do not reach binary64 precision.
    """
    steps = torch.arange(1, SMALL_STEPS + 1, dtype=point.dtype, device=point.device)
    powers = torch.cumprod(-point.unsqueeze(-1) / steps, dim=-1)
    terms = powers / (shape.unsqueeze(-1) + steps)
    total = terms.sum(dim=-1)
    _check(
        terms[..., -1].detach().abs() <= EPSILON * total.detach().abs(),
        "the small-shape incomplete gamma series",
    )
    exponent = shape * torch.log(point) - lgamma1p(shape)
    return torch.log(-torch.expm1(exponent) - torch.exp(exponent) * shape * total)


def _fraction_terms(
    shape: torch.Tensor, point: torch.Tensor, terms: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The continued fraction's convergents after ``terms`` and ``3 terms / 4`` terms.

    Parameters
    ----------
    shape, point : torch.Tensor
        Arguments of the fraction region.
    terms : int
        A power of two, at least four.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The two convergents of
        ``g = (x + 1 - a) + K_{n>=1} (-n (n - a)) / (x + 1 - a + 2n)``.
    """
    lead = point + 1.0 - shape
    n = torch.arange(1, terms + 1, dtype=point.dtype, device=point.device)
    numerators = (shape.unsqueeze(-1) - n) * n
    denominators = lead.unsqueeze(-1) + 2.0 * n
    full, partial, _ = continued_fraction(
        fraction_start(lead), numerators, denominators
    )
    return full, partial


def _fraction_log_q(shape: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """``log Q`` by the continued fraction, for ``x >= a + 1``.

    Parameters
    ----------
    shape, point : torch.Tensor
        Arguments of the fraction region.

    Returns
    -------
    torch.Tensor
        ``log Q(a, x)``, from ``Q = x^a e^{-x} / (Gamma(a) g)`` with ``g``
        the continued fraction of A&S 6.5.31. The number of terms depends
        on ``x`` alone (``FRACTION_TIERS``): the fraction converges in at
        most 93 terms at ``x = 1``, 44 at ``x = 2.5`` and 22 from ``x = 6``,
        for every shape of the region.

    Raises
    ------
    NonConvergence
        If an element's convergent has not settled to rounding at three
        quarters of its terms.
    """
    value = torch.zeros_like(point)
    converged = torch.ones_like(point, dtype=torch.bool)
    assigned = torch.zeros_like(point, dtype=torch.bool)
    for floor, terms in FRACTION_TIERS:
        tier = (point >= floor) & ~assigned
        assigned = assigned | tier
        if not bool(tier.any()):
            continue
        positions = torch.nonzero(tier).squeeze(-1)
        full, partial = _fraction_terms(shape[positions], point[positions], terms)
        value = value.index_put((positions,), full)
        # The two convergents of a converged fraction differ by the
        # rounding of the matrix products, a few units in the last place.
        settled = (full.detach() - partial.detach()).abs() <= (
            16.0 * EPSILON * full.detach().abs()
        )
        converged = converged.index_put((positions,), settled)
    _check(converged, "the incomplete gamma continued fraction")
    return log_prefactor(shape, point) + torch.log(shape) - torch.log(value)


def _uniform(
    shape: torch.Tensor, point: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``log P`` or ``log Q`` by Temme's uniform expansion, whichever is smaller.

    Parameters
    ----------
    shape, point : torch.Tensor
        Arguments of the uniform region.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The log value and whether it is ``log Q`` (``x >= a``) rather than
        ``log P``.
    """
    mu = (point - shape) / shape
    ratio = log1pmx_ratio(mu)
    # eta = sign(mu) sqrt(-2 log1pmx(mu)), written smoothly through mu = 0.
    eta = mu * torch.sqrt(-2.0 * ratio)
    powers = [torch.ones_like(eta)]
    for _ in range(len(TEMME[0]) - 1):
        powers.append(powers[-1] * eta)
    stacked = torch.stack(powers, dim=-1)
    table = torch.tensor(TEMME, dtype=eta.dtype, device=eta.device)
    coefficients = stacked @ table.T
    inverse = 1.0 / shape
    total = coefficients[..., -1]
    for k in range(len(TEMME) - 2, -1, -1):
        total = total * inverse + coefficients[..., k]
    upper = eta >= 0
    scaled = eta * torch.sqrt(0.5 * shape)
    tail = 0.5 * torch.special.erfcx(torch.where(upper, scaled, -scaled))
    correction = total / torch.sqrt(2.0 * math.pi * shape)
    bracket = torch.where(upper, tail + correction, tail - correction)
    return shape * mu * mu * ratio + torch.log(bracket), upper


def _gather(
    mask: torch.Tensor, *arguments: torch.Tensor
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """The positions of a mask and the arguments there.

    Parameters
    ----------
    mask : torch.Tensor
        A one-dimensional Boolean tensor.
    *arguments : torch.Tensor
        One-dimensional tensors of the mask's length.

    Returns
    -------
    tuple[torch.Tensor, tuple[torch.Tensor, ...]]
        The positions and the selected arguments.
    """
    positions = torch.nonzero(mask).squeeze(-1)
    return positions, tuple(argument[positions] for argument in arguments)


def log_incomplete_gamma(
    shape: torch.Tensor, point: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The logarithm of the smaller of ``P`` and ``Q`` at every element.

    Parameters
    ----------
    shape, point : torch.Tensor
        One-dimensional tensors of equal length with ``0 < a < inf`` and
        ``0 < x < inf``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The log value and a Boolean tensor that is true where it is
        ``log Q`` and false where it is ``log P``.

    Raises
    ------
    NonConvergence
        If a region's fixed number of steps does not reach binary64
        precision at some element.
    """
    uniform = (shape >= UNIFORM_SHAPE) & ((point - shape).abs() < UNIFORM_WIDTH * shape)
    below = point < shape + 1.0
    small = below & (shape < 1.0) & (point < 1.5) & ~uniform
    series = below & ~small & ~uniform
    fraction = ~below & ~uniform
    value = torch.zeros_like(point)
    is_q = torch.zeros_like(point, dtype=torch.bool)
    regions: tuple[
        tuple[
            torch.Tensor,
            Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        ],
        ...,
    ] = (
        (uniform, _uniform),
        (
            series,
            lambda a, x: (_series_log_p(a, x), torch.zeros_like(x, dtype=torch.bool)),
        ),
        (
            fraction,
            lambda a, x: (_fraction_log_q(a, x), torch.ones_like(x, dtype=torch.bool)),
        ),
        (small, _small_shape),
    )
    for mask, evaluate in regions:
        if not bool(mask.any()):
            continue
        positions, (a, x) = _gather(mask, shape, point)
        for start in range(0, positions.shape[0], BLOCK):
            block = slice(start, start + BLOCK)
            part, upper = evaluate(a[block], x[block])
            value = value.index_put((positions[block],), part)
            is_q = is_q.index_put((positions[block],), upper)
    return value, is_q


def _small_shape(
    shape: torch.Tensor, point: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The smaller of ``log P`` and ``log Q`` in the small-shape region.

    Parameters
    ----------
    shape, point : torch.Tensor
        Arguments of the small-shape region.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The log value and whether it is ``log Q``.
    """
    log_q = _small_log_q(shape, point)
    log_p = _series_log_p(shape, point)
    upper = log_q.detach() <= log_p.detach()
    return torch.where(upper, log_q, log_p), upper


__all__ = [
    "BLOCK",
    "FRACTION_TIERS",
    "SERIES_STEPS",
    "SMALL_STEPS",
    "UNIFORM_SHAPE",
    "UNIFORM_WIDTH",
    "log1pmx",
    "log1pmx_ratio",
    "log_incomplete_gamma",
    "log_prefactor",
    "stirling_correction",
]
