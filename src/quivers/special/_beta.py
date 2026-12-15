"""The regularized incomplete beta function with derivatives of every order.

The regularized incomplete beta function is

.. math::

    I_x(a, b) = \\frac{1}{B(a, b)} \\int_0^x t^{a-1} (1 - t)^{b-1}\\,dt,
    \\qquad a, b > 0, \\quad 0 \\le x \\le 1,

with ``1 - I_x(a, b) = I_{1-x}(b, a)``. Both orientations are evaluated by
the continued fraction of Abramowitz and Stegun 26.5.8,

.. math::

    I_x(a, b) = \\frac{x^a (1 - x)^b}{a B(a, b)}
    \\cfrac{1}{1 + \\cfrac{d_1}{1 + \\cfrac{d_2}{1 + \\cdots}}},

by the modified Lentz method. The orientation chosen first is the one in
which the fraction converges fastest (``x < (a + 1) / (a + b + 2)``); where
that gives a value above one half, the complement is smaller and is
recomputed in the other orientation, so that neither ``I`` nor ``1 - I`` is
ever obtained by cancellation.

The prefactor ``x^a (1-x)^b / B(a, b)`` is computed from Stirling's series
when a shape is large, so that ``lgamma`` terms of large magnitude do not
cancel (the same device as TOMS 708's ``brcomp``). Every quantity is a
[jet][quivers.special._jets.Jet] in ``(a, b, x)``, which gives the partial
derivatives of every order in all three arguments.
"""

from __future__ import annotations

import math
from typing import Literal

import torch

from quivers.special._gamma import (
    _merge,
    _take,
    log1pmx,
    stirling_correction,
)
from quivers.special._iterate import converge
from quivers.special._jets import Jet, MultiIndex

type BetaKind = Literal["i", "ic", "log_i", "log_ic"]

_STIRLING_SHAPE = 10.0
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)
_LIMIT = 1_000_000

#: The terms of the Taylor series in ``_lgamma_shift``, whose ratio is at
#: most one half.
_SHIFT_TERMS = 60


def _log_prefactor(a: Jet, b: Jet, x: Jet, y: Jet) -> Jet:
    """The jet of ``log(x^a y^b / B(a, b))`` with ``y = 1 - x``.

    Parameters
    ----------
    a, b : Jet
        Positive shapes.
    x, y : Jet
        The point and its complement, both in ``(0, 1)``.

    Returns
    -------
    Jet
        The log prefactor.
    """
    large_a = a.value >= _STIRLING_SHAPE
    large_b = b.value >= _STIRLING_SHAPE
    both = large_a & large_b
    one = (large_a | large_b) & ~both
    neither = ~(large_a | large_b)
    size = a.value.shape[0]
    parts: list[tuple[torch.Tensor, Jet]] = []
    selected = torch.where(both)[0]
    if selected.numel():
        parts.append(
            (
                selected,
                _both_large(*(_take(jet, selected) for jet in (a, b, x, y))),
            )
        )
    selected = torch.where(one & large_a)[0]
    if selected.numel():
        parts.append(
            (
                selected,
                _one_large(*(_take(jet, selected) for jet in (a, b, x, y))),
            )
        )
    selected = torch.where(one & large_b)[0]
    if selected.numel():
        parts.append(
            (
                selected,
                _one_large(*(_take(jet, selected) for jet in (b, a, y, x))),
            )
        )
    selected = torch.where(neither)[0]
    if selected.numel():
        sa, sb, sx, sy = (_take(jet, selected) for jet in (a, b, x, y))
        parts.append(
            (
                selected,
                sa * sx.log()
                + sb * sy.log()
                - sa.lgamma()
                - sb.lgamma()
                + (sa + sb).lgamma(),
            )
        )
    return _merge(size, *parts)


def _both_large(a: Jet, b: Jet, x: Jet, y: Jet) -> Jet:
    """The log prefactor when both shapes are at least ten.

    Parameters
    ----------
    a, b, x, y : Jet
        Shapes, the point and its complement.

    Returns
    -------
    Jet
        ``a log(x/x0) + b log(y/y0) + log(a b / (a + b)) / 2 - log(2 pi) / 2
        - omega(a) - omega(b) + omega(a + b)``, with ``x0 = a / (a + b)``.
    """
    total = a + b
    centre = a / total
    complement = b / total
    near = (x.value >= 0.5 * centre.value) & (y.value >= 0.5 * complement.value)
    if bool(near.all()):
        # x - x0 = y0 - y; take the side whose operands are small, where
        # the subtraction is exact to the operands' own rounding.
        shift = (x - centre).where(x.value <= 0.5, complement - y)
        exponent = a * log1pmx(shift / centre) + b * log1pmx(-shift / complement)
    elif not bool(near.any()):
        exponent = a * (x.log() - centre.log()) + b * (y.log() - complement.log())
    else:
        close = torch.where(near)[0]
        far = torch.where(~near)[0]
        return _merge(
            a.value.shape[0],
            (close, _both_large(*(_take(jet, close) for jet in (a, b, x, y)))),
            (far, _both_large(*(_take(jet, far) for jet in (a, b, x, y)))),
        )
    return (
        exponent
        + (a * b / total).log() * 0.5
        - _HALF_LOG_TWO_PI
        - stirling_correction(a)
        - stirling_correction(b)
        + stirling_correction(total)
    )


def _one_large(a: Jet, b: Jet, x: Jet, y: Jet) -> Jet:
    """The log prefactor when ``a`` is at least ten and ``b`` is below ten.

    Parameters
    ----------
    a, b, x, y : Jet
        Shapes, the point and its complement.

    Returns
    -------
    Jet
        The log prefactor, with ``lgamma(a) - lgamma(a + b)`` from Stirling's
        series as ``-(a + b - 1/2) log1p(b / a) - b log a + b + omega(a) - omega(a + b)``.
    """
    difference = (
        -(a + b - 0.5) * (b / a).log1p()
        - b * a.log()
        + b
        + stirling_correction(a)
        - stirling_correction(a + b)
    )
    return a * x.log() + b * y.log() - b.lgamma() - difference


def _fraction(a: Jet, b: Jet, x: Jet, y: Jet) -> Jet:
    """The jet of ``log I_x(a, b)`` by the continued fraction.

    Parameters
    ----------
    a, b : Jet
        Positive shapes.
    x, y : Jet
        The point and ``1 - x``, both in ``(0, 1)``.

    Returns
    -------
    Jet
        ``log I_x(a, b)``.
    """
    total = a + b
    above = a + 1.0
    below = a - 1.0
    first = (1.0 - total * x / above).reciprocal()
    one = Jet.constant(a.order, torch.ones_like(a.value))

    def step(
        state: tuple[Jet, ...], m: int, active: torch.Tensor
    ) -> tuple[tuple[Jet, ...], Jet]:
        c, d, h, sa, sb, sx, st, sab, sbe = state
        twice = 2.0 * m
        even = (sb - float(m)) * float(m) * sx / ((sbe + twice) * (sa + twice))
        d = (d * even + 1.0).reciprocal()
        c = even / c + 1.0
        h = h * d * c
        odd = -((sa + float(m)) * (st + float(m)) * sx) / ((sa + twice) * (sab + twice))
        d = (d * odd + 1.0).reciprocal()
        c = odd / c + 1.0
        delta = d * c
        h = h * delta
        return (c, d, h, sa, sb, sx, st, sab, sbe), delta - 1.0

    _, _, fraction, *_ = converge(
        (one, first, first, a, b, x, total, above, below),
        step,
        accumulator=2,
        limit=_LIMIT,
        name="the incomplete beta continued fraction",
    )
    return _log_prefactor(a, b, x, y) - a.log() + fraction.log()


def _lgamma_shift(b: Jet, a: Jet) -> Jet:
    """The jet of ``lgamma(b + a) - lgamma(b)`` for ``0 < a <= 1``, without cancellation.

    Parameters
    ----------
    b : Jet
        Positive arguments.
    a : Jet
        Shifts in ``(0, 1]``.

    Returns
    -------
    Jet
        The difference, as ``sum_k psi^{(k-1)}(b + 2) a^k / k! - log1p(a / b)
        - log1p(a / (b + 1))``; the Taylor series at ``b + 2`` converges with
        ratio at most one half.
    """
    centre = b + 2.0
    total = -(a / b).log1p() - (a / (b + 1.0)).log1p()
    power = Jet.constant(a.order, torch.ones_like(a.value))
    for k in range(1, _SHIFT_TERMS + 1):
        power = power * a * (1.0 / k)
        total = total + centre.polygamma(k - 1) * power
    return total


def _complement_small_shape(a: Jet, b: Jet, x: Jet) -> Jet:
    """The jet of ``log(1 - I_x(a, b))`` for ``a <= 1`` where ``I_x`` is near one.

    Parameters
    ----------
    a : Jet
        Shapes in ``(0, 1]``.
    b : Jet
        Positive shapes.
    x : Jet
        Points below ``(a + 1) / (a + b + 2)``.

    Returns
    -------
    Jet
        The complement's logarithm, from the power series
        ``I_x(a, b) = e^E (1 + T)`` with
        ``E = a log x - lgamma(a + 1) - lgamma(b) + lgamma(a + b)`` and
        ``T = a sum_{j>=1} (1 - b)_j x^j / (j! (a + j))`` (TOMS 708, BPSER),
        as ``1 - I = -expm1(E) - e^E T``.
    """

    def step(
        state: tuple[Jet, ...], j: int, active: torch.Tensor
    ) -> tuple[tuple[Jet, ...], Jet]:
        coefficient, total, sa, sb, sx = state
        coefficient = coefficient * (float(j) - sb) * sx * (1.0 / j)
        term = coefficient / (sa + float(j))
        return (coefficient, total + term, sa, sb, sx), term

    one = Jet.constant(a.order, torch.ones_like(a.value))
    zero = Jet.constant(a.order, torch.zeros_like(a.value))
    _, series, *_ = converge(
        (one, zero, a, b, x),
        step,
        accumulator=1,
        limit=_LIMIT,
        name="the incomplete beta power series",
    )
    exponent = a * x.log() - a.lgamma1p() + _lgamma_shift(b, a)
    return (-exponent.expm1() - exponent.exp() * a * series).log()


def incomplete_beta_jet(
    kind: BetaKind,
    a: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    order: MultiIndex,
) -> Jet:
    """The jet in ``(a, b, x)`` of one regularized incomplete beta function.

    Parameters
    ----------
    kind : BetaKind
        ``"i"`` for ``I_x(a, b)``, ``"ic"`` for ``1 - I_x(a, b)``, and
        ``"log_i"``, ``"log_ic"`` for their logarithms.
    a, b, x : torch.Tensor
        One-dimensional float64 tensors of equal length with positive finite
        shapes and ``0 < x < 1``.
    order : MultiIndex
        The order bound in ``(a, b, x)``.

    Returns
    -------
    Jet
        The jet of the requested function.
    """
    size = a.shape[0]
    ja = Jet.variable(order, 0, a)
    jb = Jet.variable(order, 1, b)
    jx = Jet.variable(order, 2, x)
    jy = 1.0 - jx
    swapped = x > (a + 1.0) / (a + b + 2.0)
    parts: list[tuple[torch.Tensor, Jet, bool]] = []
    for flag in (False, True):
        positions = torch.where(swapped == flag)[0]
        if not positions.numel():
            continue
        sa, sb, sx, sy = (_take(jet, positions) for jet in (ja, jb, jx, jy))
        if flag:
            sa, sb, sx, sy = sb, sa, sy, sx
        native = _fraction(sa, sb, sx, sy)
        # Where the value exceeds one half and the shape is at most one, the
        # value can be arbitrarily near one, and its complement is summed
        # directly; elsewhere in this orientation the complement is at least
        # a fixed fraction of the value and is obtained from it.
        redo_mask = (native.value > math.log(0.5)) & (sa.value <= 1.0)
        keep = torch.where(~redo_mask)[0]
        if keep.numel():
            parts.append((positions[keep], _take(native, keep), flag))
        redo = torch.where(redo_mask)[0]
        if redo.numel():
            other = _complement_small_shape(*(_take(jet, redo) for jet in (sa, sb, sx)))
            parts.append((positions[redo], other, not flag))
    results: list[tuple[torch.Tensor, Jet]] = []
    for positions, log_native, complemented in parts:
        # ``log_native`` is log I when not complemented, log(1 - I) when so.
        wants_complement = kind in ("ic", "log_ic")
        direct = wants_complement == complemented
        logarithmic = kind.startswith("log_")
        if direct:
            result = log_native if logarithmic else log_native.exp()
        else:
            result = (-log_native.expm1()).log() if logarithmic else -log_native.expm1()
        results.append((positions, result))
    return _merge(size, *results)


__all__ = ["BetaKind", "incomplete_beta_jet"]
