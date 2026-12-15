"""Regularized incomplete gamma functions with derivatives of every order.

The regularized lower and upper incomplete gamma functions are

.. math::

    P(a, x) = \\frac{1}{\\Gamma(a)} \\int_0^x t^{a-1} e^{-t}\\,dt, \\qquad
    Q(a, x) = 1 - P(a, x),

for a shape ``a > 0`` and ``x >= 0``. Each is computed in the region where it
is the smaller of the two, so that neither loses precision to cancellation:

* ``x < a + 1``: the series
  ``P = x^a e^{-x} / Gamma(a + 1) * sum_n prod_{k=1}^n x / (a + k)``
  (Abramowitz and Stegun 6.5.29), except for a small shape at small ``x``,
  where ``Q`` is small and is summed directly as
  ``Q = -expm1(a log x - lgamma(a + 1)) - x^a/Gamma(a+1) * a sum_{n>=1} (-x)^n / (n! (a + n))``;
* ``x >= a + 1``: the continued fraction for ``Q`` (A&S 6.5.31), evaluated
  by the modified Lentz method.

For a large shape the prefactor ``x^a e^{-x} / Gamma(a + 1)`` is written as
``exp(a * log1pmx((x - a) / a)) / sqrt(2 pi a) * exp(-omega(a))``, with
``log1pmx(u) = log(1 + u) - u`` and ``omega`` the Stirling correction of
``lgamma``, which avoids the cancellation of ``a log x`` against
``lgamma(a + 1)``.

Every quantity is a [jet][quivers.special._jets.Jet] in ``(a, x)``, so the
same evaluation gives the partial derivatives of any order in both
arguments; Torch provides no derivative in the shape.
"""

from __future__ import annotations

import math
from typing import Literal

import torch

from quivers.special._iterate import converge
from quivers.special._jets import Jet, MultiIndex

type GammaKind = Literal["p", "q", "log_p", "log_q"]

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

#: The step bound of every series and continued fraction; the slowest regime,
#: ``x`` near a shape ``a``, needs a few times ``sqrt(a)`` steps.
_LIMIT = 1_000_000


def stirling_correction(shape: Jet) -> Jet:
    """The Stirling correction ``omega(z) = lgamma(z) - (z - 1/2) log z + z - log(2 pi)/2``.

    Parameters
    ----------
    shape : Jet
        Arguments of at least ``10``, where the asymptotic series is exact to
        binary64 precision.

    Returns
    -------
    Jet
        The correction.
    """
    inverse = shape.reciprocal()
    square = inverse * inverse
    total = inverse * _STIRLING[-1]
    for coefficient in reversed(_STIRLING[:-1]):
        total = (total * square) + coefficient
    return total * inverse


def log1pmx(value: Jet) -> Jet:
    """The jet of ``log(1 + u) - u``, accurate near ``u = 0``.

    Parameters
    ----------
    value : Jet
        Arguments greater than ``-1``.

    Returns
    -------
    Jet
        The composed jet. The value uses the series
        ``-u^2/2 + u^3/3 - ...`` for ``|u| < 0.25``.
    """
    u = value.value
    degree = sum(value.order)
    small = u.abs() < 0.25
    safe = torch.where(small, u, torch.zeros_like(u))
    series = torch.zeros_like(u)
    power = safe * safe
    for k in range(2, 60):
        series = series + ((-1.0) ** (k + 1)) * power / k
        power = power * safe
    direct = torch.log1p(u) - u
    base = torch.where(small, series, direct)
    shifted = 1.0 + u
    taylor = [base]
    if degree >= 1:
        taylor.append(1.0 / shifted - 1.0)
    for k in range(2, degree + 1):
        taylor.append((-1.0) ** (k + 1) / (k * shifted**k))
    return value.compose(tuple(taylor))


def _log_prefactor(shape: Jet, point: Jet) -> Jet:
    """The jet of ``log(x^a e^{-x} / Gamma(a + 1))``.

    Parameters
    ----------
    shape, point : Jet
        The shape ``a > 0`` and the point ``x > 0``.

    Returns
    -------
    Jet
        The log prefactor, by the Stirling form for a large shape.
    """
    large = shape.value >= _STIRLING_SHAPE
    if bool(large.all()):
        # a log(x / a) - (x - a), written through log1pmx where x / a is
        # near one and through the logarithms where it is small, so that
        # neither the difference nor log1p near -1 loses precision.
        near = point.value >= 0.5 * shape.value
        if bool(near.all()):
            relative = (point - shape) / shape
            exponent = shape * log1pmx(relative)
        elif not bool(near.any()):
            exponent = shape * (point.log() - shape.log()) - (point - shape)
        else:
            close = torch.where(near)[0]
            far = torch.where(~near)[0]
            return _merge(
                shape.value.shape[0],
                (close, _log_prefactor(_take(shape, close), _take(point, close))),
                (far, _log_prefactor(_take(shape, far), _take(point, far))),
            )
        return (
            exponent
            - (shape.log() * 0.5 + _HALF_LOG_TWO_PI)
            - stirling_correction(shape)
        )
    if not bool(large.any()):
        return shape * point.log() - point - shape.lgamma1p()
    outer = torch.where(large)[0]
    inner = torch.where(~large)[0]
    high = _log_prefactor(_take(shape, outer), _take(point, outer))
    low = _log_prefactor(_take(shape, inner), _take(point, inner))
    return _merge(shape.value.shape[0], (outer, high), (inner, low))


def _take(jet: Jet, positions: torch.Tensor) -> Jet:
    return jet.map(lambda value: value[positions])


def _merge(size: int, *parts: tuple[torch.Tensor, Jet]) -> Jet:
    """Scatter jets over disjoint positions back into one batch.

    Parameters
    ----------
    size : int
        The batch size.
    *parts : tuple[torch.Tensor, Jet]
        Positions and the jet computed at them.

    Returns
    -------
    Jet
        The assembled jet; a coefficient absent from a part is zero there.
    """
    order = parts[0][1].order
    template = parts[0][1].value
    coefficients: dict[MultiIndex, torch.Tensor] = {}
    for positions, jet in parts:
        for index, value in jet.coefficients.items():
            target = coefficients.get(index)
            if target is None:
                target = torch.zeros(size, dtype=template.dtype, device=template.device)
                coefficients[index] = target
            target[positions] = value
    return Jet(order, coefficients)


def _lower_series(shape: Jet, point: Jet) -> Jet:
    """The jet of ``log P`` by its power series, for ``x < a + 1``.

    Parameters
    ----------
    shape, point : Jet
        Shapes and positive points.

    Returns
    -------
    Jet
        ``log P(a, x)``.
    """

    def step(
        state: tuple[Jet, ...], n: int, active: torch.Tensor
    ) -> tuple[tuple[Jet, ...], Jet]:
        term, total, a, x = state
        term = term * x / (a + float(n))
        return (term, total + term, a, x), term

    one = Jet.constant(shape.order, torch.ones_like(shape.value))
    _, total, _, _ = converge(
        (one, one, shape, point),
        step,
        accumulator=1,
        limit=_LIMIT,
        name="the incomplete gamma series",
    )
    return _log_prefactor(shape, point) + total.log()


def _upper_small_shape(shape: Jet, point: Jet) -> Jet:
    """The jet of ``log Q`` for a shape below one and ``x`` below ``1.5``.

    Parameters
    ----------
    shape, point : Jet
        Shapes in ``(0, 1)`` and points in ``(0, 1.5)``.

    Returns
    -------
    Jet
        ``log Q(a, x)``, from
        ``Q = -expm1(a log x - lgamma(a + 1)) - x^a / Gamma(a + 1) * a * sum_{n>=1} (-x)^n / (n! (a + n))``.
    """

    def step(
        state: tuple[Jet, ...], n: int, active: torch.Tensor
    ) -> tuple[tuple[Jet, ...], Jet]:
        power, total, a, x = state
        power = power * x * (-1.0 / n)
        term = power / (a + float(n))
        return (power, total + term, a, x), term

    one = Jet.constant(shape.order, torch.ones_like(shape.value))
    zero = Jet.constant(shape.order, torch.zeros_like(shape.value))
    _, total, _, _ = converge(
        (one, zero, shape, point),
        step,
        accumulator=1,
        limit=_LIMIT,
        name="the small-shape incomplete gamma series",
    )
    exponent = shape * point.log() - shape.lgamma1p()
    complement = -exponent.expm1()
    return (complement - exponent.exp() * shape * total).log()


def _upper_fraction(shape: Jet, point: Jet) -> Jet:
    """The jet of ``log Q`` by its continued fraction, for ``x >= a + 1``.

    Parameters
    ----------
    shape, point : Jet
        Shapes and points with ``x >= a + 1``.

    Returns
    -------
    Jet
        ``log Q(a, x)``.
    """
    first = point + 1.0 - shape
    start = first.reciprocal()

    def step(
        state: tuple[Jet, ...], n: int, active: torch.Tensor
    ) -> tuple[tuple[Jet, ...], Jet]:
        b, c, d, h, a = state
        an = (a - float(n)) * float(n)
        b = b + 2.0
        d = (d * an + b).reciprocal()
        c = b + an / c
        delta = d * c
        h = h * delta
        return (b, c, d, h, a), delta - 1.0

    huge = Jet.constant(shape.order, torch.full_like(shape.value, 1e300))
    _, _, _, fraction, _ = converge(
        (first, huge, start, start, shape),
        step,
        accumulator=3,
        limit=_LIMIT,
        name="the incomplete gamma continued fraction",
    )
    return _log_prefactor(shape, point) + shape.log() + fraction.log()


def _log1mexp(value: Jet) -> Jet:
    """The jet of ``log(1 - exp(f))`` for ``f < 0``.

    Parameters
    ----------
    value : Jet
        Negative log values.

    Returns
    -------
    Jet
        The complementary log value, through ``log(-expm1(f))``.
    """
    return (-value.expm1()).log()


def incomplete_gamma_jet(
    kind: GammaKind, shape: torch.Tensor, point: torch.Tensor, order: MultiIndex
) -> Jet:
    """The jet in ``(a, x)`` of one regularized incomplete gamma function.

    Parameters
    ----------
    kind : GammaKind
        ``"p"``, ``"q"``, ``"log_p"`` or ``"log_q"``.
    shape, point : torch.Tensor
        One-dimensional float64 tensors of equal length with ``a > 0`` finite
        and ``0 < x < inf``.
    order : MultiIndex
        The order bound in ``(a, x)``.

    Returns
    -------
    Jet
        The jet of the requested function.
    """
    size = shape.shape[0]
    a = Jet.variable(order, 0, shape)
    x = Jet.variable(order, 1, point)
    below = point < shape + 1.0
    small = below & (shape < 1.0) & (point < 1.5)
    parts_lower: list[tuple[torch.Tensor, Jet]] = []
    parts_upper: list[tuple[torch.Tensor, Jet]] = []
    series = torch.where(below & ~small)[0]
    if series.numel():
        parts_lower.append((series, _lower_series(_take(a, series), _take(x, series))))
    fraction = torch.where(~below)[0]
    if fraction.numel():
        parts_upper.append(
            (fraction, _upper_fraction(_take(a, fraction), _take(x, fraction)))
        )
    tiny = torch.where(small)[0]
    if tiny.numel():
        sa, sx = _take(a, tiny), _take(x, tiny)
        log_q = _upper_small_shape(sa, sx)
        log_p = _lower_series(sa, sx)
        # The smaller of the two is computed without cancellation.
        lower_native = log_p.value < log_q.value
        native_p = torch.where(lower_native)[0]
        native_q = torch.where(~lower_native)[0]
        if native_p.numel():
            parts_lower.append((tiny[native_p], _take(log_p, native_p)))
        if native_q.numel():
            parts_upper.append((tiny[native_q], _take(log_q, native_q)))
    results: list[tuple[torch.Tensor, Jet]] = []
    for parts, native in ((parts_lower, "p"), (parts_upper, "q")):
        for positions, log_native in parts:
            if kind == f"log_{native}":
                result = log_native
            elif kind == native:
                result = log_native.exp()
            elif kind.startswith("log_"):
                result = _log1mexp(log_native)
            else:
                result = -log_native.expm1()
            results.append((positions, result))
    return _merge(size, *results)


__all__ = ["GammaKind", "incomplete_gamma_jet", "log1pmx", "stirling_correction"]
