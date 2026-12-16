"""Classical orthogonal polynomials, associated Legendre functions, spherical harmonics.

Every function takes an integer degree per element and evaluates the
three-term recurrence of its family for all elements at once: step ``k``
advances every element whose degree is at least ``k``, so a batch costs as
many vectorized steps as its largest degree. Derivatives in the real
arguments are those of the recurrence, through autograd.

Conventions (DLMF chapter 18 for the polynomials, chapter 14 for the
Legendre functions):

* ``jacobi(n, alpha, beta, x)``: ``P_n^{(alpha, beta)}`` with
  ``P_n^{(alpha, beta)}(1) = (alpha + 1)_n / n!``; ``alpha, beta > -1``.
* ``gegenbauer(n, alpha, x)``: ``C_n^{(alpha)}`` with ``C_1 = 2 alpha x``;
  ``alpha > -1/2``.
* ``hermite(n, x)``: the physicists' ``H_n`` (``H_1 = 2x``);
  ``hermite_e(n, x)``: the probabilists' ``He_n`` (``He_1 = x``).
* ``laguerre(n, alpha, x)``: the generalized ``L_n^{(alpha)}``; ``alpha > -1``.
* ``chebyshev_t(n, x)``, ``chebyshev_u(n, x)``: the first and second kinds.
* ``legendre(n, x)``: ``P_n`` with ``P_n(1) = 1``.
* ``assoc_legendre(l, m, x)``: the Ferrers function ``P_l^m`` on
  ``[-1, 1]`` *with* the Condon-Shortley phase ``(-1)^m``, as
  ``scipy.special.lpmv``; ``P_l^{-m} = (-1)^m (l-m)!/(l+m)! P_l^m``, and
  ``P_l^m = 0`` for ``|m| > l``.
* ``assoc_legendre_normalized(l, m, x)``: ``P_l^m`` scaled to unit norm on
  ``[-1, 1]``, ``sqrt((2l+1)/2 (l-m)!/(l+m)!) P_l^m``, with the same phase.
* ``sph_harm_real(l, m, theta, phi)``: the real spherical harmonics,
  orthonormal on the unit sphere, *without* the Condon-Shortley phase:
  ``sqrt(2) N_l^{|m|} P_l^{|m|}(cos theta) sin(|m| phi)`` for ``m < 0``,
  ``N_l^0 P_l^0(cos theta)`` for ``m = 0`` and
  ``sqrt(2) N_l^m P_l^m(cos theta) cos(m phi)`` for ``m > 0``, where ``P``
  carries no phase and ``N_l^m = sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!)``;
  ``theta`` is the polar angle from the ``z`` axis and ``phi`` the azimuth.

The associated Legendre functions are evaluated by the normalized
recurrence in ``l`` at fixed ``m`` for the polynomial part
``P_l^m / (1 - x^2)^{m/2}``, multiplied by ``s^m`` at the end, with
``s = sqrt(1 - x^2)`` or ``s = sin(theta)``; so the normalized values do
not overflow at high degree, and the angular functions keep finite
derivatives at the poles.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import torch

type _Step = Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor]
"""A recurrence step: ``(k, p_{k-1}, p_{k-2}) -> p_k``."""


def _common(
    *arguments: torch.Tensor | float | int,
) -> tuple[torch.Tensor, ...]:
    """Broadcast integer degrees and real arguments to one shape.

    Parameters
    ----------
    *arguments : torch.Tensor | float | int
        The degrees first (integer tensors or ints), then real arguments.

    Returns
    -------
    tuple[torch.Tensor, ...]
        Broadcast tensors: degrees as int64, reals in their promoted
        floating dtype.
    """
    tensors = [
        argument if isinstance(argument, torch.Tensor) else torch.as_tensor(argument)
        for argument in arguments
    ]
    floating = [tensor.dtype for tensor in tensors if tensor.is_floating_point()]
    dtype = floating[0] if floating else torch.get_default_dtype()
    for other in floating[1:]:
        dtype = torch.promote_types(dtype, other)
    device = next(
        (tensor.device for tensor in tensors if tensor.device.type != "cpu"),
        torch.device("cpu"),
    )
    converted = [
        tensor.to(device=device, dtype=torch.int64)
        if not tensor.is_floating_point()
        else tensor.to(device=device, dtype=dtype)
        for tensor in tensors
    ]
    return tuple(torch.broadcast_tensors(*converted))


def _integral(degree: torch.Tensor) -> torch.Tensor:
    """Require integer degrees, as int64.

    Parameters
    ----------
    degree : torch.Tensor
        Degrees.

    Returns
    -------
    torch.Tensor
        The degrees as int64.

    Raises
    ------
    TypeError
        If the tensor is floating.
    """
    if degree.is_floating_point():
        raise TypeError("polynomial degrees must be integers")
    return degree.to(torch.int64)


def _three_term(
    degree: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    step: _Step,
) -> torch.Tensor:
    """Run ``p_k = A_k p_{k-1} + B_k p_{k-2}`` to each element's degree.

    Parameters
    ----------
    degree : torch.Tensor
        Nonnegative integer degrees.
    first, second : torch.Tensor
        ``p_0`` and ``p_1``.
    step : _Step
        ``step(k, p_{k-1}, p_{k-2})`` gives ``p_k`` for ``k >= 2``.

    Returns
    -------
    torch.Tensor
        ``p_n`` at each element's degree ``n``; NaN for a negative degree.
    """
    result = torch.where(degree == 0, first, second)
    top = int(degree.max().item()) if degree.numel() else 0
    previous, current = first, second
    for k in range(2, top + 1):
        following = step(k, current, previous)
        previous, current = current, following
        result = torch.where(degree == k, current, result)
    return torch.where(degree < 0, torch.full_like(result, math.nan), result)


def jacobi(
    n: torch.Tensor | int,
    alpha: torch.Tensor | float,
    beta: torch.Tensor | float,
    x: torch.Tensor | float,
) -> torch.Tensor:
    """The Jacobi polynomial ``P_n^{(alpha, beta)}(x)``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    alpha, beta : torch.Tensor | float
        Parameters greater than ``-1``.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree or a parameter at most ``-1``.
    """
    n, a, b, x = _common(n, alpha, beta, x)
    n = _integral(n)
    first = torch.ones_like(x)
    second = (a + 1.0) + (a + b + 2.0) * (x - 1.0) / 2.0

    def step(k: int, current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        c = 2.0 * k + a + b
        left = (c - 1.0) * (c * (c - 2.0) * x + a * a - b * b)
        right = 2.0 * (k + a - 1.0) * (k + b - 1.0) * c
        return (left * current - right * previous) / (2.0 * k * (k + a + b) * (c - 2.0))

    values = _three_term(n, first, second, step)
    invalid = (a <= -1.0) | (b <= -1.0)
    return torch.where(invalid, torch.full_like(values, math.nan), values)


def gegenbauer(
    n: torch.Tensor | int, alpha: torch.Tensor | float, x: torch.Tensor | float
) -> torch.Tensor:
    """The Gegenbauer polynomial ``C_n^{(alpha)}(x)``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    alpha : torch.Tensor | float
        Parameters greater than ``-1/2``.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree or ``alpha <= -1/2``.
    """
    n, a, x = _common(n, alpha, x)
    n = _integral(n)

    def step(k: int, current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        return (2.0 * (k + a - 1.0) * x * current - (k + 2.0 * a - 2.0) * previous) / k

    values = _three_term(n, torch.ones_like(x), 2.0 * a * x, step)
    return torch.where(a <= -0.5, torch.full_like(values, math.nan), values)


def hermite(n: torch.Tensor | int, x: torch.Tensor | float) -> torch.Tensor:
    """The physicists' Hermite polynomial ``H_n(x)``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree.
    """
    n, x = _common(n, x)
    n = _integral(n)
    return _three_term(
        n,
        torch.ones_like(x),
        2.0 * x,
        lambda k, current, previous: 2.0 * x * current - 2.0 * (k - 1) * previous,
    )


def hermite_e(n: torch.Tensor | int, x: torch.Tensor | float) -> torch.Tensor:
    """The probabilists' Hermite polynomial ``He_n(x)``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree.
    """
    n, x = _common(n, x)
    n = _integral(n)
    return _three_term(
        n,
        torch.ones_like(x),
        x,
        lambda k, current, previous: x * current - (k - 1) * previous,
    )


def laguerre(
    n: torch.Tensor | int, alpha: torch.Tensor | float, x: torch.Tensor | float
) -> torch.Tensor:
    """The generalized Laguerre polynomial ``L_n^{(alpha)}(x)``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    alpha : torch.Tensor | float
        Parameters greater than ``-1``.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree or ``alpha <= -1``.
    """
    n, a, x = _common(n, alpha, x)
    n = _integral(n)

    def step(k: int, current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        return ((2.0 * k - 1.0 + a - x) * current - (k - 1.0 + a) * previous) / k

    values = _three_term(n, torch.ones_like(x), 1.0 + a - x, step)
    return torch.where(a <= -1.0, torch.full_like(values, math.nan), values)


def chebyshev_t(n: torch.Tensor | int, x: torch.Tensor | float) -> torch.Tensor:
    """The Chebyshev polynomial of the first kind ``T_n(x)``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree.
    """
    n, x = _common(n, x)
    n = _integral(n)
    return _three_term(
        n,
        torch.ones_like(x),
        x,
        lambda k, current, previous: 2.0 * x * current - previous,
    )


def chebyshev_u(n: torch.Tensor | int, x: torch.Tensor | float) -> torch.Tensor:
    """The Chebyshev polynomial of the second kind ``U_n(x)``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree.
    """
    n, x = _common(n, x)
    n = _integral(n)
    return _three_term(
        n,
        torch.ones_like(x),
        2.0 * x,
        lambda k, current, previous: 2.0 * x * current - previous,
    )


def legendre(n: torch.Tensor | int, x: torch.Tensor | float) -> torch.Tensor:
    """The Legendre polynomial ``P_n(x)``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree.
    """
    n, x = _common(n, x)
    n = _integral(n)
    return _three_term(
        n,
        torch.ones_like(x),
        x,
        lambda k, current, previous: (
            ((2 * k - 1) * x * current - (k - 1) * previous) / k
        ),
    )


def _normalized_reduced(
    degree: torch.Tensor, order: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """The orthonormal ``P_l^m(x) / s^m`` with the Condon-Shortley phase, ``m >= 0``.

    Parameters
    ----------
    degree : torch.Tensor
        Integer degrees ``l >= m``.
    order : torch.Tensor
        Integer orders ``m >= 0``.
    x : torch.Tensor
        Points.

    Returns
    -------
    torch.Tensor
        ``sqrt((2l+1)/2 (l-m)!/(l+m)!) P_l^m(x) / (1 - x^2)^{m/2}``.
    """
    m = order.to(x.dtype)
    # (2m-1)!! / sqrt((2m)!) = sqrt(prod_{k=1}^m (2k-1) / (2k)).
    start = (
        torch.sqrt((2.0 * m + 1.0) / 2.0)
        * torch.exp(
            0.5
            * (
                torch.lgamma(2.0 * m + 1.0)
                - 2.0 * torch.lgamma(m + 1.0)
                - 2.0 * m * math.log(2.0)
            )
        )
        * torch.where(order % 2 == 1, -1.0, 1.0).to(x.dtype)
    ) * torch.ones_like(x)
    following = torch.sqrt(2.0 * m + 3.0) * x * start
    steps = degree - order
    result = torch.where(steps == 0, start, following)
    top = int(steps.max().item()) if steps.numel() else 0
    previous, current = start, following
    for k in range(2, top + 1):
        level = m + k
        scale = torch.sqrt((4.0 * level * level - 1.0) / (level * level - m * m))
        lower = torch.sqrt(
            ((level - 1.0) ** 2 - m * m) / (4.0 * (level - 1.0) ** 2 - 1.0)
        )
        following = scale * (x * current - lower * previous)
        previous, current = current, following
        result = torch.where(steps == k, current, result)
    return result


def _power(base: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """``base ** exponent`` for integer exponents, one at exponent zero.

    Parameters
    ----------
    base : torch.Tensor
        Nonnegative bases.
    exponent : torch.Tensor
        Nonnegative integer exponents.

    Returns
    -------
    torch.Tensor
        The powers, with derivatives that stay finite at a zero base.
    """
    safe = torch.clamp(exponent, min=1).to(base.dtype)
    return torch.where(exponent == 0, torch.ones_like(base), base**safe)


def _legendre_family(
    l: torch.Tensor,
    m: torch.Tensor,
    x: torch.Tensor,
    s: torch.Tensor,
    *,
    normalized: bool,
    phase: bool,
) -> torch.Tensor:
    """Associated Legendre values for any integer ``m``.

    Parameters
    ----------
    l, m : torch.Tensor
        Integer degrees and orders.
    x, s : torch.Tensor
        ``cos theta`` and ``sin theta`` (or ``x`` and ``sqrt(1 - x^2)``).
    normalized : bool
        Whether to return the orthonormal functions on ``[-1, 1]``.
    phase : bool
        Whether to include the Condon-Shortley phase.

    Returns
    -------
    torch.Tensor
        The values; zero for ``|m| > l``, NaN for ``l < 0``.
    """
    order = m.abs()
    inside = order <= l
    degree = torch.where(inside, l, order)
    reduced = _normalized_reduced(degree, order, x)
    values = reduced * _power(s, order)
    if not phase:
        values = values * torch.where(order % 2 == 1, -1.0, 1.0).to(values.dtype)
    lf = degree.to(x.dtype)
    of = order.to(x.dtype)
    log_ratio = torch.lgamma(lf - of + 1.0) - torch.lgamma(lf + of + 1.0)
    if not normalized:
        values = values / torch.sqrt((2.0 * lf + 1.0) / 2.0 * torch.exp(log_ratio))
        # P_l^{-m} = (-1)^m (l-m)!/(l+m)! P_l^m.
        negative = (m < 0) & inside
        factor = torch.exp(log_ratio) * torch.where(order % 2 == 1, -1.0, 1.0).to(
            x.dtype
        )
        values = torch.where(negative, values * factor, values)
    else:
        # The orthonormal P_l^{-m} is (-1)^m times the orthonormal P_l^m.
        negative = (m < 0) & inside
        values = torch.where(
            negative,
            values * torch.where(order % 2 == 1, -1.0, 1.0).to(x.dtype),
            values,
        )
    values = torch.where(inside, values, torch.zeros_like(values))
    return torch.where(l < 0, torch.full_like(values, math.nan), values)


def _sine(x: torch.Tensor) -> torch.Tensor:
    """``sqrt(1 - x^2)`` as ``sqrt((1 - x)(1 + x))``, NaN outside ``[-1, 1]``.

    Parameters
    ----------
    x : torch.Tensor
        Points.

    Returns
    -------
    torch.Tensor
        The complementary root.
    """
    return torch.sqrt((1.0 - x) * (1.0 + x))


def assoc_legendre(
    l: torch.Tensor | int, m: torch.Tensor | int, x: torch.Tensor | float
) -> torch.Tensor:
    """The associated Legendre (Ferrers) function ``P_l^m(x)``, Condon-Shortley phase.

    Parameters
    ----------
    l : torch.Tensor | int
        Nonnegative integer degrees.
    m : torch.Tensor | int
        Integer orders.
    x : torch.Tensor | float
        Points in ``[-1, 1]``.

    Returns
    -------
    torch.Tensor
        The values, as ``scipy.special.lpmv(m, l, x)``; zero for ``|m| > l``,
        NaN for ``l < 0`` or ``|x| > 1``.
    """
    l, m, x = _common(l, m, x)
    l, m = _integral(l), _integral(m)
    return _legendre_family(l, m, x, _sine(x), normalized=False, phase=True)


def assoc_legendre_normalized(
    l: torch.Tensor | int, m: torch.Tensor | int, x: torch.Tensor | float
) -> torch.Tensor:
    """The associated Legendre function with unit norm on ``[-1, 1]``.

    Parameters
    ----------
    l : torch.Tensor | int
        Nonnegative integer degrees.
    m : torch.Tensor | int
        Integer orders.
    x : torch.Tensor | float
        Points in ``[-1, 1]``.

    Returns
    -------
    torch.Tensor
        ``sqrt((2l+1)/2 (l-|m|)!/(l+|m|)!) P_l^{|m|}(x)`` times ``(-1)^m`` for a
        negative order, with the Condon-Shortley phase; zero for ``|m| > l``.
    """
    l, m, x = _common(l, m, x)
    l, m = _integral(l), _integral(m)
    return _legendre_family(l, m, x, _sine(x), normalized=True, phase=True)


def sph_harm_real(
    l: torch.Tensor | int,
    m: torch.Tensor | int,
    theta: torch.Tensor | float,
    phi: torch.Tensor | float,
) -> torch.Tensor:
    """The real spherical harmonic ``Y_{l m}(theta, phi)``, orthonormal on the sphere.

    Parameters
    ----------
    l : torch.Tensor | int
        Nonnegative integer degrees.
    m : torch.Tensor | int
        Integer orders; ``|m| > l`` gives zero.
    theta : torch.Tensor | float
        Polar angles from the ``z`` axis, in radians.
    phi : torch.Tensor | float
        Azimuths, in radians.

    Returns
    -------
    torch.Tensor
        The values, without the Condon-Shortley phase (see the module
        documentation), differentiable in both angles everywhere, the poles
        included.
    """
    l, m, theta, phi = _common(l, m, theta, phi)
    l, m = _integral(l), _integral(m)
    normalized = _legendre_family(
        l, m.abs(), torch.cos(theta), torch.sin(theta), normalized=True, phase=False
    )
    order = m.abs().to(theta.dtype)
    # The orthonormal function on [-1, 1] over sqrt(2 pi) is unit on the sphere.
    radial = normalized / math.sqrt(2.0 * math.pi)
    azimuth = torch.where(
        m > 0,
        math.sqrt(2.0) * torch.cos(order * phi),
        torch.where(
            m < 0, math.sqrt(2.0) * torch.sin(order * phi), torch.ones_like(phi)
        ),
    )
    return radial * azimuth


def bernstein(
    n: torch.Tensor | int, i: torch.Tensor | int, x: torch.Tensor | float
) -> torch.Tensor:
    """The Bernstein basis polynomial ``b_{i,n}(x) = C(n, i) x^i (1 - x)^{n-i}``.

    Parameters
    ----------
    n : torch.Tensor | int
        Nonnegative integer degrees.
    i : torch.Tensor | int
        Indices; outside ``0..n`` the polynomial is zero.
    x : torch.Tensor | float
        Points.

    Returns
    -------
    torch.Tensor
        The values; NaN for a negative degree.
    """
    n, i, x = _common(n, i, x)
    n, i = _integral(n), _integral(i)
    inside = (i >= 0) & (i <= n)
    safe_i = torch.where(inside, i, torch.zeros_like(i))
    safe_n = torch.where(n >= 0, n, torch.zeros_like(n))
    nf, kf = safe_n.to(x.dtype), safe_i.to(x.dtype)
    binomial = torch.exp(
        torch.lgamma(nf + 1.0) - torch.lgamma(kf + 1.0) - torch.lgamma(nf - kf + 1.0)
    )
    binomial = torch.round(binomial) if x.dtype == torch.float64 else binomial
    values = (
        binomial * _signed_power(x, safe_i) * _signed_power(1.0 - x, safe_n - safe_i)
    )
    values = torch.where(inside, values, torch.zeros_like(values))
    return torch.where(n < 0, torch.full_like(values, math.nan), values)


def _signed_power(base: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """``base ** exponent`` for integer exponents and bases of any sign.

    Parameters
    ----------
    base : torch.Tensor
        Real bases.
    exponent : torch.Tensor
        Nonnegative integer exponents.

    Returns
    -------
    torch.Tensor
        The powers, one at exponent zero, with finite derivatives at zero.
    """
    top = int(exponent.max().item()) if exponent.numel() else 0
    result = torch.ones_like(base)
    power = torch.ones_like(base)
    for k in range(1, top + 1):
        power = power * base
        result = torch.where(exponent == k, power, result)
    return result


def _floating(value: torch.Tensor | float) -> torch.Tensor:
    """A floating tensor of a value.

    Parameters
    ----------
    value : torch.Tensor | float
        The value.

    Returns
    -------
    torch.Tensor
        The value, in its floating dtype or the default one.
    """
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.get_default_dtype())
    return tensor


def _require_size(size: int) -> int:
    """Require a positive table size.

    Parameters
    ----------
    size : int
        The number of degrees, ``L + 1``.

    Returns
    -------
    int
        The size.

    Raises
    ------
    ValueError
        If the size is not a positive integer.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"a table takes a positive integer size, not {size!r}")
    return size


def legendre_table(x: torch.Tensor | float, size: int) -> torch.Tensor:
    """The Legendre polynomials ``P_0(x), ..., P_{size-1}(x)`` in one tensor.

    Parameters
    ----------
    x : torch.Tensor | float
        Points, of any shape.
    size : int
        The number of degrees.

    Returns
    -------
    torch.Tensor
        Shape ``x.shape + (size,)``; entry ``l`` is ``P_l(x)``.

    Raises
    ------
    ValueError
        If ``size`` is not a positive integer.
    """
    x = _floating(x)
    size = _require_size(size)
    columns = [torch.ones_like(x)]
    if size > 1:
        columns.append(x)
    for k in range(2, size):
        columns.append(((2 * k - 1) * x * columns[-1] - (k - 1) * columns[-2]) / k)
    return torch.stack(columns, dim=-1)


def _normalized_stream(
    c: torch.Tensor, s: torch.Tensor, size: int
) -> Iterator[tuple[int, int, torch.Tensor]]:
    """The orthonormal ``bar P_l^m`` on the sphere, without phase, for ``m <= l < size``.

    Parameters
    ----------
    c, s : torch.Tensor
        ``cos theta`` and ``sin theta``.
    size : int
        The number of degrees.

    Yields
    ------
    tuple[int, int, torch.Tensor]
        ``(m, l, bar P_l^m)``, by increasing ``m`` and then ``l``, normalized
        so that ``sqrt(2) bar P_l^m(cos theta) cos(m phi)`` (``m > 0``) has
        unit norm on the sphere. Only the sectoral value and the last two
        values of the current order are kept, so the working memory is a few
        batches whatever ``size``; the sectoral values carry ``s^m`` as a
        product of ``m`` factors, so the derivatives are finite at the poles.
    """
    sectoral = torch.full_like(c, 1.0 / math.sqrt(4.0 * math.pi))
    for m in range(size):
        if m > 0:
            sectoral = math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * s * sectoral
        yield m, m, sectoral
        if m + 1 >= size:
            continue
        previous = sectoral
        current = math.sqrt(2.0 * m + 3.0) * c * sectoral
        yield m, m + 1, current
        for level in range(m + 2, size):
            scale = math.sqrt((4.0 * level * level - 1.0) / (level * level - m * m))
            lower = math.sqrt(
                ((level - 1.0) ** 2 - m * m) / (4.0 * (level - 1.0) ** 2 - 1.0)
            )
            previous, current = current, scale * (c * current - lower * previous)
            yield m, level, current


def assoc_legendre_table(
    x: torch.Tensor | float, size: int, *, normalized: bool = False
) -> torch.Tensor:
    """Every associated Legendre function ``P_l^m(x)``, ``0 <= m <= l < size``.

    Parameters
    ----------
    x : torch.Tensor | float
        Points in ``[-1, 1]``, of any shape.
    size : int
        The number of degrees.
    normalized : bool
        Whether to scale each function to unit norm on ``[-1, 1]``.

    Returns
    -------
    torch.Tensor
        Shape ``x.shape + (size, size)``; entry ``[l, m]`` is ``P_l^m(x)``
        with the Condon-Shortley phase, as [`assoc_legendre`][quivers.special._polynomials.assoc_legendre]
        (or [`assoc_legendre_normalized`][quivers.special._polynomials.assoc_legendre_normalized]),
        and zero for ``m > l``.

    Raises
    ------
    ValueError
        If ``size`` is not a positive integer.
    """
    x = _floating(x)
    size = _require_size(size)
    result = torch.zeros((*x.shape, size, size), dtype=x.dtype, device=x.device)
    for m, level, value in _normalized_stream(x, _sine(x), size):
        # The sphere normalization times sqrt(2 pi) is the [-1, 1] one.
        entry = value * math.sqrt(2.0 * math.pi)
        if m % 2 == 1:
            entry = -entry
        if not normalized:
            log_ratio = math.lgamma(level - m + 1.0) - math.lgamma(level + m + 1.0)
            entry = entry / math.sqrt((2.0 * level + 1.0) / 2.0 * math.exp(log_ratio))
        result[..., level, m] = entry
    return result


def sph_harm_real_table(
    theta: torch.Tensor | float, phi: torch.Tensor | float, size: int
) -> torch.Tensor:
    """Every real spherical harmonic of degree below ``size``, in one pass.

    Parameters
    ----------
    theta : torch.Tensor | float
        Polar angles from the ``z`` axis, in radians.
    phi : torch.Tensor | float
        Azimuths, in radians; broadcasts with ``theta``.
    size : int
        The number of degrees, ``L + 1``.

    Returns
    -------
    torch.Tensor
        Shape ``broadcast(theta, phi).shape + (size * size,)``; entry
        ``l * l + l + m`` is ``Y_{l m}(theta, phi)`` as
        [`sph_harm_real`][quivers.special._polynomials.sph_harm_real]. The
        Legendre recurrences run across ``l`` and ``m`` once for the whole
        batch, and the azimuthal factors by the Chebyshev recurrence
        ``cos((m+1) phi) = 2 cos(phi) cos(m phi) - cos((m-1) phi)``.

    Raises
    ------
    ValueError
        If ``size`` is not a positive integer.
    """
    theta_t, phi_t = torch.broadcast_tensors(_floating(theta), _floating(phi))
    size = _require_size(size)
    c = torch.cos(theta_t)
    s = torch.sin(theta_t)
    result = torch.empty(
        (*theta_t.shape, size * size), dtype=theta_t.dtype, device=theta_t.device
    )
    root_two = math.sqrt(2.0)
    cosine_previous = torch.ones_like(phi_t)
    sine_previous = torch.zeros_like(phi_t)
    cosine = torch.ones_like(phi_t)
    sine = torch.zeros_like(phi_t)
    twice = 2.0 * torch.cos(phi_t)
    order = 0
    for m, level, value in _normalized_stream(c, s, size):
        while order < m:
            if order == 0:
                cosine, sine = torch.cos(phi_t), torch.sin(phi_t)
            else:
                cosine, cosine_previous = twice * cosine - cosine_previous, cosine
                sine, sine_previous = twice * sine - sine_previous, sine
            order += 1
        if m == 0:
            result[..., level * level + level] = value
            continue
        radial = root_two * value
        result[..., level * level + level + m] = radial * cosine
        result[..., level * level + level - m] = radial * sine
    return result


__all__ = [
    "assoc_legendre",
    "assoc_legendre_normalized",
    "assoc_legendre_table",
    "bernstein",
    "chebyshev_t",
    "chebyshev_u",
    "gegenbauer",
    "hermite",
    "hermite_e",
    "jacobi",
    "laguerre",
    "legendre",
    "legendre_table",
    "sph_harm_real",
    "sph_harm_real_table",
]
