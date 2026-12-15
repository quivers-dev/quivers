"""Log-space arithmetic and elementwise special functions.

Each function is elementwise over broadcast tensors, total on its stated
domain, and differentiable wherever its value is finite and smooth. At a
point where the value is an infinity the derivative is zero rather than
NaN, so a masked or empty term never poisons the gradient of a sum.
"""

from __future__ import annotations

import math

import torch

#: The Euler-Mascheroni constant.
_EULER = 0.5772156649015329

#: The Riemann zeta values zeta(2), ..., zeta(30).
_ZETA = (
    1.6449340668482264,
    1.2020569031595942,
    1.0823232337111381,
    1.03692775514337,
    1.0173430619844492,
    1.008349277381923,
    1.0040773561979444,
    1.0020083928260821,
    1.000994575127818,
    1.0004941886041194,
    1.000246086553308,
    1.0001227133475785,
    1.0000612481350588,
    1.000030588236307,
    1.0000152822594086,
    1.0000076371976379,
    1.000003817293265,
    1.0000019082127165,
    1.0000009539620338,
    1.0000004769329869,
    1.0000002384505027,
    1.000000119219926,
    1.000000059608189,
    1.0000000298035034,
    1.0000000149015549,
    1.0000000074507118,
    1.000000003725334,
    1.0000000018626598,
    1.0000000009313275,
)


def lgamma1p(value: torch.Tensor) -> torch.Tensor:
    """``log Gamma(1 + a)`` accurate to binary64 precision near ``a = 0``.

    Parameters
    ----------
    value : torch.Tensor
        Arguments greater than ``-1``.

    Returns
    -------
    torch.Tensor
        For ``|a| < 0.2`` the series
        ``-gamma a + sum_{k>=2} (-1)^k zeta(k) a^k / k``, whose terms past the
        thirtieth are below binary64 precision; elsewhere ``lgamma(1 + a)``.
    """
    small = value.abs() < 0.2
    safe = torch.where(small, value, torch.zeros_like(value))
    if not bool(small.any()):
        return torch.lgamma(1.0 + value)
    # Horner's rule for -gamma a + sum_{k=2}^{30} (-1)^k zeta(k) a^k / k.
    total = torch.full_like(value, _ZETA[-1] / 30.0)
    for k in range(29, 1, -1):
        total = total * safe + ((-1.0) ** k) * _ZETA[k - 2] / k
    series = (total * safe - _EULER) * safe
    if bool(small.all()):
        return series
    return torch.where(small, series, torch.lgamma(1.0 + value))


_LOG_HALF = -math.log(2.0)
"""The cut ``log(1/2)`` between the two forms of ``log(1 - exp(x))``."""


def _pair(
    a: torch.Tensor | float, b: torch.Tensor | float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Broadcast two arguments to one floating dtype.

    Parameters
    ----------
    a, b : torch.Tensor | float
        The arguments.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Broadcast tensors.
    """
    left = a if isinstance(a, torch.Tensor) else torch.as_tensor(a)
    right = b if isinstance(b, torch.Tensor) else torch.as_tensor(b)
    dtype = torch.promote_types(left.dtype, right.dtype)
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()
    left, right = torch.broadcast_tensors(left.to(dtype), right.to(dtype))
    return left, right


def log_add(a: torch.Tensor | float, b: torch.Tensor | float) -> torch.Tensor:
    """``log(exp(a) + exp(b))`` without overflow.

    Parameters
    ----------
    a, b : torch.Tensor | float
        Log-space values; ``-inf`` stands for zero.

    Returns
    -------
    torch.Tensor
        ``max(a, b) + log1p(exp(-|a - b|))``; ``-inf`` when both are
        ``-inf`` and ``+inf`` when either is ``+inf``. The derivative in
        each argument is its softmax weight, zero for an argument at
        ``-inf``.
    """
    a, b = _pair(a, b)
    top = torch.maximum(a, b)
    bottom = torch.minimum(a, b)
    finite = torch.isfinite(top) & torch.isfinite(bottom)
    safe_top = torch.where(finite, top, torch.zeros_like(top))
    safe_bottom = torch.where(finite, bottom, torch.zeros_like(bottom))
    combined = safe_top + torch.log1p(torch.exp(safe_bottom - safe_top))
    return torch.where(finite, combined, top)


def log_diff(a: torch.Tensor | float, b: torch.Tensor | float) -> torch.Tensor:
    """``log(exp(a) - exp(b))`` for ``a >= b``.

    Parameters
    ----------
    a, b : torch.Tensor | float
        Log-space values with ``a >= b``.

    Returns
    -------
    torch.Tensor
        ``a + log1mexp(b - a)``; ``-inf`` when ``a == b`` (both ``-inf``
        included), ``a`` when ``b`` is ``-inf``, NaN when ``a < b``.
    """
    a, b = _pair(a, b)
    usable = torch.isfinite(a) & torch.isfinite(b) & (b < a)
    safe_a = torch.where(usable, a, torch.zeros_like(a))
    safe_b = torch.where(usable, b, torch.full_like(b, -1.0))
    combined = safe_a + log1mexp(safe_b - safe_a)
    edge = torch.where(
        a < b,
        torch.full_like(a, math.nan),
        torch.where(
            a == b,
            torch.full_like(a, -math.inf),
            torch.where(torch.isneginf(b), a, torch.full_like(a, math.nan)),
        ),
    )
    return torch.where(usable, combined, edge)


def log1mexp(x: torch.Tensor | float) -> torch.Tensor:
    """``log(1 - exp(x))`` for ``x <= 0``, accurate at both ends.

    Parameters
    ----------
    x : torch.Tensor | float
        Nonpositive values.

    Returns
    -------
    torch.Tensor
        ``log(-expm1(x))`` above ``log(1/2)`` and ``log1p(-exp(x))`` below
        (Maechler's cut); ``-inf`` at zero, NaN above zero.
    """
    value = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    if not value.is_floating_point():
        value = value.to(torch.get_default_dtype())
    near = value > _LOG_HALF
    safe_near = torch.where(near & (value < 0), value, torch.full_like(value, -1.0))
    safe_far = torch.where(near, torch.full_like(value, -1.0), value)
    result = torch.where(
        near, torch.log(-torch.expm1(safe_near)), torch.log1p(-torch.exp(safe_far))
    )
    result = torch.where(value == 0, torch.full_like(value, -math.inf), result)
    return torch.where(value > 0, torch.full_like(value, math.nan), result)


def log1pexp(x: torch.Tensor | float) -> torch.Tensor:
    """``log(1 + exp(x))``, the softplus, accurate in both tails.

    Parameters
    ----------
    x : torch.Tensor | float
        Values.

    Returns
    -------
    torch.Tensor
        ``exp(x)`` below ``-37``, ``log1p(exp(x))`` up to ``18``,
        ``x + exp(-x)`` up to ``33.3`` and ``x`` above (Maechler's cuts).
    """
    value = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    if not value.is_floating_point():
        value = value.to(torch.get_default_dtype())
    middle = torch.clamp(value, max=18.0)
    upper = torch.clamp(value, min=18.0)
    return torch.where(
        value <= -37.0,
        torch.exp(value),
        torch.where(
            value <= 18.0,
            torch.log1p(torch.exp(middle)),
            torch.where(value <= 33.3, upper + torch.exp(-upper), value),
        ),
    )


def log_sum(values: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """``log(sum(exp(values)))`` along one axis.

    Parameters
    ----------
    values : torch.Tensor
        Log-space values.
    dim : int
        The axis summed over.

    Returns
    -------
    torch.Tensor
        The log-sum: ``-inf`` over an empty axis or one whose entries are all
        ``-inf``, ``+inf`` if an entry is ``+inf``. The derivative is the
        softmax of the entries, zero where every entry is ``-inf``.
    """
    if values.shape[dim] == 0:
        shape = list(values.shape)
        del shape[dim]
        return values.new_full(shape, -math.inf)
    top = torch.amax(values, dim=dim, keepdim=True)
    usable = torch.isfinite(top)
    shift = torch.where(usable, top, torch.zeros_like(top)).detach()
    total = torch.sum(torch.exp(values - shift), dim=dim, keepdim=True)
    result = torch.where(usable, shift + torch.log(total), top)
    return result.squeeze(dim)


def finite(x: torch.Tensor | float) -> torch.Tensor:
    """Whether each value is neither infinite nor NaN.

    Parameters
    ----------
    x : torch.Tensor | float
        Values.

    Returns
    -------
    torch.Tensor
        A Boolean tensor.
    """
    value = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    return torch.isfinite(value)


def xlogy(x: torch.Tensor | float, y: torch.Tensor | float) -> torch.Tensor:
    """``x log(y)``, zero where ``x`` is zero.

    Parameters
    ----------
    x, y : torch.Tensor | float
        Values; ``y >= 0``.

    Returns
    -------
    torch.Tensor
        ``x log y``, and ``0`` at ``x = 0`` whatever ``y`` (NaN excepted).
    """
    x, y = _pair(x, y)
    return torch.special.xlogy(x, y)


def xlog1py(x: torch.Tensor | float, y: torch.Tensor | float) -> torch.Tensor:
    """``x log(1 + y)``, zero where ``x`` is zero.

    Parameters
    ----------
    x, y : torch.Tensor | float
        Values; ``y >= -1``.

    Returns
    -------
    torch.Tensor
        ``x log1p(y)``, and ``0`` at ``x = 0`` whatever ``y`` (NaN excepted).
    """
    x, y = _pair(x, y)
    return torch.special.xlog1py(x, y)


def ndtr(x: torch.Tensor | float) -> torch.Tensor:
    """The standard normal distribution function ``Phi(x)``.

    Parameters
    ----------
    x : torch.Tensor | float
        Values.

    Returns
    -------
    torch.Tensor
        ``erfc(-x / sqrt 2) / 2``, with full relative accuracy in the lower
        tail down to the smallest subnormal.
    """
    value = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    if not value.is_floating_point():
        value = value.to(torch.get_default_dtype())
    return 0.5 * torch.special.erfc(-value * math.sqrt(0.5))


__all__ = [
    "finite",
    "lgamma1p",
    "log1mexp",
    "log1pexp",
    "log_add",
    "log_diff",
    "log_sum",
    "ndtr",
    "xlog1py",
    "xlogy",
]
