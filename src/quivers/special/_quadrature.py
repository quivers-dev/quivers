"""Gaussian quadrature rules of any order by the Golub-Welsch algorithm.

A Gauss rule of order ``n`` for a weight ``w`` on an interval is the set of
nodes ``x_i`` and weights ``lambda_i`` with
``sum_i lambda_i p(x_i) = integral p(x) w(x) dx`` for every polynomial ``p``
of degree at most ``2n - 1``. The nodes are the zeros of the degree-``n``
orthonormal polynomial of ``w``, the eigenvalues of the symmetric
tridiagonal Jacobi matrix of its recurrence coefficients (Golub and Welsch,
[1969](https://doi.org/10.1090/S0025-5718-69-99647-1)).

Each rule here is computed in three steps:

1. the eigenvalues of the Jacobi matrix, by a batched symmetric eigensolver;
2. Newton steps on the orthonormal polynomial, evaluated by its three-term
   recurrence, until the nodes are fixed in binary64;
3. the Christoffel weights ``lambda_i = 1 / sum_{k<n} p_k(x_i)^2``, which
   keep full relative accuracy for weights far below the largest (the
   eigenvector form loses it).

The recurrence is run with a running scale, so neither high orders nor
nodes far in a Hermite or Laguerre tail overflow. The last Newton step and
the weights are evaluated with autograd on, from nodes fixed in the earlier
steps, so the rules are differentiable in the weight parameters (the
Laguerre ``alpha``, the Jacobi ``alpha`` and ``beta``): at a node the
derivative of one Newton step is the implicit derivative of the zero.

Families and their weights:

* Legendre: ``1`` on ``[-1, 1]``;
* Jacobi: ``(1 - x)^alpha (1 + x)^beta`` on ``[-1, 1]``, ``alpha, beta > -1``;
* Laguerre: ``x^alpha e^{-x}`` on ``[0, inf)``, ``alpha > -1``;
* Hermite: ``e^{-x^2}`` (physicists') or ``e^{-x^2/2}`` (probabilists')
  on the real line.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Literal

import torch

type HermiteKind = Literal["physicists", "probabilists"]
"""Which Gaussian weight a Hermite rule integrates against."""

type _Coefficients = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
"""Recurrence diagonals ``a_0..a_{n-1}``, off-diagonals ``b_1..b_n`` and ``log mu_0``."""

_NEWTON_STEPS = 3
"""Newton steps after the eigensolve; each at least doubles the digits."""


def _orthonormal(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, log_mass: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the orthonormal recurrence to degree ``n`` with a running scale.

    Parameters
    ----------
    x : torch.Tensor
        Points, shape ``(..., n)``.
    a : torch.Tensor
        Diagonal coefficients, shape ``(..., n)``.
    b : torch.Tensor
        Off-diagonal coefficients ``b_1..b_n``, shape ``(..., n)``.
    log_mass : torch.Tensor
        ``log`` of the weight's total mass, shape ``(...)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ``p_n(x)``, ``p_n'(x)`` and ``sum_{k<n} p_k(x)^2``, all divided by
        ``exp(scale)``, ``exp(scale)`` and ``exp(2 scale)``, and ``scale``.
    """
    n = a.shape[-1]
    start = torch.exp(-0.5 * log_mass).unsqueeze(-1) * torch.ones_like(x)
    previous = torch.zeros_like(x)
    current = start
    previous_slope = torch.zeros_like(x)
    slope = torch.zeros_like(x)
    total = torch.zeros_like(x)
    scale = torch.zeros_like(x)
    for k in range(n):
        total = total + current * current
        a_k = a[..., k : k + 1]
        b_next = b[..., k : k + 1]
        b_k = b[..., k - 1 : k] if k > 0 else torch.zeros_like(b_next)
        following = ((x - a_k) * current - b_k * previous) / b_next
        following_slope = (current + (x - a_k) * slope - b_k * previous_slope) / b_next
        previous, current = current, following
        previous_slope, slope = slope, following_slope
        size = torch.maximum(current.abs(), previous.abs()).detach()
        rescale = size > 1e100
        factor = torch.where(rescale, size, torch.ones_like(size))
        previous = previous / factor
        current = current / factor
        previous_slope = previous_slope / factor
        slope = slope / factor
        total = total / (factor * factor)
        scale = scale + torch.log(factor)
    return current, slope, total, scale


def _rule(
    coefficients: Callable[[], _Coefficients],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nodes and weights from recurrence coefficients.

    Parameters
    ----------
    coefficients : Callable[[], _Coefficients]
        Builds the coefficients; called once with autograd off for the
        eigensolve and once as given for the differentiable last step.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Nodes in increasing order and their weights, shape ``(..., n)``.
    """
    with torch.no_grad():
        a, b, log_mass = coefficients()
        matrix = torch.diag_embed(a) + torch.diag_embed(b[..., :-1], 1)
        matrix = matrix + torch.diag_embed(b[..., :-1], -1)
        nodes = torch.linalg.eigvalsh(matrix)
        for _ in range(_NEWTON_STEPS):
            value, slope, _, _ = _orthonormal(nodes, a, b, log_mass)
            nodes = nodes - value / slope
    a, b, log_mass = coefficients()
    value, slope, _, _ = _orthonormal(nodes, a, b, log_mass)
    nodes = nodes - value / slope
    _, _, total, scale = _orthonormal(nodes, a, b, log_mass)
    weights = torch.exp(-torch.log(total) - 2.0 * scale)
    return nodes, weights


def _positive_order(n: int) -> int:
    """Require a positive integer order.

    Parameters
    ----------
    n : int
        The order.

    Returns
    -------
    int
        The order.

    Raises
    ------
    ValueError
        If the order is not a positive integer.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"a Gauss rule takes a positive integer order, not {n!r}")
    return n


def _parameter(value: torch.Tensor | float, name: str, floor: float) -> torch.Tensor:
    """A rule parameter as a floating tensor greater than ``floor``.

    Parameters
    ----------
    value : torch.Tensor | float
        The parameter.
    name : str
        Its name, for the diagnostic.
    floor : float
        The exclusive lower bound.

    Returns
    -------
    torch.Tensor
        The parameter.

    Raises
    ------
    ValueError
        If an entry is at most ``floor`` or not finite.
    """
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.get_default_dtype())
    if not bool(torch.all(torch.isfinite(tensor) & (tensor > floor))):
        raise ValueError(f"a Gauss rule takes {name} > {floor:g}")
    return tensor


@lru_cache(maxsize=256)
def _fixed(
    family: str, n: int, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """A parameter-free rule, computed once per order, dtype and device.

    Parameters
    ----------
    family : str
        ``"legendre"``, ``"physicists"`` or ``"probabilists"``.
    n : int
        The order.
    dtype : torch.dtype
        The floating dtype.
    device : torch.device
        The device.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Nodes and weights, computed in binary64 and cast.
    """
    k = torch.arange(1, n + 1, dtype=torch.float64, device=device)
    zeros = torch.zeros(n, dtype=torch.float64, device=device)
    if family == "legendre":
        off = k / torch.sqrt(4.0 * k * k - 1.0)
        log_mass = torch.tensor(math.log(2.0), dtype=torch.float64, device=device)
    elif family == "physicists":
        off = torch.sqrt(k / 2.0)
        log_mass = torch.tensor(
            0.5 * math.log(math.pi), dtype=torch.float64, device=device
        )
    else:
        off = torch.sqrt(k)
        log_mass = torch.tensor(
            0.5 * math.log(2.0 * math.pi), dtype=torch.float64, device=device
        )
    nodes, weights = _rule(lambda: (zeros, off, log_mass))
    # The rules are symmetric; average the two halves so they are exactly so.
    nodes = 0.5 * (nodes - nodes.flip(-1))
    weights = 0.5 * (weights + weights.flip(-1))
    return nodes.to(dtype), weights.to(dtype)


def gauss_legendre(
    n: int, *, dtype: torch.dtype | None = None, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The Gauss-Legendre rule of order ``n`` on ``[-1, 1]``.

    Parameters
    ----------
    n : int
        The number of nodes.
    dtype : torch.dtype | None
        The floating dtype, the default dtype when omitted.
    device : torch.device | None
        The device, the CPU when omitted.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Increasing nodes and their weights, each of shape ``(n,)``.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer.
    """
    return _fixed(
        "legendre",
        _positive_order(n),
        dtype or torch.get_default_dtype(),
        device or torch.device("cpu"),
    )


def gauss_hermite(
    n: int,
    kind: HermiteKind = "physicists",
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The Gauss-Hermite rule of order ``n``.

    Parameters
    ----------
    n : int
        The number of nodes.
    kind : HermiteKind
        ``"physicists"`` for the weight ``e^{-x^2}`` (total ``sqrt(pi)``),
        ``"probabilists"`` for ``e^{-x^2/2}`` (total ``sqrt(2 pi)``).
    dtype : torch.dtype | None
        The floating dtype, the default dtype when omitted.
    device : torch.device | None
        The device, the CPU when omitted.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Increasing nodes and their weights, each of shape ``(n,)``.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer or ``kind`` is not a kind.
    """
    if kind not in ("physicists", "probabilists"):
        raise ValueError(
            f"a Gauss-Hermite rule is physicists' or probabilists', not {kind!r}"
        )
    return _fixed(
        kind,
        _positive_order(n),
        dtype or torch.get_default_dtype(),
        device or torch.device("cpu"),
    )


def gauss_laguerre(
    n: int, alpha: torch.Tensor | float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """The generalized Gauss-Laguerre rule of order ``n``.

    Parameters
    ----------
    n : int
        The number of nodes.
    alpha : torch.Tensor | float
        The exponent of ``x^alpha e^{-x}``, greater than ``-1``; a tensor
        gives one rule per entry.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Nodes and weights of shape ``alpha.shape + (n,)``, differentiable
        in ``alpha``.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer or ``alpha <= -1``.
    """
    n = _positive_order(n)
    exponent = _parameter(alpha, "alpha", -1.0)

    def coefficients() -> _Coefficients:
        k = torch.arange(n, dtype=exponent.dtype, device=exponent.device)
        shaped = exponent.unsqueeze(-1)
        a = 2.0 * k + shaped + 1.0
        b = torch.sqrt((k + 1.0) * (k + 1.0 + shaped))
        return a, b, torch.lgamma(exponent + 1.0)

    return _rule(coefficients)


def gauss_jacobi(
    n: int, alpha: torch.Tensor | float, beta: torch.Tensor | float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The Gauss-Jacobi rule of order ``n`` for ``(1 - x)^alpha (1 + x)^beta``.

    Parameters
    ----------
    n : int
        The number of nodes.
    alpha, beta : torch.Tensor | float
        Exponents greater than ``-1``; tensors broadcast and give one rule
        per entry.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Nodes and weights of the broadcast shape plus ``(n,)``,
        differentiable in ``alpha`` and ``beta``.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer or an exponent is at most ``-1``.
    """
    n = _positive_order(n)
    first_exponent = _parameter(alpha, "alpha", -1.0)
    second_exponent = _parameter(beta, "beta", -1.0)
    dtype = torch.promote_types(first_exponent.dtype, second_exponent.dtype)
    left, right = torch.broadcast_tensors(
        first_exponent.to(dtype), second_exponent.to(dtype)
    )

    def coefficients() -> _Coefficients:
        p = left.unsqueeze(-1)
        q = right.unsqueeze(-1)
        s = p + q
        k = torch.arange(n, dtype=left.dtype, device=left.device)
        # a_k = (q^2 - p^2) / ((2k + s)(2k + s + 2)), with a_0 = (q - p) / (s + 2)
        # written without the 0/0 of s = 0.
        two_k = 2.0 * k + s
        safe = torch.where(k == 0, torch.ones_like(two_k), two_k)
        a = torch.where(
            k == 0,
            (q - p) / (s + 2.0),
            (q - p) * (q + p) / (safe * (two_k + 2.0)),
        )
        j = k + 1.0
        two_j = 2.0 * j + s
        # b_1^2 = 4 (1 + p)(1 + q) / ((2 + s)^2 (3 + s)); the general form
        # has 0/0 at s = -1 for j = 1.
        first = 4.0 * (1.0 + p) * (1.0 + q) / ((2.0 + s) ** 2 * (3.0 + s))
        safe_j = torch.where(j == 1.0, torch.full_like(two_j, 3.0), two_j)
        general = (
            4.0
            * j
            * (j + p)
            * (j + q)
            * (j + s)
            / (safe_j**2 * (safe_j + 1.0) * (safe_j - 1.0))
        )
        b = torch.sqrt(torch.where(j == 1.0, first, general))
        log_mass = (
            (left + right + 1.0) * math.log(2.0)
            + torch.lgamma(left + 1.0)
            + torch.lgamma(right + 1.0)
            - torch.lgamma(left + right + 2.0)
        )
        return a, b, log_mass

    return _rule(coefficients)


__all__ = [
    "HermiteKind",
    "gauss_hermite",
    "gauss_jacobi",
    "gauss_laguerre",
    "gauss_legendre",
]
