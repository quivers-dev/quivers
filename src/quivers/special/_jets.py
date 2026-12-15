"""Truncated multivariate Taylor polynomials (jets) over batched tensors.

A jet in ``n`` variables with order bound ``(k_1, ..., k_n)`` holds the Taylor
coefficients

.. math::

    c_\\alpha = \\frac{1}{\\alpha!} \\partial^\\alpha f, \\qquad
    \\alpha \\le (k_1, \\dots, k_n),

of a function at one point, for every element of a batch: each coefficient is
a tensor of the batch's shape. Arithmetic on jets is arithmetic on truncated
polynomials (the coefficients past the bound are dropped), so pushing the jets
of the inputs through a computation gives the jet of its result, which is
forward-mode automatic differentiation to any order. The special-function
kernels push jets through series and continued fractions to obtain the
derivatives of incomplete gamma and beta functions in their shape parameters,
for which Torch has no derivative.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator

import torch

from quivers.special._polygamma import _polygamma_order

type MultiIndex = tuple[int, ...]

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


def lgamma1p_value(value: torch.Tensor) -> torch.Tensor:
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
    total = torch.zeros_like(value)
    power = safe
    for k in range(2, 31):
        power = power * safe
        total = total + ((-1.0) ** k) * _ZETA[k - 2] / k * power
    series = -_EULER * safe + total
    return torch.where(small, series, torch.lgamma(1.0 + value))


def _box(order: MultiIndex) -> tuple[MultiIndex, ...]:
    """Every multi-index below an order bound, in graded order.

    Parameters
    ----------
    order : MultiIndex
        The per-variable order bound.

    Returns
    -------
    tuple[MultiIndex, ...]
        The indices, sorted by total degree and then lexicographically.
    """
    indices = itertools.product(*(range(bound + 1) for bound in order))
    return tuple(sorted(indices, key=lambda index: (sum(index), index)))


def _below(index: MultiIndex) -> Iterator[MultiIndex]:
    """Every multi-index componentwise at most ``index``.

    Parameters
    ----------
    index : MultiIndex
        The upper corner.

    Yields
    ------
    MultiIndex
        Each index in the box below it.
    """
    yield from itertools.product(*(range(bound + 1) for bound in index))


def _minus(left: MultiIndex, right: MultiIndex) -> MultiIndex:
    return tuple(a - b for a, b in zip(left, right, strict=True))


class Jet:
    """A batched truncated Taylor polynomial in several variables.

    Parameters
    ----------
    order : MultiIndex
        The per-variable order bound.
    coefficients : dict[MultiIndex, torch.Tensor]
        The Taylor coefficients. A missing coefficient is zero.
    """

    __slots__ = ("coefficients", "order")

    def __init__(
        self, order: MultiIndex, coefficients: dict[MultiIndex, torch.Tensor]
    ) -> None:
        self.order = order
        self.coefficients = coefficients

    @classmethod
    def constant(cls, order: MultiIndex, value: torch.Tensor) -> Jet:
        """The jet of a constant.

        Parameters
        ----------
        order : MultiIndex
            The order bound.
        value : torch.Tensor
            The constant's value at every batch element.

        Returns
        -------
        Jet
            The jet with only a constant coefficient.
        """
        return cls(order, {(0,) * len(order): value})

    @classmethod
    def variable(cls, order: MultiIndex, axis: int, value: torch.Tensor) -> Jet:
        """The jet of one coordinate function.

        Parameters
        ----------
        order : MultiIndex
            The order bound.
        axis : int
            Which variable the coordinate is.
        value : torch.Tensor
            The coordinate's value at every batch element.

        Returns
        -------
        Jet
            ``value + t_axis``, truncated to the order bound.

        Raises
        ------
        IndexError
            If ``axis`` names no variable.
        """
        if not 0 <= axis < len(order):
            raise IndexError(f"jet variable {axis} outside {len(order)} variables")
        zero: MultiIndex = (0,) * len(order)
        coefficients: dict[MultiIndex, torch.Tensor] = {zero: value}
        if order[axis] > 0:
            unit = tuple(1 if position == axis else 0 for position in range(len(order)))
            coefficients[unit] = torch.ones_like(value)
        return cls(order, coefficients)

    @property
    def value(self) -> torch.Tensor:
        """The constant coefficient, the function's value.

        Returns
        -------
        torch.Tensor
            The value at every batch element.
        """
        return self.coefficients[(0,) * len(self.order)]

    def coefficient(self, index: MultiIndex) -> torch.Tensor | None:
        """One Taylor coefficient, or ``None`` when it is zero.

        Parameters
        ----------
        index : MultiIndex
            The multi-index.

        Returns
        -------
        torch.Tensor | None
            The coefficient.
        """
        return self.coefficients.get(index)

    def derivative(self, index: MultiIndex) -> torch.Tensor:
        """One partial derivative, ``alpha!`` times its coefficient.

        Parameters
        ----------
        index : MultiIndex
            The multi-index of the derivative.

        Returns
        -------
        torch.Tensor
            The derivative at every batch element.
        """
        factor = math.prod(math.factorial(part) for part in index)
        value = self.coefficients.get(index)
        if value is None:
            return torch.zeros_like(self.value)
        return value * factor

    def map(self, function: Callable[[torch.Tensor], torch.Tensor]) -> Jet:
        """Apply a linear map to every coefficient.

        Parameters
        ----------
        function : Callable[[torch.Tensor], torch.Tensor]
            A map linear over the coefficients, such as indexing a subset.

        Returns
        -------
        Jet
            The mapped jet.
        """
        return Jet(
            self.order,
            {index: function(value) for index, value in self.coefficients.items()},
        )

    def where(self, mask: torch.Tensor, other: Jet) -> Jet:
        """Choose this jet where ``mask`` holds and ``other`` elsewhere.

        Parameters
        ----------
        mask : torch.Tensor
            A Boolean tensor of the value's shape.
        other : Jet
            The jet chosen where ``mask`` fails, of the same order.

        Returns
        -------
        Jet
            The elementwise choice; a coefficient absent from one side is
            zero there.
        """
        coefficients: dict[MultiIndex, torch.Tensor] = {}
        for index in set(self.coefficients) | set(other.coefficients):
            mine = self.coefficients.get(index)
            theirs = other.coefficients.get(index)
            if mine is None:
                mine = torch.zeros_like(self.value)
            if theirs is None:
                theirs = torch.zeros_like(self.value)
            coefficients[index] = torch.where(mask, mine, theirs)
        return Jet(self.order, coefficients)

    def __add__(self, other: Jet | torch.Tensor | float) -> Jet:
        if not isinstance(other, Jet):
            coefficients = dict(self.coefficients)
            zero = (0,) * len(self.order)
            coefficients[zero] = coefficients[zero] + other
            return Jet(self.order, coefficients)
        coefficients = dict(self.coefficients)
        for index, value in other.coefficients.items():
            present = coefficients.get(index)
            coefficients[index] = value if present is None else present + value
        return Jet(self.order, coefficients)

    __radd__ = __add__

    def __neg__(self) -> Jet:
        return Jet(
            self.order, {index: -value for index, value in self.coefficients.items()}
        )

    def __sub__(self, other: Jet | torch.Tensor | float) -> Jet:
        return self + (-other)

    def __rsub__(self, other: torch.Tensor | float) -> Jet:
        return (-self) + other

    def __mul__(self, other: Jet | torch.Tensor | float) -> Jet:
        if not isinstance(other, Jet):
            return Jet(
                self.order,
                {index: value * other for index, value in self.coefficients.items()},
            )
        coefficients: dict[MultiIndex, torch.Tensor] = {}
        for left, left_value in self.coefficients.items():
            for right, right_value in other.coefficients.items():
                index = tuple(a + b for a, b in zip(left, right, strict=True))
                if any(part > bound for part, bound in zip(index, self.order)):
                    continue
                product = left_value * right_value
                present = coefficients.get(index)
                coefficients[index] = product if present is None else present + product
        return Jet(self.order, coefficients)

    __rmul__ = __mul__

    def reciprocal(self) -> Jet:
        """The jet of ``1 / f``.

        Returns
        -------
        Jet
            Coefficients from ``sum_{beta <= alpha} f_beta h_{alpha - beta} = [alpha = 0]``.
        """
        zero = (0,) * len(self.order)
        inverse = 1.0 / self.value
        result: dict[MultiIndex, torch.Tensor] = {zero: inverse}
        for index in _box(self.order)[1:]:
            total: torch.Tensor | None = None
            for part in _below(index):
                if part == zero:
                    continue
                factor = self.coefficients.get(part)
                rest = result.get(_minus(index, part))
                if factor is None or rest is None:
                    continue
                term = factor * rest
                total = term if total is None else total + term
            if total is not None:
                result[index] = -total * inverse
        return Jet(self.order, result)

    def __truediv__(self, other: Jet | torch.Tensor | float) -> Jet:
        if not isinstance(other, Jet):
            return self * (1.0 / other)
        return self * other.reciprocal()

    def __rtruediv__(self, other: torch.Tensor | float) -> Jet:
        return self.reciprocal() * other

    def compose(self, taylor: tuple[torch.Tensor, ...]) -> Jet:
        """Compose a univariate function with this jet.

        Parameters
        ----------
        taylor : tuple[torch.Tensor, ...]
            The Taylor coefficients ``g^{(k)}(f_0) / k!`` of the outer
            function ``g`` at this jet's value, for ``k`` from zero through
            the jet's total degree.

        Returns
        -------
        Jet
            The jet of ``g(f)``: ``sum_k g_k (f - f_0)^k``.

        Raises
        ------
        ValueError
            If fewer coefficients than the total degree plus one are given.
        """
        degree = sum(self.order)
        if len(taylor) < degree + 1:
            raise ValueError(
                f"composition needs {degree + 1} Taylor coefficients, got {len(taylor)}"
            )
        zero = (0,) * len(self.order)
        offset = Jet(
            self.order,
            {
                index: value
                for index, value in self.coefficients.items()
                if index != zero
            },
        )
        result = Jet.constant(self.order, taylor[0] + torch.zeros_like(self.value))
        power: Jet | None = None
        for k in range(1, degree + 1):
            power = offset if power is None else power * offset
            if not power.coefficients:
                break
            result = result + power * taylor[k]
        return result

    def exp(self) -> Jet:
        """The jet of ``exp(f)``.

        Returns
        -------
        Jet
            The composed jet.
        """
        base = torch.exp(self.value)
        degree = sum(self.order)
        return self.compose(tuple(base / math.factorial(k) for k in range(degree + 1)))

    def expm1(self) -> Jet:
        """The jet of ``exp(f) - 1``, accurate when ``f`` is near zero.

        Returns
        -------
        Jet
            The composed jet.
        """
        base = torch.exp(self.value)
        degree = sum(self.order)
        return self.compose(
            (torch.expm1(self.value),)
            + tuple(base / math.factorial(k) for k in range(1, degree + 1))
        )

    def log(self) -> Jet:
        """The jet of ``log(f)``.

        Returns
        -------
        Jet
            The composed jet.
        """
        value = self.value
        degree = sum(self.order)
        return self.compose(
            (torch.log(value),)
            + tuple((-1.0) ** (k + 1) / (k * value**k) for k in range(1, degree + 1))
        )

    def log1p(self) -> Jet:
        """The jet of ``log(1 + f)``, accurate when ``f`` is near zero.

        Returns
        -------
        Jet
            The composed jet.
        """
        value = 1.0 + self.value
        degree = sum(self.order)
        return self.compose(
            (torch.log1p(self.value),)
            + tuple((-1.0) ** (k + 1) / (k * value**k) for k in range(1, degree + 1))
        )

    def lgamma(self) -> Jet:
        """The jet of the log-gamma function of a positive argument.

        Returns
        -------
        Jet
            The composed jet, with coefficients ``psi^{(k-1)}(f_0) / k!``.
        """
        value = self.value
        degree = sum(self.order)
        return self.compose(
            (torch.lgamma(value),)
            + tuple(
                _polygamma_order(k - 1, value) / math.factorial(k)
                for k in range(1, degree + 1)
            )
        )

    def lgamma1p(self) -> Jet:
        """The jet of ``log Gamma(1 + f)``, accurate when ``f`` is near zero.

        Returns
        -------
        Jet
            The composed jet.
        """
        value = self.value
        degree = sum(self.order)
        return self.compose(
            (lgamma1p_value(value),)
            + tuple(
                _polygamma_order(k - 1, 1.0 + value) / math.factorial(k)
                for k in range(1, degree + 1)
            )
        )

    def polygamma(self, n: int) -> Jet:
        """The jet of the polygamma function ``psi^{(n)}`` of a positive argument.

        Parameters
        ----------
        n : int
            The order; ``0`` is the digamma function.

        Returns
        -------
        Jet
            The composed jet, with coefficients ``psi^{(n+k)}(f_0) / k!``.
        """
        value = self.value
        degree = sum(self.order)
        return self.compose(
            tuple(
                _polygamma_order(n + k, value) / math.factorial(k)
                for k in range(degree + 1)
            )
        )

    def magnitude(self) -> torch.Tensor:
        """The largest coefficient magnitude at each batch element.

        Returns
        -------
        torch.Tensor
            ``max_alpha |c_alpha|``.
        """
        return torch.stack([value.abs() for value in self.coefficients.values()]).amax(
            dim=0
        )


__all__ = ["Jet", "MultiIndex"]
