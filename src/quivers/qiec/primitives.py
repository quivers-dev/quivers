"""The closed registry of pure primitives QIEC values may apply.

A primitive is nominal: it has a stable identity derived from its name, a
fixed monomorphic signature, and a capability tag a backend either
supports or refuses. Overloading is a surface concern: a source ``+`` on
two integers lowers to ``add_int`` and on two reals to ``add_real``, so
the kernel never has to choose an implementation by inspecting a runtime
value.

The implementations here are what the reference machine runs. They take
the run's `NumberDomain` and their arguments as the machine holds them,
numbers as tensors, and keep every gradient: a primitive applied to a
tensor of positions is applied entrywise by torch's own broadcasting. A
partial primitive refuses an argument outside its domain rather than
answering NaN: where its result is NaN and no argument it reads is (the
logarithm of a negative number, say), and where it divides by zero. The
probability primitives the compiled runtime shares are exported by name.
The host scalar helpers below them compute the same functions on Python
numbers for the reference distribution backend.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import sys
from types import MappingProxyType
from typing import Literal

import didactic.api as dx
import torch

from quivers._positions import demand, depends_on_position
from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.identifiers import PrimitiveId
from quivers.qiec.canonical import LOG_WEIGHT
from quivers.qiec.numbers import NumberDomain, host_index
from quivers import special
from quivers.qiec.types import (
    BOOL,
    COMPLEX,
    INT,
    REAL,
    STRING,
    TypeExpr,
    TypeVariable,
)

type PrimitiveCapability = Literal[
    "arithmetic",
    "comparison",
    "strict-scalar-comparison",
    "strict-scalar-division",
    "boolean",
    "string",
    "conversion",
    "math",
    "special",
    "numerical-special",
    "activation",
    "weight",
    "probability",
    "rule-log-weight",
    "bounded-index",
    "structural-equality",
    "complex",
]
"""The feature a target must support to render a primitive.

``complex`` marks every primitive whose argument or result is ``Complex``:
a target renders them only when it declares complex scalars.
``numerical-special`` marks the special functions a host computes only
through a numerical library (the incomplete gamma and beta functions,
``polygamma``, the Bessel functions, the orthogonal polynomials and
spherical harmonics, and the log-space helpers that come with them): a
target renders them only when it declares that library.
"""


class PrimitiveSignature(QiecModel):
    """One primitive's name, types, and the capability a backend needs for it.

    Parameters
    ----------
    name
        The stable nominal name, such as ``"add_int"``.
    parameters
        The argument types, in order.
    result
        The result type.
    capability
        The feature a target must support to render the primitive.
    total
        Whether all well-typed arguments satisfy its domain. This proof
        permits eager branch selection; unproved primitives default to false.
    """

    name: str
    parameters: tuple[TypeExpr, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    capability: PrimitiveCapability
    total: bool = False

    @property
    def id(self) -> PrimitiveId:
        """The primitive's stable identity.

        Returns
        -------
        PrimitiveId
            An identity derived from the ``builtin`` namespace and the
            name, so the same primitive has the same identity in every
            module.
        """
        return PrimitiveId.derive("builtin", self.name)


def _observation_status(value: int) -> int:
    """Validate one recorded-outcome event code.

    Parameters
    ----------
    value : int
        Code minus one left, zero exact, one right, or two interval.

    Returns
    -------
    int
        The validated code unchanged.

    Raises
    ------
    ValueError
        If the value is not a nonboolean integer in the code set.
    """
    if type(value) is not int or value not in {-1, 0, 1, 2}:
        raise ValueError("observation_status requires integer codes -1, 0, 1, or 2")
    return value


def _interval_upper(lower: float, upper: float) -> float:
    """Validate an active interval's finite, strictly larger upper endpoint.

    Parameters
    ----------
    lower, upper : float
        Real endpoints; the lower endpoint may be infinite.

    Returns
    -------
    float
        The upper endpoint unchanged.

    Raises
    ------
    ValueError
        If an endpoint is boolean or nonreal, lower is NaN, or upper is
        nonfinite or does not exceed lower.
    """
    if (
        any(
            isinstance(value, bool) or not isinstance(value, int | float)
            for value in (lower, upper)
        )
        or math.isnan(lower)
        or not math.isfinite(upper)
        or upper <= lower
    ):
        raise ValueError(
            "interval_upper requires a finite upper endpoint greater than its lower endpoint"
        )
    return upper


def _positive_parameter(value: float) -> float:
    """Validate a finite, strictly positive scalar parameter.

    Parameters
    ----------
    value : float
        Candidate natural-scale parameter.

    Returns
    -------
    float
        The supplied parameter unchanged.

    Raises
    ------
    ValueError
        If the value is boolean, nonfinite, zero, or negative.
    """
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(
            "positive_parameter requires a finite strictly positive real value"
        )
    return value


def _log_probability(value: float) -> float:
    """Log a probability, retaining the zero-mass endpoint.

    Parameters
    ----------
    value : float
        Finite probability in the closed unit interval.

    Returns
    -------
    float
        Its logarithm, negative infinity at zero.

    Raises
    ------
    ValueError
        If the value is boolean, nonfinite, or outside the unit interval.
    """
    if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("log_probability requires a finite real value in [0, 1]")
    return math.log(value) if value else -math.inf


def _log1mexp(value: float) -> float:
    """Log a complementary exponential without cancellation.

    Parameters
    ----------
    value : float
        Nonpositive logarithm, including negative infinity.

    Returns
    -------
    float
        Log(1-exp(value)), negative infinity at zero and zero at -infinity.

    Raises
    ------
    ValueError
        If the value is boolean, NaN, or positive.
    """
    if isinstance(value, bool) or math.isnan(value) or value > 0:
        raise ValueError("log1mexp requires a nonpositive real value")
    if value == 0:
        return -math.inf
    if value > -math.log(2):
        return math.log(-math.expm1(value))
    return math.log1p(-math.exp(value))


def _log_ndtr(value: float) -> float:
    """Standard normal log CDF with a standard-library negative-tail kernel.

    Parameters
    ----------
    value : float
        Real argument, including either infinity.

    Returns
    -------
    float
        Standard normal log CDF. A Mills-ratio continued fraction avoids
        erfc underflow in the far negative tail.

    Raises
    ------
    ValueError
        If the value is boolean or NaN.
    """
    if isinstance(value, bool) or math.isnan(value):
        raise ValueError("log_ndtr requires a real value other than NaN")
    if value == math.inf:
        return 0.0
    if value == -math.inf:
        return -math.inf
    if value < -10:
        x = -value
        denominator = x
        for numerator in range(64, 0, -1):
            denominator = x + numerator / denominator
        return -0.5 * x * x - 0.5 * math.log(2 * math.pi) - math.log(denominator)
    if value > 0:
        return math.log1p(-0.5 * math.erfc(value / math.sqrt(2)))
    return math.log(0.5 * math.erfc(-value / math.sqrt(2)))


type Implementation = Callable[..., object]
"""The tensor implementation of one primitive.

It takes the run's `NumberDomain` and the primitive's arguments, numbers as
tensors and strings as strings, and returns the result in the same form.
"""


def _refuse_new_nan(
    name: str, result: torch.Tensor, *arguments: torch.Tensor
) -> torch.Tensor:
    """Refuse a result outside the real domain of a partial primitive.

    A partial primitive applied outside its domain gives NaN where none of
    its arguments is NaN: the logarithm of a negative number, the arcsine of
    a number above one, a fractional power of a negative number. That is a
    refusal, not a value, as the host arithmetic of every target treats it.

    Parameters
    ----------
    name : str
        The primitive.
    result : torch.Tensor
        Its result.
    *arguments : torch.Tensor
        Its numeric arguments.

    Returns
    -------
    torch.Tensor
        The result, unchanged.

    Raises
    ------
    ValueError
        If an entry is NaN and no argument entry it reads is.
    """
    new = torch.isnan(result)
    for argument in arguments:
        new = new & ~torch.isnan(argument)
    demand(~new, lambda: ValueError(f"{name} is applied outside its domain"))
    return result


def _refuse_zero_divisor(name: str, divisor: torch.Tensor) -> None:
    """Refuse a quotient by zero.

    Parameters
    ----------
    name : str
        The primitive.
    divisor : torch.Tensor
        The divisor.

    Raises
    ------
    ZeroDivisionError
        If an entry of the divisor is zero.
    """
    demand(divisor != 0, lambda: ZeroDivisionError(f"{name} divides by zero"))


def _partial(name: str, function: Callable[..., torch.Tensor]) -> Implementation:
    """A real primitive that refuses arguments outside its domain.

    Parameters
    ----------
    name : str
        The primitive.
    function : Callable[..., torch.Tensor]
        The torch function of its real arguments.

    Returns
    -------
    Implementation
        The implementation.
    """

    def apply(_domain: NumberDomain, *arguments: torch.Tensor) -> torch.Tensor:
        """Apply the function and refuse a result outside the domain.

        Parameters
        ----------
        _domain : NumberDomain
            The run's numbers, which the result's dtype already is.
        *arguments : torch.Tensor
            The arguments.

        Returns
        -------
        torch.Tensor
            The result.
        """
        return _refuse_new_nan(name, function(*arguments), *arguments)

    return apply


def _worker_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Replay the operand checks under the current gradient mode.

    Parameters
    ----------
    left, right
        Two real operands of a multiplication.

    Returns
    -------
    torch.Tensor
        The elementwise product.
    """
    # An opaque call hides the multiply from the graph's product-square-
    # mean fusion. Only the adjoint with a single varying factor needs it.
    if (
        left is right
        or not torch.is_grad_enabled()
        or type(left) is not torch.Tensor
        or type(right) is not torch.Tensor
        or left.requires_grad == right.requires_grad
        or left.ndim < 2
        or right.ndim != left.ndim
        or left.numel() * right.numel() < (1 << 23)
    ):
        return torch.mul(left, right)
    from quivers._traced import opaque_call
    from quivers.qiec.axis_kernels import _PRODUCT_TILE_BYTES, _bounded_product

    # numel(left) * numel(right) counts shared axes twice. Keep small
    # broadcasts visible too, even when both operands have a long axis.
    width = math.prod(map(max, left.shape, right.shape))
    if width * left.element_size() <= _PRODUCT_TILE_BYTES:
        return torch.mul(left, right)
    return opaque_call(_bounded_product, left, right)


def _total(function: Callable[..., torch.Tensor]) -> Implementation:
    """A primitive defined on every argument of its type.

    Parameters
    ----------
    function : Callable[..., torch.Tensor]
        The torch function of its arguments.

    Returns
    -------
    Implementation
        The implementation, ignoring the domain.
    """

    def apply(_domain: NumberDomain, *arguments: torch.Tensor) -> torch.Tensor:
        """Apply the function.

        Parameters
        ----------
        _domain : NumberDomain
            The run's numbers, unused.
        *arguments : torch.Tensor
            The arguments.

        Returns
        -------
        torch.Tensor
            The result.
        """
        return function(*arguments)

    return apply


def _real_sqrt(domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """Take the square root and refuse negative real inputs.

    Parameters
    ----------
    domain : NumberDomain
        The run's numeric domain.
    value : torch.Tensor
        The operand. An existing NaN propagates to the result.

    Returns
    -------
    torch.Tensor
        The square root in the run's domain.

    Raises
    ------
    ValueError
        If an input is negative.
    """
    if domain.is_exact:
        return _refuse_new_nan("sqrt", torch.sqrt(value), value)
    demand(~(value < 0), lambda: ValueError("sqrt is applied outside its domain"))
    return torch.sqrt(value)


def _strict_less(
    _domain: NumberDomain, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    """Compare two finite real primals off the equality boundary.

    Parameters
    ----------
    _domain : NumberDomain
        The numeric representation already used for both arguments.
    left, right : torch.Tensor
        The Real arguments to compare.

    Returns
    -------
    torch.Tensor
        Whether the left primal is strictly below the right one.

    Raises
    ------
    ValueError
        If the two primals are equal or either is nonfinite.
    """
    demand(
        torch.isfinite(left) & torch.isfinite(right) & (left != right),
        lambda: ValueError(
            "qiec-forward-comparison-boundary: strict comparison requires finite distinct primals"
        ),
    )
    return left < right


def _truncating_division(
    _domain: NumberDomain, dividend: torch.Tensor, divisor: torch.Tensor
) -> torch.Tensor:
    """Integer division rounding toward zero, as every host target does.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    dividend : torch.Tensor
        The number divided.
    divisor : torch.Tensor
        The number divided by.

    Returns
    -------
    torch.Tensor
        The quotient truncated toward zero.

    Raises
    ------
    ZeroDivisionError
        If the divisor is zero.
    """
    _refuse_zero_divisor("div_int", divisor)
    return torch.div(dividend, divisor, rounding_mode="trunc")


def _truncating_remainder(
    _domain: NumberDomain, dividend: torch.Tensor, divisor: torch.Tensor
) -> torch.Tensor:
    """The remainder of truncating division, carrying the dividend's sign.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    dividend : torch.Tensor
        The number divided.
    divisor : torch.Tensor
        The number divided by.

    Returns
    -------
    torch.Tensor
        ``dividend - divisor * trunc(dividend / divisor)``.

    Raises
    ------
    ZeroDivisionError
        If the divisor is zero.
    """
    _refuse_zero_divisor("mod_int", divisor)
    return torch.fmod(dividend, divisor)


def _quotient(
    _domain: NumberDomain, dividend: torch.Tensor, divisor: torch.Tensor
) -> torch.Tensor:
    """The real quotient, refused for a zero divisor.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    dividend : torch.Tensor
        The number divided.
    divisor : torch.Tensor
        The number divided by.

    Returns
    -------
    torch.Tensor
        ``dividend / divisor``.

    Raises
    ------
    ZeroDivisionError
        If the divisor is zero.
    """
    _refuse_zero_divisor("div_real", divisor)
    return dividend / divisor


def _strict_quotient(
    _domain: NumberDomain, dividend: torch.Tensor, divisor: torch.Tensor
) -> torch.Tensor:
    """Compute one finite ground coefficient of nominal forward division.

    Parameters
    ----------
    _domain : NumberDomain
        The machine's numeric representation, already used by the inputs.
    dividend, divisor : torch.Tensor
        The ground numerator and common ground primal divisor.

    Returns
    -------
    torch.Tensor
        Their quotient in the machine's Real representation.

    Raises
    ------
    ValueError
        If the ground divisor is zero or nonfinite, or the quotient is nonfinite.
    """
    demand(
        torch.isfinite(divisor) & (divisor != 0),
        lambda: ValueError(
            "qiec-forward-division-domain: division requires a finite nonzero primal divisor"
        ),
    )
    quotient = dividend / divisor
    demand(
        torch.isfinite(quotient),
        lambda: ValueError(
            "qiec-forward-division-range: a quotient coefficient is nonfinite at working precision"
        ),
    )
    return quotient


def _reciprocal(_domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """One over a number, refused at zero.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    value : torch.Tensor
        The number.

    Returns
    -------
    torch.Tensor
        ``1 / value``.

    Raises
    ------
    ZeroDivisionError
        If the number is zero.
    """
    _refuse_zero_divisor("reciprocal", value)
    return torch.reciprocal(value)


def _reciprocal_root(_domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """One over a square root, refused at zero and below.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    value : torch.Tensor
        The number.

    Returns
    -------
    torch.Tensor
        ``1 / sqrt(value)``.

    Raises
    ------
    ZeroDivisionError
        If the number is zero.
    ValueError
        If it is negative.
    """
    _refuse_zero_divisor("rsqrt", value)
    return _refuse_new_nan("rsqrt", torch.rsqrt(value), value)


def _power(
    _domain: NumberDomain, base: torch.Tensor, exponent: torch.Tensor
) -> torch.Tensor:
    """A real power, refused where it has no real value.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    base : torch.Tensor
        The base.
    exponent : torch.Tensor
        The exponent.

    Returns
    -------
    torch.Tensor
        ``base ** exponent``.

    Raises
    ------
    ZeroDivisionError
        If the base is zero and the exponent negative.
    ValueError
        If the base is negative and the exponent not an integer.
    """
    demand(
        (base != 0) | (exponent >= 0),
        lambda: ZeroDivisionError("pow_real raises zero to a negative power"),
    )
    return _refuse_new_nan("pow_real", torch.pow(base, exponent), base, exponent)


def _complex_quotient(
    _domain: NumberDomain, dividend: torch.Tensor, divisor: torch.Tensor
) -> torch.Tensor:
    """The complex quotient, refused for a zero divisor.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    dividend : torch.Tensor
        The number divided.
    divisor : torch.Tensor
        The number divided by.

    Returns
    -------
    torch.Tensor
        ``dividend / divisor``.

    Raises
    ------
    ZeroDivisionError
        If the divisor is zero.
    """
    _refuse_zero_divisor("div_complex", divisor)
    return dividend / divisor


def _complex_reciprocal(_domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """One over a complex number, refused at zero.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    value : torch.Tensor
        The number.

    Returns
    -------
    torch.Tensor
        ``1 / value``.

    Raises
    ------
    ZeroDivisionError
        If the number is zero.
    """
    _refuse_zero_divisor("reciprocal_complex", value)
    return torch.reciprocal(value)


def _complex_power(
    _domain: NumberDomain, base: torch.Tensor, exponent: torch.Tensor
) -> torch.Tensor:
    """The principal complex power ``exp(exponent * log(base))``.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    base : torch.Tensor
        The base.
    exponent : torch.Tensor
        The exponent.

    Returns
    -------
    torch.Tensor
        ``base ** exponent`` on the principal branch of the logarithm,
        with ``0 ** w = 0`` for ``Re(w) > 0`` and ``0 ** 0 = 1``.

    Raises
    ------
    ZeroDivisionError
        If the base is zero and the exponent's real part is negative, or
        zero with a nonzero imaginary part, where the power has no value.
    """
    demand(
        (base != 0) | (exponent.real > 0) | (exponent == 0),
        lambda: ZeroDivisionError(
            "pow_complex raises zero to an exponent whose real part is not positive"
        ),
    )
    return torch.pow(base, exponent)


def _make_complex(
    domain: NumberDomain, real: torch.Tensor, imaginary: torch.Tensor
) -> torch.Tensor:
    """The complex number with the given real and imaginary parts.

    Parameters
    ----------
    domain : NumberDomain
        The run's numbers, whose real dtype the parts take.
    real, imaginary : torch.Tensor
        The parts.

    Returns
    -------
    torch.Tensor
        ``real + i imaginary`` in the domain's complex dtype, keeping the
        gradient of both parts.
    """
    dtype = domain.real_dtype
    return torch.complex(real.to(dtype=dtype), imaginary.to(dtype=dtype))


def _polar(
    domain: NumberDomain, modulus: torch.Tensor, angle: torch.Tensor
) -> torch.Tensor:
    """The complex number with a modulus and an argument.

    Parameters
    ----------
    domain : NumberDomain
        The run's numbers.
    modulus : torch.Tensor
        The modulus, nonnegative.
    angle : torch.Tensor
        The argument in radians.

    Returns
    -------
    torch.Tensor
        ``modulus * (cos(angle) + i sin(angle))``.

    Raises
    ------
    ValueError
        If a modulus is negative.
    """
    demand(
        ~(modulus < 0),
        lambda: ValueError("polar takes a nonnegative modulus"),
    )
    dtype = domain.real_dtype
    return torch.polar(modulus.to(dtype=dtype), angle.to(dtype=dtype))


def _cis(domain: NumberDomain, angle: torch.Tensor) -> torch.Tensor:
    """The unit complex number ``cos(angle) + i sin(angle)``.

    Parameters
    ----------
    domain : NumberDomain
        The run's numbers.
    angle : torch.Tensor
        The angle in radians.

    Returns
    -------
    torch.Tensor
        ``exp(i angle)``.
    """
    dtype = domain.real_dtype
    angle = angle.to(dtype=dtype)
    return torch.complex(torch.cos(angle), torch.sin(angle))


def _to_complex(domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """A real number as the complex number with zero imaginary part.

    Parameters
    ----------
    domain : NumberDomain
        The run's numbers.
    value : torch.Tensor
        The real number.

    Returns
    -------
    torch.Tensor
        ``value + 0 i`` in the domain's complex dtype.
    """
    return value.to(dtype=domain.dtype("complex"))


def _real_part(_domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """The real part of a complex number.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    value : torch.Tensor
        The complex number.

    Returns
    -------
    torch.Tensor
        ``Re(value)``.
    """
    return torch.real(value)


def _imaginary_part(_domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """The imaginary part of a complex number.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    value : torch.Tensor
        The complex number.

    Returns
    -------
    torch.Tensor
        ``Im(value)``.
    """
    return torch.imag(value)


def _first_minimum(
    _domain: NumberDomain, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    """The smaller of two numbers, the first at a tie.

    The tie rule is the one of every selective reduction of the library:
    the first operand is selected, so it receives the whole gradient.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    left, right : torch.Tensor
        The operands.

    Returns
    -------
    torch.Tensor
        The selected operand.
    """
    return torch.where(left <= right, left, right)


def _first_maximum(
    _domain: NumberDomain, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    """The larger of two numbers, the first at a tie.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    left, right : torch.Tensor
        The operands.

    Returns
    -------
    torch.Tensor
        The selected operand.
    """
    return torch.where(left >= right, left, right)


def _select(
    _domain: NumberDomain,
    condition: torch.Tensor,
    chosen: torch.Tensor,
    other: torch.Tensor,
) -> torch.Tensor:
    """The first value where the condition holds, the second elsewhere.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    condition : torch.Tensor
        The truth value.
    chosen, other : torch.Tensor
        The values.

    Returns
    -------
    torch.Tensor
        The selected value, with the gradient of the selected operand only.
    """
    return torch.where(condition, chosen, other)


def _to_real(domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """An integer or truth value as a real number.

    Parameters
    ----------
    domain : NumberDomain
        The run's numbers.
    value : torch.Tensor
        The value.

    Returns
    -------
    torch.Tensor
        The value as the domain's real, exactly in an exact domain.
    """
    return domain.real_of(value)


def _to_integer(_domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """A truth value as an integer.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    value : torch.Tensor
        The truth value.

    Returns
    -------
    torch.Tensor
        ``1`` or ``0`` as ``int64``.
    """
    return value.to(dtype=torch.int64)


def _truncate_to_integer(_domain: NumberDomain, value: torch.Tensor) -> torch.Tensor:
    """A real number truncated toward zero, as an integer.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    value : torch.Tensor
        The real number.

    Returns
    -------
    torch.Tensor
        The integer part as ``int64``.

    Raises
    ------
    ValueError
        If the number is not finite.
    """
    demand(
        torch.isfinite(value),
        lambda: ValueError("real_to_int requires a finite real value"),
    )
    return torch.trunc(value).to(dtype=torch.int64)


def _to_string(_domain: NumberDomain, value: torch.Tensor) -> str:
    """An integer written in decimal.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    value : torch.Tensor
        The integer.

    Returns
    -------
    str
        Its decimal spelling; the integer is read as a host index, since a
        string is a host value.
    """
    return str(host_index(value, "int_to_string"))


def _string_relation(
    relation: Callable[[str, str], bool],
) -> Implementation:
    """A relation between strings as a primitive answering a truth value.

    Parameters
    ----------
    relation : Callable[[str, str], bool]
        The relation.

    Returns
    -------
    Implementation
        The implementation.
    """

    def apply(domain: NumberDomain, left: str, right: str) -> torch.Tensor:
        """Relate two strings.

        Parameters
        ----------
        domain : NumberDomain
            The run's numbers, which hold the truth value.
        left, right : str
            The strings.

        Returns
        -------
        torch.Tensor
            Whether the relation holds.
        """
        return domain.number("truth", relation(left, right))

    return apply


def _concatenate(_domain: NumberDomain, left: str, right: str) -> str:
    """Two strings, one after the other.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    left, right : str
        The strings.

    Returns
    -------
    str
        Their concatenation.
    """
    return left + right


def _quote(_domain: NumberDomain, text: str) -> str:
    """A string written as a literal: between double quotes, escaped.

    A backslash and a double quote are each written after a backslash,
    and every other character as itself, so two strings quote alike
    exactly when they are equal, and a quoted string ends at the first
    unescaped double quote. A rendering that writes strings this way
    among other text is thus injective.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused.
    text : str
        The string.

    Returns
    -------
    str
        The literal.
    """
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


STRING_HASH_OFFSET = 0x811C9DC5
"""The FNV-1a offset basis of `string_hash`."""

STRING_HASH_PRIME = 0x01000193
"""The FNV-1a prime of `string_hash`."""


def string_hash_value(text: str) -> int:
    """The 32-bit FNV-1a hash of a string's UTF-8 bytes, as a nonnegative int.

    Parameters
    ----------
    text : str
        The string.

    Returns
    -------
    int
        The hash with its top bit cleared, so it lies in ``[0, 2**31)`` and
        every target's integers hold it exactly.
    """
    value = STRING_HASH_OFFSET
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * STRING_HASH_PRIME) & 0xFFFFFFFF
    return value & 0x7FFFFFFF


def _string_hash(domain: NumberDomain, text: str) -> torch.Tensor:
    """Hash a string.

    Parameters
    ----------
    domain : NumberDomain
        The run's numbers, which hold the hash.
    text : str
        The string.

    Returns
    -------
    torch.Tensor
        `string_hash_value` of the string, as an integer.
    """
    return domain.number("integer", string_hash_value(text))


def _string_compare(domain: NumberDomain, left: str, right: str) -> torch.Tensor:
    """Order two strings lexicographically by their UTF-8 bytes.

    Parameters
    ----------
    domain : NumberDomain
        The run's numbers, which hold the answer.
    left, right : str
        The strings.

    Returns
    -------
    torch.Tensor
        ``-1``, ``0``, or ``1`` as ``left`` precedes, equals, or follows
        ``right``; the UTF-8 byte order is the order of code points.
    """
    a, b = left.encode("utf-8"), right.encode("utf-8")
    return domain.number("integer", (a > b) - (a < b))


def observation_weight(value: torch.Tensor) -> torch.Tensor:
    """Validate finite, nonnegative observation weights.

    Parameters
    ----------
    value : torch.Tensor
        A floating tensor of coefficients multiplying log densities.

    Returns
    -------
    torch.Tensor
        The supplied value, unchanged and retaining its gradient.

    Raises
    ------
    ValueError
        If a weight is nonfinite or negative, or the tensor is not real.
    """
    error = ValueError("observation weights must be finite and nonnegative real values")
    if not value.is_floating_point():
        raise error
    demand(torch.isfinite(value) & (value >= 0), lambda: error)
    return value


def observation_status(value: torch.Tensor) -> torch.Tensor:
    """Validate recorded-outcome event codes.

    Parameters
    ----------
    value : torch.Tensor
        Integer codes from minus one through two.

    Returns
    -------
    torch.Tensor
        The codes, unchanged.

    Raises
    ------
    ValueError
        If the tensor is not of integers or a code is outside the set.
    """
    error = ValueError("observation_status requires integer codes -1, 0, 1, or 2")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise error
    demand((value >= -1) & (value <= 2), lambda: error)
    return value


def interval_upper(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Validate an active interval's finite, strictly larger upper endpoint.

    Parameters
    ----------
    lower, upper : torch.Tensor
        Real endpoints; the lower endpoint may be infinite.

    Returns
    -------
    torch.Tensor
        The upper endpoint broadcast to both shapes, with its gradient.

    Raises
    ------
    ValueError
        If an endpoint is not real, the lower is NaN, or the upper is not
        finite or does not exceed the lower.
    """
    if any(
        value.dtype == torch.bool or not value.is_floating_point()
        for value in (lower, upper)
    ):
        raise ValueError("interval_upper requires real endpoints")
    demand(
        ~lower.isnan() & upper.isfinite() & (upper > lower),
        lambda: ValueError(
            "interval_upper requires a finite upper endpoint greater than its lower endpoint"
        ),
    )
    shape = torch.broadcast_shapes(lower.shape, upper.shape)
    return upper if upper.shape == shape else upper.expand(shape)


def _finite_parameter(value: torch.Tensor) -> torch.Tensor:
    """Check a finite real parameter and retain its original tangent.

    Parameters
    ----------
    value : torch.Tensor
        The candidate real parameter.

    Returns
    -------
    torch.Tensor
        The validated value, unchanged.

    Raises
    ------
    ValueError
        If an entry is infinite or NaN or the dtype is not real.
    """
    if not value.is_floating_point():
        raise ValueError("finite_parameter requires real values")
    demand(
        torch.isfinite(value),
        lambda: ValueError("finite_parameter requires finite real values"),
    )
    return value


def _check_index_range(
    _domain: NumberDomain, index: torch.Tensor, extent: torch.Tensor
) -> torch.Tensor:
    """Check each coordinate against its factor's extent.

    Parameters
    ----------
    _domain : NumberDomain
        The run's numbers, unused for this integer check.
    index : torch.Tensor
        The coordinates to check.
    extent : torch.Tensor
        The size of the destination factor.

    Returns
    -------
    torch.Tensor
        The index, unchanged at every valid position.

    Raises
    ------
    ValueError
        If a coordinate is outside the extent.
    """

    def outside() -> ValueError:
        """Return the index-range diagnostic at the point of use.

        Returns
        -------
        ValueError
            The error for the attempted coordinate.
        """
        return ValueError("product index coordinate is outside its factor extent")

    if index.numel():
        # The generated extent is static. There is no valid placeholder
        # to pass downstream for a nonempty map into an empty product.
        demand(extent > 0, outside)
    valid = (index >= 0) & (index < extent)
    demand(valid, outside)
    # A deferred position failure must not flow through arbitrary arithmetic.
    return torch.where(valid, index, 0)


def positive_parameter(value: torch.Tensor) -> torch.Tensor:
    """Validate a positive real parameter without changing it.

    Parameters
    ----------
    value : torch.Tensor
        Natural-scale parameters.

    Returns
    -------
    torch.Tensor
        The value, unchanged and retaining its gradient.

    Raises
    ------
    ValueError
        If a value is not real, not finite, zero, or negative.
    """
    valid = (
        torch.isfinite(value) & (value > 0)
        if value.is_floating_point()
        else torch.zeros_like(value, dtype=torch.bool)
    )

    def refusal() -> ValueError:
        """The error, naming the invalid entries a run of one position has.

        Returns
        -------
        ValueError
            The error.
        """
        message = "positive_parameter requires finite strictly positive real values"
        if depends_on_position(valid):
            return ValueError(message)
        found = (~valid).nonzero(as_tuple=False)[:16].detach().cpu().tolist()
        return ValueError(f"{message}; invalid tensor positions {found}")

    demand(valid, refusal)
    return value


def log_probability(value: torch.Tensor) -> torch.Tensor:
    """Log probabilities, negative infinity at zero.

    Parameters
    ----------
    value : torch.Tensor
        Finite real probabilities in the closed unit interval.

    Returns
    -------
    torch.Tensor
        Their logarithms. The zero endpoint is masked before the logarithm,
        so its inactive derivative does not leak.

    Raises
    ------
    ValueError
        If a value is not real, not finite, or outside [0, 1].
    """
    error = ValueError("log_probability requires finite real values in [0, 1]")
    if not value.is_floating_point():
        raise error
    demand(torch.isfinite(value) & (value >= 0) & (value <= 1), lambda: error)
    positive = value > 0
    safe = torch.where(positive, value, torch.ones_like(value))
    return torch.where(positive, safe.log(), -torch.inf)


def _require_rule_log_weight(
    _domain: NumberDomain, value: torch.Tensor
) -> torch.Tensor:
    """Require a finite application weight or exact additive zero.

    Parameters
    ----------
    _domain : NumberDomain
        The number domain, unchanged.
    value : torch.Tensor
        A scalar LogWeight from a checked rule computation.

    Returns
    -------
    torch.Tensor
        The same live weight.

    Raises
    ------
    ValueError
        If the weight is NaN or positive infinity.
    """
    demand(
        ~value.isnan() & ~value.isposinf(),
        lambda: ValueError("computed rule weight must be finite or negative infinity"),
    )
    return value


def log1mexp(value: torch.Tensor) -> torch.Tensor:
    """``log(1 - exp(value))`` without cancellation.

    Parameters
    ----------
    value : torch.Tensor
        Nonpositive real values, including negative infinity.

    Returns
    -------
    torch.Tensor
        Negative infinity at zero and zero at negative infinity; the two
        branches are evaluated at protected arguments only.

    Raises
    ------
    ValueError
        If a value is not real, NaN, or positive.
    """
    error = ValueError("log1mexp requires nonpositive real values")
    if not value.is_floating_point():
        raise error
    demand(~torch.isnan(value) & (value <= 0), lambda: error)
    interior = torch.isfinite(value) & (value < 0)
    safe = torch.where(interior, value, -torch.ones_like(value))
    near = safe > -math.log(2)
    near_arg = torch.where(near, safe, -torch.ones_like(safe))
    far_arg = torch.where(near, -torch.ones_like(safe), safe)
    result = torch.where(
        near, torch.log(-torch.expm1(near_arg)), torch.log1p(-far_arg.exp())
    )
    return torch.where(
        value == 0, -torch.inf, torch.where(value.isneginf(), 0.0, result)
    )


def log_ndtr(value: torch.Tensor) -> torch.Tensor:
    """The standard normal log distribution function.

    Parameters
    ----------
    value : torch.Tensor
        Real values, including either infinity.

    Returns
    -------
    torch.Tensor
        Negative infinity at negative infinity, zero at infinity, with
        the infinite endpoints masked before the function is applied.

    Raises
    ------
    ValueError
        If a value is not real or is NaN.
    """
    error = ValueError("log_ndtr requires real values other than NaN")
    if not value.is_floating_point():
        raise error
    demand(~torch.isnan(value), lambda: error)
    safe = torch.where(torch.isfinite(value), value, torch.zeros_like(value))
    result = torch.special.log_ndtr(safe)
    return torch.where(
        value.isneginf(), -torch.inf, torch.where(value.isposinf(), 0.0, result)
    )


def scale_weight(coefficient: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
    """Multiply log weights, a zero coefficient absorbing any density.

    Parameters
    ----------
    coefficient : torch.Tensor
        The coefficient, a scalar or one per density position.
    density : torch.Tensor
        The log density at each position.

    Returns
    -------
    torch.Tensor
        The product, with zero-coefficient positions masked before the
        multiplication, so an infinite density there gives zero and no NaN
        gradient.
    """
    safe = torch.where(coefficient == 0, torch.zeros_like(density), density)
    return coefficient * safe


def _sign(value: torch.Tensor) -> torch.Tensor:
    """The sign of a number, with zero derivative.

    Parameters
    ----------
    value : torch.Tensor
        The argument.

    Returns
    -------
    torch.Tensor
        Minus one, zero, or one.
    """
    return torch.sign(value)


def _structural_equal(
    domain: NumberDomain, left: object, right: object
) -> torch.Tensor:
    """Compare values of a checked closed regular algebraic data type.

    Parameters
    ----------
    domain
        The number domain carrying the result as a scalar truth value.
    left, right
        Constructor values of the same checked type.

    Returns
    -------
    torch.Tensor
        Whether the values have the same constructors and fields.

    Raises
    ------
    ValueError
        If either host value fails to represent a constructor.
    """
    from quivers.qiec.evaluator import RuntimeConstructor

    if not isinstance(left, RuntimeConstructor) or not isinstance(
        right, RuntimeConstructor
    ):
        raise ValueError("structural equality requires constructor values")
    return domain.number("truth", left == right)


_STRUCTURAL_TYPE = TypeVariable(name="A")


def _signature(
    name: str,
    parameters: tuple[TypeExpr, ...],
    result: TypeExpr,
    capability: PrimitiveCapability,
    implementation: Implementation,
    *,
    total: bool = False,
) -> tuple[PrimitiveSignature, Implementation]:
    """Pair a signature with its tensor implementation.

    Parameters
    ----------
    name : str
        The primitive's name.
    parameters : tuple[TypeExpr, ...]
        The argument types.
    result : TypeExpr
        The result type.
    capability : PrimitiveCapability
        The feature tag.
    implementation : Implementation
        The implementation over machine values.
    total : bool
        Whether the primitive has no additional argument-domain restriction.

    Returns
    -------
    tuple[PrimitiveSignature, Implementation]
        The signature and implementation, ready for the tables below.
    """
    return PrimitiveSignature(
        name=name,
        parameters=parameters,
        result=result,
        capability=capability,
        total=total or capability in {"comparison", "boolean", "string"},
    ), implementation


_F = torch.nn.functional

_COMPLEX_ENTRIES: tuple[tuple[PrimitiveSignature, Implementation], ...] = (
    _signature("real_to_complex", (REAL,), COMPLEX, "complex", _to_complex, total=True),
    _signature("complex", (REAL, REAL), COMPLEX, "complex", _make_complex, total=True),
    _signature("polar", (REAL, REAL), COMPLEX, "complex", _polar),
    _signature("cis", (REAL,), COMPLEX, "complex", _cis, total=True),
    _signature("re", (COMPLEX,), REAL, "complex", _real_part, total=True),
    _signature("im", (COMPLEX,), REAL, "complex", _imaginary_part, total=True),
    _signature(
        "conj", (COMPLEX,), COMPLEX, "complex", _total(torch.conj_physical), total=True
    ),
    _signature(
        "abs_complex", (COMPLEX,), REAL, "complex", _total(torch.abs), total=True
    ),
    _signature("arg", (COMPLEX,), REAL, "complex", _total(torch.angle), total=True),
    _signature(
        "add_complex",
        (COMPLEX, COMPLEX),
        COMPLEX,
        "complex",
        _total(torch.add),
        total=True,
    ),
    _signature(
        "sub_complex",
        (COMPLEX, COMPLEX),
        COMPLEX,
        "complex",
        _total(torch.sub),
        total=True,
    ),
    _signature(
        "mul_complex",
        (COMPLEX, COMPLEX),
        COMPLEX,
        "complex",
        _total(torch.mul),
        total=True,
    ),
    _signature(
        "div_complex", (COMPLEX, COMPLEX), COMPLEX, "complex", _complex_quotient
    ),
    _signature(
        "neg_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.neg), total=True
    ),
    _signature(
        "eq_complex", (COMPLEX, COMPLEX), BOOL, "complex", _total(torch.eq), total=True
    ),
    _signature(
        "ne_complex", (COMPLEX, COMPLEX), BOOL, "complex", _total(torch.ne), total=True
    ),
    _signature("pow_complex", (COMPLEX, COMPLEX), COMPLEX, "complex", _complex_power),
    _signature(
        "exp_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.exp), total=True
    ),
    _signature(
        "log_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.log), total=True
    ),
    _signature(
        "sqrt_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.sqrt), total=True
    ),
    _signature(
        "square_complex",
        (COMPLEX,),
        COMPLEX,
        "complex",
        _total(torch.square),
        total=True,
    ),
    _signature(
        "reciprocal_complex", (COMPLEX,), COMPLEX, "complex", _complex_reciprocal
    ),
    _signature(
        "sin_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.sin), total=True
    ),
    _signature(
        "cos_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.cos), total=True
    ),
    _signature(
        "tan_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.tan), total=True
    ),
    _signature(
        "sinh_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.sinh), total=True
    ),
    _signature(
        "cosh_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.cosh), total=True
    ),
    _signature(
        "tanh_complex", (COMPLEX,), COMPLEX, "complex", _total(torch.tanh), total=True
    ),
    _signature(
        "select_complex",
        (BOOL, COMPLEX, COMPLEX),
        COMPLEX,
        "complex",
        _select,
        total=True,
    ),
)
"""The primitives of the complex field and its maps to and from the reals.

Ordering comparisons, ``min`` and ``max`` have no complex entry: ℂ has no
ordering compatible with its field operations, so ``z < w`` at ``Complex``
is refused at lowering rather than given an arbitrary meaning.
"""


def _host_tensor(
    function: Callable[[torch.Tensor], torch.Tensor],
) -> Callable[[torch.Tensor | float], torch.Tensor]:
    """A unary Torch function that also accepts a Python number.

    Parameters
    ----------
    function : Callable[[torch.Tensor], torch.Tensor]
        A function of one tensor.

    Returns
    -------
    Callable[[torch.Tensor | float], torch.Tensor]
        The function applied to its argument as a tensor of the default
        floating dtype.
    """

    def apply(argument: torch.Tensor | float) -> torch.Tensor:
        """Apply the function to the argument as a tensor.

        Parameters
        ----------
        argument : torch.Tensor | float
            A tensor or a number.

        Returns
        -------
        torch.Tensor
            The result.
        """
        if not isinstance(argument, torch.Tensor):
            argument = torch.as_tensor(argument, dtype=torch.get_default_dtype())
        return function(argument)

    return apply


NUMERICAL_SPECIAL_FUNCTIONS: Mapping[str, Callable[..., torch.Tensor]] = (
    MappingProxyType(
        {
            "gammainc": special.gammainc,
            "gammaincc": special.gammaincc,
            "log_gammainc": special.log_gammainc,
            "log_gammaincc": special.log_gammaincc,
            "betainc": special.betainc,
            "betaincc": special.betaincc,
            "log_betainc": special.log_betainc,
            "log_betaincc": special.log_betaincc,
            "polygamma": special.polygamma,
            "log_add": special.log_add,
            "log_diff": special.log_diff,
            "log1pexp": special.log1pexp,
            "xlogy": special.xlogy,
            "xlog1py": special.xlog1py,
            "ndtr": special.ndtr,
            "ndtri": _host_tensor(torch.special.ndtri),
            "erfcx": _host_tensor(torch.special.erfcx),
            "sinc": _host_tensor(torch.special.sinc),
            "finite": special.finite,
            "i0": _host_tensor(torch.special.i0),
            "i0e": _host_tensor(torch.special.i0e),
            "i1": _host_tensor(torch.special.i1),
            "i1e": _host_tensor(torch.special.i1e),
            "legendre": special.legendre,
            "chebyshev_t": special.chebyshev_t,
            "chebyshev_u": special.chebyshev_u,
            "hermite": special.hermite,
            "hermite_e": special.hermite_e,
            "laguerre": special.laguerre,
            "gegenbauer": special.gegenbauer,
            "jacobi": special.jacobi,
            "assoc_legendre": special.assoc_legendre,
            "assoc_legendre_normalized": special.assoc_legendre_normalized,
            "sph_harm_real": special.sph_harm_real,
            "bernstein": special.bernstein,
        }
    )
)
"""The ``numerical-special`` functions by name, each a primitive and a builtin.

Each broadcasts tensors or numbers and gives NaN outside its domain.
"""

_NUMERICAL_SPECIAL_TYPES: Mapping[str, tuple[TypeExpr, ...]] = {
    **dict.fromkeys(
        ("gammainc", "gammaincc", "log_gammainc", "log_gammaincc"), (REAL, REAL)
    ),
    **dict.fromkeys(
        ("betainc", "betaincc", "log_betainc", "log_betaincc"), (REAL, REAL, REAL)
    ),
    **dict.fromkeys(("log_add", "log_diff", "xlogy", "xlog1py"), (REAL, REAL)),
    **dict.fromkeys(
        (
            "log1pexp",
            "ndtr",
            "ndtri",
            "erfcx",
            "sinc",
            "finite",
            "i0",
            "i0e",
            "i1",
            "i1e",
        ),
        (REAL,),
    ),
    **dict.fromkeys(
        ("polygamma", "legendre", "chebyshev_t", "chebyshev_u", "hermite", "hermite_e"),
        (INT, REAL),
    ),
    **dict.fromkeys(("laguerre", "gegenbauer"), (INT, REAL, REAL)),
    "jacobi": (INT, REAL, REAL, REAL),
    **dict.fromkeys(
        ("assoc_legendre", "assoc_legendre_normalized", "bernstein"), (INT, INT, REAL)
    ),
    "sph_harm_real": (INT, INT, REAL, REAL),
}
"""Each ``numerical-special`` primitive's argument types."""

#: The ``numerical-special`` primitives defined at every argument of their
#: types; the others refuse an argument at which they give NaN.
_NUMERICAL_SPECIAL_TOTAL = frozenset(
    {"log_add", "log1pexp", "ndtr", "erfcx", "sinc", "finite", "i0", "i0e", "i1", "i1e"}
)

_NUMERICAL_SPECIAL_ENTRIES: tuple[tuple[PrimitiveSignature, Implementation], ...] = (
    tuple(
        _signature(
            name,
            _NUMERICAL_SPECIAL_TYPES[name],
            BOOL if name == "finite" else REAL,
            "numerical-special",
            _total(function)
            if name in _NUMERICAL_SPECIAL_TOTAL
            else _partial(name, function),
            total=name in _NUMERICAL_SPECIAL_TOTAL,
        )
        for name, function in NUMERICAL_SPECIAL_FUNCTIONS.items()
    )
)

_ENTRIES: tuple[tuple[PrimitiveSignature, Implementation], ...] = (
    _signature(
        "check_index_range", (INT, INT), INT, "bounded-index", _check_index_range
    ),
    _signature("add_int", (INT, INT), INT, "arithmetic", _total(torch.add), total=True),
    _signature("sub_int", (INT, INT), INT, "arithmetic", _total(torch.sub), total=True),
    _signature("mul_int", (INT, INT), INT, "arithmetic", _total(torch.mul), total=True),
    _signature("div_int", (INT, INT), INT, "arithmetic", _truncating_division),
    _signature("mod_int", (INT, INT), INT, "arithmetic", _truncating_remainder),
    _signature("neg_int", (INT,), INT, "arithmetic", _total(torch.neg), total=True),
    _signature("abs_int", (INT,), INT, "arithmetic", _total(torch.abs), total=True),
    _signature("min_int", (INT, INT), INT, "arithmetic", _first_minimum, total=True),
    _signature("max_int", (INT, INT), INT, "arithmetic", _first_maximum, total=True),
    _signature(
        "add_real", (REAL, REAL), REAL, "arithmetic", _total(torch.add), total=True
    ),
    _signature(
        "sub_real", (REAL, REAL), REAL, "arithmetic", _total(torch.sub), total=True
    ),
    _signature(
        "mul_real",
        (REAL, REAL),
        REAL,
        "arithmetic",
        _total(_worker_product if sys.platform == "emscripten" else torch.mul),
        total=True,
    ),
    _signature("div_real", (REAL, REAL), REAL, "arithmetic", _quotient),
    _signature(
        "strict_div_real",
        (REAL, REAL),
        REAL,
        "strict-scalar-division",
        _strict_quotient,
    ),
    _signature("neg_real", (REAL,), REAL, "arithmetic", _total(torch.neg), total=True),
    _signature("abs_real", (REAL,), REAL, "arithmetic", _total(torch.abs), total=True),
    _signature(
        "min_real", (REAL, REAL), REAL, "arithmetic", _first_minimum, total=True
    ),
    _signature(
        "max_real", (REAL, REAL), REAL, "arithmetic", _first_maximum, total=True
    ),
    _signature("pow_real", (REAL, REAL), REAL, "math", _power),
    _signature("exp", (REAL,), REAL, "math", _partial("exp", torch.exp)),
    _signature("log", (REAL,), REAL, "math", _partial("log", torch.log)),
    _signature(
        "log_probability", (REAL,), REAL, "probability", _total(log_probability)
    ),
    _signature(
        "positive_parameter", (REAL,), REAL, "probability", _total(positive_parameter)
    ),
    _signature(
        "finite_parameter", (REAL,), REAL, "probability", _total(_finite_parameter)
    ),
    _signature(
        "observation_status", (INT,), INT, "probability", _total(observation_status)
    ),
    _signature(
        "interval_upper", (REAL, REAL), REAL, "probability", _total(interval_upper)
    ),
    _signature("log1mexp", (REAL,), REAL, "probability", _total(log1mexp)),
    _signature("log_ndtr", (REAL,), REAL, "probability", _total(log_ndtr)),
    _signature("sqrt", (REAL,), REAL, "math", _real_sqrt),
    _signature("eq_int", (INT, INT), BOOL, "comparison", _total(torch.eq)),
    _signature("ne_int", (INT, INT), BOOL, "comparison", _total(torch.ne)),
    _signature("lt_int", (INT, INT), BOOL, "comparison", _total(torch.lt)),
    _signature("le_int", (INT, INT), BOOL, "comparison", _total(torch.le)),
    _signature("gt_int", (INT, INT), BOOL, "comparison", _total(torch.gt)),
    _signature("ge_int", (INT, INT), BOOL, "comparison", _total(torch.ge)),
    _signature("eq_real", (REAL, REAL), BOOL, "comparison", _total(torch.eq)),
    _signature("ne_real", (REAL, REAL), BOOL, "comparison", _total(torch.ne)),
    _signature("lt_real", (REAL, REAL), BOOL, "comparison", _total(torch.lt)),
    _signature(
        "strict_lt_real", (REAL, REAL), BOOL, "strict-scalar-comparison", _strict_less
    ),
    _signature("le_real", (REAL, REAL), BOOL, "comparison", _total(torch.le)),
    _signature("gt_real", (REAL, REAL), BOOL, "comparison", _total(torch.gt)),
    _signature("ge_real", (REAL, REAL), BOOL, "comparison", _total(torch.ge)),
    _signature("eq_bool", (BOOL, BOOL), BOOL, "comparison", _total(torch.eq)),
    _signature("ne_bool", (BOOL, BOOL), BOOL, "comparison", _total(torch.ne)),
    _signature(
        "eq_string",
        (STRING, STRING),
        BOOL,
        "comparison",
        _string_relation(lambda a, b: a == b),
    ),
    _signature(
        "ne_string",
        (STRING, STRING),
        BOOL,
        "comparison",
        _string_relation(lambda a, b: a != b),
    ),
    _signature("and", (BOOL, BOOL), BOOL, "boolean", _total(torch.logical_and)),
    _signature("or", (BOOL, BOOL), BOOL, "boolean", _total(torch.logical_or)),
    _signature("not", (BOOL,), BOOL, "boolean", _total(torch.logical_not)),
    _signature("concat", (STRING, STRING), STRING, "string", _concatenate),
    _signature("string_hash", (STRING,), INT, "string", _string_hash),
    _signature("string_compare", (STRING, STRING), INT, "string", _string_compare),
    _signature("quote_string", (STRING,), STRING, "string", _quote),
    _signature("int_to_real", (INT,), REAL, "conversion", _to_real, total=True),
    _signature("int_to_string", (INT,), STRING, "conversion", _to_string),
    _signature("real_to_int", (REAL,), INT, "conversion", _truncate_to_integer),
    _signature("bool_to_real", (BOOL,), REAL, "conversion", _to_real),
    _signature("bool_to_int", (BOOL,), INT, "conversion", _to_integer, total=True),
    _signature("select_real", (BOOL, REAL, REAL), REAL, "boolean", _select),
    _signature("select_int", (BOOL, INT, INT), INT, "boolean", _select),
    _signature("expm1", (REAL,), REAL, "math", _partial("expm1", torch.expm1)),
    _signature("log1p", (REAL,), REAL, "math", _partial("log1p", torch.log1p)),
    _signature("log2", (REAL,), REAL, "math", _partial("log2", torch.log2)),
    _signature("log10", (REAL,), REAL, "math", _partial("log10", torch.log10)),
    _signature("rsqrt", (REAL,), REAL, "math", _reciprocal_root),
    _signature("square", (REAL,), REAL, "math", _total(torch.square)),
    _signature("sign", (REAL,), REAL, "math", _total(_sign)),
    _signature("reciprocal", (REAL,), REAL, "math", _reciprocal),
    _signature("sin", (REAL,), REAL, "math", _partial("sin", torch.sin)),
    _signature("cos", (REAL,), REAL, "math", _partial("cos", torch.cos)),
    _signature("tan", (REAL,), REAL, "math", _partial("tan", torch.tan)),
    _signature("asin", (REAL,), REAL, "math", _partial("asin", torch.asin)),
    _signature("acos", (REAL,), REAL, "math", _partial("acos", torch.acos)),
    _signature("atan", (REAL,), REAL, "math", _partial("atan", torch.atan)),
    _signature("sinh", (REAL,), REAL, "math", _partial("sinh", torch.sinh)),
    _signature("cosh", (REAL,), REAL, "math", _partial("cosh", torch.cosh)),
    _signature("tanh", (REAL,), REAL, "math", _partial("tanh", torch.tanh)),
    _signature("asinh", (REAL,), REAL, "math", _partial("asinh", torch.asinh)),
    _signature("acosh", (REAL,), REAL, "math", _partial("acosh", torch.acosh)),
    _signature("atanh", (REAL,), REAL, "math", _partial("atanh", torch.atanh)),
    _signature("floor", (REAL,), REAL, "math", _total(torch.floor)),
    _signature("ceil", (REAL,), REAL, "math", _total(torch.ceil)),
    _signature("round", (REAL,), REAL, "math", _total(torch.round)),
    _signature("trunc", (REAL,), REAL, "math", _total(torch.trunc)),
    _signature("erf", (REAL,), REAL, "special", _partial("erf", torch.erf)),
    _signature("erfc", (REAL,), REAL, "special", _partial("erfc", torch.erfc)),
    _signature("erfinv", (REAL,), REAL, "special", _partial("erfinv", torch.erfinv)),
    _signature("lgamma", (REAL,), REAL, "special", _partial("lgamma", torch.lgamma)),
    _signature("digamma", (REAL,), REAL, "special", _partial("digamma", torch.digamma)),
    *_NUMERICAL_SPECIAL_ENTRIES,
    _signature("sigmoid", (REAL,), REAL, "activation", _total(torch.sigmoid)),
    _signature("relu", (REAL,), REAL, "activation", _total(_F.relu)),
    _signature("relu6", (REAL,), REAL, "activation", _total(_F.relu6)),
    _signature("elu", (REAL,), REAL, "activation", _total(_F.elu)),
    _signature("selu", (REAL,), REAL, "activation", _total(_F.selu)),
    _signature("gelu", (REAL,), REAL, "activation", _total(_F.gelu)),
    _signature("silu", (REAL,), REAL, "activation", _total(_F.silu)),
    _signature("mish", (REAL,), REAL, "activation", _total(_F.mish)),
    _signature("softplus", (REAL,), REAL, "activation", _total(_F.softplus)),
    _signature("logsigmoid", (REAL,), REAL, "activation", _total(_F.logsigmoid)),
    _signature("softsign", (REAL,), REAL, "activation", _total(_F.softsign)),
    _signature(
        "observation_weight", (REAL,), REAL, "weight", _total(observation_weight)
    ),
    _signature("as_weight", (REAL,), LOG_WEIGHT, "weight", _total(torch.clone)),
    _signature(
        "require_rule_log_weight",
        (LOG_WEIGHT,),
        LOG_WEIGHT,
        "rule-log-weight",
        _require_rule_log_weight,
    ),
    _signature("weight_value", (LOG_WEIGHT,), REAL, "weight", _total(torch.clone)),
    _signature(
        "structural_equal",
        (_STRUCTURAL_TYPE, _STRUCTURAL_TYPE),
        BOOL,
        "structural-equality",
        _structural_equal,
        total=True,
    ),
    _signature(
        "add_weight",
        (LOG_WEIGHT, LOG_WEIGHT),
        LOG_WEIGHT,
        "weight",
        _total(torch.add),
    ),
    _signature(
        "scale_weight",
        (REAL, LOG_WEIGHT),
        LOG_WEIGHT,
        "weight",
        _total(scale_weight),
    ),
    *_COMPLEX_ENTRIES,
)


PRIMITIVES: Mapping[str, PrimitiveSignature] = MappingProxyType(
    {signature.name: signature for signature, _ in _ENTRIES}
)
"""Every primitive by name.

The mapping is closed: a name absent here is not a primitive, and no backend
may resolve one dynamically.
"""

IMPLEMENTATIONS: Mapping[str, Implementation] = MappingProxyType(
    {signature.name: implementation for signature, implementation in _ENTRIES}
)
"""The reference machine's tensor implementation of every primitive, by name."""


def primitive(name: str) -> PrimitiveSignature:
    """Look up a primitive by name.

    Parameters
    ----------
    name : str
        The nominal name.

    Returns
    -------
    PrimitiveSignature
        The primitive's signature.

    Raises
    ------
    KeyError
        If no primitive has the name. Callers turn this into a
        source-located diagnostic; the registry itself has no location to
        blame.
    """
    try:
        return PRIMITIVES[name]
    except KeyError as error:
        raise KeyError(f"unknown QIEC primitive {name!r}") from error


__all__ = [
    "IMPLEMENTATIONS",
    "Implementation",
    "NUMERICAL_SPECIAL_FUNCTIONS",
    "PRIMITIVES",
    "PrimitiveCapability",
    "PrimitiveSignature",
    "interval_upper",
    "log1mexp",
    "log_ndtr",
    "log_probability",
    "observation_status",
    "observation_weight",
    "positive_parameter",
    "primitive",
    "scale_weight",
]
