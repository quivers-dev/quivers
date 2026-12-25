"""Exact rational numbers for the reference machine.

The reference machine computes with tensors (`quivers.qiec.numbers`). A run
whose [`NumberDomain`][quivers.qiec.numbers.NumberDomain] is exact carries
its ``Real`` and ``LogWeight`` values as `RationalTensor`: a tensor whose
entries are signed infinities or exact rational numbers (`fractions.Fraction`). The machine is the
same machine; only its numbers differ. Every tensor operation that reaches a
rational tensor is evaluated exactly when the [field of rational
numbers](https://en.wikipedia.org/wiki/Rational_number) is closed under it
(the field operations, comparisons, rounding to an integer, structural
operations such as indexing, stacking and reshaping, and sums and products
along axes), and refused with `InexactOperation` otherwise. So an exact run
either returns the exact value of a computation or names the first
operation, such as ``exp`` or ``log``, whose result is in general not
rational.

Integers and truth values are exact in every run, so they stay ordinary
``int64`` and ``bool`` tensors; an operation mixing one with a rational tensor
reads its entries exactly. A floating operand that is not a rational tensor
carries no record of how it was rounded, so it is admitted only when every
entry is integral or infinite. A comparison can also test against NaN.

A host float enters an exact run as the shortest decimal that rounds to it
(`decimal_fraction`): the literal ``0.1`` is the rational ``1/10``, not the
binary fraction nearest to it. That is the decimal as written for any literal
of at most fifteen significant digits.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from fractions import Fraction
from functools import total_ordering
import math
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from quivers._lazy import lazy_module
from quivers._numpy_indices import _indices

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
else:
    # exact arithmetic loads NumPy only when it first builds an object array
    np = lazy_module("numpy")
    npt = lazy_module("numpy.typing")

type Entries = npt.NDArray[np.object_]
"""A numpy array of `fractions.Fraction` entries."""

type ExactScalar = Fraction | int | bool
"""A host scalar an exact run reads without rounding."""

type HostRational = Fraction | float | tuple["HostRational", ...]
"""A rational tensor as host data: fractions and signed infinities, possibly nested."""

type ExactInput = Entries | Fraction | int | float | bool | Sequence["ExactInput"]
"""Entries a rational tensor is built from: numbers (a float read by
`decimal_fraction`), nested sequences of them, or an object array."""

type DispatchArgument = (
    torch.Tensor
    | Entries
    | Fraction
    | int
    | float
    | bool
    | str
    | None
    | torch.dtype
    | torch.device
    | torch.layout
    | torch.memory_format
    | Sequence["DispatchArgument"]
)
"""An argument a dispatched tensor operation receives."""

type Operation = Callable[..., torch.Tensor | tuple[torch.Tensor, ...] | bool]
"""An exact implementation of one dispatched tensor operation."""

_ATEN = torch.ops.aten

NOMINAL_DTYPE = torch.float64
"""The dtype a rational tensor reports, so code asking whether a value is
floating reads it as a real number."""

NOT_CLOSED: frozenset[str] = frozenset(
    {
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "logaddexp",
        "logaddexp2",
        "logsumexp",
        "logcumsumexp",
        "logit",
        "sqrt",
        "rsqrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "erf",
        "erfc",
        "erfinv",
        "lgamma",
        "digamma",
        "polygamma",
        "mvlgamma",
        "sigmoid",
        "log_sigmoid_forward",
        "softplus",
        "gelu",
        "silu",
        "mish",
        "elu",
        "selu",
        "_softmax",
        "_log_softmax",
        "special_ndtr",
        "special_log_ndtr",
        "special_ndtri",
        "special_i0",
        "special_i0e",
        "special_i1",
        "special_i1e",
        "special_xlog1py",
        "xlogy",
        "linalg_cholesky_ex",
        "linalg_eigh",
        "linalg_inv_ex",
        "linalg_solve_ex",
    }
)
"""Operations whose result is in general not rational.

The rationals are not closed under them: ``exp(1)``, ``log(2)``,
``sqrt(2)`` and ``sigmoid(1)`` are irrational, and a Cholesky factor or an
eigendecomposition takes square roots. An exact run refuses each with this
reason. Every operation outside both this set and the exact table is refused
because no exact implementation is declared for it."""


class InexactOperation(ArithmeticError):
    """An exact run reached an operation it cannot evaluate exactly.

    Parameters
    ----------
    operation : str
        The operation's name, such as ``exp``.
    reason : str
        Why it has no exact result.
    """

    def __init__(self, operation: str, reason: str) -> None:
        super().__init__(f"exact rational arithmetic refuses {operation!r}: {reason}")
        self.operation = operation
        self.reason = reason


@total_ordering
class _Infinity(Enum):
    """The two endpoints of the extended rationals.

    Python promotes a fraction paired with a float to a float before
    arithmetic. A separate endpoint keeps even a fraction outside the
    floating range exact. Object arrays then use these same rules for
    scalar operations, reductions, and matrix products.
    """

    NEGATIVE = -math.inf
    POSITIVE = math.inf

    def __float__(self) -> float:
        return self.value

    def __int__(self) -> int:
        raise InexactOperation("int", "an infinity has no integer value")

    def __lt__(self, other: Fraction | int | _Infinity) -> bool:
        return self is _Infinity.NEGATIVE and other is not self

    def __neg__(self) -> _Infinity:
        return _Infinity(-self.value)

    def __abs__(self) -> _Infinity:
        return _Infinity.POSITIVE

    def __add__(self, other: Fraction | int | _Infinity) -> _Infinity:
        if other is -self:
            raise InexactOperation("add", "opposite infinities have no sum")
        return self

    __radd__ = __add__

    def __sub__(self, other: Fraction | int | _Infinity) -> _Infinity:
        if other is self:
            raise InexactOperation("sub", "equal infinities have no difference")
        return self

    def __rsub__(self, other: Fraction | int) -> _Infinity:
        return -self

    def __mul__(self, other: Fraction | int | _Infinity) -> _Infinity:
        if other == 0:
            raise InexactOperation("mul", "zero times an infinity is undefined")
        return -self if other < 0 else self

    __rmul__ = __mul__

    def __truediv__(self, other: Fraction | int | _Infinity) -> _Infinity:
        if isinstance(other, _Infinity) or other == 0:
            raise InexactOperation("div", "an infinity needs a finite nonzero divisor")
        return -self if other < 0 else self

    def __rtruediv__(self, other: Fraction | int) -> Fraction:
        return Fraction(0)


def _entry(value: ExactScalar | float | _Infinity) -> Fraction | _Infinity:
    if isinstance(value, _Infinity):
        return value
    if isinstance(value, float) and math.isinf(value):
        return _Infinity(value)
    return exact_scalar(value)


def _finite(operation: str, entries: Entries) -> Entries:
    if any(isinstance(item, _Infinity) for item in entries.flat):
        raise InexactOperation(
            operation, "an infinite operand has no finite quotient and remainder"
        )
    return entries


def decimal_fraction(value: float) -> Fraction:
    """The rational a host float stands for: its shortest decimal.

    Parameters
    ----------
    value : float
        A finite float.

    Returns
    -------
    Fraction
        The shortest decimal that rounds to ``value``, as a fraction.

    Raises
    ------
    InexactOperation
        If ``value`` is infinite or not a number, which no rational is.
    """
    if not math.isfinite(value):
        raise InexactOperation("float", f"{value!r} is not a rational number")
    return Fraction(repr(value))


def exact_scalar(value: ExactScalar | float) -> Fraction:
    """A host number as a fraction.

    Parameters
    ----------
    value : ExactScalar | float
        A fraction, integer, truth value, or float (read by
        `decimal_fraction`).

    Returns
    -------
    Fraction
        The number.
    """
    if isinstance(value, float):
        return decimal_fraction(value)
    return Fraction(value)


def _fraction_array(values: ExactInput) -> Entries:
    """An object array of extended rationals.

    Parameters
    ----------
    values : ExactInput
        Numbers or nested sequences of numbers.

    Returns
    -------
    Entries
        The array, with finite entries stored as fractions.
    """
    array = np.asarray(values, dtype=object)
    flat = [_entry(item) for item in array.reshape(-1)]
    result = np.empty(len(flat), dtype=object)
    result[:] = flat
    return result.reshape(array.shape)


class RationalTensor(torch.Tensor):
    """A tensor of exact rational numbers.

    It is a `torch.Tensor`, so the machine passes it wherever it passes a
    number; its entries live in a numpy object array of fractions, and
    every operation on it is evaluated exactly or refused (see the module
    documentation). It reports ``float64`` as its dtype and the CPU as its
    device, and it never requires a gradient. It is built from its
    entries, ``RationalTensor(entries)``.
    """

    _entries: Entries

    @classmethod
    def __torch_function__(
        cls,
        func: torch._ops.OpOverload,
        types: tuple[type, ...],
        args: tuple[DispatchArgument, ...] = (),
        kwargs: Mapping[str, DispatchArgument] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | bool:
        """Pass every function straight to dispatch, unwrapped.

        Parameters
        ----------
        func : torch._ops.OpOverload
            The function.
        types : tuple[type, ...]
            The tensor subclasses among the operands.
        args : tuple
            Positional operands.
        kwargs : Mapping | None
            Keyword operands.

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, ...] | bool
            The function's result, computed by `__torch_dispatch__`.
        """
        return torch._C._disabled_torch_function_impl(
            func, types, args, dict(kwargs or {})
        )

    @staticmethod
    def __new__(cls, entries: ExactInput) -> RationalTensor:
        """Wrap exact entries as a tensor.

        Parameters
        ----------
        entries : ExactInput
            The entries: fractions, integers, or floats read by
            `decimal_fraction`, nested to the tensor's shape.

        Returns
        -------
        RationalTensor
            The tensor.
        """
        array = _fraction_array(entries)
        tensor = torch.Tensor._make_wrapper_subclass(
            cls,
            array.shape,
            dtype=NOMINAL_DTYPE,
            device=torch.device("cpu"),
            requires_grad=False,
        )
        tensor._entries = array
        return tensor

    @property
    def entries(self) -> Entries:
        """The exact entries.

        Returns
        -------
        Entries
            A numpy object array of fractions, shaped like the tensor.
        """
        return self._entries

    def exact(self) -> HostRational:
        """The tensor as host data.

        Returns
        -------
        HostRational
            A fraction for a scalar, nested tuples of fractions otherwise.
        """
        return _nested(self._entries)

    def __repr__(self, *, tensor_contents: None = None) -> str:
        """Render the exact entries.

        Parameters
        ----------
        tensor_contents : None
            Unused; accepted for `torch.Tensor`'s signature.

        Returns
        -------
        str
            ``RationalTensor(...)`` with the entries as fractions.
        """
        return f"RationalTensor({_render(self.exact())})"

    def __reduce_ex__(
        self, protocol: object
    ) -> tuple[type[RationalTensor], tuple[HostRational]]:
        """Pickle by the exact entries.

        Parameters
        ----------
        protocol : object
            The pickle protocol.

        Returns
        -------
        tuple
            The class and its constructor argument.
        """
        return (RationalTensor, (self.exact(),))

    @classmethod
    def __torch_dispatch__(
        cls,
        func: torch._ops.OpOverload,
        types: tuple[type, ...],
        args: tuple[DispatchArgument, ...] = (),
        kwargs: Mapping[str, DispatchArgument] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | bool:
        """Evaluate one tensor operation exactly, or refuse it.

        Parameters
        ----------
        func : torch._ops.OpOverload
            The operation.
        types : tuple[type, ...]
            The tensor subclasses among the operands.
        args : tuple
            Positional operands.
        kwargs : Mapping | None
            Keyword operands.

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, ...] | bool
            The exact result.

        Raises
        ------
        InexactOperation
            If the rationals are not closed under the operation, it has no
            exact implementation, or an operand is a float that is not an
            exact integer.
        """
        name = func.overloadpacket.__name__
        in_place = name.endswith("_") and not name.startswith("_")
        base = name[:-1] if in_place else name
        options = dict(kwargs or {})
        if base in NOT_CLOSED:
            raise InexactOperation(base, "the rational numbers are not closed under it")
        implementation = _OPERATIONS.get(base)
        if implementation is None:
            raise InexactOperation(
                base, "no exact rational implementation is declared for it"
            )
        result = implementation(*args, **options)
        if in_place:
            target = args[0]
            if not isinstance(target, RationalTensor) or not isinstance(
                result, RationalTensor
            ):
                raise InexactOperation(
                    name,
                    "an in-place update writes rational entries only into a rational tensor",
                )
            target._entries = result.entries.reshape(target.entries.shape)
            return target
        return result


def _nested(array: Entries | Fraction | int | _Infinity) -> HostRational:
    """An object array, or one of its entries, as nested tuples of fractions.

    Parameters
    ----------
    array : Entries | Fraction | int
        The entries, or a single entry (iterating an object array yields
        its entries themselves, not zero-dimensional arrays).

    Returns
    -------
    HostRational
        A fraction for an entry or a zero-dimensional array.
    """
    if isinstance(array, _Infinity):
        return float(array)
    if not isinstance(array, np.ndarray):
        return exact_scalar(array)
    if array.ndim == 0:
        return _nested(array.item())
    return tuple(_nested(item) for item in array)


def _render(value: HostRational) -> str:
    """Render host rationals as ``p/q`` text.

    Parameters
    ----------
    value : HostRational
        A fraction or nested tuples of them.

    Returns
    -------
    str
        The text.
    """
    if not isinstance(value, tuple):
        return str(value)
    return "[" + ", ".join(_render(item) for item in value) + "]"


def entries_of(value: DispatchArgument) -> Entries:
    """The exact entries of one operand.

    Parameters
    ----------
    value : DispatchArgument
        A rational tensor, an integer or truth tensor, a floating tensor
        or float whose entries are integers, or a host fraction or integer.

    Returns
    -------
    Entries
        The entries as fractions.

    Raises
    ------
    InexactOperation
        If a floating operand has a NaN or a finite nonintegral entry,
        or the operand is not a number.
    """
    if isinstance(value, RationalTensor):
        return value.entries
    if isinstance(value, torch.Tensor):
        host = value.detach().cpu()
        if host.is_floating_point():
            if bool(torch.any(torch.isnan(host))):
                raise InexactOperation("float", "a NaN entry has no exact value")
            if not bool(torch.all(host == torch.trunc(host))):
                raise InexactOperation(
                    "float",
                    "a floating tensor whose entries are not all integers "
                    "carries rounding an exact run cannot account for",
                )
            # Casting to int64 would change both infinities and integers
            # outside its range. Convert each integral float directly.
            return _fraction_array(
                np.vectorize(lambda x: x if math.isinf(x) else int(x), otypes=[object])(
                    host.tolist()
                )
            )
        if host.is_complex():
            raise InexactOperation("complex", "a complex tensor is not rational")
        return _fraction_array(host.to(torch.int64).tolist())
    if isinstance(value, float):
        if math.isinf(value):
            return _fraction_array(value)
        if not value.is_integer():
            raise InexactOperation(
                "float",
                f"the float {value!r} carries rounding an exact run cannot account for",
            )
        return _fraction_array(int(value))
    if isinstance(value, Fraction | int | bool):
        return _fraction_array(value)
    raise InexactOperation(type(value).__name__, "the operand is not a number")


def _wrap(array: ExactInput) -> RationalTensor:
    """Wrap exact entries.

    Parameters
    ----------
    array : npt.ArrayLike
        The entries.

    Returns
    -------
    RationalTensor
        The tensor.
    """
    return RationalTensor(array)


def _truth(array: npt.ArrayLike) -> torch.Tensor:
    """A truth tensor from exact comparisons.

    Parameters
    ----------
    array : npt.ArrayLike
        Booleans.

    Returns
    -------
    torch.Tensor
        A ``bool`` tensor.
    """
    return torch.tensor(np.asarray(array, dtype=bool))


def _integers(array: npt.ArrayLike) -> torch.Tensor:
    """An ``int64`` tensor from exact integers.

    Parameters
    ----------
    array : npt.ArrayLike
        Integers.

    Returns
    -------
    torch.Tensor
        The tensor.
    """
    return torch.tensor(np.asarray(array, dtype=object).astype(np.int64))


def _scalar_alpha(alpha: DispatchArgument) -> Fraction:
    """The scale factor ``add`` and ``sub`` apply to their second operand.

    Parameters
    ----------
    alpha : DispatchArgument
        The factor.

    Returns
    -------
    Fraction
        The factor, exactly.
    """
    entries = entries_of(alpha)
    return exact_scalar(entries.item())


def _add(
    left: DispatchArgument, right: DispatchArgument, *, alpha: DispatchArgument = 1
) -> RationalTensor:
    return _wrap(entries_of(left) + _scalar_alpha(alpha) * entries_of(right))


def _sub(
    left: DispatchArgument, right: DispatchArgument, *, alpha: DispatchArgument = 1
) -> RationalTensor:
    return _wrap(entries_of(left) - _scalar_alpha(alpha) * entries_of(right))


def _rsub(
    left: DispatchArgument, right: DispatchArgument, *, alpha: DispatchArgument = 1
) -> RationalTensor:
    return _wrap(entries_of(right) - _scalar_alpha(alpha) * entries_of(left))


def _nonzero_divisor(divisor: Entries) -> Entries:
    """Refuse division by an exact zero.

    Parameters
    ----------
    divisor : Entries
        The divisors.

    Returns
    -------
    Entries
        The divisors.

    Raises
    ------
    InexactOperation
        If one is zero, whose quotient is no rational number.
    """
    if any(item == 0 for item in divisor.reshape(-1)):
        raise InexactOperation("div", "a quotient by zero is not a rational number")
    return divisor


def _div(
    left: DispatchArgument,
    right: DispatchArgument,
    *,
    rounding_mode: str | None = None,
) -> RationalTensor:
    a, b = entries_of(left), _nonzero_divisor(entries_of(right))
    if rounding_mode is not None:
        _finite("div", a)
        _finite("div", b)
    quotient = a / b
    if rounding_mode is None:
        return _wrap(quotient)
    if rounding_mode == "trunc":
        return _wrap(np.vectorize(math.trunc, otypes=[object])(quotient))
    return _wrap(np.vectorize(math.floor, otypes=[object])(quotient))


def _remainder(left: DispatchArgument, right: DispatchArgument) -> RationalTensor:
    divisor = _nonzero_divisor(entries_of(right))
    return _wrap(_finite("remainder", entries_of(left)) % _finite("remainder", divisor))


def _fmod(left: DispatchArgument, right: DispatchArgument) -> RationalTensor:
    dividend = _finite("fmod", entries_of(left))
    divisor = _finite("fmod", _nonzero_divisor(entries_of(right)))
    truncated = np.vectorize(math.trunc, otypes=[object])(dividend / divisor)
    return _wrap(dividend - truncated * divisor)


def _power(base: DispatchArgument, exponent: DispatchArgument) -> RationalTensor:
    powers = entries_of(exponent)
    if any(
        isinstance(item, Fraction) and item.denominator != 1
        for item in powers.reshape(-1)
    ):
        raise InexactOperation(
            "pow",
            "a rational power with a fractional exponent is in general irrational",
        )
    bases, exponents = np.broadcast_arrays(entries_of(base), powers)
    if any(b == 0 and e < 0 for b, e in zip(bases.reshape(-1), exponents.reshape(-1))):
        raise InexactOperation(
            "pow", "zero to a negative power is not a rational number"
        )

    def power(b: Fraction | _Infinity, e: Fraction | _Infinity) -> Fraction | _Infinity:
        if isinstance(e, _Infinity):
            if abs(b) < 1:
                return Fraction(0) if e > 0 else _Infinity.POSITIVE
            if b > 1:
                return _Infinity.POSITIVE if e > 0 else Fraction(0)
            raise InexactOperation("pow", "no unique limit at an infinite exponent")
        if isinstance(b, _Infinity):
            if e <= 0:
                return Fraction(int(e == 0))
            return b if int(e) % 2 else _Infinity.POSITIVE
        return b ** int(e)

    return _wrap(np.vectorize(power, otypes=[object])(bases, exponents))


def _unary(function: Callable[[Fraction], Fraction | int]) -> Operation:
    """Lift an exact scalar function to rational tensors.

    Parameters
    ----------
    function : Callable[[Fraction], Fraction | int]
        The function.

    Returns
    -------
    Operation
        The tensor operation.
    """

    def operation(value: DispatchArgument) -> RationalTensor:
        return _wrap(np.vectorize(function, otypes=[object])(entries_of(value)))

    return operation


def _sign(value: Fraction) -> int:
    return (value > 0) - (value < 0)


def _reciprocal(value: DispatchArgument) -> RationalTensor:
    return _wrap(Fraction(1) / _nonzero_divisor(entries_of(value)))


def _fractional_part(item: Fraction | _Infinity) -> Fraction:
    if isinstance(item, _Infinity):
        raise InexactOperation("frac", "an infinity has no fractional part")
    return item - math.trunc(item)


def _round(value: DispatchArgument, *, decimals: int = 0) -> RationalTensor:
    scale = Fraction(10) ** decimals
    return _wrap(
        np.vectorize(
            lambda item: (
                item
                if isinstance(item, _Infinity)
                else Fraction(round(item * scale)) / scale
            ),
            otypes=[object],
        )(entries_of(value))
    )


def _compare(function: Callable[[Entries, Entries], npt.ArrayLike]) -> Operation:
    """Lift an exact comparison to truth tensors.

    Parameters
    ----------
    function : Callable
        The comparison over object arrays.

    Returns
    -------
    Operation
        The tensor operation.
    """

    def operation(left: DispatchArgument, right: DispatchArgument) -> torch.Tensor:
        return _truth(function(_comparand(left), _comparand(right)))

    return operation


def _comparand(value: DispatchArgument) -> Entries:
    """The entries of a comparison's operand, infinities and NaN included.

    A rational compares with an infinity or a NaN exactly: every rational
    lies strictly between the two infinities, and a NaN is unordered, so
    only ``!=`` holds of it. Such a float is thus kept as itself among the
    operand's entries, while every other entry is read as `entries_of`
    reads it, refusing a finite float that is not an integer.

    Parameters
    ----------
    value : DispatchArgument
        The operand.

    Returns
    -------
    Entries
        Its entries, fractions and nonfinite floats.

    Raises
    ------
    InexactOperation
        If a finite floating entry is not an integer, or the operand is not
        a number.
    """
    if isinstance(value, RationalTensor):
        return np.vectorize(
            lambda x: float(x) if isinstance(x, _Infinity) else x, otypes=[object]
        )(value.entries)
    if isinstance(value, float) and not math.isfinite(value):
        return np.asarray(value, dtype=object)
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        host = value.detach().cpu()
        finite = torch.isfinite(host)
        if not bool(finite.all()):
            entries = np.asarray(host.tolist(), dtype=object)
            exact = entries_of(torch.where(finite, host, torch.zeros_like(host)))
            return np.where(finite.numpy(), exact, entries)
    return entries_of(value)


def _predicate(value: bool) -> Operation:
    """A constant truth tensor shaped like its operand.

    Parameters
    ----------
    value : bool
        The truth value every entry has.

    Returns
    -------
    Operation
        The tensor operation.
    """

    def operation(tensor: DispatchArgument) -> torch.Tensor:
        return torch.full(entries_of(tensor).shape, value, dtype=torch.bool)

    return operation


def _signbit(value: DispatchArgument) -> torch.Tensor:
    return _truth(np.vectorize(lambda item: item < 0, otypes=[bool])(entries_of(value)))


def _extreme(function: Callable[[Entries, Entries], Entries]) -> Operation:
    def operation(left: DispatchArgument, right: DispatchArgument) -> RationalTensor:
        return _wrap(function(entries_of(left), entries_of(right)))

    return operation


def _where(
    condition: DispatchArgument, left: DispatchArgument, right: DispatchArgument
) -> RationalTensor:
    if not isinstance(condition, torch.Tensor):
        raise InexactOperation("where", "the condition is not a truth tensor")
    mask = condition.detach().cpu().numpy().astype(bool)
    return _wrap(np.where(mask, entries_of(left), entries_of(right)))


def _clamp(
    value: DispatchArgument,
    min: DispatchArgument = None,  # noqa: A002
    max: DispatchArgument = None,  # noqa: A002
) -> RationalTensor:
    result = entries_of(value)
    if min is not None:
        result = np.maximum(result, entries_of(min))
    if max is not None:
        result = np.minimum(result, entries_of(max))
    return _wrap(result)


def _identity(
    value: DispatchArgument, *_rest: DispatchArgument, **_options: DispatchArgument
) -> RationalTensor:
    return _wrap(entries_of(value).copy())


def _to_copy(
    value: DispatchArgument,
    *,
    dtype: torch.dtype | None = None,
    **_options: DispatchArgument,
) -> torch.Tensor:
    entries = entries_of(value)
    if dtype is None or dtype.is_floating_point:
        return _wrap(entries.copy())
    if dtype == torch.bool:
        return _truth(np.vectorize(lambda item: item != 0, otypes=[bool])(entries))
    if dtype.is_complex:
        raise InexactOperation("to", "a complex dtype is not rational")
    return _integers(np.vectorize(int, otypes=[object])(entries)).to(dtype)


def _axes(dims: DispatchArgument, rank: int) -> tuple[int, ...]:
    """Normalize a reduction's axes.

    Parameters
    ----------
    dims : DispatchArgument
        ``None``, an axis, or a sequence of axes (an empty one meaning all).
    rank : int
        The operand's rank.

    Returns
    -------
    tuple[int, ...]
        The axes, nonnegative.
    """
    if dims is None:
        return tuple(range(rank))
    if isinstance(dims, int):
        return (dims % rank if rank else 0,)
    if isinstance(dims, Sequence) and not isinstance(dims, str):
        items = [item for item in dims if isinstance(item, int)]
        if not items:
            return tuple(range(rank))
        return tuple(item % rank for item in items)
    raise InexactOperation("reduce", f"unreadable axes {dims!r}")


def _reduction(function: Callable[..., Entries]) -> Operation:
    def operation(
        value: DispatchArgument,
        dim: DispatchArgument = None,
        keepdim: bool = False,
        *,
        dtype: torch.dtype | None = None,
    ) -> RationalTensor:
        entries = entries_of(value)
        axes = _axes(dim, entries.ndim)
        if entries.ndim == 0:
            return _wrap(entries.copy())
        return _wrap(function(entries, axis=axes, keepdims=keepdim))

    return operation


def _sum(entries: Entries, *, axis: tuple[int, ...], keepdims: bool) -> Entries:
    return np.sum(entries, axis=axis, keepdims=keepdims, initial=0)


def _prod(entries: Entries, *, axis: tuple[int, ...], keepdims: bool) -> Entries:
    return np.prod(entries, axis=axis, keepdims=keepdims, initial=1)


def _mean(entries: Entries, *, axis: tuple[int, ...], keepdims: bool) -> Entries:
    count = math.prod(entries.shape[item] for item in axis)
    if count == 0:
        raise InexactOperation(
            "mean", "a mean over no entries is not a rational number"
        )
    return _sum(entries, axis=axis, keepdims=keepdims) / count


def _prod_dim(
    value: DispatchArgument,
    dim: int | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> RationalTensor:
    """The exact product along one axis, or of every entry.

    Parameters
    ----------
    value : DispatchArgument
        The operand.
    dim : int | None
        The axis, or ``None`` for the product of every entry.
    keepdim : bool
        Whether the reduced axis is kept with extent one.
    dtype : torch.dtype | None
        The requested dtype; a rational result keeps its entries exact.

    Returns
    -------
    RationalTensor
        The product, one over no entries.
    """
    entries = entries_of(value)
    if entries.ndim == 0:
        return _wrap(entries.copy())
    axes = tuple(range(entries.ndim)) if dim is None else (dim % entries.ndim,)
    return _wrap(_prod(entries, axis=axes, keepdims=keepdim))


def _extremum_all(largest: bool) -> Operation:
    def operation(value: DispatchArgument) -> RationalTensor:
        entries = entries_of(value)
        if entries.size == 0:
            raise InexactOperation(
                "max" if largest else "min", "an extremum of no entries is undefined"
            )
        extremum = np.max(entries) if largest else np.min(entries)
        return _wrap(np.asarray(extremum, dtype=object))

    return operation


def _extremum_values(largest: bool) -> Operation:
    def operation(
        value: DispatchArgument, dim: DispatchArgument = None, keepdim: bool = False
    ) -> RationalTensor:
        entries = entries_of(value)
        if entries.ndim == 0:
            return _wrap(entries.copy())
        axes = _axes(dim, entries.ndim)
        reduce = np.max if largest else np.min
        return _wrap(reduce(entries, axis=axes, keepdims=keepdim))

    return operation


def _first_index(entries: Entries, axis: int, largest: bool) -> npt.NDArray[np.int64]:
    """The index of the first extremal entry along an axis.

    Parameters
    ----------
    entries : Entries
        The entries.
    axis : int
        The axis.
    largest : bool
        Whether the extremum is the maximum.

    Returns
    -------
    numpy.ndarray
        The indices, with the axis removed.
    """
    moved = np.moveaxis(entries, axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    indices = []
    for row in flat:
        best = 0
        for position, item in enumerate(row):
            if (item > row[best]) if largest else (item < row[best]):
                best = position
        indices.append(best)
    return np.asarray(indices, dtype=np.int64).reshape(moved.shape[:-1])


def _extremum_with_index(largest: bool) -> Operation:
    def operation(
        value: DispatchArgument, dim: int, keepdim: bool = False
    ) -> tuple[torch.Tensor, ...]:
        entries = entries_of(value)
        if entries.ndim == 0:
            return _wrap(entries.copy()), torch.tensor(0)
        axis = dim % entries.ndim
        if entries.shape[axis] == 0:
            raise InexactOperation(
                "max" if largest else "min", "an extremum of no entries is undefined"
            )
        indices = _first_index(entries, axis, largest)
        values = np.take_along_axis(entries, np.expand_dims(indices, axis), axis=axis)
        if not keepdim:
            values = np.squeeze(values, axis=axis)
            index_tensor = torch.tensor(indices)
        else:
            index_tensor = torch.tensor(np.expand_dims(indices, axis))
        return _wrap(values), index_tensor

    return operation


def _arg_extremum(largest: bool) -> Operation:
    def operation(
        value: DispatchArgument, dim: int | None = None, keepdim: bool = False
    ) -> torch.Tensor:
        entries = entries_of(value)
        if dim is None:
            flat = entries.reshape(-1)
            return torch.tensor(int(_first_index(flat, 0, largest)))
        if entries.ndim == 0:
            return torch.tensor(0)
        axis = dim % entries.ndim
        indices = _first_index(entries, axis, largest)
        if keepdim:
            indices = np.expand_dims(indices, axis)
        return torch.tensor(indices)

    return operation


def _cumulative(function: Callable[[Fraction, Fraction], Fraction]) -> Operation:
    def operation(
        value: DispatchArgument, dim: int, *, dtype: torch.dtype | None = None
    ) -> RationalTensor:
        entries = entries_of(value)
        if entries.ndim == 0:
            return _wrap(entries.copy())
        axis = dim % entries.ndim
        moved = np.moveaxis(entries, axis, -1).copy()
        for index in np.ndindex(moved.shape[:-1]):
            row = moved[index]
            for position in range(1, len(row)):
                row[position] = function(row[position - 1], row[position])
        return _wrap(np.moveaxis(moved, -1, axis))

    return operation


def _shape_argument(shape: DispatchArgument) -> tuple[int, ...]:
    """Read a shape operand.

    Parameters
    ----------
    shape : DispatchArgument
        A sequence of integers (possibly symbolic sizes).

    Returns
    -------
    tuple[int, ...]
        The shape.
    """
    if isinstance(shape, Sequence) and not isinstance(shape, str):
        return tuple(
            int(item) for item in shape if isinstance(item, int | torch.SymInt)
        )
    if isinstance(shape, int):
        return (shape,)
    raise InexactOperation("view", f"unreadable shape {shape!r}")


def _view(value: DispatchArgument, shape: DispatchArgument) -> RationalTensor:
    return _wrap(entries_of(value).reshape(_shape_argument(shape)))


def _expand(
    value: DispatchArgument, shape: DispatchArgument, *, implicit: bool = False
) -> RationalTensor:
    entries = entries_of(value)
    target = list(_shape_argument(shape))
    offset = len(target) - entries.ndim
    for position in range(entries.ndim):
        if target[offset + position] == -1:
            target[offset + position] = entries.shape[position]
    return _wrap(np.broadcast_to(entries, tuple(target)).copy())


def _squeeze(value: DispatchArgument, dim: DispatchArgument = None) -> RationalTensor:
    entries = entries_of(value)
    if dim is None:
        return _wrap(np.squeeze(entries))
    axes = tuple(
        axis
        for axis in _axes(dim, max(entries.ndim, 1))
        if entries.ndim and entries.shape[axis] == 1
    )
    return _wrap(np.squeeze(entries, axis=axes) if axes else entries.copy())


def _unsqueeze(value: DispatchArgument, dim: int) -> RationalTensor:
    entries = entries_of(value)
    return _wrap(np.expand_dims(entries, dim % (entries.ndim + 1)))


def _permute(value: DispatchArgument, dims: DispatchArgument) -> RationalTensor:
    return _wrap(np.transpose(entries_of(value), _shape_argument(dims)))


def _transpose(value: DispatchArgument, first: int, second: int) -> RationalTensor:
    return _wrap(np.swapaxes(entries_of(value), first, second))


def _t(value: DispatchArgument) -> RationalTensor:
    entries = entries_of(value)
    return _wrap(entries.T if entries.ndim == 2 else entries.copy())


def _select(value: DispatchArgument, dim: int, index: int) -> RationalTensor:
    return _wrap(np.take(entries_of(value), index, axis=dim))


def _slice(
    value: DispatchArgument,
    dim: int = 0,
    start: int | None = None,
    end: int | None = None,
    step: int = 1,
) -> RationalTensor:
    entries = entries_of(value)
    selector: list[slice] = [slice(None)] * entries.ndim
    selector[dim] = slice(start, end, step)
    return _wrap(entries[tuple(selector)])


def _index(value: DispatchArgument, indices: DispatchArgument) -> RationalTensor:
    entries = entries_of(value)
    if not isinstance(indices, Sequence):
        raise InexactOperation("index", "unreadable indices")
    selector: list[slice | npt.NDArray[np.int64] | npt.NDArray[np.bool_]] = []
    for item in indices:
        if item is None:
            selector.append(slice(None))
        elif isinstance(item, torch.Tensor):
            selector.append(item.detach().cpu().numpy())
        else:
            raise InexactOperation("index", f"unreadable index {item!r}")
    return _wrap(entries[tuple(selector)])


def _index_select(
    value: DispatchArgument, dim: int, index: DispatchArgument
) -> RationalTensor:
    if not isinstance(index, torch.Tensor):
        raise InexactOperation("index_select", "the index is not a tensor")
    return _wrap(
        np.take(entries_of(value), _indices(index.detach().cpu().numpy()), axis=dim)
    )


def _gather(
    value: DispatchArgument,
    dim: int,
    index: DispatchArgument,
    *,
    sparse_grad: bool = False,
) -> RationalTensor:
    if not isinstance(index, torch.Tensor):
        raise InexactOperation("gather", "the index is not a tensor")
    return _wrap(
        np.take_along_axis(entries_of(value), index.detach().cpu().numpy(), axis=dim)
    )


def _stack(values: DispatchArgument, dim: int = 0) -> RationalTensor:
    if not isinstance(values, Sequence):
        raise InexactOperation("stack", "unreadable operands")
    return _wrap(np.stack([entries_of(item) for item in values], axis=dim))


def _cat(values: DispatchArgument, dim: int = 0) -> RationalTensor:
    if not isinstance(values, Sequence):
        raise InexactOperation("cat", "unreadable operands")
    parts = [entries_of(item) for item in values]
    parts = [
        part for part in parts if not (part.ndim == 1 and part.shape[0] == 0)
    ] or parts
    return _wrap(np.concatenate(parts, axis=dim))


def _flip(value: DispatchArgument, dims: DispatchArgument) -> RationalTensor:
    return _wrap(np.flip(entries_of(value), axis=_shape_argument(dims)).copy())


def _repeat(value: DispatchArgument, repeats: DispatchArgument) -> RationalTensor:
    entries = entries_of(value)
    counts = _shape_argument(repeats)
    expanded = entries.reshape((1,) * (len(counts) - entries.ndim) + entries.shape)
    return _wrap(np.tile(expanded, counts))


def _unbind(value: DispatchArgument, dim: int = 0) -> tuple[torch.Tensor, ...]:
    entries = entries_of(value)
    return tuple(
        _wrap(np.take(entries, index, axis=dim)) for index in range(entries.shape[dim])
    )


def _split(
    value: DispatchArgument, size: DispatchArgument, dim: int = 0
) -> tuple[torch.Tensor, ...]:
    entries = entries_of(value)
    extent = entries.shape[dim]
    if isinstance(size, int):
        bounds = list(range(size, extent, size))
    else:
        sizes = _shape_argument(size)
        bounds = list(np.cumsum(sizes)[:-1])
    return tuple(_wrap(part) for part in np.split(entries, bounds, axis=dim))


def _matmul(left: DispatchArgument, right: DispatchArgument) -> RationalTensor:
    return _wrap(np.matmul(entries_of(left), entries_of(right)))


def _addmm(
    bias: DispatchArgument,
    left: DispatchArgument,
    right: DispatchArgument,
    *,
    beta: DispatchArgument = 1,
    alpha: DispatchArgument = 1,
) -> RationalTensor:
    return _wrap(
        _scalar_alpha(beta) * entries_of(bias)
        + _scalar_alpha(alpha) * np.matmul(entries_of(left), entries_of(right))
    )


def _like(fill: Fraction | None) -> Operation:
    def operation(
        value: DispatchArgument,
        fill_value: DispatchArgument = None,
        **_options: DispatchArgument,
    ) -> RationalTensor:
        shape = entries_of(value).shape
        content = (
            fill if fill is not None else exact_scalar(entries_of(fill_value).item())
        )
        return _wrap(np.full(shape, content, dtype=object))

    return operation


def _new(fill: Fraction | None) -> Operation:
    def operation(
        value: DispatchArgument,
        size: DispatchArgument,
        fill_value: DispatchArgument = None,
        **_options: DispatchArgument,
    ) -> RationalTensor:
        shape = _shape_argument(size)
        content = (
            fill if fill is not None else exact_scalar(entries_of(fill_value).item())
        )
        return _wrap(np.full(shape, content, dtype=object))

    return operation


def _fill(value: DispatchArgument, fill_value: DispatchArgument) -> RationalTensor:
    shape = entries_of(value).shape
    return _wrap(
        np.full(shape, exact_scalar(entries_of(fill_value).item()), dtype=object)
    )


def _copy(
    target: DispatchArgument, source: DispatchArgument, non_blocking: bool = False
) -> RationalTensor:
    shape = entries_of(target).shape
    return _wrap(np.broadcast_to(entries_of(source), shape).copy())


def _masked_fill(
    value: DispatchArgument, mask: DispatchArgument, fill_value: DispatchArgument
) -> RationalTensor:
    if not isinstance(mask, torch.Tensor):
        raise InexactOperation("masked_fill", "the mask is not a truth tensor")
    entries = entries_of(value)
    replacement = _fraction_array(exact_scalar(entries_of(fill_value).item()))
    return _wrap(
        np.where(mask.detach().cpu().numpy().astype(bool), replacement, entries)
    )


def _is_nonzero(value: DispatchArgument) -> bool:
    entries = entries_of(value)
    if entries.size != 1:
        raise InexactOperation(
            "is_nonzero", "a tensor of several entries has no single truth value"
        )
    return bool(entries.reshape(-1)[0] != 0)


def _equal(left: DispatchArgument, right: DispatchArgument) -> bool:
    first, second = entries_of(left), entries_of(right)
    return first.shape == second.shape and bool(np.all(first == second))


def _scalar_read(value: DispatchArgument) -> bool:
    raise InexactOperation(
        "item",
        "reading an exact rational as a machine float would round it; read it "
        "with `RationalTensor.exact`",
    )


def _dot(left: DispatchArgument, right: DispatchArgument) -> RationalTensor:
    return _wrap(np.dot(entries_of(left), entries_of(right)))


def _sort(
    value: DispatchArgument,
    dim: int = -1,
    descending: bool = False,
    *,
    stable: bool | None = None,
) -> tuple[torch.Tensor, ...]:
    entries = entries_of(value)
    if entries.ndim == 0:
        return _wrap(entries.copy()), torch.tensor(0)
    axis = dim % entries.ndim
    moved = np.moveaxis(entries, axis, -1)
    order = np.empty(moved.shape, dtype=np.int64)
    for index in np.ndindex(moved.shape[:-1]):
        row = list(moved[index])
        ranked = sorted(
            range(len(row)), key=lambda position: row[position], reverse=descending
        )
        order[index] = ranked
    sorted_entries = np.take_along_axis(moved, order, axis=-1)
    return (
        _wrap(np.moveaxis(sorted_entries, -1, axis)),
        torch.tensor(np.moveaxis(order, -1, axis)),
    )


_OPERATIONS: Mapping[str, Operation] = MappingProxyType(
    {
        "add": _add,
        "sub": _sub,
        "rsub": _rsub,
        "mul": _extreme(lambda a, b: a * b),
        "div": _div,
        "true_divide": _div,
        "floor_divide": lambda a, b: _div(a, b, rounding_mode="floor"),
        "remainder": _remainder,
        "fmod": _fmod,
        "pow": _power,
        "maximum": _extreme(lambda a, b: np.maximum(a, b)),
        "minimum": _extreme(lambda a, b: np.minimum(a, b)),
        "fmax": _extreme(lambda a, b: np.maximum(a, b)),
        "fmin": _extreme(lambda a, b: np.minimum(a, b)),
        "neg": _unary(lambda item: -item),
        "positive": _unary(lambda item: item),
        "abs": _unary(abs),
        "sign": _unary(_sign),
        "sgn": _unary(_sign),
        "reciprocal": _reciprocal,
        "square": _unary(lambda item: item * item),
        "floor": _unary(lambda x: x if isinstance(x, _Infinity) else math.floor(x)),
        "ceil": _unary(lambda x: x if isinstance(x, _Infinity) else math.ceil(x)),
        "trunc": _unary(lambda x: x if isinstance(x, _Infinity) else math.trunc(x)),
        "fix": _unary(lambda x: x if isinstance(x, _Infinity) else math.trunc(x)),
        "frac": _unary(_fractional_part),
        "round": _round,
        "relu": _unary(lambda item: max(item, Fraction(0))),
        "eq": _compare(lambda a, b: a == b),
        "ne": _compare(lambda a, b: a != b),
        "lt": _compare(lambda a, b: a < b),
        "le": _compare(lambda a, b: a <= b),
        "gt": _compare(lambda a, b: a > b),
        "ge": _compare(lambda a, b: a >= b),
        "isnan": _predicate(False),
        "isinf": lambda x: _truth(np.abs(_comparand(x)) == math.inf),
        "isposinf": lambda x: _truth(_comparand(x) == math.inf),
        "isneginf": lambda x: _truth(_comparand(x) == -math.inf),
        "isfinite": lambda x: _truth(np.abs(_comparand(x)) != math.inf),
        "signbit": _signbit,
        "where": _where,
        "clamp": _clamp,
        "clamp_min": lambda value, bound: _clamp(value, min=bound),
        "clamp_max": lambda value, bound: _clamp(value, max=bound),
        "clone": _identity,
        "detach": _identity,
        "alias": _identity,
        "lift_fresh": _identity,
        "lift_fresh_copy": _identity,
        "contiguous": _identity,
        "_to_copy": _to_copy,
        "view": _view,
        "_unsafe_view": _view,
        "reshape": _view,
        "_reshape_alias": lambda value, shape, stride: _view(value, shape),
        "expand": _expand,
        "squeeze": _squeeze,
        "unsqueeze": _unsqueeze,
        "permute": _permute,
        "transpose": _transpose,
        "t": _t,
        "select": _select,
        "slice": _slice,
        "index": _index,
        "index_select": _index_select,
        "gather": _gather,
        "stack": _stack,
        "cat": _cat,
        "flip": _flip,
        "repeat": _repeat,
        "unbind": _unbind,
        "split": _split,
        "split_with_sizes": _split,
        "sum": _reduction(_sum),
        "prod": _prod_dim,
        "mean": _reduction(_mean),
        "amax": _extremum_values(True),
        "amin": _extremum_values(False),
        "max": lambda value, *rest, **options: (
            _extremum_with_index(True)(value, *rest, **options)
            if rest or options
            else _extremum_all(True)(value)
        ),
        "min": lambda value, *rest, **options: (
            _extremum_with_index(False)(value, *rest, **options)
            if rest or options
            else _extremum_all(False)(value)
        ),
        "argmax": _arg_extremum(True),
        "argmin": _arg_extremum(False),
        "cumsum": _cumulative(lambda a, b: a + b),
        "cumprod": _cumulative(lambda a, b: a * b),
        "sort": _sort,
        "mm": _matmul,
        "mv": _matmul,
        "bmm": _matmul,
        "matmul": _matmul,
        "dot": _dot,
        "addmm": _addmm,
        "zeros_like": _like(Fraction(0)),
        "ones_like": _like(Fraction(1)),
        "full_like": _like(None),
        "empty_like": _like(Fraction(0)),
        "new_zeros": _new(Fraction(0)),
        "new_ones": _new(Fraction(1)),
        "new_full": _new(None),
        "new_empty": _new(Fraction(0)),
        "fill": _fill,
        "copy": _copy,
        "masked_fill": _masked_fill,
        "is_nonzero": _is_nonzero,
        "equal": _equal,
        "_local_scalar_dense": _scalar_read,
    }
)
"""The exact implementation of every operation a rational tensor admits,
keyed by the operation's name without its overload; an in-place variant
(``add_``) writes the out-of-place result into its first operand."""


def rational(value: ExactInput) -> RationalTensor:
    """A rational tensor from host numbers.

    Parameters
    ----------
    value : ExactScalar | float | Sequence
        A number or nested sequences of numbers; a float is read by
        `decimal_fraction`.

    Returns
    -------
    RationalTensor
        The tensor.
    """
    return RationalTensor(value)


def exact_value(value: torch.Tensor) -> HostRational:
    """The exact host form of a machine real.

    Parameters
    ----------
    value : torch.Tensor
        A rational tensor, or an integer or truth tensor.

    Returns
    -------
    HostRational
        A fraction for a scalar, nested tuples of fractions otherwise.

    Raises
    ------
    InexactOperation
        If ``value`` is a floating tensor that is not rational.
    """
    if isinstance(value, RationalTensor):
        return value.exact()
    if value.is_floating_point():
        raise InexactOperation(
            "exact_value", "a floating tensor has no exact value to read"
        )
    return _nested(entries_of(value))


__all__ = [
    "Entries",
    "ExactInput",
    "ExactScalar",
    "HostRational",
    "InexactOperation",
    "NOMINAL_DTYPE",
    "NOT_CLOSED",
    "RationalTensor",
    "decimal_fraction",
    "entries_of",
    "exact_scalar",
    "exact_value",
    "rational",
]
