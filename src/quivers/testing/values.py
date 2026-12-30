"""The values a test computes with, and how they compare and print.

A test runs on the host: its terms evaluate to host values, and a call to
an entry point of the module runs it on the reference machine and reads its
result back at the host boundary (`quivers.qiec.numbers.host_value`). An
exact run returns its reals as `fractions.Fraction`; a floating run returns
them as `float`. Integers are `int`, truth values `bool`, strings `str`,
products and tensors tuples, the unit value the empty tuple, and a value of
a data family the machine's
[`RuntimeConstructor`][quivers.qiec.evaluator.RuntimeConstructor].

`canonical` reads a value into a form that compares structurally (a data
value becomes its constructor's name and its fields), and `render` prints
that form in QVR's surface spelling.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord, RuntimeVariant
from quivers.core.exact import RationalTensor
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.numbers import host_value

type TestValue = (
    Fraction
    | int
    | float
    | bool
    | str
    | RuntimeConstructor
    | RuntimeRecord
    | RuntimeVariant
    | tuple["TestValue", ...]
)
"""A host value a test term evaluates to."""

type MachineValue = (
    torch.Tensor
    | Fraction
    | int
    | float
    | bool
    | str
    | RuntimeConstructor
    | RuntimeRecord
    | RuntimeVariant
    | tuple["MachineValue", ...]
    | None
)
"""A value as the machine holds it: a tensor for a number or tensor of
numbers, a tuple of machine values, ``None`` for the unit value, and the
host form of every other value."""

type Canonical = (
    Fraction
    | int
    | float
    | bool
    | str
    | Constructed
    | Recorded
    | Varied
    | tuple["Canonical", ...]
)
"""A test value in the form that compares structurally."""


class Constructed(ValueModel):
    """A data value read structurally: a constructor and its fields.

    Parameters
    ----------
    constructor
        The constructor's source name.
    fields
        The fields, canonical.
    """

    constructor: str
    fields: tuple[Canonical, ...] = dx.field(
        opaque=True, default=(), extras=OPAQUE_BY_VALUE
    )


class Recorded(ValueModel):
    """A record value read structurally: its labels and their fields.

    Parameters
    ----------
    labels
        The field labels, in the record's canonical order.
    fields
        The fields, canonical, aligned with ``labels``.
    """

    labels: tuple[str, ...] = ()
    fields: tuple[Canonical, ...] = dx.field(
        opaque=True, default=(), extras=OPAQUE_BY_VALUE
    )


class Varied(ValueModel):
    """A variant value read structurally: its alternative and what it carries.

    Parameters
    ----------
    label
        The alternative.
    payload
        The value it carries, canonical; the empty tuple when it carries none.
    """

    label: str
    payload: Canonical = dx.field(opaque=True, default=(), extras=OPAQUE_BY_VALUE)


class UnreadableValue(TypeError):
    """A machine value with no host form a test can compare."""


def _machine_held(value: HeldValue) -> MachineValue:
    """Narrow a value the machine holds to the forms a test reads.

    Parameters
    ----------
    value : HeldValue
        A run's result or a data value's field.

    Returns
    -------
    MachineValue
        The value itself, a tuple's components narrowed the same way and
        left in the machine's form (a number stays a tensor).

    Raises
    ------
    UnreadableValue
        If it is none of a tensor, a number, a string, a tuple, the unit
        value, a data value, a record, or a variant.
    """
    if value is None or isinstance(
        value,
        torch.Tensor
        | RuntimeConstructor
        | RuntimeRecord
        | RuntimeVariant
        | bool
        | int
        | float
        | str
        | Fraction,
    ):
        return value
    if isinstance(value, tuple):
        return tuple(_machine_held(item) for item in value)
    raise UnreadableValue(f"a test cannot read the value {value!r}")


def read_value(value: MachineValue) -> TestValue:
    """A machine result read as a test value.

    Parameters
    ----------
    value : MachineValue
        A value the machine returned, or a host value.

    Returns
    -------
    TestValue
        The value at the host boundary: an exact rational tensor as
        fractions, a floating tensor as floats, an integer or truth tensor
        as ``int`` or ``bool``, nested tuples for a tensor of higher rank;
        the machine's unit as the empty tuple; a data value, a record or a
        variant keeps what it holds as the machine holds it.

    Raises
    ------
    UnreadableValue
        If the value is neither a number, a tensor, a string, a tuple, the
        unit value, a data value, a record, nor a variant.
    """
    if value is None:
        return ()
    if isinstance(
        value,
        RuntimeConstructor
        | RuntimeRecord
        | RuntimeVariant
        | bool
        | int
        | float
        | str
        | Fraction,
    ):
        return value
    if isinstance(value, torch.Tensor):
        return _host(host_value(value))
    return tuple(read_value(item) for item in value)


def _host(value: HeldValue) -> TestValue:
    """Narrow host data read from a tensor.

    Parameters
    ----------
    value : HeldValue
        A number or nested sequences of numbers.

    Returns
    -------
    TestValue
        The same data with every sequence a tuple.

    Raises
    ------
    UnreadableValue
        If a leaf is not a number.
    """
    if isinstance(value, tuple | list):
        return tuple(_host(item) for item in value)
    if isinstance(value, bool | int | float | Fraction):
        return value
    raise UnreadableValue(f"a test cannot read the value {value!r}")


def canonical(value: TestValue, constructors: Mapping[ConstructorId, str]) -> Canonical:
    """A test value in the form that compares structurally.

    Parameters
    ----------
    value : TestValue
        The value.
    constructors : Mapping[ConstructorId, str]
        The source name of each constructor of the module.

    Returns
    -------
    Canonical
        Data values as `Constructed`, records as `Recorded` and variants as
        `Varied`, what they hold read through `read_value`.
    """
    if isinstance(value, RuntimeVariant):
        return Varied(
            label=value.label,
            payload=canonical(field_value(value.payload), constructors),
        )
    if isinstance(value, RuntimeRecord):
        return Recorded(
            labels=value.labels,
            fields=tuple(
                canonical(field_value(item), constructors) for item in value.values
            ),
        )
    if isinstance(value, RuntimeConstructor):
        return Constructed(
            constructor=constructors.get(value.constructor, str(value.constructor)),
            fields=tuple(
                canonical(field_value(item), constructors) for item in value.fields
            ),
        )
    if isinstance(value, tuple):
        return tuple(canonical(item, constructors) for item in value)
    return value


def field_value(value: HeldValue) -> TestValue:
    """What a data value, a record or a variant holds, read as a test value.

    Parameters
    ----------
    value : HeldValue
        The field as the machine holds it.

    Returns
    -------
    TestValue
        The field at the host boundary.
    """
    if isinstance(value, RationalTensor):
        return _host(value.exact())
    return read_value(_machine_held(value))


def render(value: Canonical) -> str:
    """Print a canonical value in QVR's surface spelling.

    Parameters
    ----------
    value : Canonical
        The value.

    Returns
    -------
    str
        ``true``/``false`` for truth values, ``p/q`` for a rational that is
        not an integer, the float's ``repr``, a quoted string, ``(a, b)``
        for a tuple, ``C(a, b)`` for a data value, ``{a = x, b = y}``
        for a record, and ``L(x)`` for a variant, or ``L`` when it carries
        no value.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return _render_integer(value.numerator)
        return str(value)
    if isinstance(value, int):
        return _render_integer(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, Varied):
        return (
            value.label
            if value.payload == ()
            else f"{value.label}({render(value.payload)})"
        )
    if isinstance(value, Recorded):
        return (
            "{"
            + ", ".join(
                f"{label} = {render(item)}"
                for label, item in zip(value.labels, value.fields, strict=True)
            )
            + "}"
        )
    if isinstance(value, Constructed):
        if not value.fields:
            return value.constructor
        return (
            f"{value.constructor}({', '.join(render(item) for item in value.fields)})"
        )
    if len(value) == 0:
        return "unit"
    return "(" + ", ".join(render(item) for item in value) + ")"


def _render_integer(value: int) -> str:
    """Print an integer, a long power-of-ten multiple as ``me k``.

    Parameters
    ----------
    value : int
        The integer.

    Returns
    -------
    str
        Its digits, or, when it has more than twenty digits and is ``m``
        times a power of ten with ``m`` of at most seventeen digits, the
        exact ``{m}e{k}`` spelling, which a test reads back as the same
        integer.
    """
    digits = str(abs(value))
    if len(digits) <= 20:
        return str(value)
    stripped = digits.rstrip("0")
    if len(stripped) > 17:
        return str(value)
    sign = "-" if value < 0 else ""
    return f"{sign}{stripped}e{len(digits) - len(stripped)}"


def to_json(
    value: Canonical,
) -> str | int | float | bool | list | dict[str, str | list | dict]:
    """A canonical value as JSON data for a machine-readable report.

    Parameters
    ----------
    value : Canonical
        The value.

    Returns
    -------
    str | int | float | bool | list | dict
        A rational as its ``p/q`` string (exact, so it is never rounded), an
        integer, float, truth value or string as itself, a tuple as a list,
        a data value as ``{"constructor": ..., "fields": [...]}``, a
        record as ``{"record": {label: value, ...}}``, and a variant as
        ``{"variant": label, "payload": value}``.
    """
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, Varied):
        return {"variant": value.label, "payload": to_json(value.payload)}
    if isinstance(value, Recorded):
        return {
            "record": {
                label: to_json(item)
                for label, item in zip(value.labels, value.fields, strict=True)
            }
        }
    if isinstance(value, Constructed):
        return {
            "constructor": value.constructor,
            "fields": [to_json(item) for item in value.fields],
        }
    return [to_json(item) for item in value]


__all__ = [
    "MachineValue",
    "Canonical",
    "Constructed",
    "Recorded",
    "TestValue",
    "UnreadableValue",
    "Varied",
    "canonical",
    "field_value",
    "render",
    "read_value",
    "to_json",
]
