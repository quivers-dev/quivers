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

from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.exact import RationalTensor
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.numbers import host_value

type TestValue = (
    Fraction | int | float | bool | str | RuntimeConstructor | tuple["TestValue", ...]
)
"""A host value a test term evaluates to."""

type Canonical = (
    Fraction | int | float | bool | str | Constructed | tuple["Canonical", ...]
)
"""A test value in the form that compares structurally."""


class Constructed(dx.Model):
    """A data value read structurally: a constructor and its fields.

    Parameters
    ----------
    constructor
        The constructor's source name.
    fields
        The fields, canonical.
    """

    constructor: str
    fields: tuple[Canonical, ...] = dx.field(opaque=True, default=())


class UnreadableValue(TypeError):
    """A machine value with no host form a test can compare."""


def read_value(value: torch.Tensor | RuntimeConstructor | TestValue) -> TestValue:
    """A machine result read as a test value.

    Parameters
    ----------
    value : torch.Tensor | RuntimeConstructor | TestValue
        A value the machine returned, or a host value.

    Returns
    -------
    TestValue
        The value at the host boundary: an exact rational tensor as
        fractions, a floating tensor as floats, an integer or truth tensor
        as ``int`` or ``bool``, nested tuples for a tensor of higher rank.

    Raises
    ------
    UnreadableValue
        If the value is neither a number, a tensor, a string, a tuple, nor
        a data value.
    """
    if isinstance(value, RuntimeConstructor | bool | int | float | str | Fraction):
        return value
    if isinstance(value, torch.Tensor):
        return _host(host_value(value))
    if isinstance(value, tuple):
        return tuple(read_value(item) for item in value)
    raise UnreadableValue(f"a test cannot read the value {value!r}")


def _host(value: Fraction | float | int | bool | tuple | list) -> TestValue:
    """Narrow host data read from a tensor.

    Parameters
    ----------
    value : Fraction | float | int | bool | tuple | list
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
        Data values as `Constructed`, fields read through `read_value`.
    """
    if isinstance(value, RuntimeConstructor):
        return Constructed(
            constructor=constructors.get(value.constructor, str(value.constructor)),
            fields=tuple(
                canonical(_field_value(item), constructors) for item in value.fields
            ),
        )
    if isinstance(value, tuple):
        return tuple(canonical(item, constructors) for item in value)
    return value


def _field_value(value: torch.Tensor | RuntimeConstructor | TestValue) -> TestValue:
    """A constructor field read as a test value.

    Parameters
    ----------
    value : torch.Tensor | RuntimeConstructor | TestValue
        The field as the machine holds it.

    Returns
    -------
    TestValue
        The field at the host boundary.
    """
    if isinstance(value, RationalTensor):
        return _host(value.exact())
    return read_value(value)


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
        for a tuple, and ``C(a, b)`` for a data value.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Fraction):
        return str(value.numerator) if value.denominator == 1 else str(value)
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, Constructed):
        if not value.fields:
            return value.constructor
        return (
            f"{value.constructor}({', '.join(render(item) for item in value.fields)})"
        )
    if len(value) == 0:
        return "unit"
    return "(" + ", ".join(render(item) for item in value) + ")"


def to_json(
    value: Canonical,
) -> str | int | float | bool | list | dict[str, str | list]:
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
        and a data value as ``{"constructor": ..., "fields": [...]}``.
    """
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, Constructed):
        return {
            "constructor": value.constructor,
            "fields": [to_json(item) for item in value.fields],
        }
    return [to_json(item) for item in value]


__all__ = [
    "Canonical",
    "Constructed",
    "TestValue",
    "UnreadableValue",
    "canonical",
    "render",
    "read_value",
    "to_json",
]
