"""Synthesized inputs for a checked program.

A program is run at two releases on one set of inputs, so the inputs are read
off its parameters' types alone. The module uses only
names that every release it is run under defines.

A type does not say which reals a program accepts: a scale is positive, a row
of probabilities sums to one, and a covariance is positive definite. Each
`InputStyle` fills the reals of a program one way, and a caller tries the
styles in order until the program runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import count
from math import prod
from typing import Literal

import didactic.api as dx

from quivers.qiec.canonical import tensor_shape
from quivers.qiec.programs import ProgramEntry, ProgramParameter
from quivers.qiec.types import (
    IndexBinder,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexVariable,
    RecordType,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    render_static,
)

type InputData = (
    bool | int | float | complex | str | list["InputData"] | dict[str, "InputData"]
)
"""One parameter's value: numbers, truth values and strings, nested by its type."""

type RealFilling = Literal["interval", "signed", "simplex", "definite"]
"""How the reals of a tensor are filled."""

type IntegerFilling = Literal["positions", "counts"]
"""How the integers of a program's inputs are filled."""


class InputError(ValueError):
    """A parameter whose type gives no input to synthesize."""


class InputStyle(dx.Model):
    """One way to fill a program's inputs.

    Parameters
    ----------
    reals
        ``interval`` gives numbers strictly between zero and one, ``signed``
        numbers of both signs, ``simplex`` vectors that sum to one along the
        last axis, and ``definite`` positive definite matrices over the last
        two axes where they are square, with ``interval`` numbers elsewhere.
    integers
        ``positions`` gives zeros and ones, which index any axis of two or
        more elements; ``counts`` gives small counts, odd ones among them.
    extent
        The length given to every axis the program leaves open.
    """

    reals: RealFilling
    integers: IntegerFilling
    extent: int


STYLES: tuple[InputStyle, ...] = tuple(
    InputStyle(reals=reals, integers=integers, extent=extent)
    for extent in (3, 2, 4)
    for reals in ("interval", "simplex", "definite", "signed")
    for integers in ("counts", "positions")
)
"""The styles, in the order a caller tries them."""

_COUNTS = (3, 1, 2, 5)
_SIGNED = (0.75, -1.25, 0.5, -0.375, 1.5)
_INTERVAL = (0.375, 0.625, 0.25, 0.8125, 0.5)


def program_extents(entry: ProgramEntry, extent: int) -> dict[str, int]:
    """The length each open axis of a program is given.

    Parameters
    ----------
    entry : ProgramEntry
        The program.
    extent : int
        The length.

    Returns
    -------
    dict[str, int]
        The length by binder name.

    Raises
    ------
    InputError
        If the program is generic in something other than a length.
    """
    lengths: dict[str, int] = {}
    for binder in entry.telescope:
        if not isinstance(binder, IndexBinder):
            raise InputError(f"it is generic in {binder.name!r}, which is no length")
        lengths[binder.name] = extent
    return lengths


def program_inputs(entry: ProgramEntry, style: InputStyle) -> dict[str, InputData]:
    """Synthesize a value for each parameter of a program.

    Parameters
    ----------
    entry : ProgramEntry
        The program.
    style : InputStyle
        How its inputs are filled.

    Returns
    -------
    dict[str, InputData]
        The value by parameter name.

    Raises
    ------
    InputError
        If a parameter's type gives no value to synthesize.
    """
    lengths = program_extents(entry, style.extent)
    return {
        parameter.name: _parameter_input(parameter, style, lengths)
        for parameter in entry.parameters
    }


def _parameter_input(
    parameter: ProgramParameter, style: InputStyle, lengths: Mapping[str, int]
) -> InputData:
    """Synthesize one parameter's value.

    Parameters
    ----------
    parameter : ProgramParameter
        The parameter.
    style : InputStyle
        How the program's inputs are filled.
    lengths : Mapping[str, int]
        The length of each open axis.

    Returns
    -------
    InputData
        The value.

    Raises
    ------
    InputError
        If the parameter's type gives no value to synthesize.
    """
    try:
        if parameter.role == "index_map":
            style = style.with_(integers="positions")
        return type_input(parameter.type, style, lengths)
    except InputError as error:
        raise InputError(f"parameter {parameter.name!r}: {error}") from error


def type_input(
    type_: TypeExpr, style: InputStyle, lengths: Mapping[str, int]
) -> InputData:
    """Synthesize a value of a type.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    style : InputStyle
        How the value is filled.
    lengths : Mapping[str, int]
        The length of each open axis.

    Returns
    -------
    InputData
        The value.

    Raises
    ------
    InputError
        If the type is neither a record, a product, a number, a truth value,
        a string nor a tensor of these.
    """
    if isinstance(type_, RecordType):
        return {
            field.label: type_input(field.type, style, lengths)
            for field in type_.row.fields
        }
    shaped = tensor_shape(type_)
    if shaped is None or not shaped[1]:
        if isinstance(type_, TypeApplication) and type_.constructor.name.startswith(
            "Product"
        ):
            return [
                type_input(item, style, lengths)
                for item in type_.arguments
                if isinstance(item, TypeApplication | RecordType)
            ]
        return _entries(type_, 1, style, lengths)[0]
    element, axes = shaped
    shape = tuple(_length(axis, lengths) for axis in axes)
    if _name(element) == "Real" and style.reals == "simplex":
        return _nested(_simplex(shape), shape)
    if _name(element) == "Real" and style.reals == "definite":
        if len(shape) > 1 and shape[-1] == shape[-2]:
            return _nested(_definite(shape), shape)
    return _nested(_entries(element, prod(shape), style, lengths), shape)


def _name(type_: TypeExpr) -> str:
    """The name of an applied type's constructor.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    str
        The name, empty for a type that is no application.
    """
    return type_.constructor.name if isinstance(type_, TypeApplication) else ""


def _length(axis: StaticArgument, lengths: Mapping[str, int]) -> int:
    """The length of an axis.

    Parameters
    ----------
    axis : StaticArgument
        The axis, or the bound of a finite type.
    lengths : Mapping[str, int]
        The length of each open axis.

    Returns
    -------
    int
        The length.

    Raises
    ------
    InputError
        If the axis is not arithmetic over the program's lengths.
    """
    if isinstance(axis, IndexLiteral) and isinstance(axis.value, int):
        return axis.value
    if isinstance(axis, IndexVariable) and axis.name in lengths:
        return lengths[axis.name]
    if isinstance(axis, IndexSum):
        return sum(_length(term, lengths) for term in axis.terms) + axis.constant
    if isinstance(axis, IndexProduct):
        return prod(_length(item, lengths) for item in axis.factors)
    raise InputError(f"an axis of length {render_static(axis)} has no fixed length")


def _entries(
    element: TypeExpr, size: int, style: InputStyle, lengths: Mapping[str, int]
) -> list[InputData]:
    """Synthesize the entries of a tensor, or one value.

    Parameters
    ----------
    element : TypeExpr
        The entries' type.
    size : int
        The number of entries.
    style : InputStyle
        How the entries are filled.
    lengths : Mapping[str, int]
        The length of each open axis.

    Returns
    -------
    list[InputData]
        The entries.

    Raises
    ------
    InputError
        If the type is no number, truth value, string or finite element.
    """
    name = _name(element)
    if name == "Real":
        cycle = _SIGNED if style.reals == "signed" else _INTERVAL
        return [cycle[at % len(cycle)] for at in range(size)]
    if name == "LogWeight":
        return [-_INTERVAL[at % len(_INTERVAL)] for at in range(size)]
    if name == "Complex":
        return [
            complex(_SIGNED[at % len(_SIGNED)], _INTERVAL[at % len(_INTERVAL)])
            for at in range(size)
        ]
    if name == "Bool":
        return [at % 2 == 0 for at in range(size)]
    if name == "String":
        return ["a"] * size
    if name in ("Int", "Nat"):
        if style.integers == "positions":
            return [(at + 1) % 2 for at in range(size)]
        return [_COUNTS[at % len(_COUNTS)] for at in range(size)]
    if name == "Fin" and isinstance(element, TypeApplication):
        (bound,) = element.arguments
        limit = _length(bound, lengths)
        if limit < 1:
            raise InputError(f"{render_static(element)} has no element")
        return [(at + 1) % limit for at in range(size)]
    raise InputError(f"no value of {render_static(element)} is synthesized")


def _simplex(shape: tuple[int, ...]) -> list[InputData]:
    """Vectors along the last axis that sum to one, row by row.

    Parameters
    ----------
    shape : tuple[int, ...]
        The tensor's shape.

    Returns
    -------
    list[InputData]
        The entries, in row-major order.
    """
    width = shape[-1]
    total = width * (width + 1) / 2
    return [
        ((at + row) % width + 1) / total
        for row in range(prod(shape[:-1]))
        for at in range(width)
    ]


def _definite(shape: tuple[int, ...]) -> list[InputData]:
    """Positive definite matrices over the last two axes.

    Parameters
    ----------
    shape : tuple[int, ...]
        The tensor's shape, square in its last two axes.

    Returns
    -------
    list[InputData]
        The entries, in row-major order: a diagonal of growing entries, each
        greater than the rest of its row, and one small number elsewhere.
    """
    width = shape[-1]
    return [
        1.0 + 0.25 * row if row == column else 0.25 / width
        for _ in range(prod(shape[:-2]))
        for row in range(width)
        for column in range(width)
    ]


def _nested(entries: list[InputData], shape: tuple[int, ...]) -> InputData:
    """Nest a tensor's entries by its axes.

    Parameters
    ----------
    entries : list[InputData]
        The entries, in row-major order.
    shape : tuple[int, ...]
        The tensor's shape.

    Returns
    -------
    InputData
        The nested lists.
    """
    places = count()

    def nest(depth: int) -> InputData:
        if depth == len(shape):
            return entries[next(places)]
        return [nest(depth + 1) for _ in range(shape[depth])]

    return nest(0)
