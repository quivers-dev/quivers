"""Synthesized inputs for a checked program.

A program is run at two releases on one set of inputs, so the inputs are read
off its parameters' types and its observation sites. The module uses only
names that every release it is run under defines.

A type does not say which values a program accepts: a scale is positive, a row
of probabilities sums to one, a covariance is positive definite, and an open
axis may have to match another one. `program_plans` lists ways to fill a
program's inputs, the plain ones first, and a caller tries them in order until
the program runs inside the domains of its laws.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from itertools import count, islice, product
from math import prod, sqrt
from typing import Literal

import didactic.api as dx

from quivers.qiec.axes import named_dimensions
from quivers.qiec.axis_data import ModuleDeclarations, axis_coordinates
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.families import FAMILIES
from quivers.qiec.kinds import TypeBinder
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
    TypeVariable,
    render_static,
)

type InputData = (
    bool | int | float | complex | str | list["InputData"] | dict[str, "InputData"]
)
"""One parameter's value: numbers, truth values and strings, nested by its type."""

type RealFilling = Literal[
    "interval",
    "simplex",
    "definite",
    "factor",
    "signed",
    "boundaries",
    "one_hot",
    "correlation",
]
"""How the numbers of a real or complex tensor are filled: ``interval`` gives
numbers strictly between zero and one, ``signed`` numbers of both signs,
``simplex`` vectors that sum to one along the last axis, ``definite`` positive
definite matrices over the last two axes and ``factor`` their lower triangular
factors. The last two give ``interval`` numbers where the axes are not square,
and the last three where there is no axis. A vector of ``boundaries``
starts at zero and increases by one per coordinate. The vectors along the last
axis of a ``one_hot`` tensor hold a single one, and the matrices over the last
two axes of a ``correlation`` tensor are Cholesky factors of correlation
matrices."""

type IntegerFilling = Literal["counts", "positions", "zeros", "steps"]
"""How the integers of a program's inputs are filled: ``counts`` gives small
counts, odd ones among them, ``positions`` zeros and ones, which index any axis
of two or more elements, ``zeros`` zeros alone and ``steps`` zero, one, two and
so on."""

REALS: tuple[RealFilling, ...] = ("interval", "simplex", "definite", "factor", "signed")
"""The fillings of a tensor of numbers, in the order they are tried."""


SUPPORTED: dict[str, RealFilling] = {
    "one_hot": "one_hot",
    "simplex": "simplex",
    "corr_cholesky": "correlation",
}
"""The filling whose tensors are in a support that no plain style fills."""


class InputError(ValueError):
    """A parameter whose type gives no input to synthesize."""


class InputStyle(dx.Model):
    """One way to fill a program's inputs.

    Parameters
    ----------
    reals
        How the numbers of its real and complex tensors are filled.
    integers
        How its integers are filled.
    extent
        The length given to every axis the program leaves open.
    extents
        Another length for some of those axes, by binder name.
    fillings
        Another filling for some of its parameters, by name.
    words
        Forms in the module's lexicon, for sentence inputs.
    """

    reals: RealFilling
    integers: IntegerFilling
    extent: int
    extents: dict[str, int] = dx.field(default_factory=dict)
    fillings: dict[str, RealFilling] = dx.field(default_factory=dict)
    words: tuple[str, ...] = ()

    def described(self) -> str:
        """The style on one line, for a report.

        Returns
        -------
        str
            The line.
        """
        named = [
            f"{name}={given}"
            for name, given in {**self.extents, **self.fillings}.items()
        ]
        return ", ".join([self.reals, self.integers, str(self.extent), *named])


STYLES: tuple[InputStyle, ...] = tuple(
    InputStyle(reals=reals, integers=integers, extent=extent)
    for extent in (3, 2, 4)
    for reals in REALS
    for integers in ("counts", "positions")
)
"""The plain styles, in the order a caller tries them."""

LONGEST_SENTENCE = 4
"""The most words a program is given whose inputs are sentences alone. Its search
over a sentence can take ten times as long for each further word."""

MIXED = 96
"""The number of styles of each further kind that are tried."""

_COUNTS = (3, 1, 2, 5)
_SIGNED = (0.75, -1.25, 0.5, -0.375, 1.5)
_INTERVAL = (0.375, 0.625, 0.25, 0.8125, 0.5)


def program_statics(entry: ProgramEntry, style: InputStyle) -> dict[str, str]:
    """The length each open axis of a program is given, and each open type.

    Parameters
    ----------
    entry : ProgramEntry
        The program.
    style : InputStyle
        How its inputs are filled.

    Returns
    -------
    dict[str, str]
        The static argument by binder name, as it is written: a length, and
        ``Real`` for a type.

    Raises
    ------
    InputError
        If the program is generic in something other than a length or a type.
    """
    statics: dict[str, str] = {}
    for binder in entry.telescope:
        if isinstance(binder, IndexBinder):
            statics[binder.name] = str(style.extents.get(binder.name, style.extent))
        elif isinstance(binder, TypeBinder):
            statics[binder.name] = "Real"
        else:
            raise InputError(f"it is generic in {binder.name!r}, which is no length")
    return statics


def scan_extents(
    entry: ProgramEntry, entries: Sequence[ProgramEntry]
) -> dict[str, int]:
    """Read a scan cell's open axes at the sizes its own callers use.

    Parameters
    ----------
    entry
        The cell or generated step.
    entries
        Entries checked by the same release, including the specializations
        that bind the cell's data at each scan.

    Returns
    -------
    dict[str, int]
        The literal extents shared by all specialized copies that fix an
        axis. A symbolic axis with conflicting callers remains open.
    """
    sizes: dict[str, set[int]] = {}
    for other in entries:
        if not other.name.startswith(entry.name + "__in_"):
            continue
        bound = {p.name: tensor_shape(p.type) for p in other.parameters}
        for p in entry.parameters:
            outer, inner = bound.get(p.name), tensor_shape(p.type)
            if outer is None or inner is None or len(outer[1]) != len(inner[1]):
                continue
            for formal, actual in zip(inner[1], outer[1], strict=True):
                if isinstance(formal, IndexVariable) and isinstance(
                    actual, IndexLiteral
                ):
                    sizes.setdefault(formal.name, set()).add(int(actual.value))
    return {name: next(iter(given)) for name, given in sizes.items() if len(given) == 1}


def takes_sentences_alone(entry: ProgramEntry) -> bool:
    """Whether each input of a program is an array of strings.

    Parameters
    ----------
    entry : ProgramEntry
        The program.

    Returns
    -------
    bool
        Whether it has inputs, and each is one.
    """
    shapes = [tensor_shape(item.type) for item in entry.parameters]
    return bool(shapes) and all(
        shape is not None and bool(shape[1]) and _name(shape[0]) == "String"
        for shape in shapes
    )


def program_plans(entry: ProgramEntry) -> Iterator[InputStyle]:
    """The ways to fill a program's inputs, in the order to try them.

    Parameters
    ----------
    entry : ProgramEntry
        The program.

    Yields
    ------
    InputStyle
        The plain styles, which fill every parameter alike; then those with
        other integers and lengths; then those that give the open axes the
        lengths other axes have, each its own; then those that fill each
        tensor its own way.
    """
    yield from STYLES
    longest = LONGEST_SENTENCE if takes_sentences_alone(entry) else 6
    for extent in range(1, longest + 1):
        for integers in ("zeros", "steps", "positions"):
            yield InputStyle(reals="interval", integers=integers, extent=extent)
    axes = [item.name for item in entry.telescope if isinstance(item, IndexBinder)]
    types = " ".join(render_static(item.type) for item in entry.parameters)
    fixed = {int(length) for length in re.findall(r"\bFin (\d+)", types)}
    lengths = sorted(fixed | {2, 3})
    if axes:
        for given in islice(product(lengths, repeat=len(axes)), MIXED):
            if len(set(given)) > 1 or given[0] > 6:
                yield InputStyle(
                    reals="interval",
                    integers="positions",
                    extent=3,
                    extents=dict(zip(axes, given, strict=True)),
                )
    tensors = [
        item.name
        for item in entry.parameters
        if (shaped := tensor_shape(item.type)) is not None
        and shaped[1]
        and _name(shaped[0]) in ("Real", "Complex")
    ]
    # Unit-width segments and three simplex rows of three controls
    # integrate to one in a Bernstein hazard. Event times stay interior.
    for item in entry.parameters:
        shape = tensor_shape(item.type)
        if item.name in tensors and shape is not None and len(shape[1]) == 1:
            yield InputStyle(
                reals="simplex",
                integers="positions",
                extent=3,
                fillings={item.name: "boundaries"},
            )
    # A law can take one Cholesky factor together with several covariance
    # matrices. In lexicographic order the first input may never vary
    # within the search budget, so try each matrix as the factor first.
    matrices = [
        item.name
        for item in entry.parameters
        if item.name in tensors
        and (shape := tensor_shape(item.type)) is not None
        and len(shape[1]) >= 2
        and shape[1][-1] == shape[1][-2]
    ]
    if len(matrices) > 1:
        for name in matrices:
            yield InputStyle(
                reals="definite",
                integers="positions",
                extent=3,
                fillings={name: "factor"},
            )
    if len(tensors) > 1:
        for given in islice(product(REALS, repeat=len(tensors)), MIXED):
            if len(set(given)) > 1:
                yield InputStyle(
                    reals="interval",
                    integers="positions",
                    extent=3,
                    fillings=dict(zip(tensors, given, strict=True)),
                )


def program_inputs(
    entry: ProgramEntry,
    style: InputStyle,
    declarations: ModuleDeclarations | None = None,
    entries: tuple[ProgramEntry, ...] = (),
    singletons: frozenset[str] = frozenset(),
) -> dict[str, InputData]:
    """Synthesize a value for each parameter of a program.

    Parameters
    ----------
    entry : ProgramEntry
        The program.
    style : InputStyle
        How its inputs are filled.
    declarations : ModuleDeclarations or None
        The declarations of its module, for a parameter whose axes are named
        by types.
    entries : tuple[ProgramEntry, ...]
        The module's entries. Generated chain cells carry the observation
        sites whose data the enclosing program takes.
    singletons : frozenset[str]
        Names of inputs over a singleton domain erased to Int.

    Returns
    -------
    dict[str, InputData]
        The value by parameter name.

    Raises
    ------
    InputError
        If a parameter's type gives no value to synthesize.
    """
    lengths: dict[str, int] = {
        name: int(given)
        for name, given in program_statics(entry, style).items()
        if given.isdecimal()
    }
    # The previous release used Int for the positions observed under
    # Categorical. Its checker accepted counts outside the class axis.
    # Generate positions for those observations under both releases.
    children = [child for child in entries if child.name.startswith(entry.name + ".")]
    positions = {
        site.name
        for program in (entry, *children)
        for site in program.sites
        if site.kind == "observe" and site.family == "Categorical"
    }
    # An observation is filled in the support of its law where one filling
    # is in it: a one-hot vector, a point of the simplex, or the factor of
    # a correlation matrix.
    observed = {
        site.name: SUPPORTED[FAMILIES[site.family].support]
        for program in (entry, *children)
        for site in program.sites
        if site.kind == "observe"
        and site.family in FAMILIES
        and FAMILIES[site.family].support in SUPPORTED
    }
    style = style.with_(fillings={**observed, **style.fillings})
    # The old scan sequence and generated step both expose finite
    # symbols as Int, including when a nested cell observes the symbol.
    if any(".scan_step" in item.name for item in entries):
        positions.update(p.name for p in entry.parameters if p.role == "domain")
    return {
        parameter.name: _parameter_input(
            parameter,
            style.with_(integers="zeros")
            if parameter.name in singletons
            else style.with_(integers="positions")
            if parameter.name in positions and style.integers == "counts"
            else style,
            lengths,
            declarations,
        )
        for parameter in entry.parameters
    }


def _parameter_input(
    parameter: ProgramParameter,
    style: InputStyle,
    lengths: Mapping[str, int],
    declarations: ModuleDeclarations | None,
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
    declarations : ModuleDeclarations or None
        The declarations of the program's module.

    Returns
    -------
    InputData
        The value, with the names and coordinates of its axes where a type
        names one.

    Raises
    ------
    InputError
        If the parameter's type gives no value to synthesize.
    """
    try:
        if parameter.role == "index_map" and style.integers != "zeros":
            style = style.with_(integers="positions")
        style = style.with_(reals=style.fillings.get(parameter.name, style.reals))
        shaped = tensor_shape(parameter.type)
        if declarations is None or shaped is None or not named_dimensions(shaped[1]):
            return type_input(parameter.type, style, lengths)
        axes = axis_coordinates(parameter.type, declarations)
        shape = tuple(len(axis.coordinates) for axis in axes)
        return {
            "dims": [axis.name for axis in axes],
            "coords": {axis.name: [*axis.coordinates] for axis in axes},
            "data": _tensor_input(shaped[0], shape, style, lengths),
        }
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
    return _tensor_input(element, shape, style, lengths)


def _tensor_input(
    element: TypeExpr,
    shape: tuple[int, ...],
    style: InputStyle,
    lengths: Mapping[str, int],
) -> InputData:
    """Synthesize a tensor.

    Parameters
    ----------
    element : TypeExpr
        The entries' type.
    shape : tuple[int, ...]
        The tensor's shape.
    style : InputStyle
        How it is filled.
    lengths : Mapping[str, int]
        The length of each open axis.

    Returns
    -------
    InputData
        The nested entries.

    Raises
    ------
    InputError
        If the entries' type gives no value to synthesize.
    """
    square = len(shape) > 1 and shape[-1] == shape[-2]
    entries: list[InputData] | None = None
    if _name(element) == "Int" and style.reals == "one_hot" and shape:
        entries = [int(entry) for entry in _one_hot(shape)]
    if _name(element) in ("Real", "Complex"):
        if style.reals == "simplex":
            entries = _simplex(shape)
        elif style.reals == "one_hot" and shape:
            entries = [*_one_hot(shape)]
        elif style.reals == "correlation" and square:
            entries = _correlation(shape)
        elif style.reals in ("definite", "factor") and square:
            entries = _definite(shape, factor=style.reals == "factor")
    if entries is None:
        entries = _entries(element, prod(shape), style, lengths)
    return _nested(entries, shape)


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
    name = "Real" if isinstance(element, TypeVariable) else _name(element)
    if name == "Real":
        if style.reals == "boundaries":
            return [float(index) for index in range(size)]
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
        vocabulary = style.words or ("a",)
        return [vocabulary[i % len(vocabulary)] for i in range(size)]
    if name in ("Int", "Nat"):
        return [_integer(at, style.integers) for at in range(size)]
    if name == "Fin" and isinstance(element, TypeApplication):
        (bound,) = element.arguments
        limit = _length(bound, lengths)
        if limit < 1:
            raise InputError(f"{render_static(element)} has no element")
        return [(at + 1) % limit for at in range(size)]
    raise InputError(f"no value of {render_static(element)} is synthesized")


def _integer(place: int, filling: IntegerFilling) -> int:
    """One integer of a filling.

    Parameters
    ----------
    place : int
        Its place among the entries.
    filling : IntegerFilling
        The filling.

    Returns
    -------
    int
        The integer.
    """
    match filling:
        case "counts":
            return _COUNTS[place % len(_COUNTS)]
        case "positions":
            return (place + 1) % 2
        case "zeros":
            return 0
        case "steps":
            return place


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


def _one_hot(shape: tuple[int, ...]) -> list[float]:
    """Vectors along the last axis with a single one, row by row.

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
    return [
        float(at == (row + 1) % width)
        for row in range(prod(shape[:-1]))
        for at in range(width)
    ]


def _correlation(shape: tuple[int, ...]) -> list[InputData]:
    """Cholesky factors of correlation matrices over the last two axes.

    Parameters
    ----------
    shape : tuple[int, ...]
        The tensor's shape, square in its last two axes.

    Returns
    -------
    list[InputData]
        The entries, in row-major order: each row has unit length and equal
        entries before its diagonal.
    """
    width = shape[-1]
    below = 0.5 / width
    return [
        below if column < row else sqrt(1.0 - row * below**2) if row == column else 0.0
        for _ in range(prod(shape[:-2]))
        for row in range(width)
        for column in range(width)
    ]


def _definite(shape: tuple[int, ...], *, factor: bool) -> list[InputData]:
    """Positive definite matrices over the last two axes, or their factors.

    Parameters
    ----------
    shape : tuple[int, ...]
        The tensor's shape, square in its last two axes.
    factor : bool
        Whether the entries above the diagonal are left at zero.

    Returns
    -------
    list[InputData]
        The entries, in row-major order: a diagonal of growing entries, each
        greater than the rest of its row, and one small number elsewhere.
    """
    width = shape[-1]
    return [
        1.0 + 0.25 * row
        if row == column
        else 0.0
        if factor and row < column
        else 0.25 / width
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
