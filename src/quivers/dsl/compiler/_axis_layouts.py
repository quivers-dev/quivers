"""The arguments of a checked law, and the axes of the law each varies along.

The checked program lays each argument of a law out over the law's axes
([`lay_out`][quivers.qiec._axis_alignment.lay_out]). The compiled
runtime reads those layouts here, for a draw's own arguments and for those of
the laws nested in it, and lays its tensors out the same way.
"""

from __future__ import annotations

from collections.abc import Iterator

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.compiler._call_lowering import _value_type
from quivers.qiec._axis_alignment import axis_alignment
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.terms import (
    Comprehension,
    DistributionValue,
    Gather,
    Local,
    TensorValue,
    Value,
    Var,
)
from quivers.qiec.types import IndexLiteral, IndexTerm, TypeExpr


def static_extents(type_: TypeExpr) -> tuple[int, ...] | None:
    """The extents of a checked value whose every extent a literal fixes.

    Parameters
    ----------
    type_ : TypeExpr
        The value's checked type.

    Returns
    -------
    tuple[int, ...] | None
        ``()`` for a value that is not a tensor, a tensor's extents
        outermost first, or ``None`` when an extent is not a literal.
    """
    split = tensor_shape(type_)
    if split is None:
        return ()
    extents: list[int] = []
    for dimension in split[1]:
        if not isinstance(dimension, IndexLiteral) or not isinstance(
            dimension.value, int
        ):
            return None
        extents.append(dimension.value)
    return tuple(extents)


class LawArgument(ValueModel):
    """One argument of a checked law, or of a law nested in it.

    Parameters
    ----------
    shape
        The extents of the value the program computes for it, or ``None`` when
        one is open.
    layout
        For each axis of the enclosing plate and then of the argument's own
        law, the leading axis of the value it is, or ``None``. ``None`` as a
        whole for an argument with every axis in order, or none.
    sizes
        The extent of each of those axes.
    outer
        The number of the enclosing plate's axes.
    """

    shape: tuple[int, ...] | None
    layout: tuple[int | None, ...] | None = None
    sizes: tuple[IndexTerm, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    outer: int = 0


def _is_law(value: Value) -> bool:
    """Whether a value is a law, or one law for each element of a plate."""
    while isinstance(value, Comprehension):
        value = value.body
    return isinstance(value, DistributionValue)


def law_arguments(
    value: Value,
    path: tuple[str | int, ...] = (),
    plate: tuple[tuple[Local, IndexTerm], ...] = (),
    drawn: int = 0,
) -> Iterator[tuple[tuple[str | int, ...], LawArgument]]:
    """The arguments of a law and of the laws nested in it, by path.

    Parameters
    ----------
    value : Value
        The law, or a value inside it.
    path : tuple[str | int, ...]
        The path to it, which starts at the measure a ``Normalize`` holds.
    plate : tuple[tuple[Local, IndexTerm], ...]
        The coordinates of the plate the law is read at, with their extents.
    drawn : int
        How many of them, the first ones, are the draw's own axes.

    Yields
    ------
    tuple[tuple[str | int, ...], LawArgument]
        The path to an argument, by parameter names and positions in lists,
        and the argument. A list is one, and so is each of its items.
    """
    if _is_law(value):
        while isinstance(value, Comprehension):
            plate = (*plate, (value.binder, value.extent))
            value = value.body
        if not path:
            drawn = len(plate)
        assert isinstance(value, DistributionValue)
        for name, item in value.arguments:
            unwritten = not path and value.name == "Normalize"
            yield from law_arguments(
                item, path if unwritten else (*path, name), plate, drawn
            )
        return
    if isinstance(value, TensorValue):
        for position, item in enumerate(value.items):
            yield from law_arguments(item, (*path, position), plate, drawn)
    alignment = axis_alignment(value)
    source = value if alignment is None else alignment.source
    coordinates = tuple(binder for binder, _ in plate)
    # What the program computes has the axes the plate reads it at.
    read: list[Local] = []
    while (
        isinstance(source, Gather)
        and isinstance(source.index, Var)
        and source.index.local in coordinates
    ):
        read.insert(0, source.index.local)
        source = source.value
    shape = static_extents(_value_type(source))
    if alignment is None and (drawn < 2 or not read):
        yield path, LawArgument(shape=shape)
        return
    # A draw over several axes reads a value at some of them, in any place.
    own, sizes = ((), ()) if alignment is None else (alignment.layout, alignment.sizes)
    yield (
        path,
        LawArgument(
            shape=shape,
            layout=(
                *(
                    read.index(binder) if binder in read else None
                    for binder in coordinates
                ),
                *(None if axis is None else axis + len(read) for axis in own),
            ),
            sizes=(*(size for _, size in plate), *sizes),
            outer=len(plate),
        ),
    )
