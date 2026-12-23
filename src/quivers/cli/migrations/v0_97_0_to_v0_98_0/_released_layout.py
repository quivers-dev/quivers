"""The axis layout v0.97.0 gave a tensor type, frozen for the hop.

At v0.97.0 a tensor's layout was not the order its type wrote its axes in:
the compiler sorted named axes by the rendering of their types and kept
positional axes (``Fin n``) after them in written order, a stable sort by
``_axis_key`` in ``quivers.qiec.axes``. A tabulation's layout was the
sorted order of its binders' axes and its body's together. The hop
rewrites each layout-dependent site so that its written order is that
layout, so it needs the layout exactly as v0.97.0 computed it, from the
renderings v0.97.0 gave: the renderers below are v0.97.0's, unchanged but
for their names, applied to the types the current front end elaborates.
They read only the kinds of static term a v0.97.0 program can denote.
"""

from __future__ import annotations

from quivers.qiec.effects import EffectRow
from quivers.qiec.kinds import UserIndexSort
from quivers.qiec.types import (
    AbstractAxisExtent,
    AxisExtent,
    AxisType,
    EffectRef,
    EffectVariable,
    EqualityType,
    FunctionType,
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    RecordType,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeId,
    TypeRow,
    TypeVariable,
    UNIT,
    VariantType,
)

__all__ = ["released_axis_key", "released_layout"]


def released_axis_key(dimension: IndexTerm) -> tuple[int, str]:
    """The sort key v0.97.0 gave one dimension.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.

    Returns
    -------
    tuple[int, str]
        ``(0, rendering)`` for a named axis, ``(1, "")`` for a positional
        one.
    """
    if isinstance(dimension, AxisExtent | AbstractAxisExtent):
        return (0, _released_render_axis(dimension.axis))
    return (1, "")


def released_layout(dimensions: tuple[IndexTerm, ...]) -> tuple[int, ...]:
    """The written position of each axis in the layout v0.97.0 gave.

    Parameters
    ----------
    dimensions : tuple[IndexTerm, ...]
        The dimensions, in written order.

    Returns
    -------
    tuple[int, ...]
        The positions, in v0.97.0's layout order: named axes sorted by
        the rendering of their types, repeats in written order, then
        positional axes in written order.
    """
    return tuple(
        sorted(range(len(dimensions)), key=lambda at: released_axis_key(dimensions[at]))
    )


_TENSOR_ID = TypeId.derive("builtin", "Tensor")
"""The identity of the builtin tensor constructor, which renders as axes."""


def _released_render_row_entries(row: EffectRow) -> str:
    """Render an effect row's instances and tail without delimiters.

    Parameters
    ----------
    row : EffectRow
        The row to render.

    Returns
    -------
    str
        Each instance's stable identifier, then ``| tail`` for an open row.
    """
    entries = ", ".join(str(entry.instance) for entry in row.entries)
    if row.tail is None:
        return entries
    return f"{entries} | {row.tail.name}" if entries else f"| {row.tail.name}"


def _released_render_row_fields(row: TypeRow, separator: str) -> str:
    """Render a row's entries and tail without delimiters.

    Parameters
    ----------
    row : TypeRow
        The row to render.
    separator : str
        What separates two entries.

    Returns
    -------
    str
        ``label : type`` per entry in canonical order, then ``| tail`` for
        an open row; a ``Unit`` payload is written as the bare label.
    """
    entries = separator.join(
        field.label
        if field.type == UNIT
        else f"{field.label} : {_released_render_static(field.type)}"
        for field in row.fields
    )
    if row.tail is None:
        return entries
    return f"{entries} | {row.tail.name}" if entries else f"| {row.tail.name}"


def _released_render_static(term: StaticArgument) -> str:
    """Render a static term in the surface spelling.

    Parameters
    ----------
    term : StaticArgument
        The type, index, or effect term to render.

    Returns
    -------
    str
        A readable rendering: a constructor applied to its arguments in
        brackets, with shape arguments in parentheses after them; an
        arrow for a function type; an equality with ``~``; a shape as a
        bracketed dimension list; an index constructor as a call.

    Raises
    ------
    TypeError
        If the term is not a static term.
    """
    if isinstance(term, TypeVariable | EffectVariable | IndexVariable):
        return term.name
    if isinstance(term, AxisExtent | AbstractAxisExtent):
        return _released_render_axis(term.axis)
    if isinstance(term, IndexLiteral):
        return str(term.value)
    if isinstance(term, IndexProduct):
        rendered = _released_render_static(term.factors[0])
        for factor in term.factors[1:]:
            rendered = f"nat_mul({rendered}, {_released_render_static(factor)})"
        return rendered
    if isinstance(term, IndexSum):
        parts = [_released_render_static(variable) for variable in term.terms]
        if term.constant:
            parts.append(str(term.constant))
        rendered = parts[0]
        for part in parts[1:]:
            rendered = f"nat_add({rendered}, {part})"
        return rendered
    if isinstance(term, IndexConstructor):
        if not term.arguments:
            return term.name
        inner = ", ".join(
            _released_render_static(argument) for argument in term.arguments
        )
        return f"{term.name}({inner})"
    if isinstance(term, IndexInstantiation):
        body = _released_render_static(term.body)
        if not term.values:
            return body
        inner = ", ".join(_released_render_static(value) for value in term.values)
        return f"{body}[{inner}]"
    if isinstance(term, ShapeIndex):
        inner = ", ".join(
            _released_render_static(dimension) for dimension in term.dimensions
        )
        return f"[{inner}]"
    if (
        isinstance(term, TypeApplication)
        and term.constructor.id == _TENSOR_ID
        and len(term.arguments) == 2
        and isinstance(term.arguments[1], ShapeIndex)
        and term.arguments[1].dimensions
    ):
        element = term.arguments[0]
        rendered = _released_render_static(element)
        if isinstance(element, FunctionType | EqualityType):
            rendered = f"({rendered})"
        axes = ", ".join(
            _released_render_dimension(item) for item in term.arguments[1].dimensions
        )
        return f"{rendered}[{axes}]"
    if isinstance(term, TypeApplication | EffectRef):
        name = term.constructor.name if isinstance(term, TypeApplication) else term.name
        statics = [
            _released_render_static(argument)
            for argument in term.arguments
            if not isinstance(argument, ShapeIndex)
        ]
        shapes = [
            _released_render_static(argument)
            for argument in term.arguments
            if isinstance(argument, ShapeIndex)
        ]
        rendered = name
        if statics:
            rendered += f"[{', '.join(statics)}]"
        if shapes:
            rendered += f"({', '.join(shapes)})"
        return rendered
    if isinstance(term, FunctionType):
        parameter = _released_render_static(term.parameter)
        if isinstance(term.parameter, FunctionType):
            parameter = f"({parameter})"
        rendered = f"{parameter} -> {_released_render_static(term.result)}"
        if term.effects.entries or term.effects.tail is not None:
            rendered += " !{" + _released_render_row_entries(term.effects) + "}"
        return rendered
    if isinstance(term, TypeRow):
        return _released_render_row_fields(term, ", ")
    if isinstance(term, RecordType):
        return "{" + _released_render_row_fields(term.row, ", ") + "}"
    if isinstance(term, VariantType):
        return "<" + _released_render_row_fields(term.row, ", ") + ">"
    if isinstance(term, EqualityType):
        return f"{_released_render_static(term.left)} ~ {_released_render_static(term.right)}"
    raise TypeError(f"not a static term: {term!r}")


def _released_render_axis(axis: AxisType) -> str:
    """Render what a named axis ranges over, as a tensor type spells it.

    Parameters
    ----------
    axis : AxisType
        A finite type or a finite index sort.

    Returns
    -------
    str
        The sort's name, or the type's rendering; a product type renders
        with ``*`` between parenthesized components.
    """
    if isinstance(axis, UserIndexSort):
        return axis.name
    if (
        isinstance(axis, TypeApplication)
        and axis.constructor.id
        == TypeId.derive("builtin", "Product", len(axis.arguments))
        and len(axis.arguments) >= 2
    ):
        return (
            "("
            + " * ".join(_released_render_static(item) for item in axis.arguments)
            + ")"
        )
    return _released_render_static(axis)


def _released_render_dimension(dimension: IndexTerm) -> str:
    """Render one tensor dimension as the axis it is written as.

    Parameters
    ----------
    dimension : IndexTerm
        A named axis's extent, or a positional extent.

    Returns
    -------
    str
        The axis's type for a named dimension, ``Fin n`` for a positional
        one.
    """
    if isinstance(dimension, AxisExtent | AbstractAxisExtent):
        return _released_render_axis(dimension.axis)
    return f"Fin {_released_render_static(dimension)}"
