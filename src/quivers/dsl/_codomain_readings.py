"""A kernel's draws read at its codomain through a conversion of their values.

A kernel ``k : A -> B ~ F`` draws values of ``B``. When ``F``'s samples
are values of another type, the family's registry record states how they
are read at ``B``, and the reading is one of two conversions:

* **By order.** A family whose record lists its finite support in the
  order of its element type, as Bernoulli lists ``(False, True)`` in
  ``Bool``'s order, is read at a finite set of as many elements: the
  ``i``-th value of the support is the ``i``-th element of ``Fin K``.
* **By the embedding.** A discrete family whose element is narrower on
  the numeric tower than the coordinates of the codomain, as a count
  family's ``Int`` is narrower than ``Real``, is read at the coordinate
  space by the tower's embedding
  ([`NUMERIC_PROMOTIONS`][quivers.dsl.pure_builtins.NUMERIC_PROMOTIONS]).
  The law at the codomain is the
  [pushforward](https://en.wikipedia.org/wiki/Pushforward_measure) of the
  family's law along the embedding, which is injective, so a coordinate
  outside the embedding's image has density zero and log density
  negative infinity.

A class family draws one of the ``K`` classes its parameter weighs, an
element of ``Fin K``. When its classes are named, by a kernel's finite
codomain, the support a ``marginalize`` step names, or the finite type of
the parameter's class axis, the draw is read as the element of that type at
the same position.

The draw itself stays at the family's own type: the site a run supplies
or a trace records holds that value, and the name a step binds is the
value converted. An observation at the codomain is scored at the value's
preimage, with the image's indicator added for the embedding.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

import didactic.api as dx

from quivers.dsl.ast_nodes import MarginalizeStep, ObserveStep, SampleStep
from quivers.dsl.pure_builtins import NUMERIC_PROMOTIONS
from quivers.qiec._models import QiecModel
from quivers.qiec.canonical import LOG_WEIGHT, tensor_shape, tensor_type
from quivers.qiec.families import DistributionFamily
from quivers.qiec.kinds import NAT
from quivers.qiec.terms import (
    OPAQUE_BY_VALUE,
    Comprehension,
    DistributionValue,
    FromOrdinal,
    Gather,
    LiteralData,
    LiteralValue,
    Local,
    LogDensity,
    Ordinal,
    PrimitiveApplication,
    Reduction,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    COMPLEX,
    INT,
    REAL,
    IndexLiteral,
    IndexTerm,
    TypeExpr,
    fin_type,
)

if TYPE_CHECKING:
    from quivers.dsl.program_elaboration import ObjectInfo, _Elaborator

type ReadStep = SampleStep | ObserveStep | MarginalizeStep
"""A step that draws through a kernel."""

#: The element types whose values have an order a finite support can be
#: listed in: the values in that order, and the primitive giving a value's
#: position in it. ``Bool``'s order puts ``False`` before ``True``, as
#: ``bool_to_int`` numbers them.
ORDERED_VALUES: Mapping[TypeExpr, tuple[tuple[LiteralData, ...], str]] = {
    BOOL: ((False, True), "bool_to_int"),
}

#: Each embedding of the numeric tower and its left inverse: the inverse
#: takes every value in the embedding's image back to the value embedded.
LEFT_INVERSES: Mapping[str, str] = {
    "int_to_real": "real_to_int",
    "real_to_complex": "re",
}

#: The equality of each coordinate type an embedding reaches.
EQUALITIES: Mapping[TypeExpr, str] = {REAL: "eq_real", COMPLEX: "eq_complex"}

#: The selection and the zero of each type an embedding starts from: an
#: observation off the image is scored at zero, which has no capacity a
#: family's density refuses, and its density is then discarded.
SELECTIONS: Mapping[TypeExpr, tuple[str, LiteralData]] = {
    INT: ("select_int", 0),
    REAL: ("select_real", 0.0),
}


class DrawReading(QiecModel):
    """How a kernel's draws are read at its codomain.

    Parameters
    ----------
    source
        The family's element type: the type of the value drawn.
    element
        The codomain's element type: the type of the value bound.
    reading
        ``"order"`` for a finite support read in its element type's order,
        ``"embedding"`` for a numeric embedding, ``"class"`` for a class read
        as the element at its position of the finite type naming it.
    steps
        The primitives taking a drawn value to the bound value, in order:
        the position primitive for an order, the tower's conversions for
        an embedding, none for a class.
    tag
        The serialization discriminator; always ``"draw_reading"``.
    """

    source: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    element: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    reading: Literal["order", "embedding", "class"]
    steps: tuple[str, ...] = ()
    tag: Literal["draw_reading"] = "draw_reading"


def class_reading(source: TypeExpr, element: TypeExpr) -> DrawReading | None:
    """The conversion that reads a class as an element of the type naming it.

    Parameters
    ----------
    source : TypeExpr
        The type drawn, ``Fin K``.
    element : TypeExpr
        The finite type of ``K`` elements that names the classes.

    Returns
    -------
    DrawReading | None
        The reading that keeps the position, or ``None`` when the classes
        are the elements of ``Fin K`` themselves.
    """
    if source == element:
        return None
    return DrawReading(source=source, element=element, reading="class")


def draw_reading(record: DistributionFamily, info: ObjectInfo) -> DrawReading | None:
    """The conversion that reads a family's draws at a kernel's codomain.

    Parameters
    ----------
    record : DistributionFamily
        The kernel's family.
    info : ObjectInfo
        The kernel's codomain object.

    Returns
    -------
    DrawReading | None
        The reading by order at a finite set of as many elements as the
        family's ordered finite support, or by the embedding at a
        coordinate space wider than a discrete family's element; ``None``
        when neither applies.
    """
    if info.coordinates is not None:
        steps = NUMERIC_PROMOTIONS.get((record.element, info.coordinates))
        if (
            not record.discrete
            or steps is None
            or record.element not in SELECTIONS
            or not all(step in LEFT_INVERSES for step in steps)
        ):
            return None
        return DrawReading(
            source=record.element,
            element=info.coordinates,
            reading="embedding",
            steps=steps,
        )
    ordered = ORDERED_VALUES.get(record.element)
    if (
        not info.finite
        or info.declared_type is not None
        or ordered is None
        or record.finite_support != ordered[0]
        or info.extent != len(ordered[0])
    ):
        return None
    return DrawReading(
        source=record.element,
        element=fin_type(IndexLiteral(value=len(ordered[0]), sort=NAT)),
        reading="order",
        steps=(ordered[1],),
    )


def with_element(value_type: TypeExpr, element: TypeExpr) -> TypeExpr:
    """A value's type with its element replaced, entrywise on a tensor.

    Parameters
    ----------
    value_type : TypeExpr
        A scalar type or a tensor type.
    element : TypeExpr
        The new element.

    Returns
    -------
    TypeExpr
        ``element``, or the tensor of it of the same shape.
    """
    shape = tensor_shape(value_type)
    return element if shape is None else tensor_type(element, shape[1])


def read_drawn(
    elaborator: _Elaborator,
    reading: DrawReading,
    drawn: Value,
    drawn_type: TypeExpr,
    node: ReadStep,
    path: tuple[str | int, ...],
) -> tuple[Value, TypeExpr]:
    """A drawn value converted to the codomain's element, entrywise.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, which builds the primitive applications.
    reading : DrawReading
        The reading.
    drawn : Value
        The value drawn, of the family's element or a tensor of it.
    drawn_type : TypeExpr
        Its type.
    node : object
        The step, for provenance.
    path : tuple[str | int, ...]
        The structural path of the conversion.

    Returns
    -------
    tuple[Value, TypeExpr]
        The bound value and its type.
    """
    shape = tensor_shape(drawn_type)
    sizes = None if shape is None else shape[1]
    value = drawn
    for index, step in enumerate(reading.steps):
        value = elaborator._primitive(step, (value,), node, (*path, index), sizes)
    result_type = with_element(drawn_type, reading.element)
    if reading.reading == "class":
        value = Ordinal(
            value=value,
            axis=reading.source,
            result_type=with_element(drawn_type, INT),
        )
    if reading.reading != "embedding":
        value = FromOrdinal(value=value, result_type=result_type)
    return value, result_type


def observed_point(
    elaborator: _Elaborator,
    reading: DrawReading,
    observed: Value,
    observed_type: TypeExpr,
    node: ReadStep,
    path: tuple[str | int, ...],
) -> tuple[Value, Value | None]:
    """The family's value an observation at the codomain is scored at.

    Read by order, the observed element's position names the value of
    the support at it. Read by the embedding, the left inverse of each
    conversion takes the observation back to the family's element, a
    non-finite coordinate taken to zero first, and the observation is in
    the image exactly when embedding that value gives the observation
    again. An observation off the image is scored at zero instead, so the
    family's density is evaluated only where it is defined, and the
    image's indicator discards it.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, which builds the primitive applications.
    reading : DrawReading
        The reading.
    observed : Value
        The observation, of the codomain's element or a tensor of it.
    observed_type : TypeExpr
        Its type.
    node : object
        The step, for provenance.
    path : tuple[str | int, ...]
        The structural path of the conversion.

    Returns
    -------
    tuple[Value, Value | None]
        The point at the family's element, and for the embedding the
        image's log indicator entrywise: a ``Real`` (or tensor of them),
        ``0`` in the image and negative infinity outside it.
    """
    shape = tensor_shape(observed_type)
    sizes = None if shape is None else shape[1]

    def primitive(name: str, *arguments: Value, at: str) -> Value:
        """A primitive applied entrywise over the observation's shape.

        Parameters
        ----------
        name : str
            The primitive.
        *arguments : Value
            Its arguments.
        at : str
            The last component of its structural path.

        Returns
        -------
        Value
            The application.
        """
        return elaborator._primitive(name, arguments, node, (*path, at), sizes)

    if reading.reading != "embedding":
        position = Ordinal(
            value=observed,
            axis=reading.element,
            result_type=with_element(observed_type, INT),
        )
        if reading.reading == "class":
            return (
                FromOrdinal(
                    value=position,
                    result_type=with_element(observed_type, reading.source),
                ),
                None,
            )
        return (
            primitive("ne_int", position, LiteralValue(value=0, type=INT), at="value"),
            None,
        )
    point = observed
    for index, step in reversed(tuple(enumerate(reading.steps))):
        inverse = LEFT_INVERSES[step]
        if inverse == "real_to_int":
            finite = primitive(
                "eq_real",
                primitive("sub_real", point, point, at=f"spread-{index}"),
                LiteralValue(value=0.0, type=REAL),
                at=f"finite-{index}",
            )
            point = primitive(
                "select_real",
                finite,
                point,
                LiteralValue(value=0.0, type=REAL),
                at=f"guarded-{index}",
            )
        point = primitive(inverse, point, at=f"inverse-{index}")
    embedded = point
    for index, step in enumerate(reading.steps):
        embedded = primitive(step, embedded, at=f"embedded-{index}")
    member = primitive(EQUALITIES[reading.element], embedded, observed, at="in-image")
    indicator = primitive(
        "log_probability",
        primitive("bool_to_real", member, at="membership"),
        at="indicator",
    )
    selection, zero = SELECTIONS[reading.source]
    scored = primitive(
        selection,
        member,
        point,
        LiteralValue(value=zero, type=reading.source),
        at="scored",
    )
    return scored, indicator


def indicator_weight(
    elaborator: _Elaborator,
    indicator: Value,
    indicator_type: TypeExpr,
    batch: tuple[IndexTerm, ...],
    node: ReadStep,
    path: tuple[str | int, ...],
) -> Value:
    """An entrywise log indicator totalled over every axis but the batch.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, which builds the primitive applications.
    indicator : Value
        The log indicator, a ``Real`` or a tensor of them whose leading
        axes are the observation's batch axes.
    indicator_type : TypeExpr
        Its type.
    batch : tuple
        The extents of the batch axes the observation's density keeps.
    node : object
        The step, for provenance.
    path : tuple[str | int, ...]
        The structural path of the total.

    Returns
    -------
    Value
        A ``LogWeight``, or a tensor of them over the batch axes.
    """
    shape = tensor_shape(indicator_type)
    sizes = () if shape is None else shape[1]
    extents = sizes[: len(batch)]
    if len(sizes) == len(batch):
        return elaborator._primitive(
            "as_weight", (indicator,), node, (*path, "weight"), extents or None
        )
    rows = tuple(
        Local(name=f"__indicator_row_{index}", type=INT) for index in range(len(batch))
    )
    entry: Value = indicator
    remaining = sizes
    for row in rows:
        remaining = remaining[1:]
        entry = Gather(
            value=entry,
            index=Var(local=row),
            result_type=tensor_type(REAL, remaining),
        )
    result: Value = elaborator._primitive(
        "as_weight",
        (Reduction(operator="sum", value=entry, result_type=REAL),),
        node,
        (*path, "weight"),
    )
    for position in reversed(range(len(rows))):
        result = Comprehension(
            binder=rows[position],
            extent=extents[position],
            body=result,
            result_type=tensor_type(LOG_WEIGHT, extents[position:]),
        )
    return result


def observed_through_reading(
    density: Value, observed: Mapping[str, str]
) -> LogDensity | None:
    """The observation a density scored through a reading states.

    A reader with no form for the conversions, such as a target language
    whose own families take the observed value, scores the observation by
    the family's density at it. The two agree on the reading's image: the
    elements of ``Fin 2`` and the integers among the reals.

    Parameters
    ----------
    density : Value
        A log density, as a program scores it, with its axes erased, so an
        element of ``Fin 2`` is its position.
    observed : Mapping[str, str]
        The family each observed name is scored under.

    Returns
    -------
    LogDensity | None
        The family's density at the observed name, when ``density`` is
        what `observed_point` and `indicator_weight` build from it;
        ``None`` for any other term.
    """
    law = density
    if isinstance(density, PrimitiveApplication) and density.name == "add_weight":
        law = density.arguments[0]
    if not isinstance(law, LogDensity) or not isinstance(
        law.sampleable, DistributionValue
    ):
        return None
    point = law.value
    if not isinstance(point, PrimitiveApplication):
        return None
    read: Value | None = None
    if law is density and point.name == "ne_int":
        # The position of an element of `Fin 2`, read as a truth value.
        read, zero = point.arguments
        if not isinstance(zero, LiteralValue) or zero.value != 0:
            return None
    elif law is not density and point.name == "select_int":
        member, preimage, zero = point.arguments
        if not isinstance(member, PrimitiveApplication) or member.name != "eq_real":
            return None
        embedded, coordinate = member.arguments
        if (
            isinstance(embedded, PrimitiveApplication)
            and embedded.name == "int_to_real"
            and embedded.arguments == (preimage,)
            and isinstance(zero, LiteralValue)
            and zero.value == 0
        ):
            read = coordinate
    if (
        not isinstance(read, Var)
        or observed.get(read.local.name) != law.sampleable.name
    ):
        return None
    return law.with_(value=read)


__all__: list[str] = []
