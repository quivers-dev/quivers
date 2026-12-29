"""Matching the parameters of a draw to the axes of its site.

The elaborator keeps, for each program, the declared object each axis of each
bound name ranges over. A parameter of a draw is laid out over the draw's axes
by those objects, so its reading is the same whatever sizes the objects have.
The matched argument is part of the elaborated term, which every evaluator and
every transpile target reads.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

from quivers.dsl._axis_objects import (
    AxisMatchError,
    AxisObjectConflict,
    AxisObjectReader,
    AxisObjects,
    join_objects,
    match_axes,
)
from quivers.dsl.ast_nodes import (
    ObjectDecl,
    ObjectExpr,
    ObjectProduct,
    QiecFinType,
    QiecIndexName,
    QiecTypeExpr,
    TypeFromExpr,
    TypeName,
)
from quivers.qiec._axis_alignment import lay_out
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.families import DistributionFamily
from quivers.qiec.phrases import mention_static, phrase
from quivers.qiec.terms import (
    Comprehension,
    DistributionValue,
    PlateAxis,
    PlateShape,
    TensorKernel,
    Value,
    Var,
)
from quivers.qiec.types import (
    AbstractAxisExtent,
    AxisExtent,
    IndexTerm,
    IndexVariable,
    TypeExpr,
    axis_name,
)

if TYPE_CHECKING:
    from quivers.dsl.program_elaboration import _Scope
    from quivers.dsl.qiec_lowering import _Elaborator


def object_aliases(statements: Sequence[object]) -> dict[str, str]:
    """The object each object declared as another one's name stands for.

    Parameters
    ----------
    statements : Sequence[object]
        A module's statements.

    Returns
    -------
    dict[str, str]
        For ``object B : A``, ``B`` to what ``A`` stands for.
    """
    declared: set[str] = set()
    aliases: dict[str, str] = {}
    for statement in statements:
        if not isinstance(statement, ObjectDecl):
            continue
        init = statement.init
        target = (
            init.expr.name
            if isinstance(init, TypeFromExpr) and isinstance(init.expr, TypeName)
            else None
        )
        for name in statement.names:
            if target is not None and target in declared:
                aliases[name] = aliases.get(target, target)
            declared.add(name)
    return aliases


def canonical_object(elaborator: _Elaborator, name: str) -> str:
    """The name of the object a name stands for.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        An object's name.

    Returns
    -------
    str
        The name an alias resolves to, a product's factors joined for a
        product, and the name itself for any other object.
    """
    resolved = elaborator._object_aliases.get(name, name)
    info = elaborator._program_objects.get(resolved)
    if info is None or info.arrow_factors is None:
        return resolved
    return " * ".join(
        canonical_object(elaborator, factor.name) for factor in info.arrow_factors
    )


def note_written_object(
    elaborator: _Elaborator,
    value: Comprehension | TensorKernel,
    written: ObjectExpr | QiecTypeExpr,
) -> None:
    """Keep the object the axis a term forms is written over.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    value : Comprehension | TensorKernel
        The term.
    written : ObjectExpr | QiecTypeExpr
        What its binder, or its static axis, is written as. One that is not a
        declared object, such as a size, states none.
    """
    name = written_object(elaborator, written)
    if name is not None:
        elaborator._written_objects[id(value)] = (value, name)


def written_object(
    elaborator: _Elaborator, written: ObjectExpr | QiecTypeExpr
) -> str | None:
    """The declared object an axis is written over.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    written : ObjectExpr | QiecTypeExpr
        An object expression, or an axis of a tensor type.

    Returns
    -------
    str | None
        The object's name, or ``None`` for an axis written by its size.
    """
    if isinstance(written, QiecFinType) and isinstance(written.extent, QiecIndexName):
        name = written.extent.name
    elif isinstance(written, TypeName):
        name = written.name
    elif isinstance(written, ObjectProduct):
        factors = tuple(
            written_object(elaborator, factor) for factor in written.components
        )
        if any(factor is None for factor in factors):
            return None
        return " * ".join(factor for factor in factors if factor is not None)
    else:
        return None
    if name not in elaborator._program_objects:
        return None
    return canonical_object(elaborator, name)


def plate_objects(elaborator: _Elaborator, axes: Sequence[PlateAxis]) -> AxisObjects:
    """The object each axis of a plate ranges over.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    axes : Sequence[PlateAxis]
        The axes.

    Returns
    -------
    AxisObjects
        One entry per axis, ``None`` for one no declared object names.
    """
    found: list[str | None] = []
    for axis in axes:
        if isinstance(axis.size, AxisExtent | AbstractAxisExtent):
            found.append(canonical_object(elaborator, axis_name(axis.size)))
        elif axis.name in elaborator._product_objects:
            found.append(elaborator._product_objects[axis.name])
        elif axis.name in elaborator._program_objects:
            found.append(canonical_object(elaborator, axis.name))
        else:
            found.append(None)
    return tuple(found)


def read_objects(
    elaborator: _Elaborator,
    value: Value,
    bound: Mapping[str, AxisObjects],
    node: object,
) -> AxisObjects:
    """The object each axis of a value ranges over.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    value : Value
        The value.
    bound : Mapping[str, AxisObjects]
        The objects of the axes of each name bound so far.
    node : object
        The source node.

    Returns
    -------
    AxisObjects
        One entry per axis, ``None`` for an axis whose object nothing states.

    Raises
    ------
    QiecDiagnosticError
        If an elementwise operation inside the value joins two objects.
    """

    def written(term: Comprehension | TensorKernel) -> str | None:
        """The object written for a term's own axis.

        Parameters
        ----------
        term : Comprehension | TensorKernel
            The term.

        Returns
        -------
        str | None
            The object, or ``None`` when none was.
        """
        kept = elaborator._written_objects.get(id(term))
        return None if kept is None else kept[1]

    reader = AxisObjectReader(
        bound, written, lambda name: canonical_object(elaborator, name)
    )
    try:
        return reader.read(value)
    except AxisObjectConflict as conflict:
        elaborator._fail(
            node,
            f"an elementwise operation joins an axis over {conflict.first!r} with one "
            f"over {conflict.second!r}, which are two objects; to read one over the "
            f"other's axis, write `reindex_axis[Fin {conflict.first}](...)`",
            code="qiec-axis",
        )


def parameter_objects(
    elaborator: _Elaborator,
    arguments: Sequence[tuple[str, AxisObjects, tuple[str | None, ...]]],
    objects: Mapping[str, str],
) -> dict[str, AxisObjects]:
    """The objects the axes of a drawn program's arguments are over in its body.

    An argument fills a parameter, whose declared type names the object each of
    its axes is over: the one the draw gives that name.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, which holds the objects of the program's body.
    arguments : Sequence[tuple[str, AxisObjects, tuple[str | None, ...]]]
        For each argument, the name it is bound to, the objects its axes are
        over where the draw is, and the names its parameter's type gives them.
    objects : Mapping[str, str]
        The object each static name of the program stands for.

    Returns
    -------
    dict[str, AxisObjects]
        The objects of each name. One that fills two parameters over different
        objects has none at the axis where they differ.
    """
    found: dict[str, AxisObjects] = {}
    for name, held, written in arguments:
        stated: list[str | None] = []
        for outer, label in zip(held, written, strict=True):
            target = None if label is None else objects.get(label, label)
            stated.append(
                canonical_object(elaborator, target)
                if target is not None and target in elaborator._program_objects
                else outer
            )
        earlier = found.get(name, tuple(stated))
        found[name] = tuple(
            item if item == other else None
            for item, other in zip(stated, earlier, strict=True)
        )
    return found


def draw_axes(
    record: DistributionFamily, plate: PlateShape
) -> tuple[tuple[PlateAxis, ...], tuple[PlateAxis, ...]]:
    """A draw's axes, apart from those of each variate.

    Parameters
    ----------
    record : DistributionFamily
        The family.
    plate : PlateShape
        The draw's plate.

    Returns
    -------
    tuple[tuple[PlateAxis, ...], tuple[PlateAxis, ...]]
        The axes a parameter may vary along, and the variate's own.
    """
    own = min(record.event_rank, len(plate.event))
    split = len(plate.event) - own
    return (*plate.batch, *plate.event[:split]), plate.event[split:]


def _described(objects: AxisObjects, axis: int) -> str:
    """How a diagnostic names one axis.

    Parameters
    ----------
    objects : AxisObjects
        The objects of the axes.
    axis : int
        The axis's position.

    Returns
    -------
    str
        Its object, or its position when nothing states one.
    """
    name = objects[axis]
    return f"axis {axis}" if name is None else f"axis over {name!r}"


def match_positions(
    elaborator: _Elaborator,
    label: str,
    held: AxisObjects,
    sizes: Sequence[IndexTerm],
    axes: Sequence[PlateAxis],
    node: object,
    objects: AxisObjects | None = None,
) -> tuple[int, ...]:
    """The axis of a draw each axis of a parameter is, or a diagnostic.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    label : str
        The parameter, as diagnostics name it.
    held : AxisObjects
        The objects of the argument's leading axes.
    sizes : Sequence[IndexTerm]
        Their extents.
    axes : Sequence[PlateAxis]
        The draw's axes.
    node : object
        The source node.
    objects : AxisObjects or None
        The objects of the draw's axes; those their names state when absent.

    Returns
    -------
    tuple[int, ...]
        For each axis of the argument, a position among the draw's.

    Raises
    ------
    QiecDiagnosticError
        If an axis is none of the draw's, or may be several of them.
    """
    try:
        return match_axes(
            held,
            sizes,
            plate_objects(elaborator, axes) if objects is None else objects,
            tuple(axis.size for axis in axes),
        )
    except AxisMatchError as error:
        subject = _described(held, error.axis)
        named = plate_objects(elaborator, axes) if objects is None else objects
        shown = tuple(
            axis.name if objects is None else name or f"axis {place}"
            for place, (axis, name) in enumerate(zip(axes, named, strict=True))
        )
        names = ", ".join(shown)
        if error.candidates:
            choices = " or ".join(repr(shown[place]) for place in error.candidates)
            elaborator._fail(
                node,
                f"the {subject} of {label} may be the draw's axis {choices}; name the "
                "object it is over, in the type of the input it reads, by the binder "
                "of the comprehension that forms it, or with "
                "`reindex_axis[Fin <object>](...)`",
                code="qiec-axis",
            )
        elaborator._fail(
            node,
            phrase(
                f"the {subject} of {label}, of ",
                mention_static(sizes[error.axis]),
                f" entries, is none of the draw's axes, which are {names}; name it in "
                "the draw's `over` clause, or read it over one of them with "
                "`reindex_axis[Fin <object>](...)`",
            ),
            code="qiec-axis",
        )


def align_arguments(
    elaborator: _Elaborator,
    record: DistributionFamily,
    arguments: Sequence[tuple[str, Value]],
    plate: PlateShape,
    scope: _Scope,
    bound: dict[str, AxisObjects],
    node: object,
    runs: int = 0,
    varying: Mapping[str, tuple[int, ...]] = MappingProxyType({}),
) -> list[tuple[str, Value]]:
    """Lay each argument of a draw out over the draw's axes, by object.

    The first axes of a site of a program drawn over a plate are the runs of
    the program. An argument has the ones it varies with in front, and its
    other axes are read among the axes the program itself gives the site.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    record : DistributionFamily
        The family.
    arguments : Sequence[tuple[str, Value]]
        The lowered arguments.
    plate : PlateShape
        The draw's plate, whose axes the step names.
    scope : _Scope
        The scope.
    bound : dict[str, AxisObjects]
        The objects of the axes of each name bound so far, which gains those
        a match gives an axis nothing named before.
    node : object
        The source node.
    runs : int
        How many of the draw's first axes are runs of the program it is in.
    varying : Mapping[str, tuple[int, ...]]
        The runs each argument varies with, by parameter. The axes of one it
        leaves out are read among all the draw's.

    Returns
    -------
    list[tuple[str, Value]]
        The arguments, each reading its own axes at the draw's entry. An
        argument of a shape no axes of the draw have is left for the kernel
        to report.

    Raises
    ------
    QiecDiagnosticError
        If an axis of an argument is over an object the draw does not name,
        or its object is unknown and its size is that of several, or if a
        site of a drawn program names none of the axes an argument has.
    """
    axes, _ = draw_axes(record, plate)
    sizes = tuple(axis.size for axis in axes)
    named = plate_objects(elaborator, axes)
    ranks = {parameter.name: parameter.rank for parameter in record.parameters}
    aligned: list[tuple[str, Value]] = []
    for name, value in arguments:
        type_ = elaborator._value_type(value, scope.context(), node)
        shape = tensor_shape(type_)
        leading = 0 if shape is None else len(shape[1]) - ranks.get(name, 0)
        if shape is None or not 0 < leading <= len(axes):
            aligned.append((name, value))
            continue
        front = varying.get(name)
        skipped = 0 if front is None else runs
        front = front or ()
        own = axes[skipped:]
        held = tuple(shape[1][len(front) : leading])
        objects = read_objects(elaborator, value, bound, node)[:leading]
        if held and not own:
            elaborator._fail(
                node,
                phrase(
                    f"parameter {name!r} of {record.name!r} has axes of ",
                    *elaborator._extents(held),
                    " entries at each run of the program, and the draw names no axis "
                    "of its own; name them with ",
                    *elaborator._clause_over(held, before_event=record.event_rank > 0),
                ),
                code="qiec-distribution",
            )
        if not set(objects[len(front) :]) - {None} & set(named[skipped:]) and any(
            size not in sizes[skipped:] for size in held
        ):
            # No axis is over an object of the draw, and one has a size none
            # of the draw's has: the shapes themselves disagree.
            aligned.append((name, value))
            continue
        places = (
            *front,
            *(
                skipped + place
                for place in match_positions(
                    elaborator,
                    f"parameter {name!r} of {record.name!r}",
                    objects[len(front) :],
                    held,
                    own,
                    node,
                )
            ),
        )
        if isinstance(value, Var):
            # An axis nothing named before is the draw's from here on.
            known = bound.get(value.local.name, (None,) * len(shape[1]))
            bound[value.local.name] = (
                *(
                    named[place] if item is None else item
                    for item, place in zip(objects, places, strict=True)
                ),
                *known[leading:],
            )
        aligned.append((name, lay_out(value, type_, places, sizes)))
    return aligned


def align_base(
    elaborator: _Elaborator,
    record: DistributionFamily,
    arguments: Sequence[tuple[str, Value]],
    gathered: Collection[str],
    scope: _Scope,
    bound: Mapping[str, AxisObjects],
    node: object,
) -> tuple[list[tuple[str, Value]], PlateShape]:
    """The base of an ``Independent`` law over the axes its parameters have.

    Nothing names the base's own axes, so they are those of the parameter with
    the most, and each other parameter is laid out over them by object.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    record : DistributionFamily
        The base's family.
    arguments : Sequence[tuple[str, Value]]
        Its lowered arguments, read at one element of the enclosing plate.
    gathered : Collection[str]
        The parameters that vary along the enclosing plate. One with no axis
        of the base is laid out over them too, so that the base is one shape
        at every element.
    scope : _Scope
        The scope.
    bound : Mapping[str, AxisObjects]
        The objects of the axes of each name bound so far.
    node : object
        The source node.

    Returns
    -------
    tuple[list[tuple[str, Value]], PlateShape]
        The arguments laid out, and the base's plate.

    Raises
    ------
    QiecDiagnosticError
        If two parameters have axes no one batch holds.
    """
    ranks = {parameter.name: parameter.rank for parameter in record.parameters}
    held: dict[str, tuple[TypeExpr, tuple[IndexTerm, ...]]] = {}
    for name, value in arguments:
        type_ = elaborator._value_type(value, scope.context(), node)
        shape = tensor_shape(type_)
        if shape is not None and len(shape[1]) > ranks[name]:
            held[name] = (type_, tuple(shape[1][: len(shape[1]) - ranks[name]]))
    if not held:
        return list(arguments), PlateShape()
    sizes = max((batch for _, batch in held.values()), key=len)
    if any(
        batch != sizes if len(batch) == len(sizes) else not set(batch) <= set(sizes)
        for _, batch in held.values()
    ):
        elaborator._fail(
            node,
            "Independent base parameters have incompatible batch axes",
            code="qiec-distribution",
        )
    objects = joined_batch(elaborator, record, arguments, len(sizes), bound, node)
    axes = tuple(
        PlateAxis(name=f"__independent_batch_{i}", size=size)
        for i, size in enumerate(sizes)
    )
    aligned: list[tuple[str, Value]] = []
    for name, value in arguments:
        type_, batch = held.get(name, (None, ()))
        if type_ is None and name in gathered:
            type_ = elaborator._value_type(value, scope.context(), node)
        if type_ is not None and len(batch) < len(sizes):
            places = match_positions(
                elaborator,
                f"parameter {name!r} of {record.name!r}",
                read_objects(elaborator, value, bound, node)[: len(batch)],
                batch,
                axes,
                node,
                objects,
            )
            value = lay_out(value, type_, places, sizes)
        aligned.append((name, value))
    return aligned, PlateShape(batch=axes)


def variate_objects(
    elaborator: _Elaborator,
    record: DistributionFamily,
    arguments: Sequence[tuple[str, Value]],
    plate: PlateShape,
    bound: Mapping[str, AxisObjects],
    node: object,
) -> AxisObjects:
    """The objects of the axes of one variate of a draw.

    A family's shape signature gives one extent to each axis of the variate
    and of the parameters. Axes of one extent are one axis, so they are over
    one object: that of the plate, or of the parameters that state it.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    record : DistributionFamily
        The family.
    arguments : Sequence[tuple[str, Value]]
        The lowered arguments.
    plate : PlateShape
        The draw's plate.
    bound : Mapping[str, AxisObjects]
        The objects of the axes of each name bound so far.
    node : object
        The source node.

    Returns
    -------
    AxisObjects
        One entry per axis of the variate.

    Raises
    ------
    QiecDiagnosticError
        If two parameters, or a parameter and the plate, state different
        objects for one axis.
    """
    signature = record.effective_shape_signature
    patterns = dict(signature.parameter_shapes)
    _, own = draw_axes(record, plate)
    named = plate_objects(elaborator, own)
    # The axes of one extent may be over several objects of the plate, as the
    # rows and columns of a square matrix are, and a parameter's is one of them.
    allowed: dict[str, dict[str, str]] = {}
    if len(own) == len(signature.event_shape):
        for term, name in zip(signature.event_shape, named, strict=True):
            if isinstance(term, IndexVariable) and name is not None:
                allowed.setdefault(term.name, {})[name] = "the draw's plate"
    for label, value in arguments:
        pattern = patterns.get(label, ())
        objects = read_objects(elaborator, value, bound, node)
        if not pattern or len(objects) < len(pattern):
            continue
        for term, name in zip(
            pattern, objects[len(objects) - len(pattern) :], strict=True
        ):
            if name is None or not isinstance(term, IndexVariable):
                continue
            source = f"its parameter {label!r}"
            stated = allowed.setdefault(term.name, {name: source})
            if name not in stated:
                first, origin = next(iter(stated.items()))
                elaborator._fail(
                    node,
                    f"{record.name!r} has one axis over {first!r} by {origin} and over "
                    f"{name!r} by {source}, which are two objects; read one over the "
                    f"other with `reindex_axis[Fin {first}](...)`",
                    code="qiec-axis",
                )
    if len(own) == len(signature.event_shape):
        return named
    return tuple(
        next(iter(allowed[term.name]))
        if isinstance(term, IndexVariable) and term.name in allowed
        else None
        for term in signature.event_shape
    )


def joined_batch(
    elaborator: _Elaborator,
    record: DistributionFamily,
    arguments: Sequence[tuple[str, Value]],
    batch: int,
    bound: Mapping[str, AxisObjects],
    node: object,
) -> AxisObjects:
    """The objects of the axes of a draw only its arguments give axes.

    Such a draw is formed entry by entry from arguments of one shape, as an
    elementwise operation is.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    record : DistributionFamily
        The family.
    arguments : Sequence[tuple[str, Value]]
        The lowered arguments.
    batch : int
        How many axes the draw has.
    bound : Mapping[str, AxisObjects]
        The objects of the axes of each name bound so far.
    node : object
        The source node.

    Returns
    -------
    AxisObjects
        One entry per axis.

    Raises
    ------
    QiecDiagnosticError
        If two arguments are over different objects at one axis.
    """
    ranks = {parameter.name: parameter.rank for parameter in record.parameters}
    found: AxisObjects = (None,) * batch
    for name, value in arguments:
        objects = read_objects(elaborator, value, bound, node)
        leading = objects[: len(objects) - ranks.get(name, 0)]
        if len(leading) != batch:
            continue
        try:
            found = join_objects(found, leading)
        except AxisObjectConflict as conflict:
            elaborator._fail(
                node,
                f"the parameters of {record.name!r} are over {conflict.first!r} and "
                f"over {conflict.second!r} at one axis, which are two objects; name "
                "the draw's axes with an `over` clause, or read one parameter over "
                f"the other's axis with `reindex_axis[Fin {conflict.first}](...)`",
                code="qiec-axis",
            )
    return found


def law_objects(
    elaborator: _Elaborator,
    law: Value,
    rank: int,
    bound: Mapping[str, AxisObjects],
    node: object,
) -> AxisObjects:
    """The objects of the axes a nested law has of its own.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    law : Value
        The law at one element of the plate it is read inside.
    rank : int
        How many axes the law has.
    bound : Mapping[str, AxisObjects]
        The objects of the axes of each name bound so far.
    node : object
        The source node.

    Returns
    -------
    AxisObjects
        One entry per axis, ``None`` where no parameter of the innermost law
        states an object.

    Raises
    ------
    QiecDiagnosticError
        If two parameters are over different objects at one axis.
    """
    while isinstance(law, DistributionValue):
        base = dict(law.arguments).get("base")
        if not isinstance(base, DistributionValue):
            break
        law = base
    if not isinstance(law, DistributionValue):
        return (None,) * rank
    record = elaborator.distribution_families[law.name]
    return joined_batch(elaborator, record, law.arguments, rank, bound, node)
