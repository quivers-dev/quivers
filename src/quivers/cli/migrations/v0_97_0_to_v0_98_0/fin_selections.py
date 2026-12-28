"""A ``Fin`` binder selects the axis of its type.

In ``for j : Fin d. m[j]`` the index ``j`` is an element of ``Fin d`` and
selects the first unselected axis of ``m`` whose dimension is ``d``. At
v0.97.0 ``j`` was the ``Int`` position, and an ``Int`` index selects the
first unselected positional axis, which is the same axis in most source
and another in some: with ``m : Real[Fin 3, Fin 2]``, ``for j : Fin 2.
m[j]`` read row ``j`` at v0.97.0 and reads column ``j`` now, and
``for i : Fin 3. m[i]`` over ``Real[Fin 5]`` read the first three entries
and now selects no axis. Writing the binder as ``int(j)``, an ``Int``
index again, selects as v0.97.0 did in every case, so that rewrite is
exact; the hop keeps the spelling ``m[j]`` only where every program that
elaborates the selection matches ``j`` to the axis the released rule
gives it.

The axis each index selects is read from the target compiler's
elaboration of the selection (the axis observer), never from text, and
the released rule is applied to the dimensions the compiler observed: an
``Int`` index, as a binder was, takes the first unselected positional
axis, and an index of a named axis's type keeps its axis. A binder index
of a selection no program elaborated, or one the target rule matches to
no axis, is rewritten.

An index beside a rewritten one reads the axis it had once that one is a
position: in ``m[j, 1]`` over ``Real[Fin 3, Fin 2]`` with ``j : Fin 2``, the
``1`` reads a column as soon as ``int(j)`` reads a row. The finished file is
then held to the released axes, and an index on another axis is an internal
error. No source is known to reach it: a drawn class first, second, alone and
beside an integer, and an ``argmax`` first, each beside a binder, all come out
on the released axes or are refused by another row. That is a search, not a
proof that none exists.
"""

from __future__ import annotations


from quivers.cli.migrations._common import SchemaView, parse_validated_source
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
)
from quivers.cli.migrations._unit import FileContext, MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import (
    released_selection,
    selections,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.fin_binder_positions import (
    binder_indices,
)
from quivers.dsl._axis_elaboration import SelectionObservation

__all__: list[str] = []


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The indices of selections that are ``Fin`` binders.
    """
    return sum(len(indices) for indices in binder_indices(view).values())


def released_axes(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write each ``Fin`` binder index as an ``Int`` index unless it reads as before.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, which elaborates each selection.

    Returns
    -------
    list[Edit]
        ``int(`` and ``)`` around each ``Fin`` binder index that some
        program elaborating its selection matches to another axis than
        the released rule, or to none, and around each index of a
        selection no program elaborated.

    Raises
    ------
    MigrationError
        If the file does not resolve.
    """
    binders = binder_indices(view)
    if not binders:
        return []
    observed = selections(view, context.unit.checked(context.path))
    edits: list[Edit] = []
    for selection in sorted(binders, key=view.span):
        start, _ = view.span(selection)
        written = view.fields(selection, "indices")
        readings = observed.get(start, [])
        wrapped: set[int] = set()
        for position, index in enumerate(written):
            if index not in binders[selection]:
                continue
            if not readings or any(
                position >= len(reading.indices)
                or reading.indices[position].position is None
                or reading.indices[position].position
                != released_selection(reading)[position]
                for reading in readings
            ):
                wrapped.add(position)
        for position in sorted(wrapped):
            index_start, index_end = view.span(written[position])
            edits.append(insert_at(index_start, "int("))
            edits.append(insert_at(index_end, ")"))
    return edits


def _reads_released_axes(before: MigrationUnit, after: MigrationUnit) -> list[str]:
    """Hold every selection of the finished unit to the axes v0.97.0 gives it.

    Parameters
    ----------
    before : MigrationUnit
        The unit as given.
    after : MigrationUnit
        The finished unit.

    Returns
    -------
    list[str]
        Nothing.

    Raises
    ------
    RuntimeError
        If an index reads another axis. No source is known to reach this.
    """
    for given, item in zip(before.files, after.files, strict=True):
        released = SchemaView(
            parse_validated_source("HEAD", given.source), given.source
        )
        if not binder_indices(released):
            continue
        for located in after.checked(item.path).observations:
            selection = located.observation
            if not isinstance(selection, SelectionObservation):
                continue
            read = tuple(index.position for index in selection.indices)
            if read != released_selection(selection):
                raise RuntimeError(
                    f"{item.path}: line {located.line}: a finished selection reads "
                    f"the axes {read}, and the released rule gives "
                    f"{released_selection(selection)}"
                )
    return []


FEATURE = Feature(
    name="fin_selections",
    emits=("int",),
    unit_collectors=(released_axes,),
    site_bound=site_bound,
    verifiers=(_reads_released_axes,),
    semantic=(
        "a Fin binder is an element at the target, and the rewrite converts it "
        "to its Int position where the selection would otherwise read another "
        "axis, so the core gains the conversion"
    ),
    probes=(
        IdentityProbe(
            name="selections-on-the-axis-of-their-binder",
            source=b"""define transposed(t : Real[Fin 2, Fin 3]) : Real[Fin 3, Fin 2] !{} =
    return for j : Fin 3, i : Fin 2. t[i, j]
""",
        ),
    ),
)
