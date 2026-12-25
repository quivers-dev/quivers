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
no axis, is rewritten. A selection that reads other axes at an index
that is not a binder is refused.
"""

from __future__ import annotations


from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
)
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
    line_column,
)
from quivers.cli.migrations._unit import FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import (
    released_selection,
    selections,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.fin_binder_positions import (
    binder_indices,
)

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
        If the file does not resolve, or a selection reads other axes than
        v0.97.0 did at an index that is not a ``Fin`` binder.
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
        for reading in readings:
            released = released_selection(reading)
            for position, index in enumerate(reading.indices):
                if index.position != released[position] and position not in wrapped:
                    if (
                        position < len(written)
                        and written[position] in binders[selection]
                    ):
                        continue
                    line, column = line_column(view.source, start)
                    raise MigrationError(
                        f"line {line}, column {column}: this selection reads other "
                        "axes than v0.97.0 did at an index that is not a Fin binder; "
                        "select each axis by an index of its type instead"
                    )
        for position in sorted(wrapped):
            index_start, index_end = view.span(written[position])
            edits.append(insert_at(index_start, "int("))
            edits.append(insert_at(index_end, ")"))
    return edits


FEATURE = Feature(
    name="fin_selections",
    emits=("int",),
    unit_collectors=(released_axes,),
    site_bound=site_bound,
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
