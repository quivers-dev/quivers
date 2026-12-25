"""``concat`` joins its parts along their sum type.

``concat(a, b, ...)`` joins tensors along one axis (the last, or the one
``axis=k`` names). The joined axis is now the sum of the parts' axes,
``Fin n + Fin m`` for positional parts and ``A + B`` for parts named by
closed finite types, whose elements are injections. At v0.97.0 it was the
positional axis ``Fin`` of the size sum, so source that read it by ``Int``
positions or passed it where a ``Fin`` axis was declared would change
type. The hop restores the released axis with ``reindex_axis``, which
keeps every entry and its order: ``concat(a, b)`` over ``Real[Fin 2]`` and
``Real[Fin 3]`` becomes ``reindex_axis[Fin 5](concat(a, b))``, and a call
joining along an axis that is not the last keeps it with ``axis=k``.

The parts' dimensions are read from the target compiler's elaboration of
the call (the axis observer), never from text; the released extent is the
literal sum when every part's is a literal and the index term ``nat_add``
of them otherwise, a closed type counting its elements. A ``concat`` the
program declares itself is not the built-in and is left alone. A call
whose instances join different extents is refused, and every file holding
a ``concat`` must check once migrated, since its calls are read from the
checked program.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import Edit, Feature, line_column
from quivers.cli.migrations._unit import FileContext, MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import (
    builtin_calls,
    checked_reads,
    kernel_calls,
    option_axis,
    reindex_edits,
    released_concat_extent,
)

__all__: list[str] = []

_NAME = "concat"


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        Twice the calls written ``concat``: a wrapper, then at most one
        respelling as the unit's other rewrites settle.
    """
    return 2 * sum(1 for _call in builtin_calls(view, None, _NAME))


def joined_axes(view: SchemaView, context: FileContext) -> list[Edit]:
    """Reindex the axis each built-in ``concat`` joins along.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, which resolves the callee and elaborates the call.

    Returns
    -------
    list[Edit]
        The wrapper of each call not yet wrapped as its elaboration
        requires; nothing while the file's program does not check up to
        the call, since another rewrite of the round may be what it waits
        for.

    Raises
    ------
    MigrationError
        If the file does not resolve, a call joins an abstract axis, or a
        call's instances join different extents.
    """
    calls = list(builtin_calls(view, context, _NAME))
    if not calls:
        return []
    observed = kernel_calls(view, context.unit.checked(context.path), _NAME)
    edits: list[Edit] = []
    for call in calls:
        start, _ = view.span(call)
        readings: set[tuple[str, int | None]] = set()
        for observation in observed.get(start, []):
            rank = len(observation.arguments[0])
            position = option_axis(observation, rank)
            try:
                extent = released_concat_extent(
                    [part[position] for part in observation.arguments]
                )
            except MigrationError as error:
                line, column = line_column(view.source, start)
                raise MigrationError(
                    f"line {line}, column {column}: {error}"
                ) from error
            readings.add((extent, None if position == rank - 1 else position))
        if not readings:
            continue
        if len(readings) > 1:
            line, column = line_column(view.source, start)
            raise MigrationError(
                f"line {line}, column {column}: the instances of this concat join "
                f"different extents ({'; '.join(sorted(item[0] for item in readings))}); "
                "write reindex_axis[Fin e](concat(...)) with the extent each "
                "instance needs instead"
            )
        extent, axis = readings.pop()
        edits.extend(reindex_edits(view, call, extent, axis))
    return edits


def every_call_read(original: MigrationUnit, finished: MigrationUnit) -> Iterable[str]:
    """Require each finished file holding a ``concat`` to check.

    Parameters
    ----------
    original : MigrationUnit
        The unit after the syntactic rewrites, unread.
    finished : MigrationUnit
        The unit after every rewrite.

    Returns
    -------
    Iterable[str]
        A problem for each file whose calls could not all be read.
    """
    del original
    problems: list[str] = []
    for item in finished.files:
        view = SchemaView(
            parse_validated_source("HEAD", item.source, role="migration output"),
            item.source,
        )
        context = FileContext(unit=finished, path=item.path, notes=[])
        calls = list(builtin_calls(view, context, _NAME))
        problems.extend(checked_reads(finished, item.path, view, calls, _NAME))
    return problems


FEATURE = Feature(
    name="positional_concats",
    emits=("reindex_axis",),
    unit_collectors=(joined_axes,),
    site_bound=site_bound,
    verifiers=(every_call_read,),
    semantic=(
        "concat joins along the sum type at the target, and the rewrite "
        "reindexes it to the released Fin axis, so the core gains the reindexing"
    ),
)
