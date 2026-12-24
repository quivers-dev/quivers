"""``flatten`` of two positional axes forms their product type.

``flatten(x)`` merges two adjacent axes of ``x`` (the last two, or those
from ``axis=k``) into one axis over their product. For two positional
axes ``Fin n`` and ``Fin m`` that axis is now the product type
``Fin n * Fin m``, whose elements are pairs. At v0.97.0 it was the
positional axis ``Fin nat_mul(n, m)``, so source that read the merged axis
by ``Int`` positions, passed it where a ``Fin`` axis was declared, or split
it again with ``unflatten(..., inner=m)`` (which takes written factors
only for a positional axis) would change type. The hop restores the
released axis with ``reindex_axis``, which keeps every entry and its
order: ``flatten(x)`` becomes ``reindex_axis[Fin nat_mul(n, m)](flatten(x))``
and ``flatten(x, axis=0)`` over three axes becomes
``reindex_axis[Fin nat_mul(n, m)](flatten(x, axis=0), axis=0)``, the option
left out for the last axis.

The merged axes and their extents are read from the target compiler's
elaboration of the call (the axis observer), never from text, and the
extents are spelled as index terms, generic in the definition's static
binders where the call is. A ``flatten`` the program declares itself is
not the built-in and is left alone, as is one over two named axes, whose
product reads as it did, and one over a named and a positional axis, which
v0.97.0 refused. A call whose instances merge different extents is
refused, since one spelling cannot serve them all; and every file holding
a ``flatten`` must check once migrated, since its calls are read from the
checked program.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import Edit, Feature, IdentityProbe, line_column
from quivers.cli.migrations._unit import FileContext, MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import (
    builtin_calls,
    checked_reads,
    kernel_calls,
    option_axis,
    positional,
    reindex_edits,
    released_flatten_extent,
)

__all__: list[str] = []

_NAME = "flatten"


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        Twice the calls written ``flatten``: a wrapper, then at most one
        respelling as the unit's other rewrites settle.
    """
    return 2 * sum(1 for _call in builtin_calls(view, None, _NAME))


def merged_axes(view: SchemaView, context: FileContext) -> list[Edit]:
    """Reindex each positional axis a built-in ``flatten`` forms.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, which resolves the callee and elaborates the call.

    Returns
    -------
    list[Edit]
        The wrapper of each call over two positional axes not yet wrapped
        as its elaboration requires; nothing while the file's program does
        not check up to the call, since another rewrite of the round may
        be what it waits for.

    Raises
    ------
    MigrationError
        If the file does not resolve, or a call's instances merge
        different axes.
    """
    calls = list(builtin_calls(view, context, _NAME))
    if not calls:
        return []
    observed = kernel_calls(view, context.unit.checked(context.path), _NAME)
    edits: list[Edit] = []
    for call in calls:
        start, _ = view.span(call)
        readings: set[tuple[bool, str, int | None]] = set()
        for observation in observed.get(start, []):
            dimensions = observation.arguments[0]
            position = option_axis(observation, len(dimensions) - 1)
            left, right = dimensions[position], dimensions[position + 1]
            last = position == len(dimensions) - 2
            both = positional(left) and positional(right)
            readings.add(
                (
                    both,
                    released_flatten_extent(left, right) if both else "",
                    None if last else position,
                )
            )
        if not readings:
            continue
        if len(readings) > 1:
            line, column = line_column(view.source, start)
            raise MigrationError(
                f"line {line}, column {column}: the instances of this flatten merge "
                f"different axes ({'; '.join(sorted(item[1] or 'named' for item in readings))}); "
                "write reindex_axis[Fin e](flatten(...)) with the extent each "
                "instance needs instead"
            )
        both, extent, axis = readings.pop()
        if both:
            edits.extend(reindex_edits(view, call, extent, axis))
    return edits


def every_call_read(original: MigrationUnit, finished: MigrationUnit) -> Iterable[str]:
    """Require each finished file holding a ``flatten`` to check.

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
    name="positional_flattens",
    emits=("reindex_axis",),
    unit_collectors=(merged_axes,),
    site_bound=site_bound,
    verifiers=(every_call_read,),
    semantic=(
        "a flatten of two positional axes forms their product type at the "
        "target, and the rewrite reindexes it to the released Fin axis, so the "
        "core gains the reindexing"
    ),
    probes=(
        IdentityProbe(
            name="named-axes",
            source=b"""object Hue : {red, blue}
object Size : {small, large}

define merged(x : Real[Hue, Size]) : Real[Hue * Size] !{} =
    return flatten(x)
""",
        ),
    ),
)
