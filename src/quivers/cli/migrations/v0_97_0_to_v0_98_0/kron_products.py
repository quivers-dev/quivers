"""``kron`` pairs its operands' axes into product types.

``kron(x, y)`` with ``x : F[..., A, B]`` and ``y : F[..., C, D]`` gives
``F[..., A * C, B * D]``: each pair of axes is merged into the axis over
the product of their types. For two positional axes ``Fin a`` and
``Fin c`` that axis is now the product type ``Fin a * Fin c``, whose
elements are pairs. At v0.97.0 it was the positional axis
``Fin nat_mul(a, c)``, so source that read it by ``Int`` positions or
passed it where a ``Fin`` axis was declared would change type. The hop
restores each released axis with ``reindex_axis``, which keeps every entry
and its order: the column axis, the last, is reindexed with the option
left out, and the row axis, just before it, with ``axis=`` its position,
the broadcast batch rank. With both pairs positional ``kron(x, y)`` becomes
``reindex_axis[Fin nat_mul(a, c)](reindex_axis[Fin nat_mul(b, d)](kron(x, y)), axis=R)``
for a batch of rank ``R``.

The axes and their extents are read from the target compiler's
elaboration of the call (the axis observer), never from text, and the
extents are spelled as index terms, generic in the definition's static
binders where the call is. A ``kron`` the program declares itself is not
the built-in and is left alone, as is a pair of two named axes, whose
product reads as it did, and a pair of a named and a positional axis,
which v0.97.0 refused. A call whose instances pair different extents is
refused, since one spelling cannot serve them all; and every file holding
a ``kron`` must check once migrated, since its calls are read from the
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
    positional,
    reindex_edits,
    released_flatten_extent,
)
from quivers.dsl._axis_elaboration import KernelCallObservation

__all__: list[str] = []

_NAME = "kron"


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        Four times the calls written ``kron``: two wrappers, each respelled
        at most once as the unit's other rewrites settle.
    """
    return 4 * sum(1 for _call in builtin_calls(view, None, _NAME))


def _reading(observation: KernelCallObservation) -> tuple[str, str, int]:
    """The released extents of a call's row and column axes, and the row's position.

    Parameters
    ----------
    observation : KernelCallObservation
        The call's elaboration.

    Returns
    -------
    tuple[str, str, int]
        The ``Fin`` extent of the row axis when both its operand axes are
        positional, else ``""``; the same for the column axis; and the row
        axis's position, the broadcast batch rank.

    Raises
    ------
    MigrationError
        If an operand has fewer than two axes.
    """
    left, right = observation.arguments[0], observation.arguments[1]
    if len(left) < 2 or len(right) < 2:
        raise MigrationError(
            f"line {observation.line}: the compiler reports a kron operand of "
            "fewer than two axes"
        )
    a, b = left[-2], left[-1]
    c, d = right[-2], right[-1]
    row = released_flatten_extent(a, c) if positional(a) and positional(c) else ""
    column = released_flatten_extent(b, d) if positional(b) and positional(d) else ""
    return row, column, max(len(left), len(right)) - 2


def _wrapper(view: SchemaView, call: str, extent: str) -> str | None:
    """The ``reindex_axis`` call that wraps a call by the given extent, if any."""
    start, end = view.span(call)
    for vertex in view.schema.vertices:
        vid = vertex.id
        if vid == call:
            continue
        outer_start, outer_end = view.span(vid)
        if outer_start >= start or outer_end <= end:
            continue
        text = view.source[outer_start:start].decode("utf-8")
        if text.replace(" ", "") == f"reindex_axis[{extent}](".replace(" ", ""):
            tail = view.source[end:outer_end].decode("utf-8").strip()
            if tail == ")":
                return vid
    return None


def paired_axes(view: SchemaView, context: FileContext) -> list[Edit]:
    """Reindex each positional axis a built-in ``kron`` forms.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, which resolves the callee and elaborates the call.

    Returns
    -------
    list[Edit]
        The column wrapper of each call not yet wrapped as its elaboration
        requires, then, once it is, the row wrapper around it; nothing
        while the file's program does not check up to the call, since
        another rewrite of the round may be what it waits for.

    Raises
    ------
    MigrationError
        If the file does not resolve, or a call's instances pair different
        axes.
    """
    calls = list(builtin_calls(view, context, _NAME))
    if not calls:
        return []
    observed = kernel_calls(view, context.unit.checked(context.path), _NAME)
    edits: list[Edit] = []
    for call in calls:
        start, _ = view.span(call)
        readings = {_reading(observation) for observation in observed.get(start, [])}
        if not readings:
            continue
        if len(readings) > 1:
            line, column = line_column(view.source, start)
            shown = "; ".join(
                sorted(
                    f"{row or 'named'} by {col or 'named'}" for row, col, _ in readings
                )
            )
            raise MigrationError(
                f"line {line}, column {column}: the instances of this kron pair "
                f"different axes ({shown}); write reindex_axis[Fin e](kron(...)) "
                "with the extents each instance needs instead"
            )
        ((row, column, batch),) = readings
        if column:
            wrapped = reindex_edits(view, call, column, None)
            if wrapped:
                edits.extend(wrapped)
                continue
            inner = _wrapper(view, call, column)
            if inner is None:
                line, column_number = line_column(view.source, start)
                raise MigrationError(
                    f"line {line}, column {column_number}: the kron's column wrapper "
                    "is written but is not one call around it"
                )
            target = inner
        else:
            target = call
        if row:
            edits.extend(reindex_edits(view, target, row, batch))
    return edits


def every_call_read(original: MigrationUnit, finished: MigrationUnit) -> Iterable[str]:
    """Require each finished file holding a ``kron`` to check.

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
    name="kron_products",
    emits=("reindex_axis",),
    unit_collectors=(paired_axes,),
    site_bound=site_bound,
    verifiers=(every_call_read,),
    semantic=(
        "a kron of positional axes pairs them into product types at the target, "
        "and the rewrite reindexes each pair to the released Fin axis, so the "
        "core gains the reindexing"
    ),
    probes=(
        IdentityProbe(
            name="named-pairs",
            source=b"""object Hue : {red, blue}
object Size : {small, large}
object Tone : {light, dark}
object Weight : {thin, bold}

define paired(x : Real[Hue, Size], y : Real[Tone, Weight]) : Real[Hue * Tone, Size * Weight] !{} =
    return kron(x, y)
""",
        ),
    ),
)
