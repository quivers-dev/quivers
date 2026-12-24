"""A selection's indices are written in the order of the tensor's axes.

An index selects the first unselected axis of its type, and passes an
earlier unselected axis only when that axis is apart from the one it
selects. Over a functor parameter's abstract families, ``S.Rows`` and
``S.Cols`` may be one type once the functor is applied, so in
``m : Real[S.Rows, S.Cols]`` the selection ``m[c, r]``, with ``c : S.Cols``
and ``r : S.Rows``, is refused: ``c`` would pass the ``S.Rows`` axis.
v0.97.0 selected each axis by its index's type, so it read ``m[r, c]``.
Writing the indices in the order of the axes they selected keeps that
meaning, and the target compiler accepts it.

Which axis each index selects is the compiler's reading, so the hop reads
it from the axis observer of the target check of the migrated file
(`quivers.cli.migrations._unit.MigrationUnit.checked`): the elaboration
reports the refused selection with the axis it matched each index to by
type. A selection the compiler refuses this way is rewritten into that
order; one whose observation does not give every index its own axis (an
index matching no axis has none), or whose programs disagree, is refused
at the selection.
"""

from __future__ import annotations

from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Edit, Feature, IdentityProbe, line_column
from quivers.cli.migrations._unit import CheckedFile, FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import selections

__all__: list[str] = []

_CODE = "qiec-axis"


def _selections(view: SchemaView) -> list[str]:
    """The selections of a file with two or more indices, in document order."""
    return sorted(
        (
            vertex.id
            for vertex in view.schema.vertices
            if view.kind(vertex.id) == "let_index"
            and len(view.fields(vertex.id, "indices")) > 1
        ),
        key=view.span,
    )


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The selections with two or more indices; each is rewritten at most
        once.
    """
    return len(_selections(view))


def _refused_here(checked: CheckedFile, path: str) -> bool:
    """Whether a check failed with an axis diagnostic in this file."""
    if checked.failure is None or checked.failure_code != _CODE:
        return False
    if checked.failure_file is None:
        return False
    return Path(checked.failure_file).resolve(strict=False) == Path(path).resolve(
        strict=False
    )


def written_order(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write a selection refused for its index order in its axes' order.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        checks it.

    Returns
    -------
    list[Edit]
        Edits moving each index of the refused selection to the slot of the
        axis it selects.

    Raises
    ------
    MigrationError
        If the compiler refuses a selection on the diagnostic's line and the
        observation of it does not give each index an axis, or programs
        elaborating it disagree.
    """
    sites = _selections(view)
    if not sites:
        return []
    checked = context.unit.checked(context.path)
    if not _refused_here(checked, context.path):
        return []
    on_line = [
        vid
        for vid in sites
        if line_column(view.source, view.span(vid)[0])[0] == checked.failure_line
    ]
    if not on_line:
        return []
    observed = selections(view, checked)
    edits: list[Edit] = []
    for vid in on_line:
        start = view.span(vid)[0]
        written = view.fields(vid, "indices")
        orders = {
            tuple(index.position for index in reading.indices)
            for reading in observed.get(start, [])
        }
        line, column = line_column(view.source, start)
        determined = {
            order
            for order in orders
            if len(order) == len(written)
            and None not in order
            and len(set(order)) == len(order)
        }
        if not orders or len(orders) != 1 or len(determined) != 1:
            raise MigrationError(
                f"line {line}, column {column}: the compiler refuses this selection: "
                f"{checked.failure}; the hop writes a selection's indices in the "
                "order of the axes v0.97.0 selected with them where the compiler "
                "reports each index's axis, and here it does not report one axis "
                "for every index; write the indices in the order of the tensor's "
                "axes"
            )
        (order,) = determined
        positions = [position for position in order if position is not None]
        ranked = sorted(range(len(written)), key=lambda slot: positions[slot])
        if ranked == list(range(len(written))):
            continue
        texts = [view.text(index) for index in written]
        for target, source in enumerate(ranked):
            if source == target:
                continue
            slot_start, slot_end = view.span(written[target])
            edits.append(
                Edit(start=slot_start, end=slot_end, replacement=texts[source])
            )
    return edits


FEATURE = Feature(
    name="selection_order",
    unit_collectors=(written_order,),
    site_bound=site_bound,
    probes=(
        IdentityProbe(
            name="selection-in-axis-order",
            source=b"""signature Shape
    family Rows : Type
    family Cols : Type

module Sums(S : Shape)
    export define col_sums(m : Real[S.Rows, S.Cols]) : Real[S.Cols] !{} =
        return for c : S.Cols. sum over r : S.Rows. m[r, c]
""",
        ),
    ),
)
