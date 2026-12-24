"""What the compiler observed of a file's reshaping calls and selections.

The features that rewrite a ``flatten``, a ``concat`` or a selection by a
``Fin`` binder read the dimensions the target compiler elaborated at each
site (`quivers.cli.migrations._unit.MigrationUnit.checked`), never a
type guessed from text. This module finds the sites in a parse, matches
each to its observations, and holds the released rules the rewrites
restore: the extent v0.97.0 gave a merged or joined axis, and the axis
v0.97.0 selected with an ``Int`` index.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Edit, insert_at, line_column
from quivers.cli.migrations._unit import CheckedFile, FileContext, MigrationUnit
from quivers.dsl._axis_elaboration import KernelCallObservation, SelectionObservation
from quivers.qiec.types import (
    NAT,
    AbstractAxisExtent,
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    add_indices,
    multiply_indices,
    render_static,
)

__all__: list[str] = []


def call_name(view: SchemaView, vid: str) -> tuple[str, int] | None:
    """The name a call is written with, and the byte offset of the name.

    Parameters
    ----------
    view : SchemaView
        A parse.
    vid : str
        A vertex.

    Returns
    -------
    tuple[str, int] or None
        The name and its offset, or ``None`` when the vertex is not a call.
    """
    if view.kind(vid) != "let_call":
        return None
    head = view.field(vid, "func")
    if head is None:
        return None
    return view.text(head), view.span(head)[0]


def builtin_calls(
    view: SchemaView, context: FileContext | None, name: str
) -> Iterator[str]:
    """The calls of a built-in, in document order.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of a file.
    context : FileContext or None
        The unit, which resolves whether the name is the built-in; with
        ``None`` every call written with the name is yielded.
    name : str
        The built-in's name.

    Yields
    ------
    str
        Each call whose name the module system resolves to no declaration
        of the program.

    Raises
    ------
    MigrationError
        If the file does not resolve.
    """
    found = [
        (vertex.id, called[1])
        for vertex in view.schema.vertices
        if (called := call_name(view, vertex.id)) is not None and called[0] == name
    ]
    for vid, offset in sorted(found, key=lambda item: view.span(item[0])):
        if (
            context is not None
            and context.unit.referent(context.path, offset) is not None
        ):
            continue
        yield vid


def offset_of(source: bytes, line: int, column: int) -> int:
    """The byte offset of a 1-based line and a 0-based character column.

    Parameters
    ----------
    source : bytes
        The file.
    line : int
        The line.
    column : int
        The column, in characters.

    Returns
    -------
    int
        The offset.
    """
    lines = source.split(b"\n")
    start = sum(len(item) + 1 for item in lines[: line - 1])
    text = lines[line - 1].decode("utf-8") if line - 1 < len(lines) else ""
    return start + len(text[:column].encode("utf-8"))


def kernel_calls(
    view: SchemaView, reads: CheckedFile, written: str
) -> dict[int, list[KernelCallObservation]]:
    """The observations of the calls of one built-in, by the call's offset.

    Parameters
    ----------
    view : SchemaView
        The parse the observations were made of.
    reads : CheckedFile
        The file's observations.
    written : str
        The built-in as written.

    Returns
    -------
    dict[int, list[KernelCallObservation]]
        Every observation of such a call, keyed by the offset of its name.
    """
    found: dict[int, list[KernelCallObservation]] = {}
    for item in reads.observations:
        seen = item.observation
        if isinstance(seen, KernelCallObservation) and seen.written == written:
            offset = offset_of(view.source, item.line, item.column)
            found.setdefault(offset, []).append(seen)
    return found


def selections(
    view: SchemaView, reads: CheckedFile
) -> dict[int, list[SelectionObservation]]:
    """The observations of selections, by the selected value's offset.

    Parameters
    ----------
    view : SchemaView
        The parse the observations were made of.
    reads : CheckedFile
        The file's observations.

    Returns
    -------
    dict[int, list[SelectionObservation]]
        Every observation of a selection, keyed by its offset.
    """
    found: dict[int, list[SelectionObservation]] = {}
    for item in reads.observations:
        seen = item.observation
        if isinstance(seen, SelectionObservation):
            offset = offset_of(view.source, item.line, item.column)
            found.setdefault(offset, []).append(seen)
    return found


def positional(dimension: IndexTerm) -> bool:
    """Whether a dimension is a positional axis ``Fin e``.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.

    Returns
    -------
    bool
        ``False`` for an axis named by a finite type or an abstract one.
    """
    return not isinstance(dimension, AxisExtent | AbstractAxisExtent)


def option_axis(observation: KernelCallObservation, positions: int) -> int:
    """The outermost-first position a call's ``axis`` option names.

    Parameters
    ----------
    observation : KernelCallObservation
        The call; without an ``axis`` option, the last position.
    positions : int
        How many positions the option may name.

    Returns
    -------
    int
        The position.

    Raises
    ------
    MigrationError
        If the option is not an integer.
    """
    for option in observation.options:
        if option.name == "axis":
            value = option.value
            if not isinstance(value, int) or isinstance(value, bool):
                raise MigrationError(
                    f"line {observation.line}: the axis option of "
                    f"{observation.written} is not an integer literal"
                )
            return value if value >= 0 else positions + value
    return positions - 1


def released_flatten_extent(left: IndexTerm, right: IndexTerm) -> str:
    """The extent v0.97.0 gave the axis ``flatten`` merges two positional ones into.

    Parameters
    ----------
    left, right : IndexTerm
        The merged axes' extents, outer first.

    Returns
    -------
    str
        ``Fin`` of their size product, spelled as an index term.
    """
    return f"Fin {render_static(multiply_indices(left, right))}"


def released_concat_extent(parts: list[IndexTerm]) -> str:
    """The extent v0.97.0 gave the axis ``concat`` joins its parts along.

    Parameters
    ----------
    parts : list[IndexTerm]
        Each part's dimension along the joined axis.

    Returns
    -------
    str
        ``Fin`` of the size sum: a closed finite type counts its elements.

    Raises
    ------
    MigrationError
        If a part ranges over an abstract axis, which v0.97.0 refused to join.
    """
    terms: list[IndexTerm] = []
    for part in parts:
        if isinstance(part, AbstractAxisExtent):
            raise MigrationError(
                f"concat joins an axis over {render_static(part)}, whose size only "
                "the module realizing it fixes"
            )
        if isinstance(part, AxisExtent):
            terms.append(IndexLiteral(value=part.value, sort=NAT))
        else:
            terms.append(part)
    return f"Fin {render_static(add_indices(*terms))}"


def released_selection(observation: SelectionObservation) -> tuple[int | None, ...]:
    """The axis each index of a selection read at v0.97.0.

    At v0.97.0 a binder over ``Fin e`` was the ``Int`` position, and an
    ``Int`` index selected the first unselected positional axis; an index
    of a named axis's type selected that axis, as it still does, so its
    observed position is kept.

    Parameters
    ----------
    observation : SelectionObservation
        The selection, its dimensions in layout order.

    Returns
    -------
    tuple[int | None, ...]
        Each index's axis, or ``None`` when no positional axis is left.
    """
    taken: set[int] = set()
    chosen: list[int | None] = []
    dimensions = observation.dimensions
    for index in observation.indices:
        named = (
            index.binder_axis is None
            and index.position is not None
            and not positional(dimensions[index.position])
        )
        if named:
            chosen.append(index.position)
            taken.add(index.position)
            continue
        free = next(
            (
                position
                for position in range(len(dimensions))
                if position not in taken and positional(dimensions[position])
            ),
            None,
        )
        chosen.append(free)
        if free is not None:
            taken.add(free)
    return tuple(chosen)


def checked_reads(
    unit: MigrationUnit, path: str, view: SchemaView, sites: list[str], form: str
) -> list[str]:
    """The problems a finished file leaves at a feature's sites.

    Parameters
    ----------
    unit : MigrationUnit
        The finished unit.
    path : str
        The file.
    view : SchemaView
        Its target parse.
    sites : list[str]
        The sites' vertices.
    form : str
        What a site is, for the message.

    Returns
    -------
    list[str]
        One problem when the file's program does not check, so its sites
        were not all read; nothing otherwise.
    """
    if not sites:
        return []
    reads = unit.checked(path)
    if reads.failure is None:
        return []
    line, column = line_column(view.source, view.span(sites[0])[0])
    return [
        f"{path}:{line}:{column}: the hop reads the axes of each {form} from the "
        f"checked program, and the program does not check: "
        f"{reads.failure.splitlines()[0]}"
    ]


_WRAPPER_HEAD = re.compile(r"reindex_axis\[([^\[\]]*)\]\(\s*$")
_WRAPPER_TAIL = re.compile(r"^\s*(,\s*axis\s*=\s*(-?\d+)\s*)?\)")


def reindex_edits(
    view: SchemaView, call: str, extent: str, axis: int | None
) -> list[Edit]:
    """Reindex the axis a call forms by the ``Fin`` extent v0.97.0 gave it.

    The call becomes ``reindex_axis[<extent>](<call>, axis=<axis>)``, the
    option left out for the last axis. A call already the operand of such
    a wrapper keeps it when it spells the same extent and axis, and has it
    respelled otherwise, so the rewrite is idempotent across rounds.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    call : str
        The call's vertex.
    extent : str
        The released axis type, ``Fin e``.
    axis : int or None
        The formed axis's position, or ``None`` when it is the last.

    Returns
    -------
    list[Edit]
        The edits; none when the wrapper is already right.
    """
    start, end = view.span(call)
    source = view.source.decode("utf-8")
    head_start = len(source.encode("utf-8")[:start].decode("utf-8"))
    tail_start = len(source.encode("utf-8")[:end].decode("utf-8"))
    head = f"reindex_axis[{extent}]("
    tail = ")" if axis is None else f", axis={axis})"
    before = _WRAPPER_HEAD.search(source[:head_start])
    after = _WRAPPER_TAIL.match(source[tail_start:])
    if before is not None and after is not None:
        if before.group(1) == extent and (
            (axis is None and after.group(2) is None)
            or (after.group(2) is not None and int(after.group(2)) == axis)
        ):
            return []
        wrap_start = len(source[: before.start()].encode("utf-8"))
        wrap_end = len(source[: tail_start + after.end()].encode("utf-8"))
        return [
            Edit(
                start=wrap_start,
                end=wrap_end,
                replacement=head + view.source[start:end].decode("utf-8") + tail,
            )
        ]
    return [insert_at(start, head), insert_at(end, tail)]
