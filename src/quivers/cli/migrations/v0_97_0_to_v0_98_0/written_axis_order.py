"""A tensor's layout is the order its type writes its axes in.

At v0.97.0 a tensor's layout was not its written order: the compiler laid
out named axes sorted by the rendering of their types, then positional
axes (``Fin n``) in written order, and a tabulation's value by the same
sort over its binders' axes and its body's together. The written order is
now the layout, so a type written out of that sorted order denotes a
different tensor. The hop rewrites each such site into the order v0.97.0
laid it out in, so every program keeps its layout and its values:
``Real[Subject, Item]`` over two index sorts becomes ``Real[Item,
Subject]``, ``Real[World, Bool]`` becomes ``Real[Bool, World]``, and
``for w : World, b : Bool. e`` becomes ``for b : Bool, w : World. e``.
A relation's indexed weight laid its field out the same way, its indices'
domains sorted, and now lays it out in the order of its indices, so each
reference to such a weight writes its indices in v0.97.0's layout order:
over ``x : Sigma`` and ``y : Alpha``, ``weight=emit[x, y]`` becomes
``weight=emit[y, x]``, and the field keeps its type ``Real[Alpha, Sigma]``.
Each axis keeps its own text, so only the order of the written slots
changes, and a binder moves with its name.

The axes a site denotes are read from the target compiler, never from
text: a type's axes and a weight's indices' domains from
`quivers.dsl.tensor_sites.tensor_sites`, in the checking program and in the
run-time program, and a tabulation's value
from the target compiler's check of the file (its tabulation observer).
A functor body is read at its parameters' abstract types and once per
instance. An ``alphabet`` of a functor's signature is filled only by a type
that enumerates its symbols, whose axis is named, so every instance laid out
``Real[Fin m, M.Component]`` with the alphabet's axis first, one in a file
that imports the functor among them. Such a site is written in that order. A
site whose v0.97.0 layout depended on the instance (an axis over an abstract
family, which ``Fin 2`` may fill, or an alphabet's beside another named axis,
which it may sort before or after) keeps its written order when every instance in
the unit laid it out as written, and is refused when an instance laid it
out otherwise, or when two instances disagree, since one spelling cannot
serve them. A site no instance in the unit reads is noted. A tabulation
whose v0.97.0 layout put a body axis before a binder's cannot be written
by reordering its binders, and is refused. A file holding a tabulation
must check once migrated, since its tabulations are read from the checked
program.
"""

from __future__ import annotations

from collections import defaultdict

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    line_column,
)
from quivers.cli.migrations._unit import FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import offset_of
from quivers.cli.migrations.v0_97_0_to_v0_98_0._released_layout import (
    released_layout,
)
from quivers.dsl.ast_nodes import ObjectDecl, TypeAbstractAlphabet
from quivers.qiec.types import (
    AbstractAxisExtent,
    AxisExtent,
    IndexTerm,
    TypeApplication,
)

__all__: list[str] = []

_SLOTS = {
    "qiec_type_application": "arguments",
    "qiec_tensor_type": "axes",
    "let_tabulation": "binders",
    "relation_indexed_weight": "indices",
}
"""The field holding each site kind's written axes."""

Layout = tuple[int, ...] | None
"""The written position of each axis in v0.97.0's layout, or None for a
reading whose layout depended on the instance."""


def _alphabets(context: FileContext) -> frozenset[str]:
    """The abstract alphabets of a file's program.

    Parameters
    ----------
    context : FileContext
        The file's place in the unit.

    Returns
    -------
    frozenset[str]
        The names the checking program declares for the ``alphabet`` items
        of its functors' parameters.
    """
    checking = context.unit.flat_program(context.path).checking
    if checking is None:
        return frozenset()
    return frozenset(
        name
        for statement in checking.statements
        if isinstance(statement, ObjectDecl)
        and isinstance(statement.init, TypeAbstractAlphabet)
        for name in statement.names
    )


def _layout(dimensions: tuple[IndexTerm, ...], alphabets: frozenset[str]) -> Layout:
    """The layout v0.97.0 gave a reading of a site.

    Parameters
    ----------
    dimensions : tuple[IndexTerm, ...]
        The axes the reading denotes, in written order.
    alphabets : frozenset[str]
        The program's abstract alphabets (`_alphabets`).

    Returns
    -------
    tuple[int, ...] or None
        The written positions in layout order, or None when the layout
        depended on the instance: an axis is over an abstract type other
        than an alphabet, or over an alphabet beside an axis named otherwise.
    """
    named = {
        item.axis
        for item in dimensions
        if isinstance(item, AxisExtent | AbstractAxisExtent)
    }
    for item in dimensions:
        if isinstance(item, AbstractAxisExtent) and (
            len(named) > 1
            or not isinstance(item.axis, TypeApplication)
            or item.axis.constructor.name not in alphabets
        ):
            return None
    return released_layout(dimensions)


def _slots(view: SchemaView, vid: str) -> list[str]:
    """The written axis slots of a site vertex."""
    return view.fields(vid, _SLOTS[view.kind(vid)])


def _site_vertex(
    view: SchemaView, offset: int, kinds: tuple[str, ...], width: int
) -> str:
    """The site vertex of a kind that starts at an offset with ``width`` slots.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    offset : int
        The byte offset the compiler located the site at.
    kinds : tuple[str, ...]
        The vertex kinds the site may be.
    width : int
        Its number of written axes.

    Returns
    -------
    str
        The vertex.

    Raises
    ------
    MigrationError
        If no vertex of those kinds starts there with that many slots.
    """
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) not in kinds or view.span(vertex.id)[0] != offset:
            continue
        if len(_slots(view, vertex.id)) == width:
            return vertex.id
    line, column = line_column(view.source, offset)
    raise MigrationError(
        f"line {line}, column {column}: the compiler reads a list of {width} axes "
        "here, and the hop finds no written list of that many"
    )


_ENTRIES = ("relation_arc_decl", "relation_boundary_decl")
"""The relation entries that carry a weight."""


def _weight_vertex(view: SchemaView, offset: int, width: int) -> str:
    """The indexed weight of the relation entry that starts at an offset.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    offset : int
        The byte offset the compiler located the entry at.
    width : int
        The number of indices the compiler read for its weight.

    Returns
    -------
    str
        The ``relation_indexed_weight`` vertex.

    Raises
    ------
    MigrationError
        If no entry starts there whose weight has that many indices.
    """
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) not in _ENTRIES or view.span(vertex.id)[0] != offset:
            continue
        for weight in view.fields(vertex.id, "weight"):
            if (
                view.kind(weight) == "relation_indexed_weight"
                and len(_slots(view, weight)) == width
            ):
                return weight
    line, column = line_column(view.source, offset)
    raise MigrationError(
        f"line {line}, column {column}: the compiler reads a weight of {width} "
        "indices here, and the hop finds no written weight with that many"
    )


def _reading(layouts: list[Layout]) -> tuple[int, ...] | str | None:
    """Decide one site from its readings.

    Parameters
    ----------
    layouts : list[tuple[int, ...] or None]
        The v0.97.0 layout of each reading of the site.

    Returns
    -------
    tuple[int, ...] or str or None
        The order to write the slots in when they must move; None when the
        written order is v0.97.0's at every reading; ``"no instance"``
        when every reading depended on an instance the unit lacks.

    Raises
    ------
    MigrationError
        If the readings lay the site out in more than one order, or one
        depended on the instance and another laid it out otherwise than
        written; the message has no location, which the caller adds.
    """
    concrete = sorted({item for item in layouts if item is not None})
    identity = tuple(range(len(concrete[0]))) if concrete else ()
    if not concrete:
        return "no instance"
    if len(concrete) > 1:
        orders = ", ".join(str(item) for item in concrete)
        raise MigrationError(
            "the instances of this site laid its axes out differently at v0.97.0 "
            f"(written positions in layout order: {orders}), so no one written "
            "order keeps every instance's layout; write the site once per "
            "instance, or give its axes one order"
        )
    (order,) = concrete
    if None in layouts and order != identity:
        raise MigrationError(
            "an axis of this site is over an abstract family, whose layout at "
            "v0.97.0 depended on the instance, and an instance laid the site out "
            f"in the order {order} of its written positions; write its axes in "
            "one order that every instance means"
        )
    return None if order == identity else order


def _moves(view: SchemaView, slots: list[str], order: tuple[int, ...]) -> list[Edit]:
    """Edits that put slot ``order[k]``'s text in slot ``k``.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    slots : list[str]
        The written slots, in written order.
    order : tuple[int, ...]
        The written position of the axis each slot must hold.

    Returns
    -------
    list[Edit]
        One edit per slot that changes.
    """
    texts = [view.text(slot) for slot in slots]
    edits: list[Edit] = []
    for target, source in enumerate(order):
        if source == target:
            continue
        start, end = view.span(slots[target])
        edits.append(Edit(start=start, end=end, replacement=texts[source]))
    return edits


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The written types, tabulations and indexed weights with two or
        more axes; each is rewritten at most once.
    """
    return sum(
        1
        for vertex in view.schema.vertices
        if view.kind(vertex.id) in _SLOTS and len(_slots(view, vertex.id)) >= 2
    )


def released_layouts(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write each type, tabulation and weight of a file in v0.97.0's layout.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The file's place in the unit, through which its sites are read.

    Returns
    -------
    list[Edit]
        The slot moves of every site written out of v0.97.0's layout.

    Raises
    ------
    MigrationError
        If a site's readings cannot be written in one order, if a
        tabulation's v0.97.0 layout put a body axis before a binder's, or
        if a file holding a tabulation does not check; located at the site.
    """
    edits: list[Edit] = []
    types: dict[tuple[int, int], list[Layout]] = defaultdict(list)
    weights: dict[tuple[int, int], list[Layout]] = defaultdict(list)
    widths: dict[tuple[int, int], int] = {}
    sites = context.tensor_sites()
    alphabets = _alphabets(context)
    for site in sites:
        if site.form == "tabulation":
            continue
        readings = types if site.form == "type" else weights
        readings[(site.line, site.column)].append(_layout(site.dimensions, alphabets))
        widths[(site.line, site.column)] = len(site.dimensions)
    for (line, column), layouts in sorted(types.items()):
        offset = offset_of(view.source, line, column)
        vid = _site_vertex(
            view,
            offset,
            ("qiec_type_application", "qiec_tensor_type"),
            widths[(line, column)],
        )
        edits.extend(_decided(view, context, vid, layouts))
    for (line, column), layouts in sorted(weights.items()):
        offset = offset_of(view.source, line, column)
        vid = _weight_vertex(view, offset, widths[(line, column)])
        edits.extend(_decided(view, context, vid, layouts))
    if any(view.kind(vertex.id) == "let_tabulation" for vertex in view.schema.vertices):
        edits.extend(_tabulations(view, context, alphabets))
    return edits


def _decided(
    view: SchemaView, context: FileContext, vid: str, layouts: list[Layout]
) -> list[Edit]:
    """The edits one site's readings decide, or its note.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        Where a note is attached.
    vid : str
        The site's vertex.
    layouts : list[tuple[int, ...] or None]
        Its readings' v0.97.0 layouts.

    Returns
    -------
    list[Edit]
        The slot moves, or nothing.

    Raises
    ------
    MigrationError
        As `_reading` raises, located at the site.
    """
    line, column = line_column(view.source, view.span(vid)[0])
    try:
        decided = _reading(layouts)
    except MigrationError as error:
        raise MigrationError(f"line {line}, column {column}: {error}") from error
    if decided is None:
        return []
    if isinstance(decided, str):
        context.note(
            line,
            column,
            "an axis of this site is over an abstract family, whose layout at "
            "v0.97.0 depended on the instance, and no instance in the unit reads "
            "it; the written order is kept, which is the layout every instance "
            "now has",
        )
        return []
    return _moves(view, _slots(view, vid), decided)


def _tabulations(
    view: SchemaView, context: FileContext, alphabets: frozenset[str]
) -> list[Edit]:
    """The binder moves of a file's tabulations, read from its checked program.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.
    alphabets : frozenset[str]
        The program's abstract alphabets (`_alphabets`).

    Returns
    -------
    list[Edit]
        The binder moves of every tabulation written out of v0.97.0's
        layout.

    Raises
    ------
    MigrationError
        If the file does not check, or a tabulation cannot be written by
        reordering its binders, or its readings disagree; located.
    """
    checked = context.unit.checked(context.path)
    first = min(
        view.span(vertex.id)[0]
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "let_tabulation"
    )
    if checked.failure is not None:
        line, column = line_column(view.source, first)
        raise MigrationError(
            f"line {line}, column {column}: the hop reads the layout of each "
            "tabulation from the checked program, and the program does not "
            f"check: {checked.failure}"
        )
    readings: dict[tuple[int, int], list[Layout]] = defaultdict(list)
    binders: dict[tuple[int, int], int] = {}
    for item in checked.tabulations:
        key = (item.line, item.column)
        layout = _layout(item.dimensions, alphabets)
        binders[key] = item.binders
        if layout is not None and (
            sorted(layout[: item.binders]) != list(range(item.binders))
            or list(layout[item.binders :]) != list(range(item.binders, len(layout)))
        ):
            offset = offset_of(view.source, item.line, item.column)
            line, column = line_column(view.source, offset)
            raise MigrationError(
                f"line {line}, column {column}: at v0.97.0 this tabulation laid "
                f"its value out in the order {layout} of its axes (its "
                f"{item.binders} binders' first, then its body's), putting an axis "
                "of its body before a binder's, which no order of its binders "
                "writes; tabulate the body's axes as binders too"
            )
        readings[key].append(None if layout is None else layout[: item.binders])
    edits: list[Edit] = []
    for (line, column), layouts in sorted(readings.items()):
        if binders[(line, column)] < 2:
            continue
        offset = offset_of(view.source, line, column)
        vid = _site_vertex(view, offset, ("let_tabulation",), binders[(line, column)])
        edits.extend(_decided(view, context, vid, layouts))
    return edits


_INDEX_SORTS = b"""index Subject = Ann | Bo | Cy
index Item = Easy | Hard

"""


FEATURE = Feature(
    name="written_axis_order",
    unit_collectors=(released_layouts,),
    site_bound=site_bound,
    semantic=(
        "the written axis order is the layout at the target, and the rewrite "
        "writes each site in the order v0.97.0 laid it out, so a source valid "
        "at both revisions changes its target core where the orders differ"
    ),
    rewrites=(
        RewriteExample(
            name="index-sorts",
            source=_INDEX_SORTS
            + b"define predict(ability : Real[Subject], difficulty : Real[Item]) : "
            b"Real[Subject, Item] !{} =\n"
            b"    return for s : Subject, i : Item. ability[s] - difficulty[i]\n",
            expected=_INDEX_SORTS
            + b"define predict(ability : Real[Subject], difficulty : Real[Item]) : "
            b"Real[Item, Subject] !{} =\n"
            b"    return for i : Item, s : Subject. ability[s] - difficulty[i]\n",
        ),
        RewriteExample(
            name="record-and-bool",
            source=b"record World {linguist : Bool, knows : Bool}\n\n"
            b"define table() : Real[World, Bool] !{} =\n"
            b"    return for w : World, b : Bool. select(b, 1.0, 0.0)\n",
            expected=b"record World {linguist : Bool, knows : Bool}\n\n"
            b"define table() : Real[Bool, World] !{} =\n"
            b"    return for b : Bool, w : World. select(b, 1.0, 0.0)\n",
        ),
        RewriteExample(
            name="named-after-positional",
            source=_INDEX_SORTS
            + b"define spread(x : Real[Fin 2, Item]) : Real[Fin 2, Item] !{} =\n"
            b"    return x\n",
            expected=_INDEX_SORTS
            + b"define spread(x : Real[Item, Fin 2]) : Real[Item, Fin 2] !{} =\n"
            b"    return x\n",
        ),
    ),
    probes=(
        IdentityProbe(
            name="already-in-layout-order",
            source=_INDEX_SORTS
            + b"define predict(ability : Real[Subject], difficulty : Real[Item]) : "
            b"Real[Item, Subject] !{} =\n"
            b"    return for i : Item, s : Subject. ability[s] - difficulty[i]\n",
        ),
    ),
)
