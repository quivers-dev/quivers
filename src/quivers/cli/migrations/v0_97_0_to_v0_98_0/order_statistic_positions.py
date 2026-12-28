"""Order statistics return elements of the reduced axis.

``argmax(x, axis=k)``, ``argmin``, ``argsort`` and the ``indices`` of
``topk(x, k=c)`` give, entrywise, an element of the reduced axis's type:
``Fin e`` for a positional axis of extent ``e``, ``T`` for an axis named
by the finite type ``T``, or an element of an abstract family. At v0.97.0
they gave ``Int`` positions. ``int`` is entrywise on tensors, and ``int`` of
an element is its position, so the hop wraps every use in ``int(...)``:
``int(argmax(x, axis=k))``, ``int(argsort(x))``,
``int(topk(x, k=3).indices)``, which keeps every value and its ``Int``
type. A use already inside ``int(...)`` read ``int`` of an ``Int`` at
v0.97.0, the identity, and is left as written.

A call of ``topk`` whose record is not read on the spot, as one bound by a
``let`` or passed to a function is not, is written as the record it gave:
``{indices = int(topk(x, k=3).indices), values = topk(x, k=3).values}``.
Its two calls compute one selection, so every later reading of the record,
wherever it is written, finds ``Int`` positions.

Along an axis over a declared ``index`` sort an order statistic gives
``Int`` positions at both revisions, since no type has the terms of an
index sort as its elements, and ``int`` of one is itself.

The built-in is found by resolution: a name the module system resolves to
a module's own declaration (a computation the author called ``argmax``) is
not the built-in and is left alone.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
    replace_span,
)
from quivers.cli.migrations._unit import FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import call_name

__all__: list[str] = []

_POSITIONS = frozenset({"argmax", "argmin", "argsort"})
_SELECTION = "topk"
_SELECTED = "indices"
_VALUES = "values"
_CONVERSION = "int"


def _projection(view: SchemaView, parents: dict[str, str], vid: str) -> str | None:
    """The member access written on a value, if one is.

    Parameters
    ----------
    view : SchemaView
        The parse.
    parents : dict[str, str]
        Each vertex's parent.
    vid : str
        The value.

    Returns
    -------
    str or None
        The access, whose ``member`` names the field read.
    """
    parent = parents.get(vid)
    if (
        parent is None
        or view.kind(parent) != "let_postfix"
        or view.field(parent, "receiver") != vid
        or view.field(parent, "member") is None
    ):
        return None
    return parent


def _uses(view: SchemaView, parents: dict[str, str]) -> Iterator[tuple[str, int]]:
    """Each value holding positions, with the offset of the name to resolve.

    Parameters
    ----------
    view : SchemaView
        The parse.
    parents : dict[str, str]
        Each vertex's parent.

    Yields
    ------
    tuple[str, int]
        A call of ``argmax``, ``argmin`` or ``argsort``, the ``indices``
        read from a call of ``topk``, or a call of ``topk`` whose record is
        used in any other way than by reading a field of it.
    """
    for vertex in view.schema.vertices:
        called = call_name(view, vertex.id)
        if called is None:
            continue
        name, offset = called
        if name in _POSITIONS:
            yield vertex.id, offset
        elif name == _SELECTION:
            access = _projection(view, parents, vertex.id)
            if access is None:
                yield vertex.id, offset
            elif view.text(view.fields(access, "member")[0]) == _SELECTED:
                yield access, offset


def _parents(view: SchemaView) -> dict[str, str]:
    return {edge.tgt: edge.src for edge in view.schema.edges}


def _converted(view: SchemaView, parents: dict[str, str], vid: str) -> bool:
    """Whether a use is the one argument of a call of ``int``."""
    parent = parents.get(vid)
    if parent is None:
        return False
    called = call_name(view, parent)
    return (
        called is not None
        and called[0] == _CONVERSION
        and view.fields(parent, "args") == [vid]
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
        The uses of an order statistic, each counted twice for every record
        of a ``topk`` around it, since that record is written as two calls.
    """
    parents = _parents(view)
    uses = [use for use, _offset in _uses(view, parents)]
    records = {use for use in uses if call_name(view, use) is not None}
    total = 0
    for use in uses:
        copies = 1
        outer = parents.get(use)
        while outer is not None:
            called = call_name(view, outer)
            if outer in records and called is not None and called[0] == _SELECTION:
                copies *= 2
            outer = parents.get(outer)
        total += copies
    return total


def positions(view: SchemaView, context: FileContext) -> list[Edit]:
    """Convert the positions of each use of a built-in order statistic.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, which resolves whether each name is the built-in.

    Returns
    -------
    list[Edit]
        An ``int(`` before and a ``)`` after each use not already the
        argument of ``int``, and the record ``topk`` gave at v0.97.0 in
        place of each call whose record is used whole; a use inside such a
        call waits for the next round. Nothing for a call of a declaration
        of the program.

    Raises
    ------
    MigrationError
        If a file holding a use does not resolve.
    """
    parents = _parents(view)
    edits: list[Edit] = []
    replaced = 0
    for use, offset in sorted(
        _uses(view, parents), key=lambda item: (view.span(item[0])[0], item[1])
    ):
        start, end = view.span(use)
        if start < replaced or _converted(view, parents, use):
            continue
        if context.unit.referent(context.path, offset) is not None:
            continue
        called = call_name(view, use)
        if called is not None and called[0] == _SELECTION:
            text = view.text(use)
            edits.append(
                replace_span(
                    view,
                    use,
                    f"{{{_SELECTED} = {_CONVERSION}({text}.{_SELECTED}), "
                    f"{_VALUES} = {text}.{_VALUES}}}",
                )
            )
            replaced = end
            continue
        edits.append(insert_at(start, f"{_CONVERSION}("))
        edits.append(insert_at(end, ")"))
    return edits


FEATURE = Feature(
    name="order_statistic_positions",
    emits=("int",),
    unit_collectors=(positions,),
    site_bound=site_bound,
    semantic=(
        "the order statistics give elements at the target, and the rewrite "
        "converts each to its Int position, so the core gains the conversion"
    ),
    probes=(
        IdentityProbe(
            name="other-reductions",
            source=b"""define best(x : Real[Fin 3]) : Real !{} =
    return max(x)
""",
        ),
    ),
)
