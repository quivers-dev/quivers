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
)
from quivers.cli.migrations._unit import FileContext

__all__: list[str] = []

_POSITIONS = frozenset({"argmax", "argmin", "argsort"})
_SELECTION = "topk"
_SELECTED = "indices"
_CONVERSION = "int"


def _call_name(view: SchemaView, vid: str) -> tuple[str, int] | None:
    """The name a call is written with, and its byte offset."""
    if view.kind(vid) != "let_call":
        return None
    head = view.field(vid, "func")
    if head is None:
        return None
    return view.text(head), view.span(head)[0]


def _uses(view: SchemaView) -> Iterator[tuple[str, int]]:
    """Each use of an order statistic, with the offset of the name to resolve.

    A use is a call of ``argmax``, ``argmin`` or ``argsort``, or the
    ``indices`` member of a call of ``topk``.
    """
    for vertex in view.schema.vertices:
        called = _call_name(view, vertex.id)
        if called is not None and called[0] in _POSITIONS:
            yield vertex.id, called[1]
            continue
        if view.kind(vertex.id) != "let_postfix":
            continue
        member = view.field(vertex.id, "member")
        receiver = view.field(vertex.id, "receiver")
        if member is None or receiver is None or view.text(member) != _SELECTED:
            continue
        selected = _call_name(view, receiver)
        if selected is not None and selected[0] == _SELECTION:
            yield vertex.id, selected[1]


def _parents(view: SchemaView) -> dict[str, str]:
    return {edge.tgt: edge.src for edge in view.schema.edges}


def _converted(view: SchemaView, parents: dict[str, str], vid: str) -> bool:
    """Whether a use is the one argument of a call of ``int``."""
    parent = parents.get(vid)
    if parent is None:
        return False
    called = _call_name(view, parent)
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
        The number of uses of an order statistic.
    """
    return sum(1 for _use in _uses(view))


def positions(view: SchemaView, context: FileContext) -> list[Edit]:
    """Wrap each use of a built-in order statistic in ``int``.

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
        argument of ``int``; nothing for a call of a declaration of the
        program.

    Raises
    ------
    MigrationError
        If a file holding a use does not resolve.
    """
    parents = _parents(view)
    edits: list[Edit] = []
    for use, offset in sorted(_uses(view), key=lambda item: view.span(item[0])):
        if _converted(view, parents, use):
            continue
        if context.unit.referent(context.path, offset) is not None:
            continue
        start, end = view.span(use)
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
