"""A certificate search states the order it takes its open items in.

At v0.98.0 ``D.Certificate.search`` took its facts, its goal and its limits,
and took the item that had arrived earliest next. The search now takes the
order as its last argument, so the hop writes the released one there::

    D.Certificate.search(facts, goal, 100, 1000, D.SearchOrder.Earliest)

``D`` is the path the call writes, whether it names a deduction, one of
another module, or a parameter bounded by a deduction signature. The module
system says which calls are of that search, so a computation a module declares
under the same name keeps its arguments.

The search is also a function a program can bind to a name or pass on. The
function now takes the order too, so whoever applies it has to state one, and
the hop refuses the reference with the function that states the released order.
Code a quotation quotes is resolved where it is spliced, so a quoted search
without an order is refused as well. A string that spells the search in meta
code is the name of a call the program builds; the hop notes it and leaves it.

A replay of a certificate, ``D.Certificate.check``, and of one rule step,
``D.Certificate.check_step``, follow the certificate they are given. They hold no
open items, so they take no order.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
    line_column,
    refusal,
)
from quivers.cli.migrations._readings import (
    EARLIEST_FIRST,
    SEARCH,
    SEARCH_ORDER_FAMILY,
)
from quivers.cli.migrations._unit import FileContext

__all__: list[str] = []

_CALLS = {
    "let_call": ("func", "args"),
    "qiec_call_computation": ("callee", "arguments"),
}
"""The calls of a computation, with the fields of the callee and the arguments."""


def _searches(view: SchemaView) -> dict[int, tuple[str, tuple[str, ...]]]:
    """The calls a file writes of a path that ends as the search's does.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.

    Returns
    -------
    dict[int, tuple[str, tuple[str, ...]]]
        By the byte at which the callee starts, the path before the member
        and the argument vertices in order.
    """
    found: dict[int, tuple[str, tuple[str, ...]]] = {}
    for vertex in view.schema.vertices:
        fields = _CALLS.get(view.kind(vertex.id))
        if fields is None:
            continue
        callee = view.field(vertex.id, fields[0])
        if callee is None or not view.text(callee).endswith(f".{SEARCH}"):
            continue
        arguments = sorted(view.fields(vertex.id, fields[1]), key=view.span)
        found[view.span(callee)[0]] = (
            view.text(callee).removesuffix(f".{SEARCH}"),
            tuple(arguments),
        )
    return found


_QUOTED = re.compile(rb"[\w.$]*\.Certificate\.search\b")
"""The search, as the tokens of a quotation or a string spell it."""

_REMEDY = (
    "a function that states the order, "
    "`x -> D.Certificate.search(D.weighted_nil, x, 100, 1000, D.SearchOrder.Earliest)`"
)
"""What the author writes for a search passed as a value."""


def _is_order(source: bytes, argument: str, position: int) -> bool:
    """Whether the last argument of a search is the order of the search.

    No v0.98.0 program holds a value of the family, so a source that states
    one was written for this surface.

    Parameters
    ----------
    source : bytes
        The file.
    argument : str
        The argument's text.
    position : int
        The byte at which its call starts.

    Returns
    -------
    bool
        Whether the argument is a path into ``SearchOrder``, or a name whose
        nearest binder before the call gives it that type or such a path.
    """
    if f".{SEARCH_ORDER_FAMILY}." in argument:
        return True
    if not argument.isidentifier():
        return False
    binders = re.findall(
        rb"(?<![\w.])%b\s*(?::|=|<-)\s*([\w.]*)" % argument.encode(),
        source[:position],
    )
    return bool(binders) and SEARCH_ORDER_FAMILY in binders[-1].decode().split(".")


def _states_order(source: bytes, position: int, end: int) -> bool:
    """Whether the application written at a place of a quotation has an order.

    Parameters
    ----------
    source : bytes
        The file.
    position : int
        The byte after the search's name.
    end : int
        The end of the quotation.

    Returns
    -------
    bool
        Whether the last argument in the parentheses that open there is an order.
    """
    opened = source.find(b"(", position, end)
    if opened < 0 or b"\n" in source[position:opened]:
        return False
    depth, last = 0, opened
    for place in range(opened, end):
        if depth == 1 and source[place] == ord(","):
            last = place
        depth += (source[place] == ord("(")) - (source[place] == ord(")"))
        if depth == 0:
            argument = source[last + 1 : place].decode().strip()
            return _is_order(source, argument, opened)
    return False


def _built_searches(view: SchemaView, context: FileContext) -> tuple[Edit, ...]:
    """Refuse a quoted search without an order, and note one a string names.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit, which takes the notes.

    Returns
    -------
    tuple[Edit, ...]
        No edit.

    Raises
    ------
    MigrationError
        At the first quoted search that states no order.
    """
    if SEARCH.encode() not in view.source:
        return ()
    for vertex in sorted(view.schema.vertices, key=lambda item: item.id):
        kind = view.kind(vertex.id)
        if kind == "quotation":
            start, end = view.span(vertex.id)
            for match in _QUOTED.finditer(view.source, start, end):
                if not _states_order(view.source, match.end(), end):
                    raise refusal(
                        view,
                        match.start(),
                        f"quoted code calls `{match.group().decode()}`, which takes "
                        "the order of the search as its last argument",
                        f"the order there, `{EARLIEST_FIRST}` below the deduction "
                        "for the one it searched in,",
                    )
        elif kind == "let_string":
            start, end = view.span(vertex.id)
            if _QUOTED.fullmatch(view.source, start + 1, end - 1):
                line, column = line_column(view.source, start)
                context.note(
                    line,
                    column,
                    f"a call built with the name {view.text(vertex.id)} takes the "
                    "order of the search as its last argument; add it where the "
                    "call is built",
                )
    return ()


def _state_orders(view: SchemaView, context: FileContext) -> Iterator[Edit]:
    """Write the released order after the last argument of each search.

    Parameters
    ----------
    view : SchemaView
        The parse of the file.
    context : FileContext
        The file's place in the unit.

    Yields
    ------
    Edit
        The order, after the call's last argument.

    Raises
    ------
    MigrationError
        If the file names the search and does not call it.
    """
    if SEARCH.encode() not in view.source:
        return
    calls = _searches(view)
    for start, _ in context.unit.deduction_members(context.path, (SEARCH,)):
        call = calls.get(start)
        if call is None:
            raise refusal(
                view,
                start,
                "the search is used as a function, which takes the order of the "
                "search as its last argument",
                _REMEDY,
            )
        deduction, arguments = call
        if not arguments or _is_order(view.source, view.text(arguments[-1]), start):
            continue
        yield insert_at(view.span(arguments[-1])[1], f", {deduction}.{EARLIEST_FIRST}")


_DEDUCTION = b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms p, q
    rule step : p |- q

"""

_CALL = b"""define found(goal : D.Item) : D.WitnessResult !{} =
    D.Certificate.search(D.weighted_nil, goal, 10, 100)
"""

FEATURE = Feature(
    name="search_orders",
    unit_collectors=(_state_orders, _built_searches),
    site_bound=lambda view: len(_searches(view)),
    semantic=(
        "a certificate search takes the order of its open items as its last "
        "argument; the hop writes `SearchOrder.Earliest`, the order v0.98.0 "
        "searched in, so every search finds what it found"
    ),
    probes=(
        IdentityProbe(
            name="a-check-of-a-certificate",
            source=_DEDUCTION
            + b"define valid(goal : D.Item, proof : D.Certificate) : D.WitnessResult !{} =\n"
            + b"    D.Certificate.check(D.weighted_nil, goal, proof)\n",
        ),
        IdentityProbe(
            name="a-search-a-module-declares",
            source=b"module Shelf\n    export module Certificate\n"
            + b"        export define search(n : Int) : Int !{} =\n            return n\n\n"
            + b"define found() : Int !{} =\n    Shelf.Certificate.search(3)\n",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="a-search",
            source=_DEDUCTION + _CALL,
            expected=_DEDUCTION
            + _CALL.replace(b"100)", b"100, D.SearchOrder.Earliest)"),
        ),
    ),
    cuts=(
        Cut(
            name="a-search-named-as-a-value",
            source=_DEDUCTION
            + b"define found(goal : D.Item) : D.WitnessResult !{} =\n"
            + b"    let search = D.Certificate.search\n"
            + b"    search(D.weighted_nil, goal, 10, 100)\n",
            line=10,
            column=18,
            replacement=_REMEDY,
        ),
    ),
)
