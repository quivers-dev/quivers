"""A type a signature leaves abstract is an axis only where it is finite.

Generic code may use an item ``T`` of a functor's parameter, or of a sealed
module, as a tensor axis, the range of a ``for`` or a plate only when the
signature states that ``T`` has finitely many values, ``family T : FinSet``.
v0.97.0 had no such statement. It accepted an axis over ``family T : Type``
and refused an application whose type was not finite from inside the body.

The hop writes ``FinSet`` for each such item an axis of the migrated files
ranges over, an axis another functor needs included, and leaves every other
item as written. Which items those are is the compiler's reading of each
body, so the row takes them from the check of each file.

One signature may serve several functors. A functor that takes ``T`` and
never ranges over it accepted types with infinitely many values, and no
longer does. An application in the migrated files that gives such a type is
refused, and the row prints a note naming the signature's item and those
functors, since clients outside the files may apply them so. In either case
the author splits the signature.

The items of a deduction parameter have no such statement, so an axis over
them is refused.
"""

from __future__ import annotations

from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    declaration_line,
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    line_column,
    replace_span,
)
from quivers.cli.migrations._unit import FamilyItem, FileContext

__all__: list[str] = []

_OPEN_ITEMS = (
    "the items of a deduction parameter are no longer a tensor axis, since a "
    "deduction that extends the bound may add items without limit; tabulate over "
    "a finite type of your own"
)
_OPEN_CONSTRUCTORS = "its signature leaves some of its constructors open"
_NOT_FINITE = "is not finite, and the signature specifies `FinSet`"


def _same(left: str, right: str) -> bool:
    """Whether two names a unit gives a file name the same one."""
    return left == right or Path(left).resolve(strict=False) == Path(right).resolve(
        strict=False
    )


def _specifications(view: SchemaView) -> dict[int, str]:
    """The abstract family items of a file, by the line each starts on.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    dict[int, str]
        Each item without a definition: its vertex, by the 1-based line of
        its docs, or of the item when it has none.
    """
    found: dict[int, str] = {}
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != "family_spec":
            continue
        name = view.field(vertex.id, "name")
        if name is None or view.field(vertex.id, "definition") is not None:
            continue
        found[declaration_line(view, vertex.id)] = vertex.id
    return found


def _functor(item: FamilyItem) -> str | None:
    """The functor whose parameter provides an item, or None for a module."""
    owner, parameter, _ = item.name.partition("#")
    return owner if parameter else None


def state_finite_items(view: SchemaView, context: FileContext) -> list[Edit]:
    """Write ``FinSet`` for the file's items that axes of the unit range over.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit, through which the target compiler
        checks every file of it.

    Returns
    -------
    list[Edit]
        One edit per item, replacing its kind.

    Raises
    ------
    MigrationError
        If an axis of the file ranges over an item that no signature of the
        unit's files writes.
    """
    unit = context.unit
    written = _specifications(view)
    for item in unit.checked(context.path).family_items:
        if not item.axis or item.finite:
            continue
        if item.file is None or (
            _same(item.file, context.path) and item.line not in written
        ):
            raise MigrationError(f"{_OPEN_ITEMS}: an axis ranges over {item.name}")
        if not unit.holds(item.file):
            raise MigrationError(
                f"an axis ranges over {item.name}, whose signature is "
                "in no file migrated here and does not state that it is finite; "
                "migrate the files that declare the signature first"
            )
    items = [
        item
        for file in unit.files
        for item in unit.checked(file.path).family_items
        if item.file is not None and _same(item.file, context.path)
    ]
    edits: list[Edit] = []
    for line, spec in sorted(written.items()):
        here = [item for item in items if item.line == line]
        ranging = {item.name for item in here if item.axis}
        if any(not item.finite for item in here):
            kind = view.field(spec, "kind")
            if ranging and kind is not None:
                edits.append(replace_span(view, kind, "FinSet"))
            continue
        functors = sorted(
            {
                functor
                for item in here
                if item.name not in ranging
                for functor in (_functor(item),)
                if functor is not None
            }
        )
        name = view.field(spec, "name")
        if functors and name is not None:
            context.note(
                *line_column(view.source, view.span(name)[0]),
                f"family {view.text(name)} is now stated to be finite, since "
                "generic code uses it as an axis; "
                + ", ".join(functors)
                + " takes this signature and does not, so it no longer accepts a "
                "type with infinitely many values; give it a signature of its own "
                "if a client passes one",
            )
    return edits


def refuse_types_not_finite(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a file whose axis or argument has infinitely many values.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The file's place in the unit.

    Returns
    -------
    list[Edit]
        Nothing: no rewrite makes the type finite.

    Raises
    ------
    MigrationError
        If the compiler refuses an axis of the file over the items of a
        deduction parameter, or a module of the file at an item stated to
        be finite.
    """
    del view
    checked = context.unit.checked(context.path)
    failure = checked.failure
    if (
        failure is None
        or checked.failure_file is None
        or not _same(checked.failure_file, context.path)
    ):
        return []
    place = f"line {checked.failure_line}, column {checked.failure_column + 1}"
    if checked.failure_code == "qiec-axis" and _OPEN_CONSTRUCTORS in failure:
        raise MigrationError(f"{place}: {_OPEN_ITEMS}: {failure}")
    if checked.failure_code == "signature-mismatch" and _NOT_FINITE in failure:
        raise MigrationError(
            f"{place}: a signature now states which of its types are finite, and "
            f"generic code uses this one as an axis: {failure}; split the "
            "signature, with `family T : FinSet` for the functors that range over "
            "the type and `family T : Type` for the others"
        )
    return []


def _items(view: SchemaView) -> int:
    """The items the row can rewrite in a file."""
    return len(_specifications(view))


_RANGED = b"""signature Shape
    family Rows : Type
    family Value : Type
    define size(value : Value) : Real !{}

module Sums(S : Shape)
    export define total(m : Real[S.Rows]) : Real !{} =
        return sum(m)
    export define measure(value : S.Value) : Real !{} =
        let size <- S.size(value)
        return size
"""

_SHARED = b"""signature Shape
    family Rows : Type

module Sums(S : Shape)
    export define total(m : Real[S.Rows]) : Real !{} =
        return sum(m)

module Same(S : Shape)
    export define same(row : S.Rows) : S.Rows !{} =
        return row

module Reals
    export family Rows : Type = Real

module R = Same(Reals)
"""

_ORDERED = b"""signature Shape
    family Rows : Type
    family Cols : Type

module Sums(S : Shape)
    export define row_sums(m : Real[S.Rows, S.Cols]) : Real[S.Rows] !{} =
        return for r : S.Rows. sum over c : S.Cols. m[r, c]

module Square : Shape
    export family Rows : Type = Fin 2
    export family Cols : Type = Fin 2

module F = Sums(Square)
"""

FEATURE = Feature(
    name="finite_family_items",
    handles=(
        "qiec-axis",
        "signature-mismatch",
    ),
    unit_collectors=(state_finite_items, refuse_types_not_finite),
    site_bound=_items,
    probes=(
        IdentityProbe(
            name="abstract-type-that-is-no-axis",
            source=b"""signature Carrier
    family T : Type
    define zero() : T !{}

module Pairs(C : Carrier)
    export define pair() : C.T * C.T !{} =
        let z <- C.zero()
        return (z, z)
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="item-an-axis-ranges-over",
            source=_RANGED,
            expected=_RANGED.replace(b"family Rows : Type", b"family Rows : FinSet"),
        ),
        RewriteExample(
            name="axes-and-selections-in-written-order",
            source=_ORDERED,
            expected=_ORDERED.replace(b" : Type\n", b" : FinSet\n"),
        ),
    ),
    cuts=(
        Cut(
            name="infinite-type-for-a-functor-that-shares-the-signature",
            source=_SHARED,
            line=15,
            column=12,
            replacement="split the signature",
        ),
    ),
)
