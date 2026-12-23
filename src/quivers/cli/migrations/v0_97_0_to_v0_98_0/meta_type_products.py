"""The operands of a quoted product type are quoted statics.

In the meta phase a product type is quoted as ``TypeProduct(operands)``,
and its operands are ``SynStatic`` values: ``StaticType(t)`` for a type
operand. At v0.97.0 the constructor took a ``Seq[SynType]``, the types
themselves. Source that builds or matches the released form still parses,
so the hop rewrites every client of the changed constructor where the
operand list is written out, wrapping each operand in ``StaticType``, in
constructions and patterns alike; ``TypeProduct(_)`` is unchanged. Where
the list is not written out (an operand list computed elsewhere, a tail
that is a value, or a pattern binder for the list or its tail that the
branch then uses) the hop refuses the site, since only the author knows
how the computed list should be quoted; the meta prelude's
``types_as_statics`` converts a whole list.

The changed constructor is found by resolution, never by its name alone.
A name the module system resolves to a module's declaration refers to that
declaration, so a file's own declaration shadows the library's; the
declaration is the changed constructor when it declares ``TypeProduct :
Seq[SynType] -> SynType`` in a family ``SynType``, as v0.97.0's prelude
did. A name no module declares, in meta-phase code, is the meta-phase
library's constructor. The unit that declares the constructor (the
library's own files, or a unit holding a copy of the declaration) is the
implementation of the interface, changed by its owner, so this feature
does not run on it; every other feature does. Its clients in every other
unit are rewritten or refused, quoting operands with the ``StaticType``
of the module that declares the constructor.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import SchemaView, parse_validated_source
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    insert_at,
    refusal,
)
from quivers.cli.migrations._unit import FileContext, Referent
from quivers.dsl.meta.library import LIBRARY_DIRECTORY, LIBRARY_FILES, meta_library

__all__: list[str] = []

_CONSTRUCTOR = "TypeProduct"
_QUOTE = "StaticType"
_COMPUTED = (
    "`TypeProduct` takes a `Seq[SynStatic]`, and this operand list is not written out"
)
_REPLACEMENT = (
    "each operand wrapped in `StaticType`, for instance with "
    "`types_as_statics` from the meta prelude"
)
_HEAD = {"let_call": "func", "qiec_constructor_pattern": "constructor"}


def _last_segment(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _qualifier(name: str) -> str:
    return name[: len(name) - len(_last_segment(name))]


def _head(view: SchemaView, vid: str) -> str | None:
    """The written head name of a call or a constructor pattern."""
    field = _HEAD.get(view.kind(vid))
    if field is None:
        return None
    head = view.field(vid, field)
    return None if head is None else view.text(head)


def _arguments(view: SchemaView, vid: str) -> list[str]:
    return view.fields(vid, "args" if view.kind(vid) == "let_call" else "arguments")


def _sites(view: SchemaView) -> Iterator[str]:
    """Every call or constructor pattern whose head is spelled ``TypeProduct``."""
    for vertex in view.schema.vertices:
        head = _head(view, vertex.id)
        if head is not None and _last_segment(head) == _CONSTRUCTOR:
            yield vertex.id


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The number of calls and constructor patterns headed ``TypeProduct``.
    """
    return sum(1 for _site in _sites(view))


def _declaration_source(context: FileContext, file: str) -> bytes:
    if context.unit.holds(file):
        for item in context.unit.files:
            if item.path == file:
                return item.source
    with open(file, "rb") as handle:
        return handle.read()


def _declaration_view(context: FileContext, referent: Referent) -> SchemaView:
    source = _declaration_source(context, referent.file)
    schema = parse_validated_source(
        "HEAD", source, role=f"{referent.file}, which declares `TypeProduct`,"
    )
    return SchemaView(schema, source)


def _declares_changed_constructor(context: FileContext, referent: Referent) -> bool:
    """Whether a declaration is ``TypeProduct : Seq[SynType] -> SynType``."""
    view = _declaration_view(context, referent)
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != "indexed_family_decl":
            continue
        family = view.field(vertex.id, "name")
        if family is None or view.text(family) != "SynType":
            continue
        for constructor in view.fields(vertex.id, "constructors"):
            name = view.field(constructor, "name")
            if name is None or view.text(name) != _CONSTRUCTOR:
                continue
            arguments = [
                " ".join(view.text(item).split())
                for item in view.fields(constructor, "arguments")
            ]
            result = view.field(constructor, "result")
            return (
                arguments == ["Seq[SynType]"]
                and result is not None
                and view.text(result) == "SynType"
            )
    return False


def _declares_quote(context: FileContext, referent: Referent) -> bool:
    view = _declaration_view(context, referent)
    return any(
        view.kind(vertex.id) == "qiec_constructor_decl"
        and (name := view.field(vertex.id, "name")) is not None
        and view.text(name) == _QUOTE
        for vertex in view.schema.vertices
    )


def _library_unit(context: FileContext) -> bool:
    return any(
        context.unit.holds(str(LIBRARY_DIRECTORY / name)) for name in LIBRARY_FILES
    )


def _client_qualifier(view: SchemaView, context: FileContext, vid: str) -> str | None:
    """The qualifier to quote operands with, or ``None`` for a non-client.

    Raises
    ------
    MigrationError
        If the constructor's declaring module declares no ``StaticType``.
    """
    head_vid = view.field(vid, _HEAD[view.kind(vid)])
    assert head_vid is not None
    written = view.text(head_vid)
    start, _end = view.span(head_vid)
    offset = start + len(written) - len(_CONSTRUCTOR)
    referent = context.unit.referent(context.path, offset)
    if referent is None:
        if _CONSTRUCTOR not in meta_library().names or _library_unit(context):
            return None
        return _qualifier(written)
    if context.unit.holds(referent.file):
        return None
    if not _declares_changed_constructor(context, referent):
        return None
    if not _declares_quote(context, referent):
        raise refusal(
            view,
            start,
            f"`TypeProduct` takes a `Seq[SynStatic]`, and {referent.file}, which "
            "declares it, declares no `StaticType` to quote its operands with",
            _REPLACEMENT,
        )
    return _qualifier(written)


def _is_named(view: SchemaView, vid: str, name: str) -> bool:
    if view.kind(vid) not in ("let_var", "qiec_name_pattern"):
        return False
    return _last_segment(view.text(vid)) == name


def _uses(view: SchemaView, branch: str, name: str) -> bool:
    """Whether a case branch's body reads a pattern variable."""
    body = view.field(branch, "body")
    pending = [] if body is None else [body]
    while pending:
        vid = pending.pop()
        if view.kind(vid) == "let_var" and view.text(vid) == name:
            return True
        pending.extend(view.outgoing_vids(vid))
    return False


def _branch_of(view: SchemaView, vid: str) -> str | None:
    """The case branch whose pattern holds a vertex, if any."""
    parents: dict[str, str] = {}
    for edge in view.schema.edges:
        parents[edge.tgt] = edge.src
    current: str | None = vid
    while current is not None:
        if view.kind(current) == "qiec_case_branch":
            return current
        current = parents.get(current)
    return None


def _operand_edits(view: SchemaView, site: str, quote: str) -> list[Edit]:
    """Wrap each operand of a written-out operand list in the quote.

    Raises
    ------
    MigrationError
        If the list, or a tail of it, is not written out.
    """
    (operands,) = _arguments(view, site) or [None]
    if operands is None:
        raise refusal(view, view.span(site)[0], _COMPUTED, _REPLACEMENT)
    pattern = view.kind(site) == "qiec_constructor_pattern"
    if pattern and view.kind(operands) == "qiec_wildcard_pattern":
        return []
    edits: list[Edit] = []
    current = operands
    while True:
        if _is_named(view, current, "SeqNil"):
            return edits
        if pattern and view.kind(current) == "qiec_wildcard_pattern":
            return edits
        head = _head(view, current)
        if head is None or _last_segment(head) != "SeqCons":
            if pattern and view.kind(current) == "qiec_name_pattern":
                branch = _branch_of(view, site)
                if branch is None or not _uses(view, branch, view.text(current)):
                    return edits
            raise refusal(view, view.span(current)[0], _COMPUTED, _REPLACEMENT)
        arguments = _arguments(view, current)
        if len(arguments) != 2:
            raise refusal(view, view.span(current)[0], _COMPUTED, _REPLACEMENT)
        element, current = arguments
        element_head = _head(view, element)
        if element_head is not None and _last_segment(element_head) == _QUOTE:
            continue
        if pattern and view.kind(element) == "qiec_wildcard_pattern":
            continue
        start, end = view.span(element)
        edits.append(insert_at(start, f"{quote}{_QUOTE}("))
        edits.append(insert_at(end, ")"))


def quoted_operands(view: SchemaView, context: FileContext) -> list[Edit]:
    """Quote the operands of every client use of the changed ``TypeProduct``.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, which resolves what each ``TypeProduct`` names.

    Returns
    -------
    list[Edit]
        The insertions of ``StaticType(`` and ``)`` around each operand of
        each written-out operand list; nothing for a use whose name
        resolves to another constructor or whose declaring unit is this
        one.

    Raises
    ------
    MigrationError
        If a client's operand list is not written out, or a binder for the
        list or its tail is used.
    """
    edits: list[Edit] = []
    for site in sorted(_sites(view), key=lambda vid: view.span(vid)):
        qualifier = _client_qualifier(view, context, site)
        if qualifier is None:
            continue
        edits.extend(_operand_edits(view, site, qualifier))
    return edits


FEATURE = Feature(
    name="meta_type_products",
    unit_collectors=(quoted_operands,),
    site_bound=site_bound,
    probes=(
        IdentityProbe(
            name="product-of-the-object-phase",
            source=b"""define pair(p : Int * Bool) : Int !{} =
    return 0
""",
        ),
    ),
)
