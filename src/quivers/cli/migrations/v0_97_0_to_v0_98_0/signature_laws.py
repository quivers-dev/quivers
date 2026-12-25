"""A signature's laws relate value expressions.

The sides of a law under a signature's ``equations`` are value expressions,
as the sides of an ``expect`` are, so a law may compare, calculate, read
literals, hold under a guard (``when``) and hold up to a tolerance
(``within``). A bare name in one is a value and never a call. At v0.97.0
the sides were object terms, as in a theory, where the name of an operation
without arguments was its application and any other bare name a variable of
the law.

The hop keeps the meaning of every law a module was checked against:

* the bare name of a computation without parameters, declared by the
  signature, by a signature it includes, or by a nested module's signature,
  becomes its call: ``plus(zero, x) = x`` is ``plus(zero(), x) = x``. The
  computation is found in the signature as the compiler reads it, never by
  its spelling;
* a variable that a value expression reads as something else is renamed
  throughout its law: one that shares its name with a declaration in scope
  that v0.97.0 laws did not see (a constructor, a family, a computation of
  the module around), one spelled as a literal (``true``, ``false``,
  ``unit``), and one spelled with a dot, which reads a member;
* an option block on ``equations`` and ``assume terminating`` are dropped,
  with a note naming each. A signature read neither: a law of a signature
  was accepted or refused with them exactly as without them.

An oriented law, ``l ~> r``, has no form in a signature. v0.97.0 read the
oriented laws of a signature as a rewrite system, and refused a module when
their termination or confluence was not shown, so ``l = r`` states less
than was written. The hop refuses the arrow: a system to rewrite with is a
``theory``, where both are checked, and the signature states the equation.

Three forms of object terms have no value expression, and no module could
match a signature that used them, since the operations of a signature bind
no variables: ``x. t``, ``M[a, b]`` and ``(ctx, x : A)``. The hop refuses
each where it is written, and it refuses the bare name of a computation
with parameters, which v0.97.0 refused at the first match.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    refusal,
)
from quivers.cli.migrations._unit import FileContext
from quivers.dsl.modules.elaborate import ModuleSystem, RegionRef
from quivers.dsl.modules.errors import ModuleError

__all__: list[str] = []

_VALUES = {
    "let_var": "a declaration in scope or a member of one",
    "let_bool": "a truth value",
    "let_unit": "the unit value",
}
"""The rules a bare name of a released law parses as in a value expression."""

_CUTS = {
    "object_term_abstraction": (
        "a term binding variables, `x. t`, is an argument of a syntax's binding "
        "constructor, and the computations of a signature bind none"
    ),
    "object_term_instantiation": (
        "`M[...]` instantiates a metavariable of a syntax, and a law of a "
        "signature has none"
    ),
    "context_extension": (
        "`(ctx, x : A)` extends the context of a typing judgment, and a law of a "
        "signature has none"
    ),
}
"""The object terms no value expression states, with the reason."""


def _below(view: SchemaView, vid: str) -> Iterator[str]:
    """A vertex and every vertex below it, in document order.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The vertex.

    Yields
    ------
    str
        Each vertex.
    """
    yield vid
    for child in sorted(view.outgoing_vids(vid), key=lambda item: view.span(item)):
        yield from _below(view, child)


def _dropped(view: SchemaView, start: int, end: int, note: str) -> Edit:
    """Delete a construct, with its line when nothing else is on it.

    Parameters
    ----------
    view : SchemaView
        The parse.
    start : int
        The construct's first byte.
    end : int
        One past its last byte.
    note : str
        What is dropped.

    Returns
    -------
    Edit
        The deletion, carrying the note.
    """
    source = view.source
    end = start + len(source[start:end].rstrip())
    while end < len(source) and source[end : end + 1] in b" \t":
        end += 1
    line_start = source.rfind(b"\n", 0, start) + 1
    rest = source[end : end + 2]
    if source[line_start:start].strip() == b"" and rest[:1] in (b"\n", b"\r"):
        end += 2 if rest == b"\r\n" else 1
        return Edit(start=line_start, end=end, replacement="", note=note)
    return Edit(start=start, end=end, replacement="", note=note)


def released_laws(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite the released forms of a signature's ``equations`` blocks.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``signature_decl``.

    Returns
    -------
    list[Edit]
        The deletions of option blocks and termination assumptions, each
        with its note.

    Raises
    ------
    MigrationError
        At an oriented law, or at a term no value expression states.
    """
    edits: list[Edit] = []
    for block in view.fields(vid, "laws"):
        options = view.field(block, "options")
        assumptions = view.fields(block, "assumptions")
        laws = view.fields(block, "equations")
        if not laws:
            start, end = view.span(block)
            edits.append(
                _dropped(
                    view,
                    start,
                    end,
                    "dropped an `equations` block that states no law",
                )
            )
            continue
        if options is not None:
            start, end = view.span(options)
            text = " ".join(view.text(options).split())
            while view.source[start - 1 : start] in (b" ", b"\t"):
                start -= 1
            edits.append(
                Edit(
                    start=start,
                    end=end,
                    replacement="",
                    note=f"dropped the options `{text}` of a signature's "
                    "`equations`, which a signature never read: they configure a "
                    "theory's rewriting",
                )
            )
        for assumption in assumptions:
            start, end = view.span(assumption)
            edits.append(
                _dropped(
                    view,
                    start,
                    end,
                    "dropped `assume terminating` from a signature's `equations`, "
                    "which a signature never read: it configures a theory's "
                    "rewriting",
                )
            )
        for law in laws:
            for term in _below(view, law):
                reason = _CUTS.get(view.kind(term))
                if reason is not None:
                    raise refusal(
                        view,
                        view.span(term)[0],
                        reason,
                        "a law whose sides apply the signature's computations to "
                        "variables",
                    )
            relation = view.field(law, "relation")
            arrow = (
                view.span(relation)[0]
                if relation is not None and view.text(relation) == "~>"
                else next(
                    (
                        run + len(text[: text.index("~>")].encode("utf-8"))
                        for run, text in view.interstitials(law)
                        if "~>" in text
                    ),
                    None,
                )
            )
            if arrow is not None:
                raise refusal(
                    view,
                    arrow,
                    "an oriented law of a signature was a rewrite rule, whose "
                    "termination and confluence were checked, and a signature "
                    "states equations alone",
                    "the equation with `=` here, and an oriented system as a "
                    "`theory`, where both are checked,",
                )
    return edits


def _laws(view: SchemaView) -> Iterator[tuple[str, str]]:
    """Each law of the file's signatures, with the signature.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Yields
    ------
    tuple[str, str]
        A ``signature_decl`` and a ``law_decl`` of it.
    """
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != "signature_decl":
            continue
        for block in view.fields(vertex.id, "laws"):
            for law in view.fields(block, "laws"):
                yield vertex.id, law


def _bare_names(view: SchemaView, law: str) -> list[str]:
    """The bare names of a law.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    law : str
        A ``law_decl``.

    Returns
    -------
    list[str]
        The vertices of the names, in document order.
    """
    return [
        vid
        for side in ("left", "right")
        for root in view.fields(law, side)
        for vid in _below(view, root)
        if view.kind(vid) in _VALUES
    ]


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        The number of bare names of its signatures' laws.
    """
    return sum(len(_bare_names(view, law)) for _signature, law in _laws(view))


def bare_names(view: SchemaView, context: FileContext) -> list[Edit]:
    """Call each bare computation of a law, and rename the captured variables.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, whose module graph says what each name is.

    Returns
    -------
    list[Edit]
        ``()`` after each computation without parameters, and the new name
        of each variable a value expression reads as something else.

    Raises
    ------
    MigrationError
        If a law writes the bare name of a computation with parameters, or
        the file's modules do not resolve.
    """
    laws = [(signature, law) for signature, law in _laws(view)]
    if not any(_bare_names(view, law) for _signature, law in laws):
        return []
    graph = context.unit.graph(context.path)
    system = ModuleSystem(graph, {}, judge_laws=False)
    tree = graph.loaded[graph.root].tree
    regions = {
        int(tree.consts(region.vid)["start-byte"]): RegionRef(
            file=graph.root, vid=region.vid
        )
        for region in graph.loaded[graph.root].names.regions
    }
    taken = {
        segment
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "identifier"
        for segment in view.text(vertex.id).split(".")
    }
    edits: list[Edit] = []
    for signature, law in laws:
        region = regions[view.span(signature)[0]]
        try:
            stated = system.signature(system.generic(region))
            in_scope = {item.start for item in system.checked(region).resolutions}
            counts = {
                name: system.law_operation(stated, name)
                for name in {view.text(vid) for vid in _bare_names(view, law)}
            }
        except ModuleError as error:
            raise MigrationError(
                f"{context.path}: the hop reads which names of a signature's laws "
                f"are its computations, and the signature does not resolve: {error}"
            ) from error
        renames: dict[str, str] = {}
        for vid in _bare_names(view, law):
            name = view.text(vid)
            start, end = view.span(vid)
            count = counts[name]
            if count is not None:
                if count:
                    raise refusal(
                        view,
                        start,
                        f"the law writes {name!r} as a value, and it is a computation "
                        f"of {count} parameters",
                        f"its call, `{name}(...)`",
                    )
                edits.append(Edit(start=end, end=end, replacement="()"))
                continue
            if view.kind(vid) == "let_var" and "." not in name:
                if start not in in_scope:
                    continue
            if name not in renames:
                stem = name.replace(".", "_")
                number = 1
                while f"{stem}_{number}" in taken:
                    number += 1
                renames[name] = f"{stem}_{number}"
                taken.add(renames[name])
            edits.append(Edit(start=start, end=end, replacement=renames[name]))
    return edits


_MODULE = b"""
module Bits : Pointed
    export family M : Type = Bool
    export define zero() : M !{} =
        return false
    export define plus(a : M, b : M) : M !{} =
        return a || b
"""

_SIGNATURE = b"""signature Pointed
    family M : Type
    define zero() : M !{}
    define plus(a : M, b : M) : M !{}
"""

_LAW = (
    _SIGNATURE
    + b"""    equations
        left : plus(zero(), x) = x
"""
    + _MODULE
)

FEATURE = Feature(
    name="signature_laws",
    vertex_collectors={"signature_decl": released_laws},
    unit_collectors=(bare_names,),
    site_bound=site_bound,
    source_rule_coverage=frozenset(
        {
            "object_term_abstraction",
            "object_term_instantiation",
            "context_extension",
        }
    ),
    probes=(
        IdentityProbe(
            name="called-computations",
            source=_LAW,
            reshaped=(
                "a law's sides parse as value expressions, whose calls and names "
                "are the object terms' applications and variables"
            ),
        ),
        IdentityProbe(
            name="equations-of-a-theory",
            source=b"""theory Monoid
    sorts M
    operations
        mul : M, M -> M
    equations
        assoc : mul(mul(x, y), z) ~> mul(x, mul(y, z))
        assume terminating
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="bare-computation",
            source=_LAW.replace(b"zero(), x) = x", b"zero, x) = x"),
            expected=_LAW,
        ),
        RewriteExample(
            name="bare-computation-of-a-nested-module",
            source=b"""signature Scalar
    family S : Type
    define unit() : S !{}

signature Space
    module Scalars : Scalar
    define scale(a : Scalars.S, b : Scalars.S) : Scalars.S !{}
    equations
        one : scale(Scalars.unit, x) = x
""",
            expected=b"""signature Scalar
    family S : Type
    define unit() : S !{}

signature Space
    module Scalars : Scalar
    define scale(a : Scalars.S, b : Scalars.S) : Scalars.S !{}
    equations
        one : scale(Scalars.unit(), x) = x
""",
        ),
        RewriteExample(
            name="computation-spelled-as-the-unit-value",
            source=_LAW.replace(b"zero(), x)", b"unit, x)").replace(b"zero", b"unit"),
            expected=_LAW.replace(b"zero", b"unit"),
        ),
        RewriteExample(
            name="options-and-termination",
            source=_LAW.replace(
                b"    equations\n",
                b"    equations [confluence = false]  # of the sum\n"
                b"        assume terminating\n",
            ),
            expected=_LAW.replace(b"    equations\n", b"    equations  # of the sum\n"),
        ),
        RewriteExample(
            name="variables-read-as-something-else",
            source=b"family Bit : Type\n    constructor On : Bit\n\n"
            + _LAW.replace(
                b"plus(zero(), x) = x\n",
                b"plus(On, plus(true, a.b)) = plus(plus(On, true), a.b)\n",
            ),
            expected=b"family Bit : Type\n    constructor On : Bit\n\n"
            + _LAW.replace(
                b"plus(zero(), x) = x\n",
                b"plus(On_1, plus(true_1, a_b_1)) = plus(plus(On_1, true_1), a_b_1)\n",
            ),
        ),
    ),
    cuts=(
        Cut(
            name="oriented-law",
            source=_LAW.replace(b"x) = x", b"x) ~> x"),
            line=6,
            column=32,
            replacement="the equation with `=` here, and an oriented system as a `theory`",
        ),
        Cut(
            name="binding-term",
            source=_LAW.replace(b"zero(), x) = x", b"y. y, x) = x"),
            line=6,
            column=21,
            replacement="a law whose sides apply the signature's computations",
        ),
        Cut(
            name="metavariable-instance",
            source=_LAW.replace(b"zero(), x) = x", b"N[x], x) = x"),
            line=6,
            column=21,
            replacement="a law whose sides apply the signature's computations",
        ),
        Cut(
            name="context-extension",
            source=_LAW.replace(b"zero(), x) = x", b"(c, y : A), x) = x"),
            line=6,
            column=21,
            replacement="a law whose sides apply the signature's computations",
        ),
        Cut(
            name="computation-with-parameters-as-a-value",
            source=_LAW.replace(b"zero(), x) = x", b"plus, x) = x"),
            line=6,
            column=21,
            replacement="its call, `plus(...)`",
        ),
    ),
)
