"""A constant is declared by its sort alone.

A constant is an operation or constructor of no arguments, and the working
grammar spells it in every arity form as the family constructors already
did: ``unit : S`` in a theory, ``Red : Term`` in a syntax, ``get : Int``
in an effect. With arities as comma lists, an effect operation
``get : Unit -> Int`` takes one argument of type ``Unit``, performed
``get(unit)``.

At v0.97.0 a theory or syntax constant was written with an empty input
list before the arrow, ``unit : -> S``, which no longer parses; the hop
deletes the arrow. An effect operation whose one argument was written
``Unit``, parenthesized or not, was elaborated as an operation of no
arguments, so ``get : Unit -> Int`` and ``get : Int`` declared one
operation. The elaborator read the written name, not the type it
resolved to, so the released meaning is no arguments wherever the entry
is spelled ``Unit``, whatever a static binder in scope is named. The
text parses at both revisions with different meanings, so the hop
rewrites it to ``get : Int`` by deleting the entry and its arrow, also
where a static binder named ``Unit`` shadows the type: that operation was
nullary at v0.97.0 too, and the rewrite keeps it nullary, which the
example ``unit-shadowed-by-a-static-binder`` pins. A
family constructor with a ``Unit`` field was a constructor of one field
at v0.97.0 and keeps that spelling and meaning, as does an operation
whose one argument is a type built from ``Unit``.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
)

__all__: list[str] = []


def _empty_input_edits(view: SchemaView, vid: str, inputs: str) -> list[Edit]:
    """Delete the arrow of a declaration whose input list is empty.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        The declaration.
    inputs : str
        The field holding its inputs.

    Returns
    -------
    list[Edit]
        The deletion of ``->`` and the spaces after it, or nothing when the
        declaration has inputs.
    """
    if view.fields(vid, inputs):
        return []
    for run_start, text in view.interstitials(vid):
        index = text.find("->")
        if index < 0:
            continue
        end = index + 2
        while end < len(text) and text[end] in " \t":
            end += 1
        return [
            Edit(
                start=run_start + len(text[:index].encode("utf-8")),
                end=run_start + len(text[:end].encode("utf-8")),
                replacement="",
            )
        ]
    return []


def theory_constant(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite a theory constant ``c : -> S`` to ``c : S``.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``theory_operation``.

    Returns
    -------
    list[Edit]
        The deletion of the arrow, or nothing for an operation with inputs.
    """
    return _empty_input_edits(view, vid, "inputs")


def syntax_constant(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite a syntax constant ``C : -> S`` to ``C : S``.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``constructor_decl``.

    Returns
    -------
    list[Edit]
        The deletion of the arrow, or nothing for a constructor with
        arguments.
    """
    return _empty_input_edits(view, vid, "arguments")


def _written_unit(view: SchemaView, vid: str) -> bool:
    """Whether a written type is the name ``Unit``, possibly parenthesized."""
    current: str | None = vid
    while current is not None and view.kind(current) == "qiec_type_paren":
        current = view.field(current, "type")
    if current is None or view.kind(current) != "qiec_type_name":
        return False
    name = view.field(current, "name")
    return name is not None and view.text(name) == "Unit"


def unit_operation(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite an effect operation ``op : Unit -> T`` to ``op : T``.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``qiec_operation_decl``.

    Returns
    -------
    list[Edit]
        The deletion of the ``Unit`` entry and its arrow, or nothing when
        the operation's arguments are not that one entry.
    """
    arguments = view.fields(vid, "arguments")
    result = view.field(vid, "result")
    if len(arguments) != 1 or result is None or not _written_unit(view, arguments[0]):
        return []
    return [
        Edit(
            start=view.span(arguments[0])[0],
            end=view.span(result)[0],
            replacement="",
        )
    ]


FEATURE = Feature(
    name="constant_arities",
    vertex_collectors={
        "theory_operation": theory_constant,
        "constructor_decl": syntax_constant,
        "qiec_operation_decl": unit_operation,
    },
    probes=(
        IdentityProbe(
            name="unit-field-of-a-family-constructor",
            source=b"""family Box : Type
    constructor Wrap : Unit -> Box
    constructor Empty : Box
""",
        ),
        IdentityProbe(
            name="operation-over-a-type-built-from-unit",
            source=b"""effect Ask
    ask : Vec[Unit](2) -> Int
    get : Int
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="theory-constant",
            source=b"""theory Carrier
    sorts S

theory Monoid[C : Carrier]
    operations
        unit : -> S
        mul : S, S -> S
""",
            expected=b"""theory Carrier
    sorts S

theory Monoid[C : Carrier]
    operations
        unit : S
        mul : S, S -> S
""",
        ),
        RewriteExample(
            name="syntax-constant",
            source=b"""syntax Colors
    sorts
        Term : object
    constructors
        Red : -> Term
        Mix : Term, Term -> Term
""",
            expected=b"""syntax Colors
    sorts
        Term : object
    constructors
        Red : Term
        Mix : Term, Term -> Term
""",
        ),
        RewriteExample(
            name="unit-operations",
            source=b"""effect Ask
    read_value : Unit -> Real
    pick[n : Nat] : (Unit) -> Bool  # a constant
    put : Real -> Unit
""",
            expected=b"""effect Ask
    read_value : Real
    pick[n : Nat] : Bool  # a constant
    put : Real -> Unit
""",
        ),
        RewriteExample(
            name="unit-shadowed-by-a-static-binder",
            source=b"""effect Box[Unit : Type]
    take : Unit -> Unit
    give : Int -> Unit
""",
            expected=b"""effect Box[Unit : Type]
    take : Unit
    give : Int -> Unit
""",
        ),
    ),
)
