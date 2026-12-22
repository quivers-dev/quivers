"""Relation weights typed by a family, and weights that name a member.

The grammar reshapes one rule and drops nothing. A relation signature's
``weights :`` clause takes a record type at both revisions,
``weights : {a : Real}``, and in the working grammar also the name of a
family, ``weights : Parameters``, which at v0.96.0 was a syntax error. The
released record form parses to the same tree at both revisions and keeps
its meaning, as the probe shows; no released file names a family there.

An arc or boundary weight that is a dotted path, ``weight=Q.hit``, parses
at both revisions and changes meaning. At v0.96.0 every weight name was a
field of the relation's weights record, read from the caller, the dotted
path included. In the working compiler a one-segment name is such a field,
and a dotted path names a module member, a computation of no arguments
whose value the relation's queries compute by calling it. No rewrite keeps
the released reading, which spelled a field label no record type of the
working grammar can declare, so the hop refuses a dotted weight at its
position. A search of the repository corpus, its fenced documentation
blocks and test sources found no dotted relation weight; the package
workspaces have two, written for the working grammar.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe, refusal

__all__: list[str] = []

_REPLACEMENT = (
    "a weight of one segment, a field of the relation's weights record that "
    "the caller supplies, or keep the path to read the module member it "
    "names"
)


def _refuse_dotted_weight(view: SchemaView, vid: str) -> list[Edit]:
    """Refuse an arc or boundary weight written as a dotted path.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``relation_arc_decl`` or ``relation_boundary_decl``.

    Returns
    -------
    list[Edit]
        Nothing, when the weight is a number or a one-segment name.

    Raises
    ------
    MigrationError
        At a weight that is a dotted path.
    """
    weight = view.field(vid, "weight")
    if weight is None:
        return []
    name = (
        view.field(weight, "name")
        if view.kind(weight) == "relation_indexed_weight"
        else weight
    )
    if name is None or view.kind(name) != "identifier" or "." not in view.text(name):
        return []
    raise refusal(
        view,
        view.span(name)[0],
        f"the weight {view.text(name)!r} named a field of the relation's "
        "weights record at v0.96.0 and names a module member in the working "
        "grammar",
        _REPLACEMENT,
    )


_SIGNATURE = b"""signature Session
    alphabet Input
    relation answer [algebra=markov]
        input Input
        output Input
        weights : {a : Real}

"""


def _module(weight: bytes, final: bytes = b"1.0") -> bytes:
    """A functor whose relation has one arc of the given weight.

    Parameters
    ----------
    weight : bytes
        The arc's weight.
    final : bytes
        The final state's weight.

    Returns
    -------
    bytes
        The source of the signature and the functor.
    """
    return (
        _SIGNATURE
        + b"""module Attempts(Q : Session)
    export relation answer [algebra=markov]
        input Q.Input
        output Q.Input
        state ready
        initial ready [weight=1.0]
        arc ready -> ready [labels=(x, y), weight="""
        + weight
        + b"""]
        final ready [weight="""
        + final
        + b"""]
"""
    )


FEATURE = Feature(
    name="relation_weight_families",
    vertex_collectors={
        "relation_arc_decl": _refuse_dotted_weight,
        "relation_boundary_decl": _refuse_dotted_weight,
    },
    probes=(
        IdentityProbe(name="record-weights-and-field-names", source=_module(b"a")),
    ),
    cuts=(
        Cut(
            name="dotted-arc-weight",
            source=_module(b"Q.miss"),
            line=14,
            column=51,
            replacement=_REPLACEMENT,
        ),
        Cut(
            name="dotted-boundary-weight",
            source=_module(b"a", b"Q.stop"),
            line=15,
            column=29,
            replacement=_REPLACEMENT,
        ),
    ),
)
