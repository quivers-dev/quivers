"""The options of a syntax's sorts, and the values of its data sorts.

The grammar is unchanged. A sort of a ``syntax`` takes an option block, and
the working compiler reads three options from it: the embedding ``dim``,
the closed ``vocab`` of a data sort, and the ``type`` of a data sort's
values (``Int``, ``String`` or ``Real``). Any other option is refused with
a did-you-mean diagnostic. At v0.96.0 the compiler read ``dim`` and
``vocab`` and ignored every other option, ``type`` included.

An ignored option other than ``type`` had no effect, so deleting it is
exact, and the hop deletes it, and the whole block when no option is left.
A released ``type`` option has no exact rewrite. It was ignored, so the
sort held untyped values; the working compiler gives the sort that type,
and an untyped data sort now holds ``String`` values in a scoped
interpretation, or the type its vocabulary's literals determine. Neither
keeping nor deleting the option gives the released reading, so the hop
refuses it at the option, naming both choices.

Two changes of meaning need no rewrite and are recorded here. A value
outside a data sort's vocabulary is refused where it is written: a literal
where a program applies a syntax constructor, a ``case`` branch matching
one, a rule pattern, and any other value where it becomes a structural
term. At v0.96.0 such a value was accepted, so a released file holding one
fails to check rather than changing what it computes, and a vocabulary
check needs the types the hop does not read. And a data sort with no stated
type and no vocabulary holds ``String`` values in a scoped interpretation
of its terms, where it was an opaque type the interpretation could not
inspect; a released interpretation that checked could not inspect such a
value, so it computes what it did.

A search of the repository corpus, its fenced documentation blocks and
test sources found 97 ``dim`` and 18 ``vocab`` sort options and no other;
the package workspaces add 3 ``dim``, 1 ``vocab`` and 1 ``type``, the last
written for the working grammar. The probe pins a released block of the
two options both revisions read.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    refusal,
)

__all__: list[str] = []

_READ = frozenset({"dim", "vocab"})
"""The sort options v0.96.0 read."""

_TYPE_REPLACEMENT = (
    "the block without `type`, which keeps the values untyped as v0.96.0 read "
    "them, or the block unchanged, which gives the sort that type, whichever "
    "the file means,"
)


def _drop_ignored_options(view: SchemaView, vid: str) -> list[Edit]:
    """Delete the options of a sort that v0.96.0 ignored.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``sort_decl``.

    Returns
    -------
    list[Edit]
        The deletion of the ignored options, or nothing when every option
        is read.

    Raises
    ------
    MigrationError
        At a ``type`` option, which has no exact rewrite.
    """
    block = view.field(vid, "options")
    if block is None:
        return []
    entries = [
        child
        for child in view.outgoing_vids(block)
        if view.kind(child) == "option_entry"
    ]
    if len(entries) != len(view.outgoing_vids(block)):
        line_start = view.span(block)[0]
        raise refusal(
            view,
            line_start,
            "a sort's option block holds comments beside options the "
            "working compiler refuses",
            "the options `dim` and `vocab` alone, with the comments moved "
            "out of the block",
        )
    kept: list[str] = []
    dropped = False
    for entry in entries:
        key = view.field(entry, "key")
        name = view.text(key) if key is not None else ""
        if name == "type":
            raise refusal(
                view,
                view.span(entry)[0],
                "the sort option `type` was ignored at v0.96.0 and states the "
                "type of the sort's values in the working grammar",
                _TYPE_REPLACEMENT,
            )
        if name in _READ:
            kept.append(view.text(entry))
        else:
            dropped = True
    if not dropped:
        return []
    if not kept:
        kind = view.field(vid, "kind")
        start = view.span(kind)[1] if kind is not None else view.span(block)[0]
        return [Edit(start=start, end=view.span(block)[1], replacement="")]
    return [
        Edit(
            start=view.span(entries[0])[0],
            end=view.span(entries[-1])[1],
            replacement=", ".join(kept),
        )
    ]


_SYNTAX = b"""syntax Lambda
    sorts
"""

_CONSTRUCTORS = b"""    constructors
        Const : Name -> Term
"""

FEATURE = Feature(
    name="data_sort_types",
    vertex_collectors={"sort_decl": _drop_ignored_options},
    probes=(
        IdentityProbe(
            name="read-options",
            source=_SYNTAX
            + b"""        Term : object [dim=4]
        Name : data [dim=4, vocab=["a", "b"]]
"""
            + _CONSTRUCTORS,
        ),
    ),
    rewrites=(
        RewriteExample(
            name="ignored-options-beside-read-ones",
            source=_SYNTAX
            + b"""        Term : object [color="red", dim=4]
        Name : data [vocab=["a", "b"], label=1]
"""
            + _CONSTRUCTORS,
            expected=_SYNTAX
            + b"""        Term : object [dim=4]
        Name : data [vocab=["a", "b"]]
"""
            + _CONSTRUCTORS,
        ),
        RewriteExample(
            name="only-ignored-options",
            source=_SYNTAX
            + b"""        Term : object [embedding=8]
        Name : data [vocabulary=["a"]]
"""
            + _CONSTRUCTORS,
            expected=_SYNTAX
            + b"""        Term : object
        Name : data
"""
            + _CONSTRUCTORS,
        ),
    ),
    cuts=(
        Cut(
            name="stated-type",
            source=_SYNTAX
            + b"""        Term : object
        Name : data [type=Int]
"""
            + _CONSTRUCTORS,
            line=4,
            column=22,
            replacement=_TYPE_REPLACEMENT,
        ),
    ),
)
