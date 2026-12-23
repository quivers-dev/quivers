"""A deduction's fact list provides its fold; a derived one is removed.

The grammar is unchanged. A deduction's weighted fact list has the fold
``D.WeightedItems.fold[R](algebra0, algebra1, xs) : R`` in the working
compiler, the fold ``deriving (Fold)`` gives a declared list, with the same
name, type parameters, algebras and result. At v0.96.0 the list had no
fold, and a file wanting one derived it, ``deriving (Fold) for
D.WeightedItems``. The working compiler refuses a declaration of the fold's
name once the fold is used, since the deduction declares it.

Removing the derivation is exact: every call of ``D.WeightedItems.fold``
then reaches the provided fold, which computes what the derived one did.
The hop deletes a ``deriving`` declaration whose only class is ``Fold``,
and deletes ``Fold`` from a list of several classes, for the fact list of
a deduction the file declares. A ``Fold`` with static arguments or ``via``
computations is refused, since the provided fold takes none. A fact list of
a deduction declared elsewhere is left to the checker. A search of the
repository corpus, its fenced documentation blocks and test sources, and
the package workspaces found no derivation for a fact list.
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
    replace_span,
)
from quivers.cli.migrations.v0_96_0_to_v0_97_0._deductions import FileDeductions

__all__: list[str] = []

_FACT_LIST = ".WeightedItems"
"""The member path of a deduction's fact list."""

_REPLACEMENT = (
    "calls of the provided fold `D.WeightedItems.fold[R](algebra0, algebra1, "
    "xs)` with no derivation"
)


def _remove_fact_list_fold(view: SchemaView, vid: str) -> list[Edit]:
    """Remove ``Fold`` from a derivation for a deduction's fact list.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``deriving_decl``.

    Returns
    -------
    list[Edit]
        The deletion, or nothing when the declaration derives no fold for
        the fact list of a deduction the file declares.

    Raises
    ------
    MigrationError
        If the ``Fold`` class carries static arguments or computations.
    """
    family = view.field(vid, "family")
    clause = view.field(vid, "clause")
    if family is None or clause is None:
        return []
    path = view.text(family)
    if not path.endswith(_FACT_LIST):
        return []
    if path[: -len(_FACT_LIST)] not in FileDeductions(view).deductions:
        return []
    classes = view.fields(clause, "classes")
    folds = [
        index
        for index, item in enumerate(classes)
        if (name := view.field(item, "name")) is not None and view.text(name) == "Fold"
    ]
    if not folds:
        return []
    index = folds[0]
    fold = classes[index]
    if len(view.outgoing_vids(fold)) > 1:
        raise refusal(
            view,
            view.span(fold)[0],
            f"the fold derived for {path!r} takes arguments the fold the "
            "deduction provides does not",
            _REPLACEMENT,
        )
    if len(classes) == 1:
        return [replace_span(view, vid, "")]
    if index == 0:
        start, end = view.span(fold)[0], view.span(classes[1])[0]
    else:
        start, end = view.span(classes[index - 1])[1], view.span(fold)[1]
    return [Edit(start=start, end=end, replacement="")]


_DEDUCTION = b"""import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    rule r : need |- done

"""

FEATURE = Feature(
    name="weighted_items_fold",
    vertex_collectors={"deriving_decl": _remove_fact_list_fold},
    probes=(
        IdentityProbe(
            name="derivation-for-another-family",
            source=_DEDUCTION
            + b"""family Shape : Type
    constructor Dot : Shape

deriving (Eq, Fold) for Shape
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="only-class",
            source=_DEDUCTION
            + b"""deriving (Fold) for G.WeightedItems

define size(xs : G.WeightedItems) : Int !{} =
    return 0
""",
            expected=_DEDUCTION
            + b"""
define size(xs : G.WeightedItems) : Int !{} =
    return 0
""",
        ),
        RewriteExample(
            name="last-of-several",
            source=_DEDUCTION + b"deriving (Eq, Fold) for G.WeightedItems\n",
            expected=_DEDUCTION + b"deriving (Eq) for G.WeightedItems\n",
        ),
        RewriteExample(
            name="first-of-several",
            source=_DEDUCTION + b"deriving (Fold, Eq) for G.WeightedItems\n",
            expected=_DEDUCTION + b"deriving (Eq) for G.WeightedItems\n",
        ),
    ),
    cuts=(
        Cut(
            name="fold-with-arguments",
            source=_DEDUCTION + b"deriving (Fold[Int]) for G.WeightedItems\n",
            line=9,
            column=11,
            replacement=_REPLACEMENT,
        ),
    ),
)
