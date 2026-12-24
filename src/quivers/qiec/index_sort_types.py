"""The type of a finite index sort's elements.

An index sort whose constructors take no arguments, ``index Dir = Fwd |
Bwd``, is a finite set. In a type position it denotes the closed family of
its constructors, in declared order, as ``family Dir : Type = Fwd | Bwd``
would declare it. The family is determined by the sort alone: a sort is
structural, its name and constructors its identity, so the family's
identity is derived from them, and one sort has one type of elements in
every module that sees it. The sort's constructor ``Fwd``, a static index
term, and the family's constructor ``Fwd``, a value, are one element in two
phases: the same name and the same position in declared order.
"""

from __future__ import annotations

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.kinds import UserIndexSort


def finite_index_sort(sort: UserIndexSort) -> bool:
    """Whether an index sort is a finite set.

    Every argument of an index constructor is of the sort itself, so a
    sort is finite exactly when none of its constructors takes one.

    Parameters
    ----------
    sort : UserIndexSort
        The sort.

    Returns
    -------
    bool
        True when every constructor is nullary.
    """
    return not any(sort.arities)


class IndexSortFamily(QiecModel):
    """The closed family of a finite index sort's elements.

    Parameters
    ----------
    family : FamilyDecl
        The family, named as the sort, its identity derived from the sort.
    constructors : tuple[ConstructorDecl, ...]
        One constructor without fields per constructor of the sort, in
        declared order, named as the sort names it.
    """

    family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: tuple[ConstructorDecl, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


def index_sort_family(sort: UserIndexSort) -> IndexSortFamily:
    """The type of a finite index sort's elements, as a closed family.

    The family is determined by the sort alone: a sort is structural (its
    name and constructors are its identity), so the family's identity is
    derived from them and one sort has one type of elements in every
    module.

    Parameters
    ----------
    sort : UserIndexSort
        A finite index sort.

    Returns
    -------
    IndexSortFamily
        The family and its constructors.

    Raises
    ------
    ValueError
        If a constructor of the sort takes arguments.
    """
    if not finite_index_sort(sort):
        raise ValueError(f"the index sort {sort.name!r} is not finite")
    family_id = FamilyId.derive("index sort", sort.name, sort.constructors)
    constructors = tuple(
        ConstructorDecl(
            id=ConstructorId.derive(family_id, "constructor", name),
            family=family_id,
            name=name,
            telescope=(),
            fields=(),
            result_indices=(),
        )
        for name in sort.constructors
    )
    family = FamilyDecl(
        id=family_id,
        name=sort.name,
        parameters=(),
        indices=(),
        constructors=tuple(item.id for item in constructors),
        closed=True,
    )
    return IndexSortFamily(family=family, constructors=constructors)


def index_sort_families(
    sorts: tuple[UserIndexSort, ...],
) -> tuple[IndexSortFamily, ...]:
    """The families of the finite ones among some index sorts.

    Parameters
    ----------
    sorts : tuple[UserIndexSort, ...]
        Index sorts, such as a module's.

    Returns
    -------
    tuple[IndexSortFamily, ...]
        The family of each finite sort, in the order given.
    """
    return tuple(index_sort_family(sort) for sort in sorts if finite_index_sort(sort))


__all__ = [
    "IndexSortFamily",
    "finite_index_sort",
    "index_sort_families",
    "index_sort_family",
]
