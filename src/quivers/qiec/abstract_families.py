"""Families that stand for a type a module hides from its clients.

A functor's parameter, or a module sealed by a signature, may declare a
family abstractly (``family X : Type``), or declare some of its
constructors and leave the rest unknown (the items of a deduction that a
signature extends). Generic code is checked once against such a family,
so the program that checks it declares the family with one more
constructor than the source names: a generated constructor, spelled with a
character no source can write, that stands for every constructor no client
can know. This is its *representative*.

Two questions about a family have different answers for a family with a
representative, so the kernel asks them separately.

- **Coverage.** The declared constructors, the representative among them,
  are exhaustive: every value of the hidden type is one of the known
  constructors or one of the unknown ones. A case covers the family
  exactly when it covers the representative, which only a wildcard or a
  variable arm can do, since no source names it.
- **Enumeration.** The family's values are not known to its clients, so it
  is not a finite type they can enumerate: as a tensor axis it is an
  abstract axis, which no realization is known to differ from, and it has
  no list of elements or cardinality.

This module is the one place that recognizes the representative.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId

ABSTRACT_CONSTRUCTOR = "#abstract"
"""The suffix that turns a family's name into its representative's name."""


def representative_name(family: str) -> str:
    """The name of the representative of a family a module hides.

    Parameters
    ----------
    family : str
        The family's declared name.

    Returns
    -------
    str
        The generated constructor's name.
    """
    return family + ABSTRACT_CONSTRUCTOR


def is_representative(family: str, constructor: str) -> bool:
    """Whether a constructor is the representative of a family.

    Parameters
    ----------
    family : str
        The family's declared name.
    constructor : str
        A constructor's declared name.

    Returns
    -------
    bool
        True when the constructor stands for the family's unknown
        constructors.
    """
    return constructor == representative_name(family)


def names_hidden_constructors(family: str, constructors: Iterable[str]) -> bool:
    """Whether a family's declared constructor names include its representative.

    Parameters
    ----------
    family : str
        The family's declared name.
    constructors : Iterable[str]
        The names of the constructors declared for it, or of every
        constructor in scope.

    Returns
    -------
    bool
        True for a family a module hides.
    """
    return any(is_representative(family, name) for name in constructors)


def hides_constructors(
    family: FamilyDecl, constructors: Mapping[ConstructorId, ConstructorDecl]
) -> bool:
    """Whether a declared family stands for a type a module hides.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    constructors : Mapping[ConstructorId, ConstructorDecl]
        The declared constructors, by identity.

    Returns
    -------
    bool
        True when one of the family's constructors is its representative.

    Raises
    ------
    KeyError
        If a constructor the family lists is not declared.
    """
    return any(
        is_representative(family.name, constructors[identity].name)
        for identity in family.constructors
    )


def enumerable(
    family: FamilyDecl, constructors: Mapping[ConstructorId, ConstructorDecl]
) -> bool:
    """Whether a family's clients know its constructors, all of them.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    constructors : Mapping[ConstructorId, ConstructorDecl]
        The declared constructors, by identity.

    Returns
    -------
    bool
        True for a closed family with no representative, whose constructor
        list a client may enumerate.
    """
    return family.closed and not hides_constructors(family, constructors)


__all__ = [
    "ABSTRACT_CONSTRUCTOR",
    "enumerable",
    "hides_constructors",
    "is_representative",
    "names_hidden_constructors",
    "representative_name",
]
