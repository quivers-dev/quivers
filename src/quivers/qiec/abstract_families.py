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
  has no list of elements or cardinality. Whether they are finitely many is
  what its signature states: ``family X : FinSet`` is matched by finite
  types alone, so ``X`` is an abstract axis, of a size known only where a
  module is given, while ``family X : Type`` states no such thing and is no
  axis. The representative records which was stated.

This module is the one place that recognizes the representative.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.types import (
    EqualityType,
    FunctionType,
    RecordType,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    TypeVariable,
    VariantType,
    is_type,
)

ABSTRACT_CONSTRUCTOR = "#abstract"
"""The suffix that turns a family's name into its representative's name."""

FINITE_CONSTRUCTOR = "#finite"
"""The suffix of the representative of a family stated to be finite."""


def representative_name(family: str, *, finite: bool = False) -> str:
    """The name of the representative of a family a module hides.

    Parameters
    ----------
    family : str
        The family's declared name.
    finite : bool
        Whether its signature states that its values are finitely many.

    Returns
    -------
    str
        The generated constructor's name.
    """
    return family + (FINITE_CONSTRUCTOR if finite else ABSTRACT_CONSTRUCTOR)


def _representative_id(family: FamilyDecl, *, finite: bool) -> ConstructorId:
    """The identity a representative of a family has.

    A declared constructor's identity derives from its family's identity
    and its name, and the representative's does too.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    finite : bool
        Whether the representative records a family stated to be finite.

    Returns
    -------
    ConstructorId
        The identity of the constructor named `representative_name` of
        the family's name.
    """
    return ConstructorId.declared(
        family.id, representative_name(family.name, finite=finite)
    )


def representative(family: FamilyDecl) -> ConstructorId | None:
    """The constructor that stands for the values a module hides.

    Parameters
    ----------
    family : FamilyDecl
        The family.

    Returns
    -------
    ConstructorId | None
        The identity of the family's representative, or None when every
        constructor is one the source names.
    """
    for finite in (False, True):
        identity = _representative_id(family, finite=finite)
        if identity in family.constructors:
            return identity
    return None


def hides_constructors(family: FamilyDecl) -> bool:
    """Whether a declared family stands for a type a module hides.

    Parameters
    ----------
    family : FamilyDecl
        The family.

    Returns
    -------
    bool
        True when one of the family's constructors is its representative.
    """
    return representative(family) is not None


def stated_finite(family: FamilyDecl) -> bool:
    """Whether a hidden family's signature states that its values are finite.

    Parameters
    ----------
    family : FamilyDecl
        The family.

    Returns
    -------
    bool
        True for the family of an item ``family T : FinSet``, whose
        matching modules each give a finite type.
    """
    return _representative_id(family, finite=True) in family.constructors


def enumerable(family: FamilyDecl) -> bool:
    """Whether a family's clients know its constructors, all of them.

    Parameters
    ----------
    family : FamilyDecl
        The family.

    Returns
    -------
    bool
        True for a closed family with no representative, whose constructor
        list a client may enumerate.
    """
    return family.closed and not hides_constructors(family)


def _hidden(families: Iterable[FamilyDecl]) -> frozenset[TypeConstructorRef]:
    """The type constructors of the families a module hides.

    Parameters
    ----------
    families : Iterable[FamilyDecl]
        The declared families.

    Returns
    -------
    frozenset[TypeConstructorRef]
        The type constructor of each one that `hides_constructors`.
    """
    return frozenset(
        family.type_constructor for family in families if hides_constructors(family)
    )


def _parts(type_: TypeExpr) -> tuple[TypeExpr, ...]:
    """The types a type is built from, in order.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    tuple[TypeExpr, ...]
        The type arguments of an application, the parameter and result of
        a function, the sides of an equality that are types, or the field
        types of a record or variant row; nothing for a variable.
    """
    if isinstance(type_, TypeApplication):
        return tuple(argument for argument in type_.arguments if is_type(argument))
    if isinstance(type_, FunctionType):
        return (type_.parameter, type_.result)
    if isinstance(type_, EqualityType):
        return tuple(side for side in (type_.left, type_.right) if is_type(side))
    if isinstance(type_, RecordType | VariantType):
        return tuple(field.type for field in type_.row.fields)
    return ()


def _differences(
    expected: TypeExpr, actual: TypeExpr
) -> Iterator[tuple[TypeExpr, TypeExpr]]:
    """The outermost positions at which two types differ.

    Two types of one shape (the same constructor, the same kind of type,
    the same row labels) differ where their parts differ; two of different
    shapes differ as wholes.

    Parameters
    ----------
    expected : TypeExpr
        The type a position requires.
    actual : TypeExpr
        The type it was given.

    Yields
    ------
    tuple[TypeExpr, TypeExpr]
        Each pair of differing subterms, the required one first.
    """
    if expected == actual:
        return
    same_shape = (
        type(expected) is type(actual)
        and not isinstance(expected, TypeVariable)
        and (
            not isinstance(expected, TypeApplication)
            or (
                isinstance(actual, TypeApplication)
                and expected.constructor == actual.constructor
            )
        )
        and (
            not isinstance(expected, RecordType | VariantType)
            or (
                isinstance(actual, RecordType | VariantType)
                and tuple(field.label for field in expected.row.fields)
                == tuple(field.label for field in actual.row.fields)
            )
        )
    )
    parts = (_parts(expected), _parts(actual))
    if not same_shape or len(parts[0]) != len(parts[1]):
        yield expected, actual
        return
    for required, given in zip(*parts, strict=True):
        yield from _differences(required, given)


def _mentions(type_: TypeExpr, hidden: frozenset[TypeConstructorRef]) -> bool:
    """Whether a type is, or is built from, a family a module hides.

    Parameters
    ----------
    type_ : TypeExpr
        A type.
    hidden : frozenset[TypeConstructorRef]
        The type constructors of the hidden families.

    Returns
    -------
    bool
        True when the type or one of its parts applies one of them.
    """
    if isinstance(type_, TypeApplication) and type_.constructor in hidden:
        return True
    return any(_mentions(part, hidden) for part in _parts(type_))


def concrete_use(
    families: Iterable[FamilyDecl],
    *,
    expected: TypeExpr | None = None,
    actual: TypeExpr | None = None,
    operand: TypeExpr | None = None,
) -> bool:
    """Whether a refusal uses a hidden family where a concrete type is required.

    Generic code knows of a hidden family only what its module declares,
    so a refusal is a use of the family as a concrete type exactly when it
    relates the family to a type it is not known to be. For a rejected type
    this is a position, the outermost at which the required and the given
    type differ, where one of them is a hidden family and the other is not
    a hidden family: generic code assumed the family to be the other type.
    Two hidden families at that position are two abstractions, which no
    assumption about either one relates. For a refusal of an operand, whose
    position requires its values or operations to be known (an operator
    defined at some types only, a pattern naming a constructor), it is an
    operand that is or is built from a hidden family. A refusal with no
    types, such as a case that misses the family's unnamed values, uses
    the family as what it is and is no such use.

    Parameters
    ----------
    families : Iterable[FamilyDecl]
        The families of the program refused.
    expected : TypeExpr or None
        For a rejected type, the type the position requires.
    actual : TypeExpr or None
        For a rejected type, the type the position was given.
    operand : TypeExpr or None
        For a rejected operand, its type.

    Returns
    -------
    bool
        Whether the refusal uses a hidden family as a concrete type.
    """
    hidden = _hidden(families)
    if not hidden:
        return False
    if operand is not None and _mentions(operand, hidden):
        return True
    if expected is None or actual is None:
        return False
    return any(
        (isinstance(required, TypeApplication) and required.constructor in hidden)
        != (isinstance(given, TypeApplication) and given.constructor in hidden)
        for required, given in _differences(expected, actual)
    )


__all__ = [
    "ABSTRACT_CONSTRUCTOR",
    "concrete_use",
    "enumerable",
    "hides_constructors",
    "representative",
    "representative_name",
    "stated_finite",
]
