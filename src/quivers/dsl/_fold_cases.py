"""The constructor each parameter of a derived fold is the case of.

``M.fold(algebra0, ..., x)`` takes one function per constructor of every
family in ``M``'s recursive group, family by family in declaration order, and
so does the fold a deduction provides over its weighted facts. The parameters
are numbered, which tells a reader of a refusal nothing they wrote, so a
refused case is reported with its constructor.
"""

from __future__ import annotations

from quivers.dsl.bound_folds import FOLD_MEMBER
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ComputationId, FamilyId
from quivers.qiec.names import split_member
from quivers.qiec.types import (
    EqualityType,
    FunctionType,
    RecordType,
    StaticArgument,
    TypeApplication,
    VariantType,
)


def _mentioned(family: FamilyDecl, registry: KernelRegistry) -> set[FamilyId]:
    """The families the constructor fields of one family mention.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    registry : KernelRegistry
        The registry that holds its constructors.

    Returns
    -------
    set[FamilyId]
        The families, at any depth of a field's type.
    """
    found: set[FamilyId] = set()
    pending: list[StaticArgument] = [
        field.type
        for constructor in family.constructors
        for field in registry.constructors[constructor].fields
    ]
    while pending:
        current = pending.pop()
        if isinstance(current, TypeApplication):
            applied = registry.family_by_type_id(current.constructor.id)
            if applied is not None:
                found.add(applied.id)
            pending.extend(current.arguments)
        elif isinstance(current, FunctionType):
            pending.extend((current.parameter, current.result))
        elif isinstance(current, RecordType | VariantType):
            pending.extend(field.type for field in current.row.fields)
        elif isinstance(current, EqualityType):
            pending.extend((current.left, current.right))
    return found


def _reached(family: FamilyDecl, registry: KernelRegistry) -> set[FamilyId]:
    """The families the fields of one family reach.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    registry : KernelRegistry
        The registry that holds the families.

    Returns
    -------
    set[FamilyId]
        The family and every family its fields reach, transitively.
    """
    reached = {family.id}
    pending = [family]
    while pending:
        for mentioned in _mentioned(pending.pop(), registry) - reached:
            reached.add(mentioned)
            pending.append(registry.families[mentioned])
    return reached


def fold_case(
    callee: ComputationId, position: int, registry: KernelRegistry
) -> ConstructorDecl | None:
    """The constructor one parameter of a derived fold is the case of.

    Parameters
    ----------
    callee : ComputationId
        A computation.
    position : int
        A parameter's position, counted from zero.
    registry : KernelRegistry
        The registry that holds the computation and the program's families.

    Returns
    -------
    ConstructorDecl or None
        The constructor, or None when the computation is no family's fold or
        the parameter is the value folded.
    """
    signature = registry.computation(callee)
    parts = split_member(signature.name)
    if parts is None or parts[1] != FOLD_MEMBER:
        return None
    family = next(
        (item for item in registry.families.values() if item.name == parts[0]), None
    )
    if family is None:
        return None
    reached = _reached(family, registry)
    cases = tuple(
        registry.constructors[constructor]
        for item in registry.families.values()
        if item.id in reached and family.id in _reached(item, registry)
        for constructor in item.constructors
    )
    # A meta computation of the program may write a member of this name with
    # other parameters, which are then reported by their own names.
    if len(signature.parameters) != len(cases) + 1 or position >= len(cases):
        return None
    return cases[position]


__all__ = ["fold_case"]
