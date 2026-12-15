"""Static variables of QIEC types, and abstracting them into binders."""

from __future__ import annotations

from quivers.qiec.kinds import (
    EffectBinder,
    IndexBinder,
    TelescopeBinder,
    TypeBinder,
)
from quivers.qiec.identifiers import StaticVariableId
from quivers.qiec.substitution import StaticSubstitution, substitute_type
from quivers.qiec.types import (
    EffectRef,
    EffectVariable,
    EqualityType,
    FunctionType,
    IndexConstructor,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    RecordType,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
)


type StaticVariable = TypeVariable | IndexVariable | EffectVariable
"""A static variable: a rigid skolem or a telescope binder's variable."""


def free_statics(term: StaticArgument) -> tuple[StaticVariable, ...]:
    """The static variables a term mentions, in order of first occurrence.

    Parameters
    ----------
    term : StaticArgument
        The term.

    Returns
    -------
    tuple[StaticVariable, ...]
        Each variable once.
    """
    found: list[StaticVariable] = []
    _collect(term, found)
    return tuple(dict.fromkeys(found))


def _collect(term: StaticArgument, found: list[StaticVariable]) -> None:
    """Accumulate the static variables of a term.

    Parameters
    ----------
    term : StaticArgument
        The term.
    found : list[StaticVariable]
        The variables found so far, extended in place.
    """
    if isinstance(term, TypeVariable | IndexVariable | EffectVariable):
        found.append(term)
        return
    children: tuple[StaticArgument, ...] = ()
    if isinstance(term, TypeApplication | EffectRef):
        children = tuple(term.arguments)
    elif isinstance(term, FunctionType):
        children = (term.parameter, term.result)
    elif isinstance(term, RecordType | VariantType):
        children = (term.row,)
    elif isinstance(term, TypeRow):
        children = tuple(field.type for field in term.fields)
        if term.tail is not None:
            children = (*children, term.tail)
    elif isinstance(term, EqualityType):
        children = (term.left, term.right)
    elif isinstance(term, IndexConstructor):
        children = tuple(term.arguments)
    elif isinstance(term, IndexSum):
        children = tuple(term.terms)
    elif isinstance(term, IndexProduct):
        children = tuple(term.factors)
    elif isinstance(term, ShapeIndex):
        children = tuple(term.dimensions)
    for child in children:
        _collect(child, found)


def binder_for(variable: StaticVariable, name: str) -> TelescopeBinder:
    """A binder ranging over what a variable ranges over.

    Parameters
    ----------
    variable : StaticVariable
        The variable.
    name : str
        The binder's name.

    Returns
    -------
    TelescopeBinder
        A type binder of the variable's kind, an index binder of its sort,
        or an effect binder.
    """
    if isinstance(variable, TypeVariable):
        return TypeBinder(name=name, kind=variable.kind)
    if isinstance(variable, IndexVariable):
        return IndexBinder(name=name, sort=variable.sort)
    return EffectBinder(name=name)


def variable_for(binder: TelescopeBinder) -> StaticVariable:
    """The variable a binder introduces, by name.

    Parameters
    ----------
    binder : TelescopeBinder
        The binder.

    Returns
    -------
    StaticVariable
        A variable with no identity, which substitution reaches by name.
    """
    if isinstance(binder, TypeBinder):
        return TypeVariable(name=binder.name, kind=binder.kind)
    if isinstance(binder, IndexBinder):
        return IndexVariable(name=binder.name, sort=binder.sort)
    return EffectVariable(name=binder.name)


def abstract(
    type_: TypeExpr,
    variables: tuple[StaticVariable, ...],
    names: tuple[str, ...],
) -> TypeExpr:
    """Replace variables in a type by variables of new names.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    variables : tuple[StaticVariable, ...]
        The variables to replace.
    names : tuple[str, ...]
        The name each becomes, a binder's name.

    Returns
    -------
    TypeExpr
        The type over the binders ``binder_for(variable, name)``, with rigid
        variables replaced by identity and the others by name.
    """
    types: list[tuple[str, TypeExpr]] = []
    indices: list[tuple[str, IndexTerm]] = []
    effects: list[tuple[str, EffectRef | EffectVariable]] = []
    rigid: list[tuple[StaticVariableId, StaticArgument]] = []
    for variable, name in zip(variables, names, strict=True):
        replacement: StaticVariable
        if isinstance(variable, TypeVariable):
            replacement = TypeVariable(name=name, kind=variable.kind)
            if variable.identity is None:
                types.append((variable.name, replacement))
        elif isinstance(variable, IndexVariable):
            replacement = IndexVariable(name=name, sort=variable.sort)
            if variable.identity is None:
                indices.append((variable.name, replacement))
        else:
            replacement = EffectVariable(name=name)
            if variable.identity is None:
                effects.append((variable.name, replacement))
        if variable.identity is not None:
            rigid.append((variable.identity, replacement))
    substitution = StaticSubstitution(
        types=tuple(types),
        indices=tuple(indices),
        effects=tuple(effects),
        rigid=tuple(rigid),
    )
    return substitute_type(type_, substitution)


__all__ = [
    "StaticVariable",
    "abstract",
    "binder_for",
    "free_statics",
    "variable_for",
]
