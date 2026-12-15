"""Enumerated objects as finite types.

``object Sigma : {a, i, "tʃ"}`` declares an alphabet. Where a module uses
``Sigma`` as a type, or names one of its symbols as ``Sigma.a``, the
object is also the closed family ``Sigma`` with one constructor without
fields per symbol, in declared order, so ``Real[Sigma]`` is a tensor with
one entry per symbol and ``t[Sigma.a]`` selects one. The family is
declared only where it is used, so a module that never uses an alphabet
as a type checks to the same module as before. An object declared as
another (``object V : Sigma``) is the same type as the enumerated object
it names.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

from quivers.dsl.ast_nodes import Statement
from quivers.dsl.ast_nodes.declarations import (
    ObjectDecl,
    TypeAbstractAlphabet,
    TypeEnumSet,
    TypeFromExpr,
)
from quivers.dsl.ast_nodes.objects import TypeName
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.names import quoted_member_name, split_member
from quivers.qiec.types import TypeApplication, TypeExpr

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


def enumerated_root(
    statements: Iterable[Statement], name: str, *, include_abstract: bool = False
) -> str | None:
    """Find the enumerated object a name denotes among a module's statements.

    Parameters
    ----------
    statements : Iterable[Statement]
        The module's statements.
    name : str
        A name in a type position, or the owner of a symbol reference.
    include_abstract : bool
        Whether an alphabet specified by a signature also has a root.

    Returns
    -------
    str or None
        The name of the enumerated object, through declared aliases
        (``object V : Sigma``), or None when the name is not an object of
        the statements or names one that is not enumerated.
    """
    objects = {
        declared: statement
        for statement in statements
        if isinstance(statement, ObjectDecl)
        for declared in statement.names
    }
    visited: set[str] = set()
    while name in objects and name not in visited:
        visited.add(name)
        init = objects[name].init
        if isinstance(init, TypeEnumSet) or (
            include_abstract and isinstance(init, TypeAbstractAlphabet)
        ):
            return name
        if not (isinstance(init, TypeFromExpr) and isinstance(init.expr, TypeName)):
            return None
        name = init.expr.name
    return None


def enumerated_symbols(statements: Iterable[Statement], root: str) -> tuple[str, ...]:
    """The symbols of an enumerated object, in declared order.

    Parameters
    ----------
    statements : Iterable[Statement]
        The module's statements.
    root : str
        An enumerated object of the statements.

    Returns
    -------
    tuple of str
        Its symbols.

    Raises
    ------
    KeyError
        If no statement declares ``root`` as an enumerated object.
    """
    for statement in statements:
        if (
            isinstance(statement, ObjectDecl)
            and root in statement.names
            and isinstance(statement.init, TypeEnumSet)
        ):
            return statement.init.elements
    raise KeyError(root)


def enumerated_object(elaborator: _Elaborator, name: str) -> str | None:
    """Find the enumerated object a name denotes, through declared aliases.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        A name in a type position.

    Returns
    -------
    str or None
        The name of the enumerated object, or None when the name is not
        an object of the module or names one that is not enumerated.
    """
    roots = elaborator._enumerated_roots
    if name not in roots:
        roots[name] = enumerated_root(
            elaborator.statements, name, include_abstract=True
        )
    return roots[name]


def symbol_family(elaborator: _Elaborator, name: str) -> FamilyDecl | None:
    """Declare, once, the family of the enumerated object a name denotes.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        A name in a type position, or the family part of ``Sigma.a``.

    Returns
    -------
    FamilyDecl or None
        The family, or None when the name is not an enumerated object or a
        declared alias of one.

    Raises
    ------
    QiecDiagnosticError
        If the object repeats a symbol, or a constructor name it generates
        is already declared.
    """
    root = enumerated_object(elaborator, name)
    if root is None:
        return None
    declared = elaborator.families.get(root)
    if declared is not None:
        return declared
    statement = next(
        item
        for item in elaborator.source.syntax.statements
        if isinstance(item, ObjectDecl) and root in item.names
    )
    init = statement.init
    concrete = isinstance(init, TypeEnumSet)
    symbols = cast(tuple[str, ...], init.elements) if concrete else ()
    if len(set(symbols)) != len(symbols):
        repeated = next(item for item in symbols if symbols.count(item) > 1)
        elaborator._fail(
            statement,
            f"object {root!r} repeats the symbol {repeated!r}, so it is not a type",
            code="qiec-kind",
        )
    family_id = FamilyId.derive(elaborator.source.module_name, "family", root)
    constructors = tuple(
        ConstructorDecl(
            id=ConstructorId.derive(family_id, "constructor", symbol),
            family=family_id,
            name=quoted_member_name(root, symbol),
            telescope=(),
            fields=(),
            result_indices=(),
        )
        for symbol in symbols
    )
    for constructor in constructors:
        if constructor.name in elaborator.constructors:
            elaborator._fail(
                statement,
                f"the symbol constructor {constructor.name!r} of object {root!r} "
                "conflicts with a declaration",
                code="qiec-kind",
            )
    family = FamilyDecl(
        id=family_id,
        name=root,
        parameters=(),
        indices=(),
        constructors=tuple(item.id for item in constructors),
        closed=concrete,
    )
    elaborator.families[root] = family
    elaborator.registry.register_family(family)
    for constructor in constructors:
        elaborator.constructors[constructor.name] = constructor
        elaborator.registry.register_constructor(constructor)
    return family


def unknown_symbol(elaborator: _Elaborator, name: str) -> str | None:
    """Explain a member name of an enumerated object that names no symbol.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        A name that resolves to nothing, such as ``Sigma.zz``.

    Returns
    -------
    str or None
        The refusal, naming the object and its symbols, or None when the
        name is not a member of an enumerated object.
    """
    parts = split_member(name)
    if parts is None:
        return None
    root = enumerated_object(elaborator, parts[0])
    if root is None:
        return None
    statements = elaborator.source.syntax.statements
    if enumerated_root(statements, root) is None:
        return f"{name} names a symbol of an abstract alphabet {root!r}"
    symbols = ", ".join(enumerated_symbols(statements, root))
    return f"{name} names no symbol of object {root!r}, whose symbols are {{{symbols}}}"


def expected_symbol(
    elaborator: _Elaborator, name: str, expected: TypeExpr | None
) -> ConstructorDecl | None:
    """The symbol a bare name denotes where an enumerated object's type is expected.

    Where a value of an enumerated object ``Component`` is expected, as on
    the other side of ``==`` from a binder over ``Component`` or as an index
    of a ``Component`` axis, its symbol ``early`` may be written bare as
    well as ``Component.early``.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        A name that denotes no local, constructor, or synonym.
    expected : TypeExpr or None
        The type the context expects.

    Returns
    -------
    ConstructorDecl or None
        The symbol's constructor, or None when the expected type is not an
        enumerated object with a symbol of that name.
    """
    if not isinstance(expected, TypeApplication) or split_member(name) is not None:
        return None
    family = next(
        (
            family
            for family in elaborator.families.values()
            if family.type_constructor.id == expected.constructor.id
        ),
        None,
    )
    if family is None or enumerated_object(elaborator, family.name) is None:
        return None
    spelled = quoted_member_name(family.name, name)
    constructor = elaborator.constructors.get(spelled)
    if constructor is None or constructor.family != family.id:
        return None
    return constructor


__all__ = [
    "enumerated_object",
    "enumerated_root",
    "enumerated_symbols",
    "expected_symbol",
    "symbol_family",
    "unknown_symbol",
]
