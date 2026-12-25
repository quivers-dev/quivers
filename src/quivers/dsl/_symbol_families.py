"""Enumerated objects and finite index sorts as finite types.

``object Sigma : {a, i, "tʃ"}`` declares an alphabet. Where a module uses
``Sigma`` as a type, or names one of its symbols as ``Sigma.a``, the
object is also the closed family ``Sigma`` with one constructor without
fields per symbol, in declared order, so ``Real[Sigma]`` is a tensor with
one entry per symbol and ``t[Sigma.a]`` selects one. The family is
declared only where it is used, so a module that never uses an alphabet
as a type checks to the same module as before. An object declared as
another (``object V : Sigma``) is the same type as the enumerated object
it names.

An index sort whose constructors take no arguments, ``index Dir = Fwd |
Bwd``, is a finite set by the same rule: in a type position ``Dir`` is the
closed family of its constructors, in declared order, as if declared
``family Dir : Type = Fwd | Bwd``: a value ``Fwd``, or ``Dir.Fwd``. The
constructor ``Fwd`` of the sort, a static index term, and the value
``Fwd`` are one element in two phases: the same name, the same position
in declared order. A sort is structural, so the family's identity is derived from the
sort, and every module that sees the sort sees one type of its elements.
An object declared as the sort (``object X : Dir``) is that type.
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
from quivers.qiec.index_sort_types import finite_index_sort, index_sort_family
from quivers.qiec.kinds import UserIndexSort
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


def object_alias_target(statements: Iterable[Statement], name: str) -> str:
    """The name an object declared as another finally names.

    Parameters
    ----------
    statements : Iterable[Statement]
        The module's statements.
    name : str
        A name in a type position.

    Returns
    -------
    str
        The last name of the chain of objects declared as another
        (``object X : Y``, ``object Y : Dir``), which is ``name`` itself
        when it is no such object.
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
        if not (isinstance(init, TypeFromExpr) and isinstance(init.expr, TypeName)):
            return name
        name = init.expr.name
    return name


def index_sort_named(elaborator: _Elaborator, name: str) -> UserIndexSort | None:
    """The index sort a name denotes, through objects declared as it.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        A name in a type position.

    Returns
    -------
    UserIndexSort or None
        The sort, or None when the name, read through declared aliases,
        names no index sort, or names an object declared otherwise.
    """
    target = object_alias_target(elaborator.statements, name)
    declares_object = any(
        isinstance(statement, ObjectDecl) and target in statement.names
        for statement in elaborator.statements
    )
    if declares_object:
        return None
    return elaborator.index_sorts.get(target)


def declare_index_sort_family(
    elaborator: _Elaborator, sort: UserIndexSort
) -> FamilyDecl | None:
    """Declare, once, the family of a finite index sort's elements.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    sort : UserIndexSort
        A finite index sort.

    Returns
    -------
    FamilyDecl or None
        The family, or None when the module declares a family of the
        sort's name itself, which the name then denotes in a type
        position.
    """
    built = index_sort_family(sort)
    declared = elaborator.families.get(sort.name)
    if declared is not None:
        return declared if declared.id == built.family.id else None
    elaborator.families[sort.name] = built.family
    if built.family.id not in elaborator.registry.families:
        elaborator.registry.register_family(built.family)
    for constructor in built.constructors:
        # a constructor whose name another declaration holds is known, as
        # a family constructor is, by its family's name and its own
        key = constructor.name
        if key in elaborator.constructors:
            key = quoted_member_name(sort.name, constructor.name)
        elaborator.constructors[key] = constructor
        if constructor.id not in elaborator.registry.constructors:
            elaborator.registry.register_constructor(constructor)
    return built.family


def declare_index_constructor_families(elaborator: _Elaborator, name: str) -> None:
    """Declare the family of every finite index sort with a constructor of a name.

    A constructor written as a value is a use of its sort as a type, so
    the family of the sort's elements is declared where a value names one
    of its constructors, as where a type names the sort.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        A bare name in a value position.
    """
    for sort in tuple(elaborator.index_sorts.values()):
        if finite_index_sort(sort) and name in sort.constructors:
            declare_index_sort_family(elaborator, sort)


def symbol_family(elaborator: _Elaborator, name: str) -> FamilyDecl | None:
    """Declare, once, the family of the finite set of symbols a name denotes.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        A name in a type position, or the family part of ``Sigma.a``: an
        enumerated object, a finite index sort, or an object declared as
        either.

    Returns
    -------
    FamilyDecl or None
        The family, or None when the name denotes neither.

    Raises
    ------
    QiecDiagnosticError
        If the object repeats a symbol, or a constructor name it generates
        is already declared.
    """
    root = enumerated_object(elaborator, name)
    if root is None:
        sort = index_sort_named(elaborator, name)
        if sort is None or not finite_index_sort(sort):
            return None
        return declare_index_sort_family(elaborator, sort)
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
            code="qiec-duplicate",
        )
    family_id = FamilyId.owned(elaborator.source.module_name, root, "family", root)
    constructors = tuple(
        ConstructorDecl(
            id=ConstructorId.declared(family_id, symbol),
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
                code="qiec-duplicate",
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


def finite_element_type(elaborator: _Elaborator, name: str) -> TypeApplication | None:
    """The type of the elements of the finite set of symbols a name denotes.

    This is El(X) for a finite name X: the type X denotes in a type
    position, whose elements a binder, a program input, or a class draw
    ranging over X holds.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        An enumerated object, a finite index sort, or an object declared
        as either.

    Returns
    -------
    TypeApplication or None
        The closed family of its symbols, or None when the name denotes
        neither.

    Raises
    ------
    QiecDiagnosticError
        If the object repeats a symbol, or a constructor name it generates
        is already declared.
    """
    family = symbol_family(elaborator, name)
    if family is None:
        return None
    return TypeApplication(constructor=family.type_constructor)


def infinite_index_sort(elaborator: _Elaborator, name: str) -> str | None:
    """Explain a type name that denotes an index sort with no finite elements.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        A name in a type position.

    Returns
    -------
    str or None
        The refusal, or None when the name denotes no index sort or a
        finite one.
    """
    sort = index_sort_named(elaborator, name)
    if sort is None or finite_index_sort(sort):
        return None
    taking = next(
        constructor
        for constructor, arity in zip(sort.constructors, sort.arities, strict=True)
        if arity
    )
    return (
        f"the index sort {sort.name} is recursive: its constructor {taking} takes "
        f"an argument of {sort.name}, so {sort.name} is not finite and has no "
        f"value type; {sort.name} indexes a family as a static argument"
    )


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
        sort = index_sort_named(elaborator, parts[0])
        if sort is None or not finite_index_sort(sort):
            return None
        constructors = ", ".join(sort.constructors)
        return (
            f"{name} names no constructor of the index sort {sort.name!r}, whose "
            f"constructors are {{{constructors}}}"
        )
    statements = elaborator.source.syntax.statements
    if enumerated_root(statements, root) is None:
        return f"{name} names a symbol of an abstract alphabet {root!r}"
    symbols = ", ".join(enumerated_symbols(statements, root))
    return f"{name} names no symbol of object {root!r}, whose symbols are {{{symbols}}}"


def expected_symbol(
    elaborator: _Elaborator, name: str, expected: TypeExpr | None
) -> ConstructorDecl | None:
    """The symbol a bare name denotes where a finite set of symbols is expected.

    Where a value of an enumerated object ``Component`` is expected, as on
    the other side of ``==`` from a binder over ``Component`` or as an index
    of a ``Component`` axis, its symbol ``early`` may be written bare as
    well as ``Component.early``; so may a finite index sort's constructor
    where a value of the sort's type is expected.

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
        enumerated object or finite index sort with a symbol of that name.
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
    if family is None or symbol_family(elaborator, family.name) != family:
        return None
    spellings = {name, quoted_member_name(family.name, name)}
    return next(
        (
            constructor
            for constructor in elaborator.constructors.values()
            if constructor.family == family.id and constructor.name in spellings
        ),
        None,
    )


__all__ = [
    "declare_index_constructor_families",
    "declare_index_sort_family",
    "enumerated_object",
    "enumerated_root",
    "enumerated_symbols",
    "expected_symbol",
    "finite_element_type",
    "index_sort_named",
    "infinite_index_sort",
    "object_alias_target",
    "symbol_family",
    "unknown_symbol",
]
