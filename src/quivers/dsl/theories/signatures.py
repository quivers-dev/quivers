"""The sorts and operations a theory declares, with dependent sorts.

A sort may take parameters typed by earlier sorts, ``Hom(a b : Ob)``, and
an operation's inputs may be named, ``(f : Hom(a, b))``, or implicit,
``{a b c : Ob}``, so that later sorts in its signature depend on them:
``comp : {a b c : Ob}, (f : Hom(a, b)), (g : Hom(b, c)) -> Hom(a, c)``.
The declarations are read into panproto's serialized sorts and
operations; a sort expression is a sort applied to as many terms as it
has parameters, each term built from names in scope and operations.
panproto typechecks the terms against the parameters' sorts when the
theory is composed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from quivers.dsl.ast_nodes import TheoryDecl, TheoryOperationDecl, TheorySortDecl
from quivers.dsl.theories.presentation import (
    LocalOperation,
    LocalPart,
    LocalSort,
    operation_entry,
    operations_of,
    sort_entry,
    sort_parameters,
)
from quivers.dsl.theories.values import TheoryError, TheoryValue
from quivers.gat.engine import Json
from quivers.structural.patterns import PatternSyntax


def _term(
    pattern: PatternSyntax,
    scope: Sequence[str],
    ops: Mapping[str, int],
    where: str,
) -> Json:
    """A term in a sort argument, serialized.

    Parameters
    ----------
    pattern : PatternSyntax
        The written term.
    scope : sequence of str
        The names in scope.
    ops : mapping of str to int
        Every operation and its number of explicit inputs.
    where : str
        The declaration, for refusals.

    Returns
    -------
    Json
        The term.

    Raises
    ------
    TheoryError
        If a name is neither in scope nor an operation, or an operation is
        applied to the wrong number of arguments.
    """
    if pattern.kind == "name":
        if pattern.name in scope:
            return {"Var": pattern.name}
        if ops.get(pattern.name) == 0:
            return {"App": {"op": pattern.name, "args": []}}
        raise TheoryError(
            f"{where}: {pattern.name!r} is neither a name in scope nor a constant",
            pattern.line,
            pattern.col,
        )
    if pattern.kind == "apply":
        arity = ops.get(pattern.name)
        if arity is None:
            raise TheoryError(
                f"{where}: {pattern.name!r} is not an operation",
                pattern.line,
                pattern.col,
            )
        if arity != len(pattern.args):
            raise TheoryError(
                f"{where}: {pattern.name!r} takes {arity} arguments, got "
                f"{len(pattern.args)}",
                pattern.line,
                pattern.col,
            )
        return {
            "App": {
                "op": pattern.name,
                "args": [_term(a, scope, ops, where) for a in pattern.args],
            }
        }
    raise TheoryError(
        f"{where}: a sort argument is a term of names and operations",
        pattern.line,
        pattern.col,
    )


def sort_expression(
    pattern: PatternSyntax,
    scope: Sequence[str],
    sorts: Mapping[str, int],
    ops: Mapping[str, int],
    where: str,
) -> Json:
    """A written sort, serialized as panproto's sort expression.

    Parameters
    ----------
    pattern : PatternSyntax
        ``S`` or ``S(t, ...)``.
    scope : sequence of str
        The names in scope, which its arguments may use.
    sorts : mapping of str to int
        Every sort known here and its number of parameters.
    ops : mapping of str to int
        Every operation and its number of explicit inputs.
    where : str
        The declaration, for refusals.

    Returns
    -------
    Json
        The sort's name, or ``{"name", "args"}``.

    Raises
    ------
    TheoryError
        If the head is not a sort, or is applied to a number of arguments
        other than its number of parameters.
    """
    if pattern.kind not in ("name", "apply") or pattern.name not in sorts:
        raise TheoryError(
            f"{where}: {pattern.name or pattern.kind!r} is not a sort of the theory "
            "or of a theory it includes",
            pattern.line,
            pattern.col,
        )
    expected = sorts[pattern.name]
    given = len(pattern.args) if pattern.kind == "apply" else 0
    if given != expected:
        raise TheoryError(
            f"{where}: the sort {pattern.name!r} takes {expected} parameter(s), "
            f"applied to {given}",
            pattern.line,
            pattern.col,
        )
    if not given:
        return pattern.name
    return {
        "name": pattern.name,
        "args": [_term(a, scope, ops, where) for a in pattern.args],
    }


def _own_sort(
    decl: TheorySortDecl, owner: str, sorts: Mapping[str, int], ops: Mapping[str, int]
) -> LocalSort:
    """Read one sort declaration.

    Parameters
    ----------
    decl : TheorySortDecl
        The declaration.
    owner : str
        The theory.
    sorts : mapping of str to int
        The sorts declared before it.
    ops : mapping of str to int
        The theory's operations.

    Returns
    -------
    LocalSort
        The sort.

    Raises
    ------
    TheoryError
        If a parameter is named twice or has an ill-formed sort.
    """
    where = f"theory {owner!r}, sort {decl.name!r}"
    scope: list[str] = []
    parameters: list[tuple[str, Json]] = []
    for binder in decl.parameters:
        expression = sort_expression(binder.sort, scope, sorts, ops, where)
        for name in binder.names:
            if name in scope:
                raise TheoryError(
                    f"{where}: the parameter {name!r} is declared twice",
                    binder.line,
                    binder.col,
                )
            scope.append(name)
            parameters.append((name, expression))
    return LocalSort(
        name=decl.name,
        serialized=json.dumps(sort_entry(decl.name, parameters)),
        line=decl.line,
        col=decl.col,
    )


def _own_operation(
    decl: TheoryOperationDecl,
    owner: str,
    sorts: Mapping[str, int],
    ops: Mapping[str, int],
) -> LocalOperation:
    """Read one operation declaration.

    Parameters
    ----------
    decl : TheoryOperationDecl
        The declaration.
    owner : str
        The theory.
    sorts : mapping of str to int
        Every sort of the theory and its number of parameters.
    ops : mapping of str to int
        Every operation and its number of explicit inputs.

    Returns
    -------
    LocalOperation
        The operation.

    Raises
    ------
    TheoryError
        If an input is named twice, an implicit input is unnamed, or a sort
        is ill-formed.
    """
    where = f"theory {owner!r}, operation {decl.name!r}"
    scope: list[str] = []
    inputs: list[tuple[str, Json, bool]] = []
    for position, written in enumerate(decl.inputs):
        expression = sort_expression(written.sort, scope, sorts, ops, where)
        names = written.names or (f"x{position}",)
        for name in names:
            if name in scope:
                raise TheoryError(
                    f"{where}: the input {name!r} is declared twice",
                    written.line,
                    written.col,
                )
            scope.append(name)
            inputs.append((name, expression, written.implicit))
    output = sort_expression(decl.output, scope, sorts, ops, where)
    return LocalOperation(
        name=decl.name,
        serialized=json.dumps(operation_entry(decl.name, inputs, output)),
        line=decl.line,
        col=decl.col,
    )


def own_signature(decl: TheoryDecl, base: TheoryValue) -> LocalPart:
    """The sorts and operations a theory declaration declares itself.

    Parameters
    ----------
    decl : TheoryDecl
        The declaration.
    base : TheoryValue
        The colimit of the theories it includes.

    Returns
    -------
    LocalPart
        Its own sorts and operations, without laws.

    Raises
    ------
    TheoryError
        If a sort or operation is declared twice, or a signature is
        ill-formed, located at the declaration.
    """
    sorts: dict[str, int] = {
        s: len(params) for s, params in sort_parameters(base.theory).items()
    }
    ops: dict[str, int] = {
        o: len(names) for o, (names, _, _) in operations_of(base.theory).items()
    }
    for operation in decl.operations:
        if operation.name in ops:
            raise TheoryError(
                f"theory {decl.name!r} declares the operation {operation.name!r} "
                "twice, or one an included theory declares",
                operation.line,
                operation.col,
            )
        ops[operation.name] = sum(
            max(len(i.names), 1) for i in operation.inputs if not i.implicit
        )
    own_sorts: list[LocalSort] = []
    for sort in decl.sorts:
        if any(s.name == sort.name for s in own_sorts):
            raise TheoryError(
                f"theory {decl.name!r} declares the sort {sort.name!r} twice",
                sort.line,
                sort.col,
            )
        own_sorts.append(_own_sort(sort, decl.name, sorts, ops))
        sorts[sort.name] = sum(len(b.names) for b in sort.parameters)
    own_ops = [_own_operation(o, decl.name, sorts, ops) for o in decl.operations]
    return LocalPart(sorts=tuple(own_sorts), operations=tuple(own_ops))


__all__ = ["own_signature", "sort_expression"]
