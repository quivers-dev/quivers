"""Computations stated at their types and never run.

A checking program holds a computation it only knows the type of as a
*postulate*: a computation that calls itself, listed among the module's
abstract computations, so that a call of it checks at its type and nothing
reads its body.
"""

from __future__ import annotations

from quivers.dsl.ast_nodes import (
    DeductionDecl,
    LetExprVar,
    Module,
    QiecCallComputation,
    QiecComputationDecl,
    QiecTypeBinder,
    QiecTypeName,
    Statement,
)
from quivers.dsl.compiler._deduction_presentation import (
    deduction_guard_names,
    deduction_view_names,
)
from quivers.qiec.names import member_name

POSTULATE_MEMBER = "postulate"
"""The member of a computation that states its type."""


def postulated(declaration: QiecComputationDecl) -> QiecComputationDecl:
    """A computation of the same type that is stated and never run.

    Parameters
    ----------
    declaration : QiecComputationDecl
        The computation.

    Returns
    -------
    QiecComputationDecl
        The computation with a call of itself as its body.
    """
    return declaration.with_(
        body=QiecCallComputation(
            callee=declaration.name,
            static_arguments=tuple(
                QiecTypeName(name=binder.name)
                for binder in declaration.binders
                if isinstance(binder, QiecTypeBinder)
            ),
            arguments=tuple(
                LetExprVar(
                    name=parameter.name, line=declaration.line, col=declaration.col
                )
                for parameter in declaration.parameters
            ),
            line=declaration.line,
            col=declaration.col,
        ),
        locals=(),
    )


def with_rules_postulated(module: Module) -> Module:
    """A module whose rules evaluate computations of known type and no known body.

    The families a deduction declares depend on the types of what its rules
    evaluate, the guards and the computed values, and not on their bodies. A
    body may call a member a deriving clause of the module generates, so a
    module read for its families before those members exist gives each of
    these computations the call of a postulate of its type as its body.

    Parameters
    ----------
    module : Module
        The module, its deductions composed.

    Returns
    -------
    Module
        The checking program with one postulate for each computation a rule
        names; the module itself when no rule names one that it defines.
    """
    named = frozenset(
        name
        for statement in module.statements
        if isinstance(statement, DeductionDecl)
        for name in deduction_guard_names(statement) | deduction_view_names(statement)
    ).difference(module.abstract)
    statements: list[Statement] = []
    stated: list[str] = []
    for statement in module.statements:
        if isinstance(statement, QiecComputationDecl) and statement.name in named:
            postulate = postulated(
                statement.with_(name=member_name(statement.name, POSTULATE_MEMBER))
            )
            stated.append(postulate.name)
            statements.append(postulate)
            statement = statement.with_(body=postulate.body, locals=())
        statements.append(statement)
    if not stated:
        return module
    return module.with_(
        statements=tuple(statements),
        abstract=(*module.abstract, *stated),
        checking=True,
    )


__all__ = ["postulated", "with_rules_postulated"]
