"""Resolve authored law declarations against a checked QIEC module."""

from __future__ import annotations

from typing import NoReturn

from quivers.dsl.ast_nodes import (
    Module,
    QiecComputationDecl,
    QiecEffectLawDecl,
    QiecHandlerInterchangeDecl,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.effect_law_schema import EffectEquation, EffectLawObligation
from quivers.qiec.handler_interchange import FiniteHandlerInterchange
from quivers.qiec.identifiers import EffectId
from quivers.qiec.module import QiecModule


def _authored_effect_law_obligations(
    source: Module, module: QiecModule, file_path: str
) -> tuple[EffectLawObligation, ...]:
    """Resolve every authored law and its separately requested checks."""
    declarations = tuple(
        item for item in source.statements if isinstance(item, QiecEffectLawDecl)
    )
    if not declarations:
        return ()

    def error(declaration: QiecEffectLawDecl, message: str) -> NoReturn:
        """Locate an invalid reference or duplicate at its law declaration."""
        raise QiecDiagnosticError(
            f"effect law `{declaration.name}` {message}",
            code="qiec-effect-law",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    named_sides = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    computations = {
        item.name: item.id for item in module.computations if item.name in named_sides
    }
    effects = {item.ref.id: item for item in module.effects}
    instances = {item.name: item.entry for item in module.instances}
    handlers = {item.name: item for item in module.handlers}
    used: set[tuple[EffectId, str]] = set()
    obligations: list[EffectLawObligation] = []
    for declaration in declarations:
        instance = instances.get(declaration.instance)
        if instance is None:
            error(declaration, f"names unknown instance `{declaration.instance}`")
        effect = effects.get(instance.effect.id)
        if effect is None:
            error(declaration, "requires an authored effect interface")
        key = effect.ref.id, declaration.name
        if key in used:
            error(declaration, f"is already declared for effect `{effect.ref.name}`")
        used.add(key)
        left, right = (
            computations.get(declaration.left),
            computations.get(declaration.right),
        )
        if left is None:
            error(declaration, f"names unknown left computation `{declaration.left}`")
        if right is None:
            error(declaration, f"names unknown right computation `{declaration.right}`")
        available = {item.name: item.id for item in effect.operations}
        unknown = tuple(
            name for name in declaration.operations if name not in available
        )
        if unknown:
            error(
                declaration,
                f"names unknown operations of `{effect.ref.name}`: {', '.join(unknown)}",
            )
        if not declaration.operations or len(set(declaration.operations)) != len(
            declaration.operations
        ):
            error(declaration, "needs distinct operations")
        if not declaration.handlers or len(set(declaration.handlers)) != len(
            declaration.handlers
        ):
            error(declaration, "needs distinct handlers")
        equation = EffectEquation(
            effect.ref.id,
            declaration.name,
            instance.instance,
            tuple(available[name] for name in declaration.operations),
            left,
            right,
        )
        for name in declaration.handlers:
            handler = handlers.get(name)
            if handler is None:
                error(declaration, f"names unknown handler `{name}`")
            if handler.effect != instance.effect:
                error(
                    declaration,
                    f"names handler `{name}` for a different effect application",
                )
            obligations.append(
                EffectLawObligation(
                    equation=equation, handler=handler.id, method=declaration.method
                )
            )
    return tuple(obligations)


def _authored_effect_interchanges(
    source: Module, module: QiecModule, file_path: str
) -> tuple[tuple[str, FiniteHandlerInterchange], ...]:
    """Resolve module-local interchange names to exact checked wrapper pairs."""
    declarations = tuple(
        item
        for item in source.statements
        if isinstance(item, QiecHandlerInterchangeDecl)
    )
    if not declarations:
        return ()

    def error(declaration: QiecHandlerInterchangeDecl, message: str) -> NoReturn:
        """Locate a malformed claim at its authored declaration."""
        raise QiecDiagnosticError(
            f"effect law interchange `{declaration.name}` {message}",
            code="qiec-effect-interchange",
            file=file_path,
            line=declaration.line,
            column=declaration.col,
        )

    named_sides = {
        item.name for item in source.statements if isinstance(item, QiecComputationDecl)
    }
    computations = {
        item.name: item.id for item in module.computations if item.name in named_sides
    }
    used: set[str] = set()
    statements: list[tuple[str, FiniteHandlerInterchange]] = []
    for declaration in declarations:
        if declaration.name in used:
            error(declaration, "is already declared")
        used.add(declaration.name)
        left = computations.get(declaration.left)
        right = computations.get(declaration.right)
        if left is None:
            error(declaration, f"names unknown wrapper `{declaration.left}`")
        if right is None:
            error(declaration, f"names unknown wrapper `{declaration.right}`")
        if left == right:
            error(declaration, "needs two distinct wrappers")
        statements.append(
            (declaration.name, FiniteHandlerInterchange(left=left, right=right))
        )
    return tuple(statements)
