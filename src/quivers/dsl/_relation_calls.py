"""Evaluate pure calls in relation schemata with the checked QIEC machine."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers.dsl.ast_nodes import (
    Module,
    ObjectDecl,
    QiecComputationDecl,
    QiecFamilyDecl,
    QiecRelationDecl,
    QiecRelationTerm,
)
from quivers.dsl._relation_expansion import RelationExpansionError, Value

if TYPE_CHECKING:
    from quivers.qiec import QiecModule


_INTRINSICS = frozenset({"pow", "int", "contains", "distinct", "snoc", "remove_at"})


def schema_callee(syntax: Module, name: str, arity: int) -> QiecComputationDecl:
    """Look up a relation call, even in a guard with no accepted binding."""
    for declaration in syntax.statements:
        if isinstance(declaration, QiecComputationDecl) and declaration.name == name:
            row = declaration.effects
            if row.entries or row.tail:
                effects = ", ".join(entry.instance for entry in row.entries) or row.tail
                raise ValueError(
                    f"relation computation {name!r} requires an empty effect row, got {effects}"
                )
            if declaration.binders or len(declaration.parameters) != arity:
                raise ValueError(
                    f"relation call {name!r} needs a computation with {arity} "
                    "value parameters and no static parameters"
                )
            return declaration
    raise ValueError(f"unknown relation computation {name!r}")


class SchemaCalls:
    """Compile a schema computation once and share its answers across bindings.

    Parameters
    ----------
    syntax : Module
        The flattened declarations in scope at expansion.
    file_path : str
        The source path used for diagnostics.
    """

    def __init__(self, syntax: Module, file_path: str) -> None:
        self.syntax = syntax
        self.file_path = file_path
        self.modules: dict[str, QiecModule] = {}
        self.answers: dict[tuple[str, tuple[Value, ...]], Value] = {}

    def validate(self, declaration: QiecRelationDecl) -> None:
        """Refuse effectful or unresolved calls before any enumeration."""
        from quivers.dsl.meta.phase import _nodes

        for item in declaration.body:
            for term in _nodes(item):
                if (
                    isinstance(term, QiecRelationTerm)
                    and term.form == "call"
                    and term.name not in _INTRINSICS
                ):
                    try:
                        schema_callee(self.syntax, term.name, len(term.arguments))
                    except ValueError as error:
                        raise RelationExpansionError(
                            str(error),
                            getattr(item, "line", 0),
                            getattr(item, "col", 0),
                        ) from error

    def checked(self, name: str) -> QiecModule:
        """Lower the pure call and its dependencies without reentering the relation."""
        from quivers.dsl.qiec_lowering import lower_qvr_to_qiec, written_callees

        if name in self.modules:
            return self.modules[name]
        declarations = {
            item.name: item
            for item in self.syntax.statements
            if isinstance(item, QiecComputationDecl)
        }
        needed = {name}
        pending = [name]
        while pending:
            for child in written_callees(declarations[pending.pop()].body):
                if child in declarations and child not in needed:
                    needed.add(child)
                    pending.append(child)
        projected = self.syntax.with_(
            statements=tuple(
                stmt
                for stmt in self.syntax.statements
                if isinstance(stmt, ObjectDecl | QiecFamilyDecl)
                or isinstance(stmt, QiecComputationDecl)
                and stmt.name in needed
            )
        )
        self.modules[name] = lower_qvr_to_qiec(projected, file_path=self.file_path)
        return self.modules[name]

    def __call__(self, name: str, arguments: tuple[Value, ...]) -> Value:
        """Read a symbol by constructor and evaluate a fully bound computation."""
        import torch

        from quivers.dsl.meta.phase import META_FUEL
        from quivers.qiec.evaluator import EvaluationError, RuntimeConstructor
        from quivers.qiec.execution import run_named
        from quivers.qiec.program_runtime import computation_runtime

        key = (name, arguments)
        if key in self.answers:
            return self.answers[key]
        module = self.checked(name)
        actuals = tuple({x: []} if isinstance(x, str) else x for x in arguments)
        try:
            value = run_named(
                module,
                name,
                actuals,
                runtime=computation_runtime(module, name),
                record_trace=False,
                fuel=META_FUEL,
            ).value
        except EvaluationError as error:
            raise ValueError(f"relation call {name!r}: {error}") from error
        if isinstance(value, torch.Tensor) and value.ndim == 0:
            value = value.item()
        answer: Value
        if isinstance(value, RuntimeConstructor) and not value.fields:
            constructor = next(
                c for c in module.constructors if c.id == value.constructor
            )
            answer = constructor.name.rsplit(".", 1)[-1]
        elif isinstance(value, int):
            answer = int(value)
        else:
            raise ValueError(
                f"relation computation {name!r} must return an integer or a symbol"
            )
        self.answers[key] = answer
        return answer
