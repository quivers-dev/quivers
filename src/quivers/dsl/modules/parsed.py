"""Interpretation of one parsed module, as the compiler and the transpiler take it."""

from __future__ import annotations

from quivers import dsl
from quivers.dsl._source_text import SourceText, source_of
from quivers.dsl.ast_nodes import INTERPRETED_STATEMENT_TYPES, Module
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.emit import module_to_source
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.modules.interpret import refuse_unfilled
from quivers.dsl.modules.sources import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_PRINTED_LABEL = "<printed module>"
"""The label of the text printed for a module that has none of its own."""

_ELSEWHERE = (
    "; a parsed module does not say where the modules it imports are found, so "
    "interpret its module graph with the roots or the loader that do "
    "(quivers.dsl.load, or quivers.dsl.modules.interpret_source)"
)


def needs_interpretation(module: Module) -> bool:
    """Whether a module holds a statement that interpretation resolves away.

    Parameters
    ----------
    module : Module
        The module.

    Returns
    -------
    bool
        False for a module that is its own interpretation, a flat program's
        module and its checking program among them.
    """
    return not module.checking and any(
        isinstance(statement, INTERPRETED_STATEMENT_TYPES)
        for statement in module.statements
    )


def interpret_parsed(module: Module) -> Module:
    """Resolve the module language of a parsed module.

    A nested module, a functor, a signature, or a name for a type denotes no
    declaration of a program: interpretation resolves the names they give and
    leaves none of them. A module with no such statement is its own
    interpretation, and so is a flat program's module.

    The module is interpreted from the text it was parsed from, so positions
    are those of that text. A module built or changed by a program has no
    text; it is printed (`quivers.dsl.module_to_source`), and positions are
    those of the printed text, which a refusal quotes.

    Parameters
    ----------
    module : Module
        The module.

    Returns
    -------
    Module
        The module of the flat program it interprets to.

    Raises
    ------
    CompileError
        If the module imports one that is neither a hole of its own nor in the
        standard library, which only a caller with a loader finds; if it needs
        a hole that no link fills; or if the module system refuses it, as it
        refuses a module that breaks its signature.
    QiecDiagnosticError
        If a functor's body or a signature match does not check for a reason
        of its own.
    """
    if not needs_interpretation(module):
        return module
    recorded = source_of(module)
    source = recorded or SourceText(text=module_to_source(module), label=_PRINTED_LABEL)
    quoted = (
        ""
        if recorded is not None
        else f"\nin the text printed for this module:\n{source.text}"
    )
    try:
        flat = interpret_source(source.text, label=source.label)
        refuse_unfilled(flat, source.label)
        if flat.checking is not None or flat.laws:
            # A signature match, a functor body and a signature's laws are in
            # no statement of the flat program; every loader checks them here.
            dsl.check_flat_program(
                flat, module_name=flat.root_name, file_path=source.label
            )
    except ModuleError as error:
        location = error.diagnostic.location
        elsewhere = _ELSEWHERE if error.code == "module-unknown" else ""
        raise CompileError(
            error.diagnostic.message + elsewhere + quoted,
            location.line,
            location.column,
            code=error.code,
        ) from error
    except QiecDiagnosticError as error:
        raise QiecDiagnosticError(
            error.message + quoted,
            code=error.code,
            file=error.file,
            line=error.line,
            column=error.column,
            program=error.program,
            expected=error.expected,
            actual=error.actual,
            operand=error.operand,
            concrete_use=error.concrete_use,
        ) from error
    return flat.module


__all__ = ["interpret_parsed", "needs_interpretation"]
