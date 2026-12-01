"""Type-directed synthesis of lexical meanings by meta computations.

A polymorphic entry's meaning may call a meta computation on one of its
category variables, ``coord[X]``. At each instance the computation runs in
the module's meta phase on the semantic type of the category ``X`` takes,
quoted as a `SynValue` (a nullary type constructor ``E`` as
``ValueVar("E")``, an applied one ``Arr(E, T)`` as
``ValueCall("Arr", ...)``), and returns the meaning, quoted the same way.
Generalized conjunction is the standard case: it recurs on the type
[@partee1983generalized]. The synthesized meaning is checked by the
deduction's typing judgment like a written one.
"""

from __future__ import annotations

from collections.abc import Sequence

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    LetExprCall,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprVar,
    Module,
    QiecBindComputation,
    QiecCallComputation,
    QiecComputationDecl,
    QiecLocalBinding,
    QiecReturnComputation,
    QiecTypeName,
    QiecValueParameter,
)
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.terms import Node, Term, Variable, render
import quivers.dsl.meta.phase as meta_phase
from quivers.dsl.meta.universe import (
    MetaUniverse,
    MetaValueError,
    read_int,
    read_string,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.evaluator import RuntimeConstructor

SYNTAX_VALUE = "SynValue"
"""The meta-phase family a synthesizer takes and returns."""


class SynthesisCall(dx.Model):
    """One meaning to synthesize.

    Parameters
    ----------
    generator
        The meta computation.
    argument
        The semantic type it receives, a ground term.
    owner
        The entry the meaning is for, for diagnostics.
    line
        The call's line.
    col
        The call's column.
    """

    generator: str
    argument: Term
    owner: str
    line: int = 0
    col: int = 0


def synthesize(
    module: Module,
    calls: Sequence[SynthesisCall],
    *,
    module_name: str,
    file_path: str,
) -> tuple[LetExprNode, ...]:
    """Run each synthesis call in the module's meta phase.

    Parameters
    ----------
    module : Module
        The module, whose meta declarations the calls may use.
    calls : Sequence[SynthesisCall]
        The calls, in order.
    module_name : str
        The module's name.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    tuple[LetExprNode, ...]
        Each call's meaning, in order.

    Raises
    ------
    LexicalError
        If a generator is not a meta computation from one `SynValue` to a
        `SynValue`, refuses, fails, or returns syntax that is not a meaning.
    """
    if not calls:
        return ()
    phase = meta_phase._MetaPhase(module, module_name=module_name, file_path=file_path)
    wrappers: dict[str, QiecComputationDecl] = {}
    for call in calls:
        if call.generator in wrappers:
            continue
        try:
            generator = phase._generator(call.generator, call.line, call.col)
        except QiecDiagnosticError as error:
            raise LexicalError(
                f"{call.owner}: {error.message}", call.line, call.col
            ) from error
        if (
            len(generator.parameters) != 1
            or not _is_syntax_value(generator.parameters[0].type_expr)
            or not _is_syntax_value(generator.result_type)
            or generator.binders
        ):
            raise LexicalError(
                f"{call.owner}: {call.generator!r} synthesizes a meaning, so it "
                f"takes one {SYNTAX_VALUE} (the semantic type) and returns a "
                f"{SYNTAX_VALUE}",
                call.line,
                call.col,
            )
        wrappers[call.generator] = _wrapper(phase, call)
    module_part = (
        *phase._phase_one_data(),
        *phase.meta_declarations,
        *wrappers.values(),
    )
    meta_module = Module(statements=(*phase._library_part(module_part), *module_part))
    try:
        checked = meta_phase._check_meta_module(meta_module, file_path=file_path)
    except QiecDiagnosticError as error:
        raise LexicalError(error.message, error.line or 0, error.column or 0) from error
    universe = MetaUniverse(checked)
    meanings: list[LetExprNode] = []
    for call in calls:
        wrapper = wrappers[call.generator]
        try:
            argument = _quote(universe, call.argument)
            value = phase._evaluate(
                checked,
                wrapper.name,
                (argument,),
                code=LexicalError.code,
                line=call.line,
                col=call.col,
            )
            value = phase._outcome(
                universe,
                wrapper.name,
                value,
                code=LexicalError.code,
                line=call.line,
                col=call.col,
                subject=f"{call.generator}[{render(call.argument)}]",
            )
            meanings.append(_meaning(universe, value, call.line, call.col))
        except QiecDiagnosticError as error:
            raise LexicalError(
                f"{call.owner}: synthesizing its meaning by {call.generator!r} at "
                f"{render(call.argument)} failed: {error.message}",
                call.line,
                call.col,
            ) from error
        except MetaValueError as error:
            raise LexicalError(
                f"{call.owner}: {call.generator!r} returned {error}",
                call.line,
                call.col,
            ) from error
    return tuple(meanings)


def _is_syntax_value(type_expr: object) -> bool:
    """Whether a declared type is ``SynValue``.

    Parameters
    ----------
    type_expr : object
        The type as written.

    Returns
    -------
    bool
        Whether it names the quoted-value family.
    """
    return isinstance(type_expr, QiecTypeName) and type_expr.name == SYNTAX_VALUE


def _wrapper(phase: meta_phase._MetaPhase, call: SynthesisCall) -> QiecComputationDecl:
    """The computation the meta phase evaluates for one generator.

    Parameters
    ----------
    phase : meta_phase._MetaPhase
        The meta phase.
    call : SynthesisCall
        A call of the generator.

    Returns
    -------
    QiecComputationDecl
        ``define __meta_lexical_n(t : SynValue) : SynValue = generator(t)``.
    """
    line, col = call.line, call.col
    parameter = "lexical_type"
    local = "lexical_meaning"
    body = QiecBindComputation(
        binder=QiecLocalBinding(name=local, line=line, col=col),
        first=QiecCallComputation(
            callee=call.generator,
            arguments=(LetExprVar(name=parameter, line=line, col=col),),
            line=line,
            col=col,
        ),
        then=QiecReturnComputation(
            value=LetExprVar(name=local, line=line, col=col), line=line, col=col
        ),
        line=line,
        col=col,
    )
    return phase._wrapper(
        "lexical",
        QiecTypeName(name=SYNTAX_VALUE, line=line, col=col),
        body,
        (call.generator,),
        line=line,
        col=col,
        parameters=(
            QiecValueParameter(
                name=parameter,
                type_expr=QiecTypeName(name=SYNTAX_VALUE, line=line, col=col),
                line=line,
                col=col,
            ),
        ),
    )


def _quote(universe: MetaUniverse, term: Term) -> RuntimeConstructor:
    """Quote a ground semantic type as a `SynValue`.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    term : Term
        The type.

    Returns
    -------
    RuntimeConstructor
        ``ValueVar(c)`` for a nullary constructor ``c``, and
        ``ValueCall(c, args)`` for an application.

    Raises
    ------
    LexicalError
        If the type has a variable.
    """
    if isinstance(term, Variable):
        raise LexicalError(f"the semantic type {term.name!r} is not ground")
    assert isinstance(term, Node)
    if term.form == "string":
        return universe.make("ValueString", (term.head,))
    if term.form == "integer":
        return universe.make("ValueInt", (int(term.head),))
    if not term.args:
        return universe.make("ValueVar", (term.head,))
    syn_value = universe.family_type(SYNTAX_VALUE)
    return universe.make(
        "ValueCall",
        (term.head, universe.seq([_quote(universe, a) for a in term.args], syn_value)),
    )


def _meaning(universe: MetaUniverse, value: object, line: int, col: int) -> LetExprNode:
    """Read a quoted meaning back as a let expression.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    value : object
        The `SynValue`.
    line : int
        The line the meaning carries.
    col : int
        The column the meaning carries.

    Returns
    -------
    LetExprNode
        The meaning: names, integers, strings, and constructor
        applications.

    Raises
    ------
    MetaValueError
        If the value quotes anything else.
    """
    name = universe.name_of(value)
    if name == "ValueVar":
        (text,) = universe.fields_of(value, name, 1)
        return LetExprVar(name=read_string(text), line=line, col=col)
    if name == "ValueInt":
        (number,) = universe.fields_of(value, name, 1)
        return LetExprLiteral(value=read_int(number), integral=True, line=line, col=col)
    if name == "ValueString":
        (text,) = universe.fields_of(value, name, 1)
        return LetExprString(value=read_string(text), line=line, col=col)
    if name == "ValueCall":
        head, arguments = universe.fields_of(value, name, 2)
        return LetExprCall(
            func=read_string(head),
            args=tuple(
                _meaning(universe, item, line, col)
                for item in universe.read_seq(arguments)
            ),
            line=line,
            col=col,
        )
    raise MetaValueError(
        f"a {name} value, which is not part of a meaning (a meaning quotes "
        "names, integers, strings, and constructor applications)"
    )


__all__ = ["SynthesisCall", "synthesize"]
