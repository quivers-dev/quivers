"""Run a list traversal that resumes its handler without capturing the resumption.

The only place a continuation is available is its enclosing operation clause.
Build that clause's loop over the remaining list, saving answers in reverse
order. The only invocation in the loop is the existing checked Resume term.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers.dsl import ast_nodes as surface
from quivers.dsl._std_data import LIST_FAMILY, std_list
from quivers.dsl.let_expr_traversal import substitute_let_expr
from quivers.qiec import (
    INT,
    Bind,
    Call,
    CheckContext,
    Computation,
    Local,
    Loop,
    Projection,
    ResumptionGrade,
    Return,
    StaticArgument,
    Telescope,
    TupleValue,
    TypeExpr,
    Value,
    Var,
    product_type,
)
from quivers.qiec.coverage import constructor_skolems
from quivers.qiec.identifiers import StaticScopeId
from quivers.qiec.names import declaration_of
from quivers.qiec.terms import Case, CaseBranch, CaseMotive, ConstructorValue

if TYPE_CHECKING:
    from collections.abc import Mapping

    from quivers.dsl.qiec_lowering import _Elaborator


_LIST_TRAVERSE = f"{LIST_FAMILY}.traverse"


def list_resume(
    lower: _Elaborator,
    authored: surface.QiecCallComputation,
    scope: Telescope,
    context: CheckContext,
    path: tuple[str | int, ...],
    static_bindings: Mapping[str, StaticArgument] | None,
) -> Computation | None:
    """Lower a direct call of resume under std.data List.traverse.

    Parameters
    ----------
    lower, authored
        The elaborator and the source traversal.
    scope, context, path, static_bindings
        Its telescope, local bindings, location and static refinements.

    Returns
    -------
    Computation or None
        The loop in the operation clause, or None for an ordinary call.

    Raises
    ------
    QiecDiagnosticError
        If the clause cannot resume at a runtime number of positions.
    """
    if (
        authored.callee != _LIST_TRAVERSE
        or len(authored.arguments) != 2
        or context.local_type("resume") is not None
        or "resume" in lower.computation_signatures
    ):
        return None
    action, items = authored.arguments
    if isinstance(action, surface.LetExprVar) and action.name == "resume":
        action = surface.LetExprLambda(
            param="item",
            line=action.line,
            col=action.col,
            body=surface.LetExprCall(
                func="resume",
                args=(
                    surface.LetExprVar(name="item", line=action.line, col=action.col),
                ),
                line=action.line,
                col=action.col,
            ),
        )
    if not (
        isinstance(action, surface.LetExprLambda)
        and isinstance(action.body, surface.LetExprCall)
        and action.body.func == "resume"
        and not action.body.arg_names
    ):
        return None
    continuation = context.resumption
    if continuation is None:
        lower._fail(
            action.body,
            "resume outside a handler clause body: there is no continuation to invoke here",
            code="qiec-resumption",
        )
    if lower._resuming_grade is not ResumptionGrade.UNRESTRICTED:
        lower._fail(
            action.body,
            f"List.traverse resumes once per list item in {lower._resuming_clause!r}; declare the clause 'resumes omega'",
            code="qiec-resumption",
        )
    if authored.static_arguments:
        if len(authored.static_arguments) != 2:
            lower._fail(
                authored,
                "List.traverse takes two type arguments",
                code="qiec-call-arity",
            )
        element, answer = (
            lower._lower_type(t, scope, static_bindings)
            for t in authored.static_arguments
        )
    else:
        element, answer = continuation.result, continuation.answer
    lists = std_list(lower)
    if lists is None:
        return None
    inputs, outputs = lists.of(element), lists.of(answer)
    state = product_type(inputs, outputs)
    source = lower._shared_local("items", inputs, context)
    count = lower._shared_local("length", INT, context)
    cursor = lower._shared_local("cursor", state, context)
    index = lower._shared_local("index", INT, context)
    head = lower._shared_local("item", element, context)
    tail = lower._shared_local("tail", inputs, context)
    reply = lower._shared_local("reply", answer, context)
    final = lower._shared_local("result", state, context)

    def pair(xs: Value, ys: Value) -> TupleValue:
        return TupleValue(items=(xs, ys), result_type=state)

    def answers(local: Local) -> Projection:
        return Projection(value=Var(local=local), position=1, result_type=outputs)

    def call(member: str, arg: Value, static: TypeExpr, result: TypeExpr) -> Call:
        signature = lower.computation_signatures[f"std.data:{member}"]
        return Call(
            callee=signature.id,
            name=signature.name,
            static_arguments=(static,),
            arguments=(arg,),
            result_type=result,
            effects=signature.effects,
            origin=lower._origin(authored, (*path, member), "call"),
        )

    app = lower._function_body_call(items, context, statement=True)
    if app is None:
        operand: Computation = Return(
            value=lower._lower_value(
                items, scope, context, static_bindings, (*path, "items"), inputs
            )
        )
    else:
        operand, _ = lower._lower_call_operand(
            app, inputs, scope, context, static_bindings, (*path, "items")
        )
    nil = ConstructorValue(
        constructor=lists.empty,
        static_arguments=(answer,),
        fields=(),
        result_type=outputs,
    )
    cons = ConstructorValue(
        constructor=lists.full,
        static_arguments=(answer,),
        fields=(Var(local=reply), answers(cursor)),
        result_type=outputs,
    )
    inner = context.extend(cursor).extend(index).extend(head).extend(tail)
    applied = substitute_let_expr(
        action.body,
        {
            action.param: surface.LetExprVar(
                name=head.name, line=action.line, col=action.col
            )
        },
    )
    shot = lower._lower_computation(
        lower._traversal_step(applied, inner),
        scope,
        inner,
        (*path, "resume"),
        static_bindings,
    )
    branch_scope = StaticScopeId.owned(
        lower.source.module_name, declaration_of(path), *path, lists.full
    )
    step = Case(
        scrutinee=Projection(value=Var(local=cursor), position=0, result_type=inputs),
        motive=CaseMotive(indices=(), result_type=state),
        branches=(
            CaseBranch(
                constructor=lists.full,
                static_arguments=constructor_skolems(
                    lower.registry.constructor(lists.full), branch_scope
                ),
                fields=(head, tail),
                body=Bind(
                    binder=reply,
                    first=shot,
                    then=Return(value=pair(Var(local=tail), cons)),
                ),
                scope=branch_scope,
            ),
        ),
        otherwise=Return(value=Var(local=cursor)),
    )
    loop = Loop(
        binders=(cursor, index),
        extent=None,
        count=Var(local=count),
        initial=pair(Var(local=source), nil),
        body=step,
        collect=False,
        result_type=state,
    )
    result: Computation = call("reverse", answers(final), answer, outputs)
    for binder, value in (
        (final, loop),
        (count, call("length", Var(local=source), element, INT)),
        (source, operand),
    ):
        result = Bind(binder=binder, first=value, then=result)
    return result
