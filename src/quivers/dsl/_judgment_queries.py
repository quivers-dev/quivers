"""Declare demanded readings of a checked structural judgment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from quivers.dsl import ast_nodes as surface
from quivers.dsl._std_data import std_list
from quivers.dsl._text_relation_scores import declare_query, require_compute
from quivers.qiec._judgment_query import CONTEXT, judgment_types
from quivers.qiec.foreign import JudgmentQuery
from quivers.qiec.module import NamedComputation
from quivers.qiec.names import member_name
from quivers.qiec.types import RecordType, TypeRow
from quivers.structural.theories.judgments import JudgmentError, JudgmentSystem

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


def judgment_queries(
    elaborator: _Elaborator, systems: dict[str, JudgmentSystem]
) -> tuple[NamedComputation, ...]:
    """Expose queries at actual call sites, keeping unused judgments off target paths."""
    if not systems:
        return ()
    from quivers.dsl.meta.phase import _nodes

    calls: dict[str, set[int]] = {}
    for node in _nodes(elaborator.source.syntax):
        if isinstance(node, surface.QiecCallComputation):
            calls.setdefault(node.callee, set()).add(len(node.arguments))
        elif isinstance(node, surface.LetExprCall):
            calls.setdefault(node.func, set()).add(len(node.args))
    queries: list[NamedComputation] = []
    for declaration in elaborator._items(surface.JudgmentDecl):
        if not isinstance(declaration, surface.JudgmentDecl):
            continue
        name = declaration.name
        system = systems[name]
        form = system.forms[name]
        signature = system.signature
        layout = elaborator._structural_signatures[signature.name].families
        if layout is None:
            continue

        operations: tuple[Literal["check", "infer", "explain"], ...] = (
            "check",
            "infer",
            "explain",
        )
        for operation in operations:
            qualified = member_name(name, operation)
            if qualified not in calls and qualified not in elaborator.source.members:
                continue
            require_compute(elaborator, declaration, "judgment queries", "qiec-route")
            try:
                system.require_bounded(name)
            except JudgmentError as error:
                elaborator._fail(declaration, str(error), code="qiec-route")
            if operation == "check" and system.exhaustible(name):
                elaborator._fail(
                    declaration,
                    f"{qualified} answers with a Bool, which cannot say that a search "
                    f"ended at its budget; {name} can, so ask "
                    f"{member_name(name, 'explain')}",
                    code="qiec-route",
                )
            requested = calls.get(qualified, set())
            infer = operation == "infer"
            outputs = [a for a in form.arguments if a.mode == "out"]
            if infer and len(outputs) != 1:
                elaborator._fail(
                    declaration,
                    f"{qualified} requires exactly one output position",
                    code="qiec-route",
                )
            context = next((x for x in form.arguments if x.context), None)
            if context is not None and (
                context.mode != "in" or signature.sorts[context.sort].kind != "object"
            ):
                elaborator._fail(
                    declaration,
                    f"{qualified} expects a context of input terms",
                    code="qiec-route",
                )
            arguments = [x for x in form.arguments if x.mode == "in" or not infer]
            # A name written outside the QIEC statements says nothing of its
            # arguments, so it asks for the query with a context and without.
            named = qualified in elaborator.source.members
            explicit = context is not None and (
                len(arguments) in requested
                or (named and std_list(elaborator) is not None)
            )
            closed = (
                context is None
                or not explicit
                or named
                or len(arguments) - 1 in requested
            )
            for stated in (True, False) if explicit and closed else (explicit,):
                label = qualified
                sequence = None
                list_type = None
                if stated:
                    assert context is not None
                    if (sequence := std_list(elaborator)) is None:
                        elaborator._fail(
                            declaration,
                            f"import std.data to pass a context to {qualified}",
                            code="qiec-route",
                        )
                    list_type = sequence.of(layout.type_of(context.sort))
                    if closed:
                        label = member_name(qualified, CONTEXT)
                        elaborator._explicit_judgments[(qualified, len(arguments))] = (
                            label
                        )
                query = JudgmentQuery(
                    signature=signature,
                    forms=tuple(system.forms.values()),
                    rules=system.rules,
                    name=name,
                    operation=operation,
                    sequence=sequence.constructors if sequence else None,
                    context=list_type,
                )
                inputs, answer = judgment_types(query, layout)
                queries.append(
                    declare_query(
                        elaborator,
                        declaration,
                        label,
                        ("judgment_queries", name, label),
                        query,
                        inputs,
                        answer,
                        observations=tuple(
                            x.name for x in arguments if stated or not x.context
                        ),
                        rendering=True,
                        layout=None,
                        user_weights=RecordType(row=TypeRow()),
                        user_result=answer,
                        slots_helper=None,
                    )
                )
        shown = member_name(name, "Failure", "show")
        if shown in elaborator.demanded_members:
            require_compute(elaborator, declaration, "judgment queries", "qiec-route")
            query = JudgmentQuery(
                signature=signature,
                forms=tuple(system.forms.values()),
                rules=system.rules,
                name=name,
                operation="show",
            )
            inputs, answer = judgment_types(query, layout)
            queries.append(
                declare_query(
                    elaborator,
                    declaration,
                    shown,
                    ("judgment_queries", name, shown),
                    query,
                    inputs,
                    answer,
                    observations=("failure",),
                    rendering=True,
                    layout=None,
                    user_weights=RecordType(row=TypeRow()),
                    user_result=answer,
                    slots_helper=None,
                )
            )
    return tuple(queries)
