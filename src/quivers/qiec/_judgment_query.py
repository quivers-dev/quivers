"""Recheck and serve a declared structural judgment on the QIEC machine."""

from __future__ import annotations

import torch

from quivers.qiec._tape_symbols import sequence_items
from quivers.qiec._text_relation_contract import require_compute_signature
from quivers.qiec.builtins import compute_handler
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.effects import HandlerDef
from quivers.qiec.evaluator import (
    ClauseContext,
    RuntimeConstructor,
    RuntimeHandler,
    RuntimeVariant,
)
from quivers.qiec.foreign import JudgmentQuery
from quivers.qiec.numbers import machine_value
from quivers.qiec.types import (
    BOOL,
    STRING,
    RowField,
    TypeExpr,
    TypeRow,
    VariantType,
    product_type,
)
from quivers.structural.families import (
    SignatureFamilies,
    data_value_type,
    signature_families,
)
from quivers.structural.patterns import PatternError, from_term, instantiate_pattern
from quivers.structural.signature import Term
from quivers.structural.theories.judgments import (
    ContextValue,
    GoalArgument,
    JudgmentFailure,
    JudgmentSystem,
)


def judgment_types(
    query: JudgmentQuery, families: SignatureFamilies
) -> tuple[tuple[TypeExpr, ...], TypeExpr]:
    """Derive the argument and result types from the modes and the term families."""
    form = next((f for f in query.forms if f.name == query.name), None)
    if form is None:
        raise ValueError("the queried judgment has no declaration")
    inputs: list[TypeExpr] = []
    outputs: list[TypeExpr] = []
    context = False
    for arg in form.arguments:
        sort = query.signature.sorts[arg.sort]
        typ = (
            families.type_of(arg.sort)
            if sort.kind == "object"
            else data_value_type(query.signature, arg.sort)
        )
        if arg.context:
            context = True
            if query.context is not None:
                if query.context.arguments != (typ,):
                    raise ValueError("the context list has the wrong entry sort")
                inputs.append(query.context)
        elif arg.mode == "out" and query.operation == "infer":
            outputs.append(typ)
        else:
            inputs.append(typ)
    if query.context is not None and not context:
        raise ValueError("this judgment has no context")
    if query.operation == "check":
        if query.result is not None:
            raise ValueError("judgment checking returns Bool")
        return tuple(inputs), BOOL
    if len(outputs) != 1:
        raise ValueError("judgment inference requires one output argument")
    if query.result is not None:
        if query.result.arguments != (STRING, outputs[0]):
            raise ValueError(
                "judgment inference requires a Result with the stated output sort"
            )
        return tuple(inputs), query.result
    return tuple(inputs), VariantType(
        row=TypeRow(
            fields=(
                RowField(label="Err", type=STRING),
                RowField(label="Ok", type=outputs[0]),
            )
        )
    )


def validate_judgment(
    definition: HandlerDef, query: JudgmentQuery, registry: KernelRegistry, module: str
) -> None:
    """Validate the complete system, its nominal constructors and the handled operation."""
    try:
        JudgmentSystem(query.signature, query.forms, query.rules)
        families = signature_families(query.signature, module)
        for constructor in families.constructors.values():
            if registry.constructor(constructor.id) != constructor:
                raise ValueError(
                    "a syntax constructor differs from its checked declaration"
                )
        for typ, ids, expected in (
            (query.context, query.sequence, ("std.data:Nil", "std.data:Cons")),
            (query.result, query.results, ("std.data:Err", "std.data:Ok")),
        ):
            if typ is None and ids is None:
                continue
            if typ is None or ids is None:
                raise ValueError("incomplete judgment adapter")
            family = registry.family_for_type(typ)
            if tuple(registry.constructor(c).name for c in ids) != expected or set(
                family.constructors
            ) != set(ids):
                raise ValueError(
                    "the judgment adapter has incompatible standard constructors"
                )
        inputs, result = judgment_types(query, families)
        require_compute_signature(
            definition, product_type(*inputs), result, "judgment query"
        )
    except (ValueError, KeyError, TypeError) as error:
        raise KernelError(f"invalid judgment query: {error}", "qiec-foreign") from error


def judgment_handler(
    definition: HandlerDef, query: JudgmentQuery, module: str
) -> RuntimeHandler:
    """Run the existing structural solver over a request's checked term values."""
    system = JudgmentSystem(query.signature, query.forms, query.rules)
    families = signature_families(query.signature, module)
    form = system.forms[query.name]
    scoped = system.scoped_position(form)
    infer = query.operation == "infer"

    def result(success: bool, payload: object) -> RuntimeConstructor | RuntimeVariant:
        if query.result is None:
            return RuntimeVariant(label="Ok" if success else "Err", payload=payload)
        assert query.results is not None
        return RuntimeConstructor(
            constructor=query.results[int(success)],
            static_arguments=query.result.arguments,
            fields=(payload,),
            result_type=query.result,
        )

    def read(value: object, sort: str) -> Term:
        if not isinstance(value, RuntimeConstructor):
            raise TypeError(f"expected a term of sort {sort!r}")
        return families.term(value, sort)

    def evaluate(argument: object, context: ClauseContext) -> object:
        assert isinstance(argument, tuple)
        values = iter(argument)
        actuals: list[GoalArgument | None] = []
        output = None
        for i, arg in enumerate(form.arguments):
            if arg.context:
                entries = (
                    []
                    if query.sequence is None
                    else sequence_items(next(values), query.sequence)
                )
                actuals.append(
                    ContextValue(
                        entries=tuple(from_term(read(x, arg.sort)) for x in entries)
                    )
                )
            elif arg.mode == "out" and infer:
                output = i
                actuals.append(None)
            else:
                value = next(values)
                if query.signature.sorts[arg.sort].kind == "object":
                    term = read(value, arg.sort)
                    actuals.append(term if i == scoped else from_term(term))
                else:
                    if isinstance(value, torch.Tensor):
                        value = value.item()
                    if not isinstance(value, str | int | float):
                        raise TypeError(f"expected data of sort {arg.sort!r}")
                    actuals.append(value)
        goal = system.goal(query.name, *actuals)
        numbers = context.attachments.numbers
        if not infer:
            return machine_value(
                BOOL, next(system.solve(goal), None) is not None, numbers
            )
        assert output is not None
        try:
            ((_, problem),) = system.derivations(goal, limit=1)
            solved = problem.full(goal.arguments[output])
            decoded = instantiate_pattern(solved, {}, query.signature)
        except (JudgmentFailure, PatternError) as error:
            return result(False, f"{query.name}: {error}")
        sort = form.arguments[output].sort
        value = (
            families.value(decoded, sort)
            if isinstance(decoded, Term)
            else machine_value(data_value_type(query.signature, sort), decoded, numbers)
        )
        return result(True, value)

    def valid(value: object) -> bool:
        if not infer:
            return (
                isinstance(value, bool)
                or isinstance(value, torch.Tensor)
                and value.dtype == torch.bool
                and value.ndim == 0
            )
        if query.result is None:
            return isinstance(value, RuntimeVariant) and value.label in ("Err", "Ok")
        return (
            isinstance(value, RuntimeConstructor) and value.result_type == query.result
        )

    runtime = compute_handler(
        evaluate,
        effect=definition.effect,
        result_validator=valid,
        answer_type=definition.output_type,
        key=definition.name,
    )
    return runtime.with_(definition=definition)
