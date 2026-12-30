"""Recheck and serve a declared structural judgment on the QIEC machine."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from quivers.qiec._judgment_failures import JudgmentFailures, failure_type
from quivers.qiec._tape_symbols import sequence_items
from quivers.qiec._text_relation_contract import require_compute_signature
from quivers.qiec.builtins import compute_handler
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.effects import HandlerDef
from quivers.qiec.erasure import Erasure, FiniteLayout
from quivers.qiec.evaluator import (
    ClauseContext,
    RuntimeConstructor,
    RuntimeHandler,
    RuntimeVariant,
)
from quivers.qiec.foreign import JudgmentQuery
from quivers.qiec.names import member_name
from quivers.qiec.numbers import machine_value
from quivers.qiec.types import (
    BOOL,
    STRING,
    UNIT,
    RowField,
    TypeApplication,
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
from quivers.structural.patterns import (
    from_term,
    instantiate_pattern,
    metavariables,
)
from quivers.structural.signature import Term
from quivers.structural.theories.judgments import (
    ContextValue,
    Failure,
    GoalArgument,
    JudgmentFailure,
    JudgmentSystem,
    UndeterminedOutput,
    numbered_reason,
)

if TYPE_CHECKING:
    from quivers.qiec.module import NamedComputation

CONTEXT = "context"
"""The member of a query that states its context, beside one that does not."""


def judgment_types(
    query: JudgmentQuery, families: SignatureFamilies
) -> tuple[tuple[TypeExpr, ...], TypeExpr]:
    """Derive the argument and result types from the modes and the term families.

    Parameters
    ----------
    query
        The declaration and the argument modes of the requested judgment.
    families
        The types of object terms in this signature.

    Returns
    -------
    tuple[tuple[TypeExpr, ...], TypeExpr]
        The input types and either Bool for checking, String for writing out
        a failure, or the two alternatives of the other operations.

    Raises
    ------
    ValueError
        If the declaration, context or output mode cannot describe the request.
    """
    form = next((f for f in query.forms if f.name == query.name), None)
    if form is None:
        raise ValueError("the queried judgment has no declaration")
    failure = failure_type(query.name, families.module)
    if query.operation == "show":
        return (failure,), STRING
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
            if arg.mode != "in" or sort.kind != "object":
                raise ValueError("a context takes input terms")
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
        return tuple(inputs), BOOL
    if query.operation == "explain":
        outputs.append(UNIT)
    if len(outputs) != 1:
        raise ValueError("judgment inference requires one output argument")
    return tuple(inputs), VariantType(
        row=TypeRow(
            fields=(
                RowField(label="Err", type=failure),
                RowField(label="Ok", type=outputs[0]),
            )
        )
    )


def validate_judgment(
    definition: HandlerDef, query: JudgmentQuery, registry: KernelRegistry, module: str
) -> None:
    """Validate the complete system, its nominal constructors and the handled operation.

    Parameters
    ----------
    definition
        The checked operation and its result type.
    query
        The judgment, its rules and the operation requested.
    registry
        The constructors available to the checked program.
    module
        The module that owns the term constructors.

    Raises
    ------
    KernelError
        If the rules, term representations or operation types disagree with the
        declaration.
    """
    try:
        system = JudgmentSystem(query.signature, query.forms, query.rules)
        system.require_bounded(query.name)
        if query.operation == "check" and system.exhaustible(query.name):
            raise ValueError("a check cannot report an exhausted budget")
        families = signature_families(query.signature, module)
        for constructor in families.constructors.values():
            if registry.constructor(constructor.id) != constructor:
                raise ValueError(
                    "a syntax constructor differs from its checked declaration"
                )
        if query.operation != "check":
            erasure = (
                None
                if registry.layout is None
                else Erasure(registry.layout.over(registry))
            )
            failures = JudgmentFailures(system, query.name, module)
            for constructor in failures.constructors.values():
                expected = (
                    constructor if erasure is None else erasure.erase(constructor)
                )
                if registry.constructor(constructor.id) != expected:
                    raise ValueError(
                        "a constructor of the judgment's failures differs from its "
                        "checked declaration"
                    )
        if (query.context is None) != (query.sequence is None):
            raise ValueError("incomplete judgment context adapter")
        if query.context is not None and query.sequence is not None:
            family = registry.family_for_type(query.context)
            names = tuple(registry.constructor(c).name for c in query.sequence)
            if names != ("std.data:Nil", "std.data:Cons") or set(
                family.constructors
            ) != set(query.sequence):
                raise ValueError("a context requires the standard list constructors")
        inputs, result = judgment_types(query, families)
        if isinstance(result, VariantType) and isinstance(
            definition.output_type, TypeApplication
        ):
            from quivers.qiec.elimination import erased_variant

            result, constructors = erased_variant(module, result)
            family = registry.family_for_type(result)
            if (
                tuple(registry.constructor(c) for c in family.constructors)
                != constructors
            ):
                raise ValueError(
                    "judgment result constructors differ from the erased variant"
                )
        require_compute_signature(
            definition, product_type(*inputs), result, "judgment query"
        )
    except (ValueError, KeyError, TypeError) as error:
        raise KernelError(f"invalid judgment query: {error}", "qiec-foreign") from error


def stated_contexts(
    computations: Iterable[NamedComputation],
) -> dict[tuple[str, int], str]:
    """The queries that take a context, where one without it is declared too.

    A module that asks a judgment both with its context and without it
    declares two computations. A call names the query, and its number of
    arguments says which.

    Parameters
    ----------
    computations
        A module's computations.

    Returns
    -------
    dict
        The computation a call of a query with a number of arguments runs,
        for each query that states its context.
    """
    found = {item.name: item for item in computations}
    return {
        (name, len(stated.parameters)): label
        for name in found
        if (stated := found.get(label := member_name(name, CONTEXT))) is not None
    }


def judgment_handler(
    definition: HandlerDef,
    query: JudgmentQuery,
    module: str,
    layout: FiniteLayout | None = None,
) -> RuntimeHandler:
    """Run the existing structural solver over a request's checked term values.

    Parameters
    ----------
    definition
        The checked operation and its result type.
    query
        The judgment, its rules and the operation requested.
    module
        The module that owns the term constructors.
    layout
        How the module holds the elements of finite types, None for one that
        is not erased.

    Returns
    -------
    RuntimeHandler
        The solver and the check on its returned values.
    """
    system = JudgmentSystem(query.signature, query.forms, query.rules)
    families = signature_families(query.signature, module)
    form = system.forms[query.name]
    scoped = system.scoped_position(form)
    infer = query.operation == "infer"
    answers = query.operation in ("infer", "explain")
    failures = JudgmentFailures(system, query.name, module, layout)

    output_type = definition.output_type
    alternatives = {}
    if answers and isinstance(output_type, TypeApplication):
        from quivers.qiec.elimination import erased_variant

        _, variant = judgment_types(query, families)
        assert isinstance(variant, VariantType)
        _, constructors = erased_variant(module, variant)
        alternatives = dict(
            zip(variant.row.labels, (c.id for c in constructors), strict=True)
        )

    def inject(label: str, payload: object) -> RuntimeConstructor | RuntimeVariant:
        """Inject an inference result before or after variant erasure.

        Parameters
        ----------
        label
            The inferred alternative, Ok or Err.
        payload
            The inferred value or a reason for refusal.

        Returns
        -------
        RuntimeConstructor | RuntimeVariant
            The result in the representation expected by the calling program.
        """
        if isinstance(output_type, TypeApplication):
            return RuntimeConstructor(
                constructor=alternatives[label],
                static_arguments=output_type.arguments,
                fields=(payload,),
                result_type=output_type,
            )
        return RuntimeVariant(label=label, payload=payload)

    def read(value: object, sort: str) -> Term:
        """Read a checked syntax constructor at a given sort.

        Parameters
        ----------
        value
            The runtime representation of a term.
        sort
            The expected sort.

        Returns
        -------
        Term
            The syntax tree passed to the solver.

        Raises
        ------
        TypeError
            If the argument is not a term constructor.
        """
        if not isinstance(value, RuntimeConstructor):
            raise TypeError(f"expected a term of sort {sort!r}")
        return families.term(value, sort)

    def evaluate(argument: object, context: ClauseContext) -> object:
        """Apply the structural rules to one goal.

        Parameters
        ----------
        argument
            The inputs in the order fixed by the judgment modes.
        context
            The runtime context of this request.

        Returns
        -------
        object
            The truth of the goal, the result of inferring its output or of
            explaining its failure, or the text of a failure.

        Raises
        ------
        TypeError
            If an input does not represent a term or datum of its declared sort.
        """
        assert isinstance(argument, tuple)
        if query.operation == "show":
            (given,) = argument
            if not isinstance(given, RuntimeConstructor):
                raise TypeError(f"expected a value of {query.name}.Failure")
            return failures.failure(given).message(query.signature)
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
        if not answers:
            return machine_value(
                BOOL, next(system.solve(goal), None) is not None, numbers
            )
        try:
            ((_, problem),) = system.derivations(goal, limit=1)
        except JudgmentFailure as error:
            assert error.failure is not None
            return inject("Err", failures.value(error.failure, numbers))
        if not infer:
            return inject("Ok", None)
        assert output is not None
        sort = form.arguments[output].sort
        solved = problem.full(goal.arguments[output])
        if next(metavariables(solved), None) is not None:
            reason = numbered_reason(UndeterminedOutput(result=solved, sort=sort))
            return inject("Err", failures.value(Failure(reason=reason), numbers))
        decoded = instantiate_pattern(solved, {}, query.signature)
        value = (
            families.value(decoded, sort)
            if isinstance(decoded, Term)
            else machine_value(data_value_type(query.signature, sort), decoded, numbers)
        )
        return inject("Ok", value)

    def valid(value: object) -> bool:
        """Check the result before resuming the caller.

        Parameters
        ----------
        value
            The proposed result of the handler.

        Returns
        -------
        bool
            Whether its representation matches the requested operation.
        """
        if query.operation == "show":
            return isinstance(value, str)
        if not answers:
            return (
                isinstance(value, bool)
                or isinstance(value, torch.Tensor)
                and value.dtype == torch.bool
                and value.ndim == 0
            )
        if isinstance(output_type, TypeApplication):
            return (
                isinstance(value, RuntimeConstructor)
                and value.constructor in alternatives.values()
                and value.result_type == output_type
                and value.static_arguments == output_type.arguments
                and len(value.fields) == 1
            )
        return isinstance(value, RuntimeVariant) and value.label in ("Err", "Ok")

    runtime = compute_handler(
        evaluate,
        effect=definition.effect,
        result_validator=valid,
        answer_type=definition.output_type,
        key=definition.name,
    )
    return runtime.with_(definition=definition)
