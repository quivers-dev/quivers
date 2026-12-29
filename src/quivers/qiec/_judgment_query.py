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
        The input types and either Bool for checking or the two alternatives for
        inference.

    Raises
    ------
    ValueError
        If the declaration, context or output mode cannot describe the request.
    """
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
    if len(outputs) != 1:
        raise ValueError("judgment inference requires one output argument")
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


def judgment_handler(
    definition: HandlerDef, query: JudgmentQuery, module: str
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

    output_type = definition.output_type
    alternatives = {}
    if infer and isinstance(output_type, TypeApplication):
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
            The truth of the goal or the result of inferring its output.

        Raises
        ------
        TypeError
            If an input does not represent a term or datum of its declared sort.
        """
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
            return inject("Err", f"{query.name}: {error}")
        sort = form.arguments[output].sort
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
        if not infer:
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
