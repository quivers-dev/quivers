"""Generate typed finite proof queries from eligible Boolean deductions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from quivers.core.algebras import BOOLEAN
from quivers.dsl._deduction_outcomes import _register_query_handler
from quivers.qiec._deduction_witness import (
    rule_member,
    supports_witness,
    witness_layout,
)
from quivers.qiec.checking import ComputationSignature, KernelError
from quivers.qiec.effects import (
    ArgumentDef,
    EffectRef,
    EffectRow,
    HandlerDef,
    OperationDef,
)
from quivers.qiec.foreign import DeductionWitness
from quivers.qiec.identifiers import EffectId, OperationId
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.module import NamedEffectInstance
from quivers.qiec.rules import Ground
from quivers.qiec.terms import Handle, Local, Var
from quivers.qiec.types import IndexVariable, TypeExpr

if TYPE_CHECKING:
    from quivers.dsl.deduction_elaboration import Pattern, _Context, _System
    from quivers.dsl.qiec_lowering import _Elaborator
    from quivers.qiec.module import NamedComputation


@dataclass(frozen=True)
class Query:
    operation: OperationDef
    instance: NamedEffectInstance
    handler: HandlerDef


_MODES: tuple[Literal["witness", "check_certificate", "check_step"], ...] = (
    "witness",
    "check_certificate",
    "check_step",
)


def _ground(pattern: Pattern) -> Ground:
    from quivers.dsl.deduction_elaboration import BOUND, _App, _Atom, _Bound, _Lit

    if isinstance(pattern, _Atom):
        return pattern.name
    if isinstance(pattern, _Lit):
        return pattern.value
    if isinstance(pattern, _App):
        return (pattern.symbol, *map(_ground, pattern.args))
    if isinstance(pattern, _Bound):
        return (BOUND, pattern.index)
    raise KernelError("a witness lexical entry must be closed")


def witness_queries(elaborator: _Elaborator, system: _System) -> tuple[Query, ...]:
    """Declare evidence and operations that use the deduction's actual rules."""
    presented = system.presentation_cell[0]
    if (
        presented is None
        or system.semiring.algebra != BOOLEAN.subject
        or system.normalized_cell[0]
        or not supports_witness(presented.presentation)
        or any(form.kind == "numeral" for form in presented.forms.values())
    ):
        return ()
    members = tuple(map(rule_member, presented.presentation.rules))
    if len(set(members)) != len(members):
        return ()
    from quivers.dsl._deduction_chart import declare_chart

    module = elaborator.source.module_name
    lexicon = tuple(
        (
            entry.word,
            (_ground(entry.category),)
            if entry.form is None
            else (_ground(entry.category), _ground(entry.form)),
        )
        for entry in system.entries
    )
    item_constructors = tuple(
        (label, declaration.id) for label, declaration in system.constructors.items()
    )
    adapter = DeductionWitness(
        mode="witness",
        presentation=presented.presentation,
        lexicon=lexicon,
        depth=system.depth_cell[0],
        item_type=system.item,
        item_constructors=item_constructors,
    )
    layout = witness_layout(adapter, module)
    facts_name = system.name("WeightedItems")
    facts = elaborator.families.get(facts_name)
    if facts is not None and facts.constructors != (layout.fact_nil, layout.fact_cons):
        return ()
    new_facts = facts is None
    generated = {
        *(family.name for family in layout.families),
        *(item.name for item in layout.constructors.values()),
        *(
            system.name(f"{mode}{suffix}")
            for mode in _MODES
            for suffix in ("", "_effect", "_instance", "_handler")
        ),
    }
    if new_facts:
        generated.update(
            (facts_name, system.name("weighted_nil"), system.name("weighted_cons"))
        )
    occupied = {
        *elaborator.families,
        *elaborator.constructors,
        *elaborator.effects,
        *elaborator.instances,
        *elaborator.handlers,
        *elaborator.computation_signatures,
    }
    if generated & occupied or any(
        isinstance(name := getattr(statement, "name", None), str) and name in generated
        for statement in elaborator.source.syntax.statements
    ):
        # Preserve the authored namespace when an optional query has a clash.
        return ()
    if new_facts:
        declare_chart(elaborator, system, facts_only=True)
    for family in layout.families:
        elaborator.families[family.name] = family
        elaborator.registry.register_family(family)
    for declaration in layout.constructors.values():
        elaborator.constructors[declaration.name] = declaration
        elaborator.registry.register_constructor(declaration)
    result: list[Query] = []
    for mode in _MODES:
        semantics = adapter if mode == adapter.mode else adapter.with_(mode=mode)
        effect_name = system.name(f"{mode}_effect")
        effect_id = EffectId.derive(module, "effect", effect_name)
        scope = (
            (IndexBinder(name="n", sort=NAT),)
            if mode == "check_step" or lexicon
            else ()
        )
        arguments = (
            ("goal", "rule", "premises")
            if mode == "check_step"
            else (
                *(("tokens",) if lexicon else ()),
                "facts",
                "goal",
                *(
                    ("certificate",)
                    if mode == "check_certificate"
                    else ("item_limit", "work_limit")
                ),
            )
        )
        operation = OperationDef(
            id=OperationId.derive(effect_id, "operation", mode),
            name=mode,
            telescope=scope,
            arguments=tuple(
                ArgumentDef(name=name, type=type_)
                for name, type_ in zip(
                    arguments,
                    layout.signature(semantics, IndexVariable(name="n", sort=NAT)),
                    strict=True,
                )
            ),
            result_type=layout.verdict,
        )
        instance, handler = _register_query_handler(
            elaborator,
            system.decl,
            EffectRef(id=effect_id, name=effect_name),
            operation,
            system.name(f"{mode}_instance"),
            system.name(f"{mode}_handler"),
            semantics,
        )
        result.append(Query(operation, instance, handler))
    return tuple(result)


def witness_signatures(
    system: _System,
    queries: tuple[Query, ...],
    declare: Callable[
        [str, tuple[IndexBinder, ...], tuple[TypeExpr, ...], TypeExpr, EffectRow],
        ComputationSignature,
    ],
) -> tuple[tuple[Query, ComputationSignature], ...]:
    """Register the generated computations for ordinary QVR calls."""
    return tuple(
        (
            query,
            declare(
                system.name(query.operation.name),
                tuple(
                    binder
                    for binder in query.operation.telescope
                    if isinstance(binder, IndexBinder)
                ),
                tuple(argument.type for argument in query.operation.arguments),
                query.operation.result_type,
                EffectRow(),
            ),
        )
        for query in queries
    )


def elaborate_witness(
    context: _Context,
    query: Query,
    signature: ComputationSignature,
) -> NamedComputation:
    """Build the checked handler installation behind a generated computation."""
    operation = query.operation
    parameters = tuple(
        Local(name=arg.name, type=arg.type) for arg in operation.arguments
    )
    body = Handle(
        instance=query.instance.entry.instance,
        handler=query.handler.id,
        static_arguments=(),
        computation=context.request(
            query.instance,
            operation.name,
            (context.extent,) if operation.telescope else (),
            tuple(Var(local=parameter) for parameter in parameters),
            operation.result_type,
            operation.name,
        ),
    )
    return context.computation(signature, parameters, body)
